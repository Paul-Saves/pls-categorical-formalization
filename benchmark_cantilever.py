"""
Reproducible Cantilever Beam Mixed-Variable GP Benchmark (Section 6.4, Table 5, Fig. 3a, Fig. 4b)
================================================================================================
Evaluates the 5 RN-PLS correlation-matrix regularization strategies, the Chordal Matern-5/2
kernel (Theorem 11), and 3 reference categorical baselines:
  1. Compound symmetry (1-parameter equicorrelation)
  2. LVGP (k = 2 latent coordinates per level, Zhang et al. 2020)
  3. Full Cholesky hypersphere parameterization on C_12 (66 angles)

All raw per-replication metrics, paired Wilcoxon signed-rank tests, 95% bootstrap CIs,
multi-budget sweeps (nt/L in {2, 3, 4, 6}), and learned 12x12 correlation matrices are
saved to results/cantilever.json and results/cantilever_theta_mdg_*.npy.

Usage:
  python benchmark_cantilever.py --quick   (5 reps smoke test)
  python benchmark_cantilever.py --full    (30 reps full benchmark)
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import pathlib
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import qmc, wilcoxon

# Exact physical specification matching Eq. (79) / Section 6.4
P_Y = 15.0e3  # N
BOUNDS_CONT = np.array([
    [1.0, 2.5],    # L_beam (m)
    [0.05, 0.20],  # b (m)
    [0.10, 0.35],  # h (m)
])
MATERIAL_NAMES = [
    "Al 2024", "Al 6061", "Al 7075",
    "Ti-64", "Ti-5553", "Ti-6242",
    "Steel 4130", "Steel 4340", "17-4PH",
    "Inconel", "CFRP-Q", "CFRP-HM",
]
E_GPA = np.array([
    73.1, 68.9, 71.7,
    113.8, 110.0, 117.0,
    205.0, 210.0, 196.0,
    205.0, 60.0, 135.0,
])
L_CAT = len(E_GPA)
D_CONT = 3


def cantilever_deflection_mm(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Euler-Bernoulli tip deflection in mm: 4 * P_y * L^3 / (E(c) * b * h^3)."""
    L_b = x[:, 0]
    b = x[:, 1]
    h = x[:, 2]
    E = E_GPA[c] * 1.0e9
    return (4.0 * P_Y * (L_b ** 3) / (E * b * (h ** 3))) * 1.0e3


def compute_domain_stats(n_mc: int = 200_000, seed: int = 12345) -> dict:
    """Monte-Carlo domain statistics of Eq. (79) under uniform sampling."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(BOUNDS_CONT[:, 0], BOUNDS_CONT[:, 1], size=(n_mc, D_CONT))
    c = rng.integers(0, L_CAT, size=n_mc)
    y = cantilever_deflection_mm(x, c)
    d_min_exact = float((4.0 * P_Y * 1.0**3 / (210.0e9 * 0.20 * 0.35**3)) * 1.0e3)
    d_max_exact = float((4.0 * P_Y * 2.5**3 / (60.0e9 * 0.05 * 0.10**3)) * 1.0e3)
    return {
        "n_mc": n_mc,
        "exact_min_mm": d_min_exact,
        "exact_max_mm": d_max_exact,
        "mean_mm": float(np.mean(y)),
        "std_mm": float(np.std(y)),
        "median_mm": float(np.median(y)),
        "q25_mm": float(np.percentile(y, 25)),
        "q75_mm": float(np.percentile(y, 75)),
        "q95_mm": float(np.percentile(y, 95)),
    }


def build_incidence_E(L: int) -> np.ndarray:
    D_in = L * (L - 1) // 2
    E = np.zeros((L, D_in))
    m = 0
    for j in range(L):
        for jp in range(j + 1, L):
            E[j, m] = 1.0
            E[jp, m] = 1.0
            m += 1
    return E


def compute_pls_rotation(x_cont_norm: np.ndarray, X_cat: np.ndarray, y: np.ndarray, D_out: int, rng: np.random.RandomState) -> np.ndarray:
    """Joint continuous-categorical NIPALS PLS rotation with unit row norms."""
    X_mat = np.hstack([x_cont_norm, X_cat])
    X_c = X_mat - np.mean(X_mat, axis=0)
    X_std = np.std(X_c, axis=0)
    X_std = np.where(X_std < 1e-12, 1.0, X_std)
    X_c = X_c / X_std
    y_c = y - np.mean(y)

    d_cont = x_cont_norm.shape[1]
    p_tot = X_c.shape[1]
    W = np.zeros((p_tot, D_out))
    P = np.zeros((p_tot, D_out))
    E_k = X_c.copy()
    f_k = y_c.copy()
    active = 0
    for k in range(D_out):
        w_k = E_k.T @ f_k
        nw = np.linalg.norm(w_k)
        if nw < 1e-12:
            break
        w_k /= nw
        t_k = E_k @ w_k
        nt_k = np.linalg.norm(t_k)
        if nt_k < 1e-12:
            break
        t_k /= nt_k
        p_k = E_k.T @ t_k
        q_k = float(np.dot(f_k, t_k))
        E_k = E_k - np.outer(t_k, p_k)
        f_k = f_k - t_k * q_k
        W[:, k] = w_k
        P[:, k] = p_k
        active += 1

    if active == 0:
        G_cat = np.full((X_cat.shape[1], D_out), 1.0 / np.sqrt(D_out))
        return G_cat

    Wa, Pa = W[:, :active], P[:, :active]
    PW = Pa.T @ Wa
    try:
        G_a = Wa @ np.linalg.inv(PW)
    except np.linalg.LinAlgError:
        G_a = Wa @ np.linalg.pinv(PW)
    G_raw = np.zeros((p_tot, D_out))
    G_raw[:, :active] = G_a

    G_cat = G_raw[d_cont:, :]
    rn = np.linalg.norm(G_cat, axis=1, keepdims=True)
    zero_mask = (rn[:, 0] < 1e-12)
    rn_safe = np.where(zero_mask[:, None], 1.0, rn)
    G_star = G_cat / rn_safe
    G_star[zero_mask, :] = 1.0 / np.sqrt(D_out)
    return G_star


def build_adjoint_W(G_star: np.ndarray) -> np.ndarray:
    A = G_star ** 2
    col_sums = np.sum(A, axis=0)
    D_in, D_out = A.shape
    W = np.zeros((D_out, D_in))
    for p in range(D_out):
        if col_sums[p] > 1e-12:
            W[p, :] = A[:, p] / col_sums[p]
        else:
            W[p, :] = 1.0 / D_in
    return W


def empirical_corr_matrix(y: np.ndarray, c: np.ndarray, L: int) -> np.ndarray:
    """Simple group-mean proximity prior matrix for warm-start R_W(Theta_emp)."""
    means = np.zeros(L)
    global_m = float(np.mean(y))
    for j in range(L):
        idx = np.where(c == j)[0]
        means[j] = float(np.mean(y[idx])) if len(idx) > 0 else global_m
    scale = float(np.std(means))
    if scale < 1e-12:
        return np.eye(L)
    diff = np.abs(means[:, None] - means[None, :]) / (2.0 * scale)
    Th = np.exp(-0.5 * diff ** 2)
    np.fill_diagonal(Th, 1.0)
    return Th


def angles_to_corr_matrix(n: int, phi: np.ndarray) -> np.ndarray:
    """Lower-triangular Cholesky spherical angles -> correlation matrix in C_n."""
    L_c = np.zeros((n, n))
    L_c[0, 0] = 1.0
    idx = 0
    for i in range(1, n):
        cp = np.cos(phi[idx:idx + i])
        sp = np.sin(phi[idx:idx + i])
        prod = 1.0
        for j in range(i):
            L_c[i, j] = prod * cp[j]
            prod *= sp[j]
        L_c[i, i] = prod
        idx += i
    Th = L_c @ L_c.T
    np.fill_diagonal(Th, 1.0)
    return Th


def corr_matrix_to_angles(Th: np.ndarray) -> np.ndarray:
    """Interior correlation matrix in C_n -> Cholesky spherical angles in (0, pi)."""
    n = Th.shape[0]
    Th_spd = 0.9 * Th + 0.1 * np.eye(n)
    L_c = np.linalg.cholesky(Th_spd)
    angles = []
    for i in range(1, n):
        rem = 1.0
        for j in range(i):
            val = np.clip(L_c[i, j] / max(rem, 1e-12), -0.9999, 0.9999)
            ang = float(np.arccos(val))
            angles.append(ang)
            rem *= np.sin(ang)
    return np.array(angles)


def reconstruct_theta(th_vec: np.ndarray, A: np.ndarray, L: int, ii: np.ndarray, jj: np.ndarray) -> np.ndarray:
    off = A @ th_vec
    Theta = np.eye(L)
    Theta[ii, jj] = off
    Theta[jj, ii] = off
    return Theta


def apply_repair(Theta: np.ndarray, strategy: str, eps: float = 1e-4) -> np.ndarray:
    L = Theta.shape[0]
    if strategy == "nugget":
        lam_min = float(np.min(np.linalg.eigvalsh(Theta)))
        eta = max(0.0, -lam_min + eps)
        return Theta + eta * np.eye(L)
    elif strategy == "clip":
        vals, vecs = np.linalg.eigh(Theta)
        vals_c = np.maximum(vals, eps)
        Th_c = (vecs * vals_c) @ vecs.T
        d = np.sqrt(np.maximum(1e-12, np.diag(Th_c)))
        Th_c = Th_c / np.outer(d, d)
        np.fill_diagonal(Th_c, 1.0)
        return Th_c
    elif strategy == "exact":
        lam_min = float(np.min(np.linalg.eigvalsh(Theta)))
        eta = max(0.0, -lam_min + eps)
        Th_r = (Theta + eta * np.eye(L)) / (1.0 + eta)
        np.fill_diagonal(Th_r, 1.0)
        return Th_r
    elif strategy == "gersh":
        rs = np.sum(np.abs(Theta), axis=1) - 1.0
        eta = max(0.0, float(np.max(rs)) - 1.0 + eps)
        Th_r = (Theta + eta * np.eye(L)) / (1.0 + eta)
        np.fill_diagonal(Th_r, 1.0)
        return Th_r
    elif strategy in ("mdg", "chordal_matern52"):
        # upper triangle mean
        iu = np.triu_indices(L, k=1)
        rho_bar = max(0.0, float(np.mean(Theta[iu])))
        dev = np.sum(np.abs(Theta - rho_bar), axis=1) - np.abs(1.0 - rho_bar)
        eta_mdg = max(0.0, float(np.max(dev)) + rho_bar - 1.0 + eps)
        eta_g = max(0.0, float(np.max(np.sum(np.abs(Theta), axis=1) - 1.0)) - 1.0 + eps)
        eta = min(eta_g, eta_mdg)
        Th_r = (Theta + eta * np.eye(L)) / (1.0 + eta)
        np.fill_diagonal(Th_r, 1.0)
        return Th_r
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def matern52_from_sqdist(sqd: np.ndarray, ell_q: float = 1.0) -> np.ndarray:
    r = np.sqrt(np.maximum(sqd, 0.0)) * np.sqrt(5.0) / max(ell_q, 1e-12)
    return (1.0 + r + (r ** 2) / 3.0) * np.exp(-r)


def squared_aniso_dist(X1: np.ndarray, X2: np.ndarray, theta_q: np.ndarray) -> np.ndarray:
    diff = X1[:, None, :] - X2[None, :, :]
    return np.sum(theta_q[None, None, :] * (diff ** 2), axis=2)


def fit_and_eval_gp(
    x_tr: np.ndarray,
    c_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    c_te: np.ndarray,
    y_te_clean: np.ndarray,
    strategy: str,
    tau2: float,
    G_star: np.ndarray,
    W_adj: np.ndarray,
    ell: int,
    rng: np.random.RandomState,
    eps: float = 1e-4,
    n_starts: int = 5,
    maxiter: int = 80,
) -> dict:
    """Fit mixed GP via concentrated profile MLE (L-BFGS-B) and evaluate on test set."""
    t0 = time.perf_counter()
    nt = len(y_tr)
    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr))
    if y_std < 1e-12:
        y_std = 1.0
    y_s = (y_tr - y_mean) / y_std

    ii_L, jj_L = np.triu_indices(L_CAT, k=1)
    ii_l, jj_l = np.triu_indices(ell, k=1)
    D_out = ell * (ell - 1) // 2
    A = G_star ** 2

    def build_K_cat(params_cat: np.ndarray, c1: np.ndarray, c2: np.ndarray, return_theta: bool = False):
        if strategy in ("nugget", "clip", "exact", "gersh", "mdg", "chordal_matern52"):
            if strategy == "chordal_matern52":
                log_lq = params_cat[0]
                angles = params_cat[1:]
                Th_hat = angles_to_corr_matrix(ell, angles)
                th_vec = Th_hat[ii_l, jj_l]
                Theta_raw = reconstruct_theta(th_vec, A, L_CAT, ii_L, jj_L)
                Th = apply_repair(Theta_raw, strategy, eps=eps)
                d2 = np.maximum(0.0, 2.0 * (1.0 - Th))
                K_mat = matern52_from_sqdist(d2, ell_q=float(np.exp(log_lq)))
                np.fill_diagonal(K_mat, 1.0)
                R = K_mat[np.ix_(c1, c2)]
                return (R, Th) if return_theta else R
            else:
                Th_hat = angles_to_corr_matrix(ell, params_cat)
                th_vec = Th_hat[ii_l, jj_l]
                Theta_raw = reconstruct_theta(th_vec, A, L_CAT, ii_L, jj_L)
                Th = apply_repair(Theta_raw, strategy, eps=eps)
                R = Th[np.ix_(c1, c2)]
                return (R, Th) if return_theta else R
        elif strategy == "compound_sym":
            rho = float(params_cat[0])
            Th = np.full((L_CAT, L_CAT), rho)
            np.fill_diagonal(Th, 1.0)
            R = Th[np.ix_(c1, c2)]
            return (R, Th) if return_theta else R
        elif strategy == "lvgp":
            # Fix z_0 = (0, 0), z_{1,y} = 0 => 2*L - 3 = 21 params
            Z = np.zeros((L_CAT, 2))
            Z[1, 0] = params_cat[0]
            Z[2:, :] = params_cat[1:].reshape(L_CAT - 2, 2)
            diff = Z[:, None, :] - Z[None, :, :]
            d2 = np.sum(diff ** 2, axis=2)
            Th = np.exp(-d2)
            np.fill_diagonal(Th, 1.0)
            R = Th[np.ix_(c1, c2)]
            return (R, Th) if return_theta else R
        elif strategy == "hypersphere":
            Th = angles_to_corr_matrix(L_CAT, params_cat)
            R = Th[np.ix_(c1, c2)]
            return (R, Th) if return_theta else R
        else:
            raise ValueError(strategy)

    def nll(params: np.ndarray) -> float:
        log_tq = params[:D_CONT]
        theta_q = np.exp(log_tq)
        p_cat = params[D_CONT:]
        R_q = np.exp(-squared_aniso_dist(x_tr, x_tr, theta_q))
        R_c = build_K_cat(p_cat, c_tr, c_tr, return_theta=False)
        K = R_q * R_c + tau2 * np.eye(nt)
        try:
            c_fac = cho_factor(K, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1.0e10
        alpha = cho_solve(c_fac, y_s, check_finite=False)
        sig2 = float(np.dot(y_s, alpha)) / nt
        if not np.isfinite(sig2) or sig2 <= 1e-15:
            return 1.0e10
        log_det = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
        val = 0.5 * log_det + 0.5 * nt * np.log(sig2)
        return val if np.isfinite(val) else 1.0e10

    # Bounds & multi-starts
    bounds_q = [(np.log(0.05), np.log(30.0))] * D_CONT
    if strategy in ("nugget", "clip", "exact", "gersh", "mdg"):
        bounds = bounds_q + [(0.08, np.pi - 0.08)] * D_out
        Th_emp = empirical_corr_matrix(y_tr, c_tr, L_CAT)
        th_emp_vec = Th_emp[ii_L, jj_L]
        th_hat_0_vec = W_adj @ th_emp_vec
        Th_hat_0 = np.eye(ell)
        Th_hat_0[ii_l, jj_l] = th_hat_0_vec
        Th_hat_0[jj_l, ii_l] = th_hat_0_vec
        Th_hat_0 = apply_repair(Th_hat_0, "exact", eps=0.05)
        phi_warm = np.clip(corr_matrix_to_angles(Th_hat_0), 0.12, np.pi - 0.12)
        starts = [np.concatenate([np.log([2.0, 2.0, 2.0]), phi_warm])]
        starts.append(np.concatenate([np.log([1.0, 1.0, 1.0]), np.full(D_out, np.pi / 2.0)]))
        for _ in range(n_starts - 2):
            starts.append(np.concatenate([
                rng.uniform(np.log(0.3), np.log(8.0), size=D_CONT),
                rng.uniform(0.35, np.pi - 0.35, size=D_out),
            ]))
    elif strategy == "chordal_matern52":
        bounds = bounds_q + [(np.log(0.2), np.log(10.0))] + [(0.08, np.pi - 0.08)] * D_out
        Th_emp = empirical_corr_matrix(y_tr, c_tr, L_CAT)
        th_hat_0_vec = W_adj @ Th_emp[ii_L, jj_L]
        Th_hat_0 = np.eye(ell)
        Th_hat_0[ii_l, jj_l] = th_hat_0_vec
        Th_hat_0[jj_l, ii_l] = th_hat_0_vec
        Th_hat_0 = apply_repair(Th_hat_0, "exact", eps=0.05)
        phi_warm = np.clip(corr_matrix_to_angles(Th_hat_0), 0.12, np.pi - 0.12)
        starts = [np.concatenate([np.log([2.0, 2.0, 2.0, 1.2]), phi_warm])]
        starts.append(np.concatenate([np.log([1.0, 1.0, 1.0, 1.0]), np.full(D_out, np.pi / 2.0)]))
        for _ in range(n_starts - 2):
            starts.append(np.concatenate([
                rng.uniform(np.log(0.3), np.log(8.0), size=D_CONT),
                [rng.uniform(np.log(0.5), np.log(4.0))],
                rng.uniform(0.35, np.pi - 0.35, size=D_out),
            ]))
    elif strategy == "compound_sym":
        lo = -1.0 / (L_CAT - 1) + 1e-3
        bounds = bounds_q + [(lo, 0.99)]
        starts = [
            np.concatenate([np.log([2.0, 2.0, 2.0]), [0.5]]),
            np.concatenate([np.log([1.0, 1.0, 1.0]), [0.0]]),
            np.concatenate([np.log([5.0, 5.0, 5.0]), [0.8]]),
        ]
        for _ in range(n_starts - 3):
            starts.append(np.concatenate([
                rng.uniform(np.log(0.3), np.log(8.0), size=D_CONT),
                [rng.uniform(lo + 0.05, 0.95)],
            ]))
    elif strategy == "lvgp":
        n_lv = 2 * L_CAT - 3
        bounds = bounds_q + [(-3.0, 3.0)] * n_lv
        # Physics-free warm start from empirical group means on axis 1
        means = np.array([np.mean(y_tr[c_tr == j]) if np.any(c_tr == j) else np.mean(y_tr) for j in range(L_CAT)])
        z1 = (means - means[0]) / max(float(np.std(means)), 1e-6)
        z0 = np.zeros(n_lv)
        z0[0] = np.clip(z1[1], -2.5, 2.5)
        for j in range(2, L_CAT):
            z0[1 + 2 * (j - 2)] = np.clip(z1[j], -2.5, 2.5)
            z0[1 + 2 * (j - 2) + 1] = float(rng.normal(0.0, 0.1))
        starts = [
            np.concatenate([np.log([2.0, 2.0, 2.0]), z0]),
            np.concatenate([np.log([1.0, 1.0, 1.0]), rng.normal(0.0, 0.5, size=n_lv)]),
            np.concatenate([np.log([4.0, 4.0, 4.0]), rng.normal(0.0, 0.8, size=n_lv)]),
        ]
        for _ in range(n_starts - 3):
            starts.append(np.concatenate([
                rng.uniform(np.log(0.3), np.log(8.0), size=D_CONT),
                rng.normal(0.0, 0.6, size=n_lv),
            ]))
    elif strategy == "hypersphere":
        D_full = L_CAT * (L_CAT - 1) // 2
        bounds = bounds_q + [(0.08, np.pi - 0.08)] * D_full
        Th_emp = empirical_corr_matrix(y_tr, c_tr, L_CAT)
        phi_emp = np.clip(corr_matrix_to_angles(Th_emp), 0.12, np.pi - 0.12)
        starts = [
            np.concatenate([np.log([2.0, 2.0, 2.0]), phi_emp]),
            np.concatenate([np.log([1.5, 1.5, 1.5]), np.full(D_full, np.pi / 2.0)]),
            np.concatenate([np.log([3.0, 3.0, 3.0]), rng.uniform(0.5, np.pi - 0.5, size=D_full)]),
        ]
        for _ in range(n_starts - 3):
            starts.append(np.concatenate([
                rng.uniform(np.log(0.3), np.log(8.0), size=D_CONT),
                rng.uniform(0.35, np.pi - 0.35, size=D_full),
            ]))

    best_fun = np.inf
    best_x = starts[0]
    best_ok = False
    for x0 in starts:
        res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-8})
        if res.fun < best_fun:
            best_fun = float(res.fun)
            best_x = res.x.copy()
            best_ok = bool(res.success)

    theta_q_opt = np.exp(best_x[:D_CONT])
    p_cat_opt = best_x[D_CONT:]
    R_q_tr = np.exp(-squared_aniso_dist(x_tr, x_tr, theta_q_opt))
    R_c_tr, Th_learned = build_K_cat(p_cat_opt, c_tr, c_tr, return_theta=True)
    K_train = R_q_tr * R_c_tr + tau2 * np.eye(nt)
    eigs = np.linalg.eigvalsh(K_train)
    cond = float(eigs[-1] / max(eigs[0], 1e-15))

    R_q_te = np.exp(-squared_aniso_dist(x_te, x_tr, theta_q_opt))
    R_c_te = build_K_cat(p_cat_opt, c_te, c_tr, return_theta=False)
    K_cross = R_q_te * R_c_te

    c_fac = cho_factor(K_train, lower=True, check_finite=False)
    alpha = cho_solve(c_fac, y_s, check_finite=False)
    y_pred = y_mean + y_std * (K_cross @ alpha)

    err = y_pred - y_te_clean
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_tot = float(np.sum((y_te_clean - np.mean(y_te_clean)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / max(ss_tot, 1e-12))
    runtime = float(time.perf_counter() - t0)

    return {
        "rmse": rmse,
        "r2": r2,
        "cond": cond,
        "runtime": runtime,
        "nll": best_fun,
        "converged": best_ok,
        "theta_learned": Th_learned,
    }


def bootstrap_median_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    meds = np.median(vals[idx], axis=1)
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def summarize(records: list, domain_std: float) -> dict:
    rmses = np.array([r["rmse"] for r in records])
    r2s = np.array([r["r2"] for r in records])
    conds = np.array([r["cond"] for r in records])
    times = np.array([r["runtime"] for r in records])
    q25, q75 = np.percentile(rmses, [25, 75])
    return {
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses)),
        "rmse_median": float(np.median(rmses)),
        "rmse_iqr": [float(q25), float(q75)],
        "rmse_median_ci95": bootstrap_median_ci(rmses),
        "nrmse_domain_median": float(np.median(rmses) / domain_std),
        "nrmse_domain_iqr": [float(q25 / domain_std), float(q75 / domain_std)],
        "r2_mean": float(np.mean(r2s)),
        "r2_median": float(np.median(r2s)),
        "cond_mean": float(np.mean(conds)),
        "cond_std": float(np.std(conds)),
        "runtime_mean": float(np.mean(times)),
        "runtime_std": float(np.std(times)),
        "converged_rate": float(np.mean([r["converged"] for r in records])),
        "raw_rmse": [float(v) for v in rmses],
        "raw_r2": [float(v) for v in r2s],
        "raw_cond": [float(v) for v in conds],
        "raw_runtime": [float(v) for v in times],
    }


def _cantilever_rep_worker(args):
    bpl, rep, seed, strategies, ell, n_test, noise_std = args
    nt = bpl * L_CAT
    D_out = ell * (ell - 1) // 2
    E_inc = build_incidence_E(L_CAT)
    if bpl == 3 and len(strategies) > 6:
        rng = np.random.RandomState(seed + rep)
        sampler = qmc.LatinHypercube(d=D_CONT, seed=seed + 1000 + rep)
    else:
        rng = np.random.RandomState(seed + 500 * bpl + rep)
        sampler = qmc.LatinHypercube(d=D_CONT, seed=seed + 5000 * bpl + rep)
    x_tr_u = sampler.random(n=nt)
    x_tr = qmc.scale(x_tr_u, BOUNDS_CONT[:, 0], BOUNDS_CONT[:, 1])
    c_tr = np.repeat(np.arange(L_CAT), bpl)
    rng.shuffle(c_tr)
    y_tr_clean = cantilever_deflection_mm(x_tr, c_tr)
    y_tr = y_tr_clean + rng.normal(0.0, noise_std, size=len(y_tr_clean))
    tau2 = float(max((noise_std / max(np.std(y_tr), 1e-12)) ** 2, 1e-6))

    x_te_u = rng.uniform(0.0, 1.0, size=(n_test, D_CONT))
    x_te = x_te_u * (BOUNDS_CONT[:, 1] - BOUNDS_CONT[:, 0]) + BOUNDS_CONT[:, 0]
    c_te = rng.randint(0, L_CAT, size=n_test)
    y_te_clean = cantilever_deflection_mm(x_te, c_te)

    M_tr = np.zeros((nt, L_CAT))
    M_tr[np.arange(nt), c_tr] = 1.0
    G_star = compute_pls_rotation(x_tr_u, M_tr @ E_inc, y_tr, D_out, rng)
    W_adj = build_adjoint_W(G_star)

    out = {}
    theta_mdg = None
    for idx_s, s in enumerate(strategies):
        if bpl == 3 and len(strategies) > 6:
            rng_s = np.random.RandomState(seed + 10_000 * rep + idx_s * 31)
        else:
            rng_s = np.random.RandomState(seed + 7000 * bpl + 100 * rep + idx_s)
        res = fit_and_eval_gp(
            x_tr_u, c_tr, y_tr, x_te_u, c_te, y_te_clean,
            strategy=s, tau2=tau2, G_star=G_star, W_adj=W_adj, ell=ell, rng=rng_s,
            n_starts=5,
            maxiter=80,
        )
        if s == "mdg":
            theta_mdg = res["theta_learned"]
        out[s] = {k: v for k, v in res.items() if k != "theta_learned"}
    return rep, out, theta_mdg, tau2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    n_reps = 5 if args.quick else 30
    n_reps_budget = 5 if args.quick else 30
    n_test = 50
    ell = 3
    noise_std = 0.05  # mm

    out_dir = pathlib.Path("results")
    out_dir.mkdir(exist_ok=True)

    print("Computing exact uniform-domain statistics of Eq. (79)...", flush=True)
    dom = compute_domain_stats()
    print(f"  mean={dom['mean_mm']:.3f} mm, std={dom['std_mm']:.3f} mm, "
          f"median={dom['median_mm']:.3f} mm, exact=[{dom['exact_min_mm']:.4f}, {dom['exact_max_mm']:.2f}] mm")

    # Main Table 5 comparison (nt = 36 = 3 * 12)
    strategies_main = [
        "nugget", "clip", "exact", "gersh", "mdg",
        "chordal_matern52", "compound_sym", "lvgp", "hypersphere",
    ]
    records_main = {s: [] for s in strategies_main}
    mdg_thetas = []
    tau2_list = []

    print(f"\nRunning main cantilever benchmark (n_t=36, n_reps={n_reps}, 9 strategies, {args.workers} workers)...", flush=True)
    t_all = time.perf_counter()
    tasks_main = [(3, rep, args.seed, strategies_main, ell, n_test, noise_std) for rep in range(n_reps)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows_main = list(ex.map(_cantilever_rep_worker, tasks_main))
    rows_main.sort(key=lambda x: x[0])
    for rep, out, theta_mdg, tau2 in rows_main:
        for s in strategies_main:
            records_main[s].append(out[s])
        mdg_thetas.append(theta_mdg)
        tau2_list.append(tau2)
    print(f"  Main Table 5 completed in {time.perf_counter() - t_all:.1f}s wall-clock.", flush=True)

    summary_main = {s: summarize(records_main[s], dom["std_mm"]) for s in strategies_main}

    # Paired Wilcoxon signed-rank tests vs MDG
    mdg_rmses = np.array(summary_main["mdg"]["raw_rmse"])
    wilcoxon_vs_mdg = {}
    for s in strategies_main:
        if s == "mdg":
            continue
        other = np.array(summary_main[s]["raw_rmse"])
        diff = other - mdg_rmses
        if np.allclose(diff, 0.0):
            stat, pval = 0.0, 1.0
        else:
            w = wilcoxon(mdg_rmses, other)
            stat, pval = float(w.statistic), float(w.pvalue)
        wilcoxon_vs_mdg[s] = {"statistic": stat, "p_value": pval, "median_diff_other_minus_mdg": float(np.median(diff))}

    print(f"\n=== TABLE 5 SUMMARY (n_t=36, n_reps={n_reps}) ===")
    print(f"{'Strategy':<18} | {'Cond kappa':<20} | {'RMSE Mean+/-SD':<16} | {'Med [IQR]':<20} | {'R2 med':>6} | {'Time(s)':>11} | {'p vs MDG':>8}")
    print("-" * 112)
    for s in strategies_main:
        sm = summary_main[s]
        pv = wilcoxon_vs_mdg[s]["p_value"] if s in wilcoxon_vs_mdg else np.nan
        print(f"{s:<18} | {sm['cond_mean']:.2e}+/-{sm['cond_std']:.1e} | "
              f"{sm['rmse_mean']:5.2f}+/-{sm['rmse_std']:<5.2f}     | "
              f"{sm['rmse_median']:5.2f} [{sm['rmse_iqr'][0]:4.2f},{sm['rmse_iqr'][1]:5.2f}] | "
              f"{sm['r2_median']:6.3f} | {sm['runtime_mean']:4.2f}+/-{sm['runtime_std']:4.2f} | "
              f"{pv:8.4f}")

    # Save mean and median-RMSE learned 12x12 correlation matrix for Fig 4(b)
    mdg_thetas_arr = np.array(mdg_thetas)
    theta_mean = np.mean(mdg_thetas_arr, axis=0)
    np.fill_diagonal(theta_mean, 1.0)
    med_idx = int(np.argsort(mdg_rmses)[len(mdg_rmses) // 2])
    theta_med = mdg_thetas_arr[med_idx]
    np.save(out_dir / "cantilever_theta_mdg_mean.npy", theta_mean)
    np.save(out_dir / "cantilever_theta_mdg_median.npy", theta_med)

    # Multi-budget sweep for Fig. 3(a): nt/L in {2, 3, 4, 6}
    budgets_per_level = [2, 3, 4, 6]
    strategies_budget = ["nugget", "clip", "gersh", "exact", "mdg", "chordal_matern52"]
    budget_results = {}
    print(f"\nRunning multi-budget sweep nt/L in {budgets_per_level} (n_reps={n_reps_budget})...", flush=True)
    for bpl in budgets_per_level:
        nt = bpl * L_CAT
        if bpl == 3 and n_reps_budget == n_reps:
            budget_results[str(bpl)] = {s: summary_main[s] for s in strategies_budget}
            print(f"  [nt/L={bpl}, nt={nt}] reused Table 5 exact runs.", flush=True)
            continue
        recs = {s: [] for s in strategies_budget}
        t_b = time.perf_counter()
        tasks_b = [(bpl, rep, args.seed, strategies_budget, ell, n_test, noise_std) for rep in range(n_reps_budget)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows_b = list(ex.map(_cantilever_rep_worker, tasks_b))
        rows_b.sort(key=lambda x: x[0])
        for _, out, _, _ in rows_b:
            for s in strategies_budget:
                recs[s].append(out[s])
        budget_results[str(bpl)] = {s: summarize(recs[s], dom["std_mm"]) for s in strategies_budget}
        print(f"  [nt/L={bpl}, nt={nt}] {time.perf_counter() - t_b:.2f}s | "
              f"MDG NRMSE med={budget_results[str(bpl)]['mdg']['nrmse_domain_median']:.3f}, "
              f"Mat52={budget_results[str(bpl)]['chordal_matern52']['nrmse_domain_median']:.3f}", flush=True)

    payload = {
        "config": {
            "L": L_CAT, "d": D_CONT, "ell": ell, "nt_main": 36, "n_test": n_test,
            "noise_std_mm": noise_std, "n_reps": n_reps, "n_reps_budget": n_reps_budget,
            "seed": args.seed, "material_names": MATERIAL_NAMES, "E_GPa": E_GPA.tolist(),
            "P_y_N": P_Y, "bounds_cont": BOUNDS_CONT.tolist(),
            "median_rep_index_mdg": med_idx,
            "tau2_mean": float(np.mean(tau2_list)),
            "tau2_median": float(np.median(tau2_list)),
            "total_runtime_s": float(time.perf_counter() - t_all),
        },
        "domain_stats": dom,
        "table5": summary_main,
        "wilcoxon_vs_mdg": wilcoxon_vs_mdg,
        "budgets": budget_results,
    }
    out_path = out_dir / "cantilever.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} and learned 12x12 matrices (total {time.perf_counter() - t_all:.1f}s).")


if __name__ == "__main__":
    main()
