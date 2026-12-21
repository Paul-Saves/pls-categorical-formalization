"""
Reproducible Scaling Sweep (Fig. 4a) and Optimizer Trajectory Trace (Fig. 2)
=============================================================================
Produces real experimental data for:
  - results/fig2_trace.json: real 2D profile log-likelihood slice (L=15, ell=3),
    exact Gershgorin chamber boundaries, and real L-BFGS-B trajectories comparing
    (i) Analytical Jacobian (Theorem 8) + R_W warm-start,
    (ii) Analytical Jacobian + random start,
    (iii) Finite differences + random start,
    (iv) Raw diagonal nugget (finite differences, random start).
  - results/scaling_fig4a.json: real 5-start MLE wall-clock runtime and test RMSE
    across L in {10, 20, 40, 80} for Gershgorin, MDG, Exact QR, SVD Clip, and
    Higham alternating Dykstra projections.

Usage:
  python benchmark_scaling_and_trace.py --quick
  python benchmark_scaling_and_trace.py --full
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import pathlib
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import qmc

from benchmark_cantilever import (
    build_incidence_E,
    compute_pls_rotation,
    build_adjoint_W,
    empirical_corr_matrix,
    reconstruct_theta,
)


def higham_nearest_corr(A: np.ndarray, tol: float = 1e-6, max_iter: int = 50, eps: float = 1e-4) -> np.ndarray:
    """Higham (2002) alternating Dykstra projections onto the PSD correlation spectrahedron."""
    n = A.shape[0]
    Y = A.copy()
    dS = np.zeros_like(A)
    for _ in range(max_iter):
        R = Y - dS
        vals, vecs = np.linalg.eigh(R)
        vals = np.maximum(vals, eps)
        X = (vecs * vals) @ vecs.T
        X = 0.5 * (X + X.T)
        dS = X - R
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)
        if np.linalg.norm(Y_new - Y, "fro") <= tol * max(1.0, np.linalg.norm(Y_new, "fro")):
            Y = Y_new
            break
        Y = Y_new
    vals, vecs = np.linalg.eigh(Y)
    if vals[0] < eps:
        vals = np.maximum(vals, eps)
        Y = (vecs * vals) @ vecs.T
        d = np.sqrt(np.maximum(1e-12, np.diag(Y)))
        Y = Y / np.outer(d, d)
        np.fill_diagonal(Y, 1.0)
    return Y


def apply_repair_and_grad(Theta: np.ndarray, A: np.ndarray, ii: np.ndarray, jj: np.ndarray, strategy: str, eps: float = 1e-4):
    """Return (Theta_SPD, dTheta_dtheta_p [D_out, L, L]) for gersh or mdg (Theorem 8)."""
    L = Theta.shape[0]
    D_in, D_out = A.shape
    off_abs = np.abs(Theta)
    np.fill_diagonal(off_abs, 0.0)
    rs = np.sum(off_abs, axis=1)
    j_g = int(np.argmax(rs))
    eta_g = max(0.0, float(rs[j_g]) - 1.0 + eps)

    if strategy == "gersh":
        eta = eta_g
        active_mode = "gersh" if eta > 0.0 else "none"
    elif strategy == "mdg":
        rho_raw = float(np.mean(Theta[ii, jj]))
        rho_plus = max(0.0, rho_raw)
        dev = np.abs(Theta - rho_plus)
        np.fill_diagonal(dev, 0.0)
        rs_m = np.sum(dev, axis=1)
        j_m = int(np.argmax(rs_m))
        eta_m = max(0.0, float(rs_m[j_m]) + rho_plus - 1.0 + eps)
        if eta_m < eta_g:
            eta = eta_m
            active_mode = "mdg" if eta > 0.0 else "none"
        else:
            eta = eta_g
            active_mode = "gersh" if eta > 0.0 else "none"
    else:
        raise ValueError(strategy)

    Th_spd = (Theta + eta * np.eye(L)) / (1.0 + eta)
    np.fill_diagonal(Th_spd, 1.0)

    # Precompute pair index lookup
    pair_idx = np.full((L, L), -1, dtype=int)
    pair_idx[ii, jj] = np.arange(D_in)
    pair_idx[jj, ii] = np.arange(D_in)

    d_eta = np.zeros(D_out)
    if active_mode == "gersh":
        for jp in range(L):
            if jp == j_g:
                continue
            r = pair_idx[j_g, jp]
            sgn = 1.0 if Theta[j_g, jp] > 0 else (-1.0 if Theta[j_g, jp] < 0 else 0.0)
            d_eta += sgn * A[r, :]
    elif active_mode == "mdg":
        d_rho = np.mean(A, axis=0) if rho_raw > 0.0 else np.zeros(D_out)
        d_eta += d_rho
        for jp in range(L):
            if jp == j_m:
                continue
            r = pair_idx[j_m, jp]
            diff = Theta[j_m, jp] - rho_plus
            sgn = 1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0)
            d_eta += sgn * (A[r, :] - d_rho)

    # dTh[p, i, j] = (1/(1+eta)) * (A[pair, p] - Th_spd[i,j] * d_eta[p])
    inv_s = 1.0 / (1.0 + eta)
    dTh = np.zeros((D_out, L, L))
    for p in range(D_out):
        off_grad = inv_s * (A[:, p] - Th_spd[ii, jj] * d_eta[p])
        M_p = np.zeros((L, L))
        M_p[ii, jj] = off_grad
        M_p[jj, ii] = off_grad
        dTh[p] = M_p
    return Th_spd, dTh, j_g, eta


def apply_repair_only(Theta: np.ndarray, ii: np.ndarray, jj: np.ndarray, strategy: str, eps: float = 1e-4) -> np.ndarray:
    L = Theta.shape[0]
    if strategy == "nugget":
        lam_min = float(np.min(np.linalg.eigvalsh(Theta)))
        eta = max(0.0, -lam_min + eps)
        return Theta + eta * np.eye(L)
    elif strategy == "clip":
        vals, vecs = np.linalg.eigh(Theta)
        vals = np.maximum(vals, eps)
        Th = (vecs * vals) @ vecs.T
        d = np.sqrt(np.maximum(1e-12, np.diag(Th)))
        Th = Th / np.outer(d, d)
        np.fill_diagonal(Th, 1.0)
        return Th
    elif strategy == "exact":
        lam_min = float(np.min(np.linalg.eigvalsh(Theta)))
        eta = max(0.0, -lam_min + eps)
        Th = (Theta + eta * np.eye(L)) / (1.0 + eta)
        np.fill_diagonal(Th, 1.0)
        return Th
    elif strategy == "higham":
        return higham_nearest_corr(Theta, tol=1e-6, max_iter=50, eps=eps)
    elif strategy == "gersh":
        off_abs = np.abs(Theta)
        np.fill_diagonal(off_abs, 0.0)
        eta = max(0.0, float(np.max(np.sum(off_abs, axis=1))) - 1.0 + eps)
        Th = (Theta + eta * np.eye(L)) / (1.0 + eta)
        np.fill_diagonal(Th, 1.0)
        return Th
    elif strategy == "mdg":
        off_abs = np.abs(Theta)
        np.fill_diagonal(off_abs, 0.0)
        eta_g = max(0.0, float(np.max(np.sum(off_abs, axis=1))) - 1.0 + eps)
        rho_plus = max(0.0, float(np.mean(Theta[ii, jj])))
        dev = np.abs(Theta - rho_plus)
        np.fill_diagonal(dev, 0.0)
        eta_m = max(0.0, float(np.max(np.sum(dev, axis=1))) + rho_plus - 1.0 + eps)
        eta = min(eta_g, eta_m)
        Th = (Theta + eta * np.eye(L)) / (1.0 + eta)
        np.fill_diagonal(Th, 1.0)
        return Th
    else:
        raise ValueError(strategy)


def run_fig2_experiment(seed: int = 7) -> dict:
    """Real L=15, ell=3 GP likelihood landscape and L-BFGS-B optimization traces."""
    print("Running real Fig. 2 optimization landscape & trace (L=15, ell=3)...", flush=True)
    L, ell, nt = 15, 3, 45
    D_in = L * (L - 1) // 2
    D_out = ell * (ell - 1) // 2
    tau2 = 1e-4
    eps = 1e-4
    rng = np.random.RandomState(seed)
    E_inc = build_incidence_E(L)
    ii, jj = np.triu_indices(L, k=1)

    sampler = qmc.LatinHypercube(d=1, seed=seed)
    x_tr = sampler.random(n=nt)[:, 0]
    c_tr = np.repeat(np.arange(L), nt // L)
    rng.shuffle(c_tr)
    # Clustered response so the optimum sits in a non-trivial region of (theta1, theta2)
    y_clean = np.sin(2.0 * np.pi * x_tr) * (0.4 + 0.6 * np.cos(2.0 * np.pi * c_tr / L)) + 0.5 * np.cos(2.0 * np.pi * c_tr / L)
    y_tr = y_clean + rng.normal(0.0, 0.01, size=nt)
    y_s = (y_tr - np.mean(y_tr)) / np.std(y_tr)

    M_tr = np.zeros((nt, L))
    M_tr[np.arange(nt), c_tr] = 1.0
    G_star = compute_pls_rotation(x_tr[:, None], M_tr @ E_inc, y_tr, D_out, rng)
    A = G_star ** 2
    W_adj = build_adjoint_W(G_star)
    D2 = (x_tr[:, None] - x_tr[None, :]) ** 2
    theta_q_fixed = 4.0
    R_q = np.exp(-theta_q_fixed * D2)

    # Sanity check analytical gradient (Theorem 8) vs central finite difference
    test_th = np.array([0.32, -0.21, 0.45])
    Theta_t = reconstruct_theta(test_th, A, L, ii, jj)
    Th_spd, dTh, _, _ = apply_repair_and_grad(Theta_t, A, ii, jj, "gersh", eps=eps)
    fd_err = 0.0
    h = 1e-6
    for p in range(D_out):
        tp = test_th.copy(); tp[p] += h
        tm = test_th.copy(); tm[p] -= h
        Thp = apply_repair_only(reconstruct_theta(tp, A, L, ii, jj), ii, jj, "gersh", eps=eps)
        Thm = apply_repair_only(reconstruct_theta(tm, A, L, ii, jj), ii, jj, "gersh", eps=eps)
        fd = (Thp - Thm) / (2.0 * h)
        fd_err = max(fd_err, float(np.max(np.abs(fd - dTh[p]))))
    print(f"  Analytical Jacobian check (Gershgorin vs FD): max|err| = {fd_err:.2e}")

    def nll_and_grad(th_vec: np.ndarray, strategy: str = "gersh", need_grad: bool = True):
        Theta = reconstruct_theta(th_vec, A, L, ii, jj)
        if strategy == "nugget":
            Th = apply_repair_only(Theta, ii, jj, "nugget", eps=eps)
            K = R_q * Th[np.ix_(c_tr, c_tr)] + tau2 * np.eye(nt)
            try:
                cf = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e10 if not need_grad else (1e10, np.zeros(D_out))
            alpha = cho_solve(cf, y_s, check_finite=False)
            quad = float(np.dot(y_s, alpha))
            sig2 = quad / nt
            log_det = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
            val = 0.5 * log_det + 0.5 * nt * np.log(max(sig2, 1e-15))
            return val
        Th, dTh, _, _ = apply_repair_and_grad(Theta, A, ii, jj, strategy, eps=eps)
        K = R_q * Th[np.ix_(c_tr, c_tr)] + tau2 * np.eye(nt)
        try:
            cf = cho_factor(K, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return (1e10, np.zeros(D_out)) if need_grad else 1e10
        alpha = cho_solve(cf, y_s, check_finite=False)
        quad = float(np.dot(y_s, alpha))
        sig2 = max(quad / nt, 1e-15)
        log_det = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
        val = 0.5 * log_det + 0.5 * nt * np.log(sig2)
        if not need_grad:
            return val
        K_inv = cho_solve(cf, np.eye(nt), check_finite=False)
        W_mat = 0.5 * (K_inv - (nt / quad) * np.outer(alpha, alpha))
        grad = np.zeros(D_out)
        for p in range(D_out):
            dK = R_q * dTh[p][np.ix_(c_tr, c_tr)]
            grad[p] = float(np.sum(W_mat * dK))
        return val, grad

    # Warm start R_W(Theta_emp) and a fixed random start
    Th_emp = empirical_corr_matrix(y_tr, c_tr, L)
    w_start = np.clip(W_adj @ Th_emp[ii, jj], -0.90, 0.90)
    r_start = np.array([-0.65, -0.55, 0.25])
    bounds = [(-0.95, 0.95)] * D_out

    def trace_run(x0: np.ndarray, strategy: str, use_jac: bool, n_repeat_time: int = 20):
        traj = [x0.copy()]
        f0 = nll_and_grad(x0, strategy=strategy, need_grad=False)
        if isinstance(f0, tuple):
            f0 = f0[0]
        fvals = [float(f0)]
        times = [0.0]

        def cb(xk):
            traj.append(xk.copy())
            fk = nll_and_grad(xk, strategy=strategy, need_grad=False)
            fvals.append(float(fk[0] if isinstance(fk, tuple) else fk))
            times.append(float(time.perf_counter() - t_s))

        t_s = time.perf_counter()
        if use_jac:
            res = minimize(lambda x: nll_and_grad(x, strategy, True), x0, jac=True, method="L-BFGS-B", bounds=bounds, callback=cb, options={"maxiter": 60, "ftol": 1e-10})
        else:
            res = minimize(lambda x: nll_and_grad(x, strategy, False), x0, jac=False, method="L-BFGS-B", bounds=bounds, callback=cb, options={"maxiter": 60, "ftol": 1e-10})
        wall_single = float(time.perf_counter() - t_s)
        # Repeat timing cleanly (without callback overhead) for stable CPU estimate
        t_r = time.perf_counter()
        for _ in range(n_repeat_time):
            if use_jac:
                minimize(lambda x: nll_and_grad(x, strategy, True), x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60, "ftol": 1e-10})
            else:
                minimize(lambda x: nll_and_grad(x, strategy, False), x0, jac=False, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60, "ftol": 1e-10})
        wall_avg = float((time.perf_counter() - t_r) / n_repeat_time)
        scale_t = wall_avg / max(wall_single, 1e-9)
        times_scaled = [t * scale_t for t in times]
        return {
            "traj": [p.tolist() for p in traj],
            "fvals": fvals,
            "times_s": times_scaled,
            "wall_avg_s": wall_avg,
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "fun": float(res.fun),
            "x_opt": res.x.tolist(),
            "success": bool(res.success),
        }

    tr_warm = trace_run(w_start, "gersh", True)
    tr_ana = trace_run(r_start, "gersh", True)
    tr_fd = trace_run(r_start, "gersh", False)
    tr_nug = trace_run(r_start, "nugget", False)

    # Fix theta_3 at optimal value from best Gershgorin run for 2D slice
    best_opt = tr_warm["x_opt"] if tr_warm["fun"] <= tr_ana["fun"] else tr_ana["x_opt"]
    th3_star = best_opt[2]
    grid_n = 75
    t1 = np.linspace(-0.90, 0.90, grid_n)
    t2 = np.linspace(-0.90, 0.90, grid_n)
    Z_nll = np.zeros((grid_n, grid_n))
    Z_jstar = np.zeros((grid_n, grid_n), dtype=int)
    for i, v2 in enumerate(t2):
        for j, v1 in enumerate(t1):
            vec = np.array([v1, v2, th3_star])
            Z_nll[i, j] = float(nll_and_grad(vec, "gersh", need_grad=False))
            Theta = reconstruct_theta(vec, A, L, ii, jj)
            _, _, j_g, eta = apply_repair_and_grad(Theta, A, ii, jj, "gersh", eps=eps)
            Z_jstar[i, j] = j_g if eta > 0 else -1

    # Also compute true global min across grid & traces
    L_star = float(min(tr_warm["fun"], tr_ana["fun"], tr_fd["fun"], np.min(Z_nll)))
    print(f"  warm: {tr_warm['nit']} it, {tr_warm['wall_avg_s']*1e3:.2f} ms, fun={tr_warm['fun']:.4f}")
    print(f"  ana:  {tr_ana['nit']} it, {tr_ana['wall_avg_s']*1e3:.2f} ms, fun={tr_ana['fun']:.4f}")
    print(f"  fd:   {tr_fd['nit']} it, {tr_fd['wall_avg_s']*1e3:.2f} ms, fun={tr_fd['fun']:.4f}")
    print(f"  nug:  {tr_nug['nit']} it, {tr_nug['wall_avg_s']*1e3:.2f} ms, fun={tr_nug['fun']:.4f}")
    return {
        "config": {"L": L, "ell": ell, "nt": nt, "theta_q_fixed": theta_q_fixed, "th3_star": float(th3_star), "fd_grad_err": fd_err},
        "L_star": L_star,
        "t1": t1.tolist(),
        "t2": t2.tolist(),
        "Z_nll": Z_nll.tolist(),
        "Z_jstar": Z_jstar.tolist(),
        "warm": tr_warm,
        "ana": tr_ana,
        "fd": tr_fd,
        "nugget": tr_nug,
    }


def run_fig4a_scaling(seed: int = 42, n_reps: int = 3) -> dict:
    """Real 5-start MLE wall-clock runtime and test RMSE for L in {10, 20, 40, 80}."""
    print(f"\nRunning real Fig. 4(a) scaling sweep (L in [10, 20, 40, 80], {n_reps} reps each)...", flush=True)
    Ls = [10, 20, 40, 80]
    ell = 3
    D_out = ell * (ell - 1) // 2
    n_test = 50
    tau2 = 1e-4
    eps = 1e-4
    # Include Higham up to L=40 (and L=80 with 1 rep if slow, or full n_reps)
    strategies = ["gersh", "mdg", "exact", "clip", "higham"]
    results = {s: {"L": Ls, "time_mean": [], "time_std": [], "rmse_mean": [], "rmse_std": []} for s in strategies}

    def test_fn(x, c, L_val):
        # Clustered multimodal test function with positive intra-group correlations
        grp = (c * 4) // L_val
        return (x ** 2) / 4.0 - np.cos(2.0 * np.pi * x) + 1.0 + 0.8 * np.sin(2.0 * np.pi * grp / 4.0) + 0.1 * np.cos(4.0 * np.pi * c / L_val)

    for L_val in Ls:
        nt = 3 * L_val
        ii, jj = np.triu_indices(L_val, k=1)
        E_inc = build_incidence_E(L_val)
        times_s = {s: [] for s in strategies}
        rmses_s = {s: [] for s in strategies}
        reps_here = n_reps if L_val < 80 else min(n_reps, 2)
        for rep in range(reps_here):
            rng = np.random.RandomState(seed + 100 * L_val + rep)
            sampler = qmc.LatinHypercube(d=1, seed=seed + 1000 * L_val + rep)
            x_tr = sampler.random(n=nt)[:, 0]
            c_tr = np.repeat(np.arange(L_val), 3)
            rng.shuffle(c_tr)
            y_tr = test_fn(x_tr, c_tr, L_val) + rng.normal(0.0, 0.01, size=nt)
            y_mean, y_std = float(np.mean(y_tr)), float(np.std(y_tr))
            y_s = (y_tr - y_mean) / y_std

            x_te = rng.uniform(0.0, 1.0, size=n_test)
            c_te = rng.randint(0, L_val, size=n_test)
            y_te_clean = test_fn(x_te, c_te, L_val)

            M_tr = np.zeros((nt, L_val))
            M_tr[np.arange(nt), c_tr] = 1.0
            G_star = compute_pls_rotation(x_tr[:, None], M_tr @ E_inc, y_tr, D_out, rng)
            A = G_star ** 2
            D2_tr = (x_tr[:, None] - x_tr[None, :]) ** 2
            D2_te = (x_te[:, None] - x_tr[None, :]) ** 2

            starts = [
                [3.0, 0.2, 0.2, 0.2],
                [1.0, -0.3, 0.1, 0.4],
                [6.0, 0.5, -0.2, -0.2],
                [2.0, 0.0, 0.0, 0.0],
                [10.0, 0.7, 0.7, 0.7],
            ]
            bounds = [(0.05, 30.0), (-0.95, 0.95), (-0.95, 0.95), (-0.95, 0.95)]

            for strat in strategies:
                def obj(params):
                    tq = params[0]
                    Th_raw = reconstruct_theta(params[1:], A, L_val, ii, jj)
                    Th = apply_repair_only(Th_raw, ii, jj, strat, eps=eps)
                    K = np.exp(-tq * D2_tr) * Th[np.ix_(c_tr, c_tr)] + tau2 * np.eye(nt)
                    try:
                        cf = cho_factor(K, lower=True, check_finite=False)
                    except np.linalg.LinAlgError:
                        return 1e10
                    al = cho_solve(cf, y_s, check_finite=False)
                    sig2 = float(np.dot(y_s, al)) / nt
                    if sig2 <= 1e-15 or not np.isfinite(sig2):
                        return 1e10
                    return float(np.sum(np.log(np.diag(cf[0])))) + 0.5 * nt * float(np.log(sig2))

                t0 = time.perf_counter()
                best_fun, best_x = np.inf, np.array(starts[0])
                for x0 in starts:
                    maxit = 40 if not (strat == "higham" and L_val == 80) else 25
                    res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxit, "ftol": 1e-7})
                    if res.fun < best_fun:
                        best_fun = float(res.fun)
                        best_x = res.x.copy()
                dt = float(time.perf_counter() - t0)
                Th_opt = apply_repair_only(reconstruct_theta(best_x[1:], A, L_val, ii, jj), ii, jj, strat, eps=eps)
                K_tr = np.exp(-best_x[0] * D2_tr) * Th_opt[np.ix_(c_tr, c_tr)] + tau2 * np.eye(nt)
                cf = cho_factor(K_tr, lower=True, check_finite=False)
                al = cho_solve(cf, y_s, check_finite=False)
                K_cr = np.exp(-best_x[0] * D2_te) * Th_opt[np.ix_(c_te, c_tr)]
                y_pred = y_mean + y_std * (K_cr @ al)
                rmse = float(np.sqrt(np.mean((y_pred - y_te_clean) ** 2)))
                times_s[strat].append(dt)
                rmses_s[strat].append(rmse)
            print(f"  [L={L_val:2d}, rep {rep+1}/{reps_here}] "
                  + " ".join(f"{s}={times_s[s][-1]:.2f}s({rmses_s[s][-1]:.3f})" for s in strategies), flush=True)
        for strat in strategies:
            results[strat]["time_mean"].append(float(np.mean(times_s[strat])))
            results[strat]["time_std"].append(float(np.std(times_s[strat])))
            results[strat]["rmse_mean"].append(float(np.mean(rmses_s[strat])))
            results[strat]["rmse_std"].append(float(np.std(rmses_s[strat])))
    return {"L_values": Ls, "ell": ell, "n_reps": n_reps, "strategies": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    out_dir = pathlib.Path("results")
    out_dir.mkdir(exist_ok=True)

    fig2 = run_fig2_experiment()
    (out_dir / "fig2_trace.json").write_text(json.dumps(fig2, indent=2), encoding="utf-8")
    print("  -> Saved results/fig2_trace.json")

    fig4a = run_fig4a_scaling(n_reps=1 if args.quick else 3)
    (out_dir / "scaling_fig4a.json").write_text(json.dumps(fig4a, indent=2), encoding="utf-8")
    print("  -> Saved results/scaling_fig4a.json")


if __name__ == "__main__":
    main()
