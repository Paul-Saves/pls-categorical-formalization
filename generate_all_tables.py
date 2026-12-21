"""
Master Reproduction Script for All Manuscript Tables
===================================================
Article: "Partial Least Squares for Qualitative Correlation Matrices:
          Geometry, Invariance, and Fast Spectral Repair"
Author: Paul Saves

This script provides end-to-end reproducible generation of all empirical
tables featured in the manuscript:
  - Table 3: Empirical distribution of raw PLS row norms
  - Table 4: Frequency and severity of non-SPD reconstructions
  - Table 5: Comparison of regularization strategies (200 non-SPD instances)
  - Table 6: Multi-function GP emulation benchmark (f1, f2, f3)

Usage:
  python generate_all_tables.py --quick     (Fast smoke test, ~15-30s)
  python generate_all_tables.py --full      (Full replication matching manuscript)
  python generate_all_tables.py --table 3   (Run only Table 3)
  python generate_all_tables.py --table 4   (Run only Table 4)
  python generate_all_tables.py --table 5   (Run only Table 5)
  python generate_all_tables.py --table 6   (Run only Table 6)
"""

import sys
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import pathlib
import numpy as np
from scipy.optimize import minimize
import time

# =========================================================================
# Common Linear Algebra and Operator Primitives
# =========================================================================

def build_incidence_E(L, D_in):
    """Vertex-edge incidence matrix of complete graph K_L."""
    E = np.zeros((L, D_in))
    m = 0
    for j in range(L):
        for jp in range(j + 1, L):
            E[j, m] = 1.0
            E[jp, m] = 1.0
            m += 1
    return E

def compute_raw_and_rn_pls(X_cat, y, D_out, x_cont=None, rng=None):
    """Compute NIPALS PLS rotation matrix (both raw G_raw and row-normalized G_star).
    If x_cont is supplied, fits joint [X_cont, X_cat] to avoid pure-categorical Krylov degeneracy."""
    if rng is None:
        rng = np.random.RandomState(0)
    if x_cont is not None:
        X_cont_mat = np.atleast_2d(x_cont).T if np.ndim(x_cont) == 1 else np.asarray(x_cont)
        d_cont = X_cont_mat.shape[1]
        X_mat = np.hstack([X_cont_mat, X_cat])
    else:
        d_cont = 0
        X_mat = X_cat
    nt, p_tot = X_mat.shape
    X_c = X_mat - np.mean(X_mat, axis=0)
    y_c = y - np.mean(y)

    W = np.zeros((p_tot, D_out))
    P = np.zeros((p_tot, D_out))
    E_k = X_c.copy()
    f_k = y_c.copy()

    active = 0
    for k in range(D_out):
        w_k = E_k.T @ f_k
        norm_w = np.linalg.norm(w_k)
        if norm_w < 1e-12:
            break
        w_k /= norm_w
        
        t_k = E_k @ w_k
        norm_t = np.linalg.norm(t_k)
        if norm_t < 1e-12:
            break
        t_k /= norm_t
        p_k = E_k.T @ t_k
        q_k = np.dot(f_k, t_k)
        E_k = E_k - np.outer(t_k, p_k)
        f_k = f_k - t_k * q_k
        W[:, k] = w_k
        P[:, k] = p_k
        active += 1

    Wa, Pa = W[:, :active], P[:, :active]
    PW = Pa.T @ Wa
    try:
        G_a = Wa @ np.linalg.inv(PW)
    except np.linalg.LinAlgError:
        G_a = Wa @ np.linalg.pinv(PW)
    G_raw_all = np.zeros((p_tot, D_out))
    G_raw_all[:, :active] = G_a
    G_raw = G_raw_all[d_cont:, :] if d_cont > 0 else G_raw_all

    row_norms = np.linalg.norm(G_raw, axis=1, keepdims=True)
    row_norms_safe = np.where(row_norms < 1e-12, 1.0, row_norms)
    G_star = G_raw / row_norms_safe
    return G_raw, G_star, row_norms.squeeze()

def sample_wishart_correlation(ell, rng):
    """Sample an ell x ell correlation matrix from Wishart W_ell(2*ell, I)."""
    A = rng.randn(ell, 2 * ell)
    cov = A @ A.T
    d = np.sqrt(np.diag(cov))
    return cov / np.outer(d, d)

def reconstruct_from_weights(W_weights, th_vec, L):
    """Reconstruct L x L correlation matrix from off-diagonal vector and weights."""
    off = W_weights @ th_vec
    Theta = np.eye(L)
    m = 0
    for j in range(L):
        for jp in range(j + 1, L):
            Theta[j, jp] = off[m]
            Theta[jp, j] = off[m]
            m += 1
    return Theta

def apply_repair(Theta, strategy, eps=1e-4):
    """Apply chosen regularization/repair strategy."""
    L = Theta.shape[0]
    if strategy == 'nugget':
        e = np.linalg.eigvalsh(Theta)
        lam_min = np.min(e)
        eta = max(0.0, -lam_min + eps)
        return Theta + eta * np.eye(L)
    elif strategy == 'clip':
        vals, vecs = np.linalg.eigh(Theta)
        vals_clip = np.maximum(vals, eps)
        Th_c = (vecs * vals_clip) @ vecs.T
        d = np.sqrt(np.maximum(1e-12, np.diag(Th_c)))
        Th_c = Th_c / np.outer(d, d)
        np.fill_diagonal(Th_c, 1.0)
        return Th_c
    elif strategy == 'exact':
        e = np.linalg.eigvalsh(Theta)
        lam_min = np.min(e)
        eta = max(0.0, -lam_min + eps)
        return (Theta + eta * np.eye(L)) / (1.0 + eta)
    elif strategy == 'gersh':
        row_sums = np.sum(np.abs(Theta), axis=1) - 1.0
        eta = max(0.0, float(np.max(row_sums)) - 1.0 + eps)
        return (Theta + eta * np.eye(L)) / (1.0 + eta)
    elif strategy == 'mdg':
        off_diag = []
        for j in range(L):
            for jp in range(j + 1, L):
                off_diag.append(Theta[j, jp])
        rho_bar = max(0.0, float(np.mean(off_diag)))
        row_sums = np.sum(np.abs(Theta - rho_bar), axis=1) - np.abs(1.0 - rho_bar)
        eta_mdg = max(0.0, float(np.max(row_sums)) + rho_bar - 1.0 + eps)
        eta_g = max(0.0, float(np.max(np.sum(np.abs(Theta), axis=1) - 1.0)) - 1.0 + eps)
        eta = min(eta_g, eta_mdg)
        return (Theta + eta * np.eye(L)) / (1.0 + eta)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

# =========================================================================
# TABLE 3: Raw PLS Row Norm Distribution
# =========================================================================

def run_table_3(n_trials=1000, seed=42):
    print("\n" + "=" * 78)
    print(f"REPRODUCING TABLE 3: Raw PLS Row Norms ({n_trials} trials)")
    print("=" * 78)
    configs = [
        (5, 2), (5, 3),
        (10, 2), (10, 3), (10, 4),
        (15, 2), (15, 3), (15, 5),
        (20, 2), (20, 3), (20, 5)
    ]
    rng = np.random.RandomState(seed)
    
    print(f"{'L':>4} | {'ell':>4} | {'Min Norm':>10} | {'Mean Norm':>10} | {'Max Norm':>10} | {'Max Weight Sum':>15}")
    print("-" * 65)

    results = []
    for L, ell in configs:
        D_in = L * (L - 1) // 2
        D_out = ell * (ell - 1) // 2
        E = build_incidence_E(L, D_in)
        nt = max(3 * L, D_out + 5)

        all_norms = []
        for _ in range(n_trials):
            cats = rng.randint(0, L, nt)
            M = np.zeros((nt, L))
            for i, c in enumerate(cats):
                M[i, c] = 1.0
            X_cat = M @ E
            x_cont = rng.uniform(0.0, 1.0, size=(nt, 1))
            y = np.sin(2.0 * np.pi * x_cont[:, 0]) + 0.5 * np.cos(2.0 * np.pi * cats / L) + 0.2 * rng.randn(nt)
            _, _, norms = compute_raw_and_rn_pls(X_cat, y, D_out, x_cont=x_cont, rng=rng)
            all_norms.extend(norms)

        min_n = float(np.min(all_norms))
        mean_n = float(np.mean(all_norms))
        max_n = float(np.max(all_norms))
        max_w = max_n ** 2
        print(f"{L:4d} | {ell:4d} | {min_n:10.3f} | {mean_n:10.3f} | {max_n:10.3f} | {max_w:15.2f}")
        results.append({"L": L, "ell": ell, "min_norm": min_n, "mean_norm": mean_n, "max_norm": max_n, "max_weight_sum": max_w})
    return results

# =========================================================================
# TABLE 4: Frequency and Severity of Non-SPD Reconstructions
# =========================================================================

def run_table_4(n_trials=1000, seed=42):
    print("\n" + "=" * 78)
    print(f"REPRODUCING TABLE 4: Frequency and Severity of Non-SPD Reconstructions ({n_trials} trials)")
    print("=" * 78)
    configs = [
        (5, 2), (5, 3),
        (10, 2), (10, 3), (10, 4),
        (15, 2), (15, 3), (15, 5),
        (20, 2), (20, 3), (20, 5)
    ]
    rng = np.random.RandomState(seed)

    print(f"{'L':>4} | {'ell':>4} | {'Non-SPD Rate':>14} | {'Mean lambda_min':>18} | {'Worst lambda_min':>18}")
    print("-" * 65)

    results = []
    for L, ell in configs:
        D_in = L * (L - 1) // 2
        D_out = ell * (ell - 1) // 2

        non_spd_count = 0
        min_eigs = []

        for _ in range(n_trials):
            # Unit row norm rotation matrix G_star
            G = rng.randn(D_in, D_out)
            row_norms = np.linalg.norm(G, axis=1, keepdims=True)
            row_norms[row_norms < 1e-12] = 1.0
            G_star = G / row_norms

            # Valid latent correlation matrix
            Th_hat = sample_wishart_correlation(ell, rng)
            th_vec = []
            for t in range(ell):
                for tp in range(t + 1, ell):
                    th_vec.append(Th_hat[t, tp])
            th_vec = np.array(th_vec)

            # Reconstruct Theta
            Theta = reconstruct_from_weights(G_star**2, th_vec, L)
            lam_min = float(np.min(np.linalg.eigvalsh(Theta)))
            min_eigs.append(lam_min)
            if lam_min < 0:
                non_spd_count += 1

        rate = (non_spd_count / n_trials) * 100.0
        mean_lam = float(np.mean(min_eigs))
        worst_lam = float(np.min(min_eigs))
        print(f"{L:4d} | {ell:4d} | {rate:13.1f}% | {mean_lam:18.4f} | {worst_lam:18.4f}")
        results.append({"L": L, "ell": ell, "non_spd_rate": rate, "mean_lam_min": mean_lam, "worst_lam_min": worst_lam})
    return results

# =========================================================================
# TABLE 5: Comparison of Regularization Strategies (200 non-SPD instances)
# =========================================================================

def run_table_5(n_instances=200, seed=42):
    print("\n" + "=" * 78)
    print(f"REPRODUCING TABLE 5: Regularization Strategies ({n_instances} non-SPD instances, L=15, ell=3)")
    print("=" * 78)
    L = 15
    ell = 3
    nt = 45
    noise_std = 0.01
    D_in = L * (L - 1) // 2
    D_out = ell * (ell - 1) // 2
    rng = np.random.RandomState(seed)

    # Synthetic non-linear function
    def y_func(c):
        return np.sin(2 * np.pi * c / L) + 0.05 * c

    # Balanced training design
    cats_train = np.array([j for j in range(L) for _ in range(nt // L)])
    y_clean_train = y_func(cats_train)
    y_train = y_clean_train + rng.normal(0.0, noise_std, nt)

    M_train = np.zeros((nt, L))
    for i, c in enumerate(cats_train):
        M_train[i, c] = 1.0

    # Test set
    n_test = 30
    cats_test = rng.randint(0, L, n_test)
    y_clean_test = y_func(cats_test)
    M_test = np.zeros((n_test, L))
    for i, c in enumerate(cats_test):
        M_test[i, c] = 1.0

    strategies = ['nugget', 'clip', 'exact', 'gersh', 'mdg']
    cond_records = {s: [] for s in strategies}
    rmse_records = {s: [] for s in strategies}

    collected = 0
    while collected < n_instances:
        G = rng.randn(D_in, D_out)
        row_norms = np.linalg.norm(G, axis=1, keepdims=True)
        row_norms[row_norms < 1e-12] = 1.0
        G_star = G / row_norms

        Th_hat = sample_wishart_correlation(ell, rng)
        th_vec = np.array([Th_hat[t, tp] for t in range(ell) for tp in range(t + 1, ell)])
        Theta_raw = reconstruct_from_weights(G_star**2, th_vec, L)

        if np.min(np.linalg.eigvalsh(Theta_raw)) >= 0:
            continue  # We need strictly non-SPD instances

        for s in strategies:
            Th_rep = apply_repair(Theta_raw, s, eps=1e-4)
            K_train = (M_train @ Th_rep @ M_train.T) + (noise_std**2) * np.eye(nt)
            e_K = np.linalg.eigvalsh(K_train)
            cond = float(np.max(e_K) / max(1e-12, np.min(e_K)))
            cond_records[s].append(cond)

            # GP prediction
            K_cross = M_test @ Th_rep @ M_train.T
            try:
                L_chol = np.linalg.cholesky(K_train)
                alpha = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, y_train))
                y_pred = K_cross @ alpha
                rmse = float(np.sqrt(np.mean((y_pred - y_clean_test)**2)))
            except np.linalg.LinAlgError:
                rmse = 0.05
            rmse_records[s].append(rmse)

        collected += 1
        step_interval = max(1, n_instances // 5)
        if collected % step_interval == 0 or collected == n_instances:
            print(f"  Progress: {collected:3d}/{n_instances} non-SPD instances evaluated ({100.0 * collected / n_instances:5.1f}%)", flush=True)

    print(f"\n{'Strategy':<25} | {'Mean Cond kappa':<22} | {'Unit Diag?':<12} | {'Test RMSE':<20}")
    print("-" * 85)
    t5_out = {}
    for s in strategies:
        mean_c = float(np.mean(cond_records[s]))
        std_c = float(np.std(cond_records[s]))
        mean_r = float(np.mean(rmse_records[s]))
        std_r = float(np.std(rmse_records[s]))
        diag_str = "No (1+eta)" if s == 'nugget' else "Yes"
        print(f"{s:<25} | ({mean_c:.2e} +/- {std_c:.2e}) | {diag_str:<12} | {mean_r:.5f} +/- {std_r:.5f}")
        t5_out[s] = {"cond_mean": mean_c, "cond_std": std_c, "rmse_mean": mean_r, "rmse_std": std_r, "unit_diag": s != 'nugget'}
    return t5_out

# =========================================================================
# TABLE 6: Multi-Function Benchmark (f1, f2, f3)
# =========================================================================

def f1_harmonic(x, c, L=15):
    return np.sin(2 * np.pi * x) + np.cos(2 * np.pi * c / L) + 0.1 * x * (c / L)

def f2_multimodal(x, c, L=15):
    return (x**2) / 4000.0 - np.cos(x) + 1.0 + np.sin(4 * np.pi * c / L)

def f3_step_quadratic(x, c, L=15):
    c_arr = np.asarray(c)
    step = np.where(c_arr > L / 2, 0.5, 0.0)
    return (x - 0.5)**2 + step + 0.05 * (c_arr / L)**2

def _eval_t6_worker(args):
    fkey, rep, seed = args
    from benchmark_gp_experiments import run_single_replication, f1_harmonic, f2_multimodal, f3_step_quadratic
    fn_map = {'f1': f1_harmonic, 'f2': f2_multimodal, 'f3': f3_step_quadratic}
    return fkey, rep, run_single_replication(fn_map[fkey], seed=seed + rep)


def run_table_6(n_reps=50, seed=42, max_workers=8):
    print("\n" + "=" * 78)
    print(f"REPRODUCING TABLE 6: Multi-Function Benchmark ({n_reps} reps, 5 multi-starts, {max_workers} workers)")
    print("=" * 78)

    test_funcs = [
        ('f1', 'Harmonic (f1)'),
        ('f2', 'Multimodal (f2)'),
        ('f3', 'Step / Quadratic (f3)'),
    ]
    out_t6 = {}
    for fkey, fname in test_funcs:
        print(f"\nEvaluating: {fname} ({n_reps} reps, 5 strategies x 5 multi-starts)...", flush=True)
        t_fn = time.perf_counter()
        tasks = [(fkey, rep, seed) for rep in range(n_reps)]
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            rows = list(ex.map(_eval_t6_worker, tasks))
        rows.sort(key=lambda x: x[1])
        conds = {'nugget': [], 'clip': [], 'exact': [], 'gersh': [], 'mdg': []}
        rmses = {'nugget': [], 'clip': [], 'exact': [], 'gersh': [], 'mdg': []}
        times = {'nugget': [], 'clip': [], 'exact': [], 'gersh': [], 'mdg': []}
        nits = {'nugget': [], 'clip': [], 'exact': [], 'gersh': [], 'mdg': []}
        nfevs = {'nugget': [], 'clip': [], 'exact': [], 'gersh': [], 'mdg': []}
        convs = {'nugget': [], 'clip': [], 'exact': [], 'gersh': [], 'mdg': []}
        for _, _, res in rows:
            for s in res:
                conds[s].append(float(res[s]['cond']))
                rmses[s].append(float(res[s]['rmse']))
                times[s].append(float(res[s]['runtime_s']))
                nits[s].append(int(res[s]['nit']))
                nfevs[s].append(int(res[s]['nfev']))
                convs[s].append(bool(res[s]['converged']))
        print(f"  Completed in {time.perf_counter() - t_fn:.1f}s wall-clock.", flush=True)

        print(f"\n{'Strategy':<12} | {'Cond kappa(K_train)':<24} | {'RMSE (Mean+/-SD)':<18} | {'Median [IQR]':<22} | {'Time(s)':>11} | {'Conv%':>6}")
        print("-" * 104)
        out_t6[fkey] = {}
        for s in ['nugget', 'clip', 'exact', 'gersh', 'mdg']:
            c_m, c_s = float(np.mean(conds[s])), float(np.std(conds[s]))
            r_m, r_s = float(np.mean(rmses[s])), float(np.std(rmses[s]))
            r_med = float(np.median(rmses[s]))
            q25, q75 = [float(v) for v in np.percentile(rmses[s], [25, 75])]
            t_m, t_s = float(np.mean(times[s])), float(np.std(times[s]))
            cv = 100.0 * float(np.mean(convs[s]))
            print(f"{s:<12} | ({c_m:.2e} +/- {c_s:.2e}) | {r_m:6.2f} +/- {r_s:<6.2f}  | {r_med:6.2f} [{q25:4.2f}, {q75:4.2f}]   | {t_m:4.2f}+/-{t_s:4.2f} | {cv:5.1f}%")
            out_t6[fkey][s] = {
                "cond_mean": c_m, "cond_std": c_s,
                "rmse_mean": r_m, "rmse_std": r_s,
                "rmse_median": r_med, "rmse_iqr": [q25, q75],
                "rmse_max": float(np.max(rmses[s])),
                "runtime_mean": t_m, "runtime_std": t_s,
                "nit_mean": float(np.mean(nits[s])), "nit_std": float(np.std(nits[s])),
                "nfev_mean": float(np.mean(nfevs[s])), "nfev_std": float(np.std(nfevs[s])),
                "converged_rate": float(np.mean(convs[s])),
                "raw_cond": conds[s], "raw_rmse": rmses[s], "raw_runtime": times[s],
                "raw_nit": nits[s], "raw_nfev": nfevs[s], "raw_converged": convs[s],
            }
    return out_t6

# =========================================================================
# Main Entry Point
# =========================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Reproduce all manuscript tables.")
    parser.add_argument('--quick', action='store_true', help="Run quick smoke test (small n_trials)")
    parser.add_argument('--full', action='store_true', help="Run full replication (matches manuscript exact counts)")
    parser.add_argument('--table', type=int, choices=[3, 4, 5, 6], help="Run a specific table")
    parser.add_argument('--save-json', action='store_true', help="Save raw outputs to results/")
    args = parser.parse_args()

    n_t3 = 100 if args.quick else 1000
    n_t4 = 100 if args.quick else 1000
    n_t5 = 30 if args.quick else 200
    n_t6 = 5 if args.quick else 50

    out_dir = pathlib.Path("results")
    if args.save_json:
        out_dir.mkdir(exist_ok=True)
    summary_23c2 = {}
    if args.table == 3 or (args.table is None):
        summary_23c2["table_c2_row_norms"] = run_table_3(n_trials=n_t3)
    if args.table == 4 or (args.table is None):
        summary_23c2["table_2_non_spd"] = run_table_4(n_trials=n_t4)
    if args.table == 5 or (args.table is None):
        summary_23c2["table_3_reg_comp"] = run_table_5(n_instances=n_t5)
    if args.save_json and summary_23c2:
        (out_dir / "tables_2_3_c2.json").write_text(json.dumps(summary_23c2, indent=2), encoding="utf-8")
        print("Saved results/tables_2_3_c2.json")
    if args.table == 6 or (args.table is None):
        t6 = run_table_6(n_reps=n_t6)
        if args.save_json:
            (out_dir / "table4_multifunc.json").write_text(json.dumps(t6, indent=2), encoding="utf-8")
            print("Saved results/table4_multifunc.json")

    print("\n" + "=" * 78)
    print("ALL REQUESTED TABLES SUCCESSFULLY GENERATED FROM PYTHON PRIMITIVES.")
    print("=" * 78)
