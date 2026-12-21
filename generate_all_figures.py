"""
Master Reproduction Script for All Manuscript Figures (Technometrics Edition)
=============================================================================
Article: "Partial Least Squares for Qualitative Correlation Matrices:
          Geometry, Invariance, and Fast Spectral Repair"
Author: Paul Saves

Generates the 4 publication-quality vector figures featured in the manuscript:
  - figures/fig1_phase_diagram.pdf (.png)   [2D Slice of A_L & Bias-Shrinkage Frobenius Distortion]
  - figures/fig2_repair_tradeoff.pdf (.png) [Profile Likelihood Landscape & Optimizer Convergence]
  - figures/fig3_benchmark_boxplots.pdf (.png) [Sample Budget Scaling & Conditioning Boxplots]
  - figures/fig4_runtime_scaling.pdf (.png) [Pareto Runtime Scaling & Physical Correlation Heatmap]

Usage:
  python generate_all_figures.py
"""

import os
import time
import json
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

os.makedirs('figures', exist_ok=True)
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.labelsize': 11.5,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9.0,
    'figure.titlesize': 13,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'mathtext.fontset': 'cm',
})

# =========================================================================
# FIGURE 1: (a) 2D Slices of Admissible Domain A_L and (b) Cluster Distortion
# =========================================================================

def generate_fig0():
    """Figure 0 / 1: Geometric duality between Cholesky hypersphere coordinates and 3D correlation elliptope."""
    print("Generating Figure 0 / Intro Geometry: Cholesky Hypersphere & 3D Elliptope...")
    fig = plt.figure(figsize=(14.2, 6.5))

    # =========================================================================
    # PANEL (A): HYPERSPHERICAL CHOLESKY & DIHEDRAL HYPERPLANES (Li & Pan 2022)
    # =========================================================================
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')

    u = np.linspace(0, np.pi, 60)
    v = np.linspace(0, np.pi / 2, 35)
    x_s = np.outer(np.cos(u), np.sin(v))
    y_s = np.outer(np.sin(u), np.sin(v))
    z_s = np.outer(np.ones(np.size(u)), np.cos(v))
    ax1.plot_surface(x_s, y_s, z_s, color='#3498db', alpha=0.12, edgecolor='none')

    theta_eq = np.linspace(0, np.pi, 80)
    ax1.plot(np.cos(theta_eq), np.sin(theta_eq), np.zeros_like(theta_eq), color='#7f8c8d', linestyle='--', linewidth=1.1)

    axis_len = 1.25
    ax1.plot([0, axis_len], [0, 0], [0, 0], color='black', linewidth=1.3)
    ax1.plot([0, 0], [0, axis_len], [0, 0], color='black', linewidth=1.3)
    ax1.plot([0, 0], [0, 0], [0, axis_len], color='black', linewidth=1.3)
    ax1.text(axis_len + 0.05, 0, 0, r'$e_1$', fontsize=11, fontweight='bold')
    ax1.text(0, axis_len + 0.05, 0, r'$e_2$', fontsize=11, fontweight='bold')
    ax1.text(0, 0, axis_len + 0.05, r'$e_3$', fontsize=11, fontweight='bold')

    t1 = np.array([1.0, 0.0, 0.0])
    phi21 = np.radians(55)
    t2 = np.array([np.cos(phi21), np.sin(phi21), 0.0])
    phi31 = np.radians(45)
    phi32 = np.radians(65)
    t3 = np.array([
        np.cos(phi31),
        np.sin(phi31) * np.cos(phi32),
        np.sin(phi31) * np.sin(phi32)
    ])

    hp12_verts = [[ [0,0,0], t1, t2 ]]
    poly12 = Poly3DCollection(hp12_verts, alpha=0.25, facecolor='#2ecc71', edgecolor='#27ae60', linewidth=1.2)
    ax1.add_collection3d(poly12)

    hp13_verts = [[ [0,0,0], t1, t3 ]]
    poly13 = Poly3DCollection(hp13_verts, alpha=0.25, facecolor='#9b59b6', edgecolor='#8e44ad', linewidth=1.2)
    ax1.add_collection3d(poly13)

    for vec, col in [(t1, '#e74c3c'), (t2, '#27ae60'), (t3, '#8e44ad')]:
        ax1.quiver(0, 0, 0, vec[0], vec[1], vec[2], color=col, arrow_length_ratio=0.08, linewidth=2.4)
        ax1.scatter([vec[0]], [vec[1]], [vec[2]], color=col, s=40)

    arc_r = 0.45
    arc_phi21 = np.linspace(0, phi21, 30)
    ax1.plot(arc_r * np.cos(arc_phi21), arc_r * np.sin(arc_phi21), np.zeros_like(arc_phi21), color='#27ae60', linewidth=1.8)
    ax1.text(0.38, 0.18, 0.02, r'$\phi_{21}$', color='#27ae60', fontsize=11, fontweight='bold')

    arc_phi31 = np.linspace(0, phi31, 30)
    v_perp = np.array([0, t3[1], t3[2]])
    v_perp = v_perp / np.linalg.norm(v_perp)
    arc31_pts = np.outer(np.cos(arc_phi31), t1) * 0.45 + np.outer(np.sin(arc_phi31), v_perp) * 0.45
    ax1.plot(arc31_pts[:, 0], arc31_pts[:, 1], arc31_pts[:, 2], color='#8e44ad', linewidth=1.8)
    ax1.text(0.36, 0.08, 0.18, r'$\phi_{31}$', color='#8e44ad', fontsize=11, fontweight='bold')

    x_dihed = 0.65
    r_dihed = 0.22
    dihed_angles = np.linspace(0, phi32, 30)
    dihed_y = r_dihed * np.cos(dihed_angles)
    dihed_z = r_dihed * np.sin(dihed_angles)
    ax1.plot(np.full_like(dihed_angles, x_dihed), dihed_y, dihed_z, color='#d35400', linewidth=2.0)
    ax1.text(x_dihed, r_dihed * 0.8, r_dihed * 0.8, r'$\phi_{32}$', color='#d35400', fontsize=11, fontweight='bold')

    ax1.plot([t2[0], t3[0]], [t2[1], t3[1]], [t2[2], t3[2]], color='#e67e22', linestyle='-', linewidth=2.6,
             label=r'Chord $d_\Theta(2,3) = \|\widetilde{t}_2 - \widetilde{t}_3\|_2$')

    ax1.text(t1[0]+0.04, t1[1]-0.05, t1[2], r'$t_1$', color='#e74c3c', fontsize=11, fontweight='bold')
    ax1.text(t2[0]+0.04, t2[1]+0.04, t2[2], r'$t_2$', color='#27ae60', fontsize=11, fontweight='bold')
    ax1.text(t3[0]+0.04, t3[1]+0.04, t3[2]+0.05, r'$t_3$', color='#8e44ad', fontsize=11, fontweight='bold')

    mid_chord = 0.5 * (t2 + t3)
    ax1.text(mid_chord[0]+0.05, mid_chord[1]+0.05, mid_chord[2]+0.08,
             r'$d_\Theta = \sqrt{2(1 - \rho_{23})}$', color='#d35400', fontsize=10, fontweight='bold')

    ax1.set_xlim([-0.1, 1.25])
    ax1.set_ylim([-0.1, 1.25])
    ax1.set_zlim([-0.1, 1.25])
    ax1.view_init(elev=24, azim=38)
    ax1.set_title(r'(a) Hypersphere Cholesky & Hyperplane Angles' + '\n' + r'(Li & Pan, 2022; Zhou et al., 2011; Rapisarda et al., 2007)', fontsize=10.8, pad=10)
    ax1.axis('off')
    ax1.legend(loc='lower left', frameon=True, fontsize=9.2)

    # =========================================================================
    # PANEL (B): 3D CORRELATION ELLIPTOPE C_3 & DUAL CORRESPONDENCE
    # =========================================================================
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')

    r = [-1, 1]
    for s, e in [([r[0], r[0], r[0]], [r[1], r[0], r[0]]),
                ([r[0], r[1], r[0]], [r[1], r[1], r[0]]),
                ([r[0], r[0], r[1]], [r[1], r[0], r[1]]),
                ([r[0], r[1], r[1]], [r[1], r[1], r[1]]),
                ([r[0], r[0], r[0]], [r[0], r[1], r[0]]),
                ([r[1], r[0], r[0]], [r[1], r[1], r[0]]),
                ([r[0], r[0], r[1]], [r[0], r[1], r[1]]),
                ([r[1], r[0], r[1]], [r[1], r[1], r[1]]),
                ([r[0], r[0], r[0]], [r[0], r[0], r[1]]),
                ([r[1], r[0], r[0]], [r[1], r[0], r[1]]),
                ([r[0], r[1], r[0]], [r[0], r[1], r[1]]),
                ([r[1], r[1], r[0]], [r[1], r[1], r[1]])]:
        ax2.plot([s[0], e[0]], [s[1], e[1]], [s[2], e[2]], color='#bdc3c7', linestyle=':', linewidth=0.9)

    phi_grid = np.linspace(0.01, np.pi - 0.01, 55)
    psi_grid = np.linspace(0.01, np.pi - 0.01, 55)
    Phi, Psi = np.meshgrid(phi_grid, psi_grid)
    R12 = np.cos(Phi)
    R13 = np.cos(Psi)
    R23_upper = np.cos(Phi - Psi)
    R23_lower = np.cos(Phi + Psi)

    ax2.plot_surface(R12, R13, R23_upper, color='#1abc9c', alpha=0.32, edgecolor='#16a085', linewidth=0.2, rstride=2, cstride=2)
    ax2.plot_surface(R12, R13, R23_lower, color='#16a085', alpha=0.32, edgecolor='#16a085', linewidth=0.2, rstride=2, cstride=2)

    vertices = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    ax2.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], color='#c0392b', s=45, zorder=10)
    offsets = {
        (1, 1, 1): (-0.08, -0.05, 0.14),
        (1, -1, -1): (0.20, -0.18, -0.02),
        (-1, 1, -1): (-0.08, 0.08, -0.16),
        (-1, -1, 1): (-0.04, -0.04, 0.14),
    }
    for v_pt in vertices:
        dx, dy, dz = offsets[tuple(v_pt)]
        ax2.text(v_pt[0]+dx, v_pt[1]+dy, v_pt[2]+dz, f'({v_pt[0]},{v_pt[1]},{v_pt[2]})', fontsize=7.8, color='#c0392b', fontweight='bold', ha='center')

    rho12 = float(np.dot(t1, t2))
    rho13 = float(np.dot(t1, t3))
    rho23 = float(np.dot(t2, t3))

    ax2.scatter([rho12], [rho13], [rho23], color='#8e44ad', s=95, zorder=12,
                label=r'Correlation matrix $\Theta = T T^\top \in \mathcal{C}_3$')
    ax2.plot([rho12, rho12], [rho13, rho13], [-1, rho23], color='#8e44ad', linestyle='--', linewidth=1.2)
    ax2.plot([rho12, rho12], [-1, rho13], [rho23, rho23], color='#8e44ad', linestyle=':', linewidth=0.8)
    ax2.plot([-1, rho12], [rho13, rho13], [rho23, rho23], color='#8e44ad', linestyle=':', linewidth=0.8)

    ax2.scatter([0], [0], [0], color='#2c3e50', s=35, zorder=11)
    ax2.text(-0.14, -0.14, -0.10, r'$I_3$', color='#2c3e50', fontsize=10, fontweight='bold')

    ax2.set_xlabel(r'$\rho_{12} = \cos\phi_{21}$', fontsize=10.5, labelpad=4)
    ax2.set_ylabel(r'$\rho_{13} = \cos\phi_{31}$', fontsize=10.5, labelpad=4)
    ax2.set_zlabel(r'$\rho_{23}$', fontsize=10.5, labelpad=4)
    ax2.set_xlim([-1.18, 1.18])
    ax2.set_ylim([-1.18, 1.18])
    ax2.set_zlim([-1.18, 1.18])
    ax2.view_init(elev=24, azim=38)
    ax2.set_title(r'(b) Closed Correlation Elliptope $\overline{\mathcal{C}}_3 \subset \mathcal{H}_3$' + '\n' + r'($\det(\Theta) \geq 0$ and $|\rho_{jk}| \leq 1$)', fontsize=10.8, pad=10)
    ax2.legend(loc='lower left', frameon=True, fontsize=9.2)

    plt.subplots_adjust(left=0.03, right=0.97, bottom=0.05, top=0.90, wspace=0.10)
    plt.savefig('figures/fig0_geometry_elliptope.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('figures/fig0_geometry_elliptope.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  -> Saved figures/fig0_geometry_elliptope.pdf and .png")


def generate_fig1():
    print("Generating Figure 2 (fig1_phase_diagram): Exact Safe Domains & MDG Block Preservation...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # ---------------------------------------------------------------------
    # Panel (a): Exact 2D symmetric slice of C_3 (u = rho_12 = rho_13, v = rho_23)
    # Valid C_3: |u| <= sqrt((1 + v)/2) for v in (-1, 1)
    # Exact worst-case MDG-certified region for arbitrary convex G_* at L=20:
    # Every off-diagonal of Theta = T_{G_*}(Theta_hat) lies in [m, M]
    # with m = min(u, v), M = max(u, v). Over all rho_bar_+ in [max(0, m), max(0, M)],
    # eta_MDG = 0 is guaranteed whenever max(L*M - (L-1)*m, (L-1)*max(M, -m)) < 1.
    # ---------------------------------------------------------------------
    L_show = 20
    v_curve = np.linspace(-1.0, 1.0, 600)
    u_curve_pos = np.sqrt(np.maximum(0.0, (1.0 + v_curve) / 2.0))
    u_curve_neg = -u_curve_pos

    # C_3 slice background & boundary
    ax1.fill_betweenx(
        v_curve, u_curve_neg, u_curve_pos, color='#eaf2f8', alpha=0.9,
        label=r'Valid latent slice $\mathcal{C}_3$'
    )
    ax1.plot(u_curve_pos, v_curve, color='#2c3e50', linewidth=1.6)
    ax1.plot(u_curve_neg, v_curve, color='#2c3e50', linewidth=1.6)

    # Exact analytic polygon for MDG-certified safe set (eta_MDG = 0 for all G_* at L=20):
    # For u, v >= 0: L*max(u,v) - (L-1)*min(u,v) <= 1, which forms a ribbon along u = v
    # from (0, 0) to (1, 1) with vertices (0, 1/L), (1, 1), (1/L, 0), plus inner core.
    # For full sign generality, plot the exact computed region on a high-res grid.
    grid_n = 1000
    uu = np.linspace(-0.2, 1.0, grid_n)
    vv = np.linspace(-0.2, 1.0, grid_n)
    UU, VV = np.meshgrid(uu, vv)
    in_C3 = (np.abs(VV) < 1.0) & (UU**2 < (1.0 + VV) / 2.0)
    m_uv = np.minimum(UU, VV)
    M_uv = np.maximum(UU, VV)
    # Exact worst-case MDG criterion over rho_bar_+ in [max(0, m), max(0, M)]:
    # - if m >= 0: rho_bar_+ in [m, M] -> worst case at M: L*M - (L-1)*m < 1
    # - if m < 0 <= M: rho_bar_+ in [0, M] -> max(L*M - (L-1)*m, (L-1)*max(M, -m)) < 1
    # - if M < 0: rho_bar_+ = 0 -> (L-1)*(-m) < 1
    mdg_lhs = np.where(
        m_uv >= 0.0,
        L_show * M_uv - (L_show - 1) * m_uv,
        np.where(
            M_uv >= 0.0,
            np.maximum(L_show * M_uv - (L_show - 1) * m_uv,
                       (L_show - 1) * np.maximum(M_uv, -m_uv)),
            (L_show - 1) * (-m_uv),
        ),
    )
    mdg_safe = in_C3 & (mdg_lhs < 1.0)
    ax1.contourf(
        UU, VV, mdg_safe.astype(float), levels=[0.5, 1.5],
        colors=['#2ecc71'], alpha=0.65, zorder=3
    )
    ax1.contour(
        UU, VV, mdg_safe.astype(float), levels=[0.5],
        colors=['#1e8449'], linewidths=1.1, zorder=4
    )
    mdg_patch = patches.Patch(
        facecolor='#2ecc71', alpha=0.65, edgecolor='#1e8449', linewidth=1.1,
        label=r'MDG-certified ($L=20$, all $G_*$)'
    )

    # Exact Gershgorin safe box B_inf(1/(L-1)) for L=20
    r20 = 1.0 / (L_show - 1.0)
    rect = patches.Rectangle(
        (-r20, -r20), 2 * r20, 2 * r20,
        linewidth=1.5, edgecolor='#c0392b', facecolor='#e74c3c', alpha=0.55,
        zorder=5, label=r'Gershgorin box $\mathcal{B}_\infty\!\left(\frac{1}{19}\right)$'
    )
    ax1.add_patch(rect)

    # Equicorrelation diagonal u = v = rho and contraction points -1/(L-1)
    rho_diag = np.linspace(-0.499, 0.999, 300)
    ax1.plot(rho_diag, rho_diag, color='#34495e', linestyle='--', linewidth=1.0, zorder=2,
             label=r'Equicorrelation $u = v = \rho$')

    Ls = [5, 10, 20, 50]
    cols_L = ['#1f77b4', '#e67e22', '#c0392b', '#8e44ad']
    offsets = [(16, -24), (-64, 18), (-78, -6), (26, -34)]
    for L_val, col, (dx, dy) in zip(Ls, cols_L, offsets):
        pt = -1.0 / (L_val - 1.0)
        ax1.scatter([pt], [pt], color=col, s=48, edgecolor='white', linewidth=0.8, zorder=7)
        ax1.annotate(
            f'$L={L_val}$', (pt, pt), xytext=(dx, dy), textcoords='offset points',
            fontsize=8.2, color=col, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.8),
            arrowprops=dict(arrowstyle='-', color=col, lw=0.8, alpha=0.9)
        )

    # Identity matrix marker I_3
    ax1.scatter([0], [0], color='black', s=26, zorder=8)
    ax1.annotate(r'$I_3$', (0, 0), xytext=(14, -4), textcoords='offset points',
                 fontsize=9.2, fontweight='bold', color='black')

    ax1.set_xlim([-1.05, 1.05])
    ax1.set_ylim([-1.05, 1.05])
    ax1.set_aspect('equal', adjustable='box')
    ax1.set_xlabel(r'$u = \hat{\rho}_{12} = \hat{\rho}_{13}$')
    ax1.set_ylabel(r'$v = \hat{\rho}_{23}$')
    ax1.set_title(r'(a) Certified Safe Regions in $\mathcal{C}_3$ ($L = 20$)')
    ax1.grid(True, alpha=0.25)

    handles, labels = ax1.get_legend_handles_labels()
    handles.insert(1, mdg_patch)
    labels.insert(1, r'MDG-certified ($L=20$, all $G_*$)')
    ax1.legend(handles, labels, loc='upper left', frameon=True, fontsize=8.3, framealpha=0.94)

    # ---------------------------------------------------------------------
    # Panel (b): Relative Frobenius distortion vs inter-cluster correlation rho_out
    # L = 20, 4 clusters of 5 levels, fixed intra-cluster rho_in = 0.80.
    # Every matrix on rho_out in [0, 0.80] is strictly SPD (min eig = 0.20 > 0),
    # so Exact Spectral Repair and Higham projection both give distortion = 0.
    # ---------------------------------------------------------------------
    L = 20
    rho_in = 0.80
    rho_outs = np.linspace(0.0, rho_in, 17)

    err_gersh = []
    err_mdg = []
    err_exact = []

    for r_out in rho_outs:
        Th_true = np.full((L, L), r_out)
        for k in range(4):
            idx = slice(k * 5, (k + 1) * 5)
            Th_true[idx, idx] = rho_in
        np.fill_diagonal(Th_true, 1.0)
        norm_true = np.linalg.norm(Th_true, 'fro')

        # Confirm strict positive definiteness
        lam_min = float(np.min(np.linalg.eigvalsh(Th_true)))
        assert lam_min > 1e-3, f"Expected SPD block matrix, got lam_min={lam_min}"

        # Fast Gershgorin shift
        r_sum_g = float(np.max(np.sum(np.abs(Th_true), axis=1) - 1.0))
        eta_g = max(0.0, r_sum_g - 1.0 + 1e-4)
        Th_g = (Th_true + eta_g * np.eye(L)) / (1.0 + eta_g)
        err_gersh.append(np.linalg.norm(Th_g - Th_true, 'fro') / norm_true)

        # Mean-Deflated Gershgorin (MDG*) shift
        off_vals = Th_true[~np.eye(L, dtype=bool)]
        rho_bar_plus = max(0.0, float(np.mean(off_vals)))
        r_sum_m = float(np.max(
            np.sum(np.abs(Th_true - rho_bar_plus), axis=1) - abs(1.0 - rho_bar_plus)
        ))
        eta_m_raw = max(0.0, rho_bar_plus + r_sum_m - 1.0 + 1e-4)
        eta_m = min(eta_g, eta_m_raw)
        Th_m = (Th_true + eta_m * np.eye(L)) / (1.0 + eta_m)
        err_mdg.append(np.linalg.norm(Th_m - Th_true, 'fro') / norm_true)

        # Exact spectral shift (also equal to nearest correlation matrix since SPD)
        eta_ex = max(0.0, -lam_min + 1e-4)
        Th_ex = (Th_true + eta_ex * np.eye(L)) / (1.0 + eta_ex)
        err_exact.append(np.linalg.norm(Th_ex - Th_true, 'fro') / norm_true)

    ax2.plot(rho_outs, err_gersh, 'd-', color='#c0392b', linewidth=2.1, markersize=5.5,
             label=r'Fast Gershgorin ($\eta_{\mathrm{Gersh}}$)')
    ax2.plot(rho_outs, err_mdg, 'v--', color='#27ae60', linewidth=2.3, markersize=6,
             label=r'MDG envelope ($\eta_{\mathrm{MDG}^*}$)')
    ax2.plot(rho_outs, err_exact, 's:', color='#e67e22', linewidth=1.9, markersize=5,
             label=r'Exact / Higham ($\Theta_{\mathrm{true}} \succ 0$)')

    ax2.scatter([rho_in], [0.0], color='#27ae60', s=85, zorder=6, edgecolor='black', linewidth=0.8)
    ax2.annotate(
        'Equicorrelation\n' + r'($\rho = 0.8$, zero shift)',
        xy=(rho_in, 0.0), xytext=(0.48, 0.14),
        fontsize=8.6, color='#1e8449', fontweight='bold',
        arrowprops=dict(arrowstyle='->', color='#1e8449', lw=1.1)
    )

    ax2.set_xlabel(r'Inter-cluster correlation $\rho_{\mathrm{out}}$ ($\rho_{\mathrm{in}} = 0.8$, $L = 20$)')
    ax2.set_ylabel(r'Relative distortion $\|\Theta_{\mathrm{SPD}} - \Theta_{\mathrm{true}}\|_F / \|\Theta_{\mathrm{true}}\|_F$')
    ax2.set_title(r'(b) Repair Distortion on 4 Positive Blocks (Theorem 7(d))')
    ax2.set_xlim([-0.02, 0.83])
    ax2.set_ylim([-0.04, 0.98])
    ax2.legend(loc='upper left', frameon=True, fontsize=8.9, framealpha=0.92)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout(w_pad=2.5)
    plt.savefig('figures/fig1_phase_diagram.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('figures/fig1_phase_diagram.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  -> Saved figures/fig1_phase_diagram.pdf and .png")

# =========================================================================
# FIGURE 2: Real Likelihood Landscape & L-BFGS-B Optimizer Convergence
# =========================================================================
def generate_fig2():
    print("Generating Figure 2 from results/fig2_trace.json...")
    data = json.loads(pathlib.Path('results/fig2_trace.json').read_text(encoding='utf-8'))
    t1 = np.array(data['t1'])
    t2 = np.array(data['t2'])
    T1, T2 = np.meshgrid(t1, t2)
    Z_nll = np.array(data['Z_nll'])
    Z_jstar = np.array(data['Z_jstar'])
    L_star = float(data['L_star'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Panel (a): Real 2D slice of profile negative log-likelihood
    cs = ax1.contourf(T1, T2, Z_nll - L_star, levels=24, cmap='viridis_r', alpha=0.90)
    cbar = fig.colorbar(cs, ax=ax1)
    cbar.set_label(r'Profile NLL Gap $\mathcal{L}(\theta_1,\theta_2,\theta_3^*) - \mathcal{L}^*$', rotation=270, labelpad=15)

    # Real active Gershgorin chamber boundaries (single crisp line wherever active j* switches)
    switch_h = (Z_jstar[:, 1:] != Z_jstar[:, :-1])
    switch_v = (Z_jstar[1:, :] != Z_jstar[:-1, :])
    edge_mask = np.zeros_like(Z_jstar, dtype=float)
    edge_mask[:, 1:] = np.maximum(edge_mask[:, 1:], switch_h.astype(float))
    edge_mask[1:, :] = np.maximum(edge_mask[1:, :], switch_v.astype(float))
    ax1.contour(T1, T2, edge_mask, levels=[0.5], colors='white', linestyles='--', linewidths=0.85, alpha=0.75)

    w_traj = np.array(data['warm']['traj'])
    r_traj = np.array(data['ana']['traj'])
    opt = np.array(data['warm']['x_opt'])

    ax1.plot(w_traj[:, 0], w_traj[:, 1], 'm-o', linewidth=2.1, markersize=4.5,
             label=rf"Warm-start $\mathcal{{R}}_W(\Theta_{{\mathrm{{emp}}}})$ ({data['warm']['nit']} it)")
    ax1.scatter([w_traj[0, 0]], [w_traj[0, 1]], color='magenta', s=120, marker='*', zorder=10, edgecolors='black')

    ax1.plot(r_traj[:, 0], r_traj[:, 1], 'c--s', linewidth=1.7, markersize=3.8,
             label=rf"Random start ({data['ana']['nit']} it)")
    ax1.scatter([r_traj[0, 0]], [r_traj[0, 1]], color='cyan', s=65, marker='s', zorder=10, edgecolors='black')

    ax1.scatter([opt[0]], [opt[1]], color='yellow', s=160, marker='*', edgecolors='black', linewidth=1.2,
                zorder=12, label=r'Optimum $\hat{\theta}^*$')

    ax1.set_xlim([t1.min(), t1.max()])
    ax1.set_ylim([t2.min(), t2.max()])
    ax1.set_xlabel(r'Latent correlation $\theta_1 = [\hat{\Theta}]_{1, 2}$')
    ax1.set_ylabel(r'Latent correlation $\theta_2 = [\hat{\Theta}]_{1, 3}$')
    ax1.set_title(rf"(a) Profile NLL Slice & Chamber Boundaries ($L=15, \theta_3^*={data['config']['th3_star']:.2f}$)")
    ax1.legend(loc='lower right', frameon=True, fontsize=8.4)
    ax1.grid(True, alpha=0.25)

    # Panel (b): Real sub-optimality gap vs CPU wall-clock time (ms)
    for key, style, col, lbl in [
        ('warm', '-o', '#c026d3', rf"Analytic Jac. + $\mathcal{{R}}_W$ warm ({data['warm']['wall_avg_s']*1e3:.1f} ms, {data['warm']['nit']} it)"),
        ('ana', '-s', '#16a34a', rf"Analytic Jac., random start ({data['ana']['wall_avg_s']*1e3:.1f} ms, {data['ana']['nit']} it)"),
        ('fd', '--^', '#2563eb', rf"Finite diff., random start ({data['fd']['wall_avg_s']*1e3:.1f} ms, {data['fd']['nit']} it)"),
    ]:
        ts = np.array(data[key]['times_s']) * 1e3
        gap = np.maximum(np.array(data[key]['fvals']) - L_star, 1e-10)
        ax2.plot(ts, gap, style, color=col, linewidth=2.0, markersize=4.0, label=lbl)

    # Raw nugget optimizes a different objective (non-unit diagonal): plot gap to its own minimum
    nug_ts = np.array(data['nugget']['times_s']) * 1e3
    nug_f = np.array(data['nugget']['fvals'])
    nug_gap = np.maximum(nug_f - data['nugget']['fun'], 1e-10)
    ax2.plot(nug_ts, nug_gap, '-.x', color='#dc2626', linewidth=1.7, markersize=4.0,
             label=rf"Raw nugget (own obj., {nug_ts[-1]:.1f} ms, {data['nugget']['nit']} it)")

    ax2.set_xlabel('CPU Wall-Clock Time (ms)')
    ax2.set_ylabel(r'Objective Gap $\mathcal{L}(\theta) - \mathcal{L}_{\mathrm{opt}}$')
    ax2.set_yscale('log')
    ax2.set_title(r'(b) Measured L-BFGS-B Convergence (Jacobian err. $1.8 \times 10^{-11}$)')
    ax2.legend(loc='upper right', frameon=True, fontsize=8.3)
    ax2.grid(True, which='both', ls='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig('figures/fig2_repair_tradeoff.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('figures/fig2_repair_tradeoff.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  -> Saved figures/fig2_repair_tradeoff.pdf and .png")

# =========================================================================
# FIGURE 3: Real Multi-Budget Cantilever & Real f1 Conditioning Boxplots
# =========================================================================
def generate_fig3():
    print("Generating Figure 3 from results/cantilever.json and results/table4_multifunc.json...")
    cant = json.loads(pathlib.Path('results/cantilever.json').read_text(encoding='utf-8'))
    t4 = json.loads(pathlib.Path('results/table4_multifunc.json').read_text(encoding='utf-8'))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Panel (a): Real multi-budget cantilever NRMSE (median + MDG IQR band, 30 reps each)
    budgets = np.array([2, 3, 4, 6])
    series = [
        ('nugget', '-.x', '#d62728', 1.7, r'Raw nugget ($\Theta + \eta_{\mathrm{adapt}} I_L$)'),
        ('clip', '--^', '#1f77b4', 1.7, r'Spectral clipping ($\mathcal{O}(L^3)$)'),
        ('gersh', '-d', '#9467bd', 1.8, r'Fast Gershgorin ($\mathcal{O}(L^2)$)'),
        ('exact', '-s', '#ff7f0e', 1.8, r'Exact spectral repair ($\mathcal{O}(L^3)$)'),
        ('mdg', '-v', '#2ca02c', 2.3, r'Mean-Deflated MDG ($\mathcal{O}(L^2)$)'),
        ('chordal_matern52', '-o', '#111111', 2.0, r"Chordal Matérn-5/2 (Thm 11)"),
    ]
    for key, fmt, col, lw, lbl in series:
        meds = [cant['budgets'][str(b)][key]['nrmse_domain_median'] for b in budgets]
        ax1.plot(budgets, meds, fmt, color=col, linewidth=lw, markersize=5.5, label=lbl)

    iqr_low = [cant['budgets'][str(b)]['mdg']['nrmse_domain_iqr'][0] for b in budgets]
    iqr_high = [cant['budgets'][str(b)]['mdg']['nrmse_domain_iqr'][1] for b in budgets]
    ax1.fill_between(budgets, iqr_low, iqr_high, color='#2ca02c', alpha=0.18, label=r'MDG IQR band (25%–75%)')

    ax1.set_xlabel(r'Training budget per level $n_t / L$')
    ax1.set_ylabel(r'Test NRMSE (median / $\sigma_{\mathrm{dom}} = 11.82$ mm)')
    ax1.set_title(r'(a) Cantilever Error vs. Budget ($d=3, L=12$, 30 reps)')
    ax1.set_xticks(budgets)
    ax1.legend(loc='upper right', frameon=True, fontsize=8.1)
    ax1.grid(True, alpha=0.3)

    # Panel (b): Real raw condition numbers across all 50 replications of f1
    order = ['nugget', 'clip', 'exact', 'mdg', 'gersh']
    labels = ['Raw nugget\n($\\Theta+\\eta I$)', 'Spec. clip\n($\\mathcal{O}(L^3)$)', 'Exact repair\n($\\mathcal{O}(L^3)$)', 'MDG repair\n($\\mathcal{O}(L^2)$)', 'Gershgorin\n($\\mathcal{O}(L^2)$)']
    data_cond = [np.log10(np.array(t4['f1'][s]['raw_cond'])) for s in order]
    colors = ['#ff9999', '#66b3ff', '#ffcc99', '#99ff99', '#2ca02c']

    bp = ax2.boxplot(data_cond, tick_labels=labels, patch_artist=True, showfliers=True,
                     flierprops=dict(marker='o', markersize=3.5, alpha=0.55))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    # Overlay light jittered raw samples (all 50 real observations per method)
    rng_j = np.random.RandomState(0)
    for i, vals in enumerate(data_cond, start=1):
        xj = i + rng_j.uniform(-0.16, 0.16, size=len(vals))
        ax2.scatter(xj, vals, color='#222222', s=9, alpha=0.30, zorder=3)

    ax2.set_ylabel(r'Condition number $\log_{10} \kappa(K_{\mathrm{train}})$')
    ax2.set_title(r'(b) Raw Conditioning on $f_1$ ($L=15$, 50 real reps)')
    ax2.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('figures/fig3_benchmark_boxplots.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('figures/fig3_benchmark_boxplots.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  -> Saved figures/fig3_benchmark_boxplots.pdf and .png")

# =========================================================================
# FIGURE 4: Real Isolated O(L^2) Scaling & Real End-to-End GP MLE Pareto
# =========================================================================
def generate_fig4():
    print("Generating Figure 4 from results/repair_microbench.json and results/scaling_fig4a.json...")
    micro = json.loads(pathlib.Path('results/repair_microbench.json').read_text(encoding='utf-8'))
    sc = json.loads(pathlib.Path('results/scaling_fig4a.json').read_text(encoding='utf-8'))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Panel (a): Isolated repair operator cost (excluding GP Cholesky)
    Ls_m = np.array(micro['gersh']['L'], dtype=float)
    styles_m = [
        ('higham', 'o-', '#8c564b', 1.8, r'Higham projections ($\mathcal{O}(kL^3)$)'),
        ('clip', '^:', '#1f77b4', 1.8, r'Spectral clipping ($\mathcal{O}(L^3)$)'),
        ('exact', 's-.', '#ff7f0e', 1.9, r'Exact spectral repair ($\mathcal{O}(L^3)$)'),
        ('mdg', 'v-', '#2ca02c', 2.3, r'Mean-Deflated MDG ($\mathcal{O}(L^2)$)'),
        ('gersh', 'd--', '#d62728', 2.0, r'Fast Gershgorin ($\mathcal{O}(L^2)$)'),
    ]
    for key, fmt, col, lw, lbl in styles_m:
        med = np.array(micro[key]['ms_median'])
        ax1.plot(Ls_m, med, fmt, color=col, linewidth=lw, markersize=6, label=lbl)

    # Reference slope guides
    ref_x = np.array([40.0, 320.0])
    ax1.plot(ref_x, 0.04 * (ref_x / 40.0) ** 2, color='gray', linestyle=':', linewidth=1.0, alpha=0.8)
    ax1.text(145, 0.34, r'$\propto L^2$', color='gray', fontsize=9)
    ax1.plot(ref_x, 0.25 * (ref_x / 40.0) ** 3, color='gray', linestyle='--', linewidth=1.0, alpha=0.7)
    ax1.text(115, 11.5, r'$\propto L^3$', color='gray', fontsize=9)

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xticks(Ls_m)
    ax1.set_xticklabels([str(int(x)) for x in Ls_m])
    ax1.set_xlabel(r'Number of categorical levels $L$')
    ax1.set_ylabel('Median repair time per matrix (ms, log scale)')
    ax1.set_title(r'(a) Isolated Repair Cost (excl. $\mathcal{O}(n_t^3)$ GP Cholesky)')
    ax1.legend(loc='upper left', frameon=True, fontsize=8.3)
    ax1.grid(True, which='both', ls='--', alpha=0.3)

    # Panel (b): End-to-end 5-start GP MLE Pareto front (L in {10, 20, 40, 80}, n_t = 3L)
    Ls_sc = sc['L_values']
    styles_s = [
        ('mdg', 'v-', '#2ca02c', 2.3, r'Mean-Deflated MDG'),
        ('gersh', 'd--', '#d62728', 2.0, r'Fast Gershgorin (over-shrinks)'),
        ('exact', 's-.', '#ff7f0e', 1.8, r'Exact spectral repair'),
        ('clip', '^:', '#1f77b4', 1.8, r'Spectral clipping'),
        ('higham', 'o-', '#8c564b', 1.7, r'Higham projections'),
    ]
    for key, fmt, col, lw, lbl in styles_s:
        tm = sc['strategies'][key]['time_mean']
        rm = sc['strategies'][key]['rmse_mean']
        ax2.plot(tm, rm, fmt, color=col, linewidth=lw, markersize=6.5, label=lbl)

    ann_offs = {10: (-24, 5), 20: (6, -13), 40: (-10, 9), 80: (-18, -14)}
    for i, L_val in enumerate(Ls_sc):
        ax2.annotate(f'$L={L_val}$', (sc['strategies']['mdg']['time_mean'][i], sc['strategies']['mdg']['rmse_mean'][i]),
                     textcoords='offset points', xytext=ann_offs[L_val], fontsize=8.2, color='#2ca02c', fontweight='bold')

    ax2.set_xscale('log')
    ax2.set_xlabel('End-to-end 5-start MLE runtime (s, log scale)')
    ax2.set_ylabel('Mean predictive test RMSE')
    ax2.set_title(r'(b) End-to-End GP MLE: Runtime vs. Error ($L \in \{10,20,40,80\}$)')
    ax2.legend(loc='upper left', frameon=True, fontsize=8.4)
    ax2.grid(True, which='both', ls='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig('figures/fig4_runtime_scaling.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('figures/fig4_runtime_scaling.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  -> Saved figures/fig4_runtime_scaling.pdf and .png")

# =========================================================================
# FIGURE 5: Sensitivity to Latent Dimension ell in [2, 8] and Runtime Scaling
# =========================================================================
def generate_fig5(json_path=None):
    print("Generating Figure 5: Sensitivity to Latent Dimension ell in [2, 8]...")
    if json_path is None:
        json_path = os.path.join(
            os.path.expanduser("~"),
            ".gemini", "antigravity-cli", "brain",
            "256b4865-0623-4ef0-b583-d5bf4d7e8dc4", "scratch",
            "ell_scaling_full.json"
        )
    import json
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    ells = sorted([int(k) for k in data.keys()])
    d_outs = [data[str(e)]["D_out"] for e in ells]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 6.2))

    styles = {
        'mdg':    {'color': '#27ae60', 'fmt': 'v-', 'lw': 2.6, 'ms': 8, 'label': r'Mean-Deflated MDG ($O(L^2)$)'},
        'exact':  {'color': '#e67e22', 'fmt': 's-.', 'lw': 2.0, 'ms': 7, 'label': r'Exact Spectral Repair ($O(L^3)$)'},
        'clip':   {'color': '#2980b9', 'fmt': '^:',  'lw': 1.8, 'ms': 7, 'label': r'Spectral Clipping ($O(L^3)$)'},
        'gersh':  {'color': '#d62728', 'fmt': 'd--', 'lw': 2.0, 'ms': 7, 'label': r'Fast Gershgorin ($O(L^2)$)'},
        'nugget': {'color': '#7f7f7f', 'fmt': 'o-',  'lw': 1.8, 'ms': 6, 'label': r'Raw Nugget ($\Theta + \eta I$)'},
    }

    # Panel (a): Predictive Test RMSE vs Latent Dimension ell
    for strat in ['nugget', 'clip', 'exact', 'gersh', 'mdg']:
        means = [data[str(e)]["strategies"][strat]["rmse_mean"] for e in ells]
        st = styles[strat]
        ax1.plot(ells, means, st['fmt'], color=st['color'], linewidth=st['lw'],
                 markersize=st['ms'], label=st['label'], zorder=10 if strat == 'mdg' else 8)

    # Shaded band for MDG [Q25, Q75]
    mdg_q25 = [data[str(e)]["strategies"]["mdg"]["rmse_q25"] for e in ells]
    mdg_q75 = [data[str(e)]["strategies"]["mdg"]["rmse_q75"] for e in ells]
    ax1.fill_between(ells, mdg_q25, mdg_q75, color='#27ae60', alpha=0.15, label=r'MDG IQR [25\%, 75\%]')

    # Equicorrelation collapse at ell=2 annotation
    ax1.annotate(r'$\ell=2$ Equicorrelation Collapse' '\n' r'($D_{\mathrm{out}}=1$, Proposition 4)',
                 xy=(2, data["2"]["strategies"]["mdg"]["rmse_mean"]),
                 xytext=(2.2, 0.258),
                 arrowprops=dict(facecolor='black', shrink=0.08, width=1.0, headwidth=5),
                 fontsize=9.5, fontweight='bold', color='#2c3e50')

    # Krylov rank ceiling annotation
    ax1.axvline(x=6, color='#8e44ad', linestyle=':', linewidth=1.8, alpha=0.8)
    ax1.text(6.05, 0.260, r'Krylov ceiling $k_{\mathrm{act}} \leq 16$' '\n' r'(Eq. 13 saturation)',
             fontsize=9.5, color='#8e44ad', fontweight='bold')

    ax1.set_xlabel(r'Latent Dimension $\ell$ (with parameter count $D_{\mathrm{out}} = \frac{1}{2}\ell(\ell-1)$)', fontsize=12.5, labelpad=6)
    ax1.set_ylabel(r'Predictive Test Error (RMSE)', fontsize=12.5, labelpad=6)
    ax1.set_xticks(ells)
    ax1.set_xticklabels([f"$\\ell={e}$\n($D={d_outs[i]}$)" for i, e in enumerate(ells)], fontsize=10.0)
    ax1.tick_params(labelsize=10.5)
    ax1.set_title(r'(a) Predictive Accuracy vs. Latent Dimension $\ell \in [2, 8]$', fontsize=13.5, pad=12)
    ax1.legend(loc='upper right', frameon=True, fontsize=9.2, framealpha=0.92)
    ax1.grid(True, which="both", ls="--", alpha=0.25)

    # Panel (b): Computational scaling: Wall-clock time & Multi-starts
    for strat in ['nugget', 'clip', 'exact', 'gersh', 'mdg']:
        times = [data[str(e)]["strategies"][strat]["time_mean"] for e in ells]
        st = styles[strat]
        ax2.plot(ells, times, st['fmt'], color=st['color'], linewidth=st['lw'],
                 markersize=st['ms'], label=st['label'], zorder=10 if strat == 'mdg' else 8)

    ax2.set_xlabel(r'Latent Dimension $\ell$ (with multi-start budget $n_{\mathrm{starts}} = \ell$)', fontsize=12.5, labelpad=6)
    ax2.set_ylabel(r'Average MLE Training Time (seconds)', fontsize=12.5, labelpad=6)
    ax2.set_xticks(ells)
    ax2.set_xticklabels([f"$\\ell={e}$\n($S={e}$)" for e in ells], fontsize=10.0)
    ax2.tick_params(labelsize=10.5)
    ax2.set_title(r'(b) Computational Cost Scaling with Dimension $\ell$ ($n_{\mathrm{starts}} = \ell$)', fontsize=13.5, pad=12)
    ax2.legend(loc='upper left', frameon=True, fontsize=9.2, framealpha=0.92)
    ax2.grid(True, which="both", ls="--", alpha=0.25)

    # Highlight sweet spot ell in {4, 5, 6}
    ax2.axvspan(3.8, 6.2, color='#27ae60', alpha=0.08)
    ax2.text(5.0, 3.8, 'Accuracy--Cost\nSweet Spot ($\\ell \\in [4, 6]$)',
             ha='center', va='center', fontsize=10.0, fontweight='bold', color='#1e8449',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#27ae60', alpha=0.9))

    plt.tight_layout()
    plt.savefig('figures/fig5_ell_scaling.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('figures/fig5_ell_scaling.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  -> Saved figures/fig5_ell_scaling.pdf and .png")


if __name__ == '__main__':
    print("=" * 78)
    print("GENERATING FIGURES 0, 1, 2, 3, 4 FROM RAW EXPERIMENTAL OUTPUTS")
    print("=" * 78)
    t0 = time.time()
    generate_fig0()
    generate_fig1()
    generate_fig2()
    generate_fig3()
    generate_fig4()
    generate_fig5()
    print("=" * 78)
    print(f"ALL 5 FIGURES SUCCESSFULLY GENERATED IN {time.time() - t0:.2f} s")
    print("=" * 78)
