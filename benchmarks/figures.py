"""Figures corresponding to the paper's toy evaluations, written to ./figures/*.png.

    PYTHONPATH=. .venv/bin/python benchmarks/figures.py        (needs matplotlib)

fig3_orientation_and_adaptation   Fig. 3   2*pi orientation change: Riemannian vs single tangent space; via point and null-space edit
fig4_sphere                       Fig. 4   trajectory on S2: demonstrations, GMR reference, KMP prediction
fig5_matrix_kernels               Fig. 5   velocity policy with separable vs diagonal kernel, alone and fused with the stabilizer
fig12_missing_data                Fig. 12  GMR vs KMP uncertainty when part of the demonstrations is missing
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from kmp import (KMP, S2, DiagonalKernel, Euclidean, NullspaceAction, RiemannianGMM, SeparableKernel,
                 StatePolicy, pose_manifold, reference_from_demonstrations)
from kmp.manifolds import S3, qexp
from paper_checks import trajectory

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.dpi": 160, "figure.facecolor": "white"})
M1 = pose_manifold()


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.normpath(path))


def yaw(poses):
    """Rotation about z in turns, unwrapped."""
    return np.unwrap(2 * np.arctan2(poses[:, 5], poses[:, 6])) / (2 * np.pi)


def fig3():
    s, sq = np.linspace(0, 1, 50), np.linspace(0, 1, 300)
    kern = SeparableKernel(Euclidean(1), 6, "rbf", 0.1)
    truth = trajectory(sq)
    riem = KMP(kern, M1).fit(s, trajectory(s), 1e-6)
    e = M1.identity()
    sts = KMP(kern, Euclidean(6), mean=np.zeros(6)).fit(s, M1.log(e, trajectory(s)), 1e-6)
    err = lambda p: np.linalg.norm(S3().log(p[:, 3:], truth[:, 3:]), axis=1)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(sq, yaw(truth), color=GRID, lw=6, label="ground truth")
    ax[0].plot(sq, yaw(M1.exp(e, sts.predict(sq, return_cov=False))), color=ORANGE, label="single tangent space [9]")
    ax[0].plot(sq, yaw(riem.predict(sq, return_cov=False)), color=BLUE, label="Riemannian KMP")
    ax[0].set(title="Orientation through a full turn", xlabel="s", ylabel="rotation about z (turns)")
    ax[0].legend(loc="upper left", bbox_to_anchor=(0, -0.18))
    ax[1].semilogy(sq, np.maximum(err(M1.exp(e, sts.predict(sq, return_cov=False))), 1e-7), color=ORANGE, label="single tangent space [9]")
    ax[1].semilogy(sq, np.maximum(err(riem.predict(sq, return_cov=False)), 1e-7), color=BLUE, label="Riemannian KMP")
    ax[1].set(title="Rotation error", xlabel="s", ylabel="error (rad, log scale)")
    ax[1].legend(loc="upper left", bbox_to_anchor=(0, -0.18))
    # adaptation, with the kernel of Sec. VI-D (Matern 5/2).  The reference is tighter in the first half.
    # (A via point that contradicts tightly constrained neighbours makes a smooth RBF kernel ring.)
    kern = SeparableKernel(Euclidean(1), 6, "matern52", 0.2)
    model = KMP(kern, M1).fit(s, trajectory(s), np.where(s < 0.5, 3e-3, 3e-2)[:, None, None] * np.eye(6))
    base = model.predict(sq, return_cov=False)
    lift = np.array([0, 0, 0.1, 0, 0, 0, 0])
    sv, s_tight, s_loose = 0.15, 0.4, 0.8

    def nullspace(at, scale):
        target = model.predict(np.array([at]), return_cov=False) + lift
        return model.predict(sq, return_cov=False, nullspace=NullspaceAction(np.array([at]), target, scale=scale))

    # the same request at a tightly and a loosely constrained place, with one common scale chosen
    # so that the loose one moves by 0.05 m ("in practice scaled to achieve the desired deformation")
    passed = nullspace(s_loose, 1.0)[np.argmin(abs(sq - s_loose)), 2] - base[np.argmin(abs(sq - s_loose)), 2]
    scale = 0.05 / passed
    null_tight, null_loose = nullspace(s_tight, scale), nullspace(s_loose, scale)
    via = model.predict(np.array([sv]), return_cov=False) + lift
    model.add(np.array([sv]), via, 1e-8)
    with_via = model.predict(sq, return_cov=False)
    ax[2].axvspan(0, 0.5, color="#f4f4f4", zorder=0)
    ax[2].text(0.25, 0.185, "tight reference", ha="center", color=INK2)
    ax[2].text(0.75, 0.185, "loose reference", ha="center", color=INK2)
    ax[2].plot(sq, base[:, 2], color=INK2, lw=1.5, ls="--", label="original")
    ax[2].plot(sq, with_via[:, 2], color=BLUE, label="via point: passes through exactly")
    ax[2].plot(sq, null_tight[:, 2], color=AQUA, label="null-space action, same request and scale at s = 0.4 and 0.8")
    ax[2].plot(sq, null_loose[:, 2], color=AQUA)
    ax[2].scatter([sv], via[:, 2], s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=5)
    ax[2].set(title="Adaptation: via point and soft null-space action", xlabel="s", ylabel="z (m)", ylim=(-0.01, 0.2))
    ax[2].legend(loc="upper left", bbox_to_anchor=(0, -0.18))
    save(fig, "fig3_orientation_and_adaptation")


def fig4():
    rng = np.random.default_rng(0)
    M = S2()
    curve = lambda s: M.exp(M.identity(), np.stack([1.6 * s - 0.8, 0.7 * np.sin(5 * s)], -1))
    s = np.repeat(np.linspace(0, 1, 80), 6)
    demos = M.exp(curve(s), 0.04 * rng.normal(size=(len(s), 2)))
    S, MU, SIG = reference_from_demonstrations(s, demos, Euclidean(1), M, np.linspace(0, 1, 20), n_components=8)
    sq = np.linspace(0, 1, 200)
    pred = KMP(SeparableKernel(Euclidean(1), 2, "rbf", 0.1), M).fit(S, MU, SIG).predict(sq, return_cov=False)
    fig = plt.figure(figsize=(6.4, 6))
    ax = fig.add_subplot(projection="3d")
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 20))
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color=GRID, linewidth=0.5)
    ax.scatter(*demos.T, s=4, color=INK2, alpha=0.35, label="demonstrations")
    ax.scatter(*MU.T, s=40, color=ORANGE, edgecolor="white", linewidth=1.5, label="reference (GMR)", depthshade=False)
    ax.plot(*(1.005 * pred).T, color=BLUE, label="KMP prediction")
    ax.set_title("Trajectory on the sphere S²   (max error to truth %.3f rad)" % M.dist(pred, curve(sq)).max())
    ax.view_init(55, -75)
    ax.set_box_aspect((1, 1, 1), zoom=1.45)
    ax.set_axis_off()
    ax.legend(loc="lower center", ncol=3)
    save(fig, "fig4_sphere")


def ellipse(ax, centre, cov, scale, **kw):
    w, V = np.linalg.eigh(cov)
    ax.add_patch(Ellipse(centre, *(2 * scale * np.sqrt(np.maximum(w, 0))), angle=np.degrees(np.arctan2(V[1, 0], V[0, 0])), **kw))


def fig5():
    R2 = Euclidean(2)
    x_ref = np.stack([np.linspace(0, 1, 11), np.zeros(11)], -1)
    v_ref = np.tile([0.3, 0.0], (11, 1))
    kernels = {"Separable RBF kernel (l = 0.3)": SeparableKernel(R2, 2, "rbf", 0.3),
               "Diagonal RBF kernel (l = 0.6, l_diag = 0.3)": DiagonalKernel(R2, "rbf", lengthscale=0.6, lengthscale_diag=0.3)}
    gx, gy = np.meshgrid(np.linspace(0.05, 0.95, 7), np.linspace(-0.5, 0.5, 5))
    grid = np.stack([gx.ravel(), gy.ravel()], -1)
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.6), sharex=True, sharey=True)
    for col, (name, kern) in enumerate(kernels.items()):
        pol = StatePolicy(KMP(kern, R2, mean=np.zeros(2)).fit(x_ref, v_ref, 1e-4, align=False), R2, speed=0.5, sigma=0.1)
        learned = pol.learned(grid)
        fused = pol.velocity(grid)
        for row, (v, c) in enumerate((learned, fused)):
            ax = axes[row, col]
            for p, cov in zip(grid, c):
                ellipse(ax, p, cov, 0.06 if row == 0 else 0.15, facecolor="#cce3fd", edgecolor="#84b9f3", lw=0.8, zorder=1)
            ax.quiver(grid[:, 0], grid[:, 1], v[:, 0], v[:, 1], color=AQUA, angles="xy", scale_units="xy", scale=3.5, width=0.006, zorder=3)
            ax.scatter(*x_ref.T, s=26, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=4)
            ax.set(xlim=(-0.08, 1.08), ylim=(-0.68, 0.68), aspect="equal")
            ax.set_title(name if row == 0 else "… fused with the stabilizing policy")
            if row == 1:
                ax.set_xlabel("x₁")
            if col == 0:
                ax.set_ylabel("x₂")
    handles = [plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="states with known velocity (0.3 in +x₁)"),
               plt.Line2D([], [], marker=r"$\rightarrow$", ls="", ms=12, color=AQUA, label="velocity"),
               plt.Rectangle((0, 0), 1, 1, facecolor="#cce3fd", edgecolor="#84b9f3", label="covariance (1σ, scaled per row)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.1, hspace=0.18, wspace=0.05)
    save(fig, "fig5_matrix_kernels")


def fig12():
    rng = np.random.default_rng(1)
    f = lambda s: 0.3 * np.sin(2 * np.pi * s)
    s_all = np.tile(np.linspace(0, 1, 100), 6)
    keep = (s_all < 0.4) | (s_all > 0.65)                           # demonstrations miss this stretch
    s, y = s_all[keep], (f(s_all) + 0.015 * rng.normal(size=s_all.size))[keep]
    sq = np.linspace(0, 1, 300)
    gmm = RiemannianGMM(Euclidean(1), Euclidean(1), 6).fit(s, y[:, None])
    g_mu, g_sig = gmm.regress(sq)
    s_ref = np.concatenate([np.linspace(0, 0.4, 16), np.linspace(0.65, 1, 14)])
    r_mu, r_sig = gmm.regress(s_ref)
    lam = 1.0
    k_mu, k_sig = KMP(SeparableKernel(Euclidean(1), 1, "matern52", 0.08), Euclidean(1), lam=lam, alpha=0.01).fit(s_ref, r_mu, r_sig).predict(sq)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    for ax, mu, sig, colour, name in ((axes[0], g_mu, g_sig, ORANGE, "GMR: confident where there is no data"),
                                      (axes[1], k_mu, k_sig, BLUE, "KMP: uncertainty grows in the gap")):
        sd = np.sqrt(sig[:, 0, 0])
        ax.axvspan(0.4, 0.65, color="#efefef", zorder=0)
        ax.text(0.525, 0.43, "missing data", ha="center", color=INK2)
        ax.scatter(s, y, s=3, color=INK2, alpha=0.3, zorder=1)
        ax.fill_between(sq, mu[:, 0] - 2 * sd, mu[:, 0] + 2 * sd, color=colour, alpha=0.22, lw=0, zorder=2)
        ax.plot(sq, mu[:, 0], color=colour, zorder=3)
        ax.set(title=name, xlabel="s", ylim=(-0.55, 0.5))
    axes[0].set_ylabel("output  (line: mean, band: ±2σ)")
    save(fig, "fig12_missing_data")


if __name__ == "__main__":
    fig3(); fig4(); fig5(); fig12()
