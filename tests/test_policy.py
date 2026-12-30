"""State-based policies with matrix-valued kernels (Sections IV-C and VI-C, Fig. 5)."""
import numpy as np
import pytest

from conftest import random_spd
from kmp import (KMP, DiagonalKernel, Euclidean, SeparableKernel, StatePolicy, fuse_velocities,
                 pose_manifold, stabilizing_policy)
from kmp.manifolds import qexp

R2 = Euclidean(2)
X_REF = np.stack([np.linspace(0, 1, 11), np.zeros(11)], -1)        # known states along x1 ...
V_REF = np.tile([0.3, 0.0], (11, 1))                               # ... all moving in +x1


def policy(kind):
    kern = (SeparableKernel(R2, 2, "rbf", 0.3) if kind == "separable"
            else DiagonalKernel(R2, "rbf", lengthscale=0.6, lengthscale_diag=0.3))      # values of Fig. 5
    model = KMP(kern, R2, mean=np.zeros(2)).fit(X_REF, V_REF, 1e-4, align=False)
    return StatePolicy(model, R2, speed=0.5, sigma=0.1)


def test_separable_kernel_gives_the_same_uncertainty_for_every_dof():
    _, cov = policy("separable").learned(np.array([0.5, 0.25]))
    assert cov[0, 0, 0] == pytest.approx(cov[0, 1, 1], rel=1e-9) and abs(cov[0, 0, 1]) < 1e-12


def test_diagonal_kernel_is_more_uncertain_along_the_perturbed_dof():
    """Fig. 5 upper right: moving away along x2 raises the x2 uncertainty first."""
    _, cov = policy("diagonal").learned(np.array([0.5, 0.25]))
    assert cov[0, 1, 1] > 3 * cov[0, 0, 0]
    _, on_data = policy("diagonal").learned(np.array([0.5, 0.0]))
    assert np.trace(on_data[0]) < 0.01 * np.trace(cov[0])


def test_diagonal_kernel_keeps_the_forward_motion_under_perturbation():
    """Fig. 5 lower row: both return to the data, the diagonal kernel keeps moving forward."""
    x = np.array([[0.5, 0.25]])
    v_sep, _ = policy("separable").velocity(x)
    v_diag, _ = policy("diagonal").velocity(x)
    assert v_sep[0, 1] < 0 and v_diag[0, 1] < 0
    assert v_diag[0, 0] > 1.5 * v_sep[0, 0] > 0


def test_on_the_data_the_learned_velocity_is_executed():
    v, _ = policy("diagonal").velocity(np.array([[0.5, 0.0]]))
    np.testing.assert_allclose(v[0], [0.3, 0.0], atol=5e-3)


@pytest.mark.parametrize("kind", ["separable", "diagonal"])
def test_perturbed_rollout_returns_to_the_demonstrations_and_proceeds(kind):
    xs, vs = policy(kind).rollout(np.array([0.2, 0.3]), dt=0.02, steps=150)
    assert abs(xs[-1, 1]) < 0.02 and xs[-1, 0] > 0.7
    assert np.isfinite(xs).all() and np.linalg.norm(vs, axis=1).max() < 1.0


def test_stabilizing_policy_points_to_the_nearest_known_state():
    v, cov = stabilizing_policy(R2, np.array([[0.52, 0.4], [0.5, 0.0], [0.5, 0.01]]), X_REF, speed=0.5, sigma=0.1, slow_radius=0.05)
    np.testing.assert_allclose(v[0], [-0.5 * 0.02 / np.hypot(0.02, 0.4), -0.5 * 0.4 / np.hypot(0.02, 0.4)], atol=1e-12)
    np.testing.assert_allclose(v[1], 0, atol=1e-12)                          # on the data: nothing to correct
    assert np.linalg.norm(v[2]) == pytest.approx(0.5 * 0.01 / 0.05)          # ramps up inside slow_radius
    np.testing.assert_allclose(cov, np.broadcast_to(0.1 * np.eye(2), (3, 2, 2)))


def test_velocity_fusion_is_the_gaussian_product(rng):
    mus, sigs = rng.normal(size=(2, 5, 3)), np.stack([random_spd(rng, 5, 3), random_spd(rng, 5, 3)])
    mean, cov = fuse_velocities(mus, sigs)
    for i in range(5):
        lam = np.linalg.inv(sigs[:, i])
        c = np.linalg.inv(lam.sum(0))
        np.testing.assert_allclose(cov[i], c, atol=1e-10)
        np.testing.assert_allclose(mean[i], c @ (lam[0] @ mus[0, i] + lam[1] @ mus[1, i]), atol=1e-10)


def test_pose_policy_isolates_a_rotational_perturbation():
    """Sec. VI-C: pose in, twist out.  A perturbation about z raises the uncertainty of that DoF
    most, so the stabilizing policy corrects the rotation while the motion along y continues."""
    M = pose_manifold()
    y = np.linspace(0, 0.5, 11)
    states = np.concatenate([np.stack([0 * y, y, 0 * y], -1), np.tile([0, 0, 0, 1.0], (11, 1))], axis=1)
    twists = np.tile([0, 0.2, 0, 0, 0, 0.0], (11, 1))
    ld, ls = [0.15] * 3 + [0.2] * 3, [0.4] * 3 + [0.8] * 3                   # length scales of Sec. VI-C
    perturbed = np.concatenate([[0, 0.25, 0], qexp([0, 0, -0.7])])
    out = {}
    for kind, kern in (("sep", SeparableKernel(M, 6, "matern32", ld)),
                       ("diag", DiagonalKernel(M, "matern32", lengthscale=ls, lengthscale_diag=ld))):
        pol = StatePolicy(KMP(kern, Euclidean(6), mean=np.zeros(6)).fit(states, twists, 1e-4, align=False), M,
                          speed=0.5, sigma=0.1, weights=[1, 1, 1, 0.2, 0.2, 0.2])
        _, cov = pol.learned(perturbed)
        v, _ = pol.velocity(perturbed[None])
        out[kind] = (np.diag(cov[0]), v[0])
    var_sep, v_sep = out["sep"]
    var_diag, v_diag = out["diag"]
    assert np.ptp(var_sep) < 1e-9                                            # one number for all DoFs
    assert np.argmax(var_diag) == 5 and var_diag[5] > 1.3 * var_diag[1]      # rotation about z stands out
    assert var_diag[1] < var_sep[1]                                          # the other DoFs stay better known
    assert v_sep[5] > 0 and v_diag[5] > 0                                    # both turn back
    assert v_diag[1] > 1.5 * v_sep[1] > 0                                    # diagonal accelerates earlier along y (Fig. 10)
