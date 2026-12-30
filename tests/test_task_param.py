"""Task parameterization and charts (Sections II-A and III-C)."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import pose_errors, random_spd, spiral
from kmp import (KMP, Cartesian, Cylindrical, Euclidean, Frame, SeparableKernel, Spherical,
                 TaskParameterizedKMP, pose_manifold)
from kmp.manifolds import qexp

M1 = pose_manifold()


def random_frame(rng):
    return Frame(rng.normal(size=3), M1.random(1, rng)[0, 3:])


def random_poses(rng, n, min_radius=0.3):
    x = M1.random(n, rng)
    x[:, :2] += min_radius * np.sign(x[:, :2])           # keep away from the chart singularities
    return x


# ----------------------------------------------------------------------------- frames
def test_frame_apply_matches_scipy_composition(rng):
    f, x = random_frame(rng), random_poses(rng, 20)
    R = Rotation.from_quat(f.quat)
    out = f.apply(x)
    np.testing.assert_allclose(out[:, :3], R.apply(x[:, :3]) + f.pos, atol=1e-12)
    np.testing.assert_allclose((R * Rotation.from_quat(x[:, 3:])).as_matrix(), Rotation.from_quat(out[:, 3:]).as_matrix(), atol=1e-12)


def test_frame_inverse_and_compose(rng):
    f, g, x = random_frame(rng), random_frame(rng), random_poses(rng, 10)
    assert M1.dist(f.to_local(f.apply(x)), x).max() < 1e-9
    assert M1.dist(f.compose(g).apply(x), f.apply(g.apply(x))).max() < 1e-9


def test_gaussians_transform_as_in_equations_16_and_17(rng):
    f, mu, sig = random_frame(rng), random_poses(rng, 8), random_spd(rng, 8, 6)
    new_mu, new_sig = f.apply_gaussian(mu, sig)
    assert M1.dist(new_mu, f.apply(mu)).max() < 1e-9                   # Exp_b(A Log_e(mu)) is the rigid motion
    np.testing.assert_allclose(new_sig[:, :3, :3], f.R @ sig[:, :3, :3] @ f.R.T, atol=1e-12)
    np.testing.assert_allclose(new_sig[:, 3:, 3:], sig[:, 3:, 3:], atol=1e-12)     # body-frame rotation part unchanged
    np.testing.assert_allclose(new_sig[:, :3, 3:], f.R @ sig[:, :3, 3:], atol=1e-12)


def test_transformed_gaussian_describes_the_transformed_samples(rng):
    """Monte Carlo: move samples of a Gaussian rigidly; their statistics must match eq. (16)-(17)."""
    f, mu, sig = random_frame(rng), random_poses(rng, 1)[0], random_spd(rng, 1, 6, 1e-3)[0]
    samples = M1.exp(mu, rng.multivariate_normal(np.zeros(6), sig, size=40000))
    new_mu, new_sig = f.apply_gaussian(mu, sig)
    u = M1.log(new_mu, f.apply(samples))
    np.testing.assert_allclose(u.mean(0), 0, atol=2e-3)
    np.testing.assert_allclose(u.T @ u / len(u), new_sig, atol=5e-5)


# ----------------------------------------------------------------------------- charts
@pytest.mark.parametrize("chart", [Cylindrical(), Spherical()], ids=["M2", "M3"])
def test_chart_round_trip(chart, rng):
    x = random_poses(rng, 30)
    p = chart.from_m1(x)
    assert p.shape == (30, chart.manifold.rep)
    assert M1.dist(chart.to_m1(p), x).max() < 1e-9


def test_cylindrical_coordinates_and_local_identity_orientation():
    """Fig. 2b: the identity quaternion on M2 is the frame turned by the azimuth."""
    chart = Cylindrical()
    phi = 0.7
    pose = np.concatenate([[2 * np.cos(phi), 2 * np.sin(phi), 0.3], qexp([0, 0, phi])])
    p = chart.from_m1(pose)
    np.testing.assert_allclose(p[:3], [phi, 2.0, 0.3], atol=1e-12)
    np.testing.assert_allclose(p[3:], [0, 0, 0, 1], atol=1e-12)


def test_spherical_coordinates_and_local_identity_orientation():
    chart = Spherical()
    n = np.array([1.0, 2.0, 2.0]) / 3.0
    p = chart.from_m1(np.concatenate([1.5 * n, [0, 0, 0, 1.0]]))
    np.testing.assert_allclose(p[:4], [*n, 1.5], atol=1e-12)
    back = chart.to_m1(np.concatenate([n, [1.5], [0, 0, 0, 1.0]]))       # identity on M3 at direction n
    z_axis = Rotation.from_quat(back[3:]).apply([0, 0, 1.0])
    np.testing.assert_allclose(z_axis, n, atol=1e-12)                    # local frame's z points outwards


def test_cylindrical_jacobian_matches_the_analytic_position_block(rng):
    x = random_poses(rng, 1)[0]
    J = Cylindrical().jacobian(x)
    r, phi = np.hypot(x[0], x[1]), np.arctan2(x[1], x[0])
    expect = np.array([[-np.sin(phi) / r, np.cos(phi) / r, 0], [np.cos(phi), np.sin(phi), 0], [0, 0, 1]])
    np.testing.assert_allclose(J[:3, :3], expect, atol=1e-7)
    np.testing.assert_allclose(J[:3, 3:], 0, atol=1e-7)                  # turning in place does not move the position
    np.testing.assert_allclose(J[3:, 3:], np.eye(3), atol=1e-7)          # body-frame rotation is chart independent
    assert np.abs(J[3:, :3]).max() > 1e-3                                # moving sideways turns the local frame


@pytest.mark.parametrize("chart", [Cylindrical(), Spherical()], ids=["M2", "M3"])
def test_chart_covariance_matches_monte_carlo(chart, rng):
    mu, sig = random_poses(rng, 1, min_radius=0.8)[0], random_spd(rng, 1, 6, 2e-4)[0]
    samples = M1.exp(mu, rng.multivariate_normal(np.zeros(6), sig, size=40000))
    p_mu, p_sig = chart.gaussian_from_m1(mu, sig)
    u = chart.manifold.log(p_mu[0], chart.from_m1(samples))
    emp = u.T @ u / len(u)
    assert np.abs(emp - p_sig[0]).max() < 0.05 * np.abs(p_sig[0]).max()


# ----------------------------------------------------------------------------- task-parameterized models
def local_model(sigma, s=np.linspace(0, 1, 30), offset=np.zeros(3)):
    x = spiral(s, turns=0.25)
    x[:, :3] += offset
    return KMP(SeparableKernel(Euclidean(1), 6, "rbf", 0.1), M1).fit(s, x, sigma)


def test_single_frame_moves_the_prediction_rigidly(rng):
    model = local_model(1e-4)
    tp = TaskParameterizedKMP([model])
    sq = np.linspace(0, 1, 25)
    local_mean, local_cov = model.predict(sq)
    f = random_frame(rng)
    out = tp.predict(sq, [f])
    assert M1.dist(out.world, f.apply(local_mean)).max() < 1e-9
    np.testing.assert_allclose(out.cov[:, 3:, 3:], local_cov[:, 3:, 3:], atol=1e-12)
    assert out.chart.name == "M1"


def test_fusion_follows_whichever_frame_is_certain(rng):
    """Pick-and-place pattern: frame 1 is precise at the start, frame 2 at the end."""
    s = np.linspace(0, 1, 30)
    ramp = lambda a, b: (10.0 ** (a * (1 - s) + b * s))[:, None, None] * np.eye(6)     # variance from 10^a to 10^b
    m1, m2 = local_model(ramp(-6, -1)), local_model(ramp(-1, -6), offset=np.array([0.0, 0.3, 0.0]))
    f1, f2 = random_frame(rng), random_frame(rng)
    out = TaskParameterizedKMP([m1, m2]).predict(np.array([0.0, 1.0]), [f1, f2])
    a = f1.apply(m1.predict(np.array([0.0]), return_cov=False))[0]
    b = f2.apply(m2.predict(np.array([1.0]), return_cov=False))[0]
    assert M1.dist(out.world[0], a) < 1e-3 and M1.dist(out.world[1], b) < 1e-3
    for cov, m, f, q in ((out.cov[0], m1, f1, 0.0), (out.cov[1], m2, f2, 1.0)):      # fused is at least as certain
        own = f.apply_gaussian(*m.predict(np.array([q])))[1][0]
        assert np.linalg.eigvalsh(own - cov).min() > -1e-12


def test_moving_one_frame_moves_only_the_part_it_governs(rng):
    s = np.linspace(0, 1, 30)
    ramp = lambda a, b: (10.0 ** (a * (1 - s) + b * s))[:, None, None] * np.eye(6)     # variance from 10^a to 10^b
    tp = TaskParameterizedKMP([local_model(ramp(-6, -1)), local_model(ramp(-1, -6))])
    f1, f2 = random_frame(rng), random_frame(rng)
    shifted = Frame(f2.pos + [0.5, 0, 0], f2.quat)
    a, b = tp.predict(np.array([0.0, 1.0]), [f1, f2]), tp.predict(np.array([0.0, 1.0]), [f1, shifted])
    assert np.linalg.norm(a.world[0, :3] - b.world[0, :3]) < 1e-3
    assert np.linalg.norm(b.world[1, :3] - a.world[1, :3] - [0.5, 0, 0]) < 1e-3


def cylindrical_grasp_model(sigma_phi):
    """Approach a bottle at radius 0.2, height 0.1, from any angle (Fig. 7, model 1)."""
    chart = Cylindrical()
    s = np.linspace(0, 1, 20)
    ref = np.tile([0.4, 0.2, 0.1, 0, 0, 0, 1.0], (20, 1))                # phi = 0.4 in the demonstrations
    sig = np.diag([sigma_phi, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6])
    return KMP(SeparableKernel(Euclidean(1), 6, "rbf", 0.2), chart.manifold).fit(s, ref, sig), chart


def test_fusion_on_the_cylindrical_chart_leaves_the_free_angle_to_the_other_model(rng):
    """Fig. 7: the M2 model is uncertain about the approach angle only; a model on M1 decides it,
    while radius and height stay with the M2 model."""
    grasp, chart = cylindrical_grasp_model(sigma_phi=10.0)
    s = np.linspace(0, 1, 20)
    place = KMP(SeparableKernel(Euclidean(1), 6, "rbf", 0.2), M1).fit(s, np.tile([0, 0, 0, 0, 0, 0, 1.0], (20, 1)), 1e-2)
    bottle = Frame([1.0, 0.5, 0.0], qexp([0, 0, 0.3]))
    hand = np.array([0.5, 0.5, 0.25])                                    # expressed in the bottle frame
    yaw = np.arctan2(hand[1], hand[0])                                   # gripper turned to face the bottle
    place_frame = bottle.compose(Frame(hand, qexp([0, 0, yaw])))
    out = TaskParameterizedKMP([grasp, place], [chart, Cartesian()]).predict(np.array([0.5]), [bottle, place_frame])
    assert out.chart.name == "M2" and out.mean.shape == (1, 7)
    phi, r, z = out.mean[0, :3]
    assert phi == pytest.approx(np.arctan2(hand[1], hand[0]), abs=2e-2)   # angle from the M1 model
    assert r == pytest.approx(0.2, abs=1e-3) and z == pytest.approx(0.1, abs=1e-3)     # from the M2 model
    assert out.cov[0, 0, 0] < 1.0                                        # no longer free once fused
    assert M1.dist(out.world[0], bottle.apply(chart.to_m1(out.mean))[0]) < 1e-12
    alone = TaskParameterizedKMP([grasp], [chart]).predict(np.array([0.5]), [bottle])
    assert alone.mean[0, 0] == pytest.approx(0.4, abs=1e-6) and alone.cov[0, 0, 0] > 1e-3


def test_at_most_one_curved_chart():
    grasp, chart = cylindrical_grasp_model(1.0)
    with pytest.raises(ValueError):
        TaskParameterizedKMP([grasp, grasp], [chart, Spherical()])
