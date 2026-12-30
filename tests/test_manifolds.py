"""Manifold operations: checked against their defining identities and against SciPy's rotations."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from kmp import S1, S2, S3, Euclidean, Product
from kmp.manifolds import qconj, qexp, qlog, qmul, quat_between, quat_to_matrix


def small_tangent(M, rng, n, scale=1.0):
    return scale * rng.uniform(-1, 1, size=(n, M.dim))


def test_exp_then_log_is_identity(manifold, rng):
    x = manifold.random(50, rng)
    u = small_tangent(manifold, rng, 50)
    np.testing.assert_allclose(manifold.log(x, manifold.exp(x, u)), u, atol=1e-9)


def test_log_then_exp_reaches_the_point(manifold, rng):
    x, y = manifold.random(50, rng), manifold.random(50, rng)
    assert np.allclose(manifold.dist(manifold.exp(x, manifold.log(x, y)), y), 0, atol=1e-7)


def test_log_of_self_is_zero_and_exp_of_zero_is_self(manifold, rng):
    x = manifold.random(20, rng)
    np.testing.assert_allclose(manifold.log(x, x), 0, atol=1e-7)
    assert np.allclose(manifold.dist(manifold.exp(x, np.zeros((20, manifold.dim))), x), 0, atol=1e-9)


def test_distance_is_symmetric(manifold, rng):
    x, y = manifold.random(50, rng), manifold.random(50, rng)
    np.testing.assert_allclose(manifold.dist(x, y), manifold.dist(y, x), atol=1e-9)


def test_log_is_antisymmetric_where_claimed(manifold, rng):
    x, y = manifold.random(50, rng), manifold.random(50, rng)
    if manifold.antisymmetric_log:
        np.testing.assert_allclose(manifold.log(x, y), -manifold.log(y, x), atol=1e-9)
    else:  # S2 factors: only the norm agrees (hairy ball theorem, paper Sec. IV-B)
        assert not np.allclose(manifold.log(x, y), -manifold.log(y, x), atol=1e-3)


def test_transport_is_a_rotation(manifold, rng):
    x, y = manifold.random(30, rng), manifold.random(30, rng)
    R = manifold.transport(x, y)
    eye = np.broadcast_to(np.eye(manifold.dim), R.shape)
    np.testing.assert_allclose(R @ np.swapaxes(R, 1, 2), eye, atol=1e-9)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-9)
    np.testing.assert_allclose(manifold.transport(y, x), np.swapaxes(R, 1, 2), atol=1e-9)
    if manifold.trivial_transport:
        np.testing.assert_allclose(R, eye, atol=1e-12)


def test_transport_carries_the_geodesic_tangent(manifold, rng):
    """Transporting Log_x(y) to y gives -Log_y(x): the identity the KMP relies on to work in T_e."""
    x, y = manifold.random(30, rng), manifold.random(30, rng)
    moved = np.einsum("nab,nb->na", manifold.transport(x, y), manifold.log(x, y))
    np.testing.assert_allclose(moved, -manifold.log(y, x), atol=1e-8)


def test_leading_axes_broadcast(manifold, rng):
    x, y = manifold.random(4, rng), manifold.random(5, rng)
    assert manifold.log(x[:, None, :], y[None, :, :]).shape == (4, 5, manifold.dim)
    assert manifold.transport(x[:, None, :], y[None, :, :]).shape == (4, 5, manifold.dim, manifold.dim)
    np.testing.assert_allclose(manifold.log(x[:, None, :], y[None, :, :])[2, 3], manifold.log(x[2], y[3]), atol=1e-12)


# ----------------------------------------------------------------------------- quaternions vs SciPy
def test_quaternion_algebra_matches_scipy(rng):
    a, b = S3().random(40, rng), S3().random(40, rng)
    ra, rb = Rotation.from_quat(a), Rotation.from_quat(b)
    np.testing.assert_allclose(quat_to_matrix(a), ra.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(quat_to_matrix(qmul(a, b)), (ra * rb).as_matrix(), atol=1e-12)
    np.testing.assert_allclose(quat_to_matrix(qconj(a)), ra.inv().as_matrix(), atol=1e-12)


def test_quaternion_exp_log_match_scipy_rotation_vectors(rng):
    rv = rng.uniform(-1, 1, size=(40, 3))
    np.testing.assert_allclose(quat_to_matrix(qexp(rv)), Rotation.from_rotvec(rv).as_matrix(), atol=1e-12)
    a, b = S3().random(40, rng), S3().random(40, rng)
    rel = (Rotation.from_quat(a).inv() * Rotation.from_quat(b)).as_rotvec()
    np.testing.assert_allclose(S3().log(a, b), rel, atol=1e-9)          # body-frame rotation vector


def test_quaternion_exp_log_are_accurate_near_zero():
    u = np.array([[1e-10, -2e-10, 3e-10], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(qlog(qexp(u)), u, atol=1e-15)


def test_s3_log_treats_q_and_minus_q_alike_unless_on_the_cover(rng):
    M = S3()
    x, y = M.random(30, rng), M.random(30, rng)
    np.testing.assert_allclose(M.log(x, y), M.log(x, -y), atol=1e-9)
    assert np.all(np.linalg.norm(M.log(x, y), axis=1) <= np.pi + 1e-9)
    on_cover = np.linalg.norm(M.log(x, y, cover=True), axis=1), np.linalg.norm(M.log(x, -y, cover=True), axis=1)
    np.testing.assert_allclose(on_cover[0] + on_cover[1], 2 * np.pi, atol=1e-9)   # the two lifts are 2*pi apart


def test_s3_cover_log_is_continuous_through_half_a_turn():
    M = S3()
    ang = np.linspace(0, 1.9 * np.pi, 200)
    q = qexp(np.stack([0 * ang, 0 * ang, ang], -1))
    np.testing.assert_allclose(M.log(M.identity(), q, cover=True)[:, 2], ang, atol=1e-9)
    assert np.abs(np.diff(M.log(M.identity(), q)[:, 2])).max() > 6.0             # SO(3) log jumps by 2*pi


def test_s3_align_picks_the_nearer_sign(rng):
    M = S3()
    ref, x = M.random(30, rng), M.random(30, rng)
    al = M.align(ref, x)
    assert np.all(np.sum(al * ref, axis=1) >= 0)
    assert np.all(np.isclose(al, x).all(1) | np.isclose(al, -x).all(1))


# ----------------------------------------------------------------------------- S1
def test_s1_wraps_and_its_cover_unwraps():
    M = S1()
    np.testing.assert_allclose(M.log([3.0], [-3.0]), [2 * np.pi - 6.0], atol=1e-12)
    np.testing.assert_allclose(M.log([3.0], [-3.0], cover=True), [-6.0], atol=1e-12)
    np.testing.assert_allclose(M.exp([3.0], [0.5]), [3.5 - 2 * np.pi], atol=1e-12)
    np.testing.assert_allclose(M.align([3.0], [-3.0]), [-3.0 + 2 * np.pi], atol=1e-12)
    ang = np.linspace(0, 20, 400)                                   # several turns
    wrapped = M.project(ang[:, None])
    unwrapped = [wrapped[0]]
    for w in wrapped[1:]:
        unwrapped.append(M.align(unwrapped[-1], w))
    np.testing.assert_allclose(np.ravel(unwrapped), ang, atol=1e-9)


# ----------------------------------------------------------------------------- S2
def test_s2_points_stay_on_the_sphere_and_tangents_are_orthogonal(rng):
    M = S2()
    x = M.random(50, rng)
    B = M.basis(x)
    np.testing.assert_allclose(np.einsum("nia,nib->nab", B, B), np.broadcast_to(np.eye(2), (50, 2, 2)), atol=1e-9)
    np.testing.assert_allclose(np.einsum("nia,ni->na", B, x), 0, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(M.exp(x, rng.normal(size=(50, 2))), axis=1), 1.0, atol=1e-12)


def test_s2_distance_is_the_great_circle_angle(rng):
    M = S2()
    x, y = M.random(50, rng), M.random(50, rng)
    np.testing.assert_allclose(M.dist(x, y), np.arccos(np.clip(np.sum(x * y, 1), -1, 1)), atol=1e-9)


def test_s2_transport_around_a_closed_loop_shows_curvature():
    """Carrying a vector around an octant turns it by the enclosed area, pi/2 (holonomy)."""
    M = S2()
    a, b, c = np.eye(3)[2], np.eye(3)[0], np.eye(3)[1]
    loop = M.transport(c, a) @ M.transport(b, c) @ M.transport(a, b)
    angle = np.arctan2(loop[1, 0], loop[0, 0])
    assert abs(angle) == pytest.approx(np.pi / 2, abs=1e-9)


def test_s2_south_pole_is_handled():
    M = S2()
    south = np.array([0.0, 0.0, -1.0])
    assert np.isfinite(M.basis(south)).all()
    assert M.dist(M.identity(), south) == pytest.approx(np.pi)


def test_quat_between_rotates_a_onto_b(rng):
    a, b = S2().random(30, rng), S2().random(30, rng)
    np.testing.assert_allclose(np.einsum("nij,nj->ni", quat_to_matrix(quat_between(a, b)), a), b, atol=1e-9)
    np.testing.assert_allclose(np.einsum("nij,nj->ni", quat_to_matrix(quat_between(a, -a)), a), -a, atol=1e-9)


# ----------------------------------------------------------------------------- products
def test_product_acts_factor_by_factor(rng):
    M = Product([Euclidean(2), S3(), S1()])
    assert (M.dim, M.rep) == (6, 7)
    x, y = M.random(10, rng), M.random(10, rng)
    u = M.log(x, y)
    np.testing.assert_allclose(u[:, :2], y[:, :2] - x[:, :2])
    np.testing.assert_allclose(u[:, 2:5], S3().log(x[:, 2:6], y[:, 2:6]))
    np.testing.assert_allclose(u[:, 5:], S1().log(x[:, 6:], y[:, 6:]))
    np.testing.assert_allclose(M.identity(), [0, 0, 0, 0, 0, 1, 0])
