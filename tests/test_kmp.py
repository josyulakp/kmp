"""The movement primitive (Sections III and V).

Three kinds of checks:
  * equations: on R^n the model must equal the closed forms (4)-(5) and Gaussian-process regression;
  * equivalence: Cholesky predictions and updates must equal explicit inverses and refits;
  * behaviour: the properties the paper claims (orientation through a full turn, via points,
    null-space deformations, aleatoric and epistemic uncertainty).
"""
import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

from conftest import pose_errors, random_spd, spiral
from kmp import (KMP, S2, S3, Euclidean, NullspaceAction, SeparableKernel, naive_predict, pose_manifold)
from kmp.manifolds import qexp

M1 = pose_manifold()


def time_kernel(dim_out, l=0.1, kind="rbf"):
    return SeparableKernel(Euclidean(1), dim_out, kind, l)


def pose_kmp(n=50, sigma=1e-6, l=0.1, turns=1.0, **kw):
    s = np.linspace(0, 1, n)
    return KMP(time_kernel(6, l), M1, **kw).fit(s, spiral(s, turns), sigma), s


# ----------------------------------------------------------------------------- equations
def test_euclidean_model_equals_equations_4_and_5(rng):
    n, D = 15, 2
    s, mu, sig = rng.uniform(size=n), rng.normal(size=(n, D)), random_spd(rng, n, D, 0.05)
    kern = time_kernel(D, 0.2)
    model = KMP(kern, Euclidean(D), lam=0.5, lam_c=2.0, alpha=3.0, mean=np.zeros(D)).fit(s, mu, sig)
    sq = rng.uniform(size=6)
    K, Ks, Kss = kern.matrix(s, s), kern.matrix(sq, s), kern.matrix(sq, sq)
    block = np.zeros((n * D, n * D))
    for i in range(n):
        block[i * D:(i + 1) * D, i * D:(i + 1) * D] = sig[i]
    mean = Ks @ np.linalg.inv(K + 0.5 * block) @ mu.reshape(-1)
    cov = 3.0 * (Kss - Ks @ np.linalg.inv(K + 2.0 * block) @ Ks.T)
    got_mean, got_cov = model.predict(sq)
    np.testing.assert_allclose(got_mean.reshape(-1), mean, atol=1e-9)
    for i in range(6):
        np.testing.assert_allclose(got_cov[i], cov[i * D:(i + 1) * D, i * D:(i + 1) * D], atol=1e-9)


def test_with_unit_covariances_the_model_is_gaussian_process_regression(rng):
    """Paper Sec. II-B: lam_c = lam, Sigma = I, alpha = 1 and mu = observations gives a GP."""
    n, noise = 20, 0.03
    s, y = np.sort(rng.uniform(size=n)), rng.normal(size=n)
    kern = time_kernel(1, 0.15, "matern52")
    model = KMP(kern, Euclidean(1), lam=noise, mean=np.zeros(1)).fit(s, y[:, None], 1.0)
    sq = np.linspace(-0.2, 1.2, 9)
    c = cho_factor(kern.scalar(s, s) + noise * np.eye(n))
    ks = kern.scalar(sq, s)
    mean, cov = model.predict(sq)
    np.testing.assert_allclose(mean[:, 0], ks @ cho_solve(c, y), atol=1e-10)
    np.testing.assert_allclose(cov[:, 0, 0], 1.0 - np.sum(ks * cho_solve(c, ks.T).T, axis=1), atol=1e-10)


def test_scalar_matrix_and_stacked_covariances_are_equivalent():
    s = np.linspace(0, 1, 12)
    args = dict(kernel=time_kernel(6), manifold_out=M1)
    a = KMP(**args).fit(s, spiral(s), 1e-3).predict(s)
    b = KMP(**args).fit(s, spiral(s), 1e-3 * np.eye(6)).predict(s)
    c = KMP(**args).fit(s, spiral(s), np.broadcast_to(1e-3 * np.eye(6), (12, 6, 6))).predict(s)
    for x, y in ((a, b), (a, c)):
        np.testing.assert_allclose(x[0], y[0], atol=1e-12)
        np.testing.assert_allclose(x[1], y[1], atol=1e-12)


def test_dimension_mismatch_is_reported():
    with pytest.raises(ValueError):
        KMP(time_kernel(3), M1)
    with pytest.raises(ValueError):
        KMP(time_kernel(6), M1).fit(np.linspace(0, 1, 5), spiral(np.linspace(0, 1, 5)), np.eye(3))


# ----------------------------------------------------------------------------- Cholesky == inverse
@pytest.mark.parametrize("lam_c", [None, 5.0])
def test_cholesky_prediction_equals_explicit_inverse_on_poses(rng, lam_c):
    s = np.linspace(0, 1, 40)
    model = KMP(time_kernel(6), M1, lam=1.0, lam_c=lam_c, alpha=2.0).fit(s, spiral(s), random_spd(rng, 40, 6, 1e-3))
    sq = rng.uniform(-0.1, 1.1, size=25)
    mean, cov = model.predict(sq)
    mean_ref, cov_ref = naive_predict(model, sq)
    assert M1.dist(mean, mean_ref).max() < 1e-8
    np.testing.assert_allclose(cov, cov_ref, atol=1e-8)


def sphere_curve(s):
    return S2().exp(S2().identity(), np.stack([1.2 * s - 0.3, 0.6 * np.sin(4 * s)], -1))


def test_cholesky_prediction_equals_explicit_inverse_on_the_sphere(rng):
    s = np.linspace(0, 1, 30)
    model = KMP(time_kernel(2), S2()).fit(s, sphere_curve(s), random_spd(rng, 30, 2, 1e-3))
    sq = rng.uniform(size=20)
    mean, cov = model.predict(sq)
    mean_ref, cov_ref = naive_predict(model, sq)
    assert S2().dist(mean, mean_ref).max() < 1e-8
    np.testing.assert_allclose(cov, cov_ref, atol=1e-8)


# ----------------------------------------------------------------------------- reproduction
def test_prediction_passes_through_a_precise_reference():
    # an RBF Gram matrix of 50 close points is very ill-conditioned, so lam * Sigma = 1e-8 still
    # smooths a little; a rougher Matern kernel interpolates tighter
    model, s = pose_kmp(sigma=1e-8)
    pos, rot = pose_errors(model.predict(s, return_cov=False), spiral(s))
    assert pos.max() < 1e-4 and rot.max() < 1e-4
    rough = KMP(time_kernel(6, 0.1, "matern32"), M1).fit(s, spiral(s), 1e-8)
    pos, rot = pose_errors(rough.predict(s, return_cov=False), spiral(s))
    assert pos.max() < 1e-6 and rot.max() < 1e-6


def test_a_full_turn_is_reproduced_where_a_single_tangent_space_fails():
    """Fig. 3 / Table I: orientation changes by 2*pi along the trajectory."""
    s = np.linspace(0, 1, 50)
    sq = np.linspace(0, 1, 200)
    truth = spiral(sq)
    model = KMP(time_kernel(6), M1).fit(s, spiral(s), 1e-6)
    pos, rot = pose_errors(model.predict(sq, return_cov=False), truth)
    assert pos.max() < 2e-3 and rot.max() < 5e-3
    # baseline [9]: Euclidean KMP on Log_e(data) with e = identity pose
    e = M1.identity()
    sts = KMP(time_kernel(6), Euclidean(6), mean=np.zeros(6)).fit(s, M1.log(e, spiral(s)), 1e-6)
    pos_sts, rot_sts = pose_errors(M1.exp(e, sts.predict(sq, return_cov=False)), truth)
    assert pos_sts.max() < 2e-3                       # positions are fine either way
    assert rot_sts.max() > 1.0 and rot_sts.mean() > 20 * rot.mean()


def test_predictions_are_valid_poses_with_valid_covariances(rng):
    model, _ = pose_kmp(sigma=1e-3)
    mean, cov = model.predict(rng.uniform(-0.5, 1.5, size=40))
    np.testing.assert_allclose(np.linalg.norm(mean[:, 3:], axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(cov, np.swapaxes(cov, 1, 2), atol=1e-12)
    assert np.linalg.eigvalsh(cov).min() > -1e-9


def test_reference_order_of_quaternion_signs_does_not_matter(rng):
    s = np.linspace(0, 1, 40)
    x = spiral(s)
    flipped = x.copy()
    flipped[rng.uniform(size=40) < 0.5, 3:] *= -1
    a = KMP(time_kernel(6), M1).fit(s, x, 1e-6).predict(np.linspace(0, 1, 77), return_cov=False)
    b = KMP(time_kernel(6), M1).fit(s, flipped, 1e-6).predict(np.linspace(0, 1, 77), return_cov=False)
    assert M1.dist(a, b).max() < 1e-9


def test_several_process_means_handle_more_than_a_full_turn():
    """Section III-A: beyond 360 deg one instance of Log_mu(e) is not enough."""
    s = np.linspace(0, 1, 150)
    sq = np.linspace(0, 1, 400)
    truth = spiral(sq, turns=3.0)
    kern = time_kernel(6, 0.03)
    one = KMP(kern, M1, n_instances=1).fit(s, spiral(s, 3.0), 1e-6)
    many = KMP(kern, M1, n_instances=8).fit(s, spiral(s, 3.0), 1e-6)
    assert pose_errors(one.predict(sq, return_cov=False), truth)[1].max() > 0.5
    pos, rot = pose_errors(many.predict(sq, return_cov=False), truth)
    assert rot.max() < 0.02 and pos.max() < 5e-3


def test_sphere_trajectory_is_reproduced():
    s = np.linspace(0, 1, 40)
    model = KMP(time_kernel(2), S2()).fit(s, sphere_curve(s), 1e-6)
    sq = np.linspace(0, 1, 150)
    assert S2().dist(model.predict(sq, return_cov=False), sphere_curve(sq)).max() < 5e-3


def test_far_from_the_data_the_prediction_returns_to_the_process_mean():
    """Section VII: 'the prediction converges to the process mean e' with full prior uncertainty."""
    model, _ = pose_kmp(alpha=0.5)
    mean, cov = model.predict(np.array([50.0]))
    assert M1.dist(mean[0], model.E[0]) < 1e-9
    np.testing.assert_allclose(cov[0], 0.5 * np.eye(6), atol=1e-9)


# ----------------------------------------------------------------------------- uncertainty
def test_aleatoric_uncertainty_follows_the_reference_covariance():
    s = np.linspace(0, 1, 60)
    sig = np.where(s < 0.5, 1e-4, 1e-1)[:, None, None] * np.eye(6)
    model = KMP(time_kernel(6), M1).fit(s, spiral(s), sig)
    _, cov = model.predict(np.array([0.2, 0.8]))
    assert np.trace(cov[1]) > 20 * np.trace(cov[0])


def test_epistemic_uncertainty_grows_where_data_is_missing():
    """Fig. 12: a gap in the demonstrations must show up as higher covariance."""
    s = np.concatenate([np.linspace(0, 0.35, 25), np.linspace(0.65, 1, 25)])
    model = KMP(time_kernel(6, 0.05), M1).fit(s, spiral(s), 1e-4)
    _, cov = model.predict(np.array([0.2, 0.5, 0.8]))
    tr = np.trace(cov, axis1=1, axis2=2)
    assert tr[1] > 100 * tr[0] and tr[1] > 100 * tr[2]
    assert tr[1] == pytest.approx(6.0, rel=0.05)              # prior variance k(s, s) = 1 per DoF


# ----------------------------------------------------------------------------- via points (Sec. III-B a, V)
def via_pose(model, s, lift=0.1, tilt=-0.35):
    base = model.predict(np.array([s]), return_cov=False)[0]
    return np.concatenate([base[:3] + [0, 0, lift], S3().exp(base[3:], [0, tilt, 0])])


def test_trajectory_passes_through_a_via_point_and_becomes_certain_there():
    """Fig. 3 right: via point 0.1 m above the trajectory, rotated by -0.35 rad about y."""
    model, _ = pose_kmp(sigma=1e-3)
    target = via_pose(model, 0.4)
    _, cov_before = model.predict(np.array([0.4]))
    far_before = model.predict(np.array([0.9]), return_cov=False)
    model.add(np.array([0.4]), target[None], 1e-8)
    mean, cov = model.predict(np.array([0.4]))
    pos, rot = pose_errors(mean, target[None])
    assert pos[0] < 1e-4 and rot[0] < 1e-4
    assert np.trace(cov[0]) < 1e-3 * np.trace(cov_before[0])
    assert M1.dist(model.predict(np.array([0.9]), return_cov=False), far_before)[0] < 1e-3     # local change


def test_loose_via_point_only_pulls_the_trajectory():
    model, _ = pose_kmp(sigma=1e-3)
    target = via_pose(model, 0.4)
    before = model.predict(np.array([0.4]), return_cov=False)[0]
    model.add(np.array([0.4]), target[None], 1e-1)
    after = model.predict(np.array([0.4]), return_cov=False)[0]
    moved = np.linalg.norm(after[:3] - before[:3])
    assert 1e-4 < moved < 0.05                               # "larger covariances: close to the original"


def test_adding_points_equals_refitting_with_them(rng):
    s = np.linspace(0, 1, 40)
    sig = random_spd(rng, 43, 6, 1e-3)
    vs = np.array([0.21, 0.5, 0.83])
    base, _ = pose_kmp()
    vias = np.array([via_pose(base, v, lift=0.05) for v in vs])
    e = base.E[0]
    inc = KMP(time_kernel(6), M1, lam_c=3.0, mean=e).fit(s, spiral(s), sig[:40])
    idx = inc.add(vs, vias, sig[40:])
    full = KMP(time_kernel(6), M1, lam_c=3.0, mean=e).fit(np.concatenate([s, vs]), np.concatenate([spiral(s), vias]),
                                                           sig, align=False)
    np.testing.assert_array_equal(idx, [40, 41, 42])
    sq = np.linspace(0, 1, 60)
    (m1, c1), (m2, c2) = inc.predict(sq), full.predict(sq)
    assert M1.dist(m1, m2).max() < 1e-8
    np.testing.assert_allclose(c1, c2, atol=1e-8)
    np.testing.assert_allclose(inc.chol.matrix(), inc.system_matrix(), atol=1e-9)


@pytest.mark.parametrize("method", ["givens", "qr"])
@pytest.mark.parametrize("drop", [[39], [0], [5, 6, 20], [37, 38, 39]])
def test_removing_points_equals_refitting_without_them(rng, method, drop):
    s = np.linspace(0, 1, 40)
    sig = random_spd(rng, 40, 6, 1e-3)
    e = spiral(np.array([0.5]))[0]
    model = KMP(time_kernel(6), M1, lam_c=3.0, mean=e, remove_method=method).fit(s, spiral(s), sig)
    model.remove(drop)
    keep = np.setdiff1d(np.arange(40), drop)
    ref = KMP(time_kernel(6), M1, lam_c=3.0, mean=e).fit(s[keep], spiral(s[keep]), sig[keep])
    sq = np.linspace(0, 1, 60)
    (m1, c1), (m2, c2) = model.predict(sq), ref.predict(sq)
    assert model.n == len(keep)
    assert M1.dist(m1, m2).max() < 1e-7
    np.testing.assert_allclose(c1, c2, atol=1e-7)


def test_adding_then_removing_via_points_restores_the_model():
    """Section VI-D: a via point is updated by removing the previous one and adding a new one."""
    model, _ = pose_kmp(sigma=1e-3)
    sq = np.linspace(0, 1, 80)
    m0, c0 = model.predict(sq)
    for lift in (0.02, 0.05, 0.08):
        idx = model.add(np.array([0.3, 0.6]), np.array([via_pose(model, 0.3, lift), via_pose(model, 0.6, lift)]))
        assert M1.dist(model.predict(sq, return_cov=False), m0).max() > 1e-3
        model.remove(idx)
    m1, c1 = model.predict(sq)
    assert M1.dist(m0, m1).max() < 1e-9
    np.testing.assert_allclose(c0, c1, atol=1e-9)


def test_via_point_given_with_the_opposite_quaternion_sign_is_the_same_via_point():
    a, _ = pose_kmp()
    b, _ = pose_kmp()
    target = via_pose(a, 0.4)
    flipped = target * np.array([1, 1, 1, -1, -1, -1, -1.0])
    a.add(np.array([0.4]), target[None])
    b.add(np.array([0.4]), flipped[None])
    sq = np.linspace(0, 1, 50)
    assert M1.dist(a.predict(sq, return_cov=False), b.predict(sq, return_cov=False)).max() < 1e-9


# ----------------------------------------------------------------------------- null space (Sec. III-B b)
def heteroscedastic_model():
    s = np.linspace(0, 1, 60)
    sig = np.where(s < 0.5, 1e-5, 1e-1)[:, None, None] * np.eye(6)          # certain first half, loose second half
    return KMP(time_kernel(6), M1).fit(s, spiral(s), sig)


def displacement(model, s, lift=0.1):
    base = model.predict(np.array([s]), return_cov=False)
    target = base + np.array([0, 0, lift, 0, 0, 0, 0])
    moved = model.predict(np.array([s]), return_cov=False, nullspace=NullspaceAction(np.array([s]), target))
    return np.linalg.norm(moved[0, :3] - base[0, :3])


def test_nullspace_action_with_no_displacement_changes_nothing():
    model = heteroscedastic_model()
    sq = np.linspace(0, 1, 40)
    base = model.predict(sq, return_cov=False)
    same = model.predict(sq, return_cov=False,
                         nullspace=NullspaceAction(np.array([0.7]), model.predict(np.array([0.7]), return_cov=False)))
    assert M1.dist(base, same).max() < 1e-9


def test_nullspace_deformation_is_guided_by_the_learned_covariance():
    """Fig. 11: 'larger modifications are required in the lower covariance region'."""
    model = heteroscedastic_model()
    certain, loose = displacement(model, 0.25), displacement(model, 0.75)
    assert 0 < certain < 1e-3 * loose                 # reference covariances differ by 1e4
    # even the loose half is backed by data, so only part of the request passes: this is why the
    # paper scales the requested displacement in practice
    assert 1e-4 < loose < 0.1


def test_nullspace_action_passes_through_where_there_is_no_data():
    s = np.concatenate([np.linspace(0, 0.3, 20), np.linspace(0.7, 1, 20)])
    model = KMP(time_kernel(6, 0.05), M1).fit(s, spiral(s), 1e-5)
    assert displacement(model, 0.5) == pytest.approx(0.1, rel=1e-3)


def test_nullspace_scale_and_covariance():
    model = heteroscedastic_model()
    base, cov = model.predict(np.array([0.75]))
    target = base + np.array([0, 0, 0.1, 0, 0, 0, 0])
    full, cov_full = model.predict(np.array([0.75]), nullspace=NullspaceAction(np.array([0.75]), target))
    half = model.predict(np.array([0.75]), return_cov=False, nullspace=NullspaceAction(np.array([0.75]), target, scale=0.5))
    assert (half[0, 2] - base[0, 2]) == pytest.approx(0.5 * (full[0, 2] - base[0, 2]), rel=1e-6)
    np.testing.assert_allclose(cov, cov_full, atol=1e-12)     # the deformation preserves the learned covariance


def test_nullspace_action_can_rotate():
    model = heteroscedastic_model()
    base = model.predict(np.array([0.8]), return_cov=False)[0]
    target = np.concatenate([base[:3], S3().exp(base[3:], [0, -0.35, 0])])
    moved = model.predict(np.array([0.8]), return_cov=False, nullspace=NullspaceAction(np.array([0.8]), target[None]))[0]
    turn = S3().log(base[3:], moved[3:])
    assert turn[1] < -1e-3 and np.abs(turn[[0, 2]]).max() < 0.1 * abs(turn[1])      # about the requested axis
    assert np.linalg.norm(moved[:3] - base[:3]) < 1e-6


def test_unconstrained_nullspace_action_reaches_a_rotated_target_exactly():
    s = np.concatenate([np.linspace(0, 0.3, 20), np.linspace(0.7, 1, 20)])
    model = KMP(time_kernel(6, 0.05), M1).fit(s, spiral(s), 1e-5)
    base = model.predict(np.array([0.5]), return_cov=False)[0]
    target = np.concatenate([base[:3] + [0.02, 0, 0.1], S3().exp(base[3:], [0.2, -0.35, 0.1])])
    moved = model.predict(np.array([0.5]), return_cov=False, nullspace=NullspaceAction(np.array([0.5]), target[None]))
    assert M1.dist(moved[0], target) < 1e-4           # the nearest data is 4 length scales away
