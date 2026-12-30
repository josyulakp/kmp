"""Kernels (Section IV): closed forms, block structure, symmetry and positive definiteness."""
import numpy as np
import pytest

from kmp import (S1, S2, DiagonalKernel, Euclidean, SeparableKernel, is_positive_definite,
                 max_valid_lengthscale, min_gram_eigenvalue, pose_manifold)
from kmp.kernels import matern, matern32, matern52, rbf


def test_scalar_kernels_match_the_general_matern_formula():
    r = np.linspace(0, 5, 60)
    np.testing.assert_allclose(matern32(r), matern(r, 1.5), atol=1e-12)
    np.testing.assert_allclose(matern52(r), matern(r, 2.5), atol=1e-12)
    np.testing.assert_allclose(matern(r, 40.0), rbf(r), atol=1e-2)         # nu -> inf gives the RBF
    assert np.abs(matern(r, 80.0) - rbf(r)).max() < np.abs(matern(r, 20.0) - rbf(r)).max()
    for k in (rbf, matern32, matern52):
        assert k(np.zeros(1))[0] == 1.0 and np.all(np.diff(k(r)) < 0)


def test_separable_kernel_is_scalar_times_identity(rng):
    k = SeparableKernel(Euclidean(1), dim_out=3, kind="rbf", lengthscale=0.3)
    s1, s2 = rng.uniform(size=7), rng.uniform(size=5)
    K = k.matrix(s1, s2)
    assert K.shape == (21, 15)
    expect = np.exp(-0.5 * ((s1[:, None] - s2[None, :]) / 0.3) ** 2)
    np.testing.assert_allclose(K.reshape(7, 3, 5, 3)[:, 0, :, 0], expect, atol=1e-12)
    np.testing.assert_allclose(K, np.kron(expect, np.eye(3)), atol=1e-12)
    np.testing.assert_allclose(k.self_blocks(s1), np.broadcast_to(np.eye(3), (7, 3, 3)))


def test_per_dimension_lengthscales(rng):
    k = SeparableKernel(Euclidean(2), 1, "rbf", lengthscale=[0.1, 10.0])
    a = np.zeros((1, 2))
    assert k.scalar(a, [[0.2, 0.0]])[0, 0] < 0.2 < 0.99 < k.scalar(a, [[0.0, 0.2]])[0, 0]


def test_kernel_on_manifold_uses_geodesic_distance():
    k = SeparableKernel(S1(), 1, "rbf", lengthscale=0.5)
    near = k.scalar([[3.1]], [[-3.1]])[0, 0]                 # 0.083 rad apart across the wrap
    assert near == pytest.approx(np.exp(-0.5 * ((2 * np.pi - 6.2) / 0.5) ** 2))


def test_diagonal_kernel_blocks_are_diagonal_with_the_stated_entries(rng):
    M = Euclidean(2)
    k = DiagonalKernel(M, "rbf", lengthscale=0.6, lengthscale_diag=0.3)
    s1, s2 = rng.normal(size=(4, 2)), rng.normal(size=(3, 2))
    K = k.matrix(s1, s2).reshape(4, 2, 3, 2)
    for i in range(4):
        for j in range(3):
            u = s2[j] - s1[i]
            expect = np.exp(-0.5 * (u @ u) / 0.36) * np.exp(-0.5 * (u / 0.3) ** 2)      # eq. (22)-(23)
            np.testing.assert_allclose(K[i, :, j, :], np.diag(expect), atol=1e-12)


def test_diagonal_kernel_is_symmetric_and_positive_definite_on_poses(rng):
    M = pose_manifold()
    k = DiagonalKernel(M, "matern32", lengthscale=[0.4] * 3 + [0.8] * 3, lengthscale_diag=[0.15] * 3 + [0.2] * 3)
    S = M.random(25, rng)
    S[:, :3] *= 0.3
    K = k.matrix(S, S)
    np.testing.assert_allclose(K, K.T, atol=1e-12)
    np.testing.assert_allclose(k.matrix(S[:5], S[5:9]), k.matrix(S[5:9], S[:5]).T, atol=1e-12)
    assert min_gram_eigenvalue(k, S) > 0


def test_diagonal_kernel_is_refused_on_s2():
    with pytest.raises(ValueError):
        DiagonalKernel(S2())


def test_euclidean_kernels_are_positive_definite_for_any_lengthscale():
    for l in (0.05, 1.0, 20.0):
        assert is_positive_definite(SeparableKernel(Euclidean(3), 1, "rbf", l), n_points=40, trials=5, tol=1e-8)


def test_geodesic_rbf_on_the_circle_loses_positive_definiteness_for_long_lengthscales():
    """Feragen et al. [29]: on a curved space the geodesic RBF is not PD for every length scale."""
    grid = np.linspace(-np.pi, np.pi, 64, endpoint=False)[:, None]
    assert min_gram_eigenvalue(SeparableKernel(S1(), 1, "rbf", 2.0), grid) < -1e-3
    assert min_gram_eigenvalue(SeparableKernel(S1(), 1, "rbf", 0.1), grid) > 1e-3
    # the Matern 3/2 kernel stays valid for longer length scales than the RBF, as in Table II
    assert min_gram_eigenvalue(SeparableKernel(S1(), 1, "matern32", 0.6), grid) > 1e-4 > 0 > \
        min_gram_eigenvalue(SeparableKernel(S1(), 1, "rbf", 0.6), grid)


def test_max_valid_lengthscale_stops_at_the_first_failure():
    grid_sampler = lambda n, rng: np.linspace(-np.pi, np.pi, n, endpoint=False)[:, None]
    make = lambda l: SeparableKernel(S1(), 1, "rbf", l)
    best = max_valid_lengthscale(make, [0.05, 0.1, 0.3, 1.0, 0.2], n_points=64, trials=1, sampler=grid_sampler, tol=1e-6)
    assert best == 0.3
    assert max_valid_lengthscale(make, [2.0, 0.1], n_points=64, trials=1, sampler=grid_sampler, tol=1e-6) is None
