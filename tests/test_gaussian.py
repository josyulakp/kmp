"""Riemannian Gaussians, mixture model and regression (the source of the probabilistic reference)."""
import numpy as np
import pytest

from conftest import pose_errors, random_spd, spiral
from kmp import (S2, S3, Euclidean, RiemannianGMM, frechet_mean, gaussian_logpdf, gaussian_product,
                 pose_manifold, reference_from_demonstrations)
from kmp.manifolds import qexp


def test_frechet_mean_in_euclidean_space_is_the_weighted_average(rng):
    X, w = rng.normal(size=(30, 3)), rng.uniform(size=30)
    np.testing.assert_allclose(frechet_mean(Euclidean(3), X, w), w @ X / w.sum(), atol=1e-12)


def test_frechet_mean_recovers_the_centre_of_symmetric_points(manifold, rng):
    c = manifold.random(1, rng)[0]
    u = 0.3 * rng.normal(size=(20, manifold.dim))
    X = np.concatenate([manifold.exp(c, u), manifold.exp(c, -u)])
    assert manifold.dist(frechet_mean(manifold, X), c) < 1e-9


def test_frechet_mean_of_rotations_is_not_the_normalised_average():
    q = qexp(np.array([[0, 0, 0.0], [0, 0, 3.0], [0, 0, -3.0]]))          # third one is past pi from the first
    m = frechet_mean(S3(), q, init=q[0])
    assert np.linalg.norm(S3().log(q, m), axis=1).max() < np.pi
    g = np.sum(S3().log(m, q), axis=0)
    np.testing.assert_allclose(g, 0, atol=1e-9)                           # stationarity of the Karcher mean


def test_logpdf_matches_scipy_in_euclidean_space(rng):
    from scipy.stats import multivariate_normal
    mu, sig = rng.normal(size=3), random_spd(rng, 1, 3)[0]
    X = rng.normal(size=(10, 3))
    np.testing.assert_allclose(gaussian_logpdf(Euclidean(3), X, mu, sig), multivariate_normal(mu, sig).logpdf(X), atol=1e-10)


def test_gaussian_product_in_euclidean_space_matches_the_closed_form(rng):
    mus, sigs = rng.normal(size=(3, 4)), random_spd(rng, 3, 4)
    lam = np.linalg.inv(sigs)
    cov = np.linalg.inv(lam.sum(0))
    mean = cov @ np.einsum("kab,kb->a", lam, mus)
    m, c = gaussian_product(Euclidean(4), mus, sigs)
    np.testing.assert_allclose(m, mean, atol=1e-10)
    np.testing.assert_allclose(c, cov, atol=1e-10)


def test_gaussian_product_on_a_manifold_is_between_its_factors_and_more_certain(manifold, rng):
    a = manifold.random(1, rng)[0]
    b = manifold.exp(a, 0.4 * rng.normal(size=manifold.dim) / np.sqrt(manifold.dim))
    sig = 0.05 * np.eye(manifold.dim)
    m, c = gaussian_product(manifold, np.array([a, b]), np.array([sig, sig]))
    assert manifold.dist(a, m) == pytest.approx(manifold.dist(a, b) / 2, rel=1e-5)
    assert manifold.dist(b, m) == pytest.approx(manifold.dist(a, b) / 2, rel=1e-5)
    np.testing.assert_allclose(c, sig / 2, atol=1e-8)
    tight = 1e-6 * np.eye(manifold.dim)                                   # a certain factor wins
    m2, _ = gaussian_product(manifold, np.array([a, b]), np.array([sig, tight]))
    assert manifold.dist(m2, b) < 1e-4


def test_gaussian_product_is_batched(rng):
    M = pose_manifold()
    mus = np.stack([M.random(7, rng), M.random(7, rng)])
    mus[..., 3:] = S3().align(mus[0, :, 3:], mus[..., 3:])
    sigs = np.stack([random_spd(rng, 7, 6, 0.1), random_spd(rng, 7, 6, 0.1)])
    m, c = gaussian_product(M, mus, sigs)
    assert m.shape == (7, 7) and c.shape == (7, 6, 6)
    m3, c3 = gaussian_product(M, mus[:, 3], sigs[:, 3])
    assert M.dist(m[3], m3) < 1e-9
    np.testing.assert_allclose(c[3], c3, atol=1e-9)


def test_gmm_recovers_two_well_separated_clusters(rng):
    a = rng.multivariate_normal([0, 0], [[0.02, 0.01], [0.01, 0.03]], size=600)
    b = rng.multivariate_normal([3, 1], [[0.05, -0.02], [-0.02, 0.02]], size=400)
    X = np.concatenate([a, b])
    gmm = RiemannianGMM(Euclidean(1), Euclidean(1), n_components=2).fit(X[:, :1], X[:, 1:])
    order = np.argsort(gmm.means[:, 0])
    np.testing.assert_allclose(gmm.means[order], [[0, 0], [3, 1]], atol=0.03)
    np.testing.assert_allclose(gmm.priors[order], [0.6, 0.4], atol=1e-6)
    np.testing.assert_allclose(gmm.covs[order][0], [[0.02, 0.01], [0.01, 0.03]], atol=5e-3)


def test_gmr_with_one_gaussian_is_linear_gaussian_conditioning(rng):
    L = rng.normal(size=(3, 3))
    cov = L @ L.T + 0.1 * np.eye(3)
    Z = rng.multivariate_normal([1.0, -1.0, 0.5], cov, size=4000)
    gmm = RiemannianGMM(Euclidean(1), Euclidean(2), 1).fit(Z[:, :1], Z[:, 1:])
    mu, c = gmm.means[0], gmm.covs[0]
    sq = np.array([[0.2], [1.7]])
    mean, sigma = gmm.regress(sq)
    np.testing.assert_allclose(mean, mu[1:] + (sq - mu[0]) * c[1:, 0] / c[0, 0], atol=1e-10)
    np.testing.assert_allclose(sigma[0], c[1:, 1:] - np.outer(c[1:, 0], c[0, 1:]) / c[0, 0], atol=1e-10)


def test_gmr_on_poses_tracks_a_full_turn(rng):
    """1000 noisy poses from a trajectory that rotates by 2*pi -> 5 Gaussians -> 50 reference poses."""
    M = pose_manifold()
    s = np.repeat(np.linspace(0, 1, 100), 10)
    X = M.exp(spiral(s), rng.normal(size=(1000, 6)) * ([0.0025] * 3 + [0.015] * 3))
    sq = np.linspace(0.02, 0.98, 50)
    S, MU, SIGMA = reference_from_demonstrations(s, X, Euclidean(1), M, sq, n_components=5)
    pos, rot = pose_errors(MU, spiral(sq))
    assert pos.mean() < 0.01 and rot.mean() < 0.03
    assert S.shape == (50, 1) and SIGMA.shape == (50, 6, 6)
    assert np.all(np.linalg.eigvalsh(SIGMA) > 0)
    np.testing.assert_allclose(np.linalg.norm(MU[:, 3:], axis=1), 1.0, atol=1e-12)


def test_gmr_covariance_reflects_the_spread_of_the_demonstrations(rng):
    """Aleatoric uncertainty: demonstrations that disagree more give a larger covariance there."""
    s = np.tile(np.linspace(0, 1, 100), 20)
    spread = 0.005 + 0.1 * s                                  # demonstrations fan out towards s = 1
    y = np.sin(2 * s) + spread * rng.normal(size=s.size)
    _, _, sig = reference_from_demonstrations(s, y[:, None], Euclidean(1), Euclidean(1), np.array([0.1, 0.9]), 6)
    assert sig[1, 0, 0] > 20 * sig[0, 0, 0]


def test_gmm_on_the_sphere_keeps_means_on_the_manifold(rng):
    M = S2()
    s = np.repeat(np.linspace(0, 1, 60), 5)
    centre = M.exp(M.identity(), np.stack([0.8 * s, 0.5 * np.sin(3 * s)], -1))
    X = M.exp(centre, 0.02 * rng.normal(size=(300, 2)))
    gmm = RiemannianGMM(Euclidean(1), M, 4).fit(s, X)
    np.testing.assert_allclose(np.linalg.norm(gmm.means[:, 1:], axis=1), 1.0, atol=1e-12)
    mu, sig = gmm.regress(np.linspace(0.05, 0.95, 20))
    truth = M.exp(M.identity(), np.stack([0.8 * np.linspace(0.05, 0.95, 20), 0.5 * np.sin(3 * np.linspace(0.05, 0.95, 20))], -1))
    assert M.dist(mu, truth).mean() < 0.03
    assert sig.shape == (20, 2, 2)
