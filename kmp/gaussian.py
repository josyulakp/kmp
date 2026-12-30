"""Riemannian Gaussians: Frechet mean, product, mixture model and regression (paper Sec. II).

These produce the probabilistic reference D = {s_n, mu_n, Sigma_n} that a KMP is fitted to.
A covariance always lives in the tangent space of its own mean.
"""
from __future__ import annotations

import numpy as np

from .manifolds import Manifold, Product


def _sym(a):
    return 0.5 * (a + np.swapaxes(a, -1, -2))


def frechet_mean(M: Manifold, X, weights=None, cover=False, n_iter=50, tol=1e-12, init=None):
    """Weighted Frechet (Karcher) mean of the points X (n, rep)."""
    X = np.asarray(X, float)
    w = np.full(len(X), 1.0 / len(X)) if weights is None else np.asarray(weights, float) / np.sum(weights)
    m = X[int(np.argmax(w))].copy() if init is None else np.asarray(init, float)
    for _ in range(n_iter):
        d = w @ M.log(m, X, cover=cover)
        m = M.exp(m, d)
        if np.linalg.norm(d) < tol:
            break
    return m


def gaussian_logpdf(M: Manifold, X, mu, sigma):
    """Log of the Riemannian Gaussian density, eq. (1)."""
    u = M.log(mu, X)
    sol = np.linalg.solve(sigma, u.T).T
    _, logdet = np.linalg.slogdet(sigma)
    return -0.5 * (np.sum(u * sol, axis=-1) + M.dim * np.log(2 * np.pi) + logdet)


def gaussian_product(M: Manifold, mus, sigmas, n_iter=30, tol=1e-12):
    """Product of K Riemannian Gaussians [4].

    mus (K, ..., rep), sigmas (K, ..., D, D) -> mean (..., rep), covariance (..., D, D).
    Used to fuse the predictions of task-parameterized models (Section III-C).
    """
    mus, sigmas = np.asarray(mus, float), np.asarray(sigmas, float)
    lam = np.linalg.inv(sigmas)

    def precisions(x):
        R = M.transport(mus, x[None])                       # T_mu_k -> T_x
        return np.einsum("k...ab,k...bc,k...dc->k...ad", R, lam, R)

    x = mus[0].copy()
    for _ in range(n_iter):
        lam_x = precisions(x)
        u = M.log(x[None], mus)
        delta = np.linalg.solve(lam_x.sum(0), np.einsum("k...ab,k...b->...a", lam_x, u)[..., None])[..., 0]
        x = M.exp(x, delta)
        if np.max(np.abs(delta)) < tol:
            break
    return x, _sym(np.linalg.inv(precisions(x).sum(0)))


class RiemannianGMM:
    """Gaussian mixture model on  M_in x M_out  with Gaussian mixture regression (GMR).

    fit(S, X)      EM with on-manifold means and tangent-space covariances [4].
    regress(S*)    conditional p(xi | s), eq. (3), using the on-manifold conditioning of
                   Appendix A-A, then moment-matched to one Gaussian per query.
    """

    def __init__(self, manifold_in: Manifold, manifold_out: Manifold, n_components=5, reg=1e-8):
        self.m_in, self.m_out = manifold_in, manifold_out
        self.joint = Product([manifold_in, manifold_out])
        self.K, self.reg = int(n_components), float(reg)
        self.di = manifold_in.dim
        self.priors = self.means = self.covs = None

    # ------------------------------------------------------------------ fitting
    def _stack(self, S, X):
        S = np.asarray(S, float)
        S = S.reshape(len(S), -1)
        return np.concatenate([S, np.asarray(X, float)], axis=1)

    def _m_step(self, Z, resp, init_means=None):
        D = self.joint.dim
        means, covs = [], []
        for k in range(self.K):
            w = resp[:, k]
            m = frechet_mean(self.joint, Z, w, init=None if init_means is None else init_means[k])
            u = self.joint.log(m, Z)
            covs.append(_sym((u * w[:, None]).T @ u / w.sum()) + self.reg * np.eye(D))
            means.append(m)
        self.means, self.covs = np.array(means), np.array(covs)
        self.priors = resp.sum(0) / resp.sum()

    def _log_resp(self, Z):
        lp = np.stack([np.log(self.priors[k]) + gaussian_logpdf(self.joint, Z, self.means[k], self.covs[k])
                       for k in range(self.K)], axis=1)
        mx = lp.max(1, keepdims=True)
        ll = mx[:, 0] + np.log(np.exp(lp - mx).sum(1))
        return lp - ll[:, None], ll.sum()

    def fit(self, S, X, n_iter=100, tol=1e-6, init="bins", rng=None):
        """init='bins': equal-count bins along the first input coordinate (good for time-driven
        data); init='kmeans': Riemannian k-means from random seeds."""
        Z = self._stack(S, X)
        n = len(Z)
        resp = np.zeros((n, self.K))
        if init == "bins":
            order = np.argsort(Z[:, 0], kind="stable")
            for k, idx in enumerate(np.array_split(order, self.K)):
                resp[idx, k] = 1.0
        elif init == "kmeans":
            rng = np.random.default_rng(0) if rng is None else rng
            cent = Z[rng.choice(n, self.K, replace=False)]
            for _ in range(20):
                lab = np.argmin(np.stack([self.joint.dist(c, Z) for c in cent], 1), axis=1)
                cent = np.array([frechet_mean(self.joint, Z[lab == k]) if np.any(lab == k) else cent[k]
                                 for k in range(self.K)])
            resp[np.arange(n), lab] = 1.0
        else:
            raise ValueError(init)
        resp += 1e-12
        self._m_step(Z, resp)
        last = -np.inf
        for _ in range(n_iter):
            logr, ll = self._log_resp(Z)
            self._m_step(Z, np.exp(logr) + 1e-300, init_means=self.means)
            if abs(ll - last) < tol * abs(ll):
                break
            last = ll
        self.log_likelihood_ = ll
        return self

    # ------------------------------------------------------------------ regression
    def regress(self, S_query, n_iter=20):
        """-> means (n, rep_out), covariances (n, D_out, D_out), each in the tangent space of its mean."""
        Sq = np.asarray(S_query, float)
        Sq = Sq.reshape(len(Sq), -1)
        n, di, Mo = len(Sq), self.di, self.m_out
        ri = self.m_in.rep
        xi_k, cov_k, logh = [], [], []
        for k in range(self.K):
            mu_i, mu_o = self.means[k, :ri], self.means[k, ri:]
            s_ii, s_io = self.covs[k, :di, :di], self.covs[k, :di, di:]
            s_oi, s_oo = self.covs[k, di:, :di], self.covs[k, di:, di:]
            u_in = self.m_in.log(mu_i, Sq)                                   # (n, di)
            shift = np.linalg.solve(s_ii, u_in.T).T @ s_oi.T                 # Sigma_OI Sigma_II^-1 Log(s)
            cond = s_oo - s_oi @ np.linalg.solve(s_ii, s_io)
            xi = np.broadcast_to(mu_o, (n, Mo.rep)).copy()
            for _ in range(n_iter):                                          # eq. (36)
                R = Mo.transport(xi, mu_o)                                   # T_xi -> T_muO
                eps = np.einsum("nba,nb->na", R, shift - Mo.log(mu_o, xi))
                xi = Mo.exp(xi, eps)
                if np.max(np.abs(eps)) < 1e-12:
                    break
            R = Mo.transport(xi, mu_o)
            xi_k.append(xi)
            cov_k.append(np.einsum("nba,bc,ncd->nad", R, cond, R))           # eq. (37)
            logh.append(np.log(self.priors[k]) + gaussian_logpdf(self.m_in, Sq, mu_i, s_ii))
        xi_k, cov_k, logh = np.array(xi_k), np.array(cov_k), np.array(logh)  # (K, n, ...)
        h = np.exp(logh - logh.max(0))
        h /= h.sum(0)
        # moment matching on the manifold
        m = xi_k[np.argmax(h, axis=0), np.arange(n)]
        for _ in range(n_iter):
            d = np.einsum("kn,knd->nd", h, Mo.log(m[None], xi_k))
            m = Mo.exp(m, d)
            if np.max(np.abs(d)) < 1e-12:
                break
        u = Mo.log(m[None], xi_k)
        R = Mo.transport(xi_k, m[None])
        cov = np.einsum("kn,knab,knbc,kndc->nad", h, R, cov_k, R) + np.einsum("kn,kna,knb->nab", h, u, u)
        return m, _sym(cov)


def reference_from_demonstrations(S, X, manifold_in, manifold_out, s_query, n_components=5, **fit_kw):
    """Demonstration samples -> probabilistic reference (S, MU, SIGMA) via GMM + GMR."""
    gmm = RiemannianGMM(manifold_in, manifold_out, n_components).fit(S, X, **fit_kw)
    mu, sigma = gmm.regress(s_query)
    s_query = np.asarray(s_query, float)
    return s_query.reshape(len(s_query), -1), mu, sigma
