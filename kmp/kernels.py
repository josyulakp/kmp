"""Matrix-valued kernels on manifolds (paper Section IV).

SeparableKernel   k(s, s') * I                      eq. (18)-(21)  scalar epistemic uncertainty
DiagonalKernel    k(s, s') * K_diag(s, s')          eq. (22)-(23)  one uncertainty per DoF

Both take manifold-valued inputs through the scaled geodesic distance r = ||Log_s(s') / l||.
Geodesic kernels are only positive definite for small enough length scales [29, 30]; use
``max_valid_lengthscale`` to find the limit by sampling, as done for Table II.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln, kve

from .manifolds import Manifold


def rbf(r):
    return np.exp(-0.5 * r ** 2)


def matern32(r):
    a = np.sqrt(3.0) * r
    return (1.0 + a) * np.exp(-a)


def matern52(r):
    a = np.sqrt(5.0) * r
    return (1.0 + a + a ** 2 / 3.0) * np.exp(-a)


def matern(r, nu):
    """General Matern kernel, eq. (21)."""
    r = np.asarray(r, float)
    a = np.sqrt(2.0 * nu) * np.where(r > 1e-12, r, 1.0)
    # evaluated in logs (kve = kv * exp(a)) so that large nu or r do not overflow
    val = np.exp((1.0 - nu) * np.log(2.0) - gammaln(nu) + nu * np.log(a) + np.log(kve(nu, a)) - a)
    return np.where(r > 1e-12, val, 1.0)


def scalar_kernel(kind):
    if callable(kind):
        return kind
    if isinstance(kind, tuple) and kind[0] == "matern":
        return lambda r, nu=float(kind[1]): matern(r, nu)
    return {"rbf": rbf, "matern32": matern32, "matern52": matern52}[kind]


def as_points(S, rep):
    S = np.asarray(S, float)
    if S.ndim == 0:
        S = S.reshape(1, 1)
    elif S.ndim == 1:
        S = S.reshape(-1, 1) if rep == 1 else S.reshape(1, -1)
    if S.shape[1] != rep:
        raise ValueError("expected points of length %d, got shape %s" % (rep, S.shape))
    return S


class Kernel:
    manifold: Manifold
    dim_out: int

    def matrix(self, S1, S2):
        """Block kernel matrix of shape (n1 * dim_out, n2 * dim_out)."""
        raise NotImplementedError

    def self_blocks(self, S):
        """k(s, s) for each s: (n, dim_out, dim_out).  Both kernels here are stationary with k(0) = 1."""
        S = as_points(S, self.manifold.rep)
        return np.broadcast_to(np.eye(self.dim_out), (len(S), self.dim_out, self.dim_out)).copy()

    def _logs(self, S1, S2):
        S1, S2 = as_points(S1, self.manifold.rep), as_points(S2, self.manifold.rep)
        return self.manifold.log(S1[:, None, :], S2[None, :, :])        # (n1, n2, D_in)


class SeparableKernel(Kernel):
    """k(s, s') I  with  k = RBF or Matern of the scaled geodesic distance.

    lengthscale may be a scalar or one value per input tangent dimension.
    """

    def __init__(self, manifold: Manifold, dim_out: int, kind="rbf", lengthscale=1.0):
        self.manifold, self.dim_out = manifold, int(dim_out)
        self.k = scalar_kernel(kind)
        self.lengthscale = np.broadcast_to(np.asarray(lengthscale, float), (manifold.dim,)).copy()

    def scalar(self, S1, S2):
        return self.k(np.linalg.norm(self._logs(S1, S2) / self.lengthscale, axis=-1))

    def matrix(self, S1, S2):
        return np.kron(self.scalar(S1, S2), np.eye(self.dim_out))


class DiagonalKernel(Kernel):
    """k(s, s') * diag_p( k_diag(|Log_s(s')_p| / l_diag_p) ),  eq. (22)-(23).

    Input and output dimensions agree (state-based policies: pose in, twist out).  Requires
    Log_s(s') = -Log_s'(s), which holds on R^n, S1, S3 and their products but not on S2.
    """

    def __init__(self, manifold: Manifold, kind="rbf", lengthscale=1.0, kind_diag=None, lengthscale_diag=1.0):
        if not manifold.antisymmetric_log:
            raise ValueError("diagonal kernels need Log_s(s') = -Log_s'(s); not available on %r "
                             "(use a SeparableKernel)" % manifold)
        self.manifold, self.dim_out = manifold, manifold.dim
        self.k = scalar_kernel(kind)
        self.k_diag = scalar_kernel(kind if kind_diag is None else kind_diag)
        self.lengthscale = np.broadcast_to(np.asarray(lengthscale, float), (manifold.dim,)).copy()
        self.lengthscale_diag = np.broadcast_to(np.asarray(lengthscale_diag, float), (manifold.dim,)).copy()

    def diagonal(self, S1, S2):
        """(n1, n2, D): the diagonal of every kernel block."""
        u = self._logs(S1, S2)
        ks = self.k(np.linalg.norm(u / self.lengthscale, axis=-1))
        return ks[..., None] * self.k_diag(np.abs(u) / self.lengthscale_diag)

    def matrix(self, S1, S2):
        d = self.diagonal(S1, S2)
        n1, n2, D = d.shape
        out = np.zeros((n1, D, n2, D))
        idx = np.arange(D)
        out[:, idx, :, idx] = np.moveaxis(d, -1, 0)
        return out.reshape(n1 * D, n2 * D)


# ----------------------------------------------------------------------------- validity
def min_gram_eigenvalue(kernel: Kernel, S):
    K = kernel.matrix(S, S)
    return float(np.linalg.eigvalsh(0.5 * (K + K.T)).min())


def is_positive_definite(kernel: Kernel, n_points=60, trials=10, rng=None, tol=1e-9, sampler=None):
    """Sample point sets on the kernel's input manifold and check every Gram matrix."""
    rng = np.random.default_rng(0) if rng is None else rng
    sampler = kernel.manifold.random if sampler is None else sampler
    return all(min_gram_eigenvalue(kernel, sampler(n_points, rng)) > -tol for _ in range(trials))


def max_valid_lengthscale(make_kernel, candidates, **kw):
    """Largest length scale in ``candidates`` (ascending) for which every smaller one was valid too.

    make_kernel(l) -> Kernel.  Returns None if even the smallest candidate fails.
    """
    best = None
    for l in candidates:
        if not is_positive_definite(make_kernel(l), **kw):
            break
        best = l
    return best
