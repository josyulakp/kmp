"""Riemannian Kernelized Movement Primitive with Cholesky updates (paper Sections III and V).

Given a probabilistic reference D = {s_n, mu_n, Sigma_n} with mu_n on a manifold M and
Sigma_n in the tangent space at mu_n, the KMP predicts for a query s*

    mean        xi(s*)    = Exp_e( -k* (K + lam Sigma)^-1 Log_mu(e) )                  eq. (13)
    covariance  Sigma(s*) = alpha * ( k(s*, s*) - k* (K + lam_c Sigma)^-1 k*^T )       eq. (14), (5)

where e is the process mean.  The paper writes (14) with alpha = 1 and lam_c = lam, which is the
default here; alpha and lam_c are the extra hyperparameters of the original KMP, eq. (5).

Implementation notes
  * All tangent quantities are carried to T_e:  t_n = Log_e(mu_n)  and
    Sigma~_n = R Sigma_n R^T  with R the parallel transport mu_n -> e.  Since transporting
    Log_mu(e) to e gives -Log_e(mu), this is eq. (10)-(13) with k_par, K_par written out.  On
    R^n, S1 and S3 the transport is the identity and the formulas are literally (13)-(14).
  * Covers: the reference is aligned along its order (quaternion signs, angle unwrapping) and
    logs are taken on the cover, so orientation changes beyond 180 deg from e are handled.
    For changes beyond 360 deg use ``n_instances > 1``: several process means are placed along
    the reference and each query uses the one whose anchor is closest in input space, i.e. the
    one whose discontinuity is furthest away.
  * Nothing is inverted: fit/predict follow Algorithm 1, ``add`` Algorithm 2 and ``remove``
    Algorithm 3.
"""
from __future__ import annotations

import numpy as np

from .cholesky import CholFactor
from .gaussian import frechet_mean
from .kernels import Kernel, as_points
from .manifolds import Manifold


def as_covariances(sigma, n, D):
    """Accept a scalar variance, one (D, D) matrix or (n, D, D)."""
    sigma = np.asarray(sigma, float)
    if sigma.ndim == 0:
        return np.broadcast_to(sigma * np.eye(D), (n, D, D)).copy()
    if sigma.ndim == 2:
        return np.broadcast_to(sigma, (n, D, D)).copy()
    if sigma.shape != (n, D, D):
        raise ValueError("covariances must have shape (%d, %d, %d), got %s" % (n, D, D, sigma.shape))
    return sigma.copy()


class KMP:
    def __init__(self, kernel: Kernel, manifold_out: Manifold, lam=1.0, lam_c=None, alpha=1.0,
                 mean=None, n_instances=1, jitter=0.0, remove_method="givens"):
        if kernel.dim_out != manifold_out.dim:
            raise ValueError("kernel output dimension %d != manifold dimension %d" % (kernel.dim_out, manifold_out.dim))
        if n_instances > 1 and not manifold_out.trivial_transport:
            raise NotImplementedError("several process means need a manifold with trivial parallel transport")
        self.kernel, self.M = kernel, manifold_out
        self.lam = float(lam)
        self.lam_c = self.lam if lam_c is None else float(lam_c)
        self.alpha, self.jitter = float(alpha), float(jitter)
        self.n_instances = int(n_instances)
        self.remove_method = remove_method
        self._mean = None if mean is None else np.asarray(mean, float)
        self.D = manifold_out.dim
        self.S = None

    # ------------------------------------------------------------------ bookkeeping
    @property
    def n(self):
        return 0 if self.S is None else len(self.S)

    def _tangent_data(self, MUa, SIGMA):
        """Logs of the (aligned) reference at every process mean, and covariances carried to T_e."""
        T = np.stack([self.M.log(e, MUa, cover=True) for e in self.E], axis=-1)       # (n, D, J)
        R = self.M.transport(MUa, self.E[0][None])
        return T, np.einsum("nab,nbc,ndc->nad", R, SIGMA, R)

    def system_matrix(self, lam=None):
        """K + lam * Sigma, rebuilt from scratch (for checks; the model only updates its factor)."""
        lam = self.lam if lam is None else lam
        A = self.kernel.matrix(self.S, self.S)
        for i in range(self.n):
            s = slice(i * self.D, (i + 1) * self.D)
            A[s, s] += lam * self.SIGMA_e[i]
        return A + self.jitter * np.eye(len(A))

    def _refresh(self):
        self.W = self.chol.solve(self.T.reshape(self.n * self.D, -1))                # alpha of Algorithm 1

    # ------------------------------------------------------------------ fit (Algorithm 1, first two lines)
    def fit(self, S, MU, SIGMA, align=True):
        """S (n, rep_in) inputs, MU (n, rep_out) means, SIGMA scalar | (D, D) | (n, D, D)."""
        S = as_points(S, self.kernel.manifold.rep)
        MU = self.M.project(np.asarray(MU, float))
        n = len(S)
        SIGMA = as_covariances(SIGMA, n, self.D)
        MUa = MU.copy()
        if align:
            for i in range(1, n):
                MUa[i] = self.M.align(MUa[i - 1], MU[i])
        if self._mean is not None:
            self.E = self._mean.reshape(1, -1)
            self.anchors = S[[n // 2]]
        else:
            chunks = np.array_split(np.arange(n), self.n_instances)
            self.E = np.array([frechet_mean(self.M, MUa[c], cover=True, init=MUa[c[len(c) // 2]]) for c in chunks])
            self.anchors = np.array([S[c[len(c) // 2]] for c in chunks])
        self.S, self.MU, self.SIGMA = S, MUa, SIGMA
        self.T, self.SIGMA_e = self._tangent_data(MUa, SIGMA)
        self.chol = CholFactor(self.system_matrix(self.lam))
        self.chol_c = self.chol if self.lam_c == self.lam else CholFactor(self.system_matrix(self.lam_c))
        self._refresh()
        return self

    # ------------------------------------------------------------------ prediction (Algorithm 1, loop)
    def _instance(self, Sq):
        if len(self.E) == 1:
            return np.zeros(len(Sq), int)
        return np.argmin(self.kernel.manifold.dist(Sq[:, None, :], self.anchors[None, :, :]), axis=1)

    def _tangent_mean(self, Sq, Ks=None):
        """-> u (n, D) in T_e of the instance chosen per query, the instance index, and k*."""
        if Ks is None and hasattr(self.kernel, "scalar"):          # separable: no need for the block matrix
            U = np.einsum("qn,ndj->qdj", self.kernel.scalar(Sq, self.S), self.W.reshape(self.n, self.D, -1))
        else:
            Ks = self.kernel.matrix(Sq, self.S) if Ks is None else Ks
            U = (Ks @ self.W).reshape(len(Sq), self.D, -1)
        j = self._instance(Sq)
        return U[np.arange(len(Sq)), :, j], j, Ks

    def predict(self, S_query, return_cov=True, nullspace=None):
        """-> mean (n, rep_out) and, if requested, covariance (n, D, D) in the tangent space of
        each predicted mean.  ``nullspace`` is a NullspaceAction (soft deformation, eq. 15)."""
        Sq = as_points(S_query, self.kernel.manifold.rep)
        Ks = self.kernel.matrix(Sq, self.S) if (return_cov or nullspace is not None) else None
        u, j, Ks = self._tangent_mean(Sq, Ks)
        if nullspace is not None:
            u = u + self._nullspace_shift(Sq, Ks, j, nullspace)
        mean = self.M.exp(self.E[j], u)
        if not return_cov:
            return mean
        V = self.chol_c.solve_lower(Ks.T).reshape(-1, len(Sq), self.D)               # L \ k*^T
        Vt = np.ascontiguousarray(V.transpose(1, 2, 0))                              # (n, D, N D)
        cov = self.alpha * (self.kernel.self_blocks(Sq) - Vt @ Vt.transpose(0, 2, 1))
        R = self.M.transport(self.E[j], mean)                                        # T_e -> T_xi
        cov = np.einsum("nab,nbc,ndc->nad", R, cov, R)
        return mean, 0.5 * (cov + np.swapaxes(cov, 1, 2))

    # ------------------------------------------------------------------ adaptation with via points
    def add(self, S, MU, SIGMA=1e-8):
        """Append reference points, e.g. via points with a small covariance (Algorithm 2).

        Returns the indices of the new points (usable with ``remove``)."""
        S = as_points(S, self.kernel.manifold.rep)
        MU = self.M.project(np.asarray(MU, float).reshape(len(S), -1))
        k = len(S)
        SIGMA = as_covariances(SIGMA, k, self.D)
        near = np.argmin(self.kernel.manifold.dist(S[:, None, :], self.S[None, :, :]), axis=1)
        MUa = self.M.align(self.MU[near], MU)
        T, SIG_e = self._tangent_data(MUa, SIGMA)
        K12 = self.kernel.matrix(self.S, S)
        K22 = self.kernel.matrix(S, S)
        for chol, lam in self._factors():
            A22 = K22 + self.jitter * np.eye(k * self.D)
            for i in range(k):
                s = slice(i * self.D, (i + 1) * self.D)
                A22[s, s] += lam * SIG_e[i]
            chol.append(K12, A22)
        first = self.n
        self.S = np.concatenate([self.S, S])
        self.MU = np.concatenate([self.MU, MUa])
        self.SIGMA = np.concatenate([self.SIGMA, SIGMA])
        self.SIGMA_e = np.concatenate([self.SIGMA_e, SIG_e])
        self.T = np.concatenate([self.T, T])
        self._refresh()
        return np.arange(first, first + k)

    def remove(self, indices):
        """Remove reference points by index (Algorithm 3).  Later points shift down."""
        indices = np.unique(np.asarray(indices, int))
        rows = (indices[:, None] * self.D + np.arange(self.D)[None, :]).ravel()
        for chol, _ in self._factors():
            chol.remove(rows, method=self.remove_method)
        keep = np.setdiff1d(np.arange(self.n), indices)
        self.S, self.MU, self.SIGMA = self.S[keep], self.MU[keep], self.SIGMA[keep]
        self.SIGMA_e, self.T = self.SIGMA_e[keep], self.T[keep]
        self._refresh()

    def _factors(self):
        out = [(self.chol, self.lam)]
        if self.chol_c is not self.chol:
            out.append((self.chol_c, self.lam_c))
        return out

    # ------------------------------------------------------------------ soft null-space deformation
    def _nullspace_shift(self, Sq, Ks, j, action):
        """Second term of eq. (15), per query in T_e of its instance.

            [ k^* - k* Psi K^ ] Kbar^-1 d ,   Psi = (K + lam Sigma)^-1,
            K^ = k(S, S^),  Kbar = k(S^, S^),  k^* = k(s*, S^),
            d_p = scale * ( Log_e(xi^_p) - Log_e(xi(s^_p)) ).

        Where the reference is certain, k* Psi K^ cancels k^* and nothing moves; where it is
        uncertain the deformation passes through.

        The paper writes d_p as the transported Log_xi(xi^).  On S3 it identifies all tangent
        spaces, and adding a body-frame vector of xi to coordinates in T_e then turns about the
        wrong axis once xi is far from e (the two differ by the Jacobian of Exp).  Taking the
        difference directly in T_e agrees with the paper to first order near e, and makes an
        unconstrained action reach its target exactly.
        """
        Sh = as_points(action.S, self.kernel.manifold.rep)
        target = np.asarray(action.target, float).reshape(len(Sh), -1)
        uh, jh, Kh_s = self._tangent_mean(Sh, self.kernel.matrix(Sh, self.S))
        base = self.M.exp(self.E[jh], uh)                                   # prediction before the modification
        target = self.M.align(base, self.M.project(target))
        d = (action.scale * (self.M.log(self.E[jh], target, cover=True) - uh)).reshape(-1)
        K_hat = Kh_s.T                                                      # k(S, S^)
        K_bar = self.kernel.matrix(Sh, Sh) + action.jitter * np.eye(len(d))
        k_hat = self.kernel.matrix(Sq, Sh)
        shift = (k_hat - Ks @ self.chol.solve(K_hat)) @ np.linalg.solve(K_bar, d)
        return shift.reshape(len(Sq), self.D)


class NullspaceAction:
    """Desired poses ``target`` at inputs ``S`` for the uncertainty-aware deformation of eq. (15).

    ``scale`` multiplies the requested displacement ("in practice scaled to achieve the desired
    deformation").  The decorrelation of several actions from [3] is not implemented.
    """

    def __init__(self, S, target, scale=1.0, jitter=1e-10):
        self.S, self.target, self.scale, self.jitter = S, target, float(scale), float(jitter)


def naive_predict(kmp: KMP, S_query):
    """Reference implementation with explicit inverses, eq. (13)-(14) as written (no Cholesky).

    Used by the tests and the timing benchmark as the 'vanilla' baseline.
    """
    Sq = as_points(S_query, kmp.kernel.manifold.rep)
    Ks = kmp.kernel.matrix(Sq, kmp.S)
    inv = np.linalg.inv(kmp.system_matrix(kmp.lam))
    inv_c = inv if kmp.lam_c == kmp.lam else np.linalg.inv(kmp.system_matrix(kmp.lam_c))
    j = kmp._instance(Sq)
    U = (Ks @ inv @ kmp.T.reshape(kmp.n * kmp.D, -1)).reshape(len(Sq), kmp.D, -1)
    mean = kmp.M.exp(kmp.E[j], U[np.arange(len(Sq)), :, j])
    full = Ks @ inv_c @ Ks.T
    D = kmp.D
    cov = np.array([np.eye(D) - full[i * D:(i + 1) * D, i * D:(i + 1) * D] for i in range(len(Sq))]) * kmp.alpha
    R = kmp.M.transport(kmp.E[j], mean)
    return mean, np.einsum("nab,nbc,ndc->nad", R, cov, R)
