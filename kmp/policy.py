"""State-based policies (dynamical systems) with a stabilizing policy (paper Sec. IV-C, VI-C).

A KMP maps the state x on a manifold to a velocity in T_x (input and output dimensions agree, so
a DiagonalKernel gives one epistemic uncertainty per DoF).  Away from the demonstrations the KMP
becomes uncertain and a stabilizing policy that points to the closest known state takes over
through a Gaussian product of the two velocity distributions.

The paper takes the stabilizing policy from its reference [13, eq. (26)], which is not
reproduced there.  The form used here is: constant covariance ``sigma * I`` and a velocity of
magnitude ``speed`` towards the nearest reference state, ramped down linearly inside
``slow_radius`` so that it vanishes on the data instead of chattering.
"""
from __future__ import annotations

import numpy as np

from .kmp import KMP
from .manifolds import Manifold


def fuse_velocities(mus, sigmas):
    """Product of Gaussians in one tangent space: mus (K, ..., D), sigmas (K, ..., D, D)."""
    lam = np.linalg.inv(np.asarray(sigmas, float))
    cov = np.linalg.inv(lam.sum(0))
    mean = np.einsum("...ab,...b->...a", cov, np.einsum("k...ab,k...b->...a", lam, np.asarray(mus, float)))
    return mean, cov


def stabilizing_policy(M: Manifold, x, X_ref, speed=0.5, sigma=0.1, slow_radius=0.05, weights=None):
    """-> velocity (n, D) towards the closest reference state and its covariance (n, D, D).

    ``weights`` (D,) scales the tangent coordinates when measuring distance (e.g. metres vs radians).
    """
    x = np.atleast_2d(np.asarray(x, float))
    w = np.ones(M.dim) if weights is None else np.asarray(weights, float)
    logs = M.log(x[:, None, :], np.asarray(X_ref, float)[None, :, :])               # (n, N, D)
    near = np.argmin(np.linalg.norm(logs * w, axis=-1), axis=1)
    u = logs[np.arange(len(x)), near]
    d = np.linalg.norm(u, axis=-1, keepdims=True)
    vel = u / np.maximum(d, 1e-12) * speed * np.minimum(1.0, d / slow_radius)
    cov = np.broadcast_to(np.asarray(sigma, float) * np.eye(M.dim), (len(x), M.dim, M.dim)).copy()
    return vel, cov


class StatePolicy:
    """velocity(x) = product of the KMP prediction and the stabilizing policy."""

    def __init__(self, kmp: KMP, manifold: Manifold, speed=0.5, sigma=0.1, slow_radius=0.05, weights=None):
        self.kmp, self.M = kmp, manifold
        self.stab = dict(speed=speed, sigma=sigma, slow_radius=slow_radius, weights=weights)

    def learned(self, x):
        return self.kmp.predict(np.atleast_2d(x))

    def stabilizing(self, x):
        return stabilizing_policy(self.M, x, self.kmp.S, **self.stab)

    def velocity(self, x):
        v1, c1 = self.learned(x)
        v2, c2 = self.stabilizing(x)
        return fuse_velocities(np.array([v1, v2]), np.array([c1, c2]))

    def rollout(self, x0, dt, steps):
        """Integrate x <- Exp_x(v dt).  -> states (steps + 1, rep), velocities (steps, D)."""
        xs, vs = [np.asarray(x0, float)], []
        for _ in range(steps):
            v, _ = self.velocity(xs[-1][None])
            vs.append(v[0])
            xs.append(self.M.exp(xs[-1], v[0] * dt))
        return np.array(xs), np.array(vs)
