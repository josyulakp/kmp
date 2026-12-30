"""Task parameterization and pose charts (paper Sections II-A and III-C).

Charts
  Cartesian     M1 = R^3 x SO(3)            pose (px, py, pz, quat)
  Cylindrical   M2 = S1 x R^2 x SO(3)       (phi, r, z, quat')     quat' relative to the frame turned by phi
  Spherical     M3 = S2 x R^1 x SO(3)       (direction, r, quat')  quat' relative to the frame turned to the direction

  As in Fig. 2 the identity quaternion on M2/M3 means "oriented like the local coordinate
  frame at this position", which is what makes rotationally symmetric tasks compact.

  The paper takes the Jacobians between charts from its reference [13]; here they are computed
  by central differences of  Log(F(Exp_x(u)))  so that any chart works without extra formulas.

Frames
  Frame.apply_gaussian implements eq. (16)-(17):  mu' = Exp_b(A Log_e(mu)),  Sigma' = A Sigma A^T
  with A = blockdiag(R, I).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gaussian import gaussian_product
from .manifolds import (S1, S2, S3, Euclidean, Product, pose_manifold, qconj, qmul, quat_between,
                        quat_to_matrix)

_M1 = pose_manifold()
_NORTH = np.array([0.0, 0.0, 1.0])


def _qz(phi):
    phi = np.asarray(phi, float)
    z = np.zeros_like(phi)
    return np.stack([z, z, np.sin(phi / 2), np.cos(phi / 2)], axis=-1)


class Cartesian:
    name = "M1"
    manifold = _M1

    def from_m1(self, x):
        return np.asarray(x, float)

    def to_m1(self, p):
        return np.asarray(p, float)

    def jacobian(self, x):
        return np.eye(6)

    def gaussian_from_m1(self, mu, sigma):
        return np.asarray(mu, float), np.asarray(sigma, float)


class _Chart(Cartesian):
    def jacobian(self, x, h=1e-6):
        """d Log_F(x)( F(Exp_x(u)) ) / du  at u = 0  (6 x 6); maps M1 tangents to chart tangents."""
        x = np.asarray(x, float)
        p0 = self.from_m1(x)
        J = np.zeros((6, 6))
        for k in range(6):
            u = np.zeros(6)
            u[k] = h
            J[:, k] = (self.manifold.log(p0, self.from_m1(_M1.exp(x, u)))
                       - self.manifold.log(p0, self.from_m1(_M1.exp(x, -u)))) / (2 * h)
        return J

    def gaussian_from_m1(self, mu, sigma):
        """Gaussians on M1 -> the same Gaussians expressed on this chart (first order)."""
        mu, sigma = np.atleast_2d(np.asarray(mu, float)), np.asarray(sigma, float).reshape(-1, 6, 6)
        J = np.array([self.jacobian(m) for m in mu])
        return self.from_m1(mu), np.einsum("nab,nbc,ndc->nad", J, sigma, J)


class Cylindrical(_Chart):
    name = "M2"
    manifold = Product([S1(), Euclidean(2), S3()])

    def from_m1(self, x):
        x = np.asarray(x, float)
        phi = np.arctan2(x[..., 1], x[..., 0])
        r = np.hypot(x[..., 0], x[..., 1])
        q = qmul(qconj(_qz(phi)), x[..., 3:])
        return np.concatenate([phi[..., None], r[..., None], x[..., 2:3], q], axis=-1)

    def to_m1(self, p):
        p = np.asarray(p, float)
        phi, r = p[..., 0], p[..., 1]
        pos = np.stack([r * np.cos(phi), r * np.sin(phi), p[..., 2]], axis=-1)
        return np.concatenate([pos, qmul(_qz(phi), p[..., 3:])], axis=-1)


class Spherical(_Chart):
    name = "M3"
    manifold = Product([S2(), Euclidean(1), S3()])

    def from_m1(self, x):
        x = np.asarray(x, float)
        r = np.linalg.norm(x[..., :3], axis=-1, keepdims=True)
        n = x[..., :3] / r
        q = qmul(qconj(quat_between(_NORTH, n)), x[..., 3:])
        return np.concatenate([n, r, q], axis=-1)

    def to_m1(self, p):
        p = np.asarray(p, float)
        n = p[..., :3]
        return np.concatenate([n * p[..., 3:4], qmul(quat_between(_NORTH, n), p[..., 4:])], axis=-1)


# ----------------------------------------------------------------------------- frames
@dataclass
class Frame:
    """A coordinate origin x_i in SE(3): position (3,) and quaternion (x, y, z, w)."""
    pos: np.ndarray
    quat: np.ndarray

    def __post_init__(self):
        self.pos = np.asarray(self.pos, float)
        self.quat = np.asarray(self.quat, float) / np.linalg.norm(self.quat)

    @property
    def R(self):
        return quat_to_matrix(self.quat)

    @property
    def pose(self):
        return np.concatenate([self.pos, self.quat])

    def apply(self, x):
        """Local pose(s) -> pose(s) in the parent frame."""
        x = np.asarray(x, float)
        return np.concatenate([x[..., :3] @ self.R.T + self.pos, qmul(self.quat, x[..., 3:])], axis=-1)

    def inverse(self):
        return Frame(-self.R.T @ self.pos, qconj(self.quat))

    def compose(self, other: "Frame"):
        """self o other."""
        return Frame(self.R @ other.pos + self.pos, qmul(self.quat, other.quat))

    def to_local(self, x):
        return self.inverse().apply(x)

    def apply_gaussian(self, mu, sigma):
        """eq. (16)-(17) on M1."""
        A = np.eye(6)
        A[:3, :3] = self.R
        u = _M1.log(_M1.identity(), np.asarray(mu, float), cover=True) @ A.T
        return _M1.exp(self.pose, u), np.einsum("ab,...bc,dc->...ad", A, np.asarray(sigma, float), A)


@dataclass
class Fused:
    mean: np.ndarray         # (n, rep) on ``chart.manifold``, relative to ``origin``
    cov: np.ndarray          # (n, 6, 6)
    chart: Cartesian
    origin: Frame
    world: np.ndarray        # (n, 7) fused mean as an M1 pose in the world frame


class TaskParameterizedKMP:
    """Local KMPs, one per task frame, fused by the Riemannian Gaussian product.

    models   KMPs whose outputs are poses relative to their frame, expressed on ``charts[i]``.
    charts   one chart per model; at most one may be Cylindrical/Spherical.  If one is, its frame
             becomes the global origin, the M1 models are moved there with eq. (16)-(17),
             converted to that chart and the product is taken on it (Section III-C).
    """

    def __init__(self, models, charts=None):
        self.models = list(models)
        self.charts = [Cartesian() for _ in self.models] if charts is None else list(charts)
        curved = [i for i, c in enumerate(self.charts) if not type(c) is Cartesian]
        if len(curved) > 1:
            raise ValueError("at most one model may live on M2 or M3")
        self.curved = curved[0] if curved else None

    def predict(self, S_query, frames) -> Fused:
        preds = [m.predict(S_query) for m in self.models]
        if self.curved is None:
            origin, chart = Frame(np.zeros(3), [0, 0, 0, 1.0]), self.charts[0]
            moved = [f.apply_gaussian(mu, sig) for f, (mu, sig) in zip(frames, preds)]
        else:
            c = self.curved
            origin, chart = frames[c], self.charts[c]
            to_origin = origin.inverse()
            moved = []
            for i, (f, (mu, sig)) in enumerate(zip(frames, preds)):
                if i == c:
                    moved.append((mu, sig))
                else:
                    moved.append(chart.gaussian_from_m1(*to_origin.compose(f).apply_gaussian(mu, sig)))
        mus = np.array([m for m, _ in moved])
        sigs = np.array([s for _, s in moved])
        mean, cov = (mus[0], sigs[0]) if len(moved) == 1 else gaussian_product(chart.manifold, mus, sigs)
        return Fused(mean, cov, chart, origin, origin.apply(chart.to_m1(mean)))
