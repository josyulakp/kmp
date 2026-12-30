"""Riemannian manifolds: Exp, Log and parallel transport (paper Section II-A).

Conventions
  * Points are arrays whose last axis has length ``rep``; tangent vectors are coordinates in an
    orthonormal basis and have length ``dim``.  Leading axes broadcast.
  * ``exp(x, u)``         point reached from x along tangent u.
  * ``log(x, y)``         tangent at x pointing to y.
  * ``transport(x, y)``   (dim x dim) rotation matrix R with  v_at_y = R @ v_at_x.
  * Quaternions are ``(x, y, z, w)``; the identity is ``(0, 0, 0, 1)`` as in the paper (Fig. 2).

Covers (Section III-A, last paragraphs)
  S3 covers SO(3) twice and R covers S1.  ``log(x, y, cover=True)`` returns the logarithm on the
  cover (norm up to 2*pi on S3, unbounded on S1) and ``align(ref, x)`` picks the representative
  of x on the cover that is closest to ``ref``.  The KMP uses both to push the discontinuity of
  the log map away from the data.

Theory behind the two class flags
  Tangent vectors at different points live in different vector spaces.  Log_x(y) is a vector at
  x, Log_y(x) is a vector at y, and a covariance attached to x cannot be used at y as it is.
  Parallel transport G(x->y) is the rule that moves a vector from T_x to T_y along the geodesic
  without turning it relative to the manifold.  In orthonormal bases it is a rotation matrix R,
  so vectors move as v' = R v and covariances as S' = R S R^T.

  ``trivial_transport``: R is the identity for every pair of points.
    This is a statement about the manifold AND about the tangent bases chosen on it.  It needs a
    set of basis fields that is defined everywhere and is itself parallel:
      R^n   the same axes everywhere.
      S1    the unit tangent d/d(angle).
      S3    the body-frame axes q * e_i (left translation of the basis at the identity).  This
            is the transport of the flat left-invariant connection of the group.  It has the
            same geodesics as the Levi-Civita connection of the sphere, but Levi-Civita
            transport would also turn a vector by half the geodesic's rotation angle about its
            axis.  The paper and this package use the group version (Section III-C).
      S2    impossible.  No basis field without a singularity exists (hairy ball theorem), and
            transport depends on the path: carrying a vector around a closed loop turns it by
            the solid angle the loop encloses.  ``S2.transport`` therefore returns a real
            rotation.
    When the flag holds, a vector or covariance has the same coordinates in every tangent
    space, so no transport has to be computed.  The KMP relies on it for several process-mean
    instances (``n_instances > 1``), where results from different tangent spaces are mixed.

  ``antisymmetric_log``: Log_x(y) = -Log_y(x) as coordinate vectors.
    Geometrically the two are always related: walking the geodesic backwards gives
    Log_y(x) = -G(x->y) Log_x(y), the reversed velocity carried to the other end.  As numbers
    the two agree up to sign exactly when the transport along that geodesic is the identity:
      R^n   y - x = -(x - y).
      S1    wrap(b - a) = -wrap(a - b).
      S3    log(p^-1 * q) = log((q^-1 * p)^-1) = -log(q^-1 * p).
      S2    fails: the bases at x and y are turned against each other, so the components differ
            by that rotation and not only by the sign.
    The diagonal kernel (eq. 22-23) needs this.  It evaluates one scalar kernel per component
    of Log_s(s'), and a kernel must satisfy k(s, s') = k(s', s)^T.  That holds only if every
    component has the same magnitude in both directions, |Log_s(s')_p| = |Log_s'(s)_p|.

  A Product manifold has a flag only if all its factors have it.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi
_EPS = 1e-12


def wrap_angle(a):
    """Wrap to [-pi, pi)."""
    return (np.asarray(a, dtype=float) + np.pi) % TWO_PI - np.pi


# ----------------------------------------------------------------------------- quaternions
def qmul(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def qconj(q):
    return np.asarray(q, float) * np.array([-1.0, -1.0, -1.0, 1.0])


def qexp(u):
    """Rotation vector (3,) -> unit quaternion."""
    u = np.asarray(u, float)
    th = np.linalg.norm(u, axis=-1, keepdims=True)
    safe = np.where(th > 1e-8, th, 1.0)
    s = np.where(th > 1e-8, np.sin(th / 2) / safe, 0.5 - th ** 2 / 48.0)
    return np.concatenate([u * s, np.cos(th / 2)], axis=-1)


def qlog(q):
    """Unit quaternion -> rotation vector with norm in [0, 2*pi] (no hemisphere flip)."""
    q = np.asarray(q, float)
    v, w = q[..., :3], q[..., 3:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(n, w)
    scale = np.where(n > 1e-10, ang / np.where(n > 1e-10, n, 1.0), 2.0 / np.where(np.abs(w) > 1e-10, w, 1.0))
    return v * scale


def quat_to_matrix(q):
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def quat_between(a, b):
    """Quaternion of the minimal rotation taking unit vector a to unit vector b."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    c = np.sum(a * b, axis=-1, keepdims=True)
    q = np.concatenate([np.cross(a, b), 1.0 + c], axis=-1)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    # antipodal: rotate by pi about any axis perpendicular to a
    alt = np.cross(a, np.where(np.abs(a[..., :1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
    alt = alt / np.linalg.norm(alt, axis=-1, keepdims=True)
    alt = np.concatenate([alt, np.zeros_like(c)], axis=-1)
    return np.where(n > 1e-9, q / np.where(n > 1e-9, n, 1.0), alt)


# ----------------------------------------------------------------------------- base class
class Manifold:
    dim: int            # tangent dimension
    rep: int            # length of the point representation
    antisymmetric_log = True    # Log_x(y) == -Log_y(x) in coordinates (needed by diagonal kernels)
    trivial_transport = True    # parallel transport is the identity in coordinates

    def identity(self):
        raise NotImplementedError

    def exp(self, x, u):
        raise NotImplementedError

    def log(self, x, y, cover=False):
        raise NotImplementedError

    def transport(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        lead = np.broadcast_shapes(x.shape[:-1], y.shape[:-1])
        return np.broadcast_to(np.eye(self.dim), lead + (self.dim, self.dim)).copy()

    def align(self, ref, x):
        """Representative of x (on the cover) closest to ref."""
        return np.asarray(x, float)

    def project(self, x):
        return np.asarray(x, float)

    def random(self, n, rng):
        raise NotImplementedError

    def dist(self, x, y):
        return np.linalg.norm(self.log(x, y), axis=-1)

    def __repr__(self):
        return type(self).__name__


class Euclidean(Manifold):
    def __init__(self, n):
        self.dim = self.rep = int(n)

    def identity(self):
        return np.zeros(self.dim)

    def exp(self, x, u):
        return np.asarray(x, float) + np.asarray(u, float)

    def log(self, x, y, cover=False):
        return np.asarray(y, float) - np.asarray(x, float)

    def random(self, n, rng):
        return rng.normal(size=(n, self.dim))

    def __repr__(self):
        return "R%d" % self.dim


class S1(Manifold):
    """Circle, represented by an angle in [-pi, pi).  Its universal cover is R."""
    dim = rep = 1

    def identity(self):
        return np.zeros(1)

    def exp(self, x, u):
        return wrap_angle(np.asarray(x, float) + np.asarray(u, float))

    def log(self, x, y, cover=False):
        d = np.asarray(y, float) - np.asarray(x, float)
        return d if cover else wrap_angle(d)

    def align(self, ref, x):
        x = np.asarray(x, float)
        return x + TWO_PI * np.round((np.asarray(ref, float) - x) / TWO_PI)

    def project(self, x):
        return wrap_angle(x)

    def random(self, n, rng):
        return rng.uniform(-np.pi, np.pi, size=(n, 1))


class S3(Manifold):
    """Unit quaternions (x, y, z, w) for orientations.

    Tangent spaces are identified through the quaternion product (paper Section III-C):
    ``Exp_q(u) = q * exp(u)`` and ``Log_q(p) = log(q^-1 * p)``, with u a rotation vector in the
    body frame of q.  With this identification parallel transport is the identity (the group's
    left-invariant transport, see the module docstring).
    ``cover=False`` treats q and -q as the same orientation (SO(3), |log| <= pi);
    ``cover=True`` keeps them apart (S3, |log| <= 2*pi).
    """
    dim, rep = 3, 4

    def identity(self):
        return np.array([0.0, 0.0, 0.0, 1.0])

    def exp(self, x, u):
        return self.project(qmul(x, qexp(u)))

    def log(self, x, y, cover=False):
        r = qmul(qconj(x), y)
        if not cover:
            r = np.where(r[..., 3:] < 0, -r, r)
        return qlog(r)

    def align(self, ref, x):
        ref, x = np.broadcast_arrays(np.asarray(ref, float), np.asarray(x, float))
        return np.where(np.sum(ref * x, axis=-1, keepdims=True) < 0, -x, x)

    def project(self, x):
        x = np.asarray(x, float)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    def random(self, n, rng):
        return self.project(rng.normal(size=(n, 4)))


class S2(Manifold):
    """Unit sphere in R^3.

    The tangent basis at x is the basis (e_x, e_y) at the north pole (0, 0, 1) carried to x by
    the minimal rotation; it is discontinuous at the south pole (hairy ball theorem), which is
    where this parameterization has its singularity (paper Section III-D).
    """
    dim, rep = 2, 3
    antisymmetric_log = False
    trivial_transport = False

    def identity(self):
        return np.array([0.0, 0.0, 1.0])

    def basis(self, x):
        """(..., 3, 2) orthonormal tangent basis at x."""
        x = np.asarray(x, float)
        a, b, c = x[..., 0], x[..., 1], x[..., 2]
        ok = (1.0 + c) > 1e-9
        d = np.where(ok, 1.0 + c, 1.0)
        e1 = np.stack([1 - a * a / d, -a * b / d, -a], -1)
        e2 = np.stack([-a * b / d, 1 - b * b / d, -b], -1)
        e1 = np.where(ok[..., None], e1, [1.0, 0.0, 0.0])
        e2 = np.where(ok[..., None], e2, [0.0, -1.0, 0.0])
        return np.stack([e1, e2], axis=-1)

    def exp(self, x, u):
        x = np.asarray(x, float)
        amb = np.einsum("...ij,...j->...i", self.basis(x), np.asarray(u, float))
        th = np.linalg.norm(amb, axis=-1, keepdims=True)
        s = np.where(th > 1e-8, np.sin(th) / np.where(th > 1e-8, th, 1.0), 1.0 - th ** 2 / 6.0)
        return self.project(np.cos(th) * x + s * amb)

    def _log_ambient(self, x, y):
        c = np.clip(np.sum(x * y, axis=-1, keepdims=True), -1.0, 1.0)
        w = y - c * x
        n = np.linalg.norm(w, axis=-1, keepdims=True)
        th = np.arctan2(n, c)
        amb = np.where(n > 1e-12, th / np.where(n > 1e-12, n, 1.0), 1.0) * w
        # exactly antipodal: every direction is a geodesic of length pi; take the first basis vector
        return np.where((n <= 1e-12) & (c < 0), np.pi * self.basis(x)[..., 0], amb)

    def log(self, x, y, cover=False):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        return np.einsum("...ij,...i->...j", self.basis(x), self._log_ambient(x, y))

    def transport(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        R = quat_to_matrix(quat_between(x, y))       # rotation in the plane spanned by x and y
        return np.einsum("...ia,...ij,...jb->...ab", self.basis(y), R, self.basis(x))

    def project(self, x):
        x = np.asarray(x, float)
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    def random(self, n, rng):
        return self.project(rng.normal(size=(n, 3)))


class Product(Manifold):
    """Product manifold: points and tangents are concatenations of the factors'."""

    def __init__(self, factors):
        self.factors = list(factors)
        self.dim = sum(f.dim for f in self.factors)
        self.rep = sum(f.rep for f in self.factors)
        self.antisymmetric_log = all(f.antisymmetric_log for f in self.factors)
        self.trivial_transport = all(f.trivial_transport for f in self.factors)
        r = np.cumsum([0] + [f.rep for f in self.factors])
        d = np.cumsum([0] + [f.dim for f in self.factors])
        self._rs = [slice(r[i], r[i + 1]) for i in range(len(self.factors))]
        self._ds = [slice(d[i], d[i + 1]) for i in range(len(self.factors))]

    def split(self, x):
        x = np.asarray(x, float)
        return [x[..., s] for s in self._rs]

    def split_tangent(self, u):
        u = np.asarray(u, float)
        return [u[..., s] for s in self._ds]

    def _cat(self, parts):
        lead = np.broadcast_shapes(*[p.shape[:-1] for p in parts])
        return np.concatenate([np.broadcast_to(p, lead + p.shape[-1:]) for p in parts], axis=-1)

    def identity(self):
        return np.concatenate([f.identity() for f in self.factors])

    def exp(self, x, u):
        return self._cat([f.exp(a, b) for f, a, b in zip(self.factors, self.split(x), self.split_tangent(u))])

    def log(self, x, y, cover=False):
        return self._cat([f.log(a, b, cover=cover) for f, a, b in zip(self.factors, self.split(x), self.split(y))])

    def transport(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        lead = np.broadcast_shapes(x.shape[:-1], y.shape[:-1])
        out = np.zeros(lead + (self.dim, self.dim))
        for f, s, a, b in zip(self.factors, self._ds, self.split(x), self.split(y)):
            out[..., s, s] = f.transport(a, b)
        return out

    def align(self, ref, x):
        return self._cat([f.align(a, b) for f, a, b in zip(self.factors, self.split(ref), self.split(x))])

    def project(self, x):
        return self._cat([f.project(a) for f, a in zip(self.factors, self.split(x))])

    def random(self, n, rng):
        return np.concatenate([f.random(n, rng) for f in self.factors], axis=-1)

    def __repr__(self):
        return " x ".join(repr(f) for f in self.factors)


def pose_manifold():
    """M1 = R^3 x SO(3): a pose is (px, py, pz, qx, qy, qz, qw)."""
    return Product([Euclidean(3), S3()])
