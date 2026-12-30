import numpy as np
import pytest

from kmp import S1, S2, S3, Euclidean, Product, pose_manifold
from kmp.manifolds import qexp


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


MANIFOLDS = {
    "R3": Euclidean(3),
    "S1": S1(),
    "S2": S2(),
    "S3": S3(),
    "M1": pose_manifold(),
    "M2": Product([S1(), Euclidean(2), S3()]),
    "M3": Product([S2(), Euclidean(1), S3()]),
}


@pytest.fixture(params=list(MANIFOLDS))
def manifold(request):
    return MANIFOLDS[request.param]


def random_spd(rng, n, D, scale=1.0):
    A = rng.normal(size=(n, D, D))
    return scale * (A @ np.swapaxes(A, 1, 2) / D + 0.2 * np.eye(D))


def spiral(s, turns=1.0):
    """Ground-truth pose trajectory: a gentle arc with a rotation of ``turns`` full turns about z."""
    s = np.asarray(s, float)
    pos = np.stack([s, 0.2 * np.sin(np.pi * s), 0.1 * s], axis=-1)
    quat = qexp(np.stack([0 * s, 0 * s, 2 * np.pi * turns * s], axis=-1))
    return np.concatenate([pos, quat], axis=-1)


def pose_errors(a, b):
    """Position error (m) and rotation error (rad, treating q and -q as equal)."""
    return np.linalg.norm(a[:, :3] - b[:, :3], axis=1), np.linalg.norm(S3().log(a[:, 3:], b[:, 3:]), axis=1)
