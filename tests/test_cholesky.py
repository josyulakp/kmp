"""Cholesky updates (Section V): every update must equal a factorization from scratch."""
import numpy as np
import pytest
from scipy.linalg import cholesky

from kmp import CholFactor


def spd(rng, n):
    A = rng.normal(size=(n, n))
    return A @ A.T + n * np.eye(n)


def test_solve_matches_dense_solve(rng):
    A, B = spd(rng, 40), rng.normal(size=(40, 3))
    f = CholFactor(A)
    np.testing.assert_allclose(f.solve(B), np.linalg.solve(A, B), atol=1e-10)
    np.testing.assert_allclose(f.L @ f.solve_lower(B), B, atol=1e-10)
    np.testing.assert_allclose(f.matrix(), A, atol=1e-10)


@pytest.mark.parametrize("n,k", [(30, 1), (30, 6), (5, 18), (60, 18)])
def test_append_equals_refactorization(rng, n, k):
    A = spd(rng, n + k)
    f = CholFactor(A[:n, :n])
    f.append(A[:n, n:], A[n:, n:])
    np.testing.assert_allclose(f.L, cholesky(A, lower=True), atol=1e-9)


def test_append_rejects_a_matrix_that_is_not_positive_definite(rng):
    A = spd(rng, 10)
    f = CholFactor(A)
    with pytest.raises(np.linalg.LinAlgError):
        f.append(A[:, :2], A[:2, :2])          # duplicates existing rows -> singular


@pytest.mark.parametrize("method", ["givens", "qr"])
@pytest.mark.parametrize("rows", [[0], [7], [39], [0, 1, 2], [10, 11, 12, 13, 14, 15], [3, 17, 18, 30],
                                  [34, 35, 36, 37, 38, 39], list(range(0, 40, 2))])
def test_remove_equals_refactorization(rng, method, rows):
    A = spd(rng, 40)
    f = CholFactor(A)
    f.remove(rows, method=method)
    keep = np.setdiff1d(np.arange(40), rows)
    np.testing.assert_allclose(f.L, cholesky(A[np.ix_(keep, keep)], lower=True), atol=1e-9)
    assert np.allclose(f.L, np.tril(f.L)) and np.all(np.diag(f.L) > 0)


def test_removing_trailing_rows_is_a_truncation(rng):
    A = spd(rng, 30)
    f = CholFactor(A)
    L_before = f.L.copy()
    f.remove([27, 28, 29])
    np.testing.assert_array_equal(f.L, L_before[:27, :27])


def test_append_then_remove_restores_the_factor(rng):
    A = spd(rng, 36)
    f = CholFactor(A[:30, :30])
    L0 = f.L.copy()
    f.append(A[:30, 30:], A[30:, 30:])
    f.remove(np.arange(30, 36))
    np.testing.assert_allclose(f.L, L0, atol=1e-12)


def test_random_sequences_of_updates_stay_exact(rng):
    A = spd(rng, 80)
    active = list(range(20))
    f = CholFactor(A[np.ix_(active, active)])
    pool = list(range(20, 80))
    for step in range(40):
        if pool and (step % 2 == 0 or len(active) < 6):
            new = [pool.pop() for _ in range(min(3, len(pool)))]
            f.append(A[np.ix_(active, new)], A[np.ix_(new, new)])
            active += new
        else:
            drop = sorted(rng.choice(len(active), size=2, replace=False))
            f.remove(drop, method=["givens", "qr"][step % 4 == 1])
            active = [a for i, a in enumerate(active) if i not in drop]
        np.testing.assert_allclose(f.matrix(), A[np.ix_(active, active)], atol=1e-8)


def test_remove_checks_its_arguments(rng):
    f = CholFactor(spd(rng, 5))
    with pytest.raises(IndexError):
        f.remove([5])
    with pytest.raises(ValueError):
        f.remove([1], method="nope")
    f.remove([])
    assert f.n == 5
