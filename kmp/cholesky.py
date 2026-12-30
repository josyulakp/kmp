"""Updatable Cholesky factorization (paper Section V and Appendix B-B).

A = L L^T with L lower triangular.  Appending rows/columns reuses L (eq. 26-28); removing
rows/columns restores the triangular form with Givens rotations (Algorithm 3, eq. 46-49).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, qr, solve_triangular
from scipy.linalg.blas import dtrsm


def _trsm(L, B, trans):
    """L \\ B (trans=0) or L^T \\ B (trans=1) with BLAS level 3, which is threaded for many right-hand sides."""
    B = np.asarray(B, float)
    if B.ndim == 1:
        return solve_triangular(L, B, lower=True, trans=trans, check_finite=False)
    return dtrsm(1.0, L, B, lower=1, trans_a=trans)


class CholFactor:
    def __init__(self, A):
        self.L = cholesky(np.asarray(A, float), lower=True)

    @property
    def n(self):
        return self.L.shape[0]

    # ------------------------------------------------------------------ solves, eq. (25)
    def solve_lower(self, B):
        """L \\ B"""
        return _trsm(self.L, B, trans=0)

    def solve(self, B):
        """A^-1 B  by one forward and one backward substitution."""
        return _trsm(self.L, _trsm(self.L, B, trans=0), trans=1)

    def matrix(self):
        return self.L @ self.L.T

    # ------------------------------------------------------------------ append, eq. (26)-(28)
    def append(self, A12, A22):
        """Grow to [[A, A12], [A12^T, A22]].  Cost O(n^2 k) + O(k^3) for k new rows."""
        A12, A22 = np.asarray(A12, float), np.asarray(A22, float)
        n, k = self.n, A22.shape[0]
        L21 = solve_triangular(self.L, A12, lower=True).T                 # L11 L21^T = A12
        L22 = cholesky(A22 - L21 @ L21.T, lower=True)                     # L22 L22^T = A22 - L21 L21^T
        L = np.zeros((n + k, n + k))
        L[:n, :n], L[n:, :n], L[n:, n:] = self.L, L21, L22
        self.L = L

    # ------------------------------------------------------------------ remove, Algorithm 3
    def remove(self, rows, method="givens"):
        """Delete the given rows/columns of A.

        Deleting rows of L leaves M (m x n) with M M^T = A' but entries right of the diagonal
        in every row after the first deleted one.  They are rotated away from the right:
          method='givens'  one Givens rotation per entry, exactly Algorithm 3;
          method='qr'      the same orthogonal reduction done by LAPACK in one call (faster).
        Removing only trailing rows is a plain truncation.
        """
        rows = np.unique(np.asarray(rows, int))
        n = self.n
        if rows.size == 0:
            return
        if rows.min() < 0 or rows.max() >= n:
            raise IndexError("row out of range")
        keep = np.setdiff1d(np.arange(n), rows)
        m = keep.size
        first = int(rows[0])                       # rows before this one are untouched
        if first == m:                             # only trailing rows removed
            self.L = self.L[:m, :m].copy()
            return
        M = self.L[keep, :]
        if method == "givens":
            L = _restore_givens(M, first)
        elif method == "qr":
            L = np.zeros((m, m))
            L[:, :first] = M[:, :first]
            R = qr(M[first:, first:].T, mode="economic")[1]              # block = R^T Q^T
            sign = np.where(np.diag(R) < 0, -1.0, 1.0)
            L[first:, first:] = (R * sign[:, None]).T
        else:
            raise ValueError(method)
        self.L = L


def _restore_givens(M, first=0):
    """Right-multiply M (m x n, n >= m) by Givens rotations until it is lower triangular."""
    M = M.copy()
    m, n = M.shape
    for i in range(first, m):
        nz = np.nonzero(M[i, i + 1:])[0]
        if nz.size == 0:
            continue
        for j in range(i + 1 + nz[-1], i, -1):     # furthest entry first, eq. (48)
            a, b = M[i, j - 1], M[i, j]
            r = np.hypot(a, b)
            if r == 0.0:
                continue
            c, s = a / r, b / r                    # eq. (49)
            left, right = M[i:, j - 1].copy(), M[i:, j].copy()
            M[i:, j - 1] = c * left + s * right
            M[i:, j] = -s * left + c * right
            M[i, j] = 0.0
    L = M[:, :m]
    return L * np.where(np.diag(L) < 0, -1.0, 1.0)[None, :]      # canonical: positive diagonal
