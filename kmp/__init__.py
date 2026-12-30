"""Riemannian Kernelized Movement Primitives.

Implementation of "Fast Non-Parametric Heteroscedastic Imitation Learning With Geometric Priors"
(Muhlbauer et al., arXiv:2610.08650).

  manifolds    Exp / Log / parallel transport on R^n, S1, S2, S3 and products      (Sec. II-A)
  gaussian     Frechet mean, Gaussian product, Riemannian GMM and GMR              (Sec. II-B)
  kernels      separable and diagonal matrix-valued kernels on manifolds           (Sec. IV)
  cholesky     Cholesky factor with append / remove updates                        (Sec. V)
  kmp          the movement primitive: fit, predict, via points, null space        (Sec. III-A, III-B)
  task_param   frames, charts M1/M2/M3 and fusion of local models                  (Sec. III-C)
  policy       state-based policies fused with a stabilizing policy                (Sec. IV-C)
"""
from .cholesky import CholFactor
from .gaussian import (RiemannianGMM, frechet_mean, gaussian_logpdf, gaussian_product,
                       reference_from_demonstrations)
from .kernels import (DiagonalKernel, SeparableKernel, is_positive_definite, max_valid_lengthscale,
                      min_gram_eigenvalue)
from .kmp import KMP, NullspaceAction, naive_predict
from .manifolds import S1, S2, S3, Euclidean, Manifold, Product, pose_manifold
from .policy import StatePolicy, fuse_velocities, stabilizing_policy
from .task_param import Cartesian, Cylindrical, Frame, Spherical, TaskParameterizedKMP



def set_blas_threads(n=4):
    """Limit the BLAS thread pool for this process.

    The matrices here are small (N * D ~ 600); on a many-core machine the default of one thread per
    core makes every solve several times slower than 2-4 threads do.  Not applied automatically
    because it changes a process-wide setting.  Needs the ``threadpoolctl`` package.
    """
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=int(n), user_api="blas")


__all__ = [
    "set_blas_threads",
    "CholFactor", "RiemannianGMM", "frechet_mean", "gaussian_logpdf", "gaussian_product",
    "reference_from_demonstrations", "DiagonalKernel", "SeparableKernel", "is_positive_definite",
    "max_valid_lengthscale", "min_gram_eigenvalue", "KMP", "NullspaceAction", "naive_predict",
    "S1", "S2", "S3", "Euclidean", "Manifold", "Product", "pose_manifold", "StatePolicy",
    "fuse_velocities", "stabilizing_policy", "Cartesian", "Cylindrical", "Frame", "Spherical",
    "TaskParameterizedKMP",
]
