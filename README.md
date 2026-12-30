# kmp

Riemannian Kernelized Movement Primitives in NumPy and SciPy: an implementation of
"Fast Non-Parametric Heteroscedastic Imitation Learning With Geometric Priors"
(Mühlbauer et al., arXiv:2610.08650). The manifold operations are written from scratch.

Documentation with the math and interactive demos: https://josyulakp.github.io/kmp/

## Install

```bash
python -m venv .venv
.venv/bin/pip install -e ".[test]"
```

## Use

```python
import numpy as np
from kmp import Euclidean, pose_manifold, reference_from_demonstrations, SeparableKernel, KMP

# S: (n, 1) phase in 0..1, X: (n, 7) poses as xyz + quaternion (x, y, z, w), all demonstrations stacked
M_in, M_out = Euclidean(1), pose_manifold()
S_ref, MU, SIGMA = reference_from_demonstrations(S, X, M_in, M_out, np.linspace(0, 1, 100), n_components=8)

model = KMP(SeparableKernel(M_in, 6, "matern52", lengthscale=0.1), M_out).fit(S_ref, MU, SIGMA)
mean, cov = model.predict(np.linspace(0, 1, 500))
```

## Layout

| Path | Contents |
|---|---|
| `kmp/manifolds.py` | Exp, Log and parallel transport on Rⁿ, S¹, S², S³ and products |
| `kmp/gaussian.py` | Fréchet mean, Gaussian product, Riemannian GMM and GMR |
| `kmp/kernels.py` | separable and diagonal matrix-valued kernels |
| `kmp/cholesky.py` | Cholesky factor with append and remove updates |
| `kmp/kmp.py` | the movement primitive: fit, predict, via points, null-space actions |
| `kmp/task_param.py` | frames, charts and fusion of local models |
| `kmp/policy.py` | state-based policies fused with a stabilizing policy |
| `tests/` | 192 tests (`.venv/bin/python -m pytest`) |
| `benchmarks/` | scripts that reproduce the paper's Table I and IV and the figures in `figures/` |

## Limits

- CPU only; there is no GPU path.
- Prediction with covariance is not faster than an explicit inverse in NumPy.
- The paper's robot experiments are not reproduced.
