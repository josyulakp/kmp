"""Reproduce the paper's toy evaluations and print the numbers next to the published ones.

    .venv/bin/python benchmarks/paper_checks.py

Table I   pose trajectory with a 2*pi orientation change: 1000 noisy poses -> GMM (5) -> GMR (50)
          -> KMP (RBF, l = 0.1), error against ground truth at 200 queries.
Table IV  100 reference poses on M1: fit, add 3 via points, remove them, predict 500 poses.

Absolute times are not comparable with the paper (parallel C++ with AVX there, NumPy here); the
ratios between the vanilla and the Cholesky variant are.  "inverse" is the original KMP: an
explicit inverse of K + lam Sigma, recomputed whenever a point is added or removed.
"""
import time

import numpy as np

import kmp
from kmp import KMP, Euclidean, SeparableKernel, naive_predict, pose_manifold, reference_from_demonstrations
from kmp.manifolds import S3, qexp

kmp.set_blas_threads(4)          # one thread per core is several times slower at these matrix sizes
M1 = pose_manifold()


def trajectory(s, turns=1.0):
    s = np.asarray(s, float)
    pos = np.stack([s, 0.2 * np.sin(np.pi * s), 0.1 * s], axis=-1)
    return np.concatenate([pos, qexp(np.stack([0 * s, 0 * s, 2 * np.pi * turns * s], -1))], axis=-1)


def errors(a, b):
    return np.linalg.norm(a[:, :3] - b[:, :3], axis=1) * 1e3, np.linalg.norm(S3().log(a[:, 3:], b[:, 3:]), axis=1) * 1e3


def table_1(seed=0):
    rng = np.random.default_rng(seed)
    s = np.repeat(np.linspace(0, 1, 100), 10)
    demos = M1.exp(trajectory(s), rng.normal(size=(1000, 6)) * ([0.0025] * 3 + [0.015] * 3))
    s_ref = np.linspace(0, 1, 50)
    S, MU, SIGMA = reference_from_demonstrations(s, demos, Euclidean(1), M1, s_ref, n_components=5)
    sq = np.linspace(0, 1, 200)
    truth = trajectory(sq)
    kern = SeparableKernel(Euclidean(1), 6, "rbf", 0.1)
    rows = {}
    from kmp import RiemannianGMM
    rows["Riemannian GMR"] = errors(RiemannianGMM(Euclidean(1), M1, 5).fit(s, demos).regress(sq)[0], truth)
    rows["Riemannian KMP"] = errors(KMP(kern, M1).fit(S, MU, SIGMA).predict(sq, return_cov=False), truth)
    e = M1.identity()                                           # single tangent space baseline [9]
    sts = KMP(kern, Euclidean(6), mean=np.zeros(6)).fit(S, M1.log(e, MU), SIGMA, align=False)
    rows["KMP (STS)"] = errors(M1.exp(e, sts.predict(sq, return_cov=False)), truth)
    return rows


def timeit(fn, repeat=20):
    """-> (median, spread) in ms after one warm-up call; the median is robust to a loaded machine."""
    fn()
    out = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1e3)
    return np.median(out), np.std(out)


def table_4(n_ref=100, n_query=500, repeat=20):
    s = np.linspace(0, 1, n_ref)
    ref = trajectory(s, 0.5)
    kern = SeparableKernel(Euclidean(1), 6, "matern52", 0.3)
    sq = np.linspace(0, 1, n_query)
    vs = np.array([0.3, 0.5, 0.7])
    base = KMP(kern, M1).fit(s, ref, 1e-4)
    vias = base.predict(vs, return_cov=False) + np.array([0, 0, 0.05, 0, 0, 0, 0])
    s_all, ref_all = np.concatenate([s, vs]), np.concatenate([ref, vias])
    sig_all = np.concatenate([np.full(n_ref, 1e-4), np.full(3, 1e-8)])[:, None, None] * np.eye(6)

    def vanilla_fit(S=s, X=ref, sig=sig_all[:n_ref]):
        m = KMP.__new__(KMP)
        KMP.__init__(m, kern, M1, mean=base.E[0])
        # everything except the factorization, then an explicit inverse as in the original KMP
        from kmp.kernels import as_points
        m.S, m.MU, m.SIGMA = as_points(S, 1), X, sig
        m.E = base.E
        m.T, m.SIGMA_e = m._tangent_data(X, sig)
        inv = np.linalg.inv(m.system_matrix())
        return m, inv, inv @ m.T.reshape(-1, 1)

    def vanilla_predict(state):
        m, inv, w = state
        Ks = kern.matrix(sq, m.S)
        mean = M1.exp(m.E[0], (Ks @ w).reshape(-1, 6))
        P = (Ks @ inv).reshape(n_query, 6, -1)                      # only the diagonal blocks of k* inv k*^T
        return mean, np.eye(6) - P @ Ks.reshape(n_query, 6, -1).transpose(0, 2, 1)

    state = vanilla_fit()
    model = KMP(kern, M1).fit(s, ref, 1e-4)

    rows = {}
    rows["R. KMP (inverse)"] = dict(
        fit=timeit(vanilla_fit, repeat), add=timeit(lambda: vanilla_fit(s_all, ref_all, sig_all), repeat),
        remove=timeit(vanilla_fit, repeat), predict=timeit(lambda: vanilla_predict(state), repeat))
    t_add, t_rm = [], []
    model.remove(model.add(vs, vias, 1e-8))                     # warm-up
    for _ in range(repeat):
        t = time.perf_counter(); idx = model.add(vs, vias, 1e-8); t_add.append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter(); model.remove(idx); t_rm.append((time.perf_counter() - t) * 1e3)
    rows["cKMP (Cholesky)"] = dict(
        fit=timeit(lambda: KMP(kern, M1).fit(s, ref, 1e-4), repeat), add=(np.median(t_add), np.std(t_add)),
        remove=(np.median(t_rm), np.std(t_rm)), predict=timeit(lambda: model.predict(sq), repeat))
    return rows


if __name__ == "__main__":
    print("Table I  (paper: Riemannian GMR 2.47 mm / 15.27 mrad, Riemannian KMP 2.46 / 15.15, KMP (STS) 2.47 / 269.36)")
    for name, (pos, rot) in table_1().items():
        print("  %-16s position %5.2f +- %4.2f mm   rotation %8.2f +- %7.2f mrad" % (name, pos.mean(), pos.std(), rot.mean(), rot.std()))
    print("\nTable IV (ms, median +- std; paper, C++: R. KMP fit 37.1 add 37.2 remove 34.5 predict 13.3 | cKMP 7.9 / 2.6 / 1.3 / 8.6)")
    for name, row in table_4().items():
        print("  %-17s" % name + "  ".join("%s %6.2f +- %5.2f" % (k, *v) for k, v in row.items()))
