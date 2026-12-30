"""End-to-end reproductions of the paper's toy evaluations (run the numbers: benchmarks/paper_checks.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import paper_checks  # noqa: E402

pytestmark = pytest.mark.slow


def test_table_1_riemannian_kmp_matches_gmr_and_beats_the_single_tangent_space():
    """Demonstrations -> GMM -> GMR reference -> KMP, on a trajectory turning by 2*pi (Sec. III-D)."""
    rows = paper_checks.table_1(seed=0)
    pos_gmr, rot_gmr = rows["Riemannian GMR"]
    pos_kmp, rot_kmp = rows["Riemannian KMP"]
    pos_sts, rot_sts = rows["KMP (STS)"]
    assert pos_kmp.mean() < 5.0 and rot_kmp.mean() < 20.0                  # mm, mrad: at the noise level of the data
    assert abs(pos_kmp.mean() - pos_gmr.mean()) < 1.0                      # "comparable performance" to the reference
    assert abs(rot_kmp.mean() - rot_gmr.mean()) < 5.0
    assert rot_sts.mean() > 10 * rot_kmp.mean() and rot_sts.max() > 1000   # the STS baseline loses the orientation
    assert pos_sts.mean() < 10.0                                           # ... but not the position


def test_table_1_holds_for_other_noise_draws():
    for seed in (1, 2):
        rows = paper_checks.table_1(seed=seed)
        assert rows["Riemannian KMP"][1].mean() < 20.0 < rows["KMP (STS)"][1].mean()


def test_table_4_cholesky_updates_are_faster_than_recomputing_the_inverse():
    """Only the ordering is asserted, with a wide margin, so the test is not sensitive to machine load."""
    rows = paper_checks.table_4(repeat=8)
    naive, chol = rows["R. KMP (inverse)"], rows["cKMP (Cholesky)"]
    assert chol["fit"][0] < naive["fit"][0]
    assert chol["add"][0] < 0.6 * naive["add"][0]
    assert chol["remove"][0] < 0.6 * naive["remove"][0]
