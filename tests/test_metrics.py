import math

import numpy as np
import pytest

from askright import metrics


def test_qwk_perfect_and_known_value():
    assert metrics.quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    # reference value from sklearn.metrics.cohen_kappa_score(a, b, weights="quadratic")
    a = [1, 2, 3, 4, 5, 3, 2, 4]
    b = [1, 3, 3, 4, 4, 2, 2, 5]
    assert metrics.quadratic_weighted_kappa(a, b) == pytest.approx(0.8333, abs=1e-3)


def test_qwk_penalises_far_disagreement_more():
    near = metrics.quadratic_weighted_kappa([1, 2, 3, 4, 5, 5], [1, 2, 3, 4, 5, 4])
    far = metrics.quadratic_weighted_kappa([1, 2, 3, 4, 5, 5], [1, 2, 3, 4, 5, 1])
    assert near > far


def test_wilson_matches_plan():
    lo, hi = metrics.wilson_interval(4, 40)
    assert lo == pytest.approx(0.04, abs=0.01) and hi == pytest.approx(0.23, abs=0.01)
    lo, hi = metrics.wilson_interval(15, 30)
    assert lo == pytest.approx(0.33, abs=0.02) and hi == pytest.approx(0.67, abs=0.02)


def test_spearman_with_ties():
    assert metrics.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert metrics.spearman([1, 2, 2, 3], [3, 2, 2, 1]) == pytest.approx(-1.0)


def test_fisher_interval_brackets_r():
    lo, hi = metrics.fisher_interval(0.3, 30)
    assert lo < 0.3 < hi and hi - lo == pytest.approx(0.67, abs=0.05)   # "about ±0.35" in the plan


def test_cluster_bootstrap_interval_contains_point():
    rng = np.random.default_rng(1)
    human = rng.integers(1, 6, 200)
    ai = np.clip(human + rng.integers(-1, 2, 200), 1, 5)
    cands = [f"c{i // 10}" for i in range(200)]
    res = metrics.qwk_with_interval(ai, human, cands, n_boot=300)
    assert res["ci95"][0] <= res["kappa"] <= res["ci95"][1]
    assert not math.isnan(res["ci95"][0])
