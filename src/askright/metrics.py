"""Agreement and reliability statistics, with intervals. numpy only, so CI stays light."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np


def quadratic_weighted_kappa(a: Sequence[int], b: Sequence[int], min_r: int = 1, max_r: int = 5) -> float:
    """QWK between two raters on an ordered scale. 1-vs-5 costs more than 4-vs-5."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("need two equal-length, non-empty rating lists")
    n = max_r - min_r + 1
    observed = np.zeros((n, n))
    for x, y in zip(a - min_r, b - min_r, strict=True):
        observed[x, y] += 1
    weights = np.array([[(i - j) ** 2 for j in range(n)] for i in range(n)]) / (n - 1) ** 2
    expected = np.outer(observed.sum(1), observed.sum(0)) / observed.sum()
    denom = (weights * expected).sum()
    if denom == 0:
        return 1.0 if (weights * observed).sum() == 0 else 0.0
    return float(1 - (weights * observed).sum() / denom)


def exact_agreement(a, b) -> float:
    return float(np.mean(np.asarray(a) == np.asarray(b)))


def within_one(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b)) <= 1))


def rankdata(x: Sequence[float]) -> np.ndarray:
    """Average ranks for ties (same as scipy.stats.rankdata 'average')."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        idx = x == v
        ranks[idx] = ranks[idx].mean()
    return ranks


def pearson(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y) -> float:
    return pearson(rankdata(x), rankdata(y))


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion. 4 of 40 -> about (0.04, 0.23)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def fisher_interval(r: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a correlation via Fisher's z."""
    if n <= 3 or math.isnan(r) or abs(r) >= 1:
        return (float("nan"), float("nan"))
    zr = math.atanh(r)
    se = 1 / math.sqrt(n - 3)
    return (math.tanh(zr - z * se), math.tanh(zr + z * se))


def cluster_bootstrap(
    clusters: Sequence[str],
    stat: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% percentile interval, resampling whole candidates (their answers are related).

    `stat` receives an index array into the original rows and returns the statistic.
    """
    rng = np.random.default_rng(seed)
    clusters = np.asarray(clusters)
    ids = np.unique(clusters)
    rows_of = {c: np.flatnonzero(clusters == c) for c in ids}
    values = []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([rows_of[c] for c in pick])
        v = stat(idx)
        if not math.isnan(v):
            values.append(v)
    if not values:
        return (float("nan"), float("nan"))
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))


def qwk_with_interval(ai, human, candidates, n_boot: int = 2000) -> dict:
    ai = np.asarray(ai)
    human = np.asarray(human)
    point = quadratic_weighted_kappa(ai, human)

    def stat(idx):
        try:
            return quadratic_weighted_kappa(ai[idx], human[idx])
        except ValueError:
            return float("nan")

    lo, hi = cluster_bootstrap(candidates, stat, n_boot=n_boot)
    return {
        "n": int(len(ai)),
        "kappa": round(point, 3),
        "ci95": [round(lo, 3), round(hi, 3)],
        "exact": round(exact_agreement(ai, human), 3),
        "within_one": round(within_one(ai, human), 3),
    }
