"""8 · Calibration: difficulty (share who pass) and discrimination (correlation of passing with the
score on the other questions), only for questions with >= 30 real answers.

Flags are for a person to decide on (rewrite or retire); nothing is retired automatically.
Synthetic answers are excluded: they give starting estimates only.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from askright import config
from askright.metrics import fisher_interval, pearson, wilson_interval
from askright.schema import Question

# Rough pass-rate bands we expect for each intended level; outside the band, the
# intended level and the observed difficulty disagree and a person should look.
LEVEL_P_BANDS = {"beginner": (0.6, 1.0), "intermediate": (0.35, 0.8), "advanced": (0.0, 0.55)}


@dataclass
class ItemStats:
    question_id: str
    n: int
    p: float
    p_ci: tuple[float, float]
    r: float
    r_ci: tuple[float, float]
    flags: list[str]


def item_stats(answers: list[dict], questions: dict[str, Question], min_n: int = config.CALIBRATION_MIN_ANSWERS):
    """answers: dicts with candidate_id, question_id, score (1-5), source ('real' or 'synthetic')."""
    real = [a for a in answers if a.get("source", "real") in config.COUNTED_SOURCES and a.get("score") is not None]
    by_cand: dict[str, dict[str, int]] = defaultdict(dict)
    for a in real:
        by_cand[a["candidate_id"]][a["question_id"]] = int(a["score"])

    by_q: dict[str, list[str]] = defaultdict(list)
    for cand, scores in by_cand.items():
        for qid in scores:
            by_q[qid].append(cand)

    out = []
    for qid, cands in sorted(by_q.items()):
        if len(cands) < min_n:
            continue
        passed, rest = [], []
        for c in cands:
            others = [s for q, s in by_cand[c].items() if q != qid]
            if not others:
                continue
            passed.append(by_cand[c][qid] >= config.PASS_SCORE)
            rest.append(np.mean(others))
        n = len(passed)
        if n < min_n:
            continue
        k = int(sum(passed))
        p = k / n
        r = pearson(np.array(passed, dtype=float), rest)  # point-biserial vs rest score
        flags = []
        if not (config.P_RANGE[0] <= p <= config.P_RANGE[1]):
            flags.append(f"difficulty p={p:.2f} outside {config.P_RANGE}")
        if np.isnan(r) or r < config.R_MIN:
            flags.append(f"discrimination r={r:.2f} below {config.R_MIN}")
        q = questions.get(qid)
        if q is not None:
            lo, hi = LEVEL_P_BANDS[q.level]
            if not lo <= p <= hi:
                flags.append(f"intended level {q.level} but p={p:.2f}")
        out.append(ItemStats(qid, n, round(p, 3), wilson_interval(k, n), round(r, 3), fisher_interval(r, n), flags))
    return out


def apply_to_bank(stats: list[ItemStats], questions: list[Question]) -> list[Question]:
    by_id = {s.question_id: s for s in stats}
    for q in questions:
        if q.id in by_id:
            q.difficulty = by_id[q.id].p
            q.discrimination = None if np.isnan(by_id[q.id].r) else by_id[q.id].r
    return questions
