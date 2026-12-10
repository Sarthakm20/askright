"""6 · Interview service: a plain Python module the Streamlit demo calls (wrap it in an API later).

Mock mode keeps a running level per skill and moves it only after consecutive answers point the
same way; answers the grader is unsure about don't move it. Screening mode gives every candidate
the same fixed set in the same order, so scores compare.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from askright import config
from askright.metrics import cluster_bootstrap, spearman
from askright.schema import Question

LEVELS = list(config.LEVELS)
CONSISTENT_ANSWERS = 2   # answers in a row pointing the same way before the level moves
UP_SCORE = 4
DOWN_SCORE = 2


@dataclass
class SkillState:
    level: int = 1                      # index into LEVELS, start at intermediate
    streak: list[int] = field(default_factory=list)   # recent confident scores at this level
    scores: list[tuple[str, int, int]] = field(default_factory=list)  # (qid, level index, score)

    def update(self, qid: str, score: int, confident: bool) -> str | None:
        self.scores.append((qid, self.level, score))
        if not confident:
            return None
        self.streak.append(score)
        recent = self.streak[-CONSISTENT_ANSWERS:]
        if len(recent) < CONSISTENT_ANSWERS:
            return None
        if all(s >= UP_SCORE for s in recent) and self.level < len(LEVELS) - 1:
            self.level += 1
            self.streak.clear()
            return "up"
        if all(s <= DOWN_SCORE for s in recent) and self.level > 0:
            self.level -= 1
            self.streak.clear()
            return "down"
        return None


class MockInterview:
    def __init__(self, questions: list[Question], skills: list[str] | None = None, max_questions: int = 8,
                 seed: int | None = None):
        self.questions = questions
        self.skills = skills or sorted({q.skill for q in questions})
        self.max_questions = max_questions
        self.state = {s: SkillState() for s in self.skills}
        self.asked: list[str] = []
        self.rng = random.Random(seed)

    def done(self) -> bool:
        return len(self.asked) >= self.max_questions or self.next_question() is None

    def _candidates(self, skill: str, level: int) -> list[Question]:
        return [q for q in self.questions
                if q.skill == skill and q.level == LEVELS[level] and q.id not in self.asked]

    def next_question(self) -> Question | None:
        n = len(self.asked)
        for k in range(len(self.skills)):
            skill = self.skills[(n + k) % len(self.skills)]
            lvl = self.state[skill].level
            for offset in (0, -1, 1, -2, 2):
                if 0 <= lvl + offset < len(LEVELS) and (pool := self._candidates(skill, lvl + offset)):
                    calibrated = [q for q in pool if q.difficulty is not None]
                    if calibrated:   # most informative: pass rate nearest 0.5
                        return min(calibrated, key=lambda q: (abs(q.difficulty - 0.5), q.id))
                    return self.rng.choice(sorted(pool, key=lambda q: q.id))
        return None

    def record(self, question: Question, score: int, confident: bool = True) -> str | None:
        self.asked.append(question.id)
        return self.state[question.skill].update(question.id, score, confident)

    def summary(self) -> dict[str, dict]:
        return {
            s: {
                "level": LEVELS[st.level],
                "answers": len(st.scores),
                "mean_score": round(float(np.mean([x[2] for x in st.scores])), 2) if st.scores else None,
            }
            for s, st in self.state.items()
        }


class ScreeningForm:
    """Same questions, same order, for everyone."""

    def __init__(self, questions: list[Question], form_ids: list[str]):
        by_id = {q.id: q for q in questions}
        missing = [i for i in form_ids if i not in by_id]
        if missing:
            raise ValueError(f"screening form refers to questions not served: {missing}")
        self.items = [by_id[i] for i in form_ids]
        self.answered: list[tuple[str, int]] = []

    def next_question(self) -> Question | None:
        return self.items[len(self.answered)] if len(self.answered) < len(self.items) else None

    def done(self) -> bool:
        return self.next_question() is None

    def record(self, question: Question, score: int, confident: bool = True) -> None:
        self.answered.append((question.id, score))

    def total(self) -> float:
        return float(np.mean([s for _, s in self.answered])) if self.answered else 0.0


# ------------------------------------------------------------ post-hoc simulation (P4)


def ability(picked: list[tuple[Question, int]]) -> float:
    """Mean of (passed - expected pass rate). Fair across different item sets."""
    if not picked:
        return float("nan")
    return float(np.mean([(s >= config.PASS_SCORE) - (q.difficulty if q.difficulty is not None else 0.5)
                          for q, s in picked]))


def simulate(
    responses: dict[str, dict[str, int]],
    questions: list[Question],
    fixed_ids: list[str],
    expert: dict[str, float],
    k: int = 8,
) -> dict:
    """Every volunteer answered all calibration questions, so both methods pick k answers that exist.
    Returns Spearman of each method's score with expert ratings, with a 95% bootstrap interval."""
    by_id = {q.id: q for q in questions}
    cands = sorted(c for c in responses if c in expert)
    adaptive, fixed = [], []
    for c in cands:
        answered = [by_id[q] for q in responses[c] if q in by_id]
        session = MockInterview(answered, max_questions=k, seed=0)
        picked = []
        while len(session.asked) < k and (q := session.next_question()) is not None:
            s = responses[c][q.id]
            session.record(q, s)
            picked.append((q, s))
        adaptive.append(ability(picked))
        fixed.append(ability([(by_id[q], responses[c][q]) for q in fixed_ids[:k] if q in responses[c]]))

    exp = np.array([expert[c] for c in cands])
    out = {"n": len(cands), "k": k}
    for name, scores in (("adaptive", np.array(adaptive)), ("fixed", np.array(fixed))):
        rho = spearman(scores, exp)
        ci = cluster_bootstrap(cands, lambda idx, s=scores: spearman(s[idx], exp[idx]))  # noqa: B023
        out[name] = {"spearman": round(rho, 3), "ci95": [round(ci[0], 3), round(ci[1], 3)]}
    return out
