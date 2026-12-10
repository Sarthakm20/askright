"""Synthetic answers: three role-played candidates (weak, average, strong) per question.

Starting estimates only. They are written by the judge's model family (not the grader's), graded by
the grader, and stored with source "synthetic", which calibration and every gold metric exclude.
What they are good for before real answers exist: spotting keys or rubrics that score a strong answer
low, a weak answer high, or the three out of order.
"""

from __future__ import annotations

from dataclasses import dataclass

from askright import config
from askright.grader import grade_answer
from askright.llm import LLM, render, split_prompt
from askright.schema import Question, SyntheticAnswers

PROMPT = "synthetic_answers_v1"
PERSONAS = ("weak", "average", "strong")


def write_answers(writer: LLM, q: Question) -> SyntheticAnswers:
    system, user = split_prompt(render(PROMPT, level=q.level, question=q.question))
    return writer.structured(system, user, SyntheticAnswers)


def run(writer: LLM, grader: LLM, questions: list[Question], done: set[str]) -> list[dict]:
    """Returns answer-log rows for questions not in `done`."""
    rows = []
    for q in questions:
        if q.id in done:
            continue
        answers = write_answers(writer, q)
        for persona in PERSONAS:
            text = getattr(answers, persona)
            res = grade_answer(grader, q, text)
            rows.append({
                "candidate_id": f"synthetic-{persona}", "question_id": q.id, "persona": persona,
                "answer": text, "score": res.grade.score, "ai_score": res.grade.score,
                "confidence": res.grade.confidence, "needs_human": res.needs_human,
                "source": "synthetic", "phase": "synthetic", "writer": writer.model,
            })
    return rows


@dataclass
class SyntheticCheck:
    question_id: str
    weak: int | None
    average: int | None
    strong: int | None
    flags: list[str]


def check(rows: list[dict]) -> list[SyntheticCheck]:
    by_q: dict[str, dict[str, int]] = {}
    for r in rows:
        if r.get("source") == "synthetic":
            by_q.setdefault(r["question_id"], {})[r["persona"]] = r["score"]
    out = []
    for qid, s in sorted(by_q.items()):
        weak, avg, strong = (s.get(p) for p in PERSONAS)
        flags = []
        if strong is not None and strong < config.ANSWERABILITY_STRONG_MIN:
            flags.append(f"strong answer scored {strong}: check the key")
        if weak is not None and weak > config.ANSWERABILITY_WEAK_MAX:
            flags.append(f"weak answer scored {weak}: rubric may be too lenient")
        if None not in (weak, avg, strong) and not weak <= avg <= strong:
            flags.append(f"scores out of order ({weak}/{avg}/{strong})")
        out.append(SyntheticCheck(qid, weak, avg, strong, flags))
    return out
