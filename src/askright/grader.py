"""7 · Grader: scores an answer against the key's essential ideas, crediting any valid method.

A valid answer the key didn't foresee, or a low-confidence grade, goes to a person.
"""

from __future__ import annotations

from dataclasses import dataclass

from askright import config
from askright.llm import LLM, render, split_prompt
from askright.schema import Grade, Question

GRADER_PROMPT = "grader_v2"


@dataclass
class GradeResult:
    grade: Grade
    needs_human: bool
    reason: str


def score_cap(hits: list[bool]) -> int:
    """Highest score the essential ideas allow: all present 5; one of several missing 3; otherwise 2."""
    missed = hits.count(False)
    if missed == 0:
        return 5
    return 3 if missed == 1 and len(hits) >= 2 else 2


def cap_by_essentials(g: Grade, n_essential: int) -> Grade:
    """The stress test found the model scoring answers that miss one essential idea about 3.4 instead of 3:
    enforce the rubric in code. Skipped if essentials_hit doesn't match the key (the model miscounted)."""
    if len(g.essentials_hit) != n_essential or g.score <= (cap := score_cap(g.essentials_hit)):
        return g
    note = f" [capped {g.score}->{cap}: {g.essentials_hit.count(False)} essential idea(s) missing]"
    return g.model_copy(update={"score": cap, "rationale": g.rationale + note})


def grade_answer(llm: LLM, question: Question, answer: str) -> GradeResult:
    system, user = split_prompt(
        render(
            GRADER_PROMPT,
            level=question.level,
            question=question.question,
            essential=question.answer_key.essential,
            accepted_methods=question.answer_key.accepted_methods,
            bonus=question.answer_key.bonus,
            rubric=question.rubric,
            answer=answer.strip() or "(blank)",
        )
    )
    g = cap_by_essentials(llm.structured(system, user, Grade), len(question.answer_key.essential))
    reasons = []
    if g.method == "unforeseen_valid":
        reasons.append("valid method not in the key")
    if g.confidence < config.GRADER_LOW_CONFIDENCE:
        reasons.append(f"low confidence ({g.confidence:.2f})")
    return GradeResult(grade=g, needs_human=bool(reasons), reason="; ".join(reasons))
