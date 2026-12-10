"""7 · Grader: scores an answer against the key's essential ideas, crediting any valid method.

A valid answer the key didn't foresee, or a low-confidence grade, goes to a person.
"""

from __future__ import annotations

from dataclasses import dataclass

from askright import config
from askright.llm import LLM, render, split_prompt
from askright.schema import Grade, Question

GRADER_PROMPT = "grader_v1"


@dataclass
class GradeResult:
    grade: Grade
    needs_human: bool
    reason: str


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
    g = llm.structured(system, user, Grade)
    reasons = []
    if g.method == "unforeseen_valid":
        reasons.append("valid method not in the key")
    if g.confidence < config.GRADER_LOW_CONFIDENCE:
        reasons.append(f"low confidence ({g.confidence:.2f})")
    return GradeResult(grade=g, needs_human=bool(reasons), reason="; ".join(reasons))
