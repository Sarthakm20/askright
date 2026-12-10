"""3 · Generator: one prompt template per question type, strict JSON out.

Cells are filled in rounds of 10 candidates, at most 3 rounds. A cell with fewer than 5
passing questions after 30 candidates is reported as a gap; gates are never relaxed to fill it.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from askright import bank, config, gates
from askright.llm import LLM, render, split_prompt
from askright.schema import Question, QuestionBatch, SkillMapRow, key_hash

ROLE_CODES = {"data_analyst": "da", "sales_executive": "se", "customer_support": "cs"}
PROMPT_VERSION = "v1"
# Mix of types per round of 10. Behavioural questions still target the skill ("a time you...").
ROUND_MIX = {"concept": 3, "scenario": 3, "numeric": 2, "behavioural": 2}


def prompt_name(qtype: str) -> str:
    return f"generator_{qtype}_{PROMPT_VERSION}"


def generate(
    generator: LLM, row: SkillMapRow, qtype: str, n: int, existing: list[Question], today: str | None = None
) -> list[Question]:
    in_cell = [q for q in existing if (q.role, q.skill, q.level) == row.cell and q.status != "rejected"]
    allowed_demands = list(config.DEMANDS)
    if row.level != "beginner":
        allowed_demands.remove("recall")   # at most 1 recall question in intermediate/advanced cells
    name = prompt_name(qtype)
    system, user = split_prompt(
        render(
            name,
            n=str(n),
            role=row.role.replace("_", " "),
            skill=row.skill_label,
            level=row.level,
            subtopics=row.subtopics,
            demands=allowed_demands,
            avoid=[q.question for q in in_cell] or ["(none yet)"],
        )
    )
    batch = generator.structured(system, user, QuestionBatch, cache=False)
    ids = {q.id for q in existing}
    today = today or dt.date.today().isoformat()
    out = []
    for d in batch.questions[:n]:
        qid = bank.next_id(ROLE_CODES.get(row.role, row.role[:2]), row.skill, config.LEVEL_CODES[row.level], ids)
        ids.add(qid)
        data = d.model_dump()
        data["type"] = qtype
        out.append(
            Question(
                **data,
                id=qid,
                role=row.role,
                skill=row.skill,
                level=row.level,
                provenance={"prompt": name, "skill_map_row": row.row, "created": today, "model": generator.model,
                            "original_key_hash": key_hash(d.answer_key)},
            )
        )
    return out


@dataclass
class CellReport:
    cell: tuple[str, str, str]
    candidates: int
    passed: int
    needs_review: int
    rejected: int
    rounds: int
    gap: bool

    @property
    def pass_rate(self) -> float:
        return self.passed / self.candidates if self.candidates else 0.0


def fill_cell(
    generator: LLM,
    judge: LLM | None,
    grader: LLM | None,
    row: SkillMapRow,
    existing: list[Question],
    seed_texts: list[str],
    target: int = config.CELL_MIN_QUESTIONS,
) -> tuple[list[Question], CellReport]:
    """Generate rounds until `target` questions pass the gates. Returns every candidate with its status."""
    pool = list(existing)
    candidates: list[Question] = []
    passed = review = rejected = rounds = 0
    already = sum(1 for q in existing if (q.role, q.skill, q.level) == row.cell and q.status in
                  ("approved", "passed_gates"))
    while already + passed < target and rounds < config.GEN_MAX_ROUNDS:
        rounds += 1
        new: list[Question] = []
        for qtype, k in ROUND_MIX.items():
            new += generate(generator, row, qtype, k, pool + new)
        results = {r.id: r for r in gates.run_gates(new, pool, seed_texts, judge, grader)}
        for q in new:
            q.status = results[q.id].status
            passed += q.status == "passed_gates"
            review += q.status == "needs_review"
            rejected += q.status == "rejected"
        candidates += new
        pool += new
    report = CellReport(row.cell, len(candidates), passed, review, rejected, rounds,
                        gap=already + passed < target)
    return candidates, report
