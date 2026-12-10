"""Answer-key review in a spreadsheet: every key is checked by a person before a question is served.

  askright review-sheet --per-cell 4     -> bank/review/key_review.csv (gitignored: it holds the keys)
  (open in Excel or Google Sheets; fill `decision`, and `new_essential` / `new_accepted_methods` to edit)
  askright review-apply --reviewer <your name>

decision: approve | edit | retire | (blank: decide later). `edit` replaces the key with the new_* columns
(items separated by " | ") and approves the question. Edits are counted automatically in the final report:
each question remembers a hash of the key the generator wrote.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from askright.schema import Question

SEP = " | "
COLUMNS = ["id", "skill", "level", "type", "subtopic", "status", "question", "essential", "accepted_methods",
           "rubric_1", "rubric_3", "rubric_5", "decision", "new_essential", "new_accepted_methods", "notes"]


def pick(questions: list[Question], per_cell: int) -> list[Question]:
    """Per cell: passed_gates first, then needs_review; round-robin over question types for variety."""
    cells: dict[tuple, list[Question]] = defaultdict(list)
    for q in questions:
        if q.status in ("passed_gates", "needs_review"):
            cells[(q.role, q.skill, q.level)].append(q)
    out = []
    for _cell, qs in sorted(cells.items()):
        qs.sort(key=lambda q: (q.status != "passed_gates", q.id))
        by_type: dict[str, list[Question]] = defaultdict(list)
        for q in qs:
            by_type[q.type].append(q)
        chosen: list[Question] = []
        while len(chosen) < per_cell and any(by_type.values()):
            for t in sorted(by_type, key=lambda t: (by_type[t][0].status != "passed_gates" if by_type[t] else 1, t)):
                if by_type[t] and len(chosen) < per_cell:
                    chosen.append(by_type[t].pop(0))
        out += chosen
    return out


def export_sheet(questions: list[Question], out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:   # BOM so Excel reads Unicode correctly
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for q in questions:
            w.writerow({"id": q.id, "skill": q.skill, "level": q.level, "type": q.type, "subtopic": q.subtopic,
                        "status": q.status, "question": q.question, "essential": SEP.join(q.answer_key.essential),
                        "accepted_methods": SEP.join(q.answer_key.accepted_methods),
                        "rubric_1": q.rubric.get("1", ""), "rubric_3": q.rubric.get("3", ""),
                        "rubric_5": q.rubric.get("5", "")})
    return out


def _items(cell: str) -> list[str]:
    return [x.strip() for x in (cell or "").split("|") if x.strip()]


def apply_sheet(sheet: Path, questions: list[Question], reviewer: str) -> tuple[list[Question], dict]:
    """Returns the changed questions and a summary. Unknown ids and bad decisions are reported, not applied."""
    by_id = {q.id: q for q in questions}
    changed, summary = [], {"approved": 0, "edited": 0, "retired": 0, "skipped": 0, "problems": []}
    with open(sheet, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            qid, decision = row.get("id", "").strip(), (row.get("decision") or "").strip().lower()
            q = by_id.get(qid)
            if not decision:
                summary["skipped"] += 1
                continue
            if q is None:
                summary["problems"].append(f"{qid}: not in the bank")
                continue
            if decision == "retire":
                q.status = "retired"
                summary["retired"] += 1
            elif decision in ("approve", "edit"):
                if decision == "edit":
                    essential, methods = _items(row.get("new_essential")), _items(row.get("new_accepted_methods"))
                    if not essential and not methods:
                        summary["problems"].append(f"{qid}: 'edit' needs new_essential or new_accepted_methods")
                        continue
                    q.answer_key = q.answer_key.model_copy(update={
                        "essential": essential or q.answer_key.essential,
                        "accepted_methods": methods or q.answer_key.accepted_methods})
                    summary["edited"] += 1
                q.status, q.answer_key_checked_by = "approved", reviewer
                summary["approved"] += 1
            else:
                summary["problems"].append(f"{qid}: unknown decision {decision!r} (approve, edit or retire)")
                continue
            changed.append(q)
    return changed, summary


# Stress answers (bank/review/stress_check.csv): hard answers drafted to test the grader. A person scores each one
# blind in `gold` (1-5); rows with no gold score, or keep = no, stay out of gold/stress.jsonl.
STRESS_CATEGORIES = ("different_method", "different_wording", "missing_idea", "wrong_reasoning", "confidently_wrong")


def apply_stress_sheet(sheet: Path, questions: list[Question]) -> tuple[list[dict], dict]:
    live = {q.id for q in questions if q.status != "retired"}
    rows, summary = [], {"kept": 0, "unscored": 0, "dropped": 0, "problems": []}
    with open(sheet, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sid, qid, cat = row.get("id", "").strip(), row.get("question_id", "").strip(), row.get("category", "")
            if (row.get("keep") or "yes").strip().lower() == "no":
                summary["dropped"] += 1
                continue
            if not (row.get("gold") or "").strip():
                summary["unscored"] += 1
                continue
            try:
                gold = float(row["gold"])
            except ValueError:
                gold = 0.0
            if not 1 <= gold <= 5:
                summary["problems"].append(f"{sid}: gold must be a number from 1 to 5")
            elif qid not in live:
                summary["problems"].append(f"{sid}: question {qid} is not in the bank or is retired")
            elif cat not in STRESS_CATEGORIES:
                summary["problems"].append(f"{sid}: unknown category {cat!r}")
            else:
                rows.append({"id": sid, "question_id": qid, "category": cat, "answer": row["answer"], "gold": gold})
                summary["kept"] += 1
    return rows, summary
