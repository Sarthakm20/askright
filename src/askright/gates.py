"""4 · QA gates. Every question must pass these before it can be served.

Mechanical gates: schema, near-duplicate, bias word list, coverage (a report, not a blocker).
LLM gates: judge (different model family) and answerability (judge writes answers, grader scores).

`run_gates(..., enabled=...)` lets eval switch gates off one at a time to see what each catches.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from askright import config, embeddings
from askright.grader import grade_answer
from askright.llm import LLM, render, split_prompt
from askright.schema import AnswerPair, JudgeVerdict, Question, SkillMapRow

ALL_GATES = ("schema", "dedupe", "bias", "judge", "answerability")
MECHANICAL_GATES = ("schema", "dedupe", "bias")
JUDGE_PROMPT = "judge_v1"
ANSWERABILITY_PROMPT = "answerability_v2"

# Terms that should not appear in a skills question. A hit is a flag for a person, not proof of bias.
BIAS_TERMS = {
    "gender": r"\b(he|she|his|her|him|husband|wife|girls?|boys?|ladies|gentlemen|manpower|chairman)\b",
    "religion": r"\b(hindu|muslim|christian|sikh|jain|buddhist|parsi|diwali|eid|christmas|temple|mosque|church)\b",
    "caste": r"\b(caste|brahmin|dalit|obc|sc/st|kshatriya|vaishya|shudra)\b",
    "region": r"\b(north indian|south indian|madrasi|bihari|marwari|punjabi|bengali|gujarati|outsider)\b",
    "age": r"\b(young|old|elderly|aged \d+|under \d+ years old|millennial|boomer|freshers only)\b",
    "culture_trivia": r"\b(cricket|ipl|bollywood|festival|monsoon season)\b",
}
_BIAS_RE = {k: re.compile(v, re.I) for k, v in BIAS_TERMS.items()}


@dataclass
class GateResult:
    id: str
    status: str = "passed_gates"         # passed_gates | needs_review | rejected
    failures: list[str] = field(default_factory=list)
    reviews: list[str] = field(default_factory=list)
    judge: dict | None = None
    answerability: dict | None = None

    def fail(self, msg: str) -> None:
        self.failures.append(msg)
        self.status = "rejected"

    def review(self, msg: str) -> None:
        self.reviews.append(msg)
        if self.status != "rejected":
            self.status = "needs_review"


# ---------------------------------------------------------------- mechanical gates


def schema_gate(raw_records: list[dict], skill_map: list[SkillMapRow]) -> tuple[list[Question], dict[str, list[str]]]:
    """Validate raw records. Returns (valid questions, errors by id)."""
    errors: dict[str, list[str]] = defaultdict(list)
    cells = {r.cell: r for r in skill_map}
    rows = {r.row: r for r in skill_map}
    valid, seen = [], Counter(r.get("id", "?") for r in raw_records)
    for i, rec in enumerate(raw_records):
        rid = rec.get("id", f"record#{i}")
        try:
            q = Question.model_validate(rec)
        except ValidationError as e:
            errors[rid].extend(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
            continue
        if seen[q.id] > 1:
            errors[q.id].append("duplicate id")
        if (q.role, q.skill, q.level) not in cells:
            errors[q.id].append(f"cell {q.role}/{q.skill}/{q.level} is not in skill_map.csv")
        row = rows.get(q.provenance.skill_map_row)
        if row is None or row.cell != (q.role, q.skill, q.level):
            errors[q.id].append(f"provenance.skill_map_row {q.provenance.skill_map_row} does not match the cell")
        if q.id not in errors:
            valid.append(q)
    return valid, dict(errors)


def dedupe_gate(new: list[Question], existing: list[Question], seed_texts: list[str]) -> dict[str, str]:
    """Near-duplicates vs the rest of the bank and the seed bank. Returns {id: reason}."""
    others = [q for q in existing if q.id not in {n.id for n in new} and q.status != "rejected"]
    pool = [q.question for q in others] + seed_texts
    labels = [q.id for q in others] + [f"seed#{i}" for i in range(len(seed_texts))]
    out = {}
    # compare new items with each other too
    for i, q in enumerate(new):
        candidates = pool + [n.question for n in new[:i]]
        cand_labels = labels + [n.id for n in new[:i]]
        (sim, j), = embeddings.max_similarity([q.question], candidates)
        if sim >= config.DUPLICATE_COSINE:
            out[q.id] = f"near-duplicate of {cand_labels[j]} (cosine {sim:.2f})"
    return out


def bias_hits(q: Question) -> list[str]:
    text = " ".join([q.question, *q.answer_key.essential, *q.answer_key.accepted_methods])
    return [f"{k}: '{m.group(0)}'" for k, rx in _BIAS_RE.items() if (m := rx.search(text))]


# ---------------------------------------------------------------- LLM gates


def judge_question(judge: LLM, q: Question) -> JudgeVerdict:
    system, user = split_prompt(
        render(
            JUDGE_PROMPT,
            role=q.role.replace("_", " "),
            skill=q.skill,
            level=q.level,
            type=q.type,
            demands=q.demands,
            question=q.question,
            answer_key=q.answer_key.model_dump(),
            rubric=q.rubric,
        )
    )
    return judge.structured(system, user, JudgeVerdict)


def apply_judge(result: GateResult, v: JudgeVerdict) -> None:
    scores = v.scores()
    result.judge = {**scores, "bias_flag": v.bias_flag, "bias_reason": v.bias_reason, "notes": v.notes}
    low = {k: s for k, s in scores.items() if s <= config.JUDGE_REJECT_MAX}
    mid = {k: s for k, s in scores.items() if config.JUDGE_REJECT_MAX < s < config.JUDGE_PASS_MIN}
    if low:
        result.fail(f"judge rejected: {low}")
    elif mid:
        result.review(f"judge unsure: {mid}")
    if v.bias_flag:
        result.review(f"judge bias flag: {v.bias_reason}")


def answerability(judge: LLM, grader: LLM, q: Question) -> dict:
    """Strong answer written without the key should score >= 4; a weak one <= 2."""
    system, user = split_prompt(render(ANSWERABILITY_PROMPT, level=q.level, question=q.question))
    pair = judge.structured(system, user, AnswerPair)
    strong = grade_answer(grader, q, pair.strong_answer).grade.score
    weak = grade_answer(grader, q, pair.weak_answer).grade.score
    ok = strong >= config.ANSWERABILITY_STRONG_MIN and weak <= config.ANSWERABILITY_WEAK_MAX
    return {"strong": strong, "weak": weak, "ok": ok}


# ---------------------------------------------------------------- orchestration


def run_gates(
    questions: list[Question],
    existing: list[Question],
    seed_texts: list[str],
    judge: LLM | None,
    grader: LLM | None,
    enabled: tuple[str, ...] = ALL_GATES,
) -> list[GateResult]:
    """Run gates on already schema-valid questions. LLM gates are skipped when their LLM is None."""
    results = {q.id: GateResult(id=q.id) for q in questions}

    if "dedupe" in enabled:
        for qid, reason in dedupe_gate(questions, existing, seed_texts).items():
            results[qid].fail(reason)

    for q in questions:
        r = results[q.id]
        if "bias" in enabled and (hits := bias_hits(q)):
            r.review("bias word list: " + ", ".join(hits))
        if "judge" in enabled and judge is not None:
            apply_judge(r, judge_question(judge, q))
        if "answerability" in enabled and judge is not None and grader is not None and r.status != "rejected":
            r.answerability = answerability(judge, grader, q)
            if not r.answerability["ok"]:
                a = r.answerability
                why = []
                if a["strong"] < config.ANSWERABILITY_STRONG_MIN:
                    why.append("strong answer scored low: the key may be wrong or too narrow")
                if a["weak"] > config.ANSWERABILITY_WEAK_MAX:
                    why.append("weak answer scored high: the rubric may be too lenient")
                r.review(f"answerability: strong={a['strong']} weak={a['weak']} ({'; '.join(why)})")
    return list(results.values())


def first_pass_rate(results: list[GateResult]) -> float:
    """Share passing on the judge's first verdict, before any human edit."""
    judged = [r for r in results if r.judge is not None]
    if not judged:
        return float("nan")
    return sum(all(s >= config.JUDGE_PASS_MIN for k, s in r.judge.items() if k in
                   ("correctness", "clarity", "level_fit", "key_accuracy")) for r in judged) / len(judged)


# ---------------------------------------------------------------- coverage


@dataclass
class CellCoverage:
    role: str
    skill: str
    level: str
    n: int
    subtopics: int
    demand_types: int
    max_subtopic_share: float
    recall: int
    ok: bool
    problems: list[str]


def coverage(questions: list[Question], skill_map: list[SkillMapRow], statuses=("approved",)) -> list[CellCoverage]:
    by_cell: dict[tuple, list[Question]] = defaultdict(list)
    for q in questions:
        if q.status in statuses:
            by_cell[(q.role, q.skill, q.level)].append(q)
    out = []
    for row in skill_map:
        qs = by_cell.get(row.cell, [])
        subs = Counter(q.subtopic for q in qs)
        demands = {q.demands for q in qs}
        recall = sum(q.demands == "recall" for q in qs)
        share = max(subs.values()) / len(qs) if qs else 0.0
        problems = []
        if len(qs) < config.CELL_MIN_QUESTIONS:
            problems.append(f"{len(qs)}/{config.CELL_MIN_QUESTIONS} questions")
        if len(subs) < config.CELL_MIN_SUBTOPICS:
            problems.append(f"{len(subs)}/{config.CELL_MIN_SUBTOPICS} subtopics")
        if len(demands) < config.CELL_MIN_DEMANDS:
            problems.append(f"{len(demands)}/{config.CELL_MIN_DEMANDS} demand types")
        if qs and share > config.CELL_MAX_SUBTOPIC_SHARE:
            problems.append(f"one subtopic is {share:.0%}")
        if row.level != "beginner" and recall > config.CELL_MAX_RECALL_NONBEGINNER:
            problems.append(f"{recall} recall questions")
        out.append(CellCoverage(row.role, row.skill, row.level, len(qs), len(subs), len(demands),
                                round(share, 2), recall, not problems, problems))
    return out


def coverage_markdown(cells: list[CellCoverage]) -> str:
    lines = ["| role | skill | level | questions | subtopics | demand types | status |",
             "|---|---|---|---|---|---|---|"]
    for c in cells:
        status = "ok" if c.ok else "gap: " + "; ".join(c.problems)
        lines.append(f"| {c.role} | {c.skill} | {c.level} | {c.n} | {c.subtopics} | {c.demand_types} | {status} |")
    return "\n".join(lines)


def results_markdown(results: list[GateResult], schema_errors: dict[str, list[str]], fp_rate: float) -> str:
    lines = ["## Question gates", ""]
    counts = Counter(r.status for r in results)
    lines.append(
        f"passed: {counts['passed_gates']} · needs review: {counts['needs_review']} · "
        f"rejected: {counts['rejected']} · schema errors: {len(schema_errors)}"
    )
    if fp_rate == fp_rate:  # not NaN
        lines.append(f"judge first-pass rate: {fp_rate:.0%} (target ≥ {config.BATCH_FIRST_PASS_MIN:.0%})")
    lines.append("")
    for qid, errs in schema_errors.items():
        lines.append(f"- ❌ `{qid}` schema: " + "; ".join(errs))
    for r in results:
        if r.status == "passed_gates":
            continue
        icon = "❌" if r.status == "rejected" else "⚠️"
        lines.append(f"- {icon} `{r.id}` {r.status}: " + "; ".join(r.failures + r.reviews))
    return "\n".join(lines)


def changed_ids(base_file: Path | None, current: list[dict]) -> set[str]:
    """Ids whose record differs from the base version (new or edited)."""
    from askright.schema import read_jsonl

    if base_file is None or not base_file.exists():
        return {r.get("id") for r in current}
    base = {r.get("id"): r for r in read_jsonl(base_file)}
    return {r.get("id") for r in current if base.get(r.get("id")) != r}
