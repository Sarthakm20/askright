"""Which part of the pipeline adds quality? Blind three-way comparison, 2 questions per cell from:

  A  made on the fly, the way it's done today (a plain chatbot prompt; see prompts/baseline_today_v1.txt)
  B  our generator with only schema, dedupe and coverage checks
  C  the full pipeline (questions that passed every gate)

Raters see a shuffled sheet with blind ids and no source. They score correctness, clarity and
level fit 1-5. B vs A tests the skill map and prompts; C vs B tests the quality gates.
With ~30 per source only differences of about half a point show; smaller ones are inconclusive.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np

from askright import gates, generate
from askright.llm import LLM, render, split_prompt
from askright.metrics import cluster_bootstrap, quadratic_weighted_kappa
from askright.schema import BaselineBatch, Question, SkillMapRow

CRITERIA = ("correctness", "clarity", "level_fit")
SHEET_COLUMNS = ["blind_id", "skill", "level", "question", *CRITERIA, "notes"]
INCORRECT_MAX = 2          # correctness <= 2 counts as an incorrect question
MIN_DIFF = 0.5


def _distinct_subtopics(qs: list[Question], n: int) -> list[Question]:
    """Pick n, preferring different subtopics (the coverage check)."""
    picked, seen = [], set()
    for q in qs:
        if q.subtopic not in seen:
            picked.append(q)
            seen.add(q.subtopic)
    picked += [q for q in qs if q not in picked]
    return picked[:n]


def source_a(baseline: LLM, row: SkillMapRow, n: int = 2) -> list[str]:
    system, user = split_prompt(render("baseline_today_v1", n=str(n), level=row.level,
                                       role=row.role.replace("_", " "), skill=row.skill_label))
    return baseline.structured(system, user, BaselineBatch, cache=False).questions[:n]


def source_b(generator: LLM, row: SkillMapRow, existing: list[Question], n: int = 2) -> list[Question]:
    cands = (generate.generate(generator, row, "concept", 2, existing)
             + generate.generate(generator, row, "scenario", 2, existing))
    dups = gates.dedupe_gate(cands, existing, [])
    return _distinct_subtopics([q for q in cands if q.id not in dups], n)


def source_c(bank_questions: list[Question], row: SkillMapRow, n: int = 2) -> list[Question]:
    ok = sorted((q for q in bank_questions if (q.role, q.skill, q.level) == row.cell
                 and q.status in ("approved", "passed_gates")), key=lambda q: (q.status != "approved", q.id))
    return _distinct_subtopics(ok, n)


def build_sheet(items: list[dict], out_dir: Path, seed: int = 7) -> tuple[Path, Path]:
    """items: {source, skill, level, question, question_id?}. Writes the blind sheet and the private key."""
    items = list(items)
    random.Random(seed).shuffle(items)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = {}
    sheet = out_dir / "rating_sheet.csv"
    with open(sheet, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        w.writeheader()
        for i, it in enumerate(items, 1):
            bid = f"R{i:03d}"
            key[bid] = it
            w.writerow({"blind_id": bid, "skill": it["skill"], "level": it["level"], "question": it["question"],
                        **{c: "" for c in CRITERIA}, "notes": ""})
    key_path = out_dir / "key.json"   # do not open while rating
    key_path.write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf-8")
    return sheet, key_path


def load_ratings(sheet: Path) -> dict[str, dict[str, int]]:
    out = {}
    with open(sheet, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if all((r.get(c) or "").strip() for c in CRITERIA):
                out[r["blind_id"]] = {c: int(r[c]) for c in CRITERIA}
    return out


def score(sheets: list[Path], key: dict[str, dict]) -> dict:
    """Mean per source and criterion (averaged over raters), incorrect counts, and pairwise
    differences with 95% intervals from resampling cells (each cell has one pair per source)."""
    ratings = [load_ratings(s) for s in sheets]
    rows = []  # (cell, source, {criterion: mean over raters})
    for bid, it in key.items():
        rs = [r[bid] for r in ratings if bid in r]
        if rs:
            rows.append((f"{it['skill']}/{it['level']}", it["source"], {c: float(np.mean([r[c] for r in rs]))
                                                                         for c in CRITERIA}))
    cells = np.array([r[0] for r in rows])
    src = np.array([r[1] for r in rows])
    out: dict = {"n_rated": len(rows), "raters": len(sheets), "by_source": {}, "differences": {}}
    for s in sorted(set(src)):
        sel = [r for r in rows if r[1] == s]
        out["by_source"][s] = {
            "n": len(sel),
            **{c: round(float(np.mean([r[2][c] for r in sel])), 2) for c in CRITERIA},
            "incorrect": sum(r[2]["correctness"] <= INCORRECT_MAX for r in sel),
        }
    for c in CRITERIA:
        vals = np.array([r[2][c] for r in rows])
        for hi, lo in (("C", "A"), ("C", "B"), ("B", "A")):
            if hi not in out["by_source"] or lo not in out["by_source"]:
                continue

            def stat(idx, hi=hi, lo=lo, vals=vals):
                a, b = vals[idx][src[idx] == hi], vals[idx][src[idx] == lo]
                return float(a.mean() - b.mean()) if len(a) and len(b) else float("nan")

            d = stat(np.arange(len(rows)))
            ci = cluster_bootstrap(cells, stat)
            conclusive = abs(d) >= MIN_DIFF and (ci[0] > 0 or ci[1] < 0)
            out["differences"][f"{c}: {hi}-{lo}"] = {"diff": round(d, 2), "ci95": [round(ci[0], 2), round(ci[1], 2)],
                                                     "conclusive": conclusive}
    if len(ratings) >= 2:
        shared = sorted(set(ratings[0]) & set(ratings[1]))
        if len(shared) >= 5:
            out["rater_agreement_qwk"] = {
                c: round(quadratic_weighted_kappa([ratings[0][b][c] for b in shared],
                                                  [ratings[1][b][c] for b in shared]), 3)
                for c in CRITERIA
            }
    bs = out["by_source"]
    if {"A", "B", "C"} <= set(bs):
        mean_c = np.mean([bs["C"][c] for c in CRITERIA])
        out["met"] = bool(mean_c > np.mean([bs["A"][c] for c in CRITERIA])
                          and mean_c > np.mean([bs["B"][c] for c in CRITERIA])
                          and bs["C"]["incorrect"] <= min(bs["A"]["incorrect"], bs["B"]["incorrect"]))
    return out
