"""Final report: every target stated as met, missed or not yet measured, with its value and interval.

Reads whatever evidence exists in reports/ and data/checks/, so it can be run at any point; early on
most rows say "not measured", which is itself the honest status.

  reports/eval.json          grader agreement, stress set, judge catch rate   (askright eval)
  reports/skillmap.json      JD ranking vs practitioners                       (askright rank-skills)
  reports/calibration.json   difficulty and discrimination                     (askright calibrate)
  reports/comparison.json    three-way blind comparison                        (askright compare score)
  reports/simulation.json    adaptive vs fixed                                 (askright simulate)
  reports/gate_results.json  last gate result per question                     (askright gates)
  reports/generation_log.jsonl  candidates and pass rate per cell             (askright generate)
  data/checks/extraction_check.csv  jd_id, skill, supported (yes/no)  -- a person checks 10 JDs
  data/checks/naming_check.csv      skill, reviewer_a, reviewer_b     -- standard name each reviewer chose
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from askright import config, gates
from askright.metrics import wilson_interval
from askright.schema import Question, SkillMapRow, read_jsonl

NOT_MEASURED = "not measured"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _status(met: bool | None) -> str:
    return NOT_MEASURED if met is None else ("met" if met else "missed")


def _pct(k: int, n: int) -> str:
    lo, hi = wilson_interval(k, n)
    return f"{k}/{n} = {k / n:.0%} (95% CI {lo:.0%}–{hi:.0%})"


def key_changes(questions: list[Question]) -> dict | None:
    """Share of checked answer keys that a person changed from what the generator wrote."""
    checked = [q for q in questions if q.answer_key_checked_by and q.provenance.original_key_hash]
    if not checked:
        return None
    changed = sum(q.key_hash() != q.provenance.original_key_hash for q in checked)
    return {"changed": changed, "checked": len(checked), "share": changed / len(checked)}


def extraction_precision(rows: list[dict]) -> dict | None:
    rows = [r for r in rows if (r.get("supported") or "").strip()]
    if not rows:
        return None
    k = sum(r["supported"].strip().lower() in ("yes", "y", "1", "true") for r in rows)
    return {"supported": k, "checked": len(rows), "share": k / len(rows)}


def naming_agreement(rows: list[dict]) -> dict | None:
    rows = [r for r in rows if r.get("reviewer_a") and r.get("reviewer_b")]
    if not rows:
        return None
    k = sum(r["reviewer_a"].strip().lower() == r["reviewer_b"].strip().lower() for r in rows)
    return {"agree": k, "checked": len(rows), "share": k / len(rows)}


def metrics_rows(reports: Path, checks: Path, questions: list[Question]) -> list[tuple[str, str, str, str]]:
    """(question, target, actual, status) for every target in the plan."""
    ev = _load(reports / "eval.json") or {}
    rows: list[tuple[str, str, str, str]] = []

    g = ev.get("grader")
    if g:
        o = g["overall"]
        actual = f"κ={o['kappa']} {o['ci95']}, n={o['n']}"
        if hc := g.get("human_ceiling"):
            actual += f"; human ceiling κ={hc['kappa']} {hc['ci95']}"
        rows.append(("AI grades like a human (overall)", f"κ ≥ {config.KAPPA_OVERALL_MIN}", actual, _status(g["met"])))
        for t, v in g.get("by_type", {}).items():
            rows.append((f"  … {t} questions", f"κ ≥ {config.KAPPA_SLICE_MIN} or human-graded",
                         f"κ={v['kappa']} {v['ci95']}, n={v['n']}", _status(not v["stays_human_graded"])))
    else:
        rows.append(("AI grades like a human", f"κ ≥ {config.KAPPA_OVERALL_MIN}", "—", NOT_MEASURED))

    if s := ev.get("stress"):
        for cat, v in s.items():
            stat = "gap" if "gap" in v else "mean_ai"
            rows.append((f"Hard answers: {cat}", v["target"], f"{stat}={v[stat]}, n={v['n']}", _status(v["met"])))
    else:
        rows.append(("Grader handles hard answers", "gap ≤ 0.5; ≤ 3; ≤ 2", "—", NOT_MEASURED))

    if j := ev.get("judge"):
        lo, hi = j["bad_approved_rate_ci95"]
        rows.append(("Judge stops planted bad questions",
                     f"≤ {round(config.PLANTED_MAX_APPROVED_SHARE * j['bad_total'])} of {j['bad_total']}, "
                     f"no type over {config.PLANTED_MAX_PER_TYPE}",
                     f"{j['bad_approved']}/{j['bad_total']} approved (95% CI {lo:.0%}–{hi:.0%}); by type "
                     f"{j['bad_approved_by_type']}", _status(j["met"])))
        useless = [gname for gname, a in j["ablation"].items() if not a["keep"]]
        rows.append(("Every gate catches something unique", "no gate without a unique catch",
                     "gates with no unique catch: " + (", ".join(useless) or "none"), _status(not useless)))
    else:
        rows.append(("Judge stops planted bad questions", "≤ 10% approved", "—", NOT_MEASURED))

    kc = key_changes(questions)
    rows.append(("Answer keys are right", "report; > 10% → keep checking every key",
                 _pct(kc["changed"], kc["checked"]) + " changed by a person" if kc else "—",
                 _status(None if kc is None else kc["share"] <= 0.10)))

    ex = extraction_precision(_csv(checks / "extraction_check.csv"))
    rows.append(("Skill map: extraction precision", "≥ 90%", _pct(ex["supported"], ex["checked"]) if ex else "—",
                 _status(None if ex is None else ex["share"] >= 0.90)))
    sm = (_load(reports / "skillmap.json") or {}).get("practitioners")
    rows.append(("Skill map: Spearman vs practitioners", "≥ 0.6",
                 f"ρ={sm['spearman']}; practitioners pairwise {sm['practitioner_pairwise_spearman']}" if sm else "—",
                 _status(None if not sm else sm["spearman"] >= 0.6)))
    nm = naming_agreement(_csv(checks / "naming_check.csv"))
    rows.append(("Skill map: naming agreement", "≥ 85%", _pct(nm["agree"], nm["checked"]) if nm else "—",
                 _status(None if nm is None else nm["share"] >= 0.85)))

    cal = _load(reports / "calibration.json")
    if cal:
        flagged = [c for c in cal if c["flags"]]
        rows.append(("Each question useful (p, r)", "flag p ∉ 0.3–0.8 or r < 0.2; a person decides",
                     f"{len(cal)} calibrated, {len(flagged)} flagged", "measured"))
    else:
        rows.append(("Each question useful (p, r)", "≥ 30 answers each", "—", NOT_MEASURED))

    cmp_ = _load(reports / "comparison.json")
    if cmp_ and "met" in cmp_:
        bs = cmp_["by_source"]
        actual = "; ".join(f"{s}: corr {v['correctness']}, clar {v['clarity']}, level {v['level_fit']}, "
                           f"incorrect {v['incorrect']}/{v['n']}" for s, v in sorted(bs.items()))
        rows.append(("Pipeline adds quality (C vs A, B)", "C above A and B, fewer incorrect", actual,
                     _status(cmp_["met"])))
    else:
        rows.append(("Pipeline adds quality (C vs A, B)", "C above A and B", "—", NOT_MEASURED))

    sim = _load(reports / "simulation.json")
    if sim:
        a, f = sim["adaptive"], sim["fixed"]
        rows.append(("Adaptive ≥ fixed (simulation)", "adaptive ≥ fixed, directional",
                     f"adaptive ρ={a['spearman']} {a['ci95']}; fixed ρ={f['spearman']} {f['ci95']}; n={sim['n']}",
                     _status(a["spearman"] >= f["spearman"])))
    else:
        rows.append(("Adaptive ≥ fixed (simulation)", "adaptive ≥ fixed", "—", NOT_MEASURED))
    return rows


def worked_examples(reports: Path, questions: dict[str, Question], gold: list[dict], n: int) -> list[str]:
    """Pilot report examples: question, gate results, answer, AI grade, human grade."""
    gate_results = _load(reports / "gate_results.json") or {}
    ai = {r["answer_id"]: r["ai"] for r in ((_load(reports / "eval.json") or {}).get("grader") or {}).get("rows", [])}
    out = []
    for g in [g for g in gold if g.get("source") == "pilot" and g["question_id"] in questions][:n]:
        q = questions[g["question_id"]]
        gr = gate_results.get(q.id, {})
        out += [f"### `{q.id}` · {q.skill} · {q.level} · {q.type}", "", f"**Question.** {q.question}", "",
                f"**Gates.** {gr.get('status', 'no record')}"
                + (f"; judge {gr['judge']}" if gr.get("judge") else "")
                + (f"; answerability {gr['answerability']}" if gr.get("answerability") else ""), "",
                f"**Answer** (`{g['candidate_id']}`). {g['answer']}", "",
                f"**AI grade:** {ai.get(g['answer_id'], '—')} · **human (gold):** {g.get('gold')} "
                f"(A {g.get('reviewer_a')}, B {g.get('reviewer_b')})", ""]
    return out


def build(questions: list[Question], skill_map: list[SkillMapRow], reports: Path = config.REPORTS,
          checks: Path = config.CHECKS, examples: int = 5) -> str:
    lines = ["# AskRight: results", "",
             "Every target from the plan, stated as met, missed or not measured. Small samples are pilot evidence, "
             "with their 95% intervals, not settled results.", "",
             "| Question | Target | Actual | Status |", "|---|---|---|---|"]
    if config.STUDY:
        lines[1:1] = ["", f"> **Synthetic study ({config.STUDY}): no real people took part.** Candidates, "
                      "practitioners and reviewers are simulated by AI models, and the answer keys were checked by "
                      "an AI. 'Met' here means the pipeline works end to end on simulated data, not that a target "
                      "is met with people. See docs/synthetic_study.md for who played each role."]
    lines += [f"| {q} | {t} | {a} | **{s}** |" for q, t, a, s in metrics_rows(reports, checks, questions)]

    lines += ["", "## Coverage (approved questions)", "",
              gates.coverage_markdown(gates.coverage(questions, skill_map))]
    gen = read_jsonl(reports / "generation_log.jsonl")
    if gen:
        lines += ["", "## Generation pass rate per cell", "", "| cell | candidates | passed | pass rate | gap |",
                  "|---|---|---|---|---|"]
        lines += [f"| {'/'.join(r['cell'])} | {r['candidates']} | {r['passed']} | "
                  f"{r['passed'] / r['candidates']:.0%} | {'yes' if r['gap'] else ''} |"
                  for r in gen if r["candidates"]]
    cal = _load(reports / "calibration.json") or []
    if flagged := [c for c in cal if c["flags"]]:
        lines += ["", "## Questions flagged by calibration (a person decides: rewrite or retire)", ""]
        lines += [f"- `{c['question_id']}`: n={c['n']}, p={c['p']}, r={c['r']} — {'; '.join(c['flags'])}"
                  for c in flagged]
    ex = worked_examples(reports, {q.id: q for q in questions}, read_jsonl(config.GOLD / "answers.jsonl"), examples)
    if ex:
        lines += ["", "## Worked examples from the pilot", ""] + ex
    return "\n".join(lines) + "\n"
