"""Golden-set evaluation (eval.yml): does the grader agree with people, does it handle hard
answers, and does the judge stop planted bad questions? Every number comes with its interval.

gold/answers.jsonl   {answer_id, candidate_id, question_id, answer, source, reviewer_a, reviewer_b, gold}
gold/stress.jsonl    {id, question_id, category, answer, gold}
gold/questions.jsonl a full question record plus {gold_label: good|bad, bad_type: ...}
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from askright import config, gates
from askright.grader import grade_answer
from askright.llm import LLM
from askright.metrics import qwk_with_interval, wilson_interval
from askright.schema import Question

STRESS_TARGETS = {
    # category: (statistic, limit). gap = mean(human gold - AI score); max = mean AI score.
    "different_method": ("gap", 0.5),
    "different_wording": ("gap", 0.5),
    "missing_idea": ("mean_ai", 3.0),
    "wrong_reasoning": ("mean_ai", 3.0),
    "confidently_wrong": ("mean_ai", 2.0),
}
BAD_TYPES = ("wrong_key", "two_right_answers", "wrong_level", "ambiguous", "false_premise")


def grader_agreement(grader: LLM, gold: list[dict], questions: dict[str, Question]) -> dict:
    rows = [g for g in gold if g["question_id"] in questions and g.get("gold") is not None]
    per_cand = Counter(g["candidate_id"] for g in rows)
    ai, conf_low = [], []
    for g in rows:
        res = grade_answer(grader, questions[g["question_id"]], g["answer"])
        ai.append(res.grade.score)
        conf_low.append(res.needs_human)
    gold_scores = [round(float(g["gold"])) for g in rows]
    cands = [g["candidate_id"] for g in rows]
    out = {"overall": qwk_with_interval(ai, gold_scores, cands)}

    by_type = defaultdict(list)
    for i, g in enumerate(rows):
        by_type[questions[g["question_id"]].type].append(i)
    out["by_type"] = {
        t: {**qwk_with_interval([ai[i] for i in idx], [gold_scores[i] for i in idx], [cands[i] for i in idx]),
            "stays_human_graded": None}
        for t, idx in by_type.items() if len(idx) >= 5
    }
    for v in out["by_type"].values():
        v["stays_human_graded"] = v["kappa"] < config.KAPPA_SLICE_MIN

    both = [i for i, g in enumerate(rows) if g.get("reviewer_a") is not None and g.get("reviewer_b") is not None]
    if both:
        out["human_ceiling"] = qwk_with_interval([rows[i]["reviewer_a"] for i in both],
                                                 [rows[i]["reviewer_b"] for i in both],
                                                 [cands[i] for i in both])
        out["ai_vs_reviewer_a"] = qwk_with_interval([ai[i] for i in both], [rows[i]["reviewer_a"] for i in both],
                                                    [cands[i] for i in both])
    low = [i for i, f in enumerate(conf_low) if f]
    if len(low) >= 5:
        out["low_confidence"] = qwk_with_interval([ai[i] for i in low], [gold_scores[i] for i in low],
                                                  [cands[i] for i in low])
    out["max_answers_per_candidate"] = max(per_cand.values()) if per_cand else 0
    out["rows"] = [{"answer_id": g.get("answer_id"), "question_id": g["question_id"], "ai": ai[i],
                    "gold": gold_scores[i], "needs_human": conf_low[i]} for i, g in enumerate(rows)]
    out["met"] = (out["overall"]["kappa"] >= config.KAPPA_OVERALL_MIN)
    return out


def stress_eval(grader: LLM, stress: list[dict], questions: dict[str, Question]) -> dict:
    by_cat = defaultdict(list)
    for s in stress:
        if s["question_id"] in questions:
            ai = grade_answer(grader, questions[s["question_id"]], s["answer"]).grade.score
            by_cat[s["category"]].append((ai, float(s["gold"])))
    out = {}
    for cat, pairs in by_cat.items():
        ai = np.array([p[0] for p in pairs])
        gold = np.array([p[1] for p in pairs])
        stat, limit = STRESS_TARGETS.get(cat, ("gap", 0.5))
        value = float((gold - ai).mean()) if stat == "gap" else float(ai.mean())
        out[cat] = {"n": len(pairs), stat: round(value, 2), "target": f"<= {limit}", "met": value <= limit}
    return out


def judge_eval(judge: LLM, grader: LLM | None, gold_questions: list[dict], existing: list[Question]) -> dict:
    """Run each gate alone over the gold questions, then combine: catch rate with all gates, and
    what slips through with each gate removed (so every gate must catch something no other does)."""
    labelled = [(Question.model_validate({k: v for k, v in r.items() if k not in ("gold_label", "bad_type")}),
                 r["gold_label"], r.get("bad_type")) for r in gold_questions]
    qs = [q for q, _, _ in labelled]
    caught: dict[str, set[str]] = {}
    for g in gates.ALL_GATES:
        if g == "schema":
            continue  # gold questions are schema-valid by construction
        results = gates.run_gates(qs, existing, [], judge, grader, enabled=(g,))
        caught[g] = {r.id for r in results if r.status != "passed_gates"}

    bad = [(q.id, t) for q, label, t in labelled if label == "bad"]
    good = [q.id for q, label, _ in labelled if label == "good"]

    def approved_bad(active: list[str]) -> list[tuple[str, str]]:
        blocked = set().union(*(caught[g] for g in active)) if active else set()
        return [(i, t) for i, t in bad if i not in blocked]

    all_g = list(caught)
    slipped = approved_bad(all_g)
    k, n = len(slipped), len(bad)
    per_type = Counter(t for _, t in slipped)
    blocked_all = set().union(*caught.values())
    out = {
        "bad_total": n,
        "bad_approved": k,
        "bad_approved_rate_ci95": [round(x, 3) for x in wilson_interval(k, n)],
        "bad_approved_by_type": {t: per_type.get(t, 0) for t in BAD_TYPES},
        "good_blocked": sum(1 for i in good if i in blocked_all),
        "good_total": len(good),
        "ablation": {},
    }
    for g in all_g:
        others = [x for x in all_g if x != g]
        unique = caught[g] - set().union(*(caught[o] for o in others))
        out["ablation"][g] = {
            "bad_approved_without_it": len(approved_bad(others)),
            "unique_bad_catches": len(unique & {i for i, _ in bad}),
            "keep": bool(unique & {i for i, _ in bad}),
        }
    out["met"] = (n > 0 and k <= round(config.PLANTED_MAX_APPROVED_SHARE * n)
                  and max(per_type.values(), default=0) <= config.PLANTED_MAX_PER_TYPE)
    return out


def summary_markdown(report: dict) -> str:
    lines = ["## Golden-set evaluation", ""]
    if g := report.get("grader"):
        o = g["overall"]
        lines.append(f"- Grader vs gold: κ={o['kappa']} (95% CI {o['ci95']}), n={o['n']}, exact={o['exact']}, "
                     f"within-one={o['within_one']} → {'met' if g['met'] else 'missed'} "
                     f"(target ≥ {config.KAPPA_OVERALL_MIN})")
        if hc := g.get("human_ceiling"):
            lines.append(f"- Human-human ceiling: κ={hc['kappa']} (95% CI {hc['ci95']})")
        for t, v in g.get("by_type", {}).items():
            note = " → stays human-graded" if v["stays_human_graded"] else ""
            lines.append(f"  - {t}: κ={v['kappa']} {v['ci95']}{note}")
    if s := report.get("stress"):
        for cat, v in s.items():
            stat = "gap" if "gap" in v else "mean_ai"
            lines.append(f"- Stress/{cat}: {stat}={v[stat]} (n={v['n']}, target {v['target']}) → "
                         f"{'met' if v['met'] else 'missed'}")
    if j := report.get("judge"):
        lines.append(f"- Judge: {j['bad_approved']}/{j['bad_total']} planted bad approved "
                     f"(95% CI {j['bad_approved_rate_ci95']}), by type {j['bad_approved_by_type']} → "
                     f"{'met' if j['met'] else 'missed'}")
        for gname, a in j["ablation"].items():
            lines.append(f"  - without {gname}: {a['bad_approved_without_it']} approved; "
                         f"unique catches {a['unique_bad_catches']}{'' if a['keep'] else ' → candidate to drop'}")
    return "\n".join(lines)
