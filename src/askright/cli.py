"""Command line: `askright <command>` (or `python -m askright.cli <command>`)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from askright import bank, config, gates, hosted, ingest
from askright.schema import append_jsonl, load_skill_map, read_jsonl, write_jsonl


def _seed_texts() -> list[str]:
    return [r["question"] for r in read_jsonl(config.SEED_BANK) if r.get("question")]


def _git_show(ref: str, path: Path) -> Path | None:
    rel = path.resolve().relative_to(config.ROOT.resolve()).as_posix()
    res = subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=config.ROOT, capture_output=True, text=True,
                         encoding="utf-8")
    if res.returncode != 0:
        return None  # file is new on this branch
    tmp = Path(tempfile.mkstemp(suffix=".jsonl")[1])
    tmp.write_text(res.stdout, encoding="utf-8")
    return tmp


def _save(name: str, obj) -> Path:
    """Evidence for the final report goes to reports/<name>."""
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS / name
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def _answers(path: str | None) -> list[dict]:
    return read_jsonl(Path(path)) if path else hosted.load_answers()


def _llms(no_llm: bool):
    if no_llm:
        return None, None
    from askright.llm import check_families, get_llm

    generator, judge, grader = get_llm("generator"), get_llm("judge"), get_llm("grader")
    if config.LLM_MODE != "fake":
        check_families(generator, judge)
    return judge, grader


def cmd_ingest(a):
    stats = ingest.run(Path(a.input), Path(a.output))
    print(json.dumps(stats, indent=2))


def cmd_extract_skills(a):
    from askright import mapper
    from askright.llm import get_llm

    llm = get_llm("generator")
    jds = [j for j in read_jsonl(Path(a.jds)) if j["role"] == a.role][: a.limit]
    out = Path(a.out)
    done = {r["jd_id"] for r in read_jsonl(out)}
    for jd in jds:
        if jd["id"] in done:
            continue
        skills = mapper.extract(llm, jd)
        append_jsonl(out, {"jd_id": jd["id"], "skills": [s.model_dump() for s in skills]})
        print(f"{jd['id']}: {len(skills)} skills")


def cmd_rank_skills(a):
    from askright import mapper
    from askright.schema import ExtractedSkill

    jds = {j["id"]: j for j in read_jsonl(Path(a.jds))}
    ext = {r["jd_id"]: [ExtractedSkill(**s) for s in r["skills"]] for r in read_jsonl(Path(a.extracted))}
    counts = mapper.count_skills(ext, jds)
    report = {"counts_by_seniority": {b: mapper.rank(c, a.top) for b, c in counts.items()}}
    ranking = mapper.rank(counts.get("all", {}), a.top)
    report["jd_ranking"] = ranking
    supported = sum(mapper.evidence_supported(s, jds[j]["text"]) for j, ss in ext.items() for s in ss)
    total = sum(len(ss) for ss in ext.values())
    report["evidence_found_in_text"] = f"{supported}/{total}"
    if a.practitioners:
        report["practitioners"] = mapper.compare_with_practitioners(
            ranking, mapper.load_practitioner_rankings(Path(a.practitioners)))
    taxonomy = mapper.load_taxonomy([Path(p) for p in a.onet or []], Path(a.esco) if a.esco else None)
    report["standard_name_suggestions"] = mapper.suggest_standard_names(ranking, taxonomy)
    _save("skillmap.json", report)
    print(json.dumps(report, indent=2))


def cmd_generate(a):
    from askright import generate
    from askright.llm import check_families, get_llm

    rows = [r for r in load_skill_map(config.SKILL_MAP_CSV) if r.role == a.role
            and (a.skill is None or r.skill == a.skill) and (a.level is None or r.level == a.level)]
    if not rows:
        sys.exit("no skill-map rows match")
    generator = get_llm("generator")
    judge = grader = None
    if not a.no_llm_gates:
        judge, grader = get_llm("judge"), get_llm("grader")
        if config.LLM_MODE != "fake":
            check_families(generator, judge)
    for row in rows:
        existing = bank.load(a.role)
        cands, rep = generate.fill_cell(generator, judge, grader, row, existing, _seed_texts())
        for q in cands:
            if q.status == "passed_gates" and judge is None:
                q.status = "draft"   # mechanical gates only: still needs the judge in CI
        bank.upsert(cands)
        config.REPORTS.mkdir(parents=True, exist_ok=True)
        append_jsonl(config.REPORTS / "generation_log.jsonl", {**asdict(rep), "judge": judge is not None})
        print(f"{row.cell}: {rep.candidates} candidates, {rep.passed} passed, {rep.needs_review} review, "
              f"{rep.rejected} rejected, pass rate {rep.pass_rate:.0%}{'  → GAP' if rep.gap else ''}")


def cmd_gates(a):
    """Schema on every record; dedupe/bias/judge/answerability on changed records only."""
    skill_map = load_skill_map(config.SKILL_MAP_CSV)
    judge, grader = _llms(a.no_llm)
    all_errors, all_results, valid_all = {}, [], []
    for f in sorted(config.BANK.glob("*.jsonl")):
        raw = read_jsonl(f)
        valid, errors = gates.schema_gate(raw, skill_map)
        all_errors.update(errors)
        valid_all += valid
        base = _git_show(a.changed_since, f) if a.changed_since else None
        changed = gates.changed_ids(base, raw) if a.changed_since else {q.id for q in valid}
        to_check = [q for q in valid if q.id in changed and q.status not in ("rejected", "retired")]
        results = gates.run_gates(to_check, valid, _seed_texts(), judge, grader)
        all_results += results
        if a.write:
            by_id = {r.id: r for r in results}
            for q in valid:
                if q.id in by_id and q.status != "approved":
                    q.status = by_id[q.id].status
            bank.save(f.stem, valid)

    saved = json.loads((config.REPORTS / "gate_results.json").read_text()) \
        if (config.REPORTS / "gate_results.json").exists() else {}
    saved.update({r.id: asdict(r) for r in all_results})
    _save("gate_results.json", saved)
    fp = gates.first_pass_rate(all_results)
    md = gates.results_markdown(all_results, all_errors, fp)
    md += "\n\n### Coverage (approved questions)\n\n" + gates.coverage_markdown(gates.coverage(valid_all, skill_map))
    out = Path(a.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    # A person's approval (answer_key_checked_by set) clears needs-review; nothing clears a rejection.
    signed_off = {q.id for q in valid_all if q.status == "approved" and q.answer_key_checked_by}
    blocking = bool(all_errors) or any(
        r.status == "rejected" or (r.status == "needs_review" and r.id not in signed_off) for r in all_results
    )
    if judge is not None and fp == fp and fp < config.BATCH_FIRST_PASS_MIN:
        print(f"\nbatch first-pass {fp:.0%} < {config.BATCH_FIRST_PASS_MIN:.0%}: fix the prompt and regenerate")
        blocking = True
    sys.exit(1 if blocking and a.strict else 0)


def cmd_coverage(a):
    cells = gates.coverage(bank.load(), load_skill_map(config.SKILL_MAP_CSV), statuses=tuple(a.status))
    print(gates.coverage_markdown(cells))


def cmd_grade(a):
    from askright.grader import grade_answer
    from askright.llm import get_llm

    q = next(q for q in bank.load() if q.id == a.question_id)
    res = grade_answer(get_llm("grader"), q, a.answer)
    print(json.dumps({**res.grade.model_dump(), "needs_human": res.needs_human, "reason": res.reason}, indent=2))


def cmd_calibrate(a):
    from askright import calibrate

    questions = bank.load()
    stats = calibrate.item_stats(_answers(a.answers), {q.id: q for q in questions})
    _save("calibration.json", [asdict(s) for s in stats])
    for s in stats:
        print(json.dumps(asdict(s)))
    if a.write:
        calibrate.apply_to_bank(stats, questions)
        bank.upsert(questions)
    print(f"{len(stats)} questions calibrated; {sum(bool(s.flags) for s in stats)} flagged for a person")


def cmd_eval(a):
    from askright import evaluate
    from askright.llm import get_llm

    questions = {q.id: q for q in bank.load()}
    grader = get_llm("grader")
    previous = config.REPORTS / "eval.json"   # keep parts run earlier: --part stress must not erase the judge result
    report = json.loads(previous.read_text(encoding="utf-8")) if previous.exists() else {}
    if a.part in ("grader", "all") and (gold := read_jsonl(config.GOLD / "answers.jsonl")):
        report["grader"] = evaluate.grader_agreement(grader, gold, questions)
    if a.part in ("stress", "all") and (stress := read_jsonl(config.GOLD / "stress.jsonl")):
        report["stress"] = evaluate.stress_eval(grader, stress, questions)
    if a.part in ("judge", "all") and (gq := read_jsonl(config.GOLD / "questions.jsonl")):
        report["judge"] = evaluate.judge_eval(get_llm("judge"), grader, gq, list(questions.values()))
    config.REPORTS.mkdir(exist_ok=True)
    (config.REPORTS / "eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = evaluate.summary_markdown(report) if report else "No gold data yet: fill gold/*.jsonl first."
    (config.REPORTS / "eval.md").write_text(md, encoding="utf-8")
    print(md)
    missed = [k for k, v in report.items() if isinstance(v, dict) and v.get("met") is False]
    sys.exit(1 if missed and a.strict else 0)


def cmd_simulate(a):
    import csv

    from askright.interview import simulate

    responses: dict[str, dict[str, int]] = {}
    for r in _answers(a.answers):
        counted = r.get("source", "real") in config.COUNTED_SOURCES
        if counted and r.get("phase") == "calibration" and r.get("score") is not None:
            responses.setdefault(r["candidate_id"], {})[r["question_id"]] = int(r["score"])
    with open(a.experts, newline="", encoding="utf-8") as f:
        expert = {r["candidate_id"]: float(r["rating"]) for r in csv.DictReader(f)}
    fixed = [ln.strip() for ln in Path(a.fixed_form).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    result = simulate(responses, bank.load(), fixed, expert, k=a.k)
    _save("simulation.json", result)
    print(json.dumps(result, indent=2))


def cmd_disable(a):
    with open(config.DISABLED_TXT, "a", encoding="utf-8") as f:
        f.write(f"{a.question_id}  # {a.reason}\n")
    if a.push:
        hosted.push_disabled()
        print(f"{a.question_id} disabled; the hosted demo stops serving it within 5 minutes")
    else:
        print(f"{a.question_id} disabled locally; add --push to update the hosted demo")


def cmd_build_db(a):
    out = bank.build_sqlite(bank.load(), Path(a.out), a.version)
    print(f"wrote {out}")


def cmd_synthetic(a):
    from askright import synthetic
    from askright.llm import get_llm

    if a.check:
        checks = synthetic.check(read_jsonl(config.SYNTHETIC_JSONL))
        _save("synthetic_check.json", [asdict(c) for c in checks])
        for c in checks:
            print(f"{c.question_id}: weak {c.weak} · average {c.average} · strong {c.strong}"
                  + (f"  → {'; '.join(c.flags)}" if c.flags else ""))
        print(f"{sum(bool(c.flags) for c in checks)} of {len(checks)} questions flagged")
        return
    qs = [q for q in bank.load() if q.status in a.status][: a.limit]
    done = {r["question_id"] for r in read_jsonl(config.SYNTHETIC_JSONL)}
    rows = synthetic.run(get_llm("judge"), get_llm("grader"), qs, done)
    for r in rows:
        append_jsonl(config.SYNTHETIC_JSONL, r)
    print(f"wrote {len(rows)} synthetic answers for {len(rows) // 3} questions to {config.SYNTHETIC_JSONL}")


def cmd_compare_build(a):
    from askright import compare
    from askright.llm import get_llm

    rows = [r for r in load_skill_map(config.SKILL_MAP_CSV)
            if r.role == a.role and (not a.levels or r.level in a.levels)]
    existing = bank.load(a.role)
    baseline, generator = get_llm("baseline"), get_llm("generator")
    items, short = [], []
    for row in rows:
        base = {"skill": row.skill, "level": row.level}
        a_qs = compare.source_a(baseline, row, a.per_cell)
        b_qs = compare.source_b(generator, row, existing, a.per_cell)
        c_qs = compare.source_c(existing, row, a.per_cell)
        items += [{**base, "source": "A", "question": t} for t in a_qs]
        items += [{**base, "source": "B", "question": q.question, "question_id": q.id} for q in b_qs]
        items += [{**base, "source": "C", "question": q.question, "question_id": q.id} for q in c_qs]
        if len(c_qs) < a.per_cell:
            short.append(f"{row.skill}/{row.level}: {len(c_qs)} full-pipeline questions")
    sheet, key = compare.build_sheet(items, config.COMPARISON, seed=a.seed)
    print(f"wrote {sheet} ({len(items)} questions) and {key}")
    print("Give each rater a copy of the sheet; nobody who rates should open key.json.")
    if short:
        print("Cells without enough source C questions yet:\n  " + "\n  ".join(short))


def cmd_compare_score(a):
    from askright import compare

    key = json.loads((config.COMPARISON / "key.json").read_text(encoding="utf-8"))
    result = compare.score([Path(s) for s in a.sheets], key)
    _save("comparison.json", result)
    print(json.dumps(result, indent=2))


def cmd_triage_reports(a):
    from askright import ops

    reports = ops.load_reports(config.ANSWERS_DIR)
    out = ops.file_issues(reports, {q.id: q for q in bank.load()}, config.ANSWERS_DIR / "filed_reports.json",
                          dry_run=not a.create)
    if not out:
        print("no new reports")
    for line in out:
        print(("would open: " if not a.create else "opened: ") + line)
    if out and not a.create:
        print("dry run; add --create to open these issues with the gh CLI")


def cmd_audit(a):
    from askright import ops

    week = a.week or ops.iso_week()
    sample = ops.audit_sample(bank.load(), a.fraction, week)
    md = ops.audit_markdown(sample, ops.load_reports(config.ANSWERS_DIR), config.DISABLED_TXT, week,
                            ids_only=a.ids_only)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)


def cmd_pull_answers(a):
    if not hosted.enabled():
        sys.exit("set AR_ANSWERS_DATASET to the demo's dataset repo")
    print(f"pulled into {hosted.pull_answers()}")


def cmd_push_bank(a):
    if not hosted.enabled():
        sys.exit("set AR_ANSWERS_DATASET to the demo's dataset repo")
    hosted.push_bank(a.message)
    print("bank and gold pushed to the private dataset repo; the hosted demo picks up the bank within 5 minutes")


def cmd_pull_bank(a):
    if not hosted.enabled():
        sys.exit("set AR_ANSWERS_DATASET to the demo's dataset repo")
    hosted.pull_bank(include_gold=True, revision=a.revision)
    print(f"pulled bank/ and gold/ ({a.revision or 'latest'}) from {config.ANSWERS_DATASET}")


def cmd_report(a):
    from askright import report

    md = report.build(bank.load(), load_skill_map(config.SKILL_MAP_CSV), examples=a.examples)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)


def cmd_review_sheet(a):
    from askright import review

    chosen = review.pick(bank.load(a.role), a.per_cell)
    out = review.export_sheet(chosen, Path(a.out))
    print(f"{len(chosen)} questions -> {out}")
    print("Fill `decision` (approve / edit / retire); for edit, put the new key in new_essential, items separated "
          "by ' | '. Then: askright review-apply --reviewer <your name>")


def cmd_review_apply(a):
    from askright import review

    questions = bank.load(a.role)
    changed, summary = review.apply_sheet(Path(a.sheet), questions, a.reviewer)
    if changed:
        bank.save(a.role, questions)
    print(json.dumps(summary, indent=2))
    print("Changed keys are re-checked by the gates: run askright gates --strict" if summary["edited"] else "")


def cmd_stress_apply(a):
    from askright import review

    rows, summary = review.apply_stress_sheet(Path(a.sheet), bank.load(a.role))
    if rows:
        write_jsonl(config.GOLD / "stress.jsonl", rows)
    print(json.dumps(summary, indent=2))
    if rows:
        print(f"{len(rows)} scored answers -> gold/stress.jsonl. Then: askright eval --part stress")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="askright")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="clean JDs: strip HTML, remove personal data, dedupe")
    s.add_argument("input")
    s.add_argument("output")
    s.set_defaults(fn=cmd_ingest)

    s = sub.add_parser("extract-skills", help="LLM skill extraction with evidence sentences")
    s.add_argument("--jds", default=str(config.DATA / "clean" / "jds.jsonl"))
    s.add_argument("--role", default="data_analyst")
    s.add_argument("--out", default=str(config.DATA / "clean" / "skills_extracted.jsonl"))
    s.add_argument("--limit", type=int, default=60)
    s.set_defaults(fn=cmd_extract_skills)

    s = sub.add_parser("rank-skills", help="weighted counts, practitioner Spearman, name suggestions")
    s.add_argument("--jds", default=str(config.DATA / "clean" / "jds.jsonl"))
    s.add_argument("--extracted", default=str(config.DATA / "clean" / "skills_extracted.jsonl"))
    s.add_argument("--practitioners")
    s.add_argument("--onet", nargs="*", help="O*NET skill files, e.g. data/taxonomy/software_skills.csv")
    s.add_argument("--esco")
    s.add_argument("--top", type=int, default=15)
    s.set_defaults(fn=cmd_rank_skills)

    s = sub.add_parser("generate", help="fill cells in rounds of 10, at most 3 rounds")
    s.add_argument("--role", default="data_analyst")
    s.add_argument("--skill")
    s.add_argument("--level", choices=config.LEVELS)
    s.add_argument("--no-llm-gates", action="store_true")
    s.set_defaults(fn=cmd_generate)

    s = sub.add_parser("gates", help="run QA gates (CI)")
    s.add_argument("--changed-since", help="git ref; only new or edited questions get the costly gates")
    s.add_argument("--no-llm", action="store_true", help="mechanical gates only")
    s.add_argument("--write", action="store_true", help="write gate statuses back into the bank")
    s.add_argument("--strict", action="store_true", help="exit 1 if anything is blocked")
    s.add_argument("--report", default=str(config.REPORTS / "gates.md"))
    s.set_defaults(fn=cmd_gates)

    s = sub.add_parser("coverage", help="coverage per role/skill/level cell")
    s.add_argument("--status", nargs="+", default=["approved"])
    s.set_defaults(fn=cmd_coverage)

    s = sub.add_parser("grade", help="grade one answer")
    s.add_argument("question_id")
    s.add_argument("answer")
    s.set_defaults(fn=cmd_grade)

    s = sub.add_parser("calibrate", help="difficulty and discrimination from real answers")
    s.add_argument("--answers", help="default: local answers plus those pulled from the hosted demo")
    s.add_argument("--write", action="store_true")
    s.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser("eval", help="golden-set eval (eval.yml)")
    s.add_argument("--part", choices=["grader", "stress", "judge", "all"], default="all")
    s.add_argument("--strict", action="store_true")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("simulate", help="adaptive vs fixed, post-hoc")
    s.add_argument("--answers", help="default: local answers plus those pulled from the hosted demo")
    s.add_argument("--experts", required=True, help="CSV: candidate_id,rating")
    s.add_argument("--fixed-form", required=True, help="text file, one question id per line")
    s.add_argument("--k", type=int, default=8)
    s.set_defaults(fn=cmd_simulate)

    s = sub.add_parser("disable", help="stop serving a live question now")
    s.add_argument("question_id")
    s.add_argument("--reason", required=True, help="link the GitHub issue")
    s.add_argument("--push", action="store_true", help="also update the hosted demo's disabled list")
    s.set_defaults(fn=cmd_disable)

    s = sub.add_parser("build-db", help="export the bank to SQLite")
    s.add_argument("--out", default=str(Path("dist") / "bank.sqlite"))
    s.add_argument("--version", default="dev")
    s.set_defaults(fn=cmd_build_db)

    s = sub.add_parser("synthetic", help="weak/average/strong role-played answers (starting estimates only)")
    s.add_argument("--status", nargs="+", default=["passed_gates", "approved"])
    s.add_argument("--limit", type=int, default=1000)
    s.add_argument("--check", action="store_true", help="flag keys/rubrics the synthetic scores disagree with")
    s.set_defaults(fn=cmd_synthetic)

    s = sub.add_parser("compare-build", help="three-way blind comparison: write the rating sheet")
    s.add_argument("--role", default="data_analyst")
    s.add_argument("--per-cell", type=int, default=2)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--levels", nargs="*", help="only these levels, e.g. beginner intermediate")
    s.set_defaults(fn=cmd_compare_build)

    s = sub.add_parser("compare-score", help="three-way blind comparison: score the filled sheets")
    s.add_argument("sheets", nargs="+", help="one filled copy of rating_sheet.csv per rater")
    s.set_defaults(fn=cmd_compare_score)

    s = sub.add_parser("triage-reports", help="open a GitHub issue per new 'Report this question'")
    s.add_argument("--create", action="store_true", help="actually open the issues (default: dry run)")
    s.set_defaults(fn=cmd_triage_reports)

    s = sub.add_parser("audit", help="weekly random 10%% audit checklist")
    s.add_argument("--fraction", type=float, default=0.10)
    s.add_argument("--week", help="e.g. 2026-W50; default this week")
    s.add_argument("--out", default=str(config.REPORTS / "audit.md"))
    s.add_argument("--ids-only", action="store_true", help="no question text or keys (for a public issue)")
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("pull-answers", help="download answers and reports from the hosted demo")
    s.set_defaults(fn=cmd_pull_answers)

    s = sub.add_parser("pull-bank", help="download bank/ and gold/ from the private dataset repo")
    s.add_argument("--revision", help="a release tag such as bank-v3, to roll back")
    s.set_defaults(fn=cmd_pull_bank)

    s = sub.add_parser("push-bank", help="upload bank/ and gold/ to the private dataset repo")
    s.add_argument("--message", default="update bank")
    s.set_defaults(fn=cmd_push_bank)

    s = sub.add_parser("review-sheet", help="spreadsheet of questions whose answer keys you check")
    s.add_argument("--role", default="data_analyst")
    s.add_argument("--per-cell", type=int, default=4)
    s.add_argument("--out", default=str(config.BANK / "review" / "key_review.csv"))
    s.set_defaults(fn=cmd_review_sheet)

    s = sub.add_parser("review-apply", help="apply approve / edit / retire decisions from the review sheet")
    s.add_argument("--role", default="data_analyst")
    s.add_argument("--sheet", default=str(config.BANK / "review" / "key_review.csv"))
    s.add_argument("--reviewer", required=True, help="your name or initials, recorded as answer_key_checked_by")
    s.set_defaults(fn=cmd_review_apply)

    s = sub.add_parser("stress-apply", help="scored stress answers from the check sheet -> gold/stress.jsonl")
    s.add_argument("--role", default="data_analyst")
    s.add_argument("--sheet", default=str(config.BANK / "review" / "stress_check.csv"))
    s.set_defaults(fn=cmd_stress_apply)

    s = sub.add_parser("report", help="final report: every target met, missed or not measured")
    s.add_argument("--examples", type=int, default=5, help="worked pilot examples to include")
    s.add_argument("--out", default=str(config.REPORTS / "final_report.md"))
    s.set_defaults(fn=cmd_report)

    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):   # Windows consoles default to cp1252; reports use κ, ≥, ⚠️
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    a.fn(a)


if __name__ == "__main__":
    main()
