import csv
import json

import numpy as np

from askright import compare, config, hosted, ops, report, synthetic
from askright.llm import FakeLLM
from askright.schema import Grade, SyntheticAnswers


def test_synthetic_run_and_check(make_question):
    q = make_question(1)
    writer = FakeLLM(lambda s, u, schema: SyntheticAnswers(weak="w", average="a", strong="s"), family="judge")
    scores = {"w": 4, "a": 3, "s": 2}   # a broken key: strong scored low, weak high, out of order

    def grade(system, user, schema):
        text = user.split("<answer>")[1].split("</answer>")[0].strip()
        return Grade(score=scores[text], essentials_hit=[True], method="key_method", confidence=0.9, rationale="")

    rows = synthetic.run(writer, FakeLLM(grade), [q], done=set())
    assert [r["persona"] for r in rows] == ["weak", "average", "strong"]
    assert all(r["source"] == "synthetic" for r in rows)
    assert synthetic.run(writer, FakeLLM(grade), [q], done={q.id}) == []
    (c,) = synthetic.check(rows)
    flags = " ".join(c.flags)
    assert "check the key" in flags and "too lenient" in flags and "out of order" in flags


def test_compare_sheet_is_blind_and_scores(tmp_path):
    items = []
    for cell in range(15):
        for src, base in (("A", 3), ("B", 3.5), ("C", 4.5)):
            for k in range(2):
                items.append({"source": src, "skill": f"s{cell % 5}", "level": ["beginner", "intermediate",
                              "advanced"][cell // 5], "question": f"{src}{cell}-{k}", "base": base})
    sheet, key_path = compare.build_sheet(items, tmp_path)
    header = next(csv.reader(open(sheet, encoding="utf-8")))
    assert "source" not in header and header[:2] == ["blind_id", "skill"]
    key = json.loads(key_path.read_text())

    rng = np.random.default_rng(0)
    filled = []
    for rater in range(2):
        path = tmp_path / f"rater{rater}.csv"
        with open(sheet, encoding="utf-8") as f, open(path, "w", newline="", encoding="utf-8") as g:
            rows = list(csv.DictReader(f))
            w = csv.DictWriter(g, fieldnames=rows[0].keys())
            w.writeheader()
            for r in rows:
                base = key[r["blind_id"]]["base"]
                for c in compare.CRITERIA:
                    r[c] = int(np.clip(round(base + rng.normal(0, 0.4)), 1, 5))
                w.writerow(r)
        filled.append(path)
    res = compare.score(filled, key)
    assert res["n_rated"] == 90 and res["by_source"]["C"]["n"] == 30
    assert res["differences"]["correctness: C-A"]["conclusive"]
    assert res["met"] is True and "rater_agreement_qwk" in res


def test_audit_sample_is_weekly_and_ten_percent(make_question):
    qs = [make_question(i, status="approved") for i in range(40)] + [make_question(50, status="draft")]
    a = ops.audit_sample(qs, 0.10, "2026-W50")
    assert len(a) == 4 and all(q.status == "approved" for q in a)
    assert a == ops.audit_sample(qs, 0.10, "2026-W50")
    assert ops.audit_sample([], 0.1, "2026-W50") == []


def test_report_issues_dry_run_and_dedupe(tmp_path, make_question):
    q = make_question(1)
    reports = [{"question_id": q.id, "reason": "the key is wrong", "candidate_id": "c-1", "ts": "2026-12-10T10:00"}]
    filed = tmp_path / "filed.json"
    assert ops.file_issues(reports, {q.id: q}, filed, dry_run=True) == [f"[question report] {q.id}"]
    assert not filed.exists()
    filed.write_text(json.dumps([ops.report_key(reports[0])]))
    assert ops.pending_reports(reports, filed) == []
    body = ops.issue_body(reports[0], q)
    assert "the key is wrong" in body and "askright disable" in body


def test_report_with_no_evidence_says_not_measured(tmp_path, seed_questions, skill_map):
    md = report.build(seed_questions, skill_map, reports=tmp_path, checks=tmp_path)
    assert md.count("**not measured**") >= 8 and "**met**" not in md


def test_report_reads_evidence(tmp_path, make_question, skill_map):
    q = make_question(1)
    changed = make_question(2, answer_key={**q.answer_key.model_dump(), "essential": ["edited by a person"]})
    for x in (q, changed):
        x.answer_key_checked_by = "me"
        x.provenance.original_key_hash = q.key_hash()
    sim = {"n": 30, "k": 8, "adaptive": {"spearman": 0.6, "ci95": [0.3, 0.8]},
           "fixed": {"spearman": 0.5, "ci95": [0.2, 0.7]}}
    (tmp_path / "simulation.json").write_text(json.dumps(sim))
    with open(tmp_path / "extraction_check.csv", "w", newline="", encoding="utf-8") as f:
        f.write("jd_id,skill,supported\n" + "jd1,sql,yes\n" * 19 + "jd1,cooking,no\n")
    md = report.build([q, changed], skill_map, reports=tmp_path, checks=tmp_path)
    assert "1/2 = 50%" in md                                   # one of two keys changed → missed
    assert "| Answer keys are right |" in md and "**missed**" in md
    assert "19/20 = 95%" in md and "adaptive ρ=0.6" in md


def test_local_mode_paths():
    assert not hosted.enabled()
    assert hosted.answer_paths() == (config.ANSWERS_JSONL, config.USER_REPORTS_JSONL)
    assert hosted.scheduler() is None


def test_space_build_ships_no_questions_or_answers(monkeypatch, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_space", config.ROOT / "scripts" / "build_space.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT", tmp_path / "space")
    out = mod.build()
    assert (out / "Dockerfile").exists() and "sdk: docker" in (out / "README.md").read_text(encoding="utf-8")
    assert (out / "app" / "streamlit_app.py").exists() and (out / "src" / "askright" / "hosted.py").exists()
    assert not list(out.rglob("*.jsonl")) and not (out / "bank").exists() and not (out / "gold").exists()


def test_public_outputs_never_show_question_text_or_keys(tmp_path, make_question):
    q = make_question(1, status="approved")
    md = ops.audit_markdown([q], [{"question_id": q.id, "reason": "secret hint", "ts": "2999-01-01"}],
                            tmp_path / "none.txt", "2026-W50", ids_only=True)
    assert q.id in md
    assert q.question not in md and q.answer_key.essential[0] not in md and "secret hint" not in md
    assert q.question not in ops.issue_body({"question_id": q.id, "reason": "x"}, q)


def test_real_bank_and_gold_are_gitignored():
    import subprocess

    def ignored(path):
        return subprocess.run(["git", "check-ignore", "-q", path], cwd=config.ROOT).returncode == 0

    assert ignored("bank/data_analyst.jsonl") and ignored("gold/answers.jsonl")
    assert not ignored("bank/examples/data_analyst.jsonl")


def test_providers_follow_the_model_name(monkeypatch):
    from askright import llm

    assert llm.model_family("claude-opus-5-5") == "anthropic"
    assert llm.model_family("models/gemini-3.5-flash-lite") == "google"
    assert llm.model_family("gpt-5") == "openai" and llm.model_family("llama-3.3-70b") == "meta"
    monkeypatch.setattr(config, "LLM_MODE", "live")
    monkeypatch.setattr(config, "GRADER_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-real-key")
    grader = llm.get_llm("grader")
    assert isinstance(grader, llm.OpenAICompatLLM) and grader.family == "google"
    monkeypatch.setattr(config, "GENERATOR_MODEL", "gemini-3.5-flash-lite")
    try:
        llm.check_families(llm.get_llm("generator"), llm.get_llm("judge"))
        raise AssertionError("a Gemini generator with a Gemini judge must be refused")
    except llm.LLMError:
        pass


def test_moving_the_judge_does_not_move_the_grader():
    """Regression: a Groq judge once made the grader send the Gemini key to Groq (401)."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "AR_NO_DOTENV": "1", "AR_JUDGE_BASE_URL": "https://api.groq.com/openai/v1"}
    out = subprocess.run([sys.executable, "-c", "from askright import config as c; "
                          "print(c.GRADER_BASE_URL); print(c.GENERATOR_BASE_URL)"],
                         env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == ["https://generativelanguage.googleapis.com/v1beta/openai/"] * 2


def test_skill_aliases_merge_near_duplicates():
    from askright.mapper import canonical

    assert canonical("Communication skills") == canonical("Stakeholder management") == "stakeholder communication"
    assert canonical("Google Data Studio") == "looker studio" and canonical("Looker") == "looker"


def test_review_sheet_round_trip(tmp_path, make_question):
    import csv as _csv

    from askright import review

    qs = [make_question(i, status="passed_gates") for i in range(1, 7)]
    chosen = review.pick(qs, per_cell=4)
    assert len(chosen) == 4
    sheet = review.export_sheet(chosen, tmp_path / "r.csv")
    rows = list(_csv.DictReader(open(sheet, encoding="utf-8-sig")))
    rows[0]["decision"] = "approve"
    rows[1].update(decision="edit", new_essential="the fan-out | a fix to one row per sale")
    rows[2]["decision"] = "retire"
    rows[3]["decision"] = "maybe"
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
        w = _csv.DictWriter(f, fieldnames=review.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    before = {q.id: q.key_hash() for q in qs}
    changed, s = review.apply_sheet(sheet, qs, "me")
    assert (s["approved"], s["edited"], s["retired"], len(s["problems"])) == (2, 1, 1, 1)
    by_id = {q.id: q for q in qs}
    edited = by_id[rows[1]["id"]]
    assert edited.status == "approved" and edited.answer_key_checked_by == "me"
    assert edited.answer_key.essential == ["the fan-out", "a fix to one row per sale"]
    assert edited.key_hash() != before[edited.id] and by_id[rows[2]["id"]].status == "retired"


def test_retry_after_parsing():
    from askright.llm import retry_after_seconds

    assert retry_after_seconds("Rate limit reached ... Please try again in 1m14.304s. Need more") == 74.304
    assert retry_after_seconds("Please retry in 18h45m33.44s.") == 18 * 3600 + 45 * 60 + 33.44
    assert retry_after_seconds("Please try again in 950ms") is None or retry_after_seconds("try again in 950ms") < 5
    assert retry_after_seconds("quota exceeded") is None


def test_stress_sheet_keeps_only_scored_rows(tmp_path, make_question):
    import csv as _csv

    from askright import review

    qs = [make_question(1, status="passed_gates"), make_question(2, status="retired")]
    sheet = tmp_path / "s.csv"
    cols = ["id", "question_id", "category", "answer", "gold", "keep"]
    rows = [("s-1", qs[0].id, "different_method", "a", "5", "yes"),     # kept
            ("s-2", qs[0].id, "missing_idea", "b", "", "yes"),          # not scored yet
            ("s-3", qs[0].id, "confidently_wrong", "c", "1", "no"),     # dropped
            ("s-4", qs[1].id, "wrong_reasoning", "d", "2", "yes"),      # retired question
            ("s-5", qs[0].id, "different_method", "e", "7", "yes")]     # out of range
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
        w = _csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    kept, s = review.apply_stress_sheet(sheet, qs)
    assert [r["id"] for r in kept] == ["s-1"] and kept[0]["gold"] == 5.0
    assert (s["kept"], s["unscored"], s["dropped"], len(s["problems"])) == (1, 1, 1, 2)


def test_study_mode_never_points_at_real_folders():
    import subprocess
    import sys

    code = ("from askright import config; print('|'.join(map(str, [config.BANK, config.GOLD, config.REPORTS, "
            "config.ANSWERS_DIR, config.CHECKS, config.COUNTED_SOURCES])))")
    env = {**__import__("os").environ, "AR_STUDY": "synthetic", "AR_NO_DOTENV": "1"}
    env.pop("AR_BANK_DIR", None)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    *paths, sources = out.strip().split("|")
    assert all("study" in p and "synthetic" in p for p in paths)
    assert "simulated" in sources

    from askright import config
    assert config.COUNTED_SOURCES == ("real",)   # outside a study, simulated answers never count


def test_grader_score_cap_by_missing_essentials():
    from askright.grader import cap_by_essentials, score_cap
    from askright.schema import Grade

    assert score_cap([True, True, True]) == 5
    assert score_cap([True, False, True]) == 3
    assert score_cap([True, False]) == 3
    assert score_cap([False, False, True]) == 2
    assert score_cap([False]) == 2
    g = Grade(score=4, essentials_hit=[True, False, True], method="key_method", confidence=0.9, rationale="ok")
    assert cap_by_essentials(g, 3).score == 3 and "capped 4->3" in cap_by_essentials(g, 3).rationale
    assert cap_by_essentials(g, 4).score == 4           # model miscounted the essentials: leave the score alone
    low = g.model_copy(update={"score": 2})
    assert cap_by_essentials(low, 3) is low             # already under the cap
