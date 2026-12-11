"""Synthetic study: run every step that needs people with simulated people instead, in study/synthetic/.

Nothing here touches the real bank, gold set or reports. Every role a person would play is taken by an
AI model and recorded in study/synthetic/roles.json, and the report carries a banner saying so.

  python scripts/synthetic_study.py setup        copy the bank and planted questions into the study
  python scripts/synthetic_study.py keys         AI answer-key review + stress-answer scores
  python scripts/synthetic_study.py checks       AI extraction check, naming check, 3 simulated practitioners
  python scripts/synthetic_study.py answers      32 simulated candidates answer 16 questions; the grader scores them
  python scripts/synthetic_study.py regrade      grade all answers with the current grader prompt (keeps old scores)
  python scripts/synthetic_study.py gold         2 other models score 100 of those answers blind (stand-in humans)
  python scripts/synthetic_study.py rate         2 outside models rate the blind comparison sheet
  python scripts/synthetic_study.py experts      true abilities as expert ratings + a fixed form for the simulation

Every step can be re-run: finished work is skipped (LLM replies are also cached). Then, with AR_STUDY=synthetic:
  askright eval --part all; askright calibrate --write; askright simulate ...; askright rank-skills ...; askright report
"""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import sys

os.environ["AR_STUDY"] = "synthetic"   # must be set before askright.config is imported

from pydantic import BaseModel, ConfigDict  # noqa: E402

from askright import bank, config, review  # noqa: E402
from askright import grader as grader_mod  # noqa: E402
from askright.grader import grade_answer  # noqa: E402
from askright.llm import LLMError, OpenAICompatLLM, get_llm, render, split_prompt  # noqa: E402
from askright.schema import append_jsonl, read_jsonl, write_jsonl  # noqa: E402

REAL = config.ROOT
W = config.WORK
GROQ = "https://api.groq.com/openai/v1"
ROLE = "data_analyst"
SEED = 11
AI_REVIEWER = "ai:claude-opus-5.5 (synthetic study)"

# Who plays each role. Candidates are written by a model outside the grader's family (Google), so the
# grader is not scoring its own family's writing; the two stand-in reviewers are two further models.
WRITER = ("qwen/qwen3.8-27b", GROQ, "GROQ_API_KEY")
REVIEWER_A = ("openai/gpt-oss-20b", GROQ, "GROQ_API_KEY")
REVIEWER_B = ("openai/gpt-oss-120b", GROQ, "GROQ_API_KEY")
HELPER = ("qwen/qwen3.8-27b", GROQ, "GROQ_API_KEY")   # extraction check, naming, practitioner personas
# Gold reviewer B fills a sheet, as a real peer reviewer would: question, key and answer only, no AI scores.
# In this study Claude filled it (gpt-oss-120b and qwen ran out of daily tokens; neither is in Claude's family).
GOLD_B = "claude-opus-5.5 via study/synthetic/gold/reviewer_b.csv"

N_CANDIDATES, N_QUESTIONS, BATCH, N_GOLD = 32, 16, 2, 100
STYLES = ["concise, in short bullet-like sentences", "long-winded, repeats itself a little",
          "non-native English with small grammar slips, but clear ideas", "very brief, one to three sentences",
          "confident, uses a lot of jargon", "structured, step by step"]
QUALITY_SHIFT = {"beginner": 0.6, "intermediate": 0.0, "advanced": -0.6}

# The AI review of the 40 keys in bank/review/key_review.csv (Claude read every question and key). The edited
# keys live in study/synthetic/key_edits.json, gitignored like every answer key: {id: {new_essential, reason}}.
# Everything not listed there is approved as written.
KEY_EDITS_JSON = W / "key_edits.json"


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_id: str
    answer: str


class _Answers(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answers: list[_Answer]


class _Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row: int
    supported: bool


class _Verdicts(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdicts: list[_Verdict]


class _Rank(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skill: str
    rank: int


class _Ranking(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ranking: list[_Rank]


class _Name(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skill: str
    standard_name: str


class _Names(BaseModel):
    model_config = ConfigDict(extra="forbid")
    names: list[_Name]


class _QRating(BaseModel):
    model_config = ConfigDict(extra="forbid")
    blind_id: str
    correctness: int
    clarity: int
    level_fit: int


class _QRatings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ratings: list[_QRating]


def llm(spec):
    return OpenAICompatLLM(*spec)


def ask(model, system, user, schema, tries=3):
    """Groq models now and then fail to produce valid JSON (400); a retry usually works."""
    import openai

    for i in range(tries):
        try:
            return model.structured(system, user, schema)
        except openai.BadRequestError as e:
            if i == tries - 1:
                raise
            print(f"  {model.model}: bad JSON, retrying ({e.status_code})", flush=True)


def roles() -> dict:
    return {
        "answer-key reviewer": AI_REVIEWER, "stress-answer scorer": AI_REVIEWER + "; wrote the answers too",
        "extraction checker": HELPER[0], "naming reviewers": f"{REVIEWER_A[0]} and {REVIEWER_B[0]}",
        "practitioners": f"3 personas played by {HELPER[0]}",
        "candidates": f"{N_CANDIDATES} simulated candidates written by {WRITER[0]} at set quality levels",
        "gold reviewers": f"A = {REVIEWER_A[0]}, B = {GOLD_B}, blind to AI scores; 2+ point gaps "
                          "settled by the median with the intended quality",
        "expert ratings": "each simulated candidate's true ability, known by construction",
        "grader": config.GRADER_MODEL, "judge": config.JUDGE_MODEL,
    }


def setup():
    (W / "bank").mkdir(parents=True, exist_ok=True)
    for sub in ("gold", "answers", "checks", "reports", "bank/review", "bank/forms"):
        (W / sub).mkdir(parents=True, exist_ok=True)
    if not (W / "bank" / f"{ROLE}.jsonl").exists():
        shutil.copy(REAL / "bank" / f"{ROLE}.jsonl", W / "bank" / f"{ROLE}.jsonl")
    for f in ("questions.jsonl", "planted_notes.jsonl"):   # never overwrite: the study adds good questions
        if not (W / "gold" / f).exists():
            shutil.copy(REAL / "gold" / f, W / "gold" / f)
    for f in ("generation_log.jsonl", "gate_results.json", "eval.json"):
        if (REAL / "reports" / f).exists() and not (W / "reports" / f).exists():
            shutil.copy(REAL / "reports" / f, W / "reports" / f)
    (W / "roles.json").write_text(json.dumps(roles(), indent=2), encoding="utf-8")
    print(f"study workspace ready: {W}")


def keys():
    src = REAL / "bank" / "review" / "key_review.csv"
    with open(src, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    edits = json.loads(KEY_EDITS_JSON.read_text(encoding="utf-8")) if KEY_EDITS_JSON.exists() else {}
    for r in rows:
        if r["id"] in edits:
            r.update(decision="edit", new_essential=edits[r["id"]]["new_essential"], notes=edits[r["id"]]["reason"])
        else:
            r["decision"] = "approve"
    sheet = W / "bank" / "review" / "key_review.csv"
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=review.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    qs = bank.load(ROLE)
    changed, summary = review.apply_sheet(sheet, qs, AI_REVIEWER)
    bank.save(ROLE, qs)
    print("keys:", json.dumps(summary))

    with open(REAL / "bank" / "review" / "stress_check.csv", newline="", encoding="utf-8-sig") as f:
        stress = list(csv.DictReader(f))
    for r in stress:
        r["gold"] = r["intended_gold"]
    st_sheet = W / "bank" / "review" / "stress_check.csv"
    with open(st_sheet, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(stress[0]))
        w.writeheader()
        w.writerows(stress)
    kept, s = review.apply_stress_sheet(st_sheet, bank.load(ROLE))
    write_jsonl(config.GOLD / "stress.jsonl", kept)
    print("stress:", json.dumps(s))


def checks():
    helper = llm(HELPER)
    # 1. extraction precision: does the evidence sentence really ask for the skill?
    with open(REAL / "data" / "checks" / "extraction_check.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for start in range(0, len(rows), 25):
        chunk = rows[start:start + 25]
        listing = "\n".join(f"{start + i}. skill: {r['skill']} | sentence: {r['evidence']}"
                            for i, r in enumerate(chunk))
        v = ask(helper,
            "You check a skill extractor. For each row, answer supported = true only if the sentence, taken from "
            "a job ad, really asks for or mentions that skill as something the job needs. Return one verdict per "
            "row number.", listing, _Verdicts)
        got = {x.row: x.supported for x in v.verdicts}
        for i, r in enumerate(chunk):
            if start + i in got:
                r["supported"] = "yes" if got[start + i] else "no"
    with open(config.CHECKS / "extraction_check.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"extraction check: {sum(r['supported'] == 'yes' for r in rows)}/{len(rows)} supported")

    sm = json.loads((REAL / "reports" / "skillmap.json").read_text(encoding="utf-8"))
    top = sm["jd_ranking"][:15]
    # 2. naming: two models each pick a standard name for every skill, independently
    listing = "\n".join(f"- {s}: suggestions {[x['name'] for x in sm['standard_name_suggestions'].get(s, [])]}"
                        for s in top)
    picks = {}
    for tag, spec in (("reviewer_a", REVIEWER_A), ("reviewer_b", REVIEWER_B)):
        names = ask(llm(spec),
            "For each skill from Data Analyst job ads, give the standard skill name you would use in a skills "
            "taxonomy. Prefer one of the suggestions when one fits; otherwise write a short standard name. "
            "Return the skill exactly as given.", listing, _Names)
        picks[tag] = {n.skill.strip().lower(): n.standard_name for n in names.names}
    with open(config.CHECKS / "naming_check.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["skill", "reviewer_a", "reviewer_b"])
        for s in top:
            w.writerow([s, picks["reviewer_a"].get(s, ""), picks["reviewer_b"].get(s, "")])
    print("naming check written")

    # 3. three practitioner personas rank the same 15 skills
    personas = [
        "a senior data analyst with 6 years at a fintech company in Bengaluru, who hires junior analysts",
        "a data analyst with 3 years at an e-commerce company in Gurugram, working mostly on dashboards",
        "an analytics consultant with 5 years at a consulting firm in Mumbai, serving retail and FMCG clients",
    ]
    shuffled = top[:]
    random.Random(SEED).shuffle(shuffled)
    out = W / "data" / "practitioner_rankings.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["practitioner", "skill", "rank"])
        for i, p in enumerate(personas, 1):
            r = ask(helper,
                f"You are {p}. Rank the skills below from 1 (most important) to {len(top)} for an entry- to "
                "mid-level Data Analyst job in India, from your own experience. Use every rank exactly once and "
                "return each skill exactly as written.", "\n".join(shuffled), _Ranking)
            for x in r.ranking:
                w.writerow([f"p{i}", x.skill, x.rank])
    print(f"practitioner rankings -> {out}")


def _questions():
    qs = [q for q in bank.load(ROLE) if q.status == "approved"]
    order = {"concept": 0, "scenario": 1, "numeric": 2, "behavioural": 3}
    cells: dict[tuple, list] = {}
    for q in sorted(qs, key=lambda q: (order.get(q.type, 9), q.id)):
        cells.setdefault((q.skill, q.level), []).append(q)
    picked, rnd = [], 0
    while len(picked) < N_QUESTIONS and any(len(v) > rnd for v in cells.values()):
        for _cell, v in sorted(cells.items()):
            if len(v) > rnd and len(picked) < N_QUESTIONS:
                picked.append(v[rnd])
        rnd += 1
    return picked


def _candidates(skills):
    rng = random.Random(SEED)
    thetas = [1.2 + 3.6 * i / (N_CANDIDATES - 1) for i in range(N_CANDIDATES)]
    rng.shuffle(thetas)
    return [{"candidate_id": f"sim-{i + 1:02d}", "theta": round(t, 2), "style": STYLES[i % len(STYLES)],
             "offset": {s: round(rng.gauss(0, 0.5), 2) for s in skills}} for i, t in enumerate(thetas)]


def _write(writer, q, batch, targets) -> dict[str, str]:
    """One call per batch; if a batch keeps failing to come back as valid JSON, one call per candidate."""
    import openai

    def call(group):
        listing = "\n".join(f"- {c['candidate_id']}: quality {targets[c['candidate_id']]}, style: {c['style']}"
                            for c in group)
        system, user = split_prompt(render("simulated_candidates_v1", level=q.level, question=q.question,
                                           candidates=listing))
        return {a.candidate_id: a.answer for a in ask(writer, system, user, _Answers).answers}

    failures = (openai.BadRequestError, LLMError)   # bad JSON, or a reply too long for the per-minute limit
    try:
        return call(batch)
    except failures:
        print("  batch failed; writing one candidate at a time", flush=True)
        out = {}
        for c in batch:
            try:
                out.update(call([c]))
            except failures:
                print(f"  {c['candidate_id']} skipped on {q.id}", flush=True)
        return out


def regrade():
    """Grade every answer with the current grader prompt; the old score is kept as score_<old prompt>."""
    rows = read_jsonl(config.ANSWERS_JSONL)
    qs, grader = {q.id: q for q in bank.load(ROLE)}, get_llm("grader")
    now = grader_mod.GRADER_PROMPT
    for i, r in enumerate(rows, 1):
        old = r.get("grader_prompt", "grader_v1")
        if old == now:
            continue
        res = grade_answer(grader, qs[r["question_id"]], r["answer"])
        r[f"score_{old}"] = r["score"]
        r.update(score=res.grade.score, ai_score=res.grade.score, confidence=res.grade.confidence,
                 needs_human=res.needs_human, grader_prompt=now)
        if i % 16 == 0:
            write_jsonl(config.ANSWERS_JSONL, rows)
            print(f"regraded {i}/{len(rows)}", flush=True)
    write_jsonl(config.ANSWERS_JSONL, rows)
    print(f"all {len(rows)} answers graded with {now}")


def answers():
    qs = _questions()
    cands_path = W / "answers" / "candidates.json"
    if cands_path.exists():
        cands = json.loads(cands_path.read_text(encoding="utf-8"))
    else:
        cands = _candidates(sorted({q.skill for q in qs}))
        cands_path.write_text(json.dumps(cands, indent=2), encoding="utf-8")
    (W / "answers" / "questions.txt").write_text("\n".join(q.id for q in qs), encoding="utf-8")
    writer, grader = llm(WRITER), get_llm("grader")
    done = {(r["candidate_id"], r["question_id"]) for r in read_jsonl(config.ANSWERS_JSONL)}
    rng = random.Random(SEED + 1)
    for q in qs:
        targets = {c["candidate_id"]: max(1, min(5, round(c["theta"] + c["offset"][q.skill] + QUALITY_SHIFT[q.level]
                                                          + rng.gauss(0, 0.5)))) for c in cands}
        todo = [c for c in cands if (c["candidate_id"], q.id) not in done]
        for b in range(0, len(todo), BATCH):
            batch = todo[b:b + BATCH]
            got = _write(writer, q, batch, targets)
            for c in batch:
                text = got.get(c["candidate_id"])
                if not text:
                    continue
                res = grade_answer(grader, q, text)
                append_jsonl(config.ANSWERS_JSONL, {
                    "candidate_id": c["candidate_id"], "question_id": q.id, "answer": text,
                    "score": res.grade.score, "ai_score": res.grade.score, "confidence": res.grade.confidence,
                    "needs_human": res.needs_human, "intended_quality": targets[c["candidate_id"]],
                    "source": "simulated", "phase": "calibration", "writer": writer.model,
                    "grader_prompt": grader_mod.GRADER_PROMPT})
            print(f"{q.id}: {min(b + BATCH, len(todo))}/{len(todo)} answered and graded", flush=True)
    print(f"{len(read_jsonl(config.ANSWERS_JSONL))} simulated answers in {config.ANSWERS_JSONL}")


def _score(model, q, text, tries=3):
    import openai

    for _ in range(tries):
        try:
            return grade_answer(model, q, text).grade.score
        except (openai.BadRequestError, LLMError) as e:
            if "resets in" in str(e):   # daily cap: stop, the run resumes where it left off
                raise
            print(f"  {model.model}: {type(e).__name__}, retrying", flush=True)
    return None


def _gold_pick():
    rows = read_jsonl(config.ANSWERS_JSONL)
    qs = {q.id: q for q in bank.load(ROLE)}
    path = config.GOLD / "answers.jsonl"
    have = {g["answer_id"]: g for g in read_jsonl(path)}
    rng = random.Random(SEED + 2)
    by_q = {}
    for r in rows:
        by_q.setdefault(r["intended_quality"], []).append(r)
    picked = []
    for qual in sorted(by_q):   # stratified by intended quality, so all score levels are represented
        pool = sorted(by_q[qual], key=lambda r: (r["candidate_id"], r["question_id"]))
        picked += rng.sample(pool, min(len(pool), N_GOLD // len(by_q)))
    picked = picked[:N_GOLD]
    return picked, qs, path, have


def gold():
    picked, qs, path, have = _gold_pick()
    sheet = config.GOLD / "reviewer_b.csv"
    if not sheet.exists():   # shuffled, and no AI scores or intended quality: B scores blind
        order = picked[:]
        random.Random(SEED + 3).shuffle(order)
        with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["answer_id", "question", "essential", "answer", "score_b"])
            for r in order:
                q = qs[r["question_id"]]
                w.writerow([f"a-{r['candidate_id']}-{q.id}", q.question, " | ".join(q.answer_key.essential),
                            r["answer"], ""])
        print(f"reviewer B: fill score_b (1-5) in {sheet}, then run gold again")
        return
    with open(sheet, newline="", encoding="utf-8-sig") as f:
        b_scores = {r["answer_id"]: int(r["score_b"]) for r in csv.DictReader(f) if r["score_b"].strip()}
    ra = llm(REVIEWER_A)
    out = []
    for i, r in enumerate(picked, 1):
        aid = f"a-{r['candidate_id']}-{r['question_id']}"
        if aid in have:
            out.append(have[aid])
            continue
        q = qs[r["question_id"]]
        b = b_scores.get(aid)
        a = _score(ra, q, r["answer"]) if b is not None else None
        if a is None or b is None:
            print(f"  skipped {aid}: a reviewer kept failing", flush=True)
            continue
        g = (a + b) / 2 if abs(a - b) <= 1 else sorted([a, b, r["intended_quality"]])[1]
        out.append({"answer_id": aid, "candidate_id": r["candidate_id"], "question_id": q.id, "answer": r["answer"],
                    "source": "simulated", "reviewer_a": a, "reviewer_b": b, "gold": g})
        write_jsonl(path, out)
        print(f"gold {i}/{len(picked)}", flush=True)
    write_jsonl(path, out)
    print(f"{len(out)} gold answers -> {path}")


def reviewer_a():
    """Score the gold sample with reviewer A ahead of time (replies are cached, so gold reuses them)."""
    picked, qs, _, _ = _gold_pick()
    ra = llm(REVIEWER_A)
    for i, r in enumerate(picked, 1):
        _score(ra, qs[r["question_id"]], r["answer"])
        print(f"reviewer A {i}/{len(picked)}", flush=True)


# Three-way comparison raters: neither wrote nor judged any of the questions, and neither is Google (the
# generator for sources A, B and C). Claude can't rate: it read the source-C questions in the key review.
RATERS = {"rater_qwen": ("qwen/qwen3.8-27b", GROQ, "GROQ_API_KEY"),
          "rater_gptoss20b": ("openai/gpt-oss-20b", GROQ, "GROQ_API_KEY")}
RATE_SYSTEM = (
    "You are an experienced data analyst who interviews candidates for entry- to mid-level Data Analyst jobs. "
    "Rate each interview question from 1 (poor) to 5 (excellent) on three criteria:\n"
    "- correctness: technically accurate, answerable, with a defensible right answer; no false premise\n"
    "- clarity: unambiguous and well written; a candidate knows what is being asked\n"
    "- level_fit: matches the stated level (beginner, intermediate or advanced)\n"
    "Judge each question on its own. Return one rating per blind_id.")


def rate():
    """Each rater fills its own copy of the blind sheet (comparison/<rater>.csv), 10 questions per call."""
    from askright import compare

    sheet = config.COMPARISON / "rating_sheet.csv"
    with open(sheet, newline="", encoding="utf-8-sig") as f:
        items = list(csv.DictReader(f))
    for name, spec in RATERS.items():
        out = config.COMPARISON / f"{name}.csv"
        done = compare.load_ratings(out) if out.exists() else {}
        model = llm(spec)
        for start in range(0, len(items), 10):
            chunk = [r for r in items[start:start + 10] if r["blind_id"] not in done]
            if not chunk:
                continue
            listing = "\n\n".join(f"{r['blind_id']} (level: {r['level']}, skill: {r['skill']})\n{r['question']}"
                                   for r in chunk)
            got = ask(model, RATE_SYSTEM, listing, _QRatings).ratings
            for g in got:
                if g.blind_id in {r["blind_id"] for r in chunk}:
                    done[g.blind_id] = {c: max(1, min(5, getattr(g, c))) for c in compare.CRITERIA}
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=compare.SHEET_COLUMNS)
                w.writeheader()
                for r in items:
                    w.writerow({**r, **done.get(r["blind_id"], {c: "" for c in compare.CRITERIA})})
            print(f"{name}: {len(done)}/{len(items)}", flush=True)


def experts():
    cands = json.loads((W / "answers" / "candidates.json").read_text(encoding="utf-8"))
    with open(W / "data" / "expert_ratings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["candidate_id", "rating"])
        for c in cands:
            w.writerow([c["candidate_id"], c["theta"]])
    qids = (W / "answers" / "questions.txt").read_text(encoding="utf-8").split()
    # fixed form: the same 8 questions for everyone, 4 beginner + 4 intermediate covering all 5 skills.
    # qids[:10] is one question per cell: (dataviz, python, spreadsheets, sql, statistics) x (beg, int).
    fixed = [qids[i] for i in (0, 1, 2, 3, 4, 7, 8, 9)]
    (W / "bank" / "forms" / "screening_synthetic.txt").write_text("\n".join(fixed) + "\n", encoding="utf-8")
    print("expert ratings and fixed form written")


if __name__ == "__main__":
    steps = {"setup": setup, "keys": keys, "checks": checks, "answers": answers, "regrade": regrade,
             "reviewer-a": reviewer_a, "gold": gold, "rate": rate,
             "experts": experts}
    for name in sys.argv[1:] or ["setup"]:
        steps[name]()
