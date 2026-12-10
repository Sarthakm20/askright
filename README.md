# AskRight

Ask the right question: every interview question is checked before a candidate ever sees it.

Map a role to its skills and levels, have an LLM write interview questions with scoring guides,
and make every question pass automated gates in CI before it reaches a live mock interview.
Questions are handled like code: gated, reviewed, released as a version. While volunteers are answering, the
real questions and their answer keys are kept out of this public repo (see *Public repo, private bank*).

Pilot scope: **one role, Data Analyst** (5 skills × 3 levels = 15 cells). See [PLAN.md](PLAN.md)
for the solo plan, phases and targets.

```
Sources ─► Ingest ─► Skill mapper ─► Generator ─► QA gates ─► Question bank ─► Interview service
(JDs,      clean,    role→skill→     LLM, key,    dedupe,     JSONL in git,    mock (adaptive) /
O*NET,     de-PII,   level           rubric       judge,      SQLite on        screening (fixed)
ESCO)      dedupe                                 bias,       release               │
                                       ▲          answer-                           ▼
                                       │          ability                      Answer logs
                                       └──── regenerate weak cells ◄── Calibration ◄┘
```

## Setup

```powershell
pip install -e ".[dev,app]"
```

Credentials (only for the LLM steps; tests and the demo run without them): copy `.env.example` to `.env`
(gitignored) and fill in the keys. It is set up for Gemini as generator and grader and a Groq model as the
judge, both free tiers. Other options:

- Generator and grader (Claude): `ant auth login`, or set `ANTHROPIC_API_KEY`.
- Judge (a different model family, so no model approves its own output): a Google AI Studio key
  in `GEMINI_API_KEY`. Any OpenAI-compatible endpoint works: set `AR_JUDGE_BASE_URL`,
  `AR_JUDGE_MODEL` and `AR_JUDGE_API_KEY_ENV`.
- **Only a Gemini key?** Set `AR_GRADER_MODEL=gemini-3.5-flash-lite` and the grader uses Gemini too; CI does this
  by itself when the `ANTHROPIC_API_KEY` secret is missing. The generator must come from a different family
  than the judge, so generating with Gemini also needs a non-Gemini judge (e.g. a free Groq Llama key:
  `AR_JUDGE_BASE_URL=https://api.groq.com/openai/v1`, `AR_JUDGE_API_KEY_ENV=GROQ_API_KEY`,
  `AR_JUDGE_MODEL=llama-3.3-70b-versatile`).
- `AR_LLM_MODE=fake` runs everything offline with canned LLM output.

## Commands

| Step | Command |
|---|---|
| Clean JDs | `askright ingest data/raw/jds.csv data/clean/jds.jsonl` |
| Extract skills with evidence | `askright extract-skills --role data_analyst` |
| Rank vs practitioners, suggest O*NET/ESCO names | `askright rank-skills --practitioners data/practitioner_rankings.csv --esco data/taxonomy/skills_en.csv` |
| Fill cells (rounds of 10, max 3) | `askright generate --role data_analyst --skill sql --level intermediate` |
| Run gates (what CI runs) | `askright gates --changed-since origin/main --strict` |
| Coverage per cell | `askright coverage` |
| Grade one answer | `askright grade da-sql-int-001 "the join fans out..."` |
| Check answer keys before serving | `askright review-sheet`, fill `bank/review/key_review.csv`, then `askright review-apply --reviewer <you>` |
| Score the 60 stress answers | fill `gold` (1-5) in `bank/review/stress_check.csv`, then `askright stress-apply` |
| Golden-set eval | `askright eval --part all` |
| Calibrate (≥ 30 real answers) | `askright calibrate --write` |
| Adaptive vs fixed | `askright simulate --experts data/expert_ratings.csv --fixed-form bank/forms/screening_dev.txt` |
| Synthetic weak/average/strong answers (starting estimates only) | `askright synthetic`, then `askright synthetic --check` |
| Three-way blind comparison | `askright compare-build`, raters fill copies of `comparison/rating_sheet.csv`, then `askright compare-score rater1.csv rater2.csv` |
| Demo reports → GitHub issues | `askright triage-reports` (dry run), then `--create` |
| Weekly 10% audit | `askright audit` (also runs every Monday in `audit.yml`) |
| Stop serving a question now | `askright disable da-sql-int-001 --push --reason "issue #12"` |
| Final report, every target met / missed / not measured | `askright report` → `reports/final_report.md` |
| Demo, locally | `streamlit run app/streamlit_app.py` |
| Hosted demo answers back to your laptop | `askright pull-answers` |
| Get the private bank and gold set (new machine) | `askright pull-bank` |
| Save them to the private dataset repo | `askright gates --strict`, then `askright push-bank` |
| Release (SQLite, tag bank-vN in the private repo, redeploy) | `python scripts/release.py --deploy` |
| Roll back the bank | `askright pull-bank --revision bank-v3`, then `askright push-bank` |

## Hosted demo (Hugging Face Spaces)

Volunteers use a public Docker Space; everything private lives in a private dataset repo:

- **Space** (`AR_SPACE_ID`, public): the app code and prompts only. `scripts/build_space.py` refuses to build if
  any question or answer file would be included, because a public Space shows its files to anyone.
- **Dataset repo** (`AR_ANSWERS_DATASET`, private): `bank/` with the answer keys and the disabled list, which the
  Space re-reads every 5 minutes, plus one answers file and one reports file per Space start, pushed every 2
  minutes. A Space's disk is wiped on restart, so nothing is kept there.

First deploy: `hf auth login`, set `AR_SPACE_ID` and `AR_ANSWERS_DATASET`, run
`python scripts/build_space.py --deploy`, then in the Space settings add the secrets `HF_TOKEN` (write access) and
`ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` plus the variable `AR_GRADER_MODEL=gemini-3.5-flash-lite`, and the variable
`AR_ANSWERS_DATASET`. After that, `askright push-bank` updates the
questions without redeploying.

## Comparison source A

Source A stands for "questions made on the fly, the way it's done today": a plain chatbot prompt
(`prompts/baseline_today_v1.txt`) with none of our rules. It uses the judge's endpoint by default. To mirror a
ChatGPT-based flow, set `AR_BASELINE_BASE_URL=https://api.openai.com/v1`, `AR_BASELINE_API_KEY_ENV=OPENAI_API_KEY`
and `AR_BASELINE_MODEL` to the model that flow uses. Whoever rates must not open `comparison/key.json`.

## Evidence files for the final report

`askright report` reads whatever exists: `reports/*.json` written by `eval`, `rank-skills`, `calibrate`,
`compare-score`, `simulate`, `gates` and `generate`, plus two small checks you fill in by hand:

- `data/checks/extraction_check.csv`: `jd_id,skill,supported` (yes/no) for the skills pulled from 10 JDs
- `data/checks/naming_check.csv`: `skill,reviewer_a,reviewer_b` (the standard name each reviewer chose)

Answer-key changes are measured automatically: each generated question remembers a hash of its original key.

## Public repo, private bank

This repo is public, but anyone who reads an answer key before a mock interview makes the pilot and
calibration results meaningless. So while volunteers are answering:

- `bank/*.jsonl` (questions and keys) and `gold/*.jsonl` (volunteer answers and labels) are gitignored.
  They live in the private Hugging Face dataset repo (`AR_ANSWERS_DATASET`), synced with
  `askright push-bank` / `askright pull-bank`, and each release is tagged there (`bank-vN`).
- `bank/examples/` holds five made-up sample questions. Tests and CI's gates run on those.
- Nothing public shows question text or keys: the weekly audit issue lists ids only (`askright audit`
  locally shows the full text), and report issues omit the question text.
- CI's `eval` and `audit` workflows pull the private bank first when the repo variable
  `AR_ANSWERS_DATASET` and the secret `HF_TOKEN` are set.

Once collection is over, you can commit the bank and gold set if you want to publish them.

## A question's life

`draft` → gates → `passed_gates` / `needs_review` / `rejected` → I check the answer key and set
`status: approved` and `answer_key_checked_by` → served. Calibration later fills `difficulty` and
`discrimination`. A question reported in the demo is added to `bank/disabled.txt` the same day and
fixed, re-gated and pushed again.

## Layout

```
data/       skill_map.csv (in git); raw/, clean/, answers/, taxonomy/ are gitignored
bank/       one JSONL per role (private, gitignored), examples/ (public samples), disabled.txt, forms/
prompts/    generator (one per question type), judge, grader, answerability, skill extraction
gold/       labelled questions, answers and stress answers (private, gitignored; formats in gold/README.md)
src/askright/ ingest, mapper, generate, gates, grader, calibrate, interview, evaluate, bank, llm, cli,
            synthetic, compare, ops (issues + audit), hosted (Space storage), report
comparison/ blind rating sheet and its key (gitignored; raters must not open key.json)
app/        Streamlit mock-interview UI
tests/      unit tests + prompt snapshot tests
scripts/    release.py, build_space.py
.github/workflows/  ci.yml, eval.yml, audit.yml
```

## Data rules

Only open data or data HireNest shares. No scraping against a site's terms. Anything from HireNest
stays out of this public repo: `data/raw`, `data/clean` and the seed bank are gitignored. Volunteer
answers are stored under a random id with no names, in the private dataset repo only.
