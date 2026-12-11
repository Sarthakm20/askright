# Synthetic study: the whole pipeline with simulated people

The plan needs people at several points: practitioners to rank skills, a reviewer to check answer keys,
volunteers to answer questions, a second scorer, and an expert to rate volunteers. This is a solo project
with no access to working analysts yet, so every one of those roles is played by an AI model, in a
separate workspace, `study/synthetic/` (gitignored, because it holds copies of the private answer keys).

**What this shows:** every step runs end to end, and the numbers each step produces on data whose truth
is known by construction. **What it does not show:** that real people agree. A target "met" here is a
target the pipeline can measure, not one it has met with people. The real report (`reports/`) never
reads anything from the study.

## Who played each role

| Role in the plan | Played by |
|---|---|
| Answer-key reviewer (40 keys) | Claude (Opus 5.5), reading every question and key: 37 approved, 3 edited |
| Stress-answer scorer (60 answers) | Claude, who also wrote them, so these scores are the intended ones, not blind |
| Extraction checker (97 skills from 10 job ads) | `qwen/qwen3.8-27b` |
| Naming reviewers A and B | `openai/gpt-oss-20b` and `openai/gpt-oss-120b`, independently |
| 3 practitioners ranking 15 skills | 3 personas (fintech, e-commerce, consulting) played by `qwen/qwen3.8-27b` |
| 32 volunteers answering 16 questions (508 answers) | written by `qwen/qwen3.8-27b`: each simulated candidate has a true ability (1.2 to 4.8), a per-skill offset and a writing style; each answer is written at a target quality from those. The writer never sees the answer key |
| Second scorers for 100 answers (gold) | A = `openai/gpt-oss-20b`; B = Claude, scoring blind from `gold/reviewer_b.csv` (question, key and answer only, shuffled, no AI scores), exactly the sheet a real peer reviewer would fill. A gap of 2+ is settled by the median of A, B and the intended quality |
| Expert rating of each volunteer | the simulated candidate's true ability |
| Grader / judge | unchanged: Gemini flash-lite (prompt `grader_v2`) / `openai/gpt-oss-120b` |

Candidates are written by a model outside the grader's family (Google), so the grader never scores
its own family's writing.

## Results (December 2026)

| Target | Synthetic result |
|---|---|
| Grader agrees with gold, κ ≥ 0.7 | κ = 0.87 (95% CI 0.81-0.91), n = 100; the two reviewers agree at 0.83 |
| Stress set, 5 categories | all met with `grader_v2`; `grader_v1` missed "missing one idea" (3.4 vs ≤ 3.0) |
| Judge lets through ≤ 2 of 20 planted bad questions | 1 of 20 (the 20 good questions are still to run) |
| Answer keys changed by the reviewer | 3 of 40 (8%) |
| Extraction precision ≥ 90% | 91 of 97 (94%) |
| Ranking vs practitioners, Spearman ≥ 0.6 | 0.76 |
| Naming agreement ≥ 85% | 14 of 15 (93%) |
| Calibration (≥ 30 answers per question) | 15 of 16 questions calibrated, 6 flagged for a person |
| Adaptive ≥ fixed | no difference: 0.748 vs 0.751, intervals overlap almost entirely |

What the study changed in the pipeline:

- **Grader v2.** The stress set showed the grader giving about 3.4 to answers that miss one essential idea. `grader_v2` judges each idea strictly, and code caps the score by the ideas the grader itself marked missing (all present: 5; one of several missing: 3; otherwise 2). "Missing one idea" fell to 2.8, and correct answers by unlisted methods were not marked down (gap 0.05 both times).
- **A fair fixed form.** The first simulation's fixed form happened to hold only beginner questions, and adaptive "won" (0.76 vs 0.64). With a balanced form (4 beginner, 4 intermediate, all 5 skills) the two tie. Adaptive testing has not shown an advantage here; with only 16 questions it has little room to adapt.
- **Three key fixes** found by the review: scratch work left in a key, a wrong claim about inner joins, and a self-contradicting lookup key.

## Known weaknesses

- Simulated people agree with each other far more than real people do (the three practitioner personas
  reached Spearman 0.91-0.93 with each other), so agreement numbers are optimistic.
- The grader is scored against other AI models, not humans: κ here is AI-to-AI agreement.
- Simulated answers are cleaner than real typed answers, which have typos, half-finished thoughts and
  copy-pasted text.
- The writer was told each answer's quality, so the grader is partly being asked to recover a label.

## Re-running it

```
python scripts/synthetic_study.py setup keys checks answers regrade gold   # gold first writes reviewer_b.csv to fill
python scripts/synthetic_study.py reviewer-a gold experts
$env:AR_STUDY = "synthetic"
askright rank-skills --practitioners study/synthetic/data/practitioner_rankings.csv --onet data/taxonomy/software_skills.csv data/taxonomy/transferable_skills.csv --top 15
askright eval --part all
askright calibrate --answers study/synthetic/answers/answers.jsonl --write
askright simulate --answers study/synthetic/answers/answers.jsonl --experts study/synthetic/data/expert_ratings.csv --fixed-form study/synthetic/bank/forms/screening_synthetic.txt
askright report
```

The report lands in `study/synthetic/reports/final_report.md`, with a banner saying no real people took part.
