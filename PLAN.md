# AskRight: solo plan (trial project)

This is the original architecture plan (PDF), resized for **one person, no
mentors, eight weeks**. The architecture, the gates and the eight evaluation questions are
unchanged. What changes is who does the human work, how much of it, and how the results are
labelled. Every number below is a target, not a result.

The partner in the brief is called **HireNest** here.

## What changes because I'm working alone

| In the original plan | Solo version | What it costs in evidence |
|---|---|---|
| 3 students, ~360 h | 1 person, ~15 h/week, **~130 h** | Fewer labels; stretch roles dropped unless far ahead |
| 2 reviewers score every gold answer blind | **Me** on all gold answers; **one peer** (a classmate or friend who works with data) on a 100-answer subset. If no peer: I re-score 100 answers blind after at least 10 days | Human-human κ comes from 100 answers, or is an intra-rater ceiling, which is weaker. Stated in the report |
| 2 experts rate each calibration volunteer | **One practitioner** rates the volunteers (about 6 min each); fallback: my blind rating plus self-reported experience | Adaptive vs fixed is pilot evidence only |
| 3 practitioners rank skills | Same: 3 working data analysts, 20 min each, through a form | Unchanged |
| 300 gold answers | **200** (100 pilot + 100 calibration), split by question type, ≤ 10 per candidate (the plan's own fallback) | Wider κ intervals |
| 190 gold questions (40 planted bad) | **100** (80 good + **20 planted bad**, 4 per failure type; at least half subtle) | 2 of 20 approved has a 95% interval of about 3–30%: screening only |
| 100 stress answers | **60**: 40 different-method + 5 of each other type (fallback) | Four small categories are reported as counts |
| Calibrate 20 questions × 30 volunteers | **15 questions × ≥ 30 volunteers** (450 answers), 40 sign-ups targeted. Under 20 volunteers: calibrate 10 | Fewer calibrated items for adaptive selection |
| Sales and support roles (stretch) | Only if the pilot gate passes **and** I'm a week ahead at the end of week 5 | Usually: one role is the deliverable |

I write the planted bad questions and stress answers myself, a few days before I label anything,
so I'm not scoring items I've just written.

## Hours

| Work | Hours |
|---|---|
| Pipeline, CI, demo (week 1 is mostly done in this repo) | 35 |
| JDs, skill map, generation, answer-key checks | 20 |
| Gold labels: answers, questions, stress set | 30 |
| Pilot and calibration sessions, recruiting | 15 |
| Analysis, report, walkthrough | 15 |
| Spare | 15 |
| **Total** | **130** |

People I need: 3 practitioners (20 min each), 1 peer reviewer (~5 h), 1 practitioner for
volunteer ratings and the blind three-way comparison (~5 h), 10 pilot volunteers, ≥ 30
calibration volunteers (college groups and data communities; ask from week 2).

## Phases

| Phase | Weeks | Work | Done when |
|---|---|---|---|
| P0 Foundations | W1 | Repo, CI, schema, gates, grader, demo; ~50 Indian Data Analyst JDs (public Kaggle datasets, and HireNest JDs if shared); O*NET/ESCO files | `ci.yml` green; JDs deduplicated and personal data removed |
| P1 Pilot | W2–3 | Skill map checked by 3 practitioners; 30–50 questions through every gate; I check every answer key; 10 volunteers × 10 questions (100 answers); I and the AI grade all 100, the peer grades 50 | Grader κ and judge catch rate measured and reported, whatever they are |
| P2 Fill the role | W4–5 | All 15 cells; three-way blind test (A: today's HireNest-style process, B: generator + mechanical checks, C: full pipeline), 2 per cell | Bank v0.1, ~75 questions; every cell ≥ 5 questions, ≥ 3 subtopics, ≥ 2 demand types, or listed as a gap; judge first-pass ≥ 80% |
| P3 Calibration | W6 | ≥ 30 volunteers answer the same 15 questions (none from the pilot) in random order; AI grades all; 100 go into the gold set; practitioner rates each volunteer | Bank v0.2; each calibrated question has ≥ 30 answers |
| P4 Adaptive vs fixed | W7 | Post-hoc simulation (`askright simulate`); deploy the demo to Hugging Face Spaces | Spearman with practitioner ratings for both, with 95% intervals |
| P5 Evaluate + hand over | W8 | Final metrics, error analysis, report, runbook | Every target reported as met or missed |

## Pilot gate (decides whether anything beyond Data Analyst happens)

Grader κ ≥ 0.6 on the 100 pilot answers **and** ≤ 3 of 20 planted bad questions approved **and**
answer keys needing changes ≤ 10%.

## If things slip

Cut in this order: demo polish → stretch roles → live adaptive check → calibration size. My
grading of the pilot answers and the gold set are never cut.

| Trigger | Fallback |
|---|---|
| Pilot grader κ < 0.5 | No stretch. Weeks 4–5 go to fixing the rubric and grader prompt |
| Pilot grader κ 0.5–0.6 | AI scores are not trusted for calibration: I score all calibration answers (~12 h), paid for by dropping stretch and cutting stress to 40 |
| No peer reviewer by week 3 | Blind self re-score after 10 days; report it as intra-rater agreement |
| < 20 calibration volunteers by end of week 6 | Calibrate 10 questions; adaptive result reported as pilot evidence only |
| Behind plan at end of week 5 | Stop new cells; the one-role evidence is the deliverable |
| HireNest JDs never arrive | Public Kaggle JDs only, stated as a limitation |

## The eight questions (targets unchanged; sample sizes smaller)

| Question | Metric | Target |
|---|---|---|
| Does the AI grade like a human? | QWK vs gold on 200 answers, by question type, with candidate-resampled intervals; human ceiling beside it | Overall ≥ 0.70; each type ≥ 0.60 or it stays human-graded |
| Does it handle hard answers? | 60 stress answers | Different method or wording: gap ≤ 0.5; missing idea / wrong reasoning ≤ 3; confidently wrong ≤ 2 |
| Does the judge stop bad questions? | Planted bad approved, of 20 | ≤ 2 of 20, no type over 2, with its interval |
| Are the answer keys right? | Share of pilot keys I had to change | Report it; above 10%, keep checking every key |
| Is the skill map sound? | Extraction precision on 10 JDs; Spearman vs practitioners on ~15 skills; naming agreement on 50 (peer re-check) | ≥ 90%; ≥ 0.6; ≥ 85% |
| Is each question useful? | Difficulty p and discrimination r, ≥ 30 answers | Flag if p outside 0.3–0.8 or r < 0.2; I decide rewrite or retire |
| Which part adds quality? | Blind ratings of A vs B vs C (30 each); gate removal on gold questions | C above A and B; every gate catches something no other does, or it is dropped |
| Does adaptive beat fixed? | Post-hoc simulation, Spearman with practitioner ratings | Adaptive ≥ fixed, directional only |

Small samples are reported as pilot evidence with their intervals, never as settled results.
