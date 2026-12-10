# Gold data

The yardstick for the grader and the judge. Labelled blind (without seeing AI scores), then
reconciled. Never mixed with synthetic answers. Real answers carry ids only, no names.

## `answers.jsonl`: real answers with human scores

```json
{"answer_id": "a-0001", "candidate_id": "c-1a2b3c4d", "question_id": "da-sql-int-001",
 "answer": "...", "source": "pilot", "reviewer_a": 4, "reviewer_b": 3, "gold": 3.5}
```

`reviewer_b` is the peer, or my own blind re-score (say which in the report). `gold`: a 1-point gap
is averaged; a gap of 2+ is discussed and decided. No candidate contributes more than 10 rows.

## `stress.jsonl`: hard cases, scored apart from real answers

```json
{"id": "s-001", "question_id": "da-sql-int-001", "category": "different_method", "answer": "...", "gold": 5}
```

Categories: `different_method` (40), `different_wording`, `missing_idea`, `confidently_wrong`,
`wrong_reasoning` (5 each in the solo plan).

## `questions.jsonl`: question verdicts, including planted bad ones

A full question record (same schema as `bank/`) plus:

```json
{"gold_label": "bad", "bad_type": "wrong_key"}
```

`bad_type`: `wrong_key`, `two_right_answers`, `wrong_level`, `ambiguous`, `false_premise`
(4 each in the solo plan, at least half subtle). Planted ids must not collide with bank ids.
