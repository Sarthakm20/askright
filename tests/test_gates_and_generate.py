from askright import gates, generate
from askright.llm import FakeLLM, LLMError, check_families
from askright.schema import AnswerPair, Grade, JudgeVerdict, QuestionBatch


def verdict(**scores):
    base = dict(correctness=5, clarity=5, level_fit=5, key_accuracy=5, bias_flag=False, bias_reason="", notes="ok")
    return JudgeVerdict(**{**base, **scores})


def test_judge_rules(make_question):
    q = make_question(1)
    cases = [(verdict(), "passed_gates"), (verdict(clarity=3), "needs_review"),
             (verdict(key_accuracy=2), "rejected"), (verdict(bias_flag=True, bias_reason="x"), "needs_review")]
    for v, expected in cases:
        r = gates.GateResult(id=q.id)
        gates.apply_judge(r, v)
        assert r.status == expected, v


def test_dedupe_catches_reworded_copy(make_question, seed_questions):
    sql = next(q for q in seed_questions if q.id == "da-sql-int-001")
    copy = make_question(1, question=sql.question.replace("What went wrong", "What is wrong"))
    fresh = make_question(2, question="Explain when you would use a window function instead of GROUP BY, "
                                       "with an example of a running total per customer.")
    found = gates.dedupe_gate([copy, fresh], seed_questions, seed_texts=[])
    assert copy.id in found and fresh.id not in found


def test_bias_word_list(make_question):
    q = make_question(1, question="A salesman notices his Diwali sales dip; how would he analyse it with SQL?")
    hits = gates.bias_hits(q)
    assert any(h.startswith("gender") for h in hits) and any(h.startswith("religion") for h in hits)


def test_answerability_flags_wrong_key(make_question):
    q = make_question(1)
    judge = FakeLLM(lambda s, u, schema: verdict() if schema is JudgeVerdict
                    else AnswerPair(strong_answer="strong", weak_answer="weak"), family="judge")
    # grader scores the strong answer low: the key is probably wrong
    grader = FakeLLM(lambda s, u, schema: Grade(score=2, essentials_hit=[False], method="invalid",
                                                confidence=0.9, rationale=""))
    (r,) = gates.run_gates([q], [], [], judge, grader)
    assert r.status == "needs_review" and "answerability" in r.reviews[0]


def test_coverage_reports_gaps(skill_map, make_question):
    qs = [make_question(i, subtopic=s, demands=d, status="approved")
          for i, (s, d) in enumerate([("joins", "debugging"), ("joins", "application"), ("window_functions", "concept"),
                                      ("subqueries_ctes", "problem-solving"), ("date_handling", "debugging")])]
    cells = {(c.skill, c.level): c for c in gates.coverage(qs, skill_map)}
    assert cells[("sql", "intermediate")].ok
    assert not cells[("sql", "beginner")].ok
    lopsided = [make_question(i, subtopic="joins", status="approved") for i in range(5)]
    c = {(c.skill, c.level): c for c in gates.coverage(lopsided, skill_map)}[("sql", "intermediate")]
    assert any("subtopic" in p for p in c.problems)


def test_families_must_differ():
    check_families(FakeLLM(family="anthropic"), FakeLLM(family="google"))
    try:
        check_families(FakeLLM(family="anthropic"), FakeLLM(family="anthropic"))
    except LLMError:
        return
    raise AssertionError("same family should be refused")


def test_fill_cell_stops_after_three_rounds_and_reports_gap(skill_map, seed_questions):
    row = next(r for r in skill_map if r.skill == "statistics" and r.level == "advanced")
    import random

    rng = random.Random(0)
    vocab = ("cohort uplift variance power sample bias randomise confounder metric lift holdout novelty "
             "seasonality bootstrap prior posterior funnel churn retention segment stratify").split()

    def gen(system, user, schema):
        assert schema is QuestionBatch
        n = int(user.split()[1])
        qs = []
        for _ in range(n):
            qs.append({"subtopic": "experiment_design", "type": "concept", "demands": "concept",
                       "question": " ".join(rng.choice(vocab) for _ in range(25)) + "?",
                       "answer_key": {"essential": ["idea"], "accepted_methods": [], "bonus": []},
                       "rubric": {"1": "a", "3": "b", "5": "c"}})
        return QuestionBatch(questions=qs)

    judge = FakeLLM(lambda s, u, schema: verdict(level_fit=3) if schema is JudgeVerdict
                    else AnswerPair(strong_answer="s", weak_answer="w"), family="judge")
    grader = FakeLLM(lambda s, u, schema: Grade(score=4 if "s\n" in u or u.endswith("s\n</answer>") else 1,
                                                essentials_hit=[True], method="key_method", confidence=0.9,
                                                rationale=""))
    cands, rep = generate.fill_cell(FakeLLM(gen), judge, grader, row, seed_questions, [])
    assert rep.rounds == 3 and rep.candidates == 30 and rep.passed == 0 and rep.gap
    assert all(q.status == "needs_review" for q in cands)
    assert cands[0].id == "da-statistics-adv-001" and len({q.id for q in cands}) == 30
    assert all(q.level == "advanced" and q.provenance.skill_map_row == row.row for q in cands)
