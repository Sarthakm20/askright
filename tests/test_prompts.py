"""Prompt snapshot tests: every template renders with the variables its caller passes,
and keeps the instructions the gates depend on."""

import pytest

from askright import config, generate
from askright.llm import render, split_prompt


@pytest.mark.parametrize("qtype", config.QUESTION_TYPES)
def test_generator_prompts_render(qtype):
    system, user = split_prompt(render(generate.prompt_name(qtype), n="3", role="data analyst", skill="SQL",
                                       level="intermediate", subtopics=["joins"], demands=["debugging"],
                                       avoid=["(none yet)"]))
    assert qtype in system and "ACCEPTED METHOD" in system
    assert "Write 3" in user and "joins" in user and "$" not in user


def test_judge_grader_answerability_extract_render():
    kw = dict(role="data analyst", skill="sql", level="beginner", type="concept", demands="concept",
              question="Q?", answer_key={"essential": ["x"]}, rubric={"1": "a"})
    assert "planted" not in split_prompt(render("judge_v1", **kw))[0]
    s, u = split_prompt(render("grader_v1", level="beginner", question="Q?", essential=["x"],
                               accepted_methods=[], bonus=[], rubric={"1": "a"}, answer="costs $5"))
    assert "Credit any valid method" in s and "costs $5" in u
    split_prompt(render("answerability_v2", level="beginner", question="Q?"))
    split_prompt(render("skill_extract_v1", role="data analyst", jd="text"))


def test_missing_variable_raises():
    with pytest.raises(KeyError):
        render("answerability_v2", level="beginner")
