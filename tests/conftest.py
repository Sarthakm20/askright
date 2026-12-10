import os

os.environ["AR_NO_DOTENV"] = "1"  # tests never read your .env or use real keys
os.environ.setdefault("AR_LLM_MODE", "fake")
os.environ.setdefault("AR_EMBEDDINGS", "fallback")  # fast, deterministic; no torch needed

import pytest  # noqa: E402

from askright import bank, config  # noqa: E402
from askright.schema import Question, load_skill_map  # noqa: E402


@pytest.fixture
def skill_map():
    return load_skill_map(config.SKILL_MAP_CSV)


@pytest.fixture
def seed_questions() -> list[Question]:
    return bank.load("data_analyst", config.EXAMPLE_BANK)


@pytest.fixture
def make_question(seed_questions):
    base = next(q for q in seed_questions if q.id == "da-sql-int-001")

    def _make(i: int, **overrides) -> Question:
        data = base.model_dump()
        data.update(id=f"da-sql-int-{100 + i:03d}", question=f"Question number {i}: " + base.question)
        data.update(overrides)
        return Question.model_validate(data)

    return _make
