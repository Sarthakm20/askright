import pytest
from pydantic import ValidationError

from askright import bank, config, gates
from askright.schema import Question


def test_skill_map_has_15_cells(skill_map):
    assert len(skill_map) == 15
    assert len({r.cell for r in skill_map}) == 15
    assert all(len(r.subtopics) >= config.CELL_MIN_SUBTOPICS for r in skill_map)


def test_seed_bank_passes_schema_gate(skill_map):
    raw = [q.model_dump(mode="json") for q in bank.load("data_analyst", config.EXAMPLE_BANK)]
    valid, errors = gates.schema_gate(raw, skill_map)
    assert errors == {}
    assert len(valid) == len(raw) >= 5


def test_schema_gate_catches_bad_records(skill_map, seed_questions):
    good = next(q for q in seed_questions if q.id == "da-sql-int-001").model_dump(mode="json")
    wrong_cell = {**good, "id": "da-sql-int-099", "skill": "cooking"}
    dup = dict(good)
    missing_rubric_anchor = {**good, "id": "da-sql-int-098", "rubric": {"1": "x", "5": "y"}}
    _, errors = gates.schema_gate([good, dup, wrong_cell, missing_rubric_anchor], skill_map)
    assert "duplicate id" in errors[good["id"]]
    assert any("not in skill_map" in e for e in errors["da-sql-int-099"])
    assert any("anchors" in e for e in errors["da-sql-int-098"])


def test_id_must_match_level(seed_questions):
    data = seed_questions[0].model_dump()
    data["id"] = data["id"].replace("-int-", "-adv-").replace("-beg-", "-adv-")
    data["level"] = "beginner"
    with pytest.raises(ValidationError):
        Question.model_validate(data)


def test_content_hash_changes_with_key(make_question):
    q = make_question(1)
    other = make_question(1, answer_key={**q.answer_key.model_dump(), "bonus": ["something else"]})
    assert q.content_hash() != other.content_hash()


def test_next_id_and_served(seed_questions, tmp_path):
    assert bank.next_id("da", "sql", "int", {"da-sql-int-001", "da-sql-int-007"}) == "da-sql-int-008"
    assert bank.next_id("da", "sql", "adv", set()) == "da-sql-adv-001"
    disabled = tmp_path / "disabled.txt"
    disabled.write_text("# header\nda-sql-int-001  # issue 3\n")
    ids = bank.disabled_ids(disabled)
    assert ids == {"da-sql-int-001"}
    assert bank.served(seed_questions, ids) == []   # all drafts
    assert "da-sql-int-001" not in {q.id for q in bank.served(seed_questions, ids, include_drafts=True)}


def test_sqlite_export(seed_questions, tmp_path):
    import sqlite3

    db = bank.build_sqlite(seed_questions, tmp_path / "b.sqlite", "bank-v1")
    con = sqlite3.connect(db)
    assert con.execute("select count(*) from questions").fetchone()[0] == len(seed_questions)
    assert con.execute("select value from meta").fetchone()[0] == "bank-v1"
    con.close()
