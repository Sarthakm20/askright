"""5 · Question bank: JSONL in git is the source of truth; SQLite is built from it at release."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from askright import config
from askright.schema import Question, read_jsonl, write_jsonl


def bank_path(role: str, bank_dir: Path | None = None) -> Path:
    return (bank_dir or config.BANK) / f"{role}.jsonl"


def load(role: str | None = None, bank_dir: Path | None = None) -> list[Question]:
    bank_dir = bank_dir or config.BANK
    files = [bank_path(role, bank_dir)] if role else sorted(bank_dir.glob("*.jsonl"))
    return [Question.model_validate(r) for f in files for r in read_jsonl(f)]


def save(role: str, questions: list[Question], bank_dir: Path | None = None) -> None:
    questions = sorted(questions, key=lambda q: q.id)
    write_jsonl(bank_path(role, bank_dir), [q.model_dump(mode="json") for q in questions])


def upsert(questions: list[Question], bank_dir: Path | None = None) -> None:
    by_role: dict[str, list[Question]] = {}
    for q in questions:
        by_role.setdefault(q.role, []).append(q)
    for role, new in by_role.items():
        current = {q.id: q for q in load(role, bank_dir)}
        current.update({q.id: q for q in new})
        save(role, list(current.values()), bank_dir)


def next_id(role_code: str, skill: str, level_code: str, existing_ids: set[str]) -> str:
    prefix = f"{role_code}-{skill}-{level_code}-"
    taken = [int(i.rsplit("-", 1)[1]) for i in existing_ids if i.startswith(prefix)]
    return f"{prefix}{(max(taken) + 1 if taken else 1):03d}"


def disabled_ids(path: Path | None = None) -> set[str]:
    """bank/disabled.txt: one id per line, '# comment' allowed (link the issue there)."""
    path = path or config.DISABLED_TXT
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.add(line)
    return ids


def served(questions: list[Question], disabled: set[str], include_drafts: bool = False) -> list[Question]:
    ok = {"approved"} | ({"draft", "passed_gates", "needs_review"} if include_drafts else set())
    return [q for q in questions if q.status in ok and q.id not in disabled]


def build_sqlite(questions: list[Question], out: Path, version: str) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    con = sqlite3.connect(out)
    con.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE questions (
            id TEXT PRIMARY KEY, role TEXT, skill TEXT, subtopic TEXT, level TEXT, type TEXT,
            demands TEXT, status TEXT, difficulty REAL, discrimination REAL, question TEXT,
            answer_key TEXT, rubric TEXT, record TEXT
        );
        CREATE INDEX idx_cell ON questions(role, skill, level);
        """
    )
    con.execute("INSERT INTO meta VALUES ('version', ?)", (version,))
    con.executemany(
        "INSERT INTO questions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                q.id, q.role, q.skill, q.subtopic, q.level, q.type, q.demands, q.status,
                q.difficulty, q.discrimination, q.question,
                json.dumps(q.answer_key.model_dump()), json.dumps(q.rubric), q.model_dump_json(),
            )
            for q in questions
        ],
    )
    con.commit()
    con.close()
    return out
