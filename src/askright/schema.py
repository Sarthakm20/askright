"""The question record and the skill map: the contracts every other module relies on."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Level = Literal["beginner", "intermediate", "advanced"]
QType = Literal["concept", "scenario", "behavioural", "numeric"]
Demand = Literal["recall", "concept", "application", "debugging", "problem-solving"]
Status = Literal["draft", "passed_gates", "needs_review", "rejected", "approved", "retired"]

ID_RE = re.compile(r"^[a-z]{2,4}-[a-z0-9_]+-(beg|int|adv)-\d{3}$")


class AnswerKey(BaseModel):
    model_config = ConfigDict(extra="forbid")
    essential: list[str] = Field(min_length=1)
    accepted_methods: list[str] = Field(default_factory=list)
    bonus: list[str] = Field(default_factory=list)


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str
    skill_map_row: int
    created: str
    model: str | None = None
    original_key_hash: str | None = None   # hash of the answer key as generated, before any human edit


class QuestionDraft(BaseModel):
    """What the generator must return. Strict JSON, no ids or bookkeeping."""

    model_config = ConfigDict(extra="forbid")
    subtopic: str
    type: QType
    demands: Demand
    question: str = Field(min_length=20)
    answer_key: AnswerKey
    rubric: dict[str, str]

    @field_validator("rubric")
    @classmethod
    def rubric_has_anchors(cls, v: dict[str, str]) -> dict[str, str]:
        if not {"1", "3", "5"} <= set(v):
            raise ValueError("rubric needs at least anchors 1, 3 and 5")
        if any(k not in {"1", "2", "3", "4", "5"} for k in v):
            raise ValueError("rubric keys must be '1'..'5'")
        return v


class QuestionBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    questions: list[QuestionDraft]


class Question(QuestionDraft):
    """One record in bank/<role>.jsonl."""

    id: str
    role: str
    skill: str
    level: Level
    difficulty: float | None = None
    discrimination: float | None = None
    status: Status = "draft"
    answer_key_checked_by: str | None = None
    provenance: Provenance

    @field_validator("id")
    @classmethod
    def id_format(cls, v: str) -> str:
        if not ID_RE.match(v):
            raise ValueError(f"id {v!r} must look like da-sql-int-007")
        return v

    @model_validator(mode="after")
    def id_matches_level(self) -> Question:
        from askright.config import LEVEL_CODES

        if f"-{LEVEL_CODES[self.level]}-" not in self.id:
            raise ValueError(f"id {self.id} does not match level {self.level}")
        return self

    def key_hash(self) -> str:
        return key_hash(self.answer_key)

    def content_hash(self) -> str:
        """Hash of what the judge sees: changes when the question or its key changes."""
        payload = {
            k: getattr(self, k)
            for k in ("question", "level", "type", "demands", "subtopic", "skill", "role")
        }
        payload["answer_key"] = self.answer_key.model_dump()
        payload["rubric"] = self.rubric
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def key_hash(key: AnswerKey) -> str:
    return hashlib.sha256(json.dumps(key.model_dump(), sort_keys=True).encode()).hexdigest()[:16]


class SkillMapRow(BaseModel):
    row: int
    role: str
    skill: str
    skill_label: str
    standard_name: str
    level: Level
    subtopics: list[str]
    status: str = "draft"

    @property
    def cell(self) -> tuple[str, str, str]:
        return (self.role, self.skill, self.level)


def load_skill_map(path: Path) -> list[SkillMapRow]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["subtopics"] = [s.strip() for s in r["subtopics"].split(";") if s.strip()]
            rows.append(SkillMapRow(**r))
    return rows


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---- LLM output contracts (strict JSON the models must return) -------------------------------


class JudgeVerdict(BaseModel):
    """The judge's view of one question. Scores are 1-5."""

    model_config = ConfigDict(extra="forbid")
    correctness: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    level_fit: int = Field(ge=1, le=5)
    key_accuracy: int = Field(ge=1, le=5)
    bias_flag: bool
    bias_reason: str
    notes: str

    def scores(self) -> dict[str, int]:
        return {
            "correctness": self.correctness,
            "clarity": self.clarity,
            "level_fit": self.level_fit,
            "key_accuracy": self.key_accuracy,
        }


class AnswerPair(BaseModel):
    """Answerability gate: the judge writes both answers without seeing the key."""

    model_config = ConfigDict(extra="forbid")
    strong_answer: str
    weak_answer: str


class Grade(BaseModel):
    model_config = ConfigDict(extra="forbid")
    score: int = Field(ge=1, le=5)
    essentials_hit: list[bool]
    method: Literal["key_method", "accepted_alternative", "unforeseen_valid", "invalid", "no_attempt"]
    confidence: float = Field(ge=0, le=1)
    rationale: str


class SyntheticAnswers(BaseModel):
    """Role-played answers: starting estimates only, never calibration data or gold."""

    model_config = ConfigDict(extra="forbid")
    weak: str
    average: str
    strong: str


class BaselineBatch(BaseModel):
    """Comparison source A: questions made on the fly, the way it's done today."""

    model_config = ConfigDict(extra="forbid")
    questions: list[str]


class ExtractedSkill(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skill: str
    evidence: str
    requirement: Literal["required", "preferred", "unclear"]


class SkillExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skills: list[ExtractedSkill]
