"""The hosted demo on Hugging Face Spaces.

A Space's disk is wiped on every restart, so the demo writes answers and reports to per-instance files
that a CommitScheduler pushes every few minutes to a private dataset repo (AR_ANSWERS_DATASET).
Per-instance file names mean a restarted Space never overwrites earlier answers.

The question bank (with its answer keys) also lives in that private repo, under bank/, and is not part
of the Space's files: a public Space shows its files to anyone, and volunteers must not see the keys.
The Space pulls bank/ at start and every 5 minutes, so `askright disable --push` takes effect without
a release.

Locally (AR_ANSWERS_DATASET unset) everything stays in data/answers/.
"""

from __future__ import annotations

import os
import uuid
from functools import lru_cache
from pathlib import Path

from askright import config
from askright.schema import read_jsonl

HOSTED_DIR = config.ANSWERS_DIR / "hosted"     # where `askright pull-answers` puts the demo's files
INSTANCE = os.environ.get("SPACE_REPLICA_ID") or uuid.uuid4().hex[:8]


def enabled() -> bool:
    return bool(config.ANSWERS_DATASET)


def answer_paths() -> tuple[Path, Path]:
    """(answers file, reports file) this process should append to."""
    if enabled():
        return (config.ANSWERS_DIR / f"answers-{INSTANCE}.jsonl",
                config.ANSWERS_DIR / f"question_reports-{INSTANCE}.jsonl")
    return config.ANSWERS_JSONL, config.USER_REPORTS_JSONL


@lru_cache(maxsize=1)
def scheduler():
    """Starts the background uploader once per process. Needs HF_TOKEN with write access."""
    if not enabled():
        return None
    from huggingface_hub import CommitScheduler

    config.ANSWERS_DIR.mkdir(parents=True, exist_ok=True)
    return CommitScheduler(repo_id=config.ANSWERS_DATASET, repo_type="dataset", folder_path=config.ANSWERS_DIR,
                           every=2, private=True, allow_patterns=["answers-*.jsonl", "question_reports-*.jsonl"])


def pull_bank(include_gold: bool = False, revision: str | None = None) -> None:
    """Refresh bank/ (questions, forms, disabled list) from the private dataset repo; gold/ too if asked.

    The Space never pulls gold/. A revision such as bank-v3 restores that release (rollback)."""
    if not enabled():
        return
    from huggingface_hub import snapshot_download

    patterns = ["bank/*", "bank/**/*"] + (["gold/*"] if include_gold else [])
    snapshot_download(config.ANSWERS_DATASET, repo_type="dataset", local_dir=config.ROOT,
                      allow_patterns=patterns, revision=revision)


def push_bank(message: str = "update bank") -> None:
    """Upload bank/ and gold/ to the private dataset repo (they are not in the public git repo)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_folder(folder_path=config.BANK, path_in_repo="bank", repo_id=config.ANSWERS_DATASET,
                      repo_type="dataset", commit_message=message, ignore_patterns=["examples/*"])
    if any(config.GOLD.glob("*.jsonl")):
        api.upload_folder(folder_path=config.GOLD, path_in_repo="gold", repo_id=config.ANSWERS_DATASET,
                          repo_type="dataset", commit_message=message, allow_patterns=["*.jsonl"])


def push_disabled() -> None:
    from huggingface_hub import HfApi

    HfApi().upload_file(path_or_fileobj=config.DISABLED_TXT, path_in_repo="bank/disabled.txt",
                        repo_id=config.ANSWERS_DATASET, repo_type="dataset",
                        commit_message="update disabled questions")


def pull_answers() -> Path:
    from huggingface_hub import snapshot_download

    snapshot_download(config.ANSWERS_DATASET, repo_type="dataset", local_dir=HOSTED_DIR,
                      allow_patterns=["answers-*.jsonl", "question_reports-*.jsonl"])
    return HOSTED_DIR


def load_answers() -> list[dict]:
    """Every real answer we hold: local answers.jsonl plus everything pulled from the demo."""
    rows = read_jsonl(config.ANSWERS_JSONL)
    for p in sorted(HOSTED_DIR.glob("answers-*.jsonl")):
        rows += read_jsonl(p)
    return rows
