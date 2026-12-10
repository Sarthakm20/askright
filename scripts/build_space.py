"""Build and deploy the demo as a Hugging Face Docker Space.

  python scripts/build_space.py                 # build dist/space/ only, to inspect
  python scripts/build_space.py --deploy        # also upload the Space and the bank

Needs AR_SPACE_ID (e.g. you/askright), AR_ANSWERS_DATASET (e.g. you/askright-answers) and
a Hugging Face login (`hf auth login`, or HF_TOKEN). The Space itself is public so volunteers can open
it; the dataset repo with the bank and the answers is private.

After the first deploy, add these in the Space's Settings → Variables and secrets:
  secret   ANTHROPIC_API_KEY   (the grader), or instead: secret GEMINI_API_KEY + variable
           AR_GRADER_MODEL=gemini-3.5-flash-lite
  secret   HF_TOKEN            (write access, to read the bank and push answers)
  variable AR_ANSWERS_DATASET  (same value as here)
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "space"

README = """---
title: AskRight mock interview
emoji: 🎯
colorFrom: green
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
---

Mock interview for Data Analyst roles (pilot). Answers are stored under a random id, with no names.
"""

# Hugging Face runs Docker Spaces as user 1000; files must be writable by that user.
DOCKERFILE = """FROM python:3.11-slim
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 AR_ROOT=/home/user/app
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true"]
"""

REQUIREMENTS = """pydantic>=2.7
numpy>=1.26
anthropic>=0.70
openai>=1.60
streamlit>=1.35
huggingface_hub>=0.30
"""

# What the Space needs. bank/ is deliberately absent: it is pulled from the private dataset repo.
INCLUDE = ["app", "src/askright", "prompts", "data/skill_map.csv"]


def build() -> Path:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for rel in INCLUDE:
        src, dst = ROOT / rel, OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)
    (OUT / "README.md").write_text(README, encoding="utf-8")
    (OUT / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (OUT / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    leaked = list(OUT.rglob("*.jsonl"))
    if leaked:
        sys.exit(f"refusing to build: question or answer files would be public: {leaked}")
    return OUT


def deploy(space_id: str, dataset_id: str) -> None:
    from huggingface_hub import HfApi

    sys.path.insert(0, str(ROOT / "src"))
    os.environ["AR_ANSWERS_DATASET"] = dataset_id
    from askright import hosted

    api = HfApi()
    api.create_repo(dataset_id, repo_type="dataset", private=True, exist_ok=True)
    hosted.push_bank("release bank")
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=OUT, repo_id=space_id, repo_type="space", commit_message="deploy demo",
                      delete_patterns=["*"])
    print(f"deployed https://huggingface.co/spaces/{space_id}; bank pushed to the private dataset {dataset_id}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--deploy", action="store_true")
    a = p.parse_args()
    out = build()
    print(f"built {out}")
    if a.deploy:
        space, dataset = os.environ.get("AR_SPACE_ID"), os.environ.get("AR_ANSWERS_DATASET")
        if not space or not dataset:
            sys.exit("set AR_SPACE_ID and AR_ANSWERS_DATASET")
        deploy(space, dataset)


if __name__ == "__main__":
    main()
