"""Release the bank: export SQLite, push bank and gold to the private dataset repo, tag it bank-vN,
and optionally redeploy the demo.

  python scripts/release.py [--deploy]
  python scripts/release.py --deploy-only

The bank holds the answer keys, so it is versioned in the private Hugging Face dataset repo
(AR_ANSWERS_DATASET), never in the public GitHub repo or a GitHub Release. Each release is a tag there.
Rollback: `askright pull-bank --revision bank-v3`, then `askright push-bank --message "roll back to bank-v3"`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from askright import bank, config, hosted  # noqa: E402


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def next_version(api) -> str:
    refs = api.list_repo_refs(config.ANSWERS_DATASET, repo_type="dataset")
    nums = [int(t.name.split("v")[1]) for t in refs.tags if re.fullmatch(r"bank-v\d+", t.name)]
    return f"bank-v{max(nums, default=0) + 1}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--deploy", action="store_true", help="also rebuild and upload the Hugging Face Space")
    p.add_argument("--deploy-only", action="store_true")
    a = p.parse_args()
    if not hosted.enabled():
        sys.exit("set AR_ANSWERS_DATASET to the private dataset repo")

    if not a.deploy_only:
        from huggingface_hub import HfApi

        if git("status", "--porcelain"):
            sys.exit("working tree is not clean; commit or stash the code first")
        if git("rev-parse", "--abbrev-ref", "HEAD") != "main":
            sys.exit("release from main only")
        api = HfApi()
        version = next_version(api)
        questions = bank.load()
        db = bank.build_sqlite(questions, ROOT / "dist" / f"{version}.sqlite", version)
        approved = sum(q.status == "approved" for q in questions)
        hosted.push_bank(f"{version}: {approved} approved of {len(questions)} questions")
        api.upload_file(path_or_fileobj=db, path_in_repo=f"releases/{version}.sqlite", repo_id=config.ANSWERS_DATASET,
                        repo_type="dataset", commit_message=f"{version} SQLite export")
        api.create_tag(config.ANSWERS_DATASET, repo_type="dataset", tag=version,
                       tag_message=f"{approved} approved questions; code {git('rev-parse', '--short', 'HEAD')}")
        print(f"released {version} to the private dataset repo ({approved} approved questions)")
    if a.deploy or a.deploy_only:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_space.py"), "--deploy"], check=True)


if __name__ == "__main__":
    main()
