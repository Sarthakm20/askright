"""Download the public data P0 needs into gitignored folders.

  python scripts/fetch_public_data.py

1. Job descriptions: makenomistakesllc/tech-job-postings-9-ats on Hugging Face (CC-BY-4.0; postings from
   companies' own careers sites, 2026-09-22 snapshot). Keeps Indian data-analyst-type roles and writes
   data/raw/jds.jsonl in the shape `askright ingest` reads.
2. O*NET 31.0 skill names (public domain, US Department of Labor) into data/taxonomy/.

ESCO is not fetched: its portal asks you to fill in a form. Download skills_en.csv there yourself if you want
EU names too (optional).
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, TAXONOMY = ROOT / "data" / "raw", ROOT / "data" / "taxonomy"
JD_REPO, JD_FILE = "makenomistakesllc/tech-job-postings-9-ats", "tech_jobs_9_ats_2026-09-22.parquet"
ONET = "https://www.onetcenter.org/dl_files/database/db_31_0_csv/"
ONET_FILES = ["software_skills.csv", "transferable_skills.csv"]

ANALYST = re.compile(r"\banalyst\b|\banalytics\b", re.I)
DATA = re.compile(r"\bdata\b|\banalytics\b|business intelligence|\bBI\b|\breporting\b|\binsights?\b|\bMIS\b", re.I)
NOT_DA = re.compile(r"\b(scientist|engineer|architect|security|soc|cyber|financial|credit|risk|equity|"
                    r"research analyst|investment|manager|director|head|vp|lead|principal|intern)\b", re.I)


def is_data_analyst(title: str) -> bool:
    return bool(ANALYST.search(title) and DATA.search(title) and not NOT_DA.search(title))


def fetch_jds() -> Path:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    RAW.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(JD_REPO, JD_FILE, repo_type="dataset", local_dir=RAW / "hf")
    df = pd.read_parquet(path, columns=["job_id", "ats", "company", "title", "city", "country", "description_text"])
    india = df[df["country"].fillna("").str.strip().str.lower().isin({"india", "in", "ind"})]
    long_enough = india["description_text"].fillna("").str.len() > 300
    keep = india[india["title"].fillna("").map(is_data_analyst) & long_enough]
    out = RAW / "jds.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in keep.itertuples():
            f.write(json.dumps({"id": f"ats-{r.ats}-{r.job_id}", "role": "data_analyst", "title": r.title,
                                "text": r.description_text, "source": f"hf:{JD_REPO} (CC-BY-4.0)"},
                               ensure_ascii=False) + "\n")
    print(f"{len(df):,} postings, {len(india):,} in India, {len(keep):,} data-analyst roles -> {out}")
    return out


def fetch_onet() -> None:
    TAXONOMY.mkdir(parents=True, exist_ok=True)
    for name in ONET_FILES:
        urllib.request.urlretrieve(ONET + name, TAXONOMY / name)
        print(f"O*NET {name} -> {TAXONOMY / name}")


if __name__ == "__main__":
    fetch_jds()
    fetch_onet()
