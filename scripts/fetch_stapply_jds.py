"""Indian data-analyst job descriptions from stapply/job-postings (CC0, Hugging Face).

The dataset is 5.7 GB, so this reads only the columns and row groups it needs over HTTP:
  1. `candidates`: title, company and source type of row groups holding Indian postings
     (data/raw/stapply_in_groups.json, found by reading only the country column).
  2. `fetch`: descriptions for the row groups that add the most companies per MB, within --max-mb,
     at most --per-company postings per employer.
Output: data/raw/jds.jsonl in the shape `askright ingest` reads. Job-board sources are dropped.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_public_data import is_data_analyst  # noqa: E402

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
GROUPS, CANDIDATES, OUT = RAW / "stapply_in_groups.json", RAW / "stapply_candidates.json", RAW / "jds.jsonl"
fs = HfFileSystem()


def _open(path: str) -> pq.ParquetFile:
    return pq.ParquetFile(fs.open(path, block_size=1 << 20))


def candidates() -> None:
    groups = json.loads(GROUPS.read_text())
    found, by_file = [], {}
    for i, (path, g, *_rest) in enumerate(groups, 1):
        pf = by_file.setdefault(path, _open(path))
        t = pf.read_row_group(g, columns=["title", "country_iso", "ats_type", "company"]).to_pylist()
        for row_idx, r in enumerate(t):
            if r["country_iso"] == "IN" and is_data_analyst(r["title"] or ""):
                found.append({"file": path, "group": g, "row": row_idx, **r})
        if i % 25 == 0:
            print(f"  {i}/{len(groups)} row groups, {len(found)} matches", flush=True)
    CANDIDATES.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    print(f"{len(found)} Indian data-analyst titles")
    print("by source type:", Counter(r["ats_type"] for r in found).most_common())


def _choose_groups(found: list[dict], max_mb: float) -> list[tuple[str, int]]:
    """Greedy: row groups that add the most new companies per MB of descriptions, within max_mb."""
    mb = {(f, g): d for f, g, _n, d, _t in json.loads(GROUPS.read_text(encoding="utf-8"))}
    companies: dict[tuple[str, int], set[str]] = {}
    for r in found:
        companies.setdefault((r["file"], r["group"]), set()).add(r["company"])
    chosen, covered, used = [], set(), 0.0
    while True:
        options = [(len(cs - covered) / max(mb[k], 0.3), k) for k, cs in companies.items()
                   if k not in chosen and used + mb[k] <= max_mb and cs - covered]
        if not options:
            return chosen
        _, k = max(options)
        chosen.append(k)
        covered |= companies[k]
        used += mb[k]


def fetch(max_jds: int, max_mb: float, exclude: set[str], per_company: int) -> None:
    """Company-diverse: at most per_company postings per employer, so one big firm can't shape the skill map.
    Postings already in jds.jsonl are kept (within the same cap) and topped up."""
    found = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    found = [r for r in found if (r["ats_type"] or "").lower() not in exclude]
    company_of_title = {r["title"]: r["company"] for r in found}
    kept, per = [], Counter()
    for r in (json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines()) if OUT.exists() else []:
        c = r.get("company") or company_of_title.get(r["title"], "?")
        if per[c] < per_company:
            per[c] += 1
            kept.append({**r, "company": c})
    seen_ids = {r["id"] for r in kept}
    added, read_mb = [], 0.0
    for path, g in _choose_groups(found, max_mb):
        pf = _open(path)
        desc_col = pf.schema_arrow.names.index("description")
        read_mb += pf.metadata.row_group(g).column(desc_col).total_compressed_size / 1e6
        table = pf.read_row_group(g, columns=["description", "global_id"])
        for r in (r for r in found if (r["file"], r["group"]) == (path, g)):
            jid = f"stapply-{table.column('global_id')[r['row']].as_py()}"
            text = table.column("description")[r["row"]].as_py() or ""
            if jid in seen_ids or len(text) < 300 or per[r["company"]] >= per_company:
                continue
            per[r["company"]] += 1
            seen_ids.add(jid)
            added.append({"id": jid, "role": "data_analyst", "title": r["title"], "company": r["company"],
                          "text": text, "source": f"hf:stapply/job-postings (CC0) via {r['ats_type']}"})
    out = (kept + added)[:max_jds]
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    companies = Counter(r["company"] for r in out)
    print(f"{len(out)} postings from {len(companies)} companies -> {OUT} ({read_mb:.0f} MB of descriptions read)")
    print("most postings per company:", companies.most_common(5))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["candidates", "fetch"])
    p.add_argument("--max-jds", type=int, default=150)
    p.add_argument("--max-mb", type=float, default=150)
    p.add_argument("--exclude", nargs="*", default=[], help="source types to drop (job boards)")
    p.add_argument("--per-company", type=int, default=3)
    a = p.parse_args()
    if a.step == "candidates":
        candidates()
    else:
        fetch(a.max_jds, a.max_mb, {e.lower() for e in a.exclude}, a.per_company)
