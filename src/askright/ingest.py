"""1 · Ingest: clean job descriptions, remove personal data, drop exact and near duplicates.

Input: CSV or JSONL rows with at least `role` and `text` (optional: id, title, seniority, source).
Output: JSONL with cleaned text, a content hash, a seniority bucket and a record of what was dropped.
"""

from __future__ import annotations

import csv
import hashlib
import html
import re
from pathlib import Path

from askright.schema import read_jsonl, write_jsonl

TAG_RE = re.compile(r"<[^>]+>")
SCRIPT_RE = re.compile(r"<(script|style)\b.*?</\1>", re.S | re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
# Indian mobiles (+91 / 0 prefix, 10 digits starting 6-9), landlines with STD codes, generic long numbers.
PHONE_RE = re.compile(
    r"(?<!\w)(\+?91[\s-]?)?0?[6-9]\d{4}[\s-]?\d{5}(?!\w)"
    r"|(?<!\w)0\d{2,4}[\s-]\d{6,8}(?!\w)"
    r"|(?<!\w)\+?\d[\d\s-]{9,14}\d(?!\w)"
)
WS_RE = re.compile(r"\s+")
YEARS_RE = re.compile(r"(\d{1,2})\s*(?:-|to|–)\s*(\d{1,2})\s*(?:\+\s*)?(?:years|yrs)", re.I)
MIN_YEARS_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:years|yrs)", re.I)


def strip_html(text: str) -> str:
    text = SCRIPT_RE.sub(" ", text)
    text = re.sub(r"<\s*(br|/p|/li|/div)\s*/?>", "\n", text, flags=re.I)
    return html.unescape(TAG_RE.sub(" ", text))


def redact(text: str) -> tuple[str, int]:
    n = 0
    for pattern, token in ((EMAIL_RE, "[EMAIL]"), (URL_RE, "[URL]"), (PHONE_RE, "[PHONE]")):
        text, k = pattern.subn(token, text)
        n += k
    return text, n


def normalise(text: str) -> str:
    lines = [WS_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def seniority_bucket(title: str, text: str, given: str | None = None) -> str:
    if given and given.lower() in {"junior", "mid", "senior"}:
        return given.lower()
    t = title.lower()
    if any(w in t for w in ("senior", "sr.", "sr ", "lead", "principal", "manager")):
        return "senior"
    if any(w in t for w in ("junior", "jr", "trainee", "intern", "fresher", "associate")):
        return "junior"
    m = YEARS_RE.search(text) or MIN_YEARS_RE.search(text)
    if m:
        low = int(m.group(1))
        return "junior" if low <= 2 else "mid" if low <= 5 else "senior"
    return "unknown"


def shingles(text: str, k: int = 5) -> set[int]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {hash(" ".join(words[i : i + k])) for i in range(max(1, len(words) - k + 1))}


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def load_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return read_jsonl(path)
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def clean_jds(rows: list[dict], near_dup: float = 0.8) -> tuple[list[dict], dict]:
    """Returns (kept records, stats). Syndicated copies (near-duplicates) are dropped, not counted twice."""
    kept: list[dict] = []
    kept_shingles: list[set[int]] = []
    seen_hashes: set[str] = set()
    stats = {"input": len(rows), "empty": 0, "exact_dup": 0, "near_dup": 0, "redactions": 0}

    for i, row in enumerate(rows):
        raw = row.get("text") or row.get("description") or ""
        text, n_red = redact(normalise(strip_html(raw)))
        stats["redactions"] += n_red
        if len(text) < 100:
            stats["empty"] += 1
            continue
        h = hashlib.sha256(WS_RE.sub(" ", text.lower()).encode()).hexdigest()[:16]
        if h in seen_hashes:
            stats["exact_dup"] += 1
            continue
        sh = shingles(text)
        if any(jaccard(sh, other) >= near_dup for other in kept_shingles):
            stats["near_dup"] += 1
            continue
        seen_hashes.add(h)
        kept_shingles.append(sh)
        title = (row.get("title") or "").strip()
        kept.append(
            {
                "id": row.get("id") or f"jd-{i:04d}",
                "role": (row.get("role") or "").strip().lower().replace(" ", "_"),
                "title": redact(title)[0],
                "seniority": seniority_bucket(title, text, row.get("seniority")),
                "source": row.get("source", "unknown"),
                "hash": h,
                "text": text,
            }
        )
    stats["kept"] = len(kept)
    return kept, stats


def run(in_path: Path, out_path: Path) -> dict:
    kept, stats = clean_jds(load_rows(in_path))
    write_jsonl(out_path, kept)
    return stats
