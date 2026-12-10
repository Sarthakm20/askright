"""Live-question upkeep: turn demo reports into GitHub issues, and the weekly 10% audit.

A factual or bias error found either way is disabled the same day (`askright disable`);
anything else waits for the next release. The audit never blocks a merge.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import subprocess
from pathlib import Path

from askright.schema import Question, read_jsonl


def report_key(r: dict) -> str:
    return hashlib.sha256(json.dumps([r.get("question_id"), r.get("ts"), r.get("candidate_id"), r.get("reason")])
                          .encode()).hexdigest()[:12]


def pending_reports(reports: list[dict], filed_path: Path) -> list[dict]:
    filed = set(json.loads(filed_path.read_text())) if filed_path.exists() else set()
    return [r for r in reports if report_key(r) not in filed]


def issue_title(r: dict) -> str:
    return f"[question report] {r['question_id']}"


def issue_body(r: dict, q: Question | None) -> str:
    lines = [f"**Question:** `{r['question_id']}`",
             f"**Reported:** {r.get('ts', '?')} by `{r.get('candidate_id', '?')}`",
             "", "**Reason given:**", "", "> " + r.get("reason", "").replace("\n", "\n> "), ""]
    if q is not None:   # no question text: issues on a public repo are visible to candidates
        lines += [f"Status `{q.status}` · {q.skill} · {q.level} · {q.type} · key checked by "
                  f"`{q.answer_key_checked_by or 'nobody yet'}`", ""]
    lines += ["### Procedure", "",
              f"- [ ] Factual or bias error? Disable today: "
              f"`askright disable {r['question_id']} --push --reason \"#<this issue>\"`",
              "- [ ] Fix or retire through a normal pull request (every gate runs)",
              "- [ ] Note which gate should have caught it"]
    return "\n".join(lines)


def file_issues(reports: list[dict], questions: dict[str, Question], filed_path: Path, dry_run: bool) -> list[str]:
    """Opens one GitHub issue per new report with the `gh` CLI. Returns issue URLs (or titles on a dry run)."""
    done = set(json.loads(filed_path.read_text())) if filed_path.exists() else set()
    out = []
    for r in pending_reports(reports, filed_path):
        title, body = issue_title(r), issue_body(r, questions.get(r["question_id"]))
        if dry_run:
            out.append(title)
            continue
        res = subprocess.run(["gh", "issue", "create", "--title", title, "--body", body],
                             capture_output=True, text=True, encoding="utf-8", check=True)
        out.append(res.stdout.strip())
        done.add(report_key(r))
        filed_path.parent.mkdir(parents=True, exist_ok=True)
        filed_path.write_text(json.dumps(sorted(done)))
    return out


def iso_week(day: dt.date | None = None) -> str:
    y, w, _ = (day or dt.date.today()).isocalendar()
    return f"{y}-W{w:02d}"


def audit_sample(questions: list[Question], fraction: float = 0.10, week: str | None = None) -> list[Question]:
    """A random 10% of served (approved) questions, the same sample for the whole week."""
    pool = sorted((q for q in questions if q.status == "approved"), key=lambda q: q.id)
    if not pool:
        return []
    k = max(1, round(fraction * len(pool)))
    return sorted(random.Random(week or iso_week()).sample(pool, k), key=lambda q: q.id)


def audit_markdown(sample: list[Question], reports: list[dict], disabled_txt: Path, week: str,
                   since_days: int = 7, ids_only: bool = False) -> str:
    """ids_only: for a public GitHub issue. No question text, keys or report reasons; the same week's
    sample with full text comes from running `askright audit --week <week>` locally."""
    cutoff = (dt.datetime.now(dt.UTC) - dt.timedelta(days=since_days)).isoformat()
    recent = [r for r in reports if r.get("ts", "") >= cutoff]
    lines = [f"# Weekly audit {week}", "",
             f"{len(sample)} approved questions sampled. For each: is the question true and unambiguous, is the "
             "key right, is the level right, is it free of bias? A factual or bias error is disabled today.", ""]
    if ids_only:
        lines += [f"Run `askright audit --week {week}` locally to see the text and keys.", ""]
        lines += [f"- [ ] `{q.id}` · {q.skill} · {q.level} · {q.type}" for q in sample]
        lines += ["", "## Incidents this week", ""]
        lines += [f"- `{r['question_id']}` reported {r.get('ts', '?')}" for r in recent] or ["None reported."]
        return "\n".join(lines) + "\n"
    for q in sample:
        lines += [f"## `{q.id}` · {q.skill} · {q.level} · {q.type}", "", q.question, "",
                  "Essential: " + "; ".join(q.answer_key.essential), "",
                  "Accepted methods: " + ("; ".join(q.answer_key.accepted_methods) or "none listed"), "",
                  "- [ ] correct  - [ ] clear  - [ ] right level  - [ ] no bias  - [ ] key right", ""]
    lines += ["## Incidents this week", ""]
    if recent:
        lines += [f"- `{r['question_id']}` reported {r.get('ts', '?')}: {r.get('reason', '')[:120]}" for r in recent]
    else:
        lines.append("No user reports in the last 7 days (run `askright pull-answers` first for the hosted demo).")
    disabled = [ln for ln in disabled_txt.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")] if disabled_txt.exists() else []
    lines += ["", f"Currently disabled: {len(disabled)}"] + [f"- {ln}" for ln in disabled]
    return "\n".join(lines) + "\n"


def load_reports(answers_dir: Path) -> list[dict]:
    """Local reports plus per-instance files pulled from the hosted demo."""
    rows = []
    for p in sorted(answers_dir.glob("**/question_reports*.jsonl")):
        rows += read_jsonl(p)
    return rows
