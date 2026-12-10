"""2 · Skill mapper: role -> skills (with evidence) -> ranking -> standard names.

Mention counts are not importance. The JD ranking is checked against practitioners' rankings
(Spearman), extraction against the JD text (precision), naming against a second check.
O*NET / ESCO only supply standard names.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

from askright import embeddings
from askright.llm import LLM, render, split_prompt
from askright.metrics import spearman
from askright.schema import ExtractedSkill, SkillExtraction

EXTRACT_PROMPT = "skill_extract_v1"
WEIGHT = {"required": 2.0, "preferred": 1.0, "unclear": 1.0}


def canonical(skill: str) -> str:
    s = re.sub(r"[^a-z0-9+#]+", " ", skill.lower()).strip()
    aliases = {
        "ms excel": "excel", "microsoft excel": "excel", "advanced excel": "excel",
        "power bi": "power bi", "powerbi": "power bi", "structured query language": "sql",
        "mysql": "sql", "postgresql": "sql", "statistics": "statistics", "statistical analysis": "statistics",
        "python programming": "python", "pandas": "python", "ms sql": "sql", "sql server": "sql",
        "communication": "stakeholder communication", "communication skills": "stakeholder communication",
        "communication and presentation": "stakeholder communication",
        "stakeholder management": "stakeholder communication", "presentation skills": "stakeholder communication",
        "google data studio": "looker studio", "data studio": "looker studio",
        "analytical": "analytical thinking", "analytical skills": "analytical thinking",
        "analytical and problem solving": "analytical thinking", "problem solving": "analytical thinking",
        "data analysis techniques": "data analysis",
    }
    return aliases.get(s, s)


def extract(llm: LLM, jd: dict) -> list[ExtractedSkill]:
    system, user = split_prompt(render(EXTRACT_PROMPT, role=jd["role"].replace("_", " "), jd=jd["text"]))
    return llm.structured(system, user, SkillExtraction).skills


def evidence_supported(skill: ExtractedSkill, jd_text: str) -> bool:
    """Cheap automatic check: the evidence sentence really is in the JD. A person still checks 10 JDs."""
    norm = lambda t: re.sub(r"\s+", " ", t.lower()).strip()  # noqa: E731
    return len(skill.evidence) > 5 and norm(skill.evidence) in norm(jd_text)


def count_skills(extractions: dict[str, list[ExtractedSkill]], jds: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Weighted counts per seniority bucket. Required counts twice a preferred mention.
    Each skill counts once per JD (syndicated copies were already dropped in ingest)."""
    counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for jd_id, skills in extractions.items():
        bucket = jds[jd_id].get("seniority", "unknown")
        best: dict[str, float] = {}
        for s in skills:
            if not evidence_supported(s, jds[jd_id]["text"]):
                continue
            name = canonical(s.skill)
            best[name] = max(best.get(name, 0.0), WEIGHT[s.requirement])
        for name, w in best.items():
            counts[bucket][name] += w
            counts["all"][name] += w
    return {b: dict(c) for b, c in counts.items()}


def rank(counts: dict[str, float], top: int = 15) -> list[str]:
    return [s for s, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]]


def load_practitioner_rankings(path: Path) -> dict[str, dict[str, int]]:
    """CSV columns: practitioner, skill, rank (1 = most important). Practitioners may add skills."""
    out: dict[str, dict[str, int]] = defaultdict(dict)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["practitioner"]][canonical(r["skill"])] = int(r["rank"])
    return dict(out)


def compare_with_practitioners(jd_ranking: list[str], prac: dict[str, dict[str, int]]) -> dict:
    """Spearman between our ranking and the practitioners' average, over the ~15 candidates.
    Skills added by at least 2 practitioners join the list. Also reports agreement between practitioners."""
    added = defaultdict(int)
    for ranks in prac.values():
        for s in ranks:
            if s not in jd_ranking:
                added[s] += 1
    joined = [s for s, k in added.items() if k >= 2]
    skills = jd_ranking + joined
    worst = len(skills) + 1
    avg = {s: sum(r.get(s, worst) for r in prac.values()) / len(prac) for s in skills}
    ours = {s: (jd_ranking.index(s) + 1 if s in jd_ranking else worst) for s in skills}
    rho = spearman([ours[s] for s in skills], [avg[s] for s in skills])
    names = list(prac)
    pairwise = [
        round(spearman([prac[a].get(s, worst) for s in skills], [prac[b].get(s, worst) for s in skills]), 3)
        for i, a in enumerate(names) for b in names[i + 1:]
    ]
    combined = sorted(skills, key=lambda s: (ours[s] + avg[s], s))
    return {
        "spearman": round(rho, 3),
        "practitioner_pairwise_spearman": pairwise,
        "added_by_practitioners": joined,
        "practitioner_avg_rank": {s: round(v, 2) for s, v in sorted(avg.items(), key=lambda kv: kv[1])},
        "top5_on_both": combined[:5],
    }


def load_taxonomy(onet_skills: Path | list[Path] | None, esco_skills: Path | None) -> list[tuple[str, str]]:
    """Returns (source, standard name) pairs.

    O*NET 31+: software_skills.csv (tools in 'Workplace Example', categories in 'Element Name') and
    transferable_skills.csv ('Element Name'). Older releases' tab-separated .txt files work too.
    ESCO:  skills_en.csv ('preferredLabel' column).
    """
    names: set[tuple[str, str]] = set()
    onet_files = onet_skills if isinstance(onet_skills, list) else [onet_skills] if onet_skills else []
    for path in onet_files:
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, delimiter="\t" if path.suffix == ".txt" else ","):
                for col in ("Workplace Example", "Example", "Element Name"):
                    if (r.get(col) or "").strip():
                        names.add(("onet", r[col].strip()))
    if esco_skills and esco_skills.exists():
        with open(esco_skills, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("preferredLabel"):
                    names.add(("esco", r["preferredLabel"].strip()))
    return sorted(names)


def suggest_standard_names(skills: list[str], taxonomy: list[tuple[str, str]], k: int = 3) -> dict[str, list]:
    """Top-k nearest taxonomy names per skill, for a reviewer to confirm."""
    if not taxonomy:
        return {s: [] for s in skills}
    tax_vecs = embeddings.embed([n for _, n in taxonomy])
    out = {}
    for s, vec in zip(skills, embeddings.embed(skills), strict=True):
        sims = tax_vecs @ vec
        top = sims.argsort()[::-1][:k]
        out[s] = [{"source": taxonomy[i][0], "name": taxonomy[i][1], "cosine": round(float(sims[i]), 3)} for i in top]
    return out
