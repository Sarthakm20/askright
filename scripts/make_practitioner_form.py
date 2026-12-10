"""Write docs/practitioner_form.md from the JD ranking in reports/skillmap.json (run `askright rank-skills` first)."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
skills = json.loads((ROOT / "reports" / "skillmap.json").read_text(encoding="utf-8"))["jd_ranking"][:15]
shown = skills[:]
random.Random(3).shuffle(shown)  # random order, so the form doesn't hint at the JD ranking
lines = ["# Skill ranking form (for 3 working data analysts, about 20 minutes)", "",
         "Send this to each practitioner (as a Google Form, a doc or a message). The order below is random.", "",
         "> **Which skills matter most for an entry- to mid-level Data Analyst job in India?**",
         "> Rank these 15 from 1 (most important) to 15 (least). If an important skill is missing, add it",
         "> at the end with your own rank. There are no right answers; I only report the combined ranking.", ""]
lines += [f"- [ ] {s}" for s in shown]
lines += ["", "## Recording the answers", "",
          "Put every answer in `data/practitioner_rankings.csv`, one row per skill per person, with the skill",
          "written exactly as above (added skills as the person wrote them):", "", "```",
          "practitioner,skill,rank", "p1,sql,1", "p1,python,3", "p2,sql,2", "```", "",
          "Then run `askright rank-skills --practitioners data/practitioner_rankings.csv` (target: Spearman >= 0.6)."]
(ROOT / "docs" / "practitioner_form.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(f"  {s}" for s in shown))
