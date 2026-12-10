# Skill ranking form (for 3 working data analysts, about 20 minutes)

Send this to each practitioner (as a Google Form, a doc or a message). The order below is random.

> **Which skills matter most for an entry- to mid-level Data Analyst job in India?**
> Rank these 15 from 1 (most important) to 15 (least). If an important skill is missing, add it
> at the end with your own rank. There are no right answers; I only report the combined ranking.

- [ ] aws
- [ ] data analysis
- [ ] statistics
- [ ] databricks
- [ ] looker
- [ ] sql
- [ ] power bi
- [ ] python
- [ ] analytical thinking
- [ ] data visualization
- [ ] tableau
- [ ] stakeholder communication
- [ ] etl
- [ ] looker studio
- [ ] excel

## Recording the answers

Put every answer in `data/practitioner_rankings.csv`, one row per skill per person, with the skill
written exactly as above (added skills as the person wrote them):

```
practitioner,skill,rank
p1,sql,1
p1,python,3
p2,sql,2
```

Then run `askright rank-skills --practitioners data/practitioner_rankings.csv` (target: Spearman >= 0.6).
