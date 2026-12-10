from askright import ingest

JD = """<div><h2>Data Analyst</h2><p>We need 1-3 years of experience with SQL and Excel.</p>
<ul><li>Must have: SQL, Power BI</li><li>Nice to have: Python</li></ul>
<p>Apply to hr.team@example.co.in or call +91 98765 43210 / 080-41234567.
See https://careers.example.com/jobs/123</p>
<script>track()</script></div>""" + " Build dashboards for the sales team every week." * 3


def test_strip_and_redact():
    text, n = ingest.redact(ingest.normalise(ingest.strip_html(JD)))
    assert "<" not in text and "track()" not in text
    assert "example.co.in" not in text and "98765" not in text and "41234567" not in text
    assert "careers.example.com" not in text
    assert "[EMAIL]" in text and "[PHONE]" in text and "[URL]" in text
    assert n >= 4
    assert "SQL" in text  # content survives


def test_dedupe_and_seniority():
    syndicated = "<p>Reposted via a partner job board.</p>" + JD   # syndicated copy with a new header
    other = "<p>Senior Data Analyst. 6+ years. Lead experimentation and statistics for product teams.</p>" * 3
    rows = [
        {"role": "Data Analyst", "title": "Data Analyst", "text": JD},
        {"role": "Data Analyst", "title": "Data Analyst", "text": JD},          # exact copy
        {"role": "Data Analyst", "title": "Data Analyst", "text": syndicated},
        {"role": "Data Analyst", "title": "Senior Data Analyst", "text": other},
        {"role": "Data Analyst", "title": "x", "text": "too short"},
    ]
    kept, stats = ingest.clean_jds(rows)
    assert stats == {**stats, "exact_dup": 1, "near_dup": 1, "empty": 1, "kept": 2}
    assert kept[0]["role"] == "data_analyst"
    assert kept[0]["seniority"] == "junior"
    assert kept[1]["seniority"] == "senior"
