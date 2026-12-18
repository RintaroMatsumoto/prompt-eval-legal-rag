from evallab.rag import diff_versions, find_law, impact_analysis, load_laws


def test_diff_versions_detects_changes():
    laws = load_laws()
    law = find_law(laws, "LAW-INFO")
    diff = diff_versions(law, "2024", "2026")
    assert [a["article_id"] for a in diff["added"]] == ["A6"]
    assert diff["removed"] == []
    modified = {m["article_id"] for m in diff["modified"]}
    assert {"A2", "A4", "A5"} <= modified
    assert diff["unchanged_count"] == 2


def test_impact_analysis_lists_affected_references():
    laws = load_laws()
    law = find_law(laws, "LAW-INFO")
    res = impact_analysis(law, "2024", "2026")
    affected = {a["article_id"] for a in res["affected_articles"]}
    assert {"A5", "A6"} <= affected
    assert res["checklist"]
    assert any("第四条" in c for c in res["checklist"])


def test_impact_analysis_same_version_is_empty():
    laws = load_laws()
    law = find_law(laws, "LAW-RESEARCH")
    res = impact_analysis(law, "2026", "2026")
    assert res["changes"]["modified"] == []
    assert res["changes"]["added"] == []
    assert res["checklist"] == []
