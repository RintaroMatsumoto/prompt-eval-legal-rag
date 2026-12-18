def test_mcp_tools_are_callable():
    from evallab.mcp_server import ask_legal, impact_legal, search_legal

    res = search_legal("委託先", law_id="LAW-INFO", limit=3)
    assert res["count"] >= 1
    assert res["hits"][0]["doc_id"] == "LAW-INFO:2026:A4"

    ans = ask_legal("委託先の確認頻度は？", law_id="LAW-INFO")
    assert ans["citation_valid"] is True
    assert ans["citations"]

    imp = impact_legal("LAW-INFO", "2024", "2026")
    assert imp["changes"]["added"][0]["article_id"] == "A6"
    assert imp["checklist"]
