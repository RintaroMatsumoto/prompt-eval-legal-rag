from evallab.llm import MockLLM
from evallab.prompt_eval import default_variants, load_tasks, render_markdown_report, run_prompt_eval


def test_dataset_has_expected_fields():
    tasks = load_tasks()
    assert len(tasks) >= 10
    assert all("expected" in t and "category" in t["expected"] for t in tasks)


def test_variants_prompt_structure():
    variants = default_variants()
    assert [v.id for v in variants] == ["v1_naive", "v2_structured", "v3_fewshot"]
    v1 = variants[0].build_messages("テスト")
    v2 = variants[1].build_messages("テスト")
    v3 = variants[2].build_messages("テスト")
    assert "JSON" not in v1[1].content
    assert "JSON" in v2[1].content and "JSON" in v3[1].content
    assert "# 入力" in v3[1].content


def test_mock_eval_pipeline_improves_over_baseline():
    client = MockLLM()
    result = run_prompt_eval(client, load_tasks(), pairwise_limit=4)
    v1 = result["variants"]["v1_naive"]["overall_mean"]
    v2 = result["variants"]["v2_structured"]["overall_mean"]
    v3 = result["variants"]["v3_fewshot"]["overall_mean"]
    assert v2 > v1 and v3 > v1
    assert 1.0 <= v3 <= 5.0
    pw = result["pairwise"]
    assert pw["n"] == 4
    assert pw["position_consistency"] == 1.0
    assert pw["improved_win_rate"] >= 0.75
    md = render_markdown_report(result)
    assert "# Prompt Evaluation Report" in md
    assert "provider=mock" in md
