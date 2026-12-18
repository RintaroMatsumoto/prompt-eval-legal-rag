import pytest

from evallab.judge import (
    bootstrap_ci,
    cohen_kappa,
    exact_agreement,
    mae,
    mean,
    spearman_corr,
    summarize_human_agreement,
)
from evallab.utils import extract_json


def test_mean_and_accuracy():
    assert mean([1, 2, 3]) == 2
    assert exact_agreement(["a", "b", "a"], ["a", "b", "a"]) == 1.0
    assert exact_agreement(["a", "b"], ["a", "a"]) == 0.5


def test_cohen_kappa_perfect_and_partial():
    assert cohen_kappa([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
    y_pred = [0, 0, 0, 0, 1, 1, 1, 2, 2, 1]
    k = cohen_kappa(y_true, y_pred)
    assert 0.0 < k < 1.0
    assert cohen_kappa(y_true, y_pred) == pytest.approx(k)


def test_spearman():
    assert spearman_corr([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman_corr([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert spearman_corr([1, 1, 1], [1, 2, 3]) == 0.0


def test_bootstrap_ci_contains_mean():
    vals = [4.0, 5.0, 4.5, 5.0, 4.0, 4.5, 5.0, 4.0]
    lo, hi = bootstrap_ci(vals, n_boot=500, seed=1)
    assert lo <= mean(vals) <= hi


def test_human_agreement_summary():
    out = summarize_human_agreement([4, 4, 5, 3], [4, 5, 5, 3])
    assert out["n"] == 4
    assert out["mae"] == pytest.approx(0.25)
    assert out["spearman"] > 0.5


def test_extract_json_handles_fences():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('前置き {"a": 2} 後書き') == {"a": 2}
    with pytest.raises(ValueError):
        extract_json("not json")
