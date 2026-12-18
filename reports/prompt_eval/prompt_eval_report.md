# Prompt Evaluation Report

- provider: `mock` (`mock-deterministic`)
- tasks: 12
- criteria: 正確な分類, 緊急度の適切さ, 要約の的確さ, 返信の実用性, 形式遵守

> NOTE: provider=mock の数値はパイプライン動作確認用のダミーです。実測値としては使わず、Ollama など実モデルで再実行してください。

## Variant summary

| variant | overall mean | 95% CI | 正確な分類 | 緊急度の適切さ | 要約の的確さ | 返信の実用性 | 形式遵守 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1_naive | 1.00 | [1.00, 1.00] | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| v2_structured | 4.60 | [4.60, 4.60] | 5.00 | 5.00 | 4.00 | 4.00 | 5.00 |
| v3_fewshot | 4.60 | [4.60, 4.60] | 5.00 | 5.00 | 4.00 | 4.00 | 5.00 |

## Pairwise (position swapped)

- baseline: `v1_naive` / improved: `v3_fewshot`
- n: 6 / improved win rate: 1.0 / position consistency: 1.0

| id | order1 (improved first) | order2 (base first) | consistent |
|---|---|---|---|
| E01 | v3_fewshot | v3_fewshot | True |
| E02 | v3_fewshot | v3_fewshot | True |
| E03 | v3_fewshot | v3_fewshot | True |
| E04 | v3_fewshot | v3_fewshot | True |
| E05 | v3_fewshot | v3_fewshot | True |
| E06 | v3_fewshot | v3_fewshot | True |
