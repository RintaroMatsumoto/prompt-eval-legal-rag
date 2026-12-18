# Legal RAG Evaluation Report

- provider: `mock` (`mock-deterministic`)
- queries: 16 / k: 5

> NOTE: provider=mock の回答指標はパイプライン動作確認用です。検索指標（bm25/vector/hybrid）は索引のみで決まるため実測値として扱えます。

## Retrieval

| mode | Recall@5 | MRR | nDCG@5 | zero-hit rate |
|---|---:|---:|---:|---:|
| bm25 | 0.938 | 0.896 | 0.906 | 0.062 |
| vector | 1.000 | 1.000 | 1.000 | 0.000 |
| hybrid | 1.000 | 1.000 | 1.000 | 0.000 |

## Answer evaluation (hybrid retrieval)

- citation valid rate: 1.000
- expected citation hit rate: 1.000
- retrieval Recall@5: 1.000

| id | citation_valid | expected_cited | citations |
|---|---|---|---|
| Q01 | True | True | LAW-INFO:2026:A4 |
| Q02 | True | True | LAW-INFO:2026:A4 |
| Q03 | True | True | LAW-INFO:2026:A6 |
| Q04 | True | True | LAW-INFO:2026:A2 |
| Q05 | True | True | LAW-INFO:2026:A3 |
| Q06 | True | True | LAW-INFO:2026:A5 |
| Q07 | True | True | LAW-INFO:2026:A1 |
| Q08 | True | True | LAW-RESEARCH:2026:A2 |
| Q09 | True | True | LAW-RESEARCH:2026:A3 |
| Q10 | True | True | LAW-RESEARCH:2026:A5 |
| Q11 | True | True | LAW-RESEARCH:2026:A4 |
| Q12 | True | True | LAW-RESEARCH:2026:A1 |
| Q13 | True | True | LAW-SAFETY:2026:A2 |
| Q14 | True | True | LAW-SAFETY:2026:A4 |
| Q15 | True | True | LAW-SAFETY:2026:A5 |
| Q16 | True | True | LAW-SAFETY:2026:A3 |
