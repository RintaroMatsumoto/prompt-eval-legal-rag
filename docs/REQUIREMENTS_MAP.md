# 求人要件 → 実装・テストの対応表

## A. プロンプトエンジニア案件（BtoB SaaS / Python）

| 求人要項 | このリポジトリでの証拠 | 確認方法 |
|---|---|---|
| プロンプトエンジニアリングの実務経験 | 3変種のプロンプト定義（素朴 / 構造化 / 定義＋Few-shot＋厳格形式） | `src/evallab/prompt_eval/variants.py`, `tests/test_prompt_eval.py` |
| プロンプト作成および検証 | 12タスクのゴールデンセットに対し、ルーブリック5基準で1〜5点採点 | `src/evallab/prompt_eval/runner.py`, `data/prompt_eval/tasks.jsonl`, `reports/prompt_eval/` |
| AI性能の向上 | 変種ごとの平均・95%CI、Pairwise勝率、位置入れ替え一貫性 | `reports/prompt_eval/prompt_eval_report.md`（実モデル実行で更新） |
| 評価の信頼性（Judge） | 人手との一致指標（κ, Spearman, MAE）、`bootstrap_ci` | `src/evallab/judge/metrics.py`, `tests/test_judge_metrics.py` |
| AIを用いた業務の効率化 | 問い合わせ分類・要約・返信案の自動生成パイプライン | `src/evallab/prompt_eval/`, `data/prompt_eval/tasks.jsonl` |
| 実装力（Python） | 型ヒント・pydantic・テスト29件・CLI・FastAPI | `src/evallab/`, `tests/`, `pyproject.toml` |

## B. リーガルテックAIエンジニア案件

| 求人要項 | このリポジトリでの証拠 | 確認方法 |
|---|---|---|
| ハイブリッド検索・RAGの設計 | SQLite FTS5（trigram BM25）＋文字bigram TF-IDF、RRF融合、3モード比較 | `src/evallab/rag/index.py`, `tests/test_rag_search.py` |
| チャンク設計（条・項・号） | 条文単位チャンク、`doc_id = LAW:VERSION:ARTICLE`、版管理（`is_latest`） | `src/evallab/rag/corpus.py`, `src/evallab/rag/index.py` |
| 法令の新旧差分・関連条項の絞り込み | 条単位のunified diff、`refs` をたどった影響条文抽出、チェックリスト生成 | `src/evallab/rag/diff.py`, `tests/test_legal_diff.py`, `POST /v1/impact` |
| 影響判定・修正案生成のLLMパイプライン／エージェント | 参照条文付きRAGプロンプト＋JSON構造化出力、citation検証、根拠なし時は「分かりません」 | `src/evallab/rag/generate.py`, `tests/test_rag_answer.py` |
| 正解付きデータの設計・定量評価 | 評価クエリ16件（期待doc_id付き）、Recall@k / MRR / nDCG@k、citation_valid | `src/evallab/rag/eval.py`, `data/legal/queries.json`, `reports/legal_eval/` |
| 推論コスト最適化 | provider切替（mock/ローカルLLM）、ハイブリッド検索の軽量構成、レート制限 | `src/evallab/llm/`, `src/evallab/api/app.py`（キャッシュ等は未実装: `docs/PLAN.md`） |
| LLMOps（トレース・劣化検知・対策） | 構造化ログ用の `request_id`、統一エラー形式、APIキー、レート制限（本番トレースは未実装） | `src/evallab/api/app.py`, `tests/test_api.py` |
| AI機能のAPI化・MCP化 | FastAPI 4エンドポイント（OpenAPI自動生成）、MCP 3ツール（stdio） | `src/evallab/api/app.py`, `src/evallab/mcp_server.py`, `tests/test_api.py`, `tests/test_mcp_tools.py` |
| プロンプトインジェクション等の安全性 | 出力のJSON限定・citation検証・入力長制限。検索文書経由の指示への防御は次段階 | 上記 + `docs/PLAN.md` |
| 自然言語処理・情報検索の素養 | 文字bigram TF-IDF、RRF、BM25、評価指標実装 | `src/evallab/rag/`, `src/evallab/judge/metrics.py` |
| Claude Code等のAI駆動開発 | テスト自動化・CLI・レポート生成で再現可能なワークフロー | `scripts/`, `tests/`, `README.md` |
| AWS等クラウド | ローカル完結（クラウド前提なし）。サイトのみ Cloudflare Pages の無料枠 | `site/`, `scripts/deploy_pages.py` |

## 正直なギャップ（商談で伝える）

- 実務の**大規模本番運用**（高トラフィック・大規模法令データ・SLA）の経験はこのポートフォリオでは示せない（デモ規模）
- **OCR・表組み抽出**は未実装
- **実法令データ**（e-Gov法令API）での評価は未実施（現在は架空コーパス）
- **埋め込みモデル・リランカ**は未導入（現在は文字bigram TF-IDF＋FTS5）
- `provider=mock` のプロンプト評価は動作確認値であり、実測は Ollama で再実行が必要
