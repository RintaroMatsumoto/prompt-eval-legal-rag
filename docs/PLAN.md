# 開発計画（2案件統合・ローカル完結・無料構成）

## 前提・制約

- **対応範囲**: プロンプトエンジニア案件（BTM）とリーガルテック案件（SMBCリーガルX）の両方に使える成果物を1リポジトリに統合
- **ローカルPC完結**: 外部SaaS・有料APIに依存しない。LLMは Ollama（任意）または決定的な Mock
- **無料**: OSSライブラリと無料の公開サービス（GitHub / Cloudflare Pages の無料枠）のみ
- **公開物**: GitHub リポジトリ + Cloudflare Pages の静的サイト（`site/`）
- **誠実さ**: 実測値のみ記載。モックの数値は明示。合成データは合成と明記。個人情報・実IP・実パス・トークンを書かない

---

## Phase 1 — 統合MVP（完了）

- [x] パッケージ構成 `src/evallab/`、`pyproject.toml`、`pytest` 設定
- [x] LLM抽象化（`MockLLM` / `OllamaClient`）、JSON抽出ユーティリティ
- [x] Judge基盤（ルーブリック1〜5点、Pairwise＋位置入れ替え、κ・Spearman・MAE・Bootstrap CI）
- [x] プロンプト評価（3変種 × 12タスク、Markdown/JSONレポート）
- [x] 法務RAG（架空3法令×2版、FTS5+TF-IDFハイブリッド検索、引用付き回答、差分・影響分析、評価）
- [x] FastAPI（health / search / ask / impact、検証・統一エラー・リクエストID・レート制限・APIキー）
- [x] MCPサーバ（search_legal / ask_legal / impact_legal）
- [x] CLI（prompt-eval / legal-eval / build-site / all / serve / mcp）
- [x] テスト29件
- [x] 静的ポートフォリオサイト `site/`（Cloudflare Pages 向け）
- [x] GitHub リポジトリ公開（https://github.com/RintaroMatsumoto/prompt-eval-legal-rag）
- [x] Cloudflare Pages 公開（https://evallab-portfolio.pages.dev/）
- [x] ドキュメント（README / REQUIREMENTS_MAP / PLAN）

## Phase 2 — 実測と評価の厚み（次）

- [ ] Ollama をローカル起動し、`--provider ollama` で prompt-eval / legal-eval を実測
- [ ] プロンプト評価データを12件 → 40〜60件へ拡充（カテゴリ・緊急度・返信の難易度を層別）
- [ ] 人手ラベルによる Judge 検証（κ / Spearman / MAE）を実施し、レポートに記載
- [ ] Judge バイアス検査を追加: 回答長とスコアの相関、無関係文挿入での不変性、A/B順序一貫性の拡充
- [ ] 法務クエリを16件 → 40件超へ。棄権（根拠なし）ケース、複数条文参照、言い換えクエリを追加
- [ ] 回答評価に「根拠一致（人手 or LLM judge）」を追加
- [ ] promptfoo / RAGAS / DeepEval の設定を追加できる箇所を整理（オプション扱い）

## Phase 3 — 法務RAGの実務寄り拡張

- [ ] 実法令データの取り込み（e-Gov法令API等、出典と取得日を記録）とライセンス確認
- [ ] 埋め込み検索（fastembed 等）＋リランクの追加と、FTS5/TF-IDFとの比較評価
- [ ] 条項参照の展開（`refs` → 関連条文の自動付与）と、改正影響分析の精度評価
- [ ] OCR（Tesseract / RapidOCR）によるスキャン文書の取り込みデモ
- [ ] LLMOps: 構造化トレース、評価の回帰実行、コスト・レイテンシ集計、キャッシュ／軽量モデルルーティング
- [ ] セキュリティ: プロンプトインジェクション評価ケース（検索文書経由）と指示階層の試験
- [ ] CI（GitHub Actions）: モックで `pytest` を実行、Ollama実行はローカル手動

## Phase 4 — ポートフォリオ仕上げ

- [ ] Ollama実測値でレポート・サイトを更新
- [ ] デモ動画（API・MCP・評価実行）と短い記事（Zenn / dev.to）
- [x] GitHub リポジトリ公開、Cloudflare Pages でサイト公開、README にURL追記
- [ ] 商談用の1枚メモ（デモ手順・想定質問）を作成

---

## 完了条件（Phase 1時点）

- `pytest -q` が全件成功する
- `python -m evallab.cli all` でレポートと `site/data/results.json` が生成される
- `python -m evallab.cli serve` で `/docs` と `/v1/*` が動作する
- `python -m evallab.cli mcp` がMCPクライアントから利用できる
- `site/` を Cloudflare Pages にデプロイでき、評価結果と注意事項が表示される
- 公開物に実パス・メール・トークン・実IPが含まれない
