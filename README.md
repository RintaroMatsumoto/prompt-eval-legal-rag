# evallab — プロンプト評価ワークベンチ × 法務RAGミニコパイロット

2つの案件（**プロンプトエンジニア** / **リーガルテックAIエンジニア**）に対応する成果物を、**1つのリポジトリ・ローカルPC完結・無料構成**でまとめたポートフォリオです。

- 公開サイト（Cloudflare Pages）: **https://evallab-portfolio.pages.dev/**
- GitHub リポジトリ: **https://github.com/RintaroMatsumoto/prompt-eval-legal-rag**
- 公開サイトのソース: `site/`（`python -m evallab.cli all` で結果JSONを更新）
- Python パッケージ: `src/evallab/`
- テスト: `tests/`（29件）
- 評価レポート: `reports/prompt_eval/`, `reports/legal_eval/`

> **正直な注記**
> - 法務コーパス（`data/legal/laws.json`）は実在の法令ではなく、評価用に作った**架空のサンプル条文**です。
> - LLM は既定の `mock`（決定的・オフライン・動作確認用のダミー応答）と、ローカルの `ollama` を切り替えられます。`reports/` に現在入っている数値は **mock 実行**のため、プロンプト評価の数値は実測ではありません。再計測手順は下記「実モデルで実測する」を参照してください。
> - 検索の Recall / MRR / nDCG は索引のみで決まるため、mock 実行でも実測値として扱えます（ただし対象は小規模な合成コーパス16クエリです）。

---

## 1. 2つの案件への対応

| 案件 | 求められること | このリポジトリでの証拠 |
|---|---|---|
| **プロンプトエンジニア**（BtoB SaaS / Python） | プロンプト作成・検証、AI性能の改善 | 3種類のプロンプト変種（素朴 / 構造化 / 定義＋Few-shot＋厳格形式）を、ゴールデンセット12件で採点し、**変種ごとのスコア・95%信頼区間・Pairwise勝率・位置入れ替え一貫性**をレポート。`src/evallab/prompt_eval/`, `src/evallab/judge/` |
| **リーガルテックAIエンジニア** | RAG・ハイブリッド検索、法令差分、LLMパイプライン、評価、推論コスト最適化、LLMOps、API/MCP化 | **SQLite FTS5（trigram BM25）＋文字bigram TF-IDF＋RRF** のハイブリッド検索、条文単位チャンクと版管理、**引用検証付きRAG回答**、**改正差分→参照条文の影響チェックリスト**、**FastAPI**（検証・エラー形式・レート制限・APIキー）、**MCP 3ツール**、テスト一式。`src/evallab/rag/`, `api/`, `mcp_server.py` |

詳細な対応表: [`docs/REQUIREMENTS_MAP.md`](docs/REQUIREMENTS_MAP.md)

---

## 2. クイックスタート（ローカル完結）

前提: Python 3.11+（追加の有料サービス・APIキーは不要）

```bash
pip install -e ".[dev]"

# テスト（29件）
pytest -q

# 両方の評価を実行し、レポートとサイト用データを更新
python -m evallab.cli all

# API サーバ（http://127.0.0.1:8000/docs で OpenAPI）
python -m evallab.cli serve

# MCP サーバ（stdio）
python -m evallab.cli mcp

# サイトのローカル確認
python -m http.server 8080 -d site
```

`python -m evallab.cli` の代わりに、リポジトリ直下のショートカットも使えます。

```bash
python scripts/run_all.py          # 評価 + site/data/results.json 更新
python scripts/build_site.py       # サイトデータだけ更新
python scripts/serve_api.py        # API 起動
```

### 実モデルで実測する（任意・無料）

[Ollama](https://ollama.com/) をローカルで起動し、モデルを取得してから provider を切り替えます。

```bash
ollama pull gemma3:4b              # 例。手元のVRAMに合うモデルで可
ollama serve

python -m evallab.cli prompt-eval --provider ollama --model gemma3:4b
python -m evallab.cli legal-eval  --provider ollama --model gemma3:4b
python -m evallab.cli build-site
```

- `EVALLAB_LLM=ollama` / `OLLAMA_MODEL` でも切り替え可能です（`.env.example` 参照）。
- 小型モデルは JSON 形式を崩すことがあります。その場合は judge / answer がエラーを返すので、モデルを変えるかプロンプトを調整して再実行してください。
- GPU がない場合は CPU でも動く小型モデル（例: 1〜3B クラス）を使ってください。

---

## 3. 構成

```text
.
├─ data/
│  ├─ prompt_eval/tasks.jsonl     # 問い合わせ分類・要約・返信の合成タスク12件
│  └─ legal/laws.json, queries.json  # 架空のサンプル法令3法令×2版、評価クエリ16件
├─ src/evallab/
│  ├─ llm/          # LLMClient プロトコル、MockLLM、OllamaClient
│  ├─ judge/        # ルーブリック採点、Pairwise、κ/Spearman/MAE、bootstrap CI
│  ├─ prompt_eval/  # プロンプト変種、評価ランナー、Markdownレポート
│  ├─ rag/          # 条文チャンク、FTS5+TF-IDFハイブリッド検索、引用付き回答、差分・影響分析、評価
│  ├─ api/          # FastAPI（/v1/health, /v1/search, /v1/ask, /v1/impact）
│  ├─ mcp_server.py # MCP 3ツール
│  ├─ site_build.py # レポート → site/data/results.json
│  └─ cli.py        # prompt-eval / legal-eval / build-site / all / serve / mcp
├─ tests/           # 29件（索引・検索・RAG・diff・API・MCP・Judge指標）
├─ reports/         # 評価レポート（JSON / Markdown）
├─ site/            # Cloudflare Pages 用の静的ポートフォリオ
└─ scripts/         # ショートカット（run_all / build_site / serve_api / deploy_pages）
```

### 評価パイプライン概要

```text
prompt_eval:
  tasks.jsonl ──▶ PromptVariant (v1/v2/v3) ──▶ LLM ──▶ 回答
                                                    │
                       judge（ルーブリック1〜5点） ◀─┤
                                                   └─▶ Pairwise（A/B両順）
  ──▶ 変種別平均・95%CI・勝率・位置一貫性 ──▶ reports/prompt_eval/*

legal rag:
  laws.json ──▶ 条単位チャンク + 版(is_latest) ──▶ SQLite FTS5(trigram) + bigram TF-IDF
  queries.json ──▶ 検索（bm25 / vector / hybrid=RRF）──▶ Recall@5 / MRR / nDCG@5
                     └──▶ RAG回答（JSON + citations）──▶ citation_valid / expected_cited
  diff.py: 旧版→新版の差分 ──▶ refs をたどって影響条文 ──▶ チェックリスト
```

---

## 4. 評価結果（現時点: provider=mock の動作確認値）

`python -m evallab.cli all` 実行時の抜粋です。

### Prompt Evaluation（12タスク × 5基準、1〜5点）

| variant | overall mean | 95% CI |
|---|---:|---:|
| v1_naive（素朴な依頼） | 1.00 | [1.00, 1.00] |
| v2_structured（構造化指示） | 4.60 | [4.60, 4.60] |
| v3_fewshot（定義＋Few-shot＋厳格形式） | 4.60 | [4.60, 4.60] |

- Pairwise（v3 vs v1）: 勝率 100% / 位置入れ替え一貫性 100%（n=6）
- **注意**: mock は「JSON形式で返すか」程度の差しか作らないため、これはパイプライン動作の確認値です。実モデルでの実測は上記「実モデルで実測する」で取得してください。

### Legal RAG Evaluation（架空コーパス・16クエリ・k=5）

| 検索方式 | Recall@5 | MRR | nDCG@5 | zero-hit率 |
|---|---:|---:|---:|---:|
| bm25（FTS5 trigram） | 0.938 | 0.896 | 0.906 | 0.000 |
| vector（文字bigram TF-IDF） | 1.000 | 1.000 | 1.000 | 0.000 |
| **hybrid（RRF融合）** | **1.000** | **1.000** | **1.000** | **0.000** |

回答評価（mock・hybrid検索）: citation_valid 1.000 / 期待条文の引用ヒット率 1.000。
※ 小規模コーパスなので score 1.0 は「デモで意図したクエリが引けている」以上の意味はありません。実データでの評価が次の課題です。

---

## 5. API と MCP

### FastAPI（`http://127.0.0.1:8000/docs`）

| メソッド | パス | 説明 |
|---|---|---|
| GET | `/v1/health` | 稼働確認・版・索引件数 |
| GET | `/v1/search?q=&law_id=&version=&mode=hybrid&limit=5&include_old=false` | 条文検索（mode: `bm25` / `vector` / `hybrid`） |
| POST | `/v1/ask` | 引用付き回答。body: `{"question": "...", "law_id": "LAW-INFO", "top_k": 5, "mode": "hybrid"}` |
| POST | `/v1/impact` | 改正影響分析。body: `{"law_id": "LAW-INFO", "old_version": "2024", "new_version": "2026"}` |

```bash
curl "http://127.0.0.1:8000/v1/search?q=%E5%A7%94%E8%A8%97%E5%85%88&law_id=LAW-INFO"
curl -X POST http://127.0.0.1:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"委託先の確認頻度は？","law_id":"LAW-INFO"}'
```

- エラーは共通形式: `{"error": {"code": "...", "message": "...", "request_id": "..."}}`
- レスポンスヘッダに `X-Request-Id`、IP単位の簡易レート制限（既定 240回/分、超過時は 429 + `Retry-After`）
- `EVALLAB_API_KEY` を設定すると `/v1/ask` と `/v1/impact` に `X-API-Key` が必要になります

### MCP（stdio）

`python -m evallab.cli mcp` で起動し、Claude Code / OpenCode などのMCPクライアントに次のように登録できます。

```json
{
  "mcpServers": {
    "evallab-legal": {
      "command": "python",
      "args": ["-m", "evallab.cli", "mcp"]
    }
  }
}
```

公開ツール: `search_legal(query, law_id?, limit?)` / `ask_legal(question, law_id?)` / `impact_legal(law_id, old_version, new_version)`

---

## 6. サイト公開（Cloudflare Pages）

`site/` は依存のない静的サイトです。結果JSONは `python -m evallab.cli all` で更新されます。

```bash
# 初回のみ（Pages プロジェクト作成。最新の wrangler は Workers へ委譲するため --force で直接作成）
npx --yes wrangler@latest pages project create evallab-portfolio --production-branch main --force

# デプロイ（scripts/deploy_pages.py は下記 wrangler コマンドを実行します）
python scripts/deploy_pages.py
# 内部では: npx wrangler pages deploy site --project-name evallab-portfolio --branch main

# 評価を実測値で更新したあと
python -m evallab.cli all --provider ollama --model <model>
python scripts/deploy_pages.py
```

- 公開URL: https://evallab-portfolio.pages.dev/
- GitHub リポジトリ: https://github.com/RintaroMatsumoto/prompt-eval-legal-rag
- ローカル確認: `python -m http.server 8080 -d site` → http://127.0.0.1:8080/

---

## 7. 設計上の工夫

- **評価の再現性**: Judge のプロンプト・モデル・パラメータを記録し、同じ入力で再実行可能。Pairwise は A/B の順序を入れ替えて一貫性を測る。
- **RAGの誠実さ**: 回答は JSON（`answer`, `citations`）に限定し、`citations` が検索結果に含まれるかを検証。根拠がない場合は「分かりません」を返す。
- **引用の監査可能性**: 条文チャンクは `LAW-INFO:2026:A4` のように版と条番号を含む `doc_id` で一意化。
- **段階的な改良**: 検索は FTS5 の `trigram` + 文字bigram TF-IDF で日本語の表記揺れ・部分一致に対応。FTS5が当たらない場合はLIKEフォールバック。
- **APIの運用設計**: 入力検証（pydantic）、統一エラー、リクエストID、レート制限、任意のAPIキー、OpenAPI自動生成。
- **ローカル完結・ゼロ円**: 有料APIなし。Ollamaは任意。

---

## 8. 限界と次の一手

- [ ] **実モデルでのプロンプト評価**: Ollama で再実行し、Judge と人手ラベルの一致（κ / Spearman）を実測する
- [ ] **Judgeのバイアス検査の拡充**: 回答長とスコアの相関、無関係文の混入に対する不変性テスト
- [ ] **評価データの拡充**: タスク60件・クエリ50件以上、正解のない質問（棄権）ケース
- [ ] **法務コーパスの実データ化**: e-Gov法令API等から実法令を取得（ローカル保存・出典明記）
- [ ] **検索の高度化**: `fastembed` などによる埋め込み検索、クロスエンコーダのリランク、条項参照展開
- [ ] **文書処理**: スキャンPDFのOCR・表組み構造化（Tesseract / RapidOCR 等）
- [ ] **LLMOps**: トレース（Arize Phoenix 等のOSS）、精度劣化の検知、コスト計測、キャッシュ・軽量モデルへのルーティング
- [ ] **外部評価ツール連携**: promptfoo / RAGAS / DeepEval の設定を追加し、本実装の結果と突き合わせる

開発計画の詳細: [`docs/PLAN.md`](docs/PLAN.md)
