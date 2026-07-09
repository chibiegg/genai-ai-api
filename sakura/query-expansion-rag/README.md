# query-expansion-rag（さくらのAI Engine 構成）

行政実務用ＲＡＧ（検索拡張生成）の開発テンプレート。
[aws/query-expansion-rag](../../aws/query-expansion-rag/) を、クラウドマネージドサービスに依存しない構成へ移植したものです。

処理フロー（元実装と同一の3段構成）:

1. **クエリ拡張** — ユーザーの質問から n 個の検索クエリを LLM で生成
2. **検索 + 関連度評価**（クエリごとに並列）— pgvector 近傍検索で文書チャンクを取得し、LLM が各抜粋の関連度を 1〜5 で評価
3. **回答生成** — 関連度上位の抜粋をコンテキストに回答を生成し、引用セクションを付与

## 元実装との対応

| 機能 | AWS 版（元実装） | 本実装 |
|---|---|---|
| LLM 呼び出し | Bedrock Converse API（boto3） | さくらのAI Engine（OpenAI 互換 Chat Completions） |
| 検索 | Bedrock Knowledge Base `retrieve_and_generate`（OpenSearch Serverless） | さくらのAI Engine Embedding API + PostgreSQL/pgvector |
| データ取り込み | S3 データソース + KB 自動同期 | `preprocess/ingest.py`（チャンク化 + 埋め込み投入） |
| メタデータフィルタ（tags） | KB の vectorSearchConfiguration filter | `tags` 配列カラムの重なり判定（OR 条件） |
| 推論設定 | TOML（defaults / apps 階層） | 同一形式を維持（`app/config/`） |
| 実行基盤 | Lambda + API Gateway + WAF | 任意のコンテナ実行環境（Dockerfile / docker-compose 同梱） |

源内Web との連携プロトコル（`POST /invoke` に `{"inputs": {"question": ...}}` → `{"outputs": ..., "usageMetadata": [...]}`、`x-api-key` 認証)は元実装と互換です。`inputs` の `question` / `n_queries` / `output_in_detail` / `files` / `tags` / `systemPromptForAnswerGeneration` をサポートします。

### 元実装からの変更・劣化点

- 元実装では KB の `retrieve_and_generate` が生成した「クエリ別の回答テキスト」を関連度評価していましたが、本実装では**検索チャンク（抜粋）を直接評価**します。評価プロンプト（relevance_rating.toml）は「文書の抜粋」を評価する設計のため、むしろ自然な構成です。クエリ別の中間生成が無くなる分、LLM 呼び出し回数は減ります。
- 複数クエリで同一チャンクがヒットした場合は最高評価のもののみ残します（元実装は重複したまま）。
- 添付ファイル: テキスト系（txt / md / csv / html）は本文展開、画像はマルチモーダル対応モデルの場合のみ有効。**pdf / doc / docx / xls / xlsx の添付は未対応**（取り込み側の `ingest.py` は PDF 対応あり）。
- `usageMetadata` の `estimatedCostInfo` は既定では出力されません（`app/usage_tracker.py` の `MODEL_PRICING` に単価を設定すると出力されます）。

## 使用モデル（既定値）

| 用途 | モデル | 設定ファイル |
|---|---|---|
| クエリ拡張 | `preview/Qwen3.6-35B-A3B` | `app/config/defaults/query_expansion.toml` |
| 関連度評価 | `preview/Kimi-K2.6` | `app/config/defaults/relevance_rating.toml` |
| 回答生成（簡潔） | `preview/Qwen3.6-35B-A3B` | `app/config/defaults/answer_generation.toml` |
| 回答生成（詳細） | `preview/Kimi-K2.6` | `app/config/defaults/answer_generation_detail.toml` |
| Embedding | `multilingual-e5-large` | 環境変数 `EMBEDDING_MODEL_ID` |

アプリ固有の上書きは `app/config/apps/qerag.toml`（`APP_PARAM_FILE` で指定）で行います。

## セットアップ

### 1. 環境変数

```bash
cp .env.example .env
# SAKURA_AI_API_KEY を設定
```

### 2. 起動

```bash
docker compose up -d --build
```

### 3. ドキュメントの取り込み

```bash
cd preprocess
pip install -r requirements.txt

export DATABASE_URL=postgresql://qerag:qerag@localhost:5433/qerag
export SAKURA_AI_API_KEY=...

python3 ingest.py /path/to/documents
```

- 対応形式: `.txt` `.md` `.csv` `.html` `.pdf`
- タグや URL を付与する場合は、対象ファイルと同じ場所に `<ファイル名>.metadata.json` を置きます（AWS 版の metadata.json と同形式）:

```json
{"metadataAttributes": {"tags": "keiri,soumu", "url": "https://example.com/rules.pdf"}}
```

- 同名ファイルを再取り込みすると既存チャンクは置き換えられます。

### 4. 動作確認

```bash
curl -X POST http://localhost:8081/invoke \
  -H "Content-Type: application/json" \
  -H "x-api-key: ${API_KEY}" \
  -d '{"inputs": {"question": "経費精算の締め日はいつですか", "n_queries": 3, "tags": "keiri"}}'
```

## 環境変数一覧

| 変数 | 既定値 | 説明 |
|---|---|---|
| `SAKURA_AI_BASE_URL` | `https://api.ai.sakura.ad.jp/v1` | さくらのAI Engine のエンドポイント |
| `SAKURA_AI_API_KEY` | （必須） | さくらのAI Engine の API キー |
| `DATABASE_URL` | `postgresql://qerag:qerag@localhost:5432/qerag` | PostgreSQL 接続文字列 |
| `EMBEDDING_MODEL_ID` | `multilingual-e5-large` | Embedding モデル |
| `EMBEDDING_QUERY_PREFIX` / `EMBEDDING_PASSAGE_PREFIX` | `query: ` / `passage: ` | e5 系モデルのプレフィックス（他モデルでは空に） |
| `KB_NUM_RESULTS` | `5` | 1クエリあたりの検索チャンク数 |
| `APP_NAME` / `APP_PARAM_FILE` | （なし） | アプリ固有設定の指定 |
| `API_KEY` | （なし） | 設定すると `x-api-key` ヘッダを検証する |

> 埋め込みモデルを変更する場合はベクトル次元が変わるため、`preprocess/schema.sql` の `vector(1024)` を変更してデータを再構築してください。
