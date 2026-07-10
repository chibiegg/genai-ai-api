# lawsy-custom（さくらのAI Engine 構成）

最新の法律条文データを参照・回答する法制度に関するAIアプリ。
[google-cloud/lawsy-custom-bq](../../google-cloud/lawsy-custom-bq/) を、クラウドマネージドサービスに依存しない構成へ移植したものです。

## 元実装との対応

| 機能 | BigQuery 版（元実装） | 本実装 |
|---|---|---|
| LLM | Vertex AI Gemini（`google-genai` SDK） | さくらのAI Engine（OpenAI 互換 Chat Completions） |
| レポート生成モデル | `gemini-2.5-flash` | `preview/Kimi-K2.6`（`MODEL_ID` で変更可） |
| 法令名推定・条文選択 | 同上 | `preview/Qwen3.6-35B-A3B`（`LIGHT_MODEL_ID` で変更可） |
| 法令名ベクトル検索 | BigQuery ML `ML.GENERATE_EMBEDDING` + `VECTOR_SEARCH` | さくらのAI Engine Embedding API（`multilingual-e5-large`）+ PostgreSQL/pgvector |
| Web グラウンディング | Gemini `google_search` ツール | Brave Search API + 検索結果のプロンプト注入 |
| URL コンテキスト | Gemini `url_context` ツール | ページ本文の HTTP 取得（SSRF 対策付き）+ プロンプト注入 |
| 実行基盤 | Cloud Run functions | 任意のコンテナ実行環境（Dockerfile / docker-compose 同梱） |
| 条文データストア | BigQuery | PostgreSQL |

源内Web との連携プロトコル（`POST {"inputs": {"input_text": ...}}` → `{"outputs": ..., "usageMetadata": [...]}`、`x-api-key` 認証）は元実装と互換です。

### 元実装からの劣化点

- Gemini グラウンディングの引用メタデータ（チャンク単位の出典対応付け）は再現されず、Brave Search の検索結果リストが参照候補になります。引用の粒度は粗くなります。
- `usageMetadata` の `estimatedCostInfo` は既定では出力されません（`app/usage_tracker.py` の `MODEL_PRICING` に単価を設定すると出力されます）。

## 構成

```
sakura/lawsy-custom/
├── app/                    # APIサーバ（Flask + gunicorn）
│   ├── main.py             # エントリポイント（源内Webプロトコル）
│   ├── law_report_pipeline.py  # レポート生成パイプライン
│   ├── llm_client.py       # さくらのAI Engine クライアント（Chat/Embedding）
│   ├── web_search.py       # Brave Search + ページ取得
│   ├── retrieval_pg.py     # pgvector リトリーバー
│   └── ...
├── preprocess/
│   ├── schema.sql          # DBスキーマ（pgvector）
│   ├── load_laws.py        # e-Gov法令XML → PostgreSQL 投入
│   └── build_embeddings.py # 法令名埋め込みの計算
├── docker-compose.yml
└── .env.example
```

## セットアップ

### 1. 環境変数

```bash
cp .env.example .env
# SAKURA_AI_API_KEY と BRAVE_API_KEY を設定
```

### 2. 起動

```bash
docker compose up -d --build
```

PostgreSQL（pgvector）と API サーバが起動します。

### 3. 法令データの投入

[e-Gov 法令データ](https://laws.e-gov.go.jp/bulkdownload/)（法令標準XML）をダウンロード・展開し、投入します。

```bash
cd preprocess
pip install -r requirements.txt

export DATABASE_URL=postgresql://lawsy:lawsy@localhost:5432/lawsy
export SAKURA_AI_API_KEY=...

# XML → PostgreSQL（初回はスキーマも自動適用）
python3 load_laws.py /path/to/law-xml-directory

# 法令名の埋め込みを計算（未計算分のみ処理するため再実行可能）
python3 build_embeddings.py
```

法令データを更新する場合は同じ手順を再実行してください（公布日ベースの upsert で最新版のみ保持されます）。

### 4. 動作確認

```bash
curl -X POST http://localhost:8080/ \
  -H "Content-Type: application/json" \
  -H "x-api-key: ${API_KEY}" \
  -d '{"inputs": {"input_text": "個人情報保護法の要配慮個人情報について教えて"}}'
```

## 環境変数一覧

| 変数 | 既定値 | 説明 |
|---|---|---|
| `SAKURA_AI_BASE_URL` | `https://api.ai.sakura.ad.jp/v1` | さくらのAI Engine のエンドポイント |
| `SAKURA_AI_API_KEY` | （必須） | さくらのAI Engine の API キー |
| `BRAVE_API_KEY` | （任意） | Brave Search API のキー。未設定なら Web 検索なし（条文 DB のみ）で動作 |
| `MODEL_ID` | `preview/Kimi-K2.6` | レポート生成に使うモデル |
| `LIGHT_MODEL_ID` | `preview/Qwen3.6-35B-A3B` | 法令名推定・条文選択に使う軽量モデル |
| `EMBEDDING_MODEL_ID` | `multilingual-e5-large` | 法令名検索の埋め込みモデル |
| `EMBEDDING_QUERY_PREFIX` | `query: ` | e5 系モデルのクエリ側プレフィックス（他モデルでは空に） |
| `EMBEDDING_PASSAGE_PREFIX` | `passage: ` | e5 系モデルの文書側プレフィックス（他モデルでは空に） |
| `DATABASE_URL` | `postgresql://lawsy:lawsy@localhost:5432/lawsy` | PostgreSQL 接続文字列 |
| `BRAVE_SEARCH_COUNT` | `8` | 法令名推定時の検索結果件数 |
| `API_KEY` | （なし） | 設定すると `x-api-key` ヘッダを検証する |

> 埋め込みモデルを変更する場合はベクトル次元が変わるため、`preprocess/schema.sql` の `vector(1024)` を変更してデータを再構築してください（例: `preview/Qwen3-Embedding-4B-FP16` は 2560 次元）。
