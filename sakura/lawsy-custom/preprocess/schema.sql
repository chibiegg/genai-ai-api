-- lawsy-custom (さくら構成) 用スキーマ
-- ベクトル次元は multilingual-e5-large の 1024 次元を前提とする。
-- preview/Qwen3-Embedding-4B-FP16 等の別モデルを使う場合は vector(N) を変更して再構築すること。

CREATE EXTENSION IF NOT EXISTS vector;

-- 条文テーブル（BigQuery 版の app_laws_for_indexing 相当）
CREATE TABLE IF NOT EXISTS laws_articles (
    law_id           TEXT NOT NULL,
    law_num          TEXT NOT NULL,
    law_title        TEXT NOT NULL,
    unique_anchor    TEXT NOT NULL,
    anchor           TEXT,
    content          TEXT,
    article_summary  TEXT,
    era              TEXT,
    year             INTEGER,
    law_type         TEXT,
    promulgate_date  DATE,
    load_timestamp   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (law_num, unique_anchor)
);

CREATE INDEX IF NOT EXISTS idx_laws_articles_law_num ON laws_articles (law_num);

-- 法令マスタテーブル（BigQuery 版の app_laws_master 相当、法令名の埋め込みを保持）
CREATE TABLE IF NOT EXISTS laws_master (
    law_num             TEXT PRIMARY KEY,
    law_title           TEXT NOT NULL,
    promulgate_date     DATE,
    law_title_embedding vector(1024)
);

-- 法令数は数千程度なので HNSW で十分（コサイン距離）
CREATE INDEX IF NOT EXISTS idx_laws_master_embedding ON laws_master
    USING hnsw (law_title_embedding vector_cosine_ops);
