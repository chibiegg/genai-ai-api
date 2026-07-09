-- query-expansion-rag (さくら構成) 用スキーマ
-- ベクトル次元は multilingual-e5-large の 1024 次元を前提とする。
-- 別モデルを使う場合は vector(N) を変更して再構築すること。

CREATE EXTENSION IF NOT EXISTS vector;

-- ドキュメントチャンク（Bedrock Knowledge Base の代替）
CREATE TABLE IF NOT EXISTS rag_chunks (
    id           BIGSERIAL PRIMARY KEY,
    file_name    TEXT,
    url          TEXT,
    page_number  INTEGER,
    chunk_index  INTEGER NOT NULL DEFAULT 0,
    tags         TEXT[] NOT NULL DEFAULT '{}',
    content      TEXT NOT NULL,
    embedding    vector(1024),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (file_name, page_number, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding ON rag_chunks
    USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_tags ON rag_chunks USING gin (tags);
