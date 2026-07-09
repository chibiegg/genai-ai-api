"""laws_master の法令名埋め込みをさくらのAI Engine の Embedding API で計算するスクリプト。

BigQuery 版の 02_rebuild_app_layer.sql ステップ1（ML.GENERATE_EMBEDDING）と
ステップ3（ベクトルインデックス作成）に相当。
埋め込みが未計算（NULL）の行のみ処理するため、再実行は差分のみで安全。

Usage:
    DATABASE_URL=postgresql://... \
    SAKURA_AI_API_KEY=... \
    python3 build_embeddings.py

環境変数:
    SAKURA_AI_BASE_URL         (default: https://api.ai.sakura.ad.jp/v1)
    EMBEDDING_MODEL_ID         (default: multilingual-e5-large)
    EMBEDDING_PASSAGE_PREFIX   (default: "passage: ")  e5系以外のモデルでは "" を設定
    EMBEDDING_BATCH_SIZE       (default: 64)
"""

import os
import sys

import psycopg
from openai import OpenAI
from tqdm import tqdm

DEFAULT_BASE_URL = "https://api.ai.sakura.ad.jp/v1"
DEFAULT_EMBEDDING_MODEL_ID = "multilingual-e5-large"


def to_vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(repr(x) for x in embedding) + "]"


def build_embeddings():
    database_url = os.environ.get("DATABASE_URL")
    api_key = os.environ.get("SAKURA_AI_API_KEY")
    if not database_url or not api_key:
        print(
            "ERROR: DATABASE_URL and SAKURA_AI_API_KEY environment variables must be set.",
            file=sys.stderr,
        )
        sys.exit(1)

    base_url = os.environ.get("SAKURA_AI_BASE_URL", DEFAULT_BASE_URL)
    model_id = os.environ.get("EMBEDDING_MODEL_ID", DEFAULT_EMBEDDING_MODEL_ID)
    passage_prefix = os.environ.get("EMBEDDING_PASSAGE_PREFIX", "passage: ")
    batch_size = int(os.environ.get("EMBEDDING_BATCH_SIZE", "64"))

    client = OpenAI(base_url=base_url, api_key=api_key)

    with psycopg.connect(database_url) as conn:
        rows = conn.execute(
            "SELECT law_num, law_title FROM laws_master WHERE law_title_embedding IS NULL"
        ).fetchall()

        if not rows:
            print("INFO: All law titles already have embeddings. Nothing to do.", file=sys.stderr)
            return

        print(
            f"INFO: Computing embeddings for {len(rows)} law titles "
            f"(model: {model_id}, batch: {batch_size})",
            file=sys.stderr,
        )

        for i in tqdm(range(0, len(rows), batch_size), desc="Embedding batches"):
            batch = rows[i : i + batch_size]
            inputs = [f"{passage_prefix}{law_title}" for _, law_title in batch]

            response = client.embeddings.create(model=model_id, input=inputs)
            sorted_data = sorted(response.data, key=lambda d: d.index)

            with conn.cursor() as cur:
                for (law_num, _), item in zip(batch, sorted_data):
                    cur.execute(
                        "UPDATE laws_master SET law_title_embedding = %s::vector "
                        "WHERE law_num = %s",
                        (to_vector_literal(item.embedding), law_num),
                    )
            conn.commit()

    print("INFO: Embedding build completed.", file=sys.stderr)


if __name__ == "__main__":
    build_embeddings()
