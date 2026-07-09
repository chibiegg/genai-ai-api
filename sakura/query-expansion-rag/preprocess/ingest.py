"""ドキュメントを PostgreSQL (pgvector) に取り込むスクリプト。

Bedrock Knowledge Base の S3 データソース + 自動同期の代替。
指定ディレクトリ配下のドキュメントをチャンク化し、さくらのAI Engine の
Embedding API でベクトル化して rag_chunks テーブルに投入する。

対応形式: .txt, .md, .csv, .html, .pdf（pypdf 使用、ページ単位で page_number を付与）

メタデータ: 元実装（AWS KB）と同様に、対象ファイルと同じ場所に
`<ファイル名>.metadata.json` を置くと tags / url を付与できる。
    {"metadataAttributes": {"tags": "tag1,tag2", "url": "https://example.com/doc"}}

Usage:
    DATABASE_URL=postgresql://... \
    SAKURA_AI_API_KEY=... \
    python3 ingest.py <source_directory>

環境変数:
    SAKURA_AI_BASE_URL       (default: https://api.ai.sakura.ad.jp/v1)
    EMBEDDING_MODEL_ID       (default: multilingual-e5-large)
    EMBEDDING_PASSAGE_PREFIX (default: "passage: ")
    CHUNK_SIZE               (default: 1000 文字)
    CHUNK_OVERLAP            (default: 200 文字)
    EMBEDDING_BATCH_SIZE     (default: 64)
"""

import json
import os
import sys

import psycopg
from openai import OpenAI
from tqdm import tqdm

DEFAULT_BASE_URL = "https://api.ai.sakura.ad.jp/v1"
DEFAULT_EMBEDDING_MODEL_ID = "multilingual-e5-large"

TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".html"}


def to_vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(repr(x) for x in embedding) + "]"


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """テキストを文字数ベースでチャンク化する（オーバーラップ付き）。"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def load_metadata(file_path: str) -> tuple[list[str], str | None]:
    """サイドカー metadata.json から (tags, url) を読み込む。"""
    metadata_path = f"{file_path}.metadata.json"
    if not os.path.exists(metadata_path):
        return [], None
    try:
        with open(metadata_path, encoding="utf-8") as f:
            data = json.load(f)
        attrs = data.get("metadataAttributes", {})
        tags_str = str(attrs.get("tags", "") or "")
        tags = [t.strip() for t in tags_str.split(",") if t.strip()]
        url = attrs.get("url") or None
        return tags, url
    except Exception as e:
        print(f"WARNING: Failed to load metadata for {file_path}: {e}", file=sys.stderr)
        return [], None


def extract_pages(file_path: str) -> list[tuple[int | None, str]]:
    """ファイルから (page_number, text) のリストを抽出する。"""
    ext = os.path.splitext(file_path)[1].lower()

    if ext in TEXT_EXTENSIONS:
        with open(file_path, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("shift_jis", errors="replace")
        return [(None, text)]

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            print("WARNING: pypdf is not installed. Skipping PDF files.", file=sys.stderr)
            return []
        reader = PdfReader(file_path)
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((i, text))
        return pages

    return []


def ingest(database_url: str, source_directory: str):
    api_key = os.environ.get("SAKURA_AI_API_KEY")
    if not api_key:
        print("ERROR: SAKURA_AI_API_KEY environment variable must be set.", file=sys.stderr)
        sys.exit(1)

    base_url = os.environ.get("SAKURA_AI_BASE_URL", DEFAULT_BASE_URL)
    model_id = os.environ.get("EMBEDDING_MODEL_ID", DEFAULT_EMBEDDING_MODEL_ID)
    passage_prefix = os.environ.get("EMBEDDING_PASSAGE_PREFIX", "passage: ")
    chunk_size = int(os.environ.get("CHUNK_SIZE", "1000"))
    chunk_overlap = int(os.environ.get("CHUNK_OVERLAP", "200"))
    batch_size = int(os.environ.get("EMBEDDING_BATCH_SIZE", "64"))

    client = OpenAI(base_url=base_url, api_key=api_key)

    # 対象ファイルを列挙
    target_files = []
    for root_dir, _, files in os.walk(source_directory):
        for name in files:
            if name.endswith(".metadata.json"):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in TEXT_EXTENSIONS or ext == ".pdf":
                target_files.append(os.path.join(root_dir, name))

    if not target_files:
        print("INFO: No target files found.", file=sys.stderr)
        return

    print(f"INFO: Found {len(target_files)} files to ingest.", file=sys.stderr)

    # チャンク生成
    rows = []  # (file_name, url, page_number, chunk_index, tags, content)
    for file_path in target_files:
        file_name = os.path.relpath(file_path, source_directory)
        tags, url = load_metadata(file_path)
        for page_number, text in extract_pages(file_path):
            for chunk_index, chunk in enumerate(chunk_text(text, chunk_size, chunk_overlap)):
                rows.append((file_name, url, page_number, chunk_index, tags, chunk))

    print(f"INFO: Generated {len(rows)} chunks.", file=sys.stderr)
    if not rows:
        return

    with psycopg.connect(database_url) as conn:
        # スキーマ適用（存在すれば何もしない）
        schema_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")
        with open(schema_path, encoding="utf-8") as f:
            conn.execute(f.read())

        # 同一ファイルの既存チャンクを削除してから投入（再取り込みに対応）
        file_names = sorted({r[0] for r in rows})
        conn.execute("DELETE FROM rag_chunks WHERE file_name = ANY(%s)", (file_names,))

        for i in tqdm(range(0, len(rows), batch_size), desc="Embedding batches"):
            batch = rows[i : i + batch_size]
            inputs = [f"{passage_prefix}{content}" for *_, content in batch]
            response = client.embeddings.create(model=model_id, input=inputs)
            sorted_data = sorted(response.data, key=lambda d: d.index)

            with conn.cursor() as cur:
                for (file_name, url, page_number, chunk_index, tags, content), item in zip(
                    batch, sorted_data
                ):
                    cur.execute(
                        """
                        INSERT INTO rag_chunks
                            (file_name, url, page_number, chunk_index, tags, content, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
                        """,
                        (
                            file_name,
                            url,
                            page_number,
                            chunk_index,
                            tags,
                            content,
                            to_vector_literal(item.embedding),
                        ),
                    )
        conn.commit()

    print(f"INFO: Ingested {len(rows)} chunks from {len(target_files)} files.", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(
            "Usage: DATABASE_URL=postgresql://... python3 ingest.py <source_directory>",
            file=sys.stderr,
        )
        sys.exit(1)

    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        print("ERROR: DATABASE_URL environment variable must be set.", file=sys.stderr)
        sys.exit(1)

    ingest(database_url, sys.argv[1])
