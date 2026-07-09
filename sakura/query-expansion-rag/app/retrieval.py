"""pgvector 検索 + LLM 関連度評価。

Bedrock Knowledge Base の retrieve_and_generate + kb_retrieve_and_rating の代替。
元実装では KB のマネージド検索・生成の結果（生成テキスト＋出典）を評価対象としていたが、
本実装では pgvector から取得した文書チャンク（抜粋）を直接 LLM で関連度評価する。
"""

import logging
import os
import re
from dataclasses import dataclass, field
from queue import Queue
from threading import Thread

import llm_client
import psycopg
from config_manager import ConfigManager
from psycopg.rows import dict_row
from utils import convertToArray, handleException, replacePlaceholders

logger = logging.getLogger(__name__)

KB_NUM_RESULTS = int(os.environ.get("KB_NUM_RESULTS", "5"))

# 推論設定の読み込み
try:
    rating_config = ConfigManager("relevance_rating")
except Exception as e:
    logger.info("Error loading inference configurations:")
    handleException(e, logger)
    raise


# ---------------------------
# データモデル（kb_response_processor.py と同一インターフェース）
# ---------------------------


@dataclass
class Metadata:
    file_name: str | None = None
    url: str | None = None
    page_number: int | None = None


@dataclass
class Citation:
    text: str
    metadata: list[Metadata] = field(default_factory=list)
    relevance_rating: int = 0
    chunk_id: int | None = None


@dataclass
class KBResponse:
    citations: list[Citation] = field(default_factory=list)


def to_vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(repr(x) for x in embedding) + "]"


# ---------------------------
# pgvector 検索
# ---------------------------


def retrieve_chunks(
    query: str,
    num_results: int = KB_NUM_RESULTS,
    metadata_filters: list[str] | None = None,
) -> list[Citation]:
    """クエリの埋め込みベクトルで rag_chunks から近傍チャンクを取得する。

    Args:
        query: 検索クエリ
        num_results: 取得件数
        metadata_filters: タグのリスト（いずれかに一致するチャンクのみ取得 = OR条件）
    """
    database_url = os.environ.get("DATABASE_URL", "postgresql://qerag:qerag@localhost:5432/qerag")

    embedding = llm_client.embed([query], kind="query")[0]

    sql = """
        SELECT id, file_name, url, page_number, content
        FROM rag_chunks
        WHERE embedding IS NOT NULL
    """
    params: list = []
    if metadata_filters:
        sql += " AND tags && %s"
        params.append(metadata_filters)
    sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
    params.extend([to_vector_literal(embedding), num_results])

    with psycopg.connect(database_url, row_factory=dict_row) as conn:
        rows = conn.execute(sql, params).fetchall()

    citations = []
    for row in rows:
        citations.append(
            Citation(
                text=row["content"],
                metadata=[
                    Metadata(
                        file_name=row["file_name"],
                        url=row["url"],
                        page_number=row["page_number"],
                    )
                ],
                chunk_id=row["id"],
            )
        )
    logger.debug(f"Retrieved {len(citations)} chunks for query: {query[:60]}")
    return citations


# ---------------------------
# 関連度評価（元実装の map_rating を踏襲）
# ---------------------------


def map_rating(converse_resp_text: str, kb_response: KBResponse) -> KBResponse:
    try:
        if re.search(r"\[([^\]]+)\]", converse_resp_text):
            parsed_rating = convertToArray(converse_resp_text)

            # 抜粋番号が一致する応答があれば関連度の評価結果をセット
            for rating_result in parsed_rating:
                try:
                    # 最初のコロンだけで分割（maxsplit=1）
                    parts = rating_result.split(":", 1)
                    if len(parts) != 2:
                        logger.warning(f"Invalid rating format (missing colon): {rating_result}")
                        continue

                    citation_no, rating_str = parts

                    # 抜粋番号のパース
                    match = re.match(r"^抜粋(\d+)", citation_no.strip())
                    if not match:
                        logger.warning(f"Unexpected citation expression: {rating_result}")
                        continue

                    citation_index = int(match.group(1)) - 1

                    # 評価値から数字のみを抽出（堅牢化）
                    rating_match = re.search(r"\d+", rating_str.strip())
                    if not rating_match:
                        logger.warning(f"No numeric rating found in: {rating_str}")
                        continue

                    rating_value = int(rating_match.group())

                    # 評価値の範囲チェック（1-5の範囲を想定、範囲外はクリップ）
                    if not (1 <= rating_value <= 5):
                        logger.warning(f"Rating value out of range (1-5): {rating_value}")
                        rating_value = max(1, min(5, rating_value))

                    # 該当する引用が存在すればセット
                    if citation_index < len(kb_response.citations):
                        kb_response.citations[citation_index].relevance_rating = rating_value
                        logger.debug(f"Set rating {rating_value} for citation {citation_index + 1}")
                    else:
                        logger.warning(
                            f"Citation index {citation_index + 1} out of range (total: {len(kb_response.citations)})"
                        )

                except (ValueError, IndexError) as e:
                    logger.warning(f'Error parsing rating result "{rating_result}": {str(e)}')
                    continue
        else:
            logger.info(
                f'Relevance rating result does not contain expected array expression "[xxx, xxx]", {converse_resp_text}'
            )
    except Exception as e:
        logger.info(f'Unexpected error occurred when mapping relevance rating", {converse_resp_text}')
        handleException(e, logger)

    return kb_response


def retrieve_and_rating(
    user_question: str,
    query: str,
    result_queue: Queue,
    usage_tracker=None,
    metadata_filters: list[str] | None = None,
):
    """
    個別のクエリを処理する関数
    pgvector 検索でチャンクを取得し、LLM で関連度を評価する
    """
    try:
        citations = retrieve_chunks(query, KB_NUM_RESULTS, metadata_filters)
        kb_response = KBResponse(citations=citations)

        if not citations:
            result_queue.put(kb_response)
            return

        kb_response_texts = [f"抜粋{i + 1}: {c.text}" for i, c in enumerate(citations)]

        # プレースホルダをユーザーの質問及び抜粋で置き換え
        system_prompt = rating_config.get_system_prompt()
        if not system_prompt:
            raise ValueError("No system prompt found for relevance_rating configuration")

        placeholder_replaced_prompt = replacePlaceholders(
            system_prompt,
            {
                "question": user_question,
                "context": "\n".join(kb_response_texts),
            },
        )
        logger.debug(f"Prompt for relevance rating: {placeholder_replaced_prompt}")

        # 取得したチャンクがユーザーの質問とどれだけ関連があるか評価
        rating_text, response = llm_client.invoke_chat(
            model_id=rating_config.get_model_id(),
            user_message_text=placeholder_replaced_prompt,
            inference_config=rating_config.get_inference_config(),
        )
        logger.debug(f"Relevance rating response: {rating_text}")

        # usage_trackerが渡されていれば記録
        if usage_tracker is not None:
            usage_tracker.add_usage(response)

        kb_response = map_rating(rating_text, kb_response)

        result_queue.put(kb_response)

    except Exception as e:
        logger.info("Error in retrieve_and_rating for query")
        handleException(e, logger)
        result_queue.put(None)


def invoke_retrieves(
    user_question: str,
    queries: list[str],
    usage_tracker=None,
    metadata_filters: list[str] | None = None,
) -> KBResponse:
    """
    複数のクエリを並列で処理する関数

    Returns:
        集約された検索・評価結果
    """
    threads = []
    result_queue = Queue()

    for query in queries:
        thread = Thread(
            target=retrieve_and_rating,
            args=(user_question, query, result_queue, usage_tracker, metadata_filters),
        )
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

    # 並列で処理した検索と関連度評価の結果を収集
    aggregated_results = KBResponse()
    while not result_queue.empty():
        result = result_queue.get()
        if result:
            aggregated_results.citations.extend(result.citations)

    # 複数クエリで同一チャンクが取得された場合は、評価が最も高いものだけ残す
    best_by_chunk: dict = {}
    for citation in aggregated_results.citations:
        key = citation.chunk_id if citation.chunk_id is not None else citation.text
        current = best_by_chunk.get(key)
        if current is None or citation.relevance_rating > current.relevance_rating:
            best_by_chunk[key] = citation
    aggregated_results.citations = list(best_by_chunk.values())

    # 関連度が高い順に並び替え
    aggregated_results.citations = [
        item for item in sorted(aggregated_results.citations, key=lambda x: x.relevance_rating, reverse=True)
    ]

    # 設定ファイルから最大引用件数を取得し、上位n件のみに絞り込む
    # 優先順位: apps配下の個別アプリ定義 > relevance_rating.toml > デフォルト値(50)
    max_citations = rating_config.get_max_citations(default=50)
    if len(aggregated_results.citations) > max_citations:
        logger.info(
            f"Limiting citations from {len(aggregated_results.citations)} to top {max_citations} by relevance rating"
        )
        aggregated_results.citations = aggregated_results.citations[:max_citations]

    return aggregated_results
