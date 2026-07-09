"""PostgreSQL + pgvector を利用した多段階検索戦略の実装。

BigQuery 版（retrieval_bq.py）と同一のインターフェース・データモデルを提供する。
法令名の埋め込みベクトルで最近傍の法令を特定し、その法令の条文を取得する。
埋め込みはさくらのAI Engine の Embedding API（multilingual-e5-large 等）で計算する。
"""

import logging

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, HttpUrl

logger = logging.getLogger(__name__)

# ---------------------------
# データモデル (BigQuery 版と同一)
# ---------------------------


class LawCandidate(BaseModel):
    law_num: str
    law_title: str
    score: float


class ArticleWithSummary(BaseModel):
    law_num: str
    law_id: str
    law_title: str
    unique_anchor: str  # 一意キー
    anchor: str | None = None  # e-Govリンク用アンカー
    article_summary: str | None = None
    content: str | None = None  # 動的に選択されたコンテンツ（summary or content）
    is_summary_only: bool = False  # 100k文字超の法令のため summary のみ返却されたフラグ


class FullArticle(BaseModel):
    law_id: str
    title: str
    content: str
    unique_anchor: str  # 一意キー
    anchor: str | None = None  # e-Govリンク用アンカー
    url: HttpUrl | str


def to_vector_literal(embedding: list[float]) -> str:
    """埋め込みベクトルを pgvector のリテラル表現に変換する。"""
    return "[" + ",".join(repr(x) for x in embedding) + "]"


# ---------------------------
# PostgreSQL リトリーバー
# ---------------------------


class PostgresRetriever:
    def __init__(self, database_url: str, llm_client):
        """
        Args:
            database_url: PostgreSQL の接続文字列
            llm_client: LLMClient（embed() を埋め込み計算に使用）
        """
        self.database_url = database_url
        self.llm_client = llm_client
        logger.info("PostgresRetriever initialized.")

    def _connect(self):
        return psycopg.connect(self.database_url, row_factory=dict_row)

    def get_articles_by_nearest_law(self, law_names: list[str]) -> list[ArticleWithSummary]:
        """
        法令名候補それぞれから最近傍の法令を特定し、文字数に応じてsummaryまたはcontentを返す。
        各法令名に対して1つずつ最近傍法令を取得し、各法令について
        10万文字を超える場合はsummary、そうでなければcontentを返す。
        """
        if not law_names:
            return []

        try:
            embeddings = self.llm_client.embed(law_names, kind="query")
        except Exception as e:
            logger.error(f"法令名の埋め込み計算中にエラーが発生: {e}")
            return []

        try:
            with self._connect() as conn:
                # 各法令名の最近傍法令（top-1）を取得
                law_nums: list[str] = []
                seen: set[str] = set()
                for embedding in embeddings:
                    row = conn.execute(
                        """
                        SELECT law_num
                        FROM laws_master
                        WHERE law_title_embedding IS NOT NULL
                        ORDER BY law_title_embedding <=> %s::vector
                        LIMIT 1
                        """,
                        (to_vector_literal(embedding),),
                    ).fetchone()
                    if row and row["law_num"] not in seen:
                        seen.add(row["law_num"])
                        law_nums.append(row["law_num"])

                if not law_nums:
                    return []

                rows = conn.execute(
                    r"""
                    WITH law_content_size AS (
                        SELECT
                            law_num,
                            SUM(char_length(COALESCE(content, article_summary, ''))) > 100000
                                AS is_large_content
                        FROM laws_articles
                        WHERE law_num = ANY(%s)
                        GROUP BY law_num
                    )
                    SELECT
                        a.law_num,
                        a.law_id,
                        a.law_title,
                        a.unique_anchor,
                        a.anchor,
                        a.article_summary,
                        -- 10万文字を超える場合はsummary、そうでなければcontentを返す
                        CASE WHEN s.is_large_content
                             THEN a.article_summary
                             ELSE COALESCE(a.content, a.article_summary)
                        END AS content,
                        s.is_large_content AS is_summary_only
                    FROM laws_articles a
                    INNER JOIN law_content_size s ON a.law_num = s.law_num
                    ORDER BY a.law_num,
                             COALESCE((substring(a.unique_anchor FROM 'Article_(\d+)'))::int, 0),
                             a.unique_anchor
                    """,
                    (law_nums,),
                ).fetchall()

            return [ArticleWithSummary(**row) for row in rows]
        except Exception as e:
            logger.error(f"最近傍法令の条文概要取得中にエラーが発生: {e}")
            return []

    def get_full_articles(
        self, law_nums: list[str], unique_anchors: list[str]
    ) -> list[FullArticle]:
        """
        法令番号と一意なアンカーのリストを受け取り、条文の全文を取得する。
        """
        if not unique_anchors or not law_nums:
            return []

        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT
                        law_id,
                        law_title || ' ' || COALESCE(article_summary, '') AS title,
                        COALESCE(content, '') AS content,
                        unique_anchor,
                        anchor
                    FROM laws_articles
                    WHERE law_num = ANY(%s) AND unique_anchor = ANY(%s)
                    """,
                    (law_nums, unique_anchors),
                ).fetchall()

            full_articles = []
            for row in rows:
                try:
                    row_dict = dict(row)
                    law_id_base = (row_dict.get("law_id") or "").split("_")[0]
                    anchor = row_dict.get("anchor")
                    row_dict["url"] = (
                        f"https://laws.e-gov.go.jp/law/{law_id_base}#{anchor}"
                        if anchor
                        else f"https://laws.e-gov.go.jp/law/{law_id_base}"
                    )

                    # 必須フィールドのデフォルト値設定
                    if not row_dict.get("title"):
                        row_dict["title"] = f"法令 {row_dict.get('law_id', 'unknown')}"
                    if not row_dict.get("content"):
                        row_dict["content"] = "内容が取得できませんでした。"
                    if not row_dict.get("unique_anchor"):
                        row_dict["unique_anchor"] = f"anchor_{len(full_articles)}"

                    full_articles.append(FullArticle(**row_dict))
                except Exception as row_error:
                    logger.warning(f"条文の個別処理でエラー: {row_error}, row: {dict(row)}")
                    continue

            return full_articles
        except Exception as e:
            logger.error(f"条文全文の取得中にエラーが発生: {e}")
            return []
