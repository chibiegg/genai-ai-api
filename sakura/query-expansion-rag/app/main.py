import logging
import os
import sys
import uuid

from flask import Flask, jsonify, request

from answer_generation import generate_answer
from config_manager import ConfigManager
from file_handler import FileValidationError, process_files, truncate_files_for_logging
from query_expansion import expand_query
from reference_generation import generate_reference
from retrieval import invoke_retrieves
from usage_tracker import UsageTracker
from utils import handleException

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    stream=sys.stdout,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)


def get_response_footer():
    """アプリケーション設定からレスポンスフッターを取得する関数"""
    # 環境変数からAPP_NAMEを取得
    app_name = os.environ.get("APP_NAME", "")
    response_footer = ""

    # アプリ設定が存在する場合はアプリ設定からレスポンスフッターを取得
    if app_name:
        try:
            # ConfigManagerを使用してアプリ設定を読み込む
            # どのタイプの設定でも共通項目は同じなので、answer_generationを指定
            config = ConfigManager("answer_generation")

            # アプリ設定からレスポンスフッターを取得
            if config.app_config and "responseFooter" in config.app_config:
                response_footer = config.app_config["responseFooter"]
                logger.debug(f"Response footer loaded from app config: {response_footer[:30]}...")
            else:
                logger.warning(f"Response footer not found in app config for {app_name}")
        except Exception as e:
            logger.error(f"Error loading response footer from app config: {str(e)}")

    # 取得できなかった場合はデフォルト値を使用
    if not response_footer:
        response_footer = "※ この回答は生成AIにより作成されています。"
        logger.debug("Using default response footer")

    return response_footer


def parse_input(body):
    inputs = body.get("inputs", {})

    # ログ出力用にファイル内容をトランケート
    truncated_inputs = truncate_files_for_logging(inputs)
    logger.debug(f"Inputs received: {truncated_inputs}")

    # ユーザーの質問を取得
    user_question = inputs.get("question", "")
    if not user_question:
        raise ValueError("question is required")
    logger.debug(f"User question: {user_question}")

    # 添付ファイルの処理
    files_input = inputs.get("files", [])
    file_content_blocks = []
    if files_input:
        try:
            file_content_blocks = process_files(files_input)
            logger.info(f"Processed {len(file_content_blocks)} file attachments")
        except FileValidationError as e:
            logger.error(f"File validation error: {str(e)}")
            raise ValueError(f"File validation error: {str(e)}") from e

    # n_queriesのデフォルト値設定
    n_queries = inputs.get("n_queries", 3)
    if not isinstance(n_queries, int) or n_queries < 1:
        n_queries = 3
    logger.debug(f"n_queries: {n_queries}")

    # output_in_detailの取得
    output_in_detail = inputs.get("output_in_detail", False)
    logger.debug(f"output_in_detail: {output_in_detail}")

    # アプリ設定からレスポンスフッターを取得
    response_footer = get_response_footer()

    # システムプロンプトのオーバーライド（オプション）
    system_prompt_override = inputs.get("systemPromptForAnswerGeneration", None)
    if system_prompt_override:
        logger.info("Using custom system prompt from request body")

    # ユーザーが指定したタグを取得
    user_tag = inputs.get("tags", "")

    # バリデーション: 文字列であることを確認
    if user_tag and not isinstance(user_tag, str):
        raise ValueError("tags must be a string")

    # 文字列をトリミング
    user_tag = user_tag.strip() if user_tag else ""
    logger.debug(f"User specified tag: {user_tag}")

    return (
        user_question,
        n_queries,
        output_in_detail,
        response_footer,
        file_content_blocks,
        system_prompt_override,
        user_tag,
    )


def generate_metadata_filters(tag: str) -> list[str] | None:
    """タグ文字列（カンマ区切り）をタグリストに変換する（OR条件で検索に適用される）"""
    if not tag:
        return None

    tags = [t.strip() for t in tag.split(",") if t.strip()]
    return tags or None


def _json_response(data, status_code):
    headers = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Headers": "Content-Type,x-api-key",
        "Access-Control-Allow-Methods": "POST,OPTIONS",
    }
    return jsonify(data), status_code, headers


@app.route("/healthz", methods=["GET"])
def healthz():
    return jsonify({"status": "ok"}), 200


@app.route("/", methods=["POST", "OPTIONS"])
@app.route("/invoke", methods=["POST", "OPTIONS"])
def handler():
    if request.method == "OPTIONS":
        return _json_response({}, 204)

    # API キー認証（API_KEY 環境変数が設定されている場合のみ検証）
    service_api_key = os.environ.get("API_KEY")
    if service_api_key:
        provided_key = request.headers.get("x-api-key")
        if provided_key != service_api_key:
            return _json_response({"error": "Unauthorized"}, 401)

    request_id = uuid.uuid4()
    try:
        # リクエスト開始をログに記録
        logger.info(f"Request started: request_id={request_id}")

        # Usage trackerを初期化
        usage_tracker = UsageTracker()

        body = request.get_json(silent=True) or {}

        (
            user_question,
            n_queries,
            output_in_detail,
            response_footer,
            file_content_blocks,
            system_prompt_override,
            user_tag,
        ) = parse_input(body)

        # メタデータフィルタの生成
        metadata_filters = generate_metadata_filters(user_tag)
        logger.debug(f"Generated metadata filters: {metadata_filters}")

        # 添付ファイルが存在する場合はログに記録
        if file_content_blocks:
            logger.info(f"Processing request with {len(file_content_blocks)} file attachments")

        # クエリ拡張を実行（添付ファイルとusage_trackerを渡す）
        queries = expand_query(user_question, n_queries, file_content_blocks, usage_tracker)
        logger.debug(f"Expanded Queries: {queries}")

        # pgvector からの検索とLLMによる関連度評価を並列処理で実行
        logger.info("Retrieve and relevance rating started")
        kb_responses_and_ratings = invoke_retrieves(user_question, queries, usage_tracker, metadata_filters)
        logger.debug(f"kb_responses_and_ratings: {kb_responses_and_ratings}")

        # 収集した関連情報をcontextとして付与し回答を生成（添付ファイルとusage_trackerを渡す）
        logger.info("Answer generation started")
        answer_str = generate_answer(
            user_question,
            output_in_detail,
            kb_responses_and_ratings,
            file_content_blocks,
            system_prompt_override,
            usage_tracker,
        )

        # 引用セクションを追加
        reference_str = generate_reference(kb_responses_and_ratings)
        answer = answer_str + "\n\n" + response_footer + "\n\n" + reference_str
        logger.debug(f"Generated answer: {answer}")

        # usageMetadataを取得
        usage_metadata = usage_tracker.get_usage_summary()
        logger.debug(f"Usage metadata: {usage_metadata}")

        # リクエスト完了をログに記録
        logger.info(f"Request completed successfully: request_id={request_id}")

        return _json_response({"outputs": answer, "usageMetadata": usage_metadata}, 200)

    except ValueError as e:
        # バリデーションエラー
        logger.error(f"Request failed with validation error: request_id={request_id}, error={str(e)}")
        return _json_response({"error": f"Invalid request: {str(e)}"}, 400)
    except Exception as e:
        handleException(e, logger)
        logger.error(f"Request failed with internal error: request_id={request_id}")
        return _json_response({"error": "Internal server error"}, 500)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
