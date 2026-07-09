# ---------------------------
# ライブラリ
# ---------------------------
import logging
import sys

from flask import Flask, jsonify, request

import config as config_module
from law_report_pipeline import generate_law_report
from llm_client import LLMClient
from retrieval_pg import PostgresRetriever
from schemas import ResponseBody

# ---------------------------
# 初期化
# ---------------------------

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)

app = Flask(__name__)

# グローバル変数と初期化
llm_client = None
app_config = None
pg_retriever = None

try:
    logger.info("アプリケーションの初期化を開始します...")

    # 設定オブジェクトの読み込み
    app_config = config_module.load_config()

    # さくらのAI Engine クライアント初期化
    llm_client = LLMClient(app_config)
    logger.info("LLM Client initialized successfully.")

    # PostgreSQL Retrieverの初期化
    pg_retriever = PostgresRetriever(app_config.database_url, llm_client)
    logger.info("PostgreSQL Retrieverが正常に初期化されました。")

    logger.info("アプリケーションの初期化が完了しました。")

except Exception as e:
    logger.critical(f"アプリケーションの初期化中に致命的なエラーが発生しました: {e}", exc_info=True)
    llm_client = None
    app_config = None
    pg_retriever = None


def create_json_response(data, status_code, headers=None):
    """源内Webに送信するためのレスポンスを生成する"""
    if headers is None:
        headers = {}

    # デフォルトのCORSヘッダーを設定
    cors_headers = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Headers": "Content-Type,x-api-key",
        "Access-Control-Allow-Methods": "POST,OPTIONS",
    }
    headers.update(cors_headers)

    return jsonify(data), status_code, headers


# ---------------------------
# エントリーポイント
# ---------------------------


@app.route("/healthz", methods=["GET"])
def healthz():
    if not llm_client or not app_config or not pg_retriever:
        return jsonify({"status": "error"}), 500
    return jsonify({"status": "ok"}), 200


@app.route("/", methods=["POST", "OPTIONS"])
def main():
    if not llm_client or not app_config:
        return create_json_response(
            {"error": "Internal Server Error: AI model not configured."}, 500
        )

    if request.method == "OPTIONS":
        return create_json_response({}, 204)

    # API キー認証（API_KEY 環境変数が設定されている場合のみ検証）
    if app_config.service_api_key:
        provided_key = request.headers.get("x-api-key")
        if provided_key != app_config.service_api_key:
            return create_json_response({"error": "Unauthorized"}, 401)

    try:
        payload = request.get_json(silent=True)
        if not payload:
            return create_json_response({"error": "Invalid JSON"}, 400)

        input_text = payload.get("inputs", {}).get("input_text")
        if not input_text:
            return create_json_response(
                {"error": 'Invalid payload. "inputs.input_text" is required.'}, 400
            )

        logger.info(f"処理開始: クエリ='{input_text}'")
        final_report_content, usage_summary = generate_law_report(
            input_text, llm_client, app_config, pg_retriever
        )

        # レスポンスボディを作成してusageMetadataを含める
        response_body = ResponseBody(outputs=final_report_content, usageMetadata=usage_summary)
        return create_json_response(response_body.model_dump(exclude_none=True), 200)

    except Exception as e:
        logger.error(f"エラー発生: {e!s}", exc_info=True)
        return create_json_response({"error": "Internal server error"}, 500)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
