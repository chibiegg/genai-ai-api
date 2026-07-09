"""さくらのAI Engine（OpenAI 互換 API）のクライアント。

Bedrock Converse API（converse_helper.py）の代替。
TOML 設定の推論パラメータ（Converse 命名）を OpenAI 互換パラメータに変換して呼び出す。
"""

import logging
import os
import re
import threading
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.ai.sakura.ad.jp/v1"
DEFAULT_EMBEDDING_MODEL_ID = "multilingual-e5-large"

# Qwen3 等の thinking モデルが出力する思考ブロックを除去するパターン
_THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

_client = None
_client_lock = threading.Lock()


def strip_thinking(text: str) -> str:
    """レスポンステキストから <think>...</think> ブロックを除去する。"""
    if not text:
        return ""
    return _THINK_BLOCK_PATTERN.sub("", text).strip()


def get_client() -> OpenAI:
    """OpenAI 互換クライアントのシングルトンを返す。"""
    global _client
    with _client_lock:
        if _client is None:
            api_key = os.environ.get("SAKURA_AI_API_KEY") or os.environ.get("SAKURA_AI_ENGINE_TOKEN")
            if not api_key:
                raise ValueError("SAKURA_AI_API_KEY environment variable must be set.")
            base_url = os.environ.get("SAKURA_AI_BASE_URL") or os.environ.get(
                "SAKURA_AI_ENGINE_BASE_URL", DEFAULT_BASE_URL
            )
            _client = OpenAI(base_url=base_url, api_key=api_key)
        return _client


def _to_openai_params(inference_config: dict[str, Any]) -> dict[str, Any]:
    """Converse 命名の推論設定を OpenAI 互換パラメータに変換する。"""
    params = {}
    if "maxTokens" in inference_config:
        params["max_tokens"] = inference_config["maxTokens"]
    if "temperature" in inference_config:
        params["temperature"] = inference_config["temperature"]
    if "topP" in inference_config:
        params["top_p"] = inference_config["topP"]
    if "stopSequences" in inference_config:
        params["stop"] = inference_config["stopSequences"]
    return params


def invoke_chat(
    model_id: str,
    user_message_text: str,
    inference_config: dict[str, Any],
    file_content_blocks: list[dict[str, Any]] | None = None,
    system_prompt: str | None = None,
) -> tuple[str, Any]:
    """Chat Completions を呼び出して応答テキストと usage を取得する。

    invoke_converse_simple / invoke_converse_with_system の代替。

    Args:
        model_id: 使用するモデルのID
        user_message_text: ユーザーメッセージのテキスト（システムプロンプト込みの場合あり）
        inference_config: 推論設定（TOML の Converse 命名のまま渡す）
        file_content_blocks: 添付ファイルのコンテンツブロック（file_handler.py から取得）
        system_prompt: システムプロンプト (オプション)

    Returns:
        (応答テキスト, レスポンスオブジェクト)
        レスポンスは usage_tracker.add_usage() にそのまま渡せる。
    """
    client = get_client()

    # ユーザーメッセージを構築（添付テキストは本文に連結、画像は content parts へ）
    text_parts = [user_message_text]
    image_parts: list[dict[str, Any]] = []
    for block in file_content_blocks or []:
        if "text" in block:
            text_parts.append(block["text"])
        elif "image_url" in block:
            image_parts.append({"type": "image_url", "image_url": block["image_url"]})

    if image_parts:
        user_content: Any = [{"type": "text", "text": "\n\n".join(text_parts)}, *image_parts]
    else:
        user_content = "\n\n".join(text_parts)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_content})

    logger.debug(f"Invoking chat completions with model: {model_id}")
    response = client.chat.completions.create(
        model=model_id,
        messages=messages,
        **_to_openai_params(inference_config),
    )

    content = response.choices[0].message.content or ""
    response_text = strip_thinking(content)
    logger.debug(f"Received response from model (length: {len(response_text)})")

    return response_text, response


def embed(texts: list[str], *, kind: str = "query") -> list[list[float]]:
    """Embedding API でテキストのベクトルを取得する。

    kind:
        "query"   — 検索クエリ側（EMBEDDING_QUERY_PREFIX を付与、既定 "query: "）
        "passage" — 文書側（EMBEDDING_PASSAGE_PREFIX を付与、既定 "passage: "）
    """
    if not texts:
        return []

    client = get_client()
    model_id = os.environ.get("EMBEDDING_MODEL_ID", DEFAULT_EMBEDDING_MODEL_ID)
    if kind == "query":
        prefix = os.environ.get("EMBEDDING_QUERY_PREFIX", "query: ")
    else:
        prefix = os.environ.get("EMBEDDING_PASSAGE_PREFIX", "passage: ")

    response = client.embeddings.create(model=model_id, input=[f"{prefix}{t}" for t in texts])
    sorted_data = sorted(response.data, key=lambda d: d.index)
    return [d.embedding for d in sorted_data]
