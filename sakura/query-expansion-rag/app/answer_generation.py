import logging
from typing import Any

import llm_client
from config_manager import ConfigManager
from retrieval import KBResponse
from utils import replacePlaceholders

logger = logging.getLogger(__name__)


def generate_answer(
    user_question: str,
    output_in_detail: bool,
    kb_response: KBResponse,
    file_content_blocks: list[dict[str, Any]] | None = None,
    system_prompt_override: str | None = None,
    usage_tracker=None,
) -> str:
    citations_texts = [citation.text for citation in kb_response.citations]
    logger.debug(f"Answer generation, citations texts: {citations_texts}")

    # 設定タイプを決定
    config_type = "answer_generation_detail" if output_in_detail else "answer_generation"

    # 設定マネージャーを初期化
    config = ConfigManager(config_type)

    # システムプロンプト取得（優先順位: リクエストBody > アプリ設定 > デフォルト設定）
    if system_prompt_override:
        system_prompt = system_prompt_override
        logger.info(f"Using system prompt from request body for {config_type}")
    else:
        system_prompt = config.get_system_prompt()
        if not system_prompt:
            logger.warning(f"No system prompt found for {config_type}, using default")
            system_prompt = "Please answer the question based on the provided context."

    # プロンプトにプレースホルダを適用
    placeholder_replaced_prompt = replacePlaceholders(
        system_prompt,
        {
            "question": user_question,
            "context": "\n".join(citations_texts),
        },
    )

    # モデルID取得
    model_id = config.get_model_id()
    logger.debug(f"Using model: {model_id}")

    # 推論設定取得
    inference_config = config.get_inference_config()
    logger.debug(f"Inference config: {inference_config}")

    # 添付ファイルがある場合はログに記録
    if file_content_blocks:
        logger.info(f"Answer generation with {len(file_content_blocks)} file attachments")

    # モデル呼び出し
    answer_text, response = llm_client.invoke_chat(
        model_id=model_id,
        user_message_text=placeholder_replaced_prompt,
        inference_config=inference_config,
        file_content_blocks=file_content_blocks,
    )

    # usage_trackerが渡されていれば記録
    if usage_tracker is not None:
        usage_tracker.add_usage(response)

    logger.debug(f"Answer generation response: {answer_text[:200]}...")

    return answer_text
