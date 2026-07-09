import logging
import re
from datetime import datetime, timedelta, timezone

from config import AppConfig
from openai import OpenAI

logger = logging.getLogger(__name__)

_JST = timezone(timedelta(hours=9))

# Qwen3 等の thinking モデルが出力する思考ブロックを除去するパターン
_THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _append_datetime_to_instruction(instruction: str) -> str:
    """system_instruction の末尾に現在の日時（JST）を付与する。"""
    now = datetime.now(_JST).strftime("%Y-%m-%d %H:%M JST")
    return f"{instruction}\n\n現在の日時: {now}"


def strip_thinking(text: str) -> str:
    """レスポンステキストから <think>...</think> ブロックを除去する。

    thinking モデルは本文の前に思考過程を出力する場合があるため、
    利用者向け出力には必ずこの関数を通す。
    """
    if not text:
        return ""
    return _THINK_BLOCK_PATTERN.sub("", text).strip()


class LLMClient:
    """さくらのAI Engine（OpenAI 互換 API）のクライアント。"""

    def __init__(self, config: AppConfig):
        self.config = config
        self.client = OpenAI(base_url=config.base_url, api_key=config.api_key)

    def generate(
        self,
        input_text: str,
        *,
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        top_p: float | None = None,
        usage_tracker=None,
    ) -> str:
        """Chat Completions でテキストを生成し、本文（thinking 除去済み）を返す。"""
        model = model or self.config.model_id
        system = system_instruction or self.config.system_instruction
        system = _append_datetime_to_instruction(system)

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": input_text},
        ]

        logger.info(f"Generating content with model: {model}")
        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=self.config.temperature if temperature is None else temperature,
            max_tokens=max_output_tokens or self.config.max_output_tokens,
            top_p=self.config.top_p if top_p is None else top_p,
        )
        logger.info("Successfully generated content.")

        if usage_tracker is not None:
            usage_tracker.add_usage(response)

        content = response.choices[0].message.content or ""
        return strip_thinking(content)

    def embed(self, texts: list[str], *, kind: str = "query") -> list[list[float]]:
        """Embedding API でテキストのベクトルを取得する。

        kind:
            "query"   — 検索クエリ側（embedding_query_prefix を付与）
            "passage" — 文書側（embedding_passage_prefix を付与）
        """
        if not texts:
            return []

        prefix = (
            self.config.embedding_query_prefix
            if kind == "query"
            else self.config.embedding_passage_prefix
        )
        inputs = [f"{prefix}{t}" for t in texts]

        response = self.client.embeddings.create(
            model=self.config.embedding_model_id,
            input=inputs,
        )
        # index 順にソートして返す（API が順序を保証しない場合に備える）
        sorted_data = sorted(response.data, key=lambda d: d.index)
        return [d.embedding for d in sorted_data]
