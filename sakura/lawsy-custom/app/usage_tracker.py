from collections import defaultdict
from typing import Any

from schemas import EstimatedCostInfo

# ---- Pricing Information ----
# さくらのAI Engine の課金体系に合わせて単価を設定する場合はここに追記する。
# キーはレスポンスの model 名、値は 1M トークンあたりの単価。
# 空の場合、usageMetadata に estimatedCostInfo は含まれない（トークン数のみ返す）。
MODEL_PRICING: dict[str, dict[str, Any]] = {}

KEY_REQUEST_COUNT = "requestCount"
KEY_TOKENS = "tokens"
KEY_MODEL_VERSION = "modelVersion"
KEY_ESTIMATED_COST_INFO = "estimatedCostInfo"


class UsageTracker:
    """
    生成AIの利用状況を追跡し、サマリーを生成するヘルパークラス。

    OpenAI 互換レスポンス（chat.completions / embeddings）の usage を集計し、
    源内Web の usageMetadata フォーマット（Gemini 互換のキー名）で出力する。
    """

    def __init__(self):
        # (model, {promptTokenCount, candidatesTokenCount, totalTokenCount}) を格納
        self.usages: list[tuple[str, dict[str, int]]] = []

    def add_usage(self, response):
        """OpenAI 互換レスポンスから model と usage を抽出してリストに蓄積する。"""
        usage = getattr(response, "usage", None)
        model = getattr(response, "model", None) or "unknown"
        if usage is None:
            return

        tokens = {}
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        total_tokens = getattr(usage, "total_tokens", None)
        if prompt_tokens is not None:
            tokens["promptTokenCount"] = prompt_tokens
        if completion_tokens is not None:
            tokens["candidatesTokenCount"] = completion_tokens
        if total_tokens is not None:
            tokens["totalTokenCount"] = total_tokens

        if tokens:
            self.usages.append((model, tokens))

    def _calculate_estimated_cost(
        self, model_version: str, aggregated_tokens: dict[str, int]
    ) -> EstimatedCostInfo | None:
        pricing = MODEL_PRICING.get(model_version)
        if not pricing:
            return None

        unit = pricing.get("pricing_unit", 1_000_000)
        input_price = pricing.get("input_unit_price", 0.0)
        output_price = pricing.get("output_unit_price", 0.0)
        currency = pricing.get("currency", "JPY")

        input_tokens = aggregated_tokens.get("promptTokenCount", 0)
        output_tokens = aggregated_tokens.get("candidatesTokenCount", 0)
        total_cost = (input_tokens / unit) * input_price + (output_tokens / unit) * output_price

        return EstimatedCostInfo(
            estimatedCost=total_cost,
            currency=currency,
            inputTokens=input_tokens,
            outputTokens=output_tokens,
        )

    def get_usage_summary(self) -> list[dict[str, Any]]:
        """蓄積された全利用情報から、モデルごとに集計されたサマリーを生成する。"""
        summary_data = defaultdict(lambda: {KEY_REQUEST_COUNT: 0, KEY_TOKENS: defaultdict(int)})

        for model_version, tokens in self.usages:
            summary_data[model_version][KEY_REQUEST_COUNT] += 1
            for key, value in tokens.items():
                summary_data[model_version][KEY_TOKENS][key] += value

        output_summary = []
        for model_version, data in summary_data.items():
            tokens_dict = dict(data[KEY_TOKENS])
            estimated_cost_info = self._calculate_estimated_cost(model_version, tokens_dict)

            summary_entry = {
                KEY_MODEL_VERSION: model_version,
                KEY_REQUEST_COUNT: data[KEY_REQUEST_COUNT],
                KEY_TOKENS: tokens_dict,
            }
            if estimated_cost_info:
                summary_entry[KEY_ESTIMATED_COST_INFO] = estimated_cost_info.model_dump()

            output_summary.append(summary_entry)

        return output_summary
