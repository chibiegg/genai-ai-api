import os
from dataclasses import dataclass

# Environment variable keys
LOG_LEVEL = "LOG_LEVEL"
SAKURA_AI_BASE_URL = "SAKURA_AI_BASE_URL"
SAKURA_AI_API_KEY = "SAKURA_AI_API_KEY"
MODEL_ID = "MODEL_ID"
LIGHT_MODEL_ID = "LIGHT_MODEL_ID"
EMBEDDING_MODEL_ID = "EMBEDDING_MODEL_ID"
EMBEDDING_QUERY_PREFIX = "EMBEDDING_QUERY_PREFIX"
EMBEDDING_PASSAGE_PREFIX = "EMBEDDING_PASSAGE_PREFIX"
DATABASE_URL = "DATABASE_URL"
BRAVE_API_KEY = "BRAVE_API_KEY"
BRAVE_SEARCH_COUNT = "BRAVE_SEARCH_COUNT"
API_KEY = "API_KEY"

# Generation config environment variable keys
GENERATION_TEMPERATURE = "GENERATION_TEMPERATURE"
GENERATION_TOP_P = "GENERATION_TOP_P"
GENERATION_SYSTEM_INSTRUCTION = "GENERATION_SYSTEM_INSTRUCTION"

# Default values
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_BASE_URL = "https://api.ai.sakura.ad.jp/v1"
DEFAULT_MODEL_ID = "preview/Kimi-K2.6"
DEFAULT_LIGHT_MODEL_ID = "preview/Qwen3.6-35B-A3B"
DEFAULT_EMBEDDING_MODEL_ID = "multilingual-e5-large"
DEFAULT_DATABASE_URL = "postgresql://lawsy:lawsy@localhost:5432/lawsy"

_DEFAULT_SYSTEM_INSTRUCTION = (
    "You are a friendly and helpful assistant. "
    "Ensure answers are complete unless the user requests brevity. "
    "When generating code, include explanations."
)


@dataclass
class AppConfig:
    """さくらのAI Engine 構成のアプリケーション設定。"""

    log_level: str
    base_url: str
    api_key: str
    model_id: str
    light_model_id: str
    embedding_model_id: str
    embedding_query_prefix: str
    embedding_passage_prefix: str
    database_url: str
    brave_api_key: str
    brave_search_count: int
    temperature: float
    max_output_tokens: int
    top_p: float
    system_instruction: str
    service_api_key: str | None


def get_env_param(name: str, default, converter):
    """Helper to get and convert an environment variable."""
    try:
        value = os.environ.get(name)
        return converter(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def load_config() -> AppConfig:
    """Loads configuration from environment variables."""
    api_key = os.environ.get(SAKURA_AI_API_KEY) or os.environ.get("SAKURA_AI_ENGINE_TOKEN")
    if not api_key:
        raise ValueError("SAKURA_AI_API_KEY environment variable must be set.")

    brave_api_key = os.environ.get(BRAVE_API_KEY) or os.environ.get("BRAVE_SEARCH_API_KEY")
    if not brave_api_key:
        raise ValueError("BRAVE_API_KEY environment variable must be set.")

    return AppConfig(
        log_level=get_env_param(LOG_LEVEL, DEFAULT_LOG_LEVEL, str).upper(),
        base_url=os.environ.get(SAKURA_AI_BASE_URL)
        or os.environ.get("SAKURA_AI_ENGINE_BASE_URL", DEFAULT_BASE_URL),
        api_key=api_key,
        model_id=os.environ.get(MODEL_ID, DEFAULT_MODEL_ID),
        light_model_id=os.environ.get(LIGHT_MODEL_ID, DEFAULT_LIGHT_MODEL_ID),
        embedding_model_id=os.environ.get(EMBEDDING_MODEL_ID, DEFAULT_EMBEDDING_MODEL_ID),
        # multilingual-e5 系はクエリ/文書に prefix が必須。別モデルでは空文字を設定する。
        embedding_query_prefix=os.environ.get(EMBEDDING_QUERY_PREFIX, "query: "),
        embedding_passage_prefix=os.environ.get(EMBEDDING_PASSAGE_PREFIX, "passage: "),
        database_url=os.environ.get(DATABASE_URL, DEFAULT_DATABASE_URL),
        brave_api_key=brave_api_key,
        brave_search_count=get_env_param(BRAVE_SEARCH_COUNT, 8, int),
        temperature=get_env_param(GENERATION_TEMPERATURE, 0.5, float),
        max_output_tokens=4098,
        top_p=get_env_param(GENERATION_TOP_P, 1.0, float),
        system_instruction=get_env_param(
            GENERATION_SYSTEM_INSTRUCTION,
            _DEFAULT_SYSTEM_INSTRUCTION,
            str,
        ),
        service_api_key=os.environ.get(API_KEY),
    )
