"""Environment-backed application settings."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings, sourced from INFERPILOT_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="INFERPILOT_", env_file=".env", extra="ignore")

    app_name: str = "InferPilot-AI"
    log_level: str = "INFO"
    default_policy: str = Field(default="balanced", pattern="^(balanced|cost|quality|latency)$")
    max_request_tokens: int = Field(default=8192, ge=1)
    telemetry_db_path: str = "./inferpilot.db"
    max_retries: int = Field(default=2, ge=0, le=5)
    retry_base_delay_seconds: float = Field(default=0.2, ge=0, le=30)
    request_timeout_seconds: float = Field(default=60, gt=0, le=600)
    default_budget_usd: float | None = Field(default=None, ge=0)
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_models: str = ""
    gemini_api_key: str | None = None
    gemini_models: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_models: str = ""
    pricing_json: str = "{}"
    enable_learned_routing: bool = False
    learned_artifact_path: str = "./data/models/models.joblib"


@lru_cache
def get_settings() -> Settings:
    return Settings()
