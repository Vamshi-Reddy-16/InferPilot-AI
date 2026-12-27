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


@lru_cache
def get_settings() -> Settings:
    return Settings()
