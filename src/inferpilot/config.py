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
    telemetry_backend: str = Field(default="sqlite", pattern="^(sqlite|postgres)$")
    telemetry_postgres_dsn: str | None = None
    api_key_store_path: str = "./data/api_keys.db"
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
    routing_mode: str = Field(default="deterministic", pattern="^(deterministic|adaptive)$")
    adaptive_cost_weight: float = Field(default=0.35, ge=0)
    adaptive_quality_weight: float = Field(default=0.40, ge=0)
    adaptive_latency_weight: float = Field(default=0.25, ge=0)
    adaptive_uncertainty_weight: float = Field(default=0.15, ge=0)
    adaptive_confidence_threshold: float = Field(default=0.55, ge=0, le=1)
    enable_exact_cache: bool = False
    cache_ttl_seconds: float = Field(default=300, gt=0)
    cache_capacity: int = Field(default=1000, gt=0)
    cache_backend: str = Field(default="memory", pattern="^(memory|redis)$")
    cache_redis_url: str | None = None
    enable_semantic_cache: bool = False
    semantic_cache_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    semantic_cache_threshold: float = Field(default=0.92, ge=0, le=1)
    semantic_cache_quality_floor: float = Field(default=0.8, ge=0, le=1)
    cache_admin_token: str | None = None
    enable_context_optimization: bool = False
    context_compression: bool = False
    api_auth_required: bool = False
    api_admin_bootstrap_token: str | None = None
    cors_allowed_origins: str = ""
    requests_per_minute: int = Field(default=120, gt=0)
    rate_limit_redis_url: str | None = None
    max_concurrent_requests: int = Field(default=32, gt=0)
    circuit_failure_threshold: int = Field(default=3, gt=0)
    circuit_recovery_seconds: float = Field(default=30, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
