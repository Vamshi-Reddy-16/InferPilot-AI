"""Validated domain models shared by routing, providers, and the API."""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=200_000)


class RouteConstraints(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_latency_ms: Optional[float] = Field(default=None, gt=0)
    max_cost_usd: Optional[float] = Field(default=None, ge=0)
    min_quality_score: Optional[float] = Field(default=None, ge=0, le=1)
    max_output_tokens: int = Field(default=512, ge=1, le=32_768)


class RouteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    messages: list[ChatMessage] = Field(min_length=1)
    policy: Optional[Literal["balanced", "cost", "quality", "latency"]] = None
    constraints: RouteConstraints = Field(default_factory=RouteConstraints)


class ModelCapability(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    context_window: int = Field(gt=0)
    input_cost_per_million: float = Field(ge=0)
    output_cost_per_million: float = Field(ge=0)
    quality_score: float = Field(ge=0, le=1)
    latency_ms: float = Field(gt=0)
    supported: bool = True


class RoutingTrace(BaseModel):
    step: str
    detail: str


class RouteCandidate(BaseModel):
    model_id: str
    provider: str
    estimated_cost_usd: float
    expected_quality_score: float
    estimated_latency_ms: float
    eligible: bool
    rejection_reasons: list[str] = Field(default_factory=list)


class RouteResponse(BaseModel):
    selected_model: Optional[str]
    selected_provider: Optional[str]
    input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: Optional[float]
    expected_quality_score: Optional[float]
    estimated_latency_ms: Optional[float]
    candidates: list[RouteCandidate]
    trace: list[RoutingTrace]
    rejection_reason: Optional[str] = None


class ChatCompletionRequest(RouteRequest):
    model: Optional[str] = None

    @field_validator("model")
    @classmethod
    def model_not_blank(cls, value: Optional[str]) -> Optional[str]:
        return value.strip() if value and value.strip() else None


class ChatCompletionResponse(BaseModel):
    id: str
    object_: Literal["chat.completion"] = Field(default="chat.completion", alias="object")
    model: str
    provider: str
    choices: list[dict[str, object]]
    usage: dict[str, int]
    mock_response: bool = True
