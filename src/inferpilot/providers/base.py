"""Provider interfaces."""

from abc import ABC, abstractmethod

from inferpilot.models import ChatCompletionResponse, ChatMessage, ModelCapability


class InferenceProvider(ABC):
    """Stable provider contract for Gemini, OpenAI-compatible, and Ollama adapters."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def capabilities(self) -> list[ModelCapability]: ...

    @abstractmethod
    def complete(
        self, model: str, messages: list[ChatMessage], max_output_tokens: int
    ) -> ChatCompletionResponse: ...
