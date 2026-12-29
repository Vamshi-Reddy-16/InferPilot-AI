"""Explicit, token-aware conversation context optimization."""

import re
from dataclasses import dataclass

from inferpilot.models import ChatMessage
from inferpilot.routing import estimate_input_tokens


@dataclass(frozen=True)
class ContextOptimization:
    messages: list[ChatMessage]
    original_tokens: int
    final_tokens: int
    removed_tokens: int
    duplicate_messages_removed: int
    compressed: bool

    def metadata(self) -> dict[str, int | bool]:
        return {
            "original_tokens": self.original_tokens,
            "final_tokens": self.final_tokens,
            "removed_tokens": self.removed_tokens,
            "duplicate_messages_removed": self.duplicate_messages_removed,
            "compressed": self.compressed,
        }


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _extractive_excerpt(content: str, target_tokens: int) -> str:
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", content) if part.strip()]
    if len(sentences) < 3:
        return content
    keep = max(2, target_tokens)
    excerpt = [sentences[0], sentences[-1]]
    while len(" ".join(excerpt).split()) // 4 > keep and len(excerpt) > 1:
        excerpt.pop()
    return " … ".join(excerpt)


def optimize_context(
    messages: list[ChatMessage],
    max_input_tokens: int,
    preserve_system: bool = True,
    compress: bool = False,
) -> ContextOptimization:
    """Remove only exact duplicate non-system messages, then optionally truncate oldest content.

    Compression is opt-in. System messages are always preserved, and metadata makes every
    reduction explicit to callers and telemetry.
    """
    original_tokens = sum(estimate_input_tokens(message.content) for message in messages)
    seen: set[tuple[str, str]] = set()
    deduped: list[ChatMessage] = []
    duplicates = 0
    for message in messages:
        marker = (message.role, _normalize(message.content))
        if message.role != "system" and marker in seen:
            duplicates += 1
            continue
        seen.add(marker)
        deduped.append(message)
    current_tokens = sum(estimate_input_tokens(message.content) for message in deduped)
    if not compress or current_tokens <= max_input_tokens:
        return ContextOptimization(
            deduped,
            original_tokens,
            current_tokens,
            original_tokens - current_tokens,
            duplicates,
            False,
        )
    output = list(deduped)
    for index in range(len(output) - 1, -1, -1):
        if current_tokens <= max_input_tokens:
            break
        if preserve_system and output[index].role == "system":
            continue
        message = output[index]
        excerpt = _extractive_excerpt(message.content, max(2, max_input_tokens // 4))
        if excerpt != message.content:
            output[index] = message.model_copy(update={"content": excerpt})
            current_tokens = sum(estimate_input_tokens(item.content) for item in output)
        else:
            current_tokens -= estimate_input_tokens(message.content)
            output.pop(index)
    final_tokens = sum(estimate_input_tokens(message.content) for message in output)
    return ContextOptimization(
        output, original_tokens, final_tokens, original_tokens - final_tokens, duplicates, True
    )
