"""The Kimi-K3 shape of /v1/chat/completions responses (wire metadata & hooks)."""

from __future__ import annotations

from typing import Any, Optional

from openaiapi.openai_protocol import ChatCompletionRequest, ErrorResponse

GENERATION_STUB_TOKENS = 3


def _wants_internal_content(request: ChatCompletionRequest) -> bool:
    return bool(
        request.stream
        and request.stream_options
        and getattr(request.stream_options, "include_internal_content", False)
    )


class KimiK3ChatWire:
    def __init__(self, *, tokenizer: Any):
        self._tokenizer = tokenizer

    def internal_content_error(self, request: ChatCompletionRequest) -> Optional[str]:
        if _wants_internal_content(request):
            has_byte_decoder = (
                getattr(self._tokenizer, "decoder", None) is not None
                or getattr(self._tokenizer, "_tokenizer", None) is not None
            )
            if not has_byte_decoder:
                return (
                    "stream_options.include_internal_content needs a tokenizer with a "
                    "tiktoken byte decoder, which this server does not have."
                )
        return None

    def error_body(self, error: ErrorResponse) -> dict[str, Any]:
        return {"error": error.model_dump()}
