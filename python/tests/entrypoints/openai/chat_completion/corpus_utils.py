# Copyright 2026 Tencent Inc.  All rights reserved.

from openaiapi.openai_protocol import ChatCompletionRequest
from tool_use.badcases.builders import build_request
from tool_use.badcases.cases import BAD_CASES_BY_ID


def make_corpus_request(case_id: str) -> ChatCompletionRequest:
    """Replay a sanitized corpus shape through the non-streaming serving path."""
    return ChatCompletionRequest.model_validate(
        build_request(
            BAD_CASES_BY_ID[case_id],
            stream=False,
            drop_stream_options=True,
        )
    )
