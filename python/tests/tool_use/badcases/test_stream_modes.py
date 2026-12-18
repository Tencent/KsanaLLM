# Copyright 2026 Tencent Inc.  All rights reserved.

"""流式与非流式模式双向回放 (Stream Modes Replay) Badcase 校验。

验证所有 Badcase 根据其 `stream_policy` 在流式 (stream=True) 与非流式 (stream=False)
双向重放下的协议合法性，以及 stream_options 在非流式下的冲突拦截。
"""

import pytest
from pydantic import ValidationError

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.request_converter import RequestConverter

from .builders import build_request, replay_stream_modes
from .cases import BAD_CASES


pytestmark = pytest.mark.filterwarnings(
    "ignore:max_tokens is deprecated in favor of the max_completion_tokens field:DeprecationWarning"
)


REPLAY_CASES = tuple(
    (case, stream)
    for case in BAD_CASES
    for stream in replay_stream_modes(case)
)


@pytest.mark.parametrize(
    "case,stream",
    REPLAY_CASES,
    ids=[
        f"{case.case_id}-{'stream' if stream else 'nonstream'}"
        for case, stream in REPLAY_CASES
    ],
)
def test_catalog_stream_mode_is_protocol_valid_or_has_known_sanitization(
    case, stream
):
    """【测试场景】：流式/非流式双模式重放与 stream_options 参数互斥校验。

    【背景与目的】：
    对于历史快照库中的每个 Case，根据其回放策略分别注入 `stream=True` 与 `stream=False`：
    1. 当在 `stream=False` 下重放带有 `stream_options` 的 Case 时，必须触发 `ValidationError("...stream=True...")` 拦截；
    2. 在去除不兼容参数后，请求校验通过并被 RequestConverter 转换为与重放模式一致的底层 stream 标志。
    """
    request_data = build_request(case, stream=stream)

    if not stream and case.stream_options:
        with pytest.raises(ValidationError, match="stream=True"):
            ChatCompletionRequest.model_validate(request_data)
        request_data = build_request(
            case, stream=stream, drop_stream_options=True
        )

    request = ChatCompletionRequest.model_validate(request_data)
    converted = RequestConverter().convert_chat_completion(request)

    assert converted["stream"] is stream
