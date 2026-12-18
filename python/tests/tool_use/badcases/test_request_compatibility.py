# Copyright 2026 Tencent Inc.  All rights reserved.

"""请求协议兼容性与底层转换器 (RequestConverter) 转换正确性测试。

验证线上记录的所有历史 Badcase 请求对象均能通过高版本 Pydantic 校验，
并由 RequestConverter 正确映射到底层引擎采样配置字典。
"""

import pytest

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.request_converter import RequestConverter

from .builders import build_request
from .cases import BAD_CASES


pytestmark = pytest.mark.filterwarnings(
    "ignore:max_tokens is deprecated in favor of the max_completion_tokens field:DeprecationWarning"
)


@pytest.mark.parametrize("case", BAD_CASES, ids=lambda case: case.case_id)
def test_recorded_badcase_request_validates_and_converts(case):
    """【测试场景】：全量 Badcase 样本的反序列化校验与底层引擎参数转换一致性。

    【背景与目的】：
    遍历 53 个线上 Badcase 构造请求，执行 `ChatCompletionRequest.model_validate`
    以及 `RequestConverter().convert_chat_completion` 转换。
    验证：
    1. 消息列表长度、工具声明数量与记录特征严格对齐；
    2. stream 布尔值与 extra 自定义键集合无损保留；
    3. `sampling_config` 中的 logprobs 与 max_new_tokens 正确映射；
    4. debug_mode 等特殊运行时字段按预期透传。
    """
    request_data = build_request(case)

    request = ChatCompletionRequest.model_validate(request_data)
    converted = RequestConverter().convert_chat_completion(request)

    assert len(request.messages) == len(case.roles)
    assert len(request.tools or []) == case.tool_count
    assert converted["stream"] is case.stream
    assert set(request.__pydantic_extra__ or {}) == set(case.extra_keys)

    expected_logprobs = case.top_logprobs if case.logprobs else 0
    assert converted["sampling_config"]["logprobs"] == expected_logprobs
    if case.max_tokens is not None:
        assert (
            converted["sampling_config"]["max_new_tokens"]
            == case.max_tokens
        )
    if "debug_mode" in case.extra_keys:
        assert converted["debug_mode"] is True


def test_badcase_projection_contains_no_source_payload_text():
    """【测试场景】：数据安全与隐私合规——测试数据脱敏彻底性校验。

    【背景与目的】：
    断言整个测试用例构造的数据源序列化文本中，完全不包含任何未脱敏的线上原始 HTTP/HTTPS 外部请求地址，
    仅包含安全脱敏标记字符串。
    """
    serialized = repr([build_request(case) for case in BAD_CASES])

    assert "sanitized" in serialized.lower()
    assert "http://" not in serialized
    assert "https://" not in serialized
