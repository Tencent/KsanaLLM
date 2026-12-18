# Copyright 2026 Tencent Inc.  All rights reserved.

"""结构化响应格式 (response_format) 与对数概率 (logprobs) Badcase 回归测试。

验证包含 `response_format` (json_object / json_schema) 与 logprobs 参数的请求
能够正确转换为底层结构化输出引导语法与采样对数概率设置。
"""

import json

import pytest

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.request_converter import RequestConverter

from .builders import build_request
from .cases import BAD_CASES_BY_ID


pytestmark = pytest.mark.filterwarnings(
    "ignore:max_tokens is deprecated in favor of the max_completion_tokens field:DeprecationWarning"
)


RESPONSE_FORMAT_CASES = tuple(
    case
    for case in BAD_CASES_BY_ID.values()
    if case.response_format is not None
)


@pytest.mark.parametrize(
    "case", RESPONSE_FORMAT_CASES, ids=lambda case: case.case_id
)
def test_badcase_response_format_builds_json_constraint(case):
    """【测试场景】：结构化输出 response_format 转换为 JSON Schema 约束。

    【背景与目的】：
    测试传入 `response_format={"type": "json_object"}` 或带完整 schema 的 `json_schema` 历史请求。
    验证 RequestConverter：
    1. 启用 `enable_structured_output = True`；
    2. 生成符合预期的 JSON Schema 约束字符串，确保模型输出受到语法制导解码约束。
    """
    request = ChatCompletionRequest.model_validate(build_request(case))
    sampling = RequestConverter().convert_chat_completion(request)[
        "sampling_config"
    ]
    schema = json.loads(sampling["json_schema"])

    assert sampling["enable_structured_output"] is True
    if case.response_format == "json_object":
        assert schema == {"type": "object"}
    else:
        assert schema["type"] == "object"
        assert schema["properties"]["items"]["type"] == "array"


def test_logprobs_badcase_preserves_requested_top_logprobs():
    """【测试场景】：Logprobs 参数向底层 sampling_config 透传保真。

    【背景与目的】：
    以历史 Case `logprobs_r1` 为例，请求指定了 `logprobs=True` 与 `top_logprobs=3`。
    验证转换后底层 `sampling_config["logprobs"]` 严格等于 3，确保采样层按需输出对应数量的候选词对数概率。
    """
    case = BAD_CASES_BY_ID["logprobs_r1"]
    request = ChatCompletionRequest.model_validate(build_request(case))
    sampling = RequestConverter().convert_chat_completion(request)[
        "sampling_config"
    ]

    assert sampling["logprobs"] == 3
