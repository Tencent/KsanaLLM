# Copyright 2026 Tencent Inc.  All rights reserved.

"""工具选择模式 (Tool Choice) Badcase 结构化引导转换单测。

验证历史 Badcase 中不同工具选择策略（none, auto, required, named, 省略）
转换为结构化输出文法约束（enable_structured_output / json_schema）的正确性。
"""

import json

import pytest

from openaiapi.openai_protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from openaiapi.request_converter import RequestConverter

from .builders import build_request
from .cases import BAD_CASES


pytestmark = pytest.mark.filterwarnings(
    "ignore:max_tokens is deprecated in favor of the max_completion_tokens field:DeprecationWarning"
)


TOOL_CHOICE_CASES = tuple(
    case
    for case in BAD_CASES
    if any(check.startswith("tool_choice_") for check in case.checks)
)
IMPLICIT_TOOL_CHOICE_CASES = tuple(
    case for case in BAD_CASES if case.tool_choice == "omitted"
)
MISSING_DESCRIPTION_CASES = tuple(
    case for case in BAD_CASES if case.missing_descriptions
)


@pytest.mark.parametrize(
    "case", TOOL_CHOICE_CASES, ids=lambda case: case.case_id
)
def test_badcase_tool_choice_projects_to_structured_generation(case):
    """【测试场景】：各 tool_choice 策略向底层结构化引导配置的映射转换。

    【背景与目的】：
    测试历史各种工具选择模式：
    1. 当 `tool_choice="none"` 时：不开启结构化输出约束（无 enable_structured_output）；
    2. 当 `tool_choice="required"` 时：开启 `enable_structured_output=True`，并生成数组形式且候选元素覆盖全部 tools 的 Schema；
    3. 当 `tool_choice="named"` 时：正确构建为 `ChatCompletionNamedToolChoiceParam` 并针对单一工具生成结构化约束。
    """
    request = ChatCompletionRequest.model_validate(build_request(case))

    if case.tool_choice == "named":
        assert isinstance(
            request.tool_choice, ChatCompletionNamedToolChoiceParam
        )
        assert request.tool_choice.function.name == "tool_0"
    else:
        assert request.tool_choice == case.tool_choice

    sampling = RequestConverter().convert_chat_completion(request)[
        "sampling_config"
    ]
    if case.tool_choice == "none":
        assert "enable_structured_output" not in sampling
        return

    schema = json.loads(sampling["json_schema"])
    assert sampling["enable_structured_output"] is True
    if case.tool_choice == "required":
        assert schema["type"] == "array"
        assert len(schema["items"]["anyOf"]) == case.tool_count
    else:
        assert schema["type"] == "object"


@pytest.mark.parametrize(
    "case", IMPLICIT_TOOL_CHOICE_CASES, ids=lambda case: case.case_id
)
def test_badcase_implicit_tool_choice_uses_protocol_default(case):
    """【测试场景】：省略 tool_choice 时的默认值归一化。

    【背景与目的】：
    测试历史请求中未携带 tool_choice 字段的样本。
    验证：
    1. 若请求提供了 tools 列表，自动归一化为 `"auto"`；
    2. 若请求未提供 tools 列表，自动归一化为 `"none"`。
    """
    request = ChatCompletionRequest.model_validate(build_request(case))

    assert request.tool_choice == ("auto" if case.tool_count else "none")


@pytest.mark.parametrize(
    "case", MISSING_DESCRIPTION_CASES, ids=lambda case: case.case_id
)
def test_badcase_missing_tool_descriptions_are_accepted(case):
    """【测试场景】：工具声明缺少 description 描述字段时的宽容校验与保真。

    【背景与目的】：
    部分客户端注册工具时未填写 description。
    验证协议层允许 description 为 None，不会因缺失描述而报错，且缺失描述的工具数量准确保留。
    """
    request = ChatCompletionRequest.model_validate(build_request(case))

    assert sum(
        tool.function.description is None for tool in request.tools or []
    ) == case.missing_descriptions
