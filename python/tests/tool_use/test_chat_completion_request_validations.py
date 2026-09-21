# Copyright 2026 Tencent Inc.  All rights reserved.

"""OpenAI 协议请求对象 (ChatCompletionRequest) 工具调用相关字段校验单元测试。

测试覆盖场景：
1. 默认值与参数归一化：无 tools 时默认归一化为 tool_choice="none"，提供 tools 时默认归一化为 "auto"。
2. 非法配置防御拦截：未提供 tools 却设置 auto/required、Named Tool Choice 缺失必填字段或引用未声明的工具。
3. 边界兼容处理：tools=[] 空列表时的兼容降级、stream_options 与 stream 模式的联动校验。
4. 流式 DeltaToolCall 序列化格式与字段要求。
"""

import pytest
from pydantic import ValidationError

from openaiapi.openai_protocol import (
    ChatCompletionRequest,
    DeltaFunctionCall,
    DeltaToolCall,
)


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
        },
    },
}


def _request_data(**overrides):
    """构造 ChatCompletionRequest 测试字典辅助函数。"""
    data = {
        "model": "test",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    data.update(overrides)
    return data


@pytest.mark.parametrize(
    "include_tools_key", [False, True], ids=["missing", "explicit-none"]
)
def test_no_tools_defaults_tool_choice_to_none(include_tools_key):
    """【测试场景】：未提供 tools（完全缺省或显式传 None）时的参数归一化。

    【背景与目的】：
    根据 OpenAI API 规范，当请求中没有 tools 时：
    1. 不应开启任何工具调用处理；
    2. `tool_choice` 必须被默认归一化为 `"none"`；
    3. `tools` 字段保持为 None。
    """
    data = _request_data()
    if include_tools_key:
        data["tools"] = None

    parsed = ChatCompletionRequest.model_validate(data)

    assert parsed.tools is None
    assert parsed.tool_choice == "none"


def test_tools_default_tool_choice_to_auto():
    """【测试场景】：提供了 tools 工具列表但省略了 tool_choice 参数。

    【背景与目的】：
    验证默认行为：当请求提供了合法的 tools 列表且未显式指定 `tool_choice` 时，
    协议校验器必须自动将其默认设置为 `"auto"`，赋予模型自主选择调用工具或普通回复的能力。
    """
    parsed = ChatCompletionRequest.model_validate(
        _request_data(tools=[WEATHER_TOOL])
    )

    assert parsed.tool_choice == "auto"


@pytest.mark.parametrize("tool_choice", ["auto", "required"])
@pytest.mark.parametrize("tools", [pytest.param("missing"), None])
def test_tool_choice_requires_tools(tool_choice, tools):
    """【测试场景】：非法请求组合防御——指定 tool_choice 为 "auto" 或 "required" 但未提供 tools。

    【背景与目的】：
    当用户要求自动或强制调用工具，却未传入任何工具定义（tools 缺失或为 None）时，
    协议层必须严格抛出 `ValidationError("...must be set...")` 拒绝非法请求。
    """
    data = _request_data(tool_choice=tool_choice)
    if tools != "missing":
        data["tools"] = tools

    with pytest.raises(ValidationError, match="must be set"):
        ChatCompletionRequest.model_validate(data)


def test_explicit_none_keeps_tools_without_enabling_parsing():
    """【测试场景】：显式设置 `tool_choice="none"` 同时提供 tools 列表。

    【背景与目的】：
    用户可能在上下文注册了可用工具库，但本轮希望禁用工具调用。
    验证协议校验器能够完整保留 tools 列表定义不丢失，并将 `tool_choice` 严格保持为 `"none"`。
    """
    parsed = ChatCompletionRequest.model_validate(
        _request_data(tools=[WEATHER_TOOL], tool_choice="none")
    )

    assert parsed.tool_choice == "none"
    assert parsed.tools[0].function.name == "get_weather"


def test_named_tool_choice_accepts_a_declared_tool():
    """【测试场景】：合法指定命名工具调用 (Named Tool Choice)。

    【背景与目的】：
    用户传入 `tool_choice={"type": "function", "function": {"name": "get_weather"}}`，
    且该函数已在 tools 列表中声明。
    验证请求校验通过，且 `tool_choice.function.name` 正确绑定目标工具名称。
    """
    parsed = ChatCompletionRequest.model_validate(
        _request_data(
            tools=[WEATHER_TOOL],
            tool_choice={
                "type": "function",
                "function": {"name": "get_weather"},
            },
        )
    )

    assert parsed.tool_choice.function.name == "get_weather"


@pytest.mark.parametrize(
    "tool_choice, message",
    [
        ({"type": "function"}, "function"),
        ({"type": "function", "function": {}}, "name"),
        (
            {"type": "function", "function": {"name": "missing"}},
            "does not match",
        ),
    ],
)
def test_named_tool_choice_rejects_invalid_references(tool_choice, message):
    """【测试场景】：Named Tool Choice 结构残缺或引用未声明工具的拦截校验。

    【背景与目的】：
    测试以下非法引用场景：
    1. 缺少 function 字典；
    2. function 字典中缺少 name 键；
    3. name 字段指向了 tools 列表中不存在的工具名称（如 "missing"）。
    验证校验器抛出对应的 `ValidationError` 并附带明确的错误提示信息。
    """
    with pytest.raises(ValidationError, match=message):
        ChatCompletionRequest.model_validate(
            _request_data(tools=[WEATHER_TOOL], tool_choice=tool_choice)
        )


def test_required_with_empty_tools_normalizes_to_none():
    """【测试场景】：`tool_choice="required"` 搭配空工具数组 `tools=[]` 的容错归一化。

    【背景与目的】：
    测试边界条件：当 tools 为空列表时无法强制调用任何工具。
    验证兼容性归一化规则：协议校验器将 `tool_choice` 优雅归一化为 `"none"`，并将 `tools` 置为 None。
    """
    parsed = ChatCompletionRequest.model_validate(
        _request_data(tools=[], tool_choice="required")
    )

    assert parsed.tool_choice == "none"
    assert parsed.tools is None


@pytest.mark.xfail(
    reason="KsanaLLM currently accepts an empty tools array for implicit/auto choice",
    strict=True,
)
@pytest.mark.parametrize("tool_choice", [None, "auto"])
def test_empty_tools_array_is_rejected(tool_choice):
    """【测试场景】：缺省或 auto 模式下传入空 tools=[] 列表的合法性校验。

    【背景与目的】：
    传入空列表 `tools=[]` 但 `tool_choice` 为 None 或 "auto"。
    按照严格规范应当拒绝空工具列表；此处以 xfail 记录当前框架暂行放行的兼容已知行为。
    """
    data = _request_data(tools=[])
    if tool_choice is not None:
        data["tool_choice"] = tool_choice

    with pytest.raises(ValidationError, match="empty"):
        ChatCompletionRequest.model_validate(data)


def test_stream_options_require_streaming():
    """【测试场景】：`stream_options` 参数与流式开关 `stream=True` 的强绑定校验。

    【背景与目的】：
    验证 OpenAI 规范强约束：
    1. 当 `stream=False`（非流式）时，若传入 `stream_options`，必须抛出 `ValidationError` 拒绝；
    2. 仅当 `stream=True` 时，允许解析 `stream_options`（如 `include_usage=True`）。
    """
    with pytest.raises(ValidationError, match="stream=True"):
        ChatCompletionRequest.model_validate(
            _request_data(stream=False, stream_options={"include_usage": True})
        )

    parsed = ChatCompletionRequest.model_validate(
        _request_data(stream=True, stream_options={"include_usage": True})
    )
    assert parsed.stream_options.include_usage is True


@pytest.mark.xfail(
    reason="DeltaToolCall.id is required even though continuation chunks omit it",
    strict=True,
)
def test_tool_call_continuation_delta_can_omit_id():
    """【测试场景】：流式工具调用后续数据包 (Continuation Delta) 省略 id 字段支持。

    【背景与目的】：
    在流式工具调用中，首个 chunk 会建立工具调用的 index 和 id，后续 continuation chunk 仅传输参数片段，
    通常省略 `id`（id 为 None）。
    验证 `DeltaToolCall` 应当允许 id 为 None 并在 `model_dump(exclude_none=True)` 时被干净剔除。
    """
    delta = DeltaToolCall(
        index=0,
        id=None,
        function=DeltaFunctionCall(arguments='"city":"Tokyo"}'),
    )

    assert delta.model_dump(exclude_none=True) == {
        "index": 0,
        "type": "function",
        "function": {"arguments": '"city":"Tokyo"}'},
    }
