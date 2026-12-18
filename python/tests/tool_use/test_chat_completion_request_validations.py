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
    CompletionRequest,
    CompletionTokensDetails,
    DeltaFunctionCall,
    DeltaToolCall,
    EmbeddingRequest,
    FunctionResponse,
    PromptTokensDetails,
    Tool,
    ToolCall,
    ToolChoice,
    UsageInfo,
)
from openaiapi.request_converter import KsanaConfig, RequestConverter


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


def test_tool_choice_explicit_tracking():
    """验证 `_tool_choice_explicit` 准确区分显式传入与自动补全默认值。"""
    implicit_none = ChatCompletionRequest.model_validate(_request_data())
    implicit_auto = ChatCompletionRequest.model_validate(_request_data(tools=[WEATHER_TOOL]))
    explicit_none = ChatCompletionRequest.model_validate(
        _request_data(tools=[WEATHER_TOOL], tool_choice="none")
    )
    explicit_auto = ChatCompletionRequest.model_validate(
        _request_data(tools=[WEATHER_TOOL], tool_choice="auto")
    )

    assert implicit_none.tool_choice == "none"
    assert implicit_none._tool_choice_explicit is False
    assert implicit_auto.tool_choice == "auto"
    assert implicit_auto._tool_choice_explicit is False
    assert explicit_none._tool_choice_explicit is True
    assert explicit_auto._tool_choice_explicit is True


def test_function_key_order_preservation():
    """验证 Function 通过 _capture_key_order / _serialize 保留客户端原始字段及 schema 键顺序。"""
    raw_tool = {
        "type": "function",
        "function": {
            "parameters": {
                "type": "object",
                "properties": {
                    "zebra": {"type": "string"},
                    "alpha": {"type": "integer"},
                },
                "required": ["zebra"],
            },
            "name": "custom_order_fn",
            "description": "Preserve key order",
        },
    }
    request = ChatCompletionRequest.model_validate(_request_data(tools=[raw_tool]))
    dumped_full = request.tools[0].model_dump(mode="json", exclude_none=True)
    dumped_unset = request.tools[0].model_dump(
        mode="json", exclude_unset=True, exclude_none=True
    )

    assert list(dumped_unset["function"].keys()) == [
        "parameters",
        "name",
        "description",
    ]
    assert list(dumped_full["function"].keys()) == [
        "parameters",
        "name",
        "description",
        "strict",
    ]
    assert list(dumped_full["function"]["parameters"]["properties"].keys()) == [
        "zebra",
        "alpha",
    ]


def test_tool_defer_loading_and_tool_call_id_defaults():
    """验证 Tool.defer_loading 透传以及 ToolCall/DeltaToolCall.id 默认保持 None（对齐 SGLang）。"""
    tool = Tool(
        type="function",
        function={"name": "f", "parameters": {"type": "object"}},
        defer_loading=True,
    )
    assert tool.function.defer_loading is True
    plain_tool = Tool(type="function", function={"name": "f"})
    assert "defer_loading" not in plain_tool.model_dump()
    assert "defer_loading" not in plain_tool.function.model_dump()

    tc = ToolCall(function=FunctionResponse(name="f", arguments={"x": 1}))
    assert tc.id is None
    assert "index" not in tc.model_dump()

    delta_tc = DeltaToolCall(index=0, function=DeltaFunctionCall(arguments="{}"))
    assert delta_tc.id is None

    req = ChatCompletionRequest.model_validate(
        _request_data(
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"type": "function", "function": {"name": "f", "arguments": "{}"}}
                    ],
                },
            ]
        )
    )
    assert req.messages[1].tool_calls[0].id is None
    assert "id" not in req.messages[1].tool_calls[0].model_dump(exclude_none=True)


def test_message_level_tools_validated_consistently_in_check_tool_usage():
    """验证 check_tool_usage 统一校验顶层 tools 与 system/developer 消息级 tools。"""
    sys_tool = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    req_named = ChatCompletionRequest.model_validate(
        _request_data(
            messages=[{"role": "developer", "content": None, "tools": [sys_tool]}, {"role": "user", "content": "q"}],
            tool_choice={"type": "function", "function": {"name": "lookup"}},
        )
    )
    assert isinstance(req_named.tool_choice, ToolChoice)
    assert req_named.tool_choice.function.name == "lookup"

    req_required = ChatCompletionRequest.model_validate(
        _request_data(
            messages=[{"role": "system", "content": None, "tools": [sys_tool]}, {"role": "user", "content": "q"}],
            tools=[],
            tool_choice="required",
        )
    )
    assert req_required.tool_choice == "required"

    with pytest.raises(ValidationError, match="does not match any"):
        ChatCompletionRequest.model_validate(
            _request_data(
                messages=[{"role": "system", "content": None, "tools": [sys_tool]}, {"role": "user", "content": "q"}],
                tool_choice={"type": "function", "function": {"name": "missing"}},
            )
        )

    with pytest.raises(ValidationError, match="tools.*must be set"):
        ChatCompletionRequest.model_validate(
            _request_data(
                messages=[{"role": "user", "content": "q", "tools": [sys_tool]}],
                tool_choice={"type": "function", "function": {"name": "lookup"}},
            )
        )


def test_reasoning_effort_normalization_and_validation():
    """验证 reasoning / reasoning_effort（tier / float / int）归一化与非法值拦截。"""
    req_none = ChatCompletionRequest.model_validate(
        _request_data(reasoning_effort="none")
    )
    assert req_none.chat_template_kwargs == {
        "thinking": False,
        "enable_thinking": False,
    }

    req_float = ChatCompletionRequest.model_validate(
        _request_data(reasoning_effort=0.5)
    )
    assert req_float.reasoning_effort == 0.5
    assert req_float.chat_template_kwargs == {
        "thinking": True,
        "enable_thinking": True,
    }

    req_int = ChatCompletionRequest.model_validate(
        _request_data(reasoning_effort=73)
    )
    assert req_int.reasoning_effort == 73
    assert isinstance(req_int.reasoning_effort, int)

    req_nested = ChatCompletionRequest.model_validate(
        _request_data(
            reasoning={"effort": "high", "enabled": False},
            chat_template_kwargs={"thinking": False},
        )
    )
    assert req_nested.reasoning_effort == "high"
    assert req_nested.chat_template_kwargs == {
        "thinking": False,
        "enable_thinking": True,
    }

    with pytest.raises(ValidationError, match="boolean"):
        ChatCompletionRequest.model_validate(_request_data(reasoning_effort=True))


def test_top_level_response_format_schema_and_get_effective_max_tokens():
    """验证 Ksana OpenAI 协议顶层 response_format.schema 归一化与 get_effective_max_tokens 边界行为。"""
    req = ChatCompletionRequest.model_validate(
        _request_data(
            max_tokens=50,
            max_completion_tokens=0,
            response_format={
                "type": "json_schema",
                "schema": {
                    "title": "Answer",
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                },
            },
        )
    )
    assert req.get_effective_max_tokens() == 0
    assert req.response_format.json_schema.name == "Answer"
    assert req.response_format.json_schema.schema_ == {
        "title": "Answer",
        "type": "object",
        "properties": {"x": {"type": "integer"}},
    }


def test_sampling_config_preserves_zero_values():
    """验证 temperature=0, top_p=0, top_k=0, max_completion_tokens=0 不被 truthy fallback 覆盖。"""
    converter = RequestConverter(
        KsanaConfig(default_temperature=0.7, default_top_p=0.9, default_top_k=40)
    )
    request = ChatCompletionRequest.model_validate(
        _request_data(
            temperature=0.0,
            top_p=0.0,
            top_k=0,
            max_tokens=100,
            max_completion_tokens=0,
        )
    )
    sampling_config = converter.convert_chat_completion(request)["sampling_config"]

    assert sampling_config["temperature"] == 0.0
    assert sampling_config["topp"] == 0.0
    assert sampling_config["topk"] == 0
    assert sampling_config["max_new_tokens"] == 0


def test_get_guided_json_from_tool_does_not_mutate_defs():
    """验证 _get_guided_json_from_tool 提取 $defs 时不原地修改 request.tools[i].function.parameters。"""
    tool_with_defs = {
        "type": "function",
        "function": {
            "name": "create_order",
            "parameters": {
                "type": "object",
                "$defs": {"Item": {"type": "object", "properties": {"id": {"type": "string"}}}},
                "properties": {"item": {"$ref": "#/$defs/Item"}},
            },
        },
    }
    request = ChatCompletionRequest.model_validate(
        _request_data(tools=[tool_with_defs], tool_choice="required")
    )
    converter = RequestConverter()

    first = converter._get_guided_json_from_tool(request)
    second = converter._get_guided_json_from_tool(request)

    assert "$defs" in request.tools[0].function.parameters
    assert "$defs" in first and first == second
    assert "$defs" not in first["items"]["anyOf"][0]["properties"]["parameters"]


def test_usage_info_and_legacy_endpoints_compatibility():
    """验证 UsageInfo 详情字段序列化以及 /v1/completions 与 /v1/embeddings 转换零回归。"""
    usage = UsageInfo(
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=4),
        completion_tokens_details=CompletionTokensDetails(reasoning_tokens=2),
    )
    dumped = usage.model_dump(exclude_none=True)
    assert dumped["prompt_tokens_details"] == {"cached_tokens": 4}
    assert dumped["completion_tokens_details"] == {"reasoning_tokens": 2}

    converter = RequestConverter()
    comp_req = CompletionRequest(prompt="hello", temperature=0.0, top_p=1.0, max_tokens=16)
    comp_converted = converter.convert_completion(comp_req)
    assert comp_converted["prompt"] == "hello"
    assert comp_converted["sampling_config"]["temperature"] == 0.0
    assert comp_converted["sampling_config"]["max_new_tokens"] == 16

    emb_req = EmbeddingRequest(input=["a", "b"])
    emb_converted = converter.convert_embedding(emb_req)
    assert emb_converted["input"] == ["a", "b"]


def test_ksana_message_basemodel_validation_and_normalization():
    """验证 ChatCompletionRequest.messages 切换为 Ksana Pydantic BaseModel 后的解析与校验规则。"""
    from openaiapi.openai_protocol import (
        ChatCompletionMessageContentAudioURLPart,
        ChatCompletionMessageContentImagePart,
        ChatCompletionMessageGenericParam,
        ChatCompletionMessageUserParam,
    )

    parsed = ChatCompletionRequest.model_validate(
        {
            "model": "test",
            "messages": [
                {"role": "SYSTEM", "content": "Be concise."},
                {
                    "role": "User",
                    "content": [
                        {"type": "text", "text": "Look and listen"},
                        {"type": "image_url", "image_url": "https://example.com/a.png"},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "QUJD", "format": "wav"},
                        },
                    ],
                },
                {
                    "role": "Assistant",
                    "content": [
                        {"type": "thinking", "thinking": "step 1"},
                        {"type": "text", "text": "ok"},
                    ],
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"SZ"}'},
                        }
                    ],
                },
                {"role": "Tool", "tool_call_id": "call-1", "content": "sunny"},
            ],
        }
    )

    assert isinstance(parsed.messages[0], ChatCompletionMessageGenericParam)
    assert parsed.messages[0].role == "system"
    assert isinstance(parsed.messages[1], ChatCompletionMessageUserParam)
    assert parsed.messages[1].role == "user"
    assert isinstance(parsed.messages[1].content[1], ChatCompletionMessageContentImagePart)
    assert parsed.messages[1].content[1].image_url.url == "https://example.com/a.png"
    assert isinstance(parsed.messages[1].content[2], ChatCompletionMessageContentAudioURLPart)
    assert parsed.messages[1].content[2].audio_url.url == "data:audio/wav;base64,QUJD"
    assert parsed.messages[2].role == "assistant"
    assert isinstance(parsed.messages[2].tool_calls, list)
    assert parsed.messages[3].role == "tool"

    # thinking content parts are only allowed in assistant messages
    with pytest.raises(ValidationError, match="thinking content parts"):
        ChatCompletionRequest.model_validate(
            {
                "model": "test",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "thinking", "thinking": "nope"}],
                    }
                ],
            }
        )

    # assistant history tool calls require non-empty function.name
    with pytest.raises(ValidationError, match="function.name"):
        ChatCompletionRequest.model_validate(
            {
                "model": "test",
                "messages": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": ""}}
                        ],
                    }
                ],
            }
        )


def test_ksana_message_basemodel_multimodal_extensions_and_zero_warnings():
    """验证 Ksana 多模态扩展字段兼容、无警告 model_dump 与历史 tool_call 计数。"""
    import warnings
    from openaiapi.openai_protocol import (
        ChatCompletionMessageContentAnthropicImagePart,
        ChatCompletionMessageContentImageEmbedsPart,
        ChatCompletionMessageContentVideoPart,
    )
    from openaiapi.transformers_utils.chat_utils import get_history_tool_calls_cnt

    req = ChatCompletionRequest.model_validate(
        {
            "model": "test",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": "https://example.com/v.mp4",
                            "nframes": 8,
                            "min_frames": 4,
                            "max_frames": 16,
                        },
                        {"type": "image_embeds", "image_embeds": "base64-embeds"},
                        {"type": "image", "image": "https://example.com/shorthand.png"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                        {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "1"},
                {"role": "tool", "tool_call_id": "c2", "content": "2"},
            ],
        }
    )

    parts = req.messages[0].content
    assert isinstance(parts[0], ChatCompletionMessageContentVideoPart)
    assert parts[0].video_url.url == "https://example.com/v.mp4"
    assert parts[0].model_dump(exclude_none=True)["nframes"] == 8
    assert isinstance(parts[1], ChatCompletionMessageContentImageEmbedsPart)
    assert parts[1].image_embeds == "base64-embeds"
    assert isinstance(parts[2], ChatCompletionMessageContentAnthropicImagePart)
    assert get_history_tool_calls_cnt(req.messages) == 2

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        dumped = req.model_dump(by_alias=True)
    assert not caught
    assert dumped["messages"][1]["tool_calls"][0]["function"]["name"] == "a"

    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(
            _request_data(
                messages=[{"role": "user", "content": [{"image_url": {"url": "https://example.com/a.png"}}]}]
            )
        )


def test_sampling_config_defaults_and_zero_temp_greedy():
    """Verify omitted top_k does not downgrade do_sample=True and temperature=0 disables sampling."""
    from openaiapi.openai_adapter import OpenAIConfig

    assert OpenAIConfig().default_top_k == 1024
    assert KsanaConfig().default_top_k == 1024

    converter = RequestConverter(OpenAIConfig())

    req_sample = ChatCompletionRequest.model_validate(
        _request_data(do_sample=True, temperature=0.2, top_p=1.0)
    )
    sc_sample = converter.convert_chat_completion(req_sample)["sampling_config"]
    assert sc_sample["do_sample"] is True
    assert sc_sample["temperature"] == 0.2
    assert sc_sample["topk"] == 1024

    for temp in (0.0, 1e-7):
        req_greedy = ChatCompletionRequest.model_validate(
            _request_data(do_sample=True, temperature=temp, top_k=20)
        )
        sc_greedy = converter.convert_chat_completion(req_greedy)["sampling_config"]
        assert sc_greedy["do_sample"] is False
        assert sc_greedy["temperature"] == temp
        assert sc_greedy["topk"] == 20
