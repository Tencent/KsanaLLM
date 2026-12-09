# Copyright 2026 Tencent Inc.  All rights reserved.

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from openaiapi.openai_protocol import (
    Tool,
    ChatCompletionRequest,
    CompletionRequest,
    StructuredOutputsParams,
)
from openaiapi.function_call.function_call_parser import FunctionCallParser
from openaiapi.function_call.parser_names import resolve_tool_call_parser_name
from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.request_converter import RequestConverter
from openaiapi.serving_chat import KsanaOpenAIServingChat

_EOS_SENTENCE_TOKEN = "<｜end▁of▁sentence｜>"
_EOS_TOKEN_ID = 999


def make_request(**kwargs):
    return ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hello"}],
        **kwargs,
    )


def make_tools(*, strict=True):
    return [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "strict": strict,
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                    },
                },
                "required": ["city", "unit"],
                "additionalProperties": False,
            },
        },
    }]


def make_parsed_tools(*, strict=True):
    return [Tool.model_validate(tool) for tool in make_tools(strict=strict)]


def make_test_serving(
    tool_parser=None,
    reasoning_parser=None,
    enable_auto_tool_choice=True,
    decoded_text="",
):
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.config = OpenAIConfig(
        tool_call_parser=tool_parser,
        reasoning_parser=reasoning_parser,
        enable_auto_tool_choice=enable_auto_tool_choice,
    )
    serving.response_role = "assistant"
    serving.tool_call_id_type = "random"
    serving.tokenizer = SimpleNamespace(
        eos_token=_EOS_SENTENCE_TOKEN,
        eos_token_id=_EOS_TOKEN_ID,
        get_vocab=lambda: {},
        decode=lambda ids, skip_special_tokens=False, **_kwargs: (
            decoded_text
            if not isinstance(decoded_text, dict)
            else "".join(decoded_text.get(tid, "") for tid in ids)
        ),
    )
    serving._init_parsers()
    return serving


def strict_converter(tool_parser, reasoning_parser=None):
    return RequestConverter(
        OpenAIConfig(
            tool_call_parser=tool_parser,
            reasoning_parser=reasoning_parser,
            enable_auto_tool_choice=True,
        )
    )


def walk_formats(value):
    if isinstance(value, dict):
        if "type" in value:
            yield value
        for child in value.values():
            yield from walk_formats(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_formats(child)


@pytest.mark.parametrize(
    ("structured_outputs", "config_key", "expected"),
    [
        ({"json": {"type": "string"}}, "json_schema", '{"type":"string"}'),
        ({"regex": "[A-Z]+"}, "regex", "[A-Z]+"),
        ({"grammar": 'root ::= "yes" | "no"'}, "grammar", 'root ::= "yes" | "no"'),
    ],
)
def test_structured_outputs_are_forwarded(structured_outputs, config_key, expected):
    """【测试场景】：自定义结构化输出 `structured_outputs` 参数（json, regex, grammar）透传。

    【背景与目的】：
    验证客户端在请求中指定 `structured_outputs` 字段时，转换器将其正确映射为底层
    `sampling_config` 的对应参数，并开启 `enable_structured_output = True`。
    """
    converted = RequestConverter().convert_chat_completion(
        make_request(structured_outputs=structured_outputs)
    )

    sampling_config = converted["sampling_config"]
    assert sampling_config["enable_structured_output"] is True
    assert sampling_config[config_key] == expected


def test_native_structural_tag_response_format_is_forwarded():
    """【测试场景】：原生 structural_tag 响应格式直接透传。

    【背景与目的】：
    当请求的 `response_format` 包含标准 `structural_tag` 格式字典时，
    验证转换器将其原样 JSON 序列化并写入 `sampling_config["structural_tag"]`。
    """
    response_format = {
        "type": "structural_tag",
        "format": {"type": "const_string", "value": "ok"},
    }
    converted = RequestConverter().convert_chat_completion(
        make_request(response_format=response_format)
    )

    payload = json.loads(converted["sampling_config"]["structural_tag"])
    assert payload == response_format


def test_legacy_structural_tag_response_format_is_normalized():
    """【测试场景】：旧版结构化标签格式 (Legacy Structural Tag) 自动归一化。

    【背景与目的】：
    兼容旧版本格式（使用 structures 和 triggers 列表声明）。
    验证转换器能够将其自动归一化为新版基于 `triggered_tags` 的树形结构。
    """
    converted = RequestConverter().convert_chat_completion(
        make_request(
            response_format={
                "type": "structural_tag",
                "structures": [
                    {
                        "begin": "<tool>",
                        "schema": {"type": "object"},
                        "end": "</tool>",
                    }
                ],
                "triggers": ["<tool>"],
            }
        )
    )

    payload = json.loads(converted["sampling_config"]["structural_tag"])
    assert payload["type"] == "structural_tag"
    assert payload["format"]["type"] == "triggered_tags"
    assert payload["format"]["tags"][0]["content"]["json_schema"] == {
        "type": "object"
    }


def test_structured_outputs_reject_multiple_constraints():
    """【测试场景】：`structured_outputs` 同时指定多种互斥约束（如同时指定 regex 与 grammar）。

    【背景与目的】：
    结构化输出一次只允许指定一种约束形式。验证当同时传递多种约束时抛出 `ValidationError` 拒绝。
    """
    with pytest.raises(ValidationError):
        StructuredOutputsParams(regex="[0-9]+", grammar="root ::= [0-9]+")


@pytest.mark.parametrize("strict", [True, False])
def test_response_format_strict_remains_protocol_metadata(strict):
    """【测试场景】：`response_format.json_schema.strict` 布尔标志保留与 schema 透传。

    【背景与目的】：
    验证 strict 标志作为上层协议元数据被正确保存在请求对象中，
    而底层的 `json_schema` 采样配置则准确提取内层的 JSON Schema 字典。
    """
    request = make_request(response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {"type": "object"},
            "strict": strict,
        },
    })
    converted = RequestConverter().convert_chat_completion(request)

    assert request.response_format.json_schema.strict is strict
    assert converted["sampling_config"]["json_schema"] == '{"type":"object"}'


def test_openai_strict_fields_default_to_false():
    """【测试场景】：OpenAI `strict` 字段的默认值自检。

    【背景与目的】：
    在 `json_schema` 和 `tools[i].function` 中未显式指定 `strict` 时，验证其默认值为 False。
    """
    request = make_request(
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object"},
            },
        },
        tools=[{
            "type": "function",
            "function": {
                "name": "answer",
                "parameters": {"type": "object"},
            },
        }],
    )

    assert request.response_format.json_schema.strict is False
    assert request.tools[0].function.strict is False


def test_legacy_structured_output_regex_is_forwarded():
    """【测试场景】：旧版顶层 `structured_output_regex` 参数向 sampling_config 透传。

    【背景与目的】：
    验证向后兼容字段 `structured_output_regex` 被正确转换为 `sampling_config["regex"]`。
    """
    converted = RequestConverter().convert_chat_completion(
        make_request(structured_output_regex="[a-z]+")
    )

    sampling_config = converted["sampling_config"]
    assert sampling_config["enable_structured_output"] is True
    assert sampling_config["regex"] == "[a-z]+"


def test_completion_structured_outputs_are_forwarded():
    """【测试场景】：文本补全接口 (CompletionRequest) 结构化输出参数透传。

    【背景与目的】：
    验证不仅仅是 ChatCompletion，纯文本补全请求中的 `structured_outputs` 同样能被正确解析与透传。
    """
    converted = RequestConverter().convert_completion(
        CompletionRequest(prompt="hello", structured_outputs={"regex": "[a-z]+"})
    )

    sampling_config = converted["sampling_config"]
    assert sampling_config["enable_structured_output"] is True
    assert sampling_config["regex"] == "[a-z]+"


@pytest.mark.parametrize(
    ("tool_parser", "expected_trigger"),
    [
        ("deepseek_v3", "<｜tool▁calls▁begin｜>"),
        ("deepseek_v31", "<｜tool▁calls▁begin｜>"),
        ("deepseek_v32", "<｜DSML｜function_calls>"),
        ("deepseek_v4", "<｜DSML｜tool_calls>"),
        ("deepseek_v41", "<｜DSML｜ calls>"),
        ("glm47", "<tool_call>"),
        ("kimi_k2", "<|tool_calls_section_begin|>"),
    ],
)
def test_strict_auto_uses_xgrammar_model_structural_tag(
    tool_parser, expected_trigger
):
    """【测试场景】：各模型在 `strict=True` 且 `tool_choice="auto"` 下自动构建 XGrammar structural_tag。

    【背景与目的】：
    覆盖所有主流模型工具解析器。验证在开启 auto 工具选择且工具声明为 strict 时，
    转换器自动为模型输出生成包含触发标签（如 DeepSeek、Kimi、GLM、Llama 对应标签）
    和 JSON Schema 参数约束的 structural_tag 文法配置。
    """
    converted = strict_converter(tool_parser).convert_chat_completion(
        make_request(tools=make_tools(strict=True), tool_choice="auto")
    )

    sampling_config = converted["sampling_config"]
    assert sampling_config["enable_structured_output"] is True
    assert "json_schema" not in sampling_config
    assert expected_trigger in sampling_config["structural_tag"]

    payload = json.loads(sampling_config["structural_tag"])
    schemas = [
        item["json_schema"]
        for item in walk_formats(payload)
        if item.get("type") == "json_schema"
    ]
    assert make_tools()[0]["function"]["parameters"] in schemas


def test_kimi_k2_reasoning_parser_defaults_to_thinking():
    """【测试场景】：`--reasoning-parser kimi_k2` 缺省按思考模式构建 Structural Tag。

    【背景与目的】：
    Kimi-K2/K2.5 模板缺省开启 thinking。`kimi_k2` reasoning parser 复用
    DeepSeek-V3 语义，`get_enable_thinking_from_request()` 在未显式关闭时返回
    True，因此 tag 必须带有以 `</think>` 结尾的前缀段，而不是直接约束工具段。
    """
    converted = strict_converter(
        "kimi_k2", reasoning_parser="kimi_k2"
    ).convert_chat_completion(
        make_request(tools=make_tools(strict=True), tool_choice="auto")
    )

    payload = json.loads(converted["sampling_config"]["structural_tag"])
    assert payload["format"]["type"] == "sequence"
    assert payload["format"]["elements"][0]["end"] == "</think>"


def test_kimi_k2_reasoning_parser_honors_disabled_thinking():
    """【测试场景】：显式 `thinking=false` 时 `kimi_k2` 不生成思考前缀。

    【背景与目的】：
    验证 Kimi 的非思考模式仍按缺省 parser 规则解释 `chat_template_kwargs`，
    只约束工具调用段，且不把 `<think>` / `</think>` 留给模型输出。
    """
    converted = strict_converter(
        "kimi_k2", reasoning_parser="kimi_k2"
    ).convert_chat_completion(
        make_request(
            tools=make_tools(strict=True),
            tool_choice="auto",
            chat_template_kwargs={"thinking": False},
        )
    )

    payload = json.loads(converted["sampling_config"]["structural_tag"])
    assert payload["format"]["type"] == "triggered_tags"


@pytest.mark.parametrize("tool_parser", ["deepseek_v3", "deepseek_v41"])
@pytest.mark.parametrize("tool_choice", ["auto", None])
def test_auto_without_strict_keeps_generation_unconstrained(tool_parser, tool_choice):
    """【测试场景】：Non-strict 工具在 auto 模式下不添加结构化生成约束。

    【背景与目的】：
    当 `tool_choice="auto"` 且 tools 未声明 `strict=True` 时，模型拥有自由生成的灵活性。
    验证此时不会生成 `structural_tag` 或 `json_schema`，`enable_structured_output` 保持关闭。
    """
    converted = strict_converter(tool_parser).convert_chat_completion(
        make_request(tools=make_tools(strict=False), tool_choice=tool_choice)
    )

    sampling_config = converted["sampling_config"]
    assert "structural_tag" not in sampling_config
    assert "json_schema" not in sampling_config
    assert "enable_structured_output" not in sampling_config


def test_implicit_auto_with_strict_uses_model_structural_tag():
    """【测试场景】：隐式 auto（省略 tool_choice）且包含 strict 工具时启用 structural_tag。

    【背景与目的】：
    验证省略 tool_choice 时协议自动归一化为 auto，并在存在 strict 工具时正确激活文法引导。
    """
    request = make_request(tools=make_tools(strict=True))
    assert request.tool_choice == "auto"

    converted = strict_converter("deepseek_v3").convert_chat_completion(request)

    assert "structural_tag" in converted["sampling_config"]


@pytest.mark.parametrize(
    "tool_parser, expected_trigger",
    [("deepseek_v3", "<｜tool▁calls▁begin｜>"), ("deepseek_v41", "<｜DSML｜ calls>")],
)
@pytest.mark.parametrize("tool_choice", ["required", {
    "type": "function", "function": {"name": "get_weather"}
}])
def test_forced_choice_uses_native_protocol_even_without_strict(
    tool_parser, expected_trigger, tool_choice
):
    """【测试场景】：强制工具选择（required 或 named）即使 non-strict 也启用模型原生协议文法引导。

    【背景与目的】：
    当指定必须调用工具时，即使工具未声明 strict，也需要引导模型输出协议起始控制标签。
    验证生成 `structural_tag` 且包含模型协议标签（如 `<｜tool▁calls▁begin｜>`）。
    """
    converted = strict_converter(tool_parser).convert_chat_completion(
        make_request(tools=make_tools(strict=False), tool_choice=tool_choice)
    )

    sampling_config = converted["sampling_config"]
    assert "structural_tag" in sampling_config
    assert "json_schema" not in sampling_config
    assert expected_trigger in sampling_config["structural_tag"]


@pytest.mark.parametrize("tool_parser", ["deepseek_v3", "deepseek_v41"])
def test_non_strict_tool_is_schema_unconstrained_inside_active_tag(tool_parser):
    """【测试场景】：混用 strict 与 non-strict 工具时的参数模式隔离。

    【背景与目的】：
    验证 strict 工具受完整参数 Schema 校验，而同一文法树中的 non-strict 工具在 schema 位置为 True（任意参数）。
    """
    tools = make_tools(strict=True) + [{
        "type": "function",
        "function": {
            "name": "search",
            "strict": False,
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }]
    converted = strict_converter(tool_parser).convert_chat_completion(
        make_request(tools=tools, tool_choice="auto")
    )

    payload = json.loads(converted["sampling_config"]["structural_tag"])
    schemas = [
        item["json_schema"]
        for item in walk_formats(payload)
        if item.get("type") == "json_schema"
    ]
    assert tools[0]["function"]["parameters"] in schemas
    assert True in schemas


@pytest.mark.parametrize("tool_parser", ["deepseek_v3", "deepseek_v41"])
def test_reasoning_mode_is_composed_by_xgrammar_model_api(tool_parser):
    """【测试场景】：推理思考模式 (`thinking: True`) 与工具调用文法序列复合。

    【背景与目的】：
    当同时启用思考与工具时，文法顶层构建为 sequence 序列，前置引导闭合思考（`</think>`），后置引导工具通道。
    """
    converted = strict_converter(
        tool_parser, reasoning_parser=tool_parser
    ).convert_chat_completion(
        make_request(
            tools=make_tools(strict=True),
            tool_choice="auto",
            chat_template_kwargs={"thinking": True},
        )
    )

    payload = json.loads(converted["sampling_config"]["structural_tag"])
    assert payload["format"]["type"] == "sequence"
    assert "</think>" in converted["sampling_config"]["structural_tag"]


@pytest.mark.parametrize("tool_parser", ["deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("tool_choice", ["auto", "required"])
@pytest.mark.parametrize("parallel_tool_calls", [False, True, None])
def test_model_structural_tag_controls_parallel_calls(
    tool_parser, tool_choice, parallel_tool_calls
):
    converted = strict_converter(tool_parser).convert_chat_completion(
        make_request(
            tools=make_tools(), tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
        )
    )
    payload = json.loads(converted["sampling_config"]["structural_tag"])
    call_groups = [
        item for item in walk_formats(payload)
        if item.get("type") == "tags_with_separator"
    ]
    assert call_groups
    assert all(
        item["stop_after_first"] is (parallel_tool_calls is False)
        for item in call_groups
    )


def test_kimi_k3_strict_auto_uses_local_structural_tag(monkeypatch):
    """【测试场景】：Kimi-K3 在本地降级实现下的 strict auto 文法构建。

    【背景与目的】：
    验证在未接入全局 xgrammar 模型工厂时，本地针对 Kimi-K3 的结构化文法构建逻辑能够正确生效，
    生成包含 `<|open|>tools<|sep|>` 与 `<|close|>think<|sep|>` 的触发式文法。
    """
    monkeypatch.setattr(
        "openaiapi.function_call.base_format_detector.get_model_structural_tag",
        None,
    )
    converted = strict_converter(
        "kimi_k3", reasoning_parser="kimi_k3"
    ).convert_chat_completion(
        make_request(tools=make_tools(strict=True), tool_choice="auto")
    )

    sampling_config = converted["sampling_config"]
    payload = json.loads(sampling_config["structural_tag"])
    formats = list(walk_formats(payload))

    assert sampling_config["enable_structured_output"] is True
    assert "json_schema" not in sampling_config
    assert payload["format"]["type"] == "sequence"
    assert any(item.get("type") == "triggered_tags" for item in formats)
    assert any(item.get("type") == "json_schema" for item in formats)
    assert "<|open|>tools<|sep|>" in sampling_config["structural_tag"]
    assert "<|close|>think<|sep|>" in sampling_config["structural_tag"]


@pytest.mark.parametrize(
    ("tool_choice", "strict", "expect_structural_tag"),
    [
        pytest.param("none", True, False, id="none-strict"),
        pytest.param("auto", False, True, id="auto-non-strict"),
        pytest.param("omitted", False, True, id="omitted-non-strict"),
        pytest.param("auto", True, True, id="auto-strict"),
        pytest.param("omitted", True, True, id="omitted-strict"),
    ],
)
def test_kimi_k3_tool_choice_constraint_matrix(
    tool_choice, strict, expect_structural_tag
):
    """【测试场景】：Kimi-K3 在各 tool_choice 策略与 strict 标志交叉矩阵下的约束启用判定。

    【背景与目的】：
    验证：
    1. tool_choice="none" 绝不启用 structural_tag；
    2. auto/omitted 仅当 strict=True 时激活 structural_tag。
    """
    request_kwargs = {"tools": make_tools(strict=strict)}
    if tool_choice != "omitted":
        request_kwargs["tool_choice"] = tool_choice
    request = make_request(**request_kwargs)

    if tool_choice == "omitted":
        assert request.tool_choice == "auto"

    converted = strict_converter("kimi_k3").convert_chat_completion(request)
    sampling_config = converted["sampling_config"]

    assert ("structural_tag" in sampling_config) is expect_structural_tag
    assert "json_schema" not in sampling_config
    assert (
        sampling_config.get("enable_structured_output", False)
        is expect_structural_tag
    )


def test_kimi_k3_required_uses_native_xtml_without_strict():
    """【测试场景】：Kimi-K3 在 `tool_choice="required"` 下即使 `strict=False` 也生成原生 XTML 引导。

    【背景与目的】：
    强制要求调用工具时，文法引导器必须生成 Kimi-K3 的 `<|open|>tools<|sep|>` 标签序列与工具分支。
    """
    converted = strict_converter("kimi_k3").convert_chat_completion(
        make_request(tools=make_tools(strict=False), tool_choice="required")
    )

    sampling_config = converted["sampling_config"]
    payload = json.loads(sampling_config["structural_tag"])

    assert "json_schema" not in sampling_config
    assert payload["type"] == "structural_tag"
    assert "<|open|>tools<|sep|>" in sampling_config["structural_tag"]
    assert 'tool=\\"get_weather\\"' in sampling_config["structural_tag"]


def test_kimi_k3_named_choice_filters_unselected_tools():
    """【测试场景】：Kimi-K3 指定命名工具 (Named Tool Choice) 过滤未选工具。

    【背景与目的】：
    候选包含 get_weather 与 search，指定调用 search。
    验证生成的 structural_tag 中只包含 search 工具分支，彻底排除 get_weather。
    """
    tools = make_tools(strict=False) + [{
        "type": "function",
        "function": {
            "name": "search",
            "strict": False,
            "parameters": {"type": "object"},
        },
    }]
    converted = strict_converter("kimi_k3").convert_chat_completion(
        make_request(
            tools=tools,
            tool_choice={
                "type": "function",
                "function": {"name": "search"},
            },
        )
    )

    structural_tag = converted["sampling_config"]["structural_tag"]

    assert 'tool=\\"search\\"' in structural_tag
    assert 'tool=\\"get_weather\\"' not in structural_tag


def test_kimi_k3_auto_keeps_non_strict_tool_schema_unconstrained():
    """【测试场景】：Kimi-K3 在 auto 模式下保持 non-strict 工具的参数自由生成。

    【背景与目的】：
    请求同时包含 strict 的 get_weather 与 non-strict 的 search。
    验证文法树中 get_weather 的参数体为受限 sequence，而 search 的参数体为无约束的 any_text。
    """
    tools = make_tools(strict=True) + [{
        "type": "function",
        "function": {
            "name": "search",
            "strict": False,
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }]
    converted = strict_converter("kimi_k3").convert_chat_completion(
        make_request(tools=tools, tool_choice="auto")
    )
    payload = json.loads(converted["sampling_config"]["structural_tag"])
    calls = {
        item["begin"]: item
        for item in walk_formats(payload)
        if item.get("type") == "tag"
        and isinstance(item.get("begin"), str)
        and item["begin"].startswith("<|open|>call")
    }
    strict_body = next(
        call for begin, call in calls.items() if 'tool="get_weather"' in begin
    )["content"]["elements"][2]
    non_strict_body = next(
        call for begin, call in calls.items() if 'tool="search"' in begin
    )["content"]["elements"][2]

    assert strict_body["type"] == "sequence"
    assert non_strict_body["type"] == "star"


def test_parser_without_xgrammar_model_uses_legacy_required_json(monkeypatch):
    """【测试场景】：无专属模型文法支持的解析器回退至通用 JSON Schema 约束。

    【背景与目的】：
    对于不支持 structural_tag 的解析器（Hermes 原生支持 structural_tag，此处模拟禁用），
    当设置 `tool_choice="required"` 时，验证转换器平稳回退到 `json_schema` 数组约束模式。
    """
    from openaiapi.function_call.hermes_detector import HermesDetector

    hermes_converted = strict_converter("hermes").convert_chat_completion(
        make_request(tools=make_tools(strict=True), tool_choice="required")
    )
    assert "structural_tag" in hermes_converted["sampling_config"]

    monkeypatch.setattr(HermesDetector, "supports_structural_tag", lambda self: False)
    converted = strict_converter("hermes").convert_chat_completion(
        make_request(tools=make_tools(strict=True), tool_choice="required")
    )

    sampling_config = converted["sampling_config"]
    assert "structural_tag" not in sampling_config
    assert "json_schema" in sampling_config


@pytest.mark.parametrize(
    ("tool_parser", "model_output"),
    [
        (
            "deepseek_v3",
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function"
            "<｜tool▁sep｜>get_weather\n```json\n"
            '{"city":"Beijing","unit":"celsius"}'
            "\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        ),
        (
            "deepseek_v31",
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather"
            '<｜tool▁sep｜>{"city":"Beijing","unit":"celsius"}'
            "<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        ),
        (
            "deepseek_v32",
            '\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name="get_weather">\n'
            '<｜DSML｜parameter name="city" string="true">Beijing'
            "</｜DSML｜parameter>"
            '<｜DSML｜parameter name="unit" string="true">celsius'
            "</｜DSML｜parameter></｜DSML｜invoke>\n"
            "</｜DSML｜function_calls>",
        ),
        (
            "deepseek_v4",
            '\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n'
            '<｜DSML｜parameter name="city" string="true">Beijing'
            "</｜DSML｜parameter>"
            '<｜DSML｜parameter name="unit" string="true">celsius'
            "</｜DSML｜parameter></｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>",
        ),
        (
            "deepseek_v41",
            '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Beijing'
            "</｜DSML｜ parameter>"
            '<｜DSML｜ parameter name="unit" string="true">celsius'
            "</｜DSML｜ parameter></｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>",
        ),
        (
            "kimi_k2",
            "<|tool_calls_section_begin|><|tool_call_begin|>"
            "functions.get_weather:0<|tool_call_argument_begin|>"
            '{"city":"Beijing","unit":"celsius"}'
            "<|tool_call_end|><|tool_calls_section_end|>",
        ),
        (
            "glm47",
            "<tool_call>get_weather"
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
            "<arg_key>unit</arg_key><arg_value>celsius</arg_value>"
            "</tool_call>",
        ),
    ],
)
def test_xgrammar_protocol_is_accepted_by_model_tool_parser(
    tool_parser, model_output
):
    """XGrammar 生成的模型原生协议输出能被 FunctionCallParser 准确解析。"""
    parser = FunctionCallParser(make_parsed_tools(strict=True), tool_parser)
    _, calls = parser.parse_non_stream(model_output)

    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert json.loads(calls[0].parameters) == {
        "city": "Beijing",
        "unit": "celsius",
    }


@pytest.mark.parametrize("tool_choice", [
    "required",
    {"type": "function", "function": {"name": "get_weather"}},
])
def test_forced_choice_with_structural_tag_model_is_detected(tool_choice):
    """强制选择工具模式在 ServingChat 中正确激活 structural_tag。"""
    serving = make_test_serving(tool_parser="deepseek_v3")
    request = make_request(tools=make_tools(), tool_choice=tool_choice)

    assert serving._uses_model_structural_tag(request) is True


def test_structural_tag_eligibility_for_auto_and_unsupported_parsers(monkeypatch):
    """验证解析器能力与 strict 标志对 structural_tag 适用性的判定。"""
    from openaiapi.function_call.hermes_detector import HermesDetector

    serving = make_test_serving(tool_parser="hermes")
    request = make_request(tools=make_tools(), tool_choice="required")
    assert serving._uses_model_structural_tag(request) is True

    monkeypatch.setattr(HermesDetector, "supports_structural_tag", lambda self: False)
    assert serving._uses_model_structural_tag(request) is False

    serving = make_test_serving(tool_parser="deepseek_v3")
    request = make_request(tools=make_tools(strict=False), tool_choice="auto")
    assert serving._uses_model_structural_tag(request) is False

    request = make_request(tools=make_tools(strict=True), tool_choice="auto")
    assert serving._uses_model_structural_tag(request) is True


@pytest.mark.parametrize(
    "tool_parser",
    [
        "deepseek_v3", "deepseek_v31", "deepseek_v32", "deepseek_v4",
        "deepseek_v41", "glm47", "kimi_k2",
    ],
)
def test_native_protocol_tokens_are_preserved_for_forced_choices(tool_parser):
    """强制选择工具时保留特殊协议 token (skip_special_tokens=False)。"""
    serving = make_test_serving(tool_parser=tool_parser)
    request = make_request(
        tools=make_tools(), tool_choice="required", skip_special_tokens=True
    )

    adjusted = serving._adjust_request_for_tool_parser(request, tool_parser)
    assert adjusted.skip_special_tokens is False


@pytest.mark.parametrize("tool_parser", ["deepseek_v3", "deepseek_v31"])
def test_native_protocol_tokens_remain_filtered_without_structural_tag(tool_parser):
    """未启用 structural_tag 的 non-strict auto 模式下保留 skip_special_tokens=True。"""
    serving = make_test_serving(tool_parser=tool_parser)
    request = make_request(
        tools=make_tools(strict=False),
        tool_choice="auto",
        skip_special_tokens=True,
    )

    adjusted = serving._adjust_request_for_tool_parser(request, tool_parser)
    assert adjusted.skip_special_tokens is True


@pytest.mark.parametrize("tool_parser", ["deepseek_v3", "deepseek_v31"])
def test_native_protocol_tokens_are_preserved_for_strict_auto(tool_parser):
    """strict auto 模式下启用 structural_tag 时保留特殊协议 token。"""
    serving = make_test_serving(tool_parser=tool_parser)
    request = make_request(
        tools=make_tools(strict=True),
        tool_choice="auto",
        skip_special_tokens=True,
    )

    adjusted = serving._adjust_request_for_tool_parser(request, tool_parser)
    assert adjusted.skip_special_tokens is False


def make_eos_test_serving(tool_parser, decoded_text, uses_structural_tag=True):
    serving = make_test_serving(tool_parser=tool_parser, decoded_text=decoded_text)
    serving._uses_model_structural_tag = lambda _request: uses_structural_tag
    return serving


@pytest.mark.asyncio
async def test_deepseek_v4_non_streaming_response_splits_reasoning_content():
    """DeepSeek-V4 非流式响应正确分离 reasoning_content 与 content。"""
    serving = make_test_serving(
        reasoning_parser="deepseek_v4",
        enable_auto_tool_choice=False,
        decoded_text="reasoning text</think>final answer",
    )
    serving._uses_model_structural_tag = lambda _request: False

    status = SimpleNamespace(OK=lambda: True)
    output = SimpleNamespace(output_tokens=[[1]], logprobs=None)
    timing = SimpleNamespace(
        preprocess_time_ms=0,
        waiting_time_ms=0,
        encoder_time_ms=0,
        encoder_send_time_ms=0,
        encoder_queue_time_ms=0,
        encoder_encode_time_ms=0,
        encoder_recv_time_ms=0,
    )
    request = make_request(chat_template_kwargs={"thinking": True})

    response = await serving._build_chat_response(
        [(status, output, timing)],
        request_id="request-id",
        model_name="test-model",
        request=request,
        prompt_tokens_per_request=[0],
    )

    message = response.choices[0].message
    assert message.reasoning_content == "reasoning text"
    assert message.content == "final answer"
    assert "</think>" not in message.content
    assert response.choices[0].finish_reason == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_parser", ["deepseek_v3", "deepseek_v31"])
@pytest.mark.parametrize("no_stop_trim", [False, True])
async def test_full_response_eos_is_scoped_to_structural_tag(
    tool_parser, no_stop_trim
):
    """非流式响应基于 stop_token_ids 与 no_stop_trim 剥离末尾 EOS，中间出现的 EOS 不被误伤。"""
    eos_token = _EOS_SENTENCE_TOKEN
    token_map = {1: "before", _EOS_TOKEN_ID: eos_token, 2: "after"}
    serving = make_eos_test_serving(
        tool_parser, token_map, uses_structural_tag=True
    )

    status = SimpleNamespace(OK=lambda: True)
    output = SimpleNamespace(
        output_tokens=[[1, _EOS_TOKEN_ID, 2, _EOS_TOKEN_ID]],
        finish_reasons=["stop"],
        matched_stop=[None],
        logprobs=None,
    )
    timing = SimpleNamespace(
        preprocess_time_ms=0,
        waiting_time_ms=0,
        encoder_time_ms=0,
        encoder_send_time_ms=0,
        encoder_queue_time_ms=0,
        encoder_encode_time_ms=0,
        encoder_recv_time_ms=0,
    )
    request = make_request(
        tools=make_tools(strict=True),
        tool_choice="auto",
        skip_special_tokens=False,
        no_stop_trim=no_stop_trim,
    )

    response = await serving._build_chat_response(
        [(status, output, timing)],
        request_id="request-id",
        model_name="test-model",
        request=request,
        prompt_tokens_per_request=[0],
    )

    expected = (
        f"before{eos_token}after{eos_token}"
        if no_stop_trim
        else f"before{eos_token}after"
    )
    assert response.choices[0].message.content == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_parser", ["deepseek_v32", "deepseek_v4", "deepseek_v41"]
)
@pytest.mark.parametrize("tool_choice", ["auto", None])
async def test_full_response_eos_is_filtered_for_auto_tool_choice(
    tool_parser, tool_choice
):
    eos_token = _EOS_SENTENCE_TOKEN
    expected_content = "老板，创意图片已生成。\n\n```<yyb-product>\n卡片\n```"
    token_map = {1: expected_content, _EOS_TOKEN_ID: eos_token}
    serving = make_eos_test_serving(
        tool_parser, token_map, uses_structural_tag=False
    )

    status = SimpleNamespace(OK=lambda: True)
    output = SimpleNamespace(
        output_tokens=[[1, _EOS_TOKEN_ID]],
        finish_reasons=["stop"],
        matched_stop=[None],
        logprobs=None,
    )
    timing = SimpleNamespace(
        preprocess_time_ms=0,
        waiting_time_ms=0,
        encoder_time_ms=0,
        encoder_send_time_ms=0,
        encoder_queue_time_ms=0,
        encoder_encode_time_ms=0,
        encoder_recv_time_ms=0,
    )
    request = make_request(
        tools=make_tools(strict=False),
        tool_choice=tool_choice,
        skip_special_tokens=False,
    )

    response = await serving._build_chat_response(
        [(status, output, timing)],
        request_id="request-id",
        model_name="test-model",
        request=request,
        prompt_tokens_per_request=[0],
    )

    assert response.choices[0].message.content == expected_content
    assert eos_token not in response.choices[0].message.content


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_parser", ["deepseek_v3", "deepseek_v31"])
async def test_structural_tag_streaming_does_not_emit_trailing_eos(tool_parser):
    """流式输出在开启 structural_tag 且 skip_special_tokens=False 时剥离末尾 EOS token。"""
    eos_token = _EOS_SENTENCE_TOKEN
    token_map = {1: "plain text", _EOS_TOKEN_ID: eos_token}
    serving = make_eos_test_serving(tool_parser, token_map)
    request = make_request(
        tools=make_tools(strict=True),
        tool_choice="auto",
        stream=True,
        skip_special_tokens=False,
    )

    async def outputs():
        yield SimpleNamespace(output_tokens=[[1]], finish_reasons=[""])
        yield SimpleNamespace(
            output_tokens=[[1, _EOS_TOKEN_ID]],
            finish_reasons=["stop"],
            matched_stop=[None],
        )

    chunks = [
        chunk async for chunk in serving._generate_chat_stream(
            outputs(),
            request_id="request-id",
            model_name="test-model",
            tokenizer=serving.tokenizer,
            request=request,
            prompt_tokens_count=[0],
        )
    ]
    content = ""
    for chunk in chunks:
        for line in chunk.splitlines():
            if not line.startswith("data: {"):
                continue
            payload = json.loads(line.removeprefix("data: "))
            content += payload["choices"][0]["delta"].get("content", "")

    assert content == "plain text"
    assert eos_token not in "".join(chunks)


@pytest.mark.parametrize(
    ("tool_parser", "chunks_list"),
    [
        (
            "deepseek_v3",
            [
                "<｜tool▁calls▁begin｜>",
                "<｜tool▁call▁begin｜>",
                *"function",
                "<｜tool▁sep｜>",
                *'get_weather\n```json\n{"city":"Beijing","unit":"celsius"}\n```',
                "<｜tool▁call▁end｜>",
                "<｜tool▁calls▁end｜>",
            ],
        ),
        (
            "deepseek_v31",
            [
                "<｜tool▁calls▁begin｜>",
                "<｜tool▁call▁begin｜>",
                *"get_weather",
                "<｜tool▁sep｜>",
                *'{"city":"Beijing","unit":"celsius"}',
                "<｜tool▁call▁end｜>",
                "<｜tool▁calls▁end｜>",
            ],
        ),
        (
            "kimi_k2",
            [
                "<|tool_calls_section_begin|>",
                "<|tool_call_begin|>",
                *"functions.get_weather:0",
                "<|tool_call_argument_begin|>",
                *'{"city":"Beijing","unit":"celsius"}',
                "<|tool_call_end|>",
                "<|tool_calls_section_end|>",
            ],
        ),
        (
            "deepseek_v32",
            list(
                '\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name="get_weather">\n'
                '<｜DSML｜parameter name="city" string="true">Beijing</｜DSML｜parameter>'
                '<｜DSML｜parameter name="unit" string="true">celsius</｜DSML｜parameter>'
                '</｜DSML｜invoke>\n</｜DSML｜function_calls>'
            ),
        ),
    ],
)
def test_structural_tag_streaming_accepts_split_markers_without_token_ids(
    tool_parser, chunks_list
):
    """流式分片输入即使无 token_id 辅助也能通过 FunctionCallParser 拼出完整工具调用。"""
    parser = FunctionCallParser(make_parsed_tools(strict=True), tool_parser)
    name_seen = False
    argument_parts = []
    content_parts = []

    for chunk in chunks_list:
        normal_text, calls = parser.parse_stream_chunk(chunk)
        if normal_text:
            content_parts.append(normal_text)
        for tool_call in calls:
            if tool_call.name:
                name_seen = True
                assert tool_call.name == "get_weather"
            if tool_call.parameters:
                argument_parts.append(tool_call.parameters)

    end_text, end_calls = parser.parse_stream_end()
    if end_text:
        content_parts.append(end_text)
    for tool_call in end_calls:
        if tool_call.name:
            name_seen = True
            assert tool_call.name == "get_weather"
        if tool_call.parameters:
            argument_parts.append(tool_call.parameters)

    assert name_seen is True
    assert json.loads("".join(argument_parts)) == {
        "city": "Beijing",
        "unit": "celsius",
    }
    assert "".join(content_parts) == ""


@pytest.mark.parametrize("tool_parser", ["deepseek_v32", "kimi_k3"])
def test_structural_tag_streaming_flushes_unmatched_marker_prefix(tool_parser):
    """流式生成中疑似控制标签前缀在未匹配成功并结束时被正确 flush 释放。"""
    parser = FunctionCallParser(make_parsed_tools(strict=True), tool_parser)

    normal, calls = parser.parse_stream_chunk("plain<")
    assert calls == []

    end_normal, end_calls = parser.parse_stream_end()
    assert normal + end_normal == "plain<"
    assert end_calls == []


def test_long_unclosed_tool_call_stream_completes_cleanly():
    """长文本未闭合工具块流式输入不误吐，闭合后能完整产出工具调用。"""
    parser = FunctionCallParser(make_parsed_tools(strict=True), "deepseek_v31")
    prefix = '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city":"'
    normal, calls = parser.parse_stream_chunk(prefix + "x" * 4096)
    assert normal == ""
    assert any(c.name == "get_weather" for c in calls)

    normal2, calls2 = parser.parse_stream_chunk('","unit":"celsius"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>')
    assert normal2 == ""
    full_args = "".join(c.parameters for c in calls + calls2 if c.parameters)
    assert json.loads(full_args) == {"city": "x" * 4096, "unit": "celsius"}


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v4", "deepseek_v41", "deepseek_v3", "deepseek_v31"])
@pytest.mark.parametrize("choice", ["auto", None])
@pytest.mark.parametrize("parallel", [False, True, None, "omitted"])
def test_non_strict_auto_parallel_constraint_selection(parser, choice, parallel):
    """非 strict auto 只在显式禁止并行时新增文法，Serving 选择与采样一致。"""
    kwargs = {} if parallel == "omitted" else {"parallel_tool_calls": parallel}
    request = make_request(tools=make_tools(strict=False), tool_choice=choice, **kwargs)
    converter = strict_converter(parser)
    config = converter.convert_chat_completion(request)["sampling_config"]
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.config = converter.config
    serving.tool_call_parser_name = resolve_tool_call_parser_name(parser)
    expected = (parser == "kimi_k3") or (parallel is False)
    assert ("structural_tag" in config) is expected
    assert serving._uses_model_structural_tag(request) is expected
    assert request.tool_choice == ("auto" if choice is None else choice)


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v4", "deepseek_v41", "deepseek_v3", "deepseek_v31"])
@pytest.mark.parametrize("choice", ["auto", None])
@pytest.mark.parametrize("strict,parallel", [(True, False), (True, "omitted"), (False, False), (False, "omitted")])
@pytest.mark.parametrize("response_format", [
    {"type": "json_object"},
    {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "integer"}}},
])
def test_auto_json_response_format_selection(parser, choice, strict, parallel, response_format):
    """DeepSeek V4.1 使用 OR(工具调用, JSON 答案) 联合文法，其他模型 JSON 正文优先；采样与解析器选择一致。"""
    kwargs = {} if parallel == "omitted" else {"parallel_tool_calls": parallel}
    request = make_request(tools=make_tools(strict=strict), tool_choice=choice,
                           response_format=response_format, **kwargs)
    converter = strict_converter(parser)
    config = converter.convert_chat_completion(request)["sampling_config"]
    expected = (response_format["json_schema"]["schema"]
                if response_format["type"] == "json_schema" else {"type": "object"})
    joint = parser == "deepseek_v41"
    assert config["enable_structured_output"] is True
    if joint:
        assert set(config) & {"structural_tag", "json_schema", "regex", "grammar"} == {"structural_tag"}
        tag_format = json.loads(config["structural_tag"])["format"]
        assert tag_format["type"] == "or"
        assert tag_format["elements"][1]["type"] == "json_schema"
        assert tag_format["elements"][1]["json_schema"] == expected
    else:
        assert set(config) & {"structural_tag", "json_schema", "regex", "grammar"} == {"json_schema"}
        assert json.loads(config["json_schema"]) == expected
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.config = converter.config
    serving.tool_call_parser_name = resolve_tool_call_parser_name(parser)
    assert serving._uses_model_structural_tag(request) is joint
    if parser in ("deepseek_v3", "deepseek_v31"):
        assert serving._adjust_request_for_tool_parser(request, parser).skip_special_tokens is True
    assert request.tool_choice == ("auto" if choice is None else choice)
    assert request.tools[0].function.strict is strict
    if parallel != "omitted":
        assert request.parallel_tool_calls is parallel


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("response_format", [
    {"type": "json_object"},
    {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "integer"}}},
    {"type": "text"},
    None,
])
def test_auto_response_format_and_user_structural_tag_selection(parser, response_format):
    """两个入口同时提供约束时，JSON 正文优先（V4.1 为联合文法）；缺省或 text 则使用用户 Structural Tag。"""
    tag = {"type": "structural_tag", "format": {"type": "const_string", "value": "ok"}}
    request = make_request(tools=make_tools(), tool_choice="auto", parallel_tool_calls=False,
                           response_format=response_format, structured_outputs={"structural_tag": tag})
    converter = strict_converter(parser)
    config = converter.convert_chat_completion(request)["sampling_config"]
    joint = False
    if response_format is not None and response_format["type"] != "text":
        expected = (response_format["json_schema"]["schema"]
                    if response_format["type"] == "json_schema" else {"type": "object"})
        joint = parser == "deepseek_v41"
        if joint:
            assert set(config) & {"structural_tag", "json_schema", "regex", "grammar"} == {"structural_tag"}
            assert json.loads(config["structural_tag"])["format"]["elements"][1]["json_schema"] == expected
        else:
            assert set(config) & {"structural_tag", "json_schema", "regex", "grammar"} == {"json_schema"}
            assert json.loads(config["json_schema"]) == expected
    else:
        assert set(config) & {"structural_tag", "json_schema", "regex", "grammar"} == {"structural_tag"}
        assert json.loads(config["structural_tag"]) == tag
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.config = converter.config
    serving.tool_call_parser_name = resolve_tool_call_parser_name(parser)
    assert serving._uses_model_structural_tag(request) is joint
    assert config["enable_structured_output"] is True


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("extra", [
    {"structured_outputs": {"json": {"type": "string"}}},
    {"structured_outputs": {"regex": "yes|no"}},
    {"structured_outputs": {"grammar": 'root ::= "ok"'}},
    {"structured_output_regex": "[0-9]+"},
])
def test_auto_body_format_keeps_native_tool_constraint(parser, strict, extra):
    """扩展正文格式保持原有工具优先级，不重写模型原生文法。"""
    base = dict(tools=make_tools(strict=strict), tool_choice="auto", parallel_tool_calls=False)
    converter = strict_converter(parser)
    expected = converter.convert_chat_completion(make_request(**base))["sampling_config"]["structural_tag"]
    config = converter.convert_chat_completion(make_request(**base, **extra))["sampling_config"]
    assert set(config) & {"structural_tag", "json_schema", "regex", "grammar"} == {"structural_tag"}
    assert config["structural_tag"] == expected


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v3", "deepseek_v31", "deepseek_v41"])
def test_auto_user_structural_tag_keeps_original_selection(parser):
    """不能组合的原生格式保留原约束，解析器调整与 Serving 使用相同判断。"""
    body_format = {"type": "structural_tag", "format": {"type": "const_string", "value": "ok"}}
    request = make_request(tools=make_tools(), tool_choice="auto", parallel_tool_calls=False,
                           response_format=body_format)
    converter = strict_converter(parser)
    assert json.loads(converter.convert_chat_completion(request)["sampling_config"]["structural_tag"]) == body_format
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.config = converter.config
    serving.tool_call_parser_name = resolve_tool_call_parser_name(parser)
    assert not serving._uses_model_structural_tag(request)
    if parser in ("deepseek_v3", "deepseek_v31"):
        assert serving._adjust_request_for_tool_parser(request, parser).skip_special_tokens is True


@pytest.mark.parametrize("parallel", [False, True, None])
def test_legacy_required_limits_array_length(parallel):
    """legacy required 数组限制一次调用，指定函数继续使用参数对象。"""
    request = make_request(tools=make_tools(), tool_choice="required", parallel_tool_calls=parallel)
    config = RequestConverter().convert_chat_completion(request)["sampling_config"]
    schema = json.loads(config["json_schema"])
    assert schema.get("maxItems") == (1 if parallel is False else None)
    request.tool_choice = ChatCompletionRequest.model_validate({
        "messages": [], "tools": make_tools(), "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
    }).tool_choice
    assert RequestConverter()._get_guided_json_from_tool(request) == request.tools[0].function.parameters


@pytest.mark.parametrize("parser,tools,choice,enabled,disable_tag", [
    ("kimi_k3", [], "none", True, False),
    ("kimi_k3", make_tools(strict=False), "none", True, False),
    ("hermes", make_tools(strict=False), "auto", True, True),
    ("kimi_k3", make_tools(strict=False), "auto", False, False),
])
def test_parallel_false_keeps_ineligible_requests_unconstrained(
    parser, tools, choice, enabled, disable_tag, monkeypatch
):
    if disable_tag:
        from openaiapi.function_call.hermes_detector import HermesDetector

        monkeypatch.setattr(HermesDetector, "supports_structural_tag", lambda self: False)
    request = make_request(tools=tools, tool_choice=choice, parallel_tool_calls=False)
    converter = RequestConverter(OpenAIConfig(tool_call_parser=parser, enable_auto_tool_choice=enabled))
    assert "structural_tag" not in converter.convert_chat_completion(request)["sampling_config"]


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v4", "deepseek_v41"])
def test_auto_json_schema_string_keeps_native_tool_constraint(parser):
    """正文 Schema 字符串不改变模型原生工具文法。"""
    base = dict(tools=make_tools(strict=False), tool_choice="auto", parallel_tool_calls=False)
    converter = strict_converter(parser)
    expected = converter.convert_chat_completion(make_request(**base))["sampling_config"]["structural_tag"]
    request = make_request(**base, structured_outputs={"json": '{"type":"integer"}'})
    assert converter.convert_chat_completion(request)["sampling_config"]["structural_tag"] == expected



def test_explicit_null_tool_choice_normalizes_like_omitted():
    """显式传入 tool_choice=None 时归一化为 auto/none，并标记 _tool_choice_explicit=False。"""
    req_with_tools = ChatCompletionRequest.model_validate(
        {
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": make_tools(strict=False),
            "tool_choice": None,
        }
    )
    assert req_with_tools.tool_choice == "auto"
    assert req_with_tools._tool_choice_explicit is False

    req_sys_tools = ChatCompletionRequest.model_validate(
        {
            "model": "test",
            "messages": [
                {"role": "system", "content": "sys", "tools": make_tools(strict=False)},
                {"role": "user", "content": "hi"},
            ],
            "tool_choice": None,
        }
    )
    assert req_sys_tools.tool_choice == "auto"
    assert req_sys_tools._tool_choice_explicit is False

    req_without_tools = ChatCompletionRequest.model_validate(
        {
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": None,
        }
    )
    assert req_without_tools.tool_choice == "none"
    assert req_without_tools._tool_choice_explicit is False


def test_top_level_regex_and_ebnf_wire_into_sampling_config_priority():
    """顶层 request.regex / request.ebnf 接入 structured outputs 互斥优先级链。"""
    req_regex = make_request(regex="[a-z]+")
    cfg_regex = RequestConverter().convert_chat_completion(req_regex)["sampling_config"]
    assert cfg_regex["enable_structured_output"] is True
    assert cfg_regex["regex"] == "[a-z]+"
    assert "grammar" not in cfg_regex

    req_ebnf = make_request(ebnf='root ::= "yes" | "no"')
    cfg_ebnf = RequestConverter().convert_chat_completion(req_ebnf)["sampling_config"]
    assert cfg_ebnf["enable_structured_output"] is True
    assert cfg_ebnf["grammar"] == 'root ::= "yes" | "no"'
    assert "regex" not in cfg_ebnf

    req_both = make_request(
        regex="[0-9]+",
        ebnf='root ::= "yes"',
        structured_output_regex="fallback",
    )
    cfg_both = RequestConverter().convert_chat_completion(req_both)["sampling_config"]
    assert cfg_both["regex"] == "[0-9]+"
    assert "grammar" not in cfg_both

    req_text_rf = make_request(response_format={"type": "text"}, ebnf='root ::= "ok"')
    cfg_text_rf = RequestConverter().convert_chat_completion(req_text_rf)["sampling_config"]
    assert cfg_text_rf["grammar"] == 'root ::= "ok"'


@pytest.mark.parametrize("tool_choice", ["required", {"type": "function", "function": {"name": "get_weather"}}])
@pytest.mark.parametrize(
    "constraint_kwargs",
    [
        {"response_format": {"type": "json_object"}},
        {"regex": "[0-9]+"},
        {"ebnf": 'root ::= "ok"'},
    ],
)
def test_forced_tool_choice_silently_overrides_body_constraints(tool_choice, constraint_kwargs):
    """required / named tool_choice 与正文格式约束同时传入时按优先级静默覆盖且仅保留单一约束。"""
    req = make_request(tools=make_tools(strict=True), tool_choice=tool_choice, **constraint_kwargs)
    cfg = strict_converter("deepseek_v41").convert_chat_completion(req)["sampling_config"]
    assert cfg["enable_structured_output"] is True
    active = set(cfg) & {"structural_tag", "json_schema", "regex", "grammar"}
    assert active == {"structural_tag"}

    # Fallback path without structural tag parser: body constraint silently wins over legacy json_tool.
    legacy_cfg = RequestConverter(OpenAIConfig()).convert_chat_completion(req)["sampling_config"]
    legacy_active = set(legacy_cfg) & {"structural_tag", "json_schema", "regex", "grammar"}
    assert len(legacy_active) == 1


@pytest.mark.parametrize("role", ["system", "developer"])
def test_message_level_tools_pipeline_and_recipe_encode(role):
    """system/developer 消息级 tools 全链路触发结构化约束、parser 激活、pre_normalize 与 encode_messages。"""
    from openaiapi.parser import deepseek_recipe_renderer
    from openaiapi.chat_encoding.serving_deepseek_recipe import DeepSeekRecipeChatEncodingAdapter

    req = ChatCompletionRequest.model_validate(
        {
            "model": "test",
            "messages": [
                {"role": role, "content": "sys", "tools": make_tools(strict=True)},
                {"role": "user", "content": "weather?"},
            ],
        }
    )
    assert req.tool_choice == "auto"

    converter = strict_converter("deepseek_v41")
    cfg = converter.convert_chat_completion(req)["sampling_config"]
    assert cfg["enable_structured_output"] is True
    assert "structural_tag" in cfg

    serving = make_test_serving("deepseek_v41")
    assert serving._uses_model_structural_tag(req) is True
    assert serving._adjust_request_for_tool_parser(req, "deepseek_v41").skip_special_tokens is False
    hooks = serving._build_chat_output_hooks()
    assert hooks.tool_call_parsing_active(req) is True

    raw_body = {
        "messages": [
            {"role": role, "content": "sys", "tools": make_tools(strict=True)},
            {"role": "user", "content": "weather?"},
        ],
        "thinking": False,
        "tool_choice": "required",
    }
    normalized = deepseek_recipe_renderer.pre_normalize(raw_body)
    assert normalized["tool_choice"] == "auto"
    assert normalized["messages"][0]["role"] == "system"
    assert normalized["messages"][0]["tools"]

    normalized_none = deepseek_recipe_renderer.pre_normalize({**raw_body, "tool_choice": "none"})
    assert "tool_choice" not in normalized_none
    assert "tools" not in normalized_none["messages"][0]

    captured = []

    class FakeRecipe:
        def encode(self, body, **_kwargs):
            captured.append(body)
            return [1, 2, 3]

    adapter = DeepSeekRecipeChatEncodingAdapter.__new__(DeepSeekRecipeChatEncodingAdapter)
    adapter._spec = "dsv41"
    adapter._default_effort = None
    adapter._hooks = hooks
    adapter.deepseek_recipe = FakeRecipe()

    ids = adapter.encode_messages(
        messages=[],
        request=req,
        tools=None,
        thinking=False,
        image_data=[],
    )
    assert ids == [1, 2, 3]
    assert captured[0]["tool_choice"] == "auto"
    assert captured[0]["messages"][0]["tools"][0]["function"]["name"] == "get_weather"


def test_spaces_between_special_tokens_priority_and_kimi_k3_override():
    """chat_template_kwargs.spaces_between_special_tokens 优先，且 kimi_k3 强制保持 False。"""
    req = make_request(
        spaces_between_special_tokens=True,
        chat_template_kwargs={"spaces_between_special_tokens": False},
    )
    cfg = RequestConverter().convert_chat_completion(req)["sampling_config"]
    assert cfg["spaces_between_special_tokens"] is False
    assert KsanaOpenAIServingChat._resolve_spaces_between_special_tokens(req) is False

    k3_serving = make_test_serving("kimi_k3")
    k3_req = make_request(
        spaces_between_special_tokens=True,
        chat_template_kwargs={"spaces_between_special_tokens": True},
    )
    k3_serving._adjust_request_for_tool_parser(k3_req, "kimi_k3")
    assert k3_req.spaces_between_special_tokens is False
    assert KsanaOpenAIServingChat._resolve_spaces_between_special_tokens(k3_req) is False
    k3_cfg = RequestConverter(k3_serving.config).convert_chat_completion(k3_req)["sampling_config"]
    assert k3_cfg["spaces_between_special_tokens"] is False
