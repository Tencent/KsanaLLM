# Copyright 2026 Tencent Inc.  All rights reserved.

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from openaiapi.openai_protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    StructuredOutputsParams,
)
from openaiapi.openai_adapter import OpenAIConfig
from openaiapi.reasoning import ReasoningParserManager
from openaiapi.request_converter import RequestConverter
from openaiapi.serving_chat import KsanaOpenAIServingChat
from openaiapi.tool_parsers import ToolParserManager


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
        ("llama3_json", '{\\"name\\": '),
        ("llama4_json", '{\\"name\\": '),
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
        "openaiapi.tool_parsers.structural_tag.get_model_structural_tag",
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
        pytest.param("auto", False, False, id="auto-non-strict"),
        pytest.param("omitted", False, False, id="omitted-non-strict"),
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
    assert non_strict_body["type"] == "any_text"


def test_parser_without_xgrammar_model_uses_legacy_required_json():
    """【测试场景】：无专属模型文法支持的解析器 (如 hermes) 回退至通用 JSON Schema 约束。

    【背景与目的】：
    对于不支持模型定制 structural_tag 的解析器，当设置 `tool_choice="required"` 时，
    验证转换器平稳回退到传统 `json_schema` 数组约束模式。
    """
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
        (
            "llama3_json",
            '{"name": "get_weather", "parameters": '
            '{"city":"Beijing","unit":"celsius"}}',
        ),
    ],
)
def test_xgrammar_protocol_is_accepted_by_model_tool_parser(
    monkeypatch, tool_parser, model_output
):
    """【测试场景】：XGrammar 生成的模型原生协议输出被各 ToolParser 准确解析。

    【背景与目的】：
    验证由 XGrammar 引导生成的数据（涵盖 DeepSeek v3/v3.1/v3.2/v4, Kimi-K2, GLM-4.7, Llama 等）
    能够被对应的工具解析器无损解析出函数名 `get_weather` 和相应 JSON 参数。
    """
    parser_cls = ToolParserManager.get_tool_parser(tool_parser)
    for attribute in (
        "tool_calls_start_token_id",
        "tool_calls_end_token_id",
        "tool_call_start_token_id",
        "tool_call_end_token_id",
    ):
        if hasattr(parser_cls, attribute):
            monkeypatch.setattr(parser_cls, attribute, 1)

    parsed = parser_cls().extract_tool_calls(
        model_output,
        make_request(tools=make_tools(strict=True), tool_choice="required"),
    )

    assert parsed.tools_called is True
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].function.name == "get_weather"
    assert json.loads(parsed.tool_calls[0].function.arguments) == {
        "city": "Beijing",
        "unit": "celsius",
    }


@pytest.mark.parametrize("tool_choice", [
    "required",
    {"type": "function", "function": {"name": "get_weather"}},
])
def test_forced_choice_with_structural_tag_model_is_detected(
        tool_choice, monkeypatch):
    """【测试场景】：强制选择工具模式被正确识别为激活 structural_tag。

    【背景与目的】：
    验证在 ServingChat 的 `_uses_model_structural_tag` 判定中，
    `required` 或指名特定函数的 tool_choice 均被判定为 True。
    """
    monkeypatch.setattr(
        "openaiapi.tool_parsers.structural_tag.get_model_structural_tag",
        object(),
    )
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.config = SimpleNamespace(enable_auto_tool_choice=True)
    serving.tool_parser = ToolParserManager.get_tool_parser("deepseek_v3")
    request = make_request(tools=make_tools(), tool_choice=tool_choice)

    assert serving._uses_model_structural_tag(request) is True


def test_structural_tag_eligibility_for_auto_and_unsupported_parsers(
        monkeypatch):
    """【测试场景】：解析器能力与 strict 标志对 structural_tag 适用性的判定。

    【背景与目的】：
    验证：
    1. 不支持 structural_tag 的解析器（如 hermes）即使 required 也返回 False；
    2. 支持的解析器在 `strict=False` 的 auto 请求下返回 False；
    3. 支持的解析器在 `strict=True` 的 auto 请求下返回 True。
    """
    monkeypatch.setattr(
        "openaiapi.tool_parsers.structural_tag.get_model_structural_tag",
        object(),
    )
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.config = SimpleNamespace(enable_auto_tool_choice=True)

    serving.tool_parser = ToolParserManager.get_tool_parser("hermes")
    request = make_request(tools=make_tools(), tool_choice="required")
    assert serving._uses_model_structural_tag(request) is False

    serving.tool_parser = ToolParserManager.get_tool_parser("deepseek_v3")
    request = make_request(tools=make_tools(strict=False), tool_choice="auto")
    assert serving._uses_model_structural_tag(request) is False

    request = make_request(tools=make_tools(strict=True), tool_choice="auto")
    assert serving._uses_model_structural_tag(request) is True


@pytest.mark.parametrize(
    "tool_parser",
    [
        "deepseek_v3", "deepseek_v31", "deepseek_v32", "deepseek_v4",
        "deepseek_v41", "glm47", "kimi_k2"
    ],
)
def test_native_protocol_tokens_are_preserved_for_forced_choices(
    monkeypatch, tool_parser
):
    """【测试场景】：强制选择工具时，请求中的特殊协议 token 不被过滤 (`skip_special_tokens=False`)。

    【背景与目的】：
    当启用结构化文法生成时，模型必须保留协议特殊 token（如 tool_calls 起始标签），
    验证 `adjust_request` 自动将 `skip_special_tokens` 重置为 False。
    """
    monkeypatch.setattr(
        "openaiapi.tool_parsers.structural_tag.get_model_structural_tag",
        object(),
    )
    parser_cls = ToolParserManager.get_tool_parser(tool_parser)
    for attribute in ("tool_calls_start_token_id", "tool_calls_end_token_id"):
        if hasattr(parser_cls, attribute):
            monkeypatch.setattr(parser_cls, attribute, 1)

    request = make_request(
        tools=make_tools(), tool_choice="required", skip_special_tokens=True
    )

    adjusted = parser_cls().adjust_request(request)

    assert adjusted.skip_special_tokens is False


@pytest.mark.parametrize("tool_parser", ["deepseek_v3", "deepseek_v31"])
def test_native_protocol_tokens_remain_filtered_without_structural_tag(
        monkeypatch, tool_parser):
    """【测试场景】：未启用 structural_tag 的 non-strict auto 模式下保留原生 `skip_special_tokens=True`。

    【背景与目的】：
    未受结构化标签引导时，验证 `adjust_request` 不擅自修改客户端的 `skip_special_tokens` 设置。
    """
    parser_cls = ToolParserManager.get_tool_parser(tool_parser)
    for attribute in ("tool_calls_start_token_id", "tool_calls_end_token_id"):
        monkeypatch.setattr(parser_cls, attribute, 1)

    request = make_request(
        tools=make_tools(strict=False),
        tool_choice="auto",
        skip_special_tokens=True,
    )

    adjusted = parser_cls().adjust_request(request)

    assert adjusted.skip_special_tokens is True


@pytest.mark.parametrize("tool_parser", ["deepseek_v3", "deepseek_v31"])
def test_native_protocol_tokens_are_preserved_for_strict_auto(
        monkeypatch, tool_parser):
    """【测试场景】：strict auto 模式下启用 structural_tag，保留特殊协议 token。

    【背景与目的】：
    验证在 strict 工具开启时，`adjust_request` 能够检测到 structural_tag 生效，
    从而将 `skip_special_tokens` 设为 False 确保协议标签能够被解析器捕获。
    """
    monkeypatch.setattr(
        "openaiapi.tool_parsers.structural_tag.get_model_structural_tag",
        object(),
    )
    parser_cls = ToolParserManager.get_tool_parser(tool_parser)
    for attribute in ("tool_calls_start_token_id", "tool_calls_end_token_id"):
        monkeypatch.setattr(parser_cls, attribute, 1)

    request = make_request(
        tools=make_tools(strict=True),
        tool_choice="auto",
        skip_special_tokens=True,
    )

    adjusted = parser_cls().adjust_request(request)

    assert adjusted.skip_special_tokens is False


def make_eos_test_serving(
        monkeypatch, tool_parser, decoded_text, uses_structural_tag=True):
    parser_cls = ToolParserManager.get_tool_parser(tool_parser)
    for attribute in ("tool_calls_start_token_id", "tool_calls_end_token_id"):
        # Not all parsers (e.g. deepseek_v32/v4) define these token ids.
        monkeypatch.setattr(parser_cls, attribute, 1, raising=False)

    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.tool_parser = parser_cls
    serving.reasoning_parser = None
    serving.tool_call_id_type = "random"
    serving.response_role = "assistant"
    serving.config = SimpleNamespace(enable_auto_tool_choice=True)
    serving.tokenizer = SimpleNamespace(
        decode=lambda _token_ids, skip_special_tokens=False, **_kwargs: decoded_text)
    serving._uses_model_structural_tag = lambda _request: uses_structural_tag
    return serving, parser_cls


@pytest.mark.asyncio
async def test_deepseek_v4_non_streaming_response_splits_reasoning_content(
        monkeypatch):
    """【测试场景】：DeepSeek-V4 非流式完整响应中 reasoning_content 与 content 的切分。

    【背景与目的】：
    验证服务层 generator 调用 `reasoning_parser` 处理模型解码文本后，
    能将思考正文赋值给 `message.reasoning_content`，最终回答赋值给 `message.content`，
    且 content 中不残留 `</think>` 标签。
    """
    parser_cls = ReasoningParserManager.get_reasoning_parser("deepseek_v4")
    monkeypatch.setattr(parser_cls, "think_start_token_id", 1)
    monkeypatch.setattr(parser_cls, "think_end_token_ids", [2])

    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.tool_parser = None
    serving.reasoning_parser = parser_cls
    serving.tool_call_id_type = "random"
    serving.response_role = "assistant"
    serving.config = SimpleNamespace(
        enable_auto_tool_choice=False,
        reasoning_parser="deepseek_v4",
    )
    serving.tokenizer = SimpleNamespace(
        decode=lambda _token_ids, skip_special_tokens=False, **_kwargs:
            "reasoning text</think>final answer"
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

    response = await serving._chat_completion_full_generator(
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
@pytest.mark.parametrize("uses_structural_tag", [True, False])
async def test_full_response_eos_is_scoped_to_structural_tag(
        monkeypatch, tool_parser, uses_structural_tag):
    """【测试场景】：完整非流式响应中结尾 EOS 标签的裁剪（仅在 structural_tag 启用时剥离末尾 EOS）。

    【背景与目的】：
    验证当开启 structural_tag 时，由于 `skip_special_tokens=False`，服务端在完成生成时会剥离末尾的
    `<｜end▁of▁sentence｜>`，而中间出现的 EOS（如果有）不被误伤。
    """
    eos_token = "<｜end▁of▁sentence｜>"
    decoded_text = f"before{eos_token}after{eos_token}"
    serving, parser_cls = make_eos_test_serving(
        monkeypatch, tool_parser, decoded_text, uses_structural_tag)
    assert parser_cls.EOS_Token == eos_token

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
    request = make_request(
        tools=make_tools(strict=uses_structural_tag), tool_choice="auto")

    response = await serving._chat_completion_full_generator(
        [(status, output, timing)],
        request_id="request-id",
        model_name="test-model",
        request=request,
        prompt_tokens_per_request=[0],
    )

    expected = (
        f"before{eos_token}after" if uses_structural_tag else decoded_text)
    assert response.choices[0].message.content == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_parser", ["deepseek_v32", "deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("tool_choice", ["auto", None])
async def test_full_response_eos_is_filtered_for_auto_tool_choice(
        monkeypatch, tool_parser, tool_choice):
    # Auto tool choice (non structural-tag): the DSML parser strips the EOS
    # token from the decoded text, and the filtered content must be used
    # instead of the raw decoded text.
    eos_token = "<｜end▁of▁sentence｜>"
    expected_content = "老板，创意图片已生成。\n\n```<yyb-product>\n卡片\n```"
    decoded_text = expected_content + eos_token
    serving, _ = make_eos_test_serving(
        monkeypatch, tool_parser, decoded_text, uses_structural_tag=False)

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
    request = make_request(
        tools=make_tools(strict=False), tool_choice=tool_choice)

    response = await serving._chat_completion_full_generator(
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
async def test_structural_tag_streaming_does_not_emit_trailing_eos(
        monkeypatch, tool_parser):
    """【测试场景】：流式输出在开启 structural_tag 时不向客户端输出末尾 EOS 标签。

    【背景与目的】：
    验证流式分块传输时，末尾追加的 `<｜end▁of▁sentence｜>` 会被流式过滤机制正确拦截，客户端只收到纯文本。
    """
    eos_token = "<｜end▁of▁sentence｜>"
    decoded_text = "plain text" + eos_token
    serving, _ = make_eos_test_serving(
        monkeypatch, tool_parser, decoded_text)
    request = make_request(
        tools=make_tools(strict=True), tool_choice="auto", stream=True)

    async def outputs():
        yield SimpleNamespace(output_tokens=[[1]])

    chunks = [
        chunk async for chunk in serving._chat_completion_stream_generator(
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
    "tool_parser, model_output",
    [
        (
            "deepseek_v3",
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>"
            "function<｜tool▁sep｜>get_weather\n```json\n"
            '{"city":"Beijing","unit":"celsius"}\n```'
            "<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        ),
        (
            "deepseek_v31",
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather"
            '<｜tool▁sep｜>{"city":"Beijing","unit":"celsius"}'
            "<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
        ),
        (
            "kimi_k2",
            "<|tool_calls_section_begin|><|tool_call_begin|>"
            "functions.get_weather:0<|tool_call_argument_begin|>"
            '{"city":"Beijing","unit":"celsius"}'
            "<|tool_call_end|><|tool_calls_section_end|>",
        ),
    ],
)
def test_structural_tag_streaming_accepts_split_markers_without_token_ids(
        monkeypatch, tool_parser, model_output):
    """【测试场景】：流式逐字符输入包含被拆分的控制标签，即使没有 token_id 辅助也能准确解析工具调用。

    【背景与目的】：
    极端压力测试：流式输入被逐字符拆分传入（如 `<`、`｜`、`t` 等）。
    验证在开启 `model_structural_tag_enabled` 时，解析器状态机即使纯依靠文本匹配，
    也能缓冲前缀、识别工具名并在结束时拼合出完整的 JSON 参数。
    """
    parser_cls = ToolParserManager.get_tool_parser(tool_parser)
    for attribute in (
        "tool_calls_start_token_id",
        "tool_calls_end_token_id",
        "tool_call_start_token_id",
        "tool_call_end_token_id",
    ):
        monkeypatch.setattr(parser_cls, attribute, 999)

    parser = parser_cls()
    parser.model_structural_tag_enabled = True
    request = make_request(tools=make_tools(strict=True), tool_choice="required")

    previous_text = ""
    current_text = ""
    name_seen = False
    argument_parts = []
    content_parts = []

    for chunk in model_output:
        previous_text = current_text
        current_text += chunk
        delta = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=current_text,
            delta_text=chunk,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=request,
        )
        if delta is None:
            continue
        if delta.content:
            content_parts.append(delta.content)
        if not delta.tool_calls:
            continue
        tool_call = delta.tool_calls[0]
        if tool_call.function and tool_call.function.name:
            name_seen = True
            assert tool_call.function.name == "get_weather"
        if tool_call.function and tool_call.function.arguments:
            argument_parts.append(tool_call.function.arguments)

    assert name_seen is True
    assert json.loads("".join(argument_parts)) == {
        "city": "Beijing",
        "unit": "celsius",
    }
    assert "".join(content_parts) == ""
    assert parser.prev_tool_call_arr


def test_structural_tag_streaming_flushes_unmatched_marker_prefix(monkeypatch):
    """【测试场景】：流式生成中疑似控制标签前缀在未匹配成功并结束时被正确 flush 释放。

    【背景与目的】：
    当模型输出以类似标签开头的内容（如 `plain<`），解析器会暂时暂存 `<`。
    流式结束调用 `flush_streaming` 时，验证暂存的 `<` 能作为正常文本释放给用户，不发生字符吞吐丢失。
    """
    parser_cls = ToolParserManager.get_tool_parser("deepseek_v3")
    monkeypatch.setattr(parser_cls, "tool_calls_start_token_id", 999)
    monkeypatch.setattr(parser_cls, "tool_calls_end_token_id", 999)
    parser = parser_cls()
    parser.model_structural_tag_enabled = True
    request = make_request(tools=make_tools(strict=True), tool_choice="auto")

    delta = parser.extract_tool_calls_streaming(
        previous_text="",
        current_text="plain<",
        delta_text="plain<",
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
        request=request,
    )

    assert delta.content == "plain"
    assert parser.flush_streaming("plain<").content == "<"


def test_structural_tag_end_marker_search_advances_incrementally(monkeypatch):
    """【测试场景】：长文本流式传输时结束标签的增量滑动窗口查找，避免 O(N^2) 性能衰退。

    【背景与目的】：
    流式传输 4096 字符长文本时，验证内部偏移指针 `_structural_tag_end_search_offset` 能够
    增量滑动推进，避免每一次 delta 都从头重新扫描整个长字符串。
    """
    parser_cls = ToolParserManager.get_tool_parser("deepseek_v31")
    monkeypatch.setattr(parser_cls, "tool_calls_start_token_id", 999)
    monkeypatch.setattr(parser_cls, "tool_calls_end_token_id", 999)
    parser = parser_cls()
    parser.model_structural_tag_enabled = True
    request = make_request(tools=make_tools(strict=True), tool_choice="required")
    current_text = parser.tool_calls_start_token + "x" * 4096

    delta = parser.extract_tool_calls_streaming(
        previous_text="",
        current_text=current_text,
        delta_text=current_text,
        previous_token_ids=[],
        current_token_ids=[],
        delta_token_ids=[],
        request=request,
    )

    assert delta is None
    assert parser._structural_tag_end_search_offset == (
        len(current_text) - len(parser.tool_calls_end_token) + 1
    )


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
    serving.tool_parser = ToolParserManager.get_tool_parser(parser)
    assert ("structural_tag" in config) is (parallel is False)
    assert serving._uses_model_structural_tag(request) is (parallel is False)
    assert request.tool_choice == choice


@pytest.mark.parametrize("parser", ["kimi_k3", "deepseek_v4", "deepseek_v41", "deepseek_v3", "deepseek_v31"])
@pytest.mark.parametrize("choice", ["auto", None])
@pytest.mark.parametrize("strict,parallel", [(True, False), (True, "omitted"), (False, False), (False, "omitted")])
@pytest.mark.parametrize("response_format", [
    {"type": "json_object"},
    {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "integer"}}},
])
def test_auto_json_response_format_selection(parser, choice, strict, parallel, response_format, monkeypatch):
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
        assert tag_format["elements"][1] == {"type": "json_schema", "json_schema": expected}
    else:
        assert set(config) & {"structural_tag", "json_schema", "regex", "grammar"} == {"json_schema"}
        assert json.loads(config["json_schema"]) == expected
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.config = converter.config
    serving.tool_parser = ToolParserManager.get_tool_parser(parser)
    assert serving._uses_model_structural_tag(request) is joint
    if parser in ("deepseek_v3", "deepseek_v31"):
        for attribute in ("tool_calls_start_token_id", "tool_calls_end_token_id"):
            monkeypatch.setattr(serving.tool_parser, attribute, 1)
        assert serving.tool_parser().adjust_request(request).skip_special_tokens is True
    assert request.tool_choice == choice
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
    serving.tool_parser = ToolParserManager.get_tool_parser(parser)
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
def test_auto_user_structural_tag_keeps_original_selection(parser, monkeypatch):
    """不能组合的原生格式保留原约束，解析器调整与 Serving 使用相同判断。"""
    body_format = {"type": "structural_tag", "format": {"type": "const_string", "value": "ok"}}
    request = make_request(tools=make_tools(), tool_choice="auto", parallel_tool_calls=False,
                           response_format=body_format)
    converter = strict_converter(parser)
    assert json.loads(converter.convert_chat_completion(request)["sampling_config"]["structural_tag"]) == body_format
    serving = KsanaOpenAIServingChat.__new__(KsanaOpenAIServingChat)
    serving.config = converter.config
    serving.tool_parser = ToolParserManager.get_tool_parser(parser)
    assert not serving._uses_model_structural_tag(request)
    if parser in ("deepseek_v3", "deepseek_v31"):
        for attribute in ("tool_calls_start_token_id", "tool_calls_end_token_id"):
            monkeypatch.setattr(serving.tool_parser, attribute, 1)
        assert serving.tool_parser().adjust_request(request).skip_special_tokens is True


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


@pytest.mark.parametrize("parser,tools,choice,enabled", [
    ("kimi_k3", [], "none", True),
    ("kimi_k3", make_tools(strict=False), "none", True),
    ("hermes", make_tools(strict=False), "auto", True),
    ("kimi_k3", make_tools(strict=False), "auto", False),
])
def test_parallel_false_keeps_ineligible_requests_unconstrained(parser, tools, choice, enabled):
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
