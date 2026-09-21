# Copyright 2026 Tencent Inc.  All rights reserved.

"""检查请求如何转换为约束模型输出的语法描述；不运行模型，也不在这里执行语法匹配器。

以下测试遍历生成的字典，确认应有的通道、工具分支和参数约束没有在转换时丢失。
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from typing import Any

import pytest

from openaiapi.kimi_k3_structural_tag import (
    build_kimi_k3_auto_tool_call_structural_tag,
    build_kimi_k3_tool_structural_tag,
    dumps_structural_tag,
)
from openaiapi.openai_protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from openaiapi.tool_parsers.structural_tag import build_model_tool_structural_tag


THINK_CLOSE = "<|close|>think<|sep|>"
TOOLS_OPEN = "<|open|>tools<|sep|>"
ARGUMENT_CLOSE = "<|close|>argument<|sep|>"


def _request_tools(tools: list[dict[str, Any]]):
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "use a tool"}],
        tools=tools,
    )
    assert request.tools is not None
    return request.tools


def _walk_formats(value: Any) -> Iterator[Mapping[str, Any]]:
    """递归找出语法描述中带 type 的节点，使测试能检查深层嵌套的标签和 JSON Schema。"""
    if isinstance(value, Mapping):
        if isinstance(value.get("type"), str):
            yield value
        for child in value.values():
            yield from _walk_formats(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_formats(child)


def _tool(name: str, *, strict: bool = False, parameters: Any = None):
    function: dict[str, Any] = {"name": name, "strict": strict}
    if parameters is not None:
        function["parameters"] = parameters
    return {"type": "function", "function": function}


def _request(**kwargs):
    data = {
        "model": "test",
        "messages": [{"role": "user", "content": "calculate"}],
        "tools": [_tool("calc", strict=True, parameters={
            "type": "object",
            "properties": {"x": {"type": "number"}},
            "required": ["x"],
            "additionalProperties": False,
        })],
    }
    data.update(kwargs)
    return ChatCompletionRequest.model_validate_json(json.dumps(data))


def test_required_structural_tag_wraps_reasoning_and_tools_xtml():
    """【测试场景】：强制工具调用 (`tool_choice="required"`) 与思考模式 (`thinking_mode=True`) 组合文法构建。

    【背景与目的】：
    当请求要求模型必须调用工具且启用思考通道时：
    1. 思考通道已被预填，因此文法起始应包含 THINK_CLOSE 闭合思考。
    2. 紧接着必须强制进入 TOOLS_OPEN 工具调用通道。
    3. 工具参数必须被序列化为严格的 JSON Schema 文法约束，并以 ARGUMENT_CLOSE 闭合。
    """
    tools = _request_tools(
        [
            _tool(
                "calc",
                strict=True,
                parameters={
                    "type": "object",
                    "properties": {"x": {"type": "number"}},
                    "required": ["x"],
                    "additionalProperties": False,
                },
            )
        ]
    )

    structural_tag = build_kimi_k3_tool_structural_tag(
        tools,
        tool_choice="required",
        thinking_mode=True,
    )

    formats = list(_walk_formats(structural_tag))
    assert structural_tag["type"] == "structural_tag"
    assert structural_tag["format"]["type"] == "sequence"
    assert any(
        item.get("type") == "tag"
        and item.get("begin") == ""
        and item.get("end") == THINK_CLOSE
        for item in formats
    )
    assert any(
        item.get("type") == "tag" and item.get("begin") == TOOLS_OPEN
        for item in formats
    )
    serialized = dumps_structural_tag(structural_tag)
    assert '"style":"json"' in serialized
    assert ARGUMENT_CLOSE in serialized


def test_named_choice_filters_other_tools_and_forces_one_call():
    """【测试场景】：指定单一命名工具调用 (Named Tool Choice) 且禁用并行调用。

    【背景与目的】：
    声明列表中提供 calc 和 search，但请求显式指定只能调用 search（`parallel_tool_calls=False`）。
    验证文法生成器：
    1. 彻底过滤掉 calc 的文法分支，仅保留 search。
    2. 将 tools 通道内部限制为单个 call 标签节点，而非任意多次重复调用的循环序列。
    """
    tools = _request_tools([_tool("calc"), _tool("search")])
    choice = ChatCompletionNamedToolChoiceParam(
        type="function",
        function={"name": "search"},
    )

    structural_tag = build_kimi_k3_tool_structural_tag(
        tools,
        tool_choice=choice,
        thinking_mode=False,
        parallel_tool_calls=False,
    )
    serialized = dumps_structural_tag(structural_tag)

    assert 'tool=\\"search\\"' in serialized
    assert 'tool=\\"calc\\"' not in serialized
    tools_tag = next(
        item
        for item in _walk_formats(structural_tag)
        if item.get("type") == "tag" and item.get("begin") == TOOLS_OPEN
    )
    assert tools_tag["content"]["type"] == "tag"


def test_named_choice_rejects_tool_that_was_not_declared():
    """【测试场景】：指定调用的命名工具不在 tools 候选列表中。

    【背景与目的】：
    请求声明中只有 calc，但 `tool_choice` 却指定调用 search。
    验证文法构建器必须即时抛出 `ValueError("...not in the tools list")`，严禁生成未声明工具的分支。
    """
    tools = _request_tools([_tool("calc")])
    choice = ChatCompletionNamedToolChoiceParam(
        type="function",
        function={"name": "search"},
    )

    with pytest.raises(ValueError, match="not in the tools list"):
        build_kimi_k3_tool_structural_tag(tools, tool_choice=choice)


def test_parallel_false_allows_exactly_one_of_multiple_tools():
    """【测试场景】：强制工具调用 (`required`) 且禁用并行 (`parallel_tool_calls=False`) 下的多选一互斥文法。

    【背景与目的】：
    候选工具有 calc 和 search，要求必须调用工具但禁止并行调用。
    验证 tools 通道的内容节点被构建为 `or` 分支逻辑（即从两个工具中严格二选一），长度为 2，禁止序列化连续调用。
    """
    tools = _request_tools([_tool("calc"), _tool("search")])
    structural_tag = build_kimi_k3_tool_structural_tag(
        tools,
        tool_choice="required",
        thinking_mode=False,
        parallel_tool_calls=False,
    )
    tools_tag = next(
        item
        for item in _walk_formats(structural_tag)
        if item.get("type") == "tag" and item.get("begin") == TOOLS_OPEN
    )

    assert tools_tag["content"]["type"] == "or"
    assert len(tools_tag["content"]["elements"]) == 2


def test_strict_union_schema_creates_typed_argument_variants():
    """【测试场景】：Strict 模式下联合类型 (`anyOf`) 生成多态类型标签头。

    【背景与目的】：
    参数 value 的定义为 `anyOf: [string, integer, null]`。
    Kimi-K3 的 XTML 规范通过在 argument 标签属性中注明类型（如 `type="string"`、`type="number"`、`type="null"`）来区分类型。
    验证文法生成器能够为联合类型的每一个分支分别生成对应的带类型标签头节点。
    """
    tools = _request_tools(
        [
            _tool(
                "store",
                strict=True,
                parameters={
                    "type": "object",
                    "properties": {
                        "value": {
                            "anyOf": [
                                {"type": "string", "minLength": 1},
                                {"type": "integer", "minimum": 0},
                                {"type": "null"},
                            ]
                        }
                    },
                    "required": ["value"],
                    "additionalProperties": False,
                },
            )
        ]
    )

    structural_tag = build_kimi_k3_tool_structural_tag(
        tools,
        tool_choice="required",
        thinking_mode=False,
    )
    begins = {
        item["begin"]
        for item in _walk_formats(structural_tag)
        if item.get("type") == "tag"
        and isinstance(item.get("begin"), str)
        and "argument key=" in item["begin"]
    }

    assert any('type="string"' in begin for begin in begins)
    assert any('type="number"' in begin for begin in begins)
    assert any('type="null"' in begin for begin in begins)


def test_strict_local_ref_preserves_root_definitions():
    """【测试场景】：Strict 模式下参数通过 `$ref` 引用根部 `$defs` 定义时的上下文保留。

    【背景与目的】：
    参数 payload 引用了根部定义 `{"$ref": "#/$defs/payload"}`。
    当文法生成器提取单个参数生成独立的 JSON Schema 约束时，
    必须完整保留根部的 `$defs` 字典，避免子 Schema 脱离原树后产生未解析的悬空引用。
    """
    tools = _request_tools(
        [
            _tool(
                "store",
                strict=True,
                parameters={
                    "type": "object",
                    "$defs": {
                        "payload": {
                            "type": "object",
                            "properties": {"x": {"type": "integer"}},
                            "required": ["x"],
                            "additionalProperties": False,
                        }
                    },
                    "properties": {"payload": {"$ref": "#/$defs/payload"}},
                    "required": ["payload"],
                    "additionalProperties": False,
                },
            )
        ]
    )

    structural_tag = build_kimi_k3_tool_structural_tag(
        tools,
        tool_choice="required",
        thinking_mode=False,
    )
    schemas = [
        item["json_schema"]
        for item in _walk_formats(structural_tag)
        if item.get("type") == "json_schema"
    ]

    assert any(
        schema.get("type") == "object" and "$defs" in schema
        for schema in schemas
        if isinstance(schema, dict)
    )


def test_auto_strict_tag_uses_trigger_and_schema_constrained_arguments():
    """【测试场景】：自动工具调用 (`auto`) 与 Strict 模式结合——触发式文法与强 Schema 约束。

    【背景与目的】：
    在 `tool_choice="auto"` 模式下，模型可以自主选择直接文本回复或调用工具；
    对于声明了 `strict=True` 的 calc 工具，验证：
    1. 生成包含 `triggered_tags` 的可触发文法节点；
    2. 参数体受到 `json_schema` 节点的严格语法约束；
    3. 绝不退化为无任何约束的 `any_tokens`。
    """
    tools = _request_tools(
        [
            _tool(
                "calc",
                strict=True,
                parameters={
                    "type": "object",
                    "properties": {"x": {"type": "number"}},
                    "required": ["x"],
                    "additionalProperties": False,
                },
            )
        ]
    )

    structural_tag = build_kimi_k3_auto_tool_call_structural_tag(
        tools,
        thinking_mode=True,
    )
    formats = list(_walk_formats(structural_tag))
    format_types = {item["type"] for item in formats}

    assert "triggered_tags" in format_types
    assert "json_schema" in format_types
    assert "any_tokens" not in format_types


def test_auto_non_strict_tool_body_is_schema_unconstrained():
    """【测试场景】：同一请求中混用 Strict 与 Non-Strict 工具时的文法隔离。

    【背景与目的】：
    请求同时包含 strict 的 calc 和非 strict 的 search。
    验证：
    1. calc 的参数体被生成为受限的 sequence 结构；
    2. search 的参数体为 `any_text`（仅排除通道分隔控制标签 `<|open|>call` 和 `<|close|>call<|sep|>`），
       确保非 strict 工具的自由度不受 strict 工具影响。
    """
    tools = _request_tools(
        [
            _tool(
                "calc",
                strict=True,
                parameters={
                    "type": "object",
                    "properties": {"x": {"type": "number"}},
                    "required": ["x"],
                    "additionalProperties": False,
                },
            ),
            _tool(
                "search",
                strict=False,
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            ),
        ]
    )

    structural_tag = build_kimi_k3_auto_tool_call_structural_tag(
        tools,
        thinking_mode=False,
    )
    calls = {
        item["begin"]: item
        for item in _walk_formats(structural_tag)
        if item.get("type") == "tag"
        and isinstance(item.get("begin"), str)
        and item["begin"].startswith("<|open|>call")
    }
    strict_body = next(
        call for begin, call in calls.items() if 'tool="calc"' in begin
    )["content"]["elements"][2]
    non_strict_body = next(
        call for begin, call in calls.items() if 'tool="search"' in begin
    )["content"]["elements"][2]

    assert strict_body["type"] == "sequence"
    assert non_strict_body == {
        "type": "any_text",
        "excludes": ["<|open|>call", "<|close|>call<|sep|>"],
    }


def test_strict_non_object_parameters_fail_closed():
    """【测试场景】：Strict 模式下根参数非法非 Object 声明的 Fail-Closed 熔断。

    【背景与目的】：
    Strict 规范要求顶层参数必须是 Object；若开发者传入 `type="array"`，
    构建器必须立即抛出 `ValueError("...must be an object schema...")` 拒绝服务，
    杜绝不合规配置静默放行导致运行时不可预期行为。
    """
    tools = _request_tools(
        [_tool("bad", strict=True, parameters={"type": "array"})]
    )

    with pytest.raises(ValueError, match="must be an object schema"):
        build_kimi_k3_tool_structural_tag(
            tools,
            tool_choice="required",
        )


def test_structural_tag_serialization_is_valid_json():
    """【测试场景】：工具名称包含双引号与 `&` 等特殊字符时的转义与合法 JSON 序列化。

    【背景与目的】：
    测试极端工具命名 `quote"&`。
    验证：
    1. 嵌入 XTML 属性时正确转义为 `quote&quot;&amp;`；
    2. 序列化后的 structural_tag 能够被标准 `json.loads` 反序列化为合法的 JSON 对象。
    """
    tools = _request_tools([_tool('quote"&')])
    structural_tag = build_kimi_k3_tool_structural_tag(
        tools,
        tool_choice="required",
        thinking_mode=False,
    )

    loaded = json.loads(dumps_structural_tag(structural_tag))
    serialized = json.dumps(loaded, ensure_ascii=False)
    assert "quote&quot;&amp;" in serialized


@pytest.mark.parametrize('choice', ['auto', 'required', {'type': 'function', 'function': {'name': 'calc'}}])
@pytest.mark.parametrize('schema', [
    {'type': 'integer', 'minimum': 10, 'maximum': 20},
    {'type': 'integer', 'const': 10}, {'type': 'string', 'enum': ['left', 'right']},
])
def test_strict_argument_constraints_survive_all_tool_choice_routes(choice, schema):
    """【测试场景】：全 tool_choice 路由路径（auto/required/named）下复杂数值范围与枚举约束的无损传递。

    【背景与目的】：
    针对数值范围（minimum/maximum）、常数（const）及枚举（enum）等复杂 JSON Schema 约束，
    走通 auto、required 和 named 三条文法生成分支，
    断言生成的 `json_schema` 节点中完整保留原始约束定义，防止降级为宽泛的基础类型。
    """
    req = _request(tool_choice=choice)
    req.tools[0].function.parameters['properties']['x'] = schema
    tag = json.loads(build_model_tool_structural_tag(req, tool_parser_name='kimi_k3',
        reasoning_parser_name='kimi_k3', enable_auto_tool_choice=True))
    values = [fmt['json_schema'] for fmt in _walk_formats(tag) if fmt.get('type') == 'json_schema']
    assert schema in values


@pytest.mark.parametrize('choice', ['auto', 'required', {'type': 'function', 'function': {'name': 'calc'}}])
def test_root_reference_preserves_required_arguments(choice):
    """【测试场景】：根级 `$ref` 引用且带有必填 const 约束的文法保真性。

    【背景与目的】：
    参数通过根级 `$ref` 间接引用结构体 Args（其中 x 为必填且 const=10）。
    验证在 auto/required/named 路径下：
    1. `const: 10` 约束在文法中正确保留；
    2. 必填属性不会被错误降级为 `optional` 或 `star` 可选节点。
    """
    req = _request(tool_choice=choice)
    req.tools[0].function.parameters = {'$ref': '#/$defs/Args', '$defs': {'Args': {
        'type': 'object', 'properties': {'x': {'type': 'integer', 'const': 10}},
        'required': ['x'], 'additionalProperties': False}}}
    tag = json.loads(build_model_tool_structural_tag(req, tool_parser_name='kimi_k3',
        reasoning_parser_name='kimi_k3', enable_auto_tool_choice=True))
    formats = list(_walk_formats(tag))
    assert any(fmt.get('json_schema', {}).get('const') == 10 for fmt in formats)
    assert not any(fmt.get('type') in ('optional', 'star') for fmt in formats)


@pytest.mark.parametrize('parameters', [
    {'type': 'object', '$defs': {'Value': {'type': 'integer'}},
     'properties': {'x': {'$ref': '#/$defs/Value', 'const': 10}}},
    {'type': 'object', 'properties': {'x': {'$ref': '#/$defs/missing'}}},
    {'$ref': '#/$defs/A', '$defs': {'A': {'$ref': '#/$defs/A'}}},
    {'type': 'object', 'allOf': [{'required': ['x']}]},
    {'type': 'object', 'minProperties': 1},
    {'type': 'object', 'properties': {'x': {'const': 10}}, 'required': ['x']},
])
def test_unsupported_strict_constraints_are_rejected(parameters):
    """【测试场景】：引擎不支持的复杂/非标 Strict Schema 校验与即时报错拦截。

    【背景与目的】：
    覆盖缺失 `$ref`、循环引用、带兄弟约束的引用、未展开的 `allOf`、`minProperties` 等复杂 Schema。
    验证在 auto 与 required 路径下统一抛出 `ValueError`，防止未生效的约束静默放行造成语义失真。
    """
    req = _request()
    req.tools[0].function.parameters = parameters
    for choice in ('auto', 'required'):
        req.tool_choice = choice
        with pytest.raises(ValueError):
            build_model_tool_structural_tag(req, tool_parser_name='kimi_k3',
                reasoning_parser_name='kimi_k3', enable_auto_tool_choice=True)
