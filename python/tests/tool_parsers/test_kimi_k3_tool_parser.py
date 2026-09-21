# Copyright 2026 Tencent Inc.  All rights reserved.

import json
from typing import Any, Sequence

import pytest

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.tool_parsers.kimi_k3_tool_parser import KimiK3ToolParser

from .common_tests import (
    ParallelToolParserTests,
    ToolParserTestConfig,
    ToolParserTests,
)
from .utils import CallSpec


def _render_argument(key: str, value: Any) -> str:
    """把 Python 参数值写成模型输出的 argument 标签，类型写在标签头中，值写在标签内。"""
    if isinstance(value, str):
        value_type = "string"
        rendered = value
    elif isinstance(value, bool):
        value_type = "boolean"
        rendered = json.dumps(value)
    elif isinstance(value, (int, float)):
        value_type = "number"
        rendered = json.dumps(value)
    elif isinstance(value, list):
        value_type = "array"
        rendered = json.dumps(value)
    else:
        value_type = "object"
        rendered = json.dumps(value)
    return (
        f'<|open|>argument key="{key}" type="{value_type}"<|sep|>'
        f"{rendered}<|close|>argument<|sep|>"
    )


def render_kimi_k3(content: str, calls: Sequence[CallSpec]) -> str:
    """为公共测试构造模型文本：response 内是回答，tools 内是从 1 编号的工具调用。"""
    rendered = (
        f"<|open|>response<|sep|>{content}"
        "<|close|>response<|sep|><|open|>tools<|sep|>"
    )
    for index, (name, arguments) in enumerate(calls, start=1):
        body = "".join(
            _render_argument(key, value) for key, value in arguments.items()
        )
        rendered += (
            f'<|open|>call tool="{name}" index="{index}"<|sep|>'
            f"{body}<|close|>call<|sep|>"
        )
    return rendered + "<|close|>tools<|sep|>"


CONFIG = ToolParserTestConfig(
    parser_name="kimi_k3",
    renderer=render_kimi_k3,
    protocol_markers=(
        "<|open|>response<|sep|>",
        "<|close|>response<|sep|>",
        "<|open|>tools<|sep|>",
        "<|close|>tools<|sep|>",
        "<|open|>call ",
        "<|close|>call<|sep|>",
        "<|open|>argument ",
        "<|close|>argument<|sep|>",
    ),
)


class TestKimiK3ToolParser(ToolParserTests, ParallelToolParserTests):
    """【测试场景】：复用公共测试基类，验证 Kimi-K3 的 XTML 标签格式（`<|open|>response<|sep|>`、`<|open|>tools<|sep|>`）流式与非流式解析能力。"""

    @pytest.fixture
    def test_config(self) -> ToolParserTestConfig:
        """提供 Kimi-K3 测试所需的配置项（XTML 标签渲染规则、协议控制标记列表及已知差异）。"""
        return CONFIG


OPEN_TOKEN = "<|open|>"
CLOSE_TOKEN = "<|close|>"
SEP_TOKEN = "<|sep|>"
RESPONSE_OPEN = f"{OPEN_TOKEN}response{SEP_TOKEN}"
RESPONSE_CLOSE = f"{CLOSE_TOKEN}response{SEP_TOKEN}"
TOOLS_OPEN = f"{OPEN_TOKEN}tools{SEP_TOKEN}"

TOOLS = [
    {
        "type": "function",
        "function": {"name": "calc", "parameters": {"type": "object"}},
    },
    {
        "type": "function",
        "function": {"name": "echo", "parameters": {"type": "object"}},
    },
]


def _request(tool_choice="auto"):
    return ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOLS,
        tool_choice=tool_choice,
    )


def _call(name, index, arguments):
    """构造一次工具调用；参数三元组分别是参数名、类型名、模型输出的值文本。

    例如 ('x', 'number', '1') 表示数值参数 x=1，而不是字符串参数 x='1'。
    """
    body = ""
    for key, value_type, value in arguments:
        body += (
            f'{OPEN_TOKEN}argument key="{key}" type="{value_type}"{SEP_TOKEN}'
            f"{value}{CLOSE_TOKEN}argument{SEP_TOKEN}"
        )
    return (
        f'{OPEN_TOKEN}call tool="{name}" index="{index}"{SEP_TOKEN}'
        f"{body}{CLOSE_TOKEN}call{SEP_TOKEN}"
    )


def _downstream(*, content="answer", calls=()):
    """模拟思考解析器交出的剩余文本：回答通道在前，工具通道在后，不再包含思考正文。"""
    text = f"{RESPONSE_OPEN}{content}{RESPONSE_CLOSE}"
    if calls:
        text += TOOLS_OPEN
        for name, index, arguments in calls:
            text += _call(name, index, arguments)
        text += f"{CLOSE_TOKEN}tools{SEP_TOKEN}"
    return text


def test_response_and_message_wrappers_are_stripped():
    """【测试场景】：纯文本回答——模型未调用工具，回答外层包裹 response 与 message 协议标签。

    【背景与目的】：
    模型输出 `<|open|>response<|sep|>hello<|close|>response<|sep|><|close|>message<|sep|>`。
    验证非流式工具解析器能准确剥离两端的 response 与 message 控制标签，
    仅将 "hello" 作为最终 content，且 tool_calls 列表为空。
    """
    extracted = KimiK3ToolParser().extract_tool_calls(
        f"{RESPONSE_OPEN}hello{RESPONSE_CLOSE}{CLOSE_TOKEN}message{SEP_TOKEN}",
        _request(),
    )

    assert extracted.content == "hello"
    assert extracted.tool_calls == []


def test_typed_arguments_use_name_index_ids():
    """【测试场景】：多函数并发调用与强类型参数反序列化。

    【背景与目的】：
    模型按序调用两个函数：
    1. calc(x: number=1, flag: boolean=true)
    2. echo(value: object={"nested":[1,2]}, raw: string="hello")
    验证：
    1. 内部 1-based index 规范化转换为 OpenAI 格式的调用 ID（"calc:0", "echo:1"）。
    2. 各类型标签（number/boolean/object/string）准确还原为对应 Python/JSON 原生数据类型，而非全转为字符串。
    """
    extracted = KimiK3ToolParser().extract_tool_calls(
        _downstream(
            calls=[
                (
                    "calc",
                    1,
                    [("x", "number", "1"), ("flag", "boolean", "true")],
                ),
                (
                    "echo",
                    2,
                    [
                        ("value", "object", '{"nested":[1,2]}'),
                        ("raw", "string", "hello"),
                    ],
                ),
            ]
        ),
        _request(),
    )

    assert [call.function.name for call in extracted.tool_calls] == ["calc", "echo"]
    assert [call.id for call in extracted.tool_calls] == ["calc:0", "echo:1"]
    assert json.loads(extracted.tool_calls[0].function.arguments) == {
        "x": 1,
        "flag": True,
    }
    assert json.loads(extracted.tool_calls[1].function.arguments) == {
        "value": {"nested": [1, 2]},
        "raw": "hello",
    }


def test_tool_choice_none_still_extracts_calls():
    """【测试场景】：底层 Tool Parser 纯函数解析能力与上层 tool_choice="none" 路由解耦。

    【背景与目的】：
    在 Serving 层中，tool_choice="none" 会在上层阻断工具解析调用；
    但作为单元测试，验证解析器本身的纯函数行为：即使请求对象中带有 `tool_choice="none"`，
    只要解析器被显式调用且文本中存在工具语法，它依然忠实履行文本解析职责，提取出工具调用。
    """
    extracted = KimiK3ToolParser().extract_tool_calls(
        _downstream(content="safe", calls=[("calc", 1, [("x", "number", "1")])]),
        _request("none"),
    )

    assert extracted.content == "safe"
    assert extracted.tool_calls[0].id == "calc:0"
    assert extracted.tools_called is True


def test_unknown_tool_is_still_emitted():
    """【测试场景】：模型幻觉生成了请求未定义的未知工具名（unknown）。

    【背景与目的】：
    请求中仅声明了 `calc` 与 `echo`，但模型输出了 `unknown(x=1)`。
    验证工具解析器定位为协议语法解析器，不做业务级白名单过滤，
    必须如实将 unknown 工具调用提取出来，交由上层验证逻辑或业务客户端报错处理。
    """
    extracted = KimiK3ToolParser().extract_tool_calls(
        _downstream(calls=[("unknown", 1, [("x", "number", "1")])]),
        _request(),
    )

    assert extracted.tool_calls[0].function.name == "unknown"
    assert extracted.tool_calls[0].id == "unknown:0"
    assert json.loads(extracted.tool_calls[0].function.arguments) == {"x": 1}


def test_complete_call_survives_truncated_outer_tools_channel():
    """【测试场景】：最外层 tools 通道未闭合容错——单次调用完整但缺少外层 `<|close|>tools<|sep|>`。

    【背景与目的】：
    模型输出了完整的 calc 调用及内部 argument 和 call 闭合标签，但输出在最外层 tools 结束前截断。
    验证解析器鲁棒性：只要单次调用本身是完备的，就应当成功提取该调用，而不是因为缺少外层通道闭合标签而将其丢弃。
    """
    text = _downstream(calls=[("calc", 1, [("x", "number", "1")])])
    text = text[: text.rfind(f"{CLOSE_TOKEN}tools{SEP_TOKEN}")]
    extracted = KimiK3ToolParser().extract_tool_calls(text, _request())

    assert len(extracted.tool_calls) == 1


def test_incomplete_call_is_not_emitted():
    """【测试场景】：单次调用未闭合截断防护——模型在生成工具参数中途中断。

    【背景与目的】：
    模型生成了 `call tool="calc"` 和 `argument key="x" type="number"`，但在输出参数值 `1` 后截断，
    缺少 argument 闭合标签与 call 闭合标签。
    验证完整性保护机制：解析器严禁向客户端吐出未完备的破损工具调用，tool_calls 必须为空。
    """
    text = (
        f"{RESPONSE_OPEN}{RESPONSE_CLOSE}{TOOLS_OPEN}"
        f'{OPEN_TOKEN}call tool="calc" index="1"{SEP_TOKEN}'
        f'{OPEN_TOKEN}argument key="x" type="number"{SEP_TOKEN}1'
    )
    extracted = KimiK3ToolParser().extract_tool_calls(text, _request())

    assert extracted.tool_calls == []


def test_streaming_holds_partial_response_marker():
    """【测试场景】：流式分块协议前缀阻断——第一块 chunk 包含未闭合的前缀 `<|open`。

    【背景与目的】：
    在流式传输时，控制标签可能被横向切断（例如前 6 字符为 `<|open`）。
    验证解析器在接收到该碎片时返回 None 进行缓冲，直到后续 chunk 将标签补齐并带来回答内容 "hi" 后，
    才输出正文 "hi"，严防半截控制标签泄漏到用户可见流中。
    """
    parser = KimiK3ToolParser()
    request = _request()
    partial = parser.extract_tool_calls_streaming(
        "",
        RESPONSE_OPEN[:6],
        RESPONSE_OPEN[:6],
        (),
        (),
        (),
        request,
    )
    complete = parser.extract_tool_calls_streaming(
        RESPONSE_OPEN[:6],
        f"{RESPONSE_OPEN}hi{RESPONSE_CLOSE}",
        f"{RESPONSE_OPEN}hi{RESPONSE_CLOSE}"[6:],
        (),
        (),
        (),
        request,
    )

    assert partial is None
    assert complete.content == "hi"


def test_reasoning_handoff_text_is_parsed():
    """【测试场景】：上游 Reasoning Parser 处理完毕后的下游文本承接。

    【背景与目的】：
    模拟经前置 Reasoning Parser 剥离思考内容后的文本结构：回答通道内容 "c" + 工具通道 calc(x=1)。
    验证 Tool Parser 作为下游处理器，能无缝解析并准确分别提取正文 "c" 和工具调用 "calc:0"。
    """
    extracted = KimiK3ToolParser().extract_tool_calls(
        f"{RESPONSE_OPEN}c{RESPONSE_CLOSE}{TOOLS_OPEN}"
        + _call("calc", 1, [("x", "number", "1")])
        + f"{CLOSE_TOKEN}tools{SEP_TOKEN}",
        _request(),
    )

    assert extracted.content == "c"
    assert extracted.tool_calls[0].id == "calc:0"
    assert json.loads(extracted.tool_calls[0].function.arguments) == {"x": 1}


def test_named_choice_is_adjusted_for_server_built_structural_tag():
    """【测试场景】：指定命名工具调用 (Named Tool Choice) 请求自适应调整。

    【背景与目的】：
    当用户指定 `tool_choice={"type": "function", "function": {"name": "calc"}}` 时，
    推理服务需要服务端构建结构化提示词前缀。
    验证 `KimiK3ToolParser.adjust_request`：
    1. 声明支持 `supports_required_and_named = True`；
    2. 自动修正请求参数，强制将 `skip_special_tokens` 与 `spaces_between_special_tokens` 置为 False，
       确保特殊控制标记能够完整生成而不被分词器过滤或插入额外空格。
    """
    request = _request({
        "type": "function",
        "function": {"name": "calc"},
    })
    request.skip_special_tokens = True
    request.spaces_between_special_tokens = True

    adjusted = KimiK3ToolParser().adjust_request(request)

    assert KimiK3ToolParser.supports_required_and_named is True
    assert adjusted.skip_special_tokens is False
    assert adjusted.spaces_between_special_tokens is False


def test_streaming_reuses_call_index_across_batches_without_reemitting():
    """【测试场景】：流式增量多工具调用的全局 Index 维护与防重复推送。

    【背景与目的】：
    分三次调用流式接口：
    - Batch 1：接收调用 1 与调用 2 -> 吐出 index 为 0 和 1 的工具调用。
    - Batch 2：追加接收调用 3 -> 仅吐出新增的 index=2 工具调用，绝不重复输出调用 0 和 1。
    - Batch 3：重复传入当前累计快照（无新增增量 delta） -> 返回 None，防范重复发送。
    验证解析器内部工具计数器 `current_tool_id` 正确维持为 2。
    """
    parser = KimiK3ToolParser()
    request = _request()
    first = TOOLS_OPEN + _call('calc', 1, [('x', 'number', '1')])
    first += _call('calc', 2, [('x', 'number', '2')])
    second = _call('calc', 3, [('x', 'number', '3')]) + f'{CLOSE_TOKEN}tools{SEP_TOKEN}'
    first_delta = parser.extract_tool_calls_streaming('', first, first, (), (), (), request)
    second_delta = parser.extract_tool_calls_streaming(first, first + second, second, (), (), (), request)
    repeated = parser.extract_tool_calls_streaming(first + second, first + second, '', (), (), (), request)
    assert [call.index for call in first_delta.tool_calls] == [0, 1]
    assert [call.index for call in second_delta.tool_calls] == [2]
    assert json.loads(second_delta.tool_calls[0].function.arguments) == {'x': 3}
    assert repeated is None
    assert parser.current_tool_id == 2
