# Copyright 2026 Tencent Inc.  All rights reserved.

from __future__ import annotations

import json
from typing import Any, Sequence

from openaiapi.openai_protocol import ChatCompletionRequest, DeltaMessage
from openaiapi.tool_parsers import ToolParserManager


CallSpec = tuple[str, dict[str, Any]]

PLAIN_TEXT = "A plain assistant response."
CONTENT = "I will check."
COMMON_ARGS = {
    "city": "Tokyo",
    "days": 2,
    "ratio": 1.5,
    "active": True,
    "tags": ["sunny", "warm"],
    "options": {"lang": "en"},
}
ALL_JSON_TYPES_ARGS = {**COMMON_ARGS, "optional": None}
SECOND_ARGS = {"zone": "UTC"}
ESCAPED_ARGS = {"city": 'Tokyo "station"\\north\nline'}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "active": {"type": "boolean"},
                    "optional": {"type": ["string", "null"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "options": {"type": "object"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "parameters": {
                "type": "object",
                "properties": {"zone": {"type": "string"}},
            },
        },
    },
]

TOKEN_MARKER_ATTRIBUTES = (
    ("tool_calls_start_token", "tool_calls_start_token_id"),
    ("tool_calls_end_token", "tool_calls_end_token_id"),
    ("tool_call_start_token", "tool_call_start_token_id"),
    ("tool_call_end_token", "tool_call_end_token_id"),
)


def make_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "Use a tool."}],
        tools=TOOLS,
        tool_choice="auto",
    )


def make_tool_parser(config, monkeypatch):
    parser_class = ToolParserManager.get_tool_parser(config.parser_name)
    markers: dict[str, int] = {}
    for index, (surface_attr, id_attr) in enumerate(TOKEN_MARKER_ATTRIBUTES):
        if not hasattr(parser_class, id_attr):
            continue
        token_id = 100_000 + index
        monkeypatch.setattr(parser_class, id_attr, token_id)
        surface = getattr(parser_class, surface_attr, None)
        if isinstance(surface, str):
            markers[surface] = token_id
    for marker in config.atomic_markers:
        markers.setdefault(marker, 110_000 + len(markers))
    return parser_class(), markers


def _token_deltas(text: str, markers: dict[str, int]):
    ordered_markers = sorted(markers, key=len, reverse=True)
    cursor = 0
    while cursor < len(text):
        for marker in ordered_markers:
            if text.startswith(marker, cursor):
                yield marker, markers[marker]
                cursor += len(marker)
                break
        else:
            yield text[cursor], ord(text[cursor])
            cursor += 1


def _stream_tool_output(parser, text: str, markers: dict[str, int]):
    chunks = [delta_text for delta_text, _ in _token_deltas(text, markers)]
    deltas = [
        delta for delta in stream_tool_chunks(parser, chunks, markers)
        if delta is not None
    ]
    final_delta = parser.flush_streaming(text)
    if final_delta is not None:
        deltas.append(final_delta)
    return deltas


def stream_tool_chunks(
    parser,
    chunks: Sequence[str],
    markers: dict[str, int],
    request: ChatCompletionRequest | None = None,
) -> list[DeltaMessage | None]:
    """按指定分段调用 Parser，保留每步结果，不额外调用结束处理。

    编号沿用现有模拟 Token 规则；调用者只能在普通文字或完整 marker
    之间切分，不能把一个原子 marker 切开后冒充真实 Token 输入。
    保留 None 便于检查“先暂存、确认后返回”的发生时机。
    """
    deltas: list[DeltaMessage | None] = []
    previous_text = ""
    previous_token_ids: list[int] = []
    if request is None:
        request = make_request()
    for delta_text in chunks:
        delta_token_ids = [
            token_id for _, token_id in _token_deltas(delta_text, markers)
        ]
        current_text = previous_text + delta_text
        current_token_ids = previous_token_ids + delta_token_ids
        delta = parser.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request,
        )
        deltas.append(delta)
        previous_text = current_text
        previous_token_ids = current_token_ids
    return deltas


def _reconstruct_tool_deltas(deltas: Sequence[DeltaMessage]):
    content = ""
    calls: dict[int, dict[str, str]] = {}
    for delta in deltas:
        content += delta.content or ""
        for tool_delta in delta.tool_calls:
            call = calls.setdefault(
                tool_delta.index, {"id": "", "name": "", "arguments": ""}
            )
            if tool_delta.id and not call["id"]:
                call["id"] = tool_delta.id
            function = tool_delta.function
            if function is None:
                continue
            if function.name:
                call["name"] = function.name
            call["arguments"] += function.arguments or ""
    return content or None, [calls[index] for index in sorted(calls)]


def run_tool_extraction(parser, output: str, markers, streaming: bool):
    if streaming:
        content, calls = _reconstruct_tool_deltas(
            _stream_tool_output(parser, output, markers)
        )
        return content, calls, bool(calls)

    extracted = parser.extract_tool_calls(output, make_request())
    calls = [
        {
            "id": call.id,
            "name": call.function.name,
            "arguments": call.function.arguments,
        }
        for call in extracted.tool_calls
    ]
    return extracted.content, calls, extracted.tools_called


def assert_no_marker_leak(markers: Sequence[str], *texts: str) -> None:
    """核心安全规则：任何协议控制标记（marker）均不得泄漏到向客户端返回的文本中。

    ``markers`` 是当前模型协议声明的特殊控制标记；调用方把 ``content`` 和各
    ``tool_call.arguments`` 传入统一校验，确保控制标签被完全剥离。
    """
    joined = "".join(text or "" for text in texts)
    for marker in markers:
        assert marker not in joined, (
            f"protocol marker leaked into a client-visible field: {marker!r}"
        )


def render_dsml(content: str, calls: Sequence[CallSpec], outer_name: str) -> str:
    rendered = content + f"<｜DSML｜{outer_name}>"
    for name, arguments in calls:
        rendered += (
            f'<｜DSML｜invoke name="{name}">{json.dumps(arguments)}'
            "</｜DSML｜invoke>"
        )
    return rendered + f"</｜DSML｜{outer_name}>"


def render_llama_json(_content: str, calls: Sequence[CallSpec]) -> str:
    payloads = [
        json.dumps({"name": name, "arguments": arguments})
        for name, arguments in calls
    ]
    return "<|python_tag|>" + "; ".join(payloads)


def render_pythonic(_content: str, calls: Sequence[CallSpec]) -> str:
    rendered = []
    for name, arguments in calls:
        kwargs = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
        rendered.append(f"{name}({kwargs})")
    return "[" + ", ".join(rendered) + "]"
