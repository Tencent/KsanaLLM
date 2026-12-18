# Copyright 2026 Tencent Inc.  All rights reserved.

"""Kimi-K3 对话模板编码与工具消息规范化 (encoding_kimi_k3) 单元测试。

测试覆盖场景：
1. 工具消息乱序对齐重排：基于 opaque ID 或 name:index 别名将乱序到达的 Tool 响应重排回 Assistant 发起调用的顺序，并注入 1-based index 与 tool 名称。
2. 异常 ID 降级容错：未匹配的未知 ID 保持原顺序且不注入推测字段。
3. 对话模板参数透传与归一化：tokenize=True 强制覆盖、reasoning_effort 到 thinking_effort 的映射、enable_thinking 别名归一化。
"""

from __future__ import annotations

import copy

import pytest

from openaiapi.chat_encoding.encoding_kimi_k3 import (
    apply_kimi_k3_chat_template,
    normalize_kimi_k3_tool_messages,
)


class RecordingTokenizer:
    """分词器 Mock 类：记录 apply_chat_template 收到的参数，并返回固定的 Token ID 序列。"""
    def __init__(self):
        self.conversation = None
        self.kwargs = None

    def apply_chat_template(self, conversation, **kwargs):
        self.conversation = conversation
        self.kwargs = kwargs
        return [163584, 163587, 42, 163589]


def _history():
    """构造包含并行调用的会话历史：调用顺序为 alpha、beta，但工具返回消息按 B、A 乱序到达。"""
    return [
        {"role": "user", "content": "use tools"},
        {
            "role": "assistant",
            "reasoning_content": "I need both.",
            "content": "",
            "tool_calls": [
                {
                    "id": "opaque-a",
                    "type": "function",
                    "function": {"name": "alpha", "arguments": '{"x":1}'},
                },
                {
                    "id": "opaque-b",
                    "type": "function",
                    "function": {"name": "beta", "arguments": '{"y":2}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "opaque-b", "content": "B"},
        {"role": "tool", "tool_call_id": "opaque-a", "content": "A"},
    ]


def test_normalize_tool_messages_reorders_by_opaque_id_without_mutation():
    """【测试场景】：乱序到达的工具响应消息按 Assistant 发起调用的先后顺序重排与元数据注入。

    【背景与目的】：
    模型发起的调用顺序为 alpha（id="opaque-a"）紧接着 beta（id="opaque-b"）；
    客户端异步执行工具后，返回结果乱序为 B（opaque-b）、A（opaque-a）。
    Kimi-K3 的模板规范要求 Tool 结果顺序必须与调用的顺序严格对应。
    验证：
    1. 结果消息列表被成功重排为 A 紧随 B；
    2. 为重排后的消息分别注入从 1 开始递增的 `index`（1, 2）与对应的 `tool` 名称（alpha, beta）；
    3. 调用方的原始 messages 列表不被就地修改（保证纯函数无副作用）。
    """
    messages = _history()
    original = copy.deepcopy(messages)

    normalized = normalize_kimi_k3_tool_messages(messages)

    assert messages == original
    assert normalized[2]["content"] == "A"
    assert normalized[2]["tool"] == "alpha"
    assert normalized[2]["index"] == 1
    assert normalized[3]["content"] == "B"
    assert normalized[3]["tool"] == "beta"
    assert normalized[3]["index"] == 2


def test_normalize_tool_messages_accepts_name_index_alias():
    """【测试场景】：工具响应使用 `name:index` 别名 ID 格式（如 `alpha:0`、`beta:1`）时的容错识别。

    【背景与目的】：
    部分客户端或历史会话中，Tool 消息可能使用 `name:0` 形式的别名而非原始的 opaque ID。
    验证重排算法能够识别出 `alpha:0` 对应第一个调用、`beta:1` 对应第二个调用，
    并依然准确将反序的 B、A 恢复为正序的 A、B。
    """
    messages = _history()
    messages[2]["tool_call_id"] = "beta:1"
    messages[3]["tool_call_id"] = "alpha:0"

    normalized = normalize_kimi_k3_tool_messages(messages)

    assert [item["content"] for item in normalized[2:]] == ["A", "B"]


def test_unresolved_tool_result_block_preserves_original_order():
    """【测试场景】：无法解析的非法/未知工具调用 ID 降级处理。

    【背景与目的】：
    若客户端返回的 `tool_call_id="unknown"` 无法在 Assistant 的 `tool_calls` 中找到匹配项。
    验证防错策略：算法不会进行错误的猜测或注入错误的 index，而是优雅降级——保持原始输入顺序（B, A），
    且不向消息中注入任何伪造的 `index` 或 `tool` 字段。
    """
    messages = _history()
    messages[2]["tool_call_id"] = "unknown"

    normalized = normalize_kimi_k3_tool_messages(messages)

    assert [item["content"] for item in normalized[2:]] == ["B", "A"]
    assert all("index" not in item for item in normalized[2:])
    assert all("tool" not in item for item in normalized[2:])


def test_apply_template_returns_direct_token_ids_and_forwards_kwargs():
    """【测试场景】：应用 Kimi-K3 模板时各高级参数（tools, tool_choice, response_format, reasoning_effort）的透传与强制 Tokenize。

    【背景与目的】：
    即使上游在 `chat_template_kwargs` 中要求了 `tokenize=False` 或 `return_dict=True`，
    `apply_kimi_k3_chat_template` 依然强制保证 `tokenize=True` 并直接返回 Token ID 列表；
    同时验证各配置参数被无损传递给 tokenizer，且仅在模板专用会话副本中执行 tool 消息规范化，不篡改原始消息。
    """
    tokenizer = RecordingTokenizer()
    messages = _history()
    original = copy.deepcopy(messages)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "alpha",
                "parameters": {"type": "object"},
            },
        }
    ]

    prompt_ids = apply_kimi_k3_chat_template(
        tokenizer,
        messages,
        tools=tools,
        tool_choice="required",
        response_format={"type": "json_object"},
        reasoning_effort="high",
        chat_template_kwargs={"tokenize": False, "return_dict": True},
    )

    assert messages == original
    assert prompt_ids == [163584, 163587, 42, 163589]
    assert tokenizer.kwargs["tokenize"] is True
    assert "return_dict" not in tokenizer.kwargs
    assert tokenizer.kwargs["thinking_effort"] == "high"
    assert tokenizer.kwargs["tools"] == tools
    assert tokenizer.kwargs["tool_choice"] == "required"
    assert tokenizer.kwargs["response_format"] == {"type": "json_object"}
    assert tokenizer.conversation[2]["index"] == 1


@pytest.mark.parametrize("effort", ["low", "high", "max"])
def test_apply_template_forwards_supported_reasoning_effort(effort):
    """【测试场景】：思考强度档位（low / high / max）映射为模板的 `thinking_effort`。

    【背景与目的】：
    测试各档位 `reasoning_effort`。
    验证统一映射为 Kimi-K3 tokenizer 约定的 `thinking_effort` 关键字参数。
    """
    tokenizer = RecordingTokenizer()

    apply_kimi_k3_chat_template(
        tokenizer,
        [{"role": "user", "content": "hello"}],
        reasoning_effort=effort,
    )

    assert tokenizer.kwargs["thinking_effort"] == effort


@pytest.mark.parametrize("enabled", [True, False])
def test_apply_template_maps_enable_thinking_toggle(enabled):
    """【测试场景】：参数别名 `enable_thinking` 归一化为模板规范参数 `thinking`。

    【背景与目的】：
    测试客户端传入 `enable_thinking` 开关。
    验证在交由模板时被自动转换为标准的 `thinking` 键，保留布尔值，并移除旧键 `enable_thinking`。
    """
    tokenizer = RecordingTokenizer()

    apply_kimi_k3_chat_template(
        tokenizer,
        [{"role": "user", "content": "hello"}],
        chat_template_kwargs={"enable_thinking": enabled},
    )

    assert tokenizer.kwargs["thinking"] is enabled
    assert "enable_thinking" not in tokenizer.kwargs
