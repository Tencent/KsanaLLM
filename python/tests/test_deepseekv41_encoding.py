# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Tests for the DeepSeek-V4.1 chat encoding (``openaiapi.encoding_dsv41``).

V4.1 differs from V4 in three prompt-format ways: spaced DSML tag names, a
numeric reasoning-effort budget in [1, 100], and mid-conversation system
messages that count as user messages for the assistant generation header.

The expectations below are the DeepSeek-V4.1 release reference outputs; the
encoder reproduces all five ``DeepSeek-V4.1-Flash/encoding/tests`` golden fixtures
byte-for-byte.

Run from the repository ``python/`` directory:
    PYTHONPATH=. python3 -m pytest tests/test_deepseekv41_encoding.py -q
"""
import copy
import json

import pytest

from openaiapi import encoding_dsv41 as enc
from openaiapi.openai_protocol import ChatCompletionToolsParam

BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
SYSTEM = "<｜System｜>"
USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"
EFFORT = (
    "Reasoning Effort: {budget} "
    "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)

TOOL_CALL_OUTPUT = (
    '  reason  </think>summary\n\n'
    '<｜DSML｜ calls>\n'
    '<｜DSML｜ invoke name="lookup">\n'
    '<｜DSML｜ parameter name="query" string="true">value'
    '</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="limit" string="false">2'
    '</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n'
    '</｜DSML｜ calls>' + EOS
)


def make_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up a value",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
            },
        },
    }


def make_tool_call_messages() -> list:
    return [
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "reasoning_content": "  reason  ",
            "content": "summary",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": '{"query":"value","limit":2}',
                    },
                }
            ],
        },
    ]


# ==============================================================================
# Reasoning effort
# ==============================================================================

@pytest.mark.parametrize(
    ("effort", "budget"),
    [(None, 75), ("low", 50), ("high", 75), ("max", 100),
     (1, 1), (42, 42), (100, 100)],
)
def test_reasoning_effort_is_rendered_as_a_1_100_budget(effort, budget):
    prompt = enc.encode_messages(
        [{"role": "user", "content": "question"}],
        thinking_mode="thinking",
        reasoning_effort=effort,
    )

    assert prompt == (
        BOS + SYSTEM + EFFORT.format(budget=budget)
        + USER + "question" + ASSISTANT + "<think>"
    )


def test_chat_mode_has_no_effort_prefix_and_no_system_token():
    prompt = enc.encode_messages(
        [{"role": "user", "content": "hello"}],
        thinking_mode="chat",
        reasoning_effort="max",
    )

    assert prompt == BOS + USER + "hello" + ASSISTANT + "</think>"
    assert "Reasoning Effort:" not in prompt


def test_effort_prefix_is_only_added_to_the_first_message():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "question"},
    ]

    assert "Reasoning Effort:" not in enc.render_message(
        1, messages, thinking_mode="thinking", reasoning_effort=100)
    assert "Reasoning Effort:" not in enc.render_message(
        0, messages, thinking_mode="chat", reasoning_effort=100)


@pytest.mark.parametrize("effort", [-1, 0, 101, "medium", 1.5, True])
def test_out_of_range_or_unknown_effort_is_rejected(effort):
    with pytest.raises((ValueError, AssertionError)):
        enc.encode_messages(
            [{"role": "user", "content": "question"}],
            thinking_mode="thinking",
            reasoning_effort=effort,
        )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (True, None),
        (False, None),
        ("low", "low"),
        ("xhigh", None),
        ("medium", None),
        (75, 75),
        (0, None),
        (101, None),
        (0.9, None),
        (1.5, None),
    ],
)
def test_resolve_reasoning_effort_filters_unsupported_values(value, expected):
    """The adapter feeds request.reasoning_effort through this, so an
    unsupported value turns into the encoder default instead of an error."""
    assert enc.resolve_reasoning_effort(value) == expected


# ==============================================================================
# System token
# ==============================================================================

def test_leading_system_message_uses_the_system_token():
    prompt = enc.encode_messages(
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "hello"},
        ],
        thinking_mode="chat",
    )

    assert prompt == (
        BOS + SYSTEM + "You are a helpful assistant."
        + USER + "hello" + ASSISTANT + "</think>"
    )


def test_mid_conversation_system_message_triggers_the_assistant_header():
    prompt = enc.encode_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
            {"role": "system", "content": "mid sys"},
        ],
        thinking_mode="thinking",
        reasoning_effort=88,
    )

    assert prompt == (
        BOS + SYSTEM + EFFORT.format(budget=88)
        + "sys" + USER + "q1" + ASSISTANT + "</think>a1" + EOS
        + SYSTEM + "mid sys" + ASSISTANT + "<think>"
    )


@pytest.mark.parametrize("thinking_mode, head, tail", [
    ("chat", "", "</think>"),
    ("thinking", EFFORT.format(budget=75), "<think>"),
])
def test_trailing_system_message_opens_generation(thinking_mode, head, tail):
    """A conversation whose last message is the system prompt still generates.

    A system-only request is a valid chat completion request, and encoding it
    without the assistant header leaves the engine with nothing to continue, so
    it stops on the first token. Matches deepseek-recipe's rendering.
    """
    prompt = enc.encode_messages(
        [{"role": "system", "content": "sys"}],
        thinking_mode=thinking_mode,
    )

    assert prompt == BOS + SYSTEM + head + "sys" + ASSISTANT + tail


def test_system_message_before_assistant_opens_that_history_turn():
    prompt = enc.encode_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q1"},
        ],
        thinking_mode="chat",
    )

    assert prompt == (
        BOS + SYSTEM + "sys" + ASSISTANT + "</think>a1" + EOS
        + USER + "q1" + ASSISTANT + "</think>"
    )


# ==============================================================================
# DSML tags
# ==============================================================================

def test_tool_instructions_use_spaced_dsml_tags():
    prompt = enc.encode_messages(
        [
            {"role": "system", "content": "system", "tools": [make_tool()]},
            {"role": "user", "content": "question"},
        ],
        thinking_mode="chat",
    )

    assert (
        '<｜DSML｜ calls>\n'
        '<｜DSML｜ invoke name="$TOOL_NAME">\n'
        '<｜DSML｜ parameter name="$PARAMETER_NAME" '
        'string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>'
    ) in prompt
    # None of the unspaced V4 spellings may leak into the prompt.
    assert "<｜DSML｜tool_calls>" not in prompt
    assert "<｜DSML｜invoke" not in prompt
    assert "<｜DSML｜parameter" not in prompt


def test_renders_spaced_dsml_tool_call():
    assert enc.render_message(
        1, make_tool_call_messages(), thinking_mode="thinking"
    ) == TOOL_CALL_OUTPUT


def test_parsed_tool_call_reencodes_identically():
    messages = make_tool_call_messages()
    parsed = enc.parse_message_from_completion_text(
        TOOL_CALL_OUTPUT, thinking_mode="thinking"
    )

    assert parsed["role"] == "assistant"
    assert parsed["reasoning_content"] == "  reason  "
    assert parsed["content"] == "summary"
    assert parsed["tool_calls"][0]["function"]["name"] == "lookup"
    assert json.loads(parsed["tool_calls"][0]["function"]["arguments"]) == {
        "query": "value",
        "limit": 2,
    }
    assert enc.encode_messages(
        [parsed], thinking_mode="thinking", context=messages[:1]
    ) == TOOL_CALL_OUTPUT


def test_parse_rejects_unspaced_v4_dsml():
    unspaced = (
        TOOL_CALL_OUTPUT.replace("｜DSML｜ calls", "｜DSML｜tool_calls")
        .replace("｜DSML｜ invoke", "｜DSML｜invoke")
        .replace("｜DSML｜ parameter", "｜DSML｜parameter")
    )

    with pytest.raises((AssertionError, ValueError)):
        enc.parse_message_from_completion_text(unspaced, thinking_mode="thinking")


def test_tool_payload_keeps_openai_field_order_and_drops_defaults():
    """The encoder copies these dicts into the prompt, so pydantic defaults and
    the declaration order must not leak into the rendered schema."""
    tool = ChatCompletionToolsParam(
        type="function",
        function={"name": "lookup", "parameters": {"type": "object"}},
    )

    payload = enc.tool_payload_for_encoding(tool)

    assert list(payload) == ["type", "function"]
    # `strict` and `description` were never set, so they must not appear.
    assert list(payload["function"]) == ["name", "parameters"]


def test_tool_namespace_is_dropped_matching_sglang():
    """Known deviation, locked on purpose (see the NOTE in
    ``tools_from_openai_format``): namespaces are not supported, matching
    sglang. Without this test the gap can be "fixed" in one half only."""
    tool = make_tool()
    tool["namespace"] = {"name": "search", "description": "Search tools."}

    rendered = enc.tools_from_openai_format([enc.tool_payload_for_encoding(tool)])[0]

    assert rendered["name"] == "lookup"
    assert "search::lookup" not in enc.to_json(rendered)


def test_qualified_tool_name_is_passed_through_unsplit():
    """A tool carrying ``namespace`` renders as its bare name, and a qualified
    name is never split back into name + namespace when parsing."""
    messages = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "namespace": "search",
                    "function": {"name": "lookup", "arguments": '{"q":"v"}'},
                }
            ],
        },
    ]
    assert '<｜DSML｜ invoke name="lookup">' in enc.render_message(
        1, messages, thinking_mode="chat")

    parsed = enc.parse_message_from_completion_text(
        '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="search::lookup">\n'
        '<｜DSML｜ parameter name="q" string="true">v</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n</｜DSML｜ calls>' + EOS,
        thinking_mode="chat",
    )

    assert parsed["tool_calls"][0]["function"]["name"] == "search::lookup"
    assert "namespace" not in parsed["tool_calls"][0]


def test_tool_payload_keeps_an_explicit_strict_flag_last():
    tool = ChatCompletionToolsParam(
        type="function",
        function={
            "name": "lookup",
            "description": "d",
            "parameters": {"type": "object"},
            "strict": True,
        },
    )

    payload = enc.tool_payload_for_encoding(tool)

    assert list(payload["function"]) == [
        "name", "description", "parameters", "strict",
    ]


# ==============================================================================
# Multi-turn flow / preprocessing
# ==============================================================================

def test_drop_thinking_removes_earlier_turn_reasoning():
    prompt = enc.encode_messages(
        [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
            {"role": "user", "content": "q2"},
        ],
        thinking_mode="thinking",
        drop_thinking=True,
    )

    assert USER + "q1" + ASSISTANT + "</think>a1" + EOS in prompt
    assert "r1" not in prompt
    assert prompt.endswith(USER + "q2" + ASSISTANT + "<think>")


def test_tools_disable_drop_thinking():
    """Tool-calling conversations keep every turn's reasoning, because the model
    needs the full context to track multi-step calls."""
    prompt = enc.encode_messages(
        [
            {"role": "system", "content": "", "tools": [make_tool()]},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
            {"role": "user", "content": "q2"},
        ],
        thinking_mode="thinking",
        drop_thinking=True,
    )

    assert "r1" in prompt


def test_tool_messages_are_merged_into_user_content_blocks():
    merged = enc.merge_tool_messages([
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "tool_call_id": "a", "content": "r1"},
        {"role": "tool", "tool_call_id": "b", "content": "r2"},
    ])

    assert len(merged) == 2
    assert merged[1]["role"] == "user"
    assert [block["type"] for block in merged[1]["content_blocks"]] == [
        "tool_result", "tool_result",
    ]


def test_task_special_token_is_appended_after_the_user_message():
    prompt = enc.encode_messages(
        [{"role": "user", "content": "classify me", "task": "query"}],
        thinking_mode="chat",
    )

    assert prompt.endswith("classify me<｜query｜>")
    assert ASSISTANT not in prompt


# ==============================================================================
# Images
# ==============================================================================

def test_image_blocks_become_placeholders_in_prompt_order():
    prompt, media = enc.encode_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "inspect"},
                    {"type": "image_url",
                     "image_url": {"url": "/unused/image.png"}},
                ],
            }
        ],
        thinking_mode="chat",
        return_multi_modal_data=True,
    )

    assert prompt == (
        BOS + USER + "inspect\n\n" + enc.IMAGE_PLACEHOLDER
        + ASSISTANT + "</think>"
    )
    assert media == {"images": [{"type": "image", "url": "/unused/image.png"}]}


def test_image_placeholder_in_text_is_rejected():
    with pytest.raises(ValueError):
        enc.encode_messages(
            [{"role": "user", "content": f"hi {enc.IMAGE_PLACEHOLDER}"}],
            thinking_mode="chat",
        )


@pytest.mark.parametrize("role", ["user", "tool"])
def test_image_placeholder_in_text_is_rejected_for_tool(role):
    with pytest.raises(ValueError):
        enc.encode_messages(
            [{"role": role, "content": f"hi {enc.IMAGE_PLACEHOLDER}"}],
            thinking_mode="chat",
        )


# ==============================================================================
# Tool results: structured content and turn boundaries
# ==============================================================================

def test_user_parts_list_is_not_wrapped_in_text_block():
    merged = enc.merge_tool_messages(
        [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    )

    assert merged[0]["content_blocks"] == [{"type": "text", "text": "hello"}]


def test_tool_content_blocks_are_preserved():
    structured = [
        {"type": "text", "text": "result"},
        {"type": "image_url", "image_url": {"url": "a.png"}},
    ]
    merged = enc.merge_tool_messages(
        [{"role": "tool", "tool_call_id": "a", "content_blocks": structured}]
    )

    assert merged[0]["content_blocks"][0]["content"] == structured


def test_tool_result_only_user_message_does_not_start_new_turn():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "calling"},
        {
            "role": "user",
            "content_blocks": [
                {"type": "tool_result", "tool_use_id": "a", "content": "ok"}
            ],
        },
    ]

    assert enc.find_last_user_index(messages) == 0


@pytest.mark.parametrize(
    "input_format",
    ["content_blocks", "tool_messages", "tool_content_blocks", "context"],
)
def test_tool_result_images_follow_prompt_order(input_format):
    history = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "history.png"}},
            ],
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": name,
                    "type": "function",
                    "function": {"name": name, "arguments": "{}"},
                }
                for name in ("a", "b")
            ],
        },
    ]
    results = [
        {
            "type": "tool_result",
            "tool_use_id": name,
            "content": [
                {"type": "text", "text": f"result {name}"},
                {"type": "image_url", "image_url": {"url": f"{name}.png"}},
            ],
        }
        for name in ("b", "a")
    ]
    if input_format in ("tool_messages", "tool_content_blocks"):
        content_field = (
            "content_blocks" if input_format == "tool_content_blocks" else "content"
        )
        messages = history + [
            {
                "role": "tool",
                "tool_call_id": block["tool_use_id"],
                content_field: block["content"],
            }
            for block in results
        ]
        context = []
    elif input_format == "context":
        messages = [{"role": "user", "content_blocks": results}]
        context = history
    else:
        messages = history + [{"role": "user", "content_blocks": results}]
        context = []

    original = copy.deepcopy((messages, context))

    prompt, media = enc.encode_messages(
        messages,
        thinking_mode="chat",
        context=context,
        return_multi_modal_data=True,
    )

    assert prompt.endswith(
        f"{USER}<tool_result>result a\n\n{enc.IMAGE_PLACEHOLDER}</tool_result>\n\n"
        f"<tool_result>result b\n\n{enc.IMAGE_PLACEHOLDER}</tool_result>"
        f"{ASSISTANT}</think>"
    )
    expected_urls = (
        ["a.png", "b.png"] if context else ["history.png", "a.png", "b.png"]
    )
    assert media == {"images": [{"type": "image", "url": url} for url in expected_urls]}
    assert (messages, context) == original
