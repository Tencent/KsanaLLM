# Copyright 2026 Tencent Inc.  All rights reserved.

import pytest
from transformers.utils.chat_template_utils import _compile_jinja_template

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.transformers_utils.chat_utils import parse_chat_messages_futures


@pytest.mark.parametrize("content_format", ["string", "openai"])
@pytest.mark.parametrize("content", ["answer", [{"type": "text", "text": "answer"}], None])
@pytest.mark.parametrize("reasoning", [None, "", "Reasoning begins.\n" * 512 + "Reasoning ends."],
                         ids=["null", "empty", "long"])
def test_assistant_reasoning_reaches_chat_template(content_format, content, reasoning):
    """Keep separate reasoning intact through request validation and content normalization."""
    message = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    request = ChatCompletionRequest(messages=[message])
    conversation, _ = parse_chat_messages_futures(request.messages, None, None, content_format)

    template = "{{ messages[0].get('reasoning_content', '') or '' }}"
    rendered = _compile_jinja_template(template).render(messages=conversation)
    assert rendered == (reasoning or "")
    if reasoning is None:
        assert "reasoning_content" not in conversation[0]
    else:
        assert conversation[0]["reasoning_content"] == reasoning
    expected_content = ([{"type": "text", "text": "answer"}] if content is not None else [])
    if content_format == "string":
        expected_content = "answer" if content is not None else ""
    assert conversation[0]["content"] == expected_content


def test_reasoning_preserved_with_tool_calls():
    messages = [
        {"role": "user", "content": "calculate"},
        {"role": "assistant", "content": None, "reasoning_content": "Use calc.",
         "tool_calls": [{"id": "call-0", "type": "function",
                         "function": {"name": "calc", "arguments": '{"x":1}'}}]},
        {"role": "tool", "tool_call_id": "call-0", "content": "1"},
    ]
    conversation, _ = parse_chat_messages_futures(messages, None, None, "string")
    assert conversation[1]["reasoning_content"] == "Use calc."
    assert conversation[1]["tool_calls"][0]["function"]["arguments"] == {"x": 1}
    assert conversation[2]["tool_call_id"] == "call-0"
    assert messages[1]["reasoning_content"] == "Use calc."
    assert messages[1]["content"] is None


def test_messages_without_reasoning_keep_existing_behavior():
    messages = [{"role": "user", "content": "hello"},
                {"role": "assistant", "content": "answer", "tool_calls": []}]
    conversation, _ = parse_chat_messages_futures(messages, None, None, "string")
    assert conversation == [{"role": "user", "content": "hello"},
                            {"role": "assistant", "content": "answer"}]
