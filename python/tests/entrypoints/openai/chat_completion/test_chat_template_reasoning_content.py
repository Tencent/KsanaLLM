# Copyright 2026 Tencent Inc.  All rights reserved.

import pytest
from jinja2 import Template

from openaiapi.transformers_utils.chat_utils import parse_chat_messages_futures


@pytest.mark.parametrize(("content_format", "reasoning"),
                         [("string", "Check step one.\nCheck step two."),
                          ("openai", "Check step one.\nCheck step two."), ("string", " \t\n")],
                         ids=["string", "openai", "whitespace"])
def test_assistant_reasoning_reaches_chat_template(content_format, reasoning):
    """Message normalization must retain reasoning for the model's template."""
    content = [{"type": "text", "text": "answer"}]
    messages = [{"role": "assistant", "content": content, "reasoning_content": reasoning}]
    conversation, _ = parse_chat_messages_futures(messages, None, None, content_format)

    rendered = Template("{{ messages[0].reasoning_content }}").render(messages=conversation)
    assert rendered == reasoning
    assert conversation[0]["content"] == ("answer" if content_format == "string" else content)


@pytest.mark.parametrize("reasoning_fields", [{}, {"reasoning_content": None}, {"reasoning_content": ""}],
                         ids=["absent", "null", "empty"])
def test_optional_reasoning_keeps_content_unchanged(reasoning_fields):
    messages = [{"role": "assistant", "content": "answer", **reasoning_fields}]
    conversation, _ = parse_chat_messages_futures(messages, None, None, "string")
    expected = {"role": "assistant", "content": "answer"}
    assert conversation == [expected]
    template = Template("{% if 'reasoning_content' in messages[0] %}present{% else %}absent{% endif %}")
    assert template.render(messages=conversation) == "absent"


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
    assert conversation[1]["content"] == ""
