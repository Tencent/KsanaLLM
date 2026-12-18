# Copyright 2026 Tencent Inc.  All rights reserved.

"""Build privacy-safe requests with the structural shape of corpus cases."""

from typing import Any, Dict, Optional, Tuple

from .cases import BadCaseSpec


_ROLE_NAMES = {
    "S": "system",
    "U": "user",
    "A": "assistant",
    "T": "tool",
}

_EXTRA_VALUES = {
    "debug_mode": True,
    "delete_prompt_from_output": 1,
    "enable_enhancement": False,
    "generation_config": {},
    "max_length": 4096,
    "max_new_tokens": 128,
    "prompt_cache_key": "sanitized-cache-key",
    "summary": "sanitized",
    "thinking": True,
    "thinking_enabled": True,
    "thinking_tokens": 128,
}


def replay_stream_modes(spec: BadCaseSpec) -> Tuple[bool, ...]:
    if spec.stream_policy == "both":
        return (False, True)
    if spec.stream_policy == "stream_only":
        return (True,)
    if spec.stream_policy == "as_recorded":
        return (spec.stream,)
    raise AssertionError(f"Unknown stream policy: {spec.stream_policy}")


def build_request(
    spec: BadCaseSpec,
    *,
    stream: Optional[bool] = None,
    drop_stream_options: bool = False,
) -> Dict[str, Any]:
    request = {
        "model": "sanitized-model",
        "messages": _build_messages(spec),
        "stream": spec.stream if stream is None else stream,
        "logprobs": spec.logprobs,
        "top_logprobs": spec.top_logprobs,
    }

    if spec.tool_count:
        request["tools"] = _build_tools(spec)
    if spec.tool_choice != "omitted":
        request["tool_choice"] = _build_tool_choice(spec.tool_choice)
    if spec.stream_options and not drop_stream_options:
        request["stream_options"] = {"include_usage": True}
    if spec.response_format:
        request["response_format"] = _build_response_format(
            spec.response_format
        )
    if spec.thinking is not None or spec.enable_thinking is not None:
        kwargs = {}
        if spec.thinking is not None:
            kwargs["thinking"] = spec.thinking
        if spec.enable_thinking is not None:
            kwargs["enable_thinking"] = spec.enable_thinking
        request["chat_template_kwargs"] = kwargs
    if spec.max_tokens is not None:
        request[spec.max_tokens_field] = spec.max_tokens
    if spec.parallel_tool_calls is not None:
        request["parallel_tool_calls"] = spec.parallel_tool_calls
    if spec.reasoning_effort is not None:
        request["reasoning_effort"] = spec.reasoning_effort
    for key in spec.extra_keys:
        request[key] = _EXTRA_VALUES[key]
    return request


def _build_messages(spec: BadCaseSpec):
    calls_by_assistant, ids_by_tool = _history_links(spec.roles)
    tool_assistants = tuple(calls_by_assistant)
    assert spec.null_content <= len(tool_assistants)
    null_assistants = set(tool_assistants[:spec.null_content])

    user_positions = [
        index for index, role in enumerate(spec.roles) if role == "U"
    ]
    assert spec.list_content <= len(user_positions)
    list_users = set(user_positions[:spec.list_content])

    messages = []
    for index, role_code in enumerate(spec.roles):
        role = _ROLE_NAMES[role_code]
        if role == "system":
            messages.append({"role": role, "content": "Sanitized system prompt."})
        elif role == "user":
            content: Any = "Sanitized user request."
            if index in list_users:
                content = [{"type": "text", "text": content}]
            messages.append({"role": role, "content": content})
        elif role == "assistant":
            message = {
                "role": role,
                "content": (
                    None
                    if index in null_assistants
                    else "Sanitized assistant response."
                ),
            }
            call_ids = calls_by_assistant.get(index, ())
            if call_ids:
                message["tool_calls"] = [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "tool_0",
                            "arguments": '{"value":"sanitized"}',
                        },
                    }
                    for call_id in call_ids
                ]
            messages.append(message)
        else:
            messages.append({
                "role": role,
                "tool_call_id": ids_by_tool[index],
                "content": '{"result":"sanitized"}',
            })
    return messages


def _history_links(roles: str):
    calls_by_assistant = {}
    ids_by_tool = {}
    call_index = 0
    for index, role in enumerate(roles):
        if role != "A":
            continue
        tool_index = index + 1
        call_ids = []
        while tool_index < len(roles) and roles[tool_index] == "T":
            call_id = f"call_history_{call_index}"
            call_ids.append(call_id)
            ids_by_tool[tool_index] = call_id
            call_index += 1
            tool_index += 1
        if call_ids:
            calls_by_assistant[index] = tuple(call_ids)

    assert len(ids_by_tool) == roles.count("T")
    return calls_by_assistant, ids_by_tool


def _build_tools(spec: BadCaseSpec):
    tools = []
    for index in range(spec.tool_count):
        function = {
            "name": f"tool_{index}",
            "parameters": (
                _complex_parameters()
                if spec.complex_schema and index == 0
                else _simple_parameters()
            ),
        }
        if index >= spec.missing_descriptions:
            function["description"] = "Sanitized tool description."
        tools.append({"type": "function", "function": function})
    return tools


def _simple_parameters():
    return {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }


def _complex_parameters():
    return {
        "$defs": {
            "Tag": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            }
        },
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {
                "anyOf": [{"type": "integer"}, {"type": "null"}],
                "default": None,
            },
            "tags": {
                "type": "array",
                "items": {"$ref": "#/$defs/Tag"},
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }


def _build_tool_choice(choice: str):
    if choice == "named":
        return {
            "type": "function",
            "function": {"name": "tool_0"},
        }
    return choice


def _build_response_format(response_format: str):
    if response_format == "json_object":
        return {"type": "json_object"}
    assert response_format == "json_schema"
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "badcase_projection",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                    }
                },
                "required": ["items"],
                "additionalProperties": False,
            },
        },
    }
