# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Fast SSE chunk serialization helpers using orjson."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Union

import orjson

from openaiapi.openai_protocol import DeltaFunctionCall, DeltaMessage, DeltaToolCall


def serialize_delta_message(delta_message: DeltaMessage) -> Dict[str, Any]:
    """Serialize set fields, omitting None, empty strings and empty tool calls."""
    if type(delta_message) is not DeltaMessage or getattr(delta_message, "model_extra", None):
        delta_dict = delta_message.model_dump(exclude_unset=True, exclude_none=True)
        if delta_dict.get("tool_calls") == []:
            del delta_dict["tool_calls"]
        return {k: v for k, v in delta_dict.items() if v != ""}

    fields_set = delta_message.model_fields_set
    delta_dict: Dict[str, Any] = {}
    if "role" in fields_set:
        role_val = delta_message.role
        if role_val is not None and role_val != "":
            delta_dict["role"] = role_val
    if "content" in fields_set:
        content_val = delta_message.content
        if content_val is not None and content_val != "":
            delta_dict["content"] = content_val
    if "reasoning_content" in fields_set:
        reasoning_val = delta_message.reasoning_content
        if reasoning_val is not None and reasoning_val != "":
            delta_dict["reasoning_content"] = reasoning_val
    if "tool_calls" in fields_set:
        tool_calls = delta_message.tool_calls
        if tool_calls:
            serialized_calls = []
            for tc in tool_calls:
                if type(tc) is not DeltaToolCall or getattr(tc, "model_extra", None):
                    serialized_calls.append(
                        tc.model_dump(exclude_unset=True, exclude_none=True)
                    )
                    continue
                tc_fields = tc.model_fields_set
                tc_dict: Dict[str, Any] = {}
                if "id" in tc_fields and tc.id is not None:
                    tc_dict["id"] = tc.id
                if "type" in tc_fields and tc.type is not None:
                    tc_dict["type"] = tc.type
                if "index" in tc_fields and tc.index is not None:
                    tc_dict["index"] = tc.index
                if "function" in tc_fields and tc.function is not None:
                    fn = tc.function
                    if type(fn) is not DeltaFunctionCall or getattr(fn, "model_extra", None):
                        tc_dict["function"] = fn.model_dump(
                            exclude_unset=True, exclude_none=True
                        )
                    else:
                        fn_fields = fn.model_fields_set
                        fn_dict: Dict[str, Any] = {}
                        if "name" in fn_fields and fn.name is not None:
                            fn_dict["name"] = fn.name
                        if "arguments" in fn_fields and fn.arguments is not None:
                            fn_dict["arguments"] = fn.arguments
                        tc_dict["function"] = fn_dict
                serialized_calls.append(tc_dict)
            delta_dict["tool_calls"] = serialized_calls
    if "hidden_states" in fields_set:
        hidden_val = delta_message.hidden_states
        if hidden_val is not None and (not isinstance(hidden_val, str) or hidden_val != ""):
            delta_dict["hidden_states"] = hidden_val
    return delta_dict


def format_chat_sse_chunk(
    request_id: str,
    model_name: str,
    *,
    delta_dict: Dict[str, Any],
    created_time: Optional[int] = None,
    object_type: str = "chat.completion.chunk",
    choice_index: int = 0,
    finish_reason: Optional[str] = None,
    logprobs: Optional[Any] = None,
    matched_stop: Union[None, int, str] = None,
    usage: Optional[Any] = None,
    times: Optional[Any] = None,
    sglext: Optional[Any] = None,
) -> str:
    """Format a ChatCompletion SSE chunk directly via orjson."""
    serialized_logprobs = (
        logprobs.model_dump(exclude_unset=True)
        if hasattr(logprobs, "model_dump")
        else logprobs
    )
    choice_data: Dict[str, Any] = {
        "index": choice_index,
        "delta": delta_dict,
        "finish_reason": finish_reason,
        "logprobs": serialized_logprobs,
    }
    if matched_stop is not None:
        choice_data["matched_stop"] = matched_stop

    chunk_data: Dict[str, Any] = {
        "id": request_id,
        "object": object_type,
        "created": created_time if created_time is not None else int(time.time()),
        "model": model_name,
        "choices": [choice_data],
    }
    if usage:
        chunk_data["usage"] = (
            usage.model_dump(exclude_none=True)
            if hasattr(usage, "model_dump")
            else usage
        )
    if times:
        chunk_data["times"] = (
            times.model_dump(exclude_none=True)
            if hasattr(times, "model_dump")
            else times
        )
    if sglext is not None:
        chunk_data["sglext"] = (
            sglext.model_dump(exclude_none=True)
            if hasattr(sglext, "model_dump")
            else sglext
        )
    if "hidden_states" in delta_dict:
        serialized = orjson.dumps(chunk_data, option=orjson.OPT_SERIALIZE_NUMPY)
    else:
        try:
            serialized = orjson.dumps(chunk_data)
        except TypeError:
            serialized = orjson.dumps(chunk_data, option=orjson.OPT_SERIALIZE_NUMPY)
    return f"data: {serialized.decode()}\n\n"
