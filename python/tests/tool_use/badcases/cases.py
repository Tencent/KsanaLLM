# Copyright 2026 Tencent Inc.  All rights reserved.

"""Sanitized structural snapshot of the OpenAI bad-case corpus."""

from dataclasses import dataclass
from typing import Optional, Tuple


SOURCE_REPOSITORY = "ksanallm-openai-badcase"
SOURCE_COMMIT = "dd248409b619863abe2b7606235fa49f1faeb8af"
SOURCE_CASE_COUNT = 53

# The corpus runner evaluates these against live HTTP/model responses. The
# request projections below deliberately do not claim to replace those checks.
ONLINE_RESPONSE_CHECKS = frozenset({
    "complete_content",
    "has_output",
    "json_object",
    "logprobs",
    "no_gibberish",
    "no_hang",
    "no_repeat",
    "no_token_leak",
    "protocol",
    "tool_args_json",
    "tool_choice_none",
    "tool_choice_required",
    "tool_choice_specified",
})


@dataclass(frozen=True)
class BadCaseSpec:
    case_id: str
    roles: str
    checks: Tuple[str, ...]
    stream_policy: str = "both"
    tool_count: int = 0
    complex_schema: bool = False
    missing_descriptions: int = 0
    tool_choice: str = "omitted"
    stream: bool = False
    stream_options: bool = False
    response_format: Optional[str] = None
    thinking: Optional[bool] = None
    enable_thinking: Optional[bool] = None
    logprobs: bool = False
    top_logprobs: int = 0
    max_tokens: Optional[int] = None
    max_tokens_field: str = "max_tokens"
    null_content: int = 0
    list_content: int = 0
    parallel_tool_calls: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    extra_keys: Tuple[str, ...] = ()


def _case(
    case_id: str,
    roles: str,
    checks: str,
    *,
    policy: str = "both",
    tools: int = 0,
    complex_schema: bool = False,
    missing_descriptions: int = 0,
    tool_choice: str = "omitted",
    stream: bool = False,
    stream_options: bool = False,
    response_format: Optional[str] = None,
    thinking: Optional[bool] = None,
    enable_thinking: Optional[bool] = None,
    logprobs: bool = False,
    top_logprobs: int = 0,
    max_tokens: Optional[int] = None,
    max_tokens_field: str = "max_tokens",
    null_content: int = 0,
    list_content: int = 0,
    parallel_tool_calls: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    extras: str = "",
) -> BadCaseSpec:
    return BadCaseSpec(
        case_id=case_id,
        roles=roles,
        checks=tuple(checks.split()),
        stream_policy=policy,
        tool_count=tools,
        complex_schema=complex_schema,
        missing_descriptions=missing_descriptions,
        tool_choice=tool_choice,
        stream=stream,
        stream_options=stream_options,
        response_format=response_format,
        thinking=thinking,
        enable_thinking=enable_thinking,
        logprobs=logprobs,
        top_logprobs=top_logprobs,
        max_tokens=max_tokens,
        max_tokens_field=max_tokens_field,
        null_content=null_content,
        list_content=list_content,
        parallel_tool_calls=parallel_tool_calls,
        reasoning_effort=reasoning_effort,
        extra_keys=tuple(extras.split()),
    )


BAD_CASES = (
    _case("smoke_hello", "U", "protocol has_output", max_tokens=16),
    _case(
        "specified_tool", "SU",
        "protocol tool_choice_specified tool_args_json no_token_leak",
        tools=1, complex_schema=True, missing_descriptions=1,
        tool_choice="named", stream=True, enable_thinking=False,
    ),
    _case(
        "required_tool", "SU",
        "protocol tool_choice_required tool_args_json",
        tools=3, complex_schema=True, tool_choice="required", stream=True,
        thinking=True, enable_thinking=False, max_tokens=65536,
    ),
    _case(
        "required_tool_v2", "SU",
        "protocol tool_choice_required tool_args_json",
        tools=15, complex_schema=True, tool_choice="required", stream=True,
        thinking=True, enable_thinking=False, max_tokens=10240,
    ),
    _case(
        "null_description_specified_tool", "SU",
        "protocol tool_choice_specified tool_args_json",
        tools=1, complex_schema=True, missing_descriptions=1,
        tool_choice="named", stream=True,
    ),
    _case(
        "logprobs_r1", "SU", "protocol has_output logprobs",
        stream=True, logprobs=True, top_logprobs=3, max_tokens=65536,
        extras="thinking",
    ),
    _case(
        "json_object", "U", "protocol json_object no_repeat",
        stream=True, response_format="json_object", max_tokens=10240,
    ),
    _case(
        "json_schema", "SUAU", "protocol json_object",
        stream=True, response_format="json_schema",
    ),
    _case(
        "json_object_repeat", "U", "protocol json_object no_repeat",
        stream=True, response_format="json_object", max_tokens=10240,
        extras="summary thinking_enabled thinking_tokens",
    ),
    _case(
        "default_args", "UU", "protocol has_output tool_args_json",
        tools=7, stream=True, extras="debug_mode",
    ),
    _case(
        "multi_tool", "SU", "protocol has_output tool_args_json",
        tools=4, stream=True, stream_options=True, max_tokens=64000,
        max_tokens_field="max_completion_tokens",
    ),
    _case(
        "multi_tool_v2", "SUAT", "protocol has_output tool_args_json",
        tools=4, stream=True, stream_options=True, max_tokens=64000,
        max_tokens_field="max_completion_tokens",
    ),
    _case(
        "multi_round", "UAU", "protocol has_output", stream=True,
        thinking=False, extras="debug_mode enable_enhancement",
    ),
    _case(
        "longer_multi_round", "SUAUAUAUAUAUAUAUAUAU",
        "protocol has_output",
    ),
    _case(
        "null_content", "SUAUAT", "protocol has_output",
        tools=1, complex_schema=True, stream=True, max_tokens=8192,
    ),
    _case(
        "thinking_enabled", "SU", "protocol has_output",
        tools=1, tool_choice="auto", stream=True, max_tokens=16384,
        extras=(
            "delete_prompt_from_output max_length max_new_tokens "
            "thinking_enabled thinking_tokens"
        ),
    ),
    _case(
        "non_json_1", "SU", "protocol has_output tool_args_json",
        tools=4, complex_schema=True, tool_choice="auto", stream=True,
        thinking=True, enable_thinking=True, reasoning_effort="low",
        extras="debug_mode",
    ),
    _case(
        "non_json_2", "SU", "protocol has_output tool_args_json",
        tools=18, complex_schema=True, thinking=False, max_tokens=1024,
    ),
    _case(
        "non_json_3", "SU", "protocol has_output tool_args_json",
        tools=3, stream=True, max_tokens=3000,
        max_tokens_field="max_completion_tokens",
    ),
    _case(
        "non_json_4", "SUAT", "protocol has_output tool_args_json",
        tools=4, stream=True, max_tokens=32768,
    ),
    _case(
        "non_json_5", "SUATAT", "protocol has_output tool_args_json",
        tools=4, stream=True, extras="delete_prompt_from_output max_length",
    ),
    _case(
        "non_json_6", "SU", "protocol has_output tool_args_json",
        tools=2, complex_schema=True, stream=True, list_content=1,
    ),
    _case(
        "fully_think_auto_stream", "SU",
        "protocol has_output tool_args_json", policy="as_recorded",
        tools=4, complex_schema=True, tool_choice="auto", stream=True,
        thinking=True, enable_thinking=True,
    ),
    _case(
        "fully_think_auto_nostream", "SU",
        "protocol has_output tool_args_json", policy="as_recorded",
        tools=4, complex_schema=True, tool_choice="auto",
        thinking=True, enable_thinking=True,
    ),
    _case(
        "fully_nothink_auto_stream", "SU",
        "protocol has_output tool_args_json", policy="as_recorded",
        tools=4, complex_schema=True, tool_choice="auto", stream=True,
        thinking=False, enable_thinking=False,
    ),
    _case(
        "fully_nothink_auto_nostream", "SU",
        "protocol has_output tool_args_json", policy="as_recorded",
        tools=4, complex_schema=True, tool_choice="auto",
        thinking=False, enable_thinking=False,
    ),
    _case(
        "fully_think_required_stream", "SU",
        "protocol tool_choice_required tool_args_json", policy="as_recorded",
        tools=3, complex_schema=True, tool_choice="required", stream=True,
        thinking=True, enable_thinking=True, max_tokens=65536,
    ),
    _case(
        "fully_think_required_nostream", "SU",
        "protocol tool_choice_required tool_args_json", policy="as_recorded",
        tools=3, complex_schema=True, tool_choice="required",
        thinking=True, enable_thinking=True, max_tokens=65536,
    ),
    _case(
        "fully_nothink_required_stream", "SU",
        "protocol tool_choice_required tool_args_json", policy="as_recorded",
        tools=3, complex_schema=True, tool_choice="required", stream=True,
        thinking=False, enable_thinking=False, max_tokens=65536,
    ),
    _case(
        "fully_nothink_required_nostream", "SU",
        "protocol tool_choice_required tool_args_json", policy="as_recorded",
        tools=3, complex_schema=True, tool_choice="required",
        thinking=False, enable_thinking=False, max_tokens=65536,
    ),
    _case(
        "kimi_k26_leak_tool_token",
        "SUATATTTATATATATATUATATATATATATATATATATATAT",
        "protocol has_output no_token_leak tool_args_json", tools=4,
        max_tokens=32000,
        extras=(
            "delete_prompt_from_output max_length max_new_tokens "
            "prompt_cache_key thinking_enabled"
        ),
    ),
    _case(
        "kimi_k26_content_repeat", "SUATTTAUATATAUAUATTTAUATTTAUATTT",
        "protocol has_output no_repeat", tools=10, max_tokens=4096,
        extras=(
            "delete_prompt_from_output max_length max_new_tokens "
            "prompt_cache_key thinking_enabled"
        ),
    ),
    _case(
        "kimi_k26_toolnone_returntool", "SUATATATAT",
        "protocol has_output tool_choice_none no_token_leak",
        tool_choice="none", max_tokens=4096,
        extras=(
            "delete_prompt_from_output max_length max_new_tokens "
            "prompt_cache_key thinking_enabled"
        ),
    ),
    _case(
        "kimi_fc_sql", "SUUATUATUATUATUATUATU",
        "protocol has_output tool_args_json", tools=25,
        complex_schema=True, tool_choice="auto", stream=True,
        max_tokens=20000,
        extras="delete_prompt_from_output max_length max_new_tokens",
    ),
    _case(
        "qq_nocontent", "SUATT", "protocol has_output", tools=6,
        max_tokens=4096,
        extras=(
            "delete_prompt_from_output max_length max_new_tokens "
            "prompt_cache_key thinking_enabled"
        ),
    ),
    _case(
        "p800_repeat", "SUAT", "protocol has_output no_repeat", tools=5,
        max_tokens=4096,
        extras=(
            "delete_prompt_from_output max_length max_new_tokens "
            "prompt_cache_key thinking_enabled"
        ),
    ),
    _case(
        "p800_blank", "SU", "protocol has_output", tools=6, stream=True,
        thinking=False, enable_thinking=False, max_tokens=4096,
        max_tokens_field="max_completion_tokens",
        extras="prompt_cache_key thinking_enabled",
    ),
    _case(
        "p800_notools_start_func", "SUAUATATAUAUATATT",
        "protocol has_output", tools=8, max_tokens=4096,
        extras=(
            "delete_prompt_from_output max_length max_new_tokens "
            "prompt_cache_key thinking_enabled"
        ),
    ),
    _case(
        "p800_notools_line33", "SUATATAUATAU", "protocol has_output",
        tools=5, max_tokens=32000,
        max_tokens_field="max_completion_tokens",
        extras="prompt_cache_key thinking_enabled",
    ),
    _case(
        "dsv4_flash_repeat", "SUATTATATUATATUATATUATATUATATU",
        "protocol has_output no_repeat no_gibberish", tools=26,
        complex_schema=True, stream=True, stream_options=True,
        max_tokens=4096,
        extras="delete_prompt_from_output max_length max_new_tokens",
    ),
    _case(
        "dsv31_hang_stream", "SUATATATAT",
        "protocol no_hang has_output", policy="stream_only",
        extras="generation_config",
    ),
    _case(
        "incomplete_content", "SU", "protocol has_output complete_content",
        tools=10, stream=True, stream_options=True, max_tokens=8192,
        max_tokens_field="max_completion_tokens",
        parallel_tool_calls=False, extras="thinking_enabled",
    ),
    _case(
        "dsv31_gibberish", "SU",
        "protocol has_output no_repeat no_gibberish", tools=11,
        complex_schema=True, max_tokens=3000,
        max_tokens_field="max_completion_tokens", reasoning_effort="high",
    ),
    _case(
        "dsv31_gibberish_v2", "SUATATAT",
        "protocol has_output no_repeat no_gibberish", tools=6,
        complex_schema=True,
    ),
    _case(
        "dsv31_gibberish_v3", "SUATATATATAT",
        "protocol has_output no_repeat no_gibberish", tools=6,
        complex_schema=True,
    ),
    _case(
        "dsv32_long", "SUATATTTAT",
        "protocol no_hang has_output tool_args_json", tools=52,
        complex_schema=True, stream=True, max_tokens=32768,
        extras="delete_prompt_from_output max_length max_new_tokens",
    ),
    _case(
        "dsv32_struct", "SU", "protocol json_object", stream=True,
        response_format="json_schema", max_tokens=30000,
        extras="delete_prompt_from_output max_length max_new_tokens",
    ),
    _case(
        "dsv32_bug", "SUAATAATAATAAT",
        "protocol has_output tool_args_json", tools=1,
        missing_descriptions=1, stream=True, null_content=4,
    ),
    _case(
        "non_json_4_dsv32", "SUAT", "protocol has_output tool_args_json",
        tools=4, stream=True, thinking=True, max_tokens=32768,
        extras="debug_mode",
    ),
    _case(
        "glm5_nocontent", "SUATATATATTT", "protocol has_output", tools=9,
        complex_schema=True, max_tokens=6000,
        extras=(
            "delete_prompt_from_output max_length max_new_tokens "
            "thinking_enabled"
        ),
    ),
    _case(
        "glm5_gibberish", "SUATATATATAT",
        "protocol has_output no_repeat no_gibberish", tools=9,
        tool_choice="auto", stream=True,
    ),
    _case(
        "glm5_think", "SUATATU", "protocol has_output tool_args_json",
        tools=10, complex_schema=True, tool_choice="auto", stream=True,
        stream_options=True, max_tokens=16000,
        extras=(
            "delete_prompt_from_output max_length max_new_tokens "
            "thinking_enabled thinking_tokens"
        ),
    ),
    _case(
        "glm5_non", "SUAATATATAT", "protocol has_output", tools=3,
        tool_choice="auto", stream=True, max_tokens=16384,
        extras=(
            "delete_prompt_from_output max_length max_new_tokens "
            "thinking_enabled"
        ),
    ),
)

BAD_CASES_BY_ID = {case.case_id: case for case in BAD_CASES}
