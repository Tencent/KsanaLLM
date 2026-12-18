# Copyright 2026 Tencent Inc.  All rights reserved.
"""Backward-compatible tool call parser name aliases for KsanaLLM historical names."""

import warnings
from typing import Dict

TOOL_CALL_PARSER_ALIASES: Dict[str, str] = {
    "deepseek_v3": "deepseekv3",
    "deepseek_v31": "deepseekv31",
    "deepseek_v32": "deepseekv32",
    "deepseek_v4": "deepseekv4",
    "deepseek_v41": "deepseekv41",
    "qwen35": "qwen3_coder",
}


def resolve_tool_call_parser_name(name: str) -> str:
    """Resolve a tool call parser name, mapping legacy Ksana names with a warning."""
    canonical = TOOL_CALL_PARSER_ALIASES.get(name)
    if canonical is not None:
        warnings.warn(
            f"Tool call parser name {name!r} is deprecated; use {canonical!r} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return canonical
    return name
