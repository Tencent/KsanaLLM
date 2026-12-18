# Copyright 2026 Tencent Inc.  All rights reserved.
"""Backward-compatible reasoning parser name aliases for KsanaLLM historical names."""

import warnings
from typing import Dict, Optional

REASONING_PARSER_ALIASES: Dict[str, str] = {
    "deepseek_r1": "deepseek-r1",
    "deepseek_v3": "deepseek-v3",
    "deepseek_v4": "deepseek-v4",
    "deepseek_v41": "deepseek-v41",
    "qwen3_thinking": "qwen3-thinking",
}


def resolve_reasoning_parser_name(name: Optional[str]) -> Optional[str]:
    """Resolve a reasoning parser name, mapping legacy Ksana names with a warning."""
    if not name:
        return name
    canonical = REASONING_PARSER_ALIASES.get(name.lower())
    if canonical is not None:
        warnings.warn(
            f"Reasoning parser name {name!r} is deprecated; use {canonical!r} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return canonical
    return name
