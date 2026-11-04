# Copyright 2026 Tencent Inc.  All rights reserved.

"""Reasoning parser registration for Kimi-K2 / Kimi-K2.5.

Kimi-K2 follows the DeepSeek-V3 channel layout: ``<think>...</think>``
followed by the answer, and the model may emit an empty think block when
thinking is disabled.  Reuse ``DeepSeekV3ReasoningParser`` rather than
maintaining a second implementation, so ``--reasoning-parser kimi_k2`` and
``--reasoning-parser deepseek_v3`` stay behaviourally identical.
"""

from openaiapi.reasoning import ReasoningParserManager

from .deepseek_v3_reasoning_parser import DeepSeekV3ReasoningParser


@ReasoningParserManager.register_module("kimi_k2")
class KimiK2ReasoningParser(DeepSeekV3ReasoningParser):
    """Kimi-K2/Kimi-K2.5 reasoning parser backed by the DeepSeek-V3 semantics."""
