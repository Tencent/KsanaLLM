# Copyright 2026 Tencent Inc.  All rights reserved.
# Adapted from SGLang sglang/srt/entrypoints/openai/chat_encoding.py.
"""Single home for the chat-encoding dispatch.

Which encoder turns chat messages into prompt tokens is a property of the
model, so the serving path and offline tools resolve it here instead of
re-deriving it from model architectures themselves.
"""

from __future__ import annotations

from typing import Any, List, Optional

from openaiapi.function_call.parser_names import resolve_tool_call_parser_name
from openaiapi.utils import messages_to_dicts


def is_deepseek_v41_arch(*, arch: str, model_type: str) -> bool:
    """Check model_type before matching the DeepseekV4 architecture substring;
    V4.1 configs can also use the V4 architecture name.
    """
    return model_type == "deepseek_v41" or "DeepseekV41" in arch


def resolve_chat_encoding_spec(
    *,
    hf_config: Any,
    tokenizer: Any,
    tool_call_parser: Optional[str] = None,
) -> Optional[str]:
    """Return the chat encoding spec for a model.

    None means the default path (HF chat template); any non-None spec also owns
    reasoning-history rendering (:func:`spec_owns_reasoning_history`).
    """
    canonical_tool_parser = resolve_tool_call_parser_name(tool_call_parser)
    if canonical_tool_parser == "deepseekv41":
        return "dsv41"
    if canonical_tool_parser == "deepseekv4":
        return "dsv4"
    if canonical_tool_parser == "deepseekv32":
        return "dsv32"
    if canonical_tool_parser == "kimi_k3":
        return "kimi_k3"

    architectures = getattr(hf_config, "architectures", None) or []
    arch = architectures[0] if architectures else ""
    model_type = getattr(hf_config, "model_type", None) or ""

    if is_deepseek_v41_arch(arch=arch, model_type=model_type):
        return "dsv41"
    if "DeepseekV4" in arch:
        return "dsv4"
    if "KimiK3" in arch or model_type in ("kimi_k3", "kimi_k31"):
        return "kimi_k3"

    has_chat_template = (
        tokenizer is not None and getattr(tokenizer, "chat_template", None) is not None
    )
    if ("DeepseekV3" in arch or model_type == "deepseek_v32") and not has_chat_template:
        return "dsv32"
    return None


def spec_supports_inline_system(spec: Optional[str]) -> bool:
    """Native encoders verified to render mid-conversation system messages in place."""
    return spec in ("kimi_k3", "dsv41")


def spec_owns_reasoning_history(spec: Optional[str]) -> bool:
    """Whether the encoder for ``spec`` renders assistant reasoning history itself."""
    return spec is not None


def spec_renders_prompt_ids(spec: Optional[str]) -> bool:
    """Whether the encoder for ``spec`` returns pre-tokenized prompt ids."""
    return spec in ("kimi_k3", "dsv4", "dsv41")


def encode_simple_chat(
    *,
    tokenizer: Any,
    spec: Optional[str],
    messages: List[Any],
    thinking_mode: str = "chat",
) -> List[int]:
    """Encode a plain-text chat conversation into prompt token ids."""
    messages = messages_to_dicts(messages)
    if spec in ("dsv4", "dsv41"):
        from openaiapi.parser.deepseek_recipe_renderer import DeepSeekRecipe

        deepseek_recipe = DeepSeekRecipe.from_hf_tokenizer(spec, tokenizer)
        return deepseek_recipe.encode(
            {"messages": list(messages), "thinking": thinking_mode == "thinking"}
        )

    if spec == "dsv32":
        from openaiapi.chat_encoding import encoding_dsv32

        if messages and messages[0]["role"] != "system":
            messages = [{"role": "system", "content": ""}] + list(messages)
        real_input = encoding_dsv32.encode_messages(
            messages, thinking_mode=thinking_mode
        )
        return tokenizer.encode(real_input)

    if getattr(tokenizer, "chat_template", None) is None:
        raise ValueError(
            "This model has no HF chat template and no custom chat encoder; "
            f"cannot encode chat messages with {getattr(tokenizer, 'name_or_path', tokenizer)!r}."
        )
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=False
    )
