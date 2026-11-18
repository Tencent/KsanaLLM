# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Chat encodings for OpenAI Chat Completions v2 and their manager."""

import json
from typing import Dict, Optional, Tuple, Type

from utilize.logger import get_logger

from .abs_chat_encoding import ChatEncoding, EnginePrompt
from .deepseek_chat_encoding import DeepSeekV32ChatEncoding, DeepSeekV41ChatEncoding, DeepSeekV4ChatEncoding
from .delegating_chat_encoding import DelegatingChatEncoding
from .plain_chat_encoding import PlainChatEncoding

logger = get_logger(__name__)

# --tool-call-parser values whose model v1 renders with a DeepSeek encoding: served natively.
_NATIVE_TOOL_PARSERS = {
    "deepseek_v32": DeepSeekV32ChatEncoding,
    "deepseek_v4": DeepSeekV4ChatEncoding,
    "deepseek_v41": DeepSeekV41ChatEncoding,
}

# auto: (chat template marker, reasoning parser when <think> is a token, tool parser). Most specific first.
_TEMPLATE_RULES = (
    ("<|tool_calls_section_begin|>", "kimi_k2", "kimi_k2"),
    ("<arg_key>", "glm45", "glm47"),
    ("<function=", "qwen3", "qwen35"),
    ("<tool_call>", "qwen3", "hermes"),
)


class ChatEncodingManager:
    """Registry of chat encodings, same shape as ``ReasoningParserManager`` / ``ToolParserManager``."""

    chat_encodings: Dict[str, Type[ChatEncoding]] = {}

    @classmethod
    def register_module(cls, module: Type[ChatEncoding]) -> Type[ChatEncoding]:
        cls.chat_encodings[module.name] = module
        return module

    @classmethod
    def get_chat_encoding(cls, name: str) -> Type[ChatEncoding]:
        if name not in cls.chat_encodings:
            raise KeyError(f"chat encoding '{name}' not found; choices: {sorted(cls.chat_encodings)}")
        return cls.chat_encodings[name]

    @classmethod
    def detect(cls, tokenizer, chat_template: Optional[str], hf_config) -> Tuple[Type[ChatEncoding], Dict]:
        """Pick an encoding (and legacy parser names for delegation) from the model files."""
        for module in cls.chat_encodings.values():
            if module.detect(tokenizer, chat_template, hf_config):
                return module, {}
        template = chat_template or getattr(tokenizer, "chat_template", None) or ""
        template = template if isinstance(template, str) else json.dumps(template)
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        for marker, reasoning_parser, tool_call_parser in _TEMPLATE_RULES:
            if marker in template:
                reasoning_parser = reasoning_parser if "<think>" in vocab and "</think>" in vocab else None
                return DelegatingChatEncoding, dict(reasoning_parser=reasoning_parser,
                                                    tool_call_parser=tool_call_parser)
        return PlainChatEncoding, {}

    @classmethod
    def create(cls, tokenizer, model_config=None, *, chat_encoding: Optional[str] = "auto",
               reasoning_parser: Optional[str] = None, tool_call_parser: Optional[str] = None,
               enable_auto_tool_choice: bool = False, chat_template: Optional[str] = None) -> ChatEncoding:
        legacy = dict(reasoning_parser=reasoning_parser, tool_call_parser=tool_call_parser)
        if chat_encoding not in (None, "", "auto"):
            module, reason = cls.get_chat_encoding(chat_encoding), "--chat-encoding"
        elif reasoning_parser or tool_call_parser:
            module = _NATIVE_TOOL_PARSERS.get(tool_call_parser, DelegatingChatEncoding)
            reason = f"--tool-call-parser={tool_call_parser} --reasoning-parser={reasoning_parser}"
        else:
            module, legacy = cls.detect(tokenizer, chat_template, model_config)
            reason = f"auto-detected {legacy}" if legacy else "auto-detected"
            if module is PlainChatEncoding:
                logger.warning("No chat encoding detected; using 'plain' (no reasoning or tool parsing)")
        kwargs = dict(enable_tools=enable_auto_tool_choice)
        if issubclass(module, DelegatingChatEncoding):
            kwargs.update(legacy)
        encoding = module(tokenizer, model_config, chat_template, **kwargs)
        if module in _NATIVE_TOOL_PARSERS.values() and reasoning_parser:
            encoding.reasoning_parser_name = reasoning_parser   # thinking switch and grammar follow it
        logger.info("Chat encoding: %s (%s; reasoning=%s, tools=%s; rendering: v1 _preprocess_chat %s)",
                    module.name, reason, encoding.reasoning_parser_name, encoding.tool_parser_name,
                    encoding.v1_encoding_flag or "default branch")
        return encoding


for _module in (DeepSeekV32ChatEncoding, DeepSeekV4ChatEncoding, DeepSeekV41ChatEncoding,
                DelegatingChatEncoding, PlainChatEncoding):
    ChatEncodingManager.register_module(_module)

__all__ = [
    "ChatEncoding", "ChatEncodingManager", "EnginePrompt", "DelegatingChatEncoding", "PlainChatEncoding",
    "DeepSeekV32ChatEncoding", "DeepSeekV4ChatEncoding", "DeepSeekV41ChatEncoding",
]
