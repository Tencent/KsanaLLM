# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""``DelegatingChatEncoding``: any model served through the existing parser flags.

Output parsing composes the configured ``ReasoningParser`` and ``ToolParser`` through
``OutputParser``, unless ``_NATIVE_OUTPUT_PARSERS`` has a native parser for the pair. Prompts are
rendered by v1's ``KsanaOpenAIServing._preprocess_chat`` (HF template, Mistral, Kimi-K3,
multimodal plugins), so both implementations share one code path.
"""

from typing import List, Optional

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.output_parsers import BaseOutputParser, HermesOutputParser, JsonToolParser, OutputParser
from openaiapi.reasoning import ReasoningParserManager
from openaiapi.utils import get_enable_thinking_from_request

from .abs_chat_encoding import ChatEncoding, is_guided_json_tool_choice

# (--tool-call-parser, --reasoning-parser) pairs parsed natively; the parser handles both thinking and tools.
_NATIVE_OUTPUT_PARSERS = {
    ("hermes", "qwen3"): HermesOutputParser,
}


class DelegatingChatEncoding(ChatEncoding):
    """Any model served through the existing ``--reasoning-parser`` / ``--tool-call-parser``."""

    name = "delegating"

    def __init__(self, tokenizer, model_config=None, chat_template: Optional[str] = None, *,
                 enable_tools: bool = False, reasoning_parser: Optional[str] = None,
                 tool_call_parser: Optional[str] = None):
        self.reasoning_parser_name = reasoning_parser
        self.tool_parser_name = tool_call_parser if enable_tools else None
        # As v1, the configured parser name selects the Kimi-K3 prompt encoding even without auto tool choice.
        self.v1_encoding_flag = "use_kimi_k3_encoding" if tool_call_parser == "kimi_k3" else None
        super().__init__(tokenizer, model_config, chat_template, enable_tools=enable_tools)
        self.reasoning_parser_cls = None
        if reasoning_parser:
            self.reasoning_parser_cls = ReasoningParserManager.get_reasoning_parser(reasoning_parser)
            vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
            self.reasoning_parser_cls.think_start_token_id = vocab.get(
                getattr(self.reasoning_parser_cls, "think_start_token", None))
            self.reasoning_parser_cls.think_end_token_ids = list(
                self.reasoning_parser_cls.get_engine_think_end_token_ids(tokenizer) or [])
        self.has_reasoning = self.reasoning_parser_cls is not None
        self.native_output_parser_cls = _NATIVE_OUTPUT_PARSERS.get((tool_call_parser, reasoning_parser))
        if tool_call_parser in ("kimi_k2", "kimi_k3"):
            self.tool_call_id_type = tool_call_parser

    def get_enable_thinking(self, request: ChatCompletionRequest) -> bool:
        if self.reasoning_parser_cls is None:
            return False
        return (self.reasoning_parser_cls()._in_reasoning  # pylint: disable=protected-access
                or get_enable_thinking_from_request(request, self.reasoning_parser_name))

    def get_engine_think_end_token_ids(self) -> List[int]:
        if self.reasoning_parser_cls is None:
            return []
        return [int(i) for i in self.reasoning_parser_cls.get_engine_think_end_token_ids(self.tokenizer) or []]

    def create_output_parser(self, request: ChatCompletionRequest, enable_thinking: bool,
                             use_structural_tag: bool) -> BaseOutputParser:
        guided_json = is_guided_json_tool_choice(request) and not use_structural_tag
        if self.native_output_parser_cls is not None:
            if guided_json:
                return OutputParser(self.native_output_parser_cls(enable_thinking, parse_tools=False,
                                                                  tokenizer=self.tokenizer),
                                    JsonToolParser(request), request)
            parse_tools = (self.tool_parser_cls is not None and bool(request.tools)
                           and (request.tool_choice in ("auto", None) or use_structural_tag))
            return self.native_output_parser_cls(enable_thinking, parse_tools=parse_tools, tokenizer=self.tokenizer)
        reasoning = None
        if self.reasoning_parser_cls is not None:
            reasoning = self.reasoning_parser_cls()
            if hasattr(reasoning, "_thinking_enabled"):
                reasoning._thinking_enabled = enable_thinking  # pylint: disable=protected-access
            reasoning._in_reasoning = reasoning._in_reasoning or enable_thinking  # pylint: disable=protected-access
        tool = None
        if guided_json:
            tool = JsonToolParser(request)
        elif (self.tool_parser_cls is not None and request.tools
              and (request.tool_choice in ("auto", None) or use_structural_tag)):
            tool = self.tool_parser_cls()
            tool.model_structural_tag_enabled = use_structural_tag
        return OutputParser(reasoning, tool, request, keep_tool_call_ids=self.tool_call_id_type == "random")
