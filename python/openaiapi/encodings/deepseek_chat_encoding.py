# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Native DeepSeek V3.2 / V4 / V4.1 encodings: DSML output parsing.

Prompts are rendered by v1's DeepSeek branches of ``KsanaOpenAIServing._preprocess_chat``
(``encoding_dsv32`` / ``encoding_dsv4`` / ``encoding_dsv41``), selected by ``v1_encoding_flag``.
"""

from typing import List

from openaiapi.openai_protocol import ChatCompletionRequest
from openaiapi.output_parsers import (BaseOutputParser, DeepSeekV4OutputParser, DeepSeekV32OutputParser,
                                      DeepSeekV41OutputParser, JsonToolParser, OutputParser)
from openaiapi.utils import get_enable_thinking_from_request

from .abs_chat_encoding import ChatEncoding, is_guided_json_tool_choice


class DeepSeekV32ChatEncoding(ChatEncoding):
    name = "deepseek_v32"
    tool_parser_name = "deepseek_v32"
    reasoning_parser_name = "deepseek_v3"
    v1_encoding_flag = "use_deepseek_v32_encoding"
    has_reasoning = True
    output_parser_cls = DeepSeekV32OutputParser

    @classmethod
    def detect(cls, tokenizer, chat_template, hf_config) -> bool:
        # V4 and V4.1 share a vocabulary and must be chosen explicitly.
        return cls is DeepSeekV32ChatEncoding and getattr(hf_config, "model_type", None) == "deepseek_v32"

    def get_enable_thinking(self, request: ChatCompletionRequest) -> bool:
        return get_enable_thinking_from_request(request, self.reasoning_parser_name)

    def get_engine_think_end_token_ids(self) -> List[int]:
        return self.output_parser_cls.get_engine_think_end_token_ids(self.tokenizer)

    def create_output_parser(self, request: ChatCompletionRequest, enable_thinking: bool,
                             use_structural_tag: bool) -> BaseOutputParser:
        if is_guided_json_tool_choice(request) and not use_structural_tag:
            return OutputParser(self.output_parser_cls(enable_thinking, parse_tools=False, tokenizer=self.tokenizer),
                                JsonToolParser(request), request)
        parse_tools = (self.enable_tools and bool(request.tools)
                       and (request.tool_choice in ("auto", None) or use_structural_tag))
        return self.output_parser_cls(enable_thinking, parse_tools=parse_tools, tokenizer=self.tokenizer,
                                      parse_text_tools=use_structural_tag)


class DeepSeekV4ChatEncoding(DeepSeekV32ChatEncoding):
    name = "deepseek_v4"
    tool_parser_name = reasoning_parser_name = "deepseek_v4"
    v1_encoding_flag = "use_deepseek_v4_encoding"
    output_parser_cls = DeepSeekV4OutputParser


class DeepSeekV41ChatEncoding(DeepSeekV32ChatEncoding):
    name = "deepseek_v41"
    tool_parser_name = reasoning_parser_name = "deepseek_v41"
    v1_encoding_flag = "use_deepseek_v41_encoding"
    output_parser_cls = DeepSeekV41OutputParser
