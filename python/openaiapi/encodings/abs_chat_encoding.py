# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""``ChatEncoding``: one object owns a model's chat protocol.

An encoding selects the output parser, the thinking switch, the engine think-end ids and the
tool-call id rule. Prompt rendering is not duplicated here: v2 renders through v1's
``KsanaOpenAIServing._preprocess_chat``, so both implementations share one code path, and an
encoding only declares which v1 rendering branch it uses (``v1_encoding_flag``).
"""

from typing import Any, ClassVar, Dict, List, Optional, TypedDict

from openaiapi.openai_protocol import ChatCompletionNamedToolChoiceParam, ChatCompletionRequest
from openaiapi.output_parsers import BaseOutputParser
from openaiapi.tool_parsers import ToolParser, ToolParserManager
from openaiapi.tool_parsers.structural_tag import uses_model_tool_structural_tag
from openaiapi.transformers_utils.chat_utils import make_tool_call_id


class EnginePrompt(TypedDict, total=False):
    """One engine prompt, as ``KsanaOpenAIServing._preprocess_chat`` returns it."""
    prompt_token_ids: List[int]
    multi_modal_data: Any
    mm_processor_kwargs: Dict[str, Any]
    chat_template_options: Dict[str, Any]
    additional_params: Any


def is_guided_json_tool_choice(request: ChatCompletionRequest) -> bool:
    """Named / required tool choice, which a JSON schema constrains unless a native grammar is used."""
    return bool(request.tools) and (
        request.tool_choice == "required" or isinstance(request.tool_choice, ChatCompletionNamedToolChoiceParam))


class ChatEncoding:
    """Chat protocol of one model. Subclasses implement ``create_output_parser``."""

    name: ClassVar[str] = ""
    # Legacy parser names; RequestConverter derives the native tool grammar from them, and the
    # tool parser class also decides decoding options during rendering, as in v1.
    reasoning_parser_name: Optional[str] = None
    tool_parser_name: Optional[str] = None
    # Set by serving: name of the ``KsanaOpenAIServing`` attribute selecting the v1 rendering branch.
    v1_encoding_flag: Optional[str] = None
    tool_call_id_type: str = "random"
    has_reasoning: bool = False

    def __init__(self, tokenizer, model_config=None, chat_template: Optional[str] = None, *,
                 enable_tools: bool = False):
        self.tokenizer = tokenizer
        self.model_config = model_config
        self.chat_template = chat_template
        self.enable_tools = enable_tools
        self.tool_parser_cls: Optional[type[ToolParser]] = None
        if enable_tools and self.tool_parser_name:
            self.tool_parser_cls = ToolParserManager.get_tool_parser(self.tool_parser_name)
            self._bind_tool_parser_tokens(self.tool_parser_cls)

    @classmethod
    def detect(cls, tokenizer, chat_template: Optional[str], hf_config) -> bool:
        return False

    def _bind_tool_parser_tokens(self, parser_cls: type[ToolParser]) -> None:
        """Bind the parser's markers to token ids, as v1 ``_init_parsers`` does."""
        vocab = self.tokenizer.get_vocab() if hasattr(self.tokenizer, "get_vocab") else {}
        for attr in ("tool_calls_start_token", "tool_calls_end_token", "tool_call_start_token",
                     "tool_call_end_token"):
            if hasattr(parser_cls, attr):
                setattr(parser_cls, attr + "_id", vocab.get(getattr(parser_cls, attr)))

    def get_enable_thinking(self, request: ChatCompletionRequest) -> bool:
        return False

    def adjust_request(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        """Request tweaks that must happen before rendering; v1's ``_preprocess_chat`` applies
        the tool parser's own ``adjust_request`` while rendering."""
        return request

    def use_structural_tag(self, request: ChatCompletionRequest) -> bool:
        """Whether sampling uses the model-native tool grammar (same rule as v1)."""
        return self.enable_tools and self.tool_parser_name is not None and uses_model_tool_structural_tag(
            request, enable_auto_tool_choice=True, tool_parser_name=self.tool_parser_name,
            structural_tag_model=getattr(self.tool_parser_cls, "structural_tag_model", None))

    def create_output_parser(self, request: ChatCompletionRequest, enable_thinking: bool,
                             use_structural_tag: bool) -> BaseOutputParser:
        raise NotImplementedError

    def make_tool_call_id(self, func_name: str, idx: int) -> str:
        return make_tool_call_id(id_type=self.tool_call_id_type, func_name=func_name, idx=idx)

    def get_engine_think_end_token_ids(self) -> List[int]:
        return []
