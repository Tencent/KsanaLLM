# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from
# https://github.com/lm-sys/FastChat/blob/168ccc29d3f7edc50823016105c024fe2282732a/fastchat/protocol/openai_api_protocol.py
# ==============================================================================
# Adapted from
# [vLLM Project]
# https://github.com/vllm-project/vllm/blob/v0.9.1/vllm/entrypoints/openai/protocol.py
# ==============================================================================
# Aligned with SGLang
# https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/openai/protocol.py
# ==============================================================================
"""
OpenAI API Protocol
Ref: https://platform.openai.com/docs/api-reference
"""

from __future__ import annotations

from collections.abc import Mapping
import time
from typing import (
    Annotated,
    Any,
    ClassVar,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    TypeAlias,
    Union,
    get_args,
)

import orjson
import torch
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    Strict,
    StrictBool,
    field_validator,
    model_serializer,
    model_validator,
)

from utilize.utils import random_uuid

_LONG_INFO = torch.iinfo(torch.long)

ReasoningEffortTier = Literal[
    "none", "minimal", "low", "medium", "high", "xhigh", "max"
]
ECHOABLE_REASONING_EFFORTS = frozenset({"minimal", "low", "medium", "high"})
# Support OpenAI string tiers, fine-grained float in [0.0, 0.99] (SGLang extension),
# and integer budget in [1, 100] (DeepSeek-V4.1 extension).
ReasoningEffortType = Optional[
    Union[
        ReasoningEffortTier,
        Annotated[int, Strict(), Field(ge=1, le=100)],
        Annotated[float, Field(ge=0.0, le=0.99, allow_inf_nan=False)],
    ]
]

_REASONING_EFFORT_TIERS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)


def _convert_json_schema_to_str(
    json_schema: Union[dict, str, type[BaseModel]]
) -> str:
    if isinstance(json_schema, dict):
        return orjson.dumps(json_schema).decode()
    if isinstance(json_schema, str):
        return json_schema
    if isinstance(json_schema, type) and issubclass(json_schema, BaseModel):
        return orjson.dumps(json_schema.model_json_schema()).decode()
    raise ValueError(
        f"Cannot parse schema {json_schema}. The schema must be either "
        "a Pydantic class, a dictionary or a string that contains the JSON "
        "schema specification"
    )


def _collect_message_level_tools(messages: Any) -> List[Any]:
    if not isinstance(messages, list):
        return []
    collected: List[Any] = []
    for message in messages:
        if isinstance(message, dict):
            role = message.get("role")
            tools = message.get("tools")
        else:
            role = getattr(message, "role", None)
            tools = getattr(message, "tools", None)
        if isinstance(role, str) and role.lower() in ("system", "developer") and tools:
            collected.extend(tools)
    return collected


def _has_message_level_tools(messages: Any) -> bool:
    return bool(_collect_message_level_tools(messages))


class OpenAIBaseModel(BaseModel):
    """OpenAI API基础模型 - 允许额外字段"""

    model_config = ConfigDict(
        extra="allow",
        protected_namespaces=(),
        exclude_none=True,
    )

    # 缓存类字段名
    field_names: ClassVar[Optional[set[str]]] = None

    @model_validator(mode="wrap")
    @classmethod
    def __log_extra_fields__(cls, data, handler):
        """记录额外字段的验证器"""
        result = handler(data)
        if not isinstance(data, dict):
            return result
        field_names = cls.field_names
        if field_names is None:
            # 获取所有类字段名及其别名
            field_names = set()
            for field_name, field in cls.model_fields.items():
                field_names.add(field_name)
                if alias := getattr(field, "alias", None):
                    field_names.add(alias)
            cls.field_names = field_names

        # 比较字段名和别名
        if any(k not in field_names for k in data):
            from utilize.logger import get_logger

            logger = get_logger(__name__)
            logger.warning(
                "The following fields were present in the request "
                "but ignored: %s",
                data.keys() - field_names,
            )
        return result


class StructuredOutputsParams(OpenAIBaseModel):
    """A single model-agnostic constraint for XGrammar guided decoding."""

    json_schema: Optional[Union[str, Dict[str, Any]]] = Field(
        default=None, alias="json"
    )
    regex: Optional[str] = None
    grammar: Optional[str] = None
    structural_tag: Optional[Union[str, Dict[str, Any]]] = None

    @model_validator(mode="after")
    def validate_constraint(self):
        constraints = (
            self.json_schema,
            self.regex,
            self.grammar,
            self.structural_tag,
        )
        if sum(value is not None for value in constraints) != 1:
            raise ValueError(
                "structured_outputs must contain exactly one of json, regex, "
                "grammar, or structural_tag"
            )
        return self


class OpenAIRequestModel(OpenAIBaseModel):
    # KsanaLLM 通用扩展参数
    input_tokens: Optional[List[int]] = Field(None, description="预处理的 token 列表")
    num_beams: Optional[int] = Field(None, ge=1, description="束搜索的束宽度")
    num_return_sequences: Optional[int] = Field(None, ge=1, description="返回序列数量")
    no_repeat_ngram_size: Optional[int] = None
    encoder_no_repeat_ngram_size: Optional[int] = None
    decoder_no_repeat_ngram_size: Optional[int] = None
    stop_strings: Optional[List[str]] = None
    structured_output_regex: Optional[str] = None
    structural_tag: Optional[str] = None
    structured_outputs: Optional[StructuredOutputsParams] = None
    model_type: Optional[str] = None
    use_chat_template: Optional[bool] = None
    do_sample: Optional[bool] = None
    ptp_token_num: Optional[int] = Field(default=None, ge=0)


class ErrorResponse(BaseModel):
    object: str = "error"
    message: str
    type: str
    param: Optional[str] = None
    code: int


class ModelPermission(BaseModel):
    id: str = Field(default_factory=lambda: f"modelperm-{random_uuid()}")
    object: str = "model_permission"
    created: int = Field(default_factory=lambda: int(time.time()))
    allow_create_engine: bool = False
    allow_sampling: bool = True
    allow_logprobs: bool = True
    allow_search_indices: bool = False
    allow_view: bool = True
    allow_fine_tuning: bool = False
    organization: str = "*"
    group: Optional[str] = None
    is_blocking: bool = False


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "ksana-llm"
    root: Optional[str] = None
    parent: Optional[str] = None
    max_model_len: Optional[int] = None
    permission: List[ModelPermission] = Field(default_factory=list)


class ModelList(BaseModel):
    object: str = "list"
    data: List[ModelCard] = Field(default_factory=list)


class PromptTokensDetails(BaseModel):
    """Details about prompt tokens."""

    cached_tokens: Optional[int] = None
    embedding_cache_hit_count: Optional[int] = None
    image_tokens: Optional[int] = None
    audio_tokens: Optional[int] = None
    video_tokens: Optional[int] = None


class CompletionTokensDetails(BaseModel):
    """Details about completion tokens."""

    reasoning_tokens: Optional[int] = None


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0
    completion_tokens: Optional[int] = 0
    prompt_tokens_details: Optional[PromptTokensDetails] = None
    completion_tokens_details: Optional[CompletionTokensDetails] = None
    reasoning_tokens: Optional[int] = None


class RequestResponseMetadata(BaseModel):
    request_id: str
    final_usage_info: Optional[UsageInfo] = None


class JsonSchemaResponseFormat(BaseModel):
    name: str
    description: Optional[str] = None
    # use alias to workaround pydantic conflict
    schema_: Optional[Dict[str, object]] = Field(alias="schema", default=None)
    # OpenAI response-format metadata. It defaults to false at the protocol
    # boundary and is deliberately not mapped to XGrammar's compiler
    # strict_mode, which is a separate backend policy. StrictBool rejects
    # coerced non-booleans matching OpenAI's 422 behavior.
    strict: Optional[StrictBool] = False


class StructuresResponseFormat(BaseModel):
    begin: str
    # schema is the field, but that causes conflicts with pydantic so
    # instead use schema_ with an alias
    schema_: Optional[Dict[str, object]] = Field(default=None, alias="schema")
    end: str


# Backward-compatible alias
StructuralTag = StructuresResponseFormat


class LegacyStructuralTagResponseFormat(BaseModel):
    type: Literal["structural_tag"]
    structures: List[StructuresResponseFormat]
    triggers: List[str]
    at_least_one: bool = False


class CompleteStructuralTagResponseFormat(BaseModel):
    type: Literal["structural_tag"]
    format: Any


StructuralTagResponseFormat: TypeAlias = Union[
    LegacyStructuralTagResponseFormat,
    CompleteStructuralTagResponseFormat,
]


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: Optional[JsonSchemaResponseFormat] = None


AnyResponseFormat: TypeAlias = Union[
    ResponseFormat,
    StructuralTagResponseFormat,
]

ToolCallConstraint: TypeAlias = Union[
    Tuple[Literal["structural_tag"], StructuralTagResponseFormat],
    Tuple[Literal["json_schema"], Any],
]


class StreamOptions(BaseModel):
    include_usage: Optional[bool] = False
    continuous_usage_stats: Optional[bool] = False


class FunctionResponse(BaseModel):
    """Function response."""

    name: Optional[str] = None
    arguments: Optional[Union[str, Dict[str, Any]]] = None


class ToolCall(BaseModel):
    """Tool call response."""

    id: Optional[str] = None
    index: Optional[int] = None
    type: Literal["function"] = "function"
    function: FunctionResponse

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.index is None:
            data.pop("index", None)
        return data


class Function(BaseModel):
    """Function descriptions."""

    description: Optional[str] = Field(default=None, examples=[None])
    name: str
    parameters: Optional[Dict[str, Any]] = None
    # OpenAI per-tool schema-adherence switch. Consumers must read it from
    # each tools[i].function; it is unrelated to XGrammar JSON compilation.
    strict: bool = False
    defer_loading: Optional[bool] = None
    _key_order: Optional[List[str]] = PrivateAttr(default=None)

    @model_validator(mode="wrap")
    @classmethod
    def _capture_key_order(cls, data: Any, handler: Any):
        key_order = list(data.keys()) if isinstance(data, Mapping) else None
        instance = handler(data)
        if key_order is not None:
            instance._key_order = key_order
        elif isinstance(data, Function) and data._key_order is not None:
            instance._key_order = list(data._key_order)
        return instance

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.defer_loading is None:
            data.pop("defer_loading", None)
        if self._key_order:
            ordered = {k: data[k] for k in self._key_order if k in data}
            for k, v in data.items():
                if k not in ordered:
                    ordered[k] = v
            return ordered
        return data


class Tool(BaseModel):
    """Function wrapper."""

    type: str = Field(default="function", examples=["function"])
    function: Function
    defer_loading: Optional[bool] = None

    @model_validator(mode="after")
    def _propagate_defer_loading(self) -> Tool:
        if self.defer_loading is not None and self.function.defer_loading is None:
            self.function.defer_loading = self.defer_loading
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.defer_loading is None:
            data.pop("defer_loading", None)
        return data


class ToolChoiceFuncName(BaseModel):
    """The name of tool choice function."""

    name: Optional[str] = None


class ToolChoice(BaseModel):
    """The tool choice definition."""

    function: ToolChoiceFuncName
    type: Literal["function"] = Field(default="function", examples=["function"])


class LogitsProcessorConstructor(BaseModel):
    qualname: str
    args: Optional[list[Any]] = None
    kwargs: Optional[dict[str, Any]] = None


LogitsProcessors = list[Union[str, LogitsProcessorConstructor]]


class ChatCompletionMessageContentTextPart(BaseModel):
    type: Literal["text"]
    text: str


class ChatCompletionMessageContentThinkingPart(BaseModel):
    type: Literal["thinking", "reasoning"]
    thinking: Optional[str] = None
    text: Optional[str] = None

    @model_validator(mode="after")
    def validate_payload(self):
        if (self.thinking is None) == (self.text is None):
            raise ValueError(
                "thinking parts require exactly one of 'thinking' or 'text'"
            )
        return self


class ChatCompletionMessageContentImageURL(BaseModel):
    model_config = ConfigDict(extra="allow")

    url: str
    detail: Optional[Literal["auto", "low", "high"]] = "auto"
    max_dynamic_patch: Optional[int] = None
    min_dynamic_patch: Optional[int] = None
    max_long_side_pixel: Optional[int] = None
    content_hash: Optional[str] = None

    @field_validator("detail", mode="before")
    @classmethod
    def _default_detail_is_auto(cls, value: Any) -> Any:
        return "auto" if value == "default" else value


class ChatCompletionMessageContentVideoURL(BaseModel):
    model_config = ConfigDict(extra="allow")

    url: str
    max_dynamic_patch: Optional[int] = None
    min_dynamic_patch: Optional[int] = None
    fps: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    max_frames: Optional[int] = Field(default=None, gt=0)
    max_tokens_per_frame: Optional[int] = Field(default=None, gt=0)
    max_image_tokens: Optional[int] = Field(default=None, gt=0)
    max_long_side_pixel: Optional[int] = None


class ChatCompletionMessageContentAudioURL(BaseModel):
    model_config = ConfigDict(extra="allow")

    url: str


class ChatCompletionMessageContentImagePart(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["image_url"]
    image_url: ChatCompletionMessageContentImageURL
    modalities: Optional[Literal["image", "multi-images", "video"]] = "image"

    @field_validator("image_url", mode="before")
    @classmethod
    def _accept_bare_url(cls, value: Any) -> Any:
        return {"url": value} if isinstance(value, str) else value


class ChatCompletionMessageContentVideoPart(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["video_url"]
    video_url: ChatCompletionMessageContentVideoURL

    @field_validator("video_url", mode="before")
    @classmethod
    def _accept_bare_url(cls, value: Any) -> Any:
        return {"url": value} if isinstance(value, str) else value


class ChatCompletionMessageContentInputAudio(BaseModel):
    data: str
    format: Literal["wav", "mp3"]


_AUDIO_FORMAT_TO_MIME_TYPE = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
}


class ChatCompletionMessageContentAudioURLPart(BaseModel):
    type: Literal["audio_url"]
    audio_url: ChatCompletionMessageContentAudioURL

    @field_validator("audio_url", mode="before")
    @classmethod
    def _accept_bare_url(cls, value: Any) -> Any:
        return {"url": value} if isinstance(value, str) else value


class ChatCompletionMessageContentAudioInlinePart(BaseModel):
    type: Literal["input_audio"]
    input_audio: ChatCompletionMessageContentInputAudio


def _to_audio_url_part(
    part: Union[
        ChatCompletionMessageContentAudioURLPart,
        ChatCompletionMessageContentAudioInlinePart,
    ],
) -> ChatCompletionMessageContentAudioURLPart:
    if isinstance(part, ChatCompletionMessageContentAudioURLPart):
        return part

    audio = part.input_audio
    return ChatCompletionMessageContentAudioURLPart(
        type="audio_url",
        audio_url=ChatCompletionMessageContentAudioURL(
            url=f"data:{_AUDIO_FORMAT_TO_MIME_TYPE[audio.format]};base64,{audio.data}"
        ),
    )


# Audio arrives by reference as `audio_url`, holding a URL or a data URI, or
# inline as OpenAI's `input_audio`, holding base64. Inline audio is converted to
# the equivalent data URI as it validates.
ChatCompletionMessageContentAudioPart = Annotated[
    Union[
        ChatCompletionMessageContentAudioURLPart,
        ChatCompletionMessageContentAudioInlinePart,
    ],
    AfterValidator(_to_audio_url_part),
]


class ChatCompletionMessageContentToolReferenceBlock(BaseModel):
    type: Literal["tool_reference"]
    name: str


class ChatCompletionMessageContentImageEmbedsPart(BaseModel):
    type: Literal["image_embeds"]
    image_embeds: Union[str, Dict[str, Any]]


class ChatCompletionMessageContentRefusalPart(BaseModel):
    type: Literal["refusal"]
    refusal: str


class ChatCompletionMessageContentAnthropicImagePart(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["image"]


ChatCompletionMessageContentPart = Union[
    ChatCompletionMessageContentTextPart,
    ChatCompletionMessageContentThinkingPart,
    ChatCompletionMessageContentImagePart,
    ChatCompletionMessageContentVideoPart,
    ChatCompletionMessageContentAudioPart,
    ChatCompletionMessageContentToolReferenceBlock,
    ChatCompletionMessageContentImageEmbedsPart,
    ChatCompletionMessageContentRefusalPart,
    ChatCompletionMessageContentAnthropicImagePart,
]


_GenericMessageRole = Literal[
    "system", "assistant", "tool", "function", "developer", "latest_reminder", "root"
]
_GENERIC_MESSAGE_ROLES: Tuple[str, ...] = get_args(_GenericMessageRole)


class ChatCompletionMessageGenericParam(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: _GenericMessageRole
    content: Union[str, List[ChatCompletionMessageContentPart], None] = Field(
        default=None
    )
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
    phase: Optional[Literal["commentary", "final_answer"]] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = Field(default=None, examples=[None])
    tools: Optional[List[Tool]] = Field(default=None, examples=[None])
    prefix: Optional[bool] = None

    @model_validator(mode="after")
    def validate_assistant_tool_call_names(self):
        if self.role != "assistant" or not self.tool_calls:
            return self
        for index, tool_call in enumerate(self.tool_calls):
            name = tool_call.function.name
            if not isinstance(name, str) or not name:
                raise ValueError(f"tool_calls[{index}]: 'function.name' is required")
        return self

    @field_validator("role", mode="before")
    @classmethod
    def _normalize_role(cls, v):
        if isinstance(v, str):
            v_lower = v.lower()
            if v_lower not in _GENERIC_MESSAGE_ROLES:
                allowed = ", ".join(repr(r) for r in _GENERIC_MESSAGE_ROLES)
                raise ValueError(f"'role' must be one of {allowed} (case-insensitive).")
            return v_lower
        raise ValueError("'role' must be a string")

    @model_validator(mode="after")
    def validate_thinking_parts_role(self):
        if self.role != "assistant" and isinstance(self.content, list):
            for part in self.content:
                if isinstance(part, ChatCompletionMessageContentThinkingPart):
                    raise ValueError(
                        "thinking content parts are only valid in assistant messages"
                    )
        return self


class ChatCompletionMessageUserParam(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["user"]
    content: Union[str, List[ChatCompletionMessageContentPart]]
    name: Optional[str] = None

    @field_validator("role", mode="before")
    @classmethod
    def _normalize_role(cls, v):
        if isinstance(v, str):
            v_lower = v.lower()
            if v_lower != "user":
                raise ValueError("'role' must be 'user'")
            return v_lower
        raise ValueError("'role' must be a string")

    @model_validator(mode="after")
    def validate_thinking_parts_role(self):
        if isinstance(self.content, list):
            for part in self.content:
                if isinstance(part, ChatCompletionMessageContentThinkingPart):
                    raise ValueError(
                        "thinking content parts are only valid in assistant messages"
                    )
        return self


ChatCompletionMessageParam = Union[
    ChatCompletionMessageGenericParam, ChatCompletionMessageUserParam
]


ChatCompletionMessageGenericParam.model_rebuild()


class MessageProcessingResult(BaseModel):
    prompt: str
    prompt_ids: Optional[List[int]] = None
    image_data: Optional[Any] = None
    video_data: Optional[Any] = None
    audio_data: Optional[Any] = None
    modalities: List[str] = Field(default_factory=list)
    stop: Optional[Union[str, List[str]]] = None
    tool_call_constraint: Optional[Any] = None
    uses_response_template: bool = False
    require_reasoning: bool = False
    skip_special_tokens: Optional[bool] = None
    reasoning_end_token_ids: Optional[List[int]] = None
    template_tool_call_grammar: bool = False
    message_start_tool_call_constraint: Optional[Any] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    role: Optional[str] = None
    reasoning_content: Optional[str] = None
    content: Optional[str] = None
    name: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None


class ChatCompletionRequest(OpenAIRequestModel):
    # 按照官方OpenAI API文档排序
    messages: List[ChatCompletionMessageParam]
    model: Optional[str] = None
    frequency_penalty: Optional[float] = 0.0
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: Optional[bool] = False
    top_logprobs: Optional[int] = 0
    max_tokens: Optional[int] = Field(
        default=None,
        deprecated="max_tokens is deprecated in favor of the max_completion_tokens field",
        description="The maximum number of tokens that can be generated in the chat completion. ",
    )
    max_completion_tokens: Optional[int] = None
    n: Optional[int] = 1
    presence_penalty: Optional[float] = 0.0
    response_format: Optional[AnyResponseFormat] = None
    # This is a KsanaLLM specific extension, used to control structured output option
    enable_structured_output: bool = False
    seed: Optional[int] = Field(None, ge=_LONG_INFO.min, le=_LONG_INFO.max)
    stop: Optional[Union[str, List[str]]] = []
    stream: Optional[bool] = False
    stream_options: Optional[StreamOptions] = None
    # SGLang-compatible extension for speculative decoding statistics.
    return_spec_tokens_details: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    user: Optional[str] = None
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[
        Union[
            Literal["none"],
            Literal["auto"],
            Literal["required"],
            ToolChoice,
        ]
    ] = "none"
    parallel_tool_calls: Optional[bool] = True

    top_k: Optional[int] = None
    min_p: Optional[float] = None
    min_tokens: int = 0
    regex: Optional[str] = None
    ebnf: Optional[str] = None

    repetition_penalty: Optional[float] = None
    stop_token_ids: Optional[List[int]] = []
    stop_regex: Optional[Union[str, List[str]]] = None
    no_stop_trim: bool = False
    length_penalty: float = 1.0
    include_stop_str_in_output: bool = False
    ignore_eos: bool = False
    continue_final_message: bool = False
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]] = None
    prompt_logprobs: Optional[int] = Field(None, ge=0)
    separate_reasoning: bool = True
    stream_reasoning: bool = True
    custom_logit_processor: Optional[Union[List[Optional[str]], str]] = None
    custom_params: Optional[Dict[str, Any]] = None
    input_ids: Optional[List[int]] = None

    # doc: begin-chat-completion-extra-params
    echo: bool = Field(
        default=False,
        description=(
            "If true, the new message will be prepended with the last message "
            "if they belong to the same role."
        ),
    )
    add_generation_prompt: bool = Field(
        default=True,
        description=(
            "If true, the generation prompt will be added to the chat template. "
            "This is a parameter used by chat template in tokenizer config of the "
            "model."
        ),
    )
    add_special_tokens: bool = Field(
        default=False,
        description=(
            "If true, special tokens (e.g. BOS) will be added to the prompt "
            "on top of what is added by the chat template. "
            "For most models, the chat template takes care of adding the "
            "special tokens so this should be set to false (as is the "
            "default)."
        ),
    )
    documents: Optional[list[dict[str, str]]] = Field(
        default=None,
        description=(
            "A list of dicts representing documents that will be accessible to "
            "the model if it is performing RAG (retrieval-augmented generation)."
            " If the template does not support RAG, this argument will have no "
            "effect. We recommend that each document should be a dict containing "
            '"title" and "text" keys.'
        ),
    )
    chat_template: Optional[str] = Field(
        default=None,
        description=(
            "A Jinja template to use for this conversion. "
            "As of transformers v4.44, default chat template is no longer "
            "allowed, so you must provide a chat template if the tokenizer "
            "does not define one."
        ),
    )
    chat_template_kwargs: Optional[dict[str, Any]] = Field(
        default=None,
        description=(
            "Additional kwargs to pass to the template renderer. "
            "Will be accessible by the chat template."
        ),
    )
    reasoning_effort: ReasoningEffortType = Field(
        default=None,
        description=(
            "Constrains effort on reasoning for reasoning models. "
            "Accepts string levels ('none', 'minimal', 'low', 'medium', 'high', "
            "'xhigh', 'max'), a float in [0.0, 0.99], or a DeepSeek-V4.1 integer "
            "budget in [1, 100]."
        ),
    )
    task: Optional[
        Literal["action", "query", "authority", "domain", "title", "read_url"]
    ] = Field(
        default=None,
        description=(
            "DeepSeek-V4 quick instruction task. When set, the last "
            "user/developer message is treated as a single-shot classification prompt "
            "and the corresponding task special token is appended before generation."
        ),
    )

    reasoning: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Nested reasoning options normalized into reasoning_effort and chat_template_kwargs.",
    )
    return_hidden_states: bool = False
    return_flat_raw_output_top_logprobs: bool = False
    return_meta_info: bool = False
    chat_template_content_format: Optional[str] = None

    _tool_choice_explicit: bool = PrivateAttr(default=False)
    _message_tools_indices: Tuple[int, ...] = PrivateAttr(default=())

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def validate_reasoning_effort_type(cls, value):
        if isinstance(value, bool):
            raise ValueError("reasoning_effort must not be a boolean")
        return value

    @model_validator(mode="wrap")
    @classmethod
    def set_tool_choice_default(cls, values: Any, handler: Any):
        """Record whether tool_choice was explicitly passed and apply defaults when omitted."""
        if not isinstance(values, dict):
            return handler(values)
        data = dict(values)
        has_tool_choice = "tool_choice" in data
        explicit = has_tool_choice and data["tool_choice"] is not None
        if not explicit:
            has_tools = bool(data.get("tools")) or _has_message_level_tools(
                data.get("messages")
            )
            data["tool_choice"] = "auto" if has_tools else "none"
        instance = handler(data)
        instance._tool_choice_explicit = explicit
        instance._message_tools_indices = tuple(
            idx
            for idx, msg in enumerate(getattr(instance, "messages", ()) or ())
            if getattr(msg, "tools", None)
        )
        return instance

    @model_validator(mode="before")
    @classmethod
    def normalize_reasoning_inputs(cls, data: Any):
        """Normalize nested `reasoning` and `reasoning_effort` into chat_template_kwargs."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        r = data.get("reasoning")
        thinking: Optional[bool] = None

        if r is not None and isinstance(r, dict):
            effort = r.get("effort")
            if effort is None:
                effort = r.get("reasoning_effort")
            if isinstance(effort, str) and effort in _REASONING_EFFORT_TIERS:
                data["reasoning_effort"] = effort
            elif isinstance(effort, bool):
                raise ValueError("reasoning_effort must not be a boolean")
            elif isinstance(effort, int):
                data["reasoning_effort"] = effort if 1 <= effort <= 100 else float(effort)
            elif isinstance(effort, float):
                data["reasoning_effort"] = float(effort)
            elif isinstance(effort, str):
                try:
                    data["reasoning_effort"] = float(effort)
                except ValueError as exc:
                    raise ValueError(f"invalid reasoning effort: {effort!r}") from exc
            elif effort is not None:
                raise ValueError(f"invalid reasoning effort: {effort!r}")

            raw_enabled = (
                r.get("enabled") if r.get("enabled") is not None else r.get("enable")
            )
            if isinstance(raw_enabled, str):
                thinking = raw_enabled.strip().lower() in {
                    "1",
                    "true",
                    "yes",
                    "y",
                    "on",
                }
            elif raw_enabled is not None:
                thinking = bool(raw_enabled)

        effort = data.get("reasoning_effort")
        if effort is not None:
            if isinstance(effort, bool):
                raise ValueError("reasoning_effort must not be a boolean")
            thinking = effort != "none"

        if thinking is not None:
            chat_template_kwargs = data.get("chat_template_kwargs")
            if not isinstance(chat_template_kwargs, dict):
                chat_template_kwargs = {}
            else:
                chat_template_kwargs = dict(chat_template_kwargs)
            chat_template_kwargs.setdefault("thinking", thinking)
            chat_template_kwargs.setdefault("enable_thinking", thinking)
            data["chat_template_kwargs"] = chat_template_kwargs

        return data

    @model_validator(mode="before")
    @classmethod
    def set_json_schema(cls, data: Any):
        if not isinstance(data, dict):
            return data
        response_format = data.get("response_format")
        if not isinstance(response_format, dict):
            return data
        if response_format.get("type") != "json_schema":
            return data
        if response_format.get("json_schema"):
            return data

        schema = response_format.get("schema")
        if schema is None:
            return data
        if not isinstance(schema, dict):
            raise ValueError("response_format.schema must be a JSON object")

        response_format = dict(response_format)
        schema = dict(schema)
        response_format.pop("schema", None)

        name_ = schema.get("title", "Schema")
        strict_ = None
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise ValueError(
                "response_format.schema.properties must be a JSON object"
            )
        if isinstance(properties.get("strict"), dict):
            properties = dict(properties)
            item = properties.pop("strict")
            schema["properties"] = properties
            strict_ = bool(item.get("default", False))

        response_format["json_schema"] = {
            "name": name_,
            "schema": schema,
            "strict": strict_,
        }
        data = dict(data)
        data["response_format"] = response_format
        return data

    @model_validator(mode="before")
    @classmethod
    def validate_stream_options(cls, data: Any):
        """验证流式选项"""
        if not isinstance(data, dict):
            return data
        if data.get("stream_options") and not data.get("stream"):
            raise ValueError("Stream options can only be defined when `stream=True`.")
        return data

    @model_validator(mode="before")
    @classmethod
    def check_logprobs(cls, data: Any):
        """检查logprobs参数"""
        if not isinstance(data, dict):
            return data
        if (prompt_logprobs := data.get("prompt_logprobs")) is not None:
            if data.get("stream") and prompt_logprobs > 0:
                raise ValueError(
                    "`prompt_logprobs` are not available when `stream=True`."
                )
            if prompt_logprobs < 0:
                raise ValueError("`prompt_logprobs` must be a positive value.")

        if (top_logprobs := data.get("top_logprobs")) is not None:
            if top_logprobs < 0:
                raise ValueError("`top_logprobs` must be a positive value.")
            if top_logprobs > 0 and not data.get("logprobs"):
                raise ValueError(
                    "when using `top_logprobs`, `logprobs` must be set to true."
                )
        return data

    @model_validator(mode="before")
    @classmethod
    def check_tool_usage(cls, data: Any):
        if not isinstance(data, dict):
            return data
        # if "tool_choice" is "none" -- no validation is needed for tools
        if "tool_choice" in data and data["tool_choice"] == "none":
            return data

        # if "tool_choice" is specified -- validation
        if "tool_choice" in data and data["tool_choice"] is not None:
            tools = data.get("tools")
            msg_tools = _collect_message_level_tools(data.get("messages"))
            effective_tools = [*(tools or ()), *msg_tools]
            # ensure that if "tool choice" is specified, tools are present
            if tools is None and not msg_tools:
                raise ValueError("When using `tool_choice`, `tools` must be set.")

            # make sure that tool choice is either a named tool
            # OR that it's set to "auto" or "required"
            if data["tool_choice"] not in ["auto", "required"] and not isinstance(
                data["tool_choice"], dict
            ):
                raise ValueError(
                    f'Invalid value for `tool_choice`: {data["tool_choice"]}! '
                    'Only named tools, "none", "auto" or "required" '
                    "are supported."
                )

            # if tool_choice is "required" but no tools are available,
            # override the data to behave like "none" to align with
            # OpenAI's behavior.
            if (
                data["tool_choice"] == "required"
                and isinstance(tools, list)
                and len(effective_tools) == 0
            ):
                data["tool_choice"] = "none"
                data.pop("tools", None)
                return data

            # ensure that if "tool_choice" is specified as an object,
            # it matches a valid tool (top-level or system/developer message-level)
            correct_usage_message = (
                'Correct usage: `{"type": "function", "function": {"name": "my_function"}}`'
            )
            if isinstance(data["tool_choice"], dict):
                valid_tool = False
                function = data["tool_choice"].get("function")
                if not isinstance(function, dict):
                    raise ValueError(
                        f"Invalid value for `function`: `{function}` in "
                        f"`tool_choice`! {correct_usage_message}"
                    )
                if "name" not in function:
                    raise ValueError(
                        "Expected field `name` in `function` in "
                        f"`tool_choice`! {correct_usage_message}"
                    )
                function_name = function["name"]
                if not isinstance(function_name, str) or len(function_name) == 0:
                    raise ValueError(
                        f"Invalid `name` in `function`: `{function_name}`"
                        f" in `tool_choice`! {correct_usage_message}"
                    )
                for tool in effective_tools:
                    tool_fn = (
                        tool.get("function")
                        if isinstance(tool, dict)
                        else getattr(tool, "function", None)
                    )
                    tool_name = (
                        tool_fn.get("name")
                        if isinstance(tool_fn, dict)
                        else getattr(tool_fn, "name", None)
                    )
                    if tool_name == function_name:
                        valid_tool = True
                        break
                if not valid_tool:
                    raise ValueError(
                        "The tool specified in `tool_choice` does not match any"
                        " of the specified `tools`"
                    )
        return data

    def get_effective_max_tokens(self) -> Optional[int]:
        """Return effective max output token limit (`max_completion_tokens` takes precedence over `max_tokens`)."""
        if self.max_completion_tokens is not None:
            return self.max_completion_tokens
        return self.max_tokens


class DeltaFunctionCall(BaseModel):
    name: Optional[str] = None
    arguments: Optional[str] = None


class DeltaToolCall(BaseModel):
    id: Optional[str] = None
    type: Literal["function"] = "function"
    index: int
    function: Optional[DeltaFunctionCall] = None


class ExtractedToolCallInformation(BaseModel):
    # indicate if tools were called
    tools_called: bool

    # extracted tool calls
    tool_calls: list[ToolCall]

    # content - per OpenAI spec, content AND tool calls can be returned rarely
    # But some models will do this intentionally
    content: Optional[str] = None


class TopLogprob(BaseModel):
    token: str
    bytes: List[int]
    logprob: float


class ChatCompletionTokenLogprob(BaseModel):
    token: str
    bytes: List[int]
    logprob: float
    top_logprobs: List[TopLogprob]


class ChoiceLogprobs(BaseModel):
    content: List[ChatCompletionTokenLogprob]


class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: ChatMessage
    logprobs: Optional[ChoiceLogprobs] = None
    finish_reason: Optional[str] = "stop"
    matched_stop: Union[None, int, str] = None
    hidden_states: Optional[object] = None
    prompt_token_ids: Optional[List[int]] = None
    response_token_ids: Optional[List[int]] = None
    meta_info: Optional[Dict[str, Any]] = None


class TimesInfo(BaseModel):
    """Multimodal plugin timing breakdown (ms). Only populated in EPD mode."""

    preprocess_time_ms: float = 0.0  # CPU preprocessing before encoder I/O
    waiting_time_ms: float = 0.0  # Wait for plugin thread pool slot
    encoder_time_ms: float = 0.0  # Total encoder round-trip
    encoder_send_time_ms: float = 0.0
    encoder_queue_time_ms: float = 0.0
    encoder_encode_time_ms: float = 0.0
    encoder_recv_time_ms: float = 0.0


class SpecTokensDetails(BaseModel):
    spec_accept_rate: Optional[float] = None
    spec_accept_length: Optional[float] = None
    # Block-level acceptance length is not tracked by the engine yet; kept unset (None)
    # so both exclude_none and exclude_unset serializers omit it.
    spec_block_accept_length: Optional[float] = None
    spec_num_correct_drafts: int = 0
    spec_num_proposed_drafts: int = 0
    spec_verify_ct: int = 0


def build_spec_tokens_extension(outputs: List[Any]) -> Optional["SglangExtensionInfo"]:
    valid_outputs = [o for o in outputs if o is not None]
    correct = sum(int(getattr(o, "draft_hit_tokens", 0) or 0) for o in valid_outputs)
    proposed = sum(int(getattr(o, "draft_tokens", 0) or 0) for o in valid_outputs)
    verify_ct = sum(int(getattr(o, "draft_verify_ct", 0) or 0) for o in valid_outputs)
    if verify_ct <= 0 or proposed <= 0:
        return None
    completion_tokens = sum(
        sum(len(t) for t in (getattr(o, "output_tokens", None) or []) if t is not None)
        for o in valid_outputs
    )
    return SglangExtensionInfo(
        spec_tokens_details=SpecTokensDetails(
            spec_accept_rate=correct / proposed,
            spec_accept_length=completion_tokens / verify_ct,
            spec_num_correct_drafts=correct,
            spec_num_proposed_drafts=proposed,
            spec_verify_ct=verify_ct,
        )
    )


class SglangExtensionInfo(BaseModel):
    spec_tokens_details: Optional[SpecTokensDetails] = None


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{random_uuid()}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: UsageInfo
    times: Optional[TimesInfo] = None
    metadata: Optional[Dict[str, Any]] = None
    sglext: Optional[SglangExtensionInfo] = None


class DeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[list[DeltaToolCall]] = None
    hidden_states: Optional[object] = None


class ChatCompletionResponseStreamChoice(BaseModel):
    index: int
    delta: DeltaMessage
    logprobs: Optional[ChoiceLogprobs] = None
    finish_reason: Optional[str] = None
    matched_stop: Union[None, int, str] = None


class ChatCompletionStreamResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{random_uuid()}")
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = Field(default=None)
    times: Optional[TimesInfo] = None
    sglext: Optional[SglangExtensionInfo] = None


class CompletionRequest(OpenAIRequestModel):
    model: Optional[str] = None
    prompt: Optional[Union[List[int], List[List[int]], str, List[str]]] = None
    best_of: Optional[int] = None
    echo: Optional[bool] = False
    frequency_penalty: Optional[float] = 0.0
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: Optional[int] = None
    max_tokens: Optional[int] = 16
    n: int = 1
    presence_penalty: Optional[float] = 0.0
    seed: Optional[int] = Field(None, ge=_LONG_INFO.min, le=_LONG_INFO.max)
    stop: Optional[Union[str, List[str]]] = []
    stream: Optional[bool] = False
    stream_options: Optional[StreamOptions] = None
    suffix: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    user: Optional[str] = None

    # KsanaLLM
    use_beam_search: bool = False
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    repetition_penalty: Optional[float] = None
    length_penalty: float = 1.0
    stop_token_ids: Optional[List[int]] = []
    no_stop_trim: bool = False
    include_stop_str_in_output: bool = False
    ignore_eos: bool = False
    min_tokens: int = 0
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]] = None
    prompt_logprobs: Optional[int] = None
    return_spec_tokens_details: bool = False

    @model_validator(mode="before")
    @classmethod
    def validate_stream_options(cls, data):
        """验证流式选项"""
        if isinstance(data, dict) and data.get("stream_options") and not data.get("stream"):
            raise ValueError("Stream options can only be defined when `stream=True`.")
        return data

    @model_validator(mode="before")
    @classmethod
    def validate_prompt(cls, data):
        """验证prompt参数"""
        if isinstance(data, dict) and data.get("prompt") is None:
            raise ValueError("At least `prompt` must be set.")
        return data

    @model_validator(mode="before")
    @classmethod
    def validate_sampling_params(cls, data):
        """验证采样参数的合理性"""
        if not isinstance(data, dict):
            return data
        # 验证互斥参数
        temperature = data.get("temperature", 1.0)
        top_p = data.get("top_p")
        if top_p is None:
            top_p = 1.0
        if temperature == 0 and top_p < 1.0:
            raise ValueError("When temperature is 0 (greedy sampling), top_p must be 1.0")

        # 验证 best_of 和 n 的关系
        best_of = data.get("best_of")
        n = data.get("n", 1)
        if best_of is not None:
            if best_of < n:
                raise ValueError(
                    f"best_of must be greater than or equal to n, got best_of={best_of}, n={n}"
                )
            if best_of > 1 and data.get("stream", False):
                raise ValueError("Cannot use best_of > 1 with streaming")

        # 验证 use_beam_search 相关参数
        if data.get("use_beam_search", False):
            if data.get("temperature", 1.0) != 0:
                raise ValueError("Beam search requires temperature=0")
            if not data.get("num_beams", 1) > 1:
                from utilize.logger import get_logger

                logger = get_logger(__name__)
                logger.warning(
                    "use_beam_search is True but num_beams is not set or <= 1"
                )

        return data


class CompletionLogProbs(BaseModel):
    text_offset: List[int] = Field(default_factory=list)
    token_logprobs: List[Optional[float]] = Field(default_factory=list)
    tokens: List[str] = Field(default_factory=list)
    top_logprobs: List[Optional[Dict[str, float]]] = Field(default_factory=list)


class CompletionResponseChoice(BaseModel):
    index: int
    text: str
    logprobs: Optional[CompletionLogProbs] = None
    finish_reason: Optional[str] = None


class CompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{random_uuid()}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionResponseChoice]
    usage: UsageInfo
    sglext: Optional[SglangExtensionInfo] = None


class CompletionResponseStreamChoice(BaseModel):
    index: int
    text: str
    logprobs: Optional[CompletionLogProbs] = None
    finish_reason: Optional[str] = None


class CompletionStreamResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"cmpl-{random_uuid()}")
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = Field(default=None)
    sglext: Optional[SglangExtensionInfo] = None


class MultimodalEmbeddingInput(BaseModel):
    """多模态 Embedding 输入（支持 text + image）"""

    text: Optional[str] = None
    image: Optional[str] = None  # image URL or base64


# Embedding 输入类型：支持多种格式
EmbeddingInput = Union[
    str,  # 单个字符串
    List[str],  # 字符串列表
    List[int],  # Token ID 列表
    List[List[int]],  # 批量 Token ID 列表
    List[MultimodalEmbeddingInput],  # 多模态输入列表
]


class EmbeddingRequest(OpenAIRequestModel):
    """OpenAI Embedding API 请求模型

    Ref: https://platform.openai.com/docs/api-reference/embeddings/create
    """

    model: Optional[str] = None
    input: EmbeddingInput
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: Optional[int] = Field(
        default=None, description="输出向量维度，若小于模型输出维度则截断"
    )
    user: Optional[str] = None
    truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]] = Field(
        default=None, description="截断输入到指定 token 数"
    )

    # KsanaLLM 扩展参数
    priority: Optional[int] = Field(default=None, description="请求优先级")

    @model_validator(mode="before")
    @classmethod
    def validate_input(cls, data):
        """验证输入参数"""
        if not isinstance(data, dict):
            return data
        input_data = data.get("input")

        if input_data is None:
            raise ValueError("Input cannot be empty")

        # 验证字符串输入
        if isinstance(input_data, str):
            if not input_data.strip():
                raise ValueError("Input cannot be empty or whitespace only")
            return data

        # 验证列表输入
        if isinstance(input_data, list):
            if len(input_data) == 0:
                raise ValueError("Input list cannot be empty")

            first_item = input_data[0]

            # 字符串列表
            if isinstance(first_item, str):
                for i, item in enumerate(input_data):
                    if not isinstance(item, str):
                        raise ValueError(
                            f"All items in input list must be strings, got {type(item)} at index {i}"
                        )
                    if not item.strip():
                        raise ValueError(
                            f"Input at index {i} cannot be empty or whitespace only"
                        )

            # Token ID 列表
            elif isinstance(first_item, int):
                for i, item in enumerate(input_data):
                    if not isinstance(item, int):
                        raise ValueError(
                            f"All items in input list must be integers, got {type(item)} at index {i}"
                        )
                    if item < 0:
                        raise ValueError(f"Token ID at index {i} must be non-negative")

            # 嵌套 Token ID 列表
            elif isinstance(first_item, list):
                for i, item in enumerate(input_data):
                    if not isinstance(item, list):
                        raise ValueError(
                            f"All items in nested input list must be lists, got {type(item)} at index {i}"
                        )
                    for j, token in enumerate(item):
                        if not isinstance(token, int):
                            raise ValueError(f"Token at [{i}][{j}] must be an integer")
                        if token < 0:
                            raise ValueError(
                                f"Token ID at [{i}][{j}] must be non-negative"
                            )

            # 多模态输入（dict 格式）
            elif isinstance(first_item, dict):
                for i, item in enumerate(input_data):
                    if not isinstance(item, dict):
                        raise ValueError(
                            f"All items in multimodal input list must be dicts, got {type(item)} at index {i}"
                        )
                    # 验证至少有 text 或 image
                    if not item.get("text") and not item.get("image"):
                        raise ValueError(
                            f"Multimodal input at index {i} must have at least 'text' or 'image'"
                        )

        return data


class EmbeddingResponseData(BaseModel):
    """单个 Embedding 数据"""

    index: int
    object: str = "embedding"
    embedding: Union[List[float], str]  # float 列表或 base64 字符串


class EmbeddingResponse(BaseModel):
    """Embedding API 响应模型"""

    id: str = Field(default_factory=lambda: f"embd-{random_uuid()}")
    object: str = "list"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    data: List[EmbeddingResponseData]
    usage: UsageInfo


# ===== Tokenize API =====
# This API is Temporary not supported yet.


class TokenizeRequest(BaseModel):
    model: Optional[str] = None
    prompt: str
    add_special_tokens: bool = Field(
        default=True,
        description="如果为true（默认），将在提示中添加特殊token（如BOS）",
    )


class TokenizeResponse(BaseModel):
    count: int
    max_model_len: int
    tokens: List[int]


class DetokenizeRequest(BaseModel):
    model: Optional[str] = None
    tokens: List[int]


class DetokenizeResponse(BaseModel):
    prompt: str
