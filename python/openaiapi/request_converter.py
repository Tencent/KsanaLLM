# Copyright 2025 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""
OpenAI请求/响应转换器 - 统一处理各种API的格式转换
From OpenAI Request to KsanaLLM Request
"""

import base64
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union

import numpy as np
import orjson
from openaiapi.engine_output import determine_finish_reason
from openaiapi.sse_utils import format_chat_sse_chunk, serialize_delta_message
from openaiapi.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionTokenLogprob,
    ChoiceLogprobs,
    CompletionLogProbs,
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    CompletionResponseStreamChoice,
    CompletionStreamResponse,
    DeltaMessage,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingResponseData,
    MultimodalEmbeddingInput,
    SglangExtensionInfo,
    Tool,
    ToolChoice,
    TopLogprob,
    UsageInfo,
)
from openaiapi.function_call.function_call_parser import FunctionCallParser
from openaiapi.function_call.parser_names import resolve_tool_call_parser_name
from openaiapi.utils import (
    get_effective_tools,
    get_enable_thinking_from_request,
    is_multimodal_messages,
    messages_to_dicts,
)
from pydantic import BaseModel
from utilize.logger import get_logger


def encode_embedding_to_base64(embedding) -> str:
    """将 embedding 向量编码为 base64 字符串（little-endian float32）"""
    arr = np.asarray(embedding, dtype=np.float32)
    return base64.b64encode(arr.tobytes()).decode('utf-8')


logger = get_logger(__name__)


@dataclass
class KsanaConfig:
    """Ksana配置"""
    default_model_name: str = "ksana-llm"
    default_temperature: float = 0.7
    default_top_k: int = 1024
    default_top_p: float = 1.0
    default_num_beams: int = 1
    default_num_return_sequences: int = 1
    default_length_penalty: float = 1.0
    default_repetition_penalty: float = 1.0
    default_no_repeat_ngram_size: int = 0
    default_encoder_no_repeat_ngram_size: int = 0
    default_decoder_no_repeat_ngram_size: int = 0
    default_logprobs: int = 0
    default_do_sample: bool = False
    default_ignore_eos: bool = False
    token_estimation_factor: float = 4.0


_UNSET = object()


class RequestConverter:
    """
    统一的请求/响应转换器
    将OpenAI格式的请求转换为KsanaLLM内部格式，并将KsanaLLM输出转换为标准OpenAI格式
    """

    def __init__(self, config: Optional[KsanaConfig] = None, tokenizer=None):
        self.config = config or KsanaConfig()
        self.tokenizer = tokenizer

    def convert_chat_completion(
        self,
        request: ChatCompletionRequest,
        *,
        model_tool_constraint: Any = _UNSET,
    ) -> Dict[str, Any]:
        return self._convert_base_request(
            request,
            api_type="chat",
            model_tool_constraint=model_tool_constraint,
        )

    def convert_completion(
        self,
        request: CompletionRequest
    ) -> Dict[str, Any]:
        return self._convert_base_request(request, api_type="completion")

    def convert_embedding(
        self,
        request: EmbeddingRequest
    ) -> Dict[str, Any]:
        return self._convert_base_request(request, api_type="embedding")

    def convert_json_schema2str(self, json_schema: Union[dict, str, Type[BaseModel]]) -> str:
        """
        Convert a JSON schema to a string.
        """
        if isinstance(json_schema, dict):
            schema_str = orjson.dumps(json_schema).decode()
        elif isinstance(json_schema, str):
            schema_str = json_schema
        elif isinstance(json_schema, type) and issubclass(json_schema, BaseModel):
            schema_str = orjson.dumps(json_schema.model_json_schema()).decode()
        else:
            raise ValueError(
                f"Cannot parse schema {json_schema}. The schema must be either "
                + "a Pydantic class, a dictionary or a string that contains the JSON "
                + "schema specification"
            )
        return schema_str

    def convert_structural_tag2str(
        self, structural_tag: Union[dict, str, BaseModel]
    ) -> str:
        """Serialize a native structural tag, converting the legacy API shape."""
        if isinstance(structural_tag, str):
            return structural_tag
        if isinstance(structural_tag, BaseModel):
            structural_tag = structural_tag.model_dump(by_alias=True,
                                                       exclude_none=True)

        if "structures" in structural_tag and "triggers" in structural_tag:
            tags = []
            for structure in structural_tag["structures"]:
                begin = structure.get("begin")
                end = structure.get("end")
                if begin is None or end is None:
                    raise ValueError(
                        "structural_tag structure missing required 'begin' "
                        f"or 'end' field: {structure!r}"
                    )
                tags.append({
                    "type": "tag",
                    "begin": begin,
                    "content": {
                        "type": "json_schema",
                        "json_schema": structure.get("schema") or {},
                    },
                    "end": end,
                })
            structural_tag = {
                "type": "structural_tag",
                "format": {
                    "type": "triggered_tags",
                    "triggers": structural_tag["triggers"],
                    "tags": tags,
                    "at_least_one": structural_tag.get("at_least_one", False),
                },
            }
        return orjson.dumps(structural_tag).decode()

    def convert_to_ksana_format(
        self,
        request_dict: Dict[str, Any],
        api_type: str
    ) -> Dict[str, Any]:
        """
        通用转换方法 - 兼容旧接口

        Args:
            request_dict: 请求字典
            api_type: API类型 ("chat", "completion", "embedding")
        """
        # Create Temporary Request Object
        if api_type == "chat":
            request = ChatCompletionRequest(**request_dict)
            return self.convert_chat_completion(request)
        elif api_type == "completion":
            request = CompletionRequest(**request_dict)
            return self.convert_completion(request)
        elif api_type == "embedding":
            request = EmbeddingRequest(**request_dict)
            return self.convert_embedding(request)
        else:
            raise ValueError(f"Unsupported API type: {api_type}")

    def _convert_base_request(
        self,
        request: Union[ChatCompletionRequest, CompletionRequest, EmbeddingRequest],
        api_type: str,
        *,
        model_tool_constraint: Any = _UNSET,
    ) -> Dict[str, Any]:
        """
        基础请求转换逻辑

        Args:
            request: OpenAI格式的请求对象
            api_type: API类型
        """

        ksana_request = {
            "stream": getattr(request, 'stream', False),
            "sampling_config": self._build_sampling_config(
                request, model_tool_constraint=model_tool_constraint
            )
        }

        if api_type == "chat":
            self._handle_chat_input(request, ksana_request)
        elif api_type == "completion":
            self._handle_completion_input(request, ksana_request)
        elif api_type == "embedding":
            self._handle_embedding_input(request, ksana_request)

        # 处理停止条件
        self._handle_stop_conditions(request, ksana_request)

        # 处理扩展参数
        self._handle_extended_params(request, ksana_request)

        return ksana_request

    def _build_sampling_config(
        self,
        request: Union[ChatCompletionRequest, CompletionRequest, EmbeddingRequest],
        *,
        model_tool_constraint: Any = _UNSET,
    ) -> Dict[str, Any]:
        def resolve_param(attr: str, default: Any) -> Any:
            value = getattr(request, attr, None)
            return value if value is not None else default

        num_beams = resolve_param("num_beams", self.config.default_num_beams)
        temperature = resolve_param("temperature", self.config.default_temperature)
        do_sample = resolve_param("do_sample", self.config.default_do_sample)
        if 0 <= temperature < 1e-6 and num_beams == 1:
            do_sample = False

        config: Dict[str, Any] = {
            "do_sample": do_sample,
            "temperature": temperature,
            "topp": resolve_param("top_p", self.config.default_top_p),
            "topk": resolve_param("top_k", self.config.default_top_k),
            "repetition_penalty": resolve_param(
                "repetition_penalty", self.config.default_repetition_penalty
            ),
            "length_penalty": resolve_param(
                "length_penalty", self.config.default_length_penalty
            ),
            "presence_penalty": resolve_param("presence_penalty", 0.0),
            "frequency_penalty": resolve_param("frequency_penalty", 0.0),
            "num_beams": num_beams,
            # OpenAI 的 n 参数对应 KsanaLLM 的 num_return_sequences
            "num_return_sequences": getattr(request, "n", None),
            "no_repeat_ngram_size": resolve_param(
                "no_repeat_ngram_size", self.config.default_no_repeat_ngram_size
            ),
            "encoder_no_repeat_ngram_size": resolve_param(
                "encoder_no_repeat_ngram_size",
                self.config.default_encoder_no_repeat_ngram_size,
            ),
            "decoder_no_repeat_ngram_size": resolve_param(
                "decoder_no_repeat_ngram_size",
                self.config.default_decoder_no_repeat_ngram_size,
            ),
        }

        # 输出控制 - 处理 logprobs 和 top_logprobs 的组合
        logprobs = getattr(request, "logprobs", None)
        top_logprobs = getattr(request, "top_logprobs", 0)
        if isinstance(logprobs, bool):
            config["logprobs"] = (
                top_logprobs
                if logprobs and top_logprobs is not None and top_logprobs > 0
                else 0
            )
        elif logprobs is not None:
            config["logprobs"] = logprobs
        else:
            config["logprobs"] = self.config.default_logprobs

        config["ignore_eos"] = resolve_param(
            "ignore_eos", self.config.default_ignore_eos
        )
        config["echo"] = resolve_param("echo", False)
        config["min_tokens"] = resolve_param("min_tokens", 0)
        config["skip_special_tokens"] = resolve_param("skip_special_tokens", True)
        spaces_between_special_tokens = resolve_param(
            "spaces_between_special_tokens", True
        )
        ctk = getattr(request, "chat_template_kwargs", None)
        if isinstance(ctk, dict) and ctk.get("spaces_between_special_tokens") is not None:
            spaces_between_special_tokens = bool(ctk["spaces_between_special_tokens"])
        config["spaces_between_special_tokens"] = spaces_between_special_tokens
        config["no_stop_trim"] = resolve_param("no_stop_trim", False)
        config["include_stop_str_in_output"] = resolve_param(
            "include_stop_str_in_output", False
        )

        get_effective_max_tokens_fn = getattr(request, "get_effective_max_tokens", None)
        if callable(get_effective_max_tokens_fn):
            max_tokens = get_effective_max_tokens_fn()
        else:
            max_completion_tokens = getattr(request, "max_completion_tokens", None)
            max_tokens = (
                max_completion_tokens
                if max_completion_tokens is not None
                else getattr(request, "max_tokens", None)
            )
        if max_tokens is not None:
            config["max_new_tokens"] = max_tokens

        truncate_prompt_tokens = getattr(request, "truncate_prompt_tokens", None)
        if truncate_prompt_tokens is not None:
            config["truncate_prompt_tokens"] = truncate_prompt_tokens

        seed = getattr(request, "seed", None)
        if seed is not None:
            config["seed"] = seed

        # Beam search returns at most num_beams beams. Without it the engine samples one independent
        # sequence per return sequence (model_driver: one InferRequest per output_group slot), so OpenAI n
        # passes through instead of being cut to 1.
        if (
            config["num_beams"] > 1
            and config["num_return_sequences"] is not None
            and config["num_return_sequences"] > config["num_beams"]
        ):
            config["num_return_sequences"] = config["num_beams"]

        if model_tool_constraint is _UNSET:
            model_tool_constraint = self._get_model_tool_constraint(request)
        json_tool = (None if model_tool_constraint is not None else
                     self._get_guided_json_from_tool(request))
        response_format = getattr(request, 'response_format', None)
        structured_outputs = getattr(request, 'structured_outputs', None)
        regex = getattr(request, 'regex', None)
        ebnf = getattr(request, 'ebnf', None)
        structured_output_regex = getattr(request, 'structured_output_regex',
                                          None)
        if model_tool_constraint is not None:
            # Stage 2 FunctionCallParser.get_structure_constraint() handles auto/required/named
            # as well as auto + JSON joint grammars (e.g. DeepSeek-V4.1).
            constraint_kind, constraint_value = model_tool_constraint
            config["enable_structured_output"] = True
            if constraint_kind == "structural_tag":
                config["structural_tag"] = self.convert_structural_tag2str(constraint_value)
            elif constraint_kind == "json_schema":
                config["json_schema"] = self.convert_json_schema2str(constraint_value)
            elif constraint_kind == "full_assistant_ebnf":
                config["grammar"] = constraint_value
            else:
                raise ValueError(f"Unsupported tool structure constraint type: {constraint_kind!r}")
        elif response_format is not None and response_format.type != "text":
            config["enable_structured_output"] = True
            if response_format.type == "json_schema":
                schema_ = response_format.json_schema.schema_
                assert schema_ is not None, "json_schema should not be None"
                config["json_schema"] = self.convert_json_schema2str(schema_)
            elif response_format.type == "json_object":
                config["json_schema"] = '{"type": "object"}'
            elif response_format.type == "structural_tag":
                config["structural_tag"] = self.convert_structural_tag2str(response_format)
        elif structured_outputs is not None:
            config["enable_structured_output"] = True
            if structured_outputs.json_schema is not None:
                config["json_schema"] = self.convert_json_schema2str(structured_outputs.json_schema)
            elif structured_outputs.regex is not None:
                config["regex"] = structured_outputs.regex
            elif structured_outputs.grammar is not None:
                config["grammar"] = structured_outputs.grammar
            else:
                config["structural_tag"] = self.convert_structural_tag2str(structured_outputs.structural_tag)
        elif regex is not None:
            config["enable_structured_output"] = True
            config["regex"] = regex
        elif ebnf is not None:
            config["enable_structured_output"] = True
            config["grammar"] = ebnf
        elif structured_output_regex is not None:
            config["enable_structured_output"] = True
            config["regex"] = structured_output_regex
        elif json_tool is not None:
            config["enable_structured_output"] = True
            config["json_schema"] = self.convert_json_schema2str(json_tool)

        if hasattr(request, 'enable_structured_output') and request.enable_structured_output:
            config["enable_structured_output"] = request.enable_structured_output

        ptp_token_num = getattr(request, 'ptp_token_num', None)
        if ptp_token_num is not None:
            config["ptp_token_num"] = ptp_token_num

        return config

    _effective_tools = staticmethod(get_effective_tools)

    def _get_model_tool_constraint(self, request) -> Optional[Tuple[str, Any]]:
        enable_auto = bool(getattr(self.config, "enable_auto_tool_choice", False))
        tool_parser_name = getattr(self.config, "tool_call_parser", None)
        tools = self._effective_tools(request)
        tool_choice = getattr(request, "tool_choice", None)
        if not enable_auto or not tools or not tool_parser_name or tool_choice == "none":
            return None

        normalized_choice = "auto" if tool_choice is None else tool_choice
        resolved_name = resolve_tool_call_parser_name(tool_parser_name)
        if resolved_name not in FunctionCallParser.ToolCallParserEnum:
            return None

        response_format = getattr(request, "response_format", None)
        structured_outputs = getattr(request, "structured_outputs", None)
        if (
            normalized_choice == "auto"
            and (response_format is None or getattr(response_format, "type", None) == "text")
            and structured_outputs is not None
            and getattr(structured_outputs, "structural_tag", None) is not None
        ):
            return None

        reasoning_parser_name = getattr(self.config, "reasoning_parser", None)
        thinking_mode = get_enable_thinking_from_request(request, reasoning_parser_name)
        parallel_tool_calls = getattr(request, "parallel_tool_calls", True)
        if parallel_tool_calls is None:
            parallel_tool_calls = True

        parser = FunctionCallParser(
            list(tools),
            tool_parser_name,
            tokenizer=self.tokenizer,
            tool_choice=normalized_choice,
        )
        return parser.get_structure_constraint(
            normalized_choice,
            parallel_tool_calls=bool(parallel_tool_calls),
            thinking_mode=bool(thinking_mode),
            response_format=response_format,
        )

    def _get_model_tool_structural_tag(self, request) -> Optional[str]:
        constraint = self._get_model_tool_constraint(request)
        if constraint is not None and constraint[0] == "structural_tag":
            return self.convert_structural_tag2str(constraint[1])
        return None

    def _get_guided_json_from_tool(
            self, request) -> Optional[Union[str, dict, BaseModel]]:
        tool_choice = getattr(request, 'tool_choice', None)
        tools = self._effective_tools(request)
        # user has chosen to not use any tool
        if tool_choice == "none" or not tools:
            return None

        # user has chosen to use a named tool
        if type(tool_choice) is ToolChoice:
            tool_name = tool_choice.function.name
            tools_by_name = {tool.function.name: tool.function for tool in tools}
            if tool_name not in tools_by_name:
                raise ValueError(
                    f"Tool '{tool_name}' has not been passed in `tools`.")
            tool = tools_by_name[tool_name]
            return tool.parameters

        if tool_choice == "required":
            # Pydantic schema generation cannot be used since the JSON schema
            # has to be constructed for a specific instantiation of a tool list
            # so that parameters of a function are correctly generated
            # based on the chosen function name
            def extract_tool_schema_and_defs(
                tool: Tool,
            ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
                params = tool.function.parameters
                tool_defs_by_key: dict[str, dict[str, Any]] = {}
                if params and isinstance(params, dict):
                    for key in ("$defs", "definitions"):
                        if isinstance(params.get(key), dict):
                            tool_defs_by_key[key] = params[key]
                    if tool_defs_by_key:
                        stripped_params = {
                            k: v
                            for k, v in params.items()
                            if k not in ("$defs", "definitions")
                        }
                    else:
                        stripped_params = params
                else:
                    stripped_params = params

                schema = {
                    "properties": {
                        "name": {
                            "type": "string",
                            "enum": [tool.function.name],
                        },
                        # parameters are always generated as '{}' in the final
                        # output if they are missing from the request
                        # (i.e. are None or '{}') so the schema is
                        # updated to produce an empty object in that case
                        "parameters": stripped_params
                        if stripped_params
                        else {
                            "type": "object",
                            "properties": {},
                        },
                    },
                    "required": ["name", "parameters"],
                }
                return schema, tool_defs_by_key

            any_of_schemas: list[dict[str, Any]] = []
            all_defs: dict[str, dict[str, dict[str, Any]]] = {}
            for tool in tools:
                tool_schema, tool_defs_by_key = extract_tool_schema_and_defs(tool)
                any_of_schemas.append(tool_schema)
                for key, tool_defs in tool_defs_by_key.items():
                    bucket = all_defs.setdefault(key, {})
                    for def_name, def_schema in tool_defs.items():
                        if def_name in bucket and bucket[def_name] != def_schema:
                            raise ValueError(
                                f"Tool definition '{def_name}' has "
                                "multiple schemas, which is not "
                                "supported."
                            )
                        bucket[def_name] = def_schema

            json_schema: dict[str, Any] = {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "anyOf": any_of_schemas,
                },
            }
            if getattr(request, "parallel_tool_calls", True) is False:
                json_schema["maxItems"] = 1
            for key, bucket in all_defs.items():
                if bucket:
                    json_schema[key] = bucket
            return json_schema

        return None

    def _handle_chat_input(
        self,
        request: ChatCompletionRequest,
        ksana_request: Dict[str, Any]
    ):
        # Use input_tokens as the primary input if available
        if hasattr(request, 'input_tokens') and request.input_tokens:
            ksana_request["input_tokens"] = request.input_tokens

        # Forward messages only for multimodal requests (for plugin preprocessing).
        if (hasattr(request, 'messages') and request.messages
                and is_multimodal_messages(request.messages)):
            ksana_request["messages"] = messages_to_dicts(request.messages)

    def _handle_completion_input(
        self,
        request: CompletionRequest,
        ksana_request: Dict[str, Any]
    ):
        if request.prompt:
            if isinstance(request.prompt, str):
                ksana_request["prompt"] = request.prompt
            elif isinstance(request.prompt, list):
                if request.prompt and isinstance(request.prompt[0], str):
                    ksana_request["prompt"] = request.prompt[0]
                elif request.prompt and isinstance(request.prompt[0], int):
                    ksana_request["input_tokens"] = request.prompt
                else:
                    ksana_request["input_tokens"] = request.prompt[0] if request.prompt else []

        if hasattr(request, 'suffix') and request.suffix:
            ksana_request["suffix"] = request.suffix

    def _handle_embedding_input(
        self,
        request: EmbeddingRequest,
        ksana_request: Dict[str, Any]
    ):
        """处理 Embedding 请求的输入

        支持的输入格式：
        - 单个字符串
        - 字符串列表
        - Token ID 列表
        - 嵌套 Token ID 列表
        - 多模态输入列表（text + image）
        """
        input_data = request.input

        if isinstance(input_data, str):
            # 单个字符串
            ksana_request["input"] = input_data
        elif isinstance(input_data, list):
            if len(input_data) == 0:
                ksana_request["input"] = []
            else:
                first_item = input_data[0]

                if isinstance(first_item, str):
                    # 字符串列表
                    ksana_request["input"] = input_data
                elif isinstance(first_item, int):
                    # Token ID 列表（单个）
                    ksana_request["input_tokens"] = input_data
                elif isinstance(first_item, list):
                    # 嵌套 Token ID 列表
                    ksana_request["input_tokens_batch"] = input_data
                elif isinstance(first_item, dict):
                    # 多模态输入（dict 格式：{text, image}）
                    texts = []
                    images = []
                    for item in input_data:
                        texts.append(item.get("text", ""))
                        images.append(item.get("image"))
                    ksana_request["input"] = texts
                    ksana_request["image_data"] = images
                elif isinstance(first_item, MultimodalEmbeddingInput):
                    # 多模态输入（Pydantic 对象格式）
                    texts = []
                    images = []
                    for item in input_data:
                        texts.append(item.text or "")
                        images.append(item.image)
                    ksana_request["input"] = texts
                    ksana_request["image_data"] = images
                else:
                    raise TypeError(
                        f"Unsupported input item type: {type(first_item)}. "
                        "Expected str, int, list, dict, or MultimodalEmbeddingInput."
                    )

        # 处理 encoding_format
        if hasattr(request, 'encoding_format'):
            ksana_request["encoding_format"] = request.encoding_format

        # 处理 dimensions
        if hasattr(request, 'dimensions') and request.dimensions:
            ksana_request["dimensions"] = request.dimensions

        # 处理 truncate_prompt_tokens
        if hasattr(request, 'truncate_prompt_tokens') and request.truncate_prompt_tokens:
            ksana_request["truncate_prompt_tokens"] = request.truncate_prompt_tokens

    def _handle_stop_conditions(
        self,
        request: Union[ChatCompletionRequest, CompletionRequest, EmbeddingRequest],
        ksana_request: Dict[str, Any]
    ):

        if hasattr(request, 'stop') and request.stop:
            self._add_stop_strings(ksana_request, request.stop)

        if hasattr(request, 'stop_token_ids') and request.stop_token_ids:
            ksana_request["sampling_config"]["stop_token_ids"] = request.stop_token_ids

    def _handle_extended_params(
        self,
        request: Union[ChatCompletionRequest, CompletionRequest, EmbeddingRequest],
        ksana_request: Dict[str, Any]
    ):
        if hasattr(request, 'user') and request.user:
            ksana_request["user"] = request.user

        if hasattr(request, 'logit_bias') and request.logit_bias:
            ksana_request["sampling_config"]["logit_bias"] = request.logit_bias

        # 处理KsanaLLM特定的扩展参数
        extended_params = [
            'structured_output_regex', 'structural_tag', 'model_type', 'use_chat_template',
            'encoder_no_repeat_ngram_size', 'decoder_no_repeat_ngram_size',
            'stop_strings', 'allowed_token_ids'
        ]

        for param in extended_params:
            if hasattr(request, param):
                value = getattr(request, param)
                if value is not None:
                    if param == 'stop_strings':
                        self._add_stop_strings(ksana_request, value)
                    elif param in ['allowed_token_ids', 'structural_tag']:
                        ksana_request["sampling_config"][param] = value
                    else:
                        ksana_request[param] = value

        # handle Extra Fields
        if hasattr(request, '__pydantic_extra__') and request.__pydantic_extra__:
            self._handle_extra_fields(request.__pydantic_extra__, ksana_request)

    @staticmethod
    def _add_stop_strings(ksana_request: Dict[str, Any], stop) -> None:
        """OpenAI ``stop`` and the ``stop_strings`` extension both become the engine's ``stop_strings``."""
        strings = ksana_request["sampling_config"].setdefault("stop_strings", [])
        for value in [stop] if isinstance(stop, str) else stop:
            if value and value not in strings:
                strings.append(value)

    def _handle_extra_fields(
        self,
        extra_fields: Dict[str, Any],
        ksana_request: Dict[str, Any]
    ):

        ksana_param_mapping = {
            'num_beams': ('sampling_config', 'num_beams'),
            'num_return_sequences': ('sampling_config', 'num_return_sequences'),
            'length_penalty': ('sampling_config', 'length_penalty'),
            'repetition_penalty': ('sampling_config', 'repetition_penalty'),

            'no_repeat_ngram_size': ('sampling_config', 'no_repeat_ngram_size'),
            'encoder_no_repeat_ngram_size': ('sampling_config', 'encoder_no_repeat_ngram_size'),
            'decoder_no_repeat_ngram_size': ('sampling_config', 'decoder_no_repeat_ngram_size'),

            'stop_token_ids': ('sampling_config', 'stop_token_ids'),
            'stop_strings': ('sampling_config', 'stop_strings'),
            'no_stop_trim': ('sampling_config', 'no_stop_trim'),
            'include_stop_str_in_output': (
                'sampling_config', 'include_stop_str_in_output'
            ),
            'ignore_eos': ('sampling_config', 'ignore_eos'),

            'logprobs': ('sampling_config', 'logprobs'),
            'structured_output_regex': (None, 'structured_output_regex'),
            'structural_tag': ('sampling_config', 'structural_tag'),

            'model_type': (None, 'model_type'),
            'use_chat_template': (None, 'use_chat_template'),
            'input_tokens': (None, 'input_tokens'),
            'debug_mode': (None, 'debug_mode'),

            'do_sample': ('sampling_config', 'do_sample'),
            'max_tokens': ('sampling_config', 'max_new_tokens'),
            'top_k': ('sampling_config', 'top_k'),
            'top_p': ('sampling_config', 'top_p'),
            'temperature': ('sampling_config', 'temperature'),
            'ptp_token_num': ('sampling_config', 'ptp_token_num'),
        }

        # 处理额外字段
        for field_name, field_value in extra_fields.items():
            if field_name in ksana_param_mapping and field_value is not None:
                config_section, param_name = ksana_param_mapping[field_name]

                if config_section is None:
                    ksana_request[param_name] = field_value
                else:
                    if config_section not in ksana_request:
                        ksana_request[config_section] = {}
                    ksana_request[config_section][param_name] = field_value
            else:
                logger.warning(f"Unknown extra parameter: {field_name}")

        if 'stop' in extra_fields and extra_fields['stop'] is not None:
            self._add_stop_strings(ksana_request, extra_fields['stop'])

    # ===== 输出格式化方法 =====

    def _count_tokens_accurate(self, text: str) -> int:
        """精确计算token数量"""
        if not text:
            return 0

        try:
            if self.tokenizer is not None:
                tokens = self.tokenizer.encode(text)
                return len(tokens)
        except (AttributeError, TypeError, ValueError) as error:
            logger.debug(f"Token counting failed, using estimation: {error}")

        # 回退到估算方法
        return max(1, len(text) // int(self.config.token_estimation_factor))

    def _convert_ksana_logprobs_to_openai(
        self,
        ksana_logprobs: Any,
        token_ids: Optional[List[int]] = None,
        num_output_top_logprobs: int = 0
    ) -> Optional[ChoiceLogprobs]:
        """将KsanaLLM的logprobs转换为OpenAI格式

        KsanaLLM格式: std::vector<std::vector<std::vector<std::pair<int, float>>>>
        - 第一层：批次
        - 第二层：序列位置
        - 第三层：每个位置的top-k候选 (token_id, logprob)
        """
        if ksana_logprobs is None:
            return None

        try:
            content_list = []

            # 处理第一个批次的结果
            if not isinstance(ksana_logprobs, list) or len(ksana_logprobs) == 0:
                return None

            positions = ksana_logprobs[0]
            if not isinstance(positions, list):
                return None
            # `token_ids` may be omitted by callers that only have the raw
            # logprobs; in that case keep every position instead of raising on
            # len(None).
            batch_logprobs = positions[-len(token_ids):] if token_ids else positions

            if not isinstance(batch_logprobs, list):
                return None

            # 如果提供了实际生成的token_ids，使用它们；否则使用第一个候选
            for position_idx, position_logprobs in enumerate(batch_logprobs):
                if not isinstance(position_logprobs, list) or len(position_logprobs) == 0:
                    continue

                # 确定当前位置的token和logprob
                if token_ids and position_idx < len(token_ids):
                    # 使用实际生成的token
                    current_token_id = token_ids[position_idx]
                    _, current_logprob = position_logprobs[0]
                    # 在候选中查找对应的logprob
                    for i, (top_idx, top_logprobs) in enumerate(position_logprobs):
                        if top_idx == current_token_id:
                            # TODO(winminkong): 为确保输出一致, C++端直接修改logprob的计算方式
                            # 将找到的元组移动到列表第一个位置,确保输出的顺序跟实际生成的token一致
                            position_logprobs.insert(0, position_logprobs.pop(i))
                            current_logprob = top_logprobs
                            break
                else:
                    # 使用第一个候选
                    current_token_id, current_logprob = position_logprobs[0]

                # 解码token为文本
                token_text = self._decode_token(current_token_id)

                # 构建top_logprobs列表
                top_logprobs_list = []
                if num_output_top_logprobs > 0:
                    # 取前N个候选
                    for top_idx, top_logprobs in position_logprobs[:num_output_top_logprobs]:
                        candidate_text = self._decode_token(top_idx)
                        top_logprobs_list.append(TopLogprob(
                            token=candidate_text,
                            logprob=float(top_logprobs),
                            bytes=list(candidate_text.encode("utf-8", errors="replace"))
                        ))

                # 添加到content列表
                content_list.append(ChatCompletionTokenLogprob(
                    token=token_text,
                    logprob=float(current_logprob),
                    bytes=list(token_text.encode("utf-8", errors="replace")),
                    top_logprobs=top_logprobs_list
                ))
            return ChoiceLogprobs(content=content_list) if content_list else None

        except (IndexError, TypeError, ValueError, AttributeError) as error:
            logger.error(f"Failed to convert logprobs: {error}")
            logger.debug(f"Logprobs data: {ksana_logprobs}")
            return None

    def _convert_ksana_logprobs_to_completion(
        self,
        ksana_logprobs: Any,
        token_ids: Optional[List[int]] = None,
        num_output_top_logprobs: int = 0,
    ) -> Optional[CompletionLogProbs]:
        """Convert Ksana logprobs to the ``/v1/completions`` shape."""
        if not ksana_logprobs:
            return None
        try:
            if not isinstance(ksana_logprobs, list) or not ksana_logprobs:
                return None
            positions = ksana_logprobs[0]
            if not isinstance(positions, list):
                return None
            if token_ids:
                positions = positions[-len(token_ids):]

            tokens: List[str] = []
            token_logprobs: List[Optional[float]] = []
            top_logprobs: List[Optional[Dict[str, float]]] = []
            text_offset: List[int] = []
            offset = 0
            for position_idx, position_logprobs in enumerate(positions):
                if not isinstance(position_logprobs, list) or not position_logprobs:
                    continue
                selected_id, selected_logprob = position_logprobs[0]
                if token_ids and position_idx < len(token_ids):
                    for candidate_id, candidate_logprob in position_logprobs:
                        if candidate_id == token_ids[position_idx]:
                            selected_id, selected_logprob = (
                                candidate_id,
                                candidate_logprob,
                            )
                            break
                token_text = self._decode_token(selected_id)
                tokens.append(token_text)
                token_logprobs.append(float(selected_logprob))
                limit = (
                    num_output_top_logprobs
                    if num_output_top_logprobs > 0
                    else len(position_logprobs)
                )
                top_logprobs.append(
                    {
                        self._decode_token(candidate_id): float(candidate_logprob)
                        for candidate_id, candidate_logprob in position_logprobs[:limit]
                    }
                )
                text_offset.append(offset)
                offset += len(token_text)

            if not tokens:
                return None
            return CompletionLogProbs(
                text_offset=text_offset,
                token_logprobs=token_logprobs,
                tokens=tokens,
                top_logprobs=top_logprobs,
            )
        except (IndexError, TypeError, ValueError, AttributeError) as error:
            logger.error(f"Failed to convert completion logprobs: {error}")
            return None

    def _decode_token(self, token_id: int) -> str:
        try:
            if self.tokenizer is not None:
                return self.tokenizer.decode([token_id])
            else:
                return f"<token_{token_id}>"
        except (AttributeError, TypeError, ValueError):
            return f"<token_{token_id}>"

    _determine_finish_reason = staticmethod(determine_finish_reason)

    def format_chat_completion_stream_chunk(
        self,
        request_id: str,
        model_name: str,
        content: Optional[str] = None,
        role: Optional[str] = None,
        finish_reason: Optional[str] = None,
        logprobs: Optional[Any] = None,
        usage: Optional[UsageInfo] = None,
        times: Optional[Any] = None,
        sglext: Optional[SglangExtensionInfo] = None,
        choice_index: int = 0,
        delta_message: Optional[DeltaMessage] = None,
        current_output_token: Optional[List[int]] = None,
        num_output_top_logprobs: Optional[int] = None,
        matched_stop: Union[None, int, str] = None,
    ) -> str:
        """格式化Chat Completion流式响应块（委托 sse_utils 统一序列化）。"""
        try:
            if delta_message is not None:
                delta_dict = serialize_delta_message(delta_message)
            else:
                delta_dict = {}
                if role:
                    delta_dict["role"] = role
                if content is not None:
                    delta_dict["content"] = content

            formatted_logprobs = None
            if logprobs is not None:
                formatted_logprobs = self._convert_ksana_logprobs_to_openai(
                    logprobs, current_output_token, num_output_top_logprobs
                )

            return format_chat_sse_chunk(
                request_id,
                model_name,
                delta_dict=delta_dict,
                choice_index=choice_index,
                finish_reason=finish_reason,
                logprobs=formatted_logprobs,
                matched_stop=matched_stop,
                usage=usage,
                times=times,
                sglext=sglext,
            )
        except (AttributeError, TypeError, ValueError) as error:
            logger.error(f"Failed to format stream chunk: {error}")
            return "data: {}\n\n"

    def format_completion_stream_chunk(
        self,
        request_id: str,
        model_name: str,
        content: Optional[str] = None,
        finish_reason: Optional[str] = None,
        logprobs: Optional[Any] = None,
        usage: Optional[UsageInfo] = None,
        choice_index: int = 0,
        token_ids: Optional[List[int]] = None,
        num_output_top_logprobs: int = 0,
        sglext: Optional[SglangExtensionInfo] = None,
    ) -> str:
        """格式化Completion流式响应块"""

        try:
            formatted_logprobs = None
            if logprobs is not None:
                formatted_logprobs = self._convert_ksana_logprobs_to_completion(
                    logprobs,
                    token_ids=token_ids,
                    num_output_top_logprobs=num_output_top_logprobs,
                )
            # 构建choice
            choice = CompletionResponseStreamChoice(
                index=choice_index,
                text=content or "",
                logprobs=formatted_logprobs,  # 这里直接使用原始的logprobs，因为Completion API的格式可能不同
                finish_reason=finish_reason
            )

            extra_kwargs = {"sglext": sglext} if sglext is not None else {}
            chunk = CompletionStreamResponse(
                id=request_id,
                object="text_completion",
                created=int(time.time()),
                model=model_name,
                choices=[choice],
                usage=usage,
                **extra_kwargs,
            )

            return f"data: {orjson.dumps(chunk.model_dump(exclude_unset=True)).decode()}\n\n"

        except (AttributeError, TypeError, ValueError) as error:
            logger.error(f"Failed to format completion stream chunk: {error}")
            return "data: {}\n\n"

    def format_completion_response(
        self,
        request_id: str,
        model_name: str,
        ksana_output: Any,
        prompt_text: str = "",
        prompt_tokens: Optional[int] = None,
        echo: bool = False,
        request_logprobs: Optional[int] = None,
        decode_func: Optional[Callable] = None,
        sglext: Optional[SglangExtensionInfo] = None,
    ) -> CompletionResponse:

        try:
            output_text = ""
            if hasattr(ksana_output, 'output_tokens') and ksana_output.output_tokens:
                if decode_func:
                    output_text = decode_func(ksana_output.output_tokens[0], False)
                else:
                    output_text = str(ksana_output.output_tokens[0])

            if echo:
                output_text = prompt_text + output_text

            if prompt_tokens is None:
                prompt_tokens = self._count_tokens_accurate(prompt_text)
            completion_tokens = self._count_tokens_accurate(output_text)
            total_tokens = prompt_tokens + completion_tokens

            logprobs = None
            if request_logprobs and request_logprobs > 0:
                output_tokens = (
                    ksana_output.output_tokens[0]
                    if getattr(ksana_output, "output_tokens", None)
                    else None
                )
                logprobs = self._convert_ksana_logprobs_to_completion(
                    getattr(ksana_output, "logprobs", None),
                    token_ids=output_tokens,
                    num_output_top_logprobs=request_logprobs,
                )

            choice = CompletionResponseChoice(
                index=0,
                text=output_text,
                logprobs=logprobs,
                finish_reason=self._determine_finish_reason(ksana_output)
            )

            usage = UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens
            )

            response = CompletionResponse(
                id=request_id,
                object="text_completion",
                created=int(time.time()),
                model=model_name,
                choices=[choice],
                usage=usage,
                sglext=sglext,
            )

            return response

        except (AttributeError, TypeError, ValueError) as error:
            logger.error(f"Failed to format completion response: {error}")
            return CompletionResponse(
                id=request_id,
                object="text_completion",
                created=int(time.time()),
                model=model_name,
                choices=[CompletionResponseChoice(
                    index=0,
                    text="",
                    finish_reason="stop"
                )],
                usage=UsageInfo(prompt_tokens=0, completion_tokens=0, total_tokens=0)
            )

    def format_embedding_response(
        self,
        request_id: str,
        model_name: str,
        embeddings: List[List[float]],
        input_texts: Optional[List[str]] = None,
        encoding_format: str = "float",
        prompt_tokens: Optional[int] = None
    ) -> EmbeddingResponse:
        """格式化 Embedding 响应

        Args:
            request_id: 请求 ID
            model_name: 模型名称
            embeddings: embedding 向量列表
            input_texts: 输入文本列表（用于计算 token 数，可选）
            encoding_format: 编码格式（float 或 base64）
            prompt_tokens: 预计算的 prompt token 数（如果提供则优先使用）
        """

        try:
            data = []
            total_tokens = 0

            for i, embedding in enumerate(embeddings):
                if encoding_format == "base64":
                    embedding_data = encode_embedding_to_base64(embedding)
                else:
                    embedding_data = embedding

                data.append(EmbeddingResponseData(
                    index=i,
                    object="embedding",
                    embedding=embedding_data
                ))

            # 计算 token 数
            if prompt_tokens is not None:
                total_tokens = prompt_tokens
            elif input_texts:
                for text in input_texts:
                    total_tokens += self._count_tokens_accurate(text)

            usage = UsageInfo(
                prompt_tokens=total_tokens,
                completion_tokens=0,
                total_tokens=total_tokens
            )

            response = EmbeddingResponse(
                id=request_id,
                object="list",
                created=int(time.time()),
                model=model_name,
                data=data,
                usage=usage
            )

            return response

        except (AttributeError, TypeError, ValueError) as error:
            logger.error(f"Failed to format embedding response: {error}")
            return EmbeddingResponse(
                id=request_id,
                object="list",
                created=int(time.time()),
                model=model_name,
                data=[],
                usage=UsageInfo(prompt_tokens=0, completion_tokens=0, total_tokens=0)
            )

    def format_error_response(
        self,
        error_message: str,
        error_type: str = "internal_server_error",
        error_code: int = 500,
        param: Optional[str] = None
    ) -> Dict[str, Any]:
        """格式化错误响应"""
        return {
            "error": {
                "message": error_message,
                "type": error_type,
                "code": error_code,
                "param": param
            }
        }

    def format_streaming_error(
        self,
        error_message: str,
        error_type: str = "internal_server_error",
        error_code: int = 500
    ) -> str:
        """格式化流式错误响应"""
        error_data = self.format_error_response(error_message, error_type, error_code)
        import orjson
        return f"data: {orjson.dumps(error_data).decode()}\n\n"
