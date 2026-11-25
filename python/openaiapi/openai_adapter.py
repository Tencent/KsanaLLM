# pylint: disable=broad-except
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ref:
# https://github.com/vllm-project/vllm/blob/v0.9.1/vllm/entrypoints/openai/serving_engine.py
# ==============================================================================
"""
OpenAI API Adapter for KsanaLLM
Actually, this python module is a mixture of Configuration, Request Handling, and OpenAI API Compatibility.
"""

import os
import time
import uuid
import asyncio
import copy
from collections.abc import Sequence
from concurrent.futures.thread import ThreadPoolExecutor
from http import HTTPStatus
from typing import Dict, Optional, Union, Any, TypedDict, Annotated
from enum import Enum
from dataclasses import dataclass, field
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import Field
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException

from openaiapi.request_converter import RequestConverter
from openaiapi.encodings import ChatEncodingManager
from openaiapi.dsml_prompt_tokenizer import DsmlPromptTokenizer
from openaiapi.encoding_dsv32 import encode_messages
from openaiapi import encoding_dsv4
from openaiapi import encoding_dsv41
from openaiapi.encoding_kimi_k3 import (
    apply_kimi_k3_chat_template,
)
from openaiapi.tool_parsers import ToolParser
from openaiapi.utils import is_multimodal_messages

from openaiapi.openai_protocol import (
    ErrorResponse, UsageInfo, 
    ChatCompletionRequest, 
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    CompletionRequest,
    CompletionResponse, 
    DetokenizeRequest
)


from openaiapi.transformers_utils.chat_utils import (AnyTokenizer, MistralTokenizer,
                                                     ChatCompletionMessageParam,
                                                     ChatTemplateContentFormatOption,
                                                     ConversationMessage,
                                                     load_chat_template,
                                                     resolve_hf_chat_template,
                                                     resolve_mistral_chat_template,
                                                     apply_hf_chat_template,
                                                     apply_mistral_chat_template,
                                                     parse_chat_messages_futures,
                                                     resolve_chat_template_content_format)
from utilize.logger import get_logger
logger = get_logger(__name__)
DEFAULT_MAX_MODEL_LEN = 32768


def make_async(func, executor=None):
    import functools
    
    @functools.wraps(func)
    async def async_wrapper(*args, **kwargs):
        loop = asyncio.get_event_loop()
        if executor:
            return await loop.run_in_executor(executor, functools.partial(func, *args, **kwargs))
        else:
            return await loop.run_in_executor(None, functools.partial(func, *args, **kwargs))
    
    return async_wrapper


@dataclass
class OpenAIConfig:
    default_model_name: str = "ksana-llm"
    default_temperature: float = 1.0
    default_do_sample: bool = False
    default_top_k: int = 1
    default_top_p: float = 1.0
    default_num_beams: int = 1
    default_num_return_sequences: int = 1
    default_length_penalty: float = 1.0
    default_repetition_penalty: float = 1.0
    default_no_repeat_ngram_size: int = 0
    default_encoder_no_repeat_ngram_size: int = 0
    default_decoder_no_repeat_ngram_size: int = 0
    default_logprobs: int = 0
    default_ignore_eos: bool = False
    token_estimation_factor: float = 4.0

    tool_call_parser: Optional[str] = None
    reasoning_parser: Optional[str] = None
    enable_auto_tool_choice: bool = False
    tool_parser_plugin: Optional[str] = None
    # 默认使用 V1；只有 KSANA_ENABLE_OPENAI_V2=1 时启用 V2，在创建配置时读取。
    openai_impl: str = field(default_factory=lambda: "v2" if os.getenv("KSANA_ENABLE_OPENAI_V2") == "1" else "v1")
    chat_encoding: str = "auto"


class TextTokensPrompt(TypedDict):
    prompt: str
    prompt_token_ids: list[int]


class ErrorType(str, Enum):
    BAD_REQUEST_ERROR = "BadRequestError"
    NOT_FOUND_ERROR = "NotFoundError"
    INTERNAL_SERVER_ERROR = "InternalServerError"
    VALIDATION_ERROR = "ValidationError"


CompletionLikeRequest = Union[CompletionRequest, DetokenizeRequest]

ChatLikeRequest = Union[ChatCompletionRequest]

AnyRequest = Union[CompletionLikeRequest, ChatLikeRequest]

RequestPrompt = Union[list[int], str, TextTokensPrompt]

# 保持向后兼容的别名
ChatCompletionChoice = ChatCompletionResponseChoice
ChatCompletionUsage = UsageInfo
ChatCompletionStreamChoice = ChatCompletionResponseStreamChoice


class KsanaOpenAIServing:
    """
    Base class for OpenAI API serving in KsanaLLM.
    """
    
    def __init__(
        self,
        llm_server,
        config: Optional[OpenAIConfig] = None,
        *,
        request_logger: Optional[Any] = None,
        return_tokens_as_token_ids: bool = False,
    ):
        super().__init__()
        
        self.llm_server = llm_server
        self.config = config or OpenAIConfig()
        
        self._models = None
        self._models_initialized = False
        
        self.request_logger = request_logger
        self.return_tokens_as_token_ids = return_tokens_as_token_ids
        
        self.tokenizer = self._initialize_tokenizer()
        self._tokenizer_executor = ThreadPoolExecutor(max_workers=1)
        
        # 异步 tokenization 方法
        self._tokenize_prompt_input_async = make_async(
            self._tokenize_prompt_input, executor=self._tokenizer_executor)
        self._tokenize_prompt_input_or_inputs_async = make_async(
            self._tokenize_prompt_input_or_inputs,
            executor=self._tokenizer_executor)
        self._get_dsml_prompt_tokenizer_async = make_async(
            DsmlPromptTokenizer.get, executor=self._tokenizer_executor)
        self._encode_dsml_prompt_async = make_async(
            DsmlPromptTokenizer.encode_with_text, executor=self._tokenizer_executor)
        
        self._model_info = self._extract_model_info()

        self.use_deepseek_v32_encoding = False
        self.use_deepseek_v4_encoding = False
        self.use_deepseek_v41_encoding = False
        # Default use dsv4_0731_reasoning_effort
        self.use_dsv4_0731_reasoning_effort = os.environ.get("USE_DSV4_0731_REASONING_EFFORT", "1") != "0"
        self.use_kimi_k3_encoding = False

    def _initialize_tokenizer(self) -> Any:
        """Initialize tokenizer, avoid repeat getting tokenizer"""
        tokenizer = getattr(self.llm_server, 'tokenizer', None)
        if tokenizer is None:
            raise ValueError(
                "Tokenizer not found in llm_server. "
                "The tokenizer is required for OpenAI API compatibility. "
                "Please ensure llm_server has a valid tokenizer attribute."
            )

        return tokenizer
    
    @property
    def models(self):
        """延迟初始化模型服务"""
        if not self._models_initialized:
            from openaiapi.serving_models import KsanaOpenAIServingModels
            self._models = KsanaOpenAIServingModels(self.llm_server, self.config)
            self._models_initialized = True
        return self._models
    
    
    def _extract_model_name(
        self, 
        engine_args: Optional[Any], 
        default_model_name: str
    ) -> str:
        """Extract model name from engine_args.

        Priority:
        1. served_model_name (if explicitly set)
        2. Extracted from model_dir path
        3. default_model_name (fallback)

        Args:
            engine_args: Engine arguments containing model configuration
            default_model_name: Default model name to use if extraction fails
        
        Returns:
            Extracted model name
        """
        # 优先使用 served_model_name
        served_model_name = getattr(engine_args, 'served_model_name', None) if engine_args else None
        if served_model_name:
            return served_model_name
        
        # 从 model_dir 提取模型名称
        model_dir = getattr(engine_args, 'model_dir', None) if engine_args else None
        if model_dir:
            model_name = model_dir.rstrip('/').split('/')[-1]
            if model_name.startswith('./'):
                model_name = model_name[2:]
            return model_name
        
        return default_model_name
    
    def _get_max_model_len(self) -> int:
        engine_args = getattr(self.llm_server, 'engine_args', None)
        if engine_args is None:
            raise ValueError("llm_server.engine_args is not available")
        
        if not hasattr(engine_args, 'max_token_len'):
            raise ValueError("engine_args.max_token_len attribute is not available")
        
        # If max_token_len is None or invalid, try to get from tokenizer
        if engine_args.max_token_len is None or engine_args.max_token_len <= 0:
            if self.tokenizer is not None:
                model_max_length = getattr(self.tokenizer, 'model_max_length', None)
                if model_max_length is not None and model_max_length > 0:
                    # If max_token_len in config_file is invalid, Use model_max_length from tokenizer_config.json
                    logger.info(f"Using model_max_length from tokenizer: {model_max_length}")
                    return model_max_length

            # If both engine_args.max_token_len and tokenizer are unavailable, use default value
            logger.warning(f"Both engine_args.max_token_len and tokenizer.model_max_length are unavailable, "
                          f"using default max_token_len: {DEFAULT_MAX_MODEL_LEN}")
            return DEFAULT_MAX_MODEL_LEN

        return engine_args.max_token_len
    
    def _extract_model_info(self) -> Dict[str, Any]:
        """Extract model information from the llm_server.
        
        Attempts to extract model name from engine_args.
        Falls back to _get_default_model_info() on failure.
        
        Returns:
            Dict containing OpenAI-compatible model metadata info.
        
        """
        try:
            engine_args = getattr(self.llm_server, 'engine_args', None)
            model_name = self._extract_model_name(engine_args, self.config.default_model_name)
            
            return {
                "id": model_name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "ksana-llm",
                "permission": [
                    {
                        "id": f"modelperm-{uuid.uuid4().hex[:8]}",
                        "object": "model_permission",
                        "created": int(time.time()),
                        "allow_create_engine": False,
                        "allow_sampling": True,
                        "allow_logprobs": True,
                        "allow_search_indices": False,
                        "allow_view": True,
                        "allow_fine_tuning": False,
                        "organization": "*",
                        "group": None,
                        "is_blocking": False,
                    }
                ],
                "root": model_name,
                "parent": None,
            }
        except (AttributeError, TypeError, ValueError) as e:
            logger.warning(f"Failed to extract model info: {e}")
            return self._get_default_model_info()
    
    def _get_default_model_info(self) -> Dict[str, Any]:
        """Get default model information when extraction fails."""
        return {
            "id": self.config.default_model_name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "ksana-llm",
            "permission": [ 
                {
                    "id": f"modelperm-{uuid.uuid4().hex[:8]}",
                    "object": "model_permission", 
                    "created": int(time.time()),
                    "allow_create_engine": False,
                    "allow_sampling": True,
                    "allow_logprobs": True,
                    "allow_search_indices": False,
                    "allow_view": True,
                    "allow_fine_tuning": False,
                    "organization": "*",
                    "group": None,
                    "is_blocking": False,
                }
            ],
            "root": self.config.default_model_name,
            "parent": None,
        }

    
    def create_error_response(
        self,
        message: str,
        err_type: str = ErrorType.BAD_REQUEST_ERROR,
        status_code: HTTPStatus = HTTPStatus.BAD_REQUEST
    ) -> JSONResponse:
        return _make_openai_error_json(message, err_type, status_code.value)
    
    def create_streaming_error_response(
        self,
        message: str,
        err_type: str = ErrorType.BAD_REQUEST_ERROR,
        status_code: HTTPStatus = HTTPStatus.BAD_REQUEST
    ) -> str:
        converter = RequestConverter()
        return converter.format_streaming_error(
            error_message=message,
            error_type=err_type,
            error_code=status_code.value
        )
    
    async def _check_model(self, request: AnyRequest) -> Optional[Union[JSONResponse, ErrorResponse]]:
        if not request.model:
            return None
        
        if self._is_model_supported(request.model):
            return None
        
        # if model is not exist, return error response
        return self.create_error_response(
            message=f"The model `{request.model}` does not exist.",
            err_type="NotFoundError",
            status_code=HTTPStatus.NOT_FOUND
        )

    # check if model is supported.    
    def _is_model_supported(self, model_name: Optional[str]) -> bool:
        if not model_name:
            return True
        return self.models.is_base_model(model_name)
    
    def _get_model_name(self, model_name: Optional[str] = None) -> str:
        if not model_name or model_name == self.config.default_model_name:
            return self._model_info["id"]
        return model_name

    def _get_trace_context(self, request: Request) -> Optional[Dict[str, str]]:
        try:
            return self.llm_server.get_trace_context(request)
        except (AttributeError, TypeError) as e:
            logger.debug(f"Failed to get trace context: {e}")
            return None
    
    def _validate_input(
        self,
        request: AnyRequest,
        input_ids: list[int],
        input_text: str
    ) -> TextTokensPrompt:
        self.max_model_len = self._get_max_model_len()
        token_num = len(input_ids)
        
        if hasattr(request, '__class__') and 'Embedding' in request.__class__.__name__:
            if token_num > self.max_model_len:
                raise ValueError(
                    f"This model's maximum context length is "
                    f"{self.max_model_len} tokens. However, you requested "
                    f"{token_num} tokens in the input for embedding generation. "
                    f"Please reduce the length of the input."
                )
            return TextTokensPrompt(prompt=input_text, prompt_token_ids=input_ids)
        
        
        # 对于 chat completion 请求
        if isinstance(request, ChatCompletionRequest):
            max_tokens = getattr(request, 'max_new_tokens', None)
        else:
            max_tokens = getattr(request, 'max_tokens', None)
        
        if max_tokens is None:
            if token_num > self.max_model_len:
                raise ValueError(
                    f"This model's maximum context length is "
                    f"{self.max_model_len} tokens. However, you requested "
                    f"{token_num} tokens in the messages. "
                    f"Please reduce the length of the messages."
                )
        elif token_num + max_tokens > self.max_model_len:
            raise ValueError(
                f"This model's maximum context length is "
                f"{self.max_model_len} tokens. However, you requested "
                f"{max_tokens + token_num} tokens "
                f"({token_num} in the messages, "
                f"{max_tokens} in the completion). "
                f"Please reduce the length of the messages or completion."
            )
        
        return TextTokensPrompt(prompt=input_text, prompt_token_ids=input_ids)
    
    def _normalize_prompt_text_to_input(
        self,
        request: AnyRequest,
        tokenizer: Any,
        prompt: str,
        truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]],
        add_special_tokens: bool,
    ) -> TextTokensPrompt:
        
        """将文本 prompt 标准化为输入格式"""

        if truncate_prompt_tokens is None:
            try:
                if hasattr(tokenizer, 'encode'):
                    encoded = tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
                elif hasattr(tokenizer, '__call__'):
                    encoded = tokenizer(prompt, add_special_tokens=add_special_tokens)
                    if hasattr(encoded, 'input_ids'):
                        encoded = encoded.input_ids
                else:
                    encoded = list(prompt.encode('utf-8'))
            except (AttributeError, TypeError, RuntimeError) as e:
                logger.warning(f"Tokenization failed: {e}, using character-level fallback")
                encoded = list(prompt.encode('utf-8'))
        else:
            try:
                if hasattr(tokenizer, 'encode'):
                    encoded = tokenizer.encode(
                        prompt,
                        add_special_tokens=add_special_tokens,
                        max_length=truncate_prompt_tokens,
                        truncation=True
                    )
                elif hasattr(tokenizer, '__call__'):
                    encoded = tokenizer(
                        prompt,
                        add_special_tokens=add_special_tokens,
                        truncation=True,
                        max_length=truncate_prompt_tokens
                    )
                    if hasattr(encoded, 'input_ids'):
                        encoded = encoded.input_ids
                else:
                    encoded = list(prompt.encode('utf-8'))[:truncate_prompt_tokens]
            except (AttributeError, TypeError, RuntimeError) as e:
                logger.warning(f"Tokenization with truncation failed: {e}")
                encoded = list(prompt.encode('utf-8'))[:truncate_prompt_tokens or 1024]
        
        input_ids = encoded if isinstance(encoded, list) else encoded.tolist()
        input_text = prompt
        
        return self._validate_input(request, input_ids, input_text)
    
    # normalize prompt tokens to input format
    def _normalize_prompt_tokens_to_input(
        self,
        request: AnyRequest,
        tokenizer: Any,
        prompt_ids: list[int],
        truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]],
    ) -> TextTokensPrompt:
        if truncate_prompt_tokens is None:
            input_ids = prompt_ids
        else:
            input_ids = prompt_ids[-truncate_prompt_tokens:]
        
        try:
            if hasattr(tokenizer, 'decode'):
                input_text = tokenizer.decode(input_ids)
            else:
                # 简单的字符级别解码作为后备
                input_text = bytes(input_ids).decode('utf-8', errors='ignore')
        except (AttributeError, TypeError, UnicodeDecodeError) as e:
            logger.warning(f"Detokenization failed: {e}")
            input_text = str(input_ids)
        
        return self._validate_input(request, input_ids, input_text)
    
    # Tokenize single prompt input
    def _tokenize_prompt_input(
        self,
        request: AnyRequest,
        tokenizer: Any,
        prompt_input: Union[str, list[int]],
        truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]] = None,
        add_special_tokens: bool = True,
    ) -> TextTokensPrompt:
        if isinstance(prompt_input, str):
            return self._normalize_prompt_text_to_input(
                request,
                tokenizer,
                prompt=prompt_input,
                truncate_prompt_tokens=truncate_prompt_tokens,
                add_special_tokens=add_special_tokens,
            )
        else:
            return self._normalize_prompt_tokens_to_input(
                request,
                tokenizer,
                prompt_ids=prompt_input,
                truncate_prompt_tokens=truncate_prompt_tokens,
            )
    
    def _tokenize_prompt_input_or_inputs(
        self,
        request: AnyRequest,
        tokenizer: Any,
        input_or_inputs: Union[str, list[str], list[int], list[list[int]]],
        truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]] = None,
        add_special_tokens: bool = True,
    ) -> list[TextTokensPrompt]:
        if isinstance(input_or_inputs, str):
            return [self._tokenize_prompt_input(
                request, tokenizer, input_or_inputs,
                truncate_prompt_tokens, add_special_tokens
            )]
        
        # Handle Single Token List
        if isinstance(input_or_inputs, list) and len(input_or_inputs) > 0:
            if isinstance(input_or_inputs[0], int):
                return [self._tokenize_prompt_input(
                    request, tokenizer, input_or_inputs,
                    truncate_prompt_tokens, add_special_tokens
                )]
        
        # Handle Multi Token List
        results = []
        for input_item in input_or_inputs:
            result = self._tokenize_prompt_input(
                request, tokenizer, input_item,
                truncate_prompt_tokens, add_special_tokens
            )
            results.append(result)
        
        return results
    
    async def _get_trace_headers(self, headers: Headers) -> Optional[Dict[str, str]]:
        trace_headers = {}
        for key, value in headers.items():
            if key.lower().startswith('x-trace-') or key.lower() in ['x-request-id', 'traceparent']:
                trace_headers[key] = value
        
        return trace_headers if trace_headers else None
    
    @staticmethod
    def _base_request_id(raw_request: Optional[Request], default: Optional[str] = None) -> Optional[str]:
        # Get Request id
        if default is None:
            default = f"req-{uuid.uuid4().hex}"
        
        if raw_request is None:
            return default
        
        return raw_request.headers.get("X-Request-Id", default)
    
    def _log_inputs(
        self,
        request_id: str,
        inputs: RequestPrompt,
        params: Optional[Any],
    ) -> None:
        if self.request_logger is None:
            return
        
        try:
            if isinstance(inputs, str):
                prompt = inputs
                prompt_token_ids = None
            elif isinstance(inputs, list):
                prompt = None
                prompt_token_ids = inputs
            else:
                prompt = inputs.get("prompt")
                prompt_token_ids = inputs.get("prompt_token_ids")
            
            logger.debug(f"Request {request_id}: prompt_len={len(prompt) if prompt else 0}, "
                        f"token_len={len(prompt_token_ids) if prompt_token_ids else 0}")
        except (AttributeError, KeyError, TypeError) as e:
            logger.warning(f"Failed to log inputs: {e}")
    
    @staticmethod
    def _get_decoded_token(logprob: Any,
                           token_id: int,
                           tokenizer: AnyTokenizer,
                           return_as_token_id: bool = False) -> str:
        if return_as_token_id:
            return f"token_id:{token_id}"

        if hasattr(logprob, 'decoded_token') and logprob.decoded_token is not None:
            return logprob.decoded_token
        
        try:
            return tokenizer.decode(token_id)
        except (AttributeError, TypeError, UnicodeDecodeError):
            return f"<token_id:{token_id}>"

    def maybe_serialize_tool_calls(self, messages: list[ChatCompletionMessageParam]):
        for i, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                continue
            tool_calls_validator = tool_calls if tool_calls is not None else ().__iter__()
            validated_tool_calls = []
            while True:
                try:
                    tool_call = next(tool_calls_validator)  # type: ignore
                    validated_tool_calls.append(tool_call)
                except StopIteration:
                    break
            messages[i]["tool_calls"] = validated_tool_calls

    async def _preprocess_completion(
        self,
        request: CompletionLikeRequest,
        tokenizer: AnyTokenizer,
        input_or_inputs: Union[str, list[str], list[int], list[list[int]]],
        truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]] = None,
        add_special_tokens: bool = True,
    ) -> tuple[list[TextTokensPrompt], list[Any]]:
        # preprocess completion request
        request_prompts = await self._tokenize_prompt_input_or_inputs_async(
            request,
            tokenizer,
            input_or_inputs,
            truncate_prompt_tokens=truncate_prompt_tokens,
            add_special_tokens=add_special_tokens,
        )

        engine_prompts = []
        for request_prompt in request_prompts:
            engine_prompt = {
                "prompt_token_ids": request_prompt["prompt_token_ids"]
            }
            engine_prompts.append(engine_prompt)

        return request_prompts, engine_prompts
    
    # preprocess_chat_Completions_request
    async def _preprocess_chat(
        self,
        request: ChatLikeRequest,
        tokenizer: AnyTokenizer,
        messages: list[ChatCompletionMessageParam],
        chat_template: Optional[str],
        chat_template_content_format: ChatTemplateContentFormatOption,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        tool_dicts: Optional[list[dict[str, Any]]] = None,
        documents: Optional[list[dict[str, str]]] = None,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
        tool_parser: Optional[type[ToolParser]] = None,
        truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]] = None,
        add_special_tokens: bool = False,
    ) -> tuple[list[ConversationMessage], Sequence[RequestPrompt], list[Any]]:
        # Check if messages is empty
        if not messages:
            raise ValueError("Messages cannot be empty. At least one message is required.")
        
        model_config = self.llm_server.engine_args

        # Other multimodal models delegate the complete request to their plugin. DeepSeek-V4.1
        # uses the same encoding path for text and vision requests; its plugin only expands the
        # already-tokenized image placeholders and computes visual embeddings.
        if is_multimodal_messages(messages) and not self.use_deepseek_v41_encoding:
            # Check if model supports multimodal by verifying plugin is loaded
            has_multimodal_plugin = (
                hasattr(self.llm_server, 'model')
                and hasattr(self.llm_server.model, '_ksana_plugin')
                and self.llm_server.model._ksana_plugin._ksana_plugin is not None
            )
            if not has_multimodal_plugin:
                raise ValueError(
                    "Multimodal content (image_url/video_url/audio_url) is not supported "
                    "by this model. Please use a multimodal model or remove multimodal content "
                    "from the request."
                )
            logger.debug("Detected multimodal request, skipping chat template processing")
            engine_prompt = {
                "prompt_token_ids": [],
                "multi_modal_data": [],
            }
            if getattr(model_config, "model_type", None) == "kimi_k25":
                resolved_content_format = resolve_chat_template_content_format(
                    chat_template, tool_dicts, chat_template_content_format, tokenizer,
                    trust_remote_code=getattr(model_config, "trust_remote_code", True),
                )
                # Keep media parts for the plugin's extractor, and normalize text/tool
                # history through the same parser used by the text path.
                self.maybe_serialize_tool_calls(messages)
                conversation = []
                for message in copy.deepcopy(messages):
                    if is_multimodal_messages([message]):
                        conversation.append(message)
                    else:
                        normalized, _ = parse_chat_messages_futures(
                            [message], model_config, tokenizer, content_format=resolved_content_format,
                        )
                        conversation.extend(normalized)
                additional_params = getattr(request, "additional_params", None)
                if additional_params is not None:
                    engine_prompt["additional_params"] = additional_params
                template_kwargs = dict(
                    chat_template=chat_template,
                    add_generation_prompt=add_generation_prompt,
                    continue_final_message=continue_final_message,
                    tools=tool_dicts,
                    documents=documents,
                )
                template_kwargs.update(chat_template_kwargs or {})
                if request.reasoning_effort is not None:
                    template_kwargs["reasoning_effort"] = request.reasoning_effort
                # Kimi renders the normalized media messages in its plugin. Carry the
                # same resolved options as the text path, keeping tokenization separate
                # from Jinja variables until media expansion is complete.
                engine_prompt["chat_template_options"] = {
                    "template_kwargs": template_kwargs,
                    "add_special_tokens": add_special_tokens,
                    "truncate_prompt_tokens": truncate_prompt_tokens,
                    "max_model_len": self._get_max_model_len(),
                    "max_tokens": (
                        getattr(request, "max_tokens", None)
                        or getattr(request, "max_completion_tokens", None)
                    ),
                    "trust_remote_code": getattr(model_config, "trust_remote_code", True),
                }
                return conversation, [], [engine_prompt]
            return messages, [], [engine_prompt]

        if (self.use_deepseek_v32_encoding or self.use_deepseek_v4_encoding
                or self.use_deepseek_v41_encoding):
            self.maybe_serialize_tool_calls(messages)
            conversation = messages

            # dsv4/dsv32 are text-only and consume string content; flatten
            # OpenAI parts-list content here so the encoder sees a plain string.
            # DeepSeek-V4.1 consumes the parts list itself (image blocks become
            # placeholders), so it must be left untouched.
            if not self.use_deepseek_v41_encoding:
                for i, msg in enumerate(conversation):
                    if isinstance(msg.get("content"), list):
                        text_parts = []
                        for chunk in msg["content"]:
                            if isinstance(chunk, dict) and chunk.get("type") == "text":
                                text_parts.append(chunk.get("text", ""))
                        # V4 joins text parts like deepseek-recipe (and the V4.1 encoder); V3.2 keeps spaces.
                        separator = "\n\n" if self.use_deepseek_v4_encoding else " "
                        conversation[i]["content"] = separator.join(text_parts)

            for msg in conversation:
                if msg.get("content") is None:
                    msg["content"] = ""

            mm_data_future = None
        elif self.use_kimi_k3_encoding:
            self.maybe_serialize_tool_calls(messages)
            conversation = [dict(message) for message in messages]
            for i, msg in enumerate(conversation):
                if isinstance(msg.get("content"), list):
                    text_parts = []
                    for chunk in msg["content"]:
                        if not isinstance(chunk, dict):
                            continue
                        part_type = chunk.get("type")
                        if part_type == "text":
                            text_parts.append(chunk.get("text", ""))
                        else:
                            raise ValueError(
                                "Kimi-K3 OpenAI chat currently supports text input only; "
                                f"got {part_type!r}"
                            )
                    conversation[i]["content"] = (
                        "\n".join(part for part in text_parts if part)
                    )
            for msg in conversation:
                if msg.get("content") is None:
                    msg["content"] = ""
            mm_data_future = None
        else:
            resolved_content_format = resolve_chat_template_content_format(
                chat_template,
                tool_dicts,
                chat_template_content_format,
                tokenizer,
                trust_remote_code=getattr(model_config, 'trust_remote_code', True),
            )

            conversation, mm_data_future = parse_chat_messages_futures(
                messages,
                model_config,
                tokenizer,
                content_format=resolved_content_format,
            )

            mm_data_future = None

        _chat_template_kwargs: dict[str, Any] = dict(
            chat_template=chat_template,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
            tools=tool_dicts,
            documents=documents,
        )
        _chat_template_kwargs.update(chat_template_kwargs or {})

        # Pass reasoning_effort to chat template for models that support it (e.g. Qwen3, GLM).
        # deepseek_v32/deepseek_v4 branches don't use _chat_template_kwargs and handle it separately.
        reasoning_effort = getattr(request, "reasoning_effort", None)
        if reasoning_effort is not None:
            _chat_template_kwargs["reasoning_effort"] = reasoning_effort

        request_prompt: Union[str, list[int]]
        # DeepSeek DSML prompts: request text is plain text, only the template's markers are special tokens.
        dsml = self.use_deepseek_v32_encoding or self.use_deepseek_v4_encoding or self.use_deepseek_v41_encoding
        dsml_tokenizer = await self._get_dsml_prompt_tokenizer_async(tokenizer) if dsml else None
        escape = dsml_tokenizer.escape if dsml_tokenizer is not None else (lambda value: value)

        if self.use_kimi_k3_encoding:
            request.skip_special_tokens = False
            request.spaces_between_special_tokens = False
            request_prompt = apply_kimi_k3_chat_template(
                tokenizer,
                conversation,
                tools=tool_dicts,
                tool_choice=request.tool_choice,
                response_format=request.response_format,
                reasoning_effort=request.reasoning_effort,
                chat_template_kwargs=chat_template_kwargs,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
            )
        elif isinstance(tokenizer, MistralTokenizer):
            request_prompt = apply_mistral_chat_template(
                tokenizer,
                messages=messages,
                **_chat_template_kwargs,
            )
        elif self.use_deepseek_v32_encoding:
            # Detailed explanation:
            # https://api-docs.deepseek.com/zh-cn/guides/thinking_mode
            if request.chat_template_kwargs and request.chat_template_kwargs.get(
                "thinking"
            ):
                thinking_mode = "thinking"
            else:
                thinking_mode = "chat"

            if conversation[0]["role"] != "system":
                conversation.insert(
                    0, {"role": "system", "content": "You are a helpful Assistant."}
                )
            if tool_dicts:
                conversation[0]["tools"] = tool_dicts
            request_prompt = encode_messages(
                escape(conversation), thinking_mode=thinking_mode, drop_thinking=False
            )
        elif self.use_deepseek_v4_encoding:
            # DeepSeek-V4 encoding with thinking mode, reasoning effort, and task support
            thinking_requested = (request.chat_template_kwargs or {}).get("thinking", False)
            thinking_mode = "thinking" if thinking_requested else "chat"

            if conversation[0]["role"] != "system":
                # insert an empty system prompt to help render tool system prompt
                conversation.insert(0, {"role": "system", "content": ""})
            # As deepseek-recipe: no tools for tool_choice=none; each tool as the client sent it, in OpenAI
            # field order (a model_dump would reorder the keys and add defaults such as strict=false).
            if request.tools and getattr(request, "tool_choice", None) != "none":
                conversation[0]["tools"] = [encoding_dsv41.tool_payload_for_encoding(tool) for tool in request.tools]
            response_format = encoding_dsv41.response_format_payload(getattr(request, "response_format", None))
            if response_format is not None:
                conversation[0]["response_format"] = response_format

            valid_efforts = (
                ("low", "high", "max")
                if self.use_dsv4_0731_reasoning_effort
                else ("high", "max")
            )
            logger.debug(f"dsv4 valid_efforts: {valid_efforts}")
            # V4 reasoning effort: only accepts "max" / "high" / None
            # V4 0731 reasoning effort: accepts "max" / "high" / "low" / None
            reasoning_effort = getattr(request, "reasoning_effort", None)
            v4_reasoning_effort = (
                reasoning_effort if reasoning_effort in valid_efforts else None
            )

            # V4 task support
            task = getattr(request, "task", None)
            if task is not None:
                encoding_dsv4.attach_task_to_last_user_message(conversation, task)

            request_prompt = encoding_dsv4.encode_messages(
                escape(conversation),
                thinking_mode=thinking_mode,
                reasoning_effort=v4_reasoning_effort,
                use_three_tier_reasoning_effort=self.use_dsv4_0731_reasoning_effort,
            )
        elif self.use_deepseek_v41_encoding:
            # DeepSeek-V4.1 encoding with thinking mode, numeric reasoning effort,
            # mid-conversation system messages, and task support.
            thinking_requested = (request.chat_template_kwargs or {}).get("thinking", False)
            thinking_mode = "thinking" if thinking_requested else "chat"

            # An empty system message hosts the request tools. Unlike V4, the V4.1
            # encoder renders a <｜System｜> token even for empty content, so one is
            # only inserted when tools actually need the host.
            tools = getattr(request, "tools", None)
            tool_choice = getattr(request, "tool_choice", None)
            if tool_choice == "none":
                tools = None
            # Rendered as deepseek-recipe does: the schema itself, or {"type": "json_object"}.
            response_format = encoding_dsv41.response_format_payload(getattr(request, "response_format", None))
            needs_system_host = bool(tools) or response_format is not None
            if conversation[0]["role"] not in ("system", "developer") and needs_system_host:
                conversation.insert(0, {"role": "system", "content": ""})
            if tools:
                # Render only what the client sent, in OpenAI field order: the
                # encoder copies these dicts verbatim into the system prompt.
                conversation[0]["tools"] = [
                    encoding_dsv41.tool_payload_for_encoding(tool) for tool in tools
                ]
            if response_format is not None:
                conversation[0]["response_format"] = response_format

            # V4.1 takes "low" / "high" / "max" or an integer budget in [1, 100].
            reasoning_effort = getattr(request, "reasoning_effort", None)
            v41_reasoning_effort = encoding_dsv41.resolve_reasoning_effort(
                reasoning_effort
            )
            if v41_reasoning_effort is None and reasoning_effort is not None:
                logger.warning(
                    "DeepSeek-V4.1 does not support reasoning_effort=%r; using the "
                    "default %r (low/high/max or an integer budget in [1, 100])",
                    reasoning_effort,
                    encoding_dsv41.DEFAULT_REASONING_EFFORT,
                )

            # V4.1 task support
            task = getattr(request, "task", None)
            if task is not None:
                encoding_dsv41.attach_task_to_last_user_message(conversation, task)

            has_images = is_multimodal_messages(conversation)
            encoded = encoding_dsv41.encode_messages(
                escape(conversation),
                thinking_mode=thinking_mode,
                reasoning_effort=v41_reasoning_effort,
                return_multi_modal_data=has_images,
            )
            if has_images:
                request_prompt, multimodal_data = encoded
                mm_data_future = multimodal_data
            else:
                request_prompt = encoded
        else:
            request_prompt = apply_hf_chat_template(
                tokenizer,
                trust_remote_code=getattr(model_config, 'trust_remote_code', True),
                conversation=conversation,
                **_chat_template_kwargs,
            )
        dsml_prompt_ids = None
        if dsml_tokenizer is not None and isinstance(request_prompt, str):
            dsml_prompt_ids, request_prompt = await self._encode_dsml_prompt_async(dsml_tokenizer, request_prompt)
        if(getattr(request, 'debug_mode', False)):
            logger.info(f"original messages: {messages}")
            logger.info(f"apply hf chat template Prompt text: {request_prompt}")

        # Standard processors return an awaitable; DeepSeek-V4.1 already normalizes image
        # records synchronously in encoding_dsv41 so the plugin can consume them directly.
        if mm_data_future is None:
            mm_data = []
        elif hasattr(mm_data_future, "__await__"):
            mm_data = await mm_data_future
        else:
            mm_data = mm_data_future

        # tool parsing is done only if a tool_parser has been set and if
        # tool_choice is not "none" (if tool_choice is "none" but a tool_parser
        # is set, we want to prevent parsing a tool_call hallucinated by the LLM
        should_parse_tools = tool_parser is not None and (hasattr(
            request, "tool_choice") and request.tool_choice != "none")

        if should_parse_tools:
            if not isinstance(request, ChatCompletionRequest):
                msg = "Tool usage is only supported for Chat Completions API"
                raise NotImplementedError(msg)
            
            if callable(tool_parser):
                tool_parser_instance = tool_parser()
            else:
                tool_parser_instance = tool_parser
            
            request = tool_parser_instance.adjust_request(request=request)


        if dsml_prompt_ids is not None:
            if truncate_prompt_tokens is not None:   # as tokenizer.encode(truncation=True, max_length=...)
                dsml_prompt_ids = (dsml_prompt_ids[:truncate_prompt_tokens] if tokenizer.truncation_side == "right"
                                   else dsml_prompt_ids[-truncate_prompt_tokens:])
            prompt_inputs = self._validate_input(request, dsml_prompt_ids, request_prompt)
        elif isinstance(request_prompt, str):
            prompt_inputs = await self._tokenize_prompt_input_async(
                request,
                tokenizer,
                request_prompt,
                truncate_prompt_tokens=truncate_prompt_tokens,
                add_special_tokens=add_special_tokens,
            )
        else:
            # For MistralTokenizer
            from utilize.utils import is_list_of
            assert is_list_of(request_prompt, int), (
                "Prompt has to be either a string or a list of token ids")
            prompt_inputs = self._normalize_prompt_tokens_to_input(
                request, tokenizer, request_prompt, truncate_prompt_tokens)

        # create engine prompts
        engine_prompt = {
            "prompt_token_ids": prompt_inputs["prompt_token_ids"]
        }
        if mm_data is not None:
            engine_prompt["multi_modal_data"] = mm_data
        if hasattr(request, 'mm_processor_kwargs') and request.mm_processor_kwargs is not None:
            engine_prompt["mm_processor_kwargs"] = request.mm_processor_kwargs

        return conversation, [request_prompt], [engine_prompt]


def create_chat_encoding(tokenizer, model_config, config: OpenAIConfig, chat_template: Optional[str] = None):
    """Build the v2 ``ChatEncoding`` from the OpenAI configuration."""
    return ChatEncodingManager.create(
        tokenizer, model_config, chat_encoding=config.chat_encoding, reasoning_parser=config.reasoning_parser,
        tool_call_parser=config.tool_call_parser, enable_auto_tool_choice=config.enable_auto_tool_choice,
        chat_template=chat_template)


class OpenAIAdapter:
#OpenAI Adapter - contain all OpenAI compatible APIs.
    
    def __init__(self,
                 llm_server,
                 config: Optional[OpenAIConfig] = None,
                 *,
                 chat_template: Optional[str] = None,
                 chat_template_content_format: Optional[ChatTemplateContentFormatOption] = None):
        self.llm_server = llm_server
        self.config = config or OpenAIConfig()
        
        # Delay Import
        from openaiapi.serving_chat import KsanaOpenAIServingChat
        from openaiapi.serving_completion import KsanaOpenAIServingCompletion
        from openaiapi.serving_embedding import KsanaOpenAIServingEmbedding
        from openaiapi.serving_models import KsanaOpenAIServingModels
        
        if self.config.openai_impl == "v2":
            from openaiapi.serving_chat_v2 import KsanaOpenAIServingChatV2
            encoding = getattr(llm_server, "chat_encoding", None) or create_chat_encoding(
                llm_server.tokenizer, getattr(llm_server, "engine_args", None), self.config, chat_template)
            self.chat_serving = KsanaOpenAIServingChatV2(
                llm_server, self.config, encoding, chat_template=chat_template,
                chat_template_content_format=chat_template_content_format)
        else:
            self.chat_serving = KsanaOpenAIServingChat(
                llm_server,
                self.config,
                chat_template=chat_template,
                chat_template_content_format=chat_template_content_format
            )
        self.completion_serving = KsanaOpenAIServingCompletion(llm_server, self.config)
        self.embedding_serving = KsanaOpenAIServingEmbedding(llm_server, self.config)
        self.models_serving = KsanaOpenAIServingModels(llm_server, self.config)
    
    # ===== Basic APIs =====
    
    async def chat_completions(
        self,
        request: ChatCompletionRequest,
        http_request: Request
    ) -> Union[JSONResponse, StreamingResponse]:
        """处理Chat Completions请求"""
        result = await self.chat_serving.create_chat_completion(request, http_request)
        
        if isinstance(result, ChatCompletionResponse):
            return JSONResponse(content=result.model_dump(exclude_none=True))
        elif hasattr(result, '__aiter__'):  # AsyncGenerator
            return StreamingResponse(
                result,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                }
            )
        else:
            return result 
    
    async def completions(self, request: Request) -> Union[JSONResponse, StreamingResponse]:
        """处理Legacy Completions API请求"""
        result = await self.completion_serving.create_completion(request)
        
        if isinstance(result, CompletionResponse):
            return JSONResponse(content=result.model_dump(exclude_none=True))
        elif hasattr(result, '__aiter__'):  # AsyncGenerator
            return StreamingResponse(
                result,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                }
            )
        else:
            return result  # JSONResponse (error)
    
    async def embeddings(self, request: Request) -> JSONResponse:
    #TODO(ethanyczeng): Embedding API support
        return await self.embedding_serving.create_embedding(request)
    
    def list_models(self) -> JSONResponse:
        return self.models_serving.list_models()
    
    def get_model(self, model_id: str) -> JSONResponse:
        return self.models_serving.get_model(model_id)
    
    def delete_model(self, model_id: str) -> JSONResponse:
        return self.models_serving.delete_model(model_id)
    


_http_error_type_map = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    422: "invalid_request_error",
    429: "rate_limit_error",
}


def _make_openai_error_json(message: str, error_type: str = "internal_server_error",
                            status_code: int = 500) -> JSONResponse:
    content = {
        "error": {
            "message": message,
            "type": error_type,
            "code": status_code,
            "param": None,
        }
    }
    return JSONResponse(content=content, status_code=status_code)


def register_all_routes(app, adapter: OpenAIAdapter):

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(_req: Request, exc: RequestValidationError):
        detail_parts = []
        for err in exc.errors():
            loc = " -> ".join(str(x) for x in err.get("loc", []))
            detail_parts.append(f"{loc}: {err.get('msg', '')}")
        message = "; ".join(detail_parts) if detail_parts else str(exc)
        return _make_openai_error_json(message, "invalid_request_error", 400)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error_handler(_req: Request, exc: StarletteHTTPException):
        detail = exc.detail
        if isinstance(detail, dict):
            message = detail.get("message", str(detail))
        elif isinstance(detail, list):
            message = "; ".join(str(d) for d in detail)
        else:
            message = str(detail)
        error_type = _http_error_type_map.get(
            exc.status_code,
            "invalid_request_error" if exc.status_code < 500 else "internal_server_error",
        )
        return _make_openai_error_json(message, error_type, exc.status_code)

    @app.exception_handler(Exception)  # pylint: disable=broad-except
    async def _generic_error_handler(_req: Request, exc: Exception):
        # Engine errors carry a RetCode in error_code. RET_INVALID_ARGUMENT (2000) means bad
        # client input (e.g. an image URL returning 404), so answer 400 with the concrete
        # failure message instead of hiding it behind a generic 500.
        from ksana_encoder.status import RET_INVALID_ARGUMENT

        if getattr(exc, "error_code", None) == RET_INVALID_ARGUMENT:
            return _make_openai_error_json(str(exc), "invalid_request_error", 400)
        logger.exception("Unhandled exception in request")
        return _make_openai_error_json("Internal server error", "internal_server_error", 500)

    @app.post("/v1/chat/completions")
    async def _chat_completions(request: ChatCompletionRequest, http_request: Request):
        return await adapter.chat_completions(request, http_request)

    @app.post("/v1/completions")
    async def _completions(request: Request):
        return await adapter.completions(request)

    @app.get("/models")
    async def _list_models():
        return adapter.list_models()

    @app.get("/models/{model_id}")
    async def _get_model(model_id: str):
        return adapter.get_model(model_id)

    @app.post("/v1/embeddings")
    async def _create_embeddings(request: Request):
        return await adapter.embeddings(request)


def add_openai_routes(llm_server,
                     config: Optional[OpenAIConfig] = None,
                     *,
                     chat_template: Optional[str] = None,
                     chat_template_content_format: Optional[ChatTemplateContentFormatOption] = None):

    resolved_chat_template = load_chat_template(chat_template)
    if resolved_chat_template is not None:
        # Get the tokenizer to check official template
        tokenizer = getattr(llm_server, 'tokenizer', None)

        if isinstance(tokenizer, MistralTokenizer):
            # The warning is logged in resolve_mistral_chat_template.
            resolved_chat_template = resolve_mistral_chat_template(
                chat_template=resolved_chat_template)
        else:
            hf_chat_template = resolve_hf_chat_template(
                tokenizer=tokenizer,
                chat_template=None,
                tools=None,
                trust_remote_code=True,
            )

            if hf_chat_template != resolved_chat_template:
                logger.warning(
                    "Using supplied chat template: %s\n"
                    "It is different from official chat template. "
                    "This discrepancy may lead to performance degradation.",
                    resolved_chat_template)
    
    adapter = OpenAIAdapter(
        llm_server,
        config,
        chat_template=resolved_chat_template,
        chat_template_content_format=chat_template_content_format
    )
    
    register_all_routes(llm_server.app, adapter)
    
    return adapter
