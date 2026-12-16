# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ==============================================================================
# Adapted from vLLM / SGLang projects
# ==============================================================================
"""OpenAI Chat Completions API服务实现"""

import asyncio
import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import nullcontext
from functools import partial
from http import HTTPStatus
from typing import Annotated, Any, AsyncGenerator, Dict, Final, List, Optional, Tuple, Union

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import Field, TypeAdapter

from openaiapi.chat_encoding import resolve_chat_encoding_spec
from openaiapi.chat_encoding.chat_encoding_adapters import (
    ChatEncodingAdapterContext,
    ChatOutputHooks,
    adapter_matches_spec,
    build_chat_encoding_adapter,
    has_chat_encoding_adapter,
)
from openaiapi.engine_output import (
    EngineError,
    EngineOutputStream,
    IncrementalDetokenizer,
    determine_finish_reason,
    extract_matched_stop,
    trim_trailing_stop_token,
)
from openaiapi.environ import envs
from openaiapi.function_call.function_call_parser import FunctionCallParser
from openaiapi.function_call.json_array_parser import JsonArrayParser
from openaiapi.function_call.parser_names import resolve_tool_call_parser_name
from openaiapi.function_call.utils import validate_tool_parameters_schema
from openaiapi.parser.hunyuan_reasoning import maybe_normalize_hunyuan_reasoning_effort
from openaiapi.parser.jinja_template_utils import (
    detect_jinja_template_content_format,
    jinja_template_may_reorder_tool_results,
)
from openaiapi.openai_adapter import (
    ChatLikeRequest,
    ErrorType,
    KsanaOpenAIServing,
    OpenAIConfig,
    RequestPrompt,
)
from openaiapi.openai_protocol import (
    ChatCompletionMessageParam,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    ChoiceLogprobs,
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    Function,
    FunctionResponse,
    SglangExtensionInfo,
    SpecTokensDetails,
    ToolCall,
    ToolChoice,
)
from openaiapi.parser.reasoning_parser import ReasoningParser
from openaiapi.parser.reasoning_parser_names import resolve_reasoning_parser_name
from openaiapi.multimodal_utils import (
    build_multimodal_engine_prompt,
    has_multimodal_plugin,
)
from openaiapi.sse_utils import format_chat_sse_chunk, serialize_delta_message
from openaiapi.transformers_utils.chat_utils import (
    AnyTokenizer,
    ChatTemplateContentFormatOption,
    MistralTokenizer,
    apply_hf_chat_template,
    apply_mistral_chat_template,
    get_history_tool_calls_cnt,
    make_tool_call_id,
    parse_chat_messages_futures,
    resolve_chat_template_content_format,
)
from openaiapi.utils import (
    get_effective_tools,
    get_enable_thinking_from_request,
    is_multimodal_messages,
    message_to_dict,
    messages_to_dicts,
    split_content_and_tool_calls,
)
from utilize.logger import get_logger
from utilize.utils import is_list_of

logger = get_logger(__name__)


class KsanaOpenAIServingChat(KsanaOpenAIServing):
    """KsanaLLM Chat Completions API实现"""

    def __init__(
        self,
        llm_server,
        config: Optional[OpenAIConfig] = None,
        *,
        reasoning_parser: str = "",
        tool_parser: Optional[str] = None,
        chat_template: Optional[str] = None,
        chat_template_content_format: Optional[ChatTemplateContentFormatOption] = None,
    ):
        super().__init__(llm_server, config)

        self.response_role = "assistant"
        self.chat_template = chat_template
        self.chat_template_content_format = chat_template_content_format
        self.tool_call_id_type = "random"

        self._init_parsers()

    def _init_parsers(self) -> None:
        self.reasoning_parser_name: Optional[str] = None
        self.tool_call_parser_name: Optional[str] = None

        configured_reasoning = getattr(self.config, "reasoning_parser", None)
        if configured_reasoning:
            resolved_r = resolve_reasoning_parser_name(configured_reasoning)
            if resolved_r and resolved_r.lower() in ReasoningParser.DetectorMap:
                self.reasoning_parser_name = resolved_r
                logger.info(
                    f"Reasoning parser '{configured_reasoning}' initialized successfully"
                )
            else:
                logger.error(
                    f"Failed to initialize reasoning parser: unsupported parser '{configured_reasoning}'"
                )

        configured_tool = getattr(self.config, "tool_call_parser", None)
        resolved_t: Optional[str] = None
        if configured_tool:
            resolved_t = resolve_tool_call_parser_name(configured_tool)
        if getattr(self.config, "enable_auto_tool_choice", False) and configured_tool:
            if resolved_t in FunctionCallParser.ToolCallParserEnum:
                self.tool_call_parser_name = resolved_t
                logger.info(f"Tool parser '{configured_tool}' initialized successfully")
            else:
                logger.error(
                    f"Failed to initialize tool parser '{configured_tool}': unsupported parser"
                )
            if resolved_t in ("kimi_k2", "kimi_k3"):
                self.tool_call_id_type = resolved_t

        self._chat_template_cache: OrderedDict[
            Any, tuple[tuple[int, ...], Optional[str]]
        ] = OrderedDict()
        self._chat_template_cache_lock = threading.Lock()
        self._reasoning_detector = None
        self.use_dsv4_0731_reasoning_effort = (
            os.environ.get("USE_DSV4_0731_REASONING_EFFORT", "1") != "0"
        )
        self._init_chat_encoding()

    def _init_chat_encoding(self) -> None:
        engine_args = getattr(getattr(self, "llm_server", None), "engine_args", None)
        hf_config = getattr(engine_args, "hf_config", None) or engine_args
        config = getattr(self, "config", None)
        tokenizer = getattr(self, "tokenizer", None)
        spec = resolve_chat_encoding_spec(
            hf_config=hf_config,
            tokenizer=tokenizer,
            tool_call_parser=getattr(config, "tool_call_parser", None),
        )
        self.chat_encoding_spec = spec
        self.use_deepseek_v32_encoding = spec == "dsv32"
        self.use_deepseek_v4_encoding = spec == "dsv4"
        self.use_deepseek_v41_encoding = spec == "dsv41"
        self.use_kimi_k3_encoding = spec == "kimi_k3"
        self._encoding_adapter = self._build_chat_encoding_adapter(spec, hf_config)

    @property
    def encoding_adapter(self):
        return self._get_encoding_adapter()

    def _get_chat_encoding_spec(self) -> Optional[str]:
        if getattr(self, "use_deepseek_v41_encoding", False):
            return "dsv41"
        if getattr(self, "use_deepseek_v4_encoding", False):
            return "dsv4"
        if getattr(self, "use_kimi_k3_encoding", False):
            return "kimi_k3"
        if getattr(self, "use_deepseek_v32_encoding", False):
            return "dsv32"
        return getattr(self, "chat_encoding_spec", None)

    def _build_chat_output_hooks(self) -> ChatOutputHooks:
        config = getattr(self, "config", None)
        return ChatOutputHooks(
            thinking_requested=lambda request: bool(
                (getattr(request, "chat_template_kwargs", None) or {}).get("thinking", False)
            ),
            tool_call_parsing_active=lambda request: bool(
                self._effective_tools(request)
                and getattr(request, "tool_choice", None) != "none"
                and getattr(config, "enable_auto_tool_choice", False)
            ),
            history_tool_calls_count=lambda request: 0,
            tool_call_id=lambda _request, idx: f"call_{idx}",
            effective_tools=self._effective_tools,
            split_assistant_prefix=self._handle_last_assistant_message,
            append_assistant_prefix=self._append_assistant_prefix_to_prompt_ids,
        )

    def _build_chat_encoding_adapter(
        self, spec: Optional[str], hf_config: Any = None
    ):
        if not has_chat_encoding_adapter(spec):
            return None
        config = getattr(self, "config", None)
        tokenizer = getattr(self, "tokenizer", None)
        if hf_config is None:
            engine_args = getattr(getattr(self, "llm_server", None), "engine_args", None)
            hf_config = getattr(engine_args, "hf_config", None) or engine_args
        defaults = None
        if spec == "dsv4" and not getattr(self, "use_dsv4_0731_reasoning_effort", True):
            defaults = {}
        ctx = ChatEncodingAdapterContext(
            chat_encoding_spec=spec,
            tokenizer=tokenizer,
            reasoning_parser=getattr(config, "reasoning_parser", None),
            tool_call_parser=getattr(config, "tool_call_parser", None),
            chat_hooks=self._build_chat_output_hooks(),
            hf_config=hf_config,
            default_chat_template_kwargs=defaults,
        )
        return build_chat_encoding_adapter(ctx)

    def _get_encoding_adapter(self):
        spec = self._get_chat_encoding_spec()
        if not has_chat_encoding_adapter(spec):
            return None
        adapter = (
            self.__dict__.get("_encoding_adapter")
            if "_encoding_adapter" in self.__dict__
            else None
        )
        if adapter_matches_spec(adapter, spec):
            return adapter
        adapter = self._build_chat_encoding_adapter(spec)
        self._encoding_adapter = adapter
        return adapter

    def _encoding_output(self):
        adapter = self._get_encoding_adapter()
        return adapter.output if adapter is not None else None

    @staticmethod
    def _effective_tools(request: ChatCompletionRequest) -> list[Any]:
        return get_effective_tools(request)

    @staticmethod
    def _canonicalize_tool_message_order(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        result = list(messages)
        i = 0
        while i < len(result):
            msg = result[i]
            if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
                expected_order = [
                    tc.get("id")
                    for tc in msg["tool_calls"]
                    if isinstance(tc, dict) and tc.get("id")
                ]
                j = i + 1
                while j < len(result) and result[j].get("role") == "tool":
                    j += 1
                if expected_order and (j - (i + 1)) > 1:
                    rank = {cid: idx for idx, cid in enumerate(expected_order)}
                    tool_slice = result[i + 1:j]
                    if all(item.get("tool_call_id") in rank for item in tool_slice):
                        result[i + 1:j] = sorted(
                            tool_slice,
                            key=lambda item: rank[item["tool_call_id"]],
                        )
                i = j
            else:
                i += 1
        return result

    def _handle_last_assistant_message(
        self,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
    ) -> tuple[list[dict[str, Any]], Optional[str]]:
        assistant_prefix = None
        if messages and messages[-1].get("role") == "assistant":
            last_content = messages[-1].get("content")
            if isinstance(last_content, str):
                if getattr(request, "continue_final_message", False):
                    assistant_prefix = last_content
                    messages = messages[:-1]
                else:
                    messages[-1] = {"role": "user", "content": last_content}
        return messages, assistant_prefix

    def _append_assistant_prefix_to_prompt_ids(
        self, prompt_ids: list[int], assistant_prefix: str
    ) -> list[int]:
        encoded = self.tokenizer.encode(assistant_prefix)
        bos_id = getattr(self.tokenizer, "bos_token_id", None)
        if encoded and bos_id is not None and encoded[0] == bos_id:
            encoded = encoded[1:]
        return list(prompt_ids) + list(encoded)

    def _get_model_tool_constraint_cached(
        self,
        request: ChatCompletionRequest,
        *,
        tool_parser_name: Optional[str] = None,
        enable_auto_tool_choice: Optional[bool] = None,
        constraint_cache: Optional[dict[Any, Any]] = None,
    ) -> Optional[tuple[str, Any]]:
        cfg = getattr(self, "config", None)
        cfg_tool = getattr(cfg, "tool_call_parser", None)
        cfg_reasoning = getattr(cfg, "reasoning_parser", None)
        cfg_auto = bool(getattr(cfg, "enable_auto_tool_choice", False))
        eff_tool = cfg_tool if tool_parser_name is None else tool_parser_name
        eff_auto = cfg_auto if enable_auto_tool_choice is None else bool(enable_auto_tool_choice)
        tok = getattr(self, "tokenizer", None)

        if constraint_cache is not None:
            key = (eff_tool, cfg_reasoning, eff_auto, id(tok))
            if key in constraint_cache:
                return constraint_cache[key]

        converter = self._get_request_converter(
            tool_parser_name=tool_parser_name,
            enable_auto_tool_choice=enable_auto_tool_choice,
            tokenizer=tok,
        )
        constraint = converter._get_model_tool_constraint(request)
        if constraint_cache is not None:
            key = (eff_tool, cfg_reasoning, eff_auto, id(tok))
            constraint_cache[key] = constraint
        return constraint

    def _effective_reasoning_parser_name(self) -> Optional[str]:
        cached = getattr(self, "reasoning_parser_name", None)
        if cached:
            resolved = resolve_reasoning_parser_name(cached)
            if resolved and resolved.lower() in ReasoningParser.DetectorMap:
                return resolved
        configured = getattr(getattr(self, "config", None), "reasoning_parser", None)
        if configured:
            resolved = resolve_reasoning_parser_name(configured)
            if resolved and resolved.lower() in ReasoningParser.DetectorMap:
                return resolved
        return None

    def _raw_reasoning_parser_config_name(self) -> Optional[str]:
        configured = getattr(getattr(self, "config", None), "reasoning_parser", None)
        if configured:
            return configured
        return getattr(self, "reasoning_parser_name", None)

    def _effective_tool_call_parser_name(self) -> Optional[str]:
        cached = getattr(self, "tool_call_parser_name", None)
        if cached:
            resolved = resolve_tool_call_parser_name(cached)
            if resolved in FunctionCallParser.ToolCallParserEnum:
                return resolved
        configured = getattr(getattr(self, "config", None), "tool_call_parser", None)
        if configured:
            resolved = resolve_tool_call_parser_name(configured)
            if resolved in FunctionCallParser.ToolCallParserEnum:
                return resolved
        return None

    def _resolve_tool_call_id_type(self) -> str:
        explicit = getattr(self, "tool_call_id_type", "random")
        if explicit != "random":
            return explicit
        return "random"

    def _process_tool_call_id(self, func_name: Optional[str], call_index: int) -> str:
        return make_tool_call_id(
            id_type=self._resolve_tool_call_id_type(),
            func_name=func_name,
            idx=call_index,
        )

    def _build_reasoning_parser(
        self,
        request: Optional[ChatCompletionRequest],
        *,
        tokenizer: Any,
        tool_call_parser_active: bool,
    ) -> Optional[ReasoningParser]:
        model_type = self._effective_reasoning_parser_name()
        if not model_type:
            return None
        cfg_name = self._raw_reasoning_parser_config_name() or model_type
        force_reasoning = get_enable_thinking_from_request(request, cfg_name)
        stream_reasoning = (
            bool(getattr(request, "stream_reasoning", True)) if request is not None else True
        )
        return ReasoningParser(
            model_type=model_type,
            stream_reasoning=stream_reasoning,
            force_reasoning=force_reasoning,
            request=request,
            tokenizer=tokenizer,
            tool_call_parser_active=tool_call_parser_active,
        )

    def _has_any_tool_parser(self) -> bool:
        return self._effective_tool_call_parser_name() is not None

    def _tool_call_parsing_active(
        self,
        request: Optional[ChatCompletionRequest],
        *,
        uses_model_structural_tag: bool,
    ) -> bool:
        if request is None:
            return False
        if request.tool_choice == "none":
            return False
        effective_tools = self._effective_tools(request)
        if not effective_tools:
            return False
        if not getattr(getattr(self, "config", None), "enable_auto_tool_choice", False):
            return False
        if not self._has_any_tool_parser():
            return False
        return request.tool_choice in ("auto", None) or uses_model_structural_tag

    def _resolve_stop_token_ids(
        self,
        request: Any,
        tokenizer: Any,
    ) -> List[int]:
        stop_ids: List[int] = []
        seen: set[int] = set()

        def _add(raw: Any) -> None:
            if isinstance(raw, int) and not isinstance(raw, bool):
                tid = int(raw)
                if tid not in seen:
                    seen.add(tid)
                    stop_ids.append(tid)
            elif isinstance(raw, (list, tuple, set, frozenset)):
                for item in raw:
                    if isinstance(item, int) and not isinstance(item, bool):
                        tid = int(item)
                        if tid not in seen:
                            seen.add(tid)
                            stop_ids.append(tid)

        if request is not None:
            _add(getattr(request, "stop_token_ids", None))

        if not getattr(request, "ignore_eos", False):
            _add(getattr(tokenizer, "eos_token_id", None))
            engine_args = getattr(getattr(self, "llm_server", None), "engine_args", None)
            hf_config = getattr(engine_args, "hf_config", None)
            gen_config = getattr(engine_args, "generation_config", None)
            _add(getattr(hf_config, "eos_token_id", None))
            _add(getattr(gen_config, "eos_token_id", None))

        return stop_ids

    @staticmethod
    def _extract_echo_text(content: Any) -> str:
        if isinstance(content, list):
            return "\n".join(
                part["text"]
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
        return content if isinstance(content, str) else ""

    @staticmethod
    def _incomplete_tool_call_indices(parser: Any) -> set[int]:
        detector = getattr(parser, "detector", parser)
        return getattr(detector, "incomplete_tool_call_indices", set())

    def _finalize_stream_finish_reason(
        self,
        finish_reason: Optional[str],
        *,
        function_name_returned: bool,
        has_tool_calls: bool,
        parser: Any,
    ) -> Optional[str]:
        """Turn a natural stop into ``tool_calls`` only when the call is complete.

        A parser that still holds an incomplete call must not report
        ``finish_reason="tool_calls"``; the caller keeps ``stop`` instead, the
        same guard SGLang applies in ``end_frames``.
        """
        if function_name_returned:
            return "tool_calls"
        if (
            finish_reason == "stop"
            and has_tool_calls
            and not self._incomplete_tool_call_indices(parser)
        ):
            return "tool_calls"
        return finish_reason

    def _check_for_unstreamed_tool_args(
        self, parser: Any, parallel_tool_calls: Optional[bool]
    ) -> Optional[DeltaMessage]:
        """Emit any trailing unstreamed JSON arguments from detector state at stream end."""
        detector = getattr(parser, "detector", parser)
        prev_arr = getattr(detector, "prev_tool_call_arr", None)
        streamed_arr = getattr(detector, "streamed_args_for_tool", None)
        if not prev_arr or not streamed_arr:
            return None
        tool_index = len(prev_arr) - 1
        if tool_index < 0 or tool_index >= len(streamed_arr):
            return None
        if parallel_tool_calls is False and tool_index > 0:
            return None
        if tool_index in self._incomplete_tool_call_indices(parser):
            return None
        expected_args = prev_arr[tool_index].get("arguments", {})
        expected_call = (
            expected_args
            if isinstance(expected_args, str)
            else json.dumps(expected_args, ensure_ascii=False)
        )
        actual_call = streamed_arr[tool_index]
        remaining_call = (
            expected_call[len(actual_call):]
            if expected_call.startswith(actual_call)
            else ""
        )
        if not remaining_call:
            return None
        return DeltaMessage(
            tool_calls=[
                DeltaToolCall(
                    id=None,
                    index=tool_index,
                    function=DeltaFunctionCall(name=None, arguments=remaining_call),
                )
            ]
        )

    def _tool_calls_to_delta(
        self,
        normal_text: str,
        calls: list[Any],
        history_tool_call_cnt: int,
        has_tool_calls: list[bool],
        choice_index: int,
        parallel_tool_calls: Optional[bool],
    ) -> Optional[DeltaMessage]:
        delta_calls: list[DeltaToolCall] = []
        for call_item in calls:
            tool_idx = call_item.tool_index
            if parallel_tool_calls is False and tool_idx > 0:
                continue
            has_tool_calls[choice_index] = True
            if call_item.name:
                tool_id = self._process_tool_call_id(
                    call_item.name, history_tool_call_cnt + tool_idx
                )
                func_name = call_item.name
            else:
                tool_id = None
                func_name = None
            delta_calls.append(
                DeltaToolCall(
                    id=tool_id,
                    index=tool_idx,
                    function=DeltaFunctionCall(
                        name=func_name,
                        arguments=call_item.parameters,
                    ),
                )
            )
        if not normal_text and not delta_calls:
            return None
        return DeltaMessage(
            content=normal_text or None,
            tool_calls=delta_calls or None,
        )

    @staticmethod
    def _build_spec_tokens_extension(outputs: List[Any]) -> SglangExtensionInfo:
        return SglangExtensionInfo(
            spec_tokens_details=SpecTokensDetails(
                spec_num_correct_drafts=sum(
                    int(getattr(output, "draft_hit_tokens", 0)) for output in outputs
                ),
                spec_num_proposed_drafts=sum(
                    int(getattr(output, "draft_tokens", 0)) for output in outputs
                ),
                spec_verify_ct=sum(
                    int(getattr(output, "draft_verify_ct", 0)) for output in outputs
                ),
            )
        )

    def _generate_stream_chunk(
        self,
        request_id: str,
        model_name: str,
        tokenizer: AnyTokenizer,
        content: Optional[str] = None,
        finish_reason: Optional[str] = None,
        role: Optional[str] = None,
        logprobs: Optional[Dict[str, Any]] = None,
        usage: Optional[Any] = None,
        times: Optional[Dict[str, Any]] = None,
        sglext: Optional[SglangExtensionInfo] = None,
        choice_index: int = 0,
        delta_message: Optional[DeltaMessage] = None,
        current_output_token: Optional[List[int]] = None,
        num_output_top_logprobs: Optional[int] = None,
        parallel_tool_calls: Optional[bool] = True,
        matched_stop: Union[None, int, str] = None,
        created_time: Optional[int] = None,
    ) -> str:
        if delta_message is not None and parallel_tool_calls is False and delta_message.tool_calls:
            filtered = [call for call in delta_message.tool_calls if call.index == 0]
            delta_message.tool_calls = filtered or None

        if content is None and finish_reason is None and role is None and delta_message is None and sglext is None:
            return "data: [DONE]\n"

        if delta_message is not None:
            delta_dict = serialize_delta_message(delta_message)
            if logprobs is None and not delta_dict and not finish_reason and not usage and sglext is None:
                return ""
        else:
            delta_dict = {}
            if role:
                delta_dict["role"] = role
            if content is not None:
                delta_dict["content"] = content

        formatted_logprobs = None
        if logprobs is not None:
            formatted_logprobs = self._convert_choice_logprobs(
                logprobs,
                token_ids=current_output_token or [],
                top_logprobs=num_output_top_logprobs or 0,
                tokenizer=tokenizer,
            )

        return format_chat_sse_chunk(
            request_id,
            model_name,
            delta_dict=delta_dict,
            created_time=created_time,
            choice_index=choice_index,
            finish_reason=finish_reason,
            logprobs=formatted_logprobs,
            matched_stop=matched_stop,
            usage=usage,
            times=times,
            sglext=sglext,
        )

    def _process_streaming_logprobs(
        self,
        *,
        request: Optional[ChatCompletionRequest],
        request_logprobs: bool,
        pending_logprobs: list[list[Any]],
        pending_logprob_tokens: list[list[int]],
        choice_index: int,
    ) -> tuple[Optional[list[list[Any]]], Optional[list[int]], int]:
        if not request_logprobs or not pending_logprobs[choice_index]:
            return None, None, 0
        return (
            [pending_logprobs[choice_index]],
            pending_logprob_tokens[choice_index],
            getattr(request, "top_logprobs", 0) if request is not None else 0,
        )

    def _emit_delta_chunk(
        self,
        *,
        request_id: str,
        model_name: str,
        tokenizer: AnyTokenizer,
        request: ChatCompletionRequest,
        choice_index: int,
        delta_message: Optional[DeltaMessage],
        request_logprobs: bool,
        pending_logprobs: list[list[Any]],
        pending_logprob_tokens: list[list[int]],
        created_time: Optional[int] = None,
    ) -> Optional[str]:
        if delta_message is None:
            return None
        if (
            type(delta_message) is DeltaMessage
            and delta_message.content == ""
            and delta_message.role is None
            and delta_message.reasoning_content is None
            and not delta_message.tool_calls
            and delta_message.hidden_states is None
        ):
            return None
        # Drop reasoning_content if separate_reasoning is explicitly False
        if not getattr(request, "separate_reasoning", True) and delta_message.reasoning_content:
            delta_message.content = (delta_message.reasoning_content or "") + (
                delta_message.content or ""
            )
            delta_message.reasoning_content = None

        lp_arg, tok_arg, top_lp = self._process_streaming_logprobs(
            request=request,
            request_logprobs=request_logprobs,
            pending_logprobs=pending_logprobs,
            pending_logprob_tokens=pending_logprob_tokens,
            choice_index=choice_index,
        )

        chunk = self._generate_stream_chunk(
            request_id,
            model_name,
            tokenizer,
            parallel_tool_calls=request.parallel_tool_calls,
            logprobs=lp_arg,
            delta_message=delta_message,
            choice_index=choice_index,
            current_output_token=tok_arg,
            num_output_top_logprobs=top_lp,
            created_time=created_time,
        )
        if chunk and lp_arg is not None:
            pending_logprobs[choice_index].clear()
            pending_logprob_tokens[choice_index].clear()
        return chunk or None

    def _emit_delta_chunks(
        self,
        *,
        request_id: str,
        model_name: str,
        tokenizer: AnyTokenizer,
        request: ChatCompletionRequest,
        choice_index: int,
        delta_message: Optional[DeltaMessage],
        request_logprobs: bool,
        pending_logprobs: list[list[Any]],
        pending_logprob_tokens: list[list[int]],
        created_time: Optional[int] = None,
    ) -> list[str]:
        if delta_message is None:
            return []
        if delta_message.content and delta_message.tool_calls:
            if not getattr(request, "separate_reasoning", True) and delta_message.reasoning_content:
                delta_message.content = (delta_message.reasoning_content or "") + (
                    delta_message.content or ""
                )
                delta_message.reasoning_content = None
            head, tail = split_content_and_tool_calls(delta_message)
            chunks: list[str] = []
            head_chunk = self._emit_delta_chunk(
                request_id=request_id,
                model_name=model_name,
                tokenizer=tokenizer,
                request=request,
                choice_index=choice_index,
                delta_message=head,
                request_logprobs=request_logprobs,
                pending_logprobs=pending_logprobs,
                pending_logprob_tokens=pending_logprob_tokens,
                created_time=created_time,
            )
            if head_chunk:
                chunks.append(head_chunk)
            if getattr(request, "parallel_tool_calls", True) is False and tail.tool_calls:
                tail.tool_calls = [call for call in tail.tool_calls if call.index == 0]
            if tail.tool_calls:
                tail_chunk = self._emit_delta_chunk(
                    request_id=request_id,
                    model_name=model_name,
                    tokenizer=tokenizer,
                    request=request,
                    choice_index=choice_index,
                    delta_message=tail,
                    request_logprobs=False,
                    pending_logprobs=pending_logprobs,
                    pending_logprob_tokens=pending_logprob_tokens,
                    created_time=created_time,
                )
                if tail_chunk:
                    chunks.append(tail_chunk)
            return chunks

        chunk = self._emit_delta_chunk(
            request_id=request_id,
            model_name=model_name,
            tokenizer=tokenizer,
            request=request,
            choice_index=choice_index,
            delta_message=delta_message,
            request_logprobs=request_logprobs,
            pending_logprobs=pending_logprobs,
            pending_logprob_tokens=pending_logprob_tokens,
            created_time=created_time,
        )
        return [chunk] if chunk else []

    @staticmethod
    def _process_reasoning_stream(
        reasoning_parser: Optional[ReasoningParser],
        delta_text: str,
        *,
        finishing: bool,
        separate_reasoning: bool,
        require_active_detector: bool = False,
    ) -> tuple[Optional[str], str]:
        if reasoning_parser is None or not separate_reasoning:
            return None, delta_text
        if require_active_detector and not getattr(
            reasoning_parser.detector, "_in_reasoning", False
        ):
            return None, delta_text
        reasoning_text, normal_text = reasoning_parser.parse_stream_chunk(delta_text)
        if finishing:
            end_reasoning, end_normal = reasoning_parser.parse_stream_end()
            if end_reasoning:
                reasoning_text = (reasoning_text or "") + end_reasoning
            if end_normal:
                normal_text = (normal_text or "") + end_normal
        return reasoning_text or None, normal_text or ""

    def _stream_tool_calls(
        self,
        tool_parser: Optional[Union[FunctionCallParser, JsonArrayParser]],
        normal_text: str,
        *,
        finishing: bool,
        effective_tools: list[Any],
        history_tool_call_cnt: int,
        has_tool_calls: list[bool],
        choice_index: int,
        request_id: str,
        model_name: str,
        tokenizer: AnyTokenizer,
        request: ChatCompletionRequest,
        request_logprobs: bool,
        pending_logprobs: list[list[Any]],
        pending_logprob_tokens: list[list[int]],
        created_time: Optional[int] = None,
    ) -> list[str]:
        chunks: list[str] = []
        emit_kwargs: dict[str, Any] = {
            "request_id": request_id,
            "model_name": model_name,
            "tokenizer": tokenizer,
            "request": request,
            "choice_index": choice_index,
            "request_logprobs": request_logprobs,
            "pending_logprobs": pending_logprobs,
            "pending_logprob_tokens": pending_logprob_tokens,
            "created_time": created_time,
        }
        if tool_parser is None:
            if normal_text:
                chunk = self._emit_delta_chunk(
                    delta_message=DeltaMessage(content=normal_text),
                    **emit_kwargs,
                )
                if chunk:
                    chunks.append(chunk)
            return chunks

        if isinstance(tool_parser, JsonArrayParser):
            results = tool_parser.parse_streaming_segments(normal_text, effective_tools)
            if finishing:
                results.append(tool_parser.finish(effective_tools))
            segments = [(result.normal_text, list(result.calls)) for result in results]
        else:
            segments = [
                (seg_normal, list(seg_calls))
                for seg_normal, seg_calls in tool_parser.parse_stream_segments(
                    normal_text
                )
            ]
            if finishing:
                end_normal, end_calls = tool_parser.parse_stream_end()
                segments.append((end_normal, list(end_calls)))

        parallel_tool_calls = getattr(request, "parallel_tool_calls", True)
        for seg_normal, seg_calls in segments:
            tool_delta = self._tool_calls_to_delta(
                seg_normal or "",
                seg_calls,
                history_tool_call_cnt,
                has_tool_calls,
                choice_index,
                parallel_tool_calls,
            )
            if tool_delta is not None:
                chunks.extend(
                    self._emit_delta_chunks(delta_message=tool_delta, **emit_kwargs)
                )

        if finishing:
            unstreamed_delta = self._check_for_unstreamed_tool_args(
                tool_parser, parallel_tool_calls
            )
            if unstreamed_delta is not None:
                chunks.extend(
                    self._emit_delta_chunks(delta_message=unstreamed_delta, **emit_kwargs)
                )
        return chunks

    async def _generate_chat_stream(
        self,
        ksana_output_iterator: AsyncGenerator,
        request_id: str,
        model_name: str,
        tokenizer: AnyTokenizer,
        request_logprobs: bool = False,
        request: Optional[ChatCompletionRequest] = None,
        conversation: Optional[List[Any]] = None,
        prompt_tokens_count: Optional[List[int]] = None,
        plugin_timing_metrics=None,
        uses_model_structural_tag: Optional[bool] = None,
        constraint_cache: Optional[dict[Any, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        created_time = int(time.time())
        chunk_object_type: Final = "chat.completion.chunk"
        first_iteration = True

        num_choices = 1 if request is None or request.n is None else request.n
        previous_num_tokens = [0] * num_choices
        num_prompt_tokens = 0
        prefix_cache_hit_tokens = 0
        embedding_cache_hit_count = getattr(plugin_timing_metrics, "embedding_cache_hit_count", 0) or 0

        if request is not None and isinstance(request.tool_choice, ToolChoice):
            tool_choice_function_name = request.tool_choice.function.name
        else:
            tool_choice_function_name = None

        uses_model_structural_tag = self._resolve_uses_model_structural_tag(
            request,
            uses_model_structural_tag=uses_model_structural_tag,
            constraint_cache=constraint_cache,
        )
        tool_choice_auto = (
            not tool_choice_function_name
            and bool(request)
            and self._should_stream_with_auto_tool_parsing(request)
        )
        use_legacy_required = bool(
            request and request.tool_choice == "required" and not uses_model_structural_tag
        )
        use_legacy_named = bool(tool_choice_function_name and not uses_model_structural_tag)

        id_type = self._resolve_tool_call_id_type()
        if id_type in ("kimi_k2", "kimi_k3"):
            history_tool_call_cnt = get_history_tool_calls_cnt(conversation)
        else:
            history_tool_call_cnt = 0

        history_tool_call_counts = [history_tool_call_cnt] * num_choices
        function_name_returned = [False] * num_choices
        has_tool_calls = [False] * num_choices
        pending_logprobs: list[list[Any]] = [[] for _ in range(num_choices)]
        pending_logprob_tokens: list[list[int]] = [[] for _ in range(num_choices)]

        stream_options = getattr(request, "stream_options", None)
        include_usage = bool(getattr(stream_options, "include_usage", False)) if stream_options else False

        encoding_output = self._encoding_output() if request is not None else None
        no_stop_trim = bool(getattr(request, "no_stop_trim", False)) if request is not None else False
        stop_token_ids = self._resolve_stop_token_ids(request, tokenizer)

        # Initialize per-choice decoders & parsers for the selected pipeline
        recipe_parsers: list[Any] = []
        reasoning_parsers: list[Optional[ReasoningParser]] = []
        tool_parsers: list[Optional[Union[FunctionCallParser, JsonArrayParser]]] = []
        detokenizers: list[Optional[IncrementalDetokenizer]] = []

        effective_tools = self._effective_tools(request) if request is not None else []
        tool_call_parser_active = self._tool_call_parsing_active(
            request, uses_model_structural_tag=uses_model_structural_tag
        )

        if encoding_output is not None and request is not None:
            parse_tools = bool(
                tool_call_parser_active
                or (
                    self._has_any_tool_parser()
                    and effective_tools
                    and request.tool_choice != "none"
                    and getattr(getattr(self, "config", None), "enable_auto_tool_choice", False)
                )
            )
            recipe_parsers = [
                encoding_output.new_output_parser(request, parse_tool_calls=parse_tools)
                for _ in range(num_choices)
            ]
        else:
            skip_special = (
                bool(getattr(request, "skip_special_tokens", True)) if request is not None else True
            )
            spaces_between = self._resolve_spaces_between_special_tokens(request)
            detokenizers = [
                IncrementalDetokenizer(
                    tokenizer,
                    skip_special_tokens=skip_special,
                    spaces_between_special_tokens=spaces_between,
                )
                for _ in range(num_choices)
            ]

            reasoning_parser_name = self._effective_reasoning_parser_name()
            tool_parser_name = self._effective_tool_call_parser_name()

            for i in range(num_choices):
                if reasoning_parser_name is not None:
                    rp = self._build_reasoning_parser(
                        request,
                        tokenizer=tokenizer,
                        tool_call_parser_active=tool_call_parser_active or use_legacy_required,
                    )
                    reasoning_parsers.append(rp)
                else:
                    reasoning_parsers.append(None)

                if not use_legacy_named and not use_legacy_required and (
                    tool_choice_auto or uses_model_structural_tag
                ):
                    if tool_parser_name is not None:
                        tool_parsers.append(
                            FunctionCallParser(
                                effective_tools,
                                tool_parser_name,
                                tokenizer=tokenizer,
                                tool_choice=getattr(request, "tool_choice", None),
                            )
                        )
                    else:
                        tool_parsers.append(None)
                elif use_legacy_required:
                    tool_parsers.append(JsonArrayParser())
                else:
                    tool_parsers.append(None)

        last_output_snapshot = None

        def _ensure_role_chunks() -> list[str]:
            nonlocal first_iteration, num_prompt_tokens, prefix_cache_hit_tokens, embedding_cache_hit_count
            if not first_iteration:
                return []
            first_iteration = False
            snap = engine_stream.last_output
            num_prompt_tokens = prompt_tokens_count[0] if prompt_tokens_count else 0
            if (
                request is not None
                and is_multimodal_messages(request.messages)
                and snap is not None
                and getattr(snap, "input_tokens", None)
            ):
                num_prompt_tokens = len(snap.input_tokens)
            role = self.get_chat_request_role(request) if request is not None else self.response_role
            if snap is not None and hasattr(snap, "prefix_cache_hit_tokens"):
                prefix_cache_hit_tokens = snap.prefix_cache_hit_tokens
                prefix_cache_hit_tokens += getattr(snap, "global_cache_ext_tokens", 0)
            if snap is not None:
                embedding_cache_hit_count = max(
                    embedding_cache_hit_count,
                    getattr(snap, "embedding_cache_hit_count", 0) or 0,
                )

            emitted: list[str] = []
            for choice_idx in range(num_choices):
                emitted.append(
                    format_chat_sse_chunk(
                        request_id,
                        model_name,
                        delta_dict={"role": role, "content": ""},
                        created_time=created_time,
                        object_type=chunk_object_type,
                        choice_index=choice_idx,
                    )
                )

            if request is not None and request.echo:
                last_msg_content = ""
                last_msg = message_to_dict(conversation[-1]) if conversation else None
                if (
                    last_msg
                    and "content" in last_msg
                    and last_msg.get("role") == role
                ):
                    last_msg_content = self._extract_echo_text(last_msg["content"])
                if last_msg_content:
                    for choice_idx in range(num_choices):
                        emitted.append(
                            format_chat_sse_chunk(
                                request_id,
                                model_name,
                                delta_dict={"content": last_msg_content},
                                created_time=created_time,
                                object_type=chunk_object_type,
                                choice_index=choice_idx,
                            )
                        )
            return emitted

        engine_stream = EngineOutputStream(
            ksana_output_iterator,
            streaming=True,
            num_choices=num_choices,
            stop_token_ids=stop_token_ids,
            no_stop_trim=no_stop_trim,
        )
        completed = False
        try:
            async for delta in engine_stream:
                last_output_snapshot = engine_stream.last_output
                i = delta.choice_index
                if i >= num_choices:
                    continue

                if first_iteration and (delta.token_ids or delta.finish_reason is not None):
                    for role_chunk in _ensure_role_chunks():
                        yield role_chunk

                if delta.token_ids and request_logprobs and delta.logprobs:
                    pending_logprobs[i].extend(delta.logprobs)
                    pending_logprob_tokens[i].extend(delta.token_ids)

                # -------- Route 1: DeepSeekRecipe token-level output --------
                if encoding_output is not None:
                    finishing = delta.finish_reason is not None
                    matched_stop = delta.matched_stop if finishing else None
                    delta_message, step_has_tools = encoding_output.parse_stream_delta(
                        recipe_parsers[i],
                        delta.token_ids,
                        request=request,
                        finish_reason=delta.finish_reason,
                        matched_stop=matched_stop,
                        tool_call_id_type=id_type,
                        history_tool_calls_cnt=history_tool_call_counts[i],
                        incremental=True,
                    )
                    if step_has_tools:
                        has_tool_calls[i] = True
                    previous_num_tokens[i] += len(delta.token_ids)
                    if delta_message is not None:
                        if not (delta_message.content and delta_message.tool_calls):
                            chunk = self._emit_delta_chunk(
                                request_id=request_id,
                                model_name=model_name,
                                tokenizer=tokenizer,
                                request=request,
                                choice_index=i,
                                delta_message=delta_message,
                                request_logprobs=request_logprobs,
                                pending_logprobs=pending_logprobs,
                                pending_logprob_tokens=pending_logprob_tokens,
                                created_time=created_time,
                            )
                            if chunk:
                                yield chunk
                        else:
                            for chunk in self._emit_delta_chunks(
                                request_id=request_id,
                                model_name=model_name,
                                tokenizer=tokenizer,
                                request=request,
                                choice_index=i,
                                delta_message=delta_message,
                                request_logprobs=request_logprobs,
                                pending_logprobs=pending_logprobs,
                                pending_logprob_tokens=pending_logprob_tokens,
                                created_time=created_time,
                            ):
                                yield chunk

                # -------- Route 2/3: Text-based Reasoning -> FunctionCall / Legacy --------
                else:
                    finishing = delta.finish_reason is not None
                    delta_token_ids = list(delta.token_ids)
                    delta_text = detokenizers[i].decode(delta_token_ids) if delta_token_ids else ""
                    if finishing:
                        delta_text += detokenizers[i].flush()

                    previous_num_tokens[i] += len(delta_token_ids)

                    if not delta_text and not delta_token_ids and not finishing:
                        continue

                    delta_message: Optional[DeltaMessage] = None

                    # Named tool_choice without model structural tag (legacy JSON object stream)
                    if use_legacy_named:
                        r_text, delta_text = self._process_reasoning_stream(
                            reasoning_parsers[i],
                            delta_text,
                            finishing=finishing,
                            separate_reasoning=True,
                            require_active_detector=True,
                        )
                        if r_text:
                            delta_message = DeltaMessage(reasoning_content=r_text)
                            chunk = self._emit_delta_chunk(
                                request_id=request_id,
                                model_name=model_name,
                                tokenizer=tokenizer,
                                request=request,
                                choice_index=i,
                                delta_message=delta_message,
                                request_logprobs=request_logprobs,
                                pending_logprobs=pending_logprobs,
                                pending_logprob_tokens=pending_logprob_tokens,
                                created_time=created_time,
                            )
                            if chunk:
                                yield chunk

                        if delta_text:
                            if not function_name_returned[i]:
                                if delta_message is None or delta_message.content is None:
                                    delta_message = DeltaMessage(
                                        tool_calls=[
                                            DeltaToolCall(
                                                id=self._process_tool_call_id(
                                                    tool_choice_function_name,
                                                    history_tool_call_counts[i],
                                                ),
                                                function=DeltaFunctionCall(
                                                    name=tool_choice_function_name,
                                                    arguments="",
                                                ),
                                                index=0,
                                                type="function",
                                            )
                                        ]
                                    )
                                    function_name_returned[i] = True
                                    has_tool_calls[i] = True
                                    history_tool_call_counts[i] += 1
                                    chunk = self._emit_delta_chunk(
                                        request_id=request_id,
                                        model_name=model_name,
                                        tokenizer=tokenizer,
                                        request=request,
                                        choice_index=i,
                                        delta_message=delta_message,
                                        request_logprobs=request_logprobs,
                                        pending_logprobs=pending_logprobs,
                                        pending_logprob_tokens=pending_logprob_tokens,
                                        created_time=created_time,
                                    )
                                    if chunk:
                                        yield chunk
                            tool_delta = DeltaMessage(
                                tool_calls=[
                                    DeltaToolCall(
                                        id=None,
                                        function=DeltaFunctionCall(arguments=delta_text),
                                        index=0,
                                        type="function",
                                    )
                                ]
                            )
                            chunk = self._emit_delta_chunk(
                                request_id=request_id,
                                model_name=model_name,
                                tokenizer=tokenizer,
                                request=request,
                                choice_index=i,
                                delta_message=tool_delta,
                                request_logprobs=request_logprobs,
                                pending_logprobs=pending_logprobs,
                                pending_logprob_tokens=pending_logprob_tokens,
                                created_time=created_time,
                            )
                            if chunk:
                                yield chunk

                    # Stage 1 (ReasoningParser) + Stage 2 (FunctionCallParser / JsonArrayParser)
                    else:
                        reasoning_text, normal_text = self._process_reasoning_stream(
                            reasoning_parsers[i],
                            delta_text,
                            finishing=finishing,
                            separate_reasoning=getattr(request, "separate_reasoning", True),
                        )
                        if reasoning_text:
                            chunk = self._emit_delta_chunk(
                                request_id=request_id,
                                model_name=model_name,
                                tokenizer=tokenizer,
                                request=request,
                                choice_index=i,
                                delta_message=DeltaMessage(reasoning_content=reasoning_text),
                                request_logprobs=request_logprobs,
                                pending_logprobs=pending_logprobs,
                                pending_logprob_tokens=pending_logprob_tokens,
                                created_time=created_time,
                            )
                            if chunk:
                                yield chunk

                        for chunk in self._stream_tool_calls(
                            tool_parsers[i],
                            normal_text,
                            finishing=finishing,
                            effective_tools=effective_tools,
                            history_tool_call_cnt=history_tool_call_counts[i],
                            has_tool_calls=has_tool_calls,
                            choice_index=i,
                            request_id=request_id,
                            model_name=model_name,
                            tokenizer=tokenizer,
                            request=request,
                            request_logprobs=request_logprobs,
                            pending_logprobs=pending_logprobs,
                            pending_logprob_tokens=pending_logprob_tokens,
                            created_time=created_time,
                        ):
                            yield chunk

                # Flush any remaining logprobs for this choice before emitting finish chunk
                if delta.finish_reason is not None and request_logprobs and pending_logprobs[i]:
                    chunk = self._emit_delta_chunk(
                        request_id=request_id,
                        model_name=model_name,
                        tokenizer=tokenizer,
                        request=request,
                        choice_index=i,
                        delta_message=DeltaMessage(),
                        request_logprobs=request_logprobs,
                        pending_logprobs=pending_logprobs,
                        pending_logprob_tokens=pending_logprob_tokens,
                        created_time=created_time,
                    )
                    if chunk:
                        yield chunk

                # Emit choice finish_reason chunk (with usage & timing on last choice)
                if delta.finish_reason is not None:
                    parser = tool_parsers[i] if i < len(tool_parsers) else None
                    finish_reason = self._finalize_stream_finish_reason(
                        delta.finish_reason,
                        function_name_returned=function_name_returned[i],
                        has_tool_calls=has_tool_calls[i],
                        parser=parser,
                    )

                    usage_info = None
                    times_info = None
                    if include_usage and i == num_choices - 1:
                        completion_tokens = engine_stream.completion_tokens
                        if last_output_snapshot is not None:
                            embedding_cache_hit_count = max(
                                embedding_cache_hit_count,
                                getattr(last_output_snapshot, "embedding_cache_hit_count", 0) or 0,
                            )
                        usage_info = self._build_usage_info(
                            prompt_tokens=num_prompt_tokens,
                            completion_tokens=completion_tokens,
                            cached_tokens=prefix_cache_hit_tokens,
                            embedding_cache_hit_count=embedding_cache_hit_count,
                        ).model_dump(exclude_none=True)
                        times_obj = self._build_times_info([plugin_timing_metrics])
                        if times_obj is not None:
                            times_info = times_obj.model_dump(exclude_none=True)

                    sglext_info = (
                        self._build_spec_tokens_extension([last_output_snapshot])
                        if (
                            request is not None
                            and request.return_spec_tokens_details
                            and last_output_snapshot is not None
                            and i == num_choices - 1
                        )
                        else None
                    )
                    chunk = self._generate_stream_chunk(
                        request_id,
                        model_name,
                        tokenizer,
                        parallel_tool_calls=request.parallel_tool_calls if request else True,
                        finish_reason=finish_reason,
                        usage=usage_info,
                        times=times_info,
                        sglext=sglext_info,
                        choice_index=i,
                        matched_stop=delta.matched_stop,
                        created_time=created_time,
                    )
                    if chunk:
                        yield chunk

            completed = True
        except EngineError as error:
            logger.error(f"Engine error during streaming: {error}")
            yield self.create_streaming_error_response(
                str(error) or "Generation failed",
                "internal_server_error",
                500,
            )
            return
        except ValueError as error:
            if first_iteration:
                raise
            logger.exception(error)
            yield self.create_streaming_error_response(
                f"Streaming validation error: {str(error)}",
                "bad_request_error",
                HTTPStatus.BAD_REQUEST,
            )
        except asyncio.CancelledError:
            logger.info("Streaming cancelled by client")
            raise
        except (RuntimeError, OSError, MemoryError) as error:
            logger.exception(error)
            yield self.create_streaming_error_response(
                "Streaming failed", "internal_server_error", HTTPStatus.INTERNAL_SERVER_ERROR
            )
        except (TypeError, AttributeError) as error:
            logger.exception(error)
            yield self.create_streaming_error_response(
                "Data processing failed", "internal_server_error", HTTPStatus.INTERNAL_SERVER_ERROR
            )
        except Exception as error:  # pylint: disable=broad-except
            logger.exception(error)
            yield self.create_streaming_error_response(
                f"Streaming error: {str(error)}", "internal_server_error", HTTPStatus.INTERNAL_SERVER_ERROR
            )
        finally:
            if not completed:
                engine_stream.abort()

        if completed:
            yield "data: [DONE]\n\n"

    def _build_ksana_chat_request(
        self,
        request: ChatCompletionRequest,
        *,
        conversation: Optional[List[Dict[str, Any]]] = None,
        engine_prompt: Optional[Dict[str, Any]] = None,
        tokenizer: Optional[AnyTokenizer] = None,
        constraint_cache: Optional[Dict[Any, Any]] = None,
    ) -> Dict[str, Any]:
        engine_prompt = engine_prompt or {}
        conversation = conversation or []
        tokenizer = tokenizer or self.tokenizer
        prompt_token_ids = engine_prompt.get("prompt_token_ids", [])
        converter = self._get_request_converter()
        model_tool_constraint = self._get_model_tool_constraint_cached(
            request,
            constraint_cache=constraint_cache,
        )
        ksana_request = converter.convert_chat_completion(
            request,
            model_tool_constraint=model_tool_constraint,
        )

        ksana_request["input_tokens"] = prompt_token_ids
        encoding_adapter = self._get_encoding_adapter()
        replaces_raw_mm = bool(
            encoding_adapter is not None
            and getattr(encoding_adapter, "replaces_raw_multimodal_messages", False)
        )
        if replaces_raw_mm:
            # Adapter input tokens already encode multimodal turns; avoid re-encoding raw messages.
            ksana_request.pop("messages", None)
        if is_multimodal_messages(request.messages):
            multimodal_data = engine_prompt.get("multi_modal_data")
            if replaces_raw_mm:
                if multimodal_data:
                    ksana_request["multimodal_data"] = multimodal_data
            else:
                ksana_request["messages"] = conversation
        max_new_tokens = request.get_effective_max_tokens()
        if max_new_tokens is None:
            max_new_tokens = 8192
            max_model_len = self._get_max_model_len()
            if isinstance(max_model_len, int) and max_model_len > 0:
                max_new_tokens = min(
                    max_new_tokens, max(0, max_model_len - len(prompt_token_ids))
                )
        ksana_request["sampling_config"]["max_new_tokens"] = max(max_new_tokens, 0)
        if self._effective_reasoning_parser_name() is not None:
            reasoning_parser = self._build_reasoning_parser(
                request, tokenizer=tokenizer, tool_call_parser_active=False
            )
            cfg_name = (
                self._raw_reasoning_parser_config_name()
                or self._effective_reasoning_parser_name()
            )
            in_reasoning = bool(
                reasoning_parser and getattr(reasoning_parser.detector, "_in_reasoning", False)
            )
            ksana_request["sampling_config"]["enable_thinking"] = (
                in_reasoning or get_enable_thinking_from_request(request, cfg_name)
            )
            logger.debug(
                "ksana_request enable_thinking: %s",
                ksana_request["sampling_config"]["enable_thinking"],
            )
        for field in (
            "mm_processor_kwargs",
            "chat_template_options",
            "additional_params",
        ):
            if field in engine_prompt:
                ksana_request[field] = engine_prompt[field]
        return ksana_request

    def _convert_to_internal_request(
        self,
        request: ChatCompletionRequest,
        raw_request: Optional[Request] = None,
    ) -> Tuple[Dict[str, Any], ChatCompletionRequest]:
        del raw_request
        if (
            getattr(request, "tool_choice", None) == "auto"
            and not (
                getattr(getattr(self, "config", None), "enable_auto_tool_choice", False)
                and self._has_any_tool_parser()
            )
        ):
            raise ValueError(
                '"auto" tool choice requires '
                "--enable-auto-tool-choice and --tool-call-parser to be set"
            )
        if (
            not envs.KSANA_TRUST_REQUEST_CHAT_TEMPLATE.get()
            and self._has_request_chat_template(request)
        ):
            raise ValueError(
                "Request-level chat_template is disabled when "
                "KSANA_TRUST_REQUEST_CHAT_TEMPLATE is false."
            )
        tokenizer = self.tokenizer
        model_name = self._get_model_name(request.model)
        tool_dicts = (
            None
            if request.tools is None or getattr(request, "tool_choice", None) == "none"
            else [tool.model_dump() for tool in request.tools]
        )
        constraint_cache: Dict[Any, Any] = {}
        conversation, _, engine_prompts = self._process_messages(
            request,
            tokenizer,
            request.messages,
            chat_template=getattr(request, "chat_template", None)
            or getattr(self, "chat_template", None),
            chat_template_content_format=getattr(
                self, "chat_template_content_format", None
            ),
            add_generation_prompt=getattr(request, "add_generation_prompt", True),
            continue_final_message=getattr(request, "continue_final_message", False),
            tool_dicts=tool_dicts,
            documents=getattr(request, "documents", None),
            chat_template_kwargs=getattr(request, "chat_template_kwargs", None),
            truncate_prompt_tokens=getattr(request, "truncate_prompt_tokens", None),
            add_special_tokens=getattr(request, "add_special_tokens", True),
            constraint_cache=constraint_cache,
        )

        prompt_tokens_per_request: List[int] = []
        ksana_requests: List[Dict[str, Any]] = []
        for engine_prompt in engine_prompts:
            prompt_token_ids = engine_prompt.get("prompt_token_ids", [])
            prompt_tokens_per_request.append(len(prompt_token_ids))
            ksana_requests.append(
                self._build_ksana_chat_request(
                    request,
                    conversation=conversation,
                    engine_prompt=engine_prompt,
                    tokenizer=tokenizer,
                    constraint_cache=constraint_cache,
                )
            )

        adapted_request: Dict[str, Any] = {
            "request_id": f"chatcmpl-{uuid.uuid4().hex}",
            "model_name": model_name,
            "tokenizer": tokenizer,
            "conversation": conversation,
            "prompt_tokens_per_request": prompt_tokens_per_request,
            "ksana_requests": ksana_requests,
            "constraint_cache": constraint_cache,
        }
        return adapted_request, request

    async def _execute_chat_requests(
        self,
        adapted_request: Dict[str, Any],
        request: ChatCompletionRequest,
        raw_request: Optional[Request] = None,
    ) -> Union[List[Tuple[Any, Any, Any]], JSONResponse]:
        req_ctx = self._get_trace_context(raw_request) if raw_request else None
        prompt_tokens_per_request = adapted_request["prompt_tokens_per_request"]
        all_outputs: List[Tuple[Any, Any, Any]] = []
        try:
            for i, ksana_request in enumerate(adapted_request["ksana_requests"]):
                status, output, plugin_timing_metrics = await self.llm_server.model.generate(
                    request_dict=ksana_request,
                    req_ctx=req_ctx,
                    streamer=request.stream,
                )
                if not status.OK():
                    logger.error(f"Engine prompt {i + 1} failed: {status.GetMessage()}")
                    continue
                if is_multimodal_messages(request.messages) and not request.stream:
                    if hasattr(output, "input_tokens") and output.input_tokens:
                        prompt_tokens_per_request[i] = len(output.input_tokens)
                all_outputs.append((status, output, plugin_timing_metrics))

            if not all_outputs:
                return self.create_error_response(
                    "All engine prompts failed to generate output",
                    ErrorType.INTERNAL_SERVER_ERROR,
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )
        except ValueError as error:
            logger.exception("Error in request processing")
            return self.create_error_response(
                f"Request processing failed: {str(error)}",
                ErrorType.VALIDATION_ERROR,
                HTTPStatus.BAD_REQUEST,
            )
        return all_outputs

    async def _handle_streaming_request(
        self,
        adapted_request: Dict[str, Any],
        request: ChatCompletionRequest,
        raw_request: Optional[Request] = None,
    ) -> Union[AsyncGenerator[str, None], JSONResponse]:
        outputs_or_err = await self._execute_chat_requests(adapted_request, request, raw_request)
        if isinstance(outputs_or_err, JSONResponse):
            return outputs_or_err

        all_outputs = outputs_or_err
        request_logprobs = getattr(request, "logprobs", False)
        stream_plugin_timing_metrics = all_outputs[0][2] if all_outputs else None
        request_id = adapted_request["request_id"]
        model_name = adapted_request["model_name"]
        tokenizer = adapted_request["tokenizer"]
        conversation = adapted_request["conversation"]
        prompt_tokens_per_request = adapted_request["prompt_tokens_per_request"]
        constraint_cache = adapted_request["constraint_cache"]

        failed_indices = [
            idx for idx, (status, _, __) in enumerate(all_outputs) if not status.OK()
        ]
        if failed_indices:
            logger.warning(f"Outputs failed at indices: {failed_indices}")
        valid_outputs = [
            output for status, output, _ in all_outputs if status.OK()
        ]
        valid_prompt_tokens = (
            [
                prompt_tokens_per_request[idx]
                for idx, (status, _, __) in enumerate(all_outputs)
                if status.OK()
            ]
            if failed_indices and len(prompt_tokens_per_request) == len(all_outputs)
            else prompt_tokens_per_request
        )
        if len(valid_outputs) == 1:
            output_stream = valid_outputs[0]
        else:
            async def _iter_valid_outputs():
                for output in valid_outputs:
                    async for item in output:
                        yield item
            output_stream = _iter_valid_outputs()

        async def stream_generator():
            stream_kwargs: Dict[str, Any] = {
                "plugin_timing_metrics": stream_plugin_timing_metrics,
            }
            if "_generate_chat_stream" not in self.__dict__:
                stream_kwargs["constraint_cache"] = constraint_cache
            async for chunk in self._generate_chat_stream(
                output_stream,
                request_id,
                model_name,
                tokenizer,
                request_logprobs,
                request,
                conversation,
                valid_prompt_tokens,
                **stream_kwargs,
            ):
                yield chunk

        generator = stream_generator()
        try:
            first_chunk = await generator.__anext__()
        except StopAsyncIteration:
            async def empty_stream() -> AsyncGenerator[str, None]:
                if False:
                    yield ""
            return empty_stream()
        except ValueError as error:
            return self.create_error_response(
                str(error),
                ErrorType.VALIDATION_ERROR,
                HTTPStatus.BAD_REQUEST,
            )

        async def prepend_first_chunk() -> AsyncGenerator[str, None]:
            yield first_chunk
            async for chunk in generator:
                yield chunk

        return prepend_first_chunk()

    async def _handle_non_streaming_request(
        self,
        adapted_request: Dict[str, Any],
        request: ChatCompletionRequest,
        raw_request: Optional[Request] = None,
    ) -> Union[ChatCompletionResponse, JSONResponse]:
        outputs_or_err = await self._execute_chat_requests(adapted_request, request, raw_request)
        if isinstance(outputs_or_err, JSONResponse):
            return outputs_or_err

        full_kwargs: Dict[str, Any] = {}
        if "_build_chat_response" not in self.__dict__:
            full_kwargs["constraint_cache"] = adapted_request["constraint_cache"]
        return await self._build_chat_response(
            outputs_or_err,
            adapted_request["request_id"],
            adapted_request["model_name"],
            request,
            adapted_request["conversation"],
            adapted_request["tokenizer"],
            adapted_request["prompt_tokens_per_request"],
            **full_kwargs,
        )

    async def create_chat_completion(
        self,
        request: ChatCompletionRequest,
        raw_request: Optional[Request] = None,
    ) -> Union[AsyncGenerator[str, None], ChatCompletionResponse, JSONResponse]:
        return await self.handle_request(request, raw_request)

    def _adjust_request_for_tool_parser(
        self,
        request: ChatCompletionRequest,
        tool_parser: Optional[str] = None,
        *,
        constraint_cache: Optional[dict[Any, Any]] = None,
    ) -> ChatCompletionRequest:
        """Adjust decoding token flags so native tool/channel markers remain visible."""
        if not isinstance(tool_parser, str) or not tool_parser:
            return request

        resolved = resolve_tool_call_parser_name(tool_parser)
        if resolved == "kimi_k3":
            request.skip_special_tokens = False
            if hasattr(request, "spaces_between_special_tokens"):
                request.spaces_between_special_tokens = False
            ctk = getattr(request, "chat_template_kwargs", None)
            if isinstance(ctk, dict) and "spaces_between_special_tokens" in ctk:
                request.chat_template_kwargs = {
                    **ctk,
                    "spaces_between_special_tokens": False,
                }
            return request

        has_tools = bool(self._effective_tools(request))
        if resolved in ("deepseekv3", "deepseekv31"):
            if has_tools and getattr(request, "tool_choice", None) != "none":
                constraint = self._get_model_tool_constraint_cached(
                    request,
                    tool_parser_name=resolved,
                    enable_auto_tool_choice=True,
                    constraint_cache=constraint_cache,
                )
                if constraint is not None and constraint[0] in (
                    "structural_tag",
                    "full_assistant_ebnf",
                ):
                    request.skip_special_tokens = False
            return request

        if resolved in FunctionCallParser.ToolCallParserEnum:
            if has_tools and getattr(request, "tool_choice", None) != "none":
                request.skip_special_tokens = False
        return request

    def _process_messages(
        self,
        request: ChatLikeRequest,
        tokenizer: Optional[AnyTokenizer] = None,
        messages: Optional[list[ChatCompletionMessageParam]] = None,
        chat_template: Optional[str] = None,
        chat_template_content_format: Optional[ChatTemplateContentFormatOption] = None,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        tool_dicts: Optional[list[dict[str, Any]]] = None,
        documents: Optional[list[dict[str, str]]] = None,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
        truncate_prompt_tokens: Optional[Annotated[int, Field(ge=1)]] = None,
        add_special_tokens: bool = False,
        constraint_cache: Optional[dict[Any, Any]] = None,
    ) -> tuple[list[dict[str, Any]], Sequence[RequestPrompt], list[Any]]:
        if tokenizer is None:
            tokenizer = self.tokenizer
        if messages is None:
            messages = request.messages
        if not messages:
            raise ValueError("Messages cannot be empty. At least one message is required.")

        messages = messages_to_dicts(messages)
        model_config = self.llm_server.engine_args
        encoding_adapter = self._get_encoding_adapter()
        adapter_handles_mm = bool(
            encoding_adapter is not None
            and getattr(encoding_adapter, "replaces_raw_multimodal_messages", False)
        )

        if is_multimodal_messages(messages) and not adapter_handles_mm:
            if not has_multimodal_plugin(self.llm_server):
                raise ValueError(
                    "Multimodal content (image_url/video_url/audio_url) is not supported "
                    "by this model. Please use a multimodal model or remove multimodal content "
                    "from the request."
                )
            logger.debug("Detected multimodal request, skipping chat template processing")
            conversation, engine_prompt = build_multimodal_engine_prompt(
                request,
                messages=messages,
                model_config=model_config,
                tokenizer=tokenizer,
                chat_template=chat_template,
                chat_template_content_format=chat_template_content_format,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
                tool_dicts=tool_dicts,
                documents=documents,
                chat_template_kwargs=chat_template_kwargs,
                truncate_prompt_tokens=truncate_prompt_tokens,
                add_special_tokens=add_special_tokens,
                max_model_len=self._get_max_model_len(),
            )
            return conversation, [], [engine_prompt]

        config = getattr(self, "config", None)
        maybe_normalize_hunyuan_reasoning_effort(
            request,
            reasoning_parser=getattr(config, "reasoning_parser", None),
            tokenizer=tokenizer,
            chat_template=chat_template,
        )

        mm_data = None
        request_prompt: Union[str, list[int]]

        if encoding_adapter is not None:
            conversation = list(messages)
            thinking = bool(
                (getattr(request, "chat_template_kwargs", None) or {}).get("thinking", False)
            )
            image_data: list[Any] = []
            request_prompt = encoding_adapter.encode_messages(
                messages=conversation,
                request=request,
                tools=tool_dicts,
                thinking=thinking,
                image_data=image_data,
            )
            format_mm = getattr(encoding_adapter, "format_multimodal_data", None)
            if callable(format_mm):
                mm_data = format_mm(image_data)
        else:
            conversation, request_prompt, _ = self._apply_jinja_template(
                request=request,
                messages=messages,
                model_config=model_config,
                tokenizer=tokenizer,
                chat_template=chat_template,
                chat_template_content_format=chat_template_content_format,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
                tool_dicts=tool_dicts,
                documents=documents,
                chat_template_kwargs=chat_template_kwargs,
            )

        if getattr(request, "debug_mode", False):
            logger.info(f"original messages: {messages}")
            logger.info(f"apply hf chat template Prompt text: {request_prompt}")

        configured_tool = (
            self._effective_tool_call_parser_name()
            if hasattr(self, "_effective_tool_call_parser_name")
            else getattr(getattr(self, "config", None), "tool_call_parser", None)
        )
        should_parse_tools = (
            bool(configured_tool)
            and bool(getattr(getattr(self, "config", None), "enable_auto_tool_choice", False))
            and hasattr(request, "tool_choice")
            and request.tool_choice != "none"
        )

        if should_parse_tools:
            if not isinstance(request, ChatCompletionRequest):
                raise NotImplementedError(
                    "Tool usage is only supported for Chat Completions API"
                )

            if constraint_cache is not None and "_adjust_request_for_tool_parser" not in self.__dict__:
                request = self._adjust_request_for_tool_parser(
                    request, configured_tool, constraint_cache=constraint_cache
                )
            else:
                request = self._adjust_request_for_tool_parser(request, configured_tool)

        engine_prompt = self._tokenize_prompt(
            request=request,
            tokenizer=tokenizer,
            request_prompt=request_prompt,
            mm_data=mm_data,
            truncate_prompt_tokens=truncate_prompt_tokens,
            add_special_tokens=add_special_tokens,
        )
        return conversation, [request_prompt], [engine_prompt]

    def _apply_jinja_template(
        self,
        *,
        request: ChatLikeRequest,
        messages: list[dict[str, Any]],
        model_config: Any,
        tokenizer: AnyTokenizer,
        chat_template: Optional[str],
        chat_template_content_format: Optional[ChatTemplateContentFormatOption],
        add_generation_prompt: bool,
        continue_final_message: bool,
        tool_dicts: Optional[list[dict[str, Any]]],
        documents: Optional[list[dict[str, str]]],
        chat_template_kwargs: Optional[dict[str, Any]],
    ) -> tuple[list[Any], Union[str, list[int]], Any]:
        effective_format = chat_template_content_format
        raw_template = chat_template or getattr(tokenizer, "chat_template", None)
        if (effective_format in (None, "auto")) and isinstance(raw_template, str):
            detected_fmt = detect_jinja_template_content_format(raw_template)
            if detected_fmt in ("string", "openai"):
                effective_format = detected_fmt
        resolved_content_format = resolve_chat_template_content_format(
            chat_template,
            tool_dicts,
            effective_format,
            tokenizer,
            trust_remote_code=getattr(model_config, "trust_remote_code", True),
        )

        conversation, _ = parse_chat_messages_futures(
            messages,
            model_config,
            tokenizer,
            content_format=resolved_content_format,
        )
        if isinstance(raw_template, str) and not jinja_template_may_reorder_tool_results(
            raw_template
        ):
            conversation = self._canonicalize_tool_message_order(conversation)

        _chat_template_kwargs: dict[str, Any] = dict(
            chat_template=chat_template,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
            tools=tool_dicts,
            documents=documents,
        )
        _chat_template_kwargs.update(chat_template_kwargs or {})

        reasoning_effort = getattr(request, "reasoning_effort", None)
        if reasoning_effort is not None:
            _chat_template_kwargs["reasoning_effort"] = reasoning_effort

        if isinstance(tokenizer, MistralTokenizer):
            request_prompt = apply_mistral_chat_template(
                tokenizer,
                messages=messages,
                **_chat_template_kwargs,
            )
        else:
            request_prompt = apply_hf_chat_template(
                tokenizer,
                trust_remote_code=getattr(model_config, "trust_remote_code", True),
                conversation=conversation,
                **_chat_template_kwargs,
            )
        return conversation, request_prompt, None

    def _tokenize_prompt(
        self,
        *,
        request: ChatLikeRequest,
        tokenizer: AnyTokenizer,
        request_prompt: Union[str, list[int]],
        mm_data: Any,
        truncate_prompt_tokens: Optional[int],
        add_special_tokens: bool,
    ) -> dict[str, Any]:
        if isinstance(request_prompt, str):
            use_cache = envs.KSANA_ENABLE_CHAT_TEMPLATE_CACHE.get()
            cache = getattr(self, "_chat_template_cache", None)
            if use_cache and cache is not None:
                cache_lock = getattr(self, "_chat_template_cache_lock", None) or nullcontext()
                cache_key = (request_prompt, truncate_prompt_tokens, add_special_tokens)
                with cache_lock:
                    cached = cache.get(cache_key)
                    if cached is not None:
                        cache.move_to_end(cache_key)
                if cached is not None:
                    prompt_inputs = self._validate_input(
                        request, list(cached[0]), request_prompt
                    )
                else:
                    prompt_inputs = self._tokenize_prompt_input(
                        request,
                        tokenizer,
                        request_prompt,
                        truncate_prompt_tokens=truncate_prompt_tokens,
                        add_special_tokens=add_special_tokens,
                    )
                    max_cache_size = max(1, envs.KSANA_CHAT_TEMPLATE_CACHE_MAX_SIZE.get())
                    with cache_lock:
                        cache[cache_key] = (
                            tuple(prompt_inputs["prompt_token_ids"]),
                            request_prompt,
                        )
                        cache.move_to_end(cache_key)
                        while len(cache) > max_cache_size:
                            cache.popitem(last=False)
            else:
                prompt_inputs = self._tokenize_prompt_input(
                    request,
                    tokenizer,
                    request_prompt,
                    truncate_prompt_tokens=truncate_prompt_tokens,
                    add_special_tokens=add_special_tokens,
                )
        else:
            assert is_list_of(request_prompt, int), (
                "Prompt has to be either a string or a list of token ids"
            )
            prompt_inputs = self._normalize_prompt_tokens_to_input(
                request,
                tokenizer,
                request_prompt,
                truncate_prompt_tokens,
                decode_prompt=False,
            )

        engine_prompt: dict[str, Any] = {
            "prompt_token_ids": prompt_inputs["prompt_token_ids"],
        }
        if mm_data:
            engine_prompt["multi_modal_data"] = mm_data
        if hasattr(request, "mm_processor_kwargs") and request.mm_processor_kwargs is not None:
            engine_prompt["mm_processor_kwargs"] = request.mm_processor_kwargs
        return engine_prompt

    def get_chat_request_role(self, request: ChatCompletionRequest) -> str:
        if request.add_generation_prompt:
            return self.response_role
        last_message = request.messages[-1]
        if isinstance(last_message, dict):
            return last_message["role"]
        return last_message.role

    async def _build_chat_response(
        self,
        all_outputs: List[Tuple[Any, Any, Any]],
        request_id: str,
        model_name: str,
        request: Optional[ChatCompletionRequest] = None,
        conversation: Optional[List[Any]] = None,
        tokenizer: Optional[Any] = None,
        prompt_tokens_per_request: Optional[List[int]] = None,
        uses_model_structural_tag: Optional[bool] = None,
        constraint_cache: Optional[dict[Any, Any]] = None,
    ) -> Union[ChatCompletionResponse, JSONResponse]:
        choices = []
        id_type = self._resolve_tool_call_id_type()
        if id_type in ("kimi_k2", "kimi_k3"):
            initial_history_tool_call_cnt = get_history_tool_calls_cnt(conversation)
        else:
            initial_history_tool_call_cnt = 0

        total_completion_tokens = 0
        role = self.get_chat_request_role(request) if request else "assistant"
        uses_model_structural_tag = self._resolve_uses_model_structural_tag(
            request,
            uses_model_structural_tag=uses_model_structural_tag,
            constraint_cache=constraint_cache,
        )
        cached_tokens_list = [0] * len(all_outputs)
        embedding_cache_hit_counts = [0] * len(all_outputs)

        request_logprobs = getattr(request, "logprobs", False) if request else False
        top_logprobs = getattr(request, "top_logprobs", 0) if request_logprobs else 0

        encoding_output = self._encoding_output() if request is not None else None
        effective_tools = self._effective_tools(request) if request is not None else []
        tool_call_parser_active = self._tool_call_parsing_active(
            request, uses_model_structural_tag=uses_model_structural_tag
        )
        active_tokenizer = tokenizer or self.tokenizer
        tool_parser_name = self._effective_tool_call_parser_name()
        no_stop_trim = bool(getattr(request, "no_stop_trim", False)) if request is not None else False
        stop_token_ids = self._resolve_stop_token_ids(request, active_tokenizer)

        try:
            for output_index, (status, output, pt) in enumerate(all_outputs):
                if status.OK() and hasattr(output, "prefix_cache_hit_tokens"):
                    cached_tokens_list[output_index] = output.prefix_cache_hit_tokens
                    cached_tokens_list[output_index] += getattr(
                        output, "global_cache_ext_tokens", 0
                    )
                if status.OK():
                    embedding_cache_hit_counts[output_index] = max(
                        getattr(output, "embedding_cache_hit_count", 0) or 0,
                        getattr(pt, "embedding_cache_hit_count", 0) or 0,
                    )

            candidates = (
                (status, output, choice_index)
                for status, output, _ in all_outputs
                for choice_index in range(max(1, len(getattr(output, "output_tokens", []))))
            )

            for i, (status, output, choice_index) in enumerate(candidates):
                history_tool_call_cnt = initial_history_tool_call_cnt
                if not status.OK():
                    error_message = f"Error: {status.GetMessage()}"
                    logger.warning(f"Output {i+1} has error status: {error_message}")
                    choices.append(
                        ChatCompletionResponseChoice(
                            index=i,
                            message=ChatMessage(role=role, content=error_message),
                            finish_reason="error",
                        )
                    )
                    continue

                output_tokens = (
                    list(output.output_tokens[choice_index])
                    if getattr(output, "output_tokens", None)
                    else []
                )
                finish_reason = determine_finish_reason(output, choice_index=choice_index)
                matched_stop = extract_matched_stop(output, choice_index=choice_index)
                output_tokens, matched_stop = trim_trailing_stop_token(
                    output_tokens,
                    finish_reason=finish_reason,
                    matched_stop=matched_stop,
                    stop_token_ids=stop_token_ids,
                    no_stop_trim=no_stop_trim,
                )

                output_logprobs = None
                if getattr(output, "logprobs", None):
                    output_logprobs = await self._process_response_logprobs(
                        output,
                        choice_index=choice_index,
                        output_tokens=output_tokens,
                        top_logprobs=top_logprobs,
                        tokenizer=active_tokenizer,
                        request_id=request_id,
                        log_choice_index=i,
                    )

                # -------- Route 1: DeepSeekRecipe token-level output --------
                if encoding_output is not None and request is not None:
                    parse_tools = bool(
                        tool_call_parser_active
                        or (
                            self._has_any_tool_parser()
                            and effective_tools
                            and request.tool_choice != "none"
                            and getattr(
                                getattr(self, "config", None), "enable_auto_tool_choice", False
                            )
                        )
                    )
                    reasoning_content, content, parsed_calls, finish_reason = (
                        encoding_output.parse_chat_response(
                            request=request,
                            output_ids=output_tokens,
                            finish_reason=finish_reason or "stop",
                            parse_tool_calls=parse_tools,
                            tool_call_id_type=id_type,
                            history_tool_calls_cnt=history_tool_call_cnt,
                            matched_stop=matched_stop,
                        )
                    )
                    message = ChatMessage(
                        role=role,
                        reasoning_content=reasoning_content,
                        content=content,
                        tool_calls=parsed_calls or None,
                    )

                # -------- Route 2/3: Decode -> Stage 1 Reasoning -> Stage 2 Tool Parsing --------
                else:
                    skip_special = (
                        bool(getattr(request, "skip_special_tokens", True))
                        if request is not None
                        else False
                    )
                    spaces_between = self._resolve_spaces_between_special_tokens(request)
                    detok = IncrementalDetokenizer(
                        active_tokenizer,
                        skip_special_tokens=skip_special,
                        spaces_between_special_tokens=spaces_between,
                    )
                    full_output_text = (detok.decode(output_tokens) + detok.flush()).rstrip("\ufffd")

                    # Stage 1: Reasoning separation
                    reasoning_parser = self._build_reasoning_parser(
                        request,
                        tokenizer=active_tokenizer,
                        tool_call_parser_active=tool_call_parser_active,
                    )
                    if reasoning_parser is not None:
                        if getattr(request, "separate_reasoning", True) if request else True:
                            reasoning_content, content = reasoning_parser.parse_non_stream(
                                full_output_text
                            )
                            reasoning_content = reasoning_content or None
                            content = content if content is not None else ""
                        else:
                            reasoning_content = None
                            content = full_output_text

                    else:
                        reasoning_content = None
                        content = full_output_text

                    if (
                        request is not None
                        and not getattr(request, "separate_reasoning", True)
                        and reasoning_content
                    ):
                        content = reasoning_content + (content or "")
                        reasoning_content = None

                    message, finish_reason = self._build_non_streaming_tool_message(
                        request=request,
                        role=role,
                        reasoning_content=reasoning_content,
                        content=content,
                        finish_reason=finish_reason,
                        uses_model_structural_tag=uses_model_structural_tag,
                        effective_tools=effective_tools,
                        tool_parser_name=tool_parser_name,
                        tokenizer=active_tokenizer,
                        history_tool_call_cnt=history_tool_call_cnt,
                    )

                if request and request.parallel_tool_calls is False and message.tool_calls:
                    message.tool_calls = message.tool_calls[:1]

                choices.append(
                    ChatCompletionResponseChoice(
                        index=i,
                        message=message,
                        finish_reason=finish_reason or "stop",
                        logprobs=output_logprobs,
                        matched_stop=matched_stop,
                    )
                )
                total_completion_tokens += len(output_tokens)

            if not choices:
                choices.append(
                    ChatCompletionResponseChoice(
                        index=0,
                        message=ChatMessage(role=role, content="No valid outputs generated"),
                        finish_reason="error",
                    )
                )

            if request and request.echo:
                last_msg_content = ""
                last_msg = message_to_dict(conversation[-1]) if conversation else None
                if (
                    last_msg
                    and "content" in last_msg
                    and last_msg.get("role") == role
                ):
                    last_msg_content = self._extract_echo_text(last_msg["content"])
                for choice in choices:
                    choice.message.content = last_msg_content + (choice.message.content or "")

            if prompt_tokens_per_request:
                total_prompt_tokens = sum(prompt_tokens_per_request[: len(all_outputs)])
            else:
                total_prompt_tokens = 0

            total_cached_tokens = sum(cached_tokens_list)
            total_embedding_cache_hits = sum(embedding_cache_hit_counts)

            usage = self._build_usage_info(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                cached_tokens=total_cached_tokens,
                embedding_cache_hit_count=total_embedding_cache_hits,
            )
            times = self._build_times_info([pt for _, _, pt in all_outputs])

            response = ChatCompletionResponse(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=model_name,
                choices=choices,
                usage=usage,
                times=times,
                sglext=(
                    self._build_spec_tokens_extension(
                        [output for status, output, _ in all_outputs if status.OK()]
                    )
                    if request.return_spec_tokens_details
                    else None
                ),
            )
            return ChatCompletionResponse(**response.model_dump(exclude_none=True))

        except (ValueError, TypeError, AttributeError) as error:
            logger.error(f"Error in full response generation: {error}")
            return self.create_error_response(
                f"Response generation failed: {str(error)}",
                ErrorType.INTERNAL_SERVER_ERROR,
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def _should_stream_with_auto_tool_parsing(self, request: ChatCompletionRequest):
        return (
            bool(self._effective_tools(request))
            and self._has_any_tool_parser()
            and getattr(getattr(self, "config", None), "enable_auto_tool_choice", False)
            and request.tool_choice in ["auto", None]
        )

    def _validate_request(self, request: ChatCompletionRequest) -> Optional[str]:
        if not getattr(request, "messages", None):
            return "Messages cannot be empty."

        if getattr(request, "return_flat_raw_output_top_logprobs", False) and not getattr(
            request, "return_meta_info", False
        ):
            return "return_flat_raw_output_top_logprobs requires return_meta_info=true."

        encoding_adapter = self._get_encoding_adapter()
        if encoding_adapter is not None:
            encoding_error = encoding_adapter.validate_request(request)
            if encoding_error:
                return encoding_error

        effective_tools = self._effective_tools(request)
        tool_choice = getattr(request, "tool_choice", None)
        if isinstance(tool_choice, str) and tool_choice.lower() == "required" and not effective_tools:
            return "Tools cannot be empty if tool choice is set to required."

        if tool_choice is not None and not isinstance(tool_choice, str):
            if not effective_tools:
                return "Tools cannot be empty if tool choice is set to a specific tool."
            tool_name = tool_choice.function.name
            if not any(tool.function.name == tool_name for tool in effective_tools):
                return f"Tool '{tool_name}' not found in tools list."

        if getattr(request, "_message_tools_indices", ()):
            names = [tool.function.name for tool in effective_tools]
            if len(names) != len(set(names)):
                return "Tool names must be unique across request and message tools."

        for i, tool in enumerate(effective_tools):
            params = getattr(tool.function, "parameters", None)
            if params is None:
                continue
            schema_err = validate_tool_parameters_schema(params, tool_index=i)
            if schema_err is not None:
                return schema_err

        rf = getattr(request, "response_format", None)
        if rf is not None and getattr(rf, "type", None) == "json_schema":
            schema = getattr(rf.json_schema, "schema_", None)
            if schema is None:
                return "schema_ is required for json_schema response format request."

        ignored_fields = []
        if getattr(request, "min_p", None) is not None:
            ignored_fields.append("min_p")
        stop_regex = getattr(request, "stop_regex", None)
        if stop_regex not in (None, "", []):
            ignored_fields.append("stop_regex")
        if getattr(request, "custom_params", None) is not None:
            ignored_fields.append("custom_params")
        if ignored_fields:
            logger.info(
                "Ignoring sampling parameter(s) unsupported by engine: %s",
                ", ".join(ignored_fields),
            )

        if (
            not envs.KSANA_TRUST_REQUEST_CHAT_TEMPLATE.get()
            and self._has_request_chat_template(request)
        ):
            return (
                "Request-level chat_template is disabled when "
                "KSANA_TRUST_REQUEST_CHAT_TEMPLATE is false."
            )
        top_lp_err = self._top_logprobs_error(
            "top_logprobs", getattr(request, "top_logprobs", None)
        )
        if top_lp_err is not None:
            return top_lp_err

        return None

    @staticmethod
    def _has_request_chat_template(request: Any) -> bool:
        if getattr(request, "chat_template", None) is not None:
            return True
        ctk = getattr(request, "chat_template_kwargs", None)
        return isinstance(ctk, dict) and ctk.get("chat_template") is not None

    @staticmethod
    def _resolve_spaces_between_special_tokens(request: Any) -> bool:
        if request is None:
            return True
        ctk = getattr(request, "chat_template_kwargs", None)
        if isinstance(ctk, dict) and ctk.get("spaces_between_special_tokens") is not None:
            return bool(ctk["spaces_between_special_tokens"])
        return bool(getattr(request, "spaces_between_special_tokens", True))

    def _resolve_tool_parser_name_for_constraint(self) -> Optional[str]:
        return self._effective_tool_call_parser_name() or getattr(
            getattr(self, "config", None), "tool_call_parser", None
        )

    async def _process_response_logprobs(
        self,
        output: Any,
        *,
        choice_index: int,
        output_tokens: list[int],
        top_logprobs: int,
        tokenizer: AnyTokenizer,
        request_id: str,
        log_choice_index: int,
    ) -> Optional[ChoiceLogprobs]:
        try:
            loop = asyncio.get_running_loop()
            fn = partial(
                self._convert_choice_logprobs,
                output.logprobs[choice_index:choice_index + 1],
                token_ids=output_tokens,
                top_logprobs=top_logprobs,
                tokenizer=tokenizer,
            )
            return await loop.run_in_executor(None, fn)
        except (IndexError, KeyError, TypeError, ValueError) as error:
            logger.warning(f"Failed to process logprobs: {error}")
            return None
        except asyncio.CancelledError:
            logger.warning(
                "Logprobs conversion was cancelled for req_id=%s index=%d",
                request_id,
                log_choice_index,
            )
            raise

    def _build_non_streaming_tool_message(
        self,
        *,
        request: Optional[ChatCompletionRequest],
        role: str,
        reasoning_content: Optional[str],
        content: Optional[str],
        finish_reason: Optional[str],
        uses_model_structural_tag: bool,
        effective_tools: list[Any],
        tool_parser_name: Optional[str],
        tokenizer: AnyTokenizer,
        history_tool_call_cnt: int,
    ) -> tuple[ChatMessage, Optional[str]]:
        enable_auto = bool(getattr(getattr(self, "config", None), "enable_auto_tool_choice", False))
        has_parser = self._has_any_tool_parser()

        if request is None or (
            (not enable_auto or not has_parser)
            and not isinstance(request.tool_choice, ToolChoice)
            and request.tool_choice != "required"
        ):
            return (
                ChatMessage(role=role, reasoning_content=reasoning_content, content=content),
                finish_reason,
            )

        if isinstance(request.tool_choice, ToolChoice) and not uses_model_structural_tag:
            # The legacy named-tool path expects the model to emit the
            # arguments object as JSON. Do not hand non-JSON text to clients as
            # ``arguments``; fall back to a normal content message instead,
            # matching the required path's validation behavior.
            arguments = None
            if content:
                try:
                    # Only the leading JSON value is validated: with
                    # no_stop_trim=True the matched EOS may remain after it,
                    # and that trailing token must stay in `arguments`.
                    parsed_arguments, _ = json.JSONDecoder().raw_decode(
                        content.lstrip()
                    )
                except (TypeError, ValueError):
                    parsed_arguments = None
                if isinstance(parsed_arguments, dict):
                    # Keep the model's original bytes; only the shape is
                    # validated here.
                    arguments = content
            if arguments is None:
                return (
                    ChatMessage(
                        role=role,
                        reasoning_content=reasoning_content,
                        content=content,
                    ),
                    finish_reason,
                )
            tool_call = ToolCall(
                id=self._process_tool_call_id(
                    request.tool_choice.function.name,
                    history_tool_call_cnt,
                ),
                function=FunctionResponse(
                    name=request.tool_choice.function.name,
                    arguments=arguments,
                ),
                type="function",
            )
            return (
                ChatMessage(
                    role=role,
                    reasoning_content=reasoning_content,
                    tool_calls=[tool_call],
                ),
                "tool_calls",
            )

        if request.tool_choice == "required" and not uses_model_structural_tag:
            if content is None:
                return (
                    ChatMessage(role=role, reasoning_content=reasoning_content, content=""),
                    finish_reason,
                )
            parsed_defs = TypeAdapter(list[Function]).validate_json(content)
            if request.parallel_tool_calls is False and parsed_defs:
                parsed_defs = parsed_defs[:1]
            built_calls = [
                ToolCall(
                    id=self._process_tool_call_id(tc.name, history_tool_call_cnt + idx),
                    function=FunctionResponse(
                        name=tc.name,
                        arguments=json.dumps(tc.parameters, ensure_ascii=False),
                    ),
                )
                for idx, tc in enumerate(parsed_defs)
            ]
            return (
                ChatMessage(
                    role=role,
                    reasoning_content=reasoning_content,
                    content="",
                    tool_calls=built_calls or None,
                ),
                "tool_calls",
            )

        if (
            request.tool_choice != "none"
            and effective_tools
            and enable_auto
            and has_parser
            and (request.tool_choice in ("auto", None) or uses_model_structural_tag)
            and content is not None
            and tool_parser_name is not None
        ):
            fcp = FunctionCallParser(
                effective_tools,
                tool_parser_name,
                tokenizer=tokenizer,
                tool_choice=request.tool_choice,
            )
            normal_text, call_info_list = fcp.parse_non_stream(content)
            if call_info_list:
                if request.parallel_tool_calls is False:
                    call_info_list = call_info_list[:1]
                built_calls = [
                    ToolCall(
                        id=self._process_tool_call_id(ci.name, history_tool_call_cnt + idx),
                        function=FunctionResponse(
                            name=ci.name,
                            arguments=ci.parameters,
                        ),
                    )
                    for idx, ci in enumerate(call_info_list)
                ]
                return (
                    ChatMessage(
                        role=role,
                        reasoning_content=reasoning_content,
                        content=normal_text,
                        tool_calls=built_calls,
                    ),
                    "tool_calls" if finish_reason == "stop" else finish_reason,
                )
            return (
                ChatMessage(role=role, reasoning_content=reasoning_content, content=normal_text),
                finish_reason,
            )

        return (
            ChatMessage(role=role, reasoning_content=reasoning_content, content=content),
            finish_reason,
        )

    def _resolve_uses_model_structural_tag(
        self,
        request: Optional[ChatCompletionRequest],
        *,
        uses_model_structural_tag: Optional[bool] = None,
        constraint_cache: Optional[dict[Any, Any]] = None,
    ) -> bool:
        if uses_model_structural_tag is not None:
            return uses_model_structural_tag
        if request is None:
            return False
        if constraint_cache is not None and "_uses_model_structural_tag" not in self.__dict__:
            return bool(
                self._uses_model_structural_tag(
                    request, constraint_cache=constraint_cache
                )
            )
        return bool(self._uses_model_structural_tag(request))

    def _uses_model_structural_tag(
        self,
        request: ChatCompletionRequest,
        *,
        constraint_cache: Optional[dict[Any, Any]] = None,
    ) -> bool:
        tool_parser_name = self._resolve_tool_parser_name_for_constraint()
        if not tool_parser_name:
            return False
        constraint = self._get_model_tool_constraint_cached(
            request,
            tool_parser_name=tool_parser_name,
            enable_auto_tool_choice=bool(
                getattr(getattr(self, "config", None), "enable_auto_tool_choice", False)
            ),
            constraint_cache=constraint_cache,
        )
        return (
            constraint is not None
            and constraint[0] in ("structural_tag", "full_assistant_ebnf")
        )
