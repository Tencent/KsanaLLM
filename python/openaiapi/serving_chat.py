# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ==============================================================================
# Adapted from vLLM project
# [vLLM Project]
# Ref:
# https://github.com/vllm-project/vllm/blob/v0.9.1/vllm/entrypoints/openai/serving_chat.py
# ==============================================================================
"""
OpenAI Chat Completions API服务实现
"""

import asyncio
import json
import re
import time
import uuid
from functools import lru_cache
from http import HTTPStatus
from typing import Any, AsyncGenerator, Dict, Final, List, Optional, Tuple, Union

import partial_json_parser
from fastapi import Request
from fastapi.responses import JSONResponse
from openaiapi.openai_adapter import ErrorType, KsanaOpenAIServing, OpenAIConfig
from openaiapi.openai_protocol import (ChatCompletionNamedToolChoiceParam, ChatCompletionRequest,
                                       ChatCompletionResponse, ChatCompletionResponseChoice,
                                       ChatCompletionResponseStreamChoice, ChatCompletionStreamResponse, ChatMessage,
                                       ChoiceLogprobs, DeltaFunctionCall, DeltaMessage, DeltaToolCall, FunctionCall,
                                       FunctionDefinition, PromptTokenUsageInfo, SglangExtensionInfo,
                                       SpecTokensDetails, TimesInfo, ToolCall, UsageInfo)
from openaiapi.reasoning import ReasoningParser, ReasoningParserManager
from openaiapi.request_converter import RequestConverter
from openaiapi.tool_parsers import ToolParser, ToolParserManager
from openaiapi.tool_parsers.structural_tag import uses_model_tool_structural_tag
from openaiapi.transformers_utils.chat_utils import (AnyTokenizer, ChatTemplateContentFormatOption,
                                                     get_history_tool_calls_cnt, make_tool_call_id)
from openaiapi.utils import (get_enable_thinking_from_request, is_multimodal_messages,
                             split_content_and_tool_calls)
from partial_json_parser.core.options import Allow
from pydantic import TypeAdapter
from utilize.logger import get_logger
from utilize.utils import partial_json_loads

logger = get_logger(__name__)


class KsanaOpenAIServingChat(KsanaOpenAIServing):
    """
    KsanaLLM Chat Completions API实现
    """

    def __init__(self,
                 llm_server,
                 config: Optional[OpenAIConfig] = None,
                 *,
                 reasoning_parser: str = "",
                 tool_parser: Optional[str] = None,
                 chat_template: Optional[str] = None,
                 chat_template_content_format: Optional[ChatTemplateContentFormatOption] = None):
        super().__init__(llm_server, config)

        self.response_role = "assistant"
        self.chat_template = chat_template
        self.chat_template_content_format = chat_template_content_format
        self.tool_call_id_type = 'random'

        self._init_parsers()

    def _init_parsers(self) -> None:
        self.reasoning_parser: Optional[type[ReasoningParser]] = None
        self.tool_parser: Optional[type[ToolParser]] = None
        vocab_dict = self.tokenizer.get_vocab()
        if self.config.reasoning_parser is not None:
            try:
                self.reasoning_parser = (ReasoningParserManager.get_reasoning_parser(self.config.reasoning_parser))
                assert self.reasoning_parser is not None
                self.reasoning_parser.think_start_token_id = vocab_dict.get(self.reasoning_parser.think_start_token)
                self.reasoning_parser.think_end_token_ids = list(
                    self.reasoning_parser.get_engine_think_end_token_ids(self.tokenizer) or [])
                logger.info(f"Reasoning parser '{self.config.reasoning_parser}' initialized successfully")
            except (TypeError, ValueError) as error:
                logger.error(f"Failed to initialize reasoning parser: {error}")

        if self.config.enable_auto_tool_choice:
            try:
                if (self.config.tool_call_parser == 'kimi_k2'):
                    self.tool_call_id_type = 'kimi_k2'
                if (self.config.tool_call_parser == 'kimi_k3'):
                    self.tool_call_id_type = 'kimi_k3'
                self.tool_parser = ToolParserManager.get_tool_parser(self.config.tool_call_parser)
                if hasattr(self.tool_parser, 'tool_calls_start_token'):
                    self.tool_parser.tool_calls_start_token_id = vocab_dict.get(self.tool_parser.tool_calls_start_token)
                if hasattr(self.tool_parser, 'tool_calls_end_token'):
                    self.tool_parser.tool_calls_end_token_id = vocab_dict.get(self.tool_parser.tool_calls_end_token)
                if hasattr(self.tool_parser, 'tool_call_start_token'):
                    self.tool_parser.tool_call_start_token_id = vocab_dict.get(self.tool_parser.tool_call_start_token)
                if hasattr(self.tool_parser, 'tool_call_end_token'):
                    self.tool_parser.tool_call_end_token_id = vocab_dict.get(self.tool_parser.tool_call_end_token)
                logger.info(f"Tool parser '{self.config.tool_call_parser}' initialized successfully")
            except TypeError as error:
                logger.error(f"Failed to initialize tool parser {self.config.tool_call_parser}: {error}")

        if self.config.tool_call_parser == 'deepseek_v32':
            # NOTE(winminkong): The current support is only for the deepseek-v3.2 OpenAI API
            # released on December 1st, 2025.
            self.use_deepseek_v32_encoding = True

        if self.config.tool_call_parser == 'deepseek_v4':
            # NOTE(winminkong): DeepSeek-V4 uses DSML encoding format with
            # thinking mode, reasoning effort, and task support.
            self.use_deepseek_v4_encoding = True

        if self.config.tool_call_parser == 'deepseek_v41':
            # NOTE(winminkong): DeepSeek-V4.1 uses the V4 DSML encoding format with
            # spaced tag names and a numeric reasoning-effort budget.
            self.use_deepseek_v41_encoding = True

        if self.config.tool_call_parser == 'kimi_k3':
            self.use_kimi_k3_encoding = True

    @lru_cache(maxsize=128)
    def _format_message(self, role: str, content: str) -> str:
        role_map = {"system": "System", "user": "User", "assistant": "Assistant"}
        return f"{role_map.get(role, role.capitalize())}: {content}"

    def _messages_to_prompt(self, messages: List[ChatMessage]) -> str:
        formatted_messages = [self._format_message(msg.role, msg.content) for msg in messages]
        formatted_messages.append("Assistant:")
        return "\n".join(formatted_messages)

    def _convert_to_ksana_request(self, request: ChatCompletionRequest) -> Dict[str, Any]:

        converter = RequestConverter(self.config, self.tokenizer)
        if self.use_deepseek_v41_encoding:
            # The prompt and images were already prepared from this validated request.
            # Revalidating the tool history here can block the HTTP event loop.
            return converter.convert_chat_completion(request)

        # NOTE(jinxcwu) 序列化有warning
        request_dict = request.model_dump(by_alias=True, warnings=False)

        # Handle Extra body
        if hasattr(request, '__pydantic_extra__') and request.__pydantic_extra__:
            request_dict.update(request.__pydantic_extra__)

        ksana_request = converter.convert_to_ksana_format(
            request_dict,
            api_type="chat",
        )

        return ksana_request

    def _count_tokens(self, text: str) -> int:
        tokens = self.tokenizer.encode(text)
        return len(tokens)

    def _count_messages_tokens(self, messages: List[ChatMessage]) -> int:
        formatted_prompt = self._messages_to_prompt(messages)
        lines = formatted_prompt.split('\n')
        if lines and lines[-1].strip() == "Assistant:":
            input_prompt = '\n'.join(lines[:-1])
        else:
            input_prompt = formatted_prompt
        return self._count_tokens(input_prompt)

    @staticmethod
    def _build_spec_tokens_extension(outputs: List[Any]) -> SglangExtensionInfo:
        return SglangExtensionInfo(spec_tokens_details=SpecTokensDetails(
            spec_num_correct_drafts=sum(int(getattr(output, "draft_hit_tokens", 0)) for output in outputs),
            spec_num_proposed_drafts=sum(int(getattr(output, "draft_tokens", 0)) for output in outputs),
            spec_verify_ct=sum(int(getattr(output, "draft_verify_ct", 0)) for output in outputs)))

    async def _generate_stream_chunk(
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
    ) -> str:

        if delta_message is not None and parallel_tool_calls is False and delta_message.tool_calls:
            delta_message.tool_calls = [call for call in delta_message.tool_calls if call.index == 0]

        if content is None and finish_reason is None and role is None and delta_message is None and sglext is None:
            return "data: [DONE]\n"

        if delta_message is not None and logprobs is None:
            # filter out empty strings from delta_message
            delta_dict = delta_message.model_dump(exclude_unset=True, exclude_none=True)
            delta_dict = {k: v for k, v in delta_dict.items() if v != ""}

            if not delta_dict and not finish_reason and not usage and not logprobs:
                return ""

            chunk_data = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model_name,
                "choices": [{
                    "index": choice_index,
                    "delta": delta_dict,
                    "finish_reason": finish_reason,
                    "logprobs": logprobs
                }]
            }
            if usage:
                chunk_data["usage"] = usage
            if times:
                chunk_data["times"] = times
            if sglext is not None:
                chunk_data["sglext"] = sglext.model_dump(exclude_none=True)
            return f"data: {json.dumps(chunk_data, ensure_ascii=False)}\n\n"

        converter = RequestConverter(self.config, tokenizer)
        return converter.format_chat_completion_stream_chunk(
            request_id=request_id,
            model_name=model_name,
            content=content,
            role=role,
            finish_reason=finish_reason,
            logprobs=logprobs,
            usage=usage,
            times=times,
            sglext=sglext,
            choice_index=choice_index,
            delta_message=delta_message,
            current_output_token=current_output_token,
            num_output_top_logprobs=num_output_top_logprobs
        )

    async def _generate_stream_chunks(
        self,
        request_id: str,
        model_name: str,
        tokenizer: AnyTokenizer,
        *,
        delta_message: DeltaMessage,
        choice_index: int = 0,
        logprobs: Optional[Dict[str, Any]] = None,
        current_output_token: Optional[List[int]] = None,
        num_output_top_logprobs: Optional[int] = 0,
        parallel_tool_calls: Optional[bool] = True,
    ) -> List[str]:
        if delta_message.content and delta_message.tool_calls:
            head, tail = split_content_and_tool_calls(delta_message)
            chunks: List[str] = []
            head_chunk = await self._generate_stream_chunk(
                request_id,
                model_name,
                tokenizer,
                parallel_tool_calls=parallel_tool_calls,
                logprobs=logprobs,
                delta_message=head,
                choice_index=choice_index,
                current_output_token=current_output_token,
                num_output_top_logprobs=num_output_top_logprobs,
            )
            if head_chunk:
                chunks.append(head_chunk)
            if parallel_tool_calls is False:
                tail.tool_calls = [call for call in tail.tool_calls if call.index == 0]
            if tail.tool_calls:
                tail_chunk = await self._generate_stream_chunk(
                    request_id,
                    model_name,
                    tokenizer,
                    parallel_tool_calls=parallel_tool_calls,
                    delta_message=tail,
                    choice_index=choice_index,
                )
                if tail_chunk:
                    chunks.append(tail_chunk)
            return chunks
        chunk = await self._generate_stream_chunk(
            request_id,
            model_name,
            tokenizer,
            parallel_tool_calls=parallel_tool_calls,
            logprobs=logprobs,
            delta_message=delta_message,
            choice_index=choice_index,
            current_output_token=current_output_token,
            num_output_top_logprobs=num_output_top_logprobs,
        )
        return [chunk] if chunk else []

    async def _chat_completion_stream_generator(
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
    ) -> AsyncGenerator[str, None]:

        created_time = int(time.time())
        chunk_object_type: Final = "chat.completion.chunk"
        first_iteration = True

        # Send response for each token for each request.n (index)
        num_choices = 1 if request.n is None else request.n
        previous_num_tokens = [0] * num_choices
        num_prompt_tokens = 0
        prefix_cache_hit_tokens = 0  # Initialize once for the entire stream
        embedding_cache_hit_count = getattr(plugin_timing_metrics, 'embedding_cache_hit_count', 0) or 0

        last_output = None

        # Determine if we need to use Named tool parser
        if isinstance(request.tool_choice, ChatCompletionNamedToolChoiceParam):
            tool_choice_function_name = request.tool_choice.function.name
            last_step_delta_content = [""] * num_choices
        else:
            tool_choice_function_name = None

        # Determine whether tools are in use with "auto" tool choice
        tool_choice_auto = (
            not tool_choice_function_name
            and self._should_stream_with_auto_tool_parsing(request))
        # 原生文法包含完整模型协议，required/named 和 auto 都交给模型 ToolParser。
        uses_model_structural_tag = self._uses_model_structural_tag(request)

        # Judge if we need to judge accumulated tokens
        previous_token_ids = []
        delta_text = ""  # 初始化 delta_text 变量

        all_previous_token_ids: Optional[list[list[int]]]
        function_name_returned = [False] * num_choices
        if self.tool_call_id_type == 'kimi_k2' or self.tool_call_id_type == 'kimi_k3':
            # Due to Kimi K2 tool call ID using functions.{func_name}:{idx} for its ID
            # Get History tool call count from Prompt to avoid duplicated tool call IDs
            history_tool_call_cnt = get_history_tool_calls_cnt(conversation)
        else:
            history_tool_call_cnt = 0

        history_tool_call_counts = [history_tool_call_cnt] * num_choices
        previous_texts = [""] * num_choices
        all_previous_token_ids = [[]] * num_choices
        if tool_choice_auto or uses_model_structural_tag or self.reasoning_parser:
            # For reasoning parser and tool call all enabled
            added_content_delta_arr = [False] * num_choices
            reasoning_end_arr = [False] * num_choices
            last_step_delta_content = [""] * num_choices
            last_step_delta_content_id = [[] for _ in range(num_choices)]
        elif request.tool_choice == "required":
            all_previous_token_ids = None

        if self.reasoning_parser:
            enable_thinking = get_enable_thinking_from_request(
                request, self.config.reasoning_parser)
            reasoning_parsers: list[Optional[ReasoningParser]] = [
                self.reasoning_parser() for _ in range(num_choices)
            ]
            for reasoning_parser in reasoning_parsers:
                if hasattr(reasoning_parser, "_thinking_enabled"):
                    reasoning_parser._thinking_enabled = enable_thinking
                reasoning_parser._in_reasoning = (
                    reasoning_parser._in_reasoning or enable_thinking
                )

        if (tool_choice_auto or uses_model_structural_tag) and self.tool_parser:
            tool_parsers: list[Optional[ToolParser]] = []
            for _ in range(num_choices):
                parser = self.tool_parser()
                parser.model_structural_tag_enabled = uses_model_structural_tag
                tool_parsers.append(parser)
        else:
            tool_parsers = [None] * num_choices

        stream_options = getattr(request, 'stream_options', None)
        include_usage = False
        if stream_options:
            include_usage = getattr(stream_options, 'include_usage', False)

        completed = False
        try:
            async for output_data in ksana_output_iterator:

                if output_data is None:
                    continue

                if isinstance(output_data, tuple):
                    output_index, ksana_python_output = output_data
                else:
                    output_index = 0
                    ksana_python_output = output_data

                is_error = False
                if hasattr(ksana_python_output, 'finish_status') and ksana_python_output.finish_status:
                    if hasattr(ksana_python_output.finish_status, 'OK') and not ksana_python_output.finish_status.OK():
                        is_error = True

                # If finish_status indicates an error, yield error response and stop
                if is_error:
                    error_msg = ""
                    if hasattr(ksana_python_output.finish_status, 'GetMessage'):
                        error_msg = ksana_python_output.finish_status.GetMessage()
                    converter = RequestConverter(self.config)
                    error_data = converter.format_streaming_error(
                        error_msg or "Generation failed",
                        "internal_server_error", 500
                    )
                    yield error_data
                    return

                # 每次保存最新结果，迭代结束后读取最终快照里的各 choice 原因。
                last_output = ksana_python_output

                # Notice : The Ksana Output is Accumulated mode.
                for i, choice_tokens in enumerate(ksana_python_output.output_tokens):
                    try:
                        reasoning_parser = (
                            reasoning_parsers[i] if self.reasoning_parser else None
                        )
                        current_token_ids = list(choice_tokens)

                        full_text = self.tokenizer.decode(
                            current_token_ids,
                            skip_special_tokens=request.skip_special_tokens,
                            spaces_between_special_tokens=request.spaces_between_special_tokens,
                        ).rstrip('\ufffd')

                        delta_text = ""
                        prev_length = len(previous_texts[i])

                        # update previous

                        previous_text = previous_texts[i]
                        if all_previous_token_ids is not None:
                            previous_token_ids = all_previous_token_ids[i]
                        prev_token_length = len(previous_token_ids)
                        current_text = full_text

                        # calc delta_token_ids
                        output_tokenids = choice_tokens[prev_token_length:]

                        tool_parser_instance = tool_parsers[i]

                        if full_text and len(full_text) > prev_length:
                            delta_text = full_text[prev_length:]
                            previous_texts[i] = full_text

                        if not delta_text and not choice_tokens and \
                                not previous_num_tokens[i]:
                            # Chunked prefill case, don't return empty chunks
                            continue

                        delta_message: Optional[DeltaMessage]

                        if all_previous_token_ids is not None:
                            all_previous_token_ids[i] = current_token_ids

                        # First chunk , response with assistant role, get prompt token ids
                        if first_iteration:
                            first_iteration = False
                            if prompt_tokens_count and output_index < len(prompt_tokens_count):
                                num_prompt_tokens = prompt_tokens_count[output_index]
                            elif prompt_tokens_count and len(prompt_tokens_count) > 0:
                                num_prompt_tokens = prompt_tokens_count[0]
                            else:
                                num_prompt_tokens = 0
                            # For multimodal requests, prompt_token_ids is empty (plugin does tokenization).
                            # Use input_tokens from engine output which reflects the real token count.
                            if is_multimodal_messages(request.messages) and \
                                    hasattr(ksana_python_output, 'input_tokens') \
                                    and ksana_python_output.input_tokens:
                                num_prompt_tokens = len(ksana_python_output.input_tokens)
                            role = self.get_chat_request_role(request)
                            # Read prefix_cache_hit_tokens only once at the beginning
                            if hasattr(ksana_python_output, 'prefix_cache_hit_tokens'):
                                prefix_cache_hit_tokens = ksana_python_output.prefix_cache_hit_tokens
                                prefix_cache_hit_tokens += getattr(ksana_python_output, 'global_cache_ext_tokens', 0)
                            embedding_cache_hit_count = max(
                                embedding_cache_hit_count,
                                getattr(ksana_python_output, 'embedding_cache_hit_count', 0) or 0,
                            )

                            # NOTE num_choices defaults to 1 so this usually executes
                            # once per request
                            for choice_idx in range(num_choices):
                                choice_data = ChatCompletionResponseStreamChoice(
                                    index=choice_idx,
                                    delta=DeltaMessage(
                                        role=role,
                                        content="",
                                    ),
                                    logprobs=None,
                                    finish_reason=None)
                                chunk = ChatCompletionStreamResponse(
                                    id=request_id,
                                    object=chunk_object_type,
                                    created=created_time,
                                    choices=[choice_data],
                                    model=model_name)

                                data = chunk.model_dump_json(exclude_unset=True)
                                yield f"data: {data}\n\n"

                            # Send response to echo the input portion of the
                            # last message
                            if request.echo:
                                last_msg_content: Union[str, list[dict[str, str]]] = ""
                                if conversation and "content" in conversation[-1] \
                                        and conversation[-1].get("role") == role:
                                    last_msg_content = conversation[-1]["content"] or ""

                                if last_msg_content:
                                    for choice_idx in range(num_choices):
                                        choice_data = (
                                            ChatCompletionResponseStreamChoice(
                                                index=choice_idx,
                                                delta=DeltaMessage(
                                                    content=last_msg_content),
                                                logprobs=None,
                                                finish_reason=None))
                                        chunk = ChatCompletionStreamResponse(
                                            id=request_id,
                                            object=chunk_object_type,
                                            created=created_time,
                                            choices=[choice_data],
                                            model=model_name)

                                        data = chunk.model_dump_json(
                                            exclude_unset=True)
                                        yield f"data: {data}\n\n"

                        logger.debug(f"previous_text: {previous_text}")
                        logger.debug(f"delta_text: {delta_text}")
                        # handle streaming deltas for tools with named tool_choice
                        # Skip when native structural tag is active; fall through to
                        # the shared model ToolParser path below.
                        if tool_choice_function_name and not uses_model_structural_tag:
                            if (self.reasoning_parser and reasoning_parser._in_reasoning
                                    and not reasoning_parser.is_reasoning_end(
                                        previous_token_ids)):
                                assert reasoning_parser is not None
                                delta_message = (
                                    reasoning_parser.
                                    extract_reasoning_content_streaming(
                                        previous_text,
                                        current_text,
                                        delta_text,
                                        previous_token_ids,
                                        current_token_ids,
                                        output_tokenids,
                                    ))
                                # When encountering think end id in delta_token_ids,
                                # process the `content`. Only keep 'content',
                                # remove 'reasoning_content'
                                if reasoning_parser.is_reasoning_end(
                                        list(output_tokenids)):
                                    if delta_message and delta_message.content:
                                        # This need to be added to next `delta_text`
                                        last_step_delta_content[i] = delta_message.content
                                        delta_message.content = None
                                    else:
                                        last_step_delta_content[i] = ""
                            else:
                                # Just to add remaining `content`
                                if self.reasoning_parser and last_step_delta_content[i]:
                                    delta_text = last_step_delta_content[i] + delta_text
                                    last_step_delta_content[i] = ""

                                if function_name_returned[i]:
                                    delta_tool_call = DeltaToolCall(
                                        function=DeltaFunctionCall(
                                            arguments=delta_text),
                                        index=0)
                                else:
                                    delta_tool_call = DeltaToolCall(
                                        id=make_tool_call_id(),
                                        type="function",
                                        function=DeltaFunctionCall(
                                            name=tool_choice_function_name,
                                            arguments=delta_text),
                                        index=0)
                                    function_name_returned[i] = True

                                delta_message = DeltaMessage(tool_calls=[
                                    delta_tool_call,
                                ])
                        elif (request and request.tool_choice == "required"
                              and not uses_model_structural_tag):
                            delta_message = None
                            fn_name_returned = function_name_returned[i]
                            if self.reasoning_parser:
                                delta_message = (
                                    reasoning_parser.
                                    extract_reasoning_content_streaming(
                                        previous_text,
                                        current_text,
                                        delta_text,
                                        previous_token_ids,
                                        current_token_ids,
                                        output_tokenids,
                                    ))
                                if delta_message and delta_message.content:
                                    last_step_delta_content[i] += delta_message.content
                                if reasoning_parser._in_reasoning:
                                    delta_message.content = None
                                else:
                                    delta_message = None
                                content = last_step_delta_content[i]

                            else:
                                content = current_text
                            logger.debug(f"required content: {content}")
                            tool_delta_message, function_name_returned[i] \
                                = self.extract_tool_call_required_streaming(
                                previous_text=previous_text,
                                current_text=content,
                                delta_text=delta_text,
                                function_name_returned=fn_name_returned,
                                tool_call_idx=history_tool_call_counts[i]
                            )

                            if tool_delta_message:
                                if (tool_delta_message.tool_calls and
                                        tool_delta_message.tool_calls[0].id is not None):
                                    history_tool_call_counts[i] += 1
                                chunk = await self._generate_stream_chunk(
                                    request_id, model_name, tokenizer,
                                    delta_message=tool_delta_message,
                                    parallel_tool_calls=request.parallel_tool_calls,
                                    choice_index=i,
                                )
                                if chunk:
                                    yield chunk
                                continue
                        # auto / native structural-tag + reasoning: shared ToolParser path
                        # TODO(ethanyczeng): abstract tool-call routing and refactor.
                        elif ((tool_choice_auto or uses_model_structural_tag)
                              and self.reasoning_parser):
                            assert reasoning_parser is not None
                            assert tool_parser_instance is not None
                            assert added_content_delta_arr is not None
                            assert reasoning_end_arr is not None
                            # TODO(winminkong): remove reasoning_end_arr
                            if not reasoning_end_arr[i] and reasoning_parser._in_reasoning:
                                delta_message = (
                                    reasoning_parser.
                                    extract_reasoning_content_streaming(
                                        previous_text,
                                        current_text,
                                        delta_text,
                                        previous_token_ids,
                                        current_token_ids,
                                        output_tokenids,
                                    ))

                                # Leave think when the end token is in this
                                # delta, or the parser already switched
                                # channels. is_reasoning_end(delta) misses a
                                # multi-token close split across chunks.
                                if (reasoning_parser.is_reasoning_end(
                                        list(output_tokenids))
                                        or not reasoning_parser._in_reasoning):
                                    reasoning_end_arr[i] = True
                                    last_step_delta_content_id[i] =  \
                                        reasoning_parser.extract_content_ids(
                                            list(output_tokenids))
                                    pending = ""
                                    if delta_message and delta_message.content:
                                        pending = delta_message.content
                                        delta_message.content = None
                                    # extract() holds a partial channel open
                                    # in _buffer. Dropping it leaves the next
                                    # tool delta starting at "response<|sep|>".
                                    leftover = getattr(reasoning_parser, "_buffer", "")
                                    if leftover:
                                        pending += leftover
                                        reasoning_parser._buffer = ""
                                    last_step_delta_content[i] = pending

                            # handle tool calls only after reasoning is done,
                            else:
                                delta_token_ids = list(output_tokenids)
                                # First time to tool call,
                                # add the remaining text and token ids
                                # to delta from previous
                                if not added_content_delta_arr[i] and last_step_delta_content[i]:
                                    added_content_delta_arr[i] = True
                                    logger.warning(f"Need deal with last step content: {last_step_delta_content[i]}")
                                    delta_text = last_step_delta_content[i] + delta_text
                                    delta_token_ids = last_step_delta_content_id[i] + delta_token_ids
                                    previous_text = current_text[:-len(delta_text)]
                                    previous_token_ids = current_token_ids[:-len(delta_token_ids)]
                                    last_step_delta_content[i] = ""
                                    last_step_delta_content_id[i] = []

                                # Get tool parser instance for this choice
                                if tool_parser_instance is not None:
                                    delta_message = (
                                        tool_parser_instance.extract_tool_calls_streaming(
                                            previous_text=previous_text,
                                            current_text=current_text,
                                            delta_text=delta_text,
                                            previous_token_ids=previous_token_ids,
                                            current_token_ids=current_token_ids,
                                            delta_token_ids=delta_token_ids,
                                            request=request))

                                    # Post-process tool calls for streaming (DeltaToolCall)
                                    if delta_message and delta_message.tool_calls:
                                        logger.debug(f"delta_message.tool_calls: {delta_message.tool_calls}")
                                        self.post_process_tool_calls(
                                            delta_message.tool_calls, history_tool_call_counts[i])

                                else:
                                    delta_message = DeltaMessage(content=delta_text)

                        # when only tool calls (auto or native structural-tag)
                        elif tool_choice_auto or uses_model_structural_tag:
                            assert tool_parser_instance is not None
                            delta_message = (
                                tool_parser_instance.extract_tool_calls_streaming(
                                    previous_text=previous_text,
                                    current_text=current_text,
                                    delta_text=delta_text,
                                    previous_token_ids=previous_token_ids,
                                    current_token_ids=current_token_ids,
                                    delta_token_ids=output_tokenids,
                                    request=request))

                            # Post-process tool calls for streaming (DeltaToolCall)
                            if delta_message and delta_message.tool_calls:
                                self.post_process_tool_calls(delta_message.tool_calls, history_tool_call_counts[i])
                        elif self.reasoning_parser:
                            delta_message = (reasoning_parser.
                                             extract_reasoning_content_streaming(
                                                 previous_text,
                                                 current_text,
                                                 delta_text,
                                                 previous_token_ids,
                                                 current_token_ids,
                                                 output_tokenids,
                                             ))

                            if delta_message and delta_message.content and hasattr(
                                    reasoning_parser, "strip_content_streaming"):
                                content_delta = reasoning_parser.strip_content_streaming(previous_text, current_text)
                                delta_message.content = content_delta.content if content_delta else None

                        else:
                            delta_message = DeltaMessage(content=delta_text)

                        previous_num_tokens[i] += len(output_tokenids)

                        if delta_message is None:
                            continue

                        logprobs = getattr(ksana_python_output, 'logprobs', None) if request_logprobs else None
                        if logprobs is not None:
                            logprobs = logprobs[i:i + 1]

                        # 当有 logprobs 时，直接使用 delta_message，这样可以保留 reasoning_content 和 content 的区分
                        # 当没有 logprobs 时，也使用 delta_message 以保持一致性
                        if delta_message and delta_message != DeltaMessage(content=""):
                            num_top_logprobs = getattr(request, 'top_logprobs', 0) if request_logprobs else 0
                            if delta_message.content and delta_message.tool_calls:
                                for chunk in await self._generate_stream_chunks(
                                    request_id, model_name, tokenizer,
                                    parallel_tool_calls=request.parallel_tool_calls,
                                    logprobs=logprobs,
                                    delta_message=delta_message,
                                    choice_index=i,
                                    current_output_token=output_tokenids,
                                    num_output_top_logprobs=num_top_logprobs,
                                ):
                                    yield chunk
                            else:
                                chunk = await self._generate_stream_chunk(
                                    request_id, model_name, tokenizer,
                                    parallel_tool_calls=request.parallel_tool_calls,
                                    logprobs=logprobs,
                                    delta_message=delta_message,
                                    choice_index=i,
                                    current_output_token=output_tokenids,
                                    num_output_top_logprobs=num_top_logprobs,
                                )
                                if chunk:
                                    yield chunk

                        if all_previous_token_ids is not None:
                            previous_token_ids = current_token_ids
                    except (AttributeError, TypeError) as error:
                        logger.error(f"Decoding error: {error}")

            # 迭代结束后统一处理各 choice 的剩余内容和结束标记。
            for i in range(num_choices):
                tool_parser_instance = tool_parsers[i]
                # 先发送解析器暂存的内容，再发送结束标记。
                pending = ""
                if tool_choice_auto or uses_model_structural_tag or self.reasoning_parser:
                    pending = last_step_delta_content[i]
                    last_step_delta_content[i] = ""
                    last_step_delta_content_id[i] = []
                if pending and tool_parser_instance is not None:
                    prev_ids = (
                        all_previous_token_ids[i]
                        if all_previous_token_ids is not None else [])
                    final_tools = tool_parser_instance.extract_tool_calls_streaming(
                        previous_texts[i], previous_texts[i], pending,
                        prev_ids, prev_ids, [], request)
                    if final_tools:
                        if final_tools.tool_calls:
                            self.post_process_tool_calls(
                                final_tools.tool_calls, history_tool_call_counts[i])
                        for chunk in await self._generate_stream_chunks(
                            request_id, model_name, tokenizer,
                            parallel_tool_calls=request.parallel_tool_calls,
                            delta_message=final_tools, choice_index=i,
                        ):
                            yield chunk
                elif pending:
                    yield await self._generate_stream_chunk(
                        request_id, model_name, tokenizer,
                        parallel_tool_calls=request.parallel_tool_calls,
                        delta_message=DeltaMessage(content=pending),
                        choice_index=i)
                if self.reasoning_parser:
                    final_reasoning = reasoning_parsers[i].flush_streaming()
                    if final_reasoning:
                        if tool_parser_instance is not None and final_reasoning.content:
                            final_tools = tool_parser_instance.extract_tool_calls_streaming(
                                previous_texts[i], previous_texts[i], final_reasoning.content,
                                all_previous_token_ids[i], all_previous_token_ids[i], [], request)
                            final_reasoning.content = final_tools.content if final_tools else None
                            if final_tools and final_tools.tool_calls:
                                final_reasoning.tool_calls = final_tools.tool_calls
                                self.post_process_tool_calls(final_reasoning.tool_calls, history_tool_call_counts[i])
                        for chunk in await self._generate_stream_chunks(
                            request_id, model_name, tokenizer,
                            parallel_tool_calls=request.parallel_tool_calls,
                            delta_message=final_reasoning, choice_index=i,
                        ):
                            yield chunk
                # 发送工具解析器暂存的前缀，保持它与结束标记的顺序。
                if tool_parser_instance is not None:
                    final_delta = tool_parser_instance.flush_streaming(previous_texts[i])
                    if final_delta:
                        for chunk in await self._generate_stream_chunks(
                            request_id, model_name, tokenizer,
                            parallel_tool_calls=request.parallel_tool_calls,
                            delta_message=final_delta,
                            choice_index=i,
                        ):
                            yield chunk

                finish_reason = RequestConverter._determine_finish_reason(
                    last_output, choice_index=i)
                if function_name_returned[i]:
                    finish_reason = "tool_calls"
                # check if tool parser is used
                if finish_reason == "stop" and tool_parsers and tool_parsers[i] is not None:
                    if hasattr(tool_parser_instance, 'prev_tool_call_arr') \
                            and len(tool_parser_instance.prev_tool_call_arr) > 0:
                        finish_reason = "tool_calls"

                usage_info = None
                times_info = None
                if include_usage and i == num_choices - 1:
                    completion_tokens = sum(len(tokens) for tokens in last_output.output_tokens) if last_output else 0
                    if last_output is not None:
                        embedding_cache_hit_count = max(
                            embedding_cache_hit_count,
                            getattr(last_output, 'embedding_cache_hit_count', 0) or 0,
                        )
                    usage_info = {
                        "prompt_tokens": num_prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": num_prompt_tokens + completion_tokens
                    }
                    prompt_tokens_details = {}
                    if prefix_cache_hit_tokens > 0:
                        prompt_tokens_details["cached_tokens"] = prefix_cache_hit_tokens
                    if embedding_cache_hit_count > 0:
                        prompt_tokens_details["embedding_cache_hit_count"] = embedding_cache_hit_count
                    if prompt_tokens_details:
                        usage_info["prompt_tokens_details"] = prompt_tokens_details
                    if plugin_timing_metrics and (plugin_timing_metrics.preprocess_time_ms > 0
                                                  or plugin_timing_metrics.encoder_time_ms > 0):
                        times_info = {
                            "preprocess_time_ms": round(plugin_timing_metrics.preprocess_time_ms, 2),
                            "waiting_time_ms": round(plugin_timing_metrics.waiting_time_ms, 2),
                            "encoder_time_ms": round(plugin_timing_metrics.encoder_time_ms, 2),
                            "encoder_send_time_ms": round(plugin_timing_metrics.encoder_send_time_ms, 2),
                            "encoder_queue_time_ms": round(plugin_timing_metrics.encoder_queue_time_ms, 2),
                            "encoder_encode_time_ms": round(plugin_timing_metrics.encoder_encode_time_ms, 2),
                            "encoder_recv_time_ms": round(plugin_timing_metrics.encoder_recv_time_ms, 2),
                        }

                chunk = await self._generate_stream_chunk(
                    request_id, model_name, tokenizer,
                    parallel_tool_calls=request.parallel_tool_calls,
                    finish_reason=finish_reason,
                    usage=usage_info,
                    times=times_info,
                    sglext=(self._build_spec_tokens_extension([last_output])
                            if request.return_spec_tokens_details and last_output is not None and i == num_choices - 1
                            else None),
                    choice_index=i
                )
                if chunk:
                    yield chunk

            completed = True
        except asyncio.CancelledError:
            logger.info("Streaming cancelled by client")
            raise
        except (RuntimeError, OSError, MemoryError) as error:
            logger.exception(error)
            converter = RequestConverter(self.config)
            error_data = converter.format_streaming_error("Streaming failed", "internal_server_error", 500)
            yield error_data
        except (TypeError, AttributeError) as error:
            logger.exception(error)
            converter = RequestConverter(self.config)
            error_data = converter.format_streaming_error("Data processing failed", "internal_server_error", 500)
            yield error_data
        except Exception as error:   # pylint: disable=broad-except
            logger.exception(error)
            converter = RequestConverter(self.config)
            error_data = converter.format_streaming_error("Streaming failed", "internal_server_error", 500)
            yield error_data
        finally:
            if completed:
                yield "data: [DONE]\n\n"

    async def create_chat_completion(
        self,
        request: ChatCompletionRequest,
        raw_request: Optional[Request] = None,
    ) -> Union[AsyncGenerator[str, None], ChatCompletionResponse, JSONResponse]:

        error_check_ret = await self._check_model(request)
        tokenizer = self.tokenizer
        if error_check_ret is not None:
            return error_check_ret

        try:
            model_name = self._get_model_name(request.model)
            tool_parser = self.tool_parser

            if (request.tool_choice == "auto" and
                    not (self.config.enable_auto_tool_choice and tool_parser is not None)):
                return self.create_error_response(
                    "\"auto\" tool choice requires "
                    "--enable-auto-tool-choice and --tool-call-parser to be set"
                )

            tool_dicts = None if request.tools is None else [
                tool.model_dump() for tool in request.tools
            ]

            # preprocess chat messages, add hf chat template, etc.
            (
                conversation,
                _,
                engine_prompts,
            ) = await self._preprocess_chat(
                request,
                tokenizer,
                request.messages,
                chat_template=getattr(request, 'chat_template', None) or self.chat_template,
                chat_template_content_format=self.chat_template_content_format,
                add_generation_prompt=getattr(request, 'add_generation_prompt', True),
                continue_final_message=getattr(request, 'continue_final_message', False),
                tool_dicts=tool_dicts,
                documents=getattr(request, 'documents', None),
                chat_template_kwargs=getattr(request, 'chat_template_kwargs', None),
                tool_parser=tool_parser,
                truncate_prompt_tokens=getattr(request, 'truncate_prompt_tokens', None),
                add_special_tokens=getattr(request, 'add_special_tokens', True),
            )

        except (TypeError, RuntimeError, ValueError) as error:
            logger.exception("Error in preprocessing prompt inputs")
            return self.create_error_response(
                f"Preprocessing failed: {str(error)}",
                ErrorType.VALIDATION_ERROR,
                HTTPStatus.BAD_REQUEST
            )

        request_id = f"chatcmpl-{uuid.uuid4().hex}"

        req_ctx = self._get_trace_context(raw_request) if raw_request else None

        all_outputs = []
        prompt_tokens_per_request = []
        try:
            for i, engine_prompt in enumerate(engine_prompts):
                prompt_token_ids = engine_prompt.get("prompt_token_ids", [])
                prompt_tokens_per_request.append(len(prompt_token_ids))  # laod prompt tokens nums

                ksana_request = self._convert_to_ksana_request(request)
                ksana_request["input_tokens"] = prompt_token_ids
                if self.use_deepseek_v41_encoding:
                    # V4.1 input tokens always come from the unified adapter encoding. Do not
                    # let RequestConverter's raw multimodal messages trigger a second encoding.
                    ksana_request.pop("messages", None)
                if is_multimodal_messages(request.messages):
                    multimodal_data = engine_prompt.get("multi_modal_data")
                    if self.use_deepseek_v41_encoding:
                        # V4.1 prompt encoding is complete; the plugin only needs image records.
                        if multimodal_data:
                            ksana_request["multimodal_data"] = multimodal_data
                    else:
                        # Other multimodal plugins still own prompt/message processing.
                        ksana_request["messages"] = conversation
                max_new_tokens = request.max_tokens or request.max_completion_tokens or 8192
                max_new_tokens = max_new_tokens
                ksana_request["sampling_config"]["max_new_tokens"] = max_new_tokens if max_new_tokens > 0 else 0
                if self.reasoning_parser:
                    enable_thinking = (self.reasoning_parser()._in_reasoning or
                                       get_enable_thinking_from_request(request, self.config.reasoning_parser))
                    ksana_request["sampling_config"]["enable_thinking"] = enable_thinking
                    logger.debug("ksana_request enable_thinking: %s",
                                 ksana_request["sampling_config"]["enable_thinking"])
                # multi_modal_data & mm_processor_kwargs
                if "multi_modal_data" in engine_prompt:
                    ksana_request["multi_modal_data"] = engine_prompt["multi_modal_data"]

                if "mm_processor_kwargs" in engine_prompt:
                    ksana_request["mm_processor_kwargs"] = engine_prompt["mm_processor_kwargs"]

                if "chat_template_options" in engine_prompt:
                    ksana_request["chat_template_options"] = engine_prompt["chat_template_options"]

                if "additional_params" in engine_prompt:
                    ksana_request["additional_params"] = engine_prompt["additional_params"]

                # call KsanaLLM generate func, get output
                status, output, plugin_timing_metrics = await self.llm_server.model.generate(
                    request_dict=ksana_request,
                    req_ctx=req_ctx,
                    streamer=request.stream
                )

                if not status.OK():
                    logger.error(f"Engine prompt {i+1} failed: {status.GetMessage()}")
                    continue

                # For multimodal requests, prompt_token_ids is empty (plugin does tokenization).
                # Update prompt_tokens from the engine's input_tokens after plugin preprocessing.
                if is_multimodal_messages(request.messages) and not request.stream:
                    if hasattr(output, 'input_tokens') and output.input_tokens:
                        prompt_tokens_per_request[i] = len(output.input_tokens)

                all_outputs.append((status, output, plugin_timing_metrics))

            # all output failed
            if not all_outputs:
                return self.create_error_response(
                    "All engine prompts failed to generate output",
                    ErrorType.INTERNAL_SERVER_ERROR,
                    HTTPStatus.INTERNAL_SERVER_ERROR
                )

        except ValueError as error:
            logger.exception("Error in request processing")
            return self.create_error_response(
                f"Request processing failed: {str(error)}",
                ErrorType.VALIDATION_ERROR,
                HTTPStatus.BAD_REQUEST
            )

        if request.stream:
            request_logprobs = getattr(request, 'logprobs', False)

            # multimodal has single engine prompt, first element = max aggregation
            stream_plugin_timing_metrics = all_outputs[0][2] if all_outputs else None

            async def stream_generator():
                valid_outputs = [
                    (idx, output)
                    for idx, (status, output, _) in enumerate(all_outputs)
                    if status.OK()
                ]

                async def merged_outputs():
                    # 记录失败的输出以减少日志调用
                    failed_indices = [
                        idx for idx, (status, _, __) in enumerate(all_outputs)
                        if not status.OK()
                    ]
                    if failed_indices:
                        logger.warning(f"Outputs failed at indices: {failed_indices}")

                    # 处理有效输出
                    for idx, output in valid_outputs:
                        async for item in output:
                            yield (idx, item)

                    yield None

                async for chunk in self._chat_completion_stream_generator(
                    merged_outputs(), request_id, model_name, tokenizer,
                    request_logprobs, request, conversation, prompt_tokens_per_request,
                    plugin_timing_metrics=stream_plugin_timing_metrics,
                ):
                    yield chunk

            return stream_generator()
        else:
            return await self._chat_completion_full_generator(
                all_outputs, request_id, model_name, request, conversation, tokenizer,
                prompt_tokens_per_request
            )

    def get_chat_request_role(self, request: ChatCompletionRequest) -> str:
        if request.add_generation_prompt:
            return self.response_role
        last_message = request.messages[-1]
        if isinstance(last_message, dict):
            return last_message["role"]
        else:
            return last_message.role

    async def _chat_completion_full_generator(
        self,
        all_outputs: List[Tuple[Any, Any, Any]],  # List of (status, output, plugin_timing_metrics) tuples
        request_id: str,
        model_name: str,
        request: Optional[ChatCompletionRequest] = None,
        conversation: Optional[List[Any]] = None,
        tokenizer: Optional[Any] = None,
        prompt_tokens_per_request: Optional[List[int]] = None
    ) -> ChatCompletionResponse:

        choices = []
        if self.tool_call_id_type == 'kimi_k2' or self.tool_call_id_type == 'kimi_k3':
            history_tool_call_cnt = get_history_tool_calls_cnt(conversation)
        else:
            history_tool_call_cnt = 0
        initial_history_tool_call_cnt = history_tool_call_cnt
        total_prompt_tokens = 0
        total_completion_tokens = 0
        role = self.get_chat_request_role(request) if request else "assistant"
        # Model tool structural tag output is the full model-native protocol,
        # not legacy bare JSON; route those requests to ToolParser below.
        uses_model_structural_tag = bool(request and self._uses_model_structural_tag(request))
        cached_tokens_list = [0] * len(all_outputs)
        embedding_cache_hit_counts = [0] * len(all_outputs)

        # aggregate plugin_timing_metrics across outputs (take max)
        total_preprocess_time_ms = max(
            (pt.preprocess_time_ms for _, _, pt in all_outputs), default=0.0
        )
        total_waiting_time_ms = max(
            (pt.waiting_time_ms for _, _, pt in all_outputs), default=0.0
        )
        total_encoder_time_ms = max(
            (pt.encoder_time_ms for _, _, pt in all_outputs), default=0.0
        )
        total_encoder_send_time_ms = max(
            (pt.encoder_send_time_ms for _, _, pt in all_outputs), default=0.0
        )
        total_encoder_queue_time_ms = max(
            (pt.encoder_queue_time_ms for _, _, pt in all_outputs), default=0.0
        )
        total_encoder_encode_time_ms = max(
            (pt.encoder_encode_time_ms for _, _, pt in all_outputs), default=0.0
        )
        total_encoder_recv_time_ms = max(
            (pt.encoder_recv_time_ms for _, _, pt in all_outputs), default=0.0
        )

        request_logprobs = getattr(request, 'logprobs', False) if request else False
        top_logprobs = getattr(request, 'top_logprobs', 0) if request_logprobs else 0
        try:
            for output_index, (status, output, pt) in enumerate(all_outputs):
                if status.OK() and hasattr(output, 'prefix_cache_hit_tokens'):
                    cached_tokens_list[output_index] = output.prefix_cache_hit_tokens
                    cached_tokens_list[output_index] += getattr(output, 'global_cache_ext_tokens', 0)
                if status.OK():
                    embedding_cache_hit_counts[output_index] = max(
                        getattr(output, 'embedding_cache_hit_count', 0) or 0,
                        getattr(pt, 'embedding_cache_hit_count', 0) or 0,
                    )

            # One engine output may contain several choices. Keep each candidate's
            # text and termination snapshot separate, just as the streaming path does.
            candidates = ((status, output, choice_index)
                          for status, output, _ in all_outputs
                          for choice_index in range(max(1, len(getattr(output, 'output_tokens', [])))))
            for i, (status, output, choice_index) in enumerate(candidates):
                history_tool_call_cnt = initial_history_tool_call_cnt
                full_output_text = ""
                output_tokens = []
                output_logprobs = None
                finish_reason = None

                tool_calls = []
                # Check output stauts
                if not status.OK():
                    error_message = f"Error: {status.GetMessage()}"
                    logger.warning(f"Output {i+1} has error status: {error_message}")

                    message = ChatMessage(
                        role=role,
                        content=error_message
                    )

                    choice = ChatCompletionResponseChoice(
                        index=i,
                        message=message,
                        finish_reason="error"
                    )
                    choices.append(choice)
                    continue

                # Dealing Ksana Python output, decode output tokens
                if output.output_tokens:
                    output_tokens = list(output.output_tokens[choice_index])
                logger.debug(f"output_tokens: {output_tokens}")
                full_output_text = self.tokenizer.decode(
                    output_tokens,
                    skip_special_tokens=request.skip_special_tokens,
                    spaces_between_special_tokens=request.spaces_between_special_tokens,
                ).rstrip('\ufffd')
                logger.debug(f"full_output_text: {full_output_text}")
                finish_reason = RequestConverter._determine_finish_reason(
                    output, choice_index=choice_index)

                # 处理 logprobs（如果请求了）
                if output.logprobs:
                    try:
                        converter = RequestConverter(self.config, tokenizer)
                        loop = asyncio.get_running_loop()

                        def _convert_logprobs() -> Optional[ChoiceLogprobs]:
                            return converter._convert_ksana_logprobs_to_openai(
                                output.logprobs[choice_index:choice_index + 1],
                                token_ids=output_tokens,
                                num_output_top_logprobs=top_logprobs,
                            )
                        output_logprobs = await loop.run_in_executor(None, _convert_logprobs)
                    except (IndexError, KeyError, TypeError, ValueError) as error:
                        logger.warning(f"Failed to process logprobs: {error}")
                        output_logprobs = None
                    except asyncio.CancelledError:
                        logger.warning("Logprobs conversion was cancelled for req_id=%s index=%d", request_id, i)
                        raise
                else:
                    output_logprobs = None

                if self.reasoning_parser is not None:
                    try:
                        reasoning_parser = self.reasoning_parser()
                        reasoning_parser._in_reasoning = (
                            reasoning_parser._in_reasoning
                            or get_enable_thinking_from_request(
                                request, self.config.reasoning_parser)
                        )
                    except RuntimeError:
                        logger.exception("Error in reasoning parser creation.")
                        continue
                    try:
                        reasoning_content, content = (
                            reasoning_parser.extract_reasoning_content(
                                full_output_text, request
                            )
                        )
                    except TypeError:
                        reasoning_content, content = (
                            reasoning_parser.extract_reasoning_content(
                                full_output_text
                            )
                        )
                else:
                    reasoning_content = None
                    content = full_output_text

                # Dealing with tool calls
                if (not self.config.enable_auto_tool_choice or not self.tool_parser) and \
                    (not isinstance(request.tool_choice,
                                    ChatCompletionNamedToolChoiceParam)
                     and request.tool_choice != "required"):
                    message = ChatMessage(
                        role=role,
                        reasoning_content=reasoning_content,
                        content=content
                    )

                # Skip legacy named when native structural tag is active; fall
                # through to the shared model ToolParser path below.
                elif (isinstance(request.tool_choice,
                                 ChatCompletionNamedToolChoiceParam)
                      and not uses_model_structural_tag):
                    message = ChatMessage(
                        role=role,
                        reasoning_content=reasoning_content,
                        tool_calls=[
                            ToolCall(
                                id=make_tool_call_id(id_type=self.tool_call_id_type,
                                                     func_name=request.tool_choice.function.name,
                                                     idx=history_tool_call_cnt),
                                function=FunctionCall(
                                    name=request.tool_choice.function.name,
                                    arguments=content
                                ),
                                type="function"
                            )
                        ])
                    history_tool_call_cnt += 1
                    finish_reason = "tool_calls"

                elif (request.tool_choice and request.tool_choice == "required"
                      and not uses_model_structural_tag):
                    # temporary tool call class
                    # TODO(ethanyczeng): support Mistral tool call class
                    if content is not None:
                        tool_calls = TypeAdapter(
                            list[FunctionDefinition]).validate_json(content)
                        tool_call_ids = []
                        for tool_call in tool_calls:
                            tool_call_ids.append(
                                make_tool_call_id(id_type=self.tool_call_id_type,
                                                  func_name=tool_call.name,
                                                  idx=history_tool_call_cnt))
                            history_tool_call_cnt += 1
                        message = ChatMessage(
                            role=role,
                            reasoning_content=reasoning_content,
                            content="",
                            tool_calls=[
                                ToolCall(id=tool_call_ids[i],
                                         function=FunctionCall(
                                    name=tool_call.name,
                                    arguments=json.dumps(tool_call.parameters,
                                                         ensure_ascii=False)))
                                for i, tool_call in enumerate(tool_calls)
                            ])
                        finish_reason = "tool_calls"
                    else:
                        message = ChatMessage(
                            role=role,
                            reasoning_content=reasoning_content,
                            content=""
                        )

                elif request.tool_choice == "none":
                    # dont use any tools
                    message = ChatMessage(
                        role=role,
                        reasoning_content=reasoning_content,
                        content=content
                    )

                # auto or native structural-tag required/named: shared ToolParser
                # TODO(ethanyczeng): abstract tool-call routing and refactor.
                elif (request.tools and self.config.enable_auto_tool_choice and
                      self.tool_parser and
                      (request.tool_choice in ("auto", None) or
                       uses_model_structural_tag)):
                    if content is None:
                        message = ChatMessage(
                            role=role,
                            reasoning_content=reasoning_content,
                            content=content
                        )
                    else:
                        tool_parser = self.tool_parser()
                        tool_parser.model_structural_tag_enabled = uses_model_structural_tag
                        tool_call_info = tool_parser.extract_tool_calls(
                            content, request=request)
                        if tool_call_info.tools_called:
                            self.post_process_tool_calls(tool_call_info.tool_calls, history_tool_call_cnt)
                            message = ChatMessage(
                                role=role,
                                reasoning_content=reasoning_content,
                                content=tool_call_info.content,
                                tool_calls=tool_call_info.tool_calls
                            )
                            history_tool_call_cnt += len(tool_call_info.tool_calls)
                            if finish_reason == "stop":
                                finish_reason = "tool_calls"
                        else:
                            message = ChatMessage(
                                role=role,
                                reasoning_content=reasoning_content,
                                content=tool_call_info.content
                            )

                else:
                    message = ChatMessage(
                        role=role,
                        reasoning_content=reasoning_content,
                        content=content
                    )

                if request and request.parallel_tool_calls is False and message.tool_calls:
                    message.tool_calls = message.tool_calls[:1]

                choice = ChatCompletionResponseChoice(
                    index=i,
                    message=message,
                    finish_reason=finish_reason or "stop",
                    logprobs=output_logprobs
                )
                choices.append(choice)

                completion_tokens = len(output_tokens)
                total_completion_tokens += completion_tokens

            if not choices:
                message = ChatMessage(
                    role=role,
                    content="No valid outputs generated"
                )
                choice = ChatCompletionResponseChoice(
                    index=0,
                    message=message,
                    finish_reason="error"
                )
                choices.append(choice)

            if request.echo:
                last_msg_content: Union[str, list[dict[str, str]]] = ""
                if conversation and "content" in conversation[-1] and conversation[
                        -1].get("role") == role:
                    last_msg_content = conversation[-1]["content"] or ""
                if isinstance(last_msg_content, list):
                    last_msg_content = "\n".join(msg['text']
                                                 for msg in last_msg_content)

                for choice in choices:
                    full_message = last_msg_content + (choice.message.content
                                                       or "")
                    choice.message.content = full_message

            if prompt_tokens_per_request:
                total_prompt_tokens = sum(prompt_tokens_per_request[:len(all_outputs)])
            else:
                if request and request.messages:
                    prompt_tokens = self._count_messages_tokens(request.messages)
                    total_prompt_tokens = prompt_tokens * len(all_outputs)
                else:
                    total_prompt_tokens = 0
            # Calc cached_tokens
            total_cached_tokens = sum(cached_tokens_list)
            total_embedding_cache_hits = sum(embedding_cache_hit_counts)

            usage = UsageInfo(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens
            )

            if total_cached_tokens > 0 or total_embedding_cache_hits > 0:
                usage.prompt_tokens_details = PromptTokenUsageInfo(
                    cached_tokens=total_cached_tokens if total_cached_tokens > 0 else None,
                    embedding_cache_hit_count=total_embedding_cache_hits if total_embedding_cache_hits > 0 else None,
                )
            has_times = total_preprocess_time_ms > 0 or total_encoder_time_ms > 0
            times = TimesInfo(
                preprocess_time_ms=round(total_preprocess_time_ms, 2),
                waiting_time_ms=round(total_waiting_time_ms, 2),
                encoder_time_ms=round(total_encoder_time_ms, 2),
                encoder_send_time_ms=round(total_encoder_send_time_ms, 2),
                encoder_queue_time_ms=round(total_encoder_queue_time_ms, 2),
                encoder_encode_time_ms=round(total_encoder_encode_time_ms, 2),
                encoder_recv_time_ms=round(total_encoder_recv_time_ms, 2),
            ) if has_times else None

            response = ChatCompletionResponse(
                id=request_id,
                object="chat.completion",
                created=int(time.time()),
                model=model_name,
                choices=choices,
                usage=usage,
                times=times,
                sglext=(self._build_spec_tokens_extension(
                    [output for status, output, _ in all_outputs if status.OK()])
                    if request.return_spec_tokens_details else None),
            )

            response_dict = response.model_dump(exclude_none=True)
            return ChatCompletionResponse(**response_dict)

        except (ValueError, TypeError, AttributeError) as error:
            logger.error(f"Error in full response generation: {error}")
            return self.create_error_response(
                f"Response generation failed: {str(error)}",
                ErrorType.INTERNAL_SERVER_ERROR,
                HTTPStatus.INTERNAL_SERVER_ERROR
            )

    def post_process_tool_calls(self,
                                tool_calls: Union[List[ToolCall], List[DeltaToolCall]],
                                history_tool_call_cnt: int = 0
                                ):
        """
        Post-process tool calls to ensure proper formatting.

        This function handles both full-text ToolCall and streaming DeltaToolCall scenarios.
        For kimi_k2 mode, it regenerates tool_call_id based on function name and history count.

        Args:
            tool_calls: List of ToolCall (full-text) or DeltaToolCall (streaming)
            history_tool_call_cnt: Historical tool call count for ID generation
        """
        if self.tool_call_id_type != 'kimi_k2' and self.tool_call_id_type != 'kimi_k3':
            return

        for i, tool_call in enumerate(tool_calls):
            # Check if this is a DeltaToolCall (streaming) or ToolCall (full-text)
            is_delta = isinstance(tool_call, DeltaToolCall)
            id_type = self.tool_call_id_type
            func_name = tool_call.function.name

            if is_delta:
                if tool_call.function and func_name:
                    idx = i + tool_call.index + history_tool_call_cnt
                    tool_call.id = make_tool_call_id(id_type=id_type, func_name=func_name, idx=idx)
            else:
                if hasattr(tool_call.function, 'id'):
                    idx = i + tool_call.function.id + history_tool_call_cnt
                else:
                    idx = i + history_tool_call_cnt
                tool_call.id = make_tool_call_id(id_type=id_type, func_name=func_name, idx=idx)

    def _should_stream_with_auto_tool_parsing(self,
                                              request: ChatCompletionRequest):
        """
        Utility function to check if streamed tokens should go through the tool
        call parser that was configured.

        We only want to do this IF user-provided tools are set, a tool parser
        is configured, "auto" tool choice is enabled, and the request's tool
        choice field indicates that "auto" tool choice should be used.
        """
        return (request.tools and self.tool_parser and self.config.enable_auto_tool_choice
                and request.tool_choice in ['auto', None])

    def _uses_model_structural_tag(self,
                                   request: ChatCompletionRequest) -> bool:
        """使用与采样转换相同的判断，选择模型原生工具协议解析路径。"""
        return uses_model_tool_structural_tag(
            request,
            enable_auto_tool_choice=bool(
                getattr(self.config, "enable_auto_tool_choice", False)),
            tool_parser_name=getattr(self.config, "tool_call_parser", None),
            structural_tag_model=(
                getattr(self.tool_parser, "structural_tag_model", None)
                if self.tool_parser else None),
        )

    @staticmethod
    def _bracket_level(text: str) -> int:
        """计算文本中的括号层级"""
        level = 0
        for character in text:
            if character == '{':
                level += 1
            elif character == '}':
                level -= 1
        return level

    @staticmethod
    def _filter_delta_text(delta_text: str,
                           previous_text: str) -> tuple[str, bool]:
        # remove last '},' of the tool definition stemming from the
        # "name"/"parameters" outer object or closing ']' of the tool list
        # count occurrences of opening and closing curly braces and
        # once level 0 is reached stop outputting text
        # if 0 is reached while parsing the delta_text we know the current
        # tool will finish in this current iteration
        bracket_level = KsanaOpenAIServingChat._bracket_level(previous_text)
        updated_delta, passed_zero = "", False
        for character in delta_text:
            if character == '{':
                bracket_level += 1
                passed_zero = bracket_level == 0
            elif character == '}':
                bracket_level -= 1
                passed_zero = bracket_level == 0

            if bracket_level != 0:
                updated_delta += character
            else:
                # if a comma is reached at level 0 we can stop
                if character == ',':
                    break
        return updated_delta, passed_zero

    def extract_tool_call_required_streaming(
        self,
        previous_text: str,
        current_text: Optional[str],
        delta_text: str,
        function_name_returned: bool,
        tool_call_idx: Optional[int] = None
    ) -> tuple[Optional[DeltaMessage], bool]:
        if current_text is None or current_text == "":
            # if the current text is empty, we cannot parse it
            return None, function_name_returned
        try:
            flags = Allow.ALL
            obj, _ = partial_json_loads(current_text, flags)
        except (
            partial_json_parser.core.exceptions.MalformedJSON,
            json.JSONDecodeError,
        ):
            obj = None

        # check if the current text is a valid array
        # containing a partial tool calling object
        # if not repeat
        if obj is None or not isinstance(obj, list) or not len(obj) > 0:
            function_name_returned = False
            delta_message = None
        else:
            _, finishes_previous_tool = KsanaOpenAIServingChat._filter_delta_text(delta_text, previous_text)
            # take the last tool call from the generated list
            current_tool_call = obj[-1]

            # once parameters have been generated the name is complete as well
            if not finishes_previous_tool and (
                "name" not in current_tool_call or "parameters" not in current_tool_call
            ):
                function_name_returned = False
                delta_message = None
            else:
                if not function_name_returned:
                    # get partly generated arguments from the latest tool call
                    param_match = re.search(
                        r'.*"parameters":\s*(.*)', current_text, re.DOTALL
                    )
                    arguments = param_match.group(1) if param_match else ""
                    arguments, _ = KsanaOpenAIServingChat._filter_delta_text(arguments, previous_text)

                    # if this iteration finishes a previous tool call but a
                    # new incomplete tool is already generated, take the
                    # previous from the list
                    if finishes_previous_tool and "parameters" not in current_tool_call:
                        current_tool_call = obj[-2]

                    function_name_returned = True
                    tool_call_id = make_tool_call_id(
                        id_type=self.tool_call_id_type,
                        func_name=current_tool_call["name"],
                        idx=tool_call_idx,
                    )
                    delta_message = DeltaMessage(
                        tool_calls=[
                            DeltaToolCall(
                                id=tool_call_id,
                                function=DeltaFunctionCall(
                                    name=current_tool_call["name"], arguments=arguments
                                ),
                                index=len(obj) - 1,
                                type="function",
                            )
                        ]
                    )

                else:
                    delta_text, _ = KsanaOpenAIServingChat._filter_delta_text(delta_text, previous_text)

                    if delta_text != "":
                        delta_message = DeltaMessage(
                            tool_calls=[
                                DeltaToolCall(
                                    function=DeltaFunctionCall(
                                        # OpenAI API returns None
                                        # instead of name every time
                                        name=None,
                                        arguments=delta_text,
                                    ),
                                    index=len(obj) - 1,
                                )
                            ]
                        )
                    else:
                        delta_message = None

        return delta_message, function_name_returned
