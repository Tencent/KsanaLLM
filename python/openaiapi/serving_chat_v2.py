# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""OpenAI Chat Completions v2: render -> engine -> decode -> parse -> assemble -> format.

Streaming and non-streaming share one path; non-streaming folds the streamed deltas.
Prompts are rendered by v1's ``KsanaOpenAIServing._preprocess_chat`` (one shared code path);
output parsing and the other model-specific rules live in the ``ChatEncoding``.
"""

import dataclasses
import uuid
from http import HTTPStatus
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from openaiapi.chat_stream_processor import ChatCompletionFormatter, ChatStreamProcessor
from openaiapi.encodings import ChatEncoding, EnginePrompt
from openaiapi.engine_output import EngineError, EngineOutputStream, IncrementalDetokenizer
from openaiapi.openai_adapter import ErrorType, KsanaOpenAIServing, OpenAIConfig
from openaiapi.openai_protocol import ChatCompletionRequest, DeltaMessage, PromptTokenUsageInfo, TimesInfo, UsageInfo
from openaiapi.request_converter import RequestConverter
from openaiapi.transformers_utils.chat_utils import ChatTemplateContentFormatOption, get_history_tool_calls_cnt
from openaiapi.utils import is_multimodal_messages, split_content_and_tool_calls
from utilize.logger import get_logger

logger = get_logger(__name__)

_PROMPT_KEYS = ("multi_modal_data", "mm_processor_kwargs", "chat_template_options", "additional_params")


class KsanaOpenAIServingChatV2(KsanaOpenAIServing):

    def __init__(self, llm_server, config: Optional[OpenAIConfig], encoding: ChatEncoding, *,
                 chat_template: Optional[str] = None,
                 chat_template_content_format: Optional[ChatTemplateContentFormatOption] = None):
        super().__init__(llm_server, config)
        self.encoding = encoding
        self.chat_template = chat_template
        self.chat_template_content_format = chat_template_content_format or "auto"
        if encoding.v1_encoding_flag:   # selects the v1 rendering branch used by _preprocess_chat
            setattr(self, encoding.v1_encoding_flag, True)
        # RequestConverter derives the native tool grammar from the legacy parser names.
        self.converter_config = dataclasses.replace(self.config, tool_call_parser=encoding.tool_parser_name,
                                                    reasoning_parser=encoding.reasoning_parser_name)

    async def render(self, request: ChatCompletionRequest) -> Tuple[List[Any], EnginePrompt]:
        """Render with v1's ``_preprocess_chat``; returns its conversation and single engine prompt.

        The conversation is what v1 hands a multimodal plugin (e.g. Kimi K2.5 normalizes the history).
        """
        conversation, _, engine_prompts = await self._preprocess_chat(
            request, self.tokenizer, request.messages,
            chat_template=getattr(request, "chat_template", None) or self.chat_template,
            chat_template_content_format=self.chat_template_content_format,
            add_generation_prompt=request.add_generation_prompt,
            continue_final_message=request.continue_final_message,
            tool_dicts=None if request.tools is None else [tool.model_dump() for tool in request.tools],
            documents=getattr(request, "documents", None),
            chat_template_kwargs=request.chat_template_kwargs,
            tool_parser=self.encoding.tool_parser_cls,
            truncate_prompt_tokens=request.truncate_prompt_tokens,
            add_special_tokens=request.add_special_tokens)
        return conversation, engine_prompts[0]

    async def create_chat_completion(self, request: ChatCompletionRequest, raw_request=None):
        error = await self._check_model(request)
        if error is not None:
            return error
        encoding = self.encoding
        if request.tool_choice == "auto" and not (encoding.enable_tools and encoding.tool_parser_name):
            return self.create_error_response(
                '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set')
        try:
            if not request.messages:
                raise ValueError("Messages cannot be empty. At least one message is required.")
            request = encoding.adjust_request(request)
            enable_thinking = encoding.get_enable_thinking(request)
            conversation, prompt = await self.render(request)
            if getattr(request, "debug_mode", False):
                logger.info("original messages: %s", request.messages)
                logger.info("rendered prompt: %s", self.tokenizer.decode(prompt["prompt_token_ids"]))
            engine_request = self._engine_request(request, conversation, prompt, enable_thinking)
        except (TypeError, RuntimeError, ValueError) as error:
            logger.exception("Error in preprocessing prompt inputs")
            return self.create_error_response(f"Preprocessing failed: {error}", ErrorType.VALIDATION_ERROR,
                                              HTTPStatus.BAD_REQUEST)
        try:
            status, output, timing = await self.llm_server.model.generate(
                request_dict=engine_request, streamer=request.stream,
                req_ctx=self._get_trace_context(raw_request) if raw_request else None)
        except ValueError as error:
            logger.exception("Error in request processing")
            return self.create_error_response(f"Request processing failed: {error}", ErrorType.VALIDATION_ERROR,
                                              HTTPStatus.BAD_REQUEST)
        if not status.OK():
            logger.error("Engine generate failed: %s", status.GetMessage())
            return self.create_error_response("All engine prompts failed to generate output",
                                              ErrorType.INTERNAL_SERVER_ERROR, HTTPStatus.INTERNAL_SERVER_ERROR)
        num_choices = request.n or 1   # as v1; the engine may still return more (beam search)
        stream = EngineOutputStream(output, streaming=bool(request.stream), num_choices=num_choices)
        formatter = ChatCompletionFormatter(f"chatcmpl-{uuid.uuid4().hex}", self._get_model_name(request.model))
        context = (request, stream, formatter, num_choices, enable_thinking, prompt, timing)
        if request.stream:
            return self._stream_response(*context)
        return await self._full_response(*context)

    def _engine_request(self, request: ChatCompletionRequest, conversation: List[Any], prompt: EnginePrompt,
                        enable_thinking: bool) -> Dict[str, Any]:
        data = request.model_dump(by_alias=True, warnings=False)
        data.update(request.__pydantic_extra__ or {})
        engine_request = RequestConverter(self.converter_config, self.tokenizer).convert_to_ksana_format(
            data, api_type="chat")
        engine_request["input_tokens"] = prompt["prompt_token_ids"]
        # Same multimodal hand-off as v1 create_chat_completion.
        if self.use_deepseek_v41_encoding:
            engine_request.pop("messages", None)   # the prompt is fully encoded; the plugin only needs images
            if is_multimodal_messages(request.messages) and prompt.get("multi_modal_data"):
                engine_request["multimodal_data"] = prompt["multi_modal_data"]
        elif is_multimodal_messages(request.messages):
            engine_request["messages"] = conversation   # the plugin renders multimodal prompts
        engine_request.update({key: prompt[key] for key in _PROMPT_KEYS if key in prompt})
        sampling_config = engine_request["sampling_config"]
        sampling_config["max_new_tokens"] = max(request.max_tokens or request.max_completion_tokens or 8192, 0)
        if self.encoding.has_reasoning:
            sampling_config["enable_thinking"] = enable_thinking
        return engine_request

    async def _deltas(self, request, stream: EngineOutputStream, enable_thinking: bool):
        """Yield ``(choice_index, delta, logprobs, finish_reason)`` in stream order."""
        encoding, choices = self.encoding, {}
        use_structural_tag = encoding.use_structural_tag(request)
        history = get_history_tool_calls_cnt(request.messages) if encoding.tool_call_id_type != "random" else 0
        converter = RequestConverter(self.config, self.tokenizer)
        top_logprobs = request.top_logprobs or 0
        convert = (lambda entries, ids: converter._convert_ksana_logprobs_to_openai(  # pylint: disable=protected-access
            entries, ids, top_logprobs)) if request.logprobs else None
        async for output in stream:
            index = output.choice_index
            if index not in choices:
                parser = encoding.create_output_parser(request, enable_thinking, use_structural_tag)
                choices[index] = (
                    IncrementalDetokenizer(self.tokenizer, request.skip_special_tokens,
                                           request.spaces_between_special_tokens, parser.token_markers),
                    parser,
                    ChatStreamProcessor(encoding.make_tool_call_id, history_tool_calls=history,
                                        parallel_tool_calls=request.parallel_tool_calls,
                                        tool_names=[tool.function.name for tool in request.tools or []],
                                        convert_logprobs=convert))
            detokenizer, parser, processor = choices[index]
            if output.finish_reason is None:
                events = parser.feed(detokenizer.decode(output.token_ids), output.token_ids)
                delta, logprobs = processor.process(events, output.token_ids, output.logprobs)
            else:
                delta, logprobs = processor.process(parser.finish())
            if delta is not None:
                yield index, delta, logprobs, None
            if output.finish_reason is not None:
                yield index, None, processor.take_logprobs(), processor.finish_reason(output.finish_reason)

    async def _stream_response(self, request, stream, formatter, num_choices, enable_thinking, prompt,
                               timing) -> AsyncGenerator[str, None]:
        completed = False
        include_usage = bool(request.stream_options and request.stream_options.include_usage)
        try:
            role, echo = self._role_and_echo(request)
            for index in range(num_choices):
                yield formatter.format_stream_chunk(index, DeltaMessage(role=role, content=""))
                if echo:
                    yield formatter.format_stream_chunk(index, DeltaMessage(content=echo))
            async for index, delta, logprobs, finish_reason in self._deltas(request, stream, enable_thinking):
                usage = times = None
                if finish_reason is not None and include_usage and index == num_choices - 1:
                    usage = self._usage(stream, prompt).model_dump(exclude_none=True)
                    times = _times(timing)
                if delta is not None and delta.content and delta.tool_calls:
                    head, delta = split_content_and_tool_calls(delta)
                    yield formatter.format_stream_chunk(index, head, None, logprobs)
                    logprobs = None
                yield formatter.format_stream_chunk(index, delta, finish_reason, logprobs, usage, times)
            completed = True
            yield "data: [DONE]\n\n"
        except EngineError as error:
            yield RequestConverter(self.config).format_streaming_error(str(error), "internal_server_error", 500)
        except Exception:  # pylint: disable=broad-except
            logger.exception("Streaming failed")
            yield RequestConverter(self.config).format_streaming_error("Streaming failed", "internal_server_error", 500)
        finally:
            if not completed:   # client disconnect, cancellation or error: release the engine request
                stream.abort()

    async def _full_response(self, request, stream, formatter, num_choices, enable_thinking, prompt, timing):
        choices = [([], [], "stop") for _ in range(num_choices)]
        try:
            async for index, delta, logprobs, finish_reason in self._deltas(request, stream, enable_thinking):
                choices += [([], [], "stop") for _ in range(index + 1 - len(choices))]
                deltas, logprobs_list, reason = choices[index]
                choices[index] = (deltas + [delta] if delta else deltas,
                                  logprobs_list + [logprobs] if logprobs else logprobs_list, finish_reason or reason)
        except EngineError as error:
            return self.create_error_response(f"Response generation failed: {error}",
                                              ErrorType.INTERNAL_SERVER_ERROR, HTTPStatus.INTERNAL_SERVER_ERROR)
        role, echo = self._role_and_echo(request)
        times = _times(timing)
        return formatter.format_response(choices, role, self._usage(stream, prompt),
                                         TimesInfo(**times) if times else None, echo)

    def _usage(self, stream: EngineOutputStream, prompt: EnginePrompt) -> UsageInfo:
        output = stream.last_output
        # The engine's input tokens include what a multimodal plugin expands (images); the rendered ids do not.
        prompt_tokens = len(getattr(output, "input_tokens", None) or []) or len(prompt["prompt_token_ids"])
        cached = getattr(output, "prefix_cache_hit_tokens", 0) + getattr(output, "global_cache_ext_tokens", 0)
        usage = UsageInfo(prompt_tokens=prompt_tokens, completion_tokens=stream.completion_tokens,
                          total_tokens=prompt_tokens + stream.completion_tokens)
        if cached > 0:
            usage.prompt_tokens_details = PromptTokenUsageInfo(cached_tokens=cached)
        return usage

    @staticmethod
    def _role_and_echo(request: ChatCompletionRequest):
        last = request.messages[-1]
        last = last if isinstance(last, dict) else vars(last)
        role = "assistant" if request.add_generation_prompt else last["role"]
        content = last.get("content") if request.echo and last.get("role") == role else None
        if isinstance(content, list):
            content = "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
        return role, content or ""


def _times(timing) -> Optional[dict]:
    if timing is None or not (timing.preprocess_time_ms > 0 or timing.encoder_time_ms > 0):
        return None
    return {field: round(getattr(timing, field), 2) for field in TimesInfo.model_fields}
