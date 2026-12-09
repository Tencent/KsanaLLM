"""DeepSeek-V4 / V4.1 serving glue for the dsv4 / dsv41 chat encoding specs."""

from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Any, Optional, Union

from openaiapi.chat_encoding import encoding_dsv4, encoding_dsv41
from openaiapi.chat_encoding.chat_encoding_adapters import (
    ADAPTER_OUTPUT_PARSERS,
    OPENAI_CHAT_WIRE,
    flatten_message_text_content,
    select_new_output_ids,
)
from openaiapi.chat_encoding.deepseek_recipe_output import (
    DeepSeekRecipeOutputParser,
    whole_tool_calls,
)
from openaiapi.openai_protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    FunctionResponse,
    ToolCall,
)
from openaiapi.transformers_utils.chat_utils import make_tool_call_id
from openaiapi.parser.deepseek_recipe_renderer import DeepSeekRecipe, parse_effort_budget
from openaiapi.environ import envs
from openaiapi.parser.jinja_template_utils import ImageData

if TYPE_CHECKING:
    from openaiapi.chat_encoding.chat_encoding_adapters import ChatOutputHooks
    from openaiapi.openai_protocol import ChatCompletionRequest

logger = logging.getLogger(__name__)

DEFAULT_EFFORT_ENVS = {
    "dsv4": envs.KSANA_DSV4_REASONING_EFFORT,
    "dsv41": envs.KSANA_DSV41_REASONING_EFFORT,
}
JSON_RESPONSE_FORMATS = ("json_object", "json_schema")


def _stop_strings(stop: Union[str, list[str], tuple[str, ...], None]) -> tuple[str, ...]:
    if not stop:
        return ()
    if isinstance(stop, str):
        return (stop,)
    return tuple(stop)


def _native_callable_names(
    tools: list[Any], tool_choice: Any
) -> Optional[frozenset[str]]:
    """Return allowed tool names from the prompt, or None when forwarding unknown tools."""
    if tool_choice == "none" or not tools:
        return frozenset()
    if envs.KSANA_FORWARD_UNKNOWN_TOOLS.get():
        return None
    return frozenset(
        tool["function"]["name"] if isinstance(tool, dict) else tool.function.name
        for tool in tools
    )


class DeepSeekRecipeChatEncodingAdapter:
    collects_openai_media = False
    history_tool_call_arguments = "lenient"
    renders_response_format = False
    replaces_raw_multimodal_messages = False
    uncounted_prompt_tokens = 0
    wire = OPENAI_CHAT_WIRE

    def __init__(
        self,
        *,
        chat_encoding_spec: str,
        tokenizer: Any,
        reasoning_parser: Optional[str],
        tool_call_parser: Optional[str],
        chat_hooks: ChatOutputHooks,
        default_chat_template_kwargs: Optional[dict[str, Any]],
    ):
        self._spec = chat_encoding_spec
        self.replaces_raw_multimodal_messages = chat_encoding_spec == "dsv41"
        self._tokenizer = tokenizer
        self._hooks = chat_hooks
        self._separate_reasoning = reasoning_parser is not None
        self._use_three_tier_dsv4_effort = (
            os.environ.get("USE_DSV4_0731_REASONING_EFFORT", "1") != "0"
        )
        raw = (DEFAULT_EFFORT_ENVS[chat_encoding_spec].get() or "").strip()
        self._default_effort = _numeric_effort(raw) if raw else None
        reasoning_name, tool_name = ADAPTER_OUTPUT_PARSERS[chat_encoding_spec]
        self._token_output = (
            reasoning_parser == reasoning_name or tool_call_parser == tool_name
        )

        self.deepseek_recipe: Optional[DeepSeekRecipe] = None
        if hasattr(tokenizer, "backend_tokenizer"):
            try:
                self.deepseek_recipe = DeepSeekRecipe.from_hf_tokenizer(
                    chat_encoding_spec, tokenizer
                )
                defaults = default_chat_template_kwargs or {}
                self._encode(
                    {"messages": [{"role": "user", "content": ""}], "thinking": True},
                    effort=defaults.get("reasoning_effort"),
                )
            except (TypeError, AttributeError, RuntimeError) as err:
                msg = str(err)
                if "is not in the added vocabulary" in msg or "backend_tokenizer" in msg:
                    logger.warning(
                        "DeepSeekRecipe unavailable for synthetic/minimal tokenizer (%s); "
                        "using legacy %s prompt encoder fallback.",
                        msg,
                        chat_encoding_spec,
                    )
                    self.deepseek_recipe = None
                else:
                    raise

    def format_multimodal_data(self, image_data: list[Any]) -> Optional[dict[str, Any]]:
        if self._spec != "dsv41" or not image_data:
            return None
        return {
            "images": [
                {"type": "image", "url": getattr(img, "url", img)}
                for img in image_data
            ]
        }

    @property
    def output(self) -> Optional[DeepSeekRecipeChatEncodingAdapter]:
        if self._token_output and self.deepseek_recipe is not None:
            return self
        return None

    def new_output_parser(
        self,
        request: ChatCompletionRequest,
        *,
        parse_tool_calls: bool,
    ) -> DeepSeekRecipeOutputParser:
        assert self.deepseek_recipe is not None
        messages = getattr(request, "messages", None) or ()
        last_msg = messages[-1] if messages else None
        continued = None
        if getattr(request, "continue_final_message", False) and last_msg is not None:
            dumped = (
                last_msg.model_dump(exclude_unset=True, by_alias=True, mode="json")
                if hasattr(last_msg, "model_dump")
                else dict(last_msg)
            )
            continued = _trailing_assistant_turn(_null_content_as_empty([dumped]))
        thinking_stage = self.deepseek_recipe.parse_start(
            thinking=self._hooks.thinking_requested(request),
            task=getattr(request, "task", None),
            continued=continued,
        )
        rf = getattr(request, "response_format", None)
        parse_json_output = getattr(rf, "type", None) in JSON_RESPONSE_FORMATS
        return DeepSeekRecipeOutputParser(
            self.deepseek_recipe,
            thinking_stage=thinking_stage,
            parse_tool_calls=getattr(request, "task", None) is None and parse_tool_calls,
            parse_json_output=parse_json_output,
            separate_reasoning=(
                self._separate_reasoning
                and bool(getattr(request, "separate_reasoning", True))
            ),
            stream_reasoning=bool(getattr(request, "stream_reasoning", True)),
            stop=_stop_strings(getattr(request, "stop", None)),
            callable_names=(
                _native_callable_names(
                    self._hooks.effective_tools(request)
                    if hasattr(self._hooks, "effective_tools")
                    else (getattr(request, "tools", None) or []),
                    getattr(request, "tool_choice", None),
                )
                if parse_tool_calls
                else None
            ),
        )

    def parse_chat_response(
        self,
        *,
        request: ChatCompletionRequest,
        output_ids: list[int],
        finish_reason: str,
        parse_tool_calls: bool = True,
        tool_call_id_type: str = "random",
        history_tool_calls_cnt: int = 0,
        matched_stop: Optional[Union[str, int]] = None,
    ) -> tuple[Optional[str], str, list[ToolCall], str]:
        parser = self.new_output_parser(request, parse_tool_calls=parse_tool_calls)
        finish_dict: dict[str, Any] = {"type": finish_reason}
        if matched_stop is not None:
            finish_dict["matched"] = matched_stop
        keep_matched_stop = bool(getattr(request, "no_stop_trim", False)) or (
            isinstance(matched_stop, str)
            and bool(getattr(request, "include_stop_str_in_output", False))
        )
        delta = parser.finish(
            output_ids,
            finish_dict,
            keep_matched_stop=keep_matched_stop,
        )
        calls = whole_tool_calls(delta)
        if not calls:
            return delta.reasoning or None, delta.content, [], finish_reason
        if getattr(request, "parallel_tool_calls", True) is False:
            calls = calls[:1]
        tool_calls = [
            ToolCall(
                id=make_tool_call_id(
                    id_type=tool_call_id_type,
                    func_name=call.name,
                    idx=history_tool_calls_cnt + i,
                ),
                type="function",
                function=FunctionResponse(name=call.name, arguments=call.arguments),
            )
            for i, call in enumerate(calls)
        ]
        next_reason = "tool_calls" if finish_reason == "stop" else finish_reason
        return delta.reasoning or None, delta.content, tool_calls, next_reason

    def parse_stream_delta(
        self,
        parser: DeepSeekRecipeOutputParser,
        output_ids: list[int],
        *,
        request: ChatCompletionRequest,
        finish_reason: Optional[str] = None,
        matched_stop: Optional[Union[str, int]] = None,
        tool_call_id_type: str = "random",
        history_tool_calls_cnt: int = 0,
        incremental: bool = True,
    ) -> tuple[Optional[DeltaMessage], bool]:
        new_ids = select_new_output_ids(
            output_ids,
            consumed_tokens=parser.num_consumed_tokens,
            incremental=incremental,
        )
        if finish_reason is None:
            delta = parser.feed(new_ids)
        else:
            finish_dict: dict[str, Any] = {"type": finish_reason}
            if matched_stop is not None:
                finish_dict["matched"] = matched_stop
            keep_matched_stop = bool(getattr(request, "no_stop_trim", False)) or (
                isinstance(matched_stop, str)
                and bool(getattr(request, "include_stop_str_in_output", False))
            )
            delta = parser.finish(
                new_ids,
                finish_dict,
                keep_matched_stop=keep_matched_stop,
            )
        reasoning = delta.reasoning or None
        content = delta.content or None
        if not delta.tool_calls:
            if reasoning is None and content is None:
                return None, False
            return (
                DeltaMessage(
                    reasoning_content=reasoning,
                    content=content,
                ),
                False,
            )

        parallel_tool_calls = getattr(request, "parallel_tool_calls", True)
        pieces = (
            [piece for piece in delta.tool_calls if piece.index == 0]
            if parallel_tool_calls is False
            else delta.tool_calls
        )
        if not pieces and reasoning is None and content is None:
            return None, False
        delta_calls = [
            DeltaToolCall(
                index=piece.index,
                id=(
                    make_tool_call_id(
                        id_type=tool_call_id_type,
                        func_name=piece.name,
                        idx=history_tool_calls_cnt + piece.index,
                    )
                    if piece.name is not None
                    else None
                ),
                type="function",
                function=DeltaFunctionCall(
                    name=piece.name,
                    arguments=piece.arguments,
                ),
            )
            for piece in pieces
        ]
        return (
            DeltaMessage(
                reasoning_content=reasoning,
                content=content,
                tool_calls=delta_calls or None,
            ),
            bool(delta_calls),
        )

    def validate_request(self, request: ChatCompletionRequest) -> Optional[str]:
        return None

    def encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: Optional[list[dict]],
        thinking: bool,
        image_data: list,
    ) -> list[int]:
        if self._spec != "dsv41":
            flatten_message_text_content(messages, separator="\n\n")
        else:
            for msg in messages:
                if msg.get("content") is None:
                    msg["content"] = ""

        if self.deepseek_recipe is None:
            return self._fallback_encode_messages(
                messages=messages,
                request=request,
                tools=tools,
                thinking=thinking,
                image_data=image_data,
            )

        wire = request.model_dump(
            exclude_unset=True,
            by_alias=True,
            mode="json",
            include={"messages", "response_format", "tool_choice"},
        )
        wire_messages = _null_content_as_empty(wire["messages"])
        for msg in wire_messages:
            if (
                isinstance(msg, dict)
                and isinstance(msg.get("role"), str)
                and msg["role"].lower() in ("system", "developer")
                and isinstance(msg.get("tools"), list)
            ):
                msg["tools"] = [_clean_tool_dict(tool) for tool in msg["tools"]]
        continue_final = getattr(request, "continue_final_message", False)
        task_prefix = None
        last = _trailing_assistant_turn(wire_messages)
        if last is not None:
            if not continue_final:
                wire_messages[-1] = {"role": "user", "content": last["content"]}
            elif getattr(request, "task", None) is not None:
                task_prefix = wire_messages.pop()["content"]
                continue_final = False
            else:
                wire_messages[-1] = last
        body: dict[str, Any] = {
            "messages": wire_messages,
            "thinking": thinking,
            "continue_final_message": continue_final,
            "response_format": wire.get("response_format"),
        }
        has_msg_tools = _has_system_or_developer_tools(wire_messages)
        if tools is not None:
            body["tools"] = [_clean_tool_dict(tool) for tool in tools]
        if tools is not None or has_msg_tools:
            choice = wire.get("tool_choice")
            if choice is None:
                raw_choice = getattr(request, "tool_choice", None)
                if hasattr(raw_choice, "model_dump"):
                    choice = raw_choice.model_dump(exclude_unset=True, by_alias=True, mode="json")
                else:
                    choice = raw_choice
            body["tool_choice"] = choice
        body = {key: value for key, value in body.items() if value is not None}
        image_urls: list[str] = []
        prompt_ids = self._encode(
            body,
            effort=getattr(request, "reasoning_effort", None),
            task=getattr(request, "task", None),
            image_urls=image_urls,
        )
        image_data.extend(ImageData(url=url) for url in image_urls)
        if task_prefix:
            prompt_ids += self.deepseek_recipe.encode_text(task_prefix)
        return prompt_ids

    def _encode(
        self,
        body: dict[str, Any],
        *,
        effort: Union[str, int, float, None],
        task: Optional[str] = None,
        image_urls: Optional[list[str]] = None,
    ) -> list[int]:
        assert self.deepseek_recipe is not None
        effort = _numeric_effort(effort)
        if effort is None or effort == "none":
            effort = self._default_effort
        budget = None
        if effort is not None and not isinstance(effort, str):
            if self._spec != "dsv41":
                raise ValueError(
                    f"DeepSeek-V4 reasoning_effort must be a named tier, got {effort!r}"
                )
            budget = parse_effort_budget(effort)
        elif effort is not None:
            body["reasoning_effort"] = effort
        return self.deepseek_recipe.encode(
            body,
            task=task,
            effort_budget=budget,
            image_urls=image_urls,
            mutate_body=True,
        )

    def _fallback_encode_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        request: ChatCompletionRequest,
        tools: Optional[list[dict]],
        thinking: bool,
        image_data: list,
    ) -> list[int]:
        """Fallback for synthetic test tokenizers lacking DeepSeek\x27s added vocabulary."""
        conversation = list(messages)
        if not conversation:
            raise ValueError("Messages cannot be empty.")
        thinking_mode = "thinking" if thinking else "chat"

        if self._spec == "dsv4":
            for msg in conversation:
                if isinstance(msg.get("content"), list):
                    msg["content"] = "\n\n".join(
                        chunk.get("text", "")
                        for chunk in msg["content"]
                        if isinstance(chunk, dict) and chunk.get("type") == "text"
                    )
                elif msg.get("content") is None:
                    msg["content"] = ""
            if conversation[0]["role"] != "system":
                conversation.insert(0, {"role": "system", "content": ""})
            effective_tools = (
                self._hooks.effective_tools(request)
                if hasattr(self._hooks, "effective_tools")
                else (request.tools or [])
            )
            if getattr(request, "tool_choice", None) == "none":
                for msg in conversation:
                    msg.pop("tools", None)
            elif effective_tools:
                conversation[0]["tools"] = [
                    encoding_dsv41.tool_payload_for_encoding(tool)
                    for tool in effective_tools
                ]
            rf = encoding_dsv41.response_format_payload(
                getattr(request, "response_format", None)
            )
            if rf is not None:
                conversation[0]["response_format"] = rf
            valid_efforts = (
                ("low", "high", "max")
                if self._use_three_tier_dsv4_effort
                else ("high", "max")
            )
            effort = getattr(request, "reasoning_effort", None)
            v4_effort = effort if effort in valid_efforts else None
            task = getattr(request, "task", None)
            if task is not None:
                encoding_dsv4.attach_task_to_last_user_message(conversation, task)
            prompt = encoding_dsv4.encode_messages(
                conversation,
                thinking_mode=thinking_mode,
                reasoning_effort=v4_effort,
                use_three_tier_reasoning_effort=self._use_three_tier_dsv4_effort,
            )
        else:
            for msg in conversation:
                if msg.get("content") is None:
                    msg["content"] = ""
            if getattr(request, "tool_choice", None) == "none":
                req_tools = None
                for msg in conversation:
                    msg.pop("tools", None)
            else:
                req_tools = (
                    self._hooks.effective_tools(request)
                    if hasattr(self._hooks, "effective_tools")
                    else getattr(request, "tools", None)
                )
            rf = encoding_dsv41.response_format_payload(
                getattr(request, "response_format", None)
            )
            if conversation[0].get("role") not in ("system", "developer") and (
                bool(req_tools) or rf is not None
            ):
                conversation.insert(0, {"role": "system", "content": ""})
            if req_tools:
                conversation[0]["tools"] = [
                    encoding_dsv41.tool_payload_for_encoding(tool) for tool in req_tools
                ]
            if rf is not None:
                conversation[0]["response_format"] = rf
            task = getattr(request, "task", None)
            if task is not None:
                encoding_dsv41.attach_task_to_last_user_message(conversation, task)
            from openaiapi.utils import is_multimodal_messages
            has_images = is_multimodal_messages(conversation)
            encoded = encoding_dsv41.encode_messages(
                conversation,
                thinking_mode=thinking_mode,
                reasoning_effort=getattr(request, "reasoning_effort", None),
                return_multi_modal_data=has_images,
            )
            if has_images:
                prompt, multimodal_data = encoded
                for img in (multimodal_data or {}).get("images", []):
                    if isinstance(img, dict) and img.get("url"):
                        image_data.append(ImageData(url=img["url"]))
            else:
                prompt = encoded

        if isinstance(prompt, list):
            return prompt
        return self._tokenizer.encode(prompt, add_special_tokens=False)


def _clean_tool_dict(tool: dict[str, Any]) -> dict[str, Any]:
    cleaned = {k: v for k, v in tool.items() if v is not None}
    fn = cleaned.get("function")
    if isinstance(fn, dict):
        cleaned["function"] = {k: v for k, v in fn.items() if v is not None}
    return cleaned


def _has_system_or_developer_tools(messages: list[dict[str, Any]]) -> bool:
    return any(
        isinstance(msg, dict)
        and isinstance(msg.get("role"), str)
        and msg["role"].lower() in ("system", "developer")
        and bool(msg.get("tools"))
        for msg in messages
    )


def _null_content_as_empty(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        message if message.get("content") is not None else {**message, "content": ""}
        for message in messages
    ]


def _trailing_assistant_turn(
    messages: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    last = messages[-1] if messages else None
    if last and last["role"] == "assistant" and isinstance(last.get("content"), str):
        return {key: value for key, value in last.items() if key != "tool_calls"}
    return None


def _numeric_effort(
    effort: Union[str, int, float, None],
) -> Union[str, int, float, None]:
    if isinstance(effort, str) and re.fullmatch(r"\d+(\.\d+)?", effort.strip()):
        return float(effort) if "." in effort else int(effort)
    return effort
