# Copyright 2026 Tencent Inc.  All rights reserved.
# Adapted from SGLang sglang/srt/parser/deepseek_recipe_renderer.py.
"""DeepSeek-V4 / V4.1 prompts through deepseek-recipe, plus the SGLang extensions
recipe does not model (quick instruction tasks, V4.1 integer effort)."""

from __future__ import annotations

import copy
import functools
import json
import logging
import re
import threading
import uuid
from types import ModuleType
from typing import Any, Optional, Union

import orjson

from openaiapi.plain_span_token_cache import PlainSpanTokenCache

DEEPSEEK_RECIPE_INSTALL_HINT = (
    "Serving DeepSeek-V4 / V4.1 requires the `sgl-deepseek-recipe` package. "
    "Install it from requirements.txt."
)
_MISSING_JSON_INSTRUCTION = (
    "Prompt must contain the word 'json' in some form to use 'response_format' "
    "of type 'json_object'."
)

logger = logging.getLogger(__name__)

MODEL_NAMES = {"dsv4": "DeepSeek-V4-Pro", "dsv41": "DeepSeek-V4.1-Flash"}
# The checkpoint tokenizer's image token; recipe's bundled tokenizer spells it <｜image｜>.
IMAGE_TOKEN = "<｜deepseek_image｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
THINK_START_TOKEN = "<think>"
THINK_END_TOKEN = "</think>"
TASK_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}
# `action` follows the generation header; the other tasks replace it.
TASKS_AFTER_HEADER = ("action",)
# V4.1 renders an integer budget as this line; recipe's "high" tier is budget 75.
BUDGET_TIER, BUDGET_TIER_VALUE = "high", 75
BUDGET_LINE = "Reasoning Effort: {budget}"


@functools.cache
def load_deepseek_recipe() -> ModuleType:
    try:
        import deepseek_recipe
    except ImportError as exc:
        raise ImportError(DEEPSEEK_RECIPE_INSTALL_HINT) from exc
    return deepseek_recipe


def parse_effort_budget(value: Union[int, float]) -> int:
    if isinstance(value, bool):
        raise ValueError("reasoning_effort must not be a boolean")
    if isinstance(value, int) and 1 <= value <= 100:
        return value
    if isinstance(value, float) and 0.0 <= value <= 0.99:
        return max(1, round(value * 100))
    raise ValueError(
        f"reasoning_effort={value!r} is outside the integer budget [1, 100] "
        "and the float range [0, 0.99]"
    )


def pre_normalize(
    body: dict[str, Any], *, mutate_body: bool = False
) -> dict[str, Any]:
    """Rewrite a chat request body for recipe's Chat Completions adapter.

    `body` carries only what the prompt depends on: messages, thinking and, when
    set, tools, tool_choice, response_format, continue_final_message and a named
    reasoning_effort.
    """
    request = body if mutate_body else copy.deepcopy(body)
    request["thinking"] = {"type": "enabled" if request["thinking"] else "disabled"}
    # The host enforces structural_tag with its grammar.
    response_format = request.get("response_format")
    if response_format and response_format.get("type") == "structural_tag":
        del request["response_format"]
    messages = request["messages"]
    has_message_tools = any(
        isinstance(message, dict)
        and isinstance(message.get("role"), str)
        and message["role"].lower() in ("system", "developer")
        and bool(message.get("tools"))
        for message in messages
    )
    choice = request.get("tool_choice")
    if (not request.get("tools") and not has_message_tools) or choice == "none":
        request.pop("tools", None)
        request.pop("tool_choice", None)
        if choice == "none":
            for message in messages:
                if isinstance(message, dict):
                    message.pop("tools", None)
    elif choice == "required" or isinstance(choice, dict):
        # The host enforces the choice with its grammar, which expects the model
        # to open the calls block itself.
        request["tool_choice"] = "auto"
    for message in messages:
        if message.get("role") == "developer":
            message["role"] = "system"
        for call in message.get("tool_calls") or []:
            function = call["function"]
            if "arguments" in function and not isinstance(function["arguments"], str):
                function["arguments"] = orjson.dumps(function["arguments"]).decode(
                    "utf-8"
                )
    continue_final = request.pop("continue_final_message", False)
    if continue_final and messages and messages[-1].get("role") == "assistant":
        messages[-1]["prefix"] = True
    return request


def _error_message(body: Any) -> str:
    try:
        return orjson.loads(body)["error"]["message"]
    except (orjson.JSONDecodeError, TypeError, ValueError, KeyError):
        return str(body)


def _take_message_tools(
    messages: list[dict[str, Any]], tool_choice: Any
) -> tuple[
    list[dict[str, Any]], list[tuple[str, str, list[dict[str, Any]]]], list[int]
]:
    """Brackets each declaring message with marker system messages, which conversion
    keeps even when it drops an empty declaring message. The last list holds the
    request index of each rewritten message."""
    token = uuid.uuid4().hex
    rewritten, declarations, origins = [], [], []
    for index, message in enumerate(messages):
        tools = message.get("tools") or []
        message = {key: value for key, value in message.items() if key != "tools"}
        if tool_choice == "none" or message.get("role") != "system":
            tools = []
        elif isinstance(tool_choice, dict):
            name = tool_choice["function"]["name"]
            tools = [tool for tool in tools if tool["function"]["name"] == name]
        if not tools:
            rewritten.append(message)
            origins.append(index)
            continue
        opening = f"<ksana message tools {token} {index}>"
        closing = f"</ksana message tools {token} {index}>"
        rewritten += [
            {"role": "system", "content": opening},
            message,
            {"role": "system", "content": closing},
        ]
        origins += [index] * 3
        declarations.append((opening, closing, tools))
    return rewritten, declarations, origins


def _declare_message_tools(
    conversation: Any,
    declarations: list[tuple[str, str, list[dict[str, Any]]]],
    encoding: Any,
) -> Any:
    """Deferred tools render only where a system message declares them; the opening
    tools block keeps the call format even when every tool is deferred."""
    recipe = load_deepseek_recipe()
    declared = {
        tool["function"]["name"] for _, _, tools in declarations for tool in tools
    }
    tools = [
        (
            recipe.ToolDefinition(
                name=tool.name,
                description=tool.description,
                parameters=tool.parameters,
                strict=tool.strict,
                defer_loading=True,
            )
            if tool.name in declared
            else tool
        )
        for tool in conversation.tools
    ]
    by_name = {tool.name: tool for tool in tools}

    def special_ranges(message):
        alone = recipe.Conversation([message], thinking_mode=False)
        return encoding.render_conversation(alone).special_ranges

    messages = list(conversation.messages)
    for opening, closing, declaration in declarations:
        bracket = [
            index
            for index, message in enumerate(messages)
            if message.role == "system" and message.content in (opening, closing)
        ]
        if len(bracket) != 2:
            raise ValueError("deepseek-recipe dropped a message that declares tools")
        start, end = bracket
        # Conversion drops a declaring message whose content is empty.
        message = messages[start + 1] if end > start + 1 else recipe.SystemMessage("")
        # The constructor takes the token's first spellings as the image
        # placeholders, so one spelled as text ahead of an image would take its place.
        if message.image_sources and special_ranges(message) != special_ranges(
            recipe.SystemMessage(
                message.content,
                image_sources=message.image_sources,
                image_token=IMAGE_TOKEN,
            )
        ):
            raise ValueError(
                f"a message that declares tools cannot spell {IMAGE_TOKEN} as text "
                "before one of its images"
            )
        messages[start:end + 1] = [
            recipe.SystemMessage(
                message.content,
                image_sources=message.image_sources,
                tools=[by_name[tool["function"]["name"]] for tool in declaration],
                image_token=IMAGE_TOKEN,
            )
        ]
    response_format = conversation.response_format
    return recipe.Conversation(
        messages,
        thinking_mode=conversation.thinking_mode,
        tools=tools,
        tool_choice=conversation.tool_choice,
        reasoning_effort=conversation.reasoning_effort,
        response_format="json_object" if response_format == "json_object" else "text",
        response_schema=conversation.response_schema,
        response_regex=conversation.response_regex,
    )


class DeepSeekRecipe:
    """`tokenizer` is the checkpoint's `tokenizers.Tokenizer`; recipe encodes prompts
    with its own copy of it, and extensions splice ids from the original."""

    def __init__(
        self,
        chat_encoding_spec: str,
        tokenizer: Any,
        span_cache: Optional[PlainSpanTokenCache] = None,
    ):
        recipe = load_deepseek_recipe()
        self.model = MODEL_NAMES[chat_encoding_spec]
        self.hf_tokenizer = tokenizer
        self._tokenizer_json = tokenizer.to_str()
        self._fast_prompt_tokenizer = None
        if type(tokenizer).__module__.partition(".")[0] == "fastokens":
            from fastokens import Tokenizer

            if hasattr(Tokenizer, "encode_segments"):
                self._fast_prompt_tokenizer = Tokenizer.from_json_str(
                    self._tokenizer_json
                )
                logger.info("DeepSeek recipe prompt encoder: fastokens segmented")
        self._span_cache = (
            span_cache if span_cache is not None else PlainSpanTokenCache()
        )
        self._plain_tokenizer: Any = None
        self._plain_tokenizer_lock = threading.Lock()
        self._special_token_ids: dict[str, Union[int, list[int]]] = {}
        self.special_tokens = recipe.SpecialTokens(image=IMAGE_TOKEN)
        self._options = recipe.ConversionOptions().with_special_tokens(
            self.special_tokens
        )
        if chat_encoding_spec == "dsv4":
            encoding = recipe.DeepseekV4Encoding()
            self.model_version = recipe.ModelVersion.DeepseekV4Pro
        else:
            encoding = recipe.DeepseekV41Encoding()
            self.model_version = recipe.ModelVersion.DeepseekV41Flash
        self.tokenizer = recipe.Tokenizer.from_str(self._tokenizer_json)
        self._encoding = encoding.with_special_tokens(
            self.special_tokens
        ).with_tokenizer(self.tokenizer)

    @classmethod
    def from_hf_tokenizer(
        cls, chat_encoding_spec: str, tokenizer: Any
    ) -> DeepSeekRecipe:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ValueError(
                "deepseek-recipe needs the checkpoint's fast tokenizer (tokenizer.json)"
            )
        return cls(chat_encoding_spec, backend)

    def encode(
        self,
        body: dict[str, Any],
        *,
        task: Optional[str] = None,
        effort_budget: Optional[int] = None,
        image_urls: Optional[list[str]] = None,
        mutate_body: bool = False,
    ) -> list[int]:
        """Prompt ids for `body` (see `pre_normalize`); a request recipe rejects
        raises ValueError. `image_urls` receives the images in placeholder order."""
        conversation = self.convert(
            body, effort_budget=effort_budget, mutate_body=mutate_body
        )
        prompt_ids, rendered = self._encode_conversation_with_rendered(
            conversation, effort_budget=effort_budget
        )
        if image_urls is not None:
            if rendered is None:
                rendered = self._encoding.render_conversation(conversation)
            image_urls.extend(
                source.url or source.data_url for source in rendered.image_sources
            )
        if task is not None:
            prompt_ids = self._attach_task(prompt_ids, task, body["thinking"])
        return prompt_ids

    def convert(
        self,
        body: dict[str, Any],
        *,
        effort_budget: Optional[int] = None,
        mutate_body: bool = False,
    ) -> Any:
        """Convert `body` to recipe's `Conversation`; invalid requests raise ValueError.
        Pass the same `effort_budget` to `encode_conversation`."""
        recipe = load_deepseek_recipe()
        raw_tool_choice = body.get("tool_choice")
        normalized = pre_normalize(body, mutate_body=mutate_body)
        normalized["model"] = self.model
        if effort_budget is not None:
            normalized["reasoning_effort"] = BUDGET_TIER
        normalized["messages"], declarations, origins = _take_message_tools(
            normalized["messages"], tool_choice=raw_tool_choice
        )
        if declarations:
            if self.model == MODEL_NAMES["dsv4"]:
                raise ValueError(
                    "DeepSeek-V4 cannot render tools declared in messages; declare "
                    "them in the request's tools"
                )
            normalized["tools"] = normalized.get("tools", []) + [
                {"type": "function"}
                | {k: v for k, v in tool.items() if v is not None}
                | {
                    "function": {
                        k: v for k, v in tool["function"].items() if v is not None
                    }
                }
                for _, _, tools in declarations
                for tool in tools
            ]
        try:
            try:
                conversation = (
                    recipe.ChatCompletionRequest(normalized).convert(self._options).conversation
                )
            except recipe.ConversionError as error:
                if (
                    (normalized.get("response_format") or {}).get("type") != "json_object"
                    or _error_message(error.body) != _MISSING_JSON_INSTRUCTION
                ):
                    raise
                if any(
                    message.get("role") == "assistant" and message.get("prefix")
                    for message in normalized["messages"]
                ):
                    raise ValueError(
                        "response_format json_object should not be used with prefix"
                    ) from error
                # Keep response_format present for Recipe's tool validation. Ksana
                # enforces JSON decoding from the original request independently.
                retry = {**normalized, "response_format": {"type": "text"}}
                plain = (
                    recipe.ChatCompletionRequest(retry).convert(self._options).conversation
                )
                conversation = recipe.Conversation(
                    plain.messages,
                    thinking_mode=plain.thinking_mode,
                    tools=plain.tools,
                    tool_choice=plain.tool_choice,
                    reasoning_effort=plain.reasoning_effort,
                    response_format="json_object",
                )
        except recipe.ConversionError as error:
            message = _error_message(error.body)
            located = re.match(r"\.messages\[(\d+)\]", message)
            if located and int(located[1]) < len(origins):
                index = origins[int(located[1])]
                message = f".messages[{index}]{message[located.end() :]}"
            raise ValueError(message) from error
        if not declarations:
            return conversation
        return _declare_message_tools(conversation, declarations, self._encoding)

    def _get_plain_tokenizer(self) -> Any:
        if self._plain_tokenizer is not None:
            return self._plain_tokenizer
        with self._plain_tokenizer_lock:
            if self._plain_tokenizer is None:
                import tokenizers  # pylint: disable=import-outside-toplevel

                spec = json.loads(self._tokenizer_json)
                spec["added_tokens"] = []
                self._plain_tokenizer = tokenizers.Tokenizer.from_str(json.dumps(spec))
        return self._plain_tokenizer

    def _encode_via_span_cache(self, rendered: Any) -> list[int]:
        prompt = rendered.prompt
        plain_texts: list[str] = []
        fragments: list[tuple[bool, Any]] = []
        cursor = 0
        for start, end in rendered.special_ranges:
            if start > cursor:
                fragments.append((False, len(plain_texts)))
                plain_texts.append(prompt[cursor:start])
            sp_token = prompt[start:end]
            token_val = self._special_token_ids.get(sp_token)
            if token_val is None:
                resolved = self.hf_tokenizer.token_to_id(sp_token)
                if resolved is not None:
                    token_val = resolved
                else:
                    token_val = self.hf_tokenizer.encode(
                        sp_token, add_special_tokens=False
                    ).ids
                self._special_token_ids[sp_token] = token_val
            fragments.append((True, token_val))
            cursor = end
        if cursor < len(prompt):
            fragments.append((False, len(plain_texts)))
            plain_texts.append(prompt[cursor:])

        plain_tok = self._get_plain_tokenizer()
        encoded_spans = self._span_cache.encode_spans(
            plain_texts,
            encode_single=lambda text: plain_tok.encode(
                text, add_special_tokens=False
            ).ids,
            encode_batch=lambda texts: [
                enc.ids
                for enc in plain_tok.encode_batch(texts, add_special_tokens=False)
            ],
        )
        prompt_ids: list[int] = []
        for is_special, value in fragments:
            if is_special:
                if isinstance(value, int):
                    prompt_ids.append(value)
                else:
                    prompt_ids.extend(value)
            else:
                prompt_ids.extend(encoded_spans[value])
        return prompt_ids

    def _encode_conversation_with_rendered(
        self, conversation: Any, *, effort_budget: Optional[int] = None
    ) -> tuple[list[int], Any]:
        rendered = None
        if self._fast_prompt_tokenizer is not None:
            rendered = self._encoding.render_conversation(conversation)
            prompt = rendered.prompt
            segments = []
            cursor = 0
            for start, end in rendered.special_ranges:
                if start > cursor:
                    segments.append((prompt[cursor:start], False))
                segments.append((prompt[start:end], True))
                cursor = end
            if cursor < len(prompt):
                segments.append((prompt[cursor:], False))
            prompt_ids = self._fast_prompt_tokenizer.encode_segments(segments).ids
        elif self._span_cache.config.enabled:
            rendered = self._encoding.render_conversation(conversation)
            prompt_ids = self._encode_via_span_cache(rendered)
        else:
            prompt_ids = self._encoding.encode(conversation)
        if effort_budget is not None and conversation.thinking_mode:
            prompt_ids = self._replace_effort_budget(prompt_ids, effort_budget)
        return prompt_ids, rendered

    def encode_conversation(
        self, conversation: Any, *, effort_budget: Optional[int] = None
    ) -> list[int]:
        """Encode a recipe `Conversation`, including a prefix of its messages."""
        prompt_ids, _ = self._encode_conversation_with_rendered(
            conversation, effort_budget=effort_budget
        )
        return prompt_ids

    def parse_start(
        self,
        *,
        thinking: bool,
        task: Optional[str] = None,
        continued: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Where output parsing begins after the prompt `encode` renders for these
        settings, as recipe's ThinkingInitialStage; None when the output is answer
        only. `continued` is the final assistant message the prompt continues."""
        if not thinking or (task is not None and task not in TASKS_AFTER_HEADER):
            return None
        recipe = load_deepseek_recipe()
        if continued is None:
            return recipe.ThinkingInitialStage.ReasoningStart
        if task is not None:
            return recipe.ThinkingInitialStage.ContentContinuation
        body = pre_normalize(
            {
                "messages": [{"role": "user", "content": ""}, continued],
                "thinking": True,
                "continue_final_message": True,
            }
        )
        body["model"] = self.model
        try:
            converted = recipe.ChatCompletionRequest(body).convert(self._options)
        except recipe.ConversionError as error:
            raise ValueError(_error_message(error.body)) from error
        return converted.parsing_options.thinking_initial_stage

    def encode_text(self, text: str) -> list[int]:
        return self.hf_tokenizer.encode(text, add_special_tokens=False).ids

    def _replace_effort_budget(self, prompt_ids: list[int], budget: int) -> list[int]:
        rendered = self.encode_text(BUDGET_LINE.format(budget=BUDGET_TIER_VALUE))
        for start in range(len(prompt_ids) - len(rendered) + 1):
            if prompt_ids[start:start + len(rendered)] == rendered:
                end = start + len(rendered)
                return (
                    prompt_ids[:start]
                    + self.encode_text(BUDGET_LINE.format(budget=budget))
                    + prompt_ids[end:]
                )
        raise ValueError("deepseek-recipe rendered no reasoning effort line")

    def _attach_task(
        self, prompt_ids: list[int], task: str, thinking: bool
    ) -> list[int]:
        header = [
            self.hf_tokenizer.token_to_id(ASSISTANT_TOKEN),
            self.hf_tokenizer.token_to_id(
                THINK_START_TOKEN if thinking else THINK_END_TOKEN
            ),
        ]
        if prompt_ids[-len(header):] != header:
            raise ValueError(
                "task requires the conversation to end with a user message"
            )
        task_id = self.hf_tokenizer.token_to_id(TASK_TOKENS[task])
        if task in TASKS_AFTER_HEADER:
            return prompt_ids + [task_id]
        return prompt_ids[: -len(header)] + [task_id]
