# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ref:
# https://github.com/vllm-project/vllm/blob/v0.9.1/vllm/reasoning/abs_reasoning_parsers.py
from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Callable, Optional, Union

from openaiapi.openai_protocol import DeltaMessage

from utilize.utils import import_from_path, is_list_of
from utilize.logger import get_logger

logger = get_logger(__name__)


class ReasoningParser:
    """
    Abstract reasoning parser class that should not be used directly.
    Provided and methods should be used in derived classes.

    It is used to extract reasoning content from the model output.
    """

    think_end_token_ids: Optional[list[int]] = None

    def __init__(self):
        self.think_start_token = "<think>"
        self.think_end_token = "</think>"
        self._buffer = ""
        self.stripped_think_start = False
        self._in_reasoning = False
        self.stream_reasoning = True

    def flush_streaming(self) -> Union[DeltaMessage, None]:
        """Optional end-of-stream hook; legacy parsers keep their current behavior."""
        return None

    @classmethod
    def get_engine_think_end_token_ids(cls, tokenizer) -> Optional[list[int]]:
        """Resolve the canonical engine-side reasoning boundary.

        Legacy parsers keep exact special-token lookup semantics via
        ``tokenizer.get_vocab().get(think_end_token)``.  A miss stays a miss
        and is not rewritten as an ordinary-token sequence.  Parsers whose
        close marker is a multi-token sequence override this method.
        """
        think_end_token = getattr(cls, "think_end_token", None)
        if think_end_token is None:
            return None
        get_vocab = getattr(tokenizer, "get_vocab", None)
        if not callable(get_vocab):
            return None
        token_id = get_vocab().get(think_end_token)
        if token_id is None:
            return None
        return [int(token_id)]

    @staticmethod
    def _first_token_sequence_index(
        haystack: Sequence[int], needle: Sequence[int]
    ) -> int:
        if not needle:
            return -1
        hay = list(haystack)
        needle_list = list(needle)
        limit = len(hay) - len(needle_list)
        if limit < 0:
            return -1
        for start in range(limit + 1):
            if hay[start:start + len(needle_list)] == needle_list:
                return start
        return -1

    @staticmethod
    def _last_token_sequence_index(
        haystack: Sequence[int], needle: Sequence[int]
    ) -> int:
        if not needle:
            return -1
        hay = list(haystack)
        needle_list = list(needle)
        limit = len(hay) - len(needle_list)
        if limit < 0:
            return -1
        last = -1
        for start in range(limit + 1):
            if hay[start:start + len(needle_list)] == needle_list:
                last = start
        return last

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        """
        Check if the reasoning content ends in the input_ids.

        It is used in structured engines like `xgrammar` to check if the
        reasoning content ends in the model output.

        Parameters:
        input_ids: list[int]
            The input_ids of the model output.

        Returns:
        bool
            True if the reasoning content ends in the input_ids.
        """
        return self._first_token_sequence_index(
            input_ids, self.think_end_token_ids or []
        ) != -1

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        """
        Extract content token ids from the input_ids.
        Parameters:
        input_ids: list[int]
            The input_ids of the model output.
        Returns:
        list[int]
            The extracted content from the input_ids.
        """
        needle = self.think_end_token_ids or []
        if not needle:
            return []
        index = self._first_token_sequence_index(input_ids[:-1], needle)
        if index == -1:
            return []
        return input_ids[index + len(needle):]

    @staticmethod
    def _is_partial_suffix(text: str, tag: str) -> bool:
        """Check if any non-empty suffix of *text* is a prefix of *tag*."""
        for i in range(min(len(tag) - 1, len(text)), 0, -1):
            if tag.startswith(text[-i:]):
                return True
        return False

    @staticmethod
    def _split_partial_suffix(text: str, tag: str) -> tuple[str, str]:
        """Return (safe_to_emit, held_back) where held_back is the longest
        suffix of text that is a non-empty prefix of tag."""
        for i in range(min(len(tag) - 1, len(text)), 0, -1):
            if tag.startswith(text[-i:]):
                return text[:-i], text[-i:]
        return text, ""

    # Reference:
    # https://github.com/sgl-project/sglang/blob/v0.5.5.post1/python/sglang/srt/parser/reasoning_parser.py#L36
    def extract_reasoning_content(
            self, model_output: str
    ) -> tuple[Optional[str], Optional[str]]:
        """
        Extract reasoning content from a complete model-generated string.

        Used for non-streaming responses where we have the entire model response
        available before sending to the client.

        Parameters:
        model_output: str
            The model-generated string to extract reasoning content from.

        Returns:
        tuple[Optional[str], Optional[str]]
            A tuple containing the reasoning content and the content.
        """

        in_reasoning = self._in_reasoning or self.think_start_token in model_output

        if not in_reasoning:
            return None, model_output

        # The model_output is considered to be in a reasoning block.
        processed_text = model_output.replace(self.think_start_token, "").strip()

        if self.think_end_token not in processed_text:
            # Assume reasoning was truncated before `</think>` token
            return processed_text, None

        # Extract reasoning content
        splits = processed_text.split(self.think_end_token, maxsplit=1)
        reasoning_text = splits[0]
        normal_text = splits[1].strip()

        return reasoning_text, normal_text

    # Reference:
    # https://github.com/sgl-project/sglang/blob/v0.5.5.post1/python/sglang/srt/parser/reasoning_parser.py#L62
    def extract_reasoning_content_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> Union[DeltaMessage, None]:
        """
        Instance method that should be implemented for extracting reasoning
        from an incomplete response; for use when handling reasoning calls and
        streaming. Has to be an instance method because  it requires state -
        the current tokens/diffs, but also the information about what has
        previously been parsed and extracted (see constructor)
        """

        self._buffer += delta_text
        current_text = self._buffer

        # If the current text is a prefix of the think token, keep buffering
        if any(
            token.startswith(current_text) and token != current_text
            for token in [self.think_start_token, self.think_end_token]
        ):
            return None

        # Strip `<think>` token if present
        if not self.stripped_think_start and self.think_start_token in current_text:
            current_text = current_text.replace(self.think_start_token, "")
            self.stripped_think_start = True
            self._in_reasoning = True

        # Handle end of reasoning block
        if self._in_reasoning and self.think_end_token in current_text:
            end_idx = current_text.find(self.think_end_token)

            reasoning_text = current_text[:end_idx]

            self._buffer = ""
            self._in_reasoning = False
            normal_text = current_text[end_idx + len(self.think_end_token) :]

            # Don't use rstrip here for reasoning_text
            return DeltaMessage(reasoning_content=reasoning_text.rstrip(),
                                content=normal_text)

        # Continue with reasoning content
        if self._in_reasoning:
            if self.stream_reasoning:
                # Stream the content immediately
                self._buffer = ""
                return DeltaMessage(reasoning_content=current_text)
            else:
                return None

        # If we're not in a reasoning block return as normal text
        if not self._in_reasoning:
            self._buffer = ""
            return DeltaMessage(content=current_text)

        return None


class ReasoningParserManager:
    reasoning_parsers: dict[str, type] = {}

    @classmethod
    def get_reasoning_parser(cls, name: str | None) -> type[ReasoningParser]:
        """
        Get reasoning parser by name which is registered by `register_module`.

        Raise a KeyError exception if the name is not registered.
        """
        if name in cls.reasoning_parsers:
            return cls.reasoning_parsers[name]

        raise KeyError(
            f"reasoning helper: '{name}' not found in reasoning_parsers")

    @classmethod
    def _register_module(
        cls,
        module: type,
        module_name: Optional[Union[str, list[str]]] = None,
        force: bool = True,
    ) -> None:
        if not issubclass(module, ReasoningParser):
            raise TypeError("module must be subclass of ReasoningParser, "
                            f"but got {type(module)}")
        if module_name is None:
            module_name = module.__name__
        if isinstance(module_name, str):
            module_name = [module_name]
        for name in module_name:
            if not force and name in cls.reasoning_parsers:
                existed_module = cls.reasoning_parsers[name]
                raise KeyError(f"{name} is already registered "
                               f"at {existed_module.__module__}")
            cls.reasoning_parsers[name] = module

    @classmethod
    def register_module(
        cls,
        name: Optional[Union[str, list[str]]] = None,
        force: bool = True,
        module: Union[type, None] = None,
    ) -> Union[type, Callable]:
        """
        Register module with the given name or name list. it can be used as a
        decoder(with module as None) or normal function(with module as not
        None).
        """
        if not isinstance(force, bool):
            raise TypeError(f"force must be a boolean, but got {type(force)}")

        # raise the error ahead of time
        if not (name is None or isinstance(name, str)
                or is_list_of(name, str)):
            raise TypeError(
                "name must be None, an instance of str, or a sequence of str, "
                f"but got {type(name)}")

        # use it as a normal method: x.register_module(module=SomeClass)
        if module is not None:
            cls._register_module(module=module, module_name=name, force=force)
            return module

        # use it as a decorator: @x.register_module()
        def _register(module):
            cls._register_module(module=module, module_name=name, force=force)
            return module

        return _register

    @classmethod
    def import_reasoning_parser(cls, plugin_path: str) -> None:
        """
        Import a user-defined reasoning parser by the path
        of the reasoning parser define file.
        """
        module_name = os.path.splitext(os.path.basename(plugin_path))[0]

        try:
            import_from_path(module_name, plugin_path)
        except (ImportError, ModuleNotFoundError, AttributeError, SyntaxError):
            logger.exception("Failed to load module '%s' from %s.",
                             module_name, plugin_path)
            return
