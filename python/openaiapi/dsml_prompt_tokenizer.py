# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Tokenize DeepSeek DSML prompts the way deepseek-recipe does: only the template's markers are special.

The DSML encoders render a conversation to one string. Encoding that string with the HF tokenizer turns
every added-token spelling into its token, including text from messages, tool definitions or schemas
(``</think>``, ``<｜Assistant｜>``, ``｜DSML｜``), so request text could fake reasoning ends, turns or tool
calls. deepseek-recipe (and SGLang, which uses it) encodes all request text as plain text; only assistant
content and reasoning keep the grounding tokens.

``escape`` replaces added-token spellings in request data by private-use placeholders before rendering;
``encode`` maps the spellings left in the rendered prompt (the template's) to their ids and encodes the rest,
placeholders restored, with the tokenizer stripped of its added vocabulary (recipe's ``PromptTokenizer``).
"""

import functools
import json
import re
from typing import Any, List, Optional, Tuple

from openaiapi.plain_span_token_cache import PlainSpanCacheConfig, PlainSpanTokenCache

# deepseek-recipe ASSISTANT_SPECIAL_TOKENS: grounding tokens stay special in assistant content and reasoning.
GROUNDING_TOKENS = ("<｜ref｜>", "<｜/ref｜>", "<｜box｜>", "<｜/box｜>", "<｜point｜>", "<｜/point｜>", "<｜polygon｜>",
                    "<｜/polygon｜>")
_ASSISTANT_TEXT = ("content", "reasoning_content")
_PLACEHOLDER_BASE = 0xF0000   # Unicode plane 15 private use


class DsmlPromptTokenizer:

    def __init__(self, tokenizer, cache_config: Optional[PlainSpanCacheConfig] = None):
        import tokenizers  # pylint: disable=import-outside-toplevel
        spec = json.loads(tokenizer.backend_tokenizer.to_str())
        spec["added_tokens"] = []
        self._plain = tokenizers.Tokenizer.from_str(json.dumps(spec))
        self._ids = {text: int(i) for text, i in tokenizer.get_added_vocab().items()}
        spellings = sorted(self._ids, key=len, reverse=True)
        self._special = re.compile("|".join(map(re.escape, spellings)) or r"(?!)")
        self._placeholder = {text: chr(_PLACEHOLDER_BASE + i) for i, text in enumerate(spellings)}
        self._spelling = {p: text for text, p in self._placeholder.items()}
        # CPython keeps non-BMP literals as linear alternatives. These placeholders
        # are contiguous, so one range avoids checking every spelling per character.
        self._placeholders = re.compile(
            f"[{chr(_PLACEHOLDER_BASE)}-{chr(_PLACEHOLDER_BASE + len(spellings) - 1)}]"
            if spellings else r"(?!)")
        self._cache = PlainSpanTokenCache(cache_config)

    @staticmethod
    def get(tokenizer) -> Optional["DsmlPromptTokenizer"]:
        """The prompt tokenizer for ``tokenizer``, or None when it is not a fast tokenizer that adds no tokens
        of its own (the rendered prompt carries BOS); the caller then encodes the string as before."""
        if not hasattr(tokenizer, "backend_tokenizer"):
            return None
        return _cached(tokenizer)

    def escape(self, value: Any, keep=()) -> Any:
        """A copy of ``value`` (request data) whose added-token spellings are plain text."""
        if isinstance(value, str):
            return self._special.sub(lambda m: m.group() if m.group() in keep else self._placeholder[m.group()],
                                     value)
        if isinstance(value, (list, tuple)):
            return [self.escape(item, keep) for item in value]
        if isinstance(value, dict):
            assistant = value.get("role") == "assistant"
            return {self.escape(key): self._escape_arguments(item) if key == "arguments" and isinstance(item, str)
                    else self.escape(item, GROUNDING_TOKENS if assistant and key in _ASSISTANT_TEXT else keep)
                    for key, item in value.items()}
        return value

    def _escape_arguments(self, arguments: str) -> str:
        """Tool call arguments are JSON text whose strings may spell tokens as \\u escapes; the encoders parse them."""
        try:
            return json.dumps(self.escape(json.loads(arguments)), ensure_ascii=False)
        except ValueError:
            return self.escape(arguments)

    def restore(self, prompt: str) -> str:
        return self._placeholders.sub(lambda m: self._spelling[m.group()], prompt)

    def _encode_plain(self, text: str) -> List[int]:
        """Encode a plain-text span that has already been restored."""
        return self._plain.encode(text, add_special_tokens=False).ids if text else []

    def _encode_plain_batch(self, texts: List[str]) -> List[List[int]]:
        """Encode independent plain-text spans in batch without merging across special tokens."""
        return [entry.ids for entry in self._plain.encode_batch(texts, add_special_tokens=False)]

    def encode(self, prompt: str) -> List[int]:
        return self.encode_with_text(prompt)[0]

    def encode_with_text(self, prompt: str) -> Tuple[List[int], str]:
        """Encode an escaped prompt and restore its text without a second full-text scan."""
        parts: List[str] = []
        # Each fragment is (is_special, value): a token id when special, else an index into plain_texts.
        fragments: List[Tuple[bool, int]] = []
        plain_texts: List[str] = []
        pos = 0

        for match in self._special.finditer(prompt):
            text = self.restore(prompt[pos:match.start()])
            if text:
                fragments.append((False, len(plain_texts)))
                plain_texts.append(text)
            marker = match.group()
            fragments.append((True, self._ids[marker]))
            parts.extend((text, marker))
            pos = match.end()

        text = self.restore(prompt[pos:])
        if text:
            fragments.append((False, len(plain_texts)))
            plain_texts.append(text)
        parts.append(text)

        encoded_spans = self._cache.encode_spans(
            plain_texts,
            encode_single=self._encode_plain,
            encode_batch=self._encode_plain_batch,
        )

        ids: List[int] = []
        for is_special, value in fragments:
            if is_special:
                ids.append(value)
            else:
                ids.extend(encoded_spans[value])
        return ids, "".join(parts)


@functools.lru_cache(maxsize=4)
def _cached(tokenizer) -> Optional[DsmlPromptTokenizer]:
    # Check eligibility only once, alongside construction, in the tokenizer worker.
    if tokenizer.encode("", add_special_tokens=True):
        return None
    return DsmlPromptTokenizer(tokenizer)
