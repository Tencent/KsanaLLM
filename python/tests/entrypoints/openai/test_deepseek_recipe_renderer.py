# Copyright 2026 Tencent Inc.  All rights reserved.

import copy
import os
import unittest

import pytest

from openaiapi.parser import deepseek_recipe_renderer as renderer
from openaiapi.plain_span_token_cache import PlainSpanCacheConfig, PlainSpanTokenCache

_V41_TOKENIZER = "/data1/models/DeepSeek-V41Flash1017/tokenizer.json"
_V4_PRO_TOKENIZER = "/data1/models/DeepSeek-V4-Pro/tokenizer.json"


class TestPreNormalize(unittest.TestCase):
    def test_developer_becomes_system(self):
        body = renderer.pre_normalize(
            {
                "messages": [
                    {"role": "developer", "content": "Be terse."},
                    {"role": "user", "content": "x"},
                ],
                "thinking": False,
            }
        )
        self.assertEqual(body["messages"][0]["role"], "system")

    def test_tool_choice_renders_as_auto(self):
        tools = [
            {"type": "function", "function": {"name": "a"}},
            {"type": "function", "function": {"name": "b"}},
        ]
        named = renderer.pre_normalize(
            {
                "messages": [{"role": "user", "content": "x"}],
                "thinking": False,
                "tools": tools,
                "tool_choice": {"type": "function", "function": {"name": "b"}},
            }
        )
        self.assertEqual(named["tool_choice"], "auto")
        self.assertEqual(len(named["tools"]), 2)
        required = renderer.pre_normalize(
            {
                "messages": [{"role": "user", "content": "x"}],
                "thinking": False,
                "tools": tools,
                "tool_choice": "required",
            }
        )
        self.assertEqual(required["tool_choice"], "auto")
        for tools_field, choice in ((tools, "none"), ([], "auto")):
            off = renderer.pre_normalize(
                {
                    "messages": [{"role": "user", "content": "x"}],
                    "thinking": False,
                    "tools": tools_field,
                    "tool_choice": choice,
                }
            )
            self.assertNotIn("tools", off)
            self.assertNotIn("tool_choice", off)

    def test_history_translation(self):
        body = renderer.pre_normalize(
            {
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_0",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": {"location": "Paris", "days": 1.5},
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_0", "content": "sunny"},
                    {"role": "assistant", "content": "It is"},
                ],
                "thinking": False,
                "continue_final_message": True,
                "response_format": {"type": "structural_tag", "structures": []},
            }
        )
        call = body["messages"][1]["tool_calls"][0]
        self.assertEqual(
            call["function"]["arguments"], '{"location":"Paris","days":1.5}'
        )
        self.assertTrue(body["messages"][3]["prefix"])
        self.assertNotIn("continue_final_message", body)
        self.assertNotIn("response_format", body)


class TestEffortBudget(unittest.TestCase):
    def test_integer_and_float_budgets(self):
        self.assertEqual(renderer.parse_effort_budget(30), 30)
        self.assertEqual(renderer.parse_effort_budget(0.5), 50)
        self.assertEqual(renderer.parse_effort_budget(0.0), 1)
        for value in (0, 101, 1.0, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                renderer.parse_effort_budget(value)


class TestStructuredOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel

        tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        cls.recipe = renderer.DeepSeekRecipe("dsv41", tokenizer)

    def test_strict_any_of_preserves_both_definition_paths(self):
        schema = {
            "type": "object",
            "properties": {
                "value": {
                    "anyOf": [
                        {"$ref": "#/$defs/Item"},
                        {"anyOf": [{"$ref": "#/definitions/Item"}, {"type": "null"}]},
                    ],
                }
            },
            "required": ["value"],
            "additionalProperties": False,
            "$defs": {"Item": {"type": "string"}},
            "definitions": {"Item": {"type": "boolean"}},
        }
        body = {
            "messages": [{"role": "user", "content": "Return a value."}],
            "thinking": False,
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "result", "schema": schema, "strict": True},
        }
        conversation = self.recipe.convert({**body, "response_format": response_format})
        self.assertEqual(conversation.response_schema, schema)

        tools = [{
            "type": "function",
            "function": {"name": "save", "parameters": schema, "strict": True},
        }]
        conversation = self.recipe.convert({**body, "tools": tools})
        self.assertEqual(conversation.tools[0].parameters, schema)

    def test_json_object_with_or_without_instruction(self):
        cases = (
            ("Return an object.", "Return an object."),
            ([{"type": "text", "text": "Return an object."}], "Return an object."),
            ("Return a JSON object.", "Return a JSON object."),
        )
        for spec in ("dsv4", "dsv41"):
            recipe = renderer.DeepSeekRecipe(spec, self.recipe.hf_tokenizer)
            for content, text in cases:
                with self.subTest(spec=spec, content=content):
                    body = {
                        "messages": [
                            {"role": "system", "content": "Be terse."},
                            {"role": "user", "content": content},
                        ],
                        "thinking": False,
                        "response_format": {"type": "json_object"},
                    }
                    original_messages = copy.deepcopy(body["messages"])
                    conversation = recipe.convert(body, mutate_body=True)
                    self.assertEqual(body["messages"], original_messages)
                    self.assertEqual(body["response_format"], {"type": "json_object"})
                    self.assertEqual(conversation.response_format, "json_object")
                    self.assertEqual(
                        [(message.role, message.content) for message in conversation.messages],
                        [("system", "Be terse."), ("user", text)],
                    )
                    prompt = recipe._encoding.render_conversation(conversation).prompt
                    self.assertIn("## Response Format:", prompt)
                    self.assertNotIn("Respond with a JSON object.", prompt)

    def test_json_object_retry_keeps_prefix_validation(self):
        body = {
            "messages": [
                {"role": "user", "content": "Return an object."},
                {"role": "assistant", "content": "Here is"},
            ],
            "thinking": False,
            "continue_final_message": True,
            "response_format": {"type": "json_object"},
        }
        with self.assertRaisesRegex(ValueError, "json_object should not be used with prefix"):
            self.recipe.convert(body)

    def test_json_object_retry_keeps_strict_tool_validation(self):
        body = {
            "messages": [{"role": "user", "content": "Return an object."}],
            "thinking": False,
            "response_format": {"type": "json_object"},
            "tools": [{
                "type": "function",
                "function": {
                    "name": "save",
                    "strict": True,
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            }],
        }
        with self.assertRaisesRegex(ValueError, "response_format should not be used with tools"):
            self.recipe.convert(body)


@pytest.mark.skipif(
    not os.path.exists(_V41_TOKENIZER),
    reason="Local DeepSeek-V41Flash1017 tokenizer.json not available",
)
class TestDeepSeekRecipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from tokenizers import Tokenizer

        cls.tokenizer = Tokenizer.from_file(_V41_TOKENIZER)
        cls.deepseek_recipe = renderer.DeepSeekRecipe("dsv41", cls.tokenizer)

    def _ids(self, *tokens):
        return [self.tokenizer.token_to_id(token) for token in tokens]

    def test_encodes_with_the_served_vocabulary(self):
        self.assertEqual(
            self.deepseek_recipe.encode(
                {"messages": [{"role": "user", "content": ""}], "thinking": False}
            ),
            self._ids(
                "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "</think>"
            ),
        )
        thinking = self.deepseek_recipe.encode(
            {"messages": [{"role": "user", "content": "hi"}], "thinking": True}
        )
        self.assertEqual(thinking[-2:], self._ids("<｜Assistant｜>", "<think>"))

    def test_tasks_replace_or_follow_the_generation_header(self):
        for thinking in (False, True):
            body = {
                "messages": [{"role": "user", "content": "hello"}],
                "thinking": thinking,
            }
            plain = self.deepseek_recipe.encode(body)
            for task, token in renderer.TASK_TOKENS.items():
                with self.subTest(thinking=thinking, task=task):
                    expected = (
                        plain + self._ids(token)
                        if task == "action"
                        else plain[:-2] + self._ids(token)
                    )
                    self.assertEqual(
                        self.deepseek_recipe.encode(body, task=task), expected
                    )
        continued = {
            "messages": [
                {"role": "user", "content": "count"},
                {"role": "assistant", "content": "1, 2,"},
            ],
            "thinking": False,
            "continue_final_message": True,
        }
        with self.assertRaisesRegex(ValueError, "end with a user message"):
            self.deepseek_recipe.encode(continued, task="query")

    def test_effort_budget_rewrites_the_effort_line(self):
        body = {"messages": [{"role": "user", "content": "hi"}], "thinking": True}
        high = self.tokenizer.decode(
            self.deepseek_recipe.encode({**body, "reasoning_effort": "high"}),
            skip_special_tokens=False,
        )
        self.assertIn("Reasoning Effort: 75 (range 1-100", high)
        for budget in (1, 30, 100):
            with self.subTest(budget=budget):
                expected = high.replace(
                    "Reasoning Effort: 75 ", f"Reasoning Effort: {budget} ", 1
                )
                self.assertEqual(
                    self.deepseek_recipe.encode(body, effort_budget=budget),
                    self.tokenizer.encode(expected, add_special_tokens=False).ids,
                )
        chat = {"messages": [{"role": "user", "content": "hi"}], "thinking": False}
        self.assertEqual(
            self.deepseek_recipe.encode(chat, effort_budget=30),
            self.deepseek_recipe.encode(chat),
        )

    def test_sliced_conversation_matches_full_prompt_prefix(self):
        recipe = renderer.load_deepseek_recipe()
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
        for thinking in (True, False):
            body = {
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {"role": "assistant", "content": "", "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                ],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "thinking": thinking,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "weather",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"answer": {"type": "string"}},
                            "required": ["answer"],
                            "additionalProperties": False,
                        },
                    },
                },
            }
            with self.subTest(thinking=thinking):
                conversation = self.deepseek_recipe.convert(body, effort_budget=30)
                full_ids = self.deepseek_recipe.encode_conversation(
                    conversation, effort_budget=30
                )
                self.assertEqual(
                    full_ids, self.deepseek_recipe.encode(body, effort_budget=30)
                )
                history = recipe.Conversation(
                    conversation.messages[:2],
                    thinking_mode=conversation.thinking_mode,
                    tools=conversation.tools,
                    tool_choice=conversation.tool_choice,
                    reasoning_effort=conversation.reasoning_effort,
                    response_schema=conversation.response_schema,
                    response_regex=conversation.response_regex,
                )
                prefix_ids = self.deepseek_recipe.encode_conversation(
                    history, effort_budget=30
                )
                think_token = "<think>" if thinking else "</think>"
                self.assertEqual(
                    prefix_ids[-2:], self._ids("<｜Assistant｜>", think_token)
                )
                self.assertEqual(full_ids[: len(prefix_ids) - 2], prefix_ids[:-2])

    def test_api_validation_surfaces_as_value_error(self):
        with self.assertRaises(ValueError):
            self.deepseek_recipe.encode(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "thinking": True,
                    "reasoning_effort": "x",
                }
            )


@pytest.mark.skipif(
    not os.path.exists(_V4_PRO_TOKENIZER),
    reason="Local DeepSeek-V4-Pro tokenizer.json not available",
)
class TestDeepSeekV4RecipeIntegration(unittest.TestCase):
    def test_dsv4_encodes_with_v4_pro_tokenizer(self):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(_V4_PRO_TOKENIZER)
        rec = renderer.DeepSeekRecipe("dsv4", tok)
        ids = rec.encode({"messages": [{"role": "user", "content": "hi"}], "thinking": False})
        self.assertTrue(len(ids) > 0)
        self.assertEqual(ids[-1], tok.token_to_id("</think>"))


_DEV_TOOL = {
    "type": "function",
    "function": {
        "name": "mid_lookup",
        "description": "Look up a key.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    },
}

_SECOND_TOOL = {
    "type": "function",
    "function": {
        "name": "extra_lookup",
        "description": "Extra helper.",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
        },
    },
}


@pytest.mark.skipif(
    not os.path.exists(_V41_TOKENIZER),
    reason="Local DeepSeek-V41Flash tokenizer.json not available",
)
class TestMessageToolsRendering(unittest.TestCase):
    """Verify system/developer message tools rendering with deepseek-recipe."""

    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer

        cls.tokenizer = Tokenizer.from_file(_V41_TOKENIZER)
        cls.deepseek_recipe = renderer.DeepSeekRecipe("dsv41", cls.tokenizer)

    def _decode(self, token_ids):
        return self.tokenizer.decode(token_ids, skip_special_tokens=False)

    def test_mid_conversation_developer_message_tools(self):
        """A developer message declaring tools renders Updated Tool Schemas."""
        body = {
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
                {"role": "developer", "content": "", "tools": [_DEV_TOOL]},
                {"role": "user", "content": "call it"},
            ],
            "tools": [_SECOND_TOOL],
            "thinking": False,
        }
        rendered = self._decode(self.deepseek_recipe.encode(body))
        self.assertIn("### Updated Tool Schemas", rendered)
        self.assertIn('"name": "mid_lookup"', rendered)
        self.assertIn('"name": "extra_lookup"', rendered)

    def test_tool_choice_none_and_named_filtering_with_mutate_body(self):
        """tool_choice drops or filters message tools even when mutate_body=True."""
        messages = [
            {"role": "system", "content": "Sys", "tools": [_DEV_TOOL, _SECOND_TOOL]},
            {"role": "user", "content": "hi"},
        ]
        none_text = self._decode(
            self.deepseek_recipe.encode(
                {
                    "messages": messages,
                    "tools": [_SECOND_TOOL],
                    "tool_choice": "none",
                    "thinking": False,
                }
            )
        )
        self.assertNotIn("mid_lookup", none_text)
        self.assertNotIn("Updated Tool Schemas", none_text)

        named_body = {
            "messages": [
                {"role": "system", "content": "Sys", "tools": [_DEV_TOOL, _SECOND_TOOL]},
                {"role": "user", "content": "hi"},
            ],
            "tool_choice": {"type": "function", "function": {"name": "mid_lookup"}},
            "thinking": False,
        }
        named_text = self._decode(
            self.deepseek_recipe.encode(named_body, mutate_body=True)
        )
        self.assertIn("mid_lookup", named_text)
        self.assertNotIn("extra_lookup", named_text)

    def test_error_index_maps_back_to_original_message(self):
        """Recipe validation errors report original message indices before bracketing."""
        body = {
            "messages": [
                {"role": "system", "content": "Sys", "tools": [_DEV_TOOL]},
                {"role": "user", "content": "hi"},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": ""}}]},
            ],
            "thinking": False,
        }
        with self.assertRaises(ValueError) as ctx:
            self.deepseek_recipe.convert(body)
        self.assertIn(".messages[2]", str(ctx.exception))


@pytest.mark.skipif(
    not os.path.exists(_V4_PRO_TOKENIZER),
    reason="Local DeepSeek-V4-Pro tokenizer.json not available",
)
class TestDeepSeekV4MessageToolsRejection(unittest.TestCase):
    """DSV4 does not support message-level tools and must raise cleanly."""

    def test_dsv4_rejects_message_tools(self):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(_V4_PRO_TOKENIZER)
        rec = renderer.DeepSeekRecipe("dsv4", tok)
        with self.assertRaisesRegex(
            ValueError, "DeepSeek-V4 cannot render tools declared in messages"
        ):
            rec.encode(
                {
                    "messages": [
                        {"role": "system", "content": "Sys", "tools": [_DEV_TOOL]},
                        {"role": "user", "content": "hi"},
                    ],
                    "thinking": False,
                }
            )


@pytest.mark.skipif(
    not os.path.exists(_V41_TOKENIZER),
    reason="Local DeepSeek-V41Flash tokenizer.json not available",
)
class TestDeepSeekRecipeSpanCache(unittest.TestCase):
    """Verify PlainSpanTokenCache integration matches native DeepSeekRecipe token-for-token."""

    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer

        cls.tokenizer = Tokenizer.from_file(_V41_TOKENIZER)
        cls.baseline = renderer.DeepSeekRecipe(
            "dsv41",
            cls.tokenizer,
            span_cache=PlainSpanTokenCache(PlainSpanCacheConfig(enabled=False)),
        )

    def test_span_cache_and_batch_match_baseline_with_special_literals(self):
        long_sys = "You are a helpful coding assistant. " * 20
        user_1 = "literal <think> </think> <｜User｜> <｜Assistant｜> ｜DSML｜ " + ("abc " * 40)
        turn1 = {
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": user_1},
            ],
            "tools": [_DEV_TOOL, _SECOND_TOOL],
            "thinking": True,
        }
        turn2 = {
            "messages": turn1["messages"] + [
                {"role": "assistant", "content": "working on it " * 20},
                {"role": "user", "content": "follow up query " * 20},
            ],
            "tools": [_DEV_TOOL, _SECOND_TOOL],
            "thinking": True,
        }

        expected1 = self.baseline.encode(turn1, effort_budget=40, task="action")
        expected2 = self.baseline.encode(turn2, effort_budget=40)

        for batch_enabled in (False, True):
            with self.subTest(batch_enabled=batch_enabled):
                cache = PlainSpanTokenCache(
                    PlainSpanCacheConfig(
                        enabled=True, min_bytes=64, batch_enabled=batch_enabled
                    )
                )
                cached_recipe = renderer.DeepSeekRecipe(
                    "dsv41", self.tokenizer, span_cache=cache
                )
                actual1 = cached_recipe.encode(turn1, effort_budget=40, task="action")
                self.assertEqual(actual1, expected1)
                entries_after_turn1 = len(cache._entries)  # pylint: disable=protected-access
                self.assertGreater(entries_after_turn1, 0)

                actual2 = cached_recipe.encode(turn2, effort_budget=40)
                self.assertEqual(actual2, expected2)
                self.assertGreater(
                    len(cache._entries), entries_after_turn1  # pylint: disable=protected-access
                )

    def test_env_enables_span_cache_and_extracts_image_urls(self):
        backup = {
            "KSANA_TOKENIZER_CACHE_ENABLED": os.environ.get(
                "KSANA_TOKENIZER_CACHE_ENABLED"
            ),
            "KSANA_TOKENIZER_BATCH_ENABLED": os.environ.get(
                "KSANA_TOKENIZER_BATCH_ENABLED"
            ),
        }
        os.environ["KSANA_TOKENIZER_CACHE_ENABLED"] = "1"
        os.environ["KSANA_TOKENIZER_BATCH_ENABLED"] = "1"
        try:
            cached_recipe = renderer.DeepSeekRecipe("dsv41", self.tokenizer)
            self.assertTrue(
                cached_recipe._span_cache.config.enabled  # pylint: disable=protected-access
            )
            self.assertTrue(
                cached_recipe._span_cache.config.batch_enabled  # pylint: disable=protected-access
            )
            body = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                            {"type": "text", "text": "describe this image " * 20},
                        ],
                    }
                ],
                "thinking": False,
            }
            urls_base, urls_cached = [], []
            ids_base = self.baseline.encode(body, image_urls=urls_base)
            ids_cached = cached_recipe.encode(body, image_urls=urls_cached)
            self.assertEqual(ids_cached, ids_base)
            self.assertEqual(urls_cached, urls_base)
        finally:
            for key, old_val in backup.items():
                if old_val is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old_val
