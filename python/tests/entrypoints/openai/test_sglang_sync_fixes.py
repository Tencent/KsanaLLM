# Copyright 2026 Tencent Inc.  All rights reserved.

"""Unit tests covering the latest SGLang function-call, recipe, and schema fixes."""

import json
import types
import unittest
from copy import deepcopy
import jsonschema
import pytest
from pydantic import ValidationError

from openaiapi.environ import envs
from openaiapi.chat_encoding import deepseek_recipe_output as ds_output_mod
from openaiapi.chat_encoding.deepseek_recipe_output import DeepSeekRecipeOutputParser
from openaiapi.chat_encoding.serving_deepseek_recipe import (
    DeepSeekRecipeChatEncodingAdapter,
)
from openaiapi.function_call.base_format_detector import BaseFormatDetector
from openaiapi.function_call.core_types import StreamingParseResult, ToolCallItem
from openaiapi.function_call.deepseekv31_detector import DeepSeekV31Detector
from openaiapi.function_call.deepseekv3_detector import DeepSeekV3Detector
from openaiapi.function_call.function_call_parser import FunctionCallParser
from openaiapi.function_call.json_array_parser import JsonArrayParser
from openaiapi.function_call.qwen25_detector import Qwen25Detector
from openaiapi.function_call.utils import (
    get_json_schema_constraint,
    hoist_json_schema_defs,
    validate_tool_parameters_schema,
)
from openaiapi.openai_protocol import ChatCompletionRequest, Function, Tool, ToolChoice
from openaiapi.request_converter import RequestConverter
from openaiapi.serving_chat import KsanaOpenAIServingChat


def _tool(name: str, parameters=None) -> Tool:
    return Tool(
        type="function",
        function=Function(
            name=name,
            description=f"{name} tool",
            parameters=parameters
            if parameters is not None
            else {"type": "object", "properties": {"city": {"type": "string"}}},
        ),
    )


class _DummyHook:
    def __init__(self, thinking=False):
        self._thinking = thinking

    def effective_tools(self, request):
        return list(request.tools or ())

    def thinking_requested(self, request):
        del request
        return self._thinking


class _FakeRecipeTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return types.SimpleNamespace(ids=[ord(ch) for ch in text])


class _FakeParserChunk:
    def __init__(self, payload):
        self._payload = payload

    def to_json(self):
        return json.dumps(self._payload)


class _FakeStreamProcessor:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self.finished = False

    def push(self, token_chunk):
        del token_chunk
        return [self._chunks.pop(0)] if self._chunks else []


def _fake_recipe_module(chunks):
    return types.SimpleNamespace(
        ParsingOptions=lambda **kwargs: types.SimpleNamespace(**kwargs),
        Conversation=lambda: None,
        ConversationRequest=lambda conv, ver: None,
        ChatCompletionRequest=types.SimpleNamespace(
            chunk_generator=lambda req, cid, model: None
        ),
        InferenceChunk=types.SimpleNamespace(tokens=lambda ids: ids),
        StreamProcessor=lambda gen, opts, tok: _FakeStreamProcessor(chunks),
    )


class TestDeepSeekRecipeCallableNames(unittest.TestCase):
    """Verify callable_names filtering and KSANA_FORWARD_UNKNOWN_TOOLS handling."""

    def _make_parser(self, chunks, callable_names):
        fake_recipe_mod = _fake_recipe_module(chunks)
        orig_load = ds_output_mod.load_deepseek_recipe
        ds_output_mod.load_deepseek_recipe = lambda: fake_recipe_mod
        try:
            fake_ds_recipe = types.SimpleNamespace(
                hf_tokenizer=_FakeRecipeTokenizer(),
                tokenizer=types.SimpleNamespace(),
                model="DeepSeek-V4.1-Flash",
                model_version="dsv41",
                special_tokens={},
            )
            return DeepSeekRecipeOutputParser(
                fake_ds_recipe,
                thinking_stage="no_thinking",
                parse_tool_calls=True,
                callable_names=callable_names,
            )
        finally:
            ds_output_mod.load_deepseek_recipe = orig_load

    def test_drops_undefined_tool_calls_and_compacts_indices(self):
        chunks = [
            _FakeParserChunk(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {
                                            "name": "hallucinated",
                                            "arguments": '{"a":',
                                        },
                                    },
                                    {
                                        "index": 1,
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city":',
                                        },
                                    },
                                ]
                            }
                        }
                    ]
                }
            ),
            _FakeParserChunk(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": "1}"}},
                                    {"index": 1, "function": {"arguments": '"BJ"}'}},
                                ]
                            }
                        }
                    ]
                }
            ),
        ]
        parser = self._make_parser(chunks, callable_names=frozenset({"get_weather"}))
        d1 = parser.feed([65])
        d2 = parser.feed([66])
        self.assertEqual(len(d1.tool_calls), 1)
        self.assertEqual(d1.tool_calls[0].index, 0)
        self.assertEqual(d1.tool_calls[0].name, "get_weather")
        self.assertEqual(d1.tool_calls[0].arguments, '{"city":')
        self.assertEqual(len(d2.tool_calls), 1)
        self.assertEqual(d2.tool_calls[0].index, 0)
        self.assertEqual(d2.tool_calls[0].arguments, '"BJ"}')

    def test_adapter_new_output_parser_respects_forward_unknown_tools(self):
        fake_recipe_mod = _fake_recipe_module([])
        orig_load = ds_output_mod.load_deepseek_recipe
        ds_output_mod.load_deepseek_recipe = lambda: fake_recipe_mod
        try:
            adapter = DeepSeekRecipeChatEncodingAdapter.__new__(
                DeepSeekRecipeChatEncodingAdapter
            )
            adapter._hooks = _DummyHook()
            adapter._separate_reasoning = True
            adapter.deepseek_recipe = types.SimpleNamespace(
                hf_tokenizer=_FakeRecipeTokenizer(),
                tokenizer=types.SimpleNamespace(),
                model="DeepSeek-V4.1-Flash",
                model_version="dsv41",
                special_tokens={},
                parse_start=lambda **kwargs: "no_thinking",
            )
            req = ChatCompletionRequest(
                model="test",
                messages=[{"role": "user", "content": "hi"}],
                tools=[_tool("get_weather")],
            )
            with envs.KSANA_FORWARD_UNKNOWN_TOOLS.override(False):
                parser = adapter.new_output_parser(req, parse_tool_calls=True)
                self.assertEqual(parser._callable_names, frozenset({"get_weather"}))

            with envs.KSANA_FORWARD_UNKNOWN_TOOLS.override(True):
                parser_open = adapter.new_output_parser(req, parse_tool_calls=True)
                self.assertIsNone(parser_open._callable_names)
        finally:
            ds_output_mod.load_deepseek_recipe = orig_load


class _SteppedInterleavedDetector(BaseFormatDetector):
    """Test detector consuming buffer across text -> call1 -> text -> call2 steps."""

    def __init__(self):
        super().__init__()
        self._steps = [
            StreamingParseResult(normal_text="before "),
            StreamingParseResult(
                calls=[ToolCallItem(tool_index=0, name="f1", parameters='{"a": 1}')]
            ),
            StreamingParseResult(normal_text="between "),
            StreamingParseResult(
                calls=[ToolCallItem(tool_index=1, name="f2", parameters='{"b": 2}')]
            ),
        ]

    def has_tool_call(self, text: str) -> bool:
        return bool(text)

    def detect_and_parse(self, text: str, tools):
        del text, tools
        return StreamingParseResult()

    def parse_streaming_increment(self, new_text: str, tools):
        del tools
        self._buffer += new_text
        if not self._steps or not self._buffer:
            return StreamingParseResult()
        self._buffer = self._buffer[1:]
        return self._steps.pop(0)

    def structure_info(self):
        return lambda name: None


class TestStreamingSegmentsAndDetectors(unittest.TestCase):
    """Verify parse_streaming_segments ordering, V3/V31 regexes, and Qwen2.5 finish."""

    def test_interleaved_segments_preserved_in_generation_order(self):
        detector = _SteppedInterleavedDetector()
        segments = detector.parse_streaming_segments("chunk", [_tool("f1"), _tool("f2")])
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].normal_text, "before ")
        self.assertEqual([c.name for c in segments[0].calls], ["f1"])
        self.assertEqual(segments[1].normal_text, "between ")
        self.assertEqual([c.name for c in segments[1].calls], ["f2"])

    def test_serving_stream_splits_segments_in_order(self):
        from .chat_completion.utils import make_request, make_serving
        from .chat_completion import kimi_k3_utils as kimi

        serving = make_serving(tool_parser="qwen25")
        tokenizer = kimi.FakeTokenizer()
        serving.tokenizer = tokenizer
        req = make_request(tools=[_tool("f1"), _tool("f2")], tool_choice="auto")
        req.stream = True
        parser = FunctionCallParser(
            tools=[_tool("f1"), _tool("f2")], tool_call_parser="qwen25"
        )
        parser.detector = _SteppedInterleavedDetector()

        raw_chunks = KsanaOpenAIServingChat._stream_tool_calls(
            serving,
            parser,
            "chunk",
            finishing=False,
            effective_tools=req.tools,
            history_tool_call_cnt=0,
            has_tool_calls=[False],
            choice_index=0,
            request_id="req-1",
            model_name="test-model",
            tokenizer=tokenizer,
            request=req,
            request_logprobs=False,
            pending_logprobs=[[]],
            pending_logprob_tokens=[[]],
        )
        deltas = [json.loads(c[6:])["choices"][0]["delta"] for c in raw_chunks]
        observed = []
        for delta in deltas:
            if delta.get("content"):
                observed.append(("content", delta["content"]))
            if delta.get("tool_calls"):
                observed.append(("tool", delta["tool_calls"][0]["function"]["name"]))
        self.assertEqual(
            observed,
            [
                ("content", "before "),
                ("tool", "f1"),
                ("content", "between "),
                ("tool", "f2"),
            ],
        )

    def test_json_array_parser_multi_segment_single_chunk(self):
        parser = JsonArrayParser()
        tools = [_tool("alpha"), _tool("beta")]
        chunk = '[{"name": "alpha", "parameters": {"x": 1}}, {"name": "beta", "parameters": {"y": 2}}]'
        segments = parser.parse_streaming_segments(chunk, tools)
        calls = [call for seg in segments for call in seg.calls]
        names = [call.name for call in calls if call.name]
        args = "".join(call.parameters for call in calls if call.parameters)
        self.assertEqual(names, ["alpha", "beta"])
        self.assertIn('"x": 1', args)
        self.assertIn('"y": 2', args)

    def test_deepseek_v3_and_v31_non_greedy_multi_calls_in_buffer(self):
        v3 = DeepSeekV3Detector()
        v3_text = (
            '<｜tool▁call▁begin｜>function<｜tool▁sep｜>first\n```json\n{"a": 1}\n```'
            "<｜tool▁call▁end｜>"
            '<｜tool▁call▁begin｜>function<｜tool▁sep｜>second\n```json\n{"b": 2}\n```'
            "<｜tool▁call▁end｜>"
        )
        v3_res = v3.parse_streaming_increment(v3_text, [_tool("first"), _tool("second")])
        self.assertTrue(v3_res.calls)
        self.assertEqual(v3_res.calls[0].name, "first")

        v31 = DeepSeekV31Detector()
        v31_text = (
            '<｜tool▁call▁begin｜>first<｜tool▁sep｜>{"a": 1}<｜tool▁call▁end｜>'
            '<｜tool▁call▁begin｜>second<｜tool▁sep｜>{"b": 2}<｜tool▁call▁end｜>'
        )
        v31_res = v31.parse_streaming_increment(
            v31_text, [_tool("first"), _tool("second")]
        )
        self.assertTrue(v31_res.calls)
        self.assertEqual(v31_res.calls[0].name, "first")

    def test_qwen25_finish_flushes_held_back_end_token_prefix(self):
        detector = Qwen25Detector()
        tools = [_tool("get_weather")]
        inc = detector.parse_streaming_increment("hello </tool", tools)
        end = detector.finish(tools)
        self.assertEqual(inc.normal_text + end.normal_text, "hello </tool")


class TestJsonSchemaHoistAndValidation(unittest.TestCase):
    """Verify nested $defs hoisting, definitions support, and response_format validation."""

    def test_hoist_resolves_nested_defs_and_skips_unreachable(self):
        params = {
            "type": "object",
            "properties": {
                "item": {
                    "$ref": "#/$defs/Used",
                    "$defs": {
                        "Used": {"type": "integer"},
                        "Unused": {"type": "string"},
                    },
                }
            },
            "required": ["item"],
        }
        hoisted = deepcopy(params)
        hoist_json_schema_defs(hoisted)
        self.assertEqual(hoisted["$defs"], {"Used": {"type": "integer"}})
        self.assertIsNone(validate_tool_parameters_schema(params))
        self.assertEqual(params["$defs"], {"Used": {"type": "integer"}})
        fresh = deepcopy(params)
        fresh.pop("$defs")
        self.assertIsNone(validate_tool_parameters_schema(fresh))
        self.assertEqual(fresh["$defs"], {"Used": {"type": "integer"}})

    def test_get_json_schema_constraint_and_converter_support_definitions_and_bool(self):
        for key in ("$defs", "definitions"):
            with self.subTest(key=key):
                t1 = _tool(
                    "get_weather",
                    {
                        "type": "object",
                        "properties": {"wait": {"$ref": f"#/{key}/Delay"}},
                        "required": ["wait"],
                        key: {"Delay": {"type": "integer", "minimum": 0}},
                    },
                )
                t2 = _tool("other", {"type": "object", key: {"Delay": {"type": "string"}}})
                schema = get_json_schema_constraint(
                    [t1, t2], ToolChoice(function={"name": "get_weather"})
                )
                validator = jsonschema.Draft202012Validator(schema)
                validator.validate([{"name": "get_weather", "parameters": {"wait": 2}}])
                with self.assertRaises(jsonschema.ValidationError):
                    validator.validate([{"name": "get_weather", "parameters": {"wait": -1}}])

                req = types.SimpleNamespace(
                    tools=[t1],
                    tool_choice="required",
                    parallel_tool_calls=True,
                )
                guided = RequestConverter()._get_guided_json_from_tool(req)
                self.assertIn(key, guided)

        bool_tool = types.SimpleNamespace(
            function=types.SimpleNamespace(name="noop", parameters=True)
        )
        for choice in (ToolChoice(function={"name": "noop"}), "required"):
            schema = get_json_schema_constraint([bool_tool], choice)
            jsonschema.Draft202012Validator(schema).validate(
                [{"name": "noop", "parameters": {"any": 1}}]
            )

    def test_legacy_response_format_schema_validation(self):
        base = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        req_empty = ChatCompletionRequest(
            **base,
            response_format={"type": "json_schema", "schema": {}},
        )
        self.assertIsNotNone(req_empty.response_format.json_schema)

        with pytest.raises(ValidationError):
            ChatCompletionRequest(
                **base,
                response_format={"type": "json_schema", "schema": ["bad"]},
            )
        with pytest.raises(ValidationError):
            ChatCompletionRequest(
                **base,
                response_format={
                    "type": "json_schema",
                    "schema": {"type": "object", "properties": "not-an-object"},
                },
            )
