# Copyright 2026 Tencent Inc.  All rights reserved.
"""Unit tests for DeepSeekV41Detector (spaced DSML tags) and auto+JSON joint grammar."""

import json
import unittest
from unittest.mock import patch

try:
    import xgrammar as _native_xgr
    _HAS_XGRAMMAR_NATIVE = hasattr(_native_xgr, "StructuralTag") and hasattr(
        _native_xgr, "get_model_structural_tag"
    )
except ImportError:
    _native_xgr = None
    _HAS_XGRAMMAR_NATIVE = False

from openaiapi import _xgrammar as xgr

if _HAS_XGRAMMAR_NATIVE:
    from xgrammar.testing import _is_grammar_accept_string
else:
    _is_grammar_accept_string = None  # pylint: disable=invalid-name

from openaiapi.environ import ToolStrictLevel, envs
from openaiapi.function_call.deepseekv41_detector import DeepSeekV41Detector
from openaiapi.function_call.function_call_parser import FunctionCallParser
from openaiapi.openai_protocol import (
    Function,
    JsonSchemaResponseFormat,
    ResponseFormat,
    Tool,
    ToolChoice,
    ToolChoiceFuncName,
)

DSML = "｜DSML｜"


def _wrapped(invoke: str) -> str:
    return f"<{DSML} calls>\n{invoke}\n</{DSML} calls>"


def _invoke(name: str, params: str = "") -> str:
    return f'<{DSML} invoke name="{name}">\n{params}\n</{DSML} invoke>'


def _param(name: str, is_string: str, value: str) -> str:
    return (
        f'<{DSML} parameter name="{name}" string="{is_string}">{value}</{DSML} parameter>'
    )


def _weather_call(city: str = "SF") -> str:
    return _wrapped(_invoke("get_weather", _param("city", "true", city)))


class TestDeepSeekV41Streaming(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                ),
            )
        ]

    def _feed(self, chunks):
        detector = DeepSeekV41Detector()
        normal, calls = "", []
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            normal += result.normal_text
            calls.extend(result.calls)
        return normal, calls

    def test_structural_tag_name_and_tokens(self):
        detector = DeepSeekV41Detector()
        self.assertEqual(detector.bot_token, "<｜DSML｜ calls>")
        self.assertEqual(detector.eot_token, "</｜DSML｜ calls>")
        self.assertEqual(detector.invoke_start_token, "<｜DSML｜ invoke")
        self.assertEqual(detector.invoke_end_token, "</｜DSML｜ invoke>")
        self.assertEqual(detector.get_structural_tag_name(), "deepseek_v4_1")

    def test_ignores_unspaced_v4_dsml(self):
        unspaced = (
            "<｜DSML｜tool_calls>\n"
            '<｜DSML｜invoke name="get_weather">\n'
            '<｜DSML｜parameter name="city" string="true">SF</｜DSML｜parameter>\n'
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>"
        )
        result = DeepSeekV41Detector().detect_and_parse(unspaced, self.tools)
        self.assertEqual(result.calls, [])

    def test_preamble_in_same_delta_as_tool_call(self):
        text = "Let me check.\n" + _weather_call()
        normal, calls = self._feed([text])
        self.assertEqual([c.name for c in calls if c.name], ["get_weather"])
        self.assertEqual(
            normal, DeepSeekV41Detector().detect_and_parse(text, self.tools).normal_text
        )

    def test_preamble_before_bare_invoke_without_wrapper(self):
        text = "Checking.\n" + _invoke("get_weather", _param("city", "true", "SF"))
        normal, calls = self._feed([text])
        self.assertIn("Checking.", normal)
        self.assertEqual([c.name for c in calls if c.name], ["get_weather"])

    def test_no_dsml_markers_leak_into_normal_text(self):
        text = "Prose.\n" + _weather_call()
        normal, _ = self._feed([text[i:i + 4] for i in range(0, len(text), 4)])
        self.assertNotIn(DSML, normal)

    def test_incomplete_invoke_with_partial_json_holds_until_closed(self):
        detector = DeepSeekV41Detector()
        result = detector.parse_streaming_increment(
            f'Checking.\n<{DSML} calls>\n<{DSML} invoke name="get_weather">\n'
            f'<{DSML} parameter name="city" string="false">{{"a"',
            self.tools,
        )
        self.assertEqual(result.calls, [])
        self.assertNotIn(DSML, result.normal_text)
        end = detector.finish(self.tools)
        self.assertEqual(end.calls, [])
        self.assertNotIn(DSML, end.normal_text)
        self.assertIn("Checking.", result.normal_text + end.normal_text)

    def test_non_streaming_parses_every_tool_calls_section(self):
        result = DeepSeekV41Detector().detect_and_parse(
            f"{_weather_call('SF')}\n{_weather_call('NY')}", self.tools
        )
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(json.loads(result.calls[0].parameters), {"city": "SF"})
        self.assertEqual(json.loads(result.calls[1].parameters), {"city": "NY"})

    def test_parse_error_fails_closed_without_leaking_or_duplicating(self):
        detector = DeepSeekV41Detector()
        with patch.object(
            DeepSeekV41Detector,
            "_parse_parameters_from_xml",
            side_effect=RuntimeError("boom"),
        ):
            first = detector.parse_streaming_increment(
                "Checking.\n" + _weather_call(), self.tools
            )
            self.assertEqual(detector._buffer, "")
            second = detector.parse_streaming_increment(" tail", self.tools)
        self.assertEqual(first.normal_text, "Checking.\n")
        self.assertNotIn(DSML, first.normal_text)
        self.assertEqual(second.normal_text, " tail")
        self.assertEqual(first.calls, [])

    def test_registration_and_legacy_alias(self):
        p = FunctionCallParser(self.tools, "deepseekv41")
        self.assertIsInstance(p.detector, DeepSeekV41Detector)
        import pytest
        with pytest.warns(DeprecationWarning):
            p_legacy = FunctionCallParser(self.tools, "deepseek_v41")
        self.assertIsInstance(p_legacy.detector, DeepSeekV41Detector)


class TestDeepSeekV41AutoJsonOrToolGrammar(unittest.TestCase):
    """Tests refactored Ksana MR !115: deepseek_v4_1 auto + JSON joint grammar."""

    ANSWER_SCHEMA = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }

    def _tools(self, strict: bool = True):
        return [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather",
                    strict=strict,
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                ),
            )
        ]

    def test_non_thinking_auto_with_json_schema_builds_or_format(self):
        parser = FunctionCallParser(self._tools(strict=True), "deepseekv41")
        rf = {"type": "json_schema", "json_schema": {"name": "resp", "schema": self.ANSWER_SCHEMA}}
        res = parser.get_structure_constraint("auto", thinking_mode=False, response_format=rf)
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "structural_tag")
        self.assertIsInstance(res[1], xgr.StructuralTag)
        d = res[1].model_dump()
        self.assertEqual(d["format"]["type"], "or")
        self.assertEqual(len(d["format"]["elements"]), 2)
        tool_branch, json_branch = d["format"]["elements"]
        self.assertEqual(tool_branch["type"], "sequence")
        self.assertIn("<｜DSML｜ calls>", json.dumps(tool_branch, ensure_ascii=False))
        self.assertEqual(json_branch["type"], "json_schema")
        self.assertEqual(json_branch["json_schema"], self.ANSWER_SCHEMA)

    def test_thinking_auto_with_json_schema_wraps_think_before_or(self):
        parser = FunctionCallParser(self._tools(strict=True), "deepseekv41")
        rf = ResponseFormat(
            type="json_schema",
            json_schema=JsonSchemaResponseFormat(name="resp", schema=self.ANSWER_SCHEMA),
        )
        res = parser.get_structure_constraint("auto", thinking_mode=True, response_format=rf)
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "structural_tag")
        d = res[1].model_dump()
        self.assertEqual(d["format"]["type"], "sequence")
        self.assertEqual(len(d["format"]["elements"]), 2)
        think_elem, or_elem = d["format"]["elements"]
        self.assertEqual(think_elem["type"], "tag")
        self.assertEqual(or_elem["type"], "or")
        self.assertEqual(len(or_elem["elements"]), 2)
        self.assertIn("<｜DSML｜ calls>", json.dumps(or_elem["elements"][0], ensure_ascii=False))
        self.assertEqual(or_elem["elements"][1]["type"], "json_schema")
        self.assertEqual(or_elem["elements"][1]["json_schema"], self.ANSWER_SCHEMA)

    def test_auto_with_json_object_uses_object_schema(self):
        parser = FunctionCallParser(self._tools(strict=False), "deepseekv41")
        for rf in ({"type": "json_object"}, ResponseFormat(type="json_object")):
            with self.subTest(rf=rf):
                res = parser.get_structure_constraint("auto", thinking_mode=False, response_format=rf)
                self.assertIsNotNone(res)
                d = res[1].model_dump()
                self.assertEqual(d["format"]["type"], "or")
                self.assertEqual(d["format"]["elements"][1]["json_schema"], {"type": "object"})

    def test_strict_level_parameter_and_parallel_false_respected(self):
        with envs.KSANA_TOOL_STRICT_LEVEL.override(ToolStrictLevel.PARAMETER.value):
            parser = FunctionCallParser(self._tools(strict=False), "deepseekv41")
            rf = {"type": "json_object"}
            res = parser.get_structure_constraint(
                "auto", parallel_tool_calls=False, thinking_mode=False, response_format=rf
            )
            self.assertIsNotNone(res)
            serialized = res[1].model_dump_json()
            self.assertIn('"city"', serialized)
            self.assertIn('"stop_after_first":true', serialized.replace(" ", ""))

    def test_empty_tools_returns_none_to_fall_back_to_json(self):
        parser = FunctionCallParser([], "deepseekv41")
        res = parser.get_structure_constraint(
            "auto", response_format={"type": "json_object"}
        )
        self.assertIsNone(res)

    def test_required_and_named_ignore_response_format_joint_grammar(self):
        parser = FunctionCallParser(self._tools(strict=True), "deepseekv41")
        rf = {"type": "json_object"}
        for tc in ("required", ToolChoice(function=ToolChoiceFuncName(name="get_weather"))):
            res = parser.get_structure_constraint(tc, thinking_mode=False, response_format=rf)
            self.assertIsNotNone(res)
            self.assertEqual(res[0], "structural_tag")
            self.assertNotEqual(res[1].model_dump()["format"]["type"], "or")

    def test_text_or_structural_tag_response_format(self):
        parser = FunctionCallParser(self._tools(strict=True), "deepseekv41")
        res_text = parser.get_structure_constraint(
            "auto", response_format={"type": "text"}
        )
        self.assertIsNotNone(res_text)
        self.assertNotEqual(res_text[1].model_dump()["format"]["type"], "or")

        res_stag = parser.get_structure_constraint(
            "auto", response_format={"type": "structural_tag", "structures": []}
        )
        self.assertIsNone(res_stag)

    def test_other_detectors_with_auto_and_json_return_none(self):
        for parser_name in ("deepseekv4", "deepseekv32", "kimi_k2", "kimi_k3", "hermes"):
            with self.subTest(parser_name=parser_name):
                parser = FunctionCallParser(self._tools(strict=True), parser_name)
                res = parser.get_structure_constraint(
                    "auto", response_format={"type": "json_object"}
                )
                self.assertIsNone(res)


@unittest.skipUnless(_HAS_XGRAMMAR_NATIVE, "requires native xgrammar >= 0.2.8")
class TestDeepSeekV41ConstrainedDecoding(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="lookup",
                    description="Lookup a value",
                    strict=True,
                    parameters={
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                ),
            ),
        ]

    def _grammar(self, choice="auto", parallel=True, thinking_mode=False, strict=True):
        tools = [
            t.model_copy(update={"function": t.function.model_copy(update={"strict": strict})})
            for t in self.tools
        ]
        kind, tag = FunctionCallParser(tools, "deepseekv41").get_structure_constraint(
            choice, parallel_tool_calls=parallel, thinking_mode=thinking_mode
        )
        self.assertEqual(kind, "structural_tag")
        self.assertIsInstance(tag, xgr.StructuralTag)
        return _native_xgr.Grammar.from_structural_tag(tag.model_dump_json())

    def _render(self, arguments, name="get_weather", count=1):
        params = "\n".join(
            f'<{DSML} parameter name="{k}" '
            f'string="{"true" if isinstance(v, str) else "false"}">'
            f'{v if isinstance(v, str) else json.dumps(v)}</{DSML} parameter>'
            for k, v in arguments.items()
        )
        invokes = "\n".join(f'<{DSML} invoke name="{name}">\n{params}\n</{DSML} invoke>' for _ in range(count))
        return f"<{DSML} calls>\n{invokes}\n</{DSML} calls><｜end▁of▁sentence｜>"

    def test_auto_and_required_enforce_spaced_dsml_and_strict_schema(self):
        for choice in ("auto", "required"):
            grammar = self._grammar(choice)
            self.assertEqual(_is_grammar_accept_string(grammar, "Plain answer.<｜end▁of▁sentence｜>"), choice == "auto")
            self.assertTrue(_is_grammar_accept_string(grammar, self._render({"city": "Paris"})))
            self.assertFalse(_is_grammar_accept_string(grammar, self._render({"unknown": "Paris"})))

    def test_recursive_root_ref_accepts_nested_json(self):
        for indirect in (False, True):
            with self.subTest(indirect=indirect):
                ref = "#/$defs/Node" if indirect else "#"
                schema = {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "child": {"anyOf": [{"$ref": ref}, {"type": "null"}]},
                    },
                    "required": ["label", "child"],
                    "additionalProperties": False,
                    "$defs": {"root_ref_0": {"type": "number"}},
                }
                if indirect:
                    schema["$defs"]["Node"] = {"$ref": "#"}
                self.tools[0].function.parameters = schema
                original_parameters = json.dumps(self.tools[0].function.parameters)
                grammar = self._grammar("required")
                leaf = {"label": "leaf", "child": None}
                branch = {"label": "branch", "child": leaf}
                for child, accepted in ((branch, True), ({"label": 1, "child": None}, False)):
                    rendered = self._render({"label": "root", "child": child})
                    call = "\n\n" + rendered.removesuffix("<｜end▁of▁sentence｜>")
                    self.assertEqual(_is_grammar_accept_string(grammar, call), accepted)
                self.assertEqual(json.dumps(self.tools[0].function.parameters), original_parameters)

    def test_parallel_and_named_choice_limit_calls(self):
        for parallel in (False, True):
            grammar = self._grammar(parallel=parallel)
            self.assertTrue(_is_grammar_accept_string(grammar, self._render({"city": "Paris"})))
            self.assertEqual(_is_grammar_accept_string(grammar, self._render({"city": "Paris"}, count=2)), parallel)
        grammar = self._grammar(ToolChoice(function=ToolChoiceFuncName(name="get_weather")))
        self.assertFalse(_is_grammar_accept_string(grammar, self._render({"city": "Paris"}, count=2)))
        self.assertFalse(_is_grammar_accept_string(grammar, self._render({"query": "Paris"}, name="lookup")))


if __name__ == "__main__":
    unittest.main()
