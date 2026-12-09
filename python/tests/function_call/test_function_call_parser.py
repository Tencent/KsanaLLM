import json
import re
import unittest
import warnings
from unittest.mock import patch

try:
    import xgrammar as _native_xgr
    _HAS_XGRAMMAR_NATIVE = hasattr(_native_xgr, "StructuralTag")
except ImportError:
    _native_xgr = None
    _HAS_XGRAMMAR_NATIVE = False

from openaiapi import _xgrammar as xgr

from openaiapi.openai_protocol import (
    Function,
    Tool,
    ToolChoice,
    ToolChoiceFuncName,
)
from openaiapi.function_call.base_format_detector import BaseFormatDetector
from openaiapi.function_call.core_types import StreamingParseResult
from openaiapi.function_call.deepseekv3_detector import DeepSeekV3Detector
from openaiapi.function_call.deepseekv4_detector import DeepSeekV4Detector
from openaiapi.function_call.deepseekv32_detector import DeepSeekV32Detector
from openaiapi.function_call.function_call_parser import FunctionCallParser
from openaiapi.function_call.glm4_moe_detector import Glm4MoeDetector
from openaiapi.function_call.glm47_moe_detector import Glm47MoeDetector
from openaiapi.function_call.json_array_parser import JsonArrayParser
from openaiapi.function_call.kimik2_detector import KimiK2Detector
from openaiapi.function_call.qwen3_coder_detector import Qwen3CoderDetector
from openaiapi.function_call.utils import get_schema_properties


class _OfflineDSMLTokenizer:
    """Deterministic offline tokenizer approximating DeepSeek-V3.2 BPE splits."""

    _SPECIAL_RE = re.compile(
        r"(</?｜DSML｜(?:function_calls|tool_calls|invoke|parameter)?"
        r"|</?｜tool▁calls▁(?:begin|end)｜"
        r"|</?｜tool▁call▁(?:begin|end)｜"
        r"|｜tool▁sep｜"
        r"|\s+"
        r"|[A-Za-z0-9_]{1,3}"
        r"|.)",
        re.DOTALL,
    )

    def __init__(self):
        self._id_to_tok = {}
        self._tok_to_id = {}

    def encode(self, text: str, add_special_tokens: bool = False):
        ids = []
        for tok in self._SPECIAL_RE.findall(text):
            tid = self._tok_to_id.get(tok)
            if tid is None:
                tid = len(self._id_to_tok) + 100
                self._tok_to_id[tok] = tid
                self._id_to_tok[tid] = tok
            ids.append(tid)
        return ids

    def decode(self, token_ids):
        return "".join(self._id_to_tok[tid] for tid in token_ids)


def _shared_tokenizer(path: str):
    return _OfflineDSMLTokenizer()


class TestBaseFormatDetector(unittest.TestCase):
    """Test buffer management and sequential tool index assignment in BaseFormatDetector."""

    def setUp(self):
        """Set up test detector and tools."""

        # Create a concrete implementation of BaseFormatDetector for testing
        class TestFormatDetector(BaseFormatDetector):
            def __init__(self):
                super().__init__()
                self.bot_token = "<tool_call>"
                self.eot_token = "</tool_call>"

            def detect_and_parse(self, text, tools):
                # Not used in streaming tests
                pass

            def has_tool_call(self, text):
                return "<tool_call>" in text

            def structure_info(self):
                # Not used in streaming tests
                pass

        self.detector = TestFormatDetector()
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_tourist_attractions",
                    description="Get tourist attractions",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
        ]

    def test_sequential_tool_index_assignment(self):
        """Test that multiple tool calls get sequential tool_index values (0, 1, 2, ...)."""
        # Simulate streaming chunks for two consecutive tool calls
        chunks = [
            "<tool_call>",
            '{"name": "get_weather", ',
            '"arguments": {"city": "Paris"}}',
            ", ",
            '{"name": "get_tourist_attractions", ',
            '"arguments": {"city": "London"}}',
            "</tool_call>",
        ]

        tool_indices_seen = []

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)

            if result.calls:
                for call in result.calls:
                    if call.tool_index is not None:
                        tool_indices_seen.append(call.tool_index)

        # Verify we got sequential tool indices
        unique_indices = sorted(set(tool_indices_seen))
        self.assertEqual(
            unique_indices,
            [0, 1],
            f"Expected sequential tool indices [0, 1], got {unique_indices}",
        )

    def test_buffer_content_preservation(self):
        """Test that buffer correctly preserves unprocessed content when tool completes."""
        # Test simpler scenario: tool completion followed by new tool start
        chunks = [
            "<tool_call>",
            '{"name": "get_weather", ',
            '"arguments": {"city": "Paris"}}',
            ", ",
            '{"name": "get_tourist_attractions", ',
            '"arguments": {"city": "London"}} </tool_call>',
        ]

        tool_calls_seen = []

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            if result.calls:
                for call in result.calls:
                    if (
                        call.name
                    ):  # Only count calls with names (not just parameter updates)
                        tool_calls_seen.append(call.name)

        # Should see both tool names
        self.assertIn("get_weather", tool_calls_seen, "Should process first tool")
        self.assertIn(
            "get_tourist_attractions", tool_calls_seen, "Should process second tool"
        )

    def test_current_tool_id_increment_on_completion(self):
        """Test that current_tool_id increments when a tool completes."""
        # Initial state
        self.assertEqual(
            self.detector.current_tool_id, -1, "Should start with current_tool_id=-1"
        )

        # Process first tool completely
        chunks = [
            "<tool_call>",
            '{"name": "get_weather", ',
        ]

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)

        self.assertEqual(
            self.detector.current_tool_id, 0, "current_tool_id should be 0"
        )
        self.assertEqual(
            result.calls[0].name, "get_weather", "The first tool should be get_weather"
        )
        self.assertEqual(
            result.calls[0].tool_index, 0, "The first tool index should be 0"
        )

        # Complete second tool name - this should show that current_tool_id is now 1
        result = self.detector.parse_streaming_increment(
            '"arguments": {"city": "Paris"}}, {"name": "get_', self.tools
        )
        self.assertEqual(result.calls[0].parameters, '{"city": "Paris"}')

        self.assertEqual(
            self.detector.current_tool_id,
            1,
            "current_tool_id should be 1 after first tool completes and second tool starts",
        )

        result = self.detector.parse_streaming_increment(
            'tourist_attractions", ', self.tools
        )

        # Second tool should have tool_index=1
        tourist_calls = [
            call for call in result.calls if call.name == "get_tourist_attractions"
        ]
        self.assertEqual(
            tourist_calls[0].tool_index, 1, "Second tool should have tool_index=1"
        )

    def test_buffer_reset_on_invalid_tool(self):
        """Test that buffer and state are reset when an invalid tool name is encountered."""
        # Start fresh with an invalid tool name from the beginning
        result = self.detector.parse_streaming_increment(
            '<tool_call>{"name": "invalid_tool", ', self.tools
        )

        # Should return empty result and reset state
        self.assertEqual(result.calls, [], "Should return no calls for invalid tool")
        self.assertEqual(
            self.detector.current_tool_id,
            -1,
            "current_tool_id should remain -1 for invalid tool",
        )
        self.assertEqual(
            self.detector._buffer, "", "Buffer should be cleared for invalid tool"
        )

    def test_chinese_characters_not_double_escaped(self):
        """Test that Chinese characters in tool call parameters are not double-escaped."""
        # Test with Chinese city name "杭州" (Hangzhou)
        chunks = [
            "<tool_call>",
            '{"name": "get_weather", ',
            '"arguments": {"city": "杭州"}}',
            "</tool_call>",
        ]

        accumulated_parameters = {}
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            if result.calls:
                for call in result.calls:
                    if call.parameters:
                        tool_idx = call.tool_index if call.tool_index is not None else 0
                        if tool_idx not in accumulated_parameters:
                            accumulated_parameters[tool_idx] = ""
                        accumulated_parameters[tool_idx] += call.parameters

        # Verify that Chinese characters are preserved (not escaped as \uXXXX)
        self.assertGreater(
            len(accumulated_parameters), 0, "Should have parsed parameters"
        )
        final_params_str = accumulated_parameters[0]

        # The parameters string should contain the actual Chinese characters, not escaped Unicode
        self.assertIn(
            "杭州", final_params_str, "Should contain actual Chinese characters"
        )
        self.assertNotIn(
            "\\u676d", final_params_str, "Should not contain escaped Unicode sequences"
        )
        self.assertNotIn(
            "\\u5dde", final_params_str, "Should not contain escaped Unicode sequences"
        )

        # Verify the JSON can be parsed and contains the correct value
        params = json.loads(final_params_str)
        self.assertEqual(
            params["city"], "杭州", "Should correctly parse Chinese city name"
        )

    def test_chinese_characters_incremental_streaming(self):
        """Test that Chinese characters work correctly with incremental streaming."""
        # Test incremental streaming with Chinese characters
        chunks = [
            "<tool_call>",
            '{"name": "get_weather", ',
            '"arguments": {"city": "',
            "杭州",
            '"}}',
            "</tool_call>",
        ]

        accumulated_parameters = {}
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            if result.calls:
                for call in result.calls:
                    if call.parameters:
                        tool_idx = call.tool_index if call.tool_index is not None else 0
                        if tool_idx not in accumulated_parameters:
                            accumulated_parameters[tool_idx] = ""
                        accumulated_parameters[tool_idx] += call.parameters

        # Verify Chinese characters are preserved throughout streaming
        self.assertGreater(
            len(accumulated_parameters), 0, "Should have parsed parameters"
        )
        final_params_str = accumulated_parameters[0]

        # Should contain actual Chinese characters, not escaped
        self.assertIn(
            "杭州", final_params_str, "Should contain actual Chinese characters"
        )

        # Parse and verify
        params = json.loads(final_params_str)
        self.assertEqual(
            params["city"], "杭州", "Should correctly parse Chinese city name"
        )


class TestKimiK2Detector(unittest.TestCase):
    def setUp(self):
        """Set up test tools and detector."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_tourist_attractions",
                    description="Get tourist attractions",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
        ]
        self.detector = KimiK2Detector()

    def test_multiple_tool_calls(self):
        """Test parsing multiple tool calls in a complete text."""
        text = (
            '<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0'
            '<|tool_call_argument_begin|>{"city": "Paris"}<|tool_call_end|>'
            '<|tool_call_begin|>functions.get_tourist_attractions:1'
            '<|tool_call_argument_begin|>{"city": "London"}<|tool_call_end|>'
            '<|tool_calls_section_end|>'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(result.calls[0].parameters, '{"city": "Paris"}')
        self.assertEqual(result.calls[1].name, "get_tourist_attractions")
        self.assertEqual(result.calls[1].parameters, '{"city": "London"}')
        self.assertEqual(result.normal_text, "")

    def test_streaming_multiple_tool_calls(self):
        """Test streaming incremental parsing of multiple tool calls."""
        chunks = [
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{",
            '"city": "Paris"',
            "}<|tool_call_end|>",
            "<|tool_call_begin|>functions.get_tourist_attractions:1<|tool_call_argument_begin|>{",
            '"city": "London"',
            "}<|tool_call_end|>",
            "<|tool_calls_section_end|>",
        ]

        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if tool_call_chunk.tool_index is not None:
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})

                    tc = tool_calls[tool_call_chunk.tool_index]

                    if tool_call_chunk.name:
                        tc["name"] += tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(tool_calls[0]["parameters"], '{"city": "Paris"}')
        self.assertEqual(tool_calls[1]["name"], "get_tourist_attractions")
        self.assertEqual(tool_calls[1]["parameters"], '{"city": "London"}')

    def test_tool_call_completion(self):
        """Test that the buffer and state are reset after a tool call is completed."""
        chunks = [
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{",
            '"city": "Paris"',
            "}",
            "<|tool_call_end|>",
            "<|tool_calls_section_end|>",
        ]

        for chunk in chunks:
            self.detector.parse_streaming_increment(chunk, self.tools)

        # After processing all chunks, the buffer should be empty and current_tool_id should be reset
        self.assertEqual(self.detector._buffer, "")
        self.assertEqual(self.detector.current_tool_id, 1)

    def test_tool_name_streaming(self):
        """Test that tool names are streamed correctly with the right index."""
        chunks = [
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{",
            '"city": "Paris"',
            "}",
            "<|tool_call_end|>",
            "<|tool_call_begin|>functions.get_tourist_attractions:1<|tool_call_argument_begin|>{",
        ]

        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if tool_call_chunk.tool_index is not None:
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})

                    tc = tool_calls[tool_call_chunk.tool_index]

                    if tool_call_chunk.name:
                        tc["name"] += tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(tool_calls[0]["parameters"], '{"city": "Paris"}')
        self.assertEqual(tool_calls[1]["name"], "get_tourist_attractions")

    def test_invalid_tool_call(self):
        """Test that invalid tool calls are handled correctly."""
        text = 'invalid_tool:0<|tool_call_argument_begin|>{"city": "Paris"}<|tool_call_end|><|tool_calls_section_end|>'
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)
        self.assertEqual(result.normal_text, text)

    def test_partial_tool_call(self):
        """Test that partial tool calls are handled correctly in streaming mode."""
        chunks = [
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{",
            '"city": "Paris"',
        ]

        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if tool_call_chunk.tool_index is not None:
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})

                    tc = tool_calls[tool_call_chunk.tool_index]

                    if tool_call_chunk.name:
                        tc["name"] += tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(tool_calls[0]["parameters"], '{"city": "Paris"')


class TestDeepSeekV3Detector(unittest.TestCase):
    def setUp(self):
        """Set up test tools and detector for DeepSeekV3 format testing."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_tourist_attractions",
                    description="Get tourist attractions",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["city"],
                    },
                ),
            ),
        ]
        self.detector = DeepSeekV3Detector()

    def test_parse_streaming_multiple_tool_calls_with_multi_token_chunk(self):
        """Test parsing multiple tool calls when streaming chunks contains multi-tokens (e.g. DeepSeekV3 enable MTP)"""
        # Simulate streaming chunks with multi-tokens for two consecutive tool calls
        chunks = [
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁call▁begin｜>function",
            "<｜tool▁sep｜>get",
            "_weather\n",
            "```json\n",
            '{"city":',
            '"Shanghai',
            '"}\n```<｜tool▁call▁end｜>',
            "\n<｜tool▁call▁begin｜>",
            "function<｜tool▁sep｜>",
            "get_tour",
            "ist_att",
            'ractions\n```json\n{"',
            'city": "',
            'Beijing"}\n',
            "```<｜tool▁call▁end｜>",
            "<｜tool▁calls▁end｜>",
        ]

        tool_calls_seen = []
        tool_calls_parameters = []

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            if result.calls:
                for call in result.calls:
                    if call.name:
                        tool_calls_seen.append(call.name)
                    if call.parameters:
                        tool_calls_parameters.append(call.parameters)

        # Should see both tool names
        self.assertIn("get_weather", tool_calls_seen, "Should process first tool")
        self.assertIn(
            "get_tourist_attractions", tool_calls_seen, "Should process second tool"
        )

        # Verify that the parameters are valid JSON and contain the expected content
        params1 = json.loads(tool_calls_parameters[0])
        params2 = json.loads(tool_calls_parameters[1])
        self.assertEqual(params1["city"], "Shanghai")
        self.assertEqual(params2["city"], "Beijing")


class TestDeepSeekV32Detector(unittest.TestCase):
    def setUp(self):
        """Set up test tools and detector for DeepSeekV32 format testing."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="search",
                    description="Searches for information related to query and displays topn results.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query string",
                            },
                            "topn": {
                                "type": "integer",
                                "description": "Number of top results to display",
                                "default": 10,
                            },
                            "source": {
                                "type": "string",
                                "description": "Source to search within",
                                "enum": ["web", "news"],
                                "default": "web",
                            },
                        },
                        "required": ["query"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_favorite_tourist_spot",
                    description="Return the favorite tourist spot for a given city.",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                ),
            ),
        ]
        self.detector = DeepSeekV32Detector()
        self.tokenizer = _shared_tokenizer("deepseek-ai/DeepSeek-V3.2")
        self.interval = 1

    def test_detect_and_parse_xml_format(self):
        """Test parsing standard XML format (DSML)"""
        text = """I'll help you with information about San Francisco and get its favorite tourist spot for you.\n\n
        <｜DSML｜function_calls>\n
            <｜DSML｜invoke name="get_favorite_tourist_spot">\n
                <｜DSML｜parameter name="city" string="true">San Francisco</｜DSML｜parameter>\n
            </｜DSML｜invoke>\n
            <｜DSML｜invoke name="search">
                <｜DSML｜parameter name="query" string="true">WebNav benchmark</｜DSML｜parameter>
                <｜DSML｜parameter name="topn" string="false">10</｜DSML｜parameter>
                <｜DSML｜parameter name="source" string="true">web</｜DSML｜parameter>
            </｜DSML｜invoke>
        </｜DSML｜function_calls>
        """
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertIn("I'll help you with information", result.normal_text)
        self.assertEqual(len(result.calls), 2)

        # Check first call
        call1 = result.calls[0]
        self.assertEqual(call1.name, "get_favorite_tourist_spot")
        params1 = json.loads(call1.parameters)
        self.assertEqual(params1["city"], "San Francisco")

        # Check second call
        call2 = result.calls[1]
        self.assertEqual(call2.name, "search")
        params2 = json.loads(call2.parameters)
        self.assertEqual(params2["query"], "WebNav benchmark")
        self.assertEqual(params2["topn"], 10)
        self.assertEqual(params2["source"], "web")

    def test_detect_and_parse_json_format(self):
        """Test parsing JSON format inside invoke tags"""
        text = """I'll help you with information about San Francisco and get its favorite tourist spot for you.

        <｜DSML｜function_calls>
            <｜DSML｜invoke name="get_favorite_tourist_spot">
            {
                "city": "San Francisco"
            }
        </｜DSML｜invoke>
            <｜DSML｜invoke name="search">
            {
                "query": "WebNav benchmark",
                "topn": 10,
                "source": "web"
            }
        </｜DSML｜invoke>
        </｜DSML｜function_calls>
        """
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertIn("I'll help you with information", result.normal_text)
        self.assertEqual(len(result.calls), 2)

        # Check first call
        call1 = result.calls[0]
        self.assertEqual(call1.name, "get_favorite_tourist_spot")
        params1 = json.loads(call1.parameters)
        self.assertEqual(params1["city"], "San Francisco")

        # Check second call
        call2 = result.calls[1]
        self.assertEqual(call2.name, "search")
        params2 = json.loads(call2.parameters)
        self.assertEqual(params2["query"], "WebNav benchmark")
        self.assertEqual(params2["topn"], 10)
        self.assertEqual(params2["source"], "web")

    def test_streaming_xml_format(self):
        """Test streaming parsing of XML format"""
        text = """<｜DSML｜function_calls>
            <｜DSML｜invoke name="get_favorite_tourist_spot">
                <｜DSML｜parameter name="city" string="true">San Francisco</｜DSML｜parameter>
                <｜DSML｜parameter name="another_city" string="true">London</｜DSML｜parameter>
                <｜DSML｜parameter name="topn" string="false">10</｜DSML｜parameter>
                <｜DSML｜parameter name="obj" string="false">{"name": "John", "age": 30}</｜DSML｜parameter>
            </｜DSML｜invoke>
        </｜DSML｜function_calls>"""

        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        chunk_ids = [
            input_ids[i:i + self.interval]
            for i in range(0, len(input_ids), self.interval)
        ]
        chunks = [self.tokenizer.decode(chunk_id) for chunk_id in chunk_ids]

        tool_calls_by_index = {}

        num_tool_call_chunks = 0
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for call in result.calls:
                num_tool_call_chunks += 1
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(num_tool_call_chunks, 1)

        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "get_favorite_tourist_spot")
        params = json.loads(tool_calls_by_index[0]["parameters"])
        self.assertEqual(params["city"], "San Francisco")
        self.assertEqual(params["another_city"], "London")
        self.assertEqual(params["topn"], 10)
        self.assertEqual(params["obj"]["name"], "John")
        self.assertEqual(params["obj"]["age"], 30)

    def test_streaming_json_format(self):
        """Test streaming parsing of JSON format"""
        text = """<｜DSML｜function_calls>
            <｜DSML｜invoke name="get_favorite_tourist_spot">
            {
                "city": "San Francisco",
                "another_city": "London",
                "topn": 10,
                "obj": {
                    "name": "John",
                    "age": 30
                }
            }
            </｜DSML｜invoke>
        </｜DSML｜function_calls>"""

        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        chunk_ids = [
            input_ids[i:i + self.interval]
            for i in range(0, len(input_ids), self.interval)
        ]
        chunks = [self.tokenizer.decode(chunk_id) for chunk_id in chunk_ids]

        tool_calls_by_index = {}

        num_tool_call_chunks = 0
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for call in result.calls:
                num_tool_call_chunks += 1
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        self.assertEqual(num_tool_call_chunks, 1)
        self.assertEqual(len(tool_calls_by_index), 1)
        self.assertEqual(tool_calls_by_index[0]["name"], "get_favorite_tourist_spot")

        # Clean up parameters string if needed (trim whitespace)
        params_str = tool_calls_by_index[0]["parameters"].strip()
        params = json.loads(params_str)
        self.assertEqual(params["city"], "San Francisco")

    def test_detect_and_parse_no_parameters(self):
        """Test parsing function calls with no parameters (non-streaming)"""
        # Add a no-parameter tool
        tools_with_no_param = self.tools + [
            Tool(
                type="function",
                function=Function(
                    name="get_date",
                    description="Get the current date.",
                    parameters={"type": "object", "properties": {}},
                ),
            ),
        ]

        text = """Let me get the current date for you.

<｜DSML｜function_calls>
<｜DSML｜invoke name="get_date">
</｜DSML｜invoke>
</｜DSML｜function_calls>"""

        result = self.detector.detect_and_parse(text, tools_with_no_param)

        self.assertIn("Let me get the current date", result.normal_text)
        self.assertEqual(len(result.calls), 1)

        call = result.calls[0]
        self.assertEqual(call.name, "get_date")
        params = json.loads(call.parameters)
        self.assertEqual(params, {})

    def test_streaming_no_parameters(self):
        """Test streaming parsing of function calls with no parameters.

        This test verifies the fix for the bug where functions with no parameters
        were being silently skipped in streaming mode.
        """
        # Add a no-parameter tool
        tools_with_no_param = self.tools + [
            Tool(
                type="function",
                function=Function(
                    name="get_date",
                    description="Get the current date.",
                    parameters={"type": "object", "properties": {}},
                ),
            ),
        ]

        text = """<｜DSML｜function_calls>
<｜DSML｜invoke name="get_date">
</｜DSML｜invoke>
</｜DSML｜function_calls>"""

        # Reset detector state
        self.detector = DeepSeekV32Detector()

        # Simulate streaming by splitting into small chunks
        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        chunk_ids = [
            input_ids[i:i + self.interval]
            for i in range(0, len(input_ids), self.interval)
        ]
        chunks = [self.tokenizer.decode(chunk_id) for chunk_id in chunk_ids]

        tool_calls_by_index = {}

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, tools_with_no_param)
            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        # Verify that the no-parameter function was correctly parsed
        self.assertEqual(
            len(tool_calls_by_index), 1, "Should have exactly one tool call"
        )
        self.assertEqual(tool_calls_by_index[0]["name"], "get_date")

        # Parameters should be empty JSON object
        params_str = tool_calls_by_index[0]["parameters"].strip()
        params = json.loads(params_str)
        self.assertEqual(params, {})

    def test_streaming_no_parameters_with_whitespace(self):
        """Test streaming parsing when invoke content has only whitespace (newlines)."""
        tools_with_no_param = self.tools + [
            Tool(
                type="function",
                function=Function(
                    name="get_date",
                    description="Get the current date.",
                    parameters={"type": "object", "properties": {}},
                ),
            ),
        ]

        # This format has newlines inside the invoke tag (common model output)
        text = """<｜DSML｜function_calls>
<｜DSML｜invoke name="get_date">

</｜DSML｜invoke>
</｜DSML｜function_calls>"""

        # Reset detector state
        self.detector = DeepSeekV32Detector()

        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        chunk_ids = [
            input_ids[i:i + self.interval]
            for i in range(0, len(input_ids), self.interval)
        ]
        chunks = [self.tokenizer.decode(chunk_id) for chunk_id in chunk_ids]

        tool_calls_by_index = {}

        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, tools_with_no_param)
            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }

                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )

        # Should still parse correctly even with whitespace-only content
        self.assertEqual(
            len(tool_calls_by_index), 1, "Should have exactly one tool call"
        )
        self.assertEqual(tool_calls_by_index[0]["name"], "get_date")
        params = json.loads(tool_calls_by_index[0]["parameters"])
        self.assertEqual(params, {})

    def test_get_model_structural_tag(self):
        self.assertEqual(self.detector.get_structural_tag_name(), "deepseek_v3_2")

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)
            serialized = structural_tag.model_dump_json()
            self.assertIn("</｜DSML｜invoke>\\n", serialized)
            self.assertNotIn("</｜DSML｜invoke>\\n\\n", serialized)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        tool_choice_name = ToolChoiceFuncName(name="search")
        tool_choice = ToolChoice(function=tool_choice_name)
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

    def test_self_closing_zero_arg_invoke(self):
        """V32 inherits the same regex; verify self-closing parses to empty
        params here too (V32 model rarely emits this shape, but the parser
        must agree with V4 since V4 inherits from V32)."""
        submit_tool = Tool(
            type="function",
            function=Function(
                name="submit",
                parameters={"type": "object", "properties": {}},
            ),
        )
        text = (
            '<｜DSML｜function_calls>\n<｜DSML｜invoke name="submit"/>\n'
            "</｜DSML｜function_calls>"
        )
        result = self.detector.detect_and_parse(text, [submit_tool])
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "submit")
        self.assertEqual(json.loads(result.calls[0].parameters), {})


class TestDeepSeekV4Detector(unittest.TestCase):
    def setUp(self):
        """Set up test tools and detector for DeepSeekV4 format testing."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="search",
                    description="Searches for information related to query and displays topn results.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query string",
                            },
                            "topn": {
                                "type": "integer",
                                "description": "Number of top results to display",
                                "default": 10,
                            },
                            "source": {
                                "type": "string",
                                "description": "Source to search within",
                                "enum": ["web", "news"],
                                "default": "web",
                            },
                        },
                        "required": ["query"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_favorite_tourist_spot",
                    description="Return the favorite tourist spot for a given city.",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                ),
            ),
        ]
        self.detector = DeepSeekV4Detector()

    def test_get_model_structural_tag(self):
        self.assertEqual(self.detector.get_structural_tag_name(), "deepseek_v4")

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)
            serialized = structural_tag.model_dump_json()
            self.assertIn("</｜DSML｜invoke>\\n", serialized)
            self.assertNotIn("</｜DSML｜invoke>\\n\\n", serialized)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        tool_choice_name = ToolChoiceFuncName(name="search")
        tool_choice = ToolChoice(function=tool_choice_name)
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)


class TestQwen3CoderDetector(unittest.TestCase):
    """Test suite for Qwen3CoderDetector."""

    def setUp(self):
        """Initialize test fixtures before each test method."""
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_current_weather",
                    parameters={
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                            "days": {"type": "integer"},
                        },
                        "required": ["location"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="sql_interpreter",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "dry_run": {"type": "boolean"},
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="TodoWrite",
                    parameters={
                        "type": "object",
                        "properties": {
                            "todos": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "content": {"type": "string"},
                                        "status": {"type": "string"},
                                    },
                                    "required": ["content", "status"],
                                },
                            },
                        },
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="get_current_time",
                    parameters={
                        "type": "object",
                        "properties": {
                            "cities": {
                                "anyOf": [
                                    {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                    {"type": "null"},
                                ],
                                "default": None,
                            }
                        },
                    },
                ),
            ),
        ]
        self.detector = Qwen3CoderDetector()

    # ==================== Basic Functionality Tests ====================

    def test_plain_text_only(self):
        """
        Test parsing of plain text without any tool calls.

        Scenario: Input contains only plain text, no tool call markers.
        Purpose: Verify that plain text is correctly identified and no false tool calls are detected.
        """
        text = "This is plain text without any tool calls."
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(result.normal_text, text)
        self.assertEqual(len(result.calls), 0)

    def test_single_tool_call_with_text_prefix(self):
        """
        Test parsing of tool call with preceding text.

        Scenario: Input has plain text followed by a tool call.
        Purpose: Verify correct separation of text and tool call.
        """
        text = """Let me check the weather for you.

<tool_call>
<function=get_current_weather>
<parameter=location>New York</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertTrue(result.normal_text.startswith("Let me check"))
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "get_current_weather")

    def test_multiple_tool_calls(self):
        """
        Test parsing of multiple consecutive tool calls.

        Scenario: Input contains two tool calls one after another.
        Purpose: Verify that multiple tool calls are correctly identified and parsed.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location>New York</parameter>
</function>
</tool_call>
<tool_call>
<function=sql_interpreter>
<parameter=query>SELECT * FROM users</parameter>
<parameter=dry_run>True</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_current_weather")
        self.assertEqual(result.calls[1].name, "sql_interpreter")

        params1 = json.loads(result.calls[0].parameters)
        self.assertEqual(params1["location"], "New York")

        params2 = json.loads(result.calls[1].parameters)
        self.assertEqual(params2["query"], "SELECT * FROM users")
        self.assertEqual(params2["dry_run"], True)

    # ==================== Streaming Tests ====================

    def test_streaming_single_tool_call(self):
        """
        Test streaming parsing of a single tool call.

        Scenario: Tool call is fed incrementally in chunks.
        Purpose: Verify streaming parser correctly assembles tool call from chunks.
        """
        chunks = [
            "<tool_call>",
            "<function=get_current_weather>",
            "<parameter=location>",
            "Boston",
            "</parameter>",
            "<parameter=unit>celsius</parameter>",
            "</function>",
            "</tool_call>",
        ]

        detector = Qwen3CoderDetector()
        all_calls = []
        collected_params = ""

        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            all_calls.extend(result.calls)
            for call in result.calls:
                if call.parameters:
                    collected_params += call.parameters

        # Verify we got the tool call
        self.assertGreater(len(all_calls), 0)

        # Verify parameters were collected
        if collected_params:
            params = json.loads(collected_params)
            self.assertEqual(params["location"], "Boston")
            self.assertEqual(params["unit"], "celsius")

    def test_streaming_with_text_and_tool(self):
        """
        Test streaming parsing with mixed text and tool call.

        Scenario: Stream contains plain text followed by a tool call.
        Purpose: Verify correct separation in streaming mode.
        """
        chunks = [
            "Let me ",
            "help you.\n\n",
            "<tool_call>",
            "<function=get_current_weather>",
            "<parameter=location>Paris</parameter>",
            "</function>",
            "</tool_call>",
        ]

        detector = Qwen3CoderDetector()
        full_text = ""
        all_calls = []

        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            if result.normal_text:
                full_text += result.normal_text
            all_calls.extend(result.calls)

        self.assertTrue(full_text.startswith("Let me"))
        self.assertGreater(len(all_calls), 0)

    # ==================== Parameter Type Tests ====================

    def _check_structured_union_value(
        self, schema, raw_value, expected, definitions=None
    ):
        tools = [
            Tool(
                type="function",
                function=Function(
                    name="record",
                    parameters={
                        "type": "object",
                        "properties": {"value": schema},
                        "$defs": definitions or {},
                    },
                ),
            )
        ]
        text = (
            "<tool_call><function=record><parameter=value>"
            f"{raw_value}</parameter></function></tool_call>"
        )
        for chunk_size in (0, 1, 7):
            with self.subTest(
                schema=schema, raw_value=raw_value, chunk_size=chunk_size
            ):
                detector = Qwen3CoderDetector()
                if chunk_size == 0:
                    calls = detector.detect_and_parse(text, tools).calls
                else:
                    calls = []
                    for offset in range(0, len(text), chunk_size):
                        calls.extend(
                            detector.parse_streaming_increment(
                                text[offset:offset + chunk_size], tools
                            ).calls
                        )
                arguments = json.loads("".join(call.parameters for call in calls))
                self.assertEqual(arguments, {"value": expected})

    def test_structured_string_unions_preserve_objects_and_arrays(self):
        """Object/array alternatives must survive one arguments decode in either mode."""
        for value in ({"city": "Paris"}, [{"city": "Paris"}]):
            object_schema = {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
            structured = (
                object_schema
                if isinstance(value, dict)
                else {"type": "array", "items": object_schema}
            )
            for keyword in ("anyOf", "oneOf"):
                for branches in (
                    [{"type": "string"}, structured],
                    [structured, {"type": "string"}],
                ):
                    self._check_structured_union_value(
                        {keyword: branches}, json.dumps(value), value
                    )

    def test_union_plain_text_skips_json_decoding(self):
        """Plain union strings must not pay for a failed JSON decode."""
        detector = Qwen3CoderDetector()
        for alternative in ("object", "null"):
            schema = {"anyOf": [{"type": "string"}, {"type": alternative}]}
            with patch(
                "openaiapi.function_call.qwen3_coder_detector.json.loads"
            ) as loads:
                raw = "  Paris, France  "
                self.assertEqual(
                    detector._convert_param_value(
                        raw, "value", {"value": schema}, "record"
                    ),
                    raw,
                )
                loads.assert_not_called()
        for raw, expected in (("  {}", {}), ("  []", [])):
            self._check_structured_union_value(
                {"anyOf": [{"type": "string"}, {"type": "object"}, {"type": "array"}]},
                raw,
                expected,
            )

    def test_structured_union_conversion_preserves_string_values(self):
        """Structured decoding must not reinterpret plain strings or scalar unions."""
        union = {"anyOf": [{"type": "string"}, {"type": "object"}]}
        for schema, raw in (
            ({"type": "string"}, '{"city":"Paris"}'),
            (union, "Paris, France"),
            (union, '{"city":'),
            (union, '"Paris"'),
            ({"anyOf": [{"type": "number"}, {"type": "string"}]}, "250"),
            ({"anyOf": [{"type": "boolean"}, {"type": "string"}]}, "true"),
        ):
            self._check_structured_union_value(schema, raw, raw)

    def test_union_nonfinite_numbers_remain_strings(self):
        """Nested non-finite numbers must not produce invalid argument JSON."""
        schema = {"anyOf": [{"type": "string"}, {"type": "object"}, {"type": "array"}]}
        for number in ("NaN", "Infinity", "-Infinity", "1e309", "-1e309"):
            for raw in (f'{{"number":{number}}}', f"[{number}]"):
                self._check_structured_union_value(schema, raw, raw)
        self._check_structured_union_value(
            schema, '[1.5,1e3,"NaN","Infinity"]', [1.5, 1000.0, "NaN", "Infinity"]
        )

    def test_union_validation_errors_preserve_tool_calls(self):
        """Invalid or recursive schemas must preserve strings in both parse modes."""
        for branch in (
            {"$id": "urn:recursive", "$ref": "urn:recursive"},
            {"type": "map"},
            {"type": "array", "items": [{"type": "string"}]},
        ):
            schema = {"anyOf": [{"type": "string"}, branch]}
            raw = '["Paris"]' if branch.get("type") == "array" else "{}"
            self._check_structured_union_value(schema, raw, raw)

    def test_structured_union_conversion_requires_schema_match(self):
        """A decoded structure must satisfy constraints, including oneOf exclusivity."""
        object_schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }
        for schema, raw in (
            ({"anyOf": [{"type": "string"}, object_schema]}, '{"country":"France"}'),
            ({"anyOf": [{"type": "string"}, object_schema]}, '{"city":123}'),
            (
                {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ]
                },
                "[123]",
            ),
            (
                {"oneOf": [{"type": "string"}, object_schema, {"type": "object"}]},
                '{"city":"Paris"}',
            ),
            ({"anyOf": [{"type": "string"}, {"$ref": "#/$defs/missing"}]}, "{}"),
        ):
            self._check_structured_union_value(schema, raw, raw)

    def test_union_references_use_enclosing_schema(self):
        """Root definitions must resolve without losing their validation constraints."""
        definitions = {
            "City": {"type": "string"},
            "Location": {
                "type": "object",
                "properties": {"city": {"$ref": "#/$defs/City"}},
                "required": ["city"],
            },
        }
        for keyword in ("anyOf", "oneOf"):
            schema = {keyword: [{"type": "string"}, {"$ref": "#/$defs/Location"}]}
            for raw, expected in (
                ('{"city":"Paris"}', {"city": "Paris"}),
                ('{"city":123}', '{"city":123}'),
                ('{"country":"France"}', '{"country":"France"}'),
            ):
                self._check_structured_union_value(schema, raw, expected, definitions)

    def test_union_schema_references_never_fetch(self):
        """Unresolved external references must not trigger network access."""
        with patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Unexpected schema fetch"),
        ) as urlopen:
            self._check_structured_union_value(
                {
                    "anyOf": [
                        {"type": "string"},
                        {"$ref": "https://example.invalid/schema"},
                    ]
                },
                "{}",
                "{}",
            )
            urlopen.assert_not_called()

    def test_integer_parameter_conversion(self):
        """
        Test correct type conversion for integer parameters.

        Scenario: Tool call with integer parameter.
        Purpose: Verify integer values are correctly parsed and typed.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location>Tokyo</parameter>
<parameter=days>5</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["days"], int)
        self.assertEqual(params["days"], 5)

    def test_boolean_parameter_conversion(self):
        """
        Test correct type conversion for boolean parameters.

        Scenario: Tool call with boolean parameter.
        Purpose: Verify boolean values are correctly parsed.
        """
        text = """<tool_call>
<function=sql_interpreter>
<parameter=query>SELECT 1</parameter>
<parameter=dry_run>True</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["dry_run"], bool)
        self.assertEqual(params["dry_run"], True)

    def test_complex_array_parameter(self):
        """
        Test parsing of complex array parameters.

        Scenario: Tool call with array of objects as parameter.
        Purpose: Verify complex nested structures are correctly parsed.
        """
        text = """<tool_call>
<function=TodoWrite>
<parameter=todos>
[
  {"content": "Buy groceries", "status": "pending"},
  {"content": "Finish report", "status": "completed"}
]
</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["todos"], list)
        self.assertEqual(len(params["todos"]), 2)
        self.assertEqual(params["todos"][0]["content"], "Buy groceries")
        self.assertEqual(params["todos"][1]["status"], "completed")

    def test_anyof_array_parameter_conversion(self):
        """
        Test array parameter conversion for nullable anyOf schemas.

        Scenario: A Pydantic-style nullable list schema is represented by anyOf.
        Purpose: Verify array values are parsed as arrays, not JSON-looking strings.
        """
        text = """<tool_call>
<function=get_current_time>
<parameter=cities>
["NYC"]
</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["cities"], list)
        self.assertEqual(params["cities"], ["NYC"])

    def test_anyof_array_parameter_conversion_null(self):
        """
        Test 'null' is converted correctly for nullable anyOf schemas.

        Scenario: A Pydantic-style nullable list schema is represented by anyOf.
        Purpose: Verify null values are parsed as 'None', not as strings.
        """
        text = """<tool_call>
<function=get_current_time>
<parameter=cities>
null
</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["cities"], None)

    def test_streaming_anyof_array_parameter_conversion(self):
        """
        Test streaming array parameter conversion for nullable anyOf schemas.

        Scenario: A Pydantic-style nullable list schema is streamed in Qwen3 Coder format.
        Purpose: Verify the streamed JSON fragments encode an array value, not a string value.
        """
        chunks = [
            "<tool_call>",
            "<function=get_current_time>",
            "<parameter=cities>",
            '["NYC"]',
            "</parameter>",
            "</function>",
            "</tool_call>",
        ]

        detector = Qwen3CoderDetector()
        collected_params = ""

        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            for call in result.calls:
                if call.parameters:
                    collected_params += call.parameters

        params = json.loads(collected_params)
        self.assertIsInstance(params["cities"], list)
        self.assertEqual(params["cities"], ["NYC"])

    # ==================== Edge Cases ====================

    def test_empty_parameter_value(self):
        """
        Test handling of empty parameter values.

        Scenario: Tool call with empty parameter value.
        Purpose: Verify empty values are handled gracefully.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location></parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["location"], "")

    def test_parameter_with_special_characters(self):
        """
        Test handling of parameters with special characters.

        Scenario: Parameter value contains special characters like quotes, newlines.
        Purpose: Verify special characters are correctly preserved.
        """
        text = """<tool_call>
<function=sql_interpreter>
<parameter=query>SELECT * FROM users WHERE name = 'John "Doe"'</parameter>
</function>
</tool_call>"""
        result = self.detector.detect_and_parse(text, self.tools)

        params = json.loads(result.calls[0].parameters)
        self.assertIn("John", params["query"])
        self.assertIn("Doe", params["query"])

    def test_incomplete_tool_call(self):
        """
        Test handling of incomplete tool call at end of stream.

        Scenario: Stream ends with an incomplete tool call (missing closing tag).
        Purpose: Verify detector handles incomplete input gracefully without crashing.
        """
        text = """<tool_call>
<function=get_current_weather>
<parameter=location>London"""

        # Should not crash
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertIsInstance(result, StreamingParseResult)

    def test_nested_anyof_array_with_multiple_types_parameter_conversion(self):
        """
        Test several edge cases of parameter conversion for nullable anyOf schemas.
        1) Test nested anyOf 'T | None' extracts 'T' correctly.
        2) Test that order of null and non-null type doesn't affect schema parsing.
        3) Test that list of multiple types (including dict) is parsed correctly.
        """

        tool = Tool(
            type="function",
            function=Function(
                name="process_optional_list",
                parameters={
                    "type": "object",
                    "properties": {
                        "optional_items_to_process": {
                            "anyOf": [
                                {
                                    "anyOf": [
                                        # Note: here "null" is listed before the non-null type.
                                        {"type": "null"},
                                        {
                                            "anyOf": [
                                                {
                                                    "type": "array",
                                                    "items": {},
                                                },
                                                {"type": "null"},
                                            ],
                                        },
                                    ],
                                },
                                {"type": "null"},
                            ],
                            "default": None,
                        }
                    },
                },
            ),
        )

        text = """<tool_call>
<function=process_optional_list>
<parameter=optional_items_to_process>
[true, null, {"enabled": false}]
</parameter>
</function>
</tool_call>"""

        result = self.detector.detect_and_parse(text, [tool])

        params = json.loads(result.calls[0].parameters)
        self.assertIsInstance(params["optional_items_to_process"], list)
        self.assertEqual(
            params["optional_items_to_process"], [True, None, {"enabled": False}]
        )

    # ==================== Structural tag (xgrammar builtin) ====================
    # Qwen3 Coder uses the new builtin structural tag path. supports_structural_tag()
    # is True so required/named tool_choice routes through FunctionCallParser
    # instead of JsonArrayParser.

    def test_supports_structural_tag(self):
        self.assertTrue(self.detector.supports_structural_tag())

    def test_get_model_structural_tag(self):
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        tool_choice_name = ToolChoiceFuncName(name="get_current_weather")
        tool_choice = ToolChoice(function=tool_choice_name)
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)

        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False, tool_choice=tool_choice
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            grammar = _native_xgr.Grammar.from_structural_tag(structural_tag)
            self.assertIsInstance(grammar, _native_xgr.Grammar)


class TestGlm4MoeDetector(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "date": {"type": "string", "description": "Date"},
                        },
                        "required": ["city", "date"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="api_fetch",
                    description="Fetch an API resource",
                    parameters={
                        "type": "object",
                        "properties": {
                            "body": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                            "params": {"type": ["null", "string"]},
                        },
                    },
                ),
            ),
        ]
        self.detector = Glm4MoeDetector()

    def _collect_streaming_tool_calls(self, chunks):
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                while len(tool_calls) <= tool_call_chunk.tool_index:
                    tool_calls.append({"name": "", "parameters": ""})
                tc = tool_calls[tool_call_chunk.tool_index]
                if tool_call_chunk.name:
                    tc["name"] = tool_call_chunk.name
                if tool_call_chunk.parameters:
                    tc["parameters"] += tool_call_chunk.parameters
        return tool_calls

    def test_nonstreaming_function_name_whitespace(self):
        """Whitespace around a defined name must not silently drop the call."""
        for name in (
            "get_weather",
            " get_weather",
            "get_weather ",
            "get_weather\t",
            "get_weather\r",
            "\tget_weather \t",
        ):
            for separator in ("\n", r"\n"):
                with self.subTest(name=name, separator=separator):
                    text = (
                        f"<tool_call>{name}{separator}"
                        "<arg_key>city</arg_key>\n<arg_value>  Beijing  </arg_value>\n"
                        "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n"
                        "</tool_call>"
                    )
                    result = self.detector.detect_and_parse(text, self.tools)
                    self.assertEqual(result.normal_text, "")
                    self.assertEqual(len(result.calls), 1)
                    self.assertEqual(result.calls[0].tool_index, 0)
                    self.assertEqual(result.calls[0].name, "get_weather")
                    self.assertEqual(
                        json.loads(result.calls[0].parameters),
                        {"city": "  Beijing  ", "date": "2024-06-27"},
                    )

    def test_multiple_tool_calls(self):
        text = (
            "<tool_call>get_weather\n"
            "<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n"
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n"
            "</tool_call>"
            "<tool_call>get_weather\n"
            "<arg_key>city</arg_key>\n<arg_value>Shanghai</arg_value>\n"
            "<arg_key>date</arg_key>\n<arg_value>2024-06-28</arg_value>\n"
            "</tool_call>"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(
            result.calls[0].parameters, '{"city": "Beijing", "date": "2024-06-27"}'
        )
        self.assertEqual(result.calls[1].name, "get_weather")
        self.assertEqual(
            result.calls[1].parameters, '{"city": "Shanghai", "date": "2024-06-28"}'
        )
        self.assertEqual(result.normal_text, "")

    def test_streaming_tool_call(self):
        chunks = [
            "<tool_call>get_weather\n",
            "<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n",
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n",
            "</tool_call>",
        ]
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(
            tool_calls[0]["parameters"], '{"city": "Beijing", "date": "2024-06-27"}'
        )

    def test_streaming_tool_call_without_arguments(self):
        chunks = [
            "<tool_call>get_weather\n",
            "</tool_call>",
        ]
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(tool_calls[0]["parameters"], "{}")
        self.assertEqual(self.detector.streamed_args_for_tool[0], "{}")

    def test_streaming_tool_call_without_arguments_single_chunk(self):
        """Test no-argument tool call when name and end token arrive together."""
        chunks = ["<tool_call>get_weather\n</tool_call>"]
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(tool_calls[0]["parameters"], "{}")
        self.assertEqual(self.detector.streamed_args_for_tool[0], "{}")

    def test_streaming_multiple_tool_calls(self):
        """Test streaming incremental parsing of multiple tool calls."""
        chunks = [
            "<tool_call>get_weather\n",
            "<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n",
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n",
            "</tool_call><tool_call>get_weather\n",
            "<arg_key>city</arg_key>\n<arg_value>Shanghai</arg_value>\n",
            "<arg_key>date</arg_key>\n<arg_value>2024-06-28</arg_value>\n",
            "</tool_call>",
        ]
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(
            tool_calls[0]["parameters"], '{"city": "Beijing", "date": "2024-06-27"}'
        )
        self.assertEqual(tool_calls[1]["name"], "get_weather")
        self.assertEqual(
            tool_calls[1]["parameters"], '{"city": "Shanghai", "date": "2024-06-28"}'
        )

    def test_streaming_long_argument_is_not_rescanned(self):
        from unittest.mock import patch

        city = "Beijing " * 500
        chunks = ["<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>"]
        rest = f"{city}</arg_value>\n<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n</tool_call>"
        chunks += [rest[i:i + 3] for i in range(0, len(rest), 3)]
        pattern = Glm4MoeDetector._STREAMING_PARTIAL_PATTERN
        parameters = ""
        with patch.object(
            Glm4MoeDetector, "_STREAMING_PARTIAL_PATTERN", wraps=pattern
        ) as mock_pattern:
            for chunk in chunks:
                result = self.detector.parse_streaming_increment(chunk, self.tools)
                parameters += "".join(call.parameters for call in result.calls)
        self.assertEqual(mock_pattern.search.call_count, 1)
        self.assertEqual(json.loads(parameters), {"city": city, "date": "2024-06-27"})

    def test_tool_call_id(self):
        """Test that the buffer and state are reset after a tool call is completed."""
        chunks = [
            "<tool_call>get_weather\n",
            "<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n",
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n",
            "</tool_call>",
        ]
        for chunk in chunks:
            self.detector.parse_streaming_increment(chunk, self.tools)
        self.assertEqual(self.detector.current_tool_id, 1)

    def test_invalid_tool_call(self):
        """Test that invalid tool calls are handled correctly."""
        text = "<tool_call>invalid_func\n<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n</tool_call>"
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)

    def test_partial_tool_call(self):
        """Test parsing a partial tool call that spans multiple chunks."""
        chunks = [
            "<tool_call>get_weather\n",
            "<arg_key>city</arg_key>\n<arg_value>Beijing</arg_value>\n",
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n</tool_call>",
        ]

        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(
            tool_calls[0]["parameters"], '{"city": "Beijing", "date": "2024-06-27"}'
        )

    def test_array_argument_with_escaped_json(self):
        """Test that array arguments with escaped JSON are properly handled without double-escaping."""
        # Add a tool with array parameter
        tools_with_array = [
            Tool(
                type="function",
                function=Function(
                    name="todo_write",
                    description="Write todos",
                    parameters={
                        "type": "object",
                        "properties": {
                            "todos": {
                                "type": "array",
                                "description": "The updated todo list",
                            }
                        },
                        "required": ["todos"],
                    },
                ),
            ),
        ]

        def check_params(result):
            self.assertEqual(1, len(result.calls))
            self.assertEqual("todo_write", result.calls[0].name)
            params = json.loads(result.calls[0].parameters)
            self.assertIsInstance(params["todos"], list)
            self.assertEqual(4, len(params["todos"]))
            self.assertEqual("1", params["todos"][0]["id"])
            self.assertEqual(
                "Check for hard-coded issues in the backend code",
                params["todos"][0]["task"],
            )
            self.assertEqual("in_progress", params["todos"][0]["status"])
            self.assertEqual("2", params["todos"][1]["id"])
            self.assertEqual(
                "Check for hard-coded issues in the frontend code",
                params["todos"][1]["task"],
            )
            self.assertEqual("pending", params["todos"][1]["status"])
            self.assertEqual("3", params["todos"][2]["id"])
            self.assertEqual(
                "Check for code violating the Single Responsibility Principle",
                params["todos"][2]["task"],
            )
            self.assertEqual("pending", params["todos"][2]["status"])
            self.assertEqual("4", params["todos"][3]["id"])
            self.assertEqual(
                "Generate a rectification proposal report", params["todos"][3]["task"]
            )
            self.assertEqual("pending", params["todos"][3]["status"])

        # Simulate the raw response from GLM-4.6 model with normal and escaped JSON in XML
        result = self.detector.detect_and_parse(
            (
                '<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task'
                '\": \"Check for hard-coded issues in the backend code\", \"status\": \"in_progress'
                '\"}, {\"id\": \"2\", \"task\": \"Check for hard-coded issues in the frontend code\",'
                ' \"status\": \"pending\"}, {\"id\": \"3\", \"task\": \"Check for code violating the '
                'Single Responsibility Principle\", \"status\": \"pending\"}, {\"id\": \"4\", \"task'
                '\": \"Generate a rectification proposal report\", \"status\": \"pending\"}]</arg_val'
                'ue>'
                "\n</tool_call>"
            ),
            tools_with_array,
        )
        check_params(result)
        result = self.detector.detect_and_parse(
            (
                r'<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task'
                r'\": \"Check for hard-coded issues in the backend code\", \"status\": \"in_progress'
                r'\"}, {\"id\": \"2\", \"task\": \"Check for hard-coded issues in the frontend code\",'
                r' \"status\": \"pending\"}, {\"id\": \"3\", \"task\": \"Check for code violating the '
                r'Single Responsibility Principle\", \"status\": \"pending\"}, {\"id\": \"4\", \"task'
                r'\": \"Generate a rectification proposal report\", \"status\": \"pending\"}]</arg_val'
                r'ue>'
                "\n</tool_call>"
            ),
            tools_with_array,
        )
        check_params(result)

        def check_single_todos(tool_result, expected):
            self.assertEqual(1, len(tool_result.calls))
            self.assertEqual("todo_write", tool_result.calls[0].name)
            params = json.loads(tool_result.calls[0].parameters)
            self.assertIsInstance(params["todos"], list)
            self.assertEqual(1, len(params["todos"]))
            self.assertEqual("1", params["todos"][0]["id"])
            self.assertEqual(expected, params["todos"][0]["task"])
            self.assertEqual("pending", params["todos"][0]["status"])

        # Test with escaped JSON containing backslashes in content (e.g., Windows paths)
        expected_path = r"Check file at C:\Users\test.txt"
        result = self.detector.detect_and_parse(
            (
                '<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task'
                '\": \"Check file at C:\\\\Users\\\\test.txt\", \"status\": \"pending\"}]</arg_value>'
                '</tool_call>'
            ),
            tools_with_array,
        )
        check_single_todos(result, expected_path)
        result = self.detector.detect_and_parse(
            (
                r'<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task'
                r'\": \"Check file at C:\\\\Users\\\\test.txt\", \"status\": \"pending\"}]</arg_value>'
                r'</tool_call>'
            ),
            tools_with_array,
        )
        check_single_todos(result, expected_path)

        # Should contain literal \n, not actual newline
        expected_output = r"Print \n to see newline"
        result = self.detector.detect_and_parse(
            (
                '<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task'
                '\": \"Print \\\\n to see newline\",\"status\": \"pending\"}]</arg_value></tool_call>'
            ),
            tools_with_array,
        )
        check_single_todos(result, expected_output)
        result = self.detector.detect_and_parse(
            (
                r'<tool_call>todo_write\n<arg_key>todos</arg_key>\n<arg_value>[{\"id\": \"1\", \"task'
                r'\": \"Print \\\\n to see newline\",\"status\": \"pending\"}]</arg_value></tool_call>'
            ),
            tools_with_array,
        )
        check_single_todos(result, expected_output)

    def test_empty_function_name_handling(self):
        """Test that empty function name is handled gracefully without assertion error."""
        # This test simulates the issue where the model outputs only the start token without a function name
        chunks = [
            "<tool_call>",  # Start token only, no function name yet
            "\n",  # More content without function name
        ]

        for chunk in chunks:
            # Should not raise AssertionError: func_name should not be empty
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            # Should return empty calls without error
            self.assertIsInstance(result, StreamingParseResult)
            self.assertEqual(result.calls, [])

    def test_whitespace_preserved_in_arg_values(self):
        """Test that leading/trailing whitespace in arg values is not stripped."""
        tools_with_string = [
            Tool(
                type="function",
                function=Function(
                    name="apply_diff",
                    description="Apply a diff",
                    parameters={
                        "type": "object",
                        "properties": {
                            "old_string": {"type": "string"},
                            "new_string": {"type": "string"},
                        },
                        "required": ["old_string", "new_string"],
                    },
                ),
            )
        ]
        text = (
            "<tool_call>apply_diff\n"
            "<arg_key>old_string</arg_key>\n"
            "<arg_value>    indented code</arg_value>\n"
            "<arg_key>new_string</arg_key>\n"
            "<arg_value>        also indented</arg_value>\n"
            "</tool_call>"
        )
        result = self.detector.detect_and_parse(text, tools_with_string)
        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["old_string"], "    indented code")
        self.assertEqual(params["new_string"], "        also indented")

    def test_quoted_string_invalid_python_escape_no_warning(self):
        text = (
            '<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>"\\C|\\."</arg_value>\n'
            "<arg_key>date</arg_key>\n<arg_value>2024-06-27</arg_value>\n</tool_call>"
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SyntaxWarning)
            result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["city"], r"\C|\.")
        self.assertFalse(
            any(isinstance(w.message, SyntaxWarning) for w in caught),
            [str(w.message) for w in caught],
        )

    def test_parse_arguments_preserves_underscore_in_string_args(self):
        """PEP 515 makes ast.literal_eval strip underscores ("123_456"->123456);
        a string-typed arg must keep the raw value. See #30644."""
        from openaiapi.function_call.glm4_moe_detector import parse_arguments

        value, is_good = parse_arguments("123_456", arg_type="string")
        self.assertTrue(is_good)
        self.assertIsInstance(value, str)
        self.assertEqual(value, "123_456")

        value, is_good = parse_arguments("1_000.5", arg_type="string")
        self.assertTrue(is_good)
        self.assertIsInstance(value, str)
        self.assertEqual(value, "1_000.5")

        value, is_good = parse_arguments("123_456")
        self.assertTrue(is_good)
        self.assertIsInstance(value, int)
        self.assertEqual(value, 123456)

    def test_parse_arguments_object_with_invalid_escape(self):
        """A dict arg containing an invalid escape ("\\d+") must stay a dict.

        If safe_literal_eval raised on the escape warning, Strategy 3 would
        fail and Strategy 4 would degrade the whole value to one string."""
        from openaiapi.function_call.glm4_moe_detector import parse_arguments

        value, is_good = parse_arguments("{'pattern': '\\d+'}", arg_type="object")
        self.assertTrue(is_good)
        self.assertIsInstance(value, dict)
        self.assertEqual(value, {"pattern": "\\d+"})

    def test_nullable_string_null_preserved_non_streaming(self):
        text = (
            "<tool_call>api_fetch\n"
            "<arg_key>body</arg_key>\n<arg_value>null</arg_value>\n"
            "<arg_key>params</arg_key>\n<arg_value>null</arg_value>\n"
            "</tool_call>"
        )

        result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.calls[0].name, "api_fetch")
        self.assertEqual(
            json.loads(result.calls[0].parameters),
            {"body": None, "params": None},
        )

    def test_nullable_string_non_null_values_remain_strings(self):
        cases = (
            ('"null"', "null"),
            ("None", "None"),
            ("nullish", "nullish"),
        )
        for raw_value, expected in cases:
            with self.subTest(raw_value=raw_value):
                text = (
                    "<tool_call>api_fetch\n"
                    f"<arg_key>body</arg_key>\n<arg_value>{raw_value}</arg_value>\n"
                    "</tool_call>"
                )

                result = Glm4MoeDetector().detect_and_parse(text, self.tools)

                params = json.loads(result.calls[0].parameters)
                self.assertEqual(params, {"body": expected})
                self.assertIsInstance(params["body"], str)

    def test_nullable_string_null_preserved_streaming(self):
        text = (
            "<tool_call>api_fetch\n"
            "<arg_key>body</arg_key>\n<arg_value>null</arg_value>\n"
            "<arg_key>params</arg_key>\n<arg_value>null</arg_value>\n"
            "</tool_call>"
        )

        tool_calls = self._collect_streaming_tool_calls(list(text))

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "api_fetch")
        self.assertEqual(
            json.loads(tool_calls[0]["parameters"]),
            {"body": None, "params": None},
        )
        self.assertEqual(
            self.detector.streamed_args_for_tool[0], tool_calls[0]["parameters"]
        )

    def test_nullable_string_null_prefix_remains_string_streaming(self):
        for value in ("n", "nu", "nul", "nullish"):
            with self.subTest(value=value):
                self.detector = Glm4MoeDetector()
                text = (
                    "<tool_call>api_fetch\n"
                    f"<arg_key>body</arg_key>\n<arg_value>{value}</arg_value>\n"
                    "</tool_call>"
                )

                tool_calls = self._collect_streaming_tool_calls(list(text))

                params = json.loads(tool_calls[0]["parameters"])
                self.assertEqual(params, {"body": value})
                self.assertIsInstance(params["body"], str)

    def _parse_raw_null_argument(self, parameters):
        """`x` from a raw `null` value: the non-streaming result, and the distinct
        streamed results over whole-chunk, per-character and every single cut."""
        text = (
            "<tool_call>f\n"
            "<arg_key>x</arg_key>\n<arg_value>null</arg_value>\n"
            "</tool_call>"
        )
        self.tools = [
            Tool(type="function", function=Function(name="f", parameters=parameters))
        ]
        result = Glm4MoeDetector().detect_and_parse(text, self.tools)
        non_streaming = json.loads(result.calls[0].parameters)["x"]
        plans = [[text], list(text)]
        plans += [[text[:cut], text[cut:]] for cut in range(1, len(text))]
        streamed = set()
        for chunks in plans:
            self.detector = Glm4MoeDetector()
            tool_calls = self._collect_streaming_tool_calls(chunks)
            streamed.add(json.loads(tool_calls[0]["parameters"])["x"])
        return non_streaming, streamed

    def test_nullable_check_follows_refs(self):
        """A `$ref` branch makes an argument nullable only if its target allows null;
        `anyOf: [string, $ref -> integer]` must keep a raw `null` as a string."""
        for count_schema, expected in (
            ({"type": "integer"}, ("None", {"null"})),
            ({"type": "null"}, (None, {None})),
        ):
            with self.subTest(count=count_schema):
                parameters = {
                    "type": "object",
                    "properties": {
                        "x": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/count"}]}
                    },
                    "$defs": {"count": count_schema},
                    "required": ["x"],
                }
                self.assertEqual(self._parse_raw_null_argument(parameters), expected)

    def test_nullable_check_keeps_string_when_null_is_not_established(self):
        """Null that one schema branch allows but the full parameters schema rejects
        must not be emitted; the raw `null` keeps its string form."""
        cases = {
            "root allOf narrows x to string": {
                "type": "object",
                "allOf": [
                    {"properties": {"x": {"type": ["string", "null"]}}},
                    {"properties": {"x": {"type": "string"}}},
                ],
                "required": ["x"],
            },
            "ref resolves inside an embedded $id resource": {
                "type": "object",
                "properties": {
                    "x": {
                        "anyOf": [
                            {"type": "string"},
                            {
                                "$id": "https://example.com/integer-branch",
                                "$defs": {"count": {"type": "integer"}},
                                "$ref": "#/$defs/count",
                            },
                        ]
                    }
                },
                "$defs": {"count": {"type": "null"}},
                "required": ["x"],
            },
            "root enum": {
                "type": "object",
                "properties": {"x": {"type": ["string", "null"]}},
                "required": ["x"],
                "enum": [{"x": "null"}, {"x": "None"}],
            },
            "root const": {
                "type": "object",
                "properties": {"x": {"type": ["string", "null"]}},
                "required": ["x"],
                "const": {"x": "null"},
            },
        }
        for name, parameters in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    self._parse_raw_null_argument(parameters), ("None", {"null"})
                )


class TestGlm47MoeDetector(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "date": {"type": "string", "description": "Date"},
                        },
                        "required": ["city", "date"],
                    },
                ),
            ),
        ]
        self.detector = Glm47MoeDetector()

    def test_multiple_tool_calls(self):
        text = (
            "<tool_call>get_weather"
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value>"
            "</tool_call>"
            "<tool_call>get_weather"
            "<arg_key>city</arg_key><arg_value>Shanghai</arg_value>"
            "<arg_key>date</arg_key><arg_value>2024-06-28</arg_value>"
            "</tool_call>"
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 2)
        self.assertEqual(result.calls[0].name, "get_weather")
        self.assertEqual(
            result.calls[0].parameters, '{"city": "Beijing", "date": "2024-06-27"}'
        )
        self.assertEqual(result.calls[1].name, "get_weather")
        self.assertEqual(
            result.calls[1].parameters, '{"city": "Shanghai", "date": "2024-06-28"}'
        )
        self.assertEqual(result.normal_text, "")

    def test_unclosed_trailing_calls_stay_in_normal_text(self):
        """Openers left unclosed after the last complete call form no call, and
        the text from the first of them is kept as normal text."""
        call = (
            "<tool_call>get_weather"
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>"
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value>"
            "</tool_call>"
        )
        tail = "<tool_call>get_weather<arg_key>city" * 3
        result = self.detector.detect_and_parse(f"lead {call} mid {tail}", self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(result.normal_text, f"lead  mid {tail}")

    def test_streaming_multiple_tool_calls(self):
        """Test streaming incremental parsing of multiple tool calls."""
        chunks = [
            "<tool_call>get_weather",
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>",
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value>",
            "</tool_call><tool_call>get_weather",
            "<arg_key>city</arg_key><arg_value>Shanghai</arg_value>",
            "<arg_key>date</arg_key><arg_value>2024-06-28</arg_value>",
            "</tool_call>",
        ]
        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(
            tool_calls[0]["parameters"], '{"city": "Beijing", "date": "2024-06-27"}'
        )
        self.assertEqual(tool_calls[1]["name"], "get_weather")
        self.assertEqual(
            tool_calls[1]["parameters"], '{"city": "Shanghai", "date": "2024-06-28"}'
        )

    def test_streaming_long_argument_is_not_rescanned(self):
        from unittest.mock import patch

        city = "Beijing " * 500
        chunks = ["<tool_call>get_weather<arg_key>city</arg_key><arg_value>"]
        rest = f"{city}</arg_value><arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>"
        chunks += [rest[i:i + 3] for i in range(0, len(rest), 3)]
        pattern = Glm47MoeDetector._STREAMING_PARTIAL_PATTERN
        parameters = ""
        with patch.object(
            Glm47MoeDetector, "_STREAMING_PARTIAL_PATTERN", wraps=pattern
        ) as mock_pattern:
            for chunk in chunks:
                result = self.detector.parse_streaming_increment(chunk, self.tools)
                parameters += "".join(call.parameters for call in result.calls)
        self.assertEqual(mock_pattern.search.call_count, 1)
        self.assertEqual(json.loads(parameters), {"city": city, "date": "2024-06-27"})

    def test_tool_call_id(self):
        """Test that the buffer and state are reset after a tool call is completed."""
        chunks = [
            "<tool_call>get_weather",
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>",
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value>",
            "</tool_call>",
        ]
        for chunk in chunks:
            self.detector.parse_streaming_increment(chunk, self.tools)
        self.assertEqual(self.detector.current_tool_id, 1)

    def test_invalid_tool_call(self):
        """Test that invalid tool calls are handled correctly."""
        text = "<tool_call>invalid_func<arg_key>city</arg_key><arg_value>Beijing</arg_value></tool_call>"
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 0)

    def test_partial_tool_call(self):
        """Test parsing a partial tool call that spans multiple chunks."""
        chunks = [
            "<tool_call>get_weather",
            "<arg_key>city</arg_key><arg_value>Beijing</arg_value>",
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>",
        ]

        tool_calls = []
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for tool_call_chunk in result.calls:
                if (
                    hasattr(tool_call_chunk, "tool_index")
                    and tool_call_chunk.tool_index is not None
                ):
                    while len(tool_calls) <= tool_call_chunk.tool_index:
                        tool_calls.append({"name": "", "parameters": ""})
                    tc = tool_calls[tool_call_chunk.tool_index]
                    if tool_call_chunk.name:
                        tc["name"] = tool_call_chunk.name
                    if tool_call_chunk.parameters:
                        tc["parameters"] += tool_call_chunk.parameters

        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["name"], "get_weather")
        self.assertEqual(
            tool_calls[0]["parameters"], '{"city": "Beijing", "date": "2024-06-27"}'
        )

    def test_array_argument_with_escaped_json(self):
        """Test that array arguments with escaped JSON are properly handled without double-escaping."""
        # Add a tool with array parameter
        tools_with_array = [
            Tool(
                type="function",
                function=Function(
                    name="todo_write",
                    description="Write todos",
                    parameters={
                        "type": "object",
                        "properties": {
                            "todos": {
                                "type": "array",
                                "description": "The updated todo list",
                            }
                        },
                        "required": ["todos"],
                    },
                ),
            ),
        ]

        def check_params(result):
            self.assertEqual(1, len(result.calls))
            self.assertEqual("todo_write", result.calls[0].name)
            params = json.loads(result.calls[0].parameters)
            self.assertIsInstance(params["todos"], list)
            self.assertEqual(4, len(params["todos"]))
            self.assertEqual("1", params["todos"][0]["id"])
            self.assertEqual(
                "Check for hard-coded issues in the backend code",
                params["todos"][0]["task"],
            )
            self.assertEqual("in_progress", params["todos"][0]["status"])
            self.assertEqual("2", params["todos"][1]["id"])
            self.assertEqual(
                "Check for hard-coded issues in the frontend code",
                params["todos"][1]["task"],
            )
            self.assertEqual("pending", params["todos"][1]["status"])
            self.assertEqual("3", params["todos"][2]["id"])
            self.assertEqual(
                "Check for code violating the Single Responsibility Principle",
                params["todos"][2]["task"],
            )
            self.assertEqual("pending", params["todos"][2]["status"])
            self.assertEqual("4", params["todos"][3]["id"])
            self.assertEqual(
                "Generate a rectification proposal report", params["todos"][3]["task"]
            )
            self.assertEqual("pending", params["todos"][3]["status"])

        # Simulate the raw response from GLM-4.6 model with normal and escaped JSON in XML
        result = self.detector.detect_and_parse(
            (
                '<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": '
                '\"Check for hard-coded issues in the backend code\", \"status\": \"in_progress\"}, {'
                '\"id\": \"2\", \"task\": \"Check for hard-coded issues in the frontend code\", \"sta'
                'tus\": \"pending\"}, {\"id\": \"3\", \"task\": \"Check for code violating the Single'
                ' Responsibility Principle\", \"status\": \"pending\"}, {\"id\": \"4\", \"task\": \"G'
                'enerate a rectification proposal report\", \"status\": \"pending\"}]</arg_value>'
                "\n</tool_call>"
            ),
            tools_with_array,
        )
        check_params(result)
        result = self.detector.detect_and_parse(
            (
                r'<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": '
                r'\"Check for hard-coded issues in the backend code\", \"status\": \"in_progress\"}, {'
                r'\"id\": \"2\", \"task\": \"Check for hard-coded issues in the frontend code\", \"sta'
                r'tus\": \"pending\"}, {\"id\": \"3\", \"task\": \"Check for code violating the Single'
                r' Responsibility Principle\", \"status\": \"pending\"}, {\"id\": \"4\", \"task\": \"G'
                r'enerate a rectification proposal report\", \"status\": \"pending\"}]</arg_value>'
                "\n</tool_call>"
            ),
            tools_with_array,
        )
        check_params(result)

        def check_single_todos(tool_result, expected):
            self.assertEqual(1, len(tool_result.calls))
            self.assertEqual("todo_write", tool_result.calls[0].name)
            params = json.loads(tool_result.calls[0].parameters)
            self.assertIsInstance(params["todos"], list)
            self.assertEqual(1, len(params["todos"]))
            self.assertEqual("1", params["todos"][0]["id"])
            self.assertEqual(expected, params["todos"][0]["task"])
            self.assertEqual("pending", params["todos"][0]["status"])

        # Test with escaped JSON containing backslashes in content (e.g., Windows paths)
        expected_path = r"Check file at C:\Users\test.txt"
        result = self.detector.detect_and_parse(
            (
                '<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": '
                '\"Check file at C:\\\\Users\\\\test.txt\", \"status\": \"pending\"}]</arg_value></to'
                'ol_call>'
            ),
            tools_with_array,
        )
        check_single_todos(result, expected_path)
        result = self.detector.detect_and_parse(
            (
                r'<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": '
                r'\"Check file at C:\\\\Users\\\\test.txt\", \"status\": \"pending\"}]</arg_value></to'
                r'ol_call>'
            ),
            tools_with_array,
        )
        check_single_todos(result, expected_path)

        # Should contain literal \n, not actual newline
        expected_output = r"Print \n to see newline"
        result = self.detector.detect_and_parse(
            (
                '<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": '
                '\"Print \\\\n to see newline\",\"status\": \"pending\"}]</arg_value></tool_call>'
            ),
            tools_with_array,
        )
        check_single_todos(result, expected_output)
        result = self.detector.detect_and_parse(
            (
                r'<tool_call>todo_write<arg_key>todos</arg_key><arg_value>[{\"id\": \"1\", \"task\": '
                r'\"Print \\\\n to see newline\",\"status\": \"pending\"}]</arg_value></tool_call>'
            ),
            tools_with_array,
        )
        check_single_todos(result, expected_output)

    def test_whitespace_preserved_in_arg_values(self):
        """Test that leading/trailing whitespace in arg values is not stripped."""
        tools_with_string = [
            Tool(
                type="function",
                function=Function(
                    name="apply_diff",
                    description="Apply a diff",
                    parameters={
                        "type": "object",
                        "properties": {
                            "old_string": {"type": "string"},
                            "new_string": {"type": "string"},
                        },
                        "required": ["old_string", "new_string"],
                    },
                ),
            )
        ]
        text = (
            "<tool_call>apply_diff"
            "<arg_key>old_string</arg_key>"
            "<arg_value>    indented code</arg_value>"
            "<arg_key>new_string</arg_key>"
            "<arg_value>        also indented</arg_value>"
            "</tool_call>"
        )
        result = self.detector.detect_and_parse(text, tools_with_string)
        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["old_string"], "    indented code")
        self.assertEqual(params["new_string"], "        also indented")

    def test_quoted_string_invalid_python_escape_no_warning(self):
        text = (
            '<tool_call>get_weather<arg_key>city</arg_key><arg_value>"\\C|\\."</arg_value>'
            "<arg_key>date</arg_key><arg_value>2024-06-27</arg_value></tool_call>"
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SyntaxWarning)
            result = self.detector.detect_and_parse(text, self.tools)

        self.assertEqual(len(result.calls), 1)
        params = json.loads(result.calls[0].parameters)
        self.assertEqual(params["city"], r"\C|\.")
        self.assertFalse(
            any(isinstance(w.message, SyntaxWarning) for w in caught),
            [str(w.message) for w in caught],
        )

    def test_parse_arguments_preserves_underscore_in_string_args(self):
        """Same PEP 515 guard as the GLM-4 detector, on the GLM-4.7 parser."""
        from openaiapi.function_call.glm47_moe_detector import parse_arguments

        value, is_good = parse_arguments("123_456", arg_type="string")
        self.assertTrue(is_good)
        self.assertIsInstance(value, str)
        self.assertEqual(value, "123_456")

        value, is_good = parse_arguments("1_000.5", arg_type="string")
        self.assertTrue(is_good)
        self.assertIsInstance(value, str)
        self.assertEqual(value, "1_000.5")

        value, is_good = parse_arguments("123_456")
        self.assertTrue(is_good)
        self.assertIsInstance(value, int)
        self.assertEqual(value, 123456)

    def test_parse_arguments_object_with_invalid_escape(self):
        """Same object-arg escape guard as the GLM-4 detector."""
        from openaiapi.function_call.glm47_moe_detector import parse_arguments

        value, is_good = parse_arguments("{'pattern': '\\d+'}", arg_type="object")
        self.assertTrue(is_good)
        self.assertIsInstance(value, dict)
        self.assertEqual(value, {"pattern": "\\d+"})

    def test_get_model_structural_tag(self):
        """GLM-4.7/GLM-5 use xgrammar's native "glm_4_7" structural tag."""
        self.assertTrue(self.detector.supports_structural_tag())
        self.assertEqual(self.detector.get_structural_tag_name(), "glm_4_7")

        # thinking_mode=True keeps the </think> reasoning prefix.
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            self.assertIsInstance(
                _native_xgr.Grammar.from_structural_tag(structural_tag), _native_xgr.Grammar
            )
        serialized = structural_tag.model_dump_json()
        self.assertIn("glm_xml", serialized)
        self.assertIn("<tool_call>", serialized)
        self.assertIn("</think>", serialized)

        # thinking_mode=False drops the reasoning prefix (ReasonerGrammarBackend
        # owns </think> when --reasoning-parser is configured).
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=False
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            self.assertIsInstance(
                _native_xgr.Grammar.from_structural_tag(structural_tag), _native_xgr.Grammar
            )
        self.assertNotEqual("sequence", structural_tag.model_dump()["format"]["type"])

        # tool_choice="required" must still compile to a grammar.
        structural_tag = self.detector.get_structural_tag(
            self.tools, thinking_mode=True, tool_choice="required"
        )
        self.assertIsInstance(structural_tag, xgr.StructuralTag)
        if _HAS_XGRAMMAR_NATIVE:
            self.assertIsInstance(
                _native_xgr.Grammar.from_structural_tag(structural_tag), _native_xgr.Grammar
            )

    def test_required_tool_choice_falls_back_when_native_tag_is_unavailable(self):
        from unittest.mock import patch

        from openaiapi.function_call.function_call_parser import FunctionCallParser
        from openaiapi.function_call.glm47_moe_detector import (
            _glm47_native_structural_tag_available,
        )

        with patch(
            "openaiapi.function_call.glm47_moe_detector.get_model_structural_tag",
            None,
        ):
            _glm47_native_structural_tag_available.cache_clear()
            self.assertFalse(self.detector.supports_structural_tag())
            self.assertIsNone(self.detector.get_structural_tag(self.tools))

            parser = FunctionCallParser(self.tools, "glm47")
            self.assertEqual(
                "full_assistant_ebnf",
                parser.get_structure_constraint("required")[0],
            )
            strict_tools = [
                tool.model_copy(
                    update={
                        "function": tool.function.model_copy(update={"strict": True})
                    }
                )
                for tool in self.tools
            ]
            parser = FunctionCallParser(strict_tools, "glm47")
            constraint = parser.get_structure_constraint("required")

            self.assertIsNotNone(constraint)
            self.assertEqual("json_schema", constraint[0])
            _glm47_native_structural_tag_available.cache_clear()


@unittest.skipIf(_native_xgr is None, "native xgrammar is required")
class TestGlm47FullAssistantGrammar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if hasattr(_native_xgr.GrammarMatcher, "accept_string"):
            ti = _native_xgr.TokenizerInfo(
                [bytes([i]) for i in range(256)], vocab_type=_native_xgr.VocabType.RAW
            )
        else:
            ti = _native_xgr.TokenizerInfo(
                [bytes([i]) for i in range(256)] + [b"<eos>"],
                vocab_type=_native_xgr.VocabType.RAW,
                stop_token_ids=[256],
            )
        cls.compiler = _native_xgr.GrammarCompiler(ti, max_threads=1)

    def _compile(self, parameters=None, choice="auto", parallel=True, thinking=False):
        tools = [
            Tool(type="function", function=Function(name=name, parameters=parameters))
            for name in ("alpha", "beta")
        ]
        parser = FunctionCallParser(tools, "glm47")
        constraint = parser.get_structure_constraint(
            choice, parallel_tool_calls=parallel, thinking_mode=thinking
        )
        self.assertIsNotNone(constraint)
        return self.compiler.compile_grammar(_native_xgr.Grammar.from_ebnf(constraint[1]))

    def _accepts(self, grammar, text):
        matcher = _native_xgr.GrammarMatcher(grammar)
        if hasattr(matcher, "accept_string"):
            return matcher.accept_string(text) and matcher.is_completed()
        for byte in text.encode("utf-8"):
            if not matcher.accept_token(byte):
                return False
        for stop_id in matcher.stop_token_ids:
            if matcher.accept_token(stop_id):
                return True
        return matcher.is_terminated()

    def test_tool_choice_and_parallel_calls(self):
        alpha = "<tool_call>alpha</tool_call>"
        beta = "<tool_call>beta</tool_call>"
        named = ToolChoice(function=ToolChoiceFuncName(name="alpha"))
        for thinking in (False, True):
            prefix = "analysis</think>" if thinking else ""
            for parallel in (False, True):
                for choice in ("auto", "required", named, "none"):
                    with self.subTest(
                        thinking=thinking, parallel=parallel, choice=choice
                    ):
                        grammar = self._compile(
                            choice=choice, parallel=parallel, thinking=thinking
                        )
                        self.assertEqual(
                            self._accepts(grammar, prefix + "Hello"),
                            choice in ("auto", "none"),
                        )
                        self.assertEqual(
                            self._accepts(grammar, prefix + alpha), choice != "none"
                        )
                        self.assertEqual(
                            self._accepts(grammar, prefix + beta),
                            choice in ("auto", "required"),
                        )
                        self.assertEqual(
                            self._accepts(grammar, prefix + alpha * 2),
                            parallel and choice != "none",
                        )

    def test_enum_json_types_and_boolean_schemas(self):
        cases = [
            ({"enum": [1, 2]}, ["1", "2"], ["3"]),
            ({"enum": [True, False]}, ["true", "false"], ["True", "1"]),
            (
                {"type": ["string", "null"], "enum": ["ok", None]},
                ["ok", "null"],
                ["None", "bad"],
            ),
            ({"enum": [{"x": 1}, [True, None]]}, ['{"x": 1}', "[true, null]"], ["{}"]),
            (True, ["anything"], []),
            (False, ["anything"], []),
        ]
        for schema, accepted, rejected in cases:
            with self.subTest(schema=schema):
                grammar = self._compile({"properties": {"p": schema}})
                for values, expected in ((accepted, True), (rejected, False)):
                    for value in values:
                        text = f"<tool_call>alpha<arg_key>p</arg_key><arg_value>{value}</arg_value></tool_call>"
                        self.assertEqual(self._accepts(grammar, text), expected, text)

    def test_composed_and_unresolved_schemas_allow_arguments(self):
        schemas = [
            {keyword: [{"properties": {"city": {"type": "string"}}}]}
            for keyword in ("allOf", "anyOf", "oneOf")
        ]
        schemas += [
            {
                "properties": {"country": {"type": "string"}},
                "allOf": [{"properties": {"city": {"type": "string"}}}],
            },
            {
                "$ref": "#/$defs/args",
                "$defs": {"args": {"properties": {"city": {"type": "string"}}}},
            },
            {
                "anyOf": [
                    {"properties": {"city": {"enum": [1]}}},
                    {"properties": {"city": {"enum": ["Paris"]}}},
                ]
            },
        ]
        for schema in schemas:
            with self.subTest(schema=schema):
                grammar = self._compile(schema)
                arg = "<arg_key>city</arg_key><arg_value>Paris</arg_value>"
                self.assertTrue(
                    self._accepts(grammar, f"<tool_call>alpha{arg}</tool_call>")
                )
                self.assertTrue(
                    self._accepts(grammar, f"<tool_call>alpha{arg}{arg}</tool_call>")
                )
                self.assertTrue(self._accepts(grammar, "<tool_call>alpha</tool_call>"))

    def test_incomplete_composition_branches_allow_arguments(self):
        city = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        }
        country = {
            "type": "object",
            "properties": {"country": {"type": "string"}},
            "required": ["country"],
            "additionalProperties": False,
        }
        branches = [
            {"$ref": "#/$defs/by_country"},
            {"patternProperties": {"^country$": {"type": "string"}}},
            {"properties": {"region": {"type": "string"}}, "allOf": [country]},
            {"additionalProperties": {"type": "string"}},
            True,
            {},
            {"properties": {}},
        ]
        text = "<tool_call>alpha<arg_key>country</arg_key><arg_value>France</arg_value></tool_call>"
        for branch in branches:
            for nested in (False, True):
                with self.subTest(branch=branch, nested=nested):
                    schema = {
                        "type": "object",
                        "anyOf": [
                            city,
                            {"allOf": [{"oneOf": [branch]}]} if nested else branch,
                        ],
                        "$defs": {"by_country": country},
                    }
                    grammar = self._compile(schema, choice="required", parallel=False)
                    self.assertTrue(self._accepts(grammar, text))
                    self.assertFalse(
                        self._accepts(grammar, text.replace("</arg_key>", ""))
                    )
                    self.assertFalse(self._accepts(grammar, text + text))

    def test_complete_compositions_restrict_argument_names(self):
        schema = {
            "allOf": [
                {"properties": {"city": {"type": "string"}}},
                {
                    "anyOf": [
                        {"oneOf": [{"properties": {"country": {"type": "string"}}}]}
                    ]
                },
            ]
        }
        grammar = self._compile(schema, choice="required", parallel=False)
        for key, accepted in (("city", True), ("country", True), ("unknown", False)):
            text = f"<tool_call>alpha<arg_key>{key}</arg_key><arg_value>Paris</arg_value></tool_call>"
            self.assertEqual(self._accepts(grammar, text), accepted)

    def test_escaped_property_names(self):
        for key in ['a"b', "path\\name", "line\nbreak", "tab\tkey", "control\x01key"]:
            with self.subTest(key=key):
                grammar = self._compile({"properties": {key: {"type": "string"}}})
                text = f"<tool_call>alpha<arg_key>{key}</arg_key><arg_value>v</arg_value></tool_call>"
                self.assertTrue(self._accepts(grammar, text))


class TestJsonArrayParser(unittest.TestCase):
    def setUp(self):
        # Create sample tools for testing
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather information",
                    parameters={
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "Location to get weather for",
                            },
                            "unit": {
                                "type": "string",
                                "description": "Temperature unit",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=Function(
                    name="search",
                    description="Search for information",
                    parameters={
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query",
                            },
                        },
                        "required": ["query"],
                    },
                ),
            ),
        ]
        self.detector = JsonArrayParser()

    def test_parse_streaming_increment_malformed_json(self):
        """Test parsing with malformed JSON"""
        # Test with malformed JSON
        text = '[{"name": "get_weather", "parameters": {"location": "Tokyo"'
        result = self.detector.parse_streaming_increment(text, self.tools)

        # Should not crash and return a valid result
        self.assertIsInstance(result, StreamingParseResult)

        text = "[{}}}]"
        result = self.detector.parse_streaming_increment(text, self.tools)

        self.assertIsInstance(result, StreamingParseResult)

    def test_parse_streaming_increment_empty_input(self):
        """Test parsing with empty input"""
        result = self.detector.parse_streaming_increment("", self.tools)
        self.assertEqual(len(result.calls), 0)
        self.assertEqual(result.normal_text, "")

    def test_chunk_streams_the_arguments_of_whole_calls_once(self):
        """Calls that arrive whole in one chunk stream their arguments in that
        chunk, and stream end sends nothing more."""
        text = (
            '[{"name": "get_weather", "parameters": {"location": "Tokyo"}}, '
            '{"name": "search", "parameters": {"query": "restaurants"}}]'
        )
        calls = [
            call
            for result in self.detector.parse_streaming_segments(text, self.tools)
            for call in result.calls
        ]

        streamed = {}
        for call in calls:
            entry = streamed.setdefault(call.tool_index, {"name": "", "arguments": ""})
            entry["name"] += call.name or ""
            entry["arguments"] += call.parameters or ""
        self.assertEqual(
            [
                (e["name"], json.loads(e["arguments"]))
                for _, e in sorted(streamed.items())
            ],
            [
                ("get_weather", {"location": "Tokyo"}),
                ("search", {"query": "restaurants"}),
            ],
        )
        self.assertEqual(self.detector.finish(self.tools).calls, [])

    def test_braces_in_strings(self):
        """Test that JSON with } characters inside strings works correctly"""
        # Test case: JSON array with } inside string values - streamed across chunks
        chunk1 = '[{"name": "get_weather", "parameters": {"location": "has } inside"'
        result1 = self.detector.parse_streaming_increment(chunk1, self.tools)
        self.assertIsInstance(result1, StreamingParseResult)
        chunk2 = "}}"
        result2 = self.detector.parse_streaming_increment(chunk2, self.tools)
        self.assertIsInstance(result2, StreamingParseResult)
        self.assertGreater(
            len(result2.calls), 0, "Should parse tool call with } in string"
        )

        # Test with separator (streaming in progress)
        chunk3 = '[{"name": "get_weather", "parameters": {"location": "has } inside"}'
        result3 = self.detector.parse_streaming_increment(chunk3, self.tools)
        self.assertIsInstance(result3, StreamingParseResult)
        chunk4 = "},"
        result4 = self.detector.parse_streaming_increment(chunk4, self.tools)
        self.assertIsInstance(result4, StreamingParseResult)
        chunk5 = '{"name": "get_weather"'
        result5 = self.detector.parse_streaming_increment(chunk5, self.tools)
        self.assertIsInstance(result5, StreamingParseResult)
        self.assertGreater(
            len(result5.calls),
            0,
            "Should parse tool calls with separator and } in string",
        )

    def test_separator_in_same_chunk(self):
        """Test that separator already present in chunk works correctly"""
        # Test case: separator already in the chunk (streaming in progress) with 2+ chunks per tool call
        chunk1 = '[{"name": "get_weather", "parameters": {"location": "Tokyo"'
        result1 = self.detector.parse_streaming_increment(chunk1, self.tools)
        self.assertIsInstance(result1, StreamingParseResult)
        chunk2 = '}},{"name": "get_weather"'
        result2 = self.detector.parse_streaming_increment(chunk2, self.tools)
        self.assertIsInstance(result2, StreamingParseResult)
        self.assertGreater(
            len(result2.calls),
            0,
            "Should parse tool calls with separator in same chunk",
        )

    def test_nested_objects_with_commas(self):
        """Test that nested objects with commas inside work correctly"""
        # Test with nested objects that have commas - should work with json.loads()
        chunk1 = '[{"name": "get_weather", "parameters": {"location": "Tok'
        result1 = self.detector.parse_streaming_increment(chunk1, self.tools)
        self.assertIsInstance(result1, StreamingParseResult)
        chunk2 = 'yo", "unit": "celsius"}}'
        result2 = self.detector.parse_streaming_increment(chunk2, self.tools)
        self.assertIsInstance(result2, StreamingParseResult)
        self.assertGreater(
            len(result2.calls), 0, "Should parse tool call with nested objects"
        )

    def test_three_tool_calls_separate_chunks_with_commas(self):
        """Test parsing 3 tool calls in separate chunks with commas at the end"""
        # First tool call: 2 chunks
        chunk1_1 = '[{"name": "get_weather", "parameters": '
        self.detector.parse_streaming_increment(chunk1_1, self.tools)
        chunk1_2 = '{"location": "Tokyo"}},'
        result1_2 = self.detector.parse_streaming_increment(chunk1_2, self.tools)
        self.assertIsInstance(result1_2, StreamingParseResult)
        self.assertGreater(len(result1_2.calls), 0, "Should parse first tool call")

        # Second tool call: 2 chunks
        chunk2_1 = '{"name": "search", "parameters": '
        self.detector.parse_streaming_increment(chunk2_1, self.tools)
        chunk2_2 = '{"query": "restaurants"}},'
        result2_2 = self.detector.parse_streaming_increment(chunk2_2, self.tools)
        self.assertIsInstance(result2_2, StreamingParseResult)
        self.assertGreater(len(result2_2.calls), 0, "Should parse second tool call")

        # Third tool call: 2 chunks
        chunk3_1 = '{"name": "get_weather", "parameters": '
        self.detector.parse_streaming_increment(chunk3_1, self.tools)
        chunk3_2 = '{"location": "Paris"}}]'
        result3_2 = self.detector.parse_streaming_increment(chunk3_2, self.tools)
        self.assertIsInstance(result3_2, StreamingParseResult)
        self.assertGreater(len(result3_2.calls), 0, "Should parse third tool call")
        # Verify all tool calls were parsed correctly
        total_calls = len(result1_2.calls) + len(result2_2.calls) + len(result3_2.calls)
        self.assertEqual(total_calls, 3, "Should have parsed exactly 3 tool calls")


class TestGetStructureConstraint(unittest.TestCase):
    """Tests for FunctionCallParser.get_structure_constraint() logic.

    Verifies that detectors supporting structural_tag use it for required/named
    tool_choice, and that the generic json_schema fallback is used otherwise.
    """

    def _make_tools(self, strict=False):
        return [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                    strict=strict,
                ),
            ),
        ]

    def _make_parser(self, parser_name, strict=False):
        from openaiapi.function_call.function_call_parser import FunctionCallParser

        return FunctionCallParser(self._make_tools(strict=strict), parser_name)

    def _constraint_json(self, result):
        return result[1].model_dump_json()

    # --- structural_tag detectors (kimi_k2, deepseekv3, qwen25, etc.) ---

    def test_kimi_required_strict_returns_structural_tag(self):
        parser = self._make_parser("kimi_k2", strict=True)
        result = parser.get_structure_constraint("required")
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")
        self.assertIsInstance(result[1], xgr.StructuralTag)
        self.assertIn("<|tool_calls_section_begin|>", self._constraint_json(result))

    def test_kimi_required_no_strict_returns_structural_tag(self):
        """required should use structural_tag even without strict, to preserve native format."""
        parser = self._make_parser("kimi_k2", strict=False)
        result = parser.get_structure_constraint("required")
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")
        self.assertIsInstance(result[1], xgr.StructuralTag)
        self.assertIn("<|tool_calls_section_begin|>", self._constraint_json(result))

    def test_kimi_auto_strict_returns_structural_tag(self):
        parser = self._make_parser("kimi_k2", strict=True)
        result = parser.get_structure_constraint("auto")
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")
        self.assertIsInstance(result[1], xgr.StructuralTag)
        serialized = self._constraint_json(result)
        self.assertIn('"type":"triggered_tags"', serialized)
        self.assertIn("<|tool_calls_section_begin|>", serialized)

    def test_kimi_auto_no_strict_returns_none(self):
        """auto without strict should not constrain."""
        parser = self._make_parser("kimi_k2", strict=False)
        result = parser.get_structure_constraint("auto")
        self.assertIsNone(result)

    def test_kimi_named_tool_choice_returns_structural_tag(self):
        from openaiapi.openai_protocol import (
            ToolChoice,
            ToolChoiceFuncName,
        )

        parser = self._make_parser("kimi_k2", strict=False)
        tool_choice = ToolChoice(function=ToolChoiceFuncName(name="get_weather"))
        result = parser.get_structure_constraint(tool_choice)
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")

    def test_deepseekv3_required_no_strict_returns_structural_tag(self):
        parser = self._make_parser("deepseekv3", strict=False)
        result = parser.get_structure_constraint("required")
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")

    def test_qwen25_required_no_strict_returns_structural_tag(self):
        parser = self._make_parser("qwen", strict=False)
        result = parser.get_structure_constraint("required")
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "structural_tag")

    # --- structural_tag content verification ---

    def test_kimi_structural_tag_has_kimi_tokens(self):
        """Verify structural_tag contains kimi-specific special tokens."""
        parser = self._make_parser("kimi_k2", strict=True)
        result = parser.get_structure_constraint("required")
        serialized = self._constraint_json(result)
        self.assertIn("<|tool_calls_section_begin|>", serialized)
        self.assertIn("functions.get_weather:", serialized)
        self.assertIn('"pattern":"\\\\d+"', serialized)
        self.assertIn("<|tool_call_end|>", serialized)
        self.assertIn("<|tool_calls_section_end|>", serialized)

    def test_kimi_required_no_strict_uses_loose_object_schema(self):
        """Kimi required calls keep non-strict arguments object-shaped but loose."""
        parser = self._make_parser("kimi_k2", strict=False)
        result = parser.get_structure_constraint("required")
        serialized = self._constraint_json(result)
        self.assertIn('"json_schema":{"type":"object"}', serialized)
        self.assertNotIn('"additionalProperties":false', serialized)
        self.assertNotIn('"properties"', serialized)

    def test_kimi_required_strict_uses_tool_schema(self):
        """With strict, native xgrammar should include the tool's parameter schema."""
        parser = self._make_parser("kimi_k2", strict=True)
        result = parser.get_structure_constraint("required")
        serialized = self._constraint_json(result)
        self.assertIn('"properties"', serialized)
        self.assertIn('"city"', serialized)

    # --- reasoning-prefix ownership ---

    def test_default_thinking_mode_is_false(self):
        """Default must be False so callers don't silently get a reasoning
        prefix added to their grammar (only relevant for detectors routed
        through the xgrammar builtin)."""
        import inspect

        from openaiapi.function_call.function_call_parser import FunctionCallParser

        sig = inspect.signature(FunctionCallParser.get_structure_constraint)
        self.assertIs(sig.parameters["thinking_mode"].default, False)


class TestQwen25Detector(unittest.TestCase):
    """Test Qwen25Detector streaming and non-streaming multi-tool-call parsing."""

    def setUp(self):
        from openaiapi.function_call.qwen25_detector import Qwen25Detector

        self.detector = Qwen25Detector()
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_current_weather",
                    description="Get the current weather in a given location",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {
                                "type": "string",
                                "description": "The city name",
                            },
                            "state": {
                                "type": "string",
                                "description": "Two-letter state abbreviation",
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["city", "state", "unit"],
                    },
                ),
            ),
        ]

    # -- Non-streaming tests --

    def test_detect_and_parse_multiple_tool_calls(self):
        text = (
            '<tool_call>\n{"name": "get_current_weather", '
            '"arguments": {"city": "NYC", "state": "NY", "unit": "fahrenheit"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "get_current_weather", '
            '"arguments": {"city": "Baltimore", "state": "MD", "unit": "fahrenheit"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "get_current_weather", '
            '"arguments": {"city": "Minneapolis", "state": "MN", "unit": "fahrenheit"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "get_current_weather", '
            '"arguments": {"city": "Los Angeles", "state": "CA", "unit": "fahrenheit"}}\n</tool_call>'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 4)
        cities = [json.loads(c.parameters)["city"] for c in result.calls]
        self.assertEqual(cities, ["NYC", "Baltimore", "Minneapolis", "Los Angeles"])

    def test_detect_and_parse_with_normal_text_prefix(self):
        text = (
            "Sure, let me check the weather.\n"
            '<tool_call>\n{"name": "get_current_weather", '
            '"arguments": {"city": "NYC", "state": "NY", "unit": "celsius"}}\n</tool_call>'
        )
        result = self.detector.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertIn("let me check", result.normal_text)

    # -- Streaming tests --

    def _collect_streaming_tool_calls(self, chunks):
        """Helper: feed chunks through streaming parser and collect tool calls by index."""
        tool_calls_by_index = {}
        for chunk in chunks:
            result = self.detector.parse_streaming_increment(chunk, self.tools)
            for call in result.calls:
                if call.tool_index is not None:
                    if call.tool_index not in tool_calls_by_index:
                        tool_calls_by_index[call.tool_index] = {
                            "name": "",
                            "parameters": "",
                        }
                    if call.name:
                        tool_calls_by_index[call.tool_index]["name"] = call.name
                    if call.parameters:
                        tool_calls_by_index[call.tool_index]["parameters"] += (
                            call.parameters
                        )
        return tool_calls_by_index

    def test_streaming_multiple_tool_calls(self):
        """Core regression test: multiple tool calls must all be parsed in streaming mode."""
        chunks = [
            "<tool_call>\n",
            '{"name": "get_current_weather",',
            ' "arguments": {"city": "NYC", "state": "NY", "unit": "fahrenheit"}}',
            "\n</tool_call>\n",
            "<tool_call>\n",
            '{"name": "get_current_weather",',
            ' "arguments": {"city": "Baltimore", "state": "MD", "unit": "fahrenheit"}}',
            "\n</tool_call>\n",
            "<tool_call>\n",
            '{"name": "get_current_weather",',
            ' "arguments": {"city": "LA", "state": "CA", "unit": "fahrenheit"}}',
            "\n</tool_call>",
        ]
        result = self._collect_streaming_tool_calls(chunks)
        self.assertEqual(len(result), 3, f"Expected 3 tool calls, got {len(result)}")
        cities = [json.loads(result[i]["parameters"])["city"] for i in sorted(result)]
        self.assertEqual(cities, ["NYC", "Baltimore", "LA"])

    def test_streaming_multiple_tool_calls_fused_chunks(self):
        """Test when separator and next bot_token arrive in a single chunk."""
        chunks = [
            '<tool_call>\n{"name": "get_current_weather", '
            '"arguments": {"city": "NYC", "state": "NY", "unit": "fahrenheit"}}',
            '\n</tool_call>\n<tool_call>\n{"name": "get_current_weather",',
            ' "arguments": {"city": "LA", "state": "CA", "unit": "fahrenheit"}}',
            "\n</tool_call>",
        ]
        result = self._collect_streaming_tool_calls(chunks)
        self.assertEqual(len(result), 2, f"Expected 2 tool calls, got {len(result)}")
        cities = [json.loads(result[i]["parameters"])["city"] for i in sorted(result)]
        self.assertEqual(cities, ["NYC", "LA"])

    def test_streaming_multiple_tool_calls_char_by_char_separator(self):
        """Test when the separator between tool calls arrives character by character."""
        call1 = '{"name": "get_current_weather", "arguments": {"city": "NYC", "state": "NY", "unit": "fahrenheit"}}'
        call2 = '{"name": "get_current_weather", "arguments": {"city": "LA", "state": "CA", "unit": "celsius"}}'
        separator = "\n</tool_call>\n<tool_call>\n"

        chunks = ["<tool_call>\n", call1]
        for ch in separator:
            chunks.append(ch)
        chunks.append(call2)
        chunks.append("\n</tool_call>")

        result = self._collect_streaming_tool_calls(chunks)
        self.assertEqual(len(result), 2, f"Expected 2 tool calls, got {len(result)}")
        cities = [json.loads(result[i]["parameters"])["city"] for i in sorted(result)]
        self.assertEqual(cities, ["NYC", "LA"])


class TestGetSchemaProperties(unittest.TestCase):
    def test_flat_properties(self):
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        self.assertEqual(get_schema_properties(schema), {"a": {"type": "string"}})

    def test_top_level_combinators(self):
        schema = {
            "type": "object",
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "kind": {"const": "acme"},
                        "payload": {"type": "object"},
                    },
                },
                {"type": "object", "properties": {"kind": {"const": "other"}}},
            ],
        }
        # duplicate keys resolve to the first branch that declares them
        self.assertEqual(
            get_schema_properties(schema),
            {"kind": {"const": "acme"}, "payload": {"type": "object"}},
        )

    def test_anyof_allof_and_nesting(self):
        anyof = {
            "anyOf": [{"properties": {"x": {"type": "integer"}}}, {"type": "null"}]
        }
        self.assertEqual(get_schema_properties(anyof), {"x": {"type": "integer"}})
        allof = {
            "allOf": [
                {"oneOf": [{"properties": {"y": {"type": "boolean"}}}]},
                {"properties": {"z": {"type": "string"}}},
            ]
        }
        self.assertEqual(
            get_schema_properties(allof),
            {"y": {"type": "boolean"}, "z": {"type": "string"}},
        )

    def test_non_dict_and_missing(self):
        self.assertEqual(get_schema_properties(None), {})
        self.assertEqual(
            get_schema_properties(
                {"type": "object"},
            ),
            {},
        )
        self.assertEqual(get_schema_properties({"oneOf": "not-a-list"}), {})


class TestTopLevelCompositeToolSchema(unittest.TestCase):
    """Parsers must resolve argument types when tool ``parameters`` declares
    its properties under a top-level anyOf/oneOf/allOf instead of directly."""

    def setUp(self):
        self.oneof_tools = [
            Tool(
                type="function",
                function=Function(
                    name="acme",
                    description="Send a value to Acme.",
                    parameters={
                        "type": "object",
                        "oneOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "kind": {"const": "acme"},
                                    "payload": {
                                        "type": "object",
                                        "properties": {
                                            "value": {"type": "string"},
                                        },
                                        "required": ["value"],
                                    },
                                },
                                "required": ["kind", "payload"],
                            },
                            {
                                "type": "object",
                                "properties": {"kind": {"const": "other"}},
                                "required": ["kind"],
                            },
                        ],
                    },
                ),
            ),
        ]
        self.flat_tools = [
            Tool(
                type="function",
                function=Function(
                    name="acme",
                    description="Send a value to Acme.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string"},
                            "payload": {
                                "type": "object",
                                "properties": {"value": {"type": "string"}},
                                "required": ["value"],
                            },
                        },
                        "required": ["kind", "payload"],
                    },
                ),
            ),
        ]
        self.glm47_text = (
            "<tool_call>acme"
            "<arg_key>kind</arg_key><arg_value>acme</arg_value>"
            "<arg_key>payload</arg_key>"
            '<arg_value>{"value": "hello"}</arg_value>'
            "</tool_call>"
        )
        self.glm4_text = (
            "<tool_call>acme\n"
            "<arg_key>kind</arg_key>\n<arg_value>acme</arg_value>\n"
            "<arg_key>payload</arg_key>\n"
            '<arg_value>{"value": "hello"}</arg_value>\n'
            "</tool_call>"
        )
        self.qwen_text = (
            "<tool_call><function=acme>"
            "<parameter=kind>acme</parameter>"
            '<parameter=payload>{"value": "hello"}</parameter>'
            "</function></tool_call>"
        )
        self.expected = {"kind": "acme", "payload": {"value": "hello"}}

    def _stream_arguments(self, detector, text, tools, chunk_size=8):
        name = None
        arguments = ""
        for i in range(0, len(text), chunk_size):
            result = detector.parse_streaming_increment(text[i:i + chunk_size], tools)
            for call in result.calls:
                if call.name:
                    name = call.name
                arguments += call.parameters
        return name, arguments

    def test_glm47_streaming(self):
        detector = Glm47MoeDetector()
        name, arguments = self._stream_arguments(
            detector, self.glm47_text, self.oneof_tools
        )
        self.assertEqual(name, "acme")
        self.assertEqual(json.loads(arguments), self.expected)

    def test_glm47_streaming_object_argument_closes_outer_brace(self):
        detector = Glm47MoeDetector()
        name, arguments = self._stream_arguments(
            detector, self.glm47_text, self.flat_tools
        )
        self.assertEqual(name, "acme")
        self.assertEqual(json.loads(arguments), self.expected)

    def test_glm4_streaming(self):
        detector = Glm4MoeDetector()
        name, arguments = self._stream_arguments(
            detector, self.glm4_text, self.oneof_tools
        )
        self.assertEqual(name, "acme")
        self.assertEqual(json.loads(arguments), self.expected)

    def test_glm4_streaming_object_argument_closes_outer_brace(self):
        detector = Glm4MoeDetector()
        name, arguments = self._stream_arguments(
            detector, self.glm4_text, self.flat_tools
        )
        self.assertEqual(name, "acme")
        self.assertEqual(json.loads(arguments), self.expected)

    def test_qwen3_coder_detect_and_parse(self):
        detector = Qwen3CoderDetector()
        result = detector.detect_and_parse(self.qwen_text, self.oneof_tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(json.loads(result.calls[0].parameters), self.expected)

    def test_qwen3_coder_streaming(self):
        detector = Qwen3CoderDetector()
        name, arguments = self._stream_arguments(
            detector, self.qwen_text, self.oneof_tools
        )
        self.assertEqual(name, "acme")
        self.assertEqual(json.loads(arguments), self.expected)


class TestToolCallParserAliasesAndRegistry(unittest.TestCase):
    def setUp(self):
        self.tools = [
            Tool(
                type="function",
                function=Function(
                    name="get_weather",
                    description="Get weather",
                    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
                ),
            )
        ]

    def test_canonical_registry_keys(self):
        expected = {
            "deepseekv3",
            "deepseekv31",
            "deepseekv32",
            "deepseekv4",
            "deepseekv41",
            "glm",
            "glm45",
            "glm47",
            "hermes",
            "hunyuan",
            "kimi_k2",
            "kimi_k3",
            "qwen",
            "qwen25",
            "qwen3_coder",
        }
        self.assertEqual(set(FunctionCallParser.ToolCallParserEnum.keys()), expected)
        for key in expected:
            parser = FunctionCallParser(self.tools, key)
            self.assertIsNotNone(parser.detector)

    def test_legacy_aliases_emit_deprecation_warning(self):
        alias_to_canonical = {
            "deepseek_v3": "deepseekv3",
            "deepseek_v31": "deepseekv31",
            "deepseek_v32": "deepseekv32",
            "deepseek_v4": "deepseekv4",
            "deepseek_v41": "deepseekv41",
            "qwen35": "qwen3_coder",
        }
        for alias, canonical in alias_to_canonical.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                p_alias = FunctionCallParser(self.tools, alias)
            self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught), alias)
            p_canonical = FunctionCallParser(self.tools, canonical)
            self.assertIs(type(p_alias.detector), type(p_canonical.detector))


if __name__ == "__main__":
    unittest.main()
