"""Unit tests for openaiapi/parser/reasoning_parser.py"""

import unittest
import warnings

from openaiapi.parser.reasoning_parser import (
    ArcHunyuanVideoV11Detector,
    ArcHunyuanVideoV2Detector,
    BaseReasoningFormatDetector,
    DeepSeekR1Detector,
    DeepSeekV4Detector,
    Glm45Detector,
    HunyuanDetector,
    KimiDetector,
    KimiK2Detector,
    Qwen3Detector,
    ReasoningParser,
)


class TestBaseReasoningFormatDetector(unittest.TestCase):
    def setUp(self):
        self.detector = BaseReasoningFormatDetector(
            think_start_token="<think>",
            think_end_token="</think>",
            force_reasoning=False,
            stream_reasoning=True,
        )

    def test_detect_and_parse_normal_text(self):
        """Test parsing normal text without reasoning."""
        text = "This is normal text"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")

    def test_detect_and_parse_with_start_token(self):
        """Test parsing text starting with think token."""
        text = "<think>This is reasoning"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "This is reasoning")
        self.assertEqual(result.normal_text, "")

    def test_detect_and_parse_complete_reasoning(self):
        """Test parsing complete reasoning block."""
        text = "<think>This is reasoning</think>This is normal"
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "This is reasoning")
        self.assertEqual(result.normal_text, "This is normal")

    def test_detect_and_parse_force_reasoning(self):
        """Test forced reasoning mode."""
        detector = BaseReasoningFormatDetector(
            "<think>", "</think>", force_reasoning=True
        )
        text = "This should be reasoning"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "This should be reasoning")
        self.assertEqual(result.normal_text, "")

    def test_parse_streaming_increment_normal(self):
        """Test streaming parse of normal text."""
        result = self.detector.parse_streaming_increment("Hello world")
        self.assertEqual(result.normal_text, "Hello world")
        self.assertEqual(result.reasoning_text, "")

    def test_parse_streaming_increment_partial_token(self):
        """Test streaming parse with partial token."""
        # Test partial start token
        result = self.detector.parse_streaming_increment("<thi")
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")

        # Reset detector and test partial end token when in reasoning mode
        detector = BaseReasoningFormatDetector("<think>", "</think>")
        detector._in_reasoning = True
        result = detector.parse_streaming_increment("</thi")
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")

    def test_parse_streaming_increment_complete_start(self):
        """Test streaming parse with complete start token."""
        result = self.detector.parse_streaming_increment("<think>")
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")
        self.assertTrue(self.detector._in_reasoning)
        self.assertTrue(self.detector.stripped_think_start)

    def test_parse_streaming_increment_reasoning_content(self):
        """Test streaming parse of reasoning content."""
        # First add start token
        self.detector.parse_streaming_increment("<think>")

        # Then add reasoning content
        result = self.detector.parse_streaming_increment("reasoning content")
        self.assertEqual(result.reasoning_text, "reasoning content")
        self.assertEqual(result.normal_text, "")

    def test_parse_streaming_increment_end_token(self):
        """Test streaming parse with end token."""
        # Start reasoning mode
        self.detector.parse_streaming_increment("<think>")
        self.detector.parse_streaming_increment("reasoning")

        # End reasoning - the reasoning content accumulated in previous calls is cleared when end token is found
        result = self.detector.parse_streaming_increment("</think>normal text")
        self.assertEqual(result.reasoning_text, "")  # Buffer cleared, returns empty
        self.assertEqual(result.normal_text, "normal text")
        self.assertFalse(self.detector._in_reasoning)

    def test_parse_streaming_increment_no_stream_reasoning(self):
        """Test streaming parse without streaming reasoning."""
        detector = BaseReasoningFormatDetector(
            "<think>", "</think>", stream_reasoning=False
        )

        # Start reasoning mode
        detector.parse_streaming_increment("<think>")

        # Add reasoning content - should not return content
        result = detector.parse_streaming_increment("reasoning content")
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, "")

    def test_parse_streaming_increment_mixed_content(self):
        """Test streaming parse with mixed content in one chunk."""
        result = self.detector.parse_streaming_increment(
            "<think>reasoning</think>normal"
        )
        self.assertEqual(result.reasoning_text, "reasoning")
        self.assertEqual(result.normal_text, "normal")

    def test_finish_flushes_truncated_reasoning_no_stream_reasoning(self):
        """Bug regression: with stream_reasoning=False the base detector buffers
        the whole thinking block and only emits it on </think>. A stream cut
        short (e.g. max_tokens) before </think> left the trace stuck in _buffer,
        and finish() dropped it. finish() must now emit it as reasoning, with the
        opening think token stripped, matching the non-streaming path."""
        detector = BaseReasoningFormatDetector(
            "<think>", "</think>", stream_reasoning=False
        )
        detector.parse_streaming_increment("<think>")
        self.assertEqual(
            detector.parse_streaming_increment("half a thought").reasoning_text, ""
        )
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "half a thought")
        self.assertEqual(end.normal_text, "")
        # State is cleared, so a second finish() is a no-op (no duplicate flush).
        self.assertEqual(detector._buffer, "")
        self.assertEqual(detector.finish().reasoning_text, "")

    def test_finish_flushes_partial_end_tag_when_streaming_reasoning(self):
        """With stream_reasoning=True everything in _buffer at the end of the
        stream is a trailing slice that was held back precisely because it could
        still have grown into `</think>`, so it was never emitted. Since the
        stream ended it never became a token, and dropping it would lose content
        whose only crime is looking like the start of one -- reasoning ending in
        a literal `<` is the common case. Flushing matches stream_reasoning=False
        and the non-streaming path, which both keep it."""
        detector = BaseReasoningFormatDetector(
            "<think>", "</think>", stream_reasoning=True
        )
        self.assertEqual(
            detector.parse_streaming_increment("<think>thought").reasoning_text,
            "thought",
        )
        self.assertEqual(detector.parse_streaming_increment("</thi").reasoning_text, "")
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "</thi")
        self.assertEqual(end.normal_text, "")
        # State is cleared, so a second finish() is a no-op.
        self.assertEqual(detector._buffer, "")
        self.assertEqual(detector.finish().reasoning_text, "")


class TestDeepSeekR1Detector(unittest.TestCase):
    def setUp(self):
        self.detector = DeepSeekR1Detector()

    def test_detect_and_parse_with_end_token(self):
        """Test parsing with end token."""
        text = "I think this is the answer</think>The final answer is 42."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "I think this is the answer")
        self.assertEqual(result.normal_text, "The final answer is 42.")

    def test_detect_and_parse_with_start_token(self):
        """Test parsing deepseek-ai/DeepSeek-R1-0528 format, which generates the <think> token."""
        text = "<think>I need to think about this.</think>The answer is 42."
        result = self.detector.detect_and_parse(text)
        # Should be treated as reasoning because force_reasoning=True
        self.assertEqual(result.reasoning_text, "I need to think about this.")
        self.assertEqual(result.normal_text, "The answer is 42.")

    def test_finish_flushes_truncated_forced_reasoning(self):
        """Bug regression: DeepSeek-R1 forces reasoning without a <think> start
        token, so the whole output is reasoning until </think>. With
        stream_reasoning=False a stream cut before </think> buffered the trace;
        finish() must flush it as reasoning instead of dropping it."""
        detector = DeepSeekR1Detector(stream_reasoning=False)
        self.assertEqual(
            detector.parse_streaming_increment(
                "reasoning with no end token"
            ).reasoning_text,
            "",
        )
        end = detector.finish()
        self.assertEqual(end.reasoning_text, "reasoning with no end token")
        self.assertEqual(end.normal_text, "")


class TestQwen3Detector(unittest.TestCase):
    def setUp(self):
        self.detector = Qwen3Detector()

    def test_detect_and_parse_without_thinking(self):
        """Test parsing without thinking (enable_thinking=False case)."""
        text = "Direct answer without thinking."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")


class TestDeepSeekV4Detector(unittest.TestCase):
    def test_strict_thinking_excludes_deepseek_control_tokens(self):
        detector = ReasoningParser(model_type="deepseek-v4").detector
        self.assertIsInstance(detector, DeepSeekV4Detector)
        self.assertEqual(
            detector.think_excluded_tokens,
            ["<｜end▁of▁sentence｜>", "｜DSML｜"],
        )

    def test_thinking_stays_explicit_opt_in(self):
        detector = ReasoningParser(model_type="deepseek-v4").detector
        self.assertEqual(detector.reasoning_default, "explicit_thinking")
        self.assertTrue(detector.thinks_internally)


class TestKimiDetector(unittest.TestCase):
    def setUp(self):
        self.detector = KimiDetector()

    def test_detect_and_parse_kimi_no_thinking(self):
        """Test parsing Kimi format without thinking."""
        text = "Direct answer without thinking tokens."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")


class TestKimiK2Detector(unittest.TestCase):
    """Test cases for KimiK2 detector with tool interruption support."""

    def setUp(self):
        self.detector = KimiK2Detector()

    def test_init(self):
        """Test KimiK2Detector initialization."""
        self.assertEqual(self.detector.think_start_token, "<think>")
        self.assertEqual(self.detector.think_end_token, "</think>")
        self.assertEqual(self.detector.tool_start_token, "<|tool_calls_section_begin|>")
        self.assertFalse(self.detector._in_reasoning)
        self.assertTrue(self.detector.stream_reasoning)


class TestGlm45Detector(unittest.TestCase):
    """Test cases for GLM45 detector with tool interruption support."""

    def setUp(self):
        self.detector = Glm45Detector()

    def test_detect_and_parse_multiple_tool_calls_find(self):
        """
        Test that find() finds the FIRST occurrence of tool_start_token.

        If multiple tool calls exist in buffer, should split at the first one.
        """
        text = "<think>thinking<tool_call>first tool<tool_call>second tool<tool_call>final tool"
        result = self.detector.detect_and_parse(text)
        # Should split at the first <tool_call>
        self.assertEqual(result.reasoning_text, "thinking")
        self.assertEqual(
            result.normal_text,
            "<tool_call>first tool<tool_call>second tool<tool_call>final tool",
        )

    def test_detect_and_parse_normal_text_only(self):
        """Test parsing text without reasoning block."""
        text = "Just the answer without any reasoning."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")

    def test_streaming_no_stream_reasoning(self):
        """Test streaming without stream_reasoning enabled."""
        detector = Glm45Detector(stream_reasoning=False)

        # Start reasoning
        detector.parse_streaming_increment("<think>")

        # Reasoning content is buffered and not returned yet
        result = detector.parse_streaming_increment("thinking")
        self.assertEqual(result.reasoning_text, "")
        self.assertEqual(result.normal_text, "")

        # Tool interruption should still work - flushes buffered reasoning. The
        # opening tag is stripped from `self._buffer` as well as from the local
        # view, so the flush matches detect_and_parse instead of carrying the raw
        # <think> tag into reasoning_content.
        result = detector.parse_streaming_increment("<tool_call>tool call")
        self.assertEqual(result.reasoning_text, "thinking")
        self.assertEqual(result.normal_text, "<tool_call>tool call")

    def test_streaming_empty_reasoning_with_tool(self):
        """Test empty reasoning block followed by tool call."""
        _ = self.detector.parse_streaming_increment("<think>")
        result2 = self.detector.parse_streaming_increment("<tool_call>tool call")
        self.assertEqual(result2.reasoning_text, "")
        self.assertEqual(result2.normal_text, "<tool_call>tool call")

    def test_forced_reasoning_mode(self):
        """Test GLM45 with force_reasoning=True."""
        detector = Glm45Detector(force_reasoning=True)

        # Without start token, should still be in reasoning mode
        text = "This is reasoning"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "This is reasoning")
        self.assertEqual(result.normal_text, "")

        # Tool interruption should work with forced reasoning
        text = "More reasoning<tool_call>tool call"
        result = detector.detect_and_parse(text)
        self.assertEqual(result.reasoning_text, "More reasoning")
        self.assertEqual(result.normal_text, "<tool_call>tool call")


class TestHunyuanDetector(unittest.TestCase):
    """Test cases for Hunyuan detector with tool interruption support."""

    def setUp(self):
        self.detector = HunyuanDetector()

    def test_detect_and_parse_without_thinking(self):
        """Test parsing without thinking tokens (no_think mode)."""
        text = "Direct answer without thinking."
        result = self.detector.detect_and_parse(text)
        self.assertEqual(result.normal_text, text)
        self.assertEqual(result.reasoning_text, "")

    def test_reasoning_parser_integration(self):
        """Test Hunyuan through ReasoningParser API."""
        parser = ReasoningParser("hunyuan")
        self.assertIsInstance(parser.detector, HunyuanDetector)

        # Non-streaming
        reasoning, normal = parser.parse_non_stream(
            "<think>thinking<tool_calls><tool_call>func<tool_sep></tool_call></tool_calls>"
        )
        self.assertEqual(reasoning, "thinking")
        self.assertIn("<tool_calls>", normal)

    def test_reasoning_parser_streaming(self):
        """Test Hunyuan streaming through ReasoningParser API."""
        parser = ReasoningParser("hunyuan")
        chunks = ["<think>", "reasoning", "<tool_calls>", "<tool_call>func"]
        all_reasoning = ""
        all_normal = ""
        for chunk in chunks:
            reasoning, normal = parser.parse_stream_chunk(chunk)
            if reasoning:
                all_reasoning += reasoning
            if normal:
                all_normal += normal

        self.assertEqual(all_reasoning, "reasoning")
        self.assertIn("<tool_calls>", all_normal)


class TestReasoningParser(unittest.TestCase):
    def test_init_valid_model(self):
        """Test initialization with valid model types."""
        parser = ReasoningParser("deepseek-r1")
        self.assertIsInstance(parser.detector, DeepSeekR1Detector)

        parser = ReasoningParser("qwen3")
        self.assertIsInstance(parser.detector, Qwen3Detector)

        parser = ReasoningParser("kimi")
        self.assertIsInstance(parser.detector, KimiDetector)

        parser = ReasoningParser("kimi_k2")
        self.assertIsInstance(parser.detector, KimiK2Detector)

        parser = ReasoningParser("glm45")
        self.assertIsInstance(parser.detector, Glm45Detector)

        parser = ReasoningParser("hunyuan")
        self.assertIsInstance(parser.detector, HunyuanDetector)

    def test_init_invalid_model(self):
        """Test initialization with invalid model type."""
        with self.assertRaises(ValueError) as context:
            ReasoningParser("invalid-model")
        self.assertIn("Unsupported model type", str(context.exception))

    def test_init_no_model(self):
        """Test initialization without model type."""
        with self.assertRaises(ValueError) as context:
            ReasoningParser(None)
        self.assertEqual(str(context.exception), "Model type must be specified")

    def test_parse_non_stream(self):
        """Test non-streaming parsing."""
        parser = ReasoningParser("qwen3")
        reasoning, normal = parser.parse_non_stream(
            "<think>Let me think</think>The answer is 42."
        )
        self.assertEqual(reasoning, "Let me think")
        self.assertEqual(normal, "The answer is 42.")

    def test_parse_non_stream_preserves_payload_whitespace(self):
        """Non-streaming parsing must not rewrite text inside or after reasoning."""
        parser = ReasoningParser("qwen3")
        reasoning, normal = parser.parse_non_stream(
            "<think>\nLet me think\n</think>\n\nThe answer is 42.\n"
        )
        self.assertEqual(reasoning, "\nLet me think\n")
        self.assertEqual(normal, "\n\nThe answer is 42.\n")

    def test_parse_non_stream_strips_repeated_leading_start_tokens(self):
        """Repeated leading start tokens are markers, not reasoning payload."""
        parser = ReasoningParser("qwen3")
        reasoning, normal = parser.parse_non_stream(
            "<think><think>Let me think</think>The answer is 42."
        )
        self.assertEqual(reasoning, "Let me think")
        self.assertEqual(normal, "The answer is 42.")

    def test_parse_stream_chunk_preserves_payload_whitespace(self):
        """Streaming parsing preserves the same generated payload whitespace."""
        parser = ReasoningParser("qwen3")
        reasoning, normal = parser.parse_stream_chunk("<think>")
        self.assertEqual(reasoning, "")
        self.assertEqual(normal, "")

        reasoning, normal = parser.parse_stream_chunk(
            "\nLet me think\n</think>\n\nThe answer is 42.\n"
        )
        self.assertEqual(reasoning, "\nLet me think\n")
        self.assertEqual(normal, "\n\nThe answer is 42.\n")

    def test_parse_stream_chunk(self):
        """Test streaming chunk parsing."""
        parser = ReasoningParser("qwen3")

        # First chunk with start token
        reasoning, normal = parser.parse_stream_chunk("<think>")
        self.assertEqual(reasoning, "")
        self.assertEqual(normal, "")

        # Second chunk with reasoning content
        reasoning, normal = parser.parse_stream_chunk("thinking...")
        self.assertEqual(reasoning, "thinking...")
        self.assertEqual(normal, "")

        # Third chunk with end token and normal text
        reasoning, normal = parser.parse_stream_chunk("</think>answer")
        self.assertEqual(reasoning, "")  # Buffer cleared when end token processed
        self.assertEqual(normal, "answer")

    def test_case_insensitive_model_type(self):
        """Test case insensitive model type matching."""
        parser1 = ReasoningParser("DeepSeek-R1")
        parser2 = ReasoningParser("QWEN3")
        parser3 = ReasoningParser("Kimi")

        self.assertIsInstance(parser1.detector, DeepSeekR1Detector)
        self.assertIsInstance(parser2.detector, Qwen3Detector)
        self.assertIsInstance(parser3.detector, KimiDetector)

    def test_stream_reasoning_parameter(self):
        """Test stream_reasoning parameter is passed correctly."""
        parser = ReasoningParser("qwen3", stream_reasoning=False)
        self.assertFalse(parser.detector.stream_reasoning)

        parser = ReasoningParser("qwen3", stream_reasoning=True)
        self.assertTrue(parser.detector.stream_reasoning)

    def test_glm45_tool_interruption(self):
        """Test GLM45 tool interruption through ReasoningParser API."""
        parser = ReasoningParser("glm45")

        # Non-streaming: tool interrupt
        reasoning, normal = parser.parse_non_stream(
            "<think>thinking<tool_call>tool call"
        )
        self.assertEqual(reasoning, "thinking")
        self.assertEqual(normal, "<tool_call>tool call")

        # Streaming: tool interrupt
        parser = ReasoningParser("glm45")
        chunks = ["<think>", "reasoning", "<tool_call>", "tool args"]
        all_reasoning = ""
        all_normal = ""
        for chunk in chunks:
            reasoning, normal = parser.parse_stream_chunk(chunk)
            if reasoning:
                all_reasoning += reasoning
            if normal:
                all_normal += normal

        self.assertEqual(all_reasoning, "reasoning")
        self.assertEqual(all_normal, "<tool_call>tool args")

    def test_kimik2_tool_interruption(self):
        """Test Kimi-K2 tool interruption through ReasoningParser API."""
        parser = ReasoningParser("kimi_k2")

        # Non-streaming: tool interrupt
        reasoning, normal = parser.parse_non_stream(
            "<think>thinking<|tool_calls_section_begin|><|tool_call_begin|>"
        )
        self.assertEqual(reasoning, "thinking")
        self.assertEqual(normal, "<|tool_calls_section_begin|><|tool_call_begin|>")

        # Streaming: tool interrupt
        parser = ReasoningParser("kimi_k2")
        chunks = [
            "<think>",
            "reasoning",
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>",
        ]
        all_reasoning = ""
        all_normal = ""
        for chunk in chunks:
            reasoning, normal = parser.parse_stream_chunk(chunk)
            if reasoning:
                all_reasoning += reasoning
            if normal:
                all_normal += normal

        self.assertEqual(all_reasoning, "reasoning")
        self.assertEqual(all_normal, "<|tool_calls_section_begin|><|tool_call_begin|>")


class TestIntegrationScenarios(unittest.TestCase):
    """Integration tests for realistic usage scenarios."""

    def test_kimi_streaming_scenario(self):
        """Test Kimi streaming scenario."""
        parser = ReasoningParser("kimi")
        chunks = [
            "◁thi",
            "nk▷",
            "Let me analyze this problem.",
            " I need to consider multiple factors.",
            "◁/th",
            "ink▷",
            "The answer is 42.",
        ]
        all_reasoning = ""
        all_normal = ""
        for chunk in chunks:
            reasoning, normal = parser.parse_stream_chunk(chunk)
            all_reasoning += reasoning
            all_normal += normal

        self.assertIn("analyze", all_reasoning)
        self.assertIn("multiple factors", all_reasoning)
        self.assertIn("42", all_normal)

    def test_empty_reasoning_blocks(self):
        """Test handling of empty reasoning blocks."""
        parser = ReasoningParser("qwen3")
        text = "<think></think>Just the answer."

        reasoning, normal = parser.parse_non_stream(text)
        self.assertEqual(reasoning, "")
        self.assertEqual(normal, "Just the answer.")

    def test_qwen3_forced_reasoning_complete_response(self):
        """Test complete Qwen3-ForcedReasoning response parsing."""
        parser = ReasoningParser("qwen3", force_reasoning=True)
        text = (
            "Let me solve this step by step. The equation is x + 2 = 5. "
            "Subtracting 2 from both sides gives x = 3.</think>The solution is x = 3."
        )

        reasoning, normal = parser.parse_non_stream(text)
        self.assertIn("step by step", reasoning)
        self.assertIn("x = 3", reasoning)
        self.assertEqual(normal, "The solution is x = 3.")

    def test_qwen3_forced_reasoning_streaming_scenario(self):
        """Test Qwen3-ForcedReasoning streaming scenario."""
        parser = ReasoningParser("qwen3", force_reasoning=True)

        chunks = [
            "I need to analyze",
            " this problem carefully.",
            " Let me break it down.",
            "</think>",
            "The final answer is 42.",
        ]

        all_reasoning = ""
        all_normal = ""

        for chunk in chunks:
            reasoning, normal = parser.parse_stream_chunk(chunk)
            all_reasoning += reasoning
            all_normal += normal

        self.assertIn("analyze", all_reasoning)
        self.assertIn("break it down", all_reasoning)
        self.assertIn("final answer", all_normal)


class TestBufferLossBugFix(unittest.TestCase):
    """Test cases for the buffer loss bug fix in parse_streaming_increment."""

    def test_partial_end_tag_buffer_loss_bug(self):
        """
        Test the bug where partial end tag fragments are lost when followed by normal text.

        Bug scenario:
        1. _in_reasoning is False
        2. new_text is "</" (part of closing thinking tag)
        3. Fragment is stored in buffer and empty string is returned
        4. Next step: new_text is "answer", _in_reasoning still False
        5. Buffer is cleared and "answer" is returned directly
        6. The "</" from previous step is lost

        This test verifies the fix where the return was changed from:
        return StreamingParseResult(normal_text=new_text)
        to:
        return StreamingParseResult(normal_text=current_text)
        """
        detector = BaseReasoningFormatDetector("<think>", "</think>")

        # Step 1: Send partial end tag when not in reasoning mode
        # This should be buffered since it could be start of "</think>"
        result1 = detector.parse_streaming_increment("</")
        self.assertEqual(result1.normal_text, "")
        self.assertEqual(result1.reasoning_text, "")

        # Step 2: Send normal text that doesn't complete the end tag
        # Before fix: would return only "answer", losing the "</"
        # After fix: should return the complete buffered content "</answer"
        result2 = detector.parse_streaming_increment("answer")
        self.assertEqual(result2.normal_text, "</answer")
        self.assertEqual(result2.reasoning_text, "")

    def test_partial_end_tag_in_reasoning_mode(self):
        """
        Test partial end tag handling when already in reasoning mode.
        """
        detector = BaseReasoningFormatDetector("<think>", "</think>")

        # Enter reasoning mode
        detector.parse_streaming_increment("<think>")
        detector.parse_streaming_increment("some reasoning")

        # Send partial end tag
        result1 = detector.parse_streaming_increment("</")
        self.assertEqual(result1.normal_text, "")
        self.assertEqual(result1.reasoning_text, "")

        # Complete the end tag with normal text
        result2 = detector.parse_streaming_increment("think>normal text")
        self.assertEqual(result2.normal_text, "normal text")
        # The reasoning text should be empty since buffer was cleared when end tag was processed
        self.assertEqual(result2.reasoning_text, "")

    def test_edge_case_exact_token_match(self):
        """
        Test edge case where buffer content exactly matches a token.
        """
        detector = BaseReasoningFormatDetector("<think>", "</think>")

        # Build up the exact start token character by character
        detector.parse_streaming_increment("<")
        detector.parse_streaming_increment("t")
        detector.parse_streaming_increment("h")
        detector.parse_streaming_increment("i")
        detector.parse_streaming_increment("n")
        result = detector.parse_streaming_increment("k>")

        # Should enter reasoning mode
        self.assertEqual(result.normal_text, "")
        self.assertEqual(result.reasoning_text, "")
        self.assertTrue(detector._in_reasoning)
        self.assertTrue(detector.stripped_think_start)


class TestStreamingChunkSizeInvariance(unittest.TestCase):
    """Accumulated (reasoning, normal) output must not depend on how the decode
    steps happen to batch tokens, and must match one-shot detect_and_parse.

    Speculative decoding and stream_interval > 1 deliver multiple tokens per
    step, which splits multi-character tokens like `</think>` across chunk
    boundaries. The two `_is_chunk_dependent` tests pin known exceptions.
    """

    CHUNK_SIZES = [1, 2, 3, 5, 7, 11, 23, 1000]
    DSML = "｜DSML｜"

    def _feed(self, detector, text, chunk_size):
        reasoning = normal = ""
        for i in range(0, len(text), chunk_size):
            result = detector.parse_streaming_increment(text[i:i + chunk_size])
            reasoning += result.reasoning_text
            normal += result.normal_text
        result = detector.finish()
        return reasoning + result.reasoning_text, normal + result.normal_text

    def _assert_invariant(self, make_detector, text, expected):
        for chunk_size in self.CHUNK_SIZES:
            with self.subTest(chunk_size=chunk_size):
                self.assertEqual(
                    self._feed(make_detector(), text, chunk_size), expected
                )
        one_shot = make_detector().detect_and_parse(text)
        self.assertEqual((one_shot.reasoning_text, one_shot.normal_text), expected)

    def test_think_end_split_across_chunks(self):
        """`</think>` straddling a chunk boundary must still end the block."""
        self._assert_invariant(
            DeepSeekR1Detector,
            "<think>abc reasoning</think>normal text",
            ("abc reasoning", "normal text"),
        )

    def test_think_end_split_buffered_mode(self):
        self._assert_invariant(
            lambda: DeepSeekR1Detector(stream_reasoning=False),
            "<think>abc reasoning</think>normal text",
            ("abc reasoning", "normal text"),
        )

    def test_literal_angle_bracket_in_reasoning_is_not_swallowed(self):
        self._assert_invariant(
            DeepSeekR1Detector,
            "<think>a < b</think>tail",
            ("a < b", "tail"),
        )

    def test_reasoning_truncated_mid_partial_token(self):
        """Reasoning that happens to end in a `</think>` prefix must keep those
        characters: the holdback exists to recombine them with the next chunk, so
        a stream that ends first must flush rather than swallow them."""
        for chunk_size in self.CHUNK_SIZES:
            with self.subTest(chunk_size=chunk_size):
                self.assertEqual(
                    self._feed(DeepSeekR1Detector(), "<think>compare a <", chunk_size),
                    ("compare a <", ""),
                )

    def test_normal_text_ending_in_token_prefix_survives(self):
        """Content after the reasoning block that happens to end in a `</think>`
        prefix is buffered by the prefix check; the stream ending must flush it."""
        for text in ("<think>a</think>b<", "<think>a</think>b</thi"):
            expected = (
                text.split("</think>", 1)[0].removeprefix("<think>"),
                text.split("</think>", 1)[1],
            )
            for chunk_size in self.CHUNK_SIZES:
                with self.subTest(text=text, chunk_size=chunk_size):
                    self.assertEqual(
                        self._feed(DeepSeekR1Detector(), text, chunk_size), expected
                    )

    def test_text_before_think_token_is_chunk_dependent(self):
        """Accepted divergence, inherited from main: text before `<think>` lands
        in reasoning or content depending on where the chunk boundary falls."""
        text = "lead<think>r</think>tail"
        variants = {
            self._feed(Qwen3Detector(), text, chunk_size)
            for chunk_size in self.CHUNK_SIZES
        }

        self.assertEqual(
            variants,
            {("r", "leadtail"), ("", text), ("leadr", "tail")},
        )
        # And the non-streaming path produces yet a fourth split.
        one_shot = Qwen3Detector().detect_and_parse(text)
        self.assertEqual(
            (one_shot.reasoning_text, one_shot.normal_text), ("lead<think>r", "tail")
        )

    def test_think_end_after_tool_start_is_chunk_dependent(self):
        """Accepted divergence, inherited from SGLang: a chunked stream that
        sees a tool marker before `</think>` closes reasoning at the marker
        (it cannot see the later end token), while one-shot and non-streaming
        input close at `</think>` so the marker stays in reasoning."""
        tool_call = '<tool_call>{"x":1}</tool_call>'
        text = f"<think>thinking{tool_call}</think>answer"
        tool_first = ("thinking", f"{tool_call}</think>answer")
        end_first = (f"thinking{tool_call}", "answer")

        for chunk_size in self.CHUNK_SIZES:
            expected = end_first if chunk_size >= len(text) else tool_first
            with self.subTest(chunk_size=chunk_size):
                self.assertEqual(
                    self._feed(Qwen3Detector(), text, chunk_size), expected
                )
        one_shot = Qwen3Detector().detect_and_parse(text)
        self.assertEqual(
            (one_shot.reasoning_text, one_shot.normal_text), end_first
        )

    def test_dsv4_tool_block_after_think_end(self):
        tool_call = (
            f"<{self.DSML}tool_calls>"
            f'<{self.DSML}invoke name="s"></{self.DSML}invoke>'
            f"</{self.DSML}tool_calls>"
        )
        self._assert_invariant(
            DeepSeekV4Detector,
            f"<think>my reasoning</think>{tool_call}",
            ("my reasoning", tool_call),
        )


class TestQwen3Thinking(unittest.TestCase):
    def test_qwen3_thinking_forces_reasoning(self):
        parser = ReasoningParser("qwen3-thinking")
        self.assertTrue(parser.detector._in_reasoning)

    def test_continue_final_message_with_request(self):
        """Test continue_final_message passes previous content to detector."""


class TestContinueFinalMessage(unittest.TestCase):
    """Test continue_final_message mode for BaseReasoningFormatDetector."""

    def test_continue_with_think_start_in_previous(self):
        """Test that previous_content with <think> sets _in_reasoning=True."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=False,
            continue_final_message=True,
            previous_content="<think>some reasoning",
        )
        self.assertTrue(detector._in_reasoning)
        self.assertEqual(detector.previous_count, len("<think>some reasoning"))

    def test_continue_with_think_end_in_previous(self):
        """Test that previous_content with </think> sets _in_reasoning=False."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=True,
            continue_final_message=True,
            previous_content="<think>done</think>normal",
        )
        # think_end_token in previous → _in_reasoning = False
        self.assertFalse(detector._in_reasoning)

    def test_continue_detect_parse_with_end_in_previous(self):
        """Test detect_and_parse when think_end_token is in previous_content only.
        This covers the branch where think_end is NOT in current text
        but IS in previous_content, so output is treated as normal_text."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=True,
            continue_final_message=True,
            previous_content="<think>reasoning</think>",
        )
        # _in_reasoning is False (think_end in previous)
        # But force_reasoning was True → detect_and_parse still enters the
        # reasoning path because think_start is in previous_content.
        # However, since _in_reasoning=False and no think_start in new text,
        # it returns normal_text directly.
        result = detector.detect_and_parse("new content here")
        self.assertEqual(result.normal_text, "new content here")

    def test_continue_end_in_previous_new_text_has_start_but_no_end(self):
        """Test: think_end in previous, new text has think_start but no think_end.
        This produces: in_reasoning=True (from think_start in text),
        think_end NOT in processed_text, think_end IN previous_content,
        so it falls through to the else branch that returns normal_text."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=False,
            continue_final_message=True,
            previous_content="earlier <think>old</think>old answer",
        )
        # _in_reasoning = False (think_end in previous overrides)
        self.assertFalse(detector._in_reasoning)
        # New text has <think> (triggers in_reasoning) but no </think>
        # think_end IS in previous_content → skips the truncated-reasoning branch
        # think_end NOT in processed_text → falls to else that returns normal_text
        result = detector.detect_and_parse("<think>continuing reasoning")
        self.assertEqual(result.normal_text, "continuing reasoning")
        self.assertEqual(result.reasoning_text, "")

    def test_continue_detect_parse_think_start_in_prev_but_end_also_in_prev(self):
        """Test detect_and_parse where both think tokens are in previous,
        and new text contains <think> to re-enter reasoning."""
        detector = BaseReasoningFormatDetector(
            "<think>",
            "</think>",
            force_reasoning=False,
            continue_final_message=True,
            previous_content="<think>old reasoning</think>old answer",
        )
        # _in_reasoning = False (end token in previous overrides start)
        self.assertFalse(detector._in_reasoning)
        # New text starts a fresh reasoning block
        result = detector.detect_and_parse("<think>new reasoning</think>new answer")
        self.assertEqual(result.reasoning_text, "new reasoning")
        self.assertEqual(result.normal_text, "new answer")


class TestReasoningParserRequestAndAliases(unittest.TestCase):
    def test_continue_final_message_with_request(self):
        from openaiapi.openai_protocol import ChatCompletionRequest

        request = ChatCompletionRequest(
            model="test",
            messages=[
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Let me think..."},
            ],
            continue_final_message=True,
        )
        parser = ReasoningParser("qwen3", request=request)
        self.assertTrue(parser.detector.continue_final_message)

    def test_detector_map_keys_and_aliases(self):
        expected = {
            "arc_hunyuan_video_v1.1",
            "arc_hunyuan_video_v2",
            "deepseek-r1",
            "deepseek-v3",
            "deepseek-v4",
            "deepseek-v41",
            "glm45",
            "hunyuan",
            "kimi",
            "kimi_k2",
            "kimi_k3",
            "qwen3",
            "qwen3-thinking",
        }
        self.assertEqual(set(ReasoningParser.DetectorMap.keys()), expected)
        for model_type in expected:
            parser = ReasoningParser(model_type)
            self.assertIsNotNone(parser.detector)

        alias_to_canonical = {
            "deepseek_r1": "deepseek-r1",
            "deepseek_v3": "deepseek-v3",
            "deepseek_v4": "deepseek-v4",
            "deepseek_v41": "deepseek-v41",
            "qwen3_thinking": "qwen3-thinking",
        }
        for alias, canonical in alias_to_canonical.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                p_alias = ReasoningParser(alias)
            self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught), alias)
            p_canonical = ReasoningParser(canonical)
            self.assertIs(type(p_alias.detector), type(p_canonical.detector))

    def test_deepseek_v41_and_arc_hunyuan_extensions(self):
        p_v41 = ReasoningParser("deepseek-v41")
        self.assertIsInstance(p_v41.detector, DeepSeekV4Detector)
        r, n = p_v41.parse_non_stream(
            '<think>plan step</think><｜DSML｜ calls><｜DSML｜ invoke name="f"></｜DSML｜ invoke></｜DSML｜ calls>'
        )
        self.assertEqual(r, "plan step")
        self.assertTrue(n.startswith("<｜DSML｜ calls>"))

        p_arc11 = ReasoningParser("arc_hunyuan_video_v1.1")
        self.assertIsInstance(p_arc11.detector, ArcHunyuanVideoV11Detector)
        r11, n11 = p_arc11.parse_non_stream("思考中:\nv\n\n总结如下:\nans")
        self.assertEqual(r11, "v")
        self.assertEqual(n11, "ans")

        p_arc2 = ReasoningParser("arc_hunyuan_video_v2")
        self.assertIsInstance(p_arc2.detector, ArcHunyuanVideoV2Detector)
        r2, n2 = p_arc2.parse_non_stream("<think>v</think><answer>ans</answer>")
        self.assertEqual(r2, "v")
        self.assertEqual(n2, "ans")

    def test_get_think_end_token_ids_unit(self):
        class _Tok:
            def __init__(self, vocab):
                self._vocab = vocab

            def get_vocab(self):
                return self._vocab

            def encode(self, text, add_special_tokens=False):
                if text in self._vocab:
                    return [self._vocab[text]]
                return [101, 102]

        self.assertEqual(ReasoningParser("qwen3").detector.get_think_end_token_ids(_Tok({"</think>": 42})), [42])
        hy_tok = _Tok({"<think:opensource>": 1, "</think:opensource>": 2})
        self.assertEqual(
            ReasoningParser("hunyuan", tokenizer=hy_tok).detector.get_think_end_token_ids(hy_tok),
            [2],
        )
        self.assertEqual(
            ReasoningParser("kimi").detector.get_think_end_token_ids(_Tok({"◁/think▷": 77})),
            [77],
        )
        self.assertEqual(
            ReasoningParser("arc_hunyuan_video_v1.1").detector.get_think_end_token_ids(_Tok({"</think>": 99})),
            [],
        )
        self.assertEqual(
            ReasoningParser("arc_hunyuan_video_v2").detector.get_think_end_token_ids(_Tok({"</think>": 99})),
            [99],
        )


if __name__ == "__main__":
    unittest.main()
