import inspect
import logging
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Type, Union

from openaiapi.environ import ToolStrictLevel, envs
from openaiapi.function_call.base_format_detector import BaseFormatDetector
from openaiapi.function_call.core_types import ToolCallItem
from openaiapi.function_call.deepseekv3_detector import DeepSeekV3Detector
from openaiapi.function_call.deepseekv31_detector import DeepSeekV31Detector
from openaiapi.function_call.deepseekv32_detector import DeepSeekV32Detector
from openaiapi.function_call.deepseekv4_detector import DeepSeekV4Detector
from openaiapi.function_call.deepseekv41_detector import DeepSeekV41Detector
from openaiapi.function_call.glm4_moe_detector import (
    Glm4MoeDetector,
    GlmSpecialTokenConfig,
    generate_glm_grammar,
)
from openaiapi.function_call.glm47_moe_detector import Glm47MoeDetector
from openaiapi.function_call.hermes_detector import HermesDetector
from openaiapi.function_call.hunyuan_detector import HunyuanDetector
from openaiapi.function_call.kimik2_detector import KimiK2Detector
from openaiapi.function_call.kimik3_detector import KimiK3Detector
from openaiapi.function_call.parser_names import resolve_tool_call_parser_name
from openaiapi.function_call.qwen3_coder_detector import Qwen3CoderDetector
from openaiapi.function_call.qwen25_detector import Qwen25Detector
from openaiapi.function_call.utils import (
    _get_tool_schema_defs,
    get_json_schema_constraint,
)
from openaiapi.openai_protocol import (
    LegacyStructuralTagResponseFormat,
    StructuralTagResponseFormat,
    StructuresResponseFormat,
    Tool,
    ToolCallConstraint,
    ToolChoice,
)

logger = logging.getLogger(__name__)


def _response_format_type(response_format: Any) -> Optional[str]:
    if response_format is None:
        return None
    if isinstance(response_format, dict):
        return response_format.get("type")
    return getattr(response_format, "type", None)


def _extract_json_response_schema(response_format: Any) -> Optional[Any]:
    """Extract the JSON schema from ``json_object`` or ``json_schema`` response formats."""
    rf_type = _response_format_type(response_format)
    if rf_type == "json_object":
        return {"type": "object"}
    if rf_type == "json_schema":
        json_schema = (
            response_format.get("json_schema")
            if isinstance(response_format, dict)
            else getattr(response_format, "json_schema", None)
        )
        if json_schema is None:
            return None
        if isinstance(json_schema, dict):
            return json_schema.get("schema", json_schema.get("schema_"))
        return getattr(json_schema, "schema_", getattr(json_schema, "schema", None))
    return None


class FunctionCallParser:
    """
    Parser for function/tool calls in model outputs.

    This class handles both streaming and non-streaming parsing of function calls using a detector.
    In streaming scenarios, each time new_text is received, it calls detector.parse_streaming_increment
    and returns the resulting normal_text and calls to the upper layer (or SSE).
    """

    ToolCallParserEnum: Dict[str, Type[BaseFormatDetector]] = {
        "deepseekv3": DeepSeekV3Detector,
        "deepseekv31": DeepSeekV31Detector,
        "deepseekv32": DeepSeekV32Detector,
        "deepseekv4": DeepSeekV4Detector,
        "deepseekv41": DeepSeekV41Detector,
        "glm": Glm4MoeDetector,
        "glm45": Glm4MoeDetector,
        "glm47": Glm47MoeDetector,
        "hermes": HermesDetector,
        "hunyuan": HunyuanDetector,
        "kimi_k2": KimiK2Detector,
        "kimi_k3": KimiK3Detector,
        "qwen": Qwen25Detector,
        "qwen25": Qwen25Detector,
        "qwen3_coder": Qwen3CoderDetector,
    }

    def __init__(
        self,
        tools: List[Tool],
        tool_call_parser: str,
        tokenizer=None,
        tool_choice=None,
    ):
        self.tools = tools
        self.tool_strict_level = envs.KSANA_TOOL_STRICT_LEVEL.get()
        resolved_parser = resolve_tool_call_parser_name(tool_call_parser)
        detector_class = self.ToolCallParserEnum.get(resolved_parser)
        if detector_class:
            kwargs = {}
            if tokenizer is not None:
                sig = inspect.signature(detector_class)
                if "tokenizer" in sig.parameters:
                    kwargs["tokenizer"] = tokenizer
            detector = detector_class(**kwargs)
        else:
            raise ValueError(f"Unsupported tool_call_parser: {tool_call_parser}")

        if isinstance(detector, Glm47MoeDetector):
            detector.use_full_assistant_constraint = not any(
                tool.function.strict for tool in tools
            )
        if isinstance(tool_choice, dict):
            tool_choice = ToolChoice(function={"name": tool_choice["name"]})
        self._required_tool_parser = detector.get_required_tool_parser(tool_choice)
        self.detector = self._required_tool_parser or detector

    def owns_tool_format(self) -> bool:
        return (
            self._required_tool_parser is not None
            or self.detector.supports_structural_tag()
            or self.detector.parses_required_natively()
        )

    def has_tool_call(self, text: str) -> bool:
        """
        Check if the given text contains a tool call in the format supported by this parser.
        This delegates to the detector's implementation.

        Args:
            text: The text to check for tool calls

        Returns:
            True if the text contains a tool call, False otherwise
        """
        if not self.tools and not self.detector.parses_without_tools():
            return False
        return self.detector.has_tool_call(text)

    def parse_non_stream(
        self, full_text: str, *, preserve_incomplete: bool = False
    ) -> Tuple[str, list[ToolCallItem]]:
        """
        One-time parsing of the full text to extract tool calls.

        Args:
            full_text: The complete text to parse

        Returns:
            A tuple containing:
            - The remaining text after parsing that was not consumed by the detector (can be treated as normal text)
            - A list of tool calls parsed from the text
        """
        del preserve_incomplete
        if not self.tools and not self.detector.parses_without_tools():
            return full_text, []
        has_tool_call = self.detector.has_tool_call(full_text)
        parsed_result = self.detector.detect_and_parse(full_text, self.tools)
        tool_call_list = parsed_result.calls
        if tool_call_list or has_tool_call:
            return parsed_result.normal_text, tool_call_list
        else:
            return full_text, []

    def parse_stream_segments(
        self, chunk_text: str
    ) -> list[Tuple[str, list[ToolCallItem]]]:
        """Parse a streamed chunk into (normal_text, calls) segments.

        Each segment is sent text first, then calls; the segments are in
        generation order.
        """
        if not self.tools and not self.detector.parses_without_tools():
            return [(chunk_text, [])]
        return [
            (result.normal_text, result.calls)
            for result in self.detector.parse_streaming_segments(chunk_text, self.tools)
        ]

    def parse_stream_chunk(self, chunk_text: str) -> Tuple[str, list[ToolCallItem]]:
        """
        Streaming incremental parsing of chunks of text as they arrive.

        Args:
            chunk_text: The new chunk of text to parse

        Returns:
            A tuple containing:
            - The normal text that should be displayed to the user
            - A list of tool calls parsed from the chunk
        """
        if not self.tools and not self.detector.parses_without_tools():
            return chunk_text, []
        final_normal_text = ""
        final_calls = []

        sp_result = self.detector.parse_streaming_increment(chunk_text, self.tools)
        if sp_result.normal_text:
            final_normal_text = sp_result.normal_text
        if sp_result.calls:
            final_calls.extend(sp_result.calls)
            final_normal_text = sp_result.normal_text

        return final_normal_text, final_calls

    def parse_stream_end(self) -> Tuple[str, list[ToolCallItem]]:
        """Flush detector state once the stream ends.

        Text a detector held back waiting for a marker (which can no longer
        arrive) is released as normal text; see BaseFormatDetector.finish().
        """
        if not self.tools and not self.detector.parses_without_tools():
            return "", []
        sp_result = self.detector.finish(self.tools)
        return sp_result.normal_text, sp_result.calls

    def get_legacy_structural_tag(
        self, at_least_one: bool = False
    ) -> StructuralTagResponseFormat:
        """
        Generate a structural tag response format for all available tools.

        This creates the necessary structural tags that guide the model's output format.

        Args:
            at_least_one: If True, the grammar forces at least one tool call
                (no free text allowed). Used for required/named tool_choice.

        Raises:
            ValueError: If tools have conflicting $defs schemas.
        """
        # Validate $defs consistency before building structural tags
        _get_tool_schema_defs(self.tools)

        tool_structures: List[StructuresResponseFormat] = list()
        tool_trigger_set: Set[str] = set()

        get_structure_info = self.detector.structure_info()
        for tool in self.tools:
            function = tool.function
            name = function.name
            assert name is not None
            info = get_structure_info(name)

            # accept all if not strict, otherwise only accept the schema
            is_strict = (
                function.strict or self.tool_strict_level >= ToolStrictLevel.PARAMETER
            )
            schema = function.parameters if is_strict else {}

            tool_structures.append(
                StructuresResponseFormat(
                    begin=info.begin,
                    schema=schema or {},  # type: ignore
                    end=info.end,
                )
            )
            tool_trigger_set.add(info.trigger)

        return LegacyStructuralTagResponseFormat(
            type="structural_tag",
            structures=tool_structures,
            triggers=list(tool_trigger_set),
            at_least_one=at_least_one,
        )

    def structural_tag_tools(self) -> List[Tool]:
        """The tools as structural tags constrain them: all strict at the
        PARAMETER strict level."""
        if self.tool_strict_level < ToolStrictLevel.PARAMETER or not self.tools:
            return self.tools
        return [
            tool.model_copy(
                update={"function": tool.function.model_copy(update={"strict": True})}
            )
            for tool in self.tools
        ]

    def get_structure_constraint(
        self,
        tool_choice: Union[ToolChoice, Literal["auto", "required"]],
        parallel_tool_calls: bool = True,
        thinking_mode: bool = False,
        response_format: Optional[Any] = None,
    ) -> Optional[ToolCallConstraint]:
        """
        Returns the appropriate structure constraint for tool calls based on the tool_choice.
        The constraint is used to guide the model's output format.

        Args:
            tool_choice: The tool choice setting from the request
            parallel_tool_calls: Whether multiple tool calls are permitted
            thinking_mode: Whether the structural tag includes the reasoning prefix
            response_format: Optional response_format for deciding auto + JSON precedence
                or joint OR(tool calls, JSON answer) grammars (DeepSeek V4.1).

        Returns:
            A tuple of (constraint_type, constraint_value) to be added to sampling parameters,
            or None if no constraint applies.
        """
        is_required = tool_choice == "required" or isinstance(tool_choice, ToolChoice)
        should_constrain_auto = tool_choice == "auto" and (
            any(tool.function.strict for tool in self.tools)
            or self.tool_strict_level >= ToolStrictLevel.FUNCTION
            or not parallel_tool_calls
        )
        structural_tag_tools = self.structural_tag_tools()

        try:
            rf_type = _response_format_type(response_format)
            if tool_choice == "auto" and rf_type is not None and rf_type != "text":
                answer_schema = _extract_json_response_schema(response_format)
                if answer_schema is not None:
                    joint_tag = self.detector.get_auto_json_or_tool_structural_tag(
                        tools=structural_tag_tools,
                        answer_schema=answer_schema,
                        thinking_mode=thinking_mode,
                        parallel_tool_calls=parallel_tool_calls,
                    )
                    if joint_tag is not None:
                        return ("structural_tag", joint_tag)
                return None

            if (
                isinstance(self.detector, Glm47MoeDetector)
                and self.detector.parses_required_natively()
            ):
                functions = (
                    [
                        tool.function
                        for tool in self.tools
                        if not isinstance(tool_choice, ToolChoice)
                        or tool.function.name == tool_choice.function.name
                    ]
                    if self.tools and tool_choice != "none"
                    else None
                )
                return (
                    "full_assistant_ebnf",
                    generate_glm_grammar(
                        enable_thinking=thinking_mode,
                        functions=functions,
                        special_tokens=GlmSpecialTokenConfig(),
                        chat_template_version="glm47",
                        accommodate_chat_template=True,
                        allow_multiple_assistant_turns=False,
                        required=is_required,
                        parallel_tool_calls=parallel_tool_calls,
                    ),
                )

            # Highest priority: model-native structural_tag when available.
            if tool_choice == "auto" and not should_constrain_auto:
                structural_tag = self.detector.get_auto_tool_call_structural_tag(
                    tools=self.tools,
                    thinking_mode=thinking_mode,
                    parallel_tool_calls=parallel_tool_calls,
                )
                if structural_tag is not None:
                    return ("structural_tag", structural_tag)

            if is_required or should_constrain_auto:
                structural_tag = self.detector.get_structural_tag(
                    tools=structural_tag_tools,
                    thinking_mode=thinking_mode,
                    tool_choice=tool_choice,
                    parallel_tool_calls=parallel_tool_calls,
                )
                if structural_tag is not None:
                    return ("structural_tag", structural_tag)

                # Fallback to legacy structural tag if model-native tag is not supported.
                if self.detector.supports_structural_tag():
                    tag = self.get_legacy_structural_tag(at_least_one=is_required)
                    return ("structural_tag", tag)

            if (
                tool_choice == "required" or isinstance(tool_choice, ToolChoice)
            ) and not self.detector.parses_required_natively():
                required_parser = self.detector.get_required_tool_parser(tool_choice)
                if required_parser is not None:
                    return (
                        "json_schema",
                        required_parser.get_json_schema_constraint(
                            self.tools, tool_choice, parallel_tool_calls
                        ),
                    )
                json_schema = get_json_schema_constraint(
                    self.tools, tool_choice, parallel_tool_calls=parallel_tool_calls
                )
                return ("json_schema", json_schema)
        except Exception as e:  # pylint: disable=broad-except
            logger.error(f"Error getting structure constraint: {e}")
            return None
