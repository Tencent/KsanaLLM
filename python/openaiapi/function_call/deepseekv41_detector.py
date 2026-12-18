from typing import Any, List, Optional, Union

from openaiapi._xgrammar import StructuralTag
from openaiapi._xgrammar.structural_tag import (
    JSONSchemaFormat,
    OrFormat,
    SequenceFormat,
)

from openaiapi.function_call.deepseekv32_detector import DeepSeekV32Detector
from openaiapi.openai_protocol import Tool


class DeepSeekV41Detector(DeepSeekV32Detector):
    """DeepSeek V4.1 DSML detector.

    The leading space in each tag name below is intentional, not a typo.
    """

    tool_calls_block_name = " calls"
    invoke_tag_name = " invoke"
    parameter_tag_name = " parameter"

    def get_structural_tag_name(self) -> Optional[str]:
        return "deepseek_v4_1"

    def get_auto_json_or_tool_structural_tag(
        self,
        tools: Union[List[Tool], None] = None,
        answer_schema: Optional[Any] = None,
        thinking_mode: bool = False,
        parallel_tool_calls: bool = True,
    ) -> Optional[StructuralTag]:
        """Build a joint ``OR(native tool calls, json_schema answer)`` structural
        tag for ``tool_choice="auto"`` paired with JSON ``response_format``.

        When ``thinking_mode=True``, keeps the thinking span outside the OR so
        reasoning may precede either native DSML calls or a JSON answer.
        """
        if (
            not tools
            or answer_schema is None
            or OrFormat is None
            or SequenceFormat is None
            or JSONSchemaFormat is None
        ):
            return None

        required_tag = self.get_structural_tag(
            tools=tools,
            tool_choice="required",
            thinking_mode=thinking_mode,
            parallel_tool_calls=parallel_tool_calls,
        )
        if required_tag is None:
            return None

        answer_format = JSONSchemaFormat(json_schema=answer_schema)
        if thinking_mode:
            if (
                not isinstance(required_tag.format, SequenceFormat)
                or len(required_tag.format.elements) != 2
            ):
                return None
            think_format, tool_format = required_tag.format.elements
            joint_format = SequenceFormat(
                elements=[
                    think_format,
                    OrFormat(elements=[tool_format, answer_format]),
                ]
            )
        else:
            joint_format = OrFormat(elements=[required_tag.format, answer_format])

        return StructuralTag(format=joint_format)
