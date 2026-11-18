# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""Output parsers for Chat Completions v2: decoded text deltas -> ``ParserEvent``.

One class per output format, independent of how the prompt is rendered
(``openaiapi.encodings`` picks a parser per request).
"""

from .abstract_output_parser import PARSER_METRICS, BaseOutputParser, ParserEvent, ParserEventType
from .base_format_output_parser import BaseFormatOutputParser
from .deepseek_dsml_output_parser import DeepSeekV4OutputParser, DeepSeekV32OutputParser, DeepSeekV41OutputParser
from .hermes_output_parser import HermesOutputParser
from .json_tool_parser import JsonToolParser
from .output_parser import OutputParser

__all__ = [
    "PARSER_METRICS", "BaseOutputParser", "ParserEvent", "ParserEventType", "OutputParser",
    "BaseFormatOutputParser", "DeepSeekV32OutputParser", "DeepSeekV4OutputParser", "DeepSeekV41OutputParser",
    "HermesOutputParser", "JsonToolParser",
]
