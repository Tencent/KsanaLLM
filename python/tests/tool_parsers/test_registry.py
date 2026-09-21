# Copyright 2026 Tencent Inc.  All rights reserved.

import importlib
import pkgutil

from openaiapi.tool_parsers import ToolParserManager


def _configured_parser_names() -> list[str]:
    package = importlib.import_module(__package__)
    parser_names = []
    for module_info in pkgutil.iter_modules(package.__path__):
        if not (
            module_info.name.startswith("test_")
            and module_info.name.endswith("_tool_parser")
        ):
            continue
        module = importlib.import_module(f"{__package__}.{module_info.name}")
        parser_names.append(module.CONFIG.parser_name)
    return parser_names


def test_every_registered_tool_parser_has_a_dedicated_test_module():
    """【测试场景】：Tool Parser 注册表与单元测试用例的一对一完整覆盖校验。

    【背景与目的】：
    遍历 tool_parsers 测试包下所有 `test_*_tool_parser.py` 模块，收集其声明的 `CONFIG.parser_name`，
    验证：
    1. 不存在重复声明同名 parser 的测试模块（名称集合唯一）；
    2. 系统在 `ToolParserManager.tool_parsers` 中注册的每一个 Tool Parser，
       都在测试目录下拥有对应的专用单测模块，防止新增工具解析器漏测。
    """
    parser_names = _configured_parser_names()

    assert len(parser_names) == len(set(parser_names))
    assert set(parser_names) == set(ToolParserManager.tool_parsers)
