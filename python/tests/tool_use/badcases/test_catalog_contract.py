# Copyright 2026 Tencent Inc.  All rights reserved.

"""线上历史 Badcase 资产目录 (Catalog) 完整性与字段规范单测。

确保脱敏后的线上样本快照库结构完备、字段取值规范、未发生静默漂移。
"""

from .cases import (
    BAD_CASES,
    BAD_CASES_BY_ID,
    ONLINE_RESPONSE_CHECKS,
    SOURCE_CASE_COUNT,
    SOURCE_COMMIT,
)


def test_badcase_snapshot_is_complete_and_unique():
    """【测试场景】：Badcase 资产库来源版本与唯一性校验。

    【背景与目的】：
    确保测试引用的脱敏数据集固定锁定在经过评审与合规脱敏的指定 Git 提交节点上，
    且包含的 53 个历史 Case 编号全局唯一，无重复、无遗漏。
    """
    assert SOURCE_COMMIT == "dd248409b619863abe2b7606235fa49f1faeb8af"
    assert len(BAD_CASES) == SOURCE_CASE_COUNT == 53
    assert len(BAD_CASES_BY_ID) == SOURCE_CASE_COUNT


def test_every_catalog_check_retains_its_online_oracle():
    """【测试场景】：校验类型集合全覆盖与协议检查底线校验。

    【背景与目的】：
    确保快照库涵盖了线上定义的所有检查类型集合，且每一个历史 Badcase 都必须包含协议结构合法性检查（protocol）。
    """
    observed_checks = {
        check for case in BAD_CASES for check in case.checks
    }

    assert observed_checks == ONLINE_RESPONSE_CHECKS
    assert all("protocol" in case.checks for case in BAD_CASES)


def test_snapshot_fields_use_known_contract_values():
    """【测试场景】：快照条目元数据字段枚举值规范性。

    【背景与目的】：
    校验所有快照项的字段取值严格落在预定义的枚举范围内：
    1. 角色 roles 仅限 S(System), U(User), A(Assistant), T(Tool)；
    2. stream_policy 仅限 both, stream_only, as_recorded；
    3. tool_choice 仅限 omitted, none, auto, required, named；
    4. max_tokens 字段名仅限 max_tokens 或 max_completion_tokens。
    """
    for case in BAD_CASES:
        assert case.roles
        assert set(case.roles) <= set("SUAT")
        assert case.stream_policy in {"both", "stream_only", "as_recorded"}
        assert case.tool_choice in {"omitted", "none", "auto", "required", "named"}
        assert case.max_tokens_field in {"max_tokens", "max_completion_tokens"}
        assert case.missing_descriptions <= case.tool_count
