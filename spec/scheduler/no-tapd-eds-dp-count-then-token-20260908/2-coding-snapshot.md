## Summary Card【必读】
- 改动范围（implementation_scope）：仅 `BasicWorkloadBalancer::AddInferRequests`（`basic_workload_balancer.cpp`）+ `basic_workload_balancer_test.cpp`。头文件公开接口未改。
- 调用链摘要（call_chain_summary）：`EventDrivenScheduleProcessor::OnEventAddRequest` → `AddInferRequests` 写 `attn_dp_group_id`（不重排 `requests`）→ `PpBatchDistributor::DistributeRequests`。配额/准入路径未改。
- 兼容风险（compat_risks）：无配置开关、无数据格式变更。回退为还原 `AddInferRequests` 与配套单测。进组与 `GetDpSchedulingOrderAndQuota` 共用 `next_dp_idx_`，负载打平时配额 RR 起点可能变；既有 T07 quota 段负载互异不受影响。
- 测试前置（test_prep）：进程内 gtest `basic_workload_balancer_test`，不依赖 GPU。需 CMake 构建树。
- 需回源（needs_reread）：`1-change-plan.md §B` 施工清单、`§E` 测试映射、`0-clarification.md` I3/F3（条数硬约束）。

## Verification Handoff【必填】
- 本地自检能力：**无编译条件，未验证**。编码环境仓库根无 CMake `build/`，未编译、未跑 gtest。容器侧必须重新权威编译后再跑单测。不得将本字段理解为已通过。
- 增量单测范围（unit_test_targets）：
  - `basic_workload_balancer_test`
- 覆盖缺口对照（change-plan §E 逐条）：
  - E1/T01 `SingleDpBatchAssembleRespectsBatchLimits` → **已覆盖**（保持）
  - E2/T02 `MultiDpEqualLengthSplitAcrossGroups` → **已覆盖**（新增）
  - E3/T03 `MultiDpMixedLengthPrefersLongerFirstAcrossGroups` → **已覆盖**（新增）
  - E4/T04 `MultiDpCountImbalanceIgnoresTokenWhenCountsDiffer` → **已覆盖**（新增）
  - E5/T05 `MultiDpTiedCountPicksMinInflightTokens` → **已覆盖**（新增）
  - E6/T06 `MultiDpNonPositiveRemainingTokensCountAsOne` → **已覆盖**（新增；`go_only` review FIX-1 后重写：≤0 请求改放 DP1 在途、条数 1:1 打平由 token 次级键决断，断言 `attn_dp_group_id == 1u`。原 `EXPECT_NE` 版本对钳位逻辑无判别力）
  - E7/T07 `MultiDpAssignAndQuotaFollowLoadBalance` 进组期望改为 `1,2,1,0`，quota 断言保持 → **已覆盖**（修改）
  - E8 入参顺序不变 → **已覆盖**（并入 T03：`incoming[0]->req_id` 仍为短请求）
- 是否需要集成测试：**否**
- 已知不确定项（供容器侧失败归因参考）：
  - `RemainingTokens` 在 `forwarding_tokens` 非空时用 size−cached；若某测试 fixture 未按生产路径 `ResetPrefillingTokens`、却留下空 `forwarding_tokens` 与非零 cached → **可能导致测试失败**（T06 已覆盖 ≤0 记 1）。
  - 实现未提交，`produced_by_commit` 为交接时 HEAD；容器须带上工作区这两个 cpp 文件，否则 **可能编译通过但测到旧行为**。
