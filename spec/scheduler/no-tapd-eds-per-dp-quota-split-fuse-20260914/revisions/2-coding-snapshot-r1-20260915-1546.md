## Summary Card【必读】
- 改动范围（implementation_scope）：`BasicWorkloadBalancer::IsRequestAcceptable` 函数体；`workload_balancer_interface.h` 注释；`basic_workload_balancer_test.cpp`。头文件签名未改，`GetDpSchedulingOrderAndQuota` / `AddInferRequests` / Batch / ModelPerf / backend 未改。
- 调用链摘要（call_chain_summary）：`ContinuousBatchingBackend::ProcessPrefillingQueue` 传入 `req_step_token_num` 作为 `per_dp_step_token_num` → `IsRequestAcceptable`：本条 ≤ 限额才走 per-DP 挤份额；本条 > 限额则只查全局 `max_step_token_num`。decode 调用点 `per_dp` 很小，仍走挤份额分支。
- 兼容风险（compat_risks）：无新配置、无数据格式变更。回退为还原上述三文件。先扫先得：decode 更轻的 DP 先吃满配 chunk，不保证两 DP 轮流出 8k。
- 测试前置（test_prep）：进程内 gtest `basic_workload_balancer_test`，不依赖 GPU。需 CMake 构建树。
- 需回源（needs_reread）：`1-change-plan.md §B` 施工清单、`§E` E1–E8。

## Verification Handoff【必填】
- 本地自检能力：**无编译条件，未验证**。编码环境仓库根无 CMake `build/`，未编译、未跑 gtest。容器侧必须重新权威编译后再跑单测。不得将本字段理解为已通过。
- 增量单测范围（unit_test_targets）：
  - `basic_workload_balancer_test`
- 覆盖缺口对照（change-plan §E 逐条）：
  - E1 空 DP 9000 仍接受 → **已覆盖**（`SingleRequestExemptFromPerDpQuotaWhenDpEmpty` 空段保持）
  - E2 非空 DP + 9000 改为接受 → **已覆盖**（该用例 busy 段 `EXPECT_TRUE`）
  - E3 330+8192 在 12288/6144 下接受 → **已覆盖**（`OversizedChunkAdmittedOnBusyDpUntilGlobalBudgetExhausted`）
  - E4 同 DP 第二条 8192 全局拒 → **已覆盖**（同上用例后半）
  - E5 先扫先得、另一 DP 8192 全局拒 → **已覆盖**（`OversizedChunkFirstScanWinsAcrossDp`）
  - E6 4000+3000 仍 per-DP 拒 → **已覆盖**（`ShortRequestStillRejectedByPerDpPackingQuota`）
  - E7 全局配额既有用例 → **已覆盖**（保持 `MultiDpRejectWhenGlobalPlanningBatchQuotaExceeded`）
  - E8 dp=1 与配额顺序 → **已覆盖**（既有两用例未改）
- 是否需要集成测试：**否**
- 已知不确定项（供容器侧失败归因参考）：
  - 实现未提交，`produced_by_commit` 为交接时 HEAD；容器须带上工作区改动的 cpp/h，否则 **可能编译通过但测到旧行为**。
  - 单测用 `CreateInferRequest` 的 `planning_query_len` 充当 occupant 步 token；与生产 decode `GetPlanningQueryLen()` 单位一致，但 fixture 未设 `infer_stage=kDecode` → **不应导致失败**（准入只看计数，不看 stage）。
