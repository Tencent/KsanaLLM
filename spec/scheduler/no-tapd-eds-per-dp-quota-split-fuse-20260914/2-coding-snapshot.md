## Summary Card【必读】
- 改动范围（implementation_scope）：Phase A token 豁免保留。Phase B 对齐 Batch `step_batch_size`：`prefilling_reqs` 续块种进 `PlanningBatch.slot_occupancy_num`，`IsRequestAcceptable` 增读该计数的拒绝分支，`consume_slot` 由 backend 在 `AllocateRequestBlocks` **之前**求值后传入 `AddRunningReq`，`RemoveRunningReq` 对称回退。文件：`event_driven_state.h`、`basic_workload_balancer.cpp`、`continuous_batching_backend.cpp`、`basic_workload_balancer_test.cpp`、`workload_balancer_interface.h`（token 注释）。**未改** balancer 构造、`inference_engine.cpp`、backend 头文件、Batch、池 Init、retire Free。
- 调用链摘要（call_chain_summary）：`Schedule()` 在 `GetRunningReqNum()==0` 时扫 row×dp 的 `prefilling_reqs`，`kContext && !kv.empty()` 计入 `slot_occupancy_num`（播种后该值是**总占用**，不是续块数）。`IsRequestAcceptable`：先 GPU 人数门，再槽名额门（非 holder 且 `slot_occupancy_num >= max_batch_size_` 则拒）。backend decode/prefill 各在 alloc 前取 `consume_slot = !IsEdsSplitFuseSlotHolder(*req)`，`AddRunningReq` 仅在 `consume_slot` 时 `++`。Token：`per_dp<=limit` 才走 per-DP。
- 兼容风险（compat_risks）：无新配置。`PlanningBatch::AddRunningReq` 新增第三参（默认 `true`，故障安全方向），`DpBatch::req_id_to_contribution` 值类型由 `std::pair` 改为 `ReqContribution` 结构体——该 map 仅在 `event_driven_state.h` 内部使用，无外部读点。回退为还原上述五文件。pp>1 不另做跨 PlanningBatch 槽账（现场 8/8 为 pp=1）。
- 测试前置（test_prep）：gtest `basic_workload_balancer_test`，不依赖 GPU。C++17（`CXX_STD=17`，`ReqContribution` 的聚合初始化依赖之）。
- 需回源（needs_reread）：`1-change-plan.md §B`（r3 已含 consume_slot 时点约定）、`§E` E1–E8 + S1/S1b/S2/S3/S3b/S4/S4b/S4c/S5/S6。

## Verification Handoff【必填】
- 本地自检能力：**无编译条件，未验证**。Darwin，无 nvcc / CMake `build/`；`loguru.hpp` 由 CMake 配置时拉取，本地不存在，连 `g++ -fsyntax-only` 都跑不通（已实测）。未编译、未跑 gtest（F4）。容器侧必须自己重新编译后再跑单测。
- 增量单测范围（unit_test_targets）：
  - `basic_workload_balancer_test`
- 覆盖缺口对照（change-plan §E 逐条）：
  - E1–E8 token 豁免 / 回归 → **已覆盖**（既有用例保留）
  - S1 名额=2、decode 拒 → **已覆盖**（`DecodeRejectedWhenSlotOccupancyFull`）
  - S1b 名额=2、新 prefill 拒 → **已覆盖**（`NewPrefillRejectedWhenSlotOccupancyFull`）
  - S2 续块接受且名额不变 → **已覆盖**（`SplitFuseContinuationSkipsSlotOccupancy`）
  - S3 首块 kv 空，add 后名额==1 → **已覆盖**（`FirstPrefillChunkConsumesSlotOccupancy`）
  - S3b alloc 后就地判定会误判，`consume_slot` 仍须 +1 → **已覆盖**（`NewPrefillStillConsumesSlotAfterBlocksAllocated`）
  - S4 GPU 满仍拒 holder → **已覆盖**（`SplitFuseHolderStillRejectedWhenGpuBatchFull`）
  - S4b 两 decode 填满名额，第三个拒 → **已覆盖**（`DecodeFillsSlotOccupancyThenRejectsThird`）
  - S4c `RemoveRunningReq` 回退名额且不误减播种量 → **已覆盖**（`RemoveRunningReqReleasesSlotOccupancy`）
  - S5 kContext+kv 为 holder；decode+kv 不是 → **已覆盖**（`SlotHolderIsPrefillWithKvNotDecode`）
  - S6 2 进 1 拒 → **已覆盖**（`SingleDpBatchAssembleRespectsBatchLimits`）
- 是否需要集成测试：**否**。8/8 是**合入放行条件**但不挡 verify，verify `integration: not_run`。
- 已知不确定项：
  - **工作区未提交**。`produced_by_commit` 是 HEAD `aea192943baa91116495d3ae5d3de66b2c31e227`。容器必须带工作区 diff，否则测到旧行为。
  - 脏文件：`event_driven_state.h`、`basic_workload_balancer.cpp`、`basic_workload_balancer_test.cpp`、`workload_balancer_interface.h`、`continuous_batching_backend.cpp`。
  - **部署侧须整树同步这 5 个文件。** 16:45 那次崩溃的二进制是部分同步的树：`event_driven_state.h` / `continuous_batching_backend.cpp` 已有计数器与播种，`basic_workload_balancer.cpp` 仍是只带 Phase A 配额的旧版（**槽门缺失**），单测更新还留在未跟踪的 `.cpp.0` 里。只同步一半 = 记账无门 = 零效果。
  - hook（pd_v2 / global cache async）已分配 KV 的首块会被当成续块（与 Batch 相同），少计一个名额。现场非 pd_v2。**不导致本次 unit 失败**。
  - 本步口径不覆盖「上一步已 Alloc、本步因 inflight 未被调度」的存活 decode（与 Batch 同构，见 `1-change-plan.md §G`）。由 8/8 压测兜底。**不导致本次 unit 失败**。
  - `GetRunningReqNum()==0` 才种子：同批已有人时不重种。pp>1 各 PlanningBatch 各自种子，偏保守；现场 pp=1。**不导致本次 unit 失败**。

## 修复历史
- revision 2：按旧 §B 做了独立 `slot_budget_used` + `max_batch*pp` + balancer 第五参。用户指出过大。
- revision 3：按用户反馈收窄为 Batch 同构（种续块 + 续块不 Increase）。
- revision 4（本次）：人工评审 + 服务器 16:45:13 第三次复现 `free_slot pool exhausted (in-flight=128)` 暴露 **P0**——`AddRunningReq` 就地判定 holder，而两条生产调用点都在 `AllocateRequestBlocks` 之后，新 prefill 已带 KV 被误判成续块，不占名额，槽门被静默架空。修复：`consume_slot` 参数化并在 alloc 前求值；顺带补 `RemoveRunningReq` 回退、字段更名 `slot_occupancy_num`、skip 日志加 `slot_occupancy_num`、新增 S1b/S3b/S4b/S4c。无 `3-verify-report.md`。旧 revision 1 在 `revisions/2-coding-snapshot-r1-20260915-1546.md`。
