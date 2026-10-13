## Summary Card【必读】
- 改动范围（implementation_scope）：完成 P/D 独立 attention-TP、Prefill intake topology校验、资源驱动的 replica fan-out、active-source barrier、FA/SWA/c128/c4/c4-indexer 独立传输、ADP值域校验及增量测试。
- 调用链摘要（call_chain_summary）：`MooncakeEngineConnector::BuildPrefillRequest` → `PdV2PrefillEndpoint::OnIncoming` → EDS/`ScheduleOutputParser` → `PdV2KvDispatcher::BuildDispatchPlans`/`DispatchChunkEnd` → `PdV2KvBarrier` → `PdV2PrefillCompletion`。
- 兼容风险（compat_risks）：不再依赖模型类型；FA-only保持 direct-rank，有 SWA block或任一 compressor-state target时使用组内 replica路由。wire字段不变，公共类型通过 `PdV2AuxTransferSubmit` 别名保留旧 ABI实体。
- 测试前置（test_prep）：Linux C++17/CUDA构建环境；fake Mooncake单测不要求真实 RDMA；端到端需多卡、EDS、PDv2、Mooncake/RDMA。
- 需回源（needs_reread）：多卡数值等价失败时回读 `1-change-plan.md` §G.3；SWA失败回读 FA-global-offset约束。

## 实现摘要
- 移除 endpoint/dispatcher 的 `use_dsv4_attn` 依赖和新增 DSV4 命名，按请求实际辅助资源决定路由。
- SWA与 compressor state共用 `swa_kv_block_ids` 非空闸门：无 SWA时不查询 state pool；有 SWA时再逐类探测 c128/c4/c4-indexer。
- `inflight_resource_mgr` 仅在请求实际携带 state target时解析/hold request-scoped slot；FA/SWA-only不进入 state hold。
- Intake统一校验 target rank、FA、SWA和每类 state的 base/stride/slot；允许单独启用任一 state pool。
- 有 SWA/state需求时 barrier期望数为 `min(p_attn_tp,d_attn_tp)`；FA-only保持 direct-rank与既有 D<=P约束。
- Dispatcher按 `req->attn_dp_group_id` 限定 P DP组，以 `d_rank % p_attn_tp`分配组内 owner；一个 source可服务多个 target。
- SWA按 FA全局 offset精确配对；每个 requested state要求 source length严格等于 target stride。
- 映射、pool、slot、stride和提交异常统一汇总为 `dispatch_failed`；空写仍上报 barrier。
- `attn_data_para_size` 限制为 `1` 或正偶数。

## Verification Handoff【必填，本项目新增】
- 本地自检能力：部分自检；已执行 `git diff --check` 和核心文件括号结构检查。编码机 macOS 无项目 Linux/CUDA 构建目录，未编译、未运行单测；编译+单测由远端 GPU 开发机（mnet-server，SM=90a，`WITH_TESTING=ON`，`DISABLE_GENERATE_TRITON_KERNEL=1`）执行，结果见 `3-verify-report.md`。
- 增量单测范围（unit_test_targets）：
  - `pd_v2_engine_connector_fake_test`
  - `pd_v2_kv_dispatcher_routing_test`
  - `pd_v2_prefill_endpoint_test`
  - `pd_v2_split_fuse_transfer_fake_test`
  - `pd_v2_kv_dispatcher_epoch_test`
  - `pd_v2_prefill_completion_test`
  - `pd_v2_transfer_hold_test`
  - `pd_v2_wire_test`
  - `schedule_output_test`
  - `schedule_config_parser_test`
  - `pd_v2_multi_scheduler_test`
  - 注：`pd_v2_kv_dispatcher_split_fuse_fake_test` / `prefill_request_wire_test` 是**源文件名**而非 CMake target 名（真实 target 为 `pd_v2_split_fuse_transfer_fake_test` / `pd_v2_wire_test`）；按源文件名填会让 `make` 在不存在的目标上硬失败并中断后续目标。`pd_v2_transfer_hold_test` 与 `pd_v2_multi_scheduler_test` 为后补登记。
- 覆盖缺口对照：
  - T01：`schedule_config_parser_test` 新增 ADP=1/偶数通过、奇数拒绝；零/不整除由既有 parser 约束覆盖。
  - T02：routing helper公式单测覆盖 P=D/P>D/P<D/单源扇出；dispatcher fake覆盖 P<D双目标FA；endpoint生产路径覆盖 P>D 与 P<D 的 active-source barrier数。
  - T03：既有 SWA offset/tail-only fake测试继续覆盖；pointer/offset mismatch改为整体失败并使用对应测试名。
  - T04：connector覆盖无 SWA不查询 state、有 SWA后逐池探测；endpoint覆盖 SWA+state fan-out与单 state pool；三 state fake覆盖实际写入和 stride mismatch失败。
  - T05：intake新增重复 rank等校验；dispatcher新增 FA/SWA/state严格失败；提交失败由既有 barrier用例覆盖。
  - T06：未覆盖，需多卡集成环境。
  - T07：普通模型分支保留，但需容器回归。
- 是否需要集成测试：是；`pending_integration_decision`，默认人工触发并回填结果。
- 已知不确定项（供容器侧失败归因参考）：
  - 可能导致编译失败：本机 clangd 缺少项目 include/build 配置，IDE 诊断为级联 `file not found`，不能作为真实编译结论。
  - 可能导致测试失败：fake Mooncake 多 executor segment 是否允许同进程同时注册 rank 0/1，需容器验证。
  - 可能导致集成失败：不同 P attention-TP rank 的 DSV4 FA/SWA/state 数值等价性尚无 GPU 证据。
