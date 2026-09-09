## Summary Card【必读】
- 改动范围（implementation_scope）：change-plan §B 3 点均已在 `84eeba4fc` 落地，本轮未再改业务代码。文件：`cmake/external/mooncake_tent.cmake`（pin `6957e760` + 去掉 patch apply + stamp v2）、`csrc/pd_v2/mooncake/host_stage_pool.cpp`（`Init` 内 `mbind` NUMA0）、`csrc/pd_v2/mooncake/CMakeLists.txt`（`mlx5` + 两处 `LIBS numa`）
- 调用链摘要（call_chain_summary）：`MooncakeEngineConnector` 启动 → Decode `tx_pool_->Init` / Prefill `stage_pool_->Init`（`mbind` 失败只 WARNING）→ `EngineTentWrapper::RegisterStageMemory` → `registerLocalMemory(..., "cpu:0")`。跨 NUMA 硬限制在 pin 的 Mooncake TENT，不在本仓选路
- 兼容风险（compat_risks）：无数据格式/yaml 变更。回滚 = 把 `PD_V2_MOONCAKE_REF` 退回 `b4ccdc30` 并恢复 stamp/patch 策略。`cmake/patches/0001`/`0002` 仍在树内但不再 apply
- 测试前置（test_prep）：`pd_v2_host_stage_pool_test` 需 `libnuma`、不需 RDMA；`pd_v2_engine_connector_fake_test` 另需 hiredis/fake-tent；`pd_v2_connector_mooncake` 需 `libmlx5`。H20 不宕机无法单测
- 需回源（needs_reread）：`1-change-plan.md` §E T03–T05、§G（patches 是否已进 pin）；`0-clarification.md` §B 现场「H20 跨 NUMA 宕机」验收不在 unit 范围

## Verification Handoff【必填】
- 本地自检能力：无编译条件，未验证。编码环境为 macOS，无 `libnuma` / `libmlx5`、无现成 `build/`，未跑 cmake/make/gtest（F4）
- 增量单测范围（unit_test_targets）：
  - `pd_v2_host_stage_pool_test`
  - `pd_v2_engine_connector_fake_test`
- 覆盖缺口对照：
  - T01 → `pd_v2_host_stage_pool_test`（容器 compile 通过后跑；本轮未执行）
  - T02 → `pd_v2_engine_connector_fake_test`（同上）
  - T03 → compile 阶段看 `pd_v2_connector_mooncake` 是否链上 `mlx5`；无独立 gtest
  - T04 → 未覆盖（H20 RDMA 压测，manual）
  - T05 → 延期（上游 Mooncake PR，不在本仓单测）
- 是否需要集成测试：是；`pending_integration_decision`（H20 + pd_v2 Mooncake TENT，需人工触发并人工判定是否仍跨 NUMA 宕机；F7）
- 已知不确定项：
  - pin `6957e760` FetchContent 失败或缺 `libmlx5` → 可能导致编译失败
  - `mbind` 未链 `numa` → `pd_v2_host_stage_pool_test` / `pd_v2_engine_connector_fake_test` 链接失败
  - `cmake/patches` 未进该 pin → 不导致本仓单测失败，但可能在真实 TENT/CUDA 路径回归（§G）
