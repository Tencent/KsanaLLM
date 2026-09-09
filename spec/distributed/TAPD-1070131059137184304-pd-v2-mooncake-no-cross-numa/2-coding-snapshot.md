## Summary Card【必读】
- 改动范围（implementation_scope）：本轮针对 `4-reviews/20260903-1637-verify_informed.md` 的 FIX-1~FIX-5 修复，新增 5 个业务/构建文件改动：`cmake/external/mooncake_tent.cmake`（source ref 校验 + 注释修正）、`csrc/pd_v2/mooncake/CMakeLists.txt`（`tent_metrics.so` + metrics RPATH + CUDA 条件化 `mlx5`）、`engine_tent_wrapper.cpp` / `executor_tent_wrapper.cpp`（强制 `MC_STRICT_LOCAL_NUMA=1`）、`host_stage_pool_test.cpp`（NUMA policy 单测）。FIX-6（node0 hardcode）暂未修，作为集成验证风险保留
- 调用链摘要（call_chain_summary）：pd_v2 Mooncake 初始化先设置 `MC_USE_TENT=1` 与 `MC_STRICT_LOCAL_NUMA=1` → Mooncake `TransferEngine::init` 读取 env → strict local NUMA 运行时生效；`HostStagePool::Init` 仍在 mmap 后 best-effort `mbind` node0 → engine/executor 注册内存并进入 RDMA path
- 兼容风险（compat_risks）：strict local NUMA 会把原来的跨 NUMA fallback 改为 hard-fail，这是符合 TAPD 目标的行为变化；已有 build tree 若 `third_party/install/mooncake_pd_v2` 不是 `PD_V2_MOONCAKE_REF` 会在 configure 阶段 fail fast，需要删除或手动 checkout source dir；`tent_metrics` 变为 shared library，运行期依赖 metrics 目录 RPATH
- 测试前置（test_prep）：Linux CUDA/OFED 容器；`libnuma-dev`/`numactl-devel` 提供 `numa.h`/`numaif.h`；CUDA 构建需 `libmlx5`；增量单测目标仍是 `pd_v2_host_stage_pool_test`、`pd_v2_engine_connector_fake_test`
- 需回源（needs_reread）：`1-change-plan.md` Review 修复追加；review 报告 FIX-6；`3-verify-report.md` 仅说明 Darwin 环境缺 CUDA，不能复用为修复后验证结论

## Verification Handoff【必填】
- 本地自检能力：无完整编译条件，未验证通过。已尝试 `cmake -S . -B build -DSM=90a -DWITH_TESTING=ON -DWITH_STANDALONE_TEST=ON -DCMAKE_BUILD_TYPE=Release`，仍在 `Failed to find nvcc` 处停止；本机 Darwin arm64 缺 CUDA/`libnuma`/`libmlx5`/Docker
- 增量单测范围（unit_test_targets）：
  - `pd_v2_host_stage_pool_test`
  - `pd_v2_engine_connector_fake_test`
- 覆盖缺口对照：
  - Review FIX-1 → compile 阶段覆盖：`pd_v2_connector_mooncake` 应能找到并链接 `tent/src/metrics/libtent_metrics.so`，运行 RPATH 含 metrics 目录
  - Review FIX-2 → compile + integration 覆盖：engine/executor wrapper 均在 init 前设置 `MC_STRICT_LOCAL_NUMA=1`；H20 集成压测确认不再跨 NUMA
  - Review FIX-3 → compile 阶段覆盖：`WITH_CUDA=ON` 链 `mlx5`，`WITH_CUDA=OFF` 不强制 `mlx5`
  - Review FIX-4 → configure 阶段覆盖：已有 Mooncake source 与 `PD_V2_MOONCAKE_REF` 不一致时 fail fast，避免误用旧源码
  - Review FIX-5 → `pd_v2_host_stage_pool_test` 覆盖：多 NUMA Linux 上 `get_mempolicy(..., MPOL_F_ADDR)` 看到 `MPOL_BIND` 且 nodemask 包含 node0；单 NUMA或权限不支持时 skip
  - Review FIX-6 → 未覆盖/未修：node0 与 HCA NUMA 不一致仍可能导致 strict 模式 hard-fail，需 H20 集成验证判定
- 是否需要集成测试：是；`pending_integration_decision`（H20 + pd_v2 Mooncake TENT，需人工触发并人工判定是否仍跨 NUMA或 strict hard-fail；F7）
- 已知不确定项：
  - `PD_V2_MOONCAKE_REF` 指向 untagged upstream commit，网络/浅克隆/本地旧 source 可能导致 configure fail（可能是环境或 source-dir 状态问题）
  - `libtent_metrics.so` 运行时加载仍依赖实际构建产物路径和 loader 行为（可能导致 runtime/dlopen 失败）
  - `HostStagePool` 仍固定 node0，若 HCA 在其它 NUMA，可能导致 strict local NUMA 无可用路径（可能导致集成失败）

## 修复历史（仅 --redo 重入时追加，每次完整自包含）
- revision 2：针对 `3-verify-report.md` revision 1 的 `test_infra_issue`（Darwin 缺 CUDA）以及 `4-reviews/20260903-1637-verify_informed.md` 中 P0/P1 评审归因，完成 FIX-1~FIX-5：`tent_metrics` 改 `.so` + RPATH、启用 `MC_STRICT_LOCAL_NUMA`、`mlx5` 条件化、Mooncake source ref 校验、补 `mbind` policy 单测。FIX-6 保留为集成风险。
