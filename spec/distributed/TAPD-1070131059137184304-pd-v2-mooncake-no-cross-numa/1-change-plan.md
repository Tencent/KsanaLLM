> 回溯型计划：代码已在 `84eeba4fc`（分支 `mr_cross_numa_mooncake`）落地。下文按现树描述「改了什么 / 谁调用 / 怎么验」，不是待施工清单。

### A. 问题分析与方案总述【必填】
- 问题分析：跨 NUMA 硬限制在 **Mooncake TENT** 里（社区 `strict_local_numa`），本仓没有对应 C++ 开关。旧 pin `b4ccdc3082d2def865ecf1b5e68bc511025da40e`（v0.3.11）只有 `numa_penalties`。本仓能做的是换 `PD_V2_MOONCAKE_REF`。`HostStagePool::Init` 用 `mmap(..., MAP_POPULATE)`，first-touch 可能落在调用线程所在 NUMA，而 `EngineTentWrapper::RegisterStageMemory` 把整池 `registerLocalMemory(..., "cpu:0")` 交给 RDMA；页不在 NIC 本地节点会加重跨 NUMA。`Init` 失败在 `MooncakeEngineConnector` 是致命的（Decode `tx_pool_` / Prefill `stage_pool_` 都会 `return` 错），因此 `mbind` 只能 best-effort。`pd_v2_connector_mooncake` 对 `libtransfer_engine.a` 用 `--whole-archive`，会拉进 IBGDA 的 `mlx5dv_devx_*`；不链 `mlx5` 时 dlopen 报 `undefined symbol: mlx5dv_devx_free_uar`。`host_stage_pool.cpp` 新增 `<numaif.h>` / `mbind` 后，直接编该 .cpp 的单测必须链 `numa`。
- 方案总体思路：本仓不实现路径选择，只 **pin 含社区 FIX 的提交** + **stage 页尽量绑 NUMA0** + **补运行时符号**。选 pin 而不是继续 `cmake/patches/*.patch`，是因为 TAPD 列的 4 个社区 MR 已进个人 FIX 分支；再 apply 会与新 tree 冲突。stamp 从 `.pd_v2_stamp_v1` 升到 `v2`，避免 cmake 因 stamp 仍在而跳过重建。不选在 KsanaLLM 暴露 `strict_local_numa` yaml：开关在 Mooncake 侧，本单不扩配置面。

### B. 代码定位【必填】
- `cmake/external/mooncake_tent.cmake` — 默认 `PD_V2_MOONCAKE_REF` 改为 `6957e760a150fd07944be983b2ff1564c688903a`；删除 `file(GLOB cmake/patches/*.patch)` + `git apply --check/apply` 循环；`_pd_v2_mc_stamp` 与 TENT tests 门控处的 stamp 一律 `.pd_v2_stamp_v2`。不改 `GIT_REPOSITORY`、不改 `cmake/external/mooncake.cmake`。
- `csrc/pd_v2/mooncake/host_stage_pool.cpp` — `HostStagePool::Init(size_t total_bytes, size_t max_peers)`：`mmap` 成功后、`mlock` 前，对 `[base, total_bytes)` 调 `mbind(..., MPOL_BIND, nodemask=1<<0, MPOL_MF_MOVE)`；非 0 只 `KLLM_LOG_WARNING`，不改返回值。签名不变。
- `csrc/pd_v2/mooncake/CMakeLists.txt` — `target_link_libraries(pd_v2_connector_mooncake ...)` 在 `ibverbs` 与 `rdmacm` 之间加 `mlx5`；`cpp_test(pd_v2_host_stage_pool_test ... LIBS numa)`；`cpp_test(pd_v2_engine_connector_fake_test ... LIBS ... numa)`（该 target 直接编 `host_stage_pool.cpp`）。

### C. 调用链影响【必填】
- `HostStagePool::Init` — 调用方：`MooncakeEngineConnector` 初始化（`csrc/pd_v2/mooncake/mooncake_engine_connector.cpp`）：Decode `tx_pool_->Init(1GiB, max_peers=1)`；Prefill `stage_pool_->Init(control_stage_pool_bytes 或 kDefaultPoolBytes, max_peers)`。两侧失败都中止 connector 启动，故 `mbind` 失败不得变成 `Init` 失败。
- `HostStagePool::base` / `total_bytes` — 调用方：同文件随后 `EngineTentWrapper::RegisterStageMemory(base, total_bytes)` → `registerLocalMemory(..., "cpu:0", remote_accessible=true)`。不改 wrapper 签名。
- `HostStagePool` 单测直编 — `host_stage_pool_test.cpp` 全部 `HostStagePoolTest::*`；`pd_v2_engine_connector_fake_test` 链同一 .cpp。缺 `LIBS numa` 会在链接 `mbind` 时失败。
- `PD_V2_MOONCAKE_REF` / stamp — 仅 tent 子构建消费；`cmake/external/mooncake.cmake`（全局 cache）无调用方。`cmake/patches/0001-*.patch`、`0002-*.patch` 仍在树内但 **不再被 apply**。

### E. 测试要点【必填】
- T01（unit）：`pd_v2_host_stage_pool_test` 全套（`InitDerivedSizes` / `RejectsBadInit` / `RejectsDoubleInit` / `ShutdownReleases` 等）仍通过。判定：`Init` 在 `mbind` 成功或失败时都返回 OK（与现断言一致）；无新用例要求断言 `mbind` 返回值。
- T02（unit）：`pd_v2_engine_connector_fake_test` 能链接（`LIBS` 含 `numa`）且既有 fake-tent 用例通过。判定：链接无 `undefined reference: mbind`。
- T03（compile）：`pd_v2_connector_mooncake` 链接行含 `mlx5`。判定：目标能生成；本机无 `libmlx5` 时记环境缺口，不伪称已验 H20 dlopen。
- T04（manual/integration）：H20 + pd_v2 Mooncake TENT RDMA 压测不再因跨 NUMA 整机宕机。判定：测试窗口内无该模式宕机。无法在编码环境自动跑。
- T05（延期）：社区 `strict_local_numa` 行为、4 个 Mooncake PR 的正确性不在本仓单测覆盖（依赖 pin 的上游提交）。

### G. 风险待办【必填】
- `cmake/patches/` 仍在但已不 apply。若 `6957e760` 未包含 `0001`（dst device cuda stream）或 `0002`（notify endpoint reset on WC error），这两处历史修复会静默丢失。合入前需对照 FIX 分支是否已带等价改动。
- `mbind` 写死 NUMA0。进程若跑在其它 NUMA，stage 页仍可能和调用者/NIC 不一致；失败只 WARNING。H20 宕机若来自 stage 页而非 TENT 选路，本仓改动不够硬。
- 个人 FIX sha 不是官方 tag，仓库/force-push 会导致 FetchContent 不可复现。后续切回社区主分支是另单，本单不验收。
- 无 `libmlx5` 的构建机会链 `pd_v2_connector_mooncake` 失败（CPU/lean CI）。若 CI 无该库，需在构建脚本侧处理，本单未改 CI 镜像。

### Env 执行环境提示【必填】
- 本次改动能否在编码环境内做语法/类型级自检？能（`host_stage_pool.cpp` / CMake 列表可本地读；`pd_v2_host_stage_pool_test` 不依赖 RDMA/Mooncake，有 `libnuma` 即可编跑）。
- 是否涉及需要容器内才能验证的行为？是：Mooncake pin 的 `strict_local_numa`、H20 跨 NUMA 宕机、`mlx5` dlopen 都要 RDMA/H20 或完整 CUDA+OFED 环境。
- 建议的验证范围（增量单测目标）：`pd_v2_host_stage_pool_test`；有 tent 假实现时加 `pd_v2_engine_connector_fake_test`。
- 是否预判需要集成测试：是（H20 上 pd_v2 Mooncake RDMA 不跨 NUMA、不宕机）；自动化程度：需人工触发 / 需人工判定结果。

### Review 修复追加（2026-09-03 verify_informed）【design 补充】

针对 `4-reviews/20260903-1637-verify_informed.md` 的 P0/P1，本轮补充以下施工点：

- `csrc/pd_v2/mooncake/CMakeLists.txt` — `tent_metrics` 按新 Mooncake pin 的 shared 产物链接为 `libtent_metrics.so`，并把 `tent/src/metrics` 加入 `pd_v2_connector_mooncake` 的 `BUILD_RPATH`；`mlx5` 通过 `_PD_V2_MC_MLX5` 仅在 `WITH_CUDA` 时加入。
- `csrc/pd_v2/mooncake/engine_tent_wrapper.cpp` / `executor_tent_wrapper.cpp` — 在 `TransferEngine::init` 前强制设置 `MC_STRICT_LOCAL_NUMA=1`，与 `MC_USE_TENT=1` 同一层处理，确保新 pin 的 no-cross-NUMA 能力实际启用。
- `cmake/external/mooncake_tent.cmake` — `FetchContent_Populate` 后校验 `${PD_V2_MOONCAKE_SOURCE_DIR}` 当前 `HEAD` 与 `PD_V2_MOONCAKE_REF` 对应 commit 一致；不一致时 fail fast，提示删除或手动 checkout source dir。
- `csrc/pd_v2/mooncake/host_stage_pool_test.cpp` — 增加多 NUMA Linux 主机上的 `get_mempolicy(..., MPOL_F_ADDR)` 检查，验证 `HostStagePool::Init` 后页面策略为 `MPOL_BIND` 且包含 node0；单 NUMA或权限/平台不支持时跳过。

剩余未本轮处理：`HostStagePool` 仍写死 node0（review FIX-6）。本轮先保持现有方案，只把风险明确传给 verify/review：如果 HCA 不在 node0，H20 集成验证可能失败，需要后续再把目标 NUMA 从 HCA/配置推导出来。
