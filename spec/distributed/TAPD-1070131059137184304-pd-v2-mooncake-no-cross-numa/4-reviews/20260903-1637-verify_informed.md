# pd-v2-mooncake-no-cross-numa — Review 报告

> Source: TAPD `1070131059137184304`  |  Subdomain: `distributed`  |  Complexity: M
> Date: 2026-09-03 16:37

## 0. Summary Card【必读，新增 review_mode】
- review_mode: verify_informed
- model: opus
- 基于 `3-verify-report.md` revision 1（compile=fail, unit=skipped_due_to_compile_fail, integration=not_run）
- Findings：P0=2 / P1=4 / P2=5
- Spec 偏离：minor=3 / major=3

## A. 总览【必填】
- Scope：3 文件 / +27 -34 行；`cmake/external/mooncake_tent.cmake`、`csrc/pd_v2/mooncake/CMakeLists.txt`、`csrc/pd_v2/mooncake/host_stage_pool.cpp`
- 覆盖维度：diff vs `1-change-plan.md §B`、`0-context-snapshot.md §D` 约束、`3-verify-report.md` 证据、Mooncake 新 pin 的构建产物/配置语义、pd_v2 stage pool 调用链

## B. P0 必改项
- `csrc/pd_v2/mooncake/CMakeLists.txt:102` — 新 pin 下 `tent_metrics` 已从 static library 变为 shared library，当前硬编码 `.a` 会导致 Linux/CUDA 环境确定性链接失败。
  - 证据：新 pin 的 Mooncake `tent/src/metrics/CMakeLists.txt` 生成 `tent_metrics` shared library；本仓仍链接 `${PD_V2_MOONCAKE_BUILD_DIR}/tent/src/metrics/libtent_metrics.a`。CMake 对不存在的全路径库不会自动降级，会报 `No rule to make target .../libtent_metrics.a`。
  - 建议：改链 `${PD_V2_MOONCAKE_BUILD_DIR}/tent/src/metrics/libtent_metrics.so`，并把 `${PD_V2_MOONCAKE_BUILD_DIR}/tent/src/metrics` 加入 `BUILD_RPATH`，否则运行期还可能找不到该 `.so`。

- `csrc/pd_v2/mooncake/engine_tent_wrapper.cpp:79` — `strict_local_numa` 在新 Mooncake pin 中默认仍为 false，本仓没有启用它，TAPD 要求的“硬限制 RDMA 不跨 NUMA”没有真正生效。
  - 证据：KsanaLLM 没有设置 `MC_STRICT_LOCAL_NUMA`，也没有向 `MC_TENT_CONF` 写入 `transports/rdma/strict_local_numa=true`。`engine_tent_wrapper.cpp` 已有改写 `MC_TENT_CONF` 的逻辑但只处理 `topology.rdma_whitelist`。
  - 建议：在 `EngineTentWrapper::Initialize` / `ExecutorTentWrapper::Initialize` 初始化 Tent 前统一启用该开关，或至少 `setenv("MC_STRICT_LOCAL_NUMA", "1", 0)`；同时把 strict 模式下“无本地 NIC 时硬失败而非降级跨 NUMA”的兼容风险写回 spec。

## C. P1 应改项
- `csrc/pd_v2/mooncake/CMakeLists.txt:118` — `mlx5` 被无条件链接，但上游只有 CUDA/MUSA GPU transport 才需要 DevX 符号。`WITH_CUDA=OFF` 的 Kunlun/CPU/lean CI 会被迫依赖 `libmlx5`。
  - 建议：像 `_PD_V2_MC_CUDART` / `_PD_V2_MC_GPU_TRANSPORTS` 一样按 `WITH_CUDA`（或对应 Mooncake GPU transport 条件）组装 `_PD_V2_MC_MLX5`，只在需要时链接。

- `cmake/external/mooncake_tent.cmake:59` — `PD_V2_MOONCAKE_REF` bump 不会刷新已有 source dir。`UPDATE_DISCONNECTED TRUE` + 固定 `SOURCE_DIR` 下，stamp v2 只触发 rebuild，不触发 refetch/checkout。
  - 建议：在配置阶段检查 `${PD_V2_MOONCAKE_SOURCE_DIR}` 的 `git rev-parse HEAD` 是否等于 `PD_V2_MOONCAKE_REF`；不一致时自动 checkout 或 `FATAL_ERROR` 提示删除 source dir。

- `csrc/pd_v2/mooncake/host_stage_pool.cpp:63` — 新增 `mbind` 逻辑没有任何单测覆盖，且失败路径设计为 warning-only，系统性失败会被测试完全忽略。
  - 建议：在 Linux 多 NUMA 环境下增加 `get_mempolicy(..., MPOL_F_ADDR)` 断言；单 NUMA或无权限时 `GTEST_SKIP()`。

- `csrc/pd_v2/mooncake/host_stage_pool.cpp:61` — 写死 node 0 可能与实际 HCA 所在 NUMA 不一致，反而制造跨 NUMA DMA 或在 strict 模式下直接无可用 NIC。
  - 建议：从选中的 HCA / 当前 CPU / 显式配置推导目标 NUMA node，并记录日志；若本单不做，至少把风险从“性能 only”升级为功能风险。

## D. P2 建议项【可折叠】
- `cmake/external/mooncake_tent.cmake:26` — 注释仍说 pin 是为了让 `cmake/patches/*.patch` 干净 apply；本提交已删除 apply 循环，注释过期。
- `cmake/patches/0001-tent-cuda-stream-follow-dst-device.patch:1` — patch 文件已不再被消费。经对照，新 pin 已包含等价修复，建议删除死文件并清理相关测试注释。
- `cmake/external/mooncake_tent.cmake:75` — TENT tests 的 `string(REPLACE)` hack 在新上游已冗余，且 replacement 内含 search string，重复 configure 可能嵌套 `if(BUILD_TENT_TESTS)`。
- `cmake/external/mooncake_tent.cmake:433` — stamp guard 检查 `${BUILD_DIR}/mooncake-transfer-engine/src/libtransfer_engine.a`，但子构建 `-B ${BUILD_DIR}` 通常产物在 `${BUILD_DIR}/src/...`；可能导致 stamp 机制长期无效。
- `csrc/pd_v2/mooncake/host_stage_pool.cpp:60` — `std::uint64_t` + `reinterpret_cast` 过于复杂；`unsigned long nodemask = 1UL` 更贴近 `mbind(2)` ABI，也避免非 LP64 平台 static_assert。

## E. 需求完整度【必填】
- `1-change-plan.md §B` 改动点覆盖：3/3 已实现，diff 范围与 plan 列出的文件一致。
- `0-clarification.md §B` 业务目标：代码只让 strict capability 通过新 pin “可用”，但没有启用 `strict_local_numa`，目标未满足（P0-2）。
- `0-context-snapshot.md §D` 约束清单核对：未改全局 cache Mooncake pin，遵守；未改 pd_v2 调度/PeerSelector/KvDispatcher，遵守；`mbind` 失败非致命，遵守；保留 `mlx5` / 两处 `LIBS numa`，遵守；patch apply 循环未恢复，遵守但需要确认上游已覆盖。

## SC. Spec Check Report【必填】

> 规则真源：`../../shared/spec-check-rules.md`。`verify_informed` 跑 L1+L2+L3。

```markdown
## Spec Check Report
- spec: 0-clarification.md ; 1-change-plan.md
- spec_type: change | change-plan
- level_run: L1+L2+L3
- result: FAIL
- summary: clarification/plan 结构合格，diff 范围匹配；但 plan 漏掉 strict enablement 和新 pin 的产物变化，verify 只证明当前环境不可编译，不能覆盖真实 Linux/CUDA 链接问题。

### Errors
- [R-DIFF-01] goal-level CODE_GAP: diff 没有启用 `strict_local_numa`，无法满足 clarification §B 的“硬限制 RDMA 不跨 NUMA”。
  evidence: `engine_tent_wrapper.cpp` / `executor_tent_wrapper.cpp` 无 `MC_STRICT_LOCAL_NUMA` 或 `strict_local_numa` 配置写入。
- [R-DIFF-01] change-plan completeness: plan §B 未覆盖新 pin 的 `libtent_metrics.so` 产物变化，当前 `.a` 链接路径会导致确定性构建失败。
  evidence: `csrc/pd_v2/mooncake/CMakeLists.txt:102`

### Warnings
- [R-QUAL-06] clarification §B 现场仍缺 Venus/任务实例号与宕机日志。
- [R-PLAN-03] clarification 无 §G，plan 自补 T01-T05；但 T01 未实际覆盖 `mbind` 策略。
- [R-TEST-01] verify compile 因环境失败，unit targets 均未执行；T03/T04/T05 均未获得有效验证。
- [R-DIFF-02] 涉及 RDMA/fallback/strict 行为，但 spec 未记录 strict 模式从 fallback 到 hard-fail 的兼容风险。

### Passed
- [R-STRUCT-01/02/03] `0-clarification.md` 的 bugfix §A/§B、frontmatter、work_type 一致。
- [R-PLAN-01/02/04/05] `1-change-plan.md` 必填节齐全，路径/函数/Env 可执行。
- [L2 scope] diff 文件均在 plan §B 范围内，无额外业务模块改动。
- [L3 F5] `3-verify-report.md` 中执行 commit 与 manifest 一致，unit 因 compile fail 跳过符合流程。
```

## SR. Spec Reconciliation【必填；无偏离写"本次无 spec 偏离"】

### SR-1 [major] `0-clarification.md §B` / `1-change-plan.md §A`：pin 来源与风险描述不准确
- **偏离描述**：spec 写 `6957e760` 是“个人 FIX 分支 / 社区 MR 尚未合入”；实际该 sha 属于 Mooncake upstream main HEAD，且相关社区 MR 已进入上游。
- **判定理由**：实现选择 untagged upstream HEAD 的风险不是“个人分支 force-push”，而是“从 v0.3.11 跳到未发 tag 的 main tip，带入大量上游变更”。
- **建议**：major → 回 `ai-clarify`/`ai-design --redo` 或修正后重跑评审。

### SR-2 [major] `1-change-plan.md §A`：不启用 `strict_local_numa` 与验收冲突
- **偏离描述**：plan 写“不在 KsanaLLM 暴露 strict_local_numa yaml”，但 clarification 验收是“硬限制 RDMA 不跨 NUMA”。
- **判定理由**：strict 开关默认 false，只有 pin 不会改变运行时行为。
- **建议**：major → 回 `ai-design --redo`，补 enablement 改动点与兼容风险。

### SR-3 [major] `2-coding-snapshot.md compat_risks`：兼容风险漏记
- **偏离描述**：snapshot 写“无数据格式/yaml 变更”，但 strict 模式会把 fallback 跨 NUMA改成 hard failure，且已有 build tree 还需要 refetch/checkout 新 ref。
- **判定理由**：这会影响上线/回滚与验证步骤。
- **建议**：major → `ai-go --redo` 在修代码时同步修 snapshot。

### SR-4 [minor] `1-change-plan.md §G` / `0-context-snapshot.md §C`：patch 0001/0002 缺口可关闭
- **偏离描述**：spec 仍把 0001/0002 是否进入 pin 作为待确认风险。
- **判定理由**：经对照，新 pin 已有等价上游修复；剩余问题是死文件和注释清理。
- **建议**：minor → 后续 `--reconcile` 可把该风险改成 P2 清理项。

### SR-5 [minor] `1-change-plan.md §B`：`mlx5` 应为条件链接
- **偏离描述**：plan 只要求添加 `mlx5`，未约束 CUDA-only。
- **判定理由**：无条件链接扩大 CI/非 CUDA 后端依赖面。
- **建议**：minor → 修代码时同步补 plan。

### SR-6 [minor] `0-context-snapshot.md §D`：约束均遵守，但仍不足以证明验收
- **偏离描述**：context 的约束清单更多是“不要误改”，缺少“必须启用 strict”的正向约束。
- **判定理由**：代码遵守现有 §D 仍无法满足 TAPD 目标。
- **建议**：minor → 添加正向 review 约束。

## 待修复清单【本项目新增，供 go 迭代回写，仅在同一 review_mode 内迭代】
- [x] FIX-1 [P0] `csrc/pd_v2/mooncake/CMakeLists.txt:102` 新 pin 下 `tent_metrics` 是 `.so`，当前硬链 `.a` 会确定性构建失败 — 状态: resolved（by working tree，2026-09-03，commit pending）
- [x] FIX-2 [P0] `csrc/pd_v2/mooncake/engine_tent_wrapper.cpp:79` 未启用 `strict_local_numa`，跨 NUMA 硬限制未生效 — 状态: resolved（by working tree，2026-09-03，commit pending）
- [x] FIX-3 [P1] `csrc/pd_v2/mooncake/CMakeLists.txt:118` `mlx5` 应按 GPU transport 条件链接 — 状态: resolved（by working tree，2026-09-03，commit pending）
- [x] FIX-4 [P1] `cmake/external/mooncake_tent.cmake:59` bump ref 不刷新已有 source dir，需 checkout 校验/失败提示 — 状态: resolved（by working tree，2026-09-03，commit pending）
- [x] FIX-5 [P1] `csrc/pd_v2/mooncake/host_stage_pool.cpp:63` `mbind` warning-only 缺测试覆盖 — 状态: resolved（by working tree，2026-09-03，commit pending）
- [ ] FIX-6 [P0] `csrc/pd_v2/mooncake/host_stage_pool.cpp:61` NUMA0 写死需改为按 HCA/配置/CPU 推导；strict 已启用后，该问题会从性能风险升级为 DeviceNotFound / stage WRITE hard-fail — 状态: open
- [ ] FIX-7 [P1] `csrc/pd_v2/mooncake/CMakeLists.txt:103` `libtent_metrics.so` 作为 DT_NEEDED shared object 可能绕过 `-Wl,--exclude-libs,ALL` 的 gflags/glog 隔离，需给 Mooncake 子构建 shared linker flags 加同等隐藏策略或补 dlopen 检查 — 状态: open
- [ ] FIX-8 [P1] `csrc/pd_v2/mooncake/engine_tent_wrapper.cpp:54` / `executor_tent_wrapper.cpp:52` `MC_STRICT_LOCAL_NUMA` 使用 overwrite=1，无 operator kill switch；若拓扑错误会无环境级回滚 — 状态: open

## Confirm Review 2026-09-03 17:10【verify_informed 同模式确认】
- 评审模型：opus
- 输入：revision 2 `2-coding-snapshot.md` + revision 2 `3-verify-report.md` + 当前 working tree diff
- 结论：FIX-1~FIX-5 已关闭；FIX-6 升级为 P0；新增 P1 两项（FIX-7/FIX-8）。不推进 `reviewing`。

### 新 Findings
- `csrc/pd_v2/mooncake/host_stage_pool.cpp:61` — **P0**：strict mode 已启用后，stage pool 仍固定绑 node0，`RegisterStageMemory` 仍用 `"cpu:0"`，engine 侧又取 `rdma_whitelist[0]`。三者若不在同一 NUMA，Mooncake strict audit 会返回 DeviceNotFound，控制面 stage WRITE 直接失败。
- `csrc/pd_v2/mooncake/CMakeLists.txt:103` — **P1**：`libtent_metrics.so` 不再受 `pd_v2_connector_mooncake` 的 `-Wl,--exclude-libs,ALL` 约束，可能重新暴露 gflags/glog 静态初始化符号，触发原先要规避的 dlopen 双注册问题。
- `csrc/pd_v2/mooncake/engine_tent_wrapper.cpp:54` — **P1**：`MC_STRICT_LOCAL_NUMA` 用 overwrite=1 强制覆盖，缺少 operator kill switch；结合 FIX-6，拓扑错误时没有 env 级回滚。

### Spec Check Report（确认轮）
- level_run: L1+L2+L3
- result: FAIL
- summary: L1/L2 结构与范围已补齐，FIX-1~FIX-5 覆盖到 diff；L3 仍因本机缺 CUDA 无有效测试证据。strict 启用后暴露新的 node/HCA NUMA hard-fail 风险。

#### Errors
- [R-DIFF-02] RDMA strict 行为已启用，但 `HostStagePool` node0 / `"cpu:0"` / first NIC 三处静态选择没有拓扑一致性保证。

#### Warnings
- [R-TEST-01] verify revision 2 仍停在 `Failed to find nvcc`，unit 未执行。
- [R-DIFF-02] `libtent_metrics.so` shared 依赖可能破坏插件符号隔离，需要运行期 dlopen 或 linker flags 验证。
- [handoff] 当前 working tree 未提交，`produced_by_commit=84eeba4fc...` 不包含 FIX-1~FIX-5；clean checkout 容器会验证旧代码。

#### Passed
- FIX-1 `.a`→`.so` + metrics RPATH 已覆盖。
- FIX-2 `MC_STRICT_LOCAL_NUMA=1` 已在 engine/executor init 前设置。
- FIX-3 `mlx5` 已条件化到 `WITH_CUDA`。
- FIX-4 已增加 Mooncake source HEAD/ref 一致性校验。
- FIX-5 已增加多 NUMA Linux `get_mempolicy` policy 测试。
