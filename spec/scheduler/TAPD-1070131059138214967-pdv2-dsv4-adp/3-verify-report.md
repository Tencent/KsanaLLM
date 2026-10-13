## 0. Summary Card【必读】

- **revision: 2（复验轮，2026-09-21）**
- compile: result=**pass**（11/11 目标 100% 编译成功，非 patch 类 `error:` 0 条）
- unit: pass=**228** / fail=**0** / result=**pass**
- integration: **not_run**
- 归因：—（本轮无失败）
- 建议下一步：可进入 `ai-review --mode=verify_informed`（`3-verify-report.md` 已存在且 compile+unit 通过）

### 0.1 revision 1 回顾（前一 commit `e5eb3c1d`，结论已被本轮取代）

| 项 | revision 1 结果 |
|---|---|
| compile | pass（10/10 目标） |
| unit | **fail**：pass=218 / fail=1 |
| 唯一失败 | `ScheduleConfigParserTest.AttentionDataParallelRejectsOddValueOtherThanOne`（`schedule_config_parser_test.cpp:514`，`tp=6/adp=3` 不抛异常） |
| 归因 | `code_bug` —— `schedule_config_parser.cpp` 缺「仅允许 1 或正偶数」ADP 校验（`1-change-plan.md:99`、`0-clarification.md:43/58` 已要求） |
| 同时暴露 | `pd_v2_multi_scheduler_test` 9 条用例全部因 `Environment` 初始化失败而报错（未纳入旧 `unit_test_targets`，故 revision 1 未记录） |

修复链（均已推送到 `winmin/pdv2_dsv4_support_adp`）：

1. `f9dcc7b7` `fix pdv2 scheduler and config tests`
   - `schedule_config_parser.cpp`：补 `attn_data_parallel_size == 1 || attn_data_parallel_size % 2 == 0`；把正数校验前移到取模之前（消除 `adp=0` 除零）。
   - `pd_v2_multi_scheduler_test_helper.cpp` / `environment_test_helper.h`：测试不再依赖机器上的 `/model/llama-hf/7B/`，改用仓库内 `examples/deepseekv2/config.json`；并避免每个用例重复初始化 `Environment` singleton。
2. `05bbc7db` `fix environment singleton handle` —— 修 `Singleton::GetInstance()` 返回 `shared_ptr` 而用 `auto*` 接收导致的编译失败（该错误由本轮远端编译首次暴露）。
3. `544ce349` `fix fake prefill transfer hold release` —— fake 链路同步 `WriteBack` 完成后通知 `PdV2TransferHold::OnTransferDone`；否则 P 侧 block 被 hold 60s，`PrefillBusyBackoffTest` 等资源压力用例请求无法到达终态。
4. `f207de02` `make adp config tests device-count independent` —— 两条 ADP 用例不再写死 `tp=4/6`，改为按真实设备数推导 topology，并校验异常消息来源（避免「设备数不足」造成的误失败与**静默假绿**）。

---

## A. Compile 结果【必填，前置于 Unit】

- 是否通过：**是**
- 工具链/编译环境标识：mnet-server 远程 GPU 开发机（`/data1/winminkong/support_first_pd_dsv4/KsanaLLM`），CUDA 12.8，`SM=90a`，`CMAKE_BUILD_TYPE=Release`，`WITH_CUDA=ON`，`WITH_TESTING=ON`，`WITH_STANDALONE_TEST=ON`，`DISABLE_GENERATE_TRITON_KERNEL=1`，`nproc=192`，`nvidia-smi -L` = 8 卡
- 被验证 commit：**`f207de025b86b3db56ba10f39abdf83161a5e931`**（远端 `git rev-parse HEAD`，`git status` 仅未跟踪 `bench_test/`）
- 版本一致性：`2-handoff-manifest.json.produced_by_commit` 已刷新为同一 commit，F5 校验通过（revision 1 曾因 `9aa9127f` 属他分支而被拒绝，已纠正）

### A.1 目标存在性核对（避免假通过）

执行 `make help | grep '^...'` 导出全部 target 后逐个 `grep -qx` 比对，**11/11 TARGET_OK**：

```
TARGET_OK pd_v2_kv_dispatcher_routing_test
TARGET_OK pd_v2_prefill_endpoint_test
TARGET_OK pd_v2_engine_connector_fake_test
TARGET_OK pd_v2_split_fuse_transfer_fake_test
TARGET_OK pd_v2_kv_dispatcher_epoch_test
TARGET_OK pd_v2_prefill_completion_test
TARGET_OK pd_v2_transfer_hold_test
TARGET_OK pd_v2_wire_test
TARGET_OK schedule_output_test
TARGET_OK schedule_config_parser_test
TARGET_OK pd_v2_multi_scheduler_test
```

### A.2 编译结果

- `make -j <11 targets>` → `FULL_BUILD_RC=0`，全部目标 `[100%] Built target`。
- 全日志 `grep 'error:' | grep -v patch` → **0 条**。
- 日志中的 `error: ... patch does not apply`（cutlass c4x / FlashMLA）为补丁重复应用提示，同批日志有 `FlashMLA patch already applied, skipping`，**不是编译错误**。
- 增量编译（复用既有 build 缓存，未删 `CMakeCache`）以保住已编译的算子静态库，未重新跑 NVCC 全量。

---

## B. Unit 测试结果【必填；若 A 失败则本节仅写 skipped 状态】

前置条件：Compile=pass。执行方式：`timeout 900 ./bin/<target> --gtest_color=no`，逐条对照 `unit_test_targets`。

| # | target | 结果 | 用例数 | 耗时 | 日志 |
|---|--------|------|--------|------|------|
| 1 | `pd_v2_kv_dispatcher_routing_test` | pass | 9 / 9 | 0 ms | `/tmp/ut_full_pd_v2_kv_dispatcher_routing_test.log` |
| 2 | `pd_v2_prefill_endpoint_test` | pass | 16 / 16 | 0 ms | `/tmp/ut_full_pd_v2_prefill_endpoint_test.log` |
| 3 | `pd_v2_engine_connector_fake_test` | pass | 25 / 25 | 32.9 s | `/tmp/ut_full_pd_v2_engine_connector_fake_test.log` |
| 4 | `pd_v2_split_fuse_transfer_fake_test` | pass | 15 / 15 | 25 ms | `/tmp/ut_full_pd_v2_split_fuse_transfer_fake_test.log` |
| 5 | `pd_v2_kv_dispatcher_epoch_test` | pass | 6 / 6 | 3 ms | `/tmp/ut_full_pd_v2_kv_dispatcher_epoch_test.log` |
| 6 | `pd_v2_prefill_completion_test` | pass | 15 / 15 | 0 ms | `/tmp/ut_full_pd_v2_prefill_completion_test.log` |
| 7 | `pd_v2_transfer_hold_test` | pass | 6 / 6 | 0 ms | `/tmp/ut_full_pd_v2_transfer_hold_test.log` |
| 8 | `pd_v2_wire_test` | pass | 18 / 18 | 6 ms | `/tmp/ut_full_pd_v2_wire_test.log` |
| 9 | `schedule_output_test` | pass | 21 / 21 | 233 ms | `/tmp/ut_full_schedule_output_test.log` |
| 10 | `schedule_config_parser_test` | pass | 88 / 88 | 4.7 s | `/tmp/ut_full_schedule_config_parser_test.log` |
| 11 | `pd_v2_multi_scheduler_test` | pass | 9 / 9 | 4.1 s | `/tmp/ut_full_pd_v2_multi_scheduler_test.log` |

合计：**228 个用例，pass=228 / fail=0 / skip=0**；11/11 目标 `RC=0`。全量日志中 `[  FAILED  ]` 命中 **0 条**。

### B.1 失败归因闭环（revision 1 遗留项）

- `AttentionDataParallelRejectsOddValueOtherThanOne`：**已通过**。本轮同时收紧为「异常消息必须含 `attn_data_para_size` 与 `positive even`」，确保失败由 ADP 规则本身产生，而非设备数/整除等无关约束。
- `pd_v2_multi_scheduler_test`：9/9 通过，含 `PrefillBusyBackoffTest`、`CompletionKvWriteRaceTest`、`PartialPrefixCacheCrossNodeTest`。

### B.2 少卡流水线的补充验证（revision 2 新增，非 manifest 要求）

用 `CUDA_VISIBLE_DEVICES` 限制可见卡数，验证 `f207de02` 对「设备数不一定多」的流水线是否真的解耦：

| 可见设备数 | 接受用例 | 拒绝用例 |
|---|---|---|
| 8（本机全量） | OK（覆盖 adp=1/2/4） | OK |
| 3 | OK（tp=2，覆盖 adp=1/2） | OK（tp=3 由 ADP 规则拒绝，2 ms） |
| 2 | OK（tp=2） | **SKIPPED**（需 ≥3 卡，显式 skip） |
| 1 | **SKIPPED** | **SKIPPED** |

结论：设备少的机器上不再出现「接受用例误失败」与「拒绝用例静默假绿」。

**已知既有边界（非本轮引入，供后续知悉）**：可见设备数为 **0** 时该 suite 会 abort —— `GetDeviceCount()` 内部 `CUDA_CHECK(cudaGetDeviceCount)` 抛 `no CUDA-capable device`。`ParseScheduleConfig` 自身就会调用 `GetDeviceCount`，该文件所有用例都依赖至少 1 张卡；CPU-only（`WITH_CUDA=OFF`）构建下 `GetDeviceCountT` 为空实现，不受影响。

---

## C. Integration 测试结果【视方案而定，未启用则整节写"本次未触发"】

**本次未触发（`not_run`）**：

- `2-handoff-manifest.json.integration_test_requested = true`；`1-change-plan.md` Env 与 `0-clarification.md` §G 的 T06 均预判需要多卡 EDS + PDv2 + Mooncake/RDMA 沙箱。
- 本轮只有单测证据（其内部使用 fake connector / fake tent / 模拟 KV bridge），**T06（端到端输出等价、prefix/SWA、hang、状态串扰）与 T07（普通模型/DSV4 ADP=1 兼容回归）仍无证据**。
- ⚠️ 凡涉及 `P>D` / `P<D` 的 SWA/state 多目标数值等价、D 侧首步恢复、跨请求 state 污染，本报告**不构成确认**。

---

## D. 环境信息【必填，供失败归因参考】

- 环境标识：mnet-server 远程 GPU 开发机（非容器），`/data1/winminkong/support_first_pd_dsv4/KsanaLLM/build`（复用既有 cmake 缓存）
- 执行的 commit：**`f207de025b86b3db56ba10f39abdf83161a5e931`**
- cmake 缓存关键项：`SM=90a`、`WITH_CUDA=ON`、`WITH_TESTING=ON`、`WITH_STANDALONE_TEST=ON`、`CMAKE_BUILD_TYPE=Release`
- 跳算子编译方式：`export DISABLE_GENERATE_TRITON_KERNEL=1`（`3rdparty/LLM_kernels/cmake/nvidia.cmake:75` 及各 `moe/*/CMakeLists.txt` 以 `if(DEFINED ENV{DISABLE_GENERATE_TRITON_KERNEL})` 跳过 Triton 版本校验与 kernel 生成）；未使用 `LLM_KERNELS_REMOTE_CACHE` / `USE_LLM_KERNELS_PREBUILT`（远端无镜像凭证与预编译 bundle）
- 日志留存：`/tmp/full_ut.log`（本轮 build + 逐条执行汇总）、`/tmp/ut_full_<target>.log`（各目标 gtest 输出）；revision 1 日志为 `build/make.log`、`build/verify_run.log`
- ⚠️ 产物不可作性能基线：`WITH_TESTING=ON` 使 `cmake/base.cmake:12` 的 `-fno-access-control -g -O0` 生效并注入 gcov 插桩（日志可见 `libgcov profiling error: ... different checksum`，属重复运行同一二进制导致的覆盖告警，不影响用例结论）。性能对比需另建 `WITH_TESTING=OFF` 的独立构建目录。

---

## E. 状态推进

- compile=pass、unit=pass ⇒ `status: developing → verifying`；`verify_attempts` 保持 **1**（revision 1 记 1 次失败，本轮通过不再累加，上限 3）。
- 交接消费登记：`handoff.produced_by_commit` / `consumed_by_commit` = `f207de02`，`consumed_at` = `2026-09-21T15:02:46+0800`。
- 下一步建议：
  1. `ai-review --mode=verify_informed`（本轮为 `verify_informed` 的前置条件已满足），重点复核 `4-reviews/20260917-1945-go_only.md` 中 FIX-1 / FIX-2 / FIX-5~FIX-10 是否仍在 —— **本轮单测全绿不等于这些项已排除**，它们大多在单测覆盖之外（尤其 C-1 的 state pool 静默降级、C-2 的 slot 泄漏路径）。
  2. 需要多卡沙箱的 T06/T07 仍待执行。
