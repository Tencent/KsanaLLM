# KsanaLLM ：decode 优先窗口（prefill_decode_interval）实现记录

## 1. 背景与目标

### 1.1 背景

- EVENT_DRIVEN 调度默认在同一个逻辑 step 内混合执行 prefill 与 decode（`setting.global.enable_kunlun_mixed_forward: true`）。
- 长 prefill chunk（当前配置 `split_fuse_token_num: 8192`）与 decode 请求在同一 step 执行时，decode 的 token 间隔可能被拉长，TPOT 偏高。**这是推断**，尚未用 profile 验证（见第 7 节）。
- sglang 已有对应机制：`--prefill-decode-interval` 在 prefill 之后固定若干轮只跑 decode，并用 `--prefill-decode-interval-min-bs` 按 running batch 大小门控。

### 1.2 目标与约束

- 目标：提供可开关的 decode 优先窗口，降低 TPOT；接受 TTFT 上升。
- 约束：最小改动；默认关闭，关闭时行为不变；只作用于 EVENT_DRIVEN 调度。
- 验证对象：DeepSeek-V4.1-Flash-1017-INT4，TP=4，昆仑 P800（XPU 0–3）。

### 1.3 基线与当前状态

| 项目 | 测量时（2026-11-05） | 当前（2026-11-06 10:50） |
|---|---|---|
| 代码基线 | `master_kunlun_dsv41_debug` @ `047dd40d` | `dev-kunlun_prefill_interval`：`tencent-origin/master`（`cec2963c`）+ `c819f924` + `95610e7c` + `aa28376c` |
| 功能代码 | 工作区未提交改动 | `aa28376c add prefill-decode-interval`，新增行与测量时完全一致 |
| backend 文件 | — | sha256 前 16 位 `b113a246d071e10f`，与测量时的版本相同 |
| 与测量基线的差异 | — | 50 个文件，+1522 / −429（两条线自 `fe446584` 分叉） |
| `libtorch_serving.so` | 2026-11-05 22:44 构建（v3 恢复后的重编，与 backend 的 sha 对应） | 2026-11-06 10:34 重建 |
| `build/dsv41_kunlun.yaml` 的 interval | 4 | **16**（10:40 修改，注释仍写 4） |
| bench 脚本 | `--request_rate 1.75 --prompt_num 200` | `--request_rate 1.8 --prompt_num 0`（10:43 修改） |

结论：性能数据对应“测量基线 + interval=4”。当前分支上的编译、单测与 bench 尚未重做。

## 2. 参数语义

| 配置项 | 含义 | 默认 | 约束 |
|---|---|---|---|
| `setting.batch_scheduler.prefill_decode_interval`（N） | 某个 step admit 了 prefill 后，接下来 N 个逻辑 step 只调度 decode | 0（关闭） | 必须 `scheduler_type: 1`（EVENT_DRIVEN）；若不是则打印 ERROR 并把 `prefill_decode_interval` 与 `prefill_decode_interval_min_bs` 回退为 0（启动继续）；与 `pp_multibatch_wb_strategy` 互斥，启动报错 |
| `setting.batch_scheduler.prefill_decode_interval_min_bs` | 窗口生效所需的最少 decode 请求数 | 0 | 必须 `<= max_batch_size`，否则启动报错；`prefill_decode_interval == 0` 时配置了该值会打印 WARNING 并忽略；0 表示任意数量；窗口内 decode 数为 0 或不足时窗口立即失效 |

## 3. 方案

### 3.1 状态机

```
Schedule() @ 逻辑 step s
 ├─ ProcessDecodingQueue           规划 decode，填入 running_reqs；blocked_prefill_dps 只由它清空并填充
 ├─ BlockPrefillInDecodeInterval   若 last 存在且 0 < s - last ≤ N：
 │    对每个 DP，d = 本 step 规划的 decode 数
 │    d ≥ max(1, min_bs) → 写入独立的 interval_blocked_dps（并合并进 blocked_prefill_dps）
 │    否则              → 清空 last（窗口失效，prefill 放行）
 ├─ ProcessPrefillingQueue         规划 prefill（被阻塞的 DP 跳过）
 └─ ArmPrefillDecodeInterval       仅当 interval_blocked_dps 为空（本 step 无任何 DP 被窗口拦截）
                                   且任一 DP 规划了 prefill 时 last = s
```

prefill 在 step s 被 admit 后，s+1 … s+N 共 N 个 step 只调度 decode（前提是 decode 数满足条件）。


### 3.2 关键设计点

1. **计数单位是逻辑 step，不是 `Schedule()` 调用次数。** `ScheduleContext::GetScheduleStep()` 在 `RunScheduleForBatches` 中设置（`csrc/batch_scheduler/event_driven_scheduler/event_driven_schedule_processor.cpp:1354`）。同一 step 内 `Schedule()` 会被 do-while 多次调用（`:1357-1365`），step 只在 launch 成功后递增（`:1379`）。若按调用次数计，窗口会被提前耗尽。
2. **min_bs 依据本 step 规划的 decode**，即 `running_reqs`。此时 prefill 尚未加入。
3. **复用既有阻塞机制，但使用独立集合。** `blocked_prefill_dps` 原本用于“decode 不可调度的 DP 不再 admit prefill”（`continuous_batching_backend.cpp:611`）。窗口判定先写入独立的 `interval_blocked_dps`，再合并进 `blocked_prefill_dps`，不依赖 `ProcessDecodingQueue` 的清空时机（评论 6 的修改）。
4. **窗口状态是 backend 成员**（`continuous_batching_backend.h:63`，`std::optional<size_t>`），不随请求变化。interval=0 时两个函数直接返回。
5. **窗口是全局的，arm 与 hold 的口径一致。** 只要本 step 有任一 DP 被窗口拦截，就不重新武装窗口（`interval_held`）；仅当整步没有任何 DP 被拦截、且某 DP admit 了 prefill 时才 arm。否则未被拦截的 DP 会每 step 刷新窗口，被拦截 DP 的 prefill 无限期推迟（评论 1 的修改）。DP>1 尚未在真实模型上验证，但已有单测覆盖（见第 5 节）。
6. **与 PP 桶式调度互斥。** `RunBucketedSchedule`（`event_driven_schedule_processor.cpp:1224`）不写入 step，窗口无法推进，因此启动期拒绝该组合（`schedule_config_parser.cpp:2255-2259`）。
7. **非 EDS 调度器不报错、回退为关闭。** `scheduler_type` 非 1 且配置了 interval 时打印 ERROR，并把 interval 与 min_bs 归零（`schedule_config_parser.cpp:690-698`），启动继续（评论 7 的修改）。

### 3.3 核心逻辑（节选，`continuous_batching_backend.cpp:153-215`）

```cpp
// 窗口拦截使用独立集合，不与 ProcessDecodingQueue 的集合混用，避免依赖调用顺序。
std::unordered_set<size_t> interval_blocked_dps;
BlockPrefillInDecodeInterval(context, planning_batch, interval_blocked_dps);
blocked_prefill_dps.insert(interval_blocked_dps.begin(), interval_blocked_dps.end());
ProcessPrefillingQueue(context, planning_batch, blocked_prefill_dps, events, emitted_event_keys);
ArmPrefillDecodeInterval(context, planning_batch, /*interval_held=*/!interval_blocked_dps.empty());
```

```cpp
// 此时 running_reqs 只含本轮已规划的 decode（prefill 尚未加入），即本 step 实际执行的 decode batch。
// 只有 decode 真的会执行时才拦截 prefill：否则 step 无法推进，窗口永远不会结束。
bool blocked = false;
for (size_t dp_idx = 0; dp_idx < planning_batch.dp_batches.size(); ++dp_idx) {
  const size_t decode_num = planning_batch.dp_batches[dp_idx].running_reqs.size();
  if (decode_num == 0 || decode_num < batch_scheduler_config_.prefill_decode_interval_min_bs) {
    continue;
  }
  interval_blocked_dps.insert(dp_idx);
  blocked = true;
}
if (!blocked) {
  // decode 数不足 min_bs 或没有 decode 时窗口作废，下一次 prefill 立即放行。
  last_prefill_schedule_step_.reset();
  return;
}
```

`ArmPrefillDecodeInterval`（`:196`）：`interval == 0` 或 `interval_held` 为真时直接返回；否则若任一 DP 的 `running_reqs` 含 prefill 请求，记录当前 step。

### 3.3 核心逻辑（节选，`continuous_batching_backend.cpp:160-190`）

```cpp
// 此时 running_reqs 只含本轮已规划的 decode（prefill 尚未加入），即本 step 实际执行的 decode batch。
// 只有 decode 真的会执行时才拦截 prefill：否则 step 无法推进，窗口永远不会结束。
bool blocked = false;
for (size_t dp_idx = 0; dp_idx < planning_batch.dp_batches.size(); ++dp_idx) {
  const size_t decode_num = planning_batch.dp_batches[dp_idx].running_reqs.size();
  if (decode_num == 0 || decode_num < batch_scheduler_config_.prefill_decode_interval_min_bs) {
    continue;
  }
  blocked_prefill_dps.insert(dp_idx);
  blocked = true;
}
if (!blocked) {
  // decode 数不足 min_bs 或没有 decode 时窗口作废，下一次 prefill 立即放行。
  last_prefill_schedule_step_.reset();
  return;
}
```

`ArmPrefillDecodeInterval`（`:196`）只做两件事：`interval_held` 为真时直接返回；否则若任一 DP 的 `running_reqs` 含 prefill 请求，记录当前 step。

### 3.4 迭代记录

| 版本 | min_bs 依据 | 测量（ON Average TPOT） | 结论 |
|---|---|---|---|
| v1（测量时） | 本 step 规划的 decode | 0.03593、0.03643 s | 采用 |
| v2 | 存活 decode（`dp_state.decoding_reqs`，排除 aborted / stopped） | 0.03556、0.03822 s；对照 0.03762、0.03775 s，−2.1%（n=2，不作结论） | 回退。存活 decode 数可能 ≥ min_bs，但本 step 实际没有可执行的 decode；此时 prefill 被拦截，step 无法 launch，窗口不推进。理论风险，未在实验中复现 |
| v3（当前） | 本 step 规划的 decode（与 v1 判定逻辑相同） | 0.03601、0.03701、0.03500 s | 采用。v1 与 v3 的 ON 数据合并统计，见 6.3 |

v1 到 v3 之间，生产代码的判定逻辑只在 v2 处变化过。

### 3.5 与 sglang 的对应

| sglang（`python/sglang/srt/…`） | KsanaLLM | 差异 |
|---|---|---|
| `managers/scheduler.py:1484-1497` `_arm_prefill_decode_interval`：调度 prefill batch 时 `remaining = interval` | `ArmPrefillDecodeInterval`（`continuous_batching_backend.cpp:193`） | 计数单位不同：sglang 计调度轮，KsanaLLM 计逻辑 step |
| `managers/scheduler.py:1465-1481` `_should_defer_prefill`：`batch_size < min_bs` 或 `nothing_decodes` 时不延迟 | `BlockPrefillInDecodeInterval`（`continuous_batching_backend.cpp:160`） | 等价。sglang 用 running batch，KsanaLLM 用本 step 规划的 decode |
| DP attention 下 interval 跨 rank 同步（`require_mlp_sync`） | 窗口全局，min_bs 按 DP；任一 DP 被拦截时不重新武装窗口 | 仅单测覆盖 DP=2，未在真实模型验证 |
| `arg_groups/model_overrides/qwen3_vl.py:127-128`：Qwen3-VL（Hopper）默认 22 | 默认 0，不做模型级覆盖 | 本实现不改模型默认值 |

## 4. 具体实施（`aa28376c` 中的位置）

| 文件 | 位置 | 改动 |
|---|---|---|
| `csrc/configure/schedule_config_parser.h` | `:114-118` | `BatchSchedulerConfig` 新增 `prefill_decode_interval`、`prefill_decode_interval_min_bs` |
| `csrc/configure/schedule_config_parser.cpp` | `:686-698` | 解析两项配置；非 EDS 时 ERROR 并回退为 0 |
| `csrc/configure/schedule_config_parser.cpp` | `:676-689` | `min_bs <= max_batch_size` 校验；`interval==0` 时配置 `min_bs` 打印 WARNING |
| `csrc/configure/schedule_config_parser.cpp` | `:2255-2259`（`SetPipelineConfig`） | 与 `pp_multibatch_wb_strategy` 互斥检查 |
| `csrc/batch_scheduler/event_driven_scheduler/continuous_batching_backend.h` | `:10`、`:43-48`、`:63` | include `<optional>`；两个方法声明（含 `interval_blocked_dps` / `interval_held` 参数）；窗口状态 |
| `csrc/batch_scheduler/event_driven_scheduler/continuous_batching_backend.cpp` | `:153-160`、`:163`、`:196` | `Schedule()` 调用顺序与独立集合；两个方法实现 |
| `csrc/batch_scheduler/event_driven_scheduler/event_driven_scheduler_test.cpp` | `:26-95`、`:122-170` | hook 增加 cancel 计数与最长窗口长度断言；fixture 支持 `dp_num_`；新增 4 个用例（单 DP ×2、DP=2 ×2） |
| `csrc/configure/schedule_config_parser_test.cpp` | `:2037-2058` 附近 | 新增 PP 互斥的 Rejects / Accepts 两条用例 |
| `build/dsv41_kunlun.yaml`（被 `.gitignore` 忽略，不入库） | `:36-37` | 服务配置，见下 |

调度器与 executor 没有改动。`ContinuousBatchingBackend::Schedule()` 的顺序为：

```
ScanAbortedPreprocessingReqs → ProcessDecodingQueue → BlockPrefillInDecodeInterval → ProcessPrefillingQueue → ArmPrefillDecodeInterval
```


验证时使用的配置片段：

```yaml
setting:
  batch_scheduler:
    scheduler_type: 1
    split_fuse_token_num: 8192
    prefill_decode_interval: 4          # 验证值；当前文件为 16，见 7.7
    prefill_decode_interval_min_bs: 32
```

## 5. 验证

### 5.0 本轮修改（MR !94 评审意见处理）后的状态

本轮按 MR !94 的评审意见修改了调度器、配置解析与单测（见第 4 节），**修改后尚未编译，也未运行单测与服务**。下表 5.1 中的结果仅对应修改前的版本（`aa28376c` 时的实现），不能视为当前代码的验证结论。

| 项目 | 状态 |
|---|---|
| 编译（`make -j`） | **未执行**（本机无 `build/` 目录，依赖 CUDA/昆仑环境） |
| 新增/既有单测 | **未执行**。新增用例：`PrefillDecodeIntervalMultiDpTest`、`PrefillDecodeIntervalMultiDpMinBsTest`、`PrefillDecodeIntervalRejectsBucketedPpBalance`、`PrefillDecodeIntervalAcceptsWithoutBucketedPpBalance` |
| 非 EDS 回退、`min_bs` 超限校验 | 仅代码审查，**未设计单测**（需要真实模型目录，现有 yaml 级 fixture 不便复用） |

### 5.1 结果（修改前版本）


| 项目 | 方法 | 结果 | 证据（`build/` 下） |
|---|---|---|---|
| 编译 | `make -j` | 通过（exit 0） | `make_planned_v3.log`、`make_restored3.log` |
| 新增单测 | `EventDrivenSchedulerTest.PrefillDecodeInterval`、`PrefillDecodeIntervalMinBsTest` | 2/2 通过。两个用例分别统计到 16、14 个窗口内 decode step | `pd_interval_unit_test5.log` |
| 全套单测 | `EventDrivenSchedulerTest.*` | 16/16 通过（含既有 14 个） | `event_driven_suite3.log` |
| 变异检验 | 注入“不阻塞 prefill”变异，重编库后运行 | 新用例失败，共 13 条 `prefill admitted inside the decode-only window`；恢复后通过 | `pd_interval_mutant3.log`、`make_mutant3.log` |
| 配置校验 | `scheduler_type: 0` 且 interval=4 时启动 | 启动期报错：`requires setting.batch_scheduler.scheduler_type=1 (EVENT_DRIVEN)` | 会话记录 |
| 服务 | `sh -x run_kunlun_dsv41.sh`（XPU 0–3，端口 10910） | 启动正常；聊天请求返回语义正确的回答；引擎日志无 FATAL / CHECK。ON 时出现 `Hold prefill in decode interval` 日志，OFF 为 0 | 会话记录 |
| 性能 | 见第 6 节 | — | `v3_on_r{1,2,3}.log`、`v3_off_r{1,2,3}.log` |

### 5.2 测试环境注意事项

- 测试配置 `examples/llama7b/ksana_llm.yaml` 的 `model_dir` 为 `/model/llama-hf/7B/`，fixture 只需要其中的 `config.json`，不需要权重。本机没有该路径，因此在私有 mount namespace 中挂载一个 llama-7B config（内容与 `csrc/configure/environment_test.cpp` 中的相同），宿主机未留下挂载。
- 既有 `EventDrivenSchedulerTest` 在该环境下有两个问题。一是配置缺失，启动期失败。二是 fixture 未设置 `attn_backend_config.block_token_num`，`ProcessPrefillingQueue` 中的除法（`continuous_batching_backend.cpp:714`）触发 SIGFPE。两者都与本功能无关。本次只在 fixture 中补上了 `block_token_num`（`event_driven_scheduler_test.cpp:89`）。
- 构建树为 `WITH_TESTING=OFF`，没有 make 测试目标。测试 TU 用构建树中已生成的 `flags.make` 手动编译，并用 `link.txt` 链接。
- 新增用例的 hook 为近似判定：prefill 判定为 `kv_cached_token_num < input_tokens.size()`，窗口步数按 launch 次数计。

## 6. 性能

### 6.1 测量协议

- 同一台机器，4 张 P800（XPU 0–3），TP=4。同机另有其它服务在运行（测量时 10911 上有服务），其负载未控制。测量期间 loadavg 只采样了两次（约 7.5 与 20.6），波动较大。
- 模型：DeepSeek-V4.1-Flash-1017-INT4；`enable_kunlun_mixed_forward: true`；`split_fuse_token_num: 8192`；`enable_auto_prefix_cache: true`。
- 对照：ON 为 `prefill_decode_interval: 4`，OFF 为 `0`，其余配置（含 `min_bs: 32`）相同。
- 每个 arm 冷启动服务。每次 bench 前 `POST /clear_cache` 清空前缀缓存。
- 负载：`benchmark_throughput_openaiapi_cache.py`，openai-chat，`--stream`，`--request_rate 1.75`，`--prompt_num 200`，`--max_new_tokens 4096`，输入 `requests_300-32k_filtered.csv`（文件名标注 32k）。
- 采集时间：2026-11-05 22:45–23:25（CST）。

### 6.2 结果（v3，每侧 3 次）

| 指标 | OFF 均值 | ON 均值 | 变化 | OFF 区间 | ON 区间 |
|---|---|---|---|---|---|
| Average TPOT | 0.03816 s | 0.03601 s | **−5.6%** | 0.03772–0.03860 | 0.03500–0.03701 |
| Average ITL | 0.09338 s | 0.09120 s | −2.3% | 0.09177–0.09422 | 0.09023–0.09232 |
| Median TPOT | 0.03068 s | 0.02990 s | −2.5% | 0.02987–0.03115 | 0.02980–0.02998 |
| P99 TPOT | 0.23454 s | 0.23407 s | −0.2% | 0.21831–0.26332 | 0.21678–0.26380 |
| Average TTFT | 0.4423 s | 0.5973 s | **+35.0%** | 0.441–0.443 | 0.580–0.614 |

### 6.3 统计

- v3 三对三：Average TPOT 区间不重叠。置换检验中，6 个值取 3 个的 20 种分组里只有 2 种能完全分开，p ≈ 0.10（双侧）。样本太少，单独不足以下结论。
- 合并 v1 的两次 ON 与两次 OFF（判定逻辑相同，见 3.4）得到五对五：Average TPOT 均值 OFF 0.03815 s、ON 0.03608 s，**−5.4%**，区间完全不重叠。置换检验 252 种分组中只有 2 种能完全分开，p ≈ 0.008（双侧）。
- TTFT 上升 35–37%，与 prefill 被推迟一致（定性）。由代码推断：长 prompt 的每个 chunk 都会重新武装窗口，K 个 chunk 的 prefill 约需 K×(N+1) 个 step。该推断未直接计数验证。
- 中位数与 P99 TPOT 没有可靠变化。

### 6.4 被排除或不作结论的数据

- 未清前缀缓存的重复 OFF 运行：TPOT 0.01474 s、TTFT 0.118 s，前缀缓存命中，不可比。
- 一组 OFF 对照实际由 ON 服务响应（端口 10910 仍被占用），已作废。随后用监听进程 PID 校验后重测，同名日志已被有效结果覆盖。
- v2（存活 decode 判定）两次 ON：−2.1%，n=2，属于噪声水平，不作结论。

## 7. 风险、限制与未验证项

1. **精度未评测。** 调度改变了 batch 组成，理论上可能带来数值差异，需用 `ksana-eval` 确认。
2. **机制未 profile。** TPOT 下降是否来自 decode-only step 更短，尚未用 profile 对比 mixed step 与 decode-only step 的耗时确认。
3. **当前分支未验证。** `aa28376c` 基于 `tencent-origin/master`，与测量基线相差 50 个文件。编译、单测、bench 都需要在该分支上重做。
4. **未覆盖的组合：**
   - DP attention > 1 的真实模型验证（窗口全局、min_bs 按 DP；已有 DP=2 单测，但未在 DeepSeek-V4.1 上跑通）；
   - PP > 1 的非桶式多 slot；
   - `enable_executor_build_ahead`：一次规划会评估多个候选 step，窗口与未发射计划之间的交互未验证；
   - speculative decoding（当前配置为 `enable_speculative_decoding: false`）。
5. **负载相关。** bench 为固定到达率（测量时 1.75 req/s）。峰值吞吐与饱和 QPS 未测。TPOT 对负载敏感，结论只适用于该负载。
6. **样本量。** 单一 workload、单一模型，v3 每侧 3 次；同机其它服务的负载未控。
7. **当前配置值未测。** `build/dsv41_kunlun.yaml` 的 `prefill_decode_interval` 现为 16，注释仍写 4。验证值是 4。使用 16 需要重新 bench，注释也需同步。
8. **测试判定为近似。** 见 5.2。
9. **宿主机清理。** 测试过程中在宿主机 `/model` 下建过空目录。子目录已删除，`/model` 根目录仍存在（删除被安全策略拦截），需确认后删除。
