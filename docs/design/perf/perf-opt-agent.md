# 自动化性能优化 Agent 总体方案

> **状态**: 设计稿（尚未实现）  
> **创建时间**: 2026-08-30（2026-08-31 合并 skill 方案：ModelPerf↔nsys 关联、两趟协议、根因树）  
> **问题来源**: 现有 NVTX / ModelPerf / OTel 可人工剖析，但缺少「可复现测量 → 归因 → 候选实现 → 正确性/性能门禁 → 晋升」的闭环；batch 宏观与 nsys 根因也缺少可执行的关联协议。  
> **相关现状**: `csrc/profiler/profile_event.{h,cpp}`、`csrc/batch_scheduler/event_driven_scheduler/model_perf/`、`csrc/runtime/profile_metrics.h`、`csrc/profiler/profiler.{h,cpp}`、`tools/nvtx_analyzer.py`、`examples/model_perf/`

外部参考（工作流与证据 skill，不直接 fork 进 serving 热路径）：

- [mit-han-lab/kernel-design-agents](https://github.com/mit-han-lab/kernel-design-agents)（KDA）：任务契约、独立 workspace、候选账本、小步验证
- [mit-han-lab/ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill)：Nsight Compute 采集 / 解析 / 六维分析 / 诊断 playbook
- [mit-han-lab/KernelWiki](https://github.com/mit-han-lab/KernelWiki)：Hopper/Blackwell kernel 知识库与查询脚本

---

## 1. 背景与目标

### 1.1 现有能力能做什么

过时入口（ScheduleEventTracer、`tools/model_performance`）已下线。KsanaLLM 仍保留三条互补采集面，覆盖「固定 shape 的算子墙钟」「整进程时间线 + kernel 名」「线上 SLA」，但都是**给人看的原始证据**，不是给 Agent 的闭环输入。

```
┌─────────────────────────────────────────────────────────────────────────┐
│  采集面（已有）                                                          │
│                                                                         │
│  ModelPerfBackend          ENABLE_PROFILE_EVENT + nsys     OTel         │
│  ENABLE_MODEL_PERF=1       PROFILE_EVENT_SCOPE             REPORT_METRIC│
│  固定 batch / 可复现 token  NVTX range → GPU kernel        TTFT/TPOT    │
│  attn/ffn/自定义 op JSON   tools/nvtx_analyzer.py          调度队列时长 │
│  engine 调度、executor 算子  必须采集进程树内全部 executor              │
└─────────────────────────────────────────────────────────────────────────┘
        │ 人工解读 nsys GUI / JSON / 指标
        ▼
   工程师改 kernel / 融合 / 调度  →  再测一遍（无账本、无门禁、无晋升规则）
```

| 能力 | 入口 | 输出 | 在闭环中的角色 | 缺口 |
| --- | --- | --- | --- | --- |
| ModelPerf | `ENABLE_MODEL_PERF` + `MODEL_PERF_CONFIG` | `model_perf_result.json`（`batch_id`、`schedule_forward_interval_ns`、`forward_time_ns`、`ops.*.cumulative_time_ns`） | **宏观主循环**：选 batch、选桶、A/B 验收 | JSON 无 kernel 名、无 SM/DRAM；`MODEL_PERF_OP_*` 会 `DeviceSynchronize`，**不能当生产吞吐** |
| NVTX + nsys | `ENABLE_PROFILE_EVENT=1`（须被子进程继承） | nsys-rep / sqlite | **深入根因**：重叠、bubble、kernel 归属 | 算子在 **executor** 上，不能只 profile engine；无自动选父事件 / 分 prefill·decode |
| nvtx_analyzer | `tools/nvtx_analyzer.py` | 控制台 / CSV kernel 表 | 多进程 trace 已按 `globalPid` 关联 CUPTI | 需人手 `--parent/--tid`；无按 rank 拆分的 JSON |
| OTel | `REPORT_METRIC` | 导出 URL | 晋升前 sanity / 线上回归，**非内循环指标** | 不可复现 shape |
| is_profile_mode | `RuntimeConfig::is_profile_mode` + `g_profile_layer_forwarding_round` | 同一层循环多次 | 给 nsys/ncu 拉长单层，不是 ModelPerf 替代品 | 仓内 serving 无稳定打开入口 |

关联协议的语义前提：

- ModelPerf 在 `InferenceEngine::Start()` **替换 warmup**，跑完 JSON **退出、不接 RPC**，适合有界 session。
- `MODEL_PERF_OP_END` 默认 `DeviceSynchronize()`：数字是「可测算子时间」，会毁掉 overlap。
- 粒度：`attn`/`ffn` 是整段 MHA/MLA 与 `CommonMlp` 的桶；NVTX 在 MoE 内已拆成 `MOE`、`expert_gate`、`CommonShareMlp*`、`AllReduce_*`。**宏观桶对细 range 是 1 对 N**。
- 今日缺口：`MODEL_PERF_OP` 包住 attn/ffn 处 **多数没有同名 NVTX**，名字桥见 §3。

使用说明：[`examples/model_perf/README.md`](../../../examples/model_perf/README.md)、[`tools/nvtx_analyzer_readme.md`](../../../tools/nvtx_analyzer_readme.md)、[`docs/ksana_env_guide.md`](../../ksana_env_guide.md)。

**结论：缺的不是「再埋一个 timer」，而是任务契约、ModelPerf↔nsys 关联、归因图、kernel 深剖、候选账本与双门禁。**

### 1.2 一句话目标

> **在不改正常 serving 语义的前提下，构建独立的 Perf Opt Agent：用 ModelPerf 钉死可复现 batch 与算子桶，用 nsys+NVTX 在同构负载上做无额外 sync 的根因分析，用 NCU+KernelWiki 只处理被钉死的 kernel；晋升只认同一套 ModelPerf 回归与正确性门禁。**

### 1.3 非目标

- 不替代线上 OTel，也不把 Agent 接到生产流量上自动改代码。
- 不把 `MODEL_PERF_OP_*` 的同步计时当成 QPS / SLO。
- **不把 ModelPerf 与 nsys 的纳秒直接相减当作「对上了」。**
- **不在默认同步的 ModelPerf 同一趟 run 上做 overlap 结论。**
- 第一期不自动 merge、不自动改调度策略；默认产出报告 + 可选 kernel/融合候选，晋升靠人工 PR。
- 不在本仓 vendoring KernelWiki 语料；上游 skill 本机 symlink / submodule。

### 1.4 进程拓扑：算子分析必须覆盖全部 executor

生产与 ModelPerf 共用 `python/serving_server.py`：

```
serving_server.py（engine 进程，KsanaService）
  ├─ init_ipc / 调度 / ModelPerfBackend::StartPerf
  └─ torch.multiprocessing.spawn(start_executor) × N
        executor[rank_id]  ── GPU rank_id（torch.cuda.set_device）
        InferenceSupervisor(is_engine=false) → InitExecutor → BlockingForever
```

- **engine**：几乎无模型 CUDA kernel；负责 IPC、`WaitAllExecutorsReady`、下发 `ScheduleOutput`。`ENABLE_MODEL_PERF` 在 engine 驱动批次，**forward 发生在 executor**。
- **executor**：一进程一卡；`PROFILE_EVENT_SCOPE`、kernel launch、NCCL 都在这里。`KSANA_EXECUTOR_ID` 在 spawn 前写入；NVTX payload 的 `iValue` 带 rank（`ProfileEvent::PushEvent`）。
- **spawn 而非 fork**：`mp.set_start_method('spawn')`。`nsys --trace-fork-before-exec` **不够**。`ENABLE_PROFILE_EVENT` 必须在 spawn **之前** export，使子进程继承 nsys 注入环境（如 `CUDA_INJECTION64_PATH`）。

因此 L2/L3 **禁止**写成「nsys 包住同一个 ModelPerf 单进程」。正确对象是：**engine 父进程 + 其 spawn 出的全部 executor**；分析按 rank / GPU / `globalPid` 切开，禁止混成一条伪单卡时间线。禁止 `CUDA_VISIBLE_DEVICES=0` 单卡冒充 TP>1。

---

## 2. 与 KDA 的映射

KDA 把长期优化拆成 **编排、证据、知识**。本仓不引入 Humanize 硬依赖；用 Cursor/Claude skill + `tools/perf_agent/` 即可。

| KDA 层 | 上游产物 | Ksana |
| --- | --- | --- |
| 编排 | 独立 workspace、task contract、`docs/draft.md`、`candidates.jsonl` | Layer 0 + `runs/<id>/`；未写 draft 不得改代码 |
| 证据（系统） | （KDA 以 NCU 为主） | nsys + `nvtx_analyzer`：进程树、按 rank 切开 |
| 证据（kernel） | [ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill)：helpers、六维分析、playbook | 仅当 nsys 钉死 1～3 个 kernel；**直接调用 skill helpers** |
| 知识 | [KernelWiki](https://github.com/mit-han-lab/KernelWiki)：`query.py` / `--symptom` | 算子改写先例；**禁止**回答调度 / DeepEP |
| 知识（框架） | — | `nvtx_catalog.yaml` / `kernel-map.yaml`：NVTX↔ModelPerf op↔源文件 |

铁律：**Profile → Diagnose → Plan，禁止先猜再 profile。**  
KDA 踩过的坑：基线不可被 Agent 改写成自己的第一版；验证器与写代码角色隔离。

安装（与 [KDA README](https://github.com/mit-han-lab/kernel-design-agents) 相同）：

```bash
mkdir -p ~/.claude/skills ~/.cursor/skills
git clone https://github.com/mit-han-lab/ncu-report-skill.git ~/.claude/skills/ncu-report-skill
git clone https://github.com/mit-han-lab/KernelWiki.git ~/.claude/skills/KernelWiki
ln -s ~/.claude/skills/ncu-report-skill ~/.cursor/skills/ncu-report-skill
ln -s ~/.claude/skills/KernelWiki ~/.cursor/skills/KernelWiki
```

角色拆分（同一会话可串，prompt 隔离）：

| 角色 | 对应 skill | 允许 | 禁止 |
| --- | --- | --- | --- |
| `perf-orchestrator` | `.cursor/skills/perf-orchestrator` | 跑 L1/L2/L3，写 `runs/<id>/` | 改模型/kernel 代码 |
| `perf-attribution` | `.cursor/skills/perf-attribution` | 读 JSON/nsys 摘要，写 `hotspots.json` | 改代码 |
| `ncu-report-skill` | 上游 | NCU 与诊断报告 | 改调度 |
| `kernel-opt-loop` | `.cursor/skills/kernel-opt-loop` | 改白名单内 kernel/融合，跑双门禁 | 改调度语义（除非契约允许） |

---

## 3. ModelPerf 与 nsys 如何关联

两边**对不上数字，但对得上「哪一个 batch、哪一类 op」**。ModelPerf 负责选出要剖的对象；nsys 必须在**同构负载、关闭 ModelPerf 同步计时**的另一趟里做根因。

### 3.1 关联什么、不关联什么

| 允许 | 禁止 |
| --- | --- |
| **身份**：同一 `WorkloadIdentity` | 用 `ops.attn.mean` 去减某个 kernel 的 GPU ns |
| **范围**：同名 NVTX 父 range ↔ ModelPerf op 桶（1 对 N） | 默认同步 ModelPerf 与 nsys overlap 混在同一趟 |
| **结构**：两边 `ffn` vs `attn` **占比排序**一致 | 把 HTTP 随机流量的 nsys 接到某个 `batch_id` |
| **决策**：ModelPerf 选 `(batch_id, op)`，nsys 解释该桶 | 未对齐 workload 时输出 RCA 卡 |

### 3.2 主键：WorkloadIdentity

每一份 ModelPerf JSON 与每一次 nsys run 携带同一张卡（`identity.yaml` + `REPORT.md`）：

```text
WorkloadIdentity
  git_commit
  runtime_yaml 及关键键（scheduler_type, max_step_tokens, attn_data_para_size）
  model_path / dtype
  batch_id                         # 宏观主键
  token_seed
  形状：各 req 的 (input_token_len, query_token_num, req_num, dp_id)
  timing_mode: sync | unsync
```

- **Run M** 只改代码/配置，不改这张卡。
- **Run N** 必须复制：`batch_config` **只保留该 `batch_id`**。
- Join 靠可复现形状，不是墙上时钟。多份 nsys-rep 用 NVTX 父事件（如 `CommonModel_Forward_rank*`）对齐相对时间。

### 3.3 名字桥：op → NVTX 父 range → kernel

建议 NVTX **父 range 名 = ModelPerf op 名**（`attn` / `ffn` / `ForwardProfileOpRegistry` 注册名）。`ENABLE_PROFILE_EVENT` 未开时 Push 仍为空。

| ModelPerf 字段 | 必须有的 NVTX 父 range | 已有子 range（下钻） | nsys 关注 |
| --- | --- | --- | --- |
| `schedule_forward_interval_ns` | `Engine.HandleSchedule.Dispatch` → `CommonModel_Forward_*` 之前 | `StartPrepareReqs`、`PreparePrefill`、`PrepareKVCacheBlocks` | CPU / H2D |
| `forward_time_ns` | `CommonModel_Forward_rank*` | 全部子 range | 整次 forward |
| `ops.attn` | **新增** `attn`（与 `MODEL_PERF_OP` 同一对括号） | indexer / `PrepareFlashMla` 等 | flashinfer / MLA |
| `ops.ffn` | **新增** `ffn`（包住 `CommonMlp` / `mlps_->Forward`） | `MOE`、`CommonShareMlp*`、`expert_gate`、`AllReduce_*`、`add_layer*` | grouped GEMM、NCCL、memcpy |
| 自定义 Register | 同名 NVTX | 模型已有细 range | kernel 表 |

可选 message 带 `batch_id`：`ffn@prefill_2req_dp0`。

关联脚本 `correlate_nvtx_cuda.py`：

1. 用父 range `attn`/`ffn` 切时间片。
2. 片内汇总子 NVTX、top kernel、compute vs NCCL overlap。
3. **结构一致性**：ModelPerf `ffn_frac = ffn/(attn+ffn)` 与 nsys `GPU_time(in NVTX ffn)/GPU_time(in CommonModel_Forward)` **排序须一致**；相对差可先容忍 0.2。**排序相反 → RCA 作废。**

Nsys 分析五维（不要抄 NCU 的 occupancy/stall）：NVTX 占比；range 内 top kernel；compute vs NCCL/memcpy 重叠；range 内 GPU idle；CPU vs GPU（`Engine.HandleSchedule.*` 是否挡住 launch）。

### 3.4 两趟协议（宏观 / 深入禁止混跑）

| 档 | 别名 | 内容 | 用途 |
| --- | --- | --- | --- |
| **L1** | Run M | 仅 ModelPerf，`ENABLE_PROFILE_EVENT` 关，`timing_mode=sync` | 宏观选点与晋升数字 |
| **L2** | Run N | 同构 `WorkloadIdentity` + NVTX + 进程树 nsys；**关闭** op 级 `DeviceSynchronize` | 根因：重叠 / 空隙 / top kernel |
| **L3** | Run K | 仅 `hotspots.json` 指定的 rank + kernel regex；ncu 只包该 executor | stall / occupancy / 源码行 |

```
Run M  ENABLE_MODEL_PERF=1，全 suite，ENABLE_PROFILE_EVENT 关
       → JSON → (batch_id, op, 假设)

Run N  同一 WorkloadIdentity，仅该 batch_id
       ENABLE_PROFILE_EVENT=1（spawn 之前 export）
       不要 ENABLE_MODEL_PERF，或 sync_ops=false / timing_mode=unsync
       nsys -t cuda,nvtx 包住 engine+executors；warmup 后再采 1～2 个 stat 轮
       → runs/<id>/nsys/

Run K  （可选）nsys 钉死 1～3 个 kernel 且各 rank 形态一致
       ncu-report-skill + KernelWiki；ncu 只包 hotspot rank
```

把 nsys 套在默认同步 ModelPerf 上，时间线会被每卡 `DeviceSynchronize` 拉齐，overlap 与跨 rank 对比无意义。

### 3.5 根因树（ModelPerf 分支，nsys 验叶）

对每个 `batch_id`（相对 `forward_time_ns` 或相对基线 Δ）：

```
schedule_forward_interval / forward_time 偏大？
  是 → Run N 滤 HandleSchedule / Prepare* → 调度/KV/H2D，默认不改代码
  否 → 看 ops 占比

attn 主导？
  是 → 父 range=attn → flash/MLA/indexer
  否 → ffn 主导 → 父 range=ffn
         ├─ MOE 与 nccl 时间片不相交 → 通信/stream
         ├─ CommonShareMlp_sync 本可 async → 共享专家重叠
         ├─ 单一 grouped GEMM 占比高且各 rank 形态一致 → L3
         └─ Memcpy（如 Dsv4LayerForward_Memcpy_*） → DP/EP 拼回

跨 rank 同名 kernel dur 差超阈值？
  → 先查 dp_batches / 路由，不要立刻 ncu

count 与层数不一致 / stddev 过大？
  → 先修埋点、warmup、max_step_tokens skip，不要开 nsys
```

每条叶对应 **一条** 有界动作，再回到 **Run M 全 suite** 验收。nsys 不是合入闸门，只是「为什么改这里」的证据。

停机：最多 N 轮（建议 5）；边际收益低于阈值；正确性失败立即回滚。

### 3.6 工作实例（DSV3 prefill）

1. Run M：`prefill_2req_dp0` 上 `ffn` 占 `forward_time` ~70%，相对基线 +15%，`attn` 与 `schedule_forward_interval` 稳定。
2. 假设：ffn 桶，通信或 MoE GEMM。
3. Run N：父 range `ffn` 内 `MOE` 与 `ncclDev*` 不相交，`CommonShareMlp_sync` 在 `MOE` 之后。
4. 动作：共享专家走 secondary stream（已有 `CommonShareMlp_async`）——一次只改这一处。
5. 再 Run M：看 `ffn.mean` / `forward_time`；仅在还需证明 overlap 时抽查 nsys。

---

## 4. 能力分层：Agent 还需要什么

对照 KDA 最小流（契约 → workspace → 小步实现 → 验证 → 账本），已有采集只作为 L1/L2 后端。

### 4.1 Layer 0 — 任务契约

| 字段 | 说明 |
| --- | --- |
| `objective` | 例如「`decode_bsz32_ctx4k` 的 `forward_time_ns.mean` 相对 baseline 降 ≥8%」 |
| `workload` | ModelPerf `batch_id` 列表 + runtime yaml + 模型路径 + TP/DP/EP |
| `phase` | `prefill` / `decode` / `mixed` |
| `allowed_surface` | `kernel` / `fusion` / `launch_config` / `framework`（默认禁止改调度器） |
| `validation_cmd` | 固定 seed 的 token / logits |
| `evaluation_cmd` | 同一套 `MODEL_PERF_CONFIG` |
| `promotion` | 正确性通过 **且** 目标 batch 改善超阈值，回归集无超阈恶化 |
| `hardware` | GPU / SM / CUDA / ncu 版本（sm_90 vs sm_100 指标名不同） |
| `profile_ranks` | nsys 默认 `all`；ncu 默认计算时间中位数所在 rank |

没有契约，Agent 会在「猜 kernel」和「改无关代码」之间游荡。

### 4.2 Layer 1 — 测量编排

建议落在 `tools/perf_agent/`，不进 `csrc` 热路径。

1. **独占 GPU + 固定环境**：记录 git SHA、yaml、env、时钟、GPU 型号；拒绝与 serving 混跑。
2. **一次 run 一个目录**（禁止复用）：

   ```text
   runs/<run_id>/
     contract.yaml
     identity.yaml              # WorkloadIdentity
     env.json
     executor_map.json          # rank → pid、gpu、globalPid
     model_perf_result.json     # 仅 Run M
     nsys/
       report.nsys-rep
       by_rank/rank{N}.json
       nvtx_summary.json
     ncu/rank{N}/               # 仅 Run K
     hotspots.json
     attribution.md
     REPORT.md
   ```

3. **三档采集按成本升级**（不要默认全开 ncu）：见 §3.4。L1 的 `forward_time_ns` 可作趋势，**不能替代**各 GPU 的 kernel 时间线。
4. **NVTX catalog**：扫描 `PROFILE_EVENT_SCOPE` 生成 `nvtx_catalog.yaml`（事件名 → 源文件 → 建议 children / dur 窗口）。
5. **Workload 生成器（二期）**：从线上 trace 抽样成 `batch_config.json`。
6. 编排器在 `Σ(query_token_num × req_num) > max_step_tokens` 时 **失败**，禁止静默 skip batch。

#### 4.2.1 多 executor 的 nsys / ncu 怎么采

**L2 首选：父进程注入 + 一份进程树报告（不要带默认同步 ModelPerf）**

```bash
ENABLE_PROFILE_EVENT=1 \
nsys profile \
  --trace=cuda,nvtx \
  --gpu-metrics-device=all \
  --sample=none \
  --force-overwrite=true \
  -o runs/<id>/nsys/report \
  python serving_server.py --config_file ...
```

同构负载：单 `batch_id` 的 ModelPerf 且 `sync_ops=false`，或等价 serving 配方。若必须 `ENABLE_MODEL_PERF=1`，**必须** `sync_ops=false`。

编排器导出 sqlite 后 **必须校验**：`CUPTI_ACTIVITY_KIND_KERNEL` 中 distinct `globalPid`（或 GPU id）数量 ≥ executor 数。少于预期则 **run 失败**，不得拿 engine 空 kernel 表归因。

`nvtx_analyzer` 已按 `globalPid` 过滤 correlationId。需补：

| 增强 | 原因 |
| --- | --- |
| `--json-out`、`--rank` / `--pid` 与 `by_rank` | 不要把所有 GPU kernel 加总成伪单卡占比 |
| NVTX payload rank 或 `KSANA_EXECUTOR_ID` 对齐 `executor_map.json` | 避免解析日志 |
| 跨 rank 表：同名 kernel 的 max/min/stddev | TP 应对称；差异大 → 先查 imbalance/通信 |

**L2 回退：每 executor 一份 report**

若本机 nsys 对 `mp.spawn` 丢子进程，在 `start_executor` 增加可选包装（默认关闭）：

- 更稳的是 **nsys launch 会话**，或对每个 executor 显式 `CUDA_INJECTION`。
- 落点：`python/serving_server.py` 的 `start_executor`，不进 `csrc`。
- 多份 `rank{N}.nsys-rep` 时先逐 rank 再 merge；跨 rank 用 NVTX 父事件对齐，不用绝对时间。

**不可行或默认禁止**

- 只 nsys engine。
- 只跑单 executor 冒充 TP>1。
- `--trace-fork-before-exec` 当作已覆盖 spawn。

**L3 ncu：单 rank 深剖，全 rank 仍要活着**

```text
KSANA_NCU_RANK=0
ncu --set full --kernel-name-base regex:<filter> \
    --target-processes application-only \
    -o runs/<id>/ncu/rank0/full \
    <仅包装该 executor 的入口>
```

- 其它 rank **不要**套 ncu，否则 replay 拖垮 NCCL。
- `profile_ranks` 含多个 rank 时 **串行多次 L3**。
- DP/EP 且 `dp_id` 不对称时，`hotspots.json` 必须带 `rank`。

### 4.3 Layer 2 — 归因引擎

**输入**：`model_perf_result.json` + `nsys/by_rank/*.json` + `nsys/nvtx_summary.json`。  
**输出**：`attribution.md` + `hotspots.json`：

```json
{
  "batch_id": "decode_bsz32_ctx4k",
  "forward_time_ns_mean": 12000000,
  "op_share": { "attn": 0.41, "ffn": 0.48 },
  "ranks_profiled": [0, 1],
  "rank_imbalance_pct": 3.2,
  "kernels": [
    {
      "rank": 0,
      "nvtx": "dsv4_mqa_layer",
      "name": "flash_fwd_...",
      "gpu_ms": 4.2,
      "pct": 0.35,
      "phase": "decode"
    }
  ],
  "suspect_class": "compute_kernel",
  "next_action": "ncu_kernel",
  "ncu_rank": 0,
  "ncu_filter": "regex:flash_fwd|mqa"
}
```

归因规则（优先级从高到低，写进 playbook，禁止空猜）；细节分支见 §3.5：

1. **调度空隙**：`schedule_forward_interval_ns / forward_time_ns` 高 → `framework/scheduler`，默认只报告。
2. **算子墙钟**：`ops.*` 占比高 → 对照同名 NVTX 下 kernel 表；范围内 kernel 时间远小于 op 墙钟 → 怀疑 CPU 或多余 sync。
3. **通信**：NVTX 命中 `AllReduce` / `AllGather` 且 kernel 为 nccl → `comm`，kernel Agent 停手。
4. **跨 rank 失衡**：同名计算 kernel dur 差超阈 → 先查 DP / `dp_batches` / 路由。
5. **Launch / 小 kernel 爆炸** → `fusion/launch`。
6. **单一大 kernel**（各 rank 形态一致）→ L3；`ncu_rank` 取计算时间中位数所在 rank。

L1 的 `ops` 只用于**相对占比排序**。晋升数字以 L2 无额外 sync 的 GPU wall-clock（nvtx_analyzer parent GPU dur）或 `sync_ops=false` 后的 `forward_time_ns` 为准。

### 4.4 Layer 3 — Kernel 深剖（对齐 ncu-report-skill）

当 `next_action == ncu_kernel` 时，**不要重造 NCU 流程**。把 ncu-report-skill 装到 `~/.claude/skills/`，Ksana 只补适配：

| ncu-report-skill 步骤 | Ksana 适配 |
| --- | --- |
| 独立 `profile/<run>/` | 映射到 `runs/<id>/ncu/` |
| standalone harness | **优先**在选定 executor 上采真实 launch；JIT/Humming 缺 `-lineinfo` 时再抽 harness。不要对 engine PID 跑 ncu |
| `--set full` + source counters | 两份 report；B200 用 sm_100 指标名，H20/H100 走 Hopper 别名 |
| `analyze_reports.py` / stall / PM timeline | 直接调用 skill `helpers/` |
| 六维分析 + playbook | 写入 `runs/<id>/ncu/REPORT.md`，回填 `hotspots.json` 的 `ncu_pattern` |

黄金规则与 skill 一致：**Profile → Diagnose → Plan。**

Ksana 特有坑（`reference/ksana-ncu-issues.md`）：

- Humming / DeepGEMM / Triton：缺 lineinfo 时强制 harness 或 `HUMMING_JIT_LOG` 后单独 `nvcc -lineinfo`。
- `ERR_NVGPUCTRPERM`；ncu 只包装 `KSANA_NCU_RANK`。
- L2/L3 必须关闭 ModelPerf `DeviceSynchronize`。
- 变长序列必须结合 PM sampling。
- ncu replay 会改变该 rank 步进，NCCL 可能等待；L3 数字不作跨 rank 墙钟对比。

### 4.5 Layer 4 — 知识检索（对齐 KernelWiki）

1. **上游 KernelWiki**：`scripts/query.py` / `get_page.py`。不把 `sources/` 拷进本仓。
2. **Ksana Kernel Map**：`docs/design/perf/kernel-map.yaml`

   ```yaml
   - id: dsv4-mqa-decode
     nvtx: [dsv4_mqa_layer]
     source: csrc/modules/attention/dsv4_mqa.cpp
     kernel_regex: ".*"
     wiki_tags: [mla, attention]
     symptoms: [tail-effect, load-imbalance]
   ```

查询顺序：hotspot kernel → kernel-map → KernelWiki `--tag/--symptom` → 引用 page id 与 PR。  
KernelWiki 排除分布式；EP/通信停在 Layer 2 的 `comm`，交给人工。

### 4.6 Layer 5 — 候选实现与账本

每个任务一个独立工作树，禁止在未确认的 serving 分支上连续试错：

```text
task-workspace/
  docs/draft.md
  docs/plan.md
  candidates.jsonl
  benchmark.csv
  runs/
```

循环：写 `draft.md` → 一次一个 candidate → `validation_cmd` → `evaluation_cmd` → 记入账本 promote / revise / reject。晋升默认 **PR + 人工**。

### 4.7 Layer 6 — 双门禁

| 门禁 | 最低要求 |
| --- | --- |
| 正确性 | 固定 `token_seed` greedy；或关键层 logits atol/rtol。MoE 必须固定 seed。投机解码默认第一期不纳入 |
| 性能 | 同一 `batch_config`+yaml；主目标改善 ≥ 阈值；回归集不超恶化阈。须含 L2 GPU dur（无多余 sync） |
| 证据 | promote 必须挂 `hotspots.json`；动过 kernel 必须挂 `ncu/REPORT.md`。无 NCU 不得声称 memory-bound 已优化完 |

---

## 5. 总体架构

```
 Task Contract（Layer 0）
        │
        ▼
 Orchestrator ── Run M（L1 ModelPerf sync）──► model_perf_result.json
        │              选出 (batch_id, op, 假设)
        ▼
        └── Run N（L2 nsys，无 op sync）──► nsys/by_rank/*.json
                        │
                        ▼
                 Attribution（结构一致性）
                  next_action:
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
     framework/comm   fusion      ncu_kernel
     （只报告）              │
                            ▼
                    Run K（L3 ncu + KernelWiki）
                            │
                            ▼
              draft → 单候选 → 正确性 + Run M 回归
                            │
                            ▼
                       人工 PR
```

何时用哪个 skill：

| 触发 | Skill |
| --- | --- |
| 固定 batch 墙钟 / 回归 | orchestrator L1 |
| 已知桶但不知重叠或 kernel | L2 nsys |
| 已钉死单一 CUDA kernel | ncu-report-skill |
| FlashAttention / DeepGEMM / fused MoE 改法 | KernelWiki |
| NVTX 名、调度间隔、Ksana 通信重叠 | nvtx_catalog / kernel-map |

---

## 6. 与现有代码的衔接

### 6.1 原则上不改

- 未设 `ENABLE_PROFILE_EVENT` / `ENABLE_MODEL_PERF` 时 serving 行为；NVTX 零成本早退。
- `REPORT_METRIC` / OTel 语义。
- ModelPerf「替代 warmup、跑完退出」。
- 一卡一 executor；采集包装只加在 `serving_server.py` / `tools/perf_agent`。

ACL 路径当前不执行 `StartPerf()`；闭环先在 NVIDIA GPU 上闭环。

### 6.2 建议增强

| 位置 | 增强 |
| --- | --- |
| `MODEL_PERF_OP` 旁 | 同名 `PROFILE_EVENT_SCOPE("attn"|"ffn"|Register名)` |
| `model_perf_config.json` | `sync_ops`（默认 true）；JSON 标明 `timing_mode` |
| `ForwardProfileOpRegistry` | 可选 dump catalog，与 `nvtx_catalog.yaml` 对表 |
| `tools/nvtx_analyzer.py` | `--json-out`、`--rank`/`--pid`、`by_rank`、imbalance |
| `python/serving_server.py` | spawn 前继承 profile env；可选 `KSANA_NCU_RANK` / nsys 回退；写出 `executor_map.json` |
| `PROFILE_EVENT_SCOPE` | 命名规范；新增事件同步 catalog |
| `is_profile_mode` | 文档化如何为 nsys 单层拉长打开 |
| skip batch | 编排器超 `max_step_tokens` 时失败 |

### 6.3 新建目录

```text
tools/perf_agent/
  orchestrate.py
  attribute.py
  select_hotspot.py
  emit_nsys_job.py
  diff_model_perf.py
  correlate_nvtx_cuda.py
  nvtx_catalog.yaml
docs/design/perf/kernel-map.yaml
.cursor/skills/perf-orchestrator/SKILL.md
.cursor/skills/perf-attribution/SKILL.md
.cursor/skills/kernel-opt-loop/SKILL.md
```

nsys helpers（结构对齐 ncu-report-skill，产物进 `runs/<id>/nsys/`，**不提交** `.nsys-rep` / `.ncu-rep`）：`collect_nsys.sh`、`export_nsys.py`、`overlap_summary.py`、`diff_runs.py`。

---

## 7. 推荐落地阶段

### Phase A / P0 — 证据可脚本化（1～2 周）

- 标准 suite + 每 batch `identity.yaml`。
- `nvtx_analyzer --json-out`；`nvtx_catalog.yaml` 初版（CommonModel / DeepSeek）。
- `orchestrate.py`：L1 + L2 进程树 nsys；校验 executor 数。
- `diff_model_perf.py`、`select_hotspot.py`、`emit_nsys_job.py`。
- TP≥2 的人工 `attribution.md` 样例（含 `by_rank`）。

**验收**：同一 yaml+`batch_config` 连跑两次，`forward_time_ns.mean` 相对差小于噪底；`by_rank` 数量 = device 数；禁止只有 engine 的 nsys 过关。

### Phase B / P1 — 名字桥 + 归因（约 1 周）

- attn/ffn 同名 NVTX；`attribute.py` + 结构一致性；`perf-attribution` skill。

**验收**：`prefill_2req_dp0` 上 ModelPerf top op 与 nsys 父 range GPU 时间 **排序一致**。

### Phase C / P2 — NCU 深剖（1～2 周）

- 安装 ncu-report-skill；Humming / 单 rank ncu 适配；L3 只接受 `hotspots.json` 的 regex。

**验收**：`ncu/REPORT.md` 每条建议引用 metric 名与数值。

### Phase D / P3 — Kernel 闭环（按任务）

- `kernel-opt-loop` + `kernel-map.yaml` + KernelWiki；`candidates.jsonl`。

**验收**：至少一个真实 hotspot 走完 draft → 双门禁 → reject 或 PR。

### Phase E / P4 — 可选

- Trace → `batch_config`；unsync timing 一等配置；融合/launch 专项；国产卡 skill。  
- 调度/通信：**只报告，不自动改**。

---

## 8. 关键设计决策

### 8.1 为什么以 ModelPerf 为实验主入口，而不是 HTTP 压测

固定 batch、固定 token、无网络栈，方差小；进程树生命周期闭合，适合一次 nsys session；已有 op 分解，能在不上 ncu 时做第一刀。HTTP/OTel 只用于晋升前 sanity。

### 8.2 为什么 NCU 必须有 filter

全模型 `ncu --set full` 在多层 Transformer 上不可接受。归因层必须把搜索空间收到 1～3 个 kernel。

### 8.3 为什么独立 workspace / 禁止自动合入

Kernel 改写失败率高，易引入静默数值误差。合入必须人审正确性与架构约束。

### 8.4 框架优化 vs Kernel 优化

| 信号 | 归属 | Agent 行为 |
| --- | --- | --- |
| `schedule_forward_interval_ns` 占比高 | 调度 | 报告；Phase A–D 不改 `csrc/batch_scheduler` |
| NCCL 核占比高 | 通信 | 报告 |
| 单核 ncu 已接近 SOL，但 op 墙钟仍高 | 融合/重复 launch/多余 sync | 可开 fusion 候选 |
| 单核距离 SOL 远 | kernel | ncu-report-skill + KernelWiki |

### 8.5 与 KDA 的关系

KDA 是工作流规范，不是 Ksana runtime。Cursor skill 足够。ncu-report-skill / KernelWiki 为可选本机依赖，CI 不强制安装 Nsight。

### 8.6 为什么 nsys 必须采多个 executor

调度在 engine，**kernel 在每张卡的 executor**。只 profile 父进程会得到「空算子、有调度」的假报告。L2 默认全 rank 进同一份进程树 report，按 rank 切开再比；一致才允许用代表 rank 做 L3。L3 一次只 ncu 一个 executor。

### 8.7 为什么 ModelPerf 与 nsys 必须分趟

默认同步的 `MODEL_PERF_OP_END` 会 `DeviceSynchronize`，nsys 上的 overlap 与跨 rank 对比会说谎。Join 靠 `WorkloadIdentity` + 同名父 range + 占比排序，而不是纳秒相减。

---

## 9. 验收标准（方案本身）

1. 读者能回答：三条采集各自解决什么、L1/L2/L3 为何分趟、Agent 为何还要六层能力。
2. Phase A 完成后，无需打开 nsys GUI 即可得到 **按 rank 的** top kernel JSON；TP>1 时含全部 executor。
3. 任何自动改代码路径同时具备：契约、正确性命令、ModelPerf 评估、`candidates.jsonl`。
4. 未安装 ncu 时仍能完成 L1/L2，并给出明确 `next_action: ncu_kernel`。
5. 未设置采集环境变量时 serving 与现网一致。
6. nsys 报告若只有 engine、没有 executor kernel，编排器判定失败。

---

## 10. 参考

- ModelPerf：[`examples/model_perf/README.md`](../../../examples/model_perf/README.md)
- NVTX 分析：[`tools/nvtx_analyzer_readme.md`](../../../tools/nvtx_analyzer_readme.md)
- NVTX 实现：`csrc/profiler/profile_event.cpp`（`ENABLE_PROFILE_EVENT` → `nvtxRangePushEx`）
- 指标宏：`csrc/runtime/profile_metrics.h`
- KDA 最小流：<https://github.com/mit-han-lab/kernel-design-agents/blob/main/docs/agent-flow.md>
- KDA 任务 prompt：<https://github.com/mit-han-lab/kernel-design-agents/blob/main/prompts/basic-flow.md>
- NCU skill：<https://github.com/mit-han-lab/ncu-report-skill>
- KernelWiki：<https://github.com/mit-han-lab/KernelWiki>
