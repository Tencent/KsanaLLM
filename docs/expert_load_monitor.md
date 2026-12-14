# EP 专家负载监控（Expert Load Monitor）

用于量化 EP（专家并行）场景下 MoE 的负载均衡程度：统计每层、每张卡（EP rank）、每个逻辑专家实际收到的
路由数，用来对比优化（如冗余专家）前后的不均衡情况。

## 配置

在启动 YAML 的 `setting` 下开启（`examples/ksana_llm.yaml` 中有一份默认关闭的完整示例，
把 `enable` 改成 `true` 即可）：

```yaml
setting:
  expert_load_monitor:
    enable: true
    report_interval_ms: 1000     # 上报周期，最小 100
    top_n: 32                    # 冷热榜长度
    report_layer_details: false  # 默认仅报全局与单卡指标；排查具体层偏斜时设为 true
```

三个 `setting.profiler.*` 项决定上报数据最终去哪里：

```yaml
setting:
  profiler:
    metrics_export_url: http://<otel-collector>:4318/v1/metrics
    export_interval_millis: 60000
    export_timeout_millis: 1000
```

`metrics_export_url` 为空时指标会被丢弃；填 `debug` 会打到 stdout。

## 上报到现有 Metrics 的指标

监控复用 `csrc/profiler/` 的 OpenTelemetry 通道（`REPORT_METRIC` / `REPORT_COUNTER`），因此会自动带上
`process.role`、`executor.id`、`process.pid` 等资源属性。

按语义分成两类，前缀不同：

**EP 卡间均衡**（衡量专家分片到各 rank 后，卡与卡之间的负载差异）

| 指标名 | 类型 | 含义 |
| --- | --- | --- |
| `ep_max_rank_share` | double | 全局最忙卡流量占比：`最大卡负载 / 总负载`（均匀时等于 `1 / EP数`，如 4 卡为 0.25） |
| `ep_rank_load_ratio_<r>` | double | 第 r 号 EP 卡相对平均负载的比值（1.0 为均值，>1 表示偏忙，<1 表示偏闲） |
| `ep_layer_max_rank_share_<layer>` | double | 单层最忙卡流量占比，用来定位最不均衡的层（仅 `report_layer_details: true` 时上报） |
| `ep_worst_layer_max_rank_share` | double | 本周期最不均衡那一层的最忙卡流量占比 |

**专家路由分布**（与专家怎么分片到卡上无关，只看专家被选中的频次）

| 指标名 | 类型 | 含义 |
| --- | --- | --- |
| `ep_hot_experts_share` | double | 最热门的前 top_n 个专家承接的路由占比（按各层路由数加权） |
| `moe_routes_total` | counter | 本周期统计的路由总数 |

指标名本身即 instrument（现有 Profiler 没有 per-call 属性接口），所以按 rank / 按层的信息编码在名字里。
序列规模约为 `4 + EP 规模 + 层数`（其中按层序列仅在 `report_layer_details: true` 时展开），远小于「层 × 专家」，不会把监控面板打爆。

注意：`REPORT_METRIC` 落到 OpenTelemetry 的是 **Histogram**（每个导出周期内的采样分布），上表「0 表示
完全均衡」「1.0 为均值」描述的是单个采样点。面板上请对序列取 `avg(...)`，或取周期内最后一个采样点
（如 `last_over_time`），直接看 Histogram 的聚合值会得到分布而不是当前负载。

## 实现要点

- **计数点在 id 改写之前**：在 topk 算完、`ExpertMap`/EPLB 重映射和 DeepEP dispatch 之前计数，所以
  直方图始终是全局逻辑专家空间，DeepEP 与非 DeepEP 路径口径一致。
- **谁计数、谁上报**：普通路径下同一 attention-DP group 内所有 rank 看到同一份逻辑 TopK，只有 group
  首 rank 计数并上报；不同 group、以及多机 EP 的不同节点各自处理不同请求，分别上报自己的序列（资源
  属性里带 `process.pid`，不会串）。DP=1 时 `attn_dp_atp_size == tp`，退化为每节点的 device 0 上报。
- **TokenParallel 汇总**：开 DeepEP 且 DP=1、TP>1 时，一个节点的 token 被切到该节点的 TP 组各卡上，
  每张卡都计数（只统计真实 token，不统计补齐的 0），再由节点内的 TP 组做 `ncclAllReduce` 求和。
  汇总每个 forward 只发一次，且只由该 rank 上已注册的最小层号那一层触发；按层轮转选择本次汇总哪一层，
  所以单层数据大约每「MoE 层数」个 forward 刷新一次——长区间统计不受影响，短上报间隔下未轮到的层
  本周期没有数据。集合通信发在 TP allreduce 所用的同一条 stream 上
  （与 `NcclAllReduceSumLayer::Forward` 保持一致），保证同一 communicator 上的集合通信顺序在各 rank 一致。
  上报仍是每节点 group 首 rank。节点之间没有通用集合通信，因此跨节点的全局指标需要把各节点的
  序列相加。
- **不阻塞前向**：每次 forward 只增加一条计数 kernel（每条路由一次 `atomicAdd`），下发在计算流上；
  快照拷贝走独立 stream + pinned 内存，并用 event 保证拷贝排在计数/汇总之后，`cudaEventQuery`
  未完成时直接丢弃本次采样，计算流从不同步、不等待。
- **逻辑专家空间**：热榜里是全局专家编号；卡负载按 `ExpertMap` 的连续分片
  （`expert / ceil(experts / ep_size)`，与 `MoeLayerFactory` 的 `DivRoundUp` 分片口径一致）归并。
- **不依赖 ReplicaManager**：基线（无非冗余专家）也能直接测，便于 A/B。

## 实测开销

DS-V2-Lite（TP=2，2×H20，26 层 MoE，64 专家，topk=6），model-perf 固定输入，取 stat 区间的
`forward_time_ns` 均值（4096 token 档 60 轮，512 token 档 100 轮）：

| 单步 token 数 | 关闭监控 | 开启监控 | 相对开销 |
| --- | --- | --- | --- |
| 4096 | 97.24 ms | 97.45 ms | +0.22% |
| 512 | 21.24 ms | 21.40 ms | +0.74% |

拆开看：只保留计数、把 `report_interval_ms` 调到 1 小时（等于关掉快照、汇总与导出）时，
4096 token 档为 97.53 ms、512 token 档为 21.39 ms，与完整开启在噪声内一致。也就是说开销全部
来自每层多出的一次计数 kernel（约 5–11 µs/层），异步快照、宿主侧聚合与指标导出都测不出来（<0.05%）。

这组数据有一个前提要说清楚：它没有开 DeepEP（`using_deepep_ == false`），
`IsTokenParallelMoeEnabled()` 因此为 false，节点内那次 `ncclAllReduce` 根本没发生，上表不覆盖
集合通信的开销。token-parallel 配置下每个 forward 会多一次「专家数 × uint64」的 all-reduce
（每个 forward 一次，与层数无关），需要单独做开关对比。

## 限制

- 覆盖 EP 路径（含 DeepEP）与非 EP 路径；非 EP（`EP=1`）时按卡指标恒等于 1.0 无意义，监控会自动跳过
  `ep_max_rank_share` / `ep_rank_load_ratio_*` / `ep_worst_layer_max_rank_share` / `ep_layer_max_rank_share_*`，
  仅上报 `ep_hot_experts_share` 与 `moe_routes_total`。
- 只接入 `MoeLayer`（`use_vllm_moe=true` 分支）与 `HummingFusedWfp4Afp8MoeLayer` 两个后端。
  `MoeLayer` 的 `use_vllm_moe=false`（Cutlass 融合路径），以及 `MarlinMoeLayer`、`MarlinFusedWfp4A16MoeLayer`、
  `CutlassGroupWint4Afp8MoeLayer`、`HummingFusedWfp4A16MoeLayer`、`HummingGroupedWfp4A4MoeLayer` 与
  `KunlunMoeLayer` 都不记录监控指标，启动时会打印一条 warning 说明。
  另外监控本身只在 CUDA 构建里编译，非 CUDA 构建打开开关同样只有一条 warning。
- 计数点位于 `eplb_map` 重映射之前，且按卡负载按逻辑专家连续分片（`expert / ceil(experts / ep_size)`）折算；
  因此开启 EPLB 冗余专家后，`ep_rank_*` 反映的是逻辑路由分布而非重映射后的真实物理卡负载
  （物理卡均衡度需结合 `eplb_map` 归并后观测，当前版本可通过 `ep_hot_experts_share` 观察逻辑路由集中度）。
- 多机 EP 各节点是独立的请求流，节点间没有通用集合通信：每个节点各自上报一份，跨节点全局指标需要
  在指标后端按 `process.pid`/`executor.id` 把各节点数据相加。
- 单进程内只监控一个 device，与该 rank 能看到的视图一致。
- `top_n` 可以大于单卡专家数：统计口径是「全局逻辑专家数」，汇总时会按 `min(top_n, experts)`
  截断，计数 kernel 也逐条做了 id 越界检查，不会越界。
- CUDA Graph 捕获后 forward 不再回调宿主侧代码，上报计时不会推进；该模式下的采样需要另行处理。

## 如何看优化效果

1. 基线（未开启冗余专家）跑一轮，记录 `ep_max_rank_share`、`ep_worst_layer_max_rank_share` 与 `ep_hot_experts_share`；
2. 需要定位具体是哪层偏斜时，将 `report_layer_details` 设为 `true`，对比同周期的 `ep_layer_max_rank_share_<layer>`；
3. 注意开启 EPLB 冗余专家后，由于计数在 `eplb_map` 重映射之前，`ep_max_rank_share` 与 `ep_rank_load_ratio_<r>` 仍按逻辑连续分片统计，不会直接反映冗余副本对物理卡负载的改善。
