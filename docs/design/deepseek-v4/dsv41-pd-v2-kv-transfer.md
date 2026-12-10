# DeepSeek-V4.1 pd_v2 KV / SWA / C2 状态传输设计

## 1. 背景与目标

DeepSeek-V4.1 要在 pd_v2（Prefill / Decode 分离）模式下工作：Prefill 计算完成后，把该请求的 KV cache 通过 RDMA 直接写入 Decode 已锁定的显存位置，Decode 从这些数据继续解码。本文说明 V4.1 需要传什么、传多少、如何寻址，以及实现上的关键取舍。

V4.1 与 V4 的 KV 结构差异很大，不能直接沿用 V4 的「每层等分」寻址方式，这是本设计要解决的核心问题。

## 2. V4.1 与 V4 的 KV 结构差异

V4.1 配置：40 层 + 3 层 MTP（共 43 层），`head_dim=512`，`qk_rope=64`，`index_head_dim=128`，`sliding_window=128`。

| 维度 | V4 | V4.1 |
|---|---|---|
| 主 KV 覆盖层 | 按 `compress_ratios` 分布 | 只有 4 个 kv-source 层（`kv_source_layer_ids=[2,8,14,20]`） |
| 非 source 层 | — | `cache_size=0`，offset 复用前一个 source 层 |
| SWA | `swa` + `tail_attn` / `tail_indexer` | 只有 `swa` |
| 压缩状态池 | c4 / c128 / c4-indexer | 只有 `C2-state` ring（ratio-1 层无状态） |

`compress_ratios`：第 0、1 层与 MTP 40–42 层为 0；第 2–19 层为 2；第 20–39 层为 1。第 20 层是 ratio=1 不压缩，同时是 candidate source 层，是主 KV 的最大头。

**不需要传输**：Engram（由 token id 和 history 在主机侧算出）、hierarchical `candidate_blocks`（每步临时 buffer）、视觉 embedding。

## 3. 传输内容

| # | 数据项 | 来源 layout / 池 | 覆盖层 | 每层单位大小 | 传输粒度 | 前缀命中可跳过 |
|---|---|---|---|---|---|---|
| 1 | 主 KV：indexer K（fp8 128 B）+ scale（fp32 4 B） | `kv-cache` / `DeepSeekV41CacheLayout` | 2、8、14（ratio 2）；20（ratio 1） | 132 B / 压缩 token | 按 block、按层 chunk 发 RDMA | 跳过（`cached_block_count`） |
| 1 | 主 KV：attention latent（nope 448 B fp8 + 8 B ue8m0 + rope 64×bf16 128 B） | 同上 | 同上 | 584 B / 压缩 token | 同上 | 跳过 |
| 2 | SWA 窗口块 | `SWA-cache` / `DeepSeekV41SwaCacheLayout` | 全部 43 层（含 MTP） | 584 B × 256 token | 只传最后 W = ceil(128/256)+1 = 2 个 block，按 FA 全局 block 索引配对 | 不跳过（沿用 V4 逻辑） |
| 3 | C2 ring state（kv + score，bf16） | `C2-state` / `shared_compressor_v41.state_ring_buffer_tensor`（`CompressorMeta`） | 2、8、14 | 2×512×2 B × ring 宽度 | 按 slot 整块写 | 不跳过 |

C2 一律整 slot 传，不做「prompt 长度为偶数且 ring 中无未配对 token 就跳过」的优化：该优化依赖长度，收益仅 ≤ 48 KiB/请求，不值得增加一条分支。

## 4. 1M 输入的数据量

按 `block_token_num=256`（DSv4 系列在 NVIDIA 上强制 256），单条链路：

| 项 | 计算 | 2^20 token | 10^6 token |
|---|---|---|---|
| 主 KV | 3 层 × (584+132)/2 + 1 层 × (584+132) = 1790 B/token（每 block 458,240 B） | 1.748 GiB（4096 block） | 1.667 GiB（3907 block） |
| SWA | 43 × 584 × 256 = 6.13 MiB/block × 2 block | 12.26 MiB | 12.26 MiB |
| C2 state | 3 层 × 2 KiB × ring（无 MTP 时 2，MTP 阈值 4 时 8） | 12–48 KiB | 同左 |
| 合计 | | **≈ 1.76 GiB** | ≈ 1.68 GiB |

对照 V4-Flash（同口径）：主 KV 3850.25 B/token ≈ 3.76 GiB，加 SWA/tail 与三个 state 池，合计 ≈ 3.78 GiB。V4.1 约为其 47%。

说明：

- MLA latent 在 attention TP 组内复制，每个 decode attention rank 各需一份。上表是单条链路的量，聚合流量需乘以每个 DP 组的 decode attention TP 数。
- 链路耗时是线性估算、未实测：1.76 GiB 在 400 Gbps（约 50 GB/s 有效）下约 38 ms，200 Gbps 下约 75 ms。按层 chunk 流水时主 KV 可与 prefill 计算重叠，真正暴露的主要是第 20 层之后的尾部，以及 SWA 与 state。

## 5. 实现要点

### 5.1 主 KV 每层 offset 表

[`DeepSeekV41CacheLayout::GetLayerBaseOffsets`](../../../csrc/cache_manager/cache_layout/deepseek_v41_cache_layout.h) 输出本节点每层在一个 block 内的起始偏移（prefix sum），末尾附 `block_cache_size_` 作为总长。

原因：V4.1 每层大小是 0 / 358×256 / 716×256 三种，不均匀。若退化成 `block_size / num_layers` 的均匀 stride，Decode 侧每层 offset 全部错位，且不会报错——只是静默产出错误 token。

非 source 层增量为 0，dispatcher 在 `len==0` 时直接跳过；连续层区间仍是一段连续字节，因此 wire 与 dispatcher 都不需要改。`layer_cache_layouts_` 为空（未 Initialize）时按基类契约返回空表走均匀回退，而不是返回退化的一元素表。

### 5.2 C2 state 池注册与传输

V4.1 没有 c4 / c128 / c4-indexer，实现上**复用既有 c4 state slot**：[`DeepSeekV41AttentionMetaCreator::WireInflightResources`](../../../csrc/models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.cpp) 把 C2 ring 注册为按 slot 寻址的透明缓冲，`slot_stride_bytes = total_bytes / slot_pool_capacity`（整个 slot = 两个 c2 行 × 所有层）。pd_v2 的 wire / dispatcher / slot 预留路径完全不动，因此不需要新增协议字段，滚动升级时新旧节点互不影响。

失败策略（宁可启动失败，也不让 Decode 从空 ring 继续）：ring 未分配但节点确实有 ratio-2 层（`shared_compressor_v41.c2_layer_num != 0`，说明 `Init` 已跑过）→ CHECK 失败；`RegisterC4StatePool` 返回失败 → CHECK 失败。

昆仑芯侧不注册：`ENABLE_KUNLUN` 下 `shared_compressor_v41` 是 `CompressorMeta`（ring 为私有字段 `state_ring_buffer_tensor_`），且 pd_v2 数据面目前只在 CUDA 下编译。

### 5.3 SWA

复用现有 `EmitSwaBlocks` 与 Decode 侧前裁剪。V4.1 的 SWA 无 tail，block size 由 layout 自动得出；前裁剪后 offsets 仍连续递增，满足 `V41SwaPoolTokenPos` 约定。P/D 两端都不能开 non-contiguous SWA。

### 5.4 层进度上报

pd_v2 的 dispatcher 依赖每层完成事件来决定何时发起整块传输。V4.1 的 attention 走 [`Dsv41Mqa`](../../../csrc/modules/attention/dsv41_mqa.cpp) 而不是 `flash_mla_attention_layer`，因此必须在 `Dsv41Mqa::Forward` 补 `RecordLayerProgress`，否则 dispatcher 收不到任何事件、一个字节都不会发。

- DSpark 层改由主 forward 的 `InjectKVForward` 上报：它们的 draft forward 可能已经跨到下一批的 tracker epoch，事件会落错位置。主 forward 写这些层的 prompt SWA 行，在那里上报能保证所有 SWA 行写完之后才触发传输。
- tracker 尺寸按 `max(mtp_step_num, num_nextn_predict_layers)` 取：nextn 区间固定 3 层，与 `mtp_step_num` 无关；索引越界的事件会被静默丢弃，若最后一层被丢，整批传输永不触发。越界分支现在会打一次 WARNING。

### 5.5 draft token 穿过 PD 边界

- Decode 侧 `max_new_tokens` 固定为 1，Prefill 返回的 token 全部计入 `output_tokens`。改动前 `ptp_token_num > 0` 时 Prefill 会多采样 N 个真实 token 并要求 Decode 当成 draft，导致用户输出少 N 个且与模型上下文不一致。
- 新增 `PdPrefillMetrics::draft_tokens`（msgpack MAP key，旧 peer 缺该 key 即留空，滚动升级安全）。Prefill 把结束那步的 `draft_tokens.mtp` 随完成消息发出；Decode 收下后放进 `draft_tokens.mtp`，按本地 `mtp_step_num` 截断并计入 remaining workload，第一个 decode 步就会校验，不再少一轮投机。
- `LocalDraftStepNum` 只统计 `mtp_step_num`：EAGLE3 消费的是 `draft_tokens.spec`，把 `eagle3_step_num` 算进来只会让 workload 超过实际校验数。

### 5.6 Prefill 首 token 已终止请求

Prefill 采到的首 token 不经过 Decode 本地采样，`UpdateAfterInflightTaskFinished` 里的 stop 检查看不到它，请求会继续多解码。hook 自己按三个条件判断（stop token、`max_new_tokens`、`max_token_len`），命中就标记请求结束、丢弃 draft、写 `finish_reason`（stop / length），返回 `kFailAndEnd`。

用专用标志 `completed_before_decode_` 区分「hook 正常结束」与「真失败」，不复用 `is_eos_generated_`：后者语义是「采样步产出了 stop token」，本地 stop-token 步骤也会置位它，复用它会让真失败被报成成功。

## 6. 一致性约束（fail closed）

P/D 两端必须一致，不一致时现有校验会拒绝传输而不是静默写错：

- `decode_token_num_threshold`：决定 C2 ring 宽度与 slot stride；
- `KLLM_USE_FP32_COMPRESSOR`：state dtype；
- kv_cache dtype、`block_token_num`、PP 切分。

dispatcher 对「只有一侧有 offset 表」和「两侧 stride 不一致」都直接失败该请求。另外非 source 层依赖同一 stage 内前一个 source 层的 offset 别名，若 PP 切分让某 stage 首层是非 source 层，这些层会读到空 cache——这是模型侧既有约束。

## 7. 验证

单测覆盖 `cache_layout_test`、`pd_v2_decode_hook_test`、`pd_v2_prefill_completion_test`、`pd_v2_wire_test`、`pd_v2_layer_event_tracker_test`、`deepseek_v41_attention_meta_creator_test` 等套件。

端到端在双机 TP8 全模型上验证：4229 token 提示、12 个不同提问，PD 与本地非 PD 基线的回答 token 12/12 完全一致；`kv_transfer_ms ≈ 810`、`draft_hit_rate=1.0`。prefix cache 场景下第二个请求起命中 4096/4229 token，Prefill 计算从 2008 ms 降到约 28 ms，回答仍全部正确。
