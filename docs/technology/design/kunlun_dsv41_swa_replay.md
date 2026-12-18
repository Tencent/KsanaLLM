# Kunlun DeepSeek-V4.1 SWA Replay（encoder / decoder）

本文记录在昆仑芯上为 DeepSeek-V4.1 引入的两种 replay 能力：**encoder replay**（prefix cache 命中的 SWA 窗口重建）与 **decoder bounded replay**（prefill 阶段 late layer 只算尾部窗口）。内容包括背景、方案、昆仑侧实现约束与踩过的问题。

适用范围：`ENABLE_KUNLUN` 后端、DeepSeek-V4.1 系列模型（含 DSpark/MTP）。CUDA 侧另有实现，本文只在差异处提及。

## 1. 背景

### 1.1 模型结构带来的两个约束

DeepSeek-V4.1 是混合注意力模型，层按压缩率与来源角色分为两类：

| 类型 | 职责 |
| --- | --- |
| KV source / index source（`compress_ratio` 0/1/2） | 生产全量 attention KV、压缩 KV（C1/C2）与 indexer top-k |
| late layer（最后一个 KV source 之后，本 checkpoint 为 21–39） | 只写自己的 SWA KV；部分层仍需在 source 的全量压缩历史上重算 top-k |

关键参数：`sliding_window = 128`。每个 query 的 attention 窗口是**它自己往前 128 个位置**。

由此产生两个问题：

**问题一：late layer 在 prefill 阶段做了大量无用功。**
late layer 只写 SWA KV，而 decode 阶段只会读到每个请求最后 128 个位置。但默认实现会把整段 prompt 都送进 late layer 计算，前面那些行的输出**后续永远不会被读到**。

**问题二：prefix cache 命中后，late layer 的 SWA 窗口是残缺的。**
命中前缀时前段 token 被跳过，late layer 没有写过它们的 SWA KV；decode 的第一个 query 需要往前看 128 个位置，这段可能整段缺失，直接算就是错的。

### 1.2 目标

| 目标 | 手段 |
| --- | --- |
| 降低 prefill 计算量（TTFT / TPOT） | decoder bounded replay：late layer 只算尾部窗口行 |
| 保证 prefix cache 命中后结果正确 | encoder replay：释放前段 SWA 块 + 重建窗口 |

非目标：不改变 KV cache 的容量规划，不改变 source layer 的全量 attention/KV/indexer 计算，不引入新的 cache 精度损失来源。

### 1.3 名词

| 名词 | 含义 |
| --- | --- |
| tail | 每个请求在本 step 需要 late layer 计算的那几行（= 最后 `window` 行，V4.1 为 128） |
| floor（`SwaFloor(i, req)`） | 裁剪请求为 tail 的绝对起点，完整保留的短请求为 0 |
| zero row | 低于 floor 的窗口列所指向的、物理 block 0 的保留首行 |
| encoder replay | 前缀命中场景下，为读侧重建 SWA 窗口 |
| decoder bounded replay | prefill/verify 场景下，late layer 只计算 tail 行 |
| mixed forward | 昆仑把 prefill 与 decode 合成一个 batch 执行 |

## 2. 总体方案

```text
layer 0 .. late_layer_start-2   （KV source / index source）
     │  全量计算，产出 attention KV、压缩 KV、indexer top-k
     ▼
layer late_layer_start-1       （最后一个 KV source，本 checkpoint 为 20）
     │  全量 attention，完成 attention mHC post
     ▼
  tail 截取（EnterLateLayerTail）
     │  residual_buffer[0]、pre[0]、dspark_hidden_tensor_ 压缩成 tail 行
     ▼
  source 层 FFN pre/norm + MoE  （只算 tail）
     ▼
layer late_layer_start .. 39    （late layers）
     │  只对 tail 行做 attention（窗口 = 最后 128 行 + 允许越过 floor 的零行）
     ▼
  compact head（LmHead）
     │  shift-mHC、norm 与 logits gather 使用 compact 行
     ▼
  后续 decode / 采样
```

切换边界拆开 attention post 与 FFN pre/norm，后者只计算 tail 行。Kunlun 在这个 source 层前 materialize SP residual，该层使用完整 residual 路径；后续层可重新进入 tail 上的 SP。

两个开关互相独立，但存在**单向依赖**：

```text
enable_decoder_swa_bounded_replay = true  ⇒  enable_swa_encoder_replay 必须为 true
```

原因见 3.2 与 4.5：decoder replay 让 late layer 只写 tail 行，前缀里被释放的 SWA 块必须由 encoder replay 重建，否则窗口不完整；而重建后留下的"低于 floor"的列只能落到零行上。

## 3. encoder replay

### 3.1 触发与行为

前缀命中时，`PrefixCacheManager` 并不直接复用整段 SWA 历史，而是：

1. 计算保留下界 `skip`，按 SWA 窗口与 block 粒度**向下对齐**：

```cpp
// csrc/cache_manager/prefix_cache_manager.cpp
static size_t AlignDownSwaEncoderReplaySkip(size_t fa_tokens, size_t sliding_window_size,
                                            size_t block_token_num);
```

2. 命中范围内、`skip` 之前的 SWA 块被**释放**（drop before keep start）；
3. 对 `skip` 之后、窗口范围内的块重新绑定（private mode 下是请求独占绑定），由本 step 的 forward 重建其 KV。

结果是：请求的 `swa_kv_cache_block_idx_offsets.front()` 可能大于 0——即"前缀里最前面那批 SWA 块不存在"。

### 3.2 对下游的影响

source layer 会正常重建窗口内的 KV；但 **late layer 的可见性边界**变成了 `front() * block_token_num`：

- 位置 `< floor` 的窗口列没有有效 KV；
- 这些列又必须出现在 attention 里（`kv_len` 上报的是绝对长度）。

昆仑没有 CUDA 那样的 `-1` skip sentinel，`win_indices` 每个元素都必须是合法 pool row，因此必须给这些列一个**内容确定的替身行**——这就是 zero row（见 4.5）。

## 4. decoder bounded replay

### 4.1 tail 布局

`LateLayerTailLayout`（`csrc/models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h`）描述每个请求要算哪些行：

| 字段 | 含义 |
| --- | --- |
| `token_indices` | 在本 step packed extend 布局中的行下标（按请求顺序） |
| `tail_lens` | 每个请求的 tail 行数 |
| `query_starts` | tail 的**绝对**起始位置 = `forwarding_tokens.size() - tail_len` |
| `total_tail_tokens` | `token_indices.size()` |

`query_starts` 是绝对 query 起点；只有 `req.GetInputIdsLength() > tail_lens[i]` 时才裁掉行，此时 SWA floor 等于 query 起点，否则为 0，保留已有 SWA 历史。整批没有裁掉行时直接使用完整 forward。

### 4.2 mixed 布局：tail 行 + 全部 decode 行

昆仑的 MQA 是**整个 DP batch 一份 meta**，所以 tail 不能伪装成旧的 flash bucket，而是与 decode 行合并成一个统一 batch：

```text
token_indices_host = [flash tail 行 ...] ++ [全部 decode 行 ...]
decode 行号从 full_flash_tokens 开始，连续追加 decode_tokens 行
```

构造顺序必须与 module 侧一致：

```text
MqaV41SharedAttentionMeta::PartitionReplay(flash 请求 + 各 page 请求,
                              query_starts, query_lens, replay_floors)
```

| 请求类型 | `query_start` | `replay_floor` |
| --- | --- | --- |
| flash tail | `query_starts[i]` | `SwaFloor(i, req)` |
| decode | `seq_len - extend` | **0** |

decode 的 floor 必须为 0：decode 行需要看自己的完整历史窗口（最多 128），套上 flash 的 floor 会把历史整段替换成零行。

indexer 侧只给 flash tail 建独立 indexer batch，合并的 decode batch 由 `shared_indexer.decode` 持有，tail shared meta 借用原批次的 decode 视图；混合批里 indexer 的写偏移等于 `dp_context_tokens`（tail 行数）。

### 4.3 绝对坐标与窗口

`MqaV41SharedAttentionMeta::Prepare` 对 tail 行使用**绝对坐标**：

```text
positions_host = [query_start, query_start + extend)        绝对位置（RoPE 用）
kv_len_host    = absolute_end                               绝对长度（XFA 的 causal 长度）
window_begin   = max(replay_floor, query_start - 128 + 1)    实际存在的 SWA 行起点
```

对每个 query，窗口列分三段填充：

```text
[0, missing)             → 0（保留零行，表示"这段不可见/未计算"）
[missing, missing+可见)  → 真实 pool row
[其余, window_width)     → write_slot（Kunlun XFA 的 padding 约定）
```

其中 `missing = max(0, replay_floor - logical_first)`。

这里有两个容易混淆的"宽度"，含义不同：

| 名称 | 取值 | 含义 |
| --- | --- | --- |
| tail 行数 | `kSwaSize` = **128** | `BuildLateLayerTailLayout(reqs, kSwaSize, ...)` 传入的窗口，即每个请求由 late layer 实际重算的行数，与 MTP 无关 |
| `window_width` | causal：128；noncausal（DSpark）：`RoundUp(128 + mtp_step_num, 64)` | 每个 query 的**窗口列数**。DSpark 的 draft query 需要"完整前缀窗口 + 全部 draft 行"，所以列数比 128 大 |

`mtp_step_num` 只影响后者，不影响 tail 行数。

### 4.4 进入与退出

| 阶段 | 入口 | 说明 |
| --- | --- | --- |
| 进入 | `DeepSeekV41Model::EnterLateLayerTail` | 压缩 `residual_buffer[0]`、`pre[0]`、`dspark_hidden_tensor_` 三块张量 |
| 输出 | `DeepSeekV41Model::LmHead` | 使用 compact residual、对应的 `pre` 与 compact logits 索引，shift-mHC 和 norm 只处理保留行 |

采样节点的 shift-mHC 和 norm 不混合 token 行，logits 只读取保留的行，未计算行不作为输出使用。head 前将 compact 索引写入现有 `logits_idx_uint64_tensor`，head 结束或失败时恢复原始 hidden tensor 视图，无需 scatter。含自定义 reader 的批次在 tail metadata 入口回退到完整 forward。

### 4.5 zero row：为什么需要、什么时候可以清

**为什么需要**：见 3.2。Kunlun XFA 没有 skip sentinel，低于 floor 的列必须指向某个合法行；这些行若保持脏数据，`logit = q·k` 会是随机的，等于给 softmax 注入随机偏置。

**怎么落地**：

| 环节 | 实现 |
| --- | --- |
| 预留 | `SWACacheManager::ReserveReplayZeroBlock()` 在 CacheManager 构造期把物理 block 0 从空闲池永久摘出（`enable_request_private_swa \|\| enable_swa_encoder_replay` 时） |
| 索引 | `Prepare` 把低于 floor 的列填 `0`（该层区域的第 0 号 pool row） |
| 清零 | `Dsv4SwaAttentionLayer` 在 attention 前对 `layer.swa_cache` 首行发一次 `XpuConstant` |

**清零频率**：block 0 被独占、请求永不绑定、KV 写入只落已绑定块的 slot，且跨实例 cache 拷贝被配置层禁止——所以某层清过一次后，这一行在整个进程内都保持为 0。标志放在 `Dsv41MqaLayerMeta::zero_row_cleared`（per-layer，只在 `Init` 复位），**每个层只清一次**，而不是每 step 每层都清。

**必须 per-layer 的原因**：每层的 zero row 地址不同：

```text
layer L 的 zero row = pool_base + L × block_token_num × row_bytes
```

用 batch 级标志会出现"只清了第一个 late 层，其余层读到未初始化内存"。

**门控**：只有在零块确实已预留时才允许走 floor / zero row，否则回退到 `PoolRow` 的硬校验。因为 `offsets.front() > 0` 有两种成因：

| 成因 | 物理 block 0 | 处理 |
| --- | --- | --- |
| encoder replay 释放前缀块 | 已预留、无人持有 | 可以用零行 |
| decode 窗口自然滑动 | 属于某个活跃请求 | **绝不能**指向/清理 |

两者在 meta 层都表现为 `front() > 0`，只能靠 CacheManager 的有效标志区分。

## 5. 昆仑侧实现要点

### 5.1 与新 attention meta 分层的对齐

master 的 `b8fca643` 把 attention meta 从 model 层抽到 `csrc/layers/kunlun/`，并确立"同一 forward 只准备一次"。replay 据此落地为：

| 职责 | 落点 |
| --- | --- |
| tail 的 SWA 窗口 / positions / kv_len / zero floor | `MqaV41SharedAttentionMeta::PartitionReplay` + `Prepare` |
| tail 的 indexer chunk / LOD / 绝对位置 | `Dsv4IndexerMeta::PartitionReplay` |
| 旧"层间复用 slot/token"方案 | **已删除**（`dsv4_swa_kunlun.*`、`kunlun_bucket_seq` 等） |

tail 持有**独立的** owner 实例（`DeepSeekV41TailAttentionMetadata::Init` 内部各自 `Init` 一份 `MqaV41SharedAttentionMeta` / `Dsv4IndexerMeta`），与 full batch 的 owner 互不影响，因此 backing 只需按一个批次容量分配。

### 5.2 计算路径只用 kernel，不用 DMA

昆仑的 `xpu_memcpy_async` 是 DMA 提交，**与 kernel 队列不同序**：紧跟在 kernel 后的 DMA 可能读到未写完的结果。因此 replay 计算路径上的搬运一律走 kernel：

| 场景 | 手段 |
| --- | --- |
| tail gather | `GatherFirstDimLayer`（`XpuIndexSelect`） |
| 拷回原 tensor | `CopyLayer`（内部 `XpuCopy`） |
| DSpark capture buffer 清零 | `XpuConstant` |

H2D metadata 上传仍用 `MemcpyAsync` + event（kernel 无法读 host 指针），这是正确用法。

### 5.3 Gather 的 dtype 分派

`GatherFirstDimLayer` 按 **data dtype** 分派而非 `inter_data_type_`：tail 路径既搬 BF16 hidden，也搬 INT32 top-k 索引与 FP32 `h_pre` 系数。

### 5.4 容量

`MqaV41SharedAttentionMeta` / `Dsv4IndexerMeta` 的 backing 只按**单批次**容量分配（早期为兼容双视图做过 2× 预留，已移除）：每个 owner 每 forward 只 partition 一次，tail 有独立实例。

## 6. 配置与约束

| 项 | 说明 |
| --- | --- |
| `setting.batch_scheduler.enable_swa_encoder_replay` | encoder replay 开关 |
| `setting.batch_scheduler.enable_decoder_swa_bounded_replay` | decoder bounded replay 开关 |
| `enable_kunlun_mixed_forward` | 与之正交，可同时开启 |

配置校验（`csrc/configure/schedule_config_parser.cpp`）：

| 约束 | 原因 |
| --- | --- |
| 仅 `deepseek_v41` | 依赖 V4.1 的 SWA + 压缩 KV 结构 |
| 不能与 `enable_cuda_graph` 同开 | replay 的 batch 形状是动态的 |
| 非 CUDA 后端要求 `attn_data_para_size <= 1` | CUDA 保留跨 DP 的全局 tail 行映射；昆仑仅支持单个 attention DP group |
| `attn_cp_size == 1` | CP 的 zigzag-local 行布局不符合 tail 的完整行布局约定，在配置阶段拒绝 |
| 必须 contiguous SWA | V4.1 MQA flash 路径要求块偏移连续 |
| 不支持 PD 分离 | 窗口重建依赖单进程内 cache 状态 |
| 不支持 `enable_flexible_caching` | 跨实例 cache 拷贝会绕过私有绑定 |
| 必须开启 auto prefix cache | private SWA 绑定由 PrefixCacheManager 管理 |
| decoder replay 需要 encoder replay | 见 2 |
| 不满足上述条件时 encoder replay 会被**强制关闭**并打 warning，而不是 abort | 降级优于启动失败 |

`FinalizeSwaEncoderReplayConfig()` 会把 yaml 里的 `true` 在特定条件下改回 `false`，因此下游判断必须使用**最终生效值**（`RuntimeConfig::enable_swa_encoder_replay` 字段即为该生效值的镜像）。

## 7. 踩过的问题与修复

| # | 现象 | 根因 | 修复 |
| --- | --- | --- | --- |
| 1 | 预热 `kernel exception`（layer 24 首个 index-source 层） | tail 的 indexer 用了自己 owner 里**从未解析的 host 指针表**，kernel 拿到空 cache 基址 | tail 复用 full batch 已解析的 `layer_indexer_kv_cache_ptr`，并加非空校验 |
| 2 | `MqaV41SharedAttentionMeta: missing SWA cache block` | 新 meta 的 `Prepare` 无 floor 概念，直接 `PoolRow(prefix-127)`，而该块已被 encoder replay 释放 | 引入 `swa_floors`：低于 floor 的列指向零行，`kv_len` 保持绝对值 |
| 3 | 普通 decode 批次清掉别人 KV | floor 用 `offsets.front()*block_token_num` 反推，而 decode 窗口天然 `front()>0` | 增加 `zero_row_reserved_` 门控，只有零块已预留才启用 floor/清零 |
| 4 | 每 step 每层多一次 kernel launch | 零行清零写在每层 attention 前 | 改为 per-layer 持久标志，每层进程内清一次 |
| 5 | 清零只对第一个 late 层生效（评审引入的回归） | 标志放在 batch meta（每 step 重置），而每层地址不同 | 标志移到 `Dsv41MqaLayerMeta`，只在 `Init` 复位 |
| 6 | kernel 后紧跟的 DMA 读到脏数据 | 昆仑 DMA 与 kernel 队列不同序 | 计算路径统一 `XpuCopy` / `CopyLayer` / `XpuConstant` |
| 7 | tail 搬 top-k 时结果错误 | 该层按 `inter_data_type_` 分派，与 INT32/FP32 数据不匹配 | 改为按 data dtype 分派 |
| 8 | indexer 显存翻倍 | 早期为"full + tail 双视图"做的 2× 预留，实际 tail 有独立 owner | 移除 `view_multiplier` |
| 9 | rebase 到新 meta 架构后旧实现无法编译 | 旧 `dsv4_swa_kunlun` 层间复用与 slot/token 协议被新架构取代 | 删除旧 kernel/slot 方案与对应单测，语义迁到 owner 层 |

## 8. 相关代码

| 主题 | 文件 |
| --- | --- |
| tail / mixed 布局 | `csrc/models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.{h,cpp}` |
| 进入/退出 tail | `csrc/models/deepseek_v41/deepseek_v41_model.cpp`（`EnterLateLayerTail`、`LmHead`） |
| tail metadata 总控 | `csrc/models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.{h,cpp}` |
| MQA owner | `csrc/layers/kunlun/dsv41_mqa_meta.{h,cpp}` |
| indexer owner | `csrc/layers/kunlun/dsv4_indexer_meta.{h,cpp}` |
| SWA attention layer / zero row | `csrc/layers/kunlun/dsv4_swa_attention_layer.cpp` |
| 零块预留与回收 | `csrc/cache_manager/swa_cache_manager.{h,cpp}` |
| encoder replay 跳过点 | `csrc/cache_manager/prefix_cache_manager.cpp`（`AlignDownSwaEncoderReplaySkip`） |
| 配置校验 | `csrc/configure/schedule_config_parser.{h,cpp}` |
| 昆仑 kernel copy 抽象 | `csrc/layers/copy_layer.h`、`csrc/layers/kunlun/copy_layer.cpp` |

## 9. 参考

- sglang：`late_layer_tail_layout`（packed extend row indices + per-row absolute SWA floor）
- 本仓库：[attention_meta_architecture.md](attention_meta_architecture.md)（新的 attention meta 分层与 owner/batch 职责）
