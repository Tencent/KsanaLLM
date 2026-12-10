# Attention Meta Architecture

Attention meta 将前向请求转换为 attention 算子所需的输入描述。其核心设计是：**model 层组织请求与构建流程，layer 层定义和准备算子所需的 metadata；存储所有者、批次视图、层级 cache 信息分别表达。**

本文以 `ENABLE_KUNLUN` 下 DeepSeek V4.1 的 compressor、MQA/SWA attention 和 sparse indexer 为具体实现，说明职责、对象关系、构建时序和接口约束，供模型与设备后端接入参考。

## 1. 职责分层

构建流程沿 model input、creator/builder、后端 metadata owner 展开；前向计算由 module 组织，再由 layer/kernel 消费准备好的输入。

| 层次 | 职责 | DSV41 实现入口 |
| --- | --- | --- |
| 通用 model input | 输入 token、DP 统计、标准 flash/paged 路由、通用 metadata 构建时序 | [model_input.cpp](../../../csrc/models/base/model_input.cpp)、[attention_meta_creator.cpp](../../../csrc/models/base/attention_meta/attention_meta_creator.cpp) |
| 模型 creator/builder | 组合后端 metadata owner，调用 `Init/Partition/Prepare`，对齐标准路由，连接 inflight resource | [deepseek_v41_attention_meta_creator.cpp](../../../csrc/models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.cpp)、[deepseek_v41_attention_meta_builder.cpp](../../../csrc/models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_builder.cpp) |
| module | 执行模型计算图，切分 Q/K/weights/output，向 layer 传递对应 batch meta | [compressor_v41.cpp](../../../csrc/modules/attention/compressor_v41.cpp)、[dsv41_mqa.cpp](../../../csrc/modules/attention/dsv41_mqa.cpp)、[sparse_mla_indexer.cpp](../../../csrc/modules/attention/sparse_mla_indexer.cpp) |
| 后端 layer metadata | 定义算子输入语义、容量、视图、host staging、cache 几何及准备逻辑 | `csrc/layers/kunlun/*_meta.{h,cpp}` |
| layer/kernel | 消费已准备好的 metadata，执行 RoPE、cache store、logits、top-k 和 attention | `csrc/layers/kunlun/`、`csrc/kernels/kunlun/` |

后端 metadata 的定义及准备算法位于 layer 目录，存储由模型 shared meta 组合持有，调用由 creator/builder 驱动。它们的生命周期跟随 `ModelInput`，同一批次 metadata 可被多个 layer 实例复用。

## 2. 对象与所有权

### 2.1 Owner：长期存储和配置

三个算子路径分别使用以下 owner：

- [CompressorMeta](../../../csrc/layers/kunlun/compressor_v41_meta.h)：预分配 token metadata，持有跨步 C2 state ring 和层级 state 指针。
- [MqaV41SharedAttentionMeta](../../../csrc/layers/kunlun/dsv41_mqa_meta.h)：预分配 SWA/MQA metadata，维护每层 cache 几何。
- [Dsv4IndexerMeta](../../../csrc/layers/kunlun/dsv4_indexer_meta.h)：预分配 indexer 公共存储及 C1/C2 专用存储，维护分桶和 chunk 所需配置。

它们的公共使用模式为：

```text
Init          初始化容量、存储、配置和静态层级信息
Partition     重置 owner，再筛选/分桶请求，绑定自有 batch 视图
Prepare       根据请求生成 host 数据，解析必要的 cache 地址，提交 H2D
```

三个 owner 是独立的具体类，共同遵循上述构建阶段。`Partition` 的输出形态按算子的执行粒度定义。

两个后端的 compressor、MQA 和 indexer 的 `Partition` 都只接收原始请求和 DP 组，MQA 另接收 noncausal 模式；不再接收输出 batch meta。每次调用开始一个新批次，内部重置 owner 并绑定其自有 batch。Creator 不需要在 `Partition` 前调用 `ResetCursor`；DSpark 跳过 compressor/indexer 时仍显式重置它们，清除上一批次的状态。Replay 的 `PartitionReplay` / `BindBatchViews` 是按范围分配视图的底层接口，调用前由 tail owner 重置，连续绑定时不会清除其他视图。CUDA MQA 将 prefill 请求放在统一 batch 的前段，decode 请求放在后段，并内部绑定 prefill/decode 视图。Owner 的 SWA 写入槽和窗口存储保持固定容量，有效范围由 batch 视图表达，tail replay 也通过视图写入。SWA-only 准备只上传请求的 extend offsets、绝对位置、写入槽和 prefix-tail 槽，不构建 C128 使用的 prefix offsets。

CUDA MQA 的 `Prepare(stream)` 一次准备统一 batch，更新已绑定的 prefill/decode 准备状态，并在 SM120 下绑定它们的 SWA 视图。Flash/Paged builder 都调用这个入口，后续调用由 `batch.prepared` 跳过。

owner 同时持有默认执行批次：`CompressorMeta::batch`（NVIDIA 另有 `prefill/decode` 视图）、`Dsv4IndexerMeta::prefill/decode`，以及
`MqaV41SharedAttentionMeta::batch`（NVIDIA 另有 `prefill/decode` 视图）。外层 shared meta 只保存 owner，
这些 batch 的重置和准备由各自 owner 管理。Compressor 的 slot 资源绑定在每步重置时保留。

### 2.2 Batch meta：本次调用的数据

`CompressorBatchMeta`、`Dsv41MqaBatchMeta`、`Dsv4IndexerBatchMeta` 保存请求引用、token 数、tensor view 和 host staging。

device 和 host tensor view 从 owner 预分配的 backing tensor 中切出，异步 H2D 的 staging 存储随 owner 存活到拷贝完成。

昆仑 [DeepSeekV41SharedAttentionMeta](../../../csrc/models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h) 的核心组合为：

```cpp
CompressorMeta shared_compressor_v41;
Dsv4IndexerMeta shared_indexer;

MqaV41SharedAttentionMeta mqa_v41;
```

compressor 的统一 batch 通过 `shared_compressor_v41.batch` 访问；indexer 的 prefill 和合并 decode batch
分别由 `shared_indexer.prefill`、`shared_indexer.decode` 持有，在公共 batch 准备入口提交一次。
tail replay 使用自己的 prefill batch，并借用原批次的 decode 视图。

昆仑 MQA 使用 `mqa_v41.batch`；CUDA 的 `mqa_v41.prefill`、`mqa_v41.decode` 是统一 batch 的视图，
两者共享 token backing，并使用独立的 C0/C1/C2 scheduler。CUDA tail replay 重建 prefill tail 行，
并从原 batch 复制 decode 后缀；执行 decode 时借用原步的 decode metadata。

各 batch meta 提供 `Reset()` 清理请求和本步状态，owner 的 `ResetCursor()` 调用它并重置视图分配游标。
运行模式和 compressor slot 资源绑定在每步重置时保留。

### 2.3 Layer meta 与 ratio meta：按变化维度组织数据

MQA 的 `Dsv41MqaLayerMeta` 单独表示每层的 SWA/压缩 cache 地址、物理行数、SWA block 字节数及压缩率。batch meta 通过 `layers` 引用 owner 中的层级表。

indexer 的变化维度是压缩率，使用 `Dsv4IndexerRatioMeta` 表示长度和 chunk；`Dsv4IndexerChunkMeta` 再表示一个计算 chunk 的 Q/K LOD、token 范围及长度上限。

字段归属由其变化维度决定：固定容量和配置属于 owner，本步请求与视图属于 batch，层级地址属于 layer，压缩率相关的长度和 chunk 属于 ratio。

### 2.4 Layer 输入接口

| 算子路径 | 接口 | 消费方式 |
| --- | --- | --- |
| C2 compressor | `ForwardC2Decode(..., const CompressorBatchMeta& meta, ...)` | 读取 state slots、请求边界、写入位置和当前层 state 指针；C1 按所需 tensor 传参 |
| MQA/SWA attention | [Dsv4AttentionInputs::mqa_meta](../../../csrc/layers/dsv4_attention_types.h) | 传 `Dsv41MqaBatchMeta` 指针，在 [SWA layer](../../../csrc/layers/kunlun/dsv4_swa_attention_layer.cpp) 中按本地层号读取 layer meta |
| Sparse indexer | [FlashSparseMlaIndexerParams::indexer_meta](../../../csrc/layers/flash_sparse_mla_indexer_layer.h)、[PagedSparseMlaIndexerParams::indexer_meta](../../../csrc/layers/paged_sparse_mla_indexer_layer.h) | params 保存 `const Dsv4IndexerBatchMeta*`，DSV4 layer 覆写统一的 `Forward(params, output, ...)` 接口，根据自身 ratio 选择长度和 chunk |

module 通过 typed 输入显式传递后端 metadata，layer 使用对应的 batch/layer/ratio 信息执行算子。

## 3. 构建与执行生命周期

```mermaid
sequenceDiagram
    participant MI as ModelInput
    participant C as V41 Creator
    participant O as Layer Meta Owner
    participant B as V41 Builder
    participant H as H2D Stream
    participant L as Module / Layer

    C->>O: CreateSharedAttentionMeta 时 Init
    C->>O: 发布共享 indexer cache 指针表
    MI->>C: WireInflightResources
    MI->>MI: ParseFromRequests，设置 RunMode
    MI->>C: BuildAttentionMetas
    C->>C: 构建标准 flash / paged metas
    C->>O: Partition，重置 owner 并绑定自有 batch 视图
    MI->>B: PreparePrefill / PrepareDecode
    B->>B: 先执行 Standard Builder
    B->>O: Prepare compressor / MQA
    O->>H: 提交统一 batch 的 H2D
    B->>O: kMain 时 Prepare 当前 indexer bucket
    O->>H: 提交 bucket 的 H2D
    MI->>MI: 完成输入准备及事件记录
    MI->>L: 按执行路径建立 stream 依赖后 Forward
    L->>L: 使用 batch / layer / ratio metadata
```

有三个时序约束：

1. **RunMode 必须先于 Partition。** `SetRunMode` 将 DSpark 映射为 `mqa_v41.batch.noncausal`，Partition 据此选择 query 布局和窗口宽度。
2. **cache 指针准备必须先于 MQA Prepare。** 两种后端都在 SWA pool 分配完成后，由 executor 的 `ResolveMqaSwaBasePointers` 一次性绑定各 ModelInput 的 SWA 地址和容量。Tail replay 在构建时通过 `BindSwaCacheFrom` 复用主 owner 的 cache 信息，保留独立查询存储；昆仑还保留自身的零行清理状态。V41 builder 通过 `PrepareLayerKVCachePointers` 初始化压缩 cache 的 `layer_kv_cache_ptr`，再调用后端 Prepare。DSV41 使用自己的 indexer 块表和物理 SWA 索引，两种后端都跳过标准 `block_table` 的分配和上传。
3. **统一 batch 只提交一次准备。** mixed batch 的 flash builder、多个 paged builder 都会调用 compressor/MQA Prepare。两者使用 `prepared` 跳过重复准备；纯 decode 则由第一个非空 paged builder 完成准备。

`prepared` 表示“本批次准备已入队”，设备完成状态由 stream/event 表达。compressor/MQA 的 Prepare 在一次 Partition 后具有幂等性；indexer 的 prefill 单独准备，昆仑按 paged bucket 准备 decode，CUDA 在统一准备阶段提交合并 decode batch。

`PrepareATBKVCache` 位于 `ParseFromRequests` 准备流程末尾。准备事件需要覆盖消费者所依赖的 H2D；forward/capture/replay 入口需要建立对应的执行依赖。相关入口包括 `CommonAttention::Forward` 和 `WaitGraphPrepareEvents`，跨流等待在 graph replay 的启动路径中重新建立。

## 4. 请求路由与执行粒度

### 4.1 Compressor 和 MQA：整个 DP 组统一处理

昆仑 compressor/MQA 的 Partition 筛选当前 `attn_dp_group_id`，按输入请求顺序收集所有本步 token，覆盖 prefill、多 token decode 和单 token decode。CUDA 加卡 CP 模式保留全局 prefill 和本地 DP decode；其它配置按 DP 组筛选。

昆仑 C2 op 同时处理多 token、单 token 请求，`CompressorV41` 使用 `ForwardC2Decode` 执行统一 batch；`Dsv41Mqa` 通过 `PagedDsv4AttentionLayer` 对整个 DP 组调用一次 attention。`CompressorBatchMeta::type` 和 `Dsv41MqaBatchMeta::type` 固定为 `kDecode`，表示这条统一执行路径，输入覆盖 prefill 和 decode。

CUDA compressor 和 MQA 都统一准备 `batch`，在 Meta 内绑定 `prefill/decode` 执行视图。Compressor 的 C1 使用完整 batch，C2 使用两个子视图；compressor 的 prefill 视图包含多 token decode，decode 视图只包含单 token decode。MQA 按 attention 请求类型分别执行 prefill 和 decode。decode 将不同输入长度的请求展平为 `B=decode token 数、Q=1`，每行保留自身的 SWA 可见范围和 top-k cache 映射。

统一 batch 依赖调度输入与 Q/KV buffer 使用相同的请求和 token 顺序。CUDA MQA 在 Partition 内按 prefill、decode 两段组织请求，各段内部保持输入顺序。

### 4.2 Indexer：复用标准路由，合并 decode 执行

V41 creator 先生成标准 flash/paged 路由，再调用 `Dsv4IndexerMeta::Partition`；后端 owner 按同一 `GetType()` 和 DP/CP 规则划分原始请求，内部绑定 prefill 和统一 decode batch：

- `ForwardRequestType::kFlash` 进入 prefill bucket。
- CUDA 标准 paged 请求按相邻请求的相同 `GetInputIdsLength()` 分桶；V41 indexer 按桶顺序合并全部 decode 请求，以 `B=decode token 数、Q=1` 执行一次，每个 query 对应一行块表和可见 KV 长度。
- 昆仑将当前 DP 组的 paged 请求合并为一个桶，保留每个请求的 query 长度，`q_seq_len` 为桶内最大长度。

creator 校验 prefill 请求数/token 数；昆仑逐 paged bucket 校验请求数、`extend_len == q_seq_len` 和 token 数。请求身份、顺序和 tensor 行切片共同构成路由契约，并由路由一致性测试验证。

例如同一 DP 组输入为：

```text
A: flash，extend=3
B: paged，extend=2
C: paged，extend=2
D: paged，extend=1
```

compressor/MQA 的统一 token 顺序为 `[A0,A1,A2,B0,B1,C0,C1,D0]`。两种后端的 indexer 都得到 prefill `[A]` 和合并 decode `[B,C,D]`；CUDA decode 有五行 query，昆仑保留三个请求的 query 长度，两者都保留 request-major token 顺序。

并行布局的接入需要同时校验路由、通信和 Q/KV buffer 布局；分桶顺序是其中的输入契约。

## 5. 算子 metadata

### 5.1 Compressor：请求边界、写入位置与 C2 ring

`CompressorBatchMeta` 提供昆仑算子所需的 INT64 positions/state slots/store locations，以及 INT32 query starts/token-to-request 信息。字段的 dtype 和索引单位与 layer/kernel 输入一致。

令 `seq` 为当前 forwarding token 总长度，`extend` 为本步输入长度，则本步遍历范围为 `[seq - extend, seq)`。对于位置 `p`：

| 字段 | 语义 |
| --- | --- |
| `positions_tensor` | 原始绝对位置 `p` |
| `positions_minus1_tensor` | `p - 1`，用于 C2 indexer 的 pair 起点 RoPE |
| `c1_out_loc_tensor` | ratio=1 的逻辑 paged 写入槽 |
| `c2_out_loc_tensor` | ratio=2 的逻辑 paged 写入槽；偶数位置尚未组成完整 pair，置为 `-1` |
| `query_start_loc_tensor` | request-major token 前缀和，以 0 开始 |
| `token_to_req_tensor` | 每个 token 所属的 batch 内请求下标 |
| `state_slot_tensor` | C2 state ring 的扁平索引 |

`p < fa_cached_token_num` 的 cache store 位置也置为 `-1`。因此，token 参与本步计算与 token 是否需要再次写 cache 是不同条件。

压缩写入槽计算使用逻辑 token 数：

```text
store_loc = block_id[p / block_token_num] * (block_token_num / ratio)
            + (p / ratio) % (block_token_num / ratio)
```

C2 owner 只统计本节点中 ratio=2 且为 KV source 的层。设其层数为 `L2`，则：

```text
state_blocks = SlotPoolCapacity() * L2
flat_slot    = compressor_slot.Get(req_id) * L2
state_slot   = flat_slot * ring_size + p % ring_size
```

当前层的偏移通过 `layer_state_ptr_tensor` 表达，偏移已乘上 ring size。`state_slot` 编码请求槽和 ring 行，层偏移由层级指针承担。底层 op 以一个 `(request slot, C2 layer)` 的 ring 为 state block，stride 按 FP32 元素计量。

ring 跨 forward step 存活，`ResetCursor` 只重置 token metadata 游标。资源池通过 `WireInflightResources` 注入 `compressor_slot`，以复用稳定请求槽。空 DP 组或 C1-only 节点不要求 C2 slot resource。

### 5.2 MQA：SWA 窗口和 cache 几何

MQA batch meta 提供 positions、SWA 写入行、窗口行索引、query starts、KV lengths；owner 解析每层的 SWA/压缩 cache 几何，layer 直接使用这些信息。

必须区分以下坐标：

- `slot_mapping_tensor`：SWA pool 的物理行，考虑 allocator block 中所有层的跨度。
- `raw_out_loc_tensor`：DSpark 注入所用的 paged 槽，使用逻辑 `block_token_num` 编码。
- `window_indices_tensor`：attention 实际读取的物理 SWA 行。

SWA block offset 必须连续，`enable_non_contiguous_swa_mode` 必须关闭。设一个 SWA allocator block 的物理行数为 `swa_rows_per_block`，则：

```text
block_index = p / block_token_num - swa_block_offsets.front()
pool_row    = swa_block_ids[block_index] * swa_rows_per_block
              + p % block_token_num
```

物理跨 block 地址使用 `swa_rows_per_block`。在这条 BF16 cache 路径中，行字节数为 `size_per_head * sizeof(uint16_t)`，物理行数由 allocator block 字节数除以行字节数得到。逻辑 `block_token_num` 用于定位请求中的 block 和块内 token。

主模型 causal 路径按请求构建 query starts，窗口宽度为 128。DSpark noncausal 路径每 token 一个 query，窗口包含 prefix 尾部及整个 draft block，宽度为 `RoundUp(128 + max_extend, 64)`；owner 的窗口容量为 `RoundUp(128 + mtp_step_num, 64)`，调用方需要保证本步窗口在该容量内。

layer 使用 SWA 和压缩 top-k 共同完成一次 softmax，sink 只计入一次，并在输出上做 inverse RoPE。DSpark noncausal attention 要求 draft layer 为 SWA-only。fused SWA RoPE 路径要求 `head_dim == 512`、`rope_dim == 64`、`num_heads != 2`。

### 5.3 Indexer：公共数据共享，ratio 数据独立

indexer batch metadata 按公共数据和压缩率数据组织：

```text
Dsv4IndexerBatchMeta
  公共：requests、positions、block table、expanded table、batch indices、cache 指针表
  ratio_metas[0]：C1 seq lengths、max KV length、chunks、Q/K LOD
  ratio_metas[1]：C2 seq lengths、max KV length、chunks、Q/K LOD
```

公共数据在一次 Prepare 中上传；C1/C2 长度和 LOD 使用独立 backing tensor，且各 decode bucket 的视图同时保留。每个 layer 按 `compress_ratio_ - 1` 选择对应 ratio meta。

对绝对位置 `p`，可见压缩长度为 `floor((p + 1) / ratio)`。每个 ratio 根据自己的长度与 Q/KV 限额构建 prefill chunk，因此长度、chunk 和 LOD 使用独立存储。

prefill chunk 同时约束 Q 数量和 gathered KV 数量。一个请求被拆到多个 chunk 时，每个 query 片段都包含所需的完整压缩 prefix。每个 chunk 的 Q/K LOD 以 0 起始，分别描述各请求片段的 Q 数量和可见 KV 数量，满足昆仑 ragged MQA 接口。

paged 多 token bucket 在 logits 阶段使用每 query 一行的 expanded block table；最终索引转换使用 request table，通过 `row / extend_len` 找到请求。prefill 通过 `batch_indices` 找到 request table 行。

indexer 输出最终映射为 attention cache 的物理行。`attn_head_dim` 表示目标 attention cache 的 head 维度，物理跨 block 行距为 `block_stride / attn_head_dim`，其中 `block_stride` 按 BF16 元素计量。index-K 和 attention cache 各自使用对应的 head 维度解释存储几何。

indexer 支持压缩率 1/2，`index_topk` 支持 512/1024/2048，压缩后的 block token 数必须为正的 2 次幂，`hierarchical_mode` 必须为 0。

## 6. 存储、指针与同步约束

### 6.1 Cursor 与容量

backing tensor 的 `shape[0]` 在这里兼作已分配元素游标。二维视图也必须增加其完整元素数：

```text
view   = backing.GetView(view_shape, cursor)
cursor = cursor + product(view_shape)
```

同一个构建周期内的 batch/bucket 视图应占用不同区间。只有上一个使用周期结束、允许复用存储时，才能 `ResetCursor`。空 batch 的 query-start 数组也可能消耗一个起始 0，容量推导要包含这些元素。

owner 根据运行配置预分配容量。indexer 的 `TakeView` 检查累计元素数；compressor/MQA 的输入组织需要保证 token、query 和窗口视图位于预分配范围内。主要容量约定如下：

| 存储 | 容量 |
| --- | --- |
| 各 owner 的 token metadata | `max_step_token_num` |
| Compressor query starts | `max_step_token_num + max_batch_size + 1` |
| MQA query starts | `max_batch_size * GetDecodeTokenNumThreshold() + 1` |
| MQA window indices | `max_step_token_num * RoundUp(128 + mtp_step_num, 64)` |
| Indexer 每个 ratio 的 chunk LOD | `4 * max_step_token_num + 2 * max_batch_size + 2` |

### 6.2 Block table 按请求与 token 分配

`creator_max_table_block_num` 为 `ModelInput` 按 `ComputeMaxBlocksPerSeq * max_batch_size` 传入的整批预算（关闭 prefix caching 时受设备可用物理 block 数裁剪）。indexer 恢复单行预分配列数，并以序列长度加投机额外 KV token 数为下界：

```text
max_table_block_num = max(floor(creator_max_table_block_num / max_batch_size),
                          ceil((max_seq_len + spec_extra_kv_tokens) / block_token_num))
```

request table 每行描述一个请求，预分配行数为 `max_batch_size`、列数为 `max_table_block_num`。expanded table 每行描述一个 token，预分配行数为 `max_step_token_num`，由 C1/C2 共用。

例如 `max_step_token_num=12288`、`max_table_block_num=512` 时，expanded table 的容量为 `12288 * 512 * sizeof(int32_t) = 24 MiB`。其容量与 ratio 数量无关。

### 6.3 Cache 指针表先绑定存储，再填地址

昆仑 creator 将 `dsa.layer_indexer_kv_cache_ptr` 绑定为 owner 提供的 host tensor；标准 builder 随后填入 block pool 规模和各层 K/V 地址。标准 builder 检查目标指针非空，并在全部填完后才标记 `layer_kv_cache_ptr_initialized`。

空 prefill bucket 也保留 `layer_kv_cache_ptr_tensor` 视图，保证纯 decode 首步在第一个 paged builder 运行前能够绑定指针表。

cache layout 定义非 source layer 对 source layer 的地址复用。后端 meta 从 layout 获取层偏移，并保持这些地址别名关系。

### 6.4 生命周期覆盖 host 和 device 两端

owner、batch meta 的 host staging、请求对象必须覆盖 H2D 的读取周期；owner 的 backing tensor、layer 表及 state ring 还必须覆盖后续 layer 执行。`ResetCursor`、重新 Partition 或修改请求都不是同步操作。

异步流水、PP 多 batch、build-ahead 或 graph replay 下，metadata 按实际 `ModelInput`/输入 slot 生命周期隔离，存储复用在前一个使用周期结束后进行。C2 请求槽容量使用 `SlotPoolCapacity()`，覆盖并发请求资源需求。

昆仑 `CommonModel::LmHead` 在 split sub-forward 路径执行 host wait；mixed forward 使用 stream 与 sampling 排序。metadata 的生命周期需要覆盖对应执行路径的实际消费周期。

## 7. 模型与后端接入约定

1. **明确 metadata 的生产者和消费者。** 从 creator/builder、module、layer 一直追到 kernel，以及 DSpark/MTP/graph 等调用路径；记录每个字段的 dtype、shape、索引语义、stride 单位、生命周期和 cache 来源。
2. **按变化维度设计 owner/batch/layer/ratio。** 将固定容量、配置和长期 state 放入 owner；本步请求、视图和 staging 放入 batch meta；明确字段跨 ratio/layer 的共享关系。执行粒度由算子能力和 tensor 布局决定。
3. **实现 Init、ResetCursor、Partition。** 从实际并发及 token/query/block 上限推导容量，包含空 batch 和最大扩展场景；绑定不同 bucket 的独立视图。检查 DP 筛选、请求顺序及 MTP token index 与标准路由一致。
4. **实现 Prepare 并接入 builder。** 明确每个外部指针、resource 的绑定时机；需要 cache 地址时先执行标准 builder。仅对被多个 builder 重复触达的统一 batch 引入 `prepared`，并定义它只表示提交状态。
5. **定义 module/layer 输入接口。** module 显式传递 tensor 与 batch meta，layer 读取后端输入。每个调用点都核对 token offset 与 meta 顺序，保证请求几何通过 typed 参数表达。
6. **处理模式、并发与后端兼容。** 覆盖 main/NextN/DSpark、纯 decode 首步、空 DP 组、source cache 复用和 graph replay。通用代码通过实际 metadata 可用性访问对象，例如检查 `GetMLA()` 返回值；模型配置有 MLA 不代表当前后端创建了 MLA shared meta。
7. **完成集成验证。** 检查各模型和后端的编译分支、metadata 创建路径和所有消费者，在目标设备完成数值、布局、容量及真实模型验证。

接入验收要求：layer 获得 metadata 的路径明确；路由与 tensor 行顺序一致；bucket/ratio 视图可同时存活；cache 指针在首个消费者前有效；H2D、前向执行和存储复用有明确时序；关键场景与独立参考结果一致。

## 8. 验证入口

| 验证目标 | 现有测试参考 |
| --- | --- |
| 累计 cursor、空 Partition、容量恰好填满、Reset 后复用 | [compressor_v41_meta_test.cpp](../../../csrc/layers/kunlun/compressor_v41_meta_test.cpp) |
| C2 每请求槽/每层/ring 行地址唯一且不越界 | 同文件的 `CompressorStateRingMappingTest` |
| C2 跨步 pair、混合请求与单独执行一致、latent/cache RoPE 语义 | [compressor_layer_test.cpp](../../../csrc/layers/kunlun/compressor_layer_test.cpp) |
| SWA 物理 stride、DSpark 窗口、容量边界、joint softmax/sink、inverse RoPE、KV 注入 | [dsv41_mqa_meta_test.cpp](../../../csrc/layers/kunlun/dsv41_mqa_meta_test.cpp) |
| 与标准路由一致、DCP+MTP 顺序、Q/KV chunk 边界、C1/C2 和 bucket 独立视图、设备内存预算 | [dsv4_indexer_meta_test.cpp](../../../csrc/layers/kunlun/dsv4_indexer_meta_test.cpp) |
| top-k 与 attention cache 物理行映射、非法 ratio 拒绝 | [dsv4_indexer_layer_test.cpp](../../../csrc/layers/kunlun/dsv4_indexer_layer_test.cpp) |
| 首次 cache 指针绑定、source cache 复用、多 extend bucket 跨页、reject/replay 与 slot reuse | [sparse_mla_indexer_test.cpp](../../../csrc/modules/attention/sparse_mla_indexer_test.cpp) 的昆仑参数化用例 |
| 全局层范围、C2 source 层识别、cache layout 地址别名及 dtype 几何 | [cache_layout_test.cpp](../../../csrc/cache_manager/cache_layout/cache_layout_test.cpp) |

在已有昆仑构建环境中，可参考以下命令。layer 测试目标要求 `WITH_KUNLUN`、`WITH_TESTING`；module 独立测试还要求 `WITH_STANDALONE_TEST`。`build` 替换为实际构建目录。

```bash
cmake --build build --target kunlun_layer_test module_sparse_mla_indexer_test

build/bin/kunlun_layer_test \
  --gtest_filter='CompressorMetaTest.*:*CompressorStateRingMappingTest*:CompressorLayerTest.*:Dsv41MqaMetaTest.*:Dsv4IndexerMetaTest.*:*Dsv4IndexerLayerTest*'

build/bin/module_sparse_mla_indexer_test \
  --gtest_filter='*SparseMlaIndexerKunlunTest*'
```

设备验证应覆盖编译、回归和真实模型执行，数值误差阈值按实际 dtype 和算子定义。metadata 的路由、索引单位、容量和异步生命周期与数值结果一起验收。
