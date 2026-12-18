# PD V2 流水线并行（Pipeline Parallel, PP）支持设计

> 状态：**阶段 A 已实现并验证**（`prefill PP ∈ {1,N}` × `decode PP = 1`，含 PP=1 回归 + prefill 多段非对称路径）。单测全绿（411/0）；PP=2 端到端（DeepSeek-V2-Lite，node0=[0,13]/node1=[14,26]）status=0、0 超时。阶段 B（`decode PP = M`）数据结构与协议已在 A 定死，待多机 sandbox 集成验（§9.3 / §10）。
> 目标：让 PD V2 覆盖 **PP > 1** 场景，并且**一步到位支持非对称 PP**（prefill 与 decode 的 PP 度、层切分可不同）。分两阶段落地，但数据结构与协议一次设计到位，阶段 B 不返工。
>
> **实现补记（vs 本设计初稿）**：施工中定位并修复了设计未预见的时序/索引 bug，并按 review 做了 4 项硬化。要点内联在下文对应节，集中索引见 [§12 实现补记](#12-实现补记落地与硬化)。

---

## 1. 背景与问题

### 1.1 当前 PD V2 的并行度覆盖

PD V2 现有实现只正确处理 **attn-TP × attn-DP** 两个维度：prefill 侧按

```
device_id = decode_attn_dp_group_id * attn_tp_decode + decode_attn_tp_rank_in_group
```

把每个 rank 的 KV 直写到 decode 的 `<inference_addr>.exec.r<device_id>`。

```146:152:csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp
    ReqDispatchPlan plan;
    plan.req = req;
    plan.picked = picked;
    plan.target_server_name = req->pd_v2_decode_engine_inference_addr + ".exec.r" + std::to_string(target_device_id);
    const int attn_dp_rank_id =
        deps_.prefill_attn_tp_per_dp == 0 ? 0 : (rank % static_cast<int>(deps_.prefill_attn_tp_per_dp));
    plan.block_ptrs = req->GetBlockPtrs(attn_dp_rank_id);
```

**PP 维度完全缺席**：代码没有任何一处消费 `PipelineConfig.lower_layer_idx / upper_layer_idx / node_rank / world_size`。

本仓库 PP 的语义：每个 PP 节点只持有连续层区间 `[lower_layer_idx, upper_layer_idx]`，其 KV pool 的 block 布局**只含本节点的层**（`node_layer_num`）。attention 层上报给 tracker 的层号是 **node-local**（0 基，直接用于索引本节点 KV 数组）。

### 1.2 PP > 1 会破坏的点（现状）

1. **dispatcher 用全模型层数初始化**，"最终层"取 `num_layers-1`（全模型），非末段 PP 节点的 local 最大层号永远够不到，barrier 永不触发。

```398:406:csrc/executor/inference_executor.cpp
void InferenceExecutor::SetupPdV2PrefillKvWrite(const PdV2RuntimeConfig &pd_v2_rt) {
  ModelConfig pd_v2_model_config;
  env_->GetModelConfig(pd_v2_model_config);
  const uint32_t num_layers = pd_v2_model_config.num_layer;   // ← 全模型层数，应为 node_layer_num
```

2. **KV pool 注册用全模型层数**，`element_size = block_size / num_layers` 在 PP>1 下算错。

```144:148:csrc/ipc/functions/create_block_manager.cpp
    const size_t num_layers = model_config.num_layer + model_config.num_nextn_predict_layers;
    Status s = pd_v2_connector_->RegisterKvPool(base, total_bytes, block_size, num_blocks, num_layers);
```

3. **chunk 偏移用全局层号**，但源/目标 block 只含本节点层，偏移越界或错位。
4. **目标寻址只有单个 decode 节点**，无法定位"持有某层的 decode PP 节点"。
5. **完成/barrier 是单 engine 语义**，无法覆盖跨 PP 节点的 KV 写。
6. **PeerSelector 选单 peer**，而非一条 PP 流水线。

---

## 2. 设计原则

把所有 PP 相关逻辑收敛到 **「全局层 → 放置位置(placement)」映射**，其余全部由它推导。

### 2.1 原则 1：`element_size` 全局常量，`block_size` 随节点变

每层每块字节数 `element_size = heads × head_dim × dtype × block_tokens`，与"节点持有几层"无关，**所有 PP 节点相同**。随节点变化的只有：

```
block_size_d = element_size × node_layer_num_d
```

于是任意全局层 `L` 在 decode 节点 `d`（持有 `[lo_d, hi_d]`）、逻辑块 `blk`、attn-TP rank `r` 的目标地址是**唯一公式**：

```
target_offset = base_va[d][r] + blk × block_size_d + (L − lo_d) × element_size
```

对称/非对称、prefill/decode PP 度是否相同，全部套这一个公式。

> **前置约束**：该公式要求"每层等宽 KV"。DSA/SWA 等每层 KV 大小不一致的模型不满足（现有 `block_size/num_layers` 本身已是近似）。这类模型的 PP+PD 需要 per-layer 偏移表，列为后续，不在本设计范围。

### 2.2 原则 2：请求携带完整 decode 拓扑，任一 prefill stage 可寻址任一 decode 节点

prefill PP 内部本就是流水线：请求进入 **stage 0（master engine）**，hidden state 沿现有 PP 数据通道逐段下传。每个 stage 只按**自己持有的层区间**过滤要写的 decode 节点。因此 `PrefillRequest` 必须携带**所有 decode PP stage** 的放置信息。decode PP 度是 1 还是 M，只是 `stages` 数组长度不同，**代码路径一致**。

### 2.3 原则 3：dispatch 按「chunk × 命中的 decode stage」二维拆分

一个 prefill chunk 的层可能落到不同 decode 节点（目标不连续），因此 chunk 内再按 decode 节点边界切子区间。每个子区间在**源(prefill-local)与目标(decode-local)两侧都连续**，仍是每 block 一条 entry：

```
对 chunk 覆盖的每个 decode 节点 d:
  sub_lo = max(chunk_lo, lo_d);  sub_hi = min(chunk_hi, hi_d)
  src_off = (sub_lo − pf_lo) × element_size                        // prefill 本地连续
  dst_off = base_va[d][r] + blk × block_size_d + (sub_lo − lo_d) × element_size
  len     = (sub_hi − sub_lo + 1) × element_size
```

对称 PP 时命中的 decode 节点恒为 1，退化为现有逻辑，故此段代码一次写好、对称非对称通用。

---

## 3. 数据模型 / Wire

`DecodeTopology` **直接替换** `PrefillRequest.decode_targets` + `decode_attn_dp_group_id`，不保留双路径（prefill/decode 必须一起升级）。

```cpp
// 一个 decode PP stage 的 KV 放置信息（该 stage 内所有 attn-TP rank 共享 block ids）。
struct DecodeStagePlacement {
  uint32_t stage_idx = 0;
  // 主层全局区间 [lo, hi]（含）。
  uint32_t layer_lo = 0;
  uint32_t layer_hi = 0;
  // nextn / MTP 层全局区间；无则 lo>hi。末段 PP 节点持有，接在主层之后。
  uint32_t nextn_lo = 1;
  uint32_t nextn_hi = 0;
  uint32_t node_layer_num = 0;        // 主层 + nextn 层数（本 stage 实际 block 层数）
  std::string inference_addr;         // 该 decode 节点 engine server_name 基址
  uint64_t block_size = 0;            // = element_size × node_layer_num（本 stage）
  std::vector<uint64_t> kv_pool_base_va;  // 下标 = decode_attn_tp_rank_in_group
  MSGPACK_DEFINE_MAP(stage_idx, layer_lo, layer_hi, nextn_lo, nextn_hi,
                     node_layer_num, inference_addr, block_size, kv_pool_base_va);
};

// 整个 decode 集群对本请求的拓扑视图。
struct DecodeTopology {
  uint32_t attn_tp_decode = 0;
  uint32_t attn_dp_group_id = 0;
  uint64_t element_size = 0;               // 全局常量：每层每块字节数
  uint32_t cached_block_count = 0;         // 前缀缓存跳过（对所有层/节点一致）
  uint32_t decode_prefix_cache_offset = 0;
  std::vector<DecodeStagePlacement> stages;  // 按 layer_lo 排序，size = decode_pp_world_size
  MSGPACK_DEFINE_MAP(attn_tp_decode, attn_dp_group_id, element_size,
                     cached_block_count, decode_prefix_cache_offset, stages);
};
```

- `kv_block_ids`（全请求共享逻辑块号）继续走 `PrefillStagePayload`（已因 64KB notify 限制放在那）。PP 各节点块号一致（`PipelineConfig` 要求 `device_block_num` 全节点相同）。
- 运行时侧新增 `DecodeTopologyLite`（放 `pd_v2/public/pd_v2_types.h`，避免 `runtime/` 依赖 msgpack），挂到 `ExecutorInferRequest`，替换现有三字段：

```160:164:csrc/runtime/executor_infer_request.h
  std::vector<pd_v2::DecodeTargetLite> pd_v2_decode_targets;
  std::string pd_v2_decode_engine_inference_addr;
  uint32_t pd_v2_decode_attn_dp_group_id = 0;
```

- 影响面（全部改为消费 `DecodeTopology(Lite)`）：`prefill_request_wire.*`、`pd_v2_types.h`、`runtime/{infer_request,executor_infer_request,request}.h`、`runtime/schedule_output.cpp`(序列化)、`engine/model_driver.cpp`、`endpoints/pd_v2/pd_v2_prefill_endpoint.cpp`、`mooncake_engine_connector_{decode,prefill}.cpp`、`pd_v2_kv_dispatcher.*`，及对应单测。

---

## 4. Decode 拓扑聚合：始终 all-gather

### 4.1 统一调用点

KV pool 注册完成后，decode engine **始终**调用一次 `SynchronizeDecodeTopology(local_placement, &topology)`，构造 `PrefillRequest` 时只读这份缓存。**没有 `if (pp == 1)` 的业务分叉。**

```text
KV pool 注册完成
  → SynchronizeDecodeTopology(local, &topology)   // PP=1 / PP>1 同一调用点
  → 缓存 topology；BuildPrefillRequest 只读它
```

### 4.2 传输层对 world_size==1 短路（唯一的 guard）

严格约束：standalone 模式**没有** `distributed_control_coordinator_`（仅 `!IsStandalone()` 时创建），因此 world_size==1 不能走 ControlChannel。

因此把聚合封装成 pd_v2 自己的 helper，**不硬依赖 ControlChannel 对象**：

- `world_size == 1`：直接返回本地单段拓扑（`stages.size()==1`），不碰 socket、不要求 `MASTER_HOST`。
- `world_size > 1`：worker 上报 master、master 收齐 `world_size` 份（含自身）后广播回全体（复用 decode 集群 ControlChannel，模式同 `SynchronizeEPCommunicationConfig`）。

统一性体现在**调用点与数据结构**；传输层对 world_size==1 的短路是唯一 guard，业务逻辑（构造/消费 `DecodeTopology`）完全一致。阶段 B 只是 worker 循环从 0 次变为 N-1 次。

### 4.3 有界等待：超时则 Initialize 失败

远端 all-gather **不可无限阻塞**（否则某 rank 慢/挂 → 整簇 hang）。也不允许用残缺拓扑继续服务（缺段层 KV 无人写，却仍按完整 PP 接请求）。实现约束：

- **有界等待**：chief / worker 均以 `kPdV2DecodeTopologyGatherTimeout{300s}`（`control_channel.cpp`）`wait_for`。这是 **Initialize 期间** 的一次 all-gather，不是请求处理超时。启动全程与请求时钟的对照见 [§8](#8-时序)。
- **超时即失败**：未收齐 `world_size` 份拓扑段 → 返回错误，**不**广播部分拓扑、**不**降级为 local-stage-only。错误沿 `RegisterPdV2DecodeHook` / `SyncPdV2DecodeTopologyWorker` → `Initialize` 返回，进程起不来。
- **解析端同样 fail-loud**：`ParseAggregatedDecodeTopology` 遇到 `n==0` 空段或 `stages.size() != world_size`（`world_size>1`）即失败，防止不完整聚合被当成可用拓扑。
- **接收端上界**：两个 `PdV2DecodeTopology` handler 收包时对 `data_size` 做 `≤ kMaxPdV2TopologyPayloadSize`（8192）校验，与发送端对称（`control_channel.cpp`），防越界读固定 payload 缓冲。

---

## 5. Prefill 侧改造

### 5.1 本节点层区间贯通

`SetupPdV2PrefillKvWrite` 从 `PipelineConfig` 取本 stage 层区间，`Deps` 新增 `pf_lower_layer_idx`、`pf_node_layer_num`（主层+nextn）、`pf_pp_rank`、`pf_pp_world_size`；tracker 用 `node_layer_num` 初始化。

### 5.2 KV pool 注册口径

`create_block_manager.cpp` 的 `RegisterKvPool` 改为注册 **node_layer_num**（主层+本节点 nextn），使 `element_size = block_size / node_layer_num` 正确，并作为全局常量写入 `DecodeTopology`（各节点应一致，可交叉校验）。

### 5.3 dispatcher 泛化

- `IsChunkEndLayer / ChunkStartOffset / ChunkSize` 全部基于 `node_layer_num`，"最终层" = 本节点 local 末层。
- `BuildDispatchPlans` 把 target 解析扩展为 per-(decode stage)：`{server_name_d, base_va_d[r], block_size_d, [lo_d,hi_d]}`。
- `DispatchChunkEnd` 按原则 3 的二维拆分提交 entry。

#### 5.3.1 时序 + 索引 bug（实现修复，设计初稿未预见）

施工中定位到两处必修 bug，若不修则 PP>1 barrier 永不触发（30s kv-done 超时 → decode HTTP 3010）：

1. **层配置时序竞争**：`SetupPdV2PrefillKvWrite` 在引擎同步 PP 层切分**之前**被调用（`InferenceExecutor::Initialize` 早于 `InferenceEngine::Initialize` 的 `SynchronizeNodeLayers`/`ResetPipelineConfig`），此刻 `pipeline_config.lower/upper_layer_idx == -1`，取到全模型层数而非本节点区间。
   - **修复**：dispatcher 的节点级层配置**惰性解析**——`Deps` 带 config provider（lambda 捕获 `env_`），首次 `OnLayerComplete`（真实推理时，远晚于 `ResetPipelineConfig`）解析并缓存本节点 `[pf_lo, pf_hi]`/`node_layer_num`，之后 `resolved_config_` 不可变（tracker-monitor 与 submit worker 线程共读）。provider 未设/无效时回退旧 eager 值（standalone/单测）。
   - **tracker 例外**：`PdV2LayerEventTracker` 按 **GLOBAL** 层号索引，其 size 必须保持全模型跨度（`num_layer + nextn`），**不可**切成 node-local，否则末段节点的高层号被静默丢弃。只有 dispatcher 用 node-local 边界。
2. **GLOBAL/LOCAL 层号混用**：attention 层上报的是 GLOBAL 层号，但 chunk 偏移算式按 LOCAL 0 基。完成触发若用 `li == num_layers-1`（GLOBAL 比 COUNT）则非末段节点永不触发。
   - **修复**：`OnLayerComplete(rank, epoch, global_idx)` 先按本节点 owned 集合 `[pf_lo,pf_hi] ∪ [nextn_lo,nextn_hi]` 过滤，再换算 `local_off = global - pf_lo`（nextn 段接在主层后），chunk 算式与完成触发全部走 LOCAL offset；完成触发 = "本节点 owned 末层"（等价 V1 `TransferEngine` 的 `layer_offset == layer_num_-1`）。每个 PP stage 在各自末层触发。

---

## 6. 完成 / Barrier：worker 回流 entry（decode 不变）

### 6.1 现状：完成集约是 engine 本地的

worker executor 的 `PdV2KvBarrier` 只经 IPC 上报**本进程 engine**：

```862:862:csrc/engine/inference_engine.cpp
      if (auto p = weak_endpoint.lock()) p->OnBarrierDone(req_id, status);
```

entry engine 的 `PdV2PrefillCompletion::Admit(..., expected_barrier_reports = num_decode_targets)` 只等**本机 executor** 的 barrier。prefill PP>1 时，KV 写发生在各 worker 节点的独立进程，其 barrier 到不了 entry engine —— **这是必须解决的硬伤**。

### 6.2 选定方案：worker barrier 经 prefill ControlChannel 回流 entry

- worker 节点的 KV-done（按 `req_id`）沿**已有 prefill 集群 ControlChannel** 回流到 entry（模式同 sampling output 从 worker 回 master）。
- entry 收齐 `prefill_pp_world_size` 份 KV-done + 本机 tokens 后，仍发 **一条** `PrefillComplete` 给 decode。
- **decode 侧完全不变**，PP 复杂度收敛在 prefill 集群内部。
- 任一节点 KV-done 为失败 → entry 发 `kFailed`。

代价：ControlChannel 新增一个 barrier 回流消息类型；entry 的 expected 从 `num_decode_targets` 改为「本机 targets 数 + 各 worker KV-done」。

> **被否决的替代**：各 prefill stage 直接给 decode 发 ack、decode 聚合 P 条。否决理由：改写 decode 完成逻辑、要求每个 worker engine 都有到 decode 的反向 notify 通道，复杂度更高且分散。

#### 6.2.1 落地：`SyncPdV2PrefillWorker`（实现）

设计初稿只到"worker barrier 经 ControlChannel 回流"，实现中发现 worker 侧 barrier-done 经 IPC 上报后**以 "no callback registered" 被丢弃**，KV-done 到不了 entry → `expected_node_reports` 永远收不齐。补 worker→entry 回流链路：

- `InferenceEngine::SyncPdV2PrefillWorker()`（`inference_engine.cpp:985`，`Initialize` 尾部 `:577` 调用）：**chief-only**、在分布式块外建轻量 completion 聚合器，聚合本节点 attn-TP 份 barrier-done 后 fire `report_kv_done_fn = coord->ReportPdV2KvDone(req_id, status)` 把本节点 KV-done 回流 entry。
- entry 侧 `prefill_pp_world_size = GetWorldSize()`（`inference_engine.cpp:1094`）；`PdV2PrefillCompletion` 按 `req_id` 聚合到 `expected_node_reports` 后发**一条** `PrefillComplete`。任一份 status 失败 → `kFailed`。
- 阶段 A（world=1）此链路同样跑通（worker=0，本机直接聚合）。

### 6.4 完成超时：两条时间线（实现）

单一 admit-based 超时会误杀长排队/慢计算的合法 prefill。`PdV2PrefillCompletion` 拆两条（`pd_v2_prefill_completion.h`）：

- `kv_done_timeout{30s}`：从**计算完成**（`tokens_ready`，`kv_deadline_started`）起算，界定"KV 已算完、等各 PP stage KV-done 回流聚合"的窗口。
- `overall_timeout{120s}`：从 `Admit`（计算前）起算的绝对兜底，防 compute 永不结束。
- 判定（`pd_v2_prefill_completion.cpp:167`）：`kv_deadline_started ? (now - kv_deadline_time >= kv_done_timeout) : (now - admit_time >= overall_timeout)`。

### 6.3 关键约束

- **聚合按 `req_id`，不能按 `epoch_id`**：`epoch_id` 是各节点 `BeginBatch` 本地自增，跨节点不一致。当前 barrier 上报正是按 `req_id`，保持。

---

## 7. PeerSelector：从单 peer 到 PP group

- 可路由单位改为 **prefill PP group**（一条流水线的 stage 集合，用 `node_rank` + group id 归并）。
- `HealthyPeers`：组内所有 stage `healthy` 才可选。
- `Select` 返回 group 的 **stage 0（master engine）** 地址用于投递（只有 master 驱动调度）；选择表要么只登记 master，要么任一成员映射到 master。
- `PeerHealth` 增加 `pp_world_size` / `pp_stage_idx` / `pp_group_id`（MAP 编码，旧版本填 0 退化为 PP=1）。`pp_group_id` 由 engine 从 `hash(cluster_name, inference_addr)` 派生（`mooncake_engine_connector_discovery.cpp`），避免硬编码 0 导致多 group 归并串台。
- 组内各 stage `free_kv_blocks` 相同（`device_block_num` 一致），用任一即可代表组。

---

## 8. 时序

Decode / Prefill 是两套独立 PP 簇，各自 `Initialize`，请求阶段才相交。下面两张图按 **PP>1** 画出；decode PP=1 时拓扑 gather 走 `world_size==1` 短路（不进 ControlChannel），prefill PP=1 时没有 worker 回流。

### 8.1 启动时序

两台机谁先起、差几分钟，由 **入簇 Barrier（无界）** 消化，不是 300s 拓扑 gather。拓扑 gather 发生在入簇、分图层、对齐 block、`RegisterKvPool` **之后**，只框「已经入簇的 rank 把本 stage 放置信息报到齐」。

```mermaid
sequenceDiagram
  autonumber
  participant D0 as Decode chief (rank 0)
  participant DCC as Decode ControlChannel
  participant D1 as Decode worker (rank 1)
  participant P0 as Prefill chief (rank 0)
  participant PCC as Prefill ControlChannel
  participant P1 as Prefill worker (rank 1)

  rect rgb(245,245,245)
    Note over D0,D1: Decode 簇入簇（Prefill 簇对称，省略细节）
    D0->>DCC: Listen（失败最多重试 600s）
    D1->>DCC: Connect + AddNode（失败最多重试 600s）
    D0->>DCC: Barrier() 无界 wait 直到全部入簇
    DCC-->>D1: Barrier rsp
  end

  par Decode / Prefill 簇内继续并行 Initialize
    D0->>DCC: SynchronizeNodeLayers（无界）
    DCC-->>D1: 本 stage 层区间
    D1->>D1: LoadWeight / LoadModel
    D0->>D1: SynchronizeCacheBlockNum（无界）
    D0->>D0: CreateBlockManager / RegisterKvPool(node_layer_num)
    D1->>D1: CreateBlockManager / RegisterKvPool(node_layer_num)
    D0->>DCC: Barrier（无界）
    D1->>DCC: Barrier
  and
    P0->>PCC: 同一套 Listen/Connect/Barrier + 分图层 + block 对齐 + RegisterKvPool
    P1->>PCC: 同上
  end

  rect rgb(232,240,254)
    Note over D0,D1: Decode 拓扑 all-gather（Initialize 内一次；wait_for 300s）
    D1->>DCC: CONTROL_REQ 本 stage placement
    D0->>DCC: 写入 rank0 本段，wait_for size==world_size
    alt 300s 内收齐
      DCC-->>D1: CONTROL_RSP 聚合 DecodeTopology
      D0->>D0: Parse + SetCachedDecodeTopology（后续请求只读这份缓存）
      D1->>D1: 聚合结果丢弃（worker 不 dispatch）
    else 超时未齐
      D0-->>D0: Initialize 失败（不广播、不缓存部分拓扑）
      D1-->>D1: 等不到 RSP → Initialize 失败
    end
  end

  P0->>P0: RegisterPdV2PrefillEndpoint（expected_node_reports = prefill_pp_world_size）
  P1->>P1: SyncPdV2PrefillWorker（本机 barrier-done → ReportPdV2KvDone）
```

要点：

- **300s 只出现在 Decode 拓扑 gather**，不是 KV RDMA、也不是某节点处理一条请求的超时。
- 启动时刻差：node 1 还没起来时，chief 卡在 **Barrier**，走不到 `SynchronizeDecodeTopology`。
- 超时与「创建是否完整」无关：齐不齐只看 `size()==world_size_`；超时只表示拒绝再等，并让 `Initialize` 失败。

### 8.2 请求交互时序

Decode 用缓存的完整 `DecodeTopology` 构造 `PrefillRequest`。Prefill 各 stage 只写自己持有的层；完成集约在 Prefill 簇内做完，decode 只收 **一条** `PrefillComplete`。

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant D as Decode entry
  participant PS as PeerSelector
  participant P0 as Prefill stage0 (master)
  participant Pk as Prefill stage k
  participant DV as Decode KV pools（各 PP stage）

  C->>D: generate
  D->>D: 分配 kv_block_ids，读缓存 DecodeTopology
  D->>PS: 选 healthy Prefill PP group
  PS-->>D: group 的 stage0 地址
  D->>P0: SubmitPrefillRequest(DecodeTopology 全量 + kv_block_ids)

  P0->>P0: Admit（overall_timeout 120s 起算）
  P0->>Pk: hidden state（既有 PP 数据通道）+ ScheduleOutput 携带拓扑

  par 各 Prefill stage 只写本节点层区间
    P0->>P0: 计算 → tokens_ready（kv_done_timeout 30s 起算）
    P0->>DV: RDMA KV（chunk × 命中的 decode stage，原则 3 二维拆分）
    P0->>P0: 本机 barrier-done
  and
    Pk->>Pk: 计算本 stage 层
    Pk->>DV: RDMA KV（本 stage 层 ∩ 各 decode stage）
    Pk->>Pk: 本机 barrier-done → ReportPdV2KvDone(req_id)
    Pk-->>P0: KV-done 经 Prefill ControlChannel
  end

  alt 收齐 pp_world_size 份 KV-done + tokens
    P0-->>D: 一条 PrefillComplete(tokens/metrics)
    D->>D: decode 生成
    D-->>C: response
  else 任一份失败 / kv_done 30s / overall 120s
    P0-->>D: PrefillComplete(kFailed)
    D-->>C: 失败
  end
```

与启动时钟的对照：

| 时钟 | 何时 | 超时后果 |
|---|---|---|
| Decode 拓扑 `wait_for` 300s | `Initialize`，一次 | **进程起不来** |
| `overall_timeout` 120s | 请求 Admit 起 | 该请求 `kFailed` |
| `kv_done_timeout` 30s | 该请求 tokens_ready 起 | 该请求 `kFailed` |

decode PP>1 时 `DV` 为多个 stage：同一条 Prefill 请求里的 `stages[]` 变长，dispatcher 循环命中多段；PrefillComplete 仍是一条，decode 完成逻辑不变。

---

## 9. 阶段划分

### 9.1 共同底座（阶段 A 即最终形态，B 不改形状）

- `DecodeTopology` 替换 `decode_targets`（wire + Lite + ScheduleOutput + 入口）。
- 唯一寻址公式 + chunk 二维拆分。
- `SynchronizeDecodeTopology` 始终调用；world_size==1 传输层短路。
- 请求进 stage 0，拓扑随 ScheduleOutput 下传。
- 完成集约的跨节点形态（§6.2）接口与消息类型**在 A 定死**。
- placement 含 nextn 四元组。

### 9.2 阶段 A：通用引擎 + decode 拓扑长度为 1

**目标**：跑通 `prefill PP ∈ {1, N}` × `decode PP = 1`（含 PP=1 回归 + prefill 多段/decode 单节点这条真正的非对称路径）。

| 块 | 内容 |
|---|---|
| Wire/运行时 | `DecodeTopology` 就位，`stages` 恒为 1 段 |
| 拓扑聚合 | `SynchronizeDecodeTopology`：world_size==1 本地短路；接口按多段定义 |
| dispatcher | Deps 带本节点层区间；tracker/chunk-end/最终层按 node_layer_num；dispatch 按 stage 循环（A 里 1 次） |
| RegisterKvPool | 注册 node_layer_num |
| decode 构造请求 | 只读拓扑填 wire |
| 完成/barrier | worker→entry 回流形态定型（A 里 worker=0，同样跑通）；按 req_id 聚合 |
| PeerSelector | 单位改 PP group，组大小 1 行为同现状 |
| 测试 | wire round-trip；**dispatcher 二维拆分用合成 M=3 拓扑单测**；all-gather world_size==1；现有 routing/epoch/split-fuse/barrier 回归 |

阶段 A **不做**：decode 多 stage 上报、decode PP>1 跨节点 base_va 聚合。

### 9.3 阶段 B：decode 拓扑变为 M 段

**目标**：`prefill PP = N` × `decode PP = M`（任意，含对称 N=M）。

| 块 | 内容 |
|---|---|
| all-gather 远端 | `world_size>1` worker 上报/master 广播（函数体与 A 相同，循环非空） |
| 填多段 stages | 各段自己的层区间、addr、block_size、per-rank base_va |
| dispatch | 一个 chunk 命中多 decode 段的子区间拆分真正发生（A 已写好循环） |
| 完成聚合 | 仍由 entry 按 pp_world_size 聚合，无新协议 |
| 验证 | **decode 分布式 PP 的 block id 跨段一致性**（否则退化为 per-stage id 列表）；ControlChannel world_size=2 round-trip |
| 测试 | prefill PP=2 × decode PP=3 偏移切分 |

阶段 B **不再动**：wire 字段、dispatcher 算法、barrier 计数规则、PeerSelector 组语义、RegisterKvPool 口径。

---

## 10. 前置约束与后续项

**前置约束（本设计成立的条件）**
- 每层等宽 KV（MHA/GQA/MLA 满足；DSA/SWA 异构层不满足）。
- prefill/decode 两端 KV 元素布局一致（dtype/heads/head_dim/block_tokens 相同）——裸字节直写的既有约束。
- decode PP>1 时 block id 跨段一致（阶段 B 验证）。

**故意留到后续（不属于 A/B）**
- prefill/decode attn-TP 不对齐时的 slice/replicate（现有 TBD）。
- prefix cache 跨 PP 段不一致的专门策略（当前统一用整请求级 `cached_block_count`）。
- 异构层模型的 per-layer 偏移表。

---

## 11. 待确认（已定案）

1. §6.2 完成集约方案（worker→entry 回流、decode 不变）—— **采纳并实现**（`SyncPdV2PrefillWorker` + `ReportPdV2KvDone`，§6.2.1）。
2. §4.2 拓扑聚合 helper 复用 decode 集群 ControlChannel（distributed 时）—— **是**；world_size==1 传输层短路，`>1` 复用 ControlChannel（模式同 `SynchronizeEPCommunicationConfig`），并加 300s 有界等待：超时则 Initialize 失败（§4.3）。
3. wire 直接替换 `decode_targets`、prefill/decode 同步升级 —— **确认**，不保留双路径。

---

## 12. 实现补记（落地与硬化）

设计初稿 → 实现的差异集中索引（细节见各节内联）：

**必修 bug（设计未预见）**
- 层配置时序竞争 + GLOBAL/LOCAL 层号混用 → dispatcher 惰性解析 + LOCAL offset 换算（§5.3.1）。若不修 PP>1 barrier 永不触发。
- worker barrier-done 被 IPC "no callback registered" 丢弃 → 新增 `SyncPdV2PrefillWorker` 回流（§6.2.1）。

**review 驱动的硬化（4×P1 + 2 项）**
- P1-1 chief `GetKvBufferVa` 失败 fail-loud + 重试（不再静默 VA=0）。
- P1-2 `pp_group_id = hash(cluster_name, inference_addr)`，去硬编码 0（§7）。
- P1-3 拓扑 all-gather 有界 `wait_for(300s)`：超时则 Initialize 失败，不降级为部分拓扑；解析端空段 / 段数不齐同样失败（§4.3）。
- P1-4 完成超时拆 `kv_done`（compute-finish 起算）+ `overall`（admit 兜底）（§6.4）。
- F-2 接收端 `data_size ≤ kMaxPdV2TopologyPayloadSize` 上界校验（§4.3）。

**验证状态**
- compile 16/16、unit 411/0 全绿；关键单测：`pd_v2_decode_topology_sync_test`（含空段 / 段数不齐硬错误）、`pd_v2_prefill_completion_test`、`pd_v2_peer_selector_test`。
- PP=2 端到端跑通、0 超时。
- **未验证（留阶段 B 多机 sandbox）**：decode PP>1 `kv_block_ids` 跨段一致性（§10 前置约束）；多进程 all-gather 超时触发的 Initialize 失败（单测仅覆盖解析层）。
