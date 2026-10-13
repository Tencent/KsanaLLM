# PDv2 P/D 独立 ADP 支持方案与实现总结

> 需求：TAPD `1070131059138214967`
> 范围：事件调度（EDS）下的 PDv2，重点覆盖 DeepSeek-v4 使用的 FA、SWA、c128、c4、c4-indexer 资源。
> 状态：当前初步测试未发现问题；仍建议完成标准 Linux/CUDA 单测及多卡矩阵验证。

## 1. 背景与目标

Prefill（P）和 Decode（D）允许分别配置 `attn_data_para_size`，因此两侧 attention tensor parallel 数可以不同：

```text
p_attn_tp = P.tensor_parallel_size / P.attn_data_para_size
d_attn_tp = D.tensor_parallel_size / D.attn_data_para_size
```

本方案不要求 P、D 的 ADP 或 attention-TP 相等，支持：

- `P = D`：一对一传输；
- `P > D`：部分 P rank 参与传输；
- `P < D`：一个 P rank 向多个 D rank 扇出；
- `P = 1`：单个 P rank 向所有 D rank 扇出。

核心目标是保证 Decode 侧每个目标 rank 都恰好收到一份正确数据，并且 FA、SWA、compressor state 的寻址和生命周期互不混淆。

## 2. DP 支持方案

### 2.1 P/D 拓扑独立

Decode 目标设备完全由 D 侧拓扑确定：

```text
target_device_id = decode_attn_dp_group_id * d_attn_tp + d_rank
```

Prefill 源完全由 P 侧请求归属和 P 侧拓扑确定：

```text
source_dp_group      = prefill_global_rank / p_attn_tp
source_rank_in_group = prefill_global_rank % p_attn_tp
```

Replica 路由中，源 rank 必须属于 EDS 分配给请求的 P DP 组：

```text
source_dp_group == req->attn_dp_group_id
```

不能用 Decode DP group 推导 Prefill DP group，也不能假设两侧 global rank 相等。

### 2.2 两类路由模式

当前实现按请求实际携带的资源选择路由，不依赖 `use_dsv4_attn` 或具体模型类型。

#### FA-only：direct-rank

仅传 FA 时保留原有 rank-sharded 语义：

```text
owned = target_device_id == prefill_global_rank
```

FA-only 仍要求：

```text
d_attn_tp <= p_attn_tp
```

FA-only 不做 modulo 扇出，也不把一个 P rank 的 FA 数据复制到多个 D rank。每个 P global rank 只检查是否存在 physical device id 与自己相同的 D target；命中后，将该 P rank 的 FA block 按 layer chunk 写入对应 D target，并根据 `cached_block_count` 跳过 Decode 已命中的 prefix block。

以下示例假设 P、D 请求都位于 DP group 0：

| P attention-TP | D attention-TP | FA-only 映射 | 结果 |
|---:|---:|---|---|
| 4 | 4 | `P0→D0, P1→D1, P2→D2, P3→D3` | 一对一传输各 rank 的 FA block |
| 4 | 2 | `P0→D0, P1→D1` | P2/P3 没有匹配 target，不参与传输 |
| 4 | 1 | `P0→D0` | P1/P2/P3 不参与传输 |
| 2 | 4 | 无合法映射 | Prefill endpoint 在传输前拒绝 `D>P`，不会部分写入 |
| 1 | 4 | 无合法映射 | Prefill endpoint 在传输前拒绝 `D>P` |

例如 `P=4,D=2` 时，D 侧只有 `D0`、`D1` 两个 target：P0 将自己的 FA blocks 写到 D0，P1 写到 D1；P2、P3 不会参与，也不会把自己的内容合并或复制到 D0/D1。该行为保持原有 FA rank-sharded 语义。

这样不会把其他按 attention head 分片的普通模型错误地当作完整副本复制。

#### 存在 SWA 或 compressor state：replica fan-out

当 target 携带 SWA block，或携带任一 c128/c4/c4-indexer state 时，采用组内轮转 owner：

```text
owner_in_group(d_rank) = d_rank % p_attn_tp
owner_global = req->attn_dp_group_id * p_attn_tp + owner_in_group
```

每个 D target 只有一个 P owner；一个 P owner 可以负责多个 D target。

示例：

| P attention-TP | D attention-TP | 映射 |
|---:|---:|---|
| 4 | 4 | `P0→D0, P1→D1, P2→D2, P3→D3` |
| 4 | 2 | `P0→D0, P1→D1`，P2/P3 不参与 |
| 4 | 1 | `P0→D0`，P1/P2/P3 不参与 |
| 2 | 4 | `P0→D0/D2, P1→D1/D3` |
| 1 | 4 | `P0→D0/D1/D2/D3` |

### 2.3 Barrier 计数

Replica 路由下，barrier 的参与单位是 active Prefill source rank，不是 Decode target：

```text
expected_barrier_reports = min(p_attn_tp, d_attn_tp)
```

每个 active source 完成自己名下所有 targets 后只上报一次。

FA-only 保持原有计数：

```text
expected_barrier_reports = d_attn_tp
```

即使 full-prefix-hit 导致没有实际 RDMA entry，active source 仍会上报 barrier，避免请求永久等待。

## 3. PD 之间的完整传输链路

```mermaid
sequenceDiagram
    participant DHook as Decode PdV2DecodeHook
    participant DConn as Decode Mooncake Connector
    participant PConn as Prefill Mooncake Connector
    participant PEP as PdV2PrefillEndpoint
    participant EDS as Prefill EDS
    participant Disp as PdV2KvDispatcher
    participant RDMA as Mooncake RDMA
    participant Barrier as PdV2KvBarrier
    participant Completion as PdV2PrefillCompletion

    DHook->>DConn: SubmitPrefillRequest
    DConn->>DConn: 构造每个 DecodeTarget
    DConn->>PConn: RDMA 写 PrefillStagePayload
    DConn->>PConn: 发送轻量 PrefillRequest 通知
    PConn->>PConn: 读取 stage、回填 FA/SWA block 列表
    PConn->>PEP: IncomingPrefillRequest
    PEP->>PEP: topology/资源校验与 barrier 计数
    PEP->>EDS: SubmitAsync(Request)
    EDS->>Disp: ScheduleOutput / ExecutorInferRequest
    Disp->>Disp: 建立 source→targets 计划
    Disp->>RDMA: 写 FA/SWA/state 到各 Decode target
    Disp->>Barrier: 每个 active source 上报一次
    Barrier->>Barrier: drain 全部 request batch
    Barrier->>Completion: ReportPdV2BarrierDone
    Completion->>DConn: tokens_ready && barrier_done 后完成通知
    DConn->>DHook: OnPrefillComplete
    DHook->>DHook: 恢复 KV/state 并进入 Decode
```

### 3.1 Decode 侧发起

`PdV2DecodeHook::Process` 完成：

1. 确定远端 Prefill 路由；
2. 根据 prefix 命中计算 `cached_block_count` 和 `decode_prefix_cache_offset`；
3. 对 SWA 执行 tail-only 裁剪；裁剪失败时退化为全量 SWA 传输；
4. 构造 `PdV2AuxTransferSubmit`，携带 SWA block ids、对应 FA 全局 offsets 和 SWA prefix 数；
5. 调用 `PdV2ConnectorInterface::SubmitPrefillRequest`；
6. 请求进入 `kWaitAsyncResult`，等待远端 Prefill 完成。

### 3.2 Decode target 构造

`MooncakeEngineConnector::BuildPrefillRequest` 按 `d_attn_tp` 构造一个 `DecodeTarget[]`：

- FA：查询每个目标 device 的 KV pool base；
- SWA：只有请求实际携带 SWA block 时查询 SWA pool；
- State：分别探测 c128、c4、c4-indexer pool；
- 任一 state pool 存在时，为该目标 device 预留 compressor slot；
- 三类 state 共用 slot id，但各自使用独立 base 和 stride。

目标地址使用：

```text
<decode_engine_inference_addr>.exec.r<target_device_id>
```

不需要新增 per-target server 或 Prefill source rank 字段。

### 3.3 Stage payload 与控制通知

大体积请求数据放入 `PrefillStagePayload`：

- input tokens；
- FA block ids；
- SWA block ids；
- SWA 对应的 FA 全局 offsets。

Decode 先将 stage payload RDMA 写入 Prefill 的 host stage pool，再发送只携带 stage descriptor 和 `DecodeTarget[]` 的轻量通知。

Prefill connector 读取并反序列化 stage，将共享的 FA/SWA block 列表回填到每个 target，然后发送 StageAck 回收 stage credit。stage descriptor、反序列化或 SWA ids/offsets 异常时直接失败，不进入 EDS。

### 3.4 Prefill 准入与调度

`PdV2PrefillEndpoint::OnIncoming` 在提交 EDS 前校验：

- target rank 范围、完整性和唯一性；
- FA base、block 列表和 prefix count；
- SWA base、ids、offsets 和 prefix count；
- 每类 state 的 base/stride 是否成对；
- state mask 是否在所有 targets 间一致；
- 有 state 时 slot 必须有效；
- FA-only 的 `D>P` 不允许。

校验通过后，将 `DecodeTargetLite[]` 写入请求并计算 barrier 期望数，然后通过 `LocalEndpoint::SubmitAsync` 进入 Prefill EDS。

### 3.5 Prefill dispatcher 与 RDMA

`PdV2KvDispatcher::BuildDispatchPlans`：

1. 根据资源选择 direct-rank 或 replica route；
2. 对 replica route 校验 P DP 组归属；
3. 为当前 P source 收集所有目标；
4. 源侧 FA/SWA/state 指针只解析一次；
5. 每个 target 独立保存远端 segment 和资源元数据。

`PdV2KvDispatcher::DispatchChunkEnd` 逐层提交 FA，最后一层提交 SWA 和 compressor state。所有 batch 按 `req_id` 登记，由 barrier 统一 drain。

### 3.6 Barrier、完成通知与 Decode 恢复

每个 active source 调用一次：

```text
PdV2KvBarrier::WaitAndNotify(req_id, dispatch_failed)
```

Barrier 等待该 source 上该请求的全部 Mooncake batch 完成，并将提交、CQE、poll 或超时错误聚合为失败。完成后释放 P 侧 state hold，并向 Prefill engine 上报。

`PdV2PrefillCompletion` 采用双门控：

```text
tokens_ready && barrier_done
```

任一 source barrier 失败或 token 生成失败，最终 completion 为失败；两者均成功才通知 Decode。

Decode 收到成功通知后设置 `kv_from_remote`、恢复 token/KV 状态并转入 Decode。DeepSeek-v4 首个 Decode step 会跳过用 SWA tail 重建 c4/c4-indexer，避免覆盖已通过 RDMA 恢复的 state。

## 4. 五类资源的传输语义

| 资源 | 源/目标语义 | Prefix/裁剪 | 校验 |
|---|---|---|---|
| FA | 按 block、layer chunk 传输 | 跳过 `cached_block_count` | block 数、指针、base 必须合法 |
| SWA | 按紧凑 block 列表传输 | prefix block 不覆写，仅发送窗口尾部 | 必须按 FA 全局 offset 配对，不能用 offset 直接索引紧凑数组 |
| c128 | 按 compressor slot 整体传输 | 与 prefix/SWA 裁剪无关 | source length 必须等于 target stride |
| c4 | 按 compressor slot 整体传输 | 与 prefix/SWA 裁剪无关 | source length 必须等于 target stride |
| c4-indexer | 按 compressor slot 整体传输 | 与 prefix/SWA 裁剪无关 | source length 必须等于 target stride |

State 目标地址统一为：

```text
destination = state_pool_base + decode_compressor_slot_id * state_slot_stride
```

不再使用 `min(source_len, target_stride)` 静默截断；尺寸不一致直接失败。

## 5. 生命周期保护

### 5.1 FA/SWA block

`PdV2TransferHold` 按请求持有 P 侧 FA/SWA block，直到 barrier 确认所有异步 batch 已 drain，避免一源多目标传输期间 block 被回收或复用。

### 5.2 Compressor state slot

只有请求实际携带 state target 时才调用：

```text
InflightResourceManager::MarkPdV2TransferPending(req_id)
```

若调度提前结束，slot 延迟释放；barrier drain 后通过 `OnPdV2TransferDone` 补释放。FA-only/SWA-only 不进入 state slot hold。

Decode 侧在请求尚未进入正常 Decode 生命周期前失败或取消时，会回滚 `BuildPrefillRequest` 预留的各 device compressor slot。

## 6. 本次主要修改

### 6.1 路由和 dispatcher

- 将单 source/单 target 计划改为单 source/多 target 计划；
- 增加 `IsReplicaTargetOwnedBySource` 和 `ReplicaActiveSourceCount`；
- 解耦 P DP group、P rank 和 D target device 的计算；
- 支持 `P=D`、`P>D`、`P<D` 和单源扇出；
- 每个 source 对全部 targets 只上报一次 barrier；
- epoch 提前终止时主动上报失败，避免 Decode 永久等待。

主要文件：

- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.{h,cpp}`
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_routing_test.cpp`
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_split_fuse_fake_test.cpp`

### 6.2 Prefill intake 与 completion

- 增加 Decode target topology 和五类资源组合校验；
- 按资源需求选择 replica barrier 计数；
- FA-only 保留 direct-rank 兼容路径；
- 聚合多个 active source 的 barrier 结果；
- full-prefix-hit/空写仍可闭合 completion。

主要文件：

- `csrc/endpoints/pd_v2/pd_v2_prefill_endpoint.{h,cpp}`
- `csrc/endpoints/pd_v2/pd_v2_prefill_endpoint_test.cpp`
- `csrc/endpoints/pd_v2/pd_v2_prefill_completion_test.cpp`

### 6.3 Decode target、SWA 与 state

- 引入通用 `PdV2AuxTransferSubmit` 名称，同时保留旧类型实体兼容；
- SWA 与 compressor state共用 `has_swa` 闸门，无 SWA时不查询 state pool；
- 有 SWA时 c128/c4/c4-indexer 可按实际注册情况独立填入 target；
- 每个 Decode rank 独立查询 pool、预留 slot 和构造 target；
- SWA tail-only 保留 FA 全局 offset 绑定；
- 三类 state 改为严格整 slot 传输。

主要文件：

- `csrc/pd_v2/public/pd_v2_connector.h`
- `csrc/pd_v2/public/pd_v2_types.h`
- `csrc/pd_v2/decode/pd_v2_decode_hook.cpp`
- `csrc/pd_v2/mooncake/mooncake_engine_connector.{h,cpp}`
- `csrc/pd_v2/mooncake/mooncake_engine_connector_decode.cpp`
- `csrc/pd_v2/mooncake/pd_v2_engine_connector_fake_test.cpp`

### 6.4 Barrier 与资源持有

- Barrier 接收 dispatcher 的预失败状态；
- drain 全部 in-flight batch 后再释放 state 资源；
- request-scoped state slot 支持传输期间延迟释放；
- FA/SWA block hold 与 state slot hold 分开管理。

主要文件：

- `csrc/pd_v2/prefill/pd_v2_kv_barrier.{h,cpp}`
- `csrc/executor/inflight_resource.h`
- `csrc/pd_v2/mooncake/mooncake_executor_connector.{h,cpp}`

### 6.5 测试和调用方适配

同步调整了 connector、decode hook、IPC、EDS helper、DeepSeek-v4 attention meta 等测试调用方，覆盖：

- `P=D/P>D/P<D/P=1` 路由；
- target rank 重复、越界和资源半配置；
- 无 SWA不查询 state、有 SWA时单 state pool或三类 state；
- SWA offset/tail-only；
- state stride mismatch；
- 多 target FA 实际写入；
- barrier 多报告、失败聚合和 epoch abort。

## 7. 失败语义

以下异常均快速失败，不允许 Decode 使用部分写入的数据：

- target 缺失、重复或 rank 越界；
- FA/SWA block 数、offset 或 pointer 不匹配；
- state base/stride/slot 半配置；
- state source length 与 target stride 不一致；
- Mooncake submit、CQE、poll 或超时失败；
- epoch 未执行到最终层。

已经成功提交的 batch 仍由 barrier drain，最终 completion 统一返回失败。

唯一有意保留的正确性降级是：Decode SWA tail 裁剪失败时退化为全量 SWA 传输，功能正确性不受影响，只增加传输量。

## 8. 当前验证情况和边界

当前初步测试未发现问题，静态检查和已有增量测试覆盖了主要路由及资源组合。仍建议补齐：

1. Linux/CUDA 标准构建和全部受影响单测；
2. 多卡 `P=D/P>D/P<D/P=1` 端到端矩阵；
3. prefix 未命中、部分命中、全命中；
4. 无 SWA时零 state查询，以及有 SWA时三类 state同时启用或单 pool启用；
5. 连续请求 slot 复用和错误注入；
6. 不同 P attention-TP rank 上完整资源内容的数值等价性。

另外，当前生产配置解析器已具备 ADP 正数、`ADP<=TP` 和整除校验；“除 1 外仅允许正偶数”的测试意图仍应与生产校验再次对齐确认。

## 9. 总结

最终方案是：**P/D 独立计算各自 attention-TP；FA-only 保持 direct-rank，携带 SWA 或 compressor state 的请求由其 P DP 组内 source 按 `d_rank % p_attn_tp` 对 D targets 做完整资源扇出；barrier 按 `min(P,D)` 个 active source 聚合。**

整个链路通过 Decode target 地址预投递、stage payload、Prefill EDS、executor dispatcher、Mooncake RDMA、barrier 和 completion 双门控完成；FA/SWA 使用 block 语义，c128/c4/c4-indexer 使用共享 slot、独立 stride 的整 slot 语义，并通过独立生命周期保护避免传输期间资源被提前释放。
