### A. 问题分析与方案总述【必填】

- 问题分析（代码调研结论）：
  1. pd_v2 既有传输链路只覆盖主 KV 池（block 寻址）；c128-state 已有 slot 寻址传输范式，但 c4/c4-indexer 状态无任何交接路径，Decode 侧 `CopyTailToState` 用 SWA tail 历史快照重建会产生精度错误。
  2. `GlobalCacheQueryHook::PrepareRequest` 的块预留调用 `GetRequestStepBlockNumber(req_id, seq_token_num, mtp_step_num)` 为独立取整，而 Prefill 侧 backend fallback（`continuous_batching_backend.cpp:532`）是合并取整 `ceil((seq+mtp)/B)`，两侧块数不一致导致 dispatcher P(block_ptrs) < D(kv_block_ids)，MTP 请求 hang。
  3. DSv4 SWA 滑窗 KV 与 prefix cache 复用语义冲突：滑窗滚动使 block 内容与 token 位置解耦，跨节点复用前缀 SWA 块读到错位数据 → decode 乱码。
  4. `SetLocalExecutorPdV2Connector` 全局裸指针无同步、`OnEpochEnd` 异常路径无 barrier 通知、engine 侧 slot-stride 缓存字段语义复用 `total_bytes` 等，为评审发现的并发/健壮性缺陷。
- 方案总体思路：**对 c128-state 传输链路做严格对称复制**为 c4/c4-indexer 各补一套（slot 复用同一 `decode_compressor_slot_id`，仅新增 base_va + slot_stride_bytes）；SWA KV 走整 block 传输（与主 KV 同构）；Decode 侧以 `kv_from_remote` 门控跳过 tail 重建、以 `use_dsv4_attn` 能力开关禁用 prefix 复用并修复合并取整。非 DSv4 路径通过默认空值/no-op 保持零改动。评审修复（atomic、barrier fail-notify、序列化补字段、模型解耦）随实现落地。

### B. 代码定位【必填】

> 按 Phase 分组；Phase A→B→C→D 存在依赖，E/F 依赖 A，G 依赖全部。

#### Phase A：连接器 ABI 与类型扩展
- `csrc/pd_v2/public/pd_v2_connector.h` — `PdV2PoolType` 增加 `kC4State=3`/`kC4IndexerState=4`；新增 `RegisterC4StatePool`/`RegisterC4IndexerStatePool`（executor 默认 no-op）、`GetLocalC4StateShape`/`GetLocalC4IndexerStateShape`（默认 false）、`GetC4StateBufferVa`/`GetC4IndexerStateBufferVa`（engine 默认 Status()）；新增 `PdV2SwaC128Submit`（swa_kv_block_ids/swa_cached_block_count/decode_compressor_slot_ids）；`SubmitPrefillRequest` 追加 `const PdV2SwaC128Submit&` 尾参；process-local accessor atomic 化
- `csrc/pd_v2/public/pd_v2_types.h` — `DecodeTargetLite` 增加 `swa_kv_pool_base_va`/`swa_kv_block_ids`/`swa_cached_block_count` 与 c4 四标量
- `csrc/pd_v2/wire/prefill_request_wire.h` — wire `DecodeTarget` 同步新增字段并入 `MSGPACK_DEFINE_MAP`/`ToLite()`；`SerializePrefillSnapshot` 等

#### Phase B：executor / engine 连接器实现
- `csrc/pd_v2/mooncake/mooncake_executor_connector.h/.cpp` — c4/c4-indexer/SWA 池成员与注册、`GetLocalC4*Shape`；`SetPdV2KvPoolQueryFn` 增加 `kC4State`/`kC4IndexerState` 分派（复用 `PdV2GetKvPoolBaseVa`，IPC 层零改动）
- `csrc/pd_v2/mooncake/mooncake_engine_connector.h/.cpp` — `GetC4StateBufferVa`/`GetC4IndexerStateBufferVa`/`GetSwaBufferVa`（IPC + per-rank 缓存）；`KvVaCacheEntry` 增加 `slot_stride_bytes` 独立字段；`ReserveCompressorSlot`/`ReleaseCompressorSlot`
- `csrc/ipc/functions/pd_v2_compressor_slot.h/.cpp` — 新增 slot reserve/release IPC 函数（request 12B/response 9B POD 编解码；response 字段 `finished`/`slot_id`）
- `csrc/ipc/functions/get_kv_pool_base_va.h/.cpp` — pool_type 语义扩展（0~4），注释同步
- `csrc/ipc/ipc_func_wrapper.h/.cpp` — `PdV2ReserveCompressorSlot`/`PdV2ReleaseCompressorSlot`/`SetPdV2CompressorSlotFn` 注册
- `csrc/ipc/functions/create_block_manager.cpp` — executor 侧 SWA/主 KV 池注册接线（num_layers 含 nextn 层）

#### Phase C：序列化与 Decode 侧打包
- `csrc/runtime/schedule_output.cpp` — `pd_v2_decode_targets` serialize（~L456）/deserialize（~L628）对称补 SWA + `swa_cached_block_count` + c4 四字段
- `csrc/pd_v2/mooncake/mooncake_engine_connector_decode.cpp` — `SubmitPrefillRequest` has_swa 分支查询三池 VA、填 DecodeTarget 四标量（失败回滚同 c128）

#### Phase D：Prefill dispatcher 传输扩展
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.h/.cpp` — `ReqDispatchPlan` 增加 swa/c4/c4i 源指针与长度；`BuildDispatchPlans` 求源（GetSWABlockPtrs + 同一 prefill_slot 定位三池）；`emit_swa_c128` 追加 SWA 整块写 + c4/c4i 整 slot 写（`swa_cached_block_count`/`cached_block_count` 对齐跳过），纳入同一 barrier/dispatch_failed；`SealEpoch` 异常回收路径对每个 req `WaitAndNotify(req_id, true)` fail-notify
- `csrc/pd_v2/prefill/pd_v2_kv_barrier.h/.cpp` — barrier 状态上报（ReportPdV2BarrierDone）

#### Phase E：Decode 侧 hook 与准入
- `csrc/pd_v2/decode/pd_v2_decode_hook.cpp` — 组装 `PdV2SwaC128Submit`（swa blocks + swa_cached_block_count 统计 + slot 预留）；`use_dsv4_attn` 时 prefix 提示强制清零
- `csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook.cpp` — MTP 块预留改合并取整 `GetRequestStepBlockNumber(req_id, seq_token_num + mtp_step_num)`；DSv4+pd_v2 Decode 时 `check_token_num=0`（注册但不命中 prefix）；日志补 `=`
- `csrc/pd_v2/public/pd_v2_model_traits.h`（新增）— `ModelUsesDsv4Attention()` 能力判定（`mc.use_dsv4_attn`，替代两处模型名硬编码）

#### Phase F：DSv4 模型侧
- `csrc/models/deepseek_v4/attention_meta/deepseek_v4_attention_meta_creator.cpp` — `WireInflightResources` 惰性注册 c128/c4/c4i 三池（base + slot_stride = total/capacity）
- `csrc/models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h/.cpp`（新增）— per-request slot 池（LIFO Alloc/Free/Get）
- `csrc/executor/inflight_resource.h/.cpp` — `InflightResourceManager` + `GetTypedResource<T>`
- `csrc/models/deepseek_v4/compressor/deepseek_v4_compressor_builder.cpp` — `PrepareTailIndices` tail-READ 循环对 `kv_from_remote` 请求 continue（跳过 `CopyTailToState`）；tail-WRITE 循环不变
- `csrc/executor/inference_executor.cpp` — `BootstrapPdV2Connector` 发布 connector、绑定 slot answerer（uint64→int64 边界窄化）

#### Phase G：测试（见 §E）

### C. 调用链影响【必填】
- `PdV2ConnectorInterface::SubmitPrefillRequest` — 调用方：`pd_v2_decode_hook.cpp:286`、fake/test connector（`pd_v2_multi_scheduler_test_helper`、decode_hook_test mock）；新增尾参带默认值，基类指针调用方零改动，override 实现需同步签名
- `GetRequestStepBlockNumber` — 调用方：`global_cache_query_hook.cpp:172`（本改动）、`continuous_batching.cpp:818`（V1 路径，独立取整，不动）；契约见 `cache_manager_interface.h:37-43`
- `LocalExecutorPdV2ConnectorRef` — 写方 `inference_executor.cpp:411`；读方 `deepseek_v4_attention_meta_creator.cpp:140`（线程模型：boot 写 / 模型构建读，atomic 消除 UB）
- `PdV2KvDispatcher::Deps` — 新增 `inflight_resource_mgr`/`barrier` 字段，构造方 `inference_executor.cpp SetupPdV2PrefillKvWrite`
- `PrepareTailIndices` — 调用方：DSv4 compressor builder 每 decode step；门控仅影响 `new_req_ids` 首步
- IPC 枚举 `IPC_FUNC_PD_V2_COMPRESSOR_SLOT` 注册 — 消费方 `ipc_func_proxy` 分发表；executor 侧 answerer 绑定于 boot

### D. 数据兼容【必填】
- wire `DecodeTarget`（msgpack MAP 编码）：新增字段以键值对出现，旧版本对端省略键 → 反序列化取默认 0/空；新旧混布（滚动升级）安全
- engine→executor `schedule_output` POD 序列化：**两端必须同版本**（P/D 集群统一升级，不做跨版本混布）；新增字段追加在字段序列尾部
- `PdV2CompressorSlotResponse::ok` 评审改名 `finished`：engine/executor 同仓同版本发布，无线上旧数据

### E. 测试要点【必填】
| # | 测试点（二元可判） | 类型 | 目标/用例 |
|---|------|------|----------|
| E1 | wire DecodeTarget 全字段 round-trip + 默认值不变 | unit | T01 → pd_v2_wire_test |
| E2 | schedule_output 往返含 swa_cached_block_count 非零值逐字段相等 | unit | T02 → schedule_output_test |
| E3 | 最终层 SWA 整块 + 三池整 slot 写内容逐字节一致，barrier kOk | unit | T03 → split_fuse fake test |
| E4 | SWA 按 FA offset 对齐（空洞 offsets），未命中 D 块不被写 | unit | T04 → SwaAlignmentUsesFaOffsetNotArrayIndex |
| E5 | abandoned epoch → barrier 收到 kFailed（非永久等待） | unit | T05 → AbandonedEpochNotifiesDecodeBarrierFailed |
| E6 | SWA 池缺失 → dispatch_failed、barrier kFailed、FA 仍传输 | unit | T06 → SwaPoolUnavailableFailsDispatch |
| E7 | use_dsv4_attn=true → 三类 prefix 提示全部清零 | unit | T07 → decode_hook_test |
| E8 | slot reserve/release IPC 往返；无 answerer 返回 RET_RUNTIME_FAILED | unit | T08 → compressor_slot_test / ipc_wrapper_test |
| E9 | 空 buffer → 不调用池注册 | unit | T09 → attention_meta_creator_test |
| E10 | DSv4 PD 端到端输出与非 PD 一致（无乱码/挂起） | integration | T10 → 远程 GPU 人工 + DeepSeek 回归流水线 |

### F. 灰度回滚【必填】
- 灰度：按部署组切换——pd_v2 关闭的节点组先升级（行为不变），再开启 DSv4+PD 组网
- 回退：`is_pd_v2=false` 整体回退单机模式；或请求级不带 SWA/slot 字段退化纯 FA 传输；或 `use_dsv4_attn=false` 走原路径

### G. 风险待办【必填】
- prefix 全量传输带宽代价（长上下文）→ TAPD TODO #1（D 查询 prefix cache 减 block 传输）与 #2（SWA 最多传 2 块）
- 双 ModelInput（buildahead）二次注册覆盖 base VA → DSv4 启用 buildahead 前需重新设计注册模型
- `deepseek_v4_compressor_slot_resource` 等类名仍带模型名 → 后续 SWA 模型（kimi）复用时建议抽象重构（独立 MR）
- fork 型 IPC 测试在部分开发机（CUDA-after-fork）不可运行 → 依赖 CI GPU 环境验证

### Env 执行环境提示【必填】
- 编码环境能否自检：**能**——mnet-server 远程 GPU 开发机（`/data1/winminkong/support_first_pd_dsv4/KsanaLLM`），`cmake -DSM=90a -DWITH_TESTING=ON -DWITH_STANDALONE_TEST=ON -DCMAKE_BUILD_TYPE=Release` + `DISABLE_GENERATE_TRITON_KERNEL=1` 后台编译
- 容器内行为验证：需要（RDMA 传输、GPU 状态池）；fork 型 IPC 测试受环境限制
- 建议验证范围（增量单测）：pd_v2_wire_test、schedule_output_test、pd_v2_split_fuse_transfer_fake_test、pd_v2_decode_hook_test、pd_v2_engine/executor_connector_fake_test、pd_v2_connector_interface_test、deepseek_v4_attention_meta_creator_test、ipc_test、global_cache_query_hook_test、pd_v2_kv_dispatcher_{epoch,routing}_test、pd_v2_tent_wrapper_fake_test
- 集成测试预判：**需要**（E10 端到端）；自动化程度：DeepSeek 回归流水线可全自动触发、结果需人工判定输出质量
