---
spec_version: "1"
spec_type: change-plan
id: "1070131059137245487"
status: designing
subdomain: distributed
cross_subdomains: [scheduler]
complexity: XL
work_type: feature
---

> 蓝本：`docs/technology/design/pd_v2_pipeline_parallel.md`（设计原则/公式/时序）；本文件是给 `ai-go` 的**可执行改动地图**，只落地代码定位，不复述蓝本论证。
> 代码事实基于本阶段调研（行号为调研时快照，施工前以实际文件为准）。
> **revision 4（2026-09-14 `/ai-go --redo` 补写）**：仅追加 **Phase A″（§B-A10）review `20260914-1548` 回修** 与配套 §E T18 判据改写 + T19~T22，其余章节逐字不变。补写依据：本需求 2026-09-09 的先例（`§B-A8` 同样由 ai-go 在施工前补写，见 `meta.yaml.status_history` 2026-09-09T15:10），六条回修全部是 review `待修复清单` FIX-A9R-1..6 + SR-2 的 1:1 机械投影，不含新设计决策。SR-1（`0-context-snapshot.md §D` 首条收窄 + 第 11 条日志级别表述）按 review 分流留给 `ai-review --reconcile`，**不在本 revision**。
> **revision 3（2026-09-14 `/ai-design --redo`）**：在 revision 2 基础上新增 **Phase A′（§B-A9）rebase 对账**，收口 `4-reviews/20260914-1055-verify_informed.md` 的 F-2..F-9 与 SR-1/SR-2，并定夺 F-4、F-7。revision 2 归档于 `revisions/1-change-plan-r2-20260914-1133.md`。§A~§B-A8 内容沿用（仍是 ai-review 覆盖度对照的基准），新增内容集中在 §A 第 8 条、§B-A9、§C 末段、§E T12~T18、§G 末段、§Env。另新增 §A **范围红线：PP 不得干涉 prefix cache**（用户 2026-09-14 追加），其直接后果是 A9-1 由"补回 clamp"翻转为"整体撤回 master"，并连带改写 §C / §E T12 / §F / §G。

### A. 问题分析与方案总述【必填】

**范围约束（用户 2026-08-25 明确）**：本需求**只基于 pd_v2 完成 PP 并行**，不涉及、不兼容旧 pd（pd_v1）流程。具体：节点发现走 pd_v2 的 **Redis metadata + Mooncake**（yaml `connector.metadata_addr: redis://...`），**不依赖 simple_router / `router_addr`**；pd_v2 connector 无 `router_addr` 字段，不 POST RegisterNode 到 simple_router。任何 router/pd_v1 相关的路由、健康、注册逻辑不在本需求范围内，改动不得为兼容旧 pd 而增加分支。

**范围红线：PP 不得干涉 prefix cache（用户 2026-09-14 追加，优先级高于本文件其余条目）**
本需求实现的是 PP 并行，**理论上不应改变 prefix cache 的任何实现**。据此定两条硬规则：
1. **rebase 冲突消解**：凡涉及 prefix cache / global cache 的文件或行为，一律**按 master 的实现方案**，不得保留本分支的私有改动，也不得以"本分支的改动更好/修了 master 的 bug"为理由留下分叉。
2. **本分支不得向 prefix cache 代码注入非 PP 关切**。若 PP/PD 的某个需求确实需要 prefix cache 侧的行为变化，须另立 spec/MR 直接对 master 提，不搭 PP 的便车。

**当前分叉审计（2026-09-14 全量核对 `git diff aea19294 HEAD -- csrc/`，58 个生产文件）**：prefix cache 侧的侵入**只有一处**——`csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook.h` 的构造函数第 5 形参 `state_slot_usable_capacity` 及其 clamp（`.cpp` 在 rebase 中已回到 master，逐字相同；test 多出 77 行 `QueryHookSlotClampTest`）。按上述规则 → **撤回**（见 A9-1）。其余 cache 邻域文件经逐行核对均非 prefix cache 逻辑：`create_block_manager.cpp` = `ComputeNodeLayerNum` 口径统一（B-A4，PP 本体）、`gdn_block_layout.h` = state slot 池口径 + clang-format 重排、`event_driven_schedule_processor.cpp` = `decode_targets → decode_topology` 改名 + 重排。

**问题分析（本阶段代码调研新发现，超出 clarification §B 的业务背景）**

1. **完成/barrier 根本不走 ControlChannel**：现状是 `PdV2KvDispatcher`（executor 末层）→ `PdV2KvBarrier::WaitAndNotify`/`ProcessOne` → IPC `ReportPdV2BarrierDone`(`IPC_FUNC_PD_V2_BARRIER_DONE`) → 本进程 engine 的 `PdV2PrefillCompletion::OnBarrierDone`，按 `req_id` 对 `expected_barrier_reports`（= `num_decode_targets`）计数，两门（tokens_ready + barrier_done）齐后 `SendPrefillComplete`。PP>1 时 worker stage 是**独立 engine 进程**，其 barrier IPC 只到本地 worker engine，永远到不了 entry。→ 必须新增 worker→entry 的 KV-done 回流（走 prefill 集群 ControlChannel），且 worker 侧要把"发 complete 给 decode"改成"发 KV-done 给 entry"。
2. **层数口径不一致**：`create_block_manager.cpp` 的 `RegisterKvPool` 注册 `num_layer + num_nextn_predict_layers`（全模型+nextn），而 `SetupPdV2PrefillKvWrite` 给 tracker/dispatcher 传的是 `num_layer`（仅全模型主层，且非 node_layer_num）。dispatcher 的 `element_size = block_size / num_layers_local`（`num_layers_local` 来自 `GetLocalKvPoolShape`＝注册值）。PP>1 下三者都必须收敛到 **node_layer_num（本节点主层+本节点 nextn）**。
3. **dispatch 目标偏移用的是 prefill 本地 block_size**：`DispatchChunkEnd` 里 `target_offset = picked->kv_pool_base_va + kv_block_ids[i]*block_size + chunk_byte_offset`，其中 `block_size` 是 prefill 本地 `GetLocalKvPoolShape` 的值。对称非 PP 时 prefill/decode block_size 相等所以正确；非对称 PP 下 decode 每节点 block_size 不同，必须改用 **decode stage 的 block_size_d** 且偏移改为 `(L - lo_d)*element_size`。
4. **拓扑寻址写死单 decode 节点**：`BuildDispatchPlans` 用 `did = decode_attn_dp_group_id * d_attn_tp + rank_in_group` 定位单个 decode engine 的单个 device，无"某层落在哪个 decode PP 节点"的维度。
5. **ScheduleOutput 丢字段**：`SerializeInferRequests`/`DeserializeInferRequests` 只序列化 `decode_attn_tp_rank_in_group / kv_pool_base_va / kv_block_ids / inference_addr / attn_dp_group_id`，**漏了** `cached_block_count / decode_prefix_cache_offset`（wire MSGPACK 有、Lite 有，IPC 丢）。新拓扑必须补齐序列化。
6. **命名割裂**：`Request::pd_v2_decode_peer_addr` vs wire/`InferRequest`的 `decode_engine_inference_addr` 指同一语义——替换时统一到拓扑对象里，避免再散落。
7. **PeerSelector 只认 healthy 位做轮询**，`free_kv_blocks` 等存了不用；单位是单 segment。
8. **【revision 3 新增】rebase 到 `aea19294` 后，本分支与上游 MR !2036 的语义未对账，当前 HEAD 处于"编译不过 + 自相矛盾"的状态**。上游 `dfa20f57`（MR !2036「PD 分离优化 swa block 传输并支持 D 节点自查 prefix cache」）做了两件本分支必须吸收的事：(i) 新增 **SWA FA-全局索引配对**机制（Decode 侧按滑窗尾部裁剪 SWA、携带每块 FA 全局索引，Prefill 按索引相等配对写入，取代按数组下标对齐）；(ii) **删除**了 `GlobalCacheQueryHook` 里的 `no_prefix_reuse_for_pd_decode` 短路与 `pd_v2_model_traits.h` 里的 `ModelUsesDsv4Attention()`，让 D 节点自查 prefix cache。冲突消解只吸收了 (i)，(ii) 只吸收了一半，后果（均已在当前工作树逐行核实）：
   - **硬编译错误 ①**：`global_cache_query_hook.cpp:17-26` 取了 master 全文（4 参构造），而 `.h:38-39` 保留本需求的 5 参声明（`state_slot_usable_capacity`）→ `no declaration matches`；`inference_engine.cpp:534-536` 与 `global_cache_query_hook_test.cpp:535` 都以 5 实参调用。**按上文范围红线，此处的正解是把 `.h`/test/调用点一并撤回 master，而不是把 clamp 补回 `.cpp`**（见 A9-1）。
   - **硬编译错误 ②（本轮新发现，review 未报）**：`pd_v2_decode_hook.cpp:252` 仍调用 `ModelUsesDsv4Attention()`，而该 inline 函数已随 MR !2036 从 `csrc/pd_v2/public/pd_v2_model_traits.h` 删除（全仓 `grep` 仅此一处调用、零处定义）→ 未声明标识符。
   - **语义自相矛盾**：`pd_v2_decode_hook.cpp:246-255` 的 DSv4 强制清零（`cached_block_count=0 / decode_prefix_cache_offset=0`）所依赖的前提（"GlobalCacheQueryHook 已跳过 prefix 查询、全新分配 block"）已随上述短路删除而消失。Decode 现在照常前缀匹配、`req->kv_cache_blocks`/`swa_kv_cache_blocks` 可能含 `is_shareable` 的共享块，却对 Prefill 上报 cached=0 → dispatcher FA 路径从 `i=0` 起写、SWA 路径 `d_begin=0` → **RDMA 整块覆写别的请求正在 decode 的共享 KV/滑窗块**（表现为乱码/重复输出而日志全绿）。
   - **测试已经站在"取消清零"这一侧**：`pd_v2_decode_hook_test.cpp:529-551 SubmitDsv4ReportsPrefixHintsAsIs` 的注释明写「历史上的强制归零已被移除」，并断言 DSv4 下 `cached_block_count==1 / swa_cached_block_count==1 / decode_prefix_cache_offset==16`——与生产代码的清零逻辑直接对立。即：即便绕过两个编译错误，该用例也必然失败。
   - 另有 3 处存量缺口沿用未闭环：dispatcher SWA `missing` 的 ERROR 行缺定位字段（F-6）、`swa_block_ptrs` fail-safe 清空后静默丢弃（F-7）、层区间 gate 的 `any_failed` 零行为断言（F-2）。

**方案总体思路**

把所有 PP 逻辑收敛到「全局层 L → placement」唯一映射（蓝本 §2 公式），四条主线：
- **数据结构一次到位**：`DecodeTopology`/`DecodeStagePlacement` 直接替换 `decode_targets + decode_attn_dp_group_id + decode_engine_inference_addr`（wire + Lite + Request/InferRequest/ExecutorInferRequest + ScheduleOutput 序列化 + endpoint 转换），`stages` 数组长度＝decode PP 度，长度 1/M 代码路径一致。
- **拓扑聚合统一调用点**：decode engine KV pool 注册后**始终**调用 `SynchronizeDecodeTopology`；`world_size==1` 在传输层短路（不建 socket），`>1` 复用 decode 集群 ControlChannel 的 gather-broadcast（照 `SynchronizeEPCommunicationConfig` 范式）。
- **dispatcher 二维拆分**：Deps 带本节点层区间与 node_layer_num；tracker/chunk-end/最终层全部 node-local；`DispatchChunkEnd` 按「chunk × 命中的 decode stage」拆子区间，偏移用 decode stage 的 block_size_d + 全局 element_size。
- **完成集约 worker→entry 回流**：每个 prefill 节点本地聚合自身 barrier（＝本节点写的 target 数）→ 产出一条节点级 KV-done；entry 收齐 `prefill_pp_world_size` 份（本机 + 各 worker 经 ControlChannel）后发**一条** `PrefillComplete`；decode 侧不变。

**revision 3 追加的第五条主线——rebase 对账：与上游同向收敛，不再维护分叉前提。**
针对 §A-8，两条可选路线：**(a)** 恢复 `no_prefix_reuse_for_pd_decode` 短路 + 恢复 `ModelUsesDsv4Attention()`，让"D 不复用 prefix cache"的前提重新自洽；**(b)** 采纳上游的"D 端自查 prefix cache"，删除 `pd_v2_decode_hook.cpp` 的强制清零，让真实 `cached_block_count / swa_cached_block_count` 流到 Prefill，由 dispatcher 已实现且经逐行核对正确的跳过逻辑（FA `i=cached` 起写、SWA `d_begin` 跳头部共享块、FA 索引 hash 配对）承担保护。

**选 (b)（用户 2026-09-14 定夺）。理由**：① 上游 MR !2036 的标题即为"支持 D 节点自查 prefix cache"，(a) 等于在本分支上单方面关掉刚合入的上游能力（DSv4 在 D 节点失去 prefix 复用 → 传输量与首 token 延迟回退），且每次 rebase 都会在同一处再冲突；② 保护逻辑不需要新写——dispatcher 的跳过语义本轮已逐行核对无越界、无下标错位（SWA 数组按 FA 索引升序、命中前缀必为连续头段、从尾部取 `d_want` 个天然跳过头部 `d_begin` 个共享块）；③ 删除清零同时消灭硬编译错误 ②（`ModelUsesDsv4Attention()` 的唯一调用点）；④ 测试侧已经按 (b) 写好（`SubmitDsv4ReportsPrefixHintsAsIs`），选 (a) 反而要改测试往回退；⑤ 与 §A 范围红线同向——(b) 是"随 master 走"，(a) 是"在 prefix cache 准入路径上重建分叉"，后者已被红线排除，故 (a) 只作为需重新定夺的极端兜底记录在 §F，不是可选方案。
**代价（明确记账，不掩盖）**：memory 里"V4 cross-stage compressor c4/c128 KV 字节相等（`KLLM_PD_KVCHK`）已验证"这一结论是在"D 关 prefix cache、全量传输"下取得的，(b) 之后该证据失效，必须用 SWA 模型重跑一轮 `pd-pp2-test`；且 (b) 打开了一条新的显式失败面——P 侧因自身滑窗有效性截断而缺少某个 D 侧 FA 索引时 `missing>0 → any_failed → 请求显式失败`（见 §G）。

分两阶段落地（蓝本 §9）：**阶段 A** 引擎按多段接口写好但 decode 拓扑恒 1 段（跑通 prefill PP∈{1,N} × decode PP=1 + PP=1 回归）；**阶段 B** decode 拓扑变 M 段（远端 all-gather 循环非空 + 多段偏移切分真正发生）。阶段 B 不改 wire 字段/dispatcher 算法/barrier 计数规则/PeerSelector 组语义/RegisterKvPool 口径。**Phase A′（§B-A9）与阶段 B 无依赖，必须先于任何新一轮 verify 落地**——它是当前 HEAD 能否编译的前置。

---

### B. 代码定位【必填】

#### Phase A —— 通用引擎 + decode 拓扑长度恒为 1（含 PP=1 回归 + prefill 多段/decode 单节点非对称路径）

**B-A1. 新增拓扑数据结构（wire + Lite）**
- `csrc/pd_v2/wire/prefill_request_wire.h` — 新增 `DecodeStagePlacement`（`stage_idx, layer_lo, layer_hi, nextn_lo, nextn_hi, node_layer_num, inference_addr, block_size, kv_pool_base_va[]`，`MSGPACK_DEFINE_MAP`）与 `DecodeTopology`（`attn_tp_decode, attn_dp_group_id, element_size, cached_block_count, decode_prefix_cache_offset, stages[]`）。**删除** `PrefillRequest` 的 `decode_targets`（L144）、`decode_attn_dp_group_id`（L154），改挂 `DecodeTopology decode_topology`；更新其 `MSGPACK_DEFINE_MAP`（L156-157）。删除旧 `DecodeTarget`（L35-97）或保留 `ToLite` 迁移到新结构。`kv_block_ids` 仍走 `PrefillStagePayload`（L171）不动。
- `csrc/pd_v2/public/pd_v2_types.h` — 新增 `DecodeTopologyLite`/`DecodeStagePlacementLite`（运行时无 msgpack），替换 `DecodeTargetLite`（L76-88）。`IncomingPrefillRequest`（L125-146）把 `decode_targets_wire/num_decode_targets/decode_attn_dp_group_id` 换成 `decode_topology_wire`。

**B-A2. 运行时类型贯通**
- `csrc/utils/request.h`（L314-319）— `pd_v2_decode_targets/pd_v2_decode_peer_addr/pd_v2_decode_attn_dp_group_id` → 单一 `pd_v2_decode_topology`（含 inference_addr）。
- `csrc/runtime/infer_request.h` `PdV2RequestContext`（L108-120）— 三字段 → `decode_topology`。
- `csrc/runtime/executor_infer_request.h`（L162-164）— 三字段 → `decode_topology`。
- `csrc/runtime/schedule_output.cpp` — `SerializeInferRequests`（L425-436）/`DeserializeInferRequests`（L584-595）改为序列化 `DecodeTopology`：**补齐** `cached_block_count/decode_prefix_cache_offset/element_size` 以及每 stage 的 `layer_lo/hi、nextn_lo/hi、node_layer_num、inference_addr、block_size、kv_pool_base_va[]`。patch 路径（L603+）保持不重传拓扑。
- `csrc/engine/model_driver.cpp`（L294-304）— `Enqueue` 里三行 copy → 一行 `infer_req->pd_v2.decode_topology = req->pd_v2_decode_topology`。

**B-A3. Decode 侧构造请求 + 拓扑聚合**
- `csrc/pd_v2/decode/pd_v2_decode_hook.h/.cpp` — `Process`（L173-227）调 `SubmitPrefillRequest` 处，改为从缓存的本地拓扑构造；`cached_block_count/decode_prefix_cache_offset`（L206-210）挪到 topology 级。
- `csrc/pd_v2/mooncake/mooncake_engine_connector_decode.cpp` — `BuildPrefillRequest`（L153-204）改为填 `DecodeTopology`：阶段 A `stages` 恒 1 段（本 decode 节点），`element_size`＝本地 `GetLocalKvPoolShape` 推导，`block_size`＝该值，`kv_pool_base_va[]` 按 `attn_tp_decode` 逐 rank `GetKvBufferVa(device_id)`；`layer_lo/hi` 取全模型区间、`nextn_lo/hi` 取本节点 nextn。
- **新增** `SynchronizeDecodeTopology(local_placement, DecodeTopology* out)`：建议放 `csrc/pd_v2/decode/`（如 `pd_v2_decode_topology_sync.{h,cpp}`），依赖注入 `DistributedControlCoordinator*`（可空）。`world_size==1`：直接返回单段本地拓扑，不碰 socket。调用点：decode engine KV pool 注册完成后（`inference_engine.cpp` 的 PD_V2 decode 初始化路径，附近于 discovery/endpoint 注册）；结果缓存供 `BuildPrefillRequest` 读。阶段 A 的 worker 循环为 0 次。
- `csrc/pd_v2/mooncake/mooncake_engine_connector.h/.cpp` — `SubmitPrefillRequest`（h L94-97）签名把 `attn_dp_group_id/cached_block_count/decode_prefix_cache_offset` 收敛为传 `DecodeTopology`（或其 Lite）；`GetKvBufferVa`（cpp L305-351）复用不变。

**B-A4. Prefill 侧 KV pool 口径 + dispatcher 泛化**
- `csrc/ipc/functions/create_block_manager.cpp`（L142-148）— `RegisterKvPool` 的 `num_layers` 由 `num_layer + num_nextn_predict_layers` 改为 **node_layer_num**：主层数＝`upper_layer_idx-lower_layer_idx+1`，nextn 数＝末段节点 `upper_nextn-lower_nextn+1` 否则 0，从 `Environment::GetPipelineConfig` 取。
- `csrc/executor/inference_executor.cpp` `SetupPdV2PrefillKvWrite`（L398-445）— `num_layers` 由 `pd_v2_model_config.num_layer` 改为 node_layer_num；`PdV2LayerEventTracker::Initialize`（L405-406）用 node_layer_num；`PdV2KvDispatcher::Deps`（L413-424）新增 `pf_lower_layer_idx / pf_node_layer_num / pf_pp_rank / pf_pp_world_size`（从 `context_->global->GetNodeRank()/GetWorldSize()` 与 `PipelineConfig` 取）。
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.h/.cpp`:
  - `Deps`（h L34-48）新增上述四字段；`num_layers` 语义改为 node_layer_num。
  - `IsChunkEndLayer/ChunkStartOffset/ChunkSize`（cpp L64-86）、`OnLayerComplete` 边界（L172）基于 node_layer_num，"最终层"＝本节点 local 末层。
  - `BuildDispatchPlans`（L108-168）：把 target 解析从"单 device_id"扩展为"遍历 `decode_topology.stages`，对每个与本节点层区间有交集的 stage，取 `{inference_addr, kv_pool_base_va[r], block_size_d, [layer_lo,layer_hi](+nextn)}`"；`target_server_name`（L149）用 stage 的 `inference_addr`；`ReqDispatchPlan`（h L74-80）扩成可携带多个目标 stage（或改为 per-(req×stage) 计划）。
  - `DispatchChunkEnd`（L182-291）：按蓝本 §3 二维拆分——对 chunk 覆盖 `[sub_lo,sub_hi]=[max(chunk_lo,lo_d),min(chunk_hi,hi_d)]` 的每个命中 stage，`src_off=(sub_lo-pf_lo)*element_size`、`dst_off=base_va[d][r]+blk*block_size_d+(sub_lo-lo_d)*element_size`、`len=(sub_hi-sub_lo+1)*element_size`。**block_size 改用 stage 的 block_size_d，element_size 用 topology 全局值**（不再用 prefill 本地 block_size）。阶段 A 命中 stage 恒 1，退化为现状但公式已通用。
  - 新增 element_size 交叉校验：`topology.element_size` 与本地 `GetLocalKvPoolShape` 推导的 element_size 不等 → 该请求判失败（见 §G）。

**B-A5. 完成集约：worker→entry 回流形态定型（阶段 A worker=0 也跑通）**
- `csrc/distributed/packet_type.h`（L8-67）— 新增 `CONTROL_REQ_PD_V2_KV_DONE`（回流用，oneway 可无 RSP）；`csrc/distributed/control_message.h` 新增消息体 `{req_id, status}`。
- `csrc/distributed/control_channel.{h,cpp}` — 新增发送接口（worker→master，照 `ProcessSendSamplingOutputLoop` L167-185 范式）与 master 侧 `HandlePacketFromWorker`（L1183-1233）分支 `ProcessPdV2KvDoneRequest` → 回调 engine。
- `csrc/distributed/distributed_control_coordinator.{h,cpp}` — 暴露 `ReportPdV2KvDone(req_id,status)`（worker 用）与 master 侧 KV-done 回调注册。
- `csrc/endpoints/pd_v2/pd_v2_prefill_completion.{h,cpp}`:
  - `PendingEntry`（h L57-67）语义：`expected_barrier_reports` 改为**节点级** `expected = prefill_pp_world_size`；新增本节点局部 barrier 聚合（本机 executor 报齐本节点 target 数 → 计一份节点级 KV-done）。
  - `Admit`（cpp L26-35）的 `expected_barrier_reports` 来源改为 `prefill_pp_world_size`（不再是 `num_decode_targets`）。
  - `OnBarrierDone`（cpp L37-70）拆成两层：本机 executor 报齐 → 记 entry 自身那一份；新增 `OnWorkerKvDone(req_id,status)` 供 ControlChannel 回调递增。任一份 `status!=0` → `barrier_status=kFailed`。
  - 新增 entry 等待 worker KV-done 的超时兜底（见 §G / §K）。
- `csrc/engine/inference_engine.cpp` `RegisterPdV2PrefillEndpoint`（L805-867）— barrier done 回调（L859-864）在 **worker 节点**（prefill 集群 `node_rank!=0`）改为「本地聚合后 `coordinator_->ReportPdV2KvDone` 给 entry」，不再 `SendPrefillComplete`；**entry 节点** 注册 ControlChannel KV-done 回调 → `completion_->OnWorkerKvDone`。区分 worker/entry 用 `context_->global->GetNodeRank()`/`IsDistributedWorker()`。

> **实现修正（ai-go 施工，2026-08-25 已端到端验证）**：worker 侧回流**不是**在 `RegisterPdV2PrefillEndpoint` 里按 `node_rank` 分流实现的——因为 `RegisterPdV2PrefillEndpoint` 只在 `BootstrapPdV2Connector` 的 **chief-only 块**（`inference_engine.cpp` `if(!IsDistributedWorker())`）内被调用，PP worker(node_rank>0) engine **从不进入该块**，故其中的 barrier 回调接线对 worker 从不发生。改为新增独立逃生口 `InferenceEngine::SyncPdV2PrefillWorker()`（照 `SyncPdV2DecodeTopologyWorker` 范式，在 chief-only 块**外**调用），guard `!IsStandalone() && IsDistributedWorker() && is_pd_v2 && group_role==PREFILL`；在 worker 上建一个**轻量** `PdV2PrefillCompletion`（`is_entry=false`、`connector=nullptr`（worker 不发 `SendPrefillComplete`）、`expected_local_barrier_reports=attn_tp`、`report_kv_done_fn=coord->ReportPdV2KvDone`），并 `ipc_func_wrapper_->SetPdV2BarrierDoneCallback → completion->OnBarrierDone`。**不在 worker 全量跑 Bootstrap**：worker 缺 schedule_processor/local_endpoint（`RegisterPdV2PrefillEndpoint` 会 THROW），且 worker 不该建 connector/广播 snapshot（`peer_selector` 的 group 健康靠 stage-0 entry 代表整组，worker stage>0 广播会污染路由——见 B-A6）。`OnBarrierDone` 的 `!is_entry` 分支（首个 barrier-done 自 admit、聚合 attn_tp 份后 fire 一次 `report_kv_done_fn`）与 §B-A5 计数语义一致，回流链路 `ReportPdV2KvDone → CONTROL_REQ_PD_V2_KV_DONE → HandlePacketFromWorker → ProcessPdV2KvDoneRequest → pd_v2_kv_done_cb_ → OnWorkerKvDone` 全通。entry 侧 `RegisterPdV2PrefillEndpoint`（本已 worker-aware）保持不变。

**B-A6. PeerSelector：单位改 PP group（组大小 1 行为同现状）**
- `csrc/pd_v2/public/pd_v2_types.h` `PeerHealth`（L49-67）— 新增 `pp_world_size / pp_stage_idx / pp_group_id`（MSGPACK 末尾追加，旧版本填 0 → PP=1 退化）。
- `csrc/pd_v2/decode/peer_selector.{h,cpp}` — `RegisterPeer/UpdateSnapshot`（cpp L18-62）按 `pp_group_id` 归并组；`Select`（L104-127）改为选「组内全 healthy」的组并返回 **stage0/master** 的 segment/addr；`HealthyPeers` 返回组。组内 `free_kv_blocks` 相同取任一。
- 快照广播侧：`mooncake_engine_connector_discovery.cpp`（L297-315）填 `pp_*` 字段。

**B-A7. Review 修正（ai-review verify_informed 2026-08-26 P1 硬化，ai-go --redo 2026-08-26 施工）**

> 4 项均为失败模式/规模/boot 时序健壮性硬化，不改 happy-path 语义、不改 wire/算法；对已端到端验证的单副本能力向后兼容。

- **P1-1 chief `GetKvBufferVa` fail-loud + 有界重试**（`inference_engine.cpp` `RegisterPdV2DecodeHook` 的 chief base_va 采集循环）：原实现失败静默保留 VA=0（弱于 worker 路径）。改为镜像 `SyncPdV2DecodeTopologyWorker` 的 40×50ms 有界重试（`va_s.OK() && base_va!=0` 才采纳），最终仍为 0/失败 → `KLLM_LOG_ERROR` 告警（不再静默），杜绝 RDMA 直写远端 VA 0。
- **P1-2 `pp_group_id` 每副本身份**（`inference_engine.cpp` `RegisterPdV2PrefillEndpoint` 的 `snapshot_fn`）：原硬编码 0 → 多 PP-prefill 副本坍缩为单组。改为 `pp_group_id = hash(cluster_name + "|" + inference_addr)`（截断 uint32）。仅 entry(stage0) 向 decode 广播 snapshot，故按 entry 的 (cluster,addr) hash 得到每副本唯一、跨重启稳定的组号。`peer_selector.cpp` group 语义不变。
- **P1-3 decode 拓扑 all-gather 有界 `wait_for` + 降级**（`control_channel.cpp SynchronizeDecodeTopology`）：原 chief/worker 两分支均无超时 `cv.wait` → 任一 stage 异常则 chief 永久 hang。新增 `kPdV2DecodeTopologyGatherTimeout=300s`：worker 超时 → 返回错误（上层降级为 local-stage-only）；chief 超时 → `KLLM_LOG_ERROR` + 用已到达的段构建部分拓扑，仅向**已上报且已知地址**的 stage 广播（缺席 stage 走各自 worker 超时降级），把永久 hang 变可恢复。
- **P1-4 完成超时从 compute-finish 起算 + admit 兜底可配**（`pd_v2_prefill_completion.{h,cpp}`）：原 30s 从 `Admit`（计算前）起算 → 长排队/慢计算的合法 prefill 被误判 kFailed。`Deps` 拆两个可配超时：`kv_done_timeout`（默认 30s，从 tokens_ready=compute-finish 起算，只界定 barrier/worker-KV-done 聚合窗）+ `overall_timeout`（默认 120s，从 admit 起算的绝对兜底，防 compute 永不结束）。`PendingEntry` 加 `kv_deadline_time/kv_deadline_started`（tokens_ready 翻转时 stamp now）；`SweepTimeouts` 按 `kv_deadline_started ? (now-kv_deadline>=kv_done_timeout) : (now-admit>=overall_timeout)` 判定。

新增/更新单测：
- `pd_v2_prefill_completion_test.cpp`：`KvDoneTimeoutMeasuredFromComputeFinishNotAdmit`（compute 前小 kv_done 不触发；compute 后 barrier 不齐则 kv 窗触发 kFailed）、`OverallBackstopFiresWhenComputeNeverFinishes`（compute 永不结束时 admit 兜底 reap）。
- `peer_selector_test.cpp`：`DistinctPpGroupIdsFormSeparateSelectableReplicas`（两个不同 pp_group_id 的 entry → 两个独立可选组 + 轮询）。

**B-A7 续（ai-review verify_informed 2026-08-26-1142 F-1/F-2，ai-go --redo 2026-08-26 施工）** —— P1-3 降级路径两项健壮性缺口，不改上述 4 项逻辑：
- **F-1（P1）部分拓扑降级消费端跳过空段**（`pd_v2_decode_topology_sync.cpp`）：P1-3 chief 超时降级对缺席 rank 写 `kEmptyBlob`（长度前缀 `n=0`）；原消费端对 n=0 段仍调 `DeserializeMsg(ptr,0)` 失败 → 整份 aggregated 被拒，降级退化成硬错误返回。修复：解析循环加 `if (n==0) continue;` 跳过空段，已上报 stage 仍被采纳；并抽 `ParseAggregatedDecodeTopology` 使降级解析路径脱离 live coordinator 可单测。
- **F-2（P2）接收端 `data_size` 上界校验**（`control_channel.cpp` `ProcessPdV2DecodeTopology{Request,Response}`）：固定 `payload[8192]`，发送端已 bound 但接收端信任线上 `data_size` → 越界读风险。修复：两 handler 读 payload 前加 `data_size ≤ kMaxPdV2TopologyPayloadSize` 守卫（与发送端对称）。
- 新增单测：`pd_v2_decode_topology_sync_test.cpp`：`EmptySegmentSkippedAndPresentStagesSurvive`、`AllPresentSegmentsParsedInLayerOrder`（纯内存确定性）。

**B-A8. Review 修正（ai-review go_only 2026-09-09-1412，ai-go --redo 2026-09-09 施工）** —— DeepSeek-V4 compressor 状态跨 PP stage 传输的失败模式硬化

> **前提说明（补记 spec 覆盖缺口）**：`b3bef315` 是本 spec 收口（`status: done`, 2026-08-26）之后的增量，把 DeepSeek-V4 的 compressor 状态（c128 / c4 / c4-indexer，**slot 寻址**，不同于主 KV / SWA 的 block 寻址）纳入 PD 跨 stage 传输，设计真源是会话 plan（Part A 静态 base VA all-gather / Part B chief 权威 slot 盖章 / Part C 远端 executor 领养）。该增量当时未走 `ai-design`，故 §B 无对应条目；本块补记它的**核心不变量**并按 go_only 评审结论硬化，不改 Part A/B/C 已端到端验证的 happy-path 逻辑。
>
> **核心不变量（本块的判定基准）**：*所有携带 compressor pool 的 PP stage，其 `CompressorSlotResource` free-set 必须逐位相同*。chief（entry decode 节点 rank0）是唯一分配者，其余 stage 一律 `AllocWithSlot` 领养同一个 K。该不变量在跨节点场景下**无法被单点强制**（远端节点在 schedule_output 到达前不知道 K），因此工程目标定为「破坏时必须发声且不致命」，而非「保证不破坏」。

- **A8-1（P1，原 FIX-1/F-2）非 CUDA 后端编译修复**（`csrc/pd_v2/public/pd_v2_device_checksum.h`）：新增头文件无条件 `#include <cuda_runtime.h>`，经 `deepseek_v4_compressor_builder.cpp` 被 `csrc/models/CMakeLists.txt:26,33` 的 `GLOB_RECURSE` 无条件拉进 `models` 库（不分后端），昆仑/昇腾构建直接断。修复：整个 CUDA 依赖体用 `#ifdef ENABLE_CUDA` 包裹，非 CUDA 下 `DeviceChecksumFNV` 提供返回 0 的桩（`PdKvChecksumEnabled` 两侧都可用），与该目录既有约定（`deepseek_v4_attention_meta.cpp:10` 等）一致。
- **A8-2（P1，原 FIX-2/F-1）领养幂等分支必须校验 slot 相等**（`deepseek_v4_compressor_slot_resource.{h,cpp}`）：原 `AllocWithSlot` 对「`req_id` 已映射到**另一个** slot」直接 `return`，正好静默放过这套设计要防的那种损坏（该 rank `Get()` 返回 X、Prefill 却写到 K → 读陈旧数据、零日志）。修复：幂等分支改为 `existing == slot` 才接受；不等 → 拒绝（见 A8-3 的非抛出约定）。
- **A8-3（P1，原 FIX-3/F-4）领养失败不得抛出穿透 preprocess 线程 + 发散可观测**（`deepseek_v4_compressor_slot_resource.{h,cpp}` + `csrc/executor/inflight_resource.cpp`）：原三种拒绝（越界 / slot 被占 / 与已有映射不等）走 `KLLM_CHECK_WITH_INFO` → `CheckAssert` 抛 `std::runtime_error`；调用栈 `model_runner.cpp:236 → ProcessScheduleOutput` **全文无 try/catch** → preprocess 线程异常逃逸、executor 挂掉，用一次 slot 记账发散换整个 executor 死亡，代价过重。修复：
  - `AllocWithSlot` 签名改 `bool`（true=已按 K 领养；false=拒绝），三种拒绝**内部 `KLLM_LOG_ERROR` 完整上下文后返回 false**，不抛异常；新增 `adopt_conflict_count()` 计数器暴露发散次数（可单测断言、可供后续 metrics）。
  - 调用侧拒绝后**降级为普通 `Alloc`**（保证 `Get()` 有合法 slot，不产生越界寻址），并明确记录该请求的 compressor 状态已不可信。
  - 补不变量告警：`"compressor_slot"` 资源上出现 `slot < 0` 的普通 `Alloc`（即"该节点存在 compressor pool，但该请求没有 chief 广播的 K"）是 free-set 发散的**唯一来源**（chief rank0 在 submit 时先扣 K，其余节点要到首个 schedule_output 才扣，窗口内任何普通 `Alloc` 都会让两侧弹出不同下标）。改为按次数节流打 WARNING，把"静默发散"变"可见"。
  - **不做**：把预留同步到所有 rank/所有节点。跨节点在 K 送达前无通道，窗口不可能真正关闭（详见上文不变量说明）；真正的根治方案是 entry 节点用独立的裸 authority 分配器（会话 plan 的 Risk 一节已列为 out of scope），需回 `ai-design`。
- **A8-4（P1，原 FIX-4/F-3）dispatcher 层区间不匹配必须发声并判失败**（`csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp` `emit_swa_c128`）：闸门「prefill `[pf_lower,pf_upper]` 必须与 decode stage `[layer_lo,layer_hi]` 逐字相等」动机正确（层布局不同 → SWA block stride 不同 → 写过去是往对端池撒垃圾），但失败方式是 `continue` 静默丢弃：本 rank 的 SWA + compressor 一条不发、`any_failed` 不置位、barrier 照常 done，用户侧只看到乱码、日志全绿。修复：本 rank 确有 SWA/compressor 源数据、却匹配不到任何 stage 时 → `KLLM_LOG_WARNING`（含双方层区间，首次附一次性约束说明）+ `any_failed = true`（→ `MarkDispatchFailed` → barrier `dispatch_failed=true`，请求显式失败而非静默乱码）。同时把「**SWA / compressor 状态传输要求 P/D 两侧 PP 切分一致**」写进 `0-context-snapshot.md §D` 约束清单（主 KV 走唯一寻址公式、支持非对称 PP，SWA/compressor 不支持——这是新增的隐含约束，此前无任何文档记录）。
- **A8-5（P2，原 FIX-7）`state_targets` resize 只增不减**（`mooncake_engine_connector_decode.cpp:235`）：`nranks = st.kv_pool_base_va.size()`；本地 stage 的 `kv_pool_base_va` 为空而 all-gather 已填好 `state_targets` 时，`resize(0)` 会把它们清零 → `any_compressor=false` → compressor 整条链静默关闭。改 `if (size() < nranks) resize(nranks)`。
- **A8-6（P2，原 FIX-8）authority slot 早退路径补 Release**（`mooncake_engine_connector_decode.cpp:292`）：`rs.OK() && authority_slot < 0` 分支直接返回错误，未对可能已落到 rank0 池里的 slot 调 `ReleaseCompressorSlot`（旧代码的 `rollback` lambda 覆盖了全部早退）。窄边角但会漏一个 slot 到进程退出。
- **A8-7（P2，原 FIX-6）`KLLM_PD_KVCHK` 探针无界 set + digest 无条件求值**（`deepseek_v4_compressor_builder.cpp:247-266`）：`thread_local unordered_set pd_chk_seen` 只插不删，长跑无界增长；digest 在 `KLLM_LOG_DEBUG` 之前无条件求值 → 日志级别高于 DEBUG 时白付一次同步 D2H + 全 slot FNV。修复：探针整体再加一层"DEBUG 日志实际开启"判定（用 `GetLogLevels()` 算一次静态 bool），`pd_chk_seen` 到阈值（4096）清空（探针是 once-per-req 调试语义，清空只会让极老 req 多打一行，无正确性影响）。
- **A8-8（P2，原 FIX-10）新 wire 字段补往返单测**（`csrc/runtime/schedule_output_test.cpp`）：`DecodeTopologyLite::pd_v2_compressor_slot` 是 K 到达远端 PP worker 的**唯一**载体（`schedule_output.cpp:459` / `:651`），却无往返断言。在既有 `SerializePdV2DecodeTopologyRoundTrip` 内补该标量的设置与断言。
- **显式延后（本轮不做，理由随附）**：
  - 原 FIX-5（P2）`inflight_resource.cpp` 每请求字符串比较 + `dynamic_cast`，以及 `csrc/executor` ↔ `csrc/models/deepseek_v4` 双向依赖 —— 正解是在 `InflightResourceInterface` 上加 `AllocHinted(req_id, hint)` 虚函数把分流下沉，属接口层重构，超出"修 review findings"范围，需回 `ai-design`。
  - 原 FIX-9（P2）`pd_v2_connector.h:403` 基类 `SubmitWriteAsyncForRequest` 默认实现是"返回 OK 且 `*out_batch_id=0`"的静默 no-op —— 改成 fail-loud 会直接打破既有断言 `pd_v2_connector_interface_test.cpp:139`（`EXPECT_TRUE(b.SubmitWriteAsyncForRequest(...).OK())`），是独立的接口契约变更，不夹带进本轮。

新增/更新单测（B-A8）：
- `csrc/executor/inflight_resource_test.cpp`：三项 `EXPECT_THROW` 改 `EXPECT_FALSE`（非抛出契约）+ 断言拒绝后池状态不变、`adopt_conflict_count()` 递增；新增「已映射到不同 slot 时拒绝且保留原 slot」（A8-2 正面用例）。
- `csrc/runtime/schedule_output_test.cpp`：`pd_v2_compressor_slot` 往返断言（A8-8）。

#### Phase A′ —— rebase 对账（`/ai-design --redo` 2026-09-14 新增，收口 `4-reviews/20260914-1055-verify_informed.md`）

> **与 Phase A/B 的依赖关系**：A′ 只修 rebase 冲突消解引入的缺陷与存量未闭环项，**不改** Phase A 已定型的 wire 字段、唯一寻址公式、barrier 计数规则、PeerSelector 组语义、RegisterKvPool 口径，也**不依赖** Phase B。但 **A′-1/A′-2 是当前 HEAD 能否编译的前置**，必须先于任何新一轮 `ai-verify` 落地；A′-3..A′-7 可与之同批提交。
> **施工前置**：先 `git diff aea19294 HEAD -- <file>` 看清该文件"本需求净改动"，避免再次误取 master 全文或误删上游能力。

**B-A9. rebase 语义消解修正**

- **A9-1（P0，F-3）`GlobalCacheQueryHook` 整体撤回 master，删除本分支注入的 state slot 准入 clamp**（用户 2026-09-14 定夺，依据上文范围红线）。
  目标状态：`git diff aea19294 -- 'csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook*'` **输出为空**（三个 hook 文件逐字回到 master）。
  **判据勘误（2026-09-14 施工时发现，ai-go 就地修正）**：早先写的"`git diff aea19294 HEAD -- csrc/batch_scheduler/` 为空"**过宽、不可能成立**——该目录下另有 4 个文件属 PP 本体的合法分叉（`event_driven_schedule_processor.cpp` / `event_driven_schedule_processor_test.cpp` / `pd_v2_multi_scheduler_test_helper.{h,cpp}`，全为 `decode_targets → decode_topology` 改名，已在 §A 分叉审计中核对为非 prefix cache 逻辑）。正确判据只针对 `global_cache_query_hook*` 三个文件，见上。五处动作：
  行号已按 `git diff -U0 aea19294 HEAD` 逐 hunk 核准（2026-09-14）：
  1. `csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook.h` — 三个 hunk，全删：(i) `:34-37` 形参说明注释 4 行（`// state_slot_usable_capacity: ...` 起）；(ii) `:39` 构造函数第二行改回 master 原文 `                       bool defer_admission_on_block_full = false);`（即删掉 `, size_t state_slot_usable_capacity = 0`）；(iii) `:94-106` 共 13 行——`max_inflight_reqs_` 声明上方的空注释行 `//` + 整段「第二个约束 (state slot 池)」。`.cpp` **不动**（已与 master 逐字相同——注意这与 review F-3 建议的修法相反：不是把 clamp 补回 `.cpp`，而是把声明撤回）。
  2. `csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook_test.cpp` — 单 hunk `@@ -504,5 +504,82 @@`，删 `:506-582` 共 77 行：分节 banner `// ==================== state-slot clamp on the in-flight cap ====================` + `class QueryHookSlotClampTest`（含 `std::unique_ptr<GlobalCacheQueryHook> MakeHook(size_t)`）+ 4 个 `TEST_F`（`SlotCapacityClampsInflightCap` / `LargerSlotCapacityLeavesCapUnchanged` / `ZeroSlotCapacityLeavesCapUnchanged` / `RequestExitedFreesClampedCapSlot`），直到 `}  // namespace` 之前。删完文件应逐字回到 `aea19294` 版本（585 → 508 行）。
  3. `csrc/engine/inference_engine.cpp:528-544` — 删 `:528-531` 的 4 行英文注释（`// Models with a per-request attention state slot ...`）与 `:532-533` 的 `const size_t state_slot_usable_capacity = ModelUsesPerRequestStateSlot(*base_cfg) ? GetStateSlotUsableCapacity(runtime_config) : 0;`，构造改回 4 实参 `GlobalCacheQueryHook(global_cache_fetcher, batch_scheduler_config, /*hook_idx=*/0, is_pd_v2_decode)`，并删掉 `KLLM_LOG_INFO` 末行（`:544`）的 `<< ", state_slot_usable_capacity=" << state_slot_usable_capacity`（注意把分号移回上一行 `defer_admission_on_block_full` 那行）。
  4. `csrc/pd_v2/mooncake/mooncake_engine_connector.cpp:511-515` — `ReserveCompressorSlot` 的有界重试注释明写「Concurrency is bounded upstream: GlobalCacheQueryHook clamps its in-flight admitted set to the executor's allocatable slot count (GetStateSlotUsableCapacity) ... So a reserve failure does not mean "genuinely oversubscribed"」，撤回后该前提**不再成立**，必须改写：保留"多数失败是 gate 计数与 executor free-list 的释放时差"这一解释，但删掉"上游已 clamp"的依据、并明写"也可能是真实过载"，8 次（`kReserveMaxAttempts=8` × `kReserveRetryDelayMs=20ms`）耗尽后返回错误＝请求显式失败。**不要**删重试本身（行为不变，只改归因描述）。
  5. `csrc/models/base/base_model_config.h:126-128` — `ModelUsesPerRequestStateSlot` 上方注释同样以 clamp 为前提（"...must be gated the same way, so the scheduler asks this predicate whether to clamp its in-flight cap; see GlobalCacheQueryHook's max_inflight_reqs_"），撤回后 scheduler 不再问这个谓词 → 必须改写为"该池目前只由 executor 侧的 `CompressorSlotResource` 自行 bound，scheduler 侧不再据此 clamp（见下方另立议题）"。该文件本身**不属于** prefix cache，改注释不违反红线。
  收尾核对：撤回后 `ModelUsesPerRequestStateSlot`（`csrc/models/base/base_model_config.h:135`）失去唯一非定义引用点（原为 `inference_engine.cpp:533`）。**保留**该 inline helper（inline 未引用不产生告警；删掉会让后续 MR 再改一次本文件），由上述第 5 步的注释承担说明。`GetStateSlotUsableCapacity` 仍被 `csrc/models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.cpp:20` 引用，`GetStateSlotPoolCapacity` 仍被 `gdn_block_layout.h:137` / `deepseek_v4_attention_meta.cpp:48` / `kimi_k3_attention_meta.cpp:62` / `deepseek_v4_compressor_slot_resource.cpp:21` 引用——**都不动**。撤回完成后全仓 `grep -rn state_slot_usable_capacity csrc/` 应零命中。
  **另立议题（不在本需求范围）**：撤回后，`max_pp_batch_num == 1`（即 decode 单节点，`schedule_config_parser.cpp:1442-1444` 在 EVENT_DRIVEN 未显式配置时取 `world_size`）的 DSv4/GDN 部署会恢复"in-flight cap `2*max_batch_size` > state slot 池 `max_batch_size`"的过量准入。风险与去向见 §G。**`max_pp_batch_num >= 2` 时池容量 ≥ cap，clamp 本就是 no-op**，故撤回对 PP 本体（world_size≥2）零行为影响。

- **A9-2（P0，F-4 + 本轮新发现的编译错误 ②）采纳上游「D 端自查 prefix cache」，删除 DSv4 强制清零** — `csrc/pd_v2/decode/pd_v2_decode_hook.cpp:246-255`。
  删除整段（注释 + `if (ModelUsesDsv4Attention()) { decode_prefix_cache_offset = 0; cached_block_count = 0; }`）。删除后：
  - `decode_prefix_cache_offset = max(req->prefix_cache_len, planning_workload.prefill_start_offset)`、`cached_block_count = offset / block_token_num` 原样流向 topology（`:305-313` 的 `DecodeTopologyLite` 装配不变）；紧随其后的 `swa_cached_block_count` 统计循环（`:263-270`，条件 `swa_kv_cache_block_idx_offsets[i] < cached_block_count`）随之得到**真实**跳过块数，Prefill 侧 FA 路径（`pd_v2_kv_dispatcher.cpp:671` `for i = cached ...`）与 SWA 路径（`:456-458` `d_begin = min(swa_cached_block_count, d_n)`）据此跳过共享前缀块。
  - **同时消灭编译错误 ②**：`ModelUsesDsv4Attention()` 已随上游 MR !2036 从 `csrc/pd_v2/public/pd_v2_model_traits.h` 删除，`:252` 是全仓唯一调用点。删除本段后该标识符不再被引用；**不要**为了保留它而把函数加回 traits 头（那会让下一次 rebase 再冲突）。删完确认 `csrc/pd_v2/decode/pd_v2_decode_hook.cpp` 仍需要 `#include "pd_v2/public/pd_v2_model_traits.h"`（`SwaWindowBlockNum()` 在 `:209` 仍用），**不要**顺手删该 include。
  - **连带修正失效注释** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:205-213`：注释里「D 关 prefix cache 全量分配」「P 侧 SWA block 会因滑窗有效性截断而少于 D 侧」的前提随本项改变，改写为「两端各自复用 prefix cache，SWA 集合按 FA 全局索引配对，位置/数量都可能不同」。
  - 单测：`csrc/pd_v2/decode/pd_v2_decode_hook_test.cpp:533 SubmitDsv4ReportsPrefixHintsAsIs` **已经**按本项断言（`cached_block_count==1 / swa_cached_block_count==1 / decode_prefix_cache_offset==16`，注释明写「历史上的强制归零已被移除」）——本项落地后该用例从"必然失败"变为通过，**不需要改测试**；若施工后它仍失败，说明清零没删干净。

- **A9-3（SR-1，minor）补记 SWA FA-全局索引配对机制** — 文档项，`1-change-plan.md`（本节）+ `0-context-snapshot.md §D`。
  机制本身来自上游 MR !2036，本需求把它**投影到 topology 级**（而非 master 的 per-peer 级）：PP 下 block id 全 stage 共享、只有物理 base 按 rank 分，故 `swa_kv_block_ids` / `swa_block_idx_offsets` 挂在 `DecodeTopologyLite` 与 `PrefillStagePayload` 上。链路 8 跳：
  `pd_v2_decode_hook.cpp:209-224`（Decode 按 W 尾部裁剪，裁剪必须在 `swa_cached_block_count` 统计**之前**）→ `:305-313`（`size_t→uint32_t` + `KLLM_CHECK_WITH_INFO` 同长断言）→ `mooncake_engine_connector_decode.cpp:215`（Lite→wire）→ `:757`（Lite→`PrefillStagePayload`，`MSGPACK_DEFINE_MAP` 已含新字段）→ `mooncake_engine_connector_prefill.cpp:88-95,158`（payload→`IncomingPrefillRequest`，**ids/offsets 长度一致性守卫**，不一致 → `stage_err=1` → `PrefillRequestComplete{kFailed}`，混版本显式失败）→ `pd_v2_prefill_endpoint.cpp:132`（Incoming→`Request::pd_v2_decode_topology`）→ `schedule_output.cpp:457/650`（IPC 序列化/反序列化，位置严格对称：紧跟 `swa_kv_block_ids` 之后、`swa_cached_block_count` 之前）→ `pd_v2_kv_dispatcher.cpp:447-512`（配对）。
  配对算法约束（施工/评审的判定基准，不得回退为下标对齐）：`d_begin=min(swa_cached_block_count,d_n)`、`d_writable=d_n−d_begin`、`d_want=min(d_writable,W)`，循环 `di=d_n−1−k` **从最新块往前**取 `d_want` 个；D 侧数组按 FA 索引升序、命中的共享前缀块必为连续头段，故从尾部取天然跳过头部 `d_begin` 个共享块；P 侧建 `unordered_map<FA索引 → P侧下标>` 配对，与两端块数/位置解耦。
  → 在 `0-context-snapshot.md §D` 追加一条：「SWA 写入按 FA 全局索引配对，禁止按数组下标 / 尾部对齐；两端 ids/offsets 必须成组同长同序；Decode 侧尾部裁剪必须早于 `swa_cached_block_count` 统计」。

- **A9-4（SR-2，minor）放宽 §D「wire 与 Lite 字段一致」的表述** — `0-context-snapshot.md §D` 文档项。
  实测 `swa_kv_block_ids` / `swa_block_idx_offsets` 只在 `DecodeTopologyLite` 与 `PrefillStagePayload` 上，不在 wire `DecodeTopology` 的 `MSGPACK_DEFINE_MAP`（`prefill_request_wire.h:128-129`，注释已说明「may be long → keep off the 64 KB notify body」）。这是刻意的传输层设计。§D 改为：「wire `DecodeTopology` 与 `DecodeTopologyLite` 的**标量/拓扑字段**一致（`ToLite()`/`FromLite()` 两侧逐字段对称）；长数组（`kv_block_ids` / `swa_kv_block_ids` / `swa_block_idx_offsets`）走 `PrefillStagePayload`，由 endpoint 折叠回 Lite，且必须成组同长」。

- **A9-5（P2，F-6）SWA `missing` 的 ERROR 行补回定位字段** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:502-506`。
  该分支会让请求**显式失败**，是现网唯一能看到的一行，现在只打 `missing / wrote / p_swa / d_swa / d_want`；`swa_cached`（= `d_begin`）、`W`（= 局部变量 `window`）、`p_offsets(...)`、`d_offsets(...)` 与处置提示只存在于紧随其后的 `KLLM_LOG_DEBUG`（`:507-512`），而现网 DEBUG 通常关闭。按 master 同位置（`aea19294:csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:415-421`）补齐这 4 组字段与提示语「Decode 侧有 SWA 位置未收到 KV，本次传输标记失败；请检查两端 SWA 配置/版本是否一致（PD 双端需同版本升级）」。

- **A9-6（P2，F-7）`swa_block_ptrs` fail-safe 清空改为显式失败** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:210-215`（清空点）、`:447`（`if (!p.swa_block_ptrs.empty() && ...)` 的 gate）、`:592`（`has_state_to_send`）。
  现状：`swa_block_ptrs.size() != swa_kv_cache_block_idx_offsets.size()` → `clear()`，之后 SWA 分支被 `!empty()` 挡在门外 → 不计 `missing`、不置 `any_failed`、`has_state_to_send` 也为 false → 层区间 gate 同样不报错 → Decode 拿到从未写入的 SWA 块而 barrier 报成功（"乱码而日志全绿"，正是 `0-context-snapshot.md §D` 点名禁止的形态）。
  **定夺（用户 2026-09-14）：改为请求显式失败。** 施工方式：在 `ReqDispatchPlan`（`pd_v2_kv_dispatcher.h:118-139`）加 `bool swa_broken = false;`，清空处置 `true`；`emit_swa_c128` 里在层区间 gate **通过之后**（即本 stage 确实该收 SWA）检查 `p.swa_broken` → `any_failed = true` + `KLLM_LOG_ERROR`（含两侧长度）。注意**不要**在 gate 之前置位，否则会把"本 stage 本就不该收 SWA"的合法情形也判失败。
  单测：`csrc/pd_v2/prefill/pd_v2_kv_dispatcher_split_fuse_fake_test.cpp:658 SwaPtrMismatchDropsSwaKeepsFa` 当前把静默丢弃锁为期望，**必须改写**：保留"FA 照常传输"的断言，把 SWA 部分改为断言 `FailedCountForTest()==1`（或等价的 barrier `dispatch_failed`），并重命名为 `SwaPtrMismatchFailsRequestKeepsFaAttempt` 之类能反映新契约的名字。

- **A9-7（P1，F-2，自 `20260909-1740` 结转）层区间 gate 的 `any_failed` 补行为断言** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_topology_test.cpp`（现仅 2 个用例 `ChunkCrossingThreeStagesSplitsWithoutOverlap` / `ElementSizeMismatchFailsClosed`，全文零 SWA/state 断言）。
  新增用例覆盖 `:429-441` + `:592-602`：构造「本 rank 确有 SWA/compressor 源数据，但所有 decode stage 的 `[layer_lo,layer_hi]` 都不等于 `pf_lower/pf_upper`」→ 断言无任何 SWA/state 写入 **且** 请求被判失败（`FailedCountForTest()` 递增 / barrier `dispatch_failed`）。再加一个对照用例：层区间相等时正常写入且不失败。
  另：rebase 新增的 `SwaPairsByFaOffsetAndFailsOnMissing`（`split_fuse_fake_test.cpp:582`）设计得当但**从未编译运行过**，本轮必须实际跑通。
  现在 `emit_swa_c128` 里有三条 `any_failed` 触发源（层区间不匹配 / `missing>0` / A9-6 的 `swa_broken`），日志文案必须能区分（A9-5 已补 `missing` 那条）。

- **A9-8（P2，F-9）`WarnPlainCompressorAlloc` 静默窗口** — `csrc/executor/inflight_resource.cpp:53-63`。
  现门限 `n <= 8 || n % 1000 == 0`，第 9..999 次完全静默。改为时间限频：`static std::atomic<int64_t> last_log_us{0}`，`n<=8` 或距上次打印 ≥ 10s 才打，日志里带上累计 `occurrences=n`（保留现有 message 主体，只换门限）。

- **F-5（P1）不是代码改动项，是流程约束**：`3-verify-report.md` rev6 的 `compile=pass` 与 `506 pass / 0 fail` 绑定在 pre-rebase 树上，对当前 HEAD 无效（rev6 那次 `make` 的 `Building/Linking` 计数为 0）。`meta.yaml.artifacts.verify-report.{compile,unit}.stale` 已置 `true`。A′ 落地后**必须重跑一轮完整 verify**（全量编译 + 全部 18 个 target），重点确认 5 个在冲突消解中被改却从未运行的测试文件：`global_cache_query_hook_test`（A9-1 撤回后该文件回到 master 版本，须确认 master 既有用例全绿、`QueryHookSlotClampTest` 已不存在）、`pd_v2_kv_dispatcher_split_fuse_fake_test`（`SwaPairsByFaOffsetAndFailsOnMissing`）、`pd_v2_engine_connector_fake_test`（`DecodeTarget[]`→`DecodeTopology` 改写）、`schedule_output_test`、`pd_v2_decode_hook_test`。**不得**沿用 rev6 的数字。

- **显式延后（A′ 不做，理由随附）**：
  - **F-8（P2）非 CUDA 后端 GLOB 覆盖面** — `csrc/pd_v2/public/pd_v2_device_checksum.h` 的 header-scope `#ifdef ENABLE_CUDA` 探针已通过，但 `csrc/models/CMakeLists.txt:26,33` 对所有后端 `GLOB_RECURSE deepseek_v4/*.cpp`，该 GLOB 下其它 `.cpp` 在昆仑/昇腾的可构建性本地无从验证（编码环境只有 CUDA 工具链）。闭环需要非 CUDA 构建机，属环境依赖而非设计缺口，继续标 open。
  - 原 FIX-5 / FIX-9（见 B-A8 末段）维持延后，理由不变。

#### Phase A″ —— review `20260914-1548` 回修（revision 4 新增）

> **本块由 `ai-go` 补写（2026-09-14，`--redo` 轮）**，沿用本需求 2026-09-09 的先例（`§B-A8` 同样是"代码已被 review 定位、§B 无对应块 → ai-go 先补写 §B 再按其施工"，见 `meta.yaml.status_history` 2026-09-09T15:10）。
> 来源：`4-reviews/20260914-1548-verify_informed.md` 的 `待修复清单` FIX-A9R-1..6 + SR-2。**六条全部是 review 结论的 1:1 机械投影，无任何新设计决策**；A10 不改 wire、不改唯一寻址公式、不改 gate 顺序、不改 `any_failed` 的触发条件集合（仅 FIX-A9R-2 补齐一条本就该触发的入口）。
> SR-1（`0-context-snapshot.md §D` 首条收窄 + §D 第 11 条日志级别表述）**不在本块**，按 review 分流留给 `ai-review --reconcile`；因此 A10-5 落地后，代码为 ERROR 而 §D 第 11 条文字仍写 WARNING，属**已知的、已记账的**短暂表述滞后，reconcile 时消除。

**B-A10. review findings 回修**

- **A10-1（P1，FIX-A9R-1）`d_begin > 0`（A9-2 消费端）补单测** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_split_fuse_fake_test.cpp`。
  现状：dispatcher 侧 6 个 SWA 用例的 `swa_cached_block_count` 全为 0（`topology_test.cpp:244`、`split_fuse_fake_test.cpp:549/608/685/758`），`pd_v2_kv_dispatcher.cpp:468-472` 的跳头 + `W` 截断分支在 577 个通过用例中**从未被执行**；`integration: not_run` ⇒ F-4 定夺路线 (b) 两层证据皆无。
  新增两例（判据见 §E T19/T20），均沿用 `SwaPairsByFaOffsetAndFailsOnMissing`（`:582`）的手工装配范式（`MakeSwaTopo` + 手工 `ExecutorInferRequest`，因 `BuildSwaReq` 把块数硬编码为 2）：
  1. **跳头**：`swa_cached_block_count=1`、D `swa_kv_block_ids={0,1,2}`、P 持有全部 3 块（offsets `{0,1,2}`）→ `d_begin=1`、`d_writable=2`、`d_want=2` ⇒ 只写 D block 1/2，**D block 0 保持全零**，`missing==0`，请求成功。
  2. **`W` 截断**：`swa_cached_block_count=0`、同样 3 块 ⇒ `d_writable=3`，但注入 `W=2` ⇒ `d_want=2`，只写**最新的** D block 1/2，D block 0 保持全零，`missing==0`，请求成功。
  `W` 必须**显式注入**而不是依赖 Environment 默认值（`SwaWindowBlockNum()` 每次实时读 `CacheManagerConfig`，默认值下返回 0 ⇒ 不截断，用例会名不副实）。复用 `pd_v2_decode_hook_test.cpp:581-595` 的 `ScopedSwaWindowConfig` RAII 范式（`GetCacheManagerConfig` 存旧值 → 改 `sliding_window_size`/`block_token_num` → 析构还原），在本测试文件内建一份同名局部类（两个测试 target 不共享 TU，不做跨文件提取——提取会新增公共测试头，属设计外加码）。
  **端到端证据仍缺**：T17 是 A9-2 的唯一端到端判据，本轮环境阻塞（对端 sshd 9753 拒连 + 本机 ssh 客户端 OpenSSL 版本不匹配）未解除。本块**不得**以单测通过声称 A9-2 已端到端验证；T17 保持 open。

- **A10-2（P2，FIX-A9R-2）`has_state_to_send` 计入 `swa_broken`** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:604-611`。
  `swa_broken` 时 `swa_block_ptrs` 已被清空 ⇒「层区间无 stage 匹配 **且** 本请求无 c128/c4/c4i 源」时，`:614` 的层区间 gate 因 `has_state_to_send==false` 不触发、`:629` 的 A9-6 gate 因 `matched_layer_range==false` 不触发 ⇒ 请求绿灯返回而 SWA 一块没送——正是 A9-6 要消灭的形态换了入口。
  改法：`has_state_to_send` 末尾追加 `|| p.swa_broken`，并加注释说明"清空后仍算持有待发状态"。**不动** gate 顺序、不动 A9-6 的 `swa_broken && matched_layer_range && peer_expects_swa` 判据。

- **A10-3（P2，FIX-A9R-3）`missing>0` ERROR 的数组体量封顶** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:514-525`。
  该行打两个**完整**数组（`Vector2Str(p_offsets)` + `Vector2Str(d_offsets)`），长请求下单条可达数 KB，而触发条件（两端 SWA 配置/版本不一致）是系统性的 ⇒ 每请求每匹配 stage 各一条。
  改法：在本 TU 顶部（`namespace pd_v2 {` 之后）新开匿名 namespace，加**文件局部** helper `VectorHeadTailStr()`：`size <= 16` 原样走 `Vector2Str`，否则首 8 + `...(N total)` + 尾 8。**禁止**改 `csrc/utils/string_utils.h:61` 的共享 `Vector2Str`（`batch_scheduler/` / `cache_manager/` / `engine/` / `utils/tensor.cpp` 等 20+ 无关调用点会被一并改变行为）。同一行的 `KLLM_LOG_DEBUG`（`:526-531`）一并换用该 helper（同样两个全量数组，DEBUG 打开时体量同样无界）。
  **不加频率门限**：`missing>0` 会让请求**显式失败**，与 A9-8 的"稳态刷屏噪声"不同类——每个失败请求各留一行是可诊断性的下限；体量封顶后单行有界，已消除 review 指出的"与 A9-8 治理方向自相矛盾"。

- **A10-4（P2，FIX-A9R-4）`WarnPlainCompressorAlloc` 的"前 8 条"实为 9 条** — `csrc/executor/inflight_resource.cpp:60-82`。
  `n <= 8` 分支直接打印且**不写** `last_log_us` ⇒ 第 9 次进时间分支时 `last==0`、`now_us - 0 >= 10s` 恒真，立即再打一条。
  改法取**实现侧**（不是改注释）：`n <= 8` 命中时也 `last_log_us.store(now_us, std::memory_order_relaxed)`，使第 9 条起真正受 10s 门限约束，与 `:58-59` 注释和 A9-8 的 commit message 一致。`now_us` 上提到分支之外（两条路径都要用）。CAS 语义、累计计数 `occurrences=n`、日志正文均不变。

- **A10-5（P2，FIX-A9R-5）三条 `any_failed` 源日志级别统一到 ERROR** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:616`。
  层区间不匹配用 `KLLM_LOG_WARNING`，`missing>0`（`:519`）与 `swa_broken`（`:631`）用 `KLLM_LOG_ERROR`，三者后果相同（请求判失败），运维按级别过滤会漏掉第一条。改法：`:616` 的 `KLLM_LOG_WARNING` → `KLLM_LOG_ERROR`，文案不动（三条文本互不相同、可区分，§G「三源归因成本」的要求本就满足）。
  **`0-context-snapshot.md §D` 第 11 条原文写的是 `KLLM_LOG_WARNING`** ⇒ 本项落地后代码与 §D 表述短暂不一致，由 SR-1 在 `ai-review --reconcile` 统一，**不在本块改 §D**（§D 属 review 的 reconcile 面，ai-go 改它会越界）。
  同 stage 循环内另两条 WARNING（`:488` SubmitWriteBatchAsync 失败、`:534` SWA pool shape 不可用）**不动**：它们也置 `any_failed`，但属传输层/环境故障，与本组"P/D 配置不一致"三源不同类，review 未列入，不擅自扩面。

- **A10-6（P2，FIX-A9R-6）T15(a) 去掉魔数区间耦合** — `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_topology_test.cpp:334-336`。
  现断言 `EXPECT_LT(w.target_va, kSwaBaseVa)`（`kSwaBaseVa=0x9000`）依赖"所有 FA 目标地址都低于 0x9000"这一当前巧合（FA base 0x1000/0x2000/0x3000、block_size=144）；将来调高 FA base 或 block_size 会让它**静默变成永真**。
  改法：改为对三个 stage 各自的 SWA 区间 `[kSwaBaseVa + idx*0x1000, +kSwaBlockSize)` 逐个断言与写入 `[target_va, target_va+length)` **无重叠**。与 `MakeStageWithSwa`（`:207-214`）的 base 公式同源，不再依赖 FA 侧任何常量。T15(b) 的正向三重断言不动。

- **A10-7（SR-2，minor）T18 判据换 master 基线** — `2-handoff-manifest.json.unit_test_pass_criteria` + 本文件 §E T18。
  manifest 与 §E T18 现写"预期总数 ≈504、差异只允许出现在 3 个 target"，两条判据本身不成立：≈504 由 rev6 的 506 推出，而 506 绑定 **rebase 前**的树 `136c6675`；且 target 集合本身从 18 条变成 19 条，两个总数不可相减。实测 577。
  改法：判据改为"对 master `aea19294` **逐 target 用例名集合对账**，每一条增减都必须能映射到本需求已记录的改动"，删掉绑定 stale 树的「≈504」；对账表直接抄 `3-verify-report.md` rev7 §B.3（`549 + 33 − 5 = 577`）。本轮 A10-1/A10-6 会再改两个 target 的用例集合（`split_fuse_fake_test` +2、`topology_test` ±0），落 manifest 时按新数字更新。

**A″ 与 A′ 的关系**：A10 全部落在 A9 已改的同一批文件内（4 个改动文件全部是 A9 动过的），不新增文件、不新增接口、不进 wire/IPC；可与 A9 同批提交，也可独立回滚（六条互不依赖，A10-7 是纯文档）。

#### Phase B —— decode 拓扑变为 M 段（prefill PP=N × decode PP=M，含对称 N=M）

**B-B1. 远端 all-gather 循环非空**
- `SynchronizeDecodeTopology`（B-A3 新增）`world_size>1` 分支：worker 上报本段 placement、master 收齐 `world_size` 份并广播（复用 decode 集群 ControlChannel，新增 `CONTROL_REQ/RSP_PD_V2_DECODE_TOPOLOGY` 于 `packet_type.h`/`control_message.h`，照 `SynchronizeEPCommunicationConfig` control_channel.cpp L884-965）。函数体与阶段 A 相同，仅循环从 0 变 N-1。master 聚合时校验各段 `element_size` 一致（见 §G）。

**B-B2. 多段 stages 填充与消费**
- `BuildPrefillRequest`（decode 侧）阶段 B 填多段：各段自己的 `layer_lo/hi、nextn_lo/hi、node_layer_num、inference_addr、block_size、kv_pool_base_va[]`（跨节点 base_va 来自 all-gather）。
- `DispatchChunkEnd` 的多命中 stage 子区间拆分在阶段 B 真正触发（阶段 A 已写好循环，无需再改算法）。

**B-B3. 完成聚合无新协议**
- entry 仍按 `prefill_pp_world_size` 聚合（阶段 B 不新增协议）。

依赖关系：B-B1 依赖 B-A3 的接口；B-B2 依赖 B-A1 的多段字段与 B-A4 的二维拆分；三者均在阶段 A 的形状上"填空"，不改阶段 A 的签名/算法。

---

### C. 调用链影响【必填】
- `PrefillRequest`/`DecodeTarget` wire 变更 → 序列化：`mooncake_engine_connector_decode.cpp:BuildPrefillRequest`（构造）、`mooncake_engine_connector_prefill.cpp:OnPrefillReq`（L53-157，反序列化 + `kv_block_ids` 回填 L90-92 + 构造 `IncomingPrefillRequest` L143-156）。
- `IncomingPrefillRequest` 变更 → `pd_v2_prefill_endpoint.cpp:OnIncoming`（L64-138：topology guard L70-84、Lite 转换 L101-108、挂 `Request` L110-113）。
- `Request` pd_v2 字段变更 → `model_driver.cpp:Enqueue`（L294-304）；`ExecutorInferRequest`/`InferRequest` 变更 → 读取方 `pd_v2_kv_dispatcher.cpp:BuildDispatchPlans`（L116-153）。
- ScheduleOutput 序列化变更 → `ScheduleOutputParser::SerializeScheduleOutput`（L821 调用点）/`DeserializeScheduleOutput`（L856）；影响所有分布式 PP 广播 schedule 的路径（worker 靠它拿到拓扑）。
- `PdV2PrefillCompletion::Admit/OnBarrierDone` 变更 → 调用方 `pd_v2_prefill_endpoint.cpp`（Admit L123、OnBarrierDone L140）与 IPC 回调 `inference_engine.cpp`（L859-864）。
- barrier 回流新增 PacketType → `control_channel.cpp:HandlePacketFromWorker`（L1183-1233）switch 分支、`GetPacketObject`（packet_util）。
- `PeerHealth` 变更 → 所有 MSGPACK 收发点：`PrefillRequestComplete.snapshot`、`PrefillSnapshot`、discovery 广播、`peer_selector.UpdateSnapshot`。
- PeerSelector.Select 语义变更 → `mooncake_engine_connector_decode.cpp:CanAccept`（L25-43）、stage-slot fallback（L321-322）。

**Phase A′ 新增（revision 3）**
- `GlobalCacheQueryHook` 构造签名（A9-1，**方向是收窄回 master 的 4 参，不是保留 5 参**）— 现有 5 实参调用方共两处，都要跟着改回 4 实参：`csrc/engine/inference_engine.cpp:534-536`（连带删除 `:531-533` 的 `ModelUsesPerRequestStateSlot(*base_cfg) ? GetStateSlotUsableCapacity(runtime_config) : 0` 与 `:544` 日志字段）、`csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook_test.cpp:531-535`（`MakeHook(size_t)` 随 `QueryHookSlotClampTest` 整段删除）。定义侧 `.cpp` 已是 master 4 参、**不动**。撤回后的连带引用面：`ModelUsesPerRequestStateSlot`（`csrc/models/base/base_model_config.h:126-135`）失去唯一非定义引用点（保留，加注释）；`GetStateSlotUsableCapacity`（`csrc/configure/schedule_config_parser.h:570-575`）仍被 `csrc/executor/deepseek_v4_compressor_slot_resource.cpp:20` 引用，不动；`csrc/pd_v2/mooncake/mooncake_engine_connector.cpp:511-515` 的注释以 clamp 为前提，必须改写（文档引用也算调用链）。闭合判据：`git diff aea19294 HEAD -- csrc/batch_scheduler/` 为空。
- 删除 DSv4 清零（A9-2）— 下游消费方：`pd_v2_decode_hook.cpp:263-270`（`swa_cached_block_count` 统计）、`:305-313`（`DecodeTopologyLite` 装配）→ `mooncake_engine_connector_decode.cpp`（wire/stage payload）→ `pd_v2_kv_dispatcher.cpp:392`（`const uint32_t cached = plan.cached;`，来自 `:173 plan.cached = topo.cached_block_count`）与 `:671`（FA 写循环 `i = cached` 起）、`:456-458`（SWA `d_begin`）。测试侧消费方：`pd_v2_decode_hook_test.cpp:512/533/555` 三个用例（已按新契约写好）。
- `ModelUsesDsv4Attention()`（A9-2）— 全仓唯一调用点 `pd_v2_decode_hook.cpp:252`，零处定义（上游已删）。删调用点即闭环，无其它引用需要处理。
- `ReqDispatchPlan` 新增 `swa_broken`（A9-6）— 仅 `pd_v2_kv_dispatcher.cpp` 内部（`BuildDispatchPlans` 写、`emit_swa_c128` 读），不跨 TU、不进 wire/IPC。
- `WarnPlainCompressorAlloc` 门限（A9-8）— 文件内 `static`，唯一调用点在同文件的 compressor 分流处，无外部影响。

---

### D. 数据兼容【必填】
- **wire 直接替换、无双路径、无灰度双写**（clarification §K 已确认）：`PrefillRequest`/`PeerHealth` 的 MSGPACK_DEFINE_MAP 字段变更后，prefill 与 decode 必须**同版本部署**；混部旧版本会 msgpack 解析失败。`PeerHealth` 的 `pp_*` 采用 MAP 末尾追加，旧发送方缺字段时反序列化默认 0（退化 PP=1），仅用于滚动期健康快照的弱兼容，不作为跨版本正式兼容承诺。
- **ScheduleOutput 序列化补字段**：现状漏序列化 `cached_block_count/decode_prefix_cache_offset`，本次随 `DecodeTopology` 一并补齐——属同进程 engine↔executor IPC，无跨版本兼容问题，但需 Serialize/Deserialize 严格对称（字段顺序一致）。
- **`kv_block_ids`** 继续走 `PrefillStagePayload`，跨 PP 节点共享同一份逻辑块号（`device_block_num` 全节点相同）——阶段 B 需校验（§G）。
- **【revision 3】长数组不进 wire header（SR-2 的事实口径）**：`swa_kv_block_ids` / `swa_block_idx_offsets` 只在 `DecodeTopologyLite` 与 `PrefillStagePayload` 上，不在 wire `DecodeTopology::MSGPACK_DEFINE_MAP`（`prefill_request_wire.h:128-129`）——刻意避免撑爆 64 KB notify body，由 endpoint 折叠回 Lite 保证运行时语义等价。两者必须**成组同长**：`mooncake_engine_connector_prefill.cpp:88-95` 的长度守卫是混版本（旧 Decode 不带 offsets）时把错位变成显式 `kFailed` 的唯一闸门，不得移除。
- **【revision 3】A9-2 不改 wire 字段，只改字段取值**：`cached_block_count / decode_prefix_cache_offset / swa_cached_block_count` 三个已有字段从"DSv4 恒 0"变为"上报真实值"。因此**无 msgpack 兼容问题，但有语义兼容问题**——P/D 必须同版本部署：旧 Prefill（按 cached=0 全量写）配新 Decode（上报真实 cached>0 并持有共享块）不会解析失败，而是**直接覆写共享 KV**。属 §I「必须成对部署/回滚」的既有约束，本项使其更加不可放松。

### E. 测试要点【必填】
（映射 clarification §G T01-T08 + 本阶段补充）
- **T01（unit）** `DecodeTopology`/`DecodeStagePlacement` wire round-trip：含多段 stages、含/不含 nextn 四元组；序列化→反序列化字段逐一相等。（对应 §G T01）
- **T02（unit）** dispatcher 二维拆分合成 M=3 拓扑：构造 chunk 跨多个 decode 节点边界，断言每子区间 `src_off/dst_off/len` 等于唯一公式值、无越界/无重叠/无遗漏。（§G T02，覆盖 §E 寻址公式）
- **T03（unit）** `SynchronizeDecodeTopology` world_size==1 短路：返回单段本地拓扑；断言未构造/未调用 ControlChannel（可用注入的 mock coordinator 断言零调用）。（§G T03）
- **T04（unit/回归）** PP=1 全链路回归：现有 routing/epoch/split-fuse/barrier 用例不变；`expected_barrier_reports=prefill_pp_world_size=1` 时行为等价旧 `num_decode_targets` 单节点。（§G T04，覆盖 §E PP=1 不变量）
- **T05（sandbox）** 非对称 prefill PP=N × decode PP=1：worker 本地 barrier 聚合 → `ReportPdV2KvDone` → entry 收齐 N 份 → 只发一条 `PrefillComplete`。（§G T05，覆盖 §E 单条完成 + §F worker→entry 回流）
- **T06（unit）** 某 prefill stage KV-done `status!=0`：entry 聚合后向 decode 发 `kFailed`。（§G T06，覆盖失败路径）
- **T07（sandbox）** 阶段 B：prefill PP=2 × decode PP=3 偏移切分 + ControlChannel world_size=2 topology round-trip；断言各段 base_va/block_size/层区间正确、跨段不重叠不遗漏。（§G T07）
- **T08（sandbox）** 阶段 B：decode 分布式 PP `kv_block_ids` 跨段一致性；不一致时按约束报错。（§G T08，覆盖 §E kv_block_ids 一致）
- **T09（unit，新增）** element_size 交叉校验：`topology.element_size` 与本地推导不等 → dispatch 判该请求失败 + 错误日志（不静默写内存）。
- **T10（unit，新增）** ScheduleOutput round-trip 携带 `DecodeTopology`（含 cached_block_count/decode_prefix_cache_offset）：Serialize→Deserialize 后 executor 侧字段完整（回归现状丢字段的问题）。
- **T11（unit，新增）** PeerSelector PP group：注册 group（stage0/1）后 `Select` 只在组内全 healthy 时返回 stage0；单成员组行为同现状轮询。

**revision 3 新增（Phase A′）**
- **T12（unit + 静态核对，A9-1）** 撤回的闭合验证，**不新增用例**（新增用例本身就会再次侵入 prefix cache 文件，违反范围红线）。三条二元判据：(1) `git diff aea19294 HEAD -- csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook.h csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook.cpp csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook_test.cpp` **输出为空**（等价简写 `git diff aea19294 -- 'csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook*'`；**不要**用整目录 `-- csrc/batch_scheduler/`，该目录另有 4 个 PP 本体文件合法分叉，见 A9-1 判据勘误）；(2) `global_cache_query_hook_test` target 编译通过，master 既有用例全 pass，且 `QueryHookSlotClampTest` 已不在用例列表中；(3) `csrc/engine/inference_engine.cpp` 所在 TU 编译通过（证明 4 实参调用与 master 声明匹配），且全仓 `grep -rn state_slot_usable_capacity csrc/` 只剩零命中。
- **T13（unit，A9-2）** `pd_v2_decode_hook_test.cpp:533 SubmitDsv4ReportsPrefixHintsAsIs` 通过：`use_dsv4_attn=true` + `prefix_cache_len=16` → `last_cached_block_count==1`、`last_decode_prefix_cache_offset==16`、`last_swa_c128.swa_cached_block_count==1`、`swa_kv_block_ids=={7,8,9}`、`swa_block_idx_offsets=={0,1,2}`。同文件 `SubmitCarriesSwaBlocksNonDsv4` / `SubmitNonDsv4NoSwaLeavesPayloadEmpty` 不得回归。
- **T14（unit，A9-6）** `swa_block_ptrs` 与 `swa_kv_cache_block_idx_offsets` 长度不一致时：FA 仍照常提交，SWA 不写入，**且** 请求被判失败（`FailedCountForTest()==1` 或 barrier `dispatch_failed=true`）。由改写后的 `SwaPtrMismatchFailsRequestKeepsFaAttempt`（原 `SwaPtrMismatchDropsSwaKeepsFa`）覆盖。
- **T15（unit，A9-7）** 层区间 gate 行为断言，新增于 `pd_v2_kv_dispatcher_topology_test.cpp`：(a) 本 rank 有 SWA/compressor 源数据、所有 stage 的 `[layer_lo,layer_hi]` 均 ≠ `[pf_lower,pf_upper]` → 零 SWA/state 写入 **且** 请求判失败；(b) 对照组层区间相等 → 正常写入且不失败。
- **T16（unit，A9-3）** `SwaPairsByFaOffsetAndFailsOnMissing`（`split_fuse_fake_test.cpp:582`，rebase 新增但从未运行）实际跑通：P offsets `{0,2}` / D ids `{0,1,2}` → D block1 未被触碰且 `FailedCountForTest()==1`。同时 `schedule_output_test.cpp:326/398` 的 `swa_block_idx_offsets` 往返断言、`pd_v2_engine_connector_fake_test`（`DecodeTopology` 改写后）必须编译通过并 pass。
- **T17（integration，A9-2 的行为闭环）** SWA 模型（DeepSeek-V4 系）跑 `pd-pp2-test`，在 D 侧 prefix cache **命中**的场景下（同 prompt 连发两次，第二次必然命中）确认：第二次请求 decode 输出与第一次一致且不乱码。二元判据：输出连贯 = 共享前缀块未被覆写；乱码/重复 = A9-2 的跳过链路有洞。**这一条是 A9-2 的唯一端到端证据**，memory 里"c4/c128 字节相等已验证"的旧结论在 (b) 之后不再适用。
- **T18（回归，F-5）** A′ 落地后全量 verify：全部 target 重新编译，`compile=pass` 必须来自**实际有 Building/Linking 动作**的构建，不接受零动作增量构建；`fail=0`。**判据（revision 4 按 SR-2 改写）**：**逐 target 对 master `aea19294` 的用例名集合对账**（正则抽 `TEST/TEST_F/TEST_P` 的 `Suite.Case` 名，与 `git show aea19294:<同路径>` 的集合逐名比较），每一条增减都必须能映射到本需求已记录的改动（PP 本体 / rev3~rev5 修复 / A9 / A10），**不得有无主的用例增减**。**不再**与任何"预期总数"比较——原写的「≈506−4+2=504」由 rev6 推出、绑定 rebase 前的树 `136c6675`，且 target 集合已从 18 条变为 19 条，两个总数不可相减（rev7 实测 577）。可复算基线见 `3-verify-report.md` rev7 §B.3 的 `549 + 33 − 5 = 577` 分解表。

**revision 4 新增（Phase A″，review `20260914-1548` 回修）**
- **T19（unit，A10-1）跳头（`d_begin > 0`）** — `pd_v2_kv_dispatcher_split_fuse_fake_test.cpp` 新增：D `swa_kv_block_ids={0,1,2}` / `swa_block_idx_offsets={0,1,2}` / `swa_cached_block_count=1`，P 持有全部 3 块（`swa_kv_cache_block_idx_offsets={0,1,2}`），注入 `W=5`（不截断）。断言：D SWA 池 block 1/2 分别等于 P 侧 offset 1/2 的源数据（逐字节），**block 0 保持全零**（共享前缀块未被覆写），`missing==0` ⇒ `CompletedCountForTest()==1` / `FailedCountForTest()==0`。这是 A9-2 路线 (b) 在单测层的**唯一**正向证据。
- **T20（unit，A10-1）`W` 截断** — 同文件：同样 3 块、`swa_cached_block_count=0`，注入 `W=2`（`sliding_window_size=128`/`block_token_num=256` ⇒ `ceil(128/256)+1=2`）⇒ `d_want=min(3,2)=2`。断言：只写**最新的** D block 1/2、block 0 全零、`missing==0`、请求成功。与 T19 的区别是跳过 block 0 的**原因**（窗口截断 vs 前缀命中），两条都必须有。
- **T19/T20 的 `W` 注入要求**：必须显式设置 `CacheManagerConfig` 并在用例结束还原（Environment 是进程内单例，泄漏会污染同 TU 其它用例）；依赖默认配置时 `SwaWindowBlockNum()` 返回 0 ⇒ 不截断，T20 会名不副实地"通过"。
- **T21（unit，A10-6）T15(a) 断言去耦** — `pd_v2_kv_dispatcher_topology_test.cpp`：改按三个 stage 各自的 `[swa_kv_pool_base_va, +kSwaBlockSize)` 区间与写入区间**无重叠**断言，用例数不变（±0）。回归判据：T15(a)/(b) 仍分别 `Failed==1` / `Completed==1`。
- **T22（unit，A10-4）** `inflight_resource_test` 既有 31 例不得回归（A10-4 只改门限落座时机，不改日志正文与 CAS 语义；现有用例不覆盖该日志门限，故不新增用例——新增需要注入时钟，属设计外加码）。

### F. 灰度回滚【必填】
- **阶段 A 回滚**：整体回滚阶段 A commit（wire + 运行时 + dispatcher + completion + peerselector 一组），prefill/decode 需成对回滚到旧版本。无运行时开关。
- **阶段 B 回滚**：阶段 B 只在阶段 A 形状上填多段与远端 all-gather，可单独回滚 B（decode 退回单段、all-gather 循环回 0 次），不影响阶段 A 的 prefill PP∈{1,N} × decode PP=1 能力。
- **Phase A′ 回滚**：A′ 是当前 HEAD 的编译前置，**不可单独回滚**（回滚 A9-1/A9-2 即回到编译不过的状态）。
  - **A9-1 不存在"回滚"语义**：它是把分支拉回 master，撤回后 `csrc/batch_scheduler/` 净差为空，本需求在该目录不再持有任何改动——这是终态，不需要也不允许再往回走（往回走即重新侵入 prefix cache，违反范围红线）。state slot 过量准入若确需守卫，走**独立的非 PP spec/MR、基线 master**，不得再挂到本需求上（见 §G）。
  - 若 A9-2 在 T17 暴露问题，回退动作不是"回滚 A′"而是**改走 §A 的路线 (a)**：在 `global_cache_query_hook.cpp` 恢复 `no_prefix_reuse_for_pd_decode` 短路 + 在 `pd_v2_model_traits.h` 恢复 `ModelUsesDsv4Attention()` + 恢复 `pd_v2_decode_hook.cpp` 清零 + 同步回改 `SubmitDsv4ReportsPrefixHintsAsIs`。**注意该路线与范围红线冲突**（它会再次改动 prefix cache 路径上的准入短路），因此不是可自行采取的兜底，必须**先回到用户重新定夺**，不得由 ai-go/ai-verify 单方面执行。
  - A9-5/A9-6/A9-7/A9-8 可各自独立回滚，互不依赖。
- 上线顺序：A′ 先落地并重跑全量 verify → A 的 PP=1 回归 + 非对称 prefill PP=N × decode PP=1 → B 再增量。部署与回滚均 prefill/decode 同版本成对。

### G. 风险待办【必填】
- **barrier 回流可靠性**：新增的 `CONTROL_REQ_PD_V2_KV_DONE` 若采用 oneway（同 sampling output）无 ack/重试，丢包会导致 entry 永不收齐。触发条件：网络抖动/节点掉线。缓解：entry 侧对每 req_id 设等待超时（建议镜像 `PdV2KvBarrier::per_req_timeout`=30s），超时 → 向 decode 发 `kFailed` 并清理 alive 表。**需在 ai-go 落实 entry 超时清理线程/时机**。
- **element_size 静默写错内存**：若 `topology.element_size` 与 prefill 本地不一致而不校验，RDMA 会写到错误偏移。缓解：dispatch 前交叉校验（T09）；阶段 B 在 all-gather master 聚合时校验各段一致。
- **node_layer_num 口径三处必须一致**：RegisterKvPool / tracker.Initialize / dispatcher.Deps.num_layers 任一不一致→ barrier 不触发或偏移错位。ai-go 需保证三处同源（都取自 `PipelineConfig` 派生的 node_layer_num）。
- **worker 侧不得再 SendPrefillComplete**：worker engine 也注册了 `PdV2PrefillEndpoint`，若未按 node_rank 分流会出现 worker 直接给 decode 发 complete（decode 会收到多条/错乱）。ai-go 必须在 barrier 回调按 entry/worker 分流。
- **decode PP>1 block id 跨段一致**（阶段 B 前置）：若不成立，唯一寻址公式失效，需退化为 per-stage id 列表——阶段 B 必须先验证再放开 M 段。

**revision 3 新增**
- **【新暴露的失败面】A9-2 之后，P 侧缺少 D 侧某个 FA 索引会让请求显式失败**：两端各自复用 prefix cache 后，P 侧 SWA 集合可能因自身滑窗有效性截断而缺少 D 侧尾部 `d_want` 窗口内的某个 FA 索引 → `missing>0 → any_failed → kFailed`。触发条件：P/D 两侧 prefix 命中长度差异较大、或 W 计算口径在两端不一致（`SwaWindowBlockNum()` 依赖 `sliding_window_size` 与 `block_token_num`，两端配置必须相同）。影响范围：DSv4/SWA 模型的 PD 请求，表现为可见的请求失败（非静默乱码）。缓解：A9-5 的 ERROR 行带齐 `p_offsets/d_offsets/W/swa_cached` 足以现场定位；T17 必须覆盖"同 prompt 连发两次"的命中场景。**若 T17 大量触发该失败，说明 (b) 路线在本仓的 W 口径下不成立，按 §F 改走 (a)。**
- **【证据失效】旧的 compressor 字节相等验证不再适用**：memory `pd-v2-pp-swa-rebase` 记录的"V4 cross-stage compressor c4/c128 KV byte-equality VERIFIED (`KLLM_PD_KVCHK`)"是在"D 关 prefix cache、全量传输"下取得。A9-2 之后传输是**部分**的（跳过共享前缀块），字节相等的比较基准变了。触发条件：任何人引用旧结论判定"已验证"。缓解：T17 通过前，不得在任何产出物里声称 SWA/compressor 跨 stage 路径已验证。
- **【rebase 流程风险】diff-of-diffs 不是一次性动作**：本轮 13 个文件的语义消解里，2 个硬编译错误 + 1 个语义自相矛盾都源于"冲突时整体取了 master 全文"。下次 rebase 到新 master 前，必须先跑 `git diff <old_base> <old_tip>` 对比 `git diff <new_base> <new_tip>`，逐文件确认本需求净改动未被吞。触发条件：上游再次改动 `global_cache_query_hook` / `pd_v2_decode_hook` / `pd_v2_kv_dispatcher` 三个热点文件。影响范围：整个 PP 特性可能再次静默退化。
- **【A9-1 撤回带走的守卫 → 转为独立议题】state slot 过量准入（非 PP 问题，基线 master 即存在）**：`GlobalCacheQueryHook` 的 in-flight cap 是 `2 * max_batch_size`，而 DSv4/GDN 的 per-request state slot 池可用容量是 `GetStateSlotUsableCapacity = max_batch_size * max(max_pp_batch_num, 1)`（`schedule_config_parser.h:570-575`）。两者口径不同，`max_pp_batch_num == 1` 时池只有 cap 的一半 → 高并发下 slot 会先被抽干。后果：PD 路径上 `ReserveCompressorSlot`（`mooncake_engine_connector.cpp` 8 次 × 20ms 重试）耗尽后请求显式失败；本地路径上可能落进 degraded slot。**触发条件**：DSv4/GDN 模型 + `max_pp_batch_num == 1`（EVENT_DRIVEN 下未显式配置时等于 `world_size`，故就是 decode 单节点部署，含本需求 Phase A 的 decode PP=1）+ 并发压到 `max_batch_size` 以上。**为何不在本需求解决**：唯一自然的落点是 prefix cache 的准入 hook，而用户 2026-09-14 的范围红线要求 PP 需求不得改动 prefix cache 实现；且 `max_pp_batch_num >= 2`（PP 本体的目标形态）时池容量 ≥ cap，问题不出现。**去向**：另立一个基线为 master 的非 PP spec/MR 处理（可选修法：把两处容量口径统一、或让 slot 池按 cap 申领、或在 slot 分配失败时走排队而非失败），本需求只负责把注释里失效的"bounded upstream"表述改对（A9-1 第 4 步）。**验收本需求时不得把该风险记为回归**——它是撤回到 master 后与 master 同等的行为。
- **【三源 `any_failed` 的归因成本】** `emit_swa_c128` 现有三条失败触发源（层区间不匹配 / `missing>0` / A9-6 的 `swa_broken`）共用一个 `any_failed`，现网只能靠日志文案区分。A9-5 已补齐 `missing` 那条的字段；另两条的 WARNING/ERROR 必须各自带上可区分的前缀与两侧参数，否则线上定位仍要靠猜。

### Env 执行环境提示【必填】
- **能否编码环境自检**：**能，且本轮必须做**。编码环境即 GPU 机，可用 `compile-ksanallm` skill 跑全量 `cmake + make`（后台运行），A9-1/A9-2 两个硬编译错误在编译阶段即可证伪。单测可用 `run-ksanallm-test` 跑既有 target；注意 memory `ksanallm-unit-test-external-build` 记录的限制——现有 build 树无法直接 `make <test-target>`，需按该 memory 的方式外部编译 TU 并链接 `libtorch_serving.so`（`-fno-access-control`、gtest include、`-lgcov`、`PYTHONPATH`）。
- **需容器/多机才能验证**：跨节点 RDMA KV 直写、ControlChannel worker→master 回流、`SynchronizeDecodeTopology` world_size>1 all-gather、真实 prefill PP=N × decode PP=1/M 端到端（T05/T07/T08/T17）。单机 8 卡（tp=2 pp=2，4 节点）可覆盖 PP 主 KV 路径，但参考配置用 DeepSeek-V2-Lite（MLA，无 SWA）→ **覆盖不到 T17 需要的 SWA 路径，必须换 SWA 模型配置**。跨机三拓扑（`_2node` / 方案1 tp=4 / 方案2 tp=4）依赖对端机 `29.226.50.79`，上一轮 verify 时 sshd(9753) 不可达，是 `integration: not_run` 自 rev5 起未解除的原因；若仍不可达，T17 退化为单机 SWA 配置下的 PD 验证，并在 verify 报告中显式标注覆盖缺口。
- **建议增量单测目标**（供 `ai-go` 落 `2-coding-snapshot.md`）：`prefill_request_wire` 序列化测试、`pd_v2_kv_dispatcher` 二维拆分测试（合成拓扑）、`decode_topology_sync` world_size==1 测试、`pd_v2_prefill_completion` 计数/超时测试、`peer_selector` group 测试、`schedule_output` pd_v2 round-trip 测试；**Phase A′ 追加**：`global_cache_query_hook_test`（T12，只跑 master 既有用例回归，不新增）、`pd_v2_decode_hook_test`（T13）、`pd_v2_kv_dispatcher_split_fuse_fake_test`（T14/T16）、`pd_v2_kv_dispatcher_topology_test`（T15）、`pd_v2_engine_connector_fake_test`（T16）。
- **是否需集成测试**：**是**。T05/T07/T08 为跨服务/跨节点链路；**T17 是 revision 3 的强制项**——A9-2 改的是"哪些块被跳过不写"，这条只有真机 PD + prefix 命中才能证伪，单测无法覆盖。自动化程度：**需人工触发**（多机/多进程拉起 prefill/decode PD 服务，走 `pd-pp2-test` skill），结果可自动断言（输出连贯性 + 完成条数 + 可选 `KLLM_PD_KVCHK` 校验和），但环境拉起与对端机可达性需人工确认。
