---
spec_version: "1"
spec_type: change
id: "1070131059137245487"
status: draft
subdomain: distributed
cross_subdomains: [scheduler]
complexity: XL
work_type: feature
---

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（为 PD V2 新增 PP>1 覆盖能力，含非对称 PP 的一次性协议/数据结构设计）。
（次要动机：为后续对称/非对称 PP 部署铺路；不作为独立类型。）

### B. 目标（goal）
PD V2 现有实现只正确处理 **attn-TP × attn-DP** 两个维度：prefill 侧按 `device_id = decode_attn_dp_group_id * attn_tp_decode + decode_attn_tp_rank_in_group` 把每个 rank 的 KV 直写到单个 decode 节点，**PP 维度完全缺席**（没有任何一处消费 `PipelineConfig.lower_layer_idx / upper_layer_idx / node_rank / world_size`）。因此 PP>1 时存在多处硬伤：dispatcher 用全模型层数初始化导致 barrier 永不触发、`element_size = block_size/num_layers` 在 PP>1 算错、chunk 偏移用全局层号越界、目标寻址只能定位单个 decode 节点、完成/barrier 是单 engine 语义、PeerSelector 只选单 peer。

**让 PD V2 覆盖 PP>1，并一步到位支持非对称 PP（prefill 与 decode 的 PP 度、层切分可不同）——数据结构与 wire 协议一次设计到位，分阶段 A/B 落地但阶段 B 不返工。**

设计蓝本：`docs/technology/design/pd_v2_pipeline_parallel.md`（本澄清与之保持一致）。

### C. 非目标（non_goals）
- 异构层模型的 **per-layer 偏移表**——留后续。（2026-09-15 `/ai-reflect` 修订：原文把「DSA/SWA」整体列为非目标已过时。per-layer 偏移表确实未做，但 **DSA/SWA 状态传输已在本需求落地**，走的是独立旁路而非偏移表：SWA 用 `swa_kv_block_ids` + `swa_block_idx_offsets` 按 FA 全局索引配对；compressor 状态（c128 / c4 / c4-indexer）按 `decode_compressor_slot_id` + 各自 `slot_stride_bytes` 寻址，per-stage `state_targets[]` 携带。代价是新增约束「P/D 两侧 PP 层切分必须逐字相等」，见 §E / `0-context-snapshot.md §D`。）
- prefill/decode attn-TP 不对齐时的 slice/replicate（现有 TBD 保持不变）。
- ~~prefix cache 跨 PP 段不一致的专门策略（当前统一用整请求级 `cached_block_count`）。~~ **已作废**（2026-09-15 `/ai-reflect` 修订）：2026-09-14 的 F-4 定夺（A9-2）采纳上游「D 节点自查 prefix cache」，Decode 上报**真实**的 `cached_block_count / decode_prefix_cache_offset / swa_cached_block_count`，跳过共享前缀块的保护由 dispatcher 承担（FA 从 `i=cached` 起写、SWA `d_begin=min(swa_cached, d_n)` 跳头部）。详见 §K 倒数第 3 条。
- 保留旧 `decode_targets` 双路径或灰度双写（本次直接替换、协同升级）。

### D. 影响面（impact_surface）
按「全局层 → 放置位置(placement)」映射收敛 PP 逻辑。涉及：
- Wire/运行时类型：`csrc/pd_v2/wire/prefill_request_wire.*`（`DecodeTopology`/`DecodeStagePlacement` 替换 `decode_targets`+`decode_attn_dp_group_id`）、`csrc/pd_v2/public/pd_v2_types.h`（新增 `DecodeTopologyLite`）、`csrc/runtime/{executor_infer_request,infer_request,request}.h`、`csrc/runtime/schedule_output.cpp`（序列化）。
- 拓扑聚合：新增 `SynchronizeDecodeTopology`（decode 侧），复用 decode 集群 `csrc/distributed/control_channel.*` / `distributed_control_coordinator.*`；world_size==1 传输层短路。
- Prefill 侧：`csrc/executor/inference_executor.cpp`（`SetupPdV2PrefillKvWrite` 用 `node_layer_num` 与本 stage 层区间）、`csrc/ipc/functions/create_block_manager.cpp`（`RegisterKvPool` 注册 `node_layer_num`）、`csrc/pd_v2/prefill/pd_v2_kv_dispatcher.*`（`IsChunkEndLayer/ChunkStartOffset/ChunkSize` 基于 node_layer_num；`BuildDispatchPlans`/`DispatchChunkEnd` 二维拆分）。
- Decode 侧构造请求：`csrc/pd_v2/mooncake/mooncake_engine_connector_{decode,prefill}.cpp`、`csrc/endpoints/pd_v2/pd_v2_prefill_endpoint.cpp`、`csrc/engine/model_driver.cpp`。
- 完成/barrier：`csrc/pd_v2/prefill/pd_v2_kv_barrier.*`、`csrc/endpoints/pd_v2/pd_v2_prefill_completion.*`、`csrc/engine/inference_engine.cpp`（worker→entry 经 ControlChannel 回流，按 req_id 聚合）。
- 路由：`PeerSelector`（单 peer → prefill PP group，选 stage0/master；`PeerHealth` 增加 `pp_world_size/pp_stage_idx/pp_group_id`）。
- 对应单测。

### E. 行为不变量（invariants）
- PP=1（含 standalone / world_size==1）行为与现状完全一致：现有 routing / epoch / split-fuse / barrier 回归全部通过。
- 同一请求所有 PP 节点的 `element_size`（每层每块字节数）相同；各节点上报可交叉校验，不一致必须报错/拒绝，不得静默继续。
- 任一全局层 `L` 在 decode 节点 `d`（持有 `[lo_d,hi_d]`）、逻辑块 `blk`、attn-TP rank `r` 的写入目标由唯一公式决定：`target_offset = base_va[d][r] + blk*block_size_d + (L-lo_d)*element_size`，其中 `block_size_d = element_size * node_layer_num_d`。
- 无论 prefill/decode PP 度为何，decode 侧对每个请求只收到 **一条** `PrefillComplete`。
- 完成聚合按 `req_id`（不能按 `epoch_id`，后者跨节点不一致）。
- 任一 PP 节点的 KV-done 为失败 → entry 发 `kFailed`。
- `kv_block_ids`（全请求共享逻辑块号）跨 PP 节点一致（`device_block_num` 全节点相同）。

### F. 功能分支（functional_branches）
- 拓扑聚合传输层：`world_size==1` 直接返回本地单段拓扑（不碰 socket、不要求 `MASTER_HOST`）；`world_size>1` worker 上报 master、master 收齐后广播（复用 decode 集群 ControlChannel）。
- dispatch：一个 chunk 命中单个 decode 节点（对称 PP，退化为现状）vs 命中多个 decode 节点（按节点边界二维拆分子区间）。
- placement 的 nextn/MTP 层：末段 PP 节点持有（`nextn_lo/nextn_hi` 有效，接在主层之后），非末段无（`nextn_lo>nextn_hi`）。
- prefill PP>1：请求进入 stage0(master)，hidden state 沿现有 PP 数据通道下传 + `ScheduleOutput` 携带拓扑；worker 的 KV-done 经 prefill ControlChannel 回流 entry。
- 失败路径：某 stage KV-done 失败 → entry 聚合判失败 → `kFailed`。
- 阶段差异：阶段 A `stages` 恒为 1 段；阶段 B `stages` 为 M 段（多 decode 节点 base_va 聚合与跨段偏移切分真正发生）。

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: `DecodeTopology`/`DecodeStagePlacement` wire round-trip（含多段 stages、含/不含 nextn 四元组）
  expect: msgpack 序列化→反序列化字段一致
  covers: §D wire 替换、§E 唯一寻址公式所需字段
  check_type: unit
- id: T02
  scenario: dispatcher 二维拆分用合成 M=3 decode 拓扑（chunk 跨多个 decode 节点边界）
  expect: 每子区间 src_off/dst_off/len 与唯一公式一致，无越界/错位
  covers: §E 唯一寻址公式、§F 多节点二维拆分
  check_type: unit
- id: T03
  scenario: `SynchronizeDecodeTopology` 在 world_size==1 传输层短路
  expect: 返回单段本地拓扑，不发起 socket、不要求 MASTER_HOST
  covers: §F world_size==1 分支
  check_type: unit
- id: T04
  scenario: PP=1 回归（routing / epoch / split-fuse / barrier 现有用例）
  expect: 行为与改造前一致
  covers: §E PP=1 不变量
  check_type: unit
- id: T05
  scenario: 非对称路径 prefill PP=N × decode PP=1，worker KV-done 经 ControlChannel 回流 entry
  expect: entry 收齐 pp_world_size 份 KV-done 后只发一条 PrefillComplete
  covers: §E 单条完成 / §F worker→entry 回流
  check_type: sandbox
- id: T06
  scenario: 某 prefill stage 的 KV-done 失败
  expect: entry 聚合后向 decode 发 kFailed
  covers: §E 失败即 kFailed / §F 失败路径
  check_type: unit
- id: T07
  scenario: （阶段 B）prefill PP=2 × decode PP=3 偏移切分 + ControlChannel world_size=2 round-trip
  expect: 各段层区间/base_va/block_size 正确，跨段偏移不重叠不遗漏
  covers: §F 多段 dispatch、§H decode block id 跨段一致
  check_type: sandbox
- id: T08
  scenario: （阶段 B）decode 分布式 PP 的 block id 跨段一致性校验
  expect: 跨段 block id 一致；不一致时按约束报错（否则退化为 per-stage id 列表）
  covers: §E kv_block_ids 跨节点一致
  check_type: sandbox

### H. 资源/硬件约束（resource_constraints）
- 每层等宽 KV：MHA/GQA/MLA 满足；DSA/SWA 等异构层不满足（`block_size/num_layers` 本身即近似），异构层模型不在本设计范围。
- prefill/decode 两端 KV 元素布局一致（dtype/heads/head_dim/block_tokens 相同）——裸字节 RDMA 直写的既有约束。
- decode PP>1 时 `kv_block_ids` 跨段一致（阶段 B 验证）。
- ControlChannel 新增一个 barrier 回流消息类型；standalone 无 `distributed_control_coordinator_`，world_size==1 不走 ControlChannel。

### I. 回退方案（rollback）
无运行时开关：wire 直接替换、无双路径，prefill/decode 必须同版本部署。回退＝整体回滚本特性 commit（prefill 与 decode 一起回滚到旧版本）。混部新旧版本会因 msgpack 字段变更解析失败，故部署与回退均需成对进行。风险由「阶段 A 先落地并回归 → 阶段 B 增量」+ 完整 PP=1 回归测试控制。

### J. 风险备注（risk_notes）
- wire 协同升级风险：prefill 与 decode 版本不一致时 `PrefillRequest` 解析失败（`DecodeTopology` 字段变更），线上必须同步部署；灰度期若混部旧版本将直接不可用。
- 完成聚合改为跨节点回流：新增的 ControlChannel barrier 回流消息若丢失/乱序，会导致请求永不完成或误判失败——需要超时/失败兜底（当前设计未定，见 §K）。
- `element_size` 跨节点不一致（配置错误）会静默写错内存位置，必须靠上报交叉校验拦截，否则难以定位。
- decode PP>1 时若 `kv_block_ids` 跨段不一致，唯一寻址公式失效——阶段 B 必须验证，否则退化为 per-stage id 列表方案。

### K. 需要人确认的点（待确认清单，沿用 wx 三级标记）
- [x] [BLOCK] §6.2 完成集约：worker barrier 经 prefill ControlChannel 回流 entry、entry 收齐后只发一条 PrefillComplete、decode 侧不变 —— **已确认采纳**（2026-08-24）。
- [x] [BLOCK] §4.2 拓扑聚合 helper 在 distributed 模式下复用 decode 集群 ControlChannel，world_size==1 传输层短路 —— **已确认**（2026-08-24）。
- [x] [BLOCK] §3 wire 直接替换 `decode_targets`、prefill/decode 协同升级、不保留双路径 —— **已确认**（2026-08-24）。
- [x] [?] ControlChannel barrier 回流消息的超时/失败兜底策略（丢失/乱序/节点掉线）→ 阶段 A 回流用 oneway（同 sampling output，无 ack/重试）；entry 侧对每 req_id 设等待超时（镜像 `PdV2KvBarrier::per_req_timeout`=30s），超时→向 decode 发 kFailed 并清理 alive 表（需 ai-go 落 entry 超时清理线程）。（由 change-plan 查实，见 §G/§B-A5）
- [x] [?] `element_size` 跨节点交叉校验的失败处理方式 → dispatch 前交叉校验 `topology.element_size` vs prefill 本地推导；阶段 B 在 all-gather master 聚合时校验各段一致；不一致 → 判该请求失败（kFailed）+ 错误日志，不静默写内存。（由 change-plan 查实，见 §B-A4/§G/T09）
- [x] [AUTO?] prefill/decode attn-TP 不对齐的 slice/replicate → 确认保持现状 TBD，不在本需求范围（N/A）。（由 change-plan 查实）
- [x] [BLOCK] rebase 到 `aea19294`（含上游 MR !2036）后，DSv4 的「D 节点是否复用 prefix cache」如何取舍 → **采纳上游的「D 节点自查 prefix cache」**：删除 `pd_v2_decode_hook.cpp` 的 DSv4 强制清零，Decode 上报真实 `cached_block_count / decode_prefix_cache_offset / swa_cached_block_count`，跳过共享前缀块的保护由 dispatcher 承担（FA `i=cached` 起写、SWA `d_begin` 跳头部、FA 索引配对）。不选「恢复 `no_prefix_reuse_for_pd_decode` 短路」，因为那等于单方面关掉刚合入的上游能力且每次 rebase 必再冲突。**代价已记账**：旧的 `KLLM_PD_KVCHK` 字节相等证据（在 D 关 prefix cache 下取得）失效，须用 SWA 模型重跑 `pd-pp2-test`；新增 `missing>0 → any_failed` 的显式失败面。（用户 2026-09-14 定夺，见 `1-change-plan.md §A 第五条主线 / §B-A9-2 / §G`）
- [x] [BLOCK] 本需求（PP）与 prefix cache 实现的边界在哪里 → **PP 功能严格基于 master 的 prefix cache 实现，理论上不干涉、不改变任何 prefix cache 逻辑；rebase 出现 prefix cache 相关冲突一律按 master 的实现方案。**（用户 2026-09-14 追加，优先级高于其余条目。）直接后果：分支上唯一的 prefix cache 侵入——`global_cache_query_hook.h` 构造函数第 5 形参 `state_slot_usable_capacity` 及其 in-flight 准入 clamp、`global_cache_query_hook_test.cpp` 的 `QueryHookSlotClampTest`（+77 行）、`inference_engine.cpp` 的 5 实参调用——**整体撤回 master**（判据 `git diff aea19294 HEAD -- csrc/batch_scheduler/` 为空），而非按 review F-3 的建议把 clamp 补回 `.cpp`。该 clamp 想守的"state slot 池容量 < in-flight cap 的过量准入"是 master 既有、非 PP 的问题（且仅在 `max_pp_batch_num==1` 时成立，PP 本体 world_size≥2 时 clamp 本就是 no-op），**另立基线为 master 的独立 spec/MR**。（用户在"严格回 master / 保留守卫"二选中选择"严格回 master，守卫另立议题"，见 `1-change-plan.md §A 范围红线 / §B-A9-1 / §C / §E T12 / §F / §G`；同步写入 `0-context-snapshot.md §D` 首条。）
- [x] [BLOCK] dispatcher 的 `swa_block_ptrs` fail-safe 清空该静默丢弃还是显式失败 → **置 `any_failed`、请求显式失败**（在层区间 gate 通过之后判定，避免误判"本 stage 本就不该收 SWA"的合法情形）。此项与 master 行为分叉，`SwaPtrMismatchDropsSwaKeepsFa` 必须改写为断言失败。理由：静默丢弃的表现是输出乱码而日志全绿，正是 `0-context-snapshot.md §D` 点名禁止的形态。（用户 2026-09-14 定夺，见 `1-change-plan.md §B-A9-6 / §E T14`）
