## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5（ai_docs/code_wiki）
- 关键结论数：9；待确认缺口数：2
- 最近一次更新阶段：design（revision 4，2026-09-14 `/ai-design --redo` 追加 rebase 对账调研 + §D 首条「PP 不得干涉 prefix cache」范围红线）

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/9.1. Prefill与Decode分离.md` — 相关原因：PD V2 主链路 — 结论摘要：现有 KV 直写按 attn-TP×attn-DP 组装 target_server_name，未含 PP。
- `ai_docs/code_wiki/9. PD分离与全局缓存.md` — 相关原因：PD 分离总览 — 结论摘要：prefill 写、decode 读的整体链路与 barrier/完成语义背景。
- `ai_docs/code_wiki/7.1. 集群建簇与通道.md` — 相关原因：ControlChannel/建簇 — 结论摘要：master/worker 上报-广播模式（如 SynchronizeEPCommunicationConfig）可复用做拓扑 all-gather。
- `ai_docs/code_wiki/7.2. 四类并行策略.md` — 相关原因：PP/TP/DP 语义 — 结论摘要：本仓 PP 每节点持连续层区间 [lower,upper]，KV pool 只含本节点层，attn 上报层号为 node-local。
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md` — 相关原因：block/element 布局 — 结论摘要：block_size 与层数相关，element_size=block_size/num_layers 是每层每块字节数（等宽层假设）。

### 代码调研结果摘要 [design 补充]
- `csrc/pd_v2/prefill/pd_v2_kv_barrier.cpp` L134 + `csrc/endpoints/pd_v2/pd_v2_prefill_completion.cpp` L26-70 — 完成/barrier **不走 ControlChannel**，是 executor→engine IPC(`IPC_FUNC_PD_V2_BARRIER_DONE`)，entry 按 req_id 对 `expected_barrier_reports=num_decode_targets` 计数；PP worker 独立进程，barrier 到不了 entry → 必须新增 worker→entry KV-done 回流（prefill ControlChannel）。
- `csrc/ipc/functions/create_block_manager.cpp` L142-148 注册 `num_layer+num_nextn`，而 `csrc/executor/inference_executor.cpp` L401/405 给 tracker/dispatcher 传 `num_layer`——两者口径不一致，PP 下都要改 node_layer_num。
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp` L251-256 `target_offset` 用的是 **prefill 本地 block_size**（对称时才对）；非对称 PP 必须改用 decode stage 的 block_size_d + 全局 element_size + (L-lo_d)。
- `csrc/runtime/schedule_output.cpp` L425-436/L584-595 序列化 **漏了** `cached_block_count/decode_prefix_cache_offset`（wire/Lite 有、IPC 丢）——新拓扑要补齐。
- `csrc/configure/schedule_config_parser.h` `PipelineConfig` 有 `lower/upper_layer_idx`、`lower/upper_nextn_layer_idx`、`world_size`、`node_rank`、`ComputeLocalLayerIdx`——node_layer_num 的唯一来源。
- `csrc/distributed/control_channel.cpp` `SynchronizeEPCommunicationConfig`(L884-965)/sampling output 回流(L167-185) 是可复用的 gather-broadcast/worker→master 范式；ControlChannel 建于 `!IsStandalone()||!IsExpertParallelStandalone()`。
- `csrc/pd_v2/decode/peer_selector.cpp` L104-127 `Select` 只用 healthy 位轮询，`free_kv_blocks` 存而不用；命名割裂：`Request::pd_v2_decode_peer_addr` vs wire `decode_engine_inference_addr`。

### rebase 对账调研结果 [design 补充 · 2026-09-14 `--redo`]
调研范围：`4-reviews/20260914-1055-verify_informed.md` 的 F-2..F-9 / SR-1 / SR-2 逐条在当前工作树核实（base `aea19294` → HEAD `cb3a322a`）。

- **上游 `dfa20f57`（MR !2036）做了两件事，本分支只吸收了一件**：(i) SWA FA-全局索引配对（已吸收，见下）；(ii) 删除 D 侧 `no_prefix_reuse_for_pd_decode` 短路 + 删除 `ModelUsesDsv4Attention()`（只吸收一半）。后者导致当前 HEAD **两处硬编译错误 + 一处语义自相矛盾**，是本轮 `--redo` 的直接起因。
- `csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook.cpp:17-26` — 定义为 master 的 **4 形参**，`.h:38-39` 保留本需求 **5 形参**声明（`size_t state_slot_usable_capacity = 0`）→ `no declaration matches`。调用侧 `csrc/engine/inference_engine.cpp:534-536` 与 `global_cache_query_hook_test.cpp:531/535` 均已按 5 实参写好。**处置＝把声明/测试/调用点一并撤回 master（不是把 clamp 补回 `.cpp`）**，依据下文 §D 的 prefix cache 范围红线；`5fedd278` 里的 clamp 与 `no_prefix_reuse_for_pd_decode` 短路（L134-157）**都不带回**。撤回闭合判据：`git diff aea19294 HEAD -- csrc/batch_scheduler/` 为空。
- 分叉审计（`git diff aea19294 HEAD -- csrc/`，58 个生产文件）：prefix cache 侧的侵入**只有** `global_cache_query_hook.h` 的第 5 形参 + 两段注释（`.cpp` 已逐字等于 master，test 多 77 行 `QueryHookSlotClampTest`）。cache 邻域另 3 个文件核对后确认非 prefix cache 逻辑：`create_block_manager.cpp` = `ComputeNodeLayerNum` 口径统一（PP 本体）、`gdn_block_layout.h` = state slot 池口径 + clang-format、`event_driven_schedule_processor.cpp` = `decode_targets → decode_topology` 改名。
- `csrc/pd_v2/public/pd_v2_model_traits.h` — 当前只剩 `SwaWindowBlockNum()`；`ModelUsesDsv4Attention()`（`5fedd278:21-24`，判据 `mc && mc->dsv4_attn != nullptr`）已被上游删除。全仓 `grep` 结果：**零处定义、唯一调用点 `csrc/pd_v2/decode/pd_v2_decode_hook.cpp:252`** → 第二处硬编译错误（review 未报）。该 hook 仍需保留 `pd_v2_model_traits.h` 的 include（`:209` 用 `SwaWindowBlockNum()`）。
- `csrc/pd_v2/decode/pd_v2_decode_hook.cpp:246-255` — DSv4 强制清零（`decode_prefix_cache_offset=0 / cached_block_count=0`）所依赖的前提已随上游删除而消失 → Decode 照常前缀匹配、持有 `is_shareable` 共享块却上报 cached=0 → dispatcher FA（`pd_v2_kv_dispatcher.cpp:671` `i=cached` 起）与 SWA（`:456-458` `d_begin`）从 0 起写 → RDMA 整块覆写在飞请求的共享 KV/滑窗块（乱码而日志全绿）。
- `csrc/pd_v2/decode/pd_v2_decode_hook_test.cpp:529-551 SubmitDsv4ReportsPrefixHintsAsIs` — 注释明写「历史上的强制归零已被移除」，断言 DSv4 下 `cached_block_count==1 / swa_cached_block_count==1 / decode_prefix_cache_offset==16` → **测试已站在"取消清零"一侧，与生产代码直接对立**（本轮新发现）。故"删清零"同时闭合两个编译错误 + 正确性缺陷 + 测试矛盾，且不需改测试。
- SWA FA-索引配对（SR-1 的缺记内容，机制来自上游、本分支投影到 topology 级）链路 8 跳：`pd_v2_decode_hook.cpp:209-224`（按 W=`SwaWindowBlockNum()` 尾部裁剪，**必须早于** `swa_cached_block_count` 统计）→ `:305-313`（`size_t→uint32_t` + 同长 `KLLM_CHECK_WITH_INFO`）→ `mooncake_engine_connector_decode.cpp:215`（Lite→wire）→ `:757`（Lite→`PrefillStagePayload`）→ `mooncake_engine_connector_prefill.cpp:88-95,158`（长度守卫，不一致 → `stage_err=1` → `kFailed`）→ `pd_v2_prefill_endpoint.cpp:132` → `schedule_output.cpp:457/650`（IPC 序列化位置严格对称）→ `pd_v2_kv_dispatcher.cpp:447-512`（`d_begin=min(swa_cached,d_n)`、`d_want=min(d_n-d_begin,W)`、`di=d_n-1-k` 从尾部取、`unordered_map<FA索引→P侧下标>` 配对，`missing>0 → any_failed`）。逐行核对：无越界、无下标错位（D 侧数组按 FA 索引升序、命中前缀必为连续头段，从尾部取天然跳过头部 `d_begin` 个）。
- SR-2 的事实：`swa_kv_block_ids` / `swa_block_idx_offsets` **不在** wire `DecodeTopology::MSGPACK_DEFINE_MAP`（`prefill_request_wire.h:128-129`，注释「may be long → keep off the 64 KB notify body」），只在 `DecodeTopologyLite` 与 `PrefillStagePayload` 上 → §D 原「wire 与 Lite 字段一致」表述过强，已按下方修订。
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:205-215` — 注释仍称「D 关 prefix cache 全量分配」（失效）；同处 `plan.swa_block_ptrs.clear(); // fail-safe` 之后被 `:447` 的 `!empty()` gate 挡住 → 不计 `missing`、不置 `any_failed`、`has_state_to_send`(`:592`) 亦为 false → 静默丢弃（F-7）。
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.cpp:502-506` — `missing>0` 的 ERROR 只有 `missing/wrote/p_swa/d_swa/d_want`；`swa_cached`、`W`、`p_offsets(...)`、`d_offsets(...)` 与处置提示只在紧随的 `KLLM_LOG_DEBUG`(`:507-512`)，现网 DEBUG 通常关闭（F-6）。master 同位置（`aea19294` 该文件 L415-421）字段齐全，可对照补齐。
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_topology_test.cpp` — 仅 2 例（`ChunkCrossingThreeStagesSplitsWithoutOverlap` / `ElementSizeMismatchFailsClosed`），**全文零 SWA/state 断言** → F-2 的层区间 gate 行为至今无单测覆盖。
- `csrc/executor/inflight_resource.cpp:53-63` — `WarnPlainCompressorAlloc` 门限 `n<=8 || n%1000==0`，第 9..999 次完全静默（F-9）。
- 符号存在性扫描：除上述两个符号外，13 个冲突消解文件引用的其它符号在 HEAD 均可解析 → 编译破面**看起来**限于这两处，但仍必须全量编译证伪（rev6 的 `compile=pass` 那次增量 make 的 `Building/Linking` 计数为 0，对 HEAD 无效）。

## B. 关键结论（供 go 编码遵守）【必填】
- PP 逻辑一律收敛到「全局层 L → placement」唯一寻址公式：`base_va[d][r] + blk*block_size_d + (L-lo_d)*element_size`；不要再散落 device_id 拼接逻辑。
- `element_size` 是全局常量（各 PP 节点一致），随节点变化的只有 `block_size_d = element_size * node_layer_num_d`；KV pool 注册与 dispatcher 统一改用 `node_layer_num`（主层+本节点 nextn），不要再用全模型 `num_layer`。
- 拓扑聚合、请求构造走同一调用点（始终 `SynchronizeDecodeTopology`），不写 `if(pp==1)` 业务分叉；world_size==1 的短路只在传输层。
- 完成聚合按 `req_id`（禁用 `epoch_id`，后者跨节点本地自增不一致）；worker KV-done 经 prefill ControlChannel 回流 entry，decode 侧完成逻辑保持不变。
- wire 直接替换 `decode_targets`→`DecodeTopology`，不保留双路径；prefill/decode 必须同版本部署。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- ControlChannel barrier 回流消息的超时/失败兜底 — [design 已定方向] entry 侧对每 req_id 设等待超时（镜像 `PdV2KvBarrier::per_req_timeout`=30s），超时→向 decode 发 kFailed 并清理 alive；回流消息阶段 A 用 oneway（同 sampling output），无 ack/重试 — 影响：丢包/掉线靠 entry 超时兜底，需 ai-go 落清理线程。
- decode PP>1 时 `kv_block_ids` 跨段一致性 — 假设：`device_block_num` 全节点相同即块号一致 — 影响：不成立则唯一寻址公式失效，需退化 per-stage id 列表（阶段 B 验证）。
- [已解决] `element_size` 跨节点一致性校验点 → dispatch 前交叉校验(topology.element_size vs 本地推导)；阶段 B all-gather master 聚合时校验各段一致，不一致判失败（不静默）。

## D. 供 review 核对的约束清单【必填】
- **【范围红线，优先级高于本清单其余各条】PP 不得干涉 prefix cache**（用户 2026-09-14 定夺）：PP 功能严格基于 master 的 prefix cache 实现，理论上不改动任何 prefix cache 逻辑。两条硬规则——① rebase 出现 prefix cache / global cache 相关冲突，**一律按 master 的实现方案**，不保留分支侧的分叉前提；② 不得把非 PP 的诉求（准入上限、slot 池口径等）注入 prefix cache 代码，此类问题另立**基线为 master 的独立 spec/MR**。review 判据：`git diff <base> HEAD -- csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook.*` 应为空；`git diff <base> HEAD -- 'csrc/cache_manager/prefix_cache*' 'csrc/cache_manager/*cache_manager*'` 为空（prefix cache 路径无本需求改动）；`cache_layout/` 下仅允许 degraded-slot 容量对齐（`GetStateSlotPoolCapacity`）类改动，且必须与 `CompressorSlotResource::Init` 使用同一 helper。已知的一处历史侵入（`global_cache_query_hook.h` 构造函数第 5 形参 `state_slot_usable_capacity` + clamp 注释 + `QueryHookSlotClampTest`）按此规则**撤回**，其保护意图转为独立议题（见 `1-change-plan.md §B-A9-1 / §G`）。
- PP=1 / standalone(world_size==1) 行为与现状一致（routing/epoch/split-fuse/barrier 回归通过）。
- 任一 KV 写地址均由唯一寻址公式推导（dst=base_va[d][r]+blk*block_size_d+(L-lo_d)*element_size），dispatch 用 decode stage 的 block_size_d + topology 全局 element_size，无残留"prefill 本地 block_size"或全模型 num_layers 作偏移基准。
- node_layer_num 三处同源：RegisterKvPool / PdV2LayerEventTracker::Initialize / PdV2KvDispatcher::Deps.num_layers 一致。
- decode 侧每请求只收到一条 PrefillComplete；worker 不得直接 SendPrefillComplete（按 node_rank 分流）；任一节点 KV-done 失败即 kFailed。
- 完成聚合按 req_id、entry expected=prefill_pp_world_size；entry 对缺失 worker KV-done 有超时兜底(→kFailed)。
- ScheduleOutput 序列化 DecodeTopology 补齐 cached_block_count/decode_prefix_cache_offset；Serialize/Deserialize 字段顺序严格对称。
- element_size dispatch 前交叉校验，不一致判失败不静默。
- wire 无 `decode_targets` 双路径残留；wire `DecodeTopology` 与 `DecodeTopologyLite` 的**标量/拓扑字段**一致（`ToLite()`/`FromLite()` 两侧逐字段对称）；**长数组（`kv_block_ids` / `swa_kv_block_ids` / `swa_block_idx_offsets`）刻意不进 wire header**（避免撑爆 64 KB notify body），走 `PrefillStagePayload` 由 endpoint 折叠回 Lite，且必须成组同长（2026-09-14 修订：原表述「wire 与 Lite 字段一致」过强，来源 `4-reviews/20260914-1055` SR-2）。PeerHealth `pp_*` 末尾追加、旧版本填 0 退化 PP=1。
- **SWA 写入按 FA 全局索引配对**（2026-09-14 补，来源 SR-1；机制来自上游 MR !2036，本需求投影到 topology 级）：`swa_kv_block_ids` 与 `swa_block_idx_offsets` 必须成组同长同序；Prefill 侧建「FA 索引 → P 侧下标」映射按索引相等配对，**禁止**按数组下标 / 尾部对齐；Decode 侧按 `SwaWindowBlockNum()` 的尾部裁剪必须**早于** `swa_cached_block_count` 统计；配对不上（`missing>0`）→ `any_failed`，且 ERROR 行必须带 `swa_cached / W / p_offsets / d_offsets`（现网 DEBUG 关闭时这是唯一可见证据）。
- **P/D 两端各自复用 prefix cache**（2026-09-14 定夺，来源 F-4；采纳上游「D 节点自查 prefix cache」）：Decode 上报**真实**的 `cached_block_count / decode_prefix_cache_offset / swa_cached_block_count`，**禁止**为 DSv4 强制清零；跳过共享前缀块的保护由 dispatcher 承担（FA `i=cached` 起写、SWA `d_begin=min(swa_cached,d_n)` 跳头部）。该约束使「P/D 必须同版本成对部署」从 msgpack 兼容问题升级为**正确性**问题：旧 Prefill（按 cached=0 全量写）配新 Decode 会直接覆写共享 KV。
- **dispatcher 的 SWA/state 路径禁止任何静默丢弃**（2026-09-14 定夺，来源 F-7）：`swa_block_ptrs` 与 `swa_kv_cache_block_idx_offsets` 长度不一致的 fail-safe 清空，不得停在"清空后被 `!empty()` gate 挡住"——必须在**层区间 gate 通过之后**（即本 stage 确实该收 SWA）置 `any_failed` 让请求显式失败。`emit_swa_c128` 现有三条 `any_failed` 触发源（层区间不匹配 / `missing>0` / 指针数组长度不匹配）的日志文案必须可区分。
- **SWA / compressor 状态传输要求 P/D 两侧 PP 层切分逐字一致**（2026-09-09 补，随 `b3bef315` 的 compressor 跨 stage 传输引入；来源：`1-change-plan.md §B-A8`）。主 KV 走上面的唯一寻址公式，天然支持非对称 PP（prefill PP=N × decode PP=M）；SWA block 的 stride 由该节点承载的层数决定、compressor 状态按 slot 寻址且按本节点层布局排布，因此 prefill 节点的 `[pf_lower, pf_upper]` 必须与某个 decode stage 的 `[layer_lo, layer_hi]` **完全相等**才能写入。不相等时 `pd_v2_kv_dispatcher.cpp` `emit_swa_c128` 必须 `KLLM_LOG_ERROR` + 置 `any_failed`（→ barrier `dispatch_failed=true`，请求显式失败），**禁止静默 `continue` 丢弃**——静默丢弃的表现是输出乱码而日志全绿。
- **compressor slot 跨 stage 不变量**（同上）：所有携带 compressor pool 的 PP stage，其 `CompressorSlotResource` free-set 必须逐位相同；chief（entry decode 节点 rank0）是唯一分配者，其余 stage 一律 `AllocWithSlot` 领养同一个 K。该不变量跨节点无法被单点强制（远端在 schedule_output 到达前不知道 K），故要求：破坏时必须发声（`AdoptConflictCount()` + ERROR/WARNING）且不得抛异常穿透 preprocess 线程（`model_runner.cpp` 无 try/catch）。
