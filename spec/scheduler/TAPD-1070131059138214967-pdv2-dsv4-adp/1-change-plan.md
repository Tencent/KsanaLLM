---
spec_version: "1"
spec_type: change-plan
id: "1070131059138214967"
status: designing
subdomain: scheduler
cross_subdomains: [cache_manager, distributed, models]
complexity: XL
work_type: feature
---

# 变更方案 — PDv2 支持 DeepSeek-v4 开启 ADP

## A. 问题分析与方案总述【必填】

### A.1 目标

在 EDS 的 `PDv2 + DeepSeek-v4` 路径中，解除当前 `d_attn_tp > p_attn_tp` 的拒绝限制，使 Prefill、Decode 两侧可独立配置合法 `attn_data_para_size`，并在 `P=D`、`P>D`、`P<D` 三类拓扑下正确传输 FA、SWA、c128、c4、c4-indexer。

### A.2 核心判断

1. **本需求采用整资源复制/扇出，不做 block 内字节切片。** DeepSeek-v4 的主 KV/SWA block layout 按 MLA latent、indexer、layer 和 token 组织，block 大小不随 attention TP rank 拆 head；三类 compressor state 的 shape/slot stride 同样不按 attention TP rank切分。因此同一 Prefill attention-TP 组内各 rank 持有可供任一 Decode attention-TP rank 使用的完整本地副本。
2. **源归属与目标寻址解耦。** Decode 目标仍由 `decode_attn_dp_group_id * d_attn_tp + d_rank` 定位；Prefill 源必须先限定到 EDS 为该请求分配的 `req->attn_dp_group_id`，再取组内 rank。参与传输的 Prefill global rank 为 `req->attn_dp_group_id * p_attn_tp + source_rank_in_group`，不可复用 Decode DP group 或 Decode physical device id。
3. **确定性映射采用组内轮转所有权。** 对 Decode 组内目标 rank `d_rank`，唯一源组内 rank为 `source_rank_in_group = d_rank % p_attn_tp`。因此：
   - `p_attn_tp == d_attn_tp`：一对一；
   - `p_attn_tp > d_attn_tp`：前 `d_attn_tp` 个 P rank 各负责一个目标，其余 P rank不参与；
   - `p_attn_tp < d_attn_tp`：每个 P rank 向一个或多个 D rank 扇出完整 block/slot。
4. **barrier 数量按参与源 rank 计算。** 每个参与源 rank在其全部目标写入完成后只上报一次，期望上报数为 `min(p_attn_tp, d_attn_tp)`，而不是 Decode target 数；单个源对任一目标的提交/映射失败均聚合为该请求失败。
5. **协议不新增 Prefill topology 字段。** Decode target 列表已经完整携带 `d_rank`、目标地址和资源元数据；Prefill endpoint/dispatcher 从本地配置取得 `p_attn_tp`，可确定性重建映射。避免 wire schema 和滚动升级成本。
6. **实现按资源能力抽象，不按模型类型分支。** FA-only 请求沿用既有 direct-rank 逻辑；请求携带 SWA block 或任一 slot-addressed compressor-state target 时，启用组内 replica owner/fan-out。DSV4 是当前主要使用者，未来其他模型可直接复用；PDv1、非 EDS 不改。

### A.3 映射不变量

对一个请求的 Decode target 集合 `T={0..d_attn_tp-1}`：

- 每个合法 `d_rank` 必须恰好出现一次，且 `target_device_id = decode_dp_group * d_attn_tp + d_rank` 唯一；
- `owner_in_group(d_rank)=d_rank % p_attn_tp`，`owner_global=req->attn_dp_group_id * p_attn_tp + owner_in_group`，所有 owner 覆盖数为 `min(p_attn_tp,d_attn_tp)`；
- 只有 `rank / p_attn_tp == req->attn_dp_group_id` 的 P rank可建计划；一个 P rank的计划可含多个目标，但一个目标只由一个 P rank写入；
- FA/SWA 对每个目标复制完整目标所需 block，三类 state 对每个目标复制完整 slot；不得把 FA 的 block 索引算法套到 state slot；
- Decode prefix 已命中的共享 FA/SWA block不覆写；没有实际写入时，参与源 rank仍完成 barrier；
- 任何目标缺失、重复、rank 越界、block 数/offset 不匹配、源/目标尺寸不相等均标记请求失败，禁止 `min(src,dst)` 截断后继续解码。

## B. 代码定位【必填】

### B.1 `csrc/endpoints/pd_v2/pd_v2_prefill_endpoint.{h,cpp}`

**修改符号：** `PdV2PrefillEndpoint::Deps`、`PdV2PrefillEndpoint::OnIncoming`，增加纯 topology/资源校验 helper。

- 不注入或判断 `use_dsv4_attn`；endpoint 从 target 中实际存在的 SWA block和 compressor-state base/stride/slot判断辅助资源需求。
- 有 SWA/state需求的请求允许 `D>P` 并采用 replica active-source计数；FA-only请求维持既有 direct-rank及 `D<=P` 约束。
- 在构造 `Request` 前统一校验 target topology：
  - `prefill_attn_tp > 0`、`num_decode_targets > 0`；
  - `decode_attn_tp_rank_in_group` 在 `[0,num_decode_targets)`，无重复、无缺失；
  - 每个 target 的必需资源地址、block 元数据和 slot/stride组合合法；未启用资源允许整组为空，半配置视为错误。
- 有 SWA/state需求的请求将 `expected_barrier_reports` 设为 `min(prefill_attn_tp, num_decode_targets)`；FA-only请求保留既有 target数，避免改变已有 PDv2 行为。
- 校验失败时沿用 `SendPrefillComplete(..., kFailed, ...)` 快速失败，并记录 `req_id`、P/D attention TP、resource、source/target rank及错误类型。
- 在注释中明确 barrier report 的单位是“参与传输的 Prefill rank”，不是 target 数。

### B.2 `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.{h,cpp}`

**修改符号：** `PdV2KvDispatcher::Deps`、`ReqDispatchPlan`、`PdV2KvDispatcher::BuildDispatchPlans`、`PdV2KvDispatcher::DispatchChunkEnd`，新增纯函数式 routing/validation helper。

- 将 `ReqDispatchPlan::picked` 单目标结构改为当前源 rank拥有的目标集合；源侧 `block_ptrs`、`swa_block_ptrs` 和各类 state指针只解析一次并由多个目标复用。
- `needs_swa_transfer` 由 target SWA block列表判断；`needs_state_transfer` 由 target state base/stride/slot判断。任一成立时先校验 `source_dp_group == req->attn_dp_group_id`，再按 `d_rank % p_attn_tp == source_rank_in_group`选择 targets；FA-only继续比较 `target_device_id == rank`。
- 目标 server/device寻址仍使用 D 侧公式；`target_server_name` 应按每个 target/device 解析并存入 per-target 子计划，不能假设 fan-out 目标均同 server。
- FA-only 保留现有 direct-rank分支；SWA和 compressor state是否传输分别由各自资源字段决定，不得以 SWA存在推导 state存在，也不得以 `inflight_resource_mgr != nullptr` 推导请求需要 state。
- 将 FA 逐层写入循环提升为“源请求 → 所属 targets → blocks”：
  - 每个 target独立应用 `cached_block_count`；
  - source block 数必须覆盖 target block 数，指针非空；
  - 每层 chunk offset保持既有逻辑；
  - 任一 target batch提交失败调用 `MarkDispatchFailed(req_id)`，其余已提交 batch仍由同一 request barrier drain。
- 将 final-layer SWA/state 发射逻辑改为 per-target：
  - SWA 继续按 FA 全局 offset map 精确配对，并逐 target跳过 `swa_cached_block_count`；紧凑 `swa_kv_block_ids` 仍只按数组位置访问；
  - c128/c4/c4-indexer 逐 target做整 slot复制；要求本地长度与目标 stride **严格相等**，替换当前 `std::min(src_len, stride)` 静默截断；
  - 任一启用资源的目标 base/slot/stride缺失或不一致均失败，不静默 skip。
- 每个参与源 rank只在最终层调用一次 `WaitAndNotify(req_id, dispatch_failed)`；即使其所有 target均 full-prefix-hit 或资源为空也必须调用。没有目标所有权的 P rank不建计划、不登记 pending、不上报 barrier。
- 保留 epoch 级 plan缓存与 `OnEpochEnd` 清理；计划中引用 target时确保 `Request` 生命周期覆盖整个 epoch，必要时存值而非裸指针。

### B.3 `csrc/pd_v2/public/pd_v2_types.h` 与 `csrc/utils/request.h`

**修改符号：** `DecodeTargetLite` / `Request` 中 PDv2运行态字段（仅在确有需要时）。

- 优先不改变 wire/public target schema；将 P topology和 source owner作为 dispatcher可推导状态。
- 若 endpoint 校验结果需要跨调度阶段传递，只增加 request-local 的 `pd_v2_is_dsv4` 或已验证 topology 标志，不向 wire添加重复字段。
- 不在 `DecodeTargetLite` 中缓存 source rank，避免把 P 侧拓扑固化进 D 侧协议对象。

### B.4 `csrc/pd_v2/wire/prefill_request_wire.h` 与 Decode 构包链

**默认不改生产协议；补充回归测试。**

- 证明 `DecodeTarget[]` 数量等于 `d_attn_tp`，`decode_attn_tp_rank_in_group` 可唯一标识目标，且每个 target已有 FA/SWA/state完整目标地址。
- 不新增 per-target server 字段：同一请求的目标均属于 `decode_engine_inference_addr`，每个 target 的 segment 名按既有公式 `<decode_engine_inference_addr>.exec.r<target_device_id>` 独立构造。

### B.5 配置校验

**涉及：** `csrc/configure/schedule_config_parser.cpp` 及对应测试。

- 保留每侧 `tensor_parallel_size >= attn_data_parallel_size`、整除校验。
- 补齐产品约束：仅允许 `attn_data_para_size == 1` 或正偶数；错误信息包含侧别可由各进程角色日志体现。
- 不新增 P/D 跨端相等约束；跨端 target topology在 Prefill intake校验。

### B.6 观测与失败语义

- topology/plan 日志统一包含：`req_id`、`p_attn_tp`、`d_attn_tp`、`prefill_dp_group`、`decode_dp_group`、`source_rank`、`target_rank/device`、`resource`、`reason`。
- endpoint intake 在提交 Prefill EDS 前完成所有仅依赖 wire/config 的校验；`BuildDispatchPlans` 对本地 block pointer、SWA offset、state pool/slot/stride 做一次性校验。由于 dispatcher 当前返回 plan 而非 `Status`，本地校验失败必须生成“失败计划”并保证该 active source 最终调用 `WaitAndNotify(..., true)`，不能 `continue` 后丢失 barrier。
- 对 full-prefix-hit/空写请求不登记不存在的 RDMA batch，但 active source仍上报 barrier；部分 batch提交成功后再失败时保留已提交 batch供 barrier drain，最终统一返回 `kFailed`。
- 不新增“警告后跳过”的数据一致性降级路径；修正现有 SWA pointer/offset mismatch 仅清空 SWA且 barrier报成功、FA block数不足直接 `continue`、state字段不完整静默 skip等行为。

## C. 调用链影响【必填】

- `InferenceEngine::RegisterPdV2PrefillEndpoint` → `PdV2PrefillEndpoint::Deps` → `PdV2PrefillEndpoint::OnIncoming`：仅注入 Prefill 本地 `p_attn_tp`；endpoint按 target实际 SWA/state资源完成 topology校验并设置 active-source barrier数。
- `MooncakeEngineConnector::BuildPrefillRequest` → `PrefillRequest::decode_targets` / `PrefillStagePayload` → `PdV2PrefillEndpoint::OnIncoming`：Decode 继续按 `decode_dp_group * d_attn_tp + d_rank` 构造每个目标的 FA/SWA/state 地址；wire 与 stage payload无需新增字段。
- `ScheduleOutputParser` → `ExecutorInferRequest::pd_v2_decode_targets` → `PdV2KvDispatcher::CaptureEpochReqs` / `BuildDispatchPlans`：现有 engine→executor 序列化顺序保持不变；dispatcher 按 P 侧 DP 组和组内 owner建立一源多目标计划。
- `InferenceExecutor::SetupPdV2PrefillKvWrite` → `PdV2LayerEventTracker` → `PdV2KvDispatcher::DispatchChunkEnd`：注入 connector、barrier及通用 `inflight_resource_mgr`；后者仅在实际 state target存在时解析/hold slot，FA/SWA/state fan-out后由每个 active source rank单次进入 barrier。
- `PdV2KvBarrier::WaitAndNotify` → `IpcFuncWrapper::ReportPdV2BarrierDone` → `PdV2PrefillCompletion::OnBarrierDone`：上报单位从“一 target 一 source”明确为“每个 active Prefill source rank一次”；任一目标失败聚合为最终 `kFailed`。
- `PdV2TransferHold` / `InflightResourceManager::MarkPdV2TransferPending`：继续按请求持有 FA/SWA block与 compressor slot，覆盖一个 source提交到多个 target的全部 in-flight batch，直到 barrier drain后释放。

## D. 分阶段实施步骤

### Phase 1：抽取并验证 DSV4 topology 映射

1. 在 `pd_v2_kv_dispatcher` 附近新增无设备依赖的 routing helper，输入 `p_attn_tp` 和 target rank集合，输出每个 source rank拥有的 target列表。
2. 实现 `owner_in_group=d_rank%p_attn_tp`，并以 `req->attn_dp_group_id` 限定 Prefill source group；检查 target rank完备性、唯一性及范围。
3. 将 `pd_v2_kv_dispatcher_routing_test.cpp` 中 `p_attn_TP < d_attn_TP` 的 `TBD slice/replicate` 改为明确的 replicate/fan-out断言。
4. 先保持实际传输未切换，确保 helper覆盖三种关系和边界值。

**完成条件：** 路由矩阵测试证明每个 D target恰好一个 owner、参与 source 数等于 `min(P,D)`。

### Phase 2：改造 intake 与 barrier 计数

1. 在 `PdV2PrefillEndpoint::OnIncoming` 使用 topology validator，移除 `D>P` 拒绝。
2. DSV4 completion 的期望 barrier数改为参与 source数。
3. 覆盖 topology非法时 `kFailed`、请求不提交；覆盖 `D>P` 合法请求可进入本地 endpoint。

**完成条件：** 不再 hang；成功/失败路径收到的 barrier次数与期望严格一致。

### Phase 3：dispatcher 一源多目标 FA 传输

1. 将单 target plan改为 source plan + per-target transfer plan。
2. 有 SWA/state需求时启用 modulo replica owner；FA-only继续 direct-rank。
3. FA逐层向所属所有 targets扇出，逐目标执行 prefix skip和严格 block校验。
4. 聚合所有 batch状态后每源 rank单次 barrier。

**完成条件：** `P=D`、`P>D`、`P<D` 下 FA target覆盖完整，无重复写入，full-prefix-hit仍完成 barrier。

### Phase 4：SWA 与 compressor state 扇出

1. 将 SWA offset配对逻辑按 target执行，保留 tail-only和共享块保护。
2. 将 c128/c4/c4-indexer按 target整 slot复制，执行严格 size/base/slot校验。
3. 校验 transfer hold覆盖 fan-out的全部异步 batch，最后一个 batch完成前源 block和compressor slot不释放。

**完成条件：** 五类资源都满足三类拓扑关系，任一子资源失败使最终 completion为 `kFailed`。

### Phase 5：配置、兼容与端到端验证

1. 补齐 ADP 值域校验。
2. 跑普通模型 PDv2 ADP、DSV4 `ADP=1`、既有 EDS DSV4 ADP回归。
3. 在多卡 Mooncake/RDMA 沙箱按测试矩阵验证输出、prefix/SWA、hang和资源复用。

**完成条件：** T01～T07全部有结果；无乱码、重复、hang、跨请求状态污染和明显性能劣化。

## E. 测试要点【必填】

### E.1 单元测试文件

- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_routing_test.cpp`
  - `(P,D)=(4,4)`：一对一；
  - `(4,2)`：source 0/1参与，2/3不参与；
  - `(2,4)`：source 0→target 0/2，source 1→target 1/3；
  - `(1,4)`：单源扇出全部目标；
  - target rank缺失、重复、越界；
  - 每个 target唯一 owner，active-source 数和 barrier期望一致。
- `csrc/endpoints/pd_v2/pd_v2_prefill_endpoint_test.cpp`
  - SWA（同时携带 compressor state）的 `D>P`可准入；FA-only `D>P`仍拒绝；非法 topology提交前返回 `kFailed`；
  - 有辅助资源时 barrier期望为 `min(P,D)`；FA-only行为不变；
  - 单独启用任一 state pool合法；空写/full-prefix-hit仍可闭合 completion gate。
- `csrc/pd_v2/mooncake/pd_v2_engine_connector_fake_test.cpp`
  - 无 SWA 时不查询 state pool、不预留 compressor slot；
  - 有 SWA 时查询 c128/c4/c4-indexer，已注册的 state pool可独立填入 target。
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher_split_fuse_fake_test.cpp`
  - 一源多目标的 FA目标地址、block计数、prefix skip；
  - SWA offset精确匹配和 tail-only；
  - 三类 state每目标整 stride写入；
  - size mismatch、缺 base/slot、submit失败聚合为 barrier失败；
  - 一个 source对多个 target只发一个 barrier report。
- `csrc/configure/schedule_config_parser_test.cpp`（按实际测试文件名）
  - `1`、合法偶数通过；`0`、负数、非 1奇数、不整除失败。
- `csrc/pd_v2/wire/*test.cpp`
  - target数组 round-trip后 rank、FA/SWA/state元数据完整；确认本方案无需新增 wire字段。

### E.2 沙箱矩阵

至少选择三组合法配置，使 attention TP分别满足 `P=D`、`P>D`、`P<D`；每组覆盖：

- prefix cache关闭/开启（部分命中、全命中）；
- SWA tail-only；
- c128、c4、c4-indexer均启用；
- 短输入、跨多个 block输入、连续多请求复用slot；
- 输出与同模型非分离或 `ADP=1` 可信基线逐 token一致；
- 观察 completion/barrier 无永久等待，失败注入返回失败而非乱码。

### E.3 澄清测试点追踪

| 澄清 ID | 设计/测试覆盖 |
|---|---|
| T01 | B.5，配置 parser单测 |
| T02 | Phase 1/3，routing + FA dispatcher单测 |
| T03 | Phase 4，SWA prefix/tail-only单测 |
| T04 | Phase 4，三类 state整 slot与恢复验证 |
| T05 | B.1/B.2/B.6，非法 topology/尺寸/提交失败注入 |
| T06 | E.2 多卡 EDS + PDv2 + DSV4沙箱矩阵 |
| T07 | 普通模型、DSV4 ADP=1、既有 EDS ADP回归 |

## F. 灰度回滚

- 运行配置：P/D 两侧 `attn_data_para_size=1`。
- 代码：回退资源驱动的 replica fan-out和active-source barrier计数；FA-only direct-rank路径不受影响。
- 协议：默认不改 wire，无跨版本回退负担。

## G. 风险待办【必填】

### G.1 主要风险

1. **资源能力判定越界。** modulo fan-out仅在请求实际携带完整 SWA block或 slot-addressed state target时启用；FA-only保持 rank-sharded direct路由。若未来辅助资源也按 rank分片，必须引入显式 layout capability/slice descriptor。
2. **barrier提前或永不完成。** 期望上报数必须以 active source数 `min(p_attn_tp,d_attn_tp)` 为唯一单位；`D>P` 时每源可多目标，`P>D` 时多余 P rank不产生 plan，但请求级 hold仍由达到期望数后的 completion统一放行。
3. **跨 DP 组错写。** source group来自本地调度归属，target group来自 wire；禁止用任一侧 global rank推导另一侧归属。
4. **异构尺寸静默截断。** 当前 state使用 `min(src_len,dst_stride)`，会掩盖双端版本/模型配置不一致；本需求改为严格相等并失败。
5. **SWA 紧凑索引误用。** 必须继续通过 FA global offset建 map，不能用 offset直接下标或简单尾对齐。
6. **计划裸指针生命周期。** 一源多目标扩大引用集合，epoch缓存清理和 request所有权必须保持安全。
7. **传输放大。** `D>P` 会由源 rank扇出；这是完整副本语义下的必要成本。需观察 batch数和延迟，但本需求不设硬性能指标。

### G.2 Review 必查

- [ ] target rank是否完备、唯一且每个只写一次；
- [ ] source owner是否仅用 P topology计算，target device是否仅用 D topology计算；
- [ ] `D>P` 时每源可多目标且每源只上报一次 barrier；
- [ ] `P>D` 时多余 P rank不产生 plan，completion只等待 `min(P,D)` 个 active source；
- [ ] `P=D/P>D/P<D` 三类 topology 的生产路径均验证 expected barrier 数；
- [ ] full-prefix-hit/空写是否仍上报；
- [ ] FA/SWA/state是否分别校验，state是否禁用 `min`截断；
- [ ] SWA是否仍按 FA global offset配对并保护共享块；
- [ ] 普通模型是否未进入 DSV4 replicate分支；
- [ ] 所有失败是否阻止 Decode使用部分数据。

## Env 执行环境提示【必填】

- **编码环境：** 当前 macOS workspace，用于 C++改动、静态检查和可运行的 CPU单测。
- **编译/单测环境：** 项目标准 Linux构建容器；先编译受影响 targets，再运行 `pd_v2_kv_dispatcher*`、`pd_v2_prefill_endpoint*`、配置与 wire相关单测。
- **集成环境：** 支持 DeepSeek-v4 的多卡 Linux环境，P/D可分别设置 TP/ADP，具备 EDS、PDv2、Mooncake/RDMA和控制面服务。
- **验证顺序：** routing纯单测 → endpoint/barrier单测 → dispatcher fake connector单测 → 受影响目标编译 → 多卡沙箱矩阵。
- **环境限制：** macOS不作为 CUDA/RDMA端到端结论来源；端到端结果必须由容器/沙箱产出并记录在后续 `3-verify-report.md`。

### G.3 实施边界与待验证假设

- 已从当前代码确认 DSV4 cache/state尺寸计算未使用 attention TP切分，故方案选择整资源复制；`ai-go` 实施前需在对应 layout/state shape单测中固化该不变量。
- 默认同一请求的各 P attention-TP rank均持有内容等价的 DSV4 FA/SWA/state副本；若实现测试发现 state仅存在于部分 rank，应停止实现并回到设计阶段，引入明确的producer rank/广播方案。
- 同一请求的各 Decode target共享 `decode_engine_inference_addr`，现有 segment 命名可按各自 `target_device_id` 完整推导，不需要新增 per-target server wire字段。
- `DeepSeekV4CacheLayout`、`DeepSeekV4SwaWithTailCacheLayout`、`DeepSeekV4CompressorStateLayout` 的 size公式未使用 attention TP；但“不同 P rank写出的内容逐字节等价”仍需 GPU数值回归确认，不能只靠 shape单测证明。
