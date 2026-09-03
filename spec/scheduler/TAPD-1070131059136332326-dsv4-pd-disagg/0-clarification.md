---
spec_version: "1"
spec_type: change
id: "1070131059136332326"
status: draft
subdomain: scheduler
cross_subdomains: [distributed, models, cache_manager]
complexity: L
work_type: feature
---

> 补档说明：本需求已于 2026-07~08 在分支 `pd_support_dsv4` 实现（MR !1936，30 commits）。本文档依据 TAPD 单、开发计划（`.codebuddy/plans/deepseek-v4-pd-v2-swa-transfer_5a77599b.md`）与已落地代码事后产出，作为流程规范的追溯性澄清记录。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（PD 分离架构对 DeepSeek-V4 模型的完整支持，属新增能力）

### B. 目标（goal）

现状：KsanaLLM PD 分离（pd_v2，Prefill/Decode 节点分离部署）已支持 MLA 类模型，但 DeepSeek-V4（DSv4）引入的 SWA（滑窗注意力）KV、c128/c4/c4-indexer compressor 状态、MTP 等机制在跨节点交接时无传输与使用路径，DSv4 请求无法在 PD 分离模式下运行（hang 或 decode 乱码）。

问题点（互相独立，逐点列出）：
1. **SWA / compressor 状态无跨节点交接**：DSv4 的 c128/c4/c4-indexer 状态此前仅 c128 按 slot 传输，c4/c4-indexer 依赖 SWA block tail 区在 Decode 侧 `CopyTailToState` 用历史快照重建，并非 Prefill 结束时刻的 running/carry 状态，导致续解码精度错误。
2. **PD 模式下 MTP 请求 hang**：Decode 侧块预留计算（`GetRequestStepBlockNumber`）取整方式与 Prefill 侧不一致，Decode 恒多申请 1 块，dispatcher 对不齐，请求卡在 awaiting-prefill。
3. **开启 prefix cache 后 D 节点乱码**：SWA 滑窗 KV 的 block 内容与 token 位置解耦，Decode 命中的前缀 SWA block 布局与 Prefill 侧不一致，直接复用读到错位数据。

目标：**让 DSv4 模型在 PD 分离部署下正确完成 Prefill→Decode 的 KV/SWA/compressor 状态交接并稳定续解码**——SWA + 三份 compressor 状态（c128/c4/c4-indexer）全部按 slot/block 寻址从 Prefill RDMA 整块直传 Decode，Decode 首步直接使用直传状态；修复 MTP 块预留取整不一致；DSv4 的 pd_v2 Decode 请求禁用本地 prefix cache 复用（注册但不命中）以规避乱码。

### C. 非目标（non_goals）
- 不做 PD 间传输量优化（prefix cache 命中减少 block 传输、SWA block 最多传 2 块等，列 TAPD TODO 后续迭代）
- 不做 PD 传输首个 step draft token（MTP draft 跨节点回传，TAPD TODO）
- 不做 DSv4 chunk prefill 功能验证、PP 并行组网改造、dsv4 pro 支持（TAPD TODO）
- 不做 FastPathController / buildahead 双 ModelInput 场景的 compressor 状态传输（DSv4 未启用 buildahead）
- 不改非 DSv4 / 无 SWA 模型的既有行为

### D. 影响面（impact_surface）
- `csrc/pd_v2/public/pd_v2_connector.h`、`pd_v2_types.h` — 连接器 ABI 与 DecodeTargetLite 扩展
- `csrc/pd_v2/wire/prefill_request_wire.h` — wire DecodeTarget 新增 SWA/c4 四标量
- `csrc/pd_v2/mooncake/mooncake_executor_connector.*`、`mooncake_engine_connector.*`（含 decode 侧） — 池注册/查询/打包
- `csrc/pd_v2/prefill/pd_v2_kv_dispatcher.*`、`pd_v2_kv_barrier.*` — 传输分发与 barrier
- `csrc/pd_v2/decode/pd_v2_decode_hook.cpp` — Decode 侧提交与 prefix 提示
- `csrc/pd_v2/decode/peer_selector.cpp`、`csrc/endpoints/pd_v2/*` — 对端选择与 Prefill 完成回报
- `csrc/ipc/functions/{get_kv_pool_base_va,pd_v2_compressor_slot,create_block_manager}.*`、`csrc/ipc/ipc_func_wrapper.*` — 跨进程 IPC 函数
- `csrc/runtime/schedule_output.cpp` — engine→executor 序列化
- `csrc/models/deepseek_v4/attention_meta/*` — 状态池惰性注册、slot 资源、tail 重建门控
- `csrc/models/deepseek_v4/compressor/deepseek_v4_compressor_builder.cpp` — `PrepareTailIndices` 对 kv_from_remote 跳过 tail-read
- `csrc/batch_scheduler/event_driven_scheduler/global_cache_query_hook.cpp` — Decode 准入块预留与 prefix 禁用
- `csrc/executor/inference_executor.cpp`、`csrc/executor/inflight_resource.*` — executor 引导与 slot 预留 answerer
- `csrc/cache_manager/*` — SWA block 分配（AllocateRequestBlocks 输出 swa blocks）

### E. 行为不变量（invariants）
- 非 DSv4 / 未启用 SWA（`use_dsv4_attn=false`）的请求在 PD 分离下的行为与改动前完全一致（swa_c128 payload 空 = 纯 FA 传输）
- wire（msgpack MAP 编码）与 engine→executor 序列化的新增字段默认 0/空，旧版本对端读取不报错（滚动升级安全）
- 三份 compressor 状态共用同一 `decode_compressor_slot_id`；slot 由 `CompressorSlotResource` 分配，本地（非 PD）请求的 slot 分配/回收路径不变
- 本地 prefix-cache 复用请求（`kv_from_remote=false`）的 `PrepareTailIndices` tail-WRITE 循环行为不变（SWA tail 照常写入）
- `GetRequestStepBlockNumber` 在 pd_v2 P/D 两侧调用方式必须一致（P 侧合并取整 ⇒ D 侧也必须合并取整），否则 KV 传输错位/卡死
- IPC 线上 req_id 为 uint64、KsanaLLM 内部为 int64_t，边界窄化必须值无损（pd_v2 req id 由 int64 生成）

### F. 功能分支（functional_branches）
- SWA 传输启用分支：`swa_kv_cache_blocks` 非空 → 整块 RDMA 传输；为空 → 连接器视为 no-op
- compressor 传输启用分支：`decode_compressor_slot_id >= 0 且 stride > 0` → 整 slot 写；任一不满足 → 跳过该池
- slot 预留失败/无资源分支：executor 无 CompressorSlotResource → reserve 返回失败，Decode 请求失败收尾（不 hang）
- epoch 异常提前结束分支（forward abort）：`OnEpochEnd` 回收 plan 时必须 fail-notify Decode barrier，否则 Decode 永久挂起
- DSv4 + pd_v2 Decode prefix 分支：`use_dsv4_attn=true && defer_admission` → check_token_num=0（只注册不命中），全量接收 KV
- SWA prefix 命中跳过分支：`swa_cached_block_count > 0` 时 Prefill 跳过前缀 SWA block 写，避免覆盖共享块
- IPC 池查询重试分支：executor 未就绪（registered=false）→ engine 50ms 后重试一次

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: wire DecodeTarget 含 SWA + c128 + c4/c4-indexer 全字段 round-trip 序列化
  expect: 序列化/反序列化后逐字段相等；默认值（0/空）round-trip 不变
  covers: E-滚动升级安全
  check_type: unit
  check_id: pd_v2_wire_test
- id: T02
  scenario: engine→executor 的 pd_v2_decode_targets 序列化（schedule_output）往返，含 swa_cached_block_count 非零值
  expect: executor 侧读到的 swa_cached_block_count 与 engine 侧写入一致
  covers: F-SWA prefix 命中跳过
  check_type: unit
  check_id: schedule_output_test.SerializePdV2DecodeTargetsRoundTrip
- id: T03
  scenario: dispatcher 最终层提交 SWA 整块 + 三份 compressor 状态整 slot 写，barrier 正常完成
  expect: 远端池内容与源逐字节一致；barrier CompletedCount=1、状态 kOk
  covers: F-compressor 传输启用分支
  check_type: unit
  check_id: pd_v2_split_fuse_transfer_fake_test.FinalChunkTransfersCompressorState / FinalChunkTransfersSwaBlocks
- id: T04
  scenario: SWA block 按 FA offset 对齐（P 侧 offsets 有空洞 {0,2}，D 侧 block_ids {0,1,2}）
  expect: P 块 k 落在 D 的 block_ids[offset_k]，非命中的 D 块不被写
  covers: F-SWA prefix 命中跳过
  check_type: unit
  check_id: pd_v2_split_fuse_transfer_fake_test.SwaAlignmentUsesFaOffsetNotArrayIndex
- id: T05
  scenario: epoch 在最后一层前被销毁（abandoned epoch）
  expect: OnEpochEnd 对每个 plan 的 req 触发 barrier 失败通知（kFailed），Decode 不永久等待
  covers: F-epoch 异常分支
  check_type: unit
  check_id: pd_v2_split_fuse_transfer_fake_test.AbandonedEpochNotifiesDecodeBarrierFailed
- id: T06
  scenario: SWA 池未注册（sender 无 SWA pool）但请求携带 SWA block
  expect: dispatch_failed=true，barrier 报 kFailed，FA 部分仍正常传输
  covers: F-epoch 异常分支 / 池缺失降级
  check_type: unit
  check_id: pd_v2_split_fuse_transfer_fake_test.SwaPoolUnavailableFailsDispatch
- id: T07
  scenario: use_dsv4_attn=true 的请求经 Decode hook 提交
  expect: decode_prefix_cache_offset/cached_block_count/swa_cached_block_count 全部强制清零（全量传输）
  covers: F-DSv4 prefix 分支
  check_type: unit
  check_id: pd_v2_decode_hook_test.SubmitDsv4ForcesFullTransferPrefixZero
- id: T08
  scenario: compressor slot reserve（op=0）/release（op=1）IPC 往返（engine→executor）
  expect: reserve 返回 executor 分配的 slot id；release 成功；未绑定 answerer 时返回 RET_RUNTIME_FAILED
  covers: F-slot 预留失败分支
  check_type: unit
  check_id: pd_v2_compressor_slot_test / ipc_wrapper_test（IpcFuncWrapperPdV2CompressorSlotTest）
- id: T09
  scenario: WireInflightResources 对空 buffer（模型无 compressor 层）
  expect: 不调用任何池注册（no-op），slot_resource_ 正常接线
  covers: E-非 DSv4 行为不变
  check_type: unit
  check_id: deepseek_v4_attention_meta_creator_test
- id: T10
  scenario: 集成：DSv4 模型 PD 分离部署端到端推理
  expect: 输出与非 PD 模式一致，无乱码/重复/挂起
  covers: 全部
  check_type: sandbox
  check_id: （远程 GPU 环境人工验证，DeepSeek 回归流水线）

### H. 资源/硬件约束（resource_constraints）
- 传输底座为 Mooncake Transfer Engine（RDMA），要求 P/D 节点间 RDMA 网络可达、Redis 元数据服务可用（服务发现）
- compressor/SWA 状态池位于 GPU 显存（device Tensor），注册为 remote_accessible；SM=90a（Hopper）构建
- 测试环境限制：开发用远程 GPU 机器 fork 后 CUDA 不可用（fork 型 IPC 测试无法运行）；缺 `/model/llama-hf/7B/` 导致部分集成测试（batch_scheduler_test 等）无法在本环境执行

### I. 回退方案（rollback）
- 整体关闭：不开启 pd_v2 配置（`pd_v2_rt.is_pd_v2=false`）→ 全部新路径不激活，行为回到单机模式
- SWA/compressor 传输单独禁用：请求不带 `swa_kv_cache_blocks` / `decode_compressor_slot_id<0` → dispatcher 跳过对应写，退化为纯 FA KV 传输
- 模型侧开关：`use_dsv4_attn=false` 时 Decode hook 与准入 hook 均走原路径

### J. 风险备注（risk_notes）
- **prefix cache 全量传输的带宽代价**：DSv4 pd_v2 Decode 禁用本地 prefix 复用后，每个请求全量 RDMA 回传 KV，长上下文场景传输量显著增大（TAPD TODO #1 计划优化）
- **双 ModelInput（buildahead）未支持**：`WireInflightResources` 只注册一次；DSv4 启用 buildahead 时二次注册会覆盖 base VA（当前用注释标明限制，届时需重新设计）
- **ipc_wrapper fork 测试在部分开发机不可运行**（CUDA-after-fork 环境限制），该用例的实际验证依赖 CI GPU 环境
- **跨模型泛化**：判定已改为 `use_dsv4_attn` 能力开关（非模型名），但 `deepseek_v4_compressor_slot_resource` 等类名/文件名仍带模型名，kimi 等后续 SWA 模型复用时建议单独重构 MR

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）
> 补档：以下为开发过程中真实出现、需人拍板的决策点，均已在 MR !1936 评审中确认完毕，此处留档。
- [x] [BLOCK] DSv4 的 pd_v2 Decode 是否复用本地 prefix cache → 不复用（SWA 布局不一致导致乱码，全量接收）（由 MR 评审确认）
- [x] [BLOCK] `GetRequestStepBlockNumber` 取整方式与接口契约冲突（独立 vs 合并）→ P/D 两侧统一为合并取整，与 Prefill 侧 backend fallback 一致（MR !1988 评审确认）
- [x] [?] 双 ModelInput 覆盖 base VA 是否需要防护 → DSv4 未支持 buildahead，暂不处理，注释说明（MR 评审确认）
- [x] [AUTO?] 判定逻辑是否与模型名绑定 → 已改为 `use_dsv4_attn` 能力开关，模型无关（MR 评审确认）
