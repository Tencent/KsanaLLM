---
spec_version: "1"
spec_type: change
id: "1070131059138626460"
status: draft
subdomain: cache_manager
cross_subdomains: [models, scheduler]
complexity: L
work_type: feature
---

# DeepSeek-V4.1 支持 SWA encoder replay

> 需求来源：会话口述（TAPD 由本会话代建，见 §K 首条）。参考实现：SGLang `enable_encoder_swa_bounded_replay`（仓库 `/data1/zakwang/git/llm/sglang`）。
>
> TAPD：[【[feat] DSv4.1 SWA encoder replay：prefix 不对齐仍可命中 FA】](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059138626460)
>
> 复杂度说明：跨 `cache_manager` + `models` + `scheduler` 三子域、需向后兼容并带回滚开关，定为 **L**；主体是 V4.1 compressor 的槽位过滤 + `prefix_cache_manager` 的 replay 窗口 SWA 绑定（复用 `SWACacheManager` 分配，均不改 CUDA、不改存储格式、不新增对外协议），V4 已落地的管道（`fa_cached_token_num`、`swa_block_persist`、全局只 FA）复用为主，不升 XL。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（把已有的 SWA encoder replay 能力扩展到 DeepSeek-V4.1 模型路径）。

次要动机：提高 V4.1 上 prefix / 全局 FA 命中率，避免长前缀被 SWA 对齐拖死（perf）。主类型仍是 feature。

### B. 目标（goal）

问题 1：V4 的 `setting.batch_scheduler.enable_swa_encoder_replay` 只落在 `csrc/models/deepseek_v4/attention_meta/`（packed `write_plan` 过滤 + `MqaSharedAttentionMeta`）。V4.1 走独立实现：`csrc/models/deepseek_v41/attention_meta/` 的 CSA2 ratio 1/2 是 C1/C2 token 级 compressor（没有 packed write_plan）、MQA 走 `MqaV41SharedAttentionMeta`（`swa_prefix_tail_block_indices`）、主 KV 按 kv-source 层共享、late layers 21..39 只有 SWA。开关在 V4.1 上不生效；即使强开，「compressor 按 `prefix_len = kv_cached` 写回已缓存 FA」这一路径也没有保护。

问题 2：V4.1 的 prefix 命中同样受 `need_swa_align=true` 截断（复用终点 SWA 窗口无效则整段 FA 作废），跨请求的 SWA 窗口在 encoder replay 语义下本就不可信。

问题 3：V4.1 带 DSpark MTP，draft 在 decode 阶段走 noncausal SWA（窗口 = `sliding_window` + `dspark_block_size`）。若只做 target 侧 replay 而不定义 draft 的窗口边界，draft 会读到本请求没写过（或已被回收）的行。

**在 V4.1 上落地与 V4 同开关、同语义的 SWA encoder replay：开关默认关；开启且启动校验通过后，本地 prefix 命中保全部 FA（skip = 将「FA 命中 token − sliding_window」向下对齐到 `block_token_num`），末窗与未缓存 suffix 在同一次 forward 内重建 SWA；compressor/indexer 不写 `position < fa_cached` 的已缓存 FA 行；**replay 窗口（`[skip, fa_cached)`）的 SWA KV 必须写入本次 forward 与后续 decode 可读的有效行**——对齐 SGLang「窗口 KV 由 replay 重建、窗口下界 floor = replay 起点、低于起点无效」，不复刻 V4 分支「窗口行全 -1」的弱化语义（等价性判定与理由见 §K-D1）；落盘空间复用 `SWACacheManager` 分配（首个请求 `AllocateSWABlock`、同前缀并发请求 `AcquireSWABlock` 共享同一块；**不置 content-fixed**，故跨请求仍不构成 SWA 命中，见 §E I13/I14）；SWA 块仍按请求分配但一律不 persist（不进共享池，跨请求不复用）；全局 cache 只查/只报/只 Put FA；DSpark draft 保留自己的分页 SWA 历史，decode/draft 步 `fa_cached` 必须为 0。实现只在 V4.1 侧适配，V4 代码零改动；边界与窗口语义以 SGLang `enable_encoder_swa_bounded_replay` 为准（`python/sglang/srt/model_executor/encoder_swa_replay.py`、`model_executor/pool_configurator.py`、`mem_cache/dsv41_request_window.py`）。**

### C. 非目标（non_goals）

- 不改 `csrc/models/deepseek_v4/` 任何既有文件；V4 行为（encoder replay 与现网 SWA）逐位不变
- 不裁 late layers（21..39）的 prefill 尾窗：不接线 `deepseek_v41_late_layer_tail.*` 的 `BuildLateLayerTailLayout`，late layers 按正常 extend 全长跑
- 不实现 decoder SWA bounded replay：`setting.global.enable_decoder_swa_bounded_replay` 维持现有 fail-fast（"reserved but not implemented yet"）
- 不给 DSpark draft 新增 replay 或裁窗机制：draft 的分页 SWA 与历史照旧（对齐 SGLang「移除 draft 历史会降低投机接受长度」）
- 不新增 CUDA 算子，不改 `plan_prefill_compress` 之外的 kernel ABI；仅当设计证明必须改 CUDA 才回 clarify 升档
- 不改 PD v2 的 SWA 传输 / Decode hook
- 不保证近似 SWA 与「精确 SWA 入库再命中」数值逐位一致
- 不改 prefix cache 的 block 对齐、淘汰策略与 FA 块分配；**唯一例外**：encoder replay 下把 replay 窗口所在的共享尾块也绑上 SWA（复用 `SWACacheManager`，不置 content-fixed，见 §E I13）
- 不为多模态请求做专项验收（走同一路径，理论上天然适用，风险见 §J）
- 不回退或删除现网 SWA 对齐截断逻辑；关开关必须走现网

### D. 影响面（impact_surface）

V4.1 模型侧（本次主要新增）：
- `csrc/models/deepseek_v41/attention_meta/deepseek_v41_compressor_builder.{h,cpp}` — C1/C2 写入按 `fa_cached` 过滤（不覆盖已缓存 FA），且不破坏 ratio-1/2 state ring 对 replay 窗口的 ingest
- `csrc/models/deepseek_v41/attention_meta/deepseek_v41_mqa_builder.cpp` — replay 起点作为 SWA 窗口 floor（对齐 SGLang `swa_replay_start`）与 `swa_prefix_tail_block_indices` 起点
- `csrc/models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.{h,cpp}` — 如需 per-request replay 起点缓冲
- `csrc/models/deepseek_v41/deepseek_v41_model.cpp`、`deepseek_v41_dspark.{h,cpp}`、`deepseek_v41_mtp_draft_model.{h,cpp}` — DSpark 路径 `fa_cached` 清零与 draft SWA 行边界

复用/校验为主（V4 已落地的管道）：
- `csrc/cache_manager/prefix_cache_manager.{h,cpp}` — **新增**：encoder replay 时把 replay 窗口所在的共享尾块（FA 块下标 `[skip_block, shared_block_num)`，V4.1 配置下恰为 1 个）绑上 SWA —— 已有绑定则 `AcquireSWABlock` 共享，否则 `AllocateSWABlock`；该绑定进入 `swa_window_fa_block_ids` / `swa_window_block_idxs` 的**前导位置**，于是 `swa_kv_cache_blocks` / `swa_kv_cache_block_idx_offsets` 的首项下标为 `skip / block_token_num`，`GetSwaPoolTokenPos` 的 floor 自然落在 replay 起点（见 §E I13/I14）
- `csrc/cache_manager/prefix_cache_manager.{h,cpp}`、`csrc/cache_manager/cache_manager_interface.h`、`csrc/cache_manager/swa_cache_manager.cpp`（persist/skip 抽象，其余行为复用）
- `csrc/batch_scheduler/`：`event_driven_scheduler/continuous_batching_backend.cpp`、`event_driven_scheduler/global_cache_query_hook.cpp`、`strategy/continuous_batching.cpp`、`global_cache_fetcher.cpp`（命中长度、persist 打标、`fa_cached` 生命周期）
- `csrc/ipc/functions/global_cache_query.cpp`、`csrc/executor/global_cache_put_worker.cpp`
- `csrc/runtime/infer_request.{h,cpp}`、`csrc/runtime/forward_request.h`、`csrc/runtime/schedule_output.{h,cpp}`、`csrc/runtime/executor_infer_request.{h,cpp}`、`csrc/executor/executor_request_manager.cpp`
- `csrc/configure/schedule_config_parser.{h,cpp}`（V4.1 下的启动校验与组合约束）
- `examples/ksana_llm.yaml`（沿用 V4 已加的注释项，不新增键）

测试与 e2e：
- 新增 `csrc/models/deepseek_v41/attention_meta/` 下的 compressor / MQA meta / dspark 用例
- 回归：`prefix_cache_manager_test`、`schedule_config_parser_test`、`infer_request_test`、`global_cache_*_test`
- 新 e2e 项目 `scripts/e2e/dsv41_encoder_replay/`（参照 `scripts/e2e/dpv4_flash_tp4/` 结构；V4.1 启动配置参考 `/data1/winminkong/support_dsv41-flash/ksana_llm_dsv4_fp4_chunk.yaml`，模型 `/data1/models/DeepSeek-V4.1-Flash`，四卡）

推理路径：V4.1 + prefix cache + SWA + 本开关；训练不涉及。

### E. 行为不变量（invariants）

- I1：开关默认关；关闭或启动校验失败时，V4.1 的 FA/SWA 对齐截断、全局 SWA 查/报/Put 与改动前一致
- I2：开关成功开启后不读、不写 `SWACacheManager` 可共享内容（不 `SetSWABlockContentFixed`、不进 LFU）；跨请求不能靠 manager 命中 SWA
- I3：开启后一律近似，不按「精确 SWA 更长」在两条路径间取 max
- I4：可跳过、不进 forward 的前缀 token 数 = 将（FA 命中 token − `sliding_window`）向下对齐到 `block_token_num`；FA 命中以整 block 计；`shared_token_num` 与 `shared_block_num * block_token_num` 脱钩
- I5：replay 起点必须满足 V4.1 ratio-1/2 压缩的偶数配对边界（与 SGLang `end % 2` 检查一致）；不满足则该请求不进入 replay 路径
- I6：末窗（`sliding_window` 个 token）与未缓存 suffix 在同一次 forward：compressor/indexer 不写 `position < fa_cached` 的已缓存 FA 行；replay 段 Q 仍读已缓存 FA；replay 起点之前的 SWA 行对本次 forward 显式无效（不读被回收块的残留数据）
- I7：`fa_cached_token_num` 仅在新请求（或 retract 后再命中）的首段 prefill 与 `kv_cached` 不同；后续 chunk 与 decode 必须清零；DSpark draft forward（decode 阶段）的 `fa_cached` 必须为 0
- I8：每个 SWA block 是否 persist 由调度独立打标；本功能开启时全部标不 persist
- I9：全局路径开启后不查询 SWA、不上报 `swa_aligned_hit_len`/SWA 填充列表、不 Put SWA；FA 命中不因缺 SWA 被清零
- I10：encoder replay 与其它近似算法各用独立开关；同时开超过一个则启动拒绝（本功能视为未开启，走现网）
- I11：启动校验不通过则不开本功能（服务继续启动，不因本功能 abort 进程）。校验至少要求 prefix cache 已开、SWA `sliding_window > 0`、`block_token_num > 0`
- I12：V4 路径零回归：`csrc/models/deepseek_v4/` 零改动；共享管道改动后 V4 的 encoder replay 与现网 SWA 行为逐位不变
- I13：开启后 replay 窗口 `[skip, fa_cached)` 的 SWA KV 必须落在**有效且可读**的行上（`raw_out_loc` 非 -1），使边界后首批 token（含第一个生成 token）的 `sliding_window` 窗口完整；低于 `skip` 的位置仍为无效（floor = replay 起点）。落盘空间复用 `SWACacheManager`：首个请求 `AllocateSWABlock`、同前缀请求 `AcquireSWABlock` 共享同一块；**该绑定永不置 content-fixed**（`IsSWABlockValid` 恒为 false），因此跨请求仍不构成 SWA 命中，跨请求 SWA 查找/上报/Put 仍全部关闭
- I14（评审后补充边界）：该绑定的生命周期只走引用计数：`SetReclaimable`（请求结束 / 窗口滑出）可以，任何 `FreeSWABlock` 路径都不得命中它。**例外（评审确认）**：绑定过程自身新分配、且尚未进入 `swa_window_fa_block_ids` 的块，在绑定中途失败回滚时允许释放，但必须先 `SetReclaimable` 再 `FreeSWABlock`（与全文件其它清理路径同序，避免命中 lifecycle 告警分支）（它是树上 shareable 块，既有非 shareable / merge-src 分支都不覆盖它）；为保持 LFU 状态一致，merge 路径（`MergeFilledCachedBlocks` 的「dst 已有 SWA」分支）在开关开启时以 `AcquireSWABlock` 取代 `ReuseSWABlock`（不累加 hit_count、不进 LFU 列表）；绑定对同一请求幂等（重复 `AllocateRequestBlocks` 不重复绑）；绑定失败按分配失败返回 OOM，不得静默退化成「窗口行 -1」
- I15：已知且接受的近似偏差（用户选定「复用 manager」路线的代价）：同一前缀树尾块 X 可能先后被「X 的创建者」（floor = X 起点 − 一个块）与「replay 请求」（floor = X 起点）写入，后写覆盖先写；同前缀并发请求 floor 相同、写入值逐字节相同；merge 采纳时以最后写入者的内容为准。三者均只影响近似质量，不改变「窗口从 replay 起点起有效」的语义

### F. 功能分支（functional_branches）

- F1：开关关或启动校验失败 → 现网 V4.1 SWA 对齐；全局仍查/报/Put SWA
- F2：开关开、本地 prefix 仅 FA 命中 → I4 跳过前缀 + 末窗 replay + SWA 不入库
- F3：开关开、split-fuse / 多 chunk → 仅第一段把 prefix 末窗并进 extend 做 replay；后续 chunk `fa_cached` 已回退，SWA/FA 按正常 extend 写
- F4：开关开、请求结束后下一请求 → FA 仍可 prefix 命中，SWA manager 必未命中
- F5：开关开、全局 Get/Put → 只 FA；不得因「无 SWA 对齐」把 FA 全局命中整段丢掉
- F6：开关开 + DSpark/MTP → target replay 生效；draft 保留自己的 SWA 历史；decode/draft 步 `fa_cached=0`；draft noncausal 窗口跨过 replay 起点时，低于起点的行无效
- F7：未开 prefix / 非 SWA 模型 / 两近似开关同开 → 启动校验失败，功能不开（F1）
- F8：replay 起点不满足偶数配对边界 → 该请求不进 replay（fail-fast），同批其它请求不受影响

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 本开关关，V4.1 + prefix，FA 树命中但复用终点 SWA 窗口无效
  expect: 共享长度截断到现网 `last_swa_valid_idx`（可为 0），与改动前一致
  covers: I1、F1
  check_type: unit
  check_id: 复用 `PrefixCacheManager` 现网 `need_swa_align=true` 用例

- id: T02
  scenario: 开关开，FA 命中按 block 对齐且大于 `sliding_window`
  expect: `shared_block_num == last_fa`、`shared_token_num == align_down(FA − window)`、末窗 FA 块仍在 prefix 树上
  covers: I4、F2
  check_type: unit
  check_id: 新增 `PrefixCacheManager` encoder-replay 命中用例

- id: T03
  scenario: 开关开，请求 A 结束后再查相同前缀的请求 B
  expect: B 可 FA prefix 命中；`IsSWABlockValid` 对 A 写过的路径为 false（无 shareable SWA）
  covers: I2、F4
  check_type: unit

- id: T04
  scenario: V4.1 compressor host 计划：`fa_cached > 0` 的 replay 段
  expect: C1/C2 的 out_loc 不含 `position < fa_cached`；state ring 仍按 replay 窗口 ingest；`fa_cached == 0` 时不过滤
  covers: I6
  check_type: unit
  check_id: 新增 `deepseek_v41_compressor_builder_test`

- id: T05
  scenario: V4.1 MQA meta：replay 段 Q 的 SWA 索引与前缀 tail 起点
  expect: 窗口 floor 等于 replay 起点；低于起点的行为无效值（-1 / 显式失效），不指向未写过的行
  covers: I6
  check_type: unit

- id: T06
  scenario: DSpark/MTP：target 首段 prefill 带 `fa_cached` 之后的 decode/draft forward
  expect: decode 与 draft 的 `fa_cached == 0`；draft 的 SWA 行与历史不被 target replay 清掉
  covers: I7、F6
  check_type: unit

- id: T07
  scenario: 打开本开关但 `enable_auto_prefix_cache=false`、`sliding_window=0`，或与另一近似算法同开
  expect: 启动校验失败，本功能不启用，服务可正常启动
  covers: I10、I11、F7
  check_type: unit
  check_id: `ScheduleConfigParser` 用例

- id: T08
  scenario: 开关开，全局 connector 查询与 Put
  expect: 无 SWA Get、无 SWA 上报字段、无 SWA Put；FA 命中不因缺 SWA 被清零
  covers: I9、F5
  check_type: unit
  check_id: `global_cache_fetcher_test` / `global_cache_put_worker_test`

- id: T09
  scenario: replay 起点为奇数（不满足 ratio-1/2 配对边界）
  expect: 该请求不进 replay 路径（fail-fast），同批其它请求正常
  covers: I5、F8
  check_type: unit

- id: T10
  scenario: 真机 V4.1 四卡单请求：先 MTP=0（开关关/开），再补 DSpark/MTP 开一档
  expect: 开关开时 prefix 命中长度变长、末窗不写坏共享 FA、输出可接受；DSpark 档 draft 不读窗外脏数据
  covers: F2、F6
  check_type: manual
  check_id: `scripts/e2e/dsv41_encoder_replay/`（新写）

- id: T11
  scenario: 开关开、`skip < fa_cached`（如 `block_token_num=256`、`sliding_window=128`、FA=1024 → skip=768），两个同前缀请求先后/并发进入
  expect: 首个请求对尾块走一次 `AllocateSWABlock`；第二个请求走 `AcquireSWABlock` 共享同一块且**不返回 OOM**；`swa_window_fa_block_ids.front()` 为尾块、`swa_kv_cache_block_idx_offsets[0] == 3`、与 `swa_kv_cache_blocks` 等长且下标升序；位置 768..1023 的 SWA 槽位非 -1、767 及以下为 -1；该绑定 `IsSWABlockValid == false` 且 `SetSWABlockContentFixed` 调用 0 次；请求结束时 `SetReclaimable` 恰好 1 次、`FreeSWABlock` 0 次；重复 `AllocateRequestBlocks`（decode 步）不重复绑定
  covers: I13、I14
  check_type: unit
  check_id: 新增 `PrefixCacheManager` replay 窗口绑定用例

- id: T11b
  scenario: 开关开，绑定阶段资源不足；以及 merge 采纳与全局兜底路径
  expect: ① 无可用 SWA 块且无可驱逐块 → 返回 OOM，不静默退化成「窗口行 -1」；② `MergeFilledCachedBlocks` 的「dst 已有 SWA」分支在开关开时走 `AcquireSWABlock`（`IncrementHitCount` 调用 0 次、不把非 content-fixed 块插进 LFU 列表）；③ `DropUnbackedSwaBlocks` 在开关开时 early-return，不改动该绑定
  covers: I14、I15
  check_type: unit
  check_id: 新增 `prefix_cache_manager_test` 用例（merge / drop / 资源不足）

### H. 资源/硬件约束（resource_constraints）

- 首步额外进 forward 的是整段末 FA block（按 block 对齐，`block_token_num` 以启动配置为准），不是只 replay 128 窗；后续 chunk 的 SWA 按该步 extend 全长写
- 末窗 FA 不重算，不因 replay 加倍 FA 显存；SWA 块仍按请求分配，只是不进入共享池
- 每个「命中且跳过前缀」的请求为 replay 窗口尾块绑定 1 个 SWA 块（V4.1 配置）；同前缀并发请求共享同一块，因此不随并发数线性增长；随请求结束经引用计数归还
- DSpark draft 的分页 SWA 显存照旧，不因本功能回收
- 全局不再上传 SWA，Mooncake 占用下降；不引入新的跨节点带宽路径

### I. 回退方案（rollback）

把 `setting.batch_scheduler.enable_swa_encoder_replay` 设回默认 `false` 并重启 serving（启动校验失败同等同关闭）。不改 yaml 则行为与现网一致，无需数据迁移；全局 cache 中残留的 `skv_` 不读不删。

### J. 风险备注（risk_notes）

- V4.1 compressor 是 C1/C2 token 级 kernel（没有 V4 的 packed `write_plan`）：写过滤必须与 ratio-1/2 state ring 的 ingest 解耦。`c1_out_loc/c2_out_loc = -1` 是否只跳过 store、不跳过 state 累积，需在 design/实现期用 kernel 语义核实；若相反，replay 窗口的配对状态会缺，后续 chunk 压缩错位
- 边界：`block_token_num` 为偶数时 `align_down(FA − window, block_token_num)` 天然为偶数，但必须由 I5 的检查兜住非 block 对齐的 FA 命中，不能只靠公式
- late layers 不裁窗口 → replay 只解决 SWA 对齐，不减少 late layers 的 prefill 计算，收益上限低于 SGLang 的 bounded replay
- DSpark draft 若被顺带「关掉 SWA 历史」会降低投机接受长度（SGLang 明确保留分页 SWA）；不得为了省显存把 draft 的 SWA 一并去掉
- 多模态：KsanaLLM 走 fused replay（窗口 token 在同一次 forward 内，不按 token id 重放），理论上不受 SGLang「仅支持纯文本」的限制；但图像段 `pad_value` 替换（MR !2091）与 replay 起点的交互未验证
- 未写过的 SWA 行必须显式无效：不能依赖分配器返回零页，回收块可能残留上一请求的数据
- `prefix_cache_len` 必须与 skip/`kv_cached` 一致；写成 FA 长度会让 `GetInputIdsLength()` 裁掉末窗，SWA 无法 replay
- 首段之后忘记清 `fa_cached` 会挡住真实新 token 的压缩写入（第二 chunk / decode / draft）
- SGLang 参考是「replay 单独一次 forward」，本仓库 V4 的实现是 fused 单次 forward；V4.1 沿用 fused，必须保证 floor / 边界语义与 SGLang 等价
- **共享绑定的纪律是本单最大新增风险**：尾块是树上 shareable 节点，绑定后只能走 `SetReclaimable`（引用计数），任何 `FreeSWABlock` 路径命中它都会把别人还在用的内存还给分配器 → `TruncateRequestBlocks` 的非 shareable 分支、merge 的 src 分支、`DropUnbackedSwaBlocks`、`EvictOneSWABlock` 必须逐一核对（前三者对 shareable/dst 不生效，第四者只动 reclaimable 块）
- **非 content-fixed 块不得进 LFU 列表**：`ReuseSWABlock` → `IncrementHitCount` 会把 reclaimable 块插进 content-fixed 的 LFU 列表，造成 `is_content_fixed=false` 却挂在 LFU 上，之后 `AcquireSWABlock` 清不掉该表项，最终可能被 `EvictOneSWABlock` 强放仍在使用的块 → merge 路径在开关开时必须改用 `AcquireSWABlock`（I14）
- 绑定失败不得静默退化为「窗口行 -1」：必须让该请求失败（或明确降级到现网 SWA 对齐），否则会重现 V4 分支的弱化语义且无声
- **已接受的近似偏差（I15）**：同一尾块 X 会被「X 的创建者」与「replay 请求」以不同 floor 先后写入，近似覆盖较准值；merge 采纳以最后写入者为准。仅影响近似质量，不改变窗口从 replay 起点起有效的语义
- `swa_kv_cache_blocks` 里因此同时存在 manager 管理的两类块（尾块 + 新块），`PutSwaBlocks` / snapshot / `DropUnbackedSwaBlocks` 路径必须确认在 encoder replay 下不触碰（靠开关短路 + T11b 断言）
- V4.1 late layers 21..39 无 compressor/indexer，其上下文完全依赖 SWA 窗口；若窗口重建失效（回归），现象是边界后首批 token 输出异常而非崩溃，需靠 T11 + T10 输出对比而非错误码来发现

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [x] [BLOCK] TAPD 建单与 `workspace_id` — 确认：本会话代建，`workspace_id=70131059`（沿用历史）
- [x] [?] replay 边界约束 — 确认：与 SGLang 一致（缓存前缀/replay 起点须为偶数配对边界；不满足不进入 replay）
- [x] [?] DSpark — 确认：与 SGLang 对齐（draft 保留分页 SWA 历史；draft 窗外行显式失效）
- [x] [?] 开关 — 确认：复用 `setting.batch_scheduler.enable_swa_encoder_replay`，默认 `false`，不新增 yaml 键
- [x] [?] late layers — 确认：不裁尾窗；`enable_decoder_swa_bounded_replay` 维持 fail-fast。**按「不确定以 SGLang 为准」复核后仍不做**：SGLang 的 `late_layer_tail` 属同一 feature，但要收窄 rotary/MLA/DSA/MQA/C4 indexer 整条 prefill prepare 链（复杂度高），且它是算力优化而非语义差异——窗口正确性已由 I13 覆盖
- [x] [?] 验收 — 确认：CPU 单测 + 真机 V4.1 四卡单请求；先 MTP=0 再补 DSpark 开一档；新写 `scripts/e2e/dsv41_encoder_replay/`
- [x] [AUTO?] V4 代码零改动、V4.1 侧独立实现 — (N/A) → 采用
- [x] [AUTO?] 多模态不做专项验收 — (N/A) → 采用，风险见 §J
- [x] [?] **D1：replay 窗口自身的 SWA 槽位（V4 全 -1 vs SGLang 重建窗口）** — 确认：**不等价，按 SGLang 实现**。
  - 不等价证据：SGLang 的 `run_encoder_swa_replay` 先 `window.reset(slot)` 再把缓存前缀末窗口的 KV 写入请求局部窗口，主 forward/后续 decode 的窗口完整；V4 分支在 encoder replay 下不收集 `swa_window_fa_block_idxs`，`GetAllocatableSWACache` 只覆盖新块 → `[skip, fa_cached)` 的 `raw_out_loc` 全为 -1（既不写也不读）。
  - 影响：V4 每层有压缩主 KV 兜底故输出可读；V4.1 late layers 21..39 无 compressor/indexer、注意力只吃 SWA 窗口 → 边界后约 127 个 token（含第一个生成 token）窗口近乎全空，属语义级差异。
  - 成本：不改模型侧（`GetSwaPoolTokenPos` 以 `offsets[0]` 为基准，floor 自然落在 skip），只在 `prefix_cache_manager` 增加「共享尾块绑定 + 前导条目 + merge/drop 两处开关内纪律」→ 复杂度仍在 L 档，故按 SGLang 实现。
  - 实现路线（用户选定，2026-09-28）：**复用 `SWACacheManager` 分配**（首个请求 Allocate、同前缀请求 Acquire 共享；不置 content-fixed），不为 replay 窗口另立私有块概念；代价是 I15 的 floor 覆盖偏差，纪律见 I14。
- [x] [AUTO?] **用户裁据（全局规则）** — 确认：凡本单不确定项一律以 SGLang `enable_encoder_swa_bounded_replay` 为准，不以本仓库 V4 分支实现为准；据此复核后仅 late-layer tail（decoder bounded replay）仍保留为非目标（复杂度高且属性能优化）
