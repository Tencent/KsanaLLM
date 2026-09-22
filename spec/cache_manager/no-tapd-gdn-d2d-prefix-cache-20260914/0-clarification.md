---
spec_version: "1"
spec_type: change
id: "no-tapd-gdn-d2d-prefix-cache-20260914"
status: draft
subdomain: cache_manager
cross_subdomains: [models, scheduler]
complexity: XL
work_type: feature
---

> 来源：会话口述，无 TAPD 单（对应 T7 施工单 / 09-11 拍板「swa=1 接入走 D2D，不改 kernel」）。
> **反写说明**：本澄清由 group 工作区 WIP 回溯，描述**已实现并完成自测**的行为，不是待开发需求。该 WIP 原基于 09-07 的 master；分支内容已于 9/8 被 squash 合入 master（MR !2025），本文件描述的是 **09-14 rebase 到新 master 后**的提交集：**22 文件 +536/−26**（不含 `.gitignore` 的 `qwen35/` 一行）。正文中的数值均为本轮实测。
> 定档：按「影响面 22 文件 ≥6」定 **XL**（另：跨 3 子域 = L、新增分支/状态逻辑 = L、自带回退开关 = L，就高取 XL）。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）：给 GDN（Qwen3.5/3.6 linear-attn）接入 prefix cache —— 新增 state 快照池布局、发布/恢复任务表与配置语义。

次要动机（交叉，只记录、不改变主类型）：
- `bugfix`：① MTP 草稿步谎报 `kMain` → GDN prefill meta 把 `kv_cached=0` 的草稿请求判成 fresh prefill、**每 decode step 清一次主请求的 conv 行**（35B「MTP 惩罚」根因）；② content-fixed 盖章判据在 MTP 下漏盖约一半边界。
- `perf`：长 prompt 重复前缀命中时省掉 prefill（本特性的收益形态）。

### B. 目标（goal）

问题 1（能力缺失）：GDN 的 state（conv + recurrent）不是 KV，无法像 FA 那样按块拼前缀。`ScheduleConfigParser::ParseScheduleConfig` 原先显式 `TODO(lioshen): support GDN prefix cache`，并在 `use_linear_attn && enable_prefix_caching` 时把 PC 静默关掉 ⇒ Qwen3.5/3.6 永远用不上前缀缓存。

问题 2（质量回归）：35B MTP-on 相对 MTP-off 出现「MTP 惩罚」（exact 35→3、lev +0.16、首 5 字符即分叉 108/220）。根因 = `MtpDecoder::ExecuteForward` 复用 `UpdateBeforeForward` 时把 `RunMode` 传成 `kMain`，模型侧无法区分草稿步 ⇒ 草稿请求（恒 `kv_cached=0`）走 fresh prefill 清零分支，把主请求刚写好的 GDN conv 行清掉。

问题 3（判据错误，本 WIP 内迭代发现）：快照 content-fixed 的盖章条件必须与「快照已物化」对齐；MTP 下提交长度会**跨过**块边界（63→65），按「正好停在块倍数」判定会漏盖约一半边界。

**在不改 triton kernel / cubin 生成脚本 / wrapper ABI / cubin 变体的硬约束下，给 GDN 接入 prefix cache：state 快照复用现有 SWA 块池做宿主，发布/恢复全部走 host 侧 D2D（kernel 恒见单 working 槽）；同时修掉 MTP 草稿步清零与盖章判据两处错误。**

现场依据（问题 2，09-13 实测）：
- 现象：35B noPC MTP-on 220 = exact 3/220、fm 30.9、lev 0.4645、rouge 0.5440（同构建 MTP-off 参照 36/220 / 90.2 / 0.3047 / 0.6631）。
- 机制证据：`clear` 每请求 **2→1**（修后）、`prefcall` 2→1；首 decode 步 conv 输出差 **11.75 → 6.1e-05**（bf16 ulp 级）；受控单发与 MTP-off **16/16 token 逐字节一致**。
- 与已知模式的关系：ai_docs 未见同类条目（全库检索 `GDN` / `mamba` 零命中），无既有排查节可对照。

### C. 非目标（non_goals）
- 不动 triton kernel / cubin 生成脚本 / wrapper ABI / cubin 变体（09-11 拍板硬约束）
- 不给 KDA（`kimi_linear`，同为 linear-attn）实现 state 快照 —— PC 开关对其放开（09-16 review 决定），但命中只复用 KV、recurrent state 不恢复
- 不做快照的压缩/稀疏存储；不做 state 的跨节点 / global cache（Mooncake）传输
- 不改 dsv4 SWA 的语义与选点策略（仅共用同一套块池与回收机制）
- 不把 GDN state 池并入 mamba 调度器接线（state 池仍由模型侧自管）

### D. 影响面（impact_surface）
- **cache_manager（主）**：`csrc/cache_manager/cache_layout/gdn_block_layout.h`（新增 `GdnSnapshotLayout`）、`cache_layout/mamba_cache_layout.h`（注册 `"SWA-cache"`）、`prefix_cache_manager.{h,cpp}`（`use_linear_attn_` 分支、合并释放、盖章判据）、`prefix_cache_manager_test.cpp`
- **models**：`csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta.h`（`GdnSnapshotTask` + `InvokeGdnSnapshotTasks`）、`qwen3_5_attention_meta_builder.cpp`（`FillGdnSnapshotTasks`、kNextN gate、清零契约）、`qwen3_5_attention_meta_creator.cpp`（布局/任务表生命周期）、`qwen3_5_model.cpp`、`qwen3_5_moe/qwen3_5_moe_model.cpp`（prologue/epilogue）、`qwen3_5_test.cpp`
- **scheduler**：`csrc/batch_scheduler/strategy/continuous_batching.{h,cpp}`（prefill 64 边界截断）
- **configure / engine / executor / ipc / runtime**：`csrc/configure/schedule_config_parser.cpp`（`block_token_num=64`、GDN vs KDA 分支、`sliding_window_size=1`）、`csrc/engine/inference_engine.cpp`、`csrc/executor/inference_executor.cpp`、`csrc/ipc/functions/create_block_manager.cpp`、`csrc/runtime/executor_infer_request.{h,cpp}`、`csrc/runtime/forward_request.h`、`csrc/models/base/model_input.cpp`、`csrc/runtime/speculative/mtp/mtp_decoder.cpp`

推理路径：GDN 模型（Qwen3.5/3.6，dense + MoE）+ `enable_prefix_caching=1` 时启用。`enable_prefix_caching=0`、非 GDN 模型路径行为不变；KDA 的 PC 开关已放开（见 F9）。训练路径不涉及。

### E. 行为不变量（invariants）
- I1 **开关等价**：`enable_prefix_caching=0` 或未注册 `"SWA-cache"` 布局 ⇒ `snapshot_layout==nullptr`、两张任务表恒空、`InvokeGdnSnapshotTasks` 立即 return，GDN 前向的显存读写序列与接入前一致
- I2 **kernel 无感知**：kernel 入参中不含快照池地址；快照地址只出现在 host 侧 D2D helper 与 layout 寻址里
- I3 **发布边界**：只有 `pos % 64 == 0` 的位置进发布表；非 MTP prefill 只发布 `end_state_pos`，MTP decode 按 `skip+1+j` 逐 token 判定
- I4 **恢复一次**：恢复只在 `gdn_restore_pending && skip>0` 且 `skip/64-1` 有绑定快照槽时发生；`gdn_restore_pending` 由一次性 latch（`gdn_restore_attempted`）取反，每请求每对象最多恢复一次
- I5 **清零契约**：prefill 侧 `needs_clear = (skip==0)`；decode 侧恒不清零
- I6 **盖章安全**：GDN 一轮 update 只有最末新满块（`block_index == filled_block_num-1`）盖 content-fixed 章，非 GDN 恒盖（原语义）；任何无快照内容的块不得被盖章
- I7 **合并安全**：GDN 下 merge 且 dst 无 SWA 绑定时释放 src 快照（`SetReclaimable` + `FreeSWABlock`），不 Transfer、不盖章
- I8 **非 GDN 零变更**：dsv4 / 无 SWA 路径的 Transfer 分支与盖章行为同接入前
- I9 **几何一致**：GDN 下 `block_token_num == 64 == kGdnChunkSize`、`sliding_window_size == 1`；快照块 = 每 GDN 层（conv 行 + 单行 rec）
- I10 **kNextN 隔离**：`run_mode==kNextN` 不构建 GDN prefill meta（不清零、不发布）；paged 侧不受该 gate 影响

### F. 功能分支（functional_branches）
- F1：PC 命中首轮（`skip>0` 且有绑定快照）→ restore 任务 + `has_initial=1`，不清零，从快照断点续算
- F2：fresh prefill（`skip==0`）→ 无 restore 任务，清零从头算
- F3：chunked 续块（`skip>0` 且非命中）→ 不清零，从上 chunk 末态续；末态在 64 边界时发布
- F4：MTP decode（`StateVersions()>1`）→ 逐 token 物化 `1+mtp` 个版本行（行 j → 快照行 0；conv 取列 `[j, j+KW-2]` 左移进快照列 `[0..KW-2]`）
- F5：非 MTP decode → 只物化末态一行
- F6：prefill 截断 —— `seq_token_num % 64 != 0 && seq_token_num >= 64 && boundary >= shared+1` 时截到本步最后一个 64 边界并置 `is_last_prefill_step=false`；截后无 token 不截
- F7：合并到无快照的 dst（GDN）→ 释放 src，dst 保持无 SWA
- F8：kNextN 草稿步 → flash builder 早退（不清主请求 conv 行）
- F9：KDA / 非 GDN linear-attn → PC 开关放开（不再静默关闭）；无 state 快照，命中只复用 KV
- F10：PC 关的 GDN → 任务表恒空，快照池是否仍建见 §H / §K

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: 手工几何（非 MTP 与 MTP 两套布局）下 publish（working → 快照）/ restore（快照 → working）逐段对拍，含 MTP 的行/列错位语义
  expect: 非 MTP 整槽 `[conv|rec]` 段逐字节相等；MTP rec 取 `src_row` 行、conv 取列 `[src_row, src_row+KW-2]` 左移，restore 回到行 0 / 列 0 起
  covers: I2、I3、F4、F5
  check_type: unit
  check_id: Qwen35GdnSnapshotTaskTest.PublishRestoreBothLayouts
- id: T02
  scenario: GDN 下提交长度跨过块边界（`4*block_token_num + 1`）后检查最末新满块的 content-fixed 章
  expect: 最末新满块被盖章（`IsSWABlockValid == true`）；**非末块不得被盖章**（反向断言，与 `use_linear_attn_` 生效互锁 ⇒ 可防"恒盖章语义下假绿"）；旧判据（停在块倍数）下会漏盖
  covers: I6、F7
  check_type: unit
  check_id: PrefixCacheManagerGdnTest.CrossingBoundaryStampsLastFilledBlock
- id: T03
  scenario: 全量回归（6 个 target）
  expect: `cache_manager` 108 / `cache_layout` 68 / `continuous_batching` 16 / `schedule_config_parser` 86 / `qwen3_5` 6 全绿（`model_input` 9 例为环境性失败：缺 `/model/llama-hf/7B` fixture，与本次改动无关）
  covers: I8
  check_type: unit
- id: T04
  scenario: 35B 受控单发，MTP-on vs MTP-off 逐字节
  expect: 16/16 token 逐字节一致（实测通过）
  covers: I5、I10、F8
  check_type: manual
  check_id: /root/run_ctl_35b.sh
- id: T05
  scenario: 220 bench，35B PC-on（conc 8）
  expect: exact 35/220、lev 0.2963、rouge 0.6682（实测：优于此前 PC-on 的 31/0.3038/0.6631，与 MTP-off 参照持平）
  covers: I1、I4、F1、F2、F3
  check_type: sandbox
- id: T06
  scenario: 220 bench，27B PC-on
  expect: exact 51/220、lev 0.2292、rouge 0.7402（实测：27B 历史最好）
  covers: F1、F2、F3
  check_type: sandbox
- id: T07
  scenario: 长 prompt 多 chunk 的命中路径（B2）
  expect: 命中且冷热输出逐字节一致
  covers: F3、I3
  check_type: sandbox
  check_id: [待补] 会话内手工验证过，未固化成用例
- id: T08
  scenario: dsv4 MTP 冒烟（`kNextN` 通道接上后其 C4 indexer / mqa `noncausal` gate 首次生效）
  expect: dsv4 MTP 路径不回归
  covers: I10
  check_type: manual
  check_id: [待补] 需 dsv4 环境

### H. 资源/硬件约束（resource_constraints）
- 快照池复用 SWA 块池，沿用既有算式：`effective_block_size = kv_block_size + swa_block_num_ratio × swa_block_size`（`swa_block_num_ratio` 默认 0.1）；快照块字节 = GDN 层数 ×（conv 行 + 单行 rec）
- **观察**：GDN 模型只要注册了 `"SWA-cache"` 布局就会建池（engine 判据含 `use_linear_attn`），与 `enable_prefix_caching` 开关**无关** ⇒ PC 关时也存在这份按 ratio 计的显存开销（见 §K）
- D2D 拷贝：每个发布/恢复点 = 每 GDN 层 1~2 次 D2D memcpy（MTP 下 conv 走 `Memcpy2DAsync`），走主计算流，开销与层数线性
- 工作槽池容量 = `max_batch_size × max_pp_batch_num`，**顶格即 abort**（`CompressorSlotResource: free_slot pool exhausted`，已知非本次引入）—— 压测须留余量

### I. 回退方案（rollback）
1. 运行时（首选）：yaml `setting.cache_manager.enable_prefix_caching: false` ⇒ 任务表恒空，等价接入前行为
2. 模型侧：改用非 GDN 模型，或关闭 MTP
3. 代码回退：放弃 WIP（本次 22 文件**未提交**，按团队规范 stash / checkout 即回 master）

### J. 风险备注（risk_notes）
- **盖章判据曾在本 WIP 内迭代出错**：出现过 `<=` 版本（会给无快照的块盖章 ⇒ 假命中），已修回等值语义；T02 用例锁定该回归
- **同实例重复 Initialize**：GDN 下 mamba / swa 分配器 manager 可能是同一实例，重复 `Initialize` 会覆盖 `allocator_groups_` 造成泄漏（本次已加同实例守卫）
- **快照池在 PC 关时也建**（§H）—— 是否要按 PC 门控待定
- **dsv4 侧连带影响**：`kNextN` 通道接上后其 C4 indexer / mqa `noncausal` gate 首次生效 ⇒ 需补 dsv4 MTP 冒烟（T08）
- **长 prompt 多 chunk 命中未固化**（T07）：会话内验证过长 prompt 重复命中且冷热输出逐字节一致，但没有回归守护
- **MTP>1 未验证**：历史已知 GDN 只支持 `mtp_step_num=1`（5 处硬编码），本次未扩展
- **rebase 风险（流程侧）**：master 无 qwen3_5 支持，本 WIP 若 stash/rebase，冲突解错会把「无 qwen3_5」版本覆盖回来

### K. 需要人确认的点（待确认清单）
- [x] [BLOCK] 主类型是否 `feature` — 用户 09-14 确认（交叉动机 bugfix 写入 §B）
- [x] [BLOCK] 主子域是否 `cache_manager`、cross 是否 `[models, scheduler]` — 用户 09-14 确认
- [x] [?] GDN 在 PC 关时是否仍要建 SWA 快照池（省显存 vs 复用 dsv4 路径的简单性）
- [x] [?] 是否把 MTP `kNextN` 修复与盖章判据拆成独立需求目录归档（当前与本特性同目录、写入 §B）
- [x] [?] 长 prompt 多 chunk 命中（T07）是否补 e2e 固化
- [x] [AUTO?] TAPD 单 — (N/A) → AI默认：本次为会话口述、无 TAPD；如需同步可用 `sync-tapd.py --create` 补建
