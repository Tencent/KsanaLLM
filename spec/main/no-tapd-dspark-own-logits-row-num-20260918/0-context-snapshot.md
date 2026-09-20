# 0-context-snapshot — DSpark own_logits_row_num 收窄修复

## 0. Summary Card【必读】
- 检索是否命中：部分命中；命中文档数：5（DSpark 关键词），其中与本修复直接相关 2 篇
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/5.1. 执行器流水线.md` — 相关原因：描述 Forward 后 frozen 请求快照与 `frozen_logits_offsets` 机制（本修复的采样寻址依赖） — 结论摘要：fast path 下采样用 `frozen_forward_reqs`，慢路径（含 DSpark per-step Sampling 调用）用 `frozen_logits_offsets[i]` 作为采样行偏移。
- `ai_docs/code_wiki/5.2. 采样算法与投机解码.md` — 相关原因：投机解码采样主文档 — 结论摘要：覆盖 MTP/EAGLE3 采样流程；**未提及 DSpark per-step 采样布局**，对本修复无直接约束。
- [design 补充] `ai_docs/code_wiki/3. 推理引擎与运行时.md` / `5. 执行器与采样解码.md` / `8. 模型与算子框架.md` — 相关原因：DSpark 关键词命中 — 结论摘要：仅架构级描述，无 own_logits_row_num 细节，低相关未展开。
- **`own_logits_row_num` 关键词在 ai_docs 全库 0 命中**——!2056（BatchShared 采样 gather 优化）的字段拆分语义尚未回流知识库，本 snapshot 的 §B 结论以代码为准（`executor_infer_request.h:89-95` 注释、`sampler.cpp:698-712`）。

## B. 关键结论（供 go 编码遵守）【必填】
- `own_logits_row_num` 是 device logits buffer 的**物理行数**：sampler 按 `bs += own_logits_row_num` 累加（`sampler.cpp:698`）并做 `offset + own_logits_row_num <= capacity` 容量检查与逐行索引（`sampler.cpp:706-712,737`）；`sampling_token_num` 是逻辑输出位置数，二者**必须同点同值**（普通生成路径恒等，见 `executor_infer_request.h:89-95` 字段注释）。
- `BuildModelInput(kMain)` → `ReorderInferRequests`（`model_builder.h:90`）会把 `own_logits_row_num` 重置为 `ComputeExecutionSamplingTokenNum(req)`（无 `logits_custom_length`/无共享前缀时 = `sampling_token_num`）——**任何在 step 粒度收窄 `sampling_token_num` 的调用方，都必须在其后同步收窄 `own_logits_row_num`**（DSpark 本次回归的根因）。
- DSpark 的 block forward logits 布局是 step-major `[block_size, batch_size, V]`；per-step 采样用 `frozen_logits_offsets[i]=i` 选当前 step 块的第 i 行，读且只读 1 行。
- `model_input.cpp:1564-1569` 的收尾断言要求 `total_sampling_token_num_ == Σ own_logits_row_num`（兜住 model_builder / model_input / sampler 三处口径漂移）——block forward 阶段 `own_logits_row_num` 必须保持 `block_size`，收窄只能发生在 Forward 之后的采样循环内。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- !2056 后 kDSpark run_mode 下 `BuildSamplingRequest` 走**非 frozen 分支**（`executor_infer_request.cpp:388`，直接取 `ExecutorInferRequest` 现值） — 假设：该分支判定稳定，修复在 `ExecutorInferRequest` 层面赋值即可对 sampler 生效 — 影响：若未来 kDSpark 改走 frozen 分支（读 `frozen_forward_reqs`），修复点需迁移到 forward 固化前，否则修复失效。
  - **[已核实：frozen 分支当前与 DSpark 配置互斥，不可达]** frozen（`frozen_forward_reqs`）仅在 **FastPath / executor build-ahead** 开启时被填充（`model_executor.cpp:79-80`，`FastPathController::IsEnabledAtStartup()` 为真）。`FastPathController::InitializeAtStartup`（`fast_path_controller.cpp:33-121`）的启用前置**要求投机解码全关**：`enable_executor_build_ahead=true` **且** `enable_speculative_decoding=false` **且** `mtp_step_num==0`、`ptp_step_num==0`、`eagle3_step_num==0`（另含 scheduler=DEFAULT/EVENT_DRIVEN、非 PD 分离、非 prefix/flexible caching、非 xgrammar 等）。而 DSpark 的启用条件是 `dspark_block_size>0`，且 `schedule_config_parser.cpp:1216-1229` 强制 **`mtp_step_num==0` ⇒ 清零 `dspark_block_size`（关闭 DSpark）**、`dspark_block_size = mtp_step_num`——即 **DSpark ⟺ `mtp_step_num>0`**。二者对 `mtp_step_num` 的要求（==0 vs >0）直接冲突 ⇒ **开启 DSpark 时 FastPath 必被 `MarkDisabled`，`frozen_forward_reqs` 恒空，DSpark 全程走 live 路径**。故本修复的 live 赋值即已充分；frozen 侧属"潜伏且当前不可达"。
  - **[frozen 越界与 !2056 无关，是先于 !2056 的潜伏 bug]** frozen 分支里 `sampling_token_num` 与 `own_logits_row_num` **都**取自 build 时固化的快照（`executor_infer_request.cpp:379-380`），per-step 循环只改 live 对象、从不刷新快照。故 !2056 之前 sampler 消费 `sampling_token_num` 时，frozen 快照同样冻在 `block_size` → **同样的越界读**；!2056 只是把"被消费的过期字段"从 `sampling_token_num` 换成 `own_logits_row_num`，并未引入 frozen bug。两版本均因 FastPath 与投机解码互斥而未触发。
  - **触发条件与前瞻处理**：仅当**解除上述 `mtp_step_num` 互斥约束**（放开"build-ahead + 投机解码共存"）时，frozen 路径才对 DSpark 可达、此潜伏越界才会显形。届时须让 per-step 循环同步收窄 frozen 快照的行数（`frozen_forward_reqs[i].own_logits_row_num/​sampling_token_num = kStepGenerateTokenNum`，紧邻 `frozen_logits_offsets[i]=i` 写入处；注意其为 reorder 后顺序，须与偏移数组对齐），或改用 run_mode 级钳制（sampler 出口按 `run_mode==kDSpark` 强制每请求 1 行，对 live/frozen 两副本一并覆盖）。放开该约束的 review 须回到此条核对。
- 修复后端到端 DSpark 接受率恢复水平 — 假设：恢复至 !2056 合入前的基线 — 影响：若仍有偏差，可能存在 !2056 引入的其它 DSpark 回归点，需另立需求排查。

## D. 供 review 核对的约束清单【必填，可为空】
- CONST-1：修复赋值必须位于 `BuildModelInput` / `ModelExecutor::Forward` **之后**（step 采样循环内），不得改变 block forward 阶段的 `own_logits_row_num`（否则触发 `model_input.cpp:1564` 收尾断言漂移）。
- CONST-2：per-step 采样前两口径同步：`sampling_token_num == own_logits_row_num == kStepGenerateTokenNum`（=1，`configure/environment.h:23`）。
- CONST-3：取值必须用常量 `kStepGenerateTokenNum`，不得硬编码 `1`。
- CONST-4：不改变 `frozen_logits_offsets[i]=i` 的 step-major 寻址及 `sampling_token_num` 既有赋值。
- CONST-5：不触碰 kMain / kNextN（MTP/EAGLE3）路径与 `SamplingRequest` / sampler 的字段消费逻辑（本修复零侵入）。
