# 收尾记录（ai-reflect，无编号产物）

> 需求：spec/models/no-tapd-batchshared-sampling-gather-20260916/ | 反写：分支 `kunlun-gptmoe-opt-0916` vs `master`（8 commits，18 文件，+414/-43） | Date: 2026-09-17

## ai_docs 更新建议清单（最终状态）

> 来源：0-context-snapshot.md §C + 分支 diff | 用户确认：接收 #1 #2，#3 #4 不改动（保持 proposed）

### 1. [done] `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` §6.3「去重/恢复模式」
- 建议内容：更新对称模式——LmHead（before）restore 已删除，dedup 布局贯穿 lm_head/softmax/logits buffer；恢复点移到采样阶段（`Sampler::CopyProbsOutput` 按 `shared_req_ids` gather 概率行 + 结果 token）
- 来源证据：0-context-snapshot §C 第 1 条；`common_model.cpp` diff（删 13 行 restore）、`sampler.cpp` CopyProbsOutput
- 状态：done（已写入，含 §7.3 联动修正与 Sources 补充 `common_model.cpp` / `sampler.cpp` / `model_builder.h`）

### 2. [done] `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` §6.4「配置与平台约束」
- 建议内容：互斥机制更新——input refit 拦截移至 `ModelBuilder::ReorderInferRequests`（batch 级清空全批 `shared_req_ids`）；flexible caching 改为配置期强制 `min_flexible_cache_num=0`；新增「打分+非打分混合批整批关闭」「context 阶段后清 shared_req_ids」两条约束
- 来源证据：0-context-snapshot §C 第 2 条；`model_builder.h` / `schedule_config_parser.cpp` / `continuous_batching.cpp` diff
- 状态：done（已写入）

### 3. [proposed] `ai_docs/code_wiki/5. 执行器与采样解码.md`（采样链路章节）
- 建议内容：补充采样 buffer 双口径——`SamplingRequest` 新增 `own_logits_row_num`（物理行：`logits_offset`/`bs`/容量检查/采样参数按它）与 `shared_req_ids`（跨请求 gather）；`sampling_token_num` 恒为逻辑输出位置数；BatchShared 下 device logits buffer 行数 = Σ own_logits_row_num
- 来源证据：0-context-snapshot §C 第 3 条；`sampling_request.h` / `executor_infer_request.h` / `sampler.cpp` diff
- 状态：proposed（用户指示本轮不改动）

### 4. [proposed] `ai_docs/code_wiki/5.1. 执行器流水线.md`（BuildModelInput 章节）
- 建议内容：`ReorderInferRequests` 职责更新——除重排序与 logits_offset 重置外，新增 BatchShared batch 级激活判据（input-refit / 混合批 → 清空全批 `shared_req_ids`）与 `own_logits_row_num` 收缩计算（logits_offset 改按 own 累加）
- 来源证据：0-context-snapshot §C 第 3 条；`model_builder.h` diff
- 状态：proposed（用户指示本轮不改动）

## 备注

- 本需求为反写建立（代码先于 spec 存在），未走 design/go/verify/review 前置流程（见 meta.yaml.skipped_phases 与 status_history）。
- #3 / #4 如后续需要补写，可直接从本清单取内容；`code_wiki/6.1` §6.3 已先行引用采样 gather 语义，与 #3 内容存在部分重叠，补写时注意去重。
