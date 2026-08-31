---
spec_version: "1"
spec_type: change
id: "1070131059124249254"
status: draft
subdomain: cache_manager
cross_subdomains: [models, scheduler]
complexity: L
work_type: feature
---

> TAPD：[【[feat] Support batch shared】](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059124249254)（workspace `70131059` / story `1070131059124249254`）
> 反写说明：本澄清由已合入提交 `fafa03280ae9920e3b459f0029b7ad842ed7ac79`（`[feat] Support batch shared`）回溯，描述**已落地行为**，不是待开发需求。按「跨 2~3 子域 + 新增分支逻辑 + flag-gated 向后兼容」定为 L（影响面模块数维度触及 XL，声明于此前）。`work_type=feature` 按提交 `[feat]` 前缀与用户确认落地。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）

次要动机：减少同批次重复前缀计算以提升吞吐（perf 成分）。主类型仍是 feature——新增了 `BatchSharedTrie`、`CacheManagerInterface` 方法、config flag 与 model_input/attention/model 集成路径。

### B. 目标（goal）

问题：同一批次（batch）内多个请求经常共享相同的前缀 token 序列（如相同 system prompt、few-shot 模板）。原先每个请求对这些重复前缀 token 独立做 embedding lookup、attention、lm_head 计算，造成冗余计算与显存带宽浪费。

**在同批次内检测共享前缀（基于 Trie），构建 shared↔full 索引映射，使共享前缀只计算一次、再通过 gather/scatter 恢复各请求的完整序列，从而减少同批次重复前缀的冗余计算。**

### C. 非目标（non_goals）

- 不支持 NPU（Ascend）——config 强制关闭并 warning
- 不支持视觉模型（visual model）——config 强制关闭并 warning
- 不支持 MLA 模型——config 强制关闭并 warning
- 不与 flexible caching 同时使用——`PrepareBatchShared` 检测到 `enable_flexible_caching` 时提前返回
- 不与 input refit 同时使用——`PrepareBatchShared` 检测到 `cpu_input_refit_tensor.emb_tensors` 非空时提前返回
- 不改变跨批次的 prefix cache（`enable_prefix_caching`）语义；二者正交，可同时开启

### D. 影响面（impact_surface）

`csrc/cache_manager/batch_shared/batch_shared_manager.cpp`、`csrc/cache_manager/batch_shared/batch_shared_manager.h`、`csrc/cache_manager/batch_shared/batch_shared_manager_test.cpp`、`csrc/cache_manager/base_cache_manager.h`、`csrc/cache_manager/cache_manager_interface.h`、`csrc/cache_manager/direct_cache_manager.cpp`、`csrc/cache_manager/direct_cache_manager.h`、`csrc/cache_manager/prefix_cache_manager.cpp`、`csrc/cache_manager/prefix_cache_manager.h`、`csrc/cache_manager/CMakeLists.txt`、`csrc/configure/schedule_config_parser.cpp`、`csrc/configure/schedule_config_parser.h`、`csrc/models/base/model_input.cpp`、`csrc/models/base/model_input.h`、`csrc/models/base/model_input_test.cpp`、`csrc/models/common/common_model.cpp`、`csrc/models/common/common_model.h`、`csrc/models/bge_reranker_minicpm/bge_reranker_minicpm_model.cpp`、`csrc/models/bge_reranker_minicpm/bge_reranker_minicpm_model.h`、`csrc/modules/attention/common_attention.cpp`、`csrc/modules/attention/common_attention.h`、`csrc/runtime/forward_request.h`、`csrc/runtime/infer_request.h`、`csrc/batch_scheduler/strategy/continuous_batching.cpp`、`csrc/batch_scheduler/strategy/continuous_batching_test.cpp`、`csrc/layers/ascend/gather_first_dim_layer.cpp`、`csrc/models/qwen/qwen_test.cpp`、`examples/ksana_llm.yaml`

### E. 行为不变量（invariants）

- `enable_batch_shared=false`（默认）时，`PrepareBatchShared` 立即返回，所有行为与改动前完全一致（无 tensor 分配、无 gather/restore）
- 共享前缀 token 只计算一次；所有共享该前缀的请求通过索引映射获得正确结果
- gather（full→shared）与 restore（shared→full）对称：当 batch shared 激活时 `shared_idx_from_full.size() != full_idx_from_shared.size()`（前者不含被共享的 token，后者含全部 token）；当二者 size 相等时 batch shared 未激活，跳过 gather/restore
- batch shared 与 flexible caching、input refit 互斥——检测到任一活跃时 `PrepareBatchShared` 提前返回
- NPU / 视觉模型 / MLA 模型不论 config 如何设置，`enable_batch_shared` 均被强制置 false

### F. 功能分支（functional_branches）

- F1：禁用（默认）——`PrepareBatchShared` 立即返回，无 tensor 操作
- F2：启用但批次内无共享前缀——`input_shared_list.back()==0`，清空映射后提前返回
- F3：启用且批次内有共享前缀——构建 `shared_idx_from_full` / `full_idx_from_shared`，H2D memcpy，在 `LookupEmbedding`（after）、`CommonAttention`（before+after）、`LmHead`（before）执行 gather/restore
- F4：启用但 `enable_flexible_caching=true`——跳过（提前返回）
- F5：启用但 input refit 活跃（`emb_tensors` 非空）——跳过（提前返回）
- F6：NPU 平台（`ENABLE_ACL`）——config 强制 false + warning
- F7：视觉模型——config 强制 false + warning
- F8：MLA 模型——config 强制 false + warning

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: BatchSharedTrie 首次插入不产生 shared_ids 输出
  expect: output.shared_ids 为空
  covers: F2
  check_type: unit
  check_id: BatchSharedTrieTest.BasicInsertion

- id: T02
  scenario: BatchSharedTrie 重复路径插入返回先前 id
  expect: 第二次插入 output.shared_ids 含第一次的 id
  covers: F3
  check_type: unit
  check_id: BatchSharedTrieTest.DuplicatePathInsertion

- id: T03
  scenario: BatchSharedTrie 多请求复杂共享（部分前缀重叠）
  expect: output3.shared_ids 含两个 id（均指向 req 1）
  covers: F3
  check_type: unit
  check_id: BatchSharedTrieTest.ComplexInsertion

- id: T04
  scenario: BatchSharedTrie 与 prefix cache 交互（start > 0 时只共享非 prefix 部分）
  expect: output3.shared_ids 含两个 id（均指向 req 2，非 req 1）
  covers: F3、F2
  check_type: unit
  check_id: BatchSharedTrieTest.PrefixCacheInsertion

- id: T05
  scenario: PrepareBatchShared 在 input_refit 活跃时跳过
  expect: shared_idx_from_full / full_idx_from_shared 被清空
  covers: F5
  check_type: unit
  check_id: ModelInputTest.PrepareBatchSharedTest (case 1)

- id: T06
  scenario: PrepareBatchShared 在 flexible_caching 开启时跳过
  expect: shared_idx_from_full / full_idx_from_shared 被清空
  covers: F4
  check_type: unit
  check_id: ModelInputTest.PrepareBatchSharedTest (case 2)

- id: T07
  scenario: PrepareBatchShared 正常处理 shared_req_ids（两个请求共享前缀）
  expect: shared_idx_from_full=[0,1,2,5]、full_idx_from_shared=[0,1,2,0,1,3]
  covers: F3
  check_type: unit
  check_id: ModelInputTest.PrepareBatchSharedTest (case 3)

- id: T08
  scenario: PrepareBatchShared 处理乱序 shared_req_ids
  expect: 映射正确反映乱序共享关系
  covers: F3
  check_type: unit
  check_id: ModelInputTest.PrepareBatchSharedTest (case 4)

- id: T09
  scenario: Qwen FP16 forward 全链路在 batch shared 开启下正确出 token
  expect: greedy 采样输出与关闭 batch shared 时一致
  covers: F3、I1（结果正确性不变量）
  check_type: unit
  check_id: QwenTest.ForwardFP16WithBatchSharedTest

### H. 资源/硬件约束（resource_constraints）

- 开启时额外分配两个 device tensor（`shared_idx_from_full_tensor` / `full_idx_from_shared_tensor`），各 `max_token_num * int32` 字节
- 仅 GPU（NPU 强制禁用）
- 索引映射在 CPU 构建后 H2D memcpy；大批次下 prefix sum 循环增加 CPU 开销
- yaml 注释称可与 prefix cache、split fuse 一起使用，不可与 flexible cache、mla 一起使用

### I. 回退方案（rollback）

1. 运行时关闭：yaml 设 `enable_intra_batch_prefix_cache: false`（默认即 false）；`PrepareBatchShared` 提前返回，无行为变化
2. 配置回退：删除/注释 yaml 中该 setting
3. 代码回退：revert `fafa03280ae9920e3b459f0029b7ad842ed7ac79`（范围大，优先用开关）

### J. 风险备注（risk_notes）

- `PrepareBatchShared` 中 `shared_actual_index` 的算术（涉及 `prefix_cache_len`、`shared_token_len`、`input_offset`、`input_prefix` 差值）较复杂；off-by-one 会导致静默错误结果而非崩溃
- `ForwardRequest::shared_req_ids` 是裸指针（`const std::vector<int64_t>*`），生命周期由 `InferRequest` 持有；悬挂指针导致 UB
- `BatchSharedTrie` 不在批次间自动清理，必须由 scheduler 调 `ClearBatchShared()`；漏调会把上一批次的共享关系带入当前批次
- gather/restore 在 3 处（embedding after、attention before+after、lm_head before）执行；新增模型层若绕过这些点会破坏对称性
- yaml key `enable_intra_batch_prefix_cache` 与代码字段 `enable_batch_shared` 名称不同；改任一侧不同步更新会静默禁用

### K. 需要人确认的点（待确认清单）

- [x] [BLOCK] 主类型是否 feature — 按提交 `[feat]` 与用户确认落地为 feature
- [x] [BLOCK] 主子域是否 cache_manager — 按 `ai_docs/modules.md` 关键词匹配与用户确认落地；交叉 models / scheduler
- [x] [BLOCK] 复杂度是否 L — 用户确认 L（模块数维度触及 XL，已在文档顶部声明）
- [x] [?] TAPD 单 — [【[feat] Support batch shared】](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059124249254)（workspace `70131059` / story `1070131059124249254`）
- [ ] [?] batch shared 是否已进入生产灰度，仍属实验阶段
- [ ] [AUTO?] 是否有 NPU / MLA / Visual 后续支持计划 — (N/A) → AI默认：提交无证据，假设定为延后
