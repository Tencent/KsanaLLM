---
spec_version: "1"
spec_type: change
id: "1070131059135440467"
status: draft
subdomain: models
cross_subdomains: []
complexity: L
work_type: feature
---

> 复杂度定档说明：按「影响面文件数」（7.2/8.1/8.2 共 3 个文档文件）维度定为 **L**；其余维度（子域数=1、改动性质=文档、无兼容负担）均指向 M。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增交付物：ai_docs 知识库文档更新）
（本质为"对已完成实现补充文档"，无代码改动；若后续发现文档内容与代码矛盾需要改码，则升级为 bugfix，另行澄清）

### B. 目标（goal）

现状背景：TAPD-1070131059135440467【自身建设】多机 EP 场景不再强制开启 DP。分支 `dev_260702_DeepEP_without_DP`（提交 4c53fa33「重构 DP 与多机 EP 作用域」及后续）已实现：Attn 阶段用 TP 分卡，之后通过 Split 切分到局部 EP 节点，经过 MoE 后 Gather 汇总；当 DP=1 时，每个 TP rank 只计算自己 1/TP 的 token 切片（routed 走 `SplitMoEInputByToken`/`GatherMoEOutput`，shared expert 走 `CommonMlp` token 切片 + AllGather），全程走 token-parallel MoE 路径。

问题：`ai_docs/code_wiki/` 知识库仍停留在"强制开启 DP"的旧世界——`7.2 四类并行策略.md` 第 3 章 EP/DeepEP 描述中完全没有 token-parallel MoE（Split/Gather、触发条件、DP=1 场景）的内容，第 2.2 与第 5 章也把 DP 描述为 EP 前置必开维度；`8.1 模型框架与实现.md`、`8.2 算子封装与硬件后端.md` 的 MoE 相关章节也可能存在与当前实现不符的表述。知识库过期会让后续需求（ai-clarify 检索）与新人读到错误架构描述。

**目标：将 `7.2 四类并行策略.md` 的 EP/DeepEP 章节（第 3 章）重写为"多机 EP 不再强制 DP、DP=1 时走 token-parallel MoE"的新世界描述，同步改述第 2.2 与第 5 章中"DP 为 EP 前置必开"的表述，并核对改述 `8.1`/`8.2` 关联章节，使 ai_docs 知识库与当前分支实现一致。**

### C. 非目标（non_goals）
- 不改业务代码（分支已有实现保持不动，本次纯文档交付）
- 不动代码内注释（`base_moe_layer.h` 等已有较完善注释，维持现状）
- 不新增 ai_docs 知识库文件（只在现有 `code_wiki` 文件内重写/增补）
- 本次不解决 7.2 之外其他知识库文件可能存在的旧表述残留（如 1.2、7.1），留待 ai-reflect 反哺

### D. 影响面（impact_surface）
- `ai_docs/code_wiki/7.2. 四类并行策略.md` — 第 2.2（DP 描述）、第 3 章（EP/DeepEP，重写主体）、第 5 章（多维叠加拓扑）
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — MoE 模型公共实现相关节（如与新逻辑冲突则改述）
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — MoE 层工厂相关节（如与新逻辑冲突则改述）
- 文档依据代码（不修改，仅供核对）：`csrc/layers/base_moe_layer.h/cpp`、`csrc/models/deepseek_v3/deepseek_v3_model.cpp/h`、`csrc/models/deepseek_v4/deepseek_v4_model.cpp/h`、`csrc/distributed/expert_parallel/deepep_wrapper.cpp`

### E. 行为不变量（invariants）
- 文档对 token-parallel MoE 触发条件的描述必须与 `BaseMoeLayer::IsTokenParallelMoeEnabled()` 一致（`SupportsTokenParallelMoe() && dp_size_==1 && using_deepep_ && !low_latency_mode_ && tp>1`）
- 文档对 Split/AllGather 几何的描述必须与实现一致：chunk = ceil(num_tokens/tp)、每 rank 从 `rank % tp` 处取切片、不可整除时尾部零填充、AllGather 后截断回 original_num_tokens
- 文档不得保留"强制开启 DP"的旧表述（须删除或改述为"不再强制"）
- 8.1/8.2 改述后与 7.2 新描述自洽，不得互相矛盾

### F. 功能分支（functional_branches）
- token-parallel 生效路径：DP=1 + DeepEP + 非 low-latency + TP>1 → routed 走 `TokenParallelMoeScope`（Split→专家计算→GatherMoEOutput），shared expert 走 `CommonMlp` token 切片 + AllGather
- token-parallel 不生效路径：DP>1 / 非 DeepEP / low-latency / TP=1 → 走原 DP 语义路径，文档须保留对该路径的描述
- token 数不可整除 TP：尾部零填充以满足 ncclAllGather 等长要求，AllGather 后仅回拷真实 token 并截断
- DeepEP dispatch recv 越界：`CheckDispatchRecvRows` 检测 recv_rows 超出 `dispatch_recv_capacity_rows_` 时返回错误（对应 moe_recv_counter 膨胀等错配场景）

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: 核对 7.2 文档中 token-parallel MoE 触发条件描述 vs `IsTokenParallelMoeEnabled()` 代码
  expect: 二者条件完全一致（5 个条件因子逐一比对）
  covers: 不变量 1 / F-1, F-2（生效与不生效路径描述）
  check_type: manual
  check_id: null
- id: T02
  scenario: 核对文档中 Split/AllGather 几何描述（chunk 计算、零填充、截断）vs `base_moe_layer.cpp` 实现
  expect: 公式与行为一致，无歧义
  covers: 不变量 2 / F-3（不可整除零填充路径）
  check_type: manual
  check_id: null
- id: T03
  scenario: 全文检索 7.2/8.1/8.2 是否残留"强制 DP"/"必须开启 DP"类旧表述
  expect: 无残留；若必须提及历史行为，明确标注"旧版本行为"
  covers: 不变量 3
  check_type: manual
  check_id: null
- id: T04
  scenario: 交叉阅读 7.2 与 8.1/8.2 新描述，检查 EP 语义是否自洽
  expect: 三篇文档对 EP/token-parallel 的描述一致
  covers: 不变量 4
  check_type: manual
  check_id: null

### H. 资源/硬件约束（resource_constraints）
无（纯文档交付，不涉及运行时资源）

### I. 回退方案（rollback）
文档改动随 git 提交，可通过 revert 单个 commit 回退；知识库无运行时开关。

### J. 风险备注（risk_notes）
- 7.2 重写可能牵连兄弟篇引用：其他 code_wiki 文件（如 1.2 核心特性、7.1 集群建簇、12.1 配置体系）可能引用"强制 DP"表述，本次不逐一排查，存在残留旧表述的风险，由 ai-reflect 兜底
- 知识库文档以"分支实现"为准，但分支最终将合入 master；文档按合并后的行为描述，若后续 master 再演进需 ai-reflect 跟进
- 8.1/8.2 是否与新逻辑冲突需在 ai-design 阶段逐节核对确认，当前未逐节比对

### K. 需要人确认的点（待确认清单）
- [x] [?] 除 7.2/8.1/8.2 外，是否顺带检查 1.2 核心特性、7.1 集群建簇等文件中的"强制 DP"表述？（默认：本次不做，留待 ai-reflect）— 已确认（2026-08-27）：本次不做
- [x] [AUTO?] 文档描述以"分支合入 master 后的行为"为准？（默认按合并后行为描述，避免短期二次返工）— 已确认（2026-08-27）：按合并后行为描述
- [x] [AUTO?] 8.1/8.2 仅当发现与新逻辑冲突时才改述，不主动重写无关章节？（默认按需改述）— 已确认（2026-08-27）：按需改述
