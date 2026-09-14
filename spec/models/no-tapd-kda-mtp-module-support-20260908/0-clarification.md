---
spec_version: "1"
spec_type: change
id: "kda-mtp-module-support"
status: draft
subdomain: models
cross_subdomains:
  - cache_manager
  - scheduler
complexity: XL
work_type: feature
---

# Kimi Delta Attention 链式 MTP Module 与算子支持

> 需求来源：会话口述。主子域为 `models`，KDA 状态布局兼容与回归保护跨 `cache_manager`，跨轮 committed-state 请求传播跨 `scheduler`。
>
> 复杂度说明：影响 AttentionMeta、Module、NVIDIA Layer、Kernel wrapper、AOT 生成、Cache Layout 回归与测试等至少 6 个模块，按影响面就高定为 `XL`。

### A. 工作类型（work_type）【必填，先于目标】

`feature` — 功能实现（为 Kimi Delta Attention 增加链式 MTP Target Verify 的 Module 与算子能力）。

### B. 目标（goal）

Kimi Delta Attention（KDA）是有状态的递推注意力。链式 MTP Target Verify 一次处理 `S=mtp_step_num+1` 个 token 时，必须顺序计算并保存每个 token 对应的完整 post-state；后续计算需要能够从被选中的候选状态继续，不能始终从固定状态槽开始。

当前目标模型本身没有可用的 MTP draft 层，因此本阶段不具备整模型端到端 MTP 的验收条件。

**在保持既有 KDA State Layout 与普通 prefill/decode 行为不变的前提下，为 KDA causal-conv、recurrent delta attention 和 gated RMSNorm 链路补齐链式 MTP Verify 能力，同时把 accepted draft 数形成的 committed-state 版本从 Verify 结果稳定传播到下一轮 `ForwardRequest`；以 KDA Module/算子及状态传播单测证明 Verify 输出、候选状态和选中状态后的续算与逐 token decode oracle 一致。**

### C. 非目标（non_goals）

- 不实现或宣称 Kimi 整模型 MTP 可用；不新增 draft/NextN 模型层，不恢复 `KimiK3Model` 的 KDA production dispatch，也不做服务级端到端验收。已有 MTP Verify 的 accepted count 到下一轮 KDA source version 的请求状态传播属于本期范围，但不等价于整模型可用。
- 不支持 tree/Eagle Verify、可变 draft 长度，或 KDA 与 PTP、Trie、ASR、DSpark 等其他 speculative decoder 的组合。
- 不支持 Prefix/Flexible/Global Cache、P/D transfer、remote loading、offload 或 KDA state snapshot/restore；相关 Cache 能力尚未完成。
- 不支持非 NVIDIA 后端、量化或非 BF16 激活路径；不做 Kimi 其他模型变体的兼容扩展。
- 不以吞吐、延迟或显存优化作为首期合入门槛，也不做整模型精度或服务并发验收。
- 不改变 `KDAStateLayout` / `mamba-state` 的块内布局，不采用 conv/recurrent 分池或 MTP 感知的 expanded layout。

### D. 影响面（impact_surface）

- KDA 元数据与状态索引：`csrc/models/kimi_k3/attention_meta/`
- KDA Module 路由与视图切分：`csrc/modules/attention/kimi_delta_attention.{h,cpp}`
- NVIDIA KDA Layer 的 prefill/decode/verify 编排：`csrc/layers/nvidia/kda_attention_layer.{h,cpp}`
- KDA kernel ABI、launcher 与单测：`csrc/kernels/nvidia/kda_kernel_wrapper.{h,cpp}`、`csrc/kernels/nvidia/kda_kernel_wrapper_test.cpp`
- KDA Triton/AOT 源码、生成清单与产物：`3rdparty/LLM_kernels/csrc/kernels/nvidia/kda/`、`csrc/kernels/nvidia/kda/`
- Module 数值与状态滚动单测：`csrc/modules/attention/kimi_delta_attention_test.cpp`
- committed-state 发布与 scheduler/executor 镜像：`csrc/runtime/speculative/mtp/mtp_decoder_adapter.{h,cpp}`、`csrc/engine/model_driver.{h,cpp}`、`csrc/runtime/{infer_request,executor_infer_request,sampling_output,schedule_output}.*`
- executor 到模型输入的字段复制：`csrc/executor/executor_request_manager.cpp`、`csrc/executor/model_builder.cpp`、`csrc/runtime/forward_request.h`
- 状态传播单测：`csrc/runtime/speculative/mtp/mtp_decoder_adapter_test.cpp`、`csrc/engine/model_driver_test.cpp`、`csrc/runtime/{infer_request,schedule_output}_test.cpp`、`csrc/executor/executor_request_manager_test.cpp`
- Layout 仅做兼容回归保护：`csrc/cache_manager/cache_layout/kda_cache_layout.h`、`csrc/cache_manager/cache_layout/mamba_cache_layout.h` 及对应测试；不得引入功能语义变化
- 不支持组合的 capability/fail-fast 校验入口由 `/ai-design` 在现有模型配置与 AttentionMeta 创建链中定位；仅扩展 committed-state 字段生命周期，不扩展到 draft 模型、完整 Kimi 模型挂接或服务 E2E

### E. 行为不变量（invariants）

- `KDAStateLayout` 的块内层顺序、每层 `conv_state | recurrent_state` 偏移、inactive layer 零大小占位、`mamba-state` 注册名和 recurrent dtype 语义保持不变；`GetBlockCacheSize()` 不得依赖 `mtp_step_num`。
- 每请求物理状态组跨度始终取 `P=mamba_state_buffer.shape[1]`，本轮逻辑候选数取 `S=mtp_step_num+1`，且必须满足 `1<=S<=P`；请求基址、跨请求 stride 和 recurrent `cache_steps` 使用 `P`，不得用 `S` 代替。
- Verify token `t` 的 causal-conv 与 recurrent post-state 必须共同写入同一完整状态版本 `t`；source line 与 destination group 即使共享 allocation，也不得互相越界或破坏未选中的请求组。
- 令 `K=mtp_step_num`、`S=K+1`。若上一轮请求确实携带 MTP draft tokens，Verify 后必须发布 `kda_committed_index=accepted_draft_num`，取值为 `[0,K]`；无 MTP draft 的 `q_seq_len=1` 后处理不得把已有 bookmark 覆写为 0，prefill/recompute 重置则必须显式归 0。
- executor 侧 `MtpDecoderAdapter::Verify` 与 scheduler 侧 `ModelDriver::UpdateSamplingOutput` 是同一 committed version 的两个镜像：前者依据 `DefaultFilterDraftTokens` 返回值发布，后者依据返回的 `GenerationResult.accepted_tokens.size()` 发布；进入下一轮 forward 前，两侧经 full/patch/snapshot 序列化和请求复制后必须一致。
- `q_seq_len=1` 继续走普通 decode，`q_seq_len=S` 才走 chain Verify；关闭 MTP 时既有 KDA prefill/decode 的输出、状态寻址与 AOT artifact 语义保持不变。
- 对相同初态与 token 序列，Verify 的每个输出和候选状态必须与逐 token `q_len=1` oracle 对齐；主要输出最大绝对误差不超过 `2e-2`，选中状态续算与对应 Verify 步输出最大绝对误差不超过 `5e-3`。
- Verify 选中任意候选后可直接执行普通单 token decode，无需拆分、复制或迁移 KDA state。
- 不支持的 q-seq shape、`P<S`、非法 slot/version 及 Cache/speculative 组合必须显式失败，不能静默走错误状态路径或假装整模型 MTP 可用。

### F. 功能分支（functional_branches）

- 普通路径：prefill 与 `q_seq_len=1` decode 沿用既有 KDA 计算和单状态更新。
- Verify 路径：`mtp_step_num=1..5`，即 `S=2..6`，按 `RunVerifyConv -> RunVerifyCore -> RunOutputNorm` 生成全部 token 输出与完整候选状态。
- 物理布局分支：同时覆盖 `P==S` 与 `P>S`；`P>S` 时只写 `[0,S)` 有效候选，保留槽不得跨请求污染。
- 请求组织分支：单请求、多请求、非连续 slot、batch reorder，以及同一 forward 中普通 decode/Verify page bucket 混合时均按真实 token 数切分视图。
- 状态选择与传播分支：accepted draft 数覆盖 `0`、中间值和 `K`；executor/scheduler 两侧发布相同 source version，经 full/patch 请求传输后，继续 Verify 或切回普通 decode 均从被选中的完整状态继续；无 MTP draft 保留原值，prefill/recompute 归 0。
- 兼容分支：MTP 关闭时原 KDA 与非 KDA Mamba Layout/registry 行为不变。
- 失败分支：不支持的 shape、容量、状态索引、Cache 或 speculative decoder 组合在初始化、Builder 或 Layer 边界 fail-fast。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: Layout regression fence，分别设置 `mtp_step_num=0/1/3/5`，检查 block size、逐层 conv/recurrent offset、inactive layer placeholder、nextn layer inclusion 与 `mamba-state` registry。
  expect: 各组 Layout 结果完全一致，`GetBlockCacheSize()` 与 MTP 步数无关，原有 recurrent dtype 语义不变。
  covers: Layout 不变量、MTP 关闭兼容分支。
  check_type: unit
- id: T02
  scenario: Conv/recurrent Verify kernel 使用同一 allocation，覆盖 `S=2..6`、`P==S/P>S`、单/多请求、非连续且重排的 request group、source version `0/mid/K`，并在各 segment 前后放置 guard bytes。
  expect: 每个候选 output/state 与逐 token decode oracle 对齐；guard bytes 和其他请求组保持不变；CUDA launch/sync 无错误。
  covers: Verify 路径、物理布局分支、请求组织分支、source/destination alias 与无越界不变量。
  check_type: unit
- id: T03
  scenario: AttentionMeta Builder 构造普通 decode 与 Verify metadata，检查 `state_indices=r*P+version`、destination group、`cu_seqlens=[0,S,...,B*S]`、conv stride 与 recurrent `cache_steps=P`，并注入非法 shape/slot/version/`P<S`。
  expect: 合法输入映射准确；所有非法输入返回明确错误，不发生越界访问或静默 fallback。
  covers: P/S 寻址不变量、普通/Verify/失败分支。
  check_type: unit
- id: T04
  scenario: KDA Module 从相同 prefill state 分别执行逐 token decode oracle 与链式 Verify，连续至少三轮覆盖候选选择模式 `0 -> mid -> K`、`K -> 0 -> mid`，并在 Verify 后切回普通 decode；另测 decode/Verify 混合 page buckets。
  expect: 全部 Verify token 最大绝对误差 `<=2e-2`；选中状态续算与对应 Verify 步最大绝对误差 `<=5e-3`；token view offset 无错位。
  covers: 数值不变量、状态选择分支、跨轮 Verify 与普通 decode 切换分支。
  check_type: unit
- id: T05
  scenario: AOT generator 与 wrapper ABI 一致性检查，并在 NVIDIA H20/SM90a 上加载所需 BF16/FP32-state artifacts，覆盖 chain Verify 所需的 runtime block stride。
  expect: 生成参数列表与 C++ launcher 完全一致，artifact 可加载，kernel launch/sync 成功且无参数错位。
  covers: 算子开发支持、AOT ABI 风险、目标硬件约束。
  check_type: unit
- id: T06
  scenario: 开启 tree Verify、其他 speculative decoder 或 Prefix/Flexible/Global Cache 等未支持组合，并验证 MTP 关闭后的普通 KDA 回归。
  expect: 未支持组合在进入计算前给出明确错误；禁用 KDA MTP 后原 prefill/单 token decode 测试通过，无状态布局迁移。
  covers: 失败分支、兼容分支与回退方案。
  check_type: unit
- id: T07
  scenario: committed-state 生命周期覆盖 accepted draft 数 `0/mid/K`、无 MTP draft、prefill/recompute reset，并依次检查 executor Verify 发布、`GenerationResult` 返回、scheduler 发布、ScheduleOutput full/patch/snapshot、executor patch 应用及 `ForwardRequest` 复制。
  expect: 两个发布点和所有请求镜像在下一轮 forward 前得到同一 `[0,K]` 版本；无 draft 不覆写 bookmark，reset 后为 0；超界版本在 AttentionMeta/Layer launch 前明确失败。
  covers: accepted-state 传播、镜像一致性、重置语义、序列化与状态选择分支。
  check_type: unit

### H. 资源/硬件约束（resource_constraints）

- 首期目标为 `Kimi-Linear-48B-A3B-Instruct` 对应的 KDA 配置，NVIDIA H20/SM90a，BF16 activation/conv state，recurrent state 沿用模型配置且当前默认 FP32。
- 仅支持 chain Verify、`topk=1`、`mtp_step_num=1..5`、causal-conv width `W=4`；必须满足物理状态容量 `P>=S`。
- 测试环境必须提供与 wrapper ABI 匹配的 KDA AOT artifacts；缺失 artifact 的非目标环境可显式 skip，但 H20 验收环境不得以 skip 代替通过。
- TP1/TP2 仅作为 Module/算子 shape 与本地 head 切分覆盖，不代表整模型多卡 MTP E2E 已验收。
- 首期 merge gate 为正确性、Layout 兼容和无 OOB/crash；性能数据可记录，但不是硬门槛。

### I. 回退方案（rollback）

- 通过 KDA MTP capability/config guard 禁用新 Verify 路径，使 KDA 仅接受原有 prefill 与 `q_seq_len=1` decode。
- 禁用时 `kda_committed_index` 保持默认 0 且不影响普通模型；若整项代码回退，可同版本移除 committed-state 请求字段/序列化、AttentionMeta/Module/Layer/Kernel Verify 扩展及对应 AOT artifacts，同时保留原始 `KDAStateLayout` / `mamba-state`。ScheduleOutput 是无版本位置协议，生产端与消费端必须同版本回退。
- 回退不得影响非 KDA 模型的通用 MTP 能力；未支持组合仍保持 fail-fast。

### J. 风险备注（risk_notes）

- 把逻辑候选数 `S` 误作物理 group pitch `P` 会在 `P>S` 或多请求场景跨组写坏状态，且常见 `P==S` 用例无法暴露该问题。
- source/destination 共用状态池时，kernel 若未在 checkpoint store 前完成 source tile/window 读取，会产生隐蔽的候选状态覆盖；必须用 alias、guard region 和多 source-version 测试证明安全。
- recurrent runtime stride 的 Python/Triton 生成端与 C++ wrapper ABI 任一侧漏改都会造成参数错位，可能表现为数值漂移、非法访问或加载期失败。
- executor 与 scheduler 分别发布 committed version；若任一侧使用下一轮 draft 数、无 draft 时误清零，或 snapshot/patch 漏字段，会导致下一轮从错误候选状态继续。两个镜像必须用相同语义做边界测试。
- Module 与状态传播单测通过仍不等于整模型 MTP 可用；若 capability guard 或对外表述不清，可能在缺少 draft layer、Kimi model dispatch 与 Cache 协议时误启用不完整能力。
- Prefix/Flexible/Global Cache 尚无 KDA state snapshot/restore 契约；静默复用 KV cache 命中语义会从错误的 recurrent state 继续计算。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [x] [BLOCK] 首期只验收 KDA Module/算子，不宣称整模型 MTP 可用 — 已确认。
- [x] [BLOCK] 保持原始 `KDAStateLayout` / `mamba-state`，采用外层完整状态版本组，严格区分 `P` 与 `S` — 已确认。
- [x] [?] 目标环境、链式 MTP 范围、数值 oracle 与误差阈值 — 已确认。
- [x] [?] Cache/speculative decoder 未支持组合 fail-fast，正确性优先且性能不作硬门槛 — 已确认。
- [x] [BLOCK] committed-state 从 accepted draft 数传播到下一轮 `ForwardRequest` 属于本期实现与单测范围，但 Kimi 整模型 MTP E2E 仍不作为验收 — 已在 design 讨论中确认。

§K 确认完成：5 条确认 / 0 条待定。
