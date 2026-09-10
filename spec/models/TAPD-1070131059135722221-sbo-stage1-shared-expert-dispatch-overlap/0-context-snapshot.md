## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：2
- 关键结论数：4 + 5 [design 补充]；待确认缺口数：3（部分由 design 查实见 §C）
- 最近一次更新阶段：design（revision 2）

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域划分真源 — 结论摘要：本单核心落在模型结构/forward/算子编排，因此主子域是 `models`；EP/DeepEP 通信语义使其带有 `distributed` 交叉影响
- `ai_docs/code_wiki/7.2. 四类并行策略.md` — 相关原因：解释 EP/DeepEP 的职责边界 — 结论摘要：EP 负责 MoE 专家维度切分，`Dispatch / Combine` 属 `ExpertParallelManager` / DeepEPWrapper 语义，这为“shared expert 与 dispatch overlap”提供了分布式背景

## B. 关键结论（供 go 编码遵守）
- 阶段1的本质不是改 `Combine`，而是在 `Dispatch` 已入队之后、主流 GEMM 启动之前，把 `SharedExpert` 发到 secondary stream，隐藏通信窗口
- `BaseMoeLayer` 已提供统一桥接：`AttachSharedExpertForOverlap()`、`BindOverlapForwardContext()`、`ClearOverlapForwardContext()`、`DispatchOverlapLaunchSharedExpert()`
- 模型层当前通过 `DecideSboMode()` 选择 `DISPATCH / FULL / NONE`，且 `DISPATCH` 优先级高于 `FULL`
- 验收不能只看功能正确性，必须用 profile / Nsight 证明时间线上真实出现 overlap
- **[design 补充]** 阶段1 主干接线已存在于 `csrc/configure/schedule_config_parser.cpp:306-307`（env 解析）、`csrc/models/base/utils.{h,cpp}`（`SboMode` / `DecideSboMode`）、`csrc/layers/base_moe_layer.{h,cpp}`（桥接 + `DispatchOverlapLaunchSharedExpert()` 唯一实现）、`csrc/layers/nvidia/cutlass_group_wint4afp8_moe_layer.cpp:474-477`、`csrc/layers/nvidia/humming_fused_wfp4a16_moe_layer.cpp:690-692`、`csrc/models/deepseek_v3/deepseek_v3_model.cpp`（构造 line 89-92 attach、Forward line 220-273 dispatch-overlap 分支）、`csrc/models/deepseek_v4/deepseek_v4_model.cpp`（构造 line 78-81、Forward line 210-260）。本单不新造框架，只补覆盖面/回归/日志/文档。
- **[design 补充]** `MOE_with_dispatch_overlap` 是 profile scope 名字（`deepseek_v3_model.cpp:253` / `deepseek_v4_model.cpp:239`）；串行分支 profile scope 为 `MOE`。这是自动判定 SBO 是否实际触发的可编程信号。
- **[design 补充]** `csrc/models/deepseek_v3/deepseek_v3_test_base.h:29` 在 SetUp 中**无条件** `setenv("SHARED_EXPERT_DISPATCH_OVERLAP","1",1)`（tearDown line 142 `unsetenv`），当前无关闭态对照分支 → clarification §F F1 无回归保护。
- **[design 补充]** `HummingFusedWfp4Afp8MoeLayer` 有 `using_deepep_` 全套（`csrc/layers/nvidia/humming_fused_wfp4afp8_moe_layer.cpp:63/1041/1111`）但**未接** `DispatchOverlapLaunchSharedExpert`（对照 A16 变体 line 690-692）→ 直接回答 clarification §K 第 4 项：TAPD "HummingMoe-fp4 已适配"**不成立**，需补钩子。
- **[design 补充]** `SharedExpertLayer::Forward` 中 `use_parallel_buffers` 分支的 `KLLM_LOG_INFO << "Using parallel buffers for SharedExpertLayer";`（`csrc/modules/ffn/shared_expert_layer.cpp:81`）在每层每步 hot path 上打，dispatch overlap 生效时会 spam log；本单 Phase B 改为 one-shot。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- `HummingMoe-fp4` 的精确实现覆盖面 — 假设：当前代码中可直接证实的是 `HummingFusedWfp4A16MoeLayer`，而不是所有 Humming FP4 变体都已接入 — 影响：若假设错误，clarification 的 impact_surface 与测试点会偏窄或偏宽 — **[design 查实]** `HummingFusedWfp4Afp8MoeLayer` 确未接钩子 → 记为本单 Phase A/G1 改动点，clarification §K 第 4 项由 design 反向回写为 `[x]`
- `DeepSeekV4` / Humming 路径的现成 profile 用例 — 假设：仓库里暂无和 `DeepSeekV3Test` 对称的现成 overlap 基线，需要人工 profile — 影响：验收 C 的落地成本可能高于单纯单测 — **[design 未查实]** 未找到独立 test 目录，与假设一致；进入 change-plan §G R4 跟踪
- `ai_docs` 对 SBO 阶段1未建档 — 假设：后续 design / review 仍需直接回读代码而非依赖 wiki — 影响：若不补文档，后续评审容易重复调研 — **[design 未查实]** `ai_docs/code_wiki/` 无 SBO 阶段1条目，进入 change-plan Phase C

## D. 供 review 核对的约束清单【必填，可为空】
- `schedule_config_parser` 中 `SHARED_EXPERT_DISPATCH_OVERLAP` 默认值必须仍为 0
- `DecideSboMode()` 仍应保持 `DISPATCH > FULL > NONE` 的优先级
- secondary stream 的 `SharedExpert` 启动点必须发生在 Dispatch 已排队之后、主流 GEMM 之前
- `ClearOverlapForwardContext()` 不能遗漏，避免 stale pointer 复用
- 主流在 `Add` 前必须等待由 secondary stream 记录的 `sync_event`
- **[design 补充]** `HummingFusedWfp4Afp8MoeLayer` 新增的 `DispatchOverlapLaunchSharedExpert` 钩子必须放在 `ExecuteTopkSoftplusSqrt` 之后、`ProcessTokens` 之前，且守卫条件为 `using_deepep_ && shared_expert_for_overlap_ != nullptr && overlap_forwarding_context_ != nullptr`（三条一个不能少，回落静默）
- **[design 补充]** 该钩子调用后**不得**在 secondary stream 上启动任何会再次写 `hidden_states` 输入 buffer 的 kernel，直到主流 `StreamWaitEvent(primary, sync_event)` 之后
- **[design 补充]** `SharedExpertLayer::Forward` 中并行分支的 `KLLM_LOG_INFO "Using parallel buffers..."` 每进程/每 rank 最多打印一次（one-shot）；改为 `KLLM_LOG_DEBUG` 也可接受但需保留至少一次可发现的观测证据
- **[design 补充]** `deepseek_v3_test_base.h` 的 env stub 必须支持"开关关闭"分支：新增 `SetOverlapEnv(bool)` 或等价机制；TearDown 的 `unsetenv` 必须保留在基类 fixture 内，不能丢
- **[design 补充]** `schedule_config_parser_test.cpp` 新增用例结尾必须 `unsetenv("SHARED_EXPERT_DISPATCH_OVERLAP")`（跨用例污染防护）
