---
spec_version: "1"
spec_type: change-plan
id: "1070131059135722221"
status: designing
subdomain: models
cross_subdomains: [distributed]
complexity: L
work_type: feature
---

> TAPD：[【sbo-阶段1，共享专家与dispatch异步】](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059135722221)
> 基于 `0-clarification.md`（feature + SBO 阶段1）；本 plan 是 **"追认现状 + 补齐缺口"** 型改动地图 —— 阶段1 主体已落地，本单主要收敛未接算子、测试覆盖和验收基线。

### A. 问题分析与方案总述

**问题分析（代码调研后细化）**

阶段1 大部分接线已经在仓库里就绪，但存在四个可核实的缺口，导致 clarification §B 的"当 EP + DeepEP 条件成立时…与 Dispatch 通信重叠"这一目标在覆盖面和验收侧存在实际漏洞：

1. **G1（覆盖面缺）**：`HummingFusedWfp4Afp8MoeLayer::Forward` 在 `ExecuteTopkSoftplusSqrt`（对应 A16 变体的位置）之后**没有** `DispatchOverlapLaunchSharedExpert()` 钩子（`csrc/layers/nvidia/humming_fused_wfp4afp8_moe_layer.cpp` 无该调用；对照 `humming_fused_wfp4a16_moe_layer.cpp:690-692`）。而模型层 `DeepSeekV3DecoderLayer` / `DeepSeekV4DecoderLayer` 会对任意通过 `BaseMoeLayer` 接口拿到的算子调用 `BindOverlapForwardContext()` —— 一旦模型跑到走 `wfp4afp8` 变体的路径，开关打开时会满足前置条件却因算子侧无钩子而静默跳过 overlap；TAPD 描述"HummingMoe-fp4 已适配"因此**不成立**（直接回答 clarification §K 第 4 项）。
2. **G2（单测缺）**：`csrc/configure/schedule_config_parser_test.cpp` 未覆盖 `SHARED_EXPERT_DISPATCH_OVERLAP` 的解析（默认值 / 设为 1 / 与 `SHARED_EXPERT_PARALLEL` 同时打开 — clarification §G T01/T02 显式点名）。
3. **G3（回归口子缺）**：`csrc/models/deepseek_v3/deepseek_v3_test_base.h` **强制** `setenv("SHARED_EXPERT_DISPATCH_OVERLAP", "1", 1)`（line 29；tearDown line 142 `unsetenv`）；`DeepSeekV3Test` / 派生类没有"开关关闭"的对照分支，clarification §F F1（默认关闭走原串行路径）在自动化里没有回归保护。
4. **G4（可观测性 hot-path 污染）**：`csrc/modules/ffn/shared_expert_layer.cpp:81` `KLLM_LOG_INFO << "Using parallel buffers for SharedExpertLayer"` 在 **每层每次 Forward 的 SharedExpert 走并行分支时**都打；启用 dispatch overlap 之后 DSv3/DSv4 每步每 MoE 层都会命中，log 会被灌满。这不直接改变 overlap 语义但影响验收观测（clarification §J 第 5 条"验收要求是 profile/Nsight 可观测 overlap"的观察窗口）。
5. **G5（验收基线缺）**：仓库当前没有和阶段1对齐的 profile / Nsight 采集脚本或基线时间线快照（`ai_docs/` 未建档，`0-context-snapshot.md §C` 已列出）；clarification §G T06 依赖手动 profile，落地成本随时间累积。

**方案总体思路**

阶段1 主干（config 解析 → `DecideSboMode` → 模型层 attach/bind/clear + `StreamWaitEvent` → 算子层 `DispatchOverlapLaunchSharedExpert()` → `sync_event` 跨层保护）保持不变，本单只做"补缺口"，按依赖关系分三段：

- **Phase A（阻塞性，必须做）**：G1 + G2 + G3 —— 让 `wfp4afp8` 变体也具备 overlap 能力（否则 TAPD 描述与实现不一致），并把开关的默认/开启/串行回退这三条最基本单元路径钉进 CI，防止后续回归静默劣化。
- **Phase B（非阻塞，强烈建议）**：G4 —— `SharedExpertLayer` 里 hot-path `KLLM_LOG_INFO` 改为 one-shot（首次进入并行分支时打一次）或按 layer_idx==0 gating；这条改动对现网影响最小、防噪最大，独立于 A。
- **Phase C（收尾，可推迟）**：G5 —— 在 `ai_docs/code_wiki/` 补一份 SBO 阶段1 profile/Nsight 采集 SOP（clarify 与 review 都在 `0-context-snapshot.md §C` 显式列了这个空档；不作为代码合入门槛）。

比选说明：G1 也可以**"不接 wfp4afp8 变体，只在 config parser 里加告警日志"**兜底，但 TAPD 显式说 `HummingMoe-fp4` 已适配、且模型侧接线是"用 base 接口对齐所有 MoE 变体"的统一路径 —— 兜底方案会让"变体覆盖差异"永久沉在生产路径里，本单不采纳。

### B. 代码定位

**Phase A —— 覆盖面 + 单测补齐**

- `csrc/layers/nvidia/humming_fused_wfp4afp8_moe_layer.cpp` — 在 `ForwardT()`（或 `Forward` 的模板具体化）中，`ExecuteTopkSoftplusSqrt<T>(...)` 调用之后、`ProcessTokens` 之前，参照 `humming_fused_wfp4a16_moe_layer.cpp:683-692` 增补：
  ```cpp
  if (using_deepep_ && shared_expert_for_overlap_ != nullptr && overlap_forwarding_context_ != nullptr) {
    DispatchOverlapLaunchSharedExpert();
  }
  ```
  涉及函数：`HummingFusedWfp4Afp8MoeLayer::ForwardT`（同 A16 变体命名约定；若命名不同，取该文件里等价于 A16 line 676-692 的位置）。禁止把钩子塞进 `ExecuteTopkSoftplusSqrt` 内部，避免打散阶段1"Dispatch 已入队后立即启动"的时序契约（`0-context-snapshot.md §D` 第 3 条）。
- `csrc/configure/schedule_config_parser_test.cpp` — 追加三条 unit 用例，命中 `enable_shared_expert_moe_dispatch_overlap` 解析结果（细节见 §E）。涉及函数：现有 fixture 之内新增 `TEST_F(..., SharedExpertDispatchOverlapDefaultOff)` / `EnvOnParsedTrue` / `CoexistWithSharedExpertParallel`。
- `csrc/models/deepseek_v3/deepseek_v3_test_base.h` — 把 `setenv("SHARED_EXPERT_DISPATCH_OVERLAP", "1", 1)` 从 SetUp 里的**无条件写入**改为**可参数化**：新增受保护成员/静态方法 `SetOverlapEnv(bool on)`（缺省 `on=true` 以兼容现有派生用例），并在 TearDown 沿用 `unsetenv`。派生 test class 可通过覆盖 `SetUp` 实现 F1 回归分支。涉及位置：line 27-30（setenv 段）与 line 139-143（unsetenv 段）。
- 新增回归用例（Phase A 内，同文件或派生 test 文件）：一个"关闭 overlap"跑一次 `DeepSeekV3` MoE 前向的用例，断言仍能通过现有前向结果一致性校验（clarification §G T05 + F1）。

**Phase B —— 消除 hot-path 日志噪声**

- `csrc/modules/ffn/shared_expert_layer.cpp:81` — 把 `KLLM_LOG_INFO << "Using parallel buffers for SharedExpertLayer";` 改为 one-shot：使用文件内 `static std::atomic<bool> logged{false};` 或改为 `KLLM_LOG_DEBUG`。涉及函数：`SharedExpertLayer::Forward` 中 `use_parallel_buffers` 分支。选择 one-shot（推荐）而非改级别，理由：级别调低仍占 log format 开销且丢失"是否至少激活过一次并行 buffer"的可观测信号。

**Phase C —— 验收 SOP 建档（非阻塞）**

- `ai_docs/code_wiki/7.x. SBO-stage1-shared-expert-dispatch-overlap.md`（新建）— 内容：如何一次采集 profile / Nsight，如何识别 `MOE_with_dispatch_overlap` scope 与通信内核在时间线上的重叠，`SHARED_EXPERT_DISPATCH_OVERLAP=0/1` 双跑对比方法，`sync_event` 位置判读。不新增代码。（若 Phase C 被 §K 讨论后延期到下一个需求，`--redo` 时删除此节即可。）

**阶段间依赖**

- Phase A 内部：G1 与 G2/G3 相互独立可并行；但 Phase A 全部完成前不建议合入 Phase B（因为 Phase B 会改 log 行为，若 Phase A 未完成就先合入 Phase B，反而丢失"是否进入并行分支"的一次性观察）。
- Phase C 不阻塞 A/B 合入。

### C. 调用链影响

- `HummingFusedWfp4Afp8MoeLayer::ForwardT` — 调用方：`MoE::Forward` / `Moe::Forward` 经 `BaseMoeLayer` 虚接口分派（`csrc/modules/basic/moe.*`；模型侧最终 site 是 `deepseek_v3_model.cpp:255 / 282`、`deepseek_v4_model.cpp:242 / 302` 等 `moe_->Forward(...)` 处）。改动语义："满足 `using_deepep_ && shared_expert_for_overlap_ && overlap_forwarding_context_` 时启动 overlap"，与 A16 变体一致；不修改主流路径任何返回值。
- `BaseMoeLayer::DispatchOverlapLaunchSharedExpert` — 调用方本次不变（仍是各 MoE 算子 Forward 内部）；对 base 类**不改代码**，仅新增一处调用点。
- `SharedExpertLayer::Forward` — 调用方：`BaseMoeLayer::DispatchOverlapLaunchSharedExpert`（secondary stream 分支）和 `DeepSeekV3/V4DecoderLayer::CommonMlp` 的串行分支。改动只影响 log 行为（Phase B），不改变返回值或 buffer 语义。
- `schedule_config_parser` 及 `DeepSeekV3Test` 相关：调用方为 gtest fixture 本身，改动被限定在测试范围内，不影响产品代码。

### D. 数据兼容

（真实无变更 —— 未新增/修改序列化字段、配置键、权重命名或跨 rank 结构；`enable_shared_expert_moe_dispatch_overlap` 已在 `runtime_config_` 现存，本单不动其存储/传输。整节保留说明用途，可在 `--redo` 时删除。）

**真实无变更时应整节删除** — 本 revision 保留一句声明，下次修订如仍无变更，删除该 §D。

### E. 测试要点

映射自 clarification §G，逐条落地到具体 fixture / 用例，补充调研中发现的边界：

- **T01**（unit, `schedule_config_parser_test.cpp`）：未设置 `SHARED_EXPERT_DISPATCH_OVERLAP` 时，`runtime_config_.enable_shared_expert_moe_dispatch_overlap == false`；用例结束前不写 env，验证默认。**pass 判据**：`EXPECT_EQ(runtime_config_.enable_shared_expert_moe_dispatch_overlap, false)`。（覆盖 F1）
- **T02**（unit, `schedule_config_parser_test.cpp`）：`setenv("SHARED_EXPERT_DISPATCH_OVERLAP", "1", 1)` 后解析，值必须为 `true`；同时 `SHARED_EXPERT_PARALLEL=1` 情况下两个字段并列为 true。**pass 判据**：`EXPECT_EQ(enable_shared_expert_moe_dispatch_overlap, true)`（同时开启也命中）。（覆盖 F2、F5）
- **T02.1**（unit，新增边界）：`SHARED_EXPERT_DISPATCH_OVERLAP=0` 显式设为 0 时，值为 false，与"未设置"路径一致。（防御性用例，防止 `GetEnvAsPositiveInt` 的 "0" 分支未来重构）
- **T03**（manual → 保留 clarification 描述）：`DeepSeekV3` MoE 路径开启开关后，profile 中出现 `MOE_with_dispatch_overlap` scope，且前向输出与串行路径一致（`DeepSeekV3Test` 补充"关闭开关"对照分支后，可自动比对输出）。**pass 判据**：profile 存在指定 scope + 输出 tensor allclose（阈值沿用 `DeepSeekV3Test` 现有）。（覆盖 F3、E1、E4、E6）
- **T04**（manual → wfp4afp8 补丁后可行）：`DeepSeekV4` + `HummingFusedWfp4Afp8MoeLayer` 开关生效下能命中 `DispatchOverlapLaunchSharedExpert` —— **pass 判据**：Nsight 时间线中 secondary stream 上出现 SharedExpert kernel 且与 comm stream 上 Dispatch 有重叠区间；主流 `Add` 前 `StreamWaitEvent` 生效（gate：不出现"跨层 buffer 早读"日志/断言）。（覆盖 F4、F7、E2、E5、E7）
- **T05**（unit → 需要拆分成两个）：`DeepSeekV3Test` 现有用例（overlap on）+ 新增 `DeepSeekV3TestOverlapOff`（overlap off，setUp 显式 `SetOverlapEnv(false)`）—— 两者前向输出必须 allclose；overlap off 分支必须走 `csrc/models/deepseek_v3/deepseek_v3_model.cpp:274` 的 serial path（可通过 profile scope 名 `MOE` vs `MOE_with_dispatch_overlap` 二值判断）。**pass 判据**：两次结果 allclose + scope 名不同。（覆盖 F1、F3）
- **T06**（manual, profile/Nsight）：clarification 原样保留 — Nsight 时间线上 Dispatch 与 SharedExpert 有明确重叠。**pass 判据**：Nsight 截图或时间戳报告中，两者的活动区间存在重叠 > 0，而不是相邻。（覆盖 F3、F4）
- **T07**（unit，新增）：将 `SharedExpertLayer::Forward` 的 hot-path log 改为 one-shot 后，跑 ≥3 层前向；使用测试 log sink 或计数器断言 `Using parallel buffers` 消息**至多打印一次**。**pass 判据**：`log_count("Using parallel buffers for SharedExpertLayer") <= 1`。（覆盖 Phase B）

### F. 灰度回滚

**真实无变更时应整节删除** — 本 revision 保留，说明本单未新增灰度开关：

- 开关仍为环境变量 `SHARED_EXPERT_DISPATCH_OVERLAP`，默认 0（clarification §I 已定）；G1 补丁完成后，Phase A 灰度即"开关关闭即回退到串行 `wfp4afp8` 路径"，与其它变体一致，无需额外灰度。
- 代码回退：Phase A 的 G1 直接 revert 该 hunk 即可（新增 5 行 if），G2/G3 test 变更不影响产品行为；Phase B 若引发观测缺失，把 one-shot log 恢复为无状态 `KLLM_LOG_INFO` 即可。

### G. 风险待办

- **R1（正确性）**：`HummingFusedWfp4Afp8MoeLayer` 内 `ExecuteTopkSoftplusSqrt` 之后到 `ProcessTokens` 之间**是否存在**会读写 `hidden_states` 或 `SharedExpert` 输入 buffer 的中间步（例如 scale 归一化、per-token 量化元数据）—— 若有，插入 overlap 钩子会导致 secondary stream 读到未完成写入的数据。落地 G1 前**必须**逐行比对 `humming_fused_wfp4afp8_moe_layer.cpp` 对应窗口的写入序列与 A16 变体的差异；如发现不对称，回退到"仅加钩子在完全对齐的位置"或在 `ai-clarify` 中补充新增约束。触发条件：wfp4afp8 变体在阶段1开关打开时；影响范围：单卡数值错误 → 输出 tensor 与 golden 不一致。
- **R2（观测掩盖）**：Phase B 的 one-shot log 一旦合入，后续人工 debug 若怀疑"并行 buffer 没生效"，将失去每步日志证据；应在 Phase C 的 SOP 里补一段"如何用 Nsight/counter 二次验证并行 buffer 已启用"，或保留一个 `KLLM_LOG_DEBUG` 版本用于开 debug 编译。
- **R3（测试环境副作用）**：`SetOverlapEnv(bool)` 若在 SetUp 里被派生类忘记调用，`SHARED_EXPERT_DISPATCH_OVERLAP` 会残留上一个用例的值 —— TearDown 里的 `unsetenv` 是必然生效的兜底，但为防漏，可以把 TearDown 的 `unsetenv` 也接入 fixture 基类而不是派生类重写。触发条件：新增 test class 忘记调用；影响：CI 上跨用例污染。
- **R4（clarification §K 待确认项 5）**："`DeepSeekV4` / Humming 路径是否已有专门 profile 基线"—— 本调研未搜到 `csrc/models/deepseek_v4/` 下有独立 test；T04/T06 目前仍走人工 Nsight。Phase C 若不建档，长期对齐成本高。
- **R5（复杂度评估）**：调研后实际改动量（G1: ~5 行 + G2: 3 用例 + G3: fixture 参数化 + G4: log 改法）比 clarify 定的 `L` 明显小，更接近 M 甚至 S；不擅自改档，待确认清单 Q4 请用户判断是否调档（涉及后续 `ai-review` 分档策略）。

### Env 执行环境提示

- **本次改动能否在编码环境内做语法/类型级自检**：**部分能** —— G1 的钩子调用（依赖 `using_deepep_` / `shared_expert_for_overlap_` / `DispatchOverlapLaunchSharedExpert`）符号在 base 类头文件里，编译期可校验；G2/G3 单测代码是纯 host 代码，编码环境内能编译；G4 的 log 改动纯 host。**不能自检的部分**：整体 CUDA 编译需要容器（`ENABLE_CUDA` 打开）；`shared_expert_for_overlap_` 是 protected 成员，跨算子子类使用时若头文件未 include 会漏在编码环境 grep 里的 include 图。
- **是否涉及需要容器内才能验证的行为**：**是**。所有涉及"secondary stream 上真跑 SharedExpert 且与 Dispatch 通信重叠"的验证（T03/T04/T06）都需要 GPU + DeepEP 运行时；`DeepSeekV3Test` allclose（T05）也需要 CUDA build。
- **建议的验证范围（增量单测目标）**：
  - `csrc/configure/schedule_config_parser_test` 全套（含新增 3 条）— 编码环境可跑
  - `csrc/models/deepseek_v3/deepseek_v3_test` 中新增 `OverlapOff` 用例 — 容器
  - `HummingFusedWfp4Afp8MoeLayer` 相关既有测试如存在 — 容器
- **是否预判需要集成测试**：**是**。T03/T04/T06 属于集成 + profile 级别；**自动化程度**：功能一致性（allclose）**可自动**、profile scope 存在性**可自动**（`profiler_events_.count("MOE_with_dispatch_overlap") > 0`）、Nsight 时间线重叠判定**需人工判定**（截图/时间轴比对）。
