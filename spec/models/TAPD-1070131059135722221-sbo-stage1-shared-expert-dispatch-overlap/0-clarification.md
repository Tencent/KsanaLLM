---
spec_version: "1"
spec_type: change
id: "1070131059135722221"
status: draft
subdomain: models
cross_subdomains: [distributed]
complexity: L
work_type: feature
---

> TAPD：[【sbo-阶段1，共享专家与dispatch异步】](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059135722221)
> 需求来源：TAPD 描述给出的已适配算子为 `CutLassMoe`、`HummingMoe-fp4`，开关为环境变量 `SHARED_EXPERT_DISPATCH_OVERLAP=1`，默认关闭，后续计划再改成默认打开。
> 范围说明：本澄清按你已确认的边界收敛为 **SBO 阶段1**，主子域 `models`，交叉子域 `distributed`，复杂度按“模型层 + MoE 算子层 + EP/DeepEP 通路联动”定为 `L`。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）

次要动机带有 perf 成分，但主类型仍是 feature：本单不是单纯调优已有参数，而是新增一条由环境变量控制的 SharedExpert/Dispatch 异步执行路径。

### B. 目标（goal）

问题 1：DeepSeek 系列 MoE 路径在 EP + DeepEP 场景下，`Dispatch` 的 all-to-all 通信与 `SharedExpert` 计算原本串行执行，通信窗口没有被利用，导致 MoE 链路存在可隐藏但尚未隐藏的空档。

问题 2：仓库已经有 `SHARED_EXPERT_PARALLEL=1` 对应的 FULL overlap 思路，以及后续第二阶段 `combine overlap` 设计文档，但这单要做的是更保守的第一阶段：只把 `SharedExpert` 放到 `Dispatch` 之后、主流 GEMM 之前的窗口里，与 Dispatch 通信重叠，而不是改造 `DownGEMM/Combine` 内部流水。

**在已适配的 MoE 路径上新增一条由 `SHARED_EXPERT_DISPATCH_OVERLAP=1` 控制的 SBO 阶段1能力：当 EP + DeepEP 条件成立时，在 `Dispatch` 已入队后立即把 `SharedExpert` 发到 secondary stream 执行，与 Dispatch 的 all-to-all 通信重叠；默认关闭，验收以 profile / Nsight 能明确看到 overlap 为准。**

### C. 非目标（non_goals）

- 不包含 SBO 第二阶段 `Combine overlap` / `DownGEMM ↔ Combine` 的 signal-based 流水，相关内容由 [ksana-sbo2.md](/Users/xingjinglu/project/KsanaLLM-lxj/ksana-sbo2.md) 单独覆盖
- 不把开关改成 YAML 配置，也不在本单内改成默认打开；本单仅保留环境变量 `SHARED_EXPERT_DISPATCH_OVERLAP=1`，默认关闭
- 不改变 `SHARED_EXPERT_PARALLEL=1` 对应的 FULL overlap 语义；按 `DecideSboMode()` 现状，若 dispatch overlap 打开，则优先走 `DISPATCH`
- 不扩展到非 EP / 非 DeepEP 路径；条件不满足时必须回退到原串行路径
- 不要求所有 Humming 量化变体都已完成同样接线；本澄清只按当前代码中可证实的路径写范围，未证实的变体记入风险和待确认项

### D. 影响面（impact_surface）

`csrc/configure/schedule_config_parser.cpp`、`csrc/models/base/utils.cpp`、`csrc/models/base/utils.h`、`csrc/models/deepseek_v3/deepseek_v3_model.cpp`、`csrc/models/deepseek_v3/deepseek_v3_model.h`、`csrc/models/deepseek_v3/deepseek_v3_test_base.h`、`csrc/models/deepseek_v4/deepseek_v4_model.cpp`、`csrc/layers/base_moe_layer.h`、`csrc/layers/base_moe_layer.cpp`、`csrc/layers/cutlass_group_wint4afp8_moe_layer.h`、`csrc/layers/nvidia/cutlass_group_wint4afp8_moe_layer.cpp`、`csrc/layers/humming_fused_wfp4a16_moe_layer.h`、`csrc/layers/nvidia/humming_fused_wfp4a16_moe_layer.cpp`

补充说明：
- 模型层负责在 `DeepSeekV3DecoderLayer` / `DeepSeekV4DecoderLayer` 中根据 runtime 条件执行 `AttachSharedExpertForOverlap()`、`BindOverlapForwardContext()`、`ClearOverlapForwardContext()` 与 `StreamWaitEvent()`
- `BaseMoeLayer` 提供统一的 SBO dispatch-overlap 桥接接口与 secondary stream 启动逻辑
- 算子层当前可直接证实的落点包括 `CutlassGroupWint4Afp8MoeLayer` 与 `HummingFusedWfp4A16MoeLayer`
- `ai_docs/code_wiki/7.2. 四类并行策略.md` 只给出 EP/DeepEP 高层语义，不覆盖这条阶段1具体实现细节

### E. 行为不变量（invariants）

- `SHARED_EXPERT_DISPATCH_OVERLAP` 默认关闭；未打开时行为必须与原串行路径一致
- `DecideSboMode()` 优先级固定为 `DISPATCH > FULL > NONE`；当 dispatch overlap 打开时，本轮 Forward 不应再走 FULL overlap 语义
- 只有在 **模型层已 attach shared expert**、**当前 Forward 已 bind overlap 上下文**、且 **算子侧 `using_deepep_` 为真** 时，`DispatchOverlapLaunchSharedExpert()` 才能触发；缺任一条件都必须静默回退到原路径
- `DispatchOverlapLaunchSharedExpert()` 只负责把 `SharedExpert` 异步排到 secondary stream，并通过 `sync_event` 与主流 `Add` 同步；不能改写主流的 routed-expert 结果语义
- secondary stream 在发起本层 `SharedExpert` 前必须先等待上一层写在同一 `sync_event` 上的完成信号，避免并行 buffer 被跨层覆盖
- 主流在消费 `SharedExpert` 输出做 `Add` 前，必须等待由 secondary stream 记录的 `sync_event`，不能读未完成输出
- 该阶段的 overlap 只覆盖 `SharedExpert` 与 `Dispatch` 通信窗口，不应与后续 `ProcessChunks` / `ProcessTokens` GEMM 竞争 SM
- 非 EP / 非 DeepEP / 不满足模型侧判定条件时，系统必须回落为串行执行，而不是报错或半启用

### F. 功能分支（functional_branches）

- F1：默认关闭 `SHARED_EXPERT_DISPATCH_OVERLAP` —— 走原串行路径
- F2：打开 dispatch overlap，但运行时不是 EP + DeepEP —— 模型层和算子层都应静默回退，不能触发 overlap
- F3：`DeepSeekV3` + `CutlassGroupWint4Afp8MoeLayer`，条件满足 —— `ExecuteGroupedTopk()` 先入队 Dispatch，随后 secondary stream 启动 `SharedExpert`，主流等待事件后再 `Add`
- F4：`DeepSeekV4` + `HummingFusedWfp4A16MoeLayer`，条件满足 —— `ExecuteTopkSoftplusSqrt()` 先入队 Dispatch，随后 secondary stream 启动 `SharedExpert`，主流等待事件后再 `Add`
- F5：dispatch overlap 与 full overlap 开关同时打开 —— 按 `DecideSboMode()` 当前实现，优先走 `DISPATCH`
- F6：模型层 attach 了 shared expert，但某次 Forward 未 bind transient 上下文 —— 本次 Forward 必须回退，不能复用陈旧指针
- F7：当前代码可直接证实 `HummingFusedWfp4A16MoeLayer` 已接入 dispatch overlap；`HummingFusedWfp4Afp8MoeLayer` 在本次调研中未搜到同样钩子，需作为实现覆盖面缺口跟踪

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: `schedule_config_parser` 在未设置环境变量时解析 runtime config
  expect: `enable_shared_expert_moe_dispatch_overlap=false`
  covers: F1
  check_type: unit

- id: T02
  scenario: `schedule_config_parser` 在设置 `SHARED_EXPERT_DISPATCH_OVERLAP=1` 时解析 runtime config
  expect: `enable_shared_expert_moe_dispatch_overlap=true`
  covers: F2、F5
  check_type: unit

- id: T03
  scenario: `DeepSeekV3` MoE 路径在 `SHARED_EXPERT_DISPATCH_OVERLAP=1` 下执行
  expect: profiler 中出现 `MOE_with_dispatch_overlap`，且前向输出与串行路径一致
  covers: F3、E1、E4、E6
  check_type: manual

- id: T04
  scenario: `DeepSeekV4` + `HummingFusedWfp4A16MoeLayer` 在满足 EP + DeepEP 条件下执行
  expect: Dispatch 已入队后 secondary stream 上能看到 `SharedExpert` 与通信窗口重叠，`Add` 前主流等待 `sync_event`
  covers: F4、E2、E5、E7
  check_type: manual

- id: T05
  scenario: `DeepSeekV3Test` 基类使用 `setenv("SHARED_EXPERT_DISPATCH_OVERLAP", "1", 1)` 跑现有 forward 测试
  expect: 功能结果不回归，测试结束后 `unsetenv` 清理环境变量
  covers: F3
  check_type: unit
  check_id: DeepSeekV3Test

- id: T06
  scenario: profile / Nsight 采集 dispatch overlap 场景
  expect: 时间线上 `Dispatch` 与 `SharedExpert` 有明确重叠，而不是单纯串行相邻
  covers: F3、F4
  check_type: manual

### H. 资源/硬件约束（resource_constraints）

- 该能力依赖 secondary stream 和 `sync_event`，要求设备侧支持多 stream 并发
- 只有 EP + DeepEP 成立时才有真实通信窗口可隐藏；否则即便打开开关也不会产生 overlap
- 模型层会为 shared expert 并行路径额外分配独立的 `shared_expert_inter_buffer` / `shared_expert_output_buffer`
- 验收 C 依赖 profile / Nsight 可观测能力，单看功能正确性不足以证明 overlap 真正发生

### I. 回退方案（rollback）

- 运行时回退：取消环境变量 `SHARED_EXPERT_DISPATCH_OVERLAP` 或设为 `0`
- 语义回退：若同时保留 `SHARED_EXPERT_PARALLEL=1`，关闭 dispatch overlap 后会恢复到原有 FULL/串行选择逻辑
- 代码回退：revert 该阶段1相关接线，恢复模型层串行 `SharedExpert -> Add` 路径与算子层无 overlap 钩子状态

### J. 风险备注（risk_notes）

- 当前 `ai_docs` 对 EP/DeepEP 只有高层总览，没有覆盖 SBO 阶段1的模型/算子接线细节；后续 design / review 需要以代码为准
- `BindOverlapForwardContext()` / `ClearOverlapForwardContext()` 使用的是非 owning 指针，若调用顺序错误或遗漏清理，可能出现陈旧指针复用
- `sync_event` 同时承担跨层 buffer 保护与本层 `Add` 前同步，一旦事件记录/等待位置被改错，容易出现数据竞争而不是显式报错
- TAPD 写的是 `HummingMoe-fp4` 已适配，但本次代码调研只直接证实了 `HummingFusedWfp4A16MoeLayer` 有 dispatch overlap 钩子；`HummingFusedWfp4Afp8MoeLayer` 暂未搜到同样实现，存在“需求描述大于当前可证实现状”的风险
- 验收要求是 profile/Nsight 可观测 overlap，如果只做功能测试而不看时间线，容易把“开关存在”误判为“确实发生重叠”

### K. 需要人确认的点（待确认清单）

- [x] [BLOCK] 主子域为 `models`，交叉子域为 `distributed`
- [x] [BLOCK] 本单边界按 SBO 阶段1收敛：只做 shared expert 与 dispatch overlap，不含 combine overlap、默认打开、YAML 开关
- [x] [BLOCK] 验收以 profile / Nsight 可观测到 overlap 为准
- [x] TAPD 中"`HummingMoe-fp4` 已适配"是否指 `HummingFusedWfp4A16MoeLayer`，还是还包含 `HummingFusedWfp4Afp8MoeLayer` → 仅 `HummingFusedWfp4A16MoeLayer` 已接入（`csrc/layers/nvidia/humming_fused_wfp4a16_moe_layer.cpp:690-692`），`HummingFusedWfp4Afp8MoeLayer` **未接** `DispatchOverlapLaunchSharedExpert`（`csrc/layers/nvidia/humming_fused_wfp4afp8_moe_layer.cpp` 无该调用，虽有 `using_deepep_`）；本单 Phase A/G1 负责补齐（由 change-plan 查实）
- [ ] [?] 除 `DeepSeekV3Test` 外，是否已有 `DeepSeekV4` / Humming 路径的专门 profile 用例或 Nsight 基线
- [ ] [AUTO?] 当前文档先按“默认关闭、靠环境变量启用”落地，后续“默认打开”视为下一阶段单独需求
