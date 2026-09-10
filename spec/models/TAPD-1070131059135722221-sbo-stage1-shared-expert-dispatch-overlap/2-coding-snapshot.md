## Summary Card【必读】
- 改动范围（implementation_scope）：**5 文件、+110/-2** —— 覆盖 change-plan §B Phase A 全部（G1/G2/G3）+ Phase B（G4）。Phase C（`ai_docs/code_wiki/` SBO SOP）本轮**未做**，作为下一阶段独立 PR 处理，理由见 §Verification Handoff。
  - `csrc/layers/nvidia/humming_fused_wfp4afp8_moe_layer.cpp` — G1：`ForwardT` 内 `ExecuteTopkSoftplusSqrt`→`RecordEvent(GateEnd)` 之后、weight ptr 提取之前，插入 `if (using_deepep_ && shared_expert_for_overlap_ != nullptr && overlap_forwarding_context_ != nullptr) DispatchOverlapLaunchSharedExpert();`（+11 行，含注释）
  - `csrc/configure/schedule_config_parser_test.cpp` — G2：追加 3 条 unit（`SharedExpertDispatchOverlapDefaultOff` / `EnvOnParsedTrue` / `EnvExplicitZeroIsOff`，+63 行），全部用现有 `EnvGuard` / `CreateConnectorYamlConfig` / `MakeDenseModelConfig` 复用最小构造
  - `csrc/models/deepseek_v3/deepseek_v3_test_base.h` — G3：新增 `virtual bool IsOverlapEnabledForTest() const { return true; }`；`setenv` 从常量 `"1"` 改为依赖该虚方法返回值（+6/-1 行）
  - `csrc/models/deepseek_v3/deepseek_v3_model_test.cpp` — G3：新增派生 fixture `DeepSeekV3TestOverlapOff` + `ForwardFP8BlockWiseSerialPathTest` 用例（+21 行）
  - `csrc/modules/ffn/shared_expert_layer.cpp` — G4：hot-path INFO 改为 `static std::atomic<bool> logged` one-shot（+9/-1 行）
- 调用链摘要（call_chain_summary）：
  - 生产路径：`HummingFusedWfp4Afp8MoeLayer::ForwardT` → 满足三条守卫 → `BaseMoeLayer::DispatchOverlapLaunchSharedExpert()`（既有）→ `secondary_stream` 上启动 `SharedExpertLayer::Forward(..., LayerExecContext)` + `EventRecord(sync_event, secondary_stream)`
  - 模型侧（**未改**）：`DeepSeekV3/V4DecoderLayer::CommonMlp` 里 `moe_layer->BindOverlapForwardContext(...)` → `moe_->Forward(...)`（内部走 A16 或 fp4afp8 变体）→ `moe_layer->ClearOverlapForwardContext()` → `StreamWaitEvent(primary, sync_event)` → 消费 `SharedExpert` 输出 `Add`
  - 测试侧：`DeepSeekV3Test::SetUp` 现在读 `IsOverlapEnabledForTest()` → `setenv("SHARED_EXPERT_DISPATCH_OVERLAP", "1"/"0", 1)` → 后续 `Environment::ParseConfig` 里 `schedule_config_parser` 消费此 env
- 兼容风险（compat_risks）：
  - **无数据兼容问题**（未新增/改序列化字段、配置键、权重命名）
  - 灰度：`SHARED_EXPERT_DISPATCH_OVERLAP` 默认 0 → 关闭态与本单落地前**行为一致**；wfp4afp8 变体在 EP+DeepEP 打开时才多走 secondary stream 分支，其它路径不受影响
  - 回滚：G1 只需 revert `humming_fused_wfp4afp8_moe_layer.cpp` 5 行 if；G4 revert 一行；G2/G3 test 变更不影响产品行为
- 测试前置（test_prep）：容器侧需 CUDA + DeepEP 运行时以跑 `deepseek_v3_test`；`schedule_config_parser_test` 是 host-only，无 GPU 依赖，任何 gtest 目标可跑
- 需回源（needs_reread）：
  - `1-change-plan.md §G R1`（wfp4afp8 与 A16 变体写入序列对比）—— 已在 Phase 施工前核对：`ExecuteTopkSoftplusSqrt` 后 fp4afp8 多的 `w1/w2_global_scale_ = ...->GetPtr<float>()` 仅读 tensor 元数据，不写 secondary stream 会读的 buffer，钩子位置安全
  - `0-context-snapshot.md §D` 约束清单（9 条）—— 全部由代码遵守，逐条核对：
    1. `SHARED_EXPERT_DISPATCH_OVERLAP` 默认仍为 0：**产品代码未改**（`schedule_config_parser.cpp:306` 保留 `!= 0` 判断）✓
    2. `DecideSboMode` 优先级 `DISPATCH > FULL > NONE`：**未改** `csrc/models/base/utils.cpp:97-101`  ✓
    3. secondary stream 启动点在 Dispatch 排队后、主流 GEMM 前：G1 钩子位置就是这个约束 ✓
    4. `ClearOverlapForwardContext()` 不遗漏：**模型侧未改**（deepseek_v3/v4_model.cpp:260/248）  ✓
    5. 主流 `Add` 前 `StreamWaitEvent(primary, sync_event)`：**模型侧未改**  ✓
    6. 新钩子三条守卫齐全：`using_deepep_ && shared_expert_for_overlap_ != nullptr && overlap_forwarding_context_ != nullptr` ✓
    7. 钩子后 secondary stream 不再写 `hidden_states` 输入 buffer：钩子调用后紧跟 host 端 weight ptr 提取和 `ProcessTokens` lambda 定义，无 secondary stream kernel 发起  ✓
    8. `SharedExpertLayer` INFO 日志 one-shot：G4 已改；保留一次可发现证据（首次 `logged.exchange(true)` 时打）  ✓
    9. 新测试用例末尾清理 env：全部由 `EnvGuard` RAII 兜底  ✓

## Verification Handoff【必填】

- **本地自检能力**：**部分自检 —— 编码环境无 CUDA/GPU/DeepEP 运行时，未做完整编译**。已执行的静态检查：
  - 符号可见性：`HummingFusedWfp4Afp8MoeLayer : public BaseMoeLayer`（`csrc/layers/humming_fused_wfp4afp8_moe_layer.h:30`），因此 `using_deepep_`（子类 line 63 定义）、`shared_expert_for_overlap_`/`overlap_forwarding_context_`（base 类 protected）、`DispatchOverlapLaunchSharedExpert()`（base 方法）均可见
  - Include 完整：`shared_expert_layer.cpp` 新增 `#include <atomic>`；`schedule_config_parser_test.cpp` 已有 `<cstdlib>` 支持 `setenv`/`unsetenv`；`deepseek_v3_test_base.h` 已有 `<stdlib.h>`
  - 语法：括号闭合、`}  // namespace ksana_llm` 匹配，与既有格式一致
  - **容器侧必须自己重新编译验证，此字段仅供归因参考**（见 F4）
- **增量单测范围（unit_test_targets）**（容器只跑这些 + 依赖，不跑全量）：
  1. `schedule_config_parser_test` 中：`SharedExpertDispatchOverlapDefaultOff` / `SharedExpertDispatchOverlapEnvOnParsedTrue` / `SharedExpertDispatchOverlapEnvExplicitZeroIsOff`
  2. `deepseek_v3_model_test` 中：`DeepSeekV3TestOverlapOff.ForwardFP8BlockWiseSerialPathTest`（需 CUDA + `/model/DeepSeek-R1-17832-fix-mtp` 存在，否则 `SKIP_TEST_IF_MODEL_NOT_FOUND=1` 会 skip）
  3. `deepseek_v3_model_test.DeepSeekV3Test.ForwardFP8BlockWiseTest`（作为对照分支跑一次，验证 overlap-on 路径不回归）
- **覆盖缺口对照**（change-plan §E → 增量单测）：
  - T01 → `SharedExpertDispatchOverlapDefaultOff` ✅
  - T02 → `SharedExpertDispatchOverlapEnvOnParsedTrue`（含 `SHARED_EXPERT_PARALLEL=1` 并存分支）✅
  - T02.1 → `SharedExpertDispatchOverlapEnvExplicitZeroIsOff` ✅
  - T03 → `DeepSeekV3Test.ForwardFP8BlockWiseTest`（既有 fixture 现在通过 `IsOverlapEnabledForTest`=true 显式开启，语义未变）**profile scope 判定**未加自动化断言（clarification §G T03 判据"profiler 中出现 `MOE_with_dispatch_overlap`"需一个 profiler event 计数 API，本单不新造）→ 记为 **partial**
  - T04 → **未覆盖**（`DeepSeekV4` + `HummingFusedWfp4Afp8MoeLayer` 无独立 test；R4 已列）→ **manual + pending**
  - T05 → `DeepSeekV3TestOverlapOff.ForwardFP8BlockWiseSerialPathTest` + 既有 `ForwardFP8BlockWiseTest`（两两对照）✅
  - T06 → Nsight profile，**manual only**（本单不自动化）
  - T07（Phase B 新增）→ **未覆盖 log_count 断言**（gtest sink 需要接 loguru callback，代价高于本改动收益）→ 记为 **manual verify by grep on log output**
- **是否需要集成测试**：**是**（`DeepSeekV3TestOverlapOff` 属集成级；T04/T06 依赖 Nsight）。标 `pending_integration_decision`（自动化程度未决，见 F7）—— 建议容器 agent 先只跑 unit 集（1-3 项），T04/T06 用户/reviewer 手动触发。
- **已知不确定项**（供容器侧失败归因参考）：
  1. `MakeDenseModelConfig()` 返回的 `DeepSeekV4Config` 是否被 `ScheduleConfigParser::ParseScheduleConfig` 完整消费到"MoE overlap config"分支？——**可能导致 unit 失败**：若 parser 在 dense 模型路径上跳过 MoE 相关字段解析，`enable_shared_expert_moe_dispatch_overlap` 可能保持 default false 不受 env 影响，T02/T02.1 会失败。风险低（`schedule_config_parser.cpp:306` 是无条件 env 读取，独立于模型类型），但容器一跑就能确认。
  2. `DeepSeekV3TestOverlapOff.ForwardFP8BlockWiseSerialPathTest` 严格依赖 model asset `/model/DeepSeek-R1-17832-fix-mtp` 存在——**可能导致 unit skip**（不算失败）；若 `SKIP_TEST_IF_MODEL_NOT_FOUND=1` 未设，会以 EXPECT 失败呈现。容器侧应设该 env。
  3. `HummingFusedWfp4Afp8MoeLayer::ForwardT` 是模板函数（通过 `DISPATCH_BY_3_DTYPE` 分派），本单在函数体内插入了 host 语句，需要模板实例化时正确编译——**可能导致 compile 失败**：若某 dtype 特化的编译上下文里 `context_`/`shared_expert_for_overlap_` 不可见（不太可能，都是 base 成员），出现在 nvcc 阶段。风险低，容器编译一次即知。
  4. wfp4afp8 变体的 `ExecuteTopkSoftplusSqrt` 内部**是否**已经把 all-to-all Dispatch 排到 comm_stream —— 这是 SBO 阶段1 有效性的前提，A16 变体注释里明确断言（line 683-686），fp4afp8 变体调研中未逐行核对该断言在其实现下同样成立——**可能导致 profile 上看不到 overlap**（但不会导致 unit 失败）。R1 风险的补充：需 T04 Nsight 时间线确认。

## 修复历史

（首轮 revision，无重入）
