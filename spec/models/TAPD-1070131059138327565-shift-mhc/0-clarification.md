---
spec_version: "1"
spec_type: change
id: "1070131059138327565"
status: draft
subdomain: models
cross_subdomains: []
complexity: XL
work_type: feature
---

# mHC Shifted 变体支持（Shift mHC）

> 需求来源：TAPD story [1070131059138327565](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059138327565)。本会话未拉取单据正文（无 TAPD MCP，`fetch_status=degraded`），以已合入 commit `8152d8a5` **[feat] Support Shift mHC** 的 diff 为素材回溯澄清；单据原始验收标准需人工核对（见 §K-2）。
>
> 主子域 `models`（关键词高度匹配：layer / kernel / 算子 / forward 路径），单子域、单仓。
>
> 复杂度说明：影响 mHC TileLang AOT 生成、CUDA post kernel、kernel wrapper、TritonWrapper 迁出、MhcLayer（含 ascend 删除 / kunlun stub）、Mhc Module、构建注册与测试共 ≥6 个模块，按影响面维度就高定为 `XL`；单仓、单人可闭环。

### A. 工作类型（work_type）【必填，先于目标】

`feature` — 功能实现（为 mHC 新增 Shifted 前向的 kernel / layer / module 能力）。次要动机：将存量 mHC Triton kernel 迁移至 AOT TileLang wrapper，属手段而非主线。

### B. 目标（goal）

mHC（Hyper-Connection，DSV4 / GLM5-Next 系模型使用）当前非 shift 路径中，sublayer 的 pre 系数由该 sublayer 自身输入计算并立即作用于自身残差（`Mhc::PreForwardWithNorm`）。部分模型变体要求 **shifted** 形式：第 N 个 sublayer 计算出的 pre 系数作用到**第 N+1 个** sublayer 的残差上，第一个 sublayer 使用 one-hot identity pre mix（每行 `[1, 0, ..., 0]`）。此外，存量 mHC BigFuse kernel 此前经 `TritonWrapper`（运行时 Triton）调用，需迁移到 AOT TileLang 专用 wrapper（`mhc_kernel_wrapper`），并与 KDA 等 kernel 的 AOT 化路线对齐；hidden_size=5120 的 mHC 模型变体需纳入 AOT 矩阵与 post kernel 分发。

**在保持非 shift 路径数值行为与既有接口不变的前提下，为 mHC 补齐 Shifted 前向能力（Module 层 `PreShiftForwardWithNorm` + Layer 层 `ForwardPreShift` / `ForwardApplyShift` / `ForwardApplyWithNormShift` + 新 TileLang AOT kernel `mhc_reduce_sinkhorn` / `mhc_apply_pre` / `mhc_apply_pre_with_norm`），同时完成存量 mHC Triton kernel 向 AOT wrapper 的等价迁移，并把 hidden 5120 纳入 AOT 矩阵；以 kernel CPU-reference 对齐与 module 单测证明 shifted / 非 shifted 两条路径的正确性。**

### C. 非目标（non_goals）

- 不改动任何模型 forward 路径：`deepseek_v4_model.cpp` / `glm5_next_model.cpp` 仍调用非 shift 的 `PreForwardWithNorm`；shift 模式的模型侧接线与配置开关由后续需求承接。
- 不实现 ascend 后端：ascend 全 throw 的 `mhc_layer.cpp` stub 直接删除；kunlun 仅在 `unsupported_layers_stub.cpp` 补新接口的显式 `KLLM_THROW`。
- 不做整模型端到端精度 / 性能 / 并发验收；首期验收以 kernel wrapper 与 module 单测为准。
- 不改变非 shift 路径（`PreForward` / `PreForwardWithNorm` / `FinalForward` / `PostForward`）的数值行为、接口签名与 buffer 语义。
- 不支持 AOT 矩阵之外的 hidden_size / hc_mult 扩展，不做 INT8 / FP8 量化路径。

### D. 影响面（impact_surface）

- TileLang AOT kernel 源（新增 3 个 shifted kernel + 矩阵扩容）：`3rdparty/LLM_kernels/csrc/kernels/nvidia/mhc/mhc_compile.py`、`mhc_kernel.py`
- CUDA post kernel hidden 5120 分支：`3rdparty/LLM_kernels/csrc/kernels/nvidia/mhc/mhc_post.cu`
- 新 AOT kernel wrapper（h + cpp，含迁移来的非 shift 入口）：`csrc/kernels/nvidia/mhc_kernel_wrapper.{h,cpp}`
- 存量 Triton 入口迁出：`csrc/kernels/nvidia/triton_wrapper.{h,cpp}`
- MhcLayer 接口与 NVIDIA 实现：`csrc/layers/mhc_layer.h`、`csrc/layers/nvidia/mhc_layer.cpp`
- 后端 stub：`csrc/layers/ascend/mhc_layer.cpp`（删除）、`csrc/layers/kunlun/unsupported_layers_stub.cpp`
- Mhc Module：`csrc/modules/basic/mhc.{h,cpp}`（新增 `PreShiftForwardWithNorm`、`h_pre_buffer`、`h_pre_identity_buffer`）
- 构建注册：`csrc/kernels/nvidia/CMakeLists.txt`（`mhc_kernel_wrapper_test`，SM90/SM90A）
- 测试：`csrc/kernels/nvidia/mhc_kernel_wrapper_test.cpp`、`csrc/modules/basic/mhc_test.cpp`

### E. 行为不变量（invariants）

- 非 shift 路径迁移等价：`InvokeMhcPreBigFuse` / `InvokeMhcPreBigFuseWithNorm` / `InvokeMhcHeadBigFuse` 从 TritonWrapper 迁至 AOT wrapper 后，相同输入（含 eps / sinkhorn / post_mult 常量）下输出与原路径一致，以 CPU reference 单测对齐。
- Shifted 语义：第 N 层 pre 系数由 `InvokeMhcReduceSinkhorn` 计算并写入共享 `h_pre_buffer`，仅供第 N+1 层 `InvokeMhcApplyPre[WithNorm]` 消费；本层输出 = `prev_pre × 本层残差`（可选融合 RMSNorm）。
- 首层分支：`is_first_sublayer=true` 时 `prev_pre` 取 `h_pre_identity_buffer`（one-hot，每行 `[1,0,...,0]`），即首层输入等于残差第一分量（norm 后）。
- pre 系数取值域：`pre = sigmoid(...) + eps ∈ (0, 1 + eps]`。
- `h_post` / `h_res` 语义不变：shifted pre 存储的 `h_post` / `h_res` 仍按原语义驱动后续 `PostForward`。
- 后端 fail-fast：ascend / kunlun 调用 MhcLayer 新旧全部接口必须 `KLLM_THROW` 显式失败，不得静默返回成功。
- Buffer 生命周期：`h_pre_buffer` / `h_pre_identity_buffer` 按 `max_token_num` 预分配；identity buffer 在 `CreateBuffers` 一次性初始化且运行期只读。
- AOT 双端一致：`mhc_compile.py` 生成矩阵（hidden ∈ {4096, 5120, 7168}）与 C++ wrapper 调用参数列表一一对应，不得出现参数错位。

### F. 功能分支（functional_branches）

- 首层分支：`is_first_sublayer=true` 走 identity pre；非首层走共享 `h_pre_buffer` 中上一层存的 pre。
- Stage 2 变体：`InvokeMhcApplyPre`（不融合 norm）与 `InvokeMhcApplyPreWithNorm`（融合 RMSNorm）。
- 非 shift 迁移分支：`PreBigFuse` / `PreBigFuseWithNorm` / `HeadBigFuse` 三个入口全部改走 AOT wrapper，行为不变。
- hidden 分支：AOT 矩阵 {4096, 5120, 7168}；`mhc_post.cu` hc4 路径新增 5120（`total_tokens>=4096` 走 persistent_split，否则 vec_plan；5120 启用 `vec8_head_serial`）。
- 失败分支：ascend / kunlun 调用即 `KLLM_THROW`；非 SM90/SM90A 环境不注册 / 不运行 wrapper 测试。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: kernel wrapper `ShiftedPipelineMatchesReference`：遍历 AOT 矩阵全部 hidden size，GEMM partials → 系数 → pre-weighted collapse 全流水（含 / 不含融合 RMSNorm），与确定性 LCG 输入的 CPU reference 对比。
  expect: bf16 collapse 输出 ≤2 ulp、norm 路径 ≤4 ulp，fp32 系数输出小容差对齐；无 launch/sync 错误。
  covers: 非 shift 迁移等价不变量、Shifted 数值不变量、AOT 双端一致。
  check_type: unit
- id: T02
  scenario: kernel wrapper `NonShiftedKernelsLaunch`：迁移后的三个非 shift 入口逐一 launch smoke（含 head kernel 仅消费前 `hc_mult` pre 通道的语义）。
  expect: 全部入口可加载 artifact 并成功 launch，无参数错位。
  covers: 非 shift 迁移等价不变量。
  check_type: unit
- id: T03
  scenario: module `PreShiftForwardWithNormBf16Test`：首层（identity pre）与第二层（回喂自身 pre，应复现非 shift fused 路径）两条链路，并验证 shifted pre 存储的 `h_post` / `h_res` 驱动 `PostForward` 与非 shift 路径一致。
  expect: 首层输出 = 残差首分量 norm 结果；第二层与 `PreForwardWithNorm` 数值对齐（同容差策略）；`PostForward` 两路输出一致。
  covers: 首层分支、Shifted 语义不变量、`h_post`/`h_res` 兼容不变量。
  check_type: unit
- id: T04
  scenario: 后端 fail-fast 与 pre 取值域：kunlun stub 调用新接口抛 `KLLM_THROW`；shifted 输出的 pre 系数落在 `(0, 1+eps]`。
  expect: 非支持后端显式失败不静默；pre 系数域断言通过。（commit 未含 stub 侧测试，建议补）
  covers: 失败分支、pre 取值域不变量。
  check_type: unit

### H. 资源/硬件约束（resource_constraints）

- 目标硬件 NVIDIA SM90 / SM90A（H20 等）；`mhc_kernel_wrapper_test` 仅在 `HAS_SM90 OR HAS_SM90A` 下注册，A10（sm86）等非目标平台跳过。
- AOT artifact 矩阵 hidden ∈ {4096, 5120, 7168}；测试环境须提供与 wrapper ABI 匹配的 mHC AOT artifacts，缺失环境显式 skip，但 H20 验收环境不得以 skip 代替通过。
- 新增 buffer 常驻显存：`h_pre_buffer` 与 `h_pre_identity_buffer` 各 `max_token_num × hc_mult` FP32，复用既有 `mhc_buffers` 分配通道。

### I. 回退方案（rollback）

- 单 commit 整体回退（`git revert 8152d8a5`）即可恢复 TritonWrapper 路径；无数据迁移、无存储格式变更、无配置兼容负担。
- shift 能力无运行时开关，通过"模型是否调用 `PreShiftForwardWithNorm`"控制；当前无模型接线，即默认整体不启用，非 shift 路径始终可用。

### J. 风险备注（risk_notes）

- Triton→AOT 迁移的数值等价风险：eps / sinkhorn / post_mult 等常量在 Python 生成端与 C++ 调用端任一侧不一致即产生参数错位或数值漂移，仅靠 T01 的 CPU reference 兜底，覆盖不到的组合仍是盲区。
- `h_pre_buffer` 为跨 sublayer 共享的单 buffer：DSV4 拥有 `pre_attention_mhc_` 与 `post_attention_mhc_` 两个 Mhc 实例且共享同一 `MhcBuffers`；在当前同步串行执行下"下一 sublayer 立即消费"成立，但若未来引入 layer overlap / 乱序执行，存在 pre 系数被覆盖的竞态风险。
- hidden 5120 的 post kernel 新启用 `vec8_head_serial` 静态分支与 persistent_split 分派阈值，仅靠静态分派测试覆盖，长序列（`total_tokens>=4096`）路径的实测覆盖有限。
- identity buffer 运行期只读依赖约定而非断言保护；误写会静默破坏首层语义。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [ ] [BLOCK] 本需求交付边界止于 module / layer / kernel 层，模型侧接线（DSV4 / GLM5-Next 切换 shift 模式）与配置开关属后续需求 — commit 事实如此，需确认与 TAPD 单预期一致。
- [ ] [?] TAPD story 1070131059138327565 原始标题 / 描述 / 验收标准本会话未拉取，本文件以 commit diff 回溯成文 — 请人工核对单据内容与本澄清是否一致，有出入以 TAPD 为准回写。
- [ ] [?] hidden 5120 对应的目标模型（疑为 GLM-5.3-Flash 系，与 cf3ad898 同期改动相关）及后续接线的验收环境 — 需补充确认。
- [ ] [AUTO?] `cross_subdomains` 为空、单子域 models — AI 默认按单子域处理。
- [ ] [AUTO?] complexity=XL（按影响面 ≥6 模块就高定档；单仓单人）— AI 默认 XL，需人扫一眼。
