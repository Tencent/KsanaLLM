---
spec_version: "1"
spec_type: change
id: "1070131059137077611"
status: done
subdomain: main
cross_subdomains: []
complexity: L
work_type: feature
---

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）
新硬件（Pro5000 / Blackwell / SM120）支持：让 KsanaLLM 能在 Pro5000 环境下正常编译与普通推理。TAPD 中提及的性能评估/性价比属后续排期，非本 MR 范围（见 §C）。

### B. 目标（goal）
现状：KsanaLLM 目前无法在 Pro5000（Blackwell 架构，SM120/SM120a）环境下完成编译与推理：CMake 未覆盖 SM120/120a 架构（且 FA3 Hopper 判定会把 120a 误判为 Hopper）；`blockwise_gemm`、`moe` 子目录无 SM120 构建支持；libcurl/libzmq/tbb 子项目 CMAKE_C_COMPILER 未透传；SM120 无 `cvt .e2m1x2` 指令导致 hadamard_quant/quantization.cuh 编译失败；注意力后端 FA3/FA2 在 SM120 上不可用，需 FA4 兜底。

目标：KsanaLLM 在 Pro5000 环境**全量编译通过 + 普通推理跑通**。验证模型为 Qwen3-0.6B 与 DeepSeek-V2-Lite（模型层均已注册：`qwen3 → ARCH_QWEN`、`deepseek_v2 → ARCH_DEEPSEEK`），精度覆盖 **BF16 与 FP8（开源原生 FP8 权重）**——其中 Qwen3-0.6B 两种精度全测；DeepSeek-V2-Lite **只测 BF16**，其 FP8 在 SM120 上不支持、已剔除出验收范围（见 §C）；部署形态覆盖**单卡 + 多卡（TP/PP，样例 TP=2/PP=1）+ PD 分离**；验收口径为：全量编译通过，推理输出与 NVIDIA 卡（同权重）结果经团队内部 `local_diff` 脚本对比应近似，若差异较大由人工评估给出打分结果。

### C. 非目标（non_goals）
- 不做性能评估 / 性价比 benchmark（TAPD 提及，属后续排期）
- 不做 docker 镜像与 wheel 发布产物（本 MR 合入后再做）
- 不升级 CUDA 工具链及其余依赖（仅 FlashAttention 升级为 FA4）
- 不新增模型适配（Qwen3 / DeepSeek-V2-Lite 已支持）
- 不做分布式多机场景（仅单机多卡）
- **不支持 DeepSeek-V2-Lite FP8（含 block-fp8 权重）在 SM120 上运行**（2026-08-24 决策）：其 MLA 的 `kv_a_proj_with_mqa` 输出维为 576 = `kv_lora_rank(512) + qk_rope_head_dim(64)`，是 MLA 结构决定的固定值，不满足 SM120 blockwise FP8 内核的 `n % 128 == 0` 要求（576 = 4.5×128）。本 MR **不**为该 shape 引入 padding 或反量化兜底；内核入口保持现有的响亮报错（已含可执行提示）即为该配置的正确终态。原 §G **T05 随之剔除**，不再测试

### D. 影响面（impact_surface）
- 构建/CMake：`CMakeLists.txt`、`cmake/nvidia.cmake`（SM 120/120a 架构支持）；`cmake/external/libcurl.cmake`、`cmake/external/libzmq.cmake`、`cmake/external/tbb.cmake`（子项目 C 编译器透传）；`3rdparty/LLM_kernels/cmake/nvidia.cmake`、`csrc/kernels/nvidia/blockwise_gemm/CMakeLists.txt`、`csrc/kernels/nvidia/moe/CMakeLists.txt`（SM120 构建支持）
- SM120 内核：`3rdparty/LLM_kernels/csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm_sm120.cuh`（新增，CUTLASS SM120 blockwise FP8 GEMM）；`3rdparty/LLM_kernels/csrc/kernels/nvidia/others/tensorrt-llm/dev/utils/quantization.cuh`、`3rdparty/LLM_kernels/csrc/kernels/nvidia/others/humming/include/humming/kernel/hadamard_quant.cuh`（SM120 架构防护）（路径由 change-plan 查实修正）
- 注意力：`csrc/kernels/nvidia/flash_attn_cpp_wrapper.cpp`（SM120 跳过 FA3/FA2 走 FA4 Python 兜底）；`csrc/utils/attention_backend/flash_attention_backend.cpp`（FA3 Hopper 判定修复）（路径由 change-plan 查实修正）
- 层：`csrc/layers/nvidia/blockwise_matmul_layer.cpp`（DeepGEMM 仅支持架构编译，`ENABLE_DEEPGEMM` 开关）
- 依赖：FlashAttention 升级 FA4（Python 侧，requirements/setup）
- ~~样例：`examples/ksana_llm.yaml`（修改）+ 新增 `examples/ksana_llm_0.6.yaml`、`ksana_llm_base.yaml`、`ksana_llm_thinking.yaml`、`ksana_llm_thinking_fp8.yaml`（TP=2/PP=1 部署样例）~~ → **不是本 MR 交付物**（2026-08-25 `--reconcile` SR-1，用户拍板）：`ksana_llm.yaml` 的改动经查为本地调试残留、已回滚；4 个新增 yaml 是**本地验证配置**（跑 T02/T03/T06/T07 用，含内嵌构建号的机器绝对路径），保持 git untracked，**不提交、不清理**。本 MR 的影响面**不含 `examples/`**

**【2026-08-27 `--reconcile` SR-5 / SR-6 补记】** 上面 5 条写于 clarify/design 初轮，此后 design 经两次 `--redo` 补入 **Phase E（review 修复）** 与 **Phase F（MLA paged decode 护栏）**，其改动点**从未回写本节**，导致本节作为 L2 覆盖度基准时漏掉 9 个实际改动文件（rev8 逐文件比对 16 个提交侧 + 13 个工作区文件后查实）。现补齐：

- 注意力后端判定（Phase E-1/E-2）：`csrc/utils/attention_backend/flash_attention_backend.h`（新增 `IsFa3ArchSupported()` 静态判定，FA3 架构口径的**唯一来源**）
- MLA 门禁与注释修正（Phase E-3/E-4）：`csrc/layers/nvidia/flash_mla_attention_layer.cpp`（门禁改用 `IsMlaAttentionAvailable()`）、`csrc/kernels/nvidia/attention_kernel_wrapper.cpp`（失实注释修正）、`csrc/kernels/nvidia/flash_attn_cpp_wrapper_test.cpp`（架构感知断言）
- MLA paged decode 护栏（Phase F-1~F-5）：`3rdparty/LLM_kernels/csrc/kernels/nvidia/flash_mla/flash_mla.{h,cu}`、`.../flash_sparse_mla/flash_sparse_mla.{h,cu}`（各新增 `IsFlashMlaSupported()` / `IsFlashSparseMlaSupported()`，`#ifdef` 与 `#else` 两分支各一处定义）；`csrc/layers/nvidia/paged_mla_attention_layer.cpp`、`csrc/layers/nvidia/paged_sparse_mla_attention_layer.cpp`（`Init` 期 `KLLM_THROW` 护栏）
- 构建产物忽略规则（SR-5）：`.gitignore` 新增 `python/ksana_llm.egg-info/`（setuptools 生成物，零行为风险）
- 📌 **口径约定（避免再次脱节）**：Phase E/F 的改动点清单**以 `1-change-plan.md §B` 为准**，本节只做影响面归类。后续 design `--redo` 新增 Phase 时，须同步回写本节

### E. 行为不变量（invariants）
- **任何在 SM120 上不具备可用内核的路径，必须在尽可能早的阶段（编译期 / 模型加载期）响亮报错，绝不允许静默降级或产出脏数据**（2026-08-25 补记，由 P1-6 实证驱动：MLA paged decode 内核在 SM120 被编译为空函数体、调用点无守卫，导致「能出 token 但全是垃圾」。这条不变量此前只写在 `0-context-snapshot.md §D` 的约束清单里，未进 §E，故没有对应测试点 → 现补 T10/T11）
- BF16 与 FP8 推理输出均与 NVIDIA 卡（同权重、同 prompt）输出近似，经 local_diff 对比差异在可接受范围内（**适用范围限定**：仅对该架构上确实具备可用内核的模型/精度组合成立；不具备时以上一条为准）
- 多卡（TP=2/PP=1）形态下，同 prompt 输出与单卡结果尽量一致（同一 local_diff 口径）
- PD 分离形态下能启动并完成推理，输出合理（可读性/语义正确，不强制与单卡逐 token 一致）
- FP8 走 SM120 原生 blockwise 内核路径时输出正确，不因内核替换引入精度回归（**适用范围**：n、k 均为 128 倍数的权重 shape，如 Qwen3-0.6B；不满足对齐的 shape 属不支持配置，须在内核入口响亮报错而非静默降级或产出脏数据，见 §C）
- FA4 兜底路径（SM120 注意力）与既有 FA3/FA2 路径在非 SM120 架构上保持原行为不变（回归不受影响）

### F. 功能分支（functional_branches）
- 精度分支：BF16（FP16/BF16 权重） vs FP8（开源原生 FP8 blockwise 权重，走 SM120 blockwise_gemm）
- 注意力分支：SM120/120a → 跳过 FA3/FA2，走 FA4 Python 兜底；非 SM120（Hopper/Ampere 等）→ 维持 FA3/FA2 原路径（含 120a 不再误判 Hopper 的判定修复）
- 部署形态分支：单卡 / 多卡（TP=2、PP=1）/ PD 分离
- 编译开关分支：`ENABLE_DEEPGEMM` 开/关（blockwise_matmul DeepGEMM 仅支持架构编译）
- 架构分支：SM120 无 `cvt .e2m1x2` 指令 → hadamard_quant/quantization.cuh 的架构防护分支

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: 配置 SM120 架构后全量编译（cmake + build 全量目标）
  expect: 编译通过，产出可运行产物；非 SM120 架构编译不受影响
  covers: FA4 兜底/回归不变量、FA3 Hopper 判定修复分支
  check_type: manual
- id: T02
  scenario: Qwen3-0.6B BF16 单卡推理，与 NVIDIA 卡同权重输出做 local_diff
  expect: local_diff 近似，可接受范围
  covers: BF16 输出一致性不变量
  check_type: manual
  result: |
    ✅ **pass（有保留）—— 2026-08-26 VER-1 实测**，完整判据与局限见 `3-verify-report.md §C.1`。
    基准 = 用户提供的 `build/out_qwen3_0.6B_H20.csv`（N 卡 H20，同权重同 prompt，220 样本）。
    **主口径**（剥离 `<|im_end|>` 后处理差异后）：`first_mismatch 50.095 / lev 0.535 / rouge-w 0.761`。
    **判定依据不是绝对分数，而是与平台内噪声地板的比较**：同一张 SM120 卡上不同跑法之间
    本身就有 `lev 0.443~0.532`；跨平台的 0.535 仅比「同卡换精度」的 0.532 高 0.003 → 同量级。
    最终答案一致率：跨平台 **20.9%**，而 SM120 自身六种跑法两两对照为 **16.8%~36.8%**
    → 跨平台值落在平台内区间之内，**在本测量分辨力下检测不出平台差异**。
    输出健康度：**U+FFFD 零出现**、CoT 语言 218/220 一致、`</think>` 闭合率与长度均可比
    → 「说人话」成立，与 T04 的 DS-V2-Lite 垃圾输出是定性区别。
    ⚠️ **保留项（不得省略）**：本结论是「**未检出差异**」，不是「数值等价」。原因：
    ① 8 个 SM120 csv 配置各不相同，**没有任何两个是同配置跑两次** → 运行间方差与平台差异不可分离（→ VER-5）；
    ② 约 20% 样本在 `max_new_tokens=1024` 处截断、答案可提取率仅约 55%，数据集分辨力有限；
    ③ 基准与被测的 serving 后处理不同（`<|im_end|>` 保留与否），
    `0-context-snapshot.md §D` 的「同权重、同 prompt、同 seed」口径**只满足了权重与 prompt 两项**。
- id: T03
  scenario: Qwen3-0.6B FP8（开源原生 FP8 权重）单卡推理
  expect: 走 SM120 blockwise_gemm 路径，local_diff 近似
  covers: FP8 blockwise 内核正确性不变量、精度分支
  check_type: manual
  result: |
    🟡 **§E 跨平台口径 not_verifiable（本 MR 内）—— 2026-08-26 用户决策**：
    「N 卡的 BF16 结果 `out_qwen3_0.6B_H20.csv`，**FP8 的 N 卡暂时先不要了**」。
    ⚠️ **后果必须显式记账，不得当作已通过**：§E 不变量「FP8 推理输出与 N 卡近似」
    与「FP8 走 SM120 原生 blockwise 内核路径时输出正确，不因内核替换引入精度回归」
    这两条，**本 MR 内没有任何跨平台证据**。而 §J 明确把该内核列为「本 MR 正确性风险最高点」。
    **已取得的支撑（均不足以替代 §E 口径）**：
    ① 能启动 + 能推理 + 1935.6 tok/s；② 输出健康度正常（U+FFFD 零出现，格式/长度正常）；
    ③ **间接旁证**（`3-verify-report.md §C.1` 判据 3）：以 H20-BF16 为共同参照，
    SM120-FP8 的距离 `lev 0.560` 与 SM120-BF16 的 `0.538` 仅差 0.022，
    远小于「同卡 BF16↔FP8」固有差异 `0.532` → **FP8 路径未引入超出精度本身的额外偏差**。
    这是旁证不是证据：§E 要求的是**同精度跨平台**比对，此处基准是 BF16。
    补齐方式：在 N 卡上用同一 FP8 权重与同一 prompt 集跑一次，产出 FP8 基准 csv 后重跑 local_diff。
- id: T04
  scenario: DeepSeek-V2-Lite BF16 单卡推理
  expect: |
    **语义已变更（2026-08-25，用户复核输出实证后确认）**：原口径「local_diff 近似」在 SM120 上**不可达**。
    MLA decode 走 paged 路径 → `InvokeFlashMla`，而该内核是 sm90a `wgmma` 专属，在 SM120 上被编译为空函数体
    （实测符号大小 1 字节），输出 buffer 根本不被写入 → **读未初始化显存**。
    **端到端实证**（`build/out_ds-v2_bf16.csv`，即产出 1917 tok/s 那次跑的真实输出）：
    `" topNav Machine监视iPhone topNavuDavos 时间護 "The0 aN的城市。"`、
    `"…用离离离离离离…"`（单行连续数百个「离」）、含 U+FFFD 替换字符（token id 连合法 UTF-8 都拼不出）。
    同次 Qwen3-0.6B 对照组输出完全正常 → 排除环境/采样共因。**结论：DS-V2-Lite 在 SM120 上不能说人话，无法正常推理。**
    本 MR 已加加载期护栏（§B Phase F / F-1~F-5），故 T04 新预期为：**加载 DS-V2-Lite BF16 时在模型加载期收到响亮报错**
    （文案含 "requires the FlashMLA kernels" / "only built for SM90a"），与 T05 的处理同构。
    ⚠️ 1917 tok/s 是**高速产出乱码**的速度，空函数不报错 → 调度器认为每步成功 → 吞吐统计正常。不构成可用性证据。
    ⚠️ **不要拿该 csv 跑 local_diff**：分数必然极低，但含义是「路径没实现」而非「精度需调优」。
    真正在 Pro5000 上跑 MLA 模型需实现 SM120 版 paged MLA decode 内核，属独立 MR（候选路径见 1-change-plan.md §G）。
  covers: 静默降级禁止不变量（原「BF16 输出一致性不变量」在 SM120 上由 T02 Qwen3-0.6B BF16 承担）
  check_type: manual
- id: T05
  scenario: ~~DeepSeek-V2-Lite FP8 单卡推理~~ — **已剔除（2026-08-24 决策，见 §C）**
  expect: 不适用。该配置在 SM120 上为**不支持配置**：预期行为是 blockwise 内核入口的 `n % 128 == 0` 守卫响亮报错（`kv_a_proj_with_mqa` n=576），不再作为验收项
  covers: —（原覆盖的 FP8 blockwise 正确性不变量由 T03 Qwen3-0.6B FP8 承担）
  check_type: n/a
- id: T06
  scenario: 多卡（TP=2、PP=1）编译 + 推理，与单卡结果对比
  expect: 多卡输出与单卡尽量一致（local_diff 口径）
  covers: 多卡一致性不变量、部署形态分支
  check_type: manual
  result: |
    ✅ **pass（2026-08-26，用户实测）** —— 模型 **Qwen3-0.6B**，TP=2 正常。
    口径说明：本条验收为「能编译 + 能启动 + 能推理出结果」层级。
    **2026-08-26 VER-1 补充：与单卡的 local_diff 比对已补做**（原记「未做 → VER-1」的缺口已消）。
    §E 不变量「多卡形态下同 prompt 输出与单卡尽量一致（同一 local_diff 口径）」实测：
    单卡 bf16 vs TP=2 bf16 = `first_mismatch 146.589 / lev 0.443 / rouge-w 0.834`，
    最终答案一致率 23.6%。**这是全部对照组中最接近的一档**（rouge 0.834 高于跨平台的 0.761），
    与「TP 改变归约顺序 → 贪心解码下 argmax 在近平局处翻转」的预期一致 → 判 **pass**。
    选 Qwen3-0.6B 而非 DS-V2-Lite 是必然的：后者在 SM120 上会被 Phase F 护栏在加载期拦下（见 T04/T10）。
- id: T07
  scenario: PD 分离（Prefill/Decode 分离）启动并完成推理
  expect: 能正常运行并产出结果，输出合理（"说人话"），不强制逐 token 一致性
  covers: PD 分离部署形态分支、PD 输出合理性不变量
  check_type: manual
  result: |
    ⏸️ **not_run —— 本 MR 不验证（2026-08-26 用户决策：「PD 就先不测了」）**。
    ⚠️ **后果必须显式记录，不得当作已通过**：
    §B 目标里「部署形态覆盖单卡 + 多卡 + **PD 分离**」这一项，以及 §E 的「PD 分离形态下能启动并完成推理」
    这条不变量，**本 MR 零证据**——既非通过、也非失败，是未验证。
    与 SM100（T09）的性质不同：SM100 是**无环境**导致的客观不可验证；PD 分离是**有环境但主动缓验**，
    风险不能靠「改动方向是收紧」这类论据缓释。
    风险评估（代码推理，无实测背书）：本 MR 的改动集中在注意力后端分派（FA3/FA2/FA4）与 MLA 护栏，
    PD 分离影响的是调度/传输层，二者无直接耦合；且 TP=2（T06）已实测正常，说明多卡通信链路未被本 MR 破坏。
    故**倾向判断为低风险**，但这是推理不是证据。
    建议：合入前若有窗口，补一次 Qwen3-0.6B 的 PD 分离启动 + 推理（只需「能启动 + 说人话」，不需 local_diff）。
- id: T08
  scenario: SM120 上注意力走 FA4 兜底路径
  expect: 推理正确性通过（local_diff 近似），FA4 路径可用
  covers: FA4 兜底分支、注意力不变量
  check_type: manual
- id: T09
  scenario: 非 SM120 架构回归编译与推理
  expect: |
    原有行为不变，FA3 Hopper 判定修复不引入回归。
    **执行方式（2026-08-25 用户确认）**：Hopper/H20 部分由**回归测试流水线**执行，无需人工手测。
    ⚠️ **SM100（B100/B200/GB200）暂不考虑**（用户 2026-08-25 决策：无类似环境）。后果须显式记录：
    review rev2 修的 P1-1（恢复 FA3 枚举上界 `< 100`）唯一受影响架构就是 SM100，sm90 上前后行为一致抓不到该回归
    → **P1-1 只有代码推理、无实测背书**，记为已知无法验证项。
    风险可控性：改动方向是**收紧而非放宽**，SM100 从「被误分派到不可执行的 FA3」变回「不分派」，即恢复本 MR 之前的原状，
    即便无实测，其失败模式也不劣于改动前。
  covers: 非 SM120 原路径不变量、FA3 判定修复分支
  check_type: pipeline（Hopper 部分）/ n/a（SM100 部分，无环境）
- id: T10
  scenario: SM120 上加载 MLA 模型（DeepSeek-V2-Lite BF16）—— Phase F 护栏必须响亮触发
  expect: |
    模型**加载期**抛出可读异常（`paged_mla_attention_layer.cpp` 的 `KLLM_THROW`），
    **不得**出现「能启动、能出 token、但结果是垃圾」的旧行为（该旧行为已由 T04 的 csv 实证，非假设）。
    验证方式：① `module_mla_test --gtest_filter='MlaTest.ForwardWithFlashMla*'` 的失败原因应为护栏异常而非数值断言
    （SM120 上正确预期是 2 FAILED，判定细则见 2-handoff-manifest.json 的
    `optional_runtime_unit_target.expected_result_rev4.triage_rules`）；② 真机起服务加载 DS-V2-Lite BF16 观察启动日志。
    ① 已本地实测通过；② not_run。
  covers: 静默降级禁止不变量（0-context-snapshot.md §D）
  check_type: manual
- id: T11
  scenario: Hopper（H20/H800，SM90a）上 MLA 模型加载与推理 —— Phase F 回归
  expect: |
    `IsFlashMlaSupported()` / `IsFlashSparseMlaSupported()` 在 SM90a 上恒 `true`，护栏不触发，
    MLA 模型行为与改动前一致。这是 Phase F **唯一需要回归的架构**。
    **执行方式（2026-08-25 用户确认）**：并入 T09 的回归测试流水线，无需人工手测。
    流水线判据（唯一关注点）：
    ✅ 通过 = MLA 用例照常通过，且日志中**不出现** `requires the FlashMLA kernels`；
    ❌ 回归 = 日志出现该文案（说明护栏在 Hopper 上误触发，即 F-1/F-2 规避的宏目录作用域问题重现）。
  covers: 非 SM120 原路径不变量
  check_type: pipeline

### H. 资源/硬件约束（resource_constraints）
开发机：4 × Pro5000（Blackwell/SM120，每卡 73415MiB），Driver 580.82.07，CUDA toolkit 12.8（nvidia-smi 显示 13.0 为驱动上限，实际编译/运行用 12.8）。依赖：仅 FlashAttention 升级 FA4，其余依赖不升级。对比基准：NVIDIA 卡（同权重）参考输出 + 内部 local_diff 脚本（人工评估）。

### I. 回退方案（rollback）
改动集中在 CMake 条件分支（SM120 架构条件下生效）与新增文件：blockwise_gemm_sm120.cuh 为新增独立文件、FA4 兜底为架构条件分支。回退方式：条件编译开关关闭 / 删除新增文件即可，不影响既有架构路径，无数据迁移与配置兼容负担。（2026-08-25 `--reconcile` SR-1：原文的「examples yaml 为新增样例」已删除——这些 yaml 不进 MR，见 §D）

### J. 风险备注（risk_notes）
- SM120 原生 FP8 blockwise 内核（blockwise_gemm_sm120.cuh，CUTLASS）正确性依赖 CUTLASS 对 SM120 的支持与权重 blockwise 格式匹配，是本 MR 正确性风险最高点，必须真机验证（**T03**；原 T05 已剔除）。已查实的 shape 支持面：内核要求 `n % 128 == 0 && k % 128 == 0`，Qwen3-0.6B 全部满足；DeepSeek-V2-Lite 仅 `kv_a_proj_with_mqa`（n=576）不满足，dense MLP（11008）与 MoE 专家（1024/1408）均满足 → 该模型 FP8 已按 §C 剔除
- FA4 兜底为 Python 路径，与 C++ FA3 路径实现形态不同，行为/性能存在差异；本 MR 只保证正确性，性能差异留待后续性能评估
- 依赖未升级（仅 FA4），CUDA 12.8 + 旧依赖在 SM120 上的兼容面未全量验证，编译期可能暴露新问题
- local_diff 为内部脚本 + 人工评估，「近似/可接受」口径有一定主观性，验证阶段需明确阈值或样例集
- 多卡一致性口径 = local_diff 人工评估（TP=2）；PD 分离口径 = 能启动 + 输出合理（"说人话"），二者均为人工评估，验证阶段需明确样例集

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）
- [x] local_diff 打分工具归属 → 团队内部 python 脚本，人工评估 diff，本 MR 不产出打分工具
- [x] 性能评估/性价比 → 排除，属后续排期
- [x] docker 镜像 / wheel → 本 MR 合入后另行处理
- [x] 依赖与 CUDA 版本 → 不升级，仅 FA4；实际 toolkit CUDA 12.8
- [x] FP8 权重来源 → 开源模型原生 FP8 权重
- [x] 验证模型 → Qwen3-0.6B / DeepSeek-V2-Lite，BF16 + FP8 各测
- [x] 多卡 TP 规模验证范围 → **TP=2 即可，不测 TP=4**（样例已配 TP=2）
- [x] PD 分离验证深度 → **能启动 + 推理出结果 + 输出合理（"说人话"）**，不强制 local_diff 一致性
- [x] DeepSeek-V2-Lite FP8 在 SM120 的支持与否 → **不支持，剔除出验收范围**（2026-08-24 用户决策，由 review rev2 真机证据驱动）。根因：`kv_a_proj_with_mqa` n=576 不满足 blockwise 内核 128 对齐；不做 padding/反量化兜底，保持响亮报错。T05 作废，见 §C/§G
- [x] 开源原生 FP8 权重格式与仓库加载路径的匹配性 → **留 design 阶段确认**（AI 判断：仓库已有 weight_map 体系且 qwen3_weight_map.json 在分支上有改动，大概率可直接加载；若不可直接加载属加载适配问题）
