## Summary Card【必读】
- 改动范围（implementation_scope）：change-plan §B 全部 16 个改动点已在分支 `dev_260821_pro5000_cmake` 实现（commit `94ba76e9` 主体 + `a0099789` cmake log 清理 + `515b9180` CodeCC），工作区另有 5 个 examples yaml（1 改 4 新）。受影响模块：CMake 构建体系（顶层 + cmake/external + LLM_kernels）、SM120 blockwise FP8 内核（3rdparty/LLM_kernels）、注意力后端（flash_attn_cpp_wrapper / flash_attention_backend）、blockwise_matmul 层、examples 样例
- 调用链摘要（call_chain_summary）：attention_kernel_wrapper.cpp / paged_attention_layer.cpp → flash_attn_cpp_wrapper.cpp（FA 三分支分派：FA3 `sm∈[90,120)`、FA2 `sm∈[80,120)`、FA4 `sm≥120`）→ flash_attention_backend.cpp（库枚举口径 `>=90`）；blockwise_matmul_layer.cpp → blockwise_gemm.cu（`ENABLE_BLOCKWISE_GEMM_SM120` 分支）→ blockwise_gemm_sm120.cuh
- 兼容风险（compat_risks）：全部改动以架构条件隔离（HAS_SM120/HAS_SM120A/ENABLE_BLOCKWISE_GEMM_SM120），非 SM120 构建产物行为不变；FA4 为运行时检测可选依赖（缺失仅告警）；SM120 上 `enable_blocked_multi_token_forwarding_kv` 必须 false
- 测试前置（test_prep）：真机（4×Pro5000、CUDA toolkit 12.8、Driver 580.82.07、预装 flash-attn-4）+ NVIDIA 卡参考输出 + local_diff 脚本（内部工具，人工评估）；首轮验证关注点：T01 全量编译 → T02/T03 单卡 BF16/FP8
- 需回源（needs_reread）：1-change-plan.md §B（施工清单）、§E（T01~T09 验证矩阵）；0-clarification.md §H（资源约束）

## Verification Handoff【必填，本项目新增】
- 本地自检能力：**无编译条件，未验证**（本环境无 CUDA toolkit 12.8、无 Pro5000 GPU，无法做编译/语法级自检；非 SM120 路径的语法级检查亦不可行）
- 增量单测范围（unit_test_targets）：
  - `llm_kernels_nvidia_kernel_blockwise_gemm` — 编译目标（STATIC 库，SM120 配置下含 `ENABLE_BLOCKWISE_GEMM_SM120` 分支的 blockwise_gemm_sm120.cuh 编译验证）；容器侧需以 SM120/120a 架构配置 cmake 编译
  - 全量编译验证（对应 T01）— cmake 配置 SM120 后全量 build，覆盖 CMake 适配（nvidia.cmake、libcurl/libzmq/tbb、moe/blockwise_gemm 子目录、FA3 判定修复）
  - ⚠️ `flash_attn_cpp_wrapper_test` 在 `csrc/kernels/nvidia/CMakeLists.txt:44-45` 被注释禁用（非本 MR 改动），**不存在可用单测目标**；FA 分派逻辑只能靠真机推理验证（T02~T08）
- 覆盖缺口对照（change-plan §E 逐条）：
  - T01 全量编译 → 增量单测范围第 2 项覆盖；其余 T02~T09 全部为真机 manual（GPU 推理 + local_diff 人工评估），**不在容器单测范围**，需人工/集成环境执行
  - 补充项（SM120 无 FA4 环境的告警路径）→ 真机验证时覆盖
- 是否需要集成测试：**是**；`pending_integration_decision` — 验证依赖真机 GPU + 内部 local_diff 工具，自动化程度需人工触发 + 人工判定结果（见 1-change-plan.md Env）
- 已知不确定项（供容器侧失败归因参考）：
  - `blockwise_gemm_sm120.cuh` 编译风险（中）：CUTLASS 版本对 SM120 的支持边界未知，SM120/120a 编译可能暴露 CUTLASS API 不兼容 → **可能导致编译失败**
  - FA4 依赖缺失（高）：容器/真机环境未预装 flash-attn-4 时 `HasFA4()` 返回 false，SM120 推理直接不可用 → **可能导致测试失败**（编译不受影响）
  - FP4/E2M1 禁用路径（低）：quantization.cuh/hadamard_quant.cuh 的 SM120 防护为条件编译，非 SM120 编译不受影响 → 不影响本 MR 编译
  - `flash_attention_backend.cpp` FA3 枚举条件 `>=90`（低）：与 wrapper 分派口径 `>=90 && <120` 语义互补，非 SM120 行为不变

## 修复历史（仅 --redo 重入时追加，每次完整自包含）
（首次交接，无历史）
