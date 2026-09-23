# 2-coding-snapshot：升级 humming-kernels 0.1.5 → 0.1.13

> **补档说明**：本需求为已完成实现的补档——代码先行存在于 `upgrade-humming-0.1.13` 分支（基于 upstream/master，4 个 commit：bb9ce4302 / feaccdeb2 / c86871a22 / 2d1dd5d46），spec 文档事后补齐。未走 `ai-design`（无 `1-change-plan.md`），改动地图以 `0-clarification.md §D` 为准。

## Summary Card【必读】
- 改动范围（implementation_scope）：humming-kernels 0.1.5 → 0.1.13 升级适配，65 文件 +3290/-1519——`requirements.txt` pin 0.1.13；`preprocess/CMakeLists.txt` 自动安装改配置期版本校验；`cmake/nvidia.cmake` triton 默认 3.2.0→3.7.1；`jit/humming_tool.py` API 适配（GROUP_TENSOR→GROUP、monkey-patch `current_context`、INDEXED fallback、variant stages 去 S2、warp_n cap、移除 `_fix_block_k_divisibility`、GEMM2 注入仅 W4A8）；`jit/humming_jit_compiler.{cpp,h}` cache key `hv<版本>` 前缀；`launcher/launcher.cu` `BuildTmaB` 新布局；`preprocess/pack_weight.cu` num_elements 参数；`moe/humming_triton_fp8_quant/generate_triton_fp8_quant.py` 0.1.13 签名 + USE_PDL；`include/humming/` 57 个 .cuh verbatim 同步；flash_mla / flash_sparse_mla CMakeLists 移除 ptxas -v；MIGRATION_TRACKING.md / include/README.md 文档同步
- 调用链摘要（call_chain_summary）：MoE layer 工厂（`moe_layer_factory`，FP4 W4A16/W4A8 → `HummingFusedWfp4A16MoeLayer` / `HummingFusedWfp4Afp8MoeLayer`，**本次未改动**）→ `humming_fp4_moe_layer.cpp`（C++ 编排，**本次未改动**）→ `jit/humming_jit_compiler.cpp`（cubin 缓存查找/生成，cache key 版本化）→ `jit/humming_tool.py`（Python 侧 JIT 源码生成，驱动 pip 包 humming-kernels 0.1.13）→ 本地 `include/humming/` .cuh 副本；旁路：`triton_wrapper` → `generate_triton_fp8_quant.py` 生成 fp8 quant cubin（5 运行时参数 ABI 不变，USE_PDL 烘焙）
- 兼容风险（compat_risks）：①新旧 cubin 缓存混存——依赖 `hv0.1.13` 前缀隔离，Python/C++ 两侧拼接必须一致；②USE_PDL 烘焙进 fp8 quant cubin，C++ launcher 必须以 `allow_pdl=true` 启动；③四处版本引用（requirements.txt / preprocess CMakeLists / kHummingTargetVersion / include/README.md）漏改任一导致校验失败或缓存 key 不一致
- 测试前置（test_prep）：H200（SM90a）、CUDA 12.x、`pip install -r requirements.txt`（humming-kernels==0.1.13 + triton 3.7.1）；首轮验证关注 cubin 全量生成与缓存命中
- 需回源（needs_reread）：`0-clarification.md §E` invariants（7 条，评审核对用）、`§F` 功能分支、`§D` 影响面文件清单

## Verification Handoff【必填，本项目新增】
- 本地自检能力：**本会话（补档 agent）无编译条件，未验证**。开发者记录的验证结果（commit bb9ce4302，非本会话产出）见 `0-clarification.md §G` T01~T04：默认套件/V4Pro × heuristic+extend 两模式全过（1684 cubin）、搜索缓存 14 单测全过、两轮 save→hit 一致、新旧缓存混存 key 隔离安全
- 增量单测范围（unit_test_targets）：`wfp4_moe_layers_test`（FP4 MoE 层主测试，含 marlin/humming_w4a16/humming_w4a8 三 backend，`FP4_BACKENDS` 可筛）；`humming_tool_test`（搜索缓存 14 单测）。容器侧只跑这些 + 其依赖
- 覆盖缺口对照：本需求为补档场景，无 `1-change-plan.md §E`；以 `0-clarification.md §G` 四条测试点为准——T01/T03/T04 由 `wfp4_moe_layers_test`（sandbox）覆盖，T02 由 `humming_tool_test`（unit）覆盖，无缺口
- 是否需要集成测试：否（wfp4_moe_layers_test 已含 layer 级端到端 sandbox 验证；无 `pending_integration_decision`）
- 已知不确定项（供容器侧失败归因参考）：本会话未复跑任何测试，容器侧复跑时注意——①triton 版本必须为 3.7.1（`KSANA_REQUIRED_TRITON_VERSION` 校验，不匹配导致 cmake 配置期失败）；②humming Python 包必须 `__version__ == 0.1.13`（否则 FATAL_ERROR，可能导致编译失败）；③H200 之外的非 SM90 构建走 stub 链接，理论上不受影响但本次未验证（可能导致链接失败，低概率）

## 修复历史（仅 --redo 重入时追加，每次完整自包含）
- 无（首次补档，revision 1）

## 评审驱动修复记录【2026-09-14，go_only review FIX-1，非 --redo】
- 针对报告 `4-reviews/20260914-1131-go_only.md` P1-1（`_quant_tensor_kernel` 0.1.13 参数槽错位）：
  - `csrc/kernels/nvidia/triton_wrapper.cpp` `InvokeHummingFp8Quant` 补第 6 运行时参数槽 `int m_rows = num_tokens`（humming 0.1.13 `M_ROWS`，上游语义 = scale buffer 行数 = `inputs.size(0)`），args 由 7 指针（5 显式 + 2 scratch）变为 8（6 显式 + 2 scratch），与 cubin KPARAM_INFO 8 槽 / CBANK_PARAM_SIZE 0x38 严格相等，消除 `cuLaunchKernelEx` 对 `args[7]` 的越界读
  - `3rdparty/.../generate_triton_fp8_quant.py` 契约注释修正（原"5-runtime-param layout"表述错误）
- 已知不确定项变化：原"本会话未复跑测试"部分补齐——`ninja -j64` 259/259 无 error；`humming_fp8_quant_test` 2/2 PASSED（PrecisionTest 数值 + PerfTest 1~8192 tokens，端到端走 `cuLaunchKernelEx` 8 参数路径）；PTX/SASS 静态证据见评审报告 A/C 节
- 旧 cubin **无需**重新生成：cubin 参数表（8 槽）未变，本次仅修正 C++ 传参侧
- 注意：修复已提交 `46d3ff103` 并 push；`2-handoff-manifest.json` 的 `produced_by_commit` 已同步更新为该 commit（F5 校验可用）
