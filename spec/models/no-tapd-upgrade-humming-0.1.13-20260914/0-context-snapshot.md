# 0-context-snapshot：升级 humming-kernels 0.1.5 → 0.1.13

## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：3
- 关键结论数：3；待确认缺口数：2
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- ai_docs/code_wiki/8.2. 算子封装与硬件后端.md — 相关原因：humming 作为 FP4 MoE 后端的选择入口 — 结论摘要：FP4（W4A16）走 MARLIN/HUMMING、FP4（W4A8）仅 HUMMING，由 MoE 工厂按量化+后端构造 `HummingFusedWfp4A16MoeLayer`/`HummingFusedWfp4Afp8MoeLayer`，上层只持 `BaseMoeLayer*`；本次升级不改变工厂选择逻辑，只影响 humming 后端内部 JIT 生成
- ai_docs/code_wiki/8. 模型与算子框架.md — 相关原因：humming 相关 layer 文件清单 — 结论摘要：`csrc/layers/nvidia/` 下 humming_fused_wfp4a16/wfp4afp8_moe_layer 等为上层调用方，均不在本次 diff 内（对外接口未变）
- ai_docs/code_wiki/12. 部署配置与使用.md — 相关原因：humming 被列为部署附加内核包 — 结论摘要：附加内核包含 `deep_gemm`、`humming`、`humming_tool.py`；升级后安装 pin 从 git commit 变为 `requirements.txt==0.1.13`，部署文档口径可能需同步（reflect 阶段候选回写点）

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- humming 仅经 MoE layer 工厂进入推理链路（FP4 W4A16/W4A8 路径），上层不直接依赖 humming Python 包；humming 相关改动限定在 `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/humming/`、`moe/humming_triton_fp8_quant/`、`cmake/nvidia.cmake` 与仓库根 `requirements.txt`
- humming JIT 链路内部设计（monkey-patch、缓存锁与自愈、variant/GEMM2 注入、fallback）的权威文档是 `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/humming/MIGRATION_TRACKING.md`（已随本次升级同步），编码/评审遇到细节以其为准
- `FP4_BACKENDS` 环境变量控制 `wfp4_moe_layer_test` 的 backend 选择（marlin / humming_w4a16 / humming_w4a8），未设跑全部

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- ai_docs 未覆盖 humming JIT 链路内部机制（monkey-patch 副作用屏蔽、cubin 缓存层次、variant 合法性断言） — 假设：MIGRATION_TRACKING.md 为唯一权威且已随本次升级更新 — 影响：若该文档与代码脱节，ai-design/ai-go/ai-review 的判断会随之偏差
- ai_docs 未记录 triton 版本敏感的三个 Triton 生成脚本（fused_moe / fused_moe_kernel_gptq_awq / fused_moe_gptq_int4_fp8_kernel）对 3.7.1 的兼容性结论 — 假设：nvidia.cmake 注释清单准确且升级已验证 — 影响：若未验证，triton 3.7.1 可能破坏非 humming 的 MoE kernel 生成（**已确认：兼容性已验证，2026-09-14 用户确认，缺口关闭**）

## D. 供 review 核对的约束清单【必填，可为空】
- 版本引用四处一致且均为 0.1.13：`requirements.txt`、`preprocess/CMakeLists.txt`（`HUMMING_KERNELS_VERSION`）、`jit/humming_jit_compiler.h`（`kHummingTargetVersion`）、`include/README.md`
- cache_key 前缀 `hv0.1.13` 在 Python（`_make_cache_key`）与 C++（fallback 拼接）两侧一致
- W4A16 跳过 GEMM2 注入、W4A8 保留注入的分流逻辑存在且生效
- fp8 quant 新签名 flag 全部烘焙为 legacy 等价编译期常量（cubin 保持 5 运行时参数），且 C++ 以 `allow_pdl=true` 启动
- 非 vendored 改动不得超出 0-clarification §D 影响面清单；`include/humming/` 57 个 .cuh 必须与 0.1.13 wheel verbatim 一致
