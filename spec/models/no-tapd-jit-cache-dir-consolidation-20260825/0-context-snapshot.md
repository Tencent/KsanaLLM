# 0-context-snapshot — JIT 缓存目录收敛

## 0. Summary Card【必读】
- 检索是否命中：是（弱相关）；命中文档数：3
- 关键结论数：3；待确认缺口数：2
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — 相关原因：humming / DeepGEMM 是算子后端落点 — 结论摘要：`deepseek_deepgemm_wrapper` 为 DeepGEMM 落点，humming 为 FP4 量化 MoE 后端，均属 models 子域算子面
- `ai_docs/code_wiki/8. 模型与算子框架.md` — 相关原因：humming 系列算子层位置 — 结论摘要：humming 层位于 `csrc/layers/nvidia/`（`humming_fused_wfp4a16_moe_layer.cpp` 等），由 MatMul/Moe LayerFactory 按编译宏与运行时配置选择
- `ai_docs/code_wiki/12. 部署配置与使用.md` — 相关原因：DeepGEMM 随包分发 — 结论摘要：DeepGEMM 的 `deep_gemm` 子目录打包为 `ksana_llm/deepseek_deep_gemm`，主仓 bridge 的 `DG_JIT_CACHE_DIR` 注入逻辑随包生效

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- ai_docs 无 JIT 编译缓存目录管理的专门文档；环境变量登记真源是 `docs/ksana_env_guide.md`（本次已同步登记 `KLLM_JIT_KERNEL_PATH` 并更新 `KLLM_DG_CACHE_DIR` / `DG_JIT_CACHE_DIR` 默认值描述）
- 环境变量优先级链不得打破：引擎级全路径覆盖（`KSANA_HUMMING_KERNEL_PATH` / `KLLM_DG_CACHE_DIR` / `DG_JIT_CACHE_DIR`）> `KLLM_JIT_KERNEL_PATH` > `$HOME/.cache/KsanaLLM`（见 0-clarification.md §B.3）
- `GetJitKernelCacheBaseDir()` 保持纯路径解析（无副作用、不建目录）；目录创建由各引擎或注入方自行处理

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- JIT 缓存对正确性的影响 — 假设：缓存仅为编译产物复用，目录迁移只影响冷启动时长，不影响计算正确性 — 影响：若假设错（如缓存含运行时状态），迁移目录需额外一致性处理
- LLM_kernels 子仓协同 — 假设：`jit_cache_dir.h` 的子模块提交须与主仓指针同步推进 — 影响：若两仓提交脱节，`humming_jit_compiler.cpp` / `compiler.cuh` / `deepseek_deepgemm_bridge.cu` 的 include 在 CI 拉子模块时失败

## D. 供 review 核对的约束清单【必填，可为空】
- `DG_JIT_CACHE_DIR` 注入使用 `setenv(..., /*overwrite=*/0)`，且仅当变量未设置/为空时生效
- 注入经 `std::call_once`（`InitializeRuntimeWithDevice` 路径）保证单次执行且早于首次 Compiler 懒构造
- 引擎级环境变量优先级高于 `KLLM_JIT_KERNEL_PATH`，三者（humming / trt-llm deepgemm / official deepgemm）行为一致
- `GetJitKernelCacheBaseDir()` 无副作用：不创建目录、不写环境变量
- HOME 未设置/为空时回退 `std::filesystem::temp_directory_path()/.cache/KsanaLLM`
- `docs/ksana_env_guide.md` 已登记 `KLLM_JIT_KERNEL_PATH`（含优先级与子目录拼接说明）
