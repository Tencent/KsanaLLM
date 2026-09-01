---
spec_version: "1"
spec_type: change
id: "no-tapd-jit-cache-dir-consolidation-20260825"
status: draft
subdomain: models
cross_subdomains: []
complexity: L
work_type: refactor
---

> 复杂度：按影响面维度定为 L——涉及主仓 + LLM_kernels 子模块仓共 5 个文件、需两仓协同提交；单子域、无状态机、无对外接口变更。
> 本需求为**回溯补文档**：代码已在本分支（`fast-blockwise`，基于 `upstream/master`）实现并提交（`269acad36` → `fedab3eb0` → `9b18bf0c4`），本澄清基于实际提交内容与用户口述确认。

### A. 工作类型（work_type）【必填，先于目标】

`refactor` — 架构重构（JIT 编译缓存目录结构收敛；次要动机为部署重定向能力，以新增环境变量形式在 §B 显式声明）

### B. 目标（goal）

**重构范围**：将 humming、trt-llm DeepGEMM、official DeepGEMM 三处 JIT 内核编译缓存目录统一收敛到共享基目录 `~/.cache/KsanaLLM/` 下；在 LLM_kernels 子模块新增共享头 `csrc/utils/nvidia/jit_cache_dir.h`（`llm_kernels::nvidia::GetJitKernelCacheBaseDir()`）供三处复用，主仓 `csrc/device/nvidia/deepseek_deepgemm_bridge.cu` 同步改用该共享实现。各引擎落盘位置变化如下：

| 引擎 | 旧位置（upstream/master） | 新位置 |
|---|---|---|
| humming | `$HOME/.cache/KsanaLLM/humming_kernel_files`（HOME 缺省时字面量 `/tmp` 前缀） | 路径不变，改经共享基目录解析 |
| trt-llm DeepGEMM | `$HOME/.ksanallm`（POSIX）/ `$APPDATA/ksanallm`（Windows） | `<基目录>/trtllm_deepgemm_kernel_files` |
| official DeepGEMM | DeepGEMM 库自身默认目录 | `<基目录>/official_deepgemm_kernel_files` |

**动机**（用户确认）：① 统一磁盘管理与清理（缓存集中一处）；② 目录规范化（遵循 XDG `~/.cache` 惯例，消除直接写 `~/.ksanallm`）；③ 部署侧可将全部 JIT 缓存统一重定向到独立磁盘/挂载卷；④ 集中后便于排查 JIT 编译与冷启动问题。

**已声明的行为差异**（用户确认全部声明；除下列各项外行为不变）：

1. **缓存位置迁移**：trt-llm DeepGEMM 与 official DeepGEMM 落盘位置变化；旧缓存**不做迁移**，升级后首次运行重新触发 JIT 编译（一次性冷启动代价）。
2. **新增环境变量 `KLLM_JIT_KERNEL_PATH`**：所有 JIT 缓存的共享基目录，主要定位是部署侧统一重定向（如挂载独立磁盘/卷，避免 `$HOME` 膨胀）。
3. **优先级链**：引擎级全路径覆盖（`KSANA_HUMMING_KERNEL_PATH` / `KLLM_DG_CACHE_DIR` / `DG_JIT_CACHE_DIR`）> `KLLM_JIT_KERNEL_PATH` > 默认 `$HOME/.cache/KsanaLLM`（HOME 未设置时回退 `<tmpdir>/.cache/KsanaLLM`）。
4. **注入机制约束**：official DeepGEMM 的收敛不修改第三方源码，经其自带 `DG_JIT_CACHE_DIR` 注入且 `overwrite=0`（用户显式设置优先）；注入须经 `std::call_once`（`InitializeRuntimeWithDevice` 路径）保证早于首次 kernel 调用触发的 Compiler 懒构造。
5. trt-llm DeepGEMM `getDefaultUserDir()` 随共享头移除 Windows（`APPDATA`）分支，统一为 POSIX 路径解析。

**一句话结论**：三处 JIT 缓存统一收敛到 `~/.cache/KsanaLLM/` 共享基目录并支持 `KLLM_JIT_KERNEL_PATH` 统一重定向，除上述声明的缓存位置迁移（旧缓存不迁移，首次重新编译）与新增环境变量外，不改变任何计算与编译行为。
