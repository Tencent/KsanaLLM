---
spec_version: "1"
spec_type: change
id: "no-tapd-deepgemm-submodule-order-20260910"
status: draft
subdomain: main
cross_subdomains: []
complexity: M
work_type: bugfix
---

> 复杂度：按影响面维度定为 M —— 单子域（main 兜底）、改动 1 个文件（`cmake/nvidia.cmake`）、bugfix 性质、无兼容负担。
> 本需求为**回溯补文档**：修复已在分支 `dev_260910_fix_deepgemm` 实现并实测验证（工作区未提交），本澄清基于实际改动、上游核对结果与用户口述现场确认。

### A. 工作类型（work_type）【必填，先于目标】

`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）

### B. 目标（goal）

**修什么**：修复 CI 构建中 DeepGEMM 子模块未按 pin 的 commit 解析、导致 `fmt/base.h` 缺失的编译失败。

**复现路径**：CI 流水线全新 clone（无现成 `build/third_party/DeepGEMM`）→ cmake 配置进入 `cmake/nvidia.cmake` 的 DeepGEMM 获取流程 → 编译 `device` target 时报错。

**期望行为 vs 实际行为**
- 期望：`third_party/DeepGEMM` 检出 pin 的 commit `559d79fb6994a58b8a15b4b93bf13ccc16edf247`，并按**该 commit 的** `.gitmodules` 拉齐子模块（`third-party/cutlass` + `third-party/fmt`）。
- 实际：`third-party/fmt` 为空目录，编译 `csrc/utils/format.hpp` 时 `fmt/base.h` not found。

**根因**：`cmake/nvidia.cmake` 中 `git submodule update --init --recursive` 排在 `git checkout 559d79fb...` **之前**。`git clone` 落在上游默认分支上，先更新子模块会把 `cutlass`/`fmt` 钉到**默认分支**的 gitlink；随后的 `checkout` 只切换主仓 HEAD，不回带子模块，也不会按新 `.gitmodules` 重拉。上游 `main` 已于 2026-09-10 把 `third-party/fmt` 换成 `third-party/deep_jit`（`https://github.com/deepseek-ai/DeepJIT.git`，commit `66081d4` "Public Release 26/09 (#432)"），而 pin 的 `559d79f` 要的是 `fmt`，于是 `fmt` 永远补不上。

**修复范围**：`cmake/nvidia.cmake` 一处 —— ①`git clone` 去掉 `--recursive`；②`checkout` 提到 `submodule update` 之前。
**不在本次范围**：CI 流水线侧兜底（在现有 `checkout` 后补一次 `submodule update`）由用户自行在流水线处理，本仓无 CI 配置（无 `.gitlab-ci.yml` / `Jenkinsfile` / `.github`）。

**现场依据**

- **现象摘要**：FATAL 级编译失败，`fmt/base.h` not found。伴随 `git checkout` 期日志 `unable to rmdir 'third-party/deep_jit'`，且 `third-party/fmt` 为空目录。
  报错链路（已实测核对）：`csrc/device/nvidia/deepseek_deepgemm_bridge.h` → DeepGEMM 头 → `DeepGEMM/csrc/utils/format.hpp`（该文件即「fmt 头的 wrapper」，`#define FMT_HEADER_ONLY` 后 `#include <fmt/base.h>`）→ 经 `DEEPGEMM_INCLUDE_DIRS`（`cmake/nvidia.cmake:196` 含 `${DEEPGEMM_SOURCE_DIR}/third-party/fmt/include`）解析 → 空目录导致找不到。
- **触发条件**：上游默认分支 `.gitmodules` 变更后，**全新 clone 必现**；已有完整 `fmt` 的缓存构建树不受影响。仅在 `ENABLE_DEEPSEEK_DEEPGEMM_FLAG=1` 时进入该分支，即 SM90/90a 且 CUDA ≥ 12.8（`cmake/nvidia.cmake:102`）。
- **现场材料**：CI 构建号 上午 `428f88`（当时默认分支仍含 `fmt`，可编过）→ 下午 `ffbcf6fb`（clone 到 `cutlass` + `deep_jit`，编译失败）。编码侧分支 `dev_260910_fix_deepgemm`。
- **已排除**：`cutlass` 在 `559d79f` 与上游 `66081d4` 之间**完全一致**（均为 `f3fde583` / v4.2.1），非本次诱因；`559d79f` 的 pin 值本身正确，不是 pin 错。
- **与已知模式的关系**：`ai_docs/` 未见同类条目（详见 `0-context-snapshot.md`）。
