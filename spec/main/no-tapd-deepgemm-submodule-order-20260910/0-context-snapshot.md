## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：3（均为消费侧，无一篇覆盖本次故障区）
- 关键结论数：3（clarify）+ 4（design 补充）；待确认缺口数：1（原 2 条，design 阶段查实 1 条）
- 最近一次更新阶段：design（本文件第 2 次更新，`revision` 1 → 2）

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/1.1. 工程结构.md` — 相关原因：描述构建体系与第三方依赖引入方式 — 结论摘要：第三方依赖经 `cmake/external/*.cmake` 引入，`3rdparty/` 为内置子模块（LLM_kernels、mooncake-mock-store）。
- `ai_docs/code_wiki/12. 部署配置与使用.md` — 相关原因：描述打包阶段如何消费 DeepGEMM — 结论摘要：`setup.py` 在 `third_party/DeepGEMM` 存在时把其 `deep_gemm` 子目录拷为 `ksana_llm/deepseek_deep_gemm`（属消费侧，不涉构建获取）。
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — 相关原因：DeepGEMM 在算子层的落点 — 结论摘要：`deepseek_deepgemm_wrapper` 是 nvidia 后端 DeepGEMM 的封装落点（属消费侧）。
- **未命中说明**：`ai_docs/` 无任何文档描述 `cmake/nvidia.cmake` 的第三方库 clone / checkout / commit pin 流程，也无子模块顺序相关条目。
- `[design 补充]` **未命中（二次检索）**：`ai_docs/` 亦无「CI 构建缓存 / `build/third_party` 复用策略」相关文档，故 §C 缺口 2 只能依靠用户口述 + 现场材料判定，不能由知识库证实。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 第三方库获取逻辑集中在 `cmake/` 下（顶层 `CMakeLists.txt` 组织、`setup.py` 在 CMake 之上打包），改动应落在对应 `.cmake`，不要散到别处。
- DeepGEMM 产物有两条消费路径：C++ 侧经 `DEEPGEMM_INCLUDE_DIRS`（`cmake/nvidia.cmake:194`）暴露给 `device` target（`csrc/device/CMakeLists.txt:68`）；Python 侧由 `setup.py` 拷贝 `deep_gemm` 包。
- 构建改动必须保持 `ENABLE_DEEPSEEK_DEEPGEMM` 开关语义（仅 SM90/90a 且 CUDA ≥ 12.8 启用），非该平台不得受影响。
- `[design 补充]` **子模块解析必须且只能发生在 `checkout <pin>` 之后**：`git submodule update` 读的是当前 HEAD 索引里的 gitlink，`git checkout` 不会重解析子模块，故 checkout 之前执行的任何 submodule 拉取都等价于「按远端默认分支拉」，属无效动作并会留下与目标版本 `.gitmodules` 不匹配的残留目录。
- `[design 补充]` **`git clone` 不得带 `--recursive`**：clone 阶段尚未确定目标 commit，递归拉取既浪费又会制造上述残留（现场表现为 `unable to rmdir 'third-party/deep_jit'`）。子模块解析收敛到 `submodule update` 单点。
- `[design 补充]` **`DEEPGEMM_BUILT_MARKER`（`cmake/nvidia.cmake:135-136`）是本次改动的行为边界**：`${DEEPGEMM_SOURCE_DIR}/build` 存在时整块跳过，修复只对「全新 clone 且首次构建」的树生效，对已缓存构建树无作用（见 §D 约束与 plan §G R1）。
- `[design 补充]` **pin 值 `559d79fb...` 不得改动**：缺陷在顺序而非 pin；`cutlass` 在 `559d79f` 与上游 `66081d4` 之间完全一致（均 `f3fde583`/v4.2.1），已排除为诱因。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- 缺口：`ai_docs/` 未覆盖 DeepGEMM 的 commit pin 约定与子模块解析顺序 — 假设：该流程无既有文档化约定，本次修复不违背任何已记录约束 — 影响：若存在未检索到的构建约定，可能遗漏对齐项。**（design 阶段维持，无法由知识库证实）**
- ~~缺口：`ai_docs/` 未描述 CI 侧如何缓存 `build/third_party`~~ → `[design 补充]` **已查实并关闭**：CI 为新 clone 场景（用户确认「仅新 clone 必现」）；同时查实**已缓存构建树因 `build/` marker 存在会整块跳过修复**（plan §G R1），由用户在 CI 侧自行兜底，本仓不处理。

## D. 供 review 核对的约束清单【必填，可为空】
- 改动仅限 `cmake/nvidia.cmake`，**不得**改动 DeepGEMM 的 pin 值 `559d79fb6994a58b8a15b4b93bf13ccc16edf247`。
- `git checkout <pin>` 必须位于 `git submodule update --init --recursive` **之前**。
- `git clone` 不得再带 `--recursive`。
- `ENABLE_DEEPSEEK_DEEPGEMM_FLAG=0`（非 SM90/90a）路径行为不变。
- `[design 补充]` 只允许**调换两条 git `execute_process` 的相对位置**与**去掉 `--recursive`**；`COMMAND` / `WORKING_DIRECTORY` / `RESULT_VARIABLE` / `message(WARNING ...)` 分支不得改动，不得新增或删除命令。
- `[design 补充]` `cmake/nvidia.cmake` 的其余部分（`DEEPGEMM_BUILT_MARKER` 判定 :135-136、`deepgemm.patch` 与 `git apply` :160-175、`DG_USE_LOCAL_VERSION=0` + `develop.sh` :177-189、`DEEPGEMM_*` cache 赋值 :192-200）**必须逐字不变**。若 diff 触及这些区域，按计划外改动处理。
- `[design 补充]` 不得为 R1（已缓存树不自愈）新增额外 git 命令或删除 `build/` 目录的清理逻辑 —— 该场景由用户在 CI 侧兜底，属明确的范围外项。
