### A. 问题分析与方案总述【必填】

- **问题分析（代码调研后补充的层面）**：`cmake/nvidia.cmake` 的 DeepGEMM 获取块把三条 git 操作写成了「先 `submodule update`、后 `checkout`」的顺序，且 `git clone` 带 `--recursive`。这一顺序在 2026-07-30 的 `d2153ec3`（MR !1517）引入时即已如此（当时 pin 的是 tag `v2.1.0`），此后 `8697f73e`（MR !1928）只把 pin 值从 `714dd1a4` 换成 `559d79fb`，未触碰顺序。缺陷长期潜伏，是因为在「上游默认分支的 `.gitmodules` 与 pin 版本一致」的时期，按默认分支拉子模块与按 pin 拉子模块结果相同，两种顺序不可区分。
  - 代码层面两个具体缺陷：①`git clone --recursive` 让子模块跟的是**远端默认分支**的 gitlink；②`git submodule update` 读取的是**当前工作区 HEAD 索引里**的 gitlink。两者都在 `checkout` 之前执行，等于全程按默认分支解析子模块，`checkout` 只切换主仓 HEAD、**不重解析子模块**，于是 pin 版本 `.gitmodules` 里需要的 `third-party/fmt` 永远不会被填充。
  - 影响面被 `if(EXISTS ${DEEPGEMM_BUILT_MARKER})`（`cmake/nvidia.cmake:136`）进一步收窄：`${DEEPGEMM_SOURCE_DIR}/build` 存在时整块跳过，所以本缺陷只在「全新 clone 且首次构建」的树上暴露，老构建树不受影响 —— 与用户确认的「仅新 clone 必现」一致。

- **方案总体思路**：把 git 操作序列改成**先钉住版本、再解析子模块**，即 `clone`（不带 `--recursive`）→ `checkout <pin>` → `submodule update --init --recursive`。核心意图是让 `submodule update` 成为**唯一**的子模块解析点，且它必然运行在 pin 版本的 HEAD 之上，读到的就是 `559d79f` 的 gitlink。
  - **为什么去掉 `--recursive`**：clone 阶段还不知道最终要哪个 commit，此时递归拉取纯属浪费且会留下与目标版本 `.gitmodules` 不匹配的残留目录（现场表现为 `checkout` 期的 `unable to rmdir 'third-party/deep_jit'`）。去掉后 clone 只取主仓，子模块解析完全交给 checkout 之后的 `submodule update`，单一职责。
  - **比选过的方案**：①`git clone` + `git fetch --depth 1 origin <pin>` + `checkout FETCH_HEAD` —— 对固定 SHA 更稳，但改动面大、且与仓库现有 `git apply` 补丁流程叠加后行为变化更多，收益不抵风险；②保留原顺序、在 `checkout` 之后**追加**一次 `submodule update` —— 能修好，但会留下「同一块里两次 submodule update」的冗余与一次白拉（默认分支子模块），不如直接调序干净。**选定方案①的简化形态**：仅调序 + 去 `--recursive`，不加新命令。
  - **pin 值保持不变**：`559d79fb6994a58b8a15b4b93bf13ccc16edf247` 本身正确（`cutlass` 在 `559d79f` 与上游 `66081d4` 之间完全一致，均为 `f3fde583`/v4.2.1），缺陷在顺序而非 pin。

### B. 代码定位【必填】

改动集中在单文件 `cmake/nvidia.cmake`，两处：

- `cmake/nvidia.cmake:119-123` — clone 分支：`git clone` 去掉 `--recursive`；新增单行注释说明子模块在下方 checkout 之后初始化。涉及命令：`execute_process(COMMAND ${GIT_EXECUTABLE} clone https://github.com/deepseek-ai/DeepGEMM.git ${DEEPGEMM_SOURCE_DIR} ...)`，结果变量 `GIT_CLONE_RESULT` 与失败处理（`FATAL_ERROR`）不变。
- `cmake/nvidia.cmake:138-158` — `else()`（未构建过）分支内的**块序调换**：
  - 原顺序：`message("Updating DeepGEMM submodules...")` + `submodule update --init --recursive`（旧 137-145 行）→ `message("Checking out ...")` + `checkout 559d79fb...`（旧 146-155 行）
  - 新顺序：`checkout 559d79fb...` → `submodule update --init --recursive`
  - 两条 `execute_process` 的 `COMMAND` / `WORKING_DIRECTORY` / `RESULT_VARIABLE` / `message(WARNING ...)` 分支**原样保留**，只交换相对位置；不新增、不删除任何命令。

不改动项（供 review 核对）：`DEEPGEMM_BUILT_MARKER` 判定（:135-136）、`DEEPGEMM_PATCH_FILE` 与 `git apply`（:160-175）、`DG_USE_LOCAL_VERSION=0` + `develop.sh`（:177-189）、`DEEPGEMM_SOURCE_DIR` / `DEEPGEMM_LIBRARY_ROOT_PATH` / `DEEPGEMM_INCLUDE_DIRS` 的 cache 赋值（:192-200）全部保持原样。

### C. 调用链影响【必填】

本改动只影响构建期 Git 操作顺序，不改任何对外接口签名；受影响的消费方均为「读构建结果」，无需同步改动：

- `DEEPGEMM_SOURCE_DIR` / `DEEPGEMM_LIBRARY_ROOT_PATH` / `DEEPGEMM_INCLUDE_DIRS`（`cmake/nvidia.cmake:192-200`，`CACHE ... FORCE` 写入）— 调用方：`csrc/device/CMakeLists.txt:68`（`target_include_directories(device PRIVATE ${DEEPGEMM_INCLUDE_DIRS})`）、`csrc/device/CMakeLists.txt:70`（`DEEPGEMM_LIBRARY_ROOT_PATH="..."` 编译宏）。变量取值路径不变，仅其指向的目录内容因顺序修正而变完整。
- `build/third_party/DeepGEMM/deep_gemm`（构建产物目录）— 调用方：`setup.py:361-363`（`src_dir.exists()` 时拷贝为 `ksana_llm/deepseek_deep_gemm`）。该拷贝在 DeepGEMM 构建成功后执行，顺序修正使其在全新 clone 场景下**首次**即可成功，属修复收益而非影响面扩大。
- `ENABLE_DEEPSEEK_DEEPGEMM_FLAG`（`cmake/nvidia.cmake:103/108/112`）— 调用方：`csrc/device/CMakeLists.txt:67` 的 `if(ENABLE_DEEPSEEK_DEEPGEMM_FLAG)` 门控，以及 `cmake/nvidia.cmake:111` 的 `add_compile_definitions(ENABLE_DEEPSEEK_DEEPGEMM=...)`。该开关语义不变，故非 SM90/90a 或 CUDA < 12.8 的构建**完全不进入** `cmake/nvidia.cmake:115` 的块，行为零变化。

### E. 测试要点【必填】

> `0-clarification.md` 为 `bugfix` 占位（无 `suggested_tests`），以下测试点由本阶段自补。判定均为二元。**T1–T4、T6 为纯文件系统/git 状态判定，可在无 GPU 环境执行**（已在 `/tmp/dgval` 用等价命令序列实测通过）；**T5、T7 需容器内真实构建**。

- **T1 全新 clone 后 pin 生效**：在全新构建目录执行 cmake 配置后，`git -C build/third_party/DeepGEMM rev-parse HEAD` 输出等于 `559d79fb6994a58b8a15b4b93bf13ccc16edf247`。→ 通过/不通过
- **T2 子模块按 pin 的 gitlink 解析**：`git -C build/third_party/DeepGEMM submodule status` 首列 commit 分别为 `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`（cutlass）与 `553ec11ec06fbe0beebfbb45f9dc3c9eabd83d28`（fmt）。→ 通过/不通过
- **T3 报错头文件就位**：`build/third_party/DeepGEMM/third-party/fmt/include/fmt/base.h` 存在且非空（实测参照值 105055 字节）。→ 通过/不通过
- **T4 无默认分支残留**：`build/third_party/DeepGEMM/third-party/` 下**不含** `deep_jit` 目录，且仅含 `cutlass` / `fmt` / `tilelang_ops`。→ 通过/不通过
- **T5 编译通过（回归原故障）**：SM90/90a + CUDA ≥ 12.8 容器内全新构建，`device` target 编译成功，日志中不出现 `fmt/base.h: No such file or directory`，亦不出现 `unable to rmdir 'third-party/deep_jit'`。→ 通过/不通过
- **T6 非目标平台零影响**：非 SM90/90a 或 CUDA < 12.8 时 `ENABLE_DEEPSEEK_DEEPGEMM_FLAG=0`，cmake 配置不打印 `Cloning DeepGEMM repository...`、不产生 `build/third_party/DeepGEMM`、配置成功。→ 通过/不通过
- **T7 缓存树行为不变**：`${DEEPGEMM_SOURCE_DIR}/build` 已存在的构建树上重新配置，输出 `DeepGEMM already built, skipping build process.`，且不执行 clone/checkout/submodule。→ 通过/不通过

测试类型归属：T1–T4、T6 为**构建脚本级**（可脚本化断言，归 unit 维度的构建冒烟）；T5、T7 为**集成级**（需容器与真实工具链）。

### F. 灰度回滚【必填】

- **灰度范围**：改动无独立开关，天然受 `ENABLE_DEEPSEEK_DEEPGEMM_FLAG` 限定 —— 仅 SM90/90a 且 CUDA ≥ 12.8 的构建进入被改代码块（`cmake/nvidia.cmake:115`），其余平台不执行，无需额外灰度动作。
- **回滚方式**：`git revert` 本改动所在的单个 commit 即可，改动面为单文件、两处块序调换，无状态残留、无数据迁移。
- **需清理的构建态**：回滚后若构建树为「本次修复后新 clone」的形态（含 `fmt`），无需清理即可继续用；若需复现修复前故障用于比对，删除 `build/third_party/DeepGEMM` 后重新配置即可。

### G. 风险待办【必填】

- **R1 已缓存构建树不在本次修复覆盖范围**：`cmake/nvidia.cmake:136` 的 `if(EXISTS ${DEEPGEMM_BUILT_MARKER})` 会在 `${DEEPGEMM_SOURCE_DIR}/build` 存在时**整块跳过** checkout 与 submodule update。故障现场的开发容器在 `develop.sh` 成功后会留下 `build/`（失败发生在更下游的 `device` 编译），因此**已失败过的树重新配置不会自愈**，仍缺 `fmt`。本地对照树 `build_bad/third_party/DeepGEMM` 即为该形态（`build/` marker 存在）。触发条件：复用失败构建树重跑；影响范围：仅该树，新 clone 不受影响。**缓解**：由用户在 CI 侧「现有 checkout 之后补一次 submodule update」兜底（用户已确认自行处理，本仓无 CI 配置文件，不在本次改动范围）；手工场景删除 `build/third_party/DeepGEMM` 后重新配置。
- **R2 上游默认分支再次变更 `.gitmodules` 的同源风险已消除但非根治**：本次修复使子模块解析不再依赖默认分支，故同类变更不会再致故障；但 `git clone` 仍会拉取完整默认分支历史后 `checkout` 到 pin，若上游默认分支出现**主仓层面的**不兼容变更（如 pin 的 commit 被 force-push 移除），`checkout` 会失败并仅打印 `message(WARNING "Failed to checkout ...")` 后**继续**用默认分支构建（`cmake/nvidia.cmake:146-148`），届时会静默构建错误版本。影响范围：生产非等价构建；本次不改动该既有容错逻辑，仅记录待办 —— 可评估将 checkout 失败升级为 `FATAL_ERROR`。
- **R3 编码环境具备编译条件，但本次未执行编译（用户决定）**：本机实测**满足**门控 —— 8× NVIDIA H20（`compute_cap 9.0` → SM90，`HAS_SM90=TRUE`）+ CUDA 12.8.61，且 `build_bad/lib/libdevice.a` 表明 `device` target 此前已在本机真实构建成功；上游默认分支仍为 `66081d4c`（与事故当天一致），故障现场可原样复现。**本次按用户决定只做静态校验**（CMake 顺序夹具四场景 + 不变区域字节比对），未跑真实 clone/编译。因此 T5 仍未被本机证伪，**不得**表述为「已验证通过」。

### Env 执行环境提示【必填】

- **能否在编码环境内做语法/类型级自检**：**能，且已执行**。见本节下方「已执行的静态校验」（CMake 控制流夹具覆盖 4 个场景、不变区域字节比对）。**但未执行真实编译** —— 按用户本次决定停在静态层。
- **是否涉及需要容器内才能验证的行为**：**是**。本机虽有 H20 + CUDA 12.8（门控满足、`device` target 曾构建成功），但 T5 的权威结论仍应来自容器内一次全新构建目录的完整 cmake 配置 + `device` target 编译；容器侧不得采信编码侧的静态校验结论替代编译。
- **建议的验证范围（增量单测目标）**：本改动为构建脚本，**无新增单测可落**（仓库内不新增测试文件）。以「构建冒烟断言」替代，供 `ai-go` 落 `2-coding-snapshot.md`：`deepgemm_submodule_pin` 冒烟用例，断言 T1（HEAD == pin）/ T2（submodule status 两个 SHA）/ T3（`fmt/base.h` 存在）/ T4（无 `deep_jit` 残留）/ T6（非目标平台零影响）/ T7（缓存树跳过）。
- **是否预判需要集成测试**：**是**。理由：修复的正确性最终只能由「全新 clone 场景下 `device` target 能编译」证明（T5）。建议自动化程度：**需人工触发 + 需人工判定结果** —— 在 GPU 容器内触发一次全新构建，以「编译成功且无 `fmt/base.h` 报错」为判定依据。

#### 已执行的静态校验（供容器侧归因参考，不可替代编译）

> 以下为编码侧在**无真实 clone、无编译**前提下完成的机制级校验，夹具用的是 `cmake/nvidia.cmake` 的**逐字抽取文本**（`find_package(Git QUIET)` 至 EOF），仅将 `git` 通过 `PATH` 前置为一个记录调用参数的桩程序。

- **顺序夹具 4 场景全通过**：①全新 clone → 调用序为 `clone`（**无 `--recursive`**）→ `checkout 559d79fb…` → `submodule update --init --recursive` → `apply`，次序正确；②已缓存树（`build/` marker 存在）→ 输出 `already built, skipping` 且仅有 `find_package` 的 `--version` 探测，零 clone/checkout/submodule 调用；③目录存在但无 `build/` marker（中间态失败树）→ 跳过 clone，但 checkout + submodule **仍执行**，即该形态可自愈；④`ENABLE_DEEPSEEK_DEEPGEMM_FLAG=0` → 零 git 调用、不产生 `DeepGEMM` 目录。
- **不变区域字节比对通过**：`set(DEEPGEMM_PATCH_FILE` 至 EOF 段（含 patch/apply、`develop.sh`、`DEEPGEMM_*` cache 赋值）与 HEAD 版本 **md5 一致**（`5ab5581584bf981c96045767ba37c582`）；`# Check if DeepGEMM is already built` 至 `else()` 段 md5 一致（`56a3fef1e02aa289a5e714847fc4c3a0`）；被搬运的 submodule 块在 HEAD 与新位置**逐字一致**（`3ffbef1e020091c56039710c5ed61951`），确认只发生位移、未改写。
- **未覆盖**：真实 git 网络行为、`deepgemm.patch` 的实际 `git apply` 结果、`develop.sh` 的真实构建、`device` target 的真实编译（T5）。
