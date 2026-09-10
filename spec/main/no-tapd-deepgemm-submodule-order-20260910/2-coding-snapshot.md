## Summary Card【必读】
- **改动范围（implementation_scope）**：`1-change-plan.md §B` 的 2 个改动点，全部落在**单一文件** `cmake/nvidia.cmake`（构建脚本，非业务代码）。①`git clone` 去掉 `--recursive`（:121 注释 / :123 命令）；②`checkout <pin>` 与 `submodule update --init --recursive` 交换相对位置，使 checkout 在前（:139-158）。无其他文件被改动。
- **调用链摘要（call_chain_summary）**：`cmake/nvidia.cmake:115` 块（门控 `GIT_FOUND AND ENABLE_DEEPSEEK_DEEPGEMM_FLAG`，开关由 :102 的 `HAS_SM90 OR HAS_SM90A` 决定）→ 产出 `${DEEPGEMM_SOURCE_DIR}` 树与三个 cache 变量 → 消费方：`csrc/device/CMakeLists.txt:68`（`DEEPGEMM_INCLUDE_DIRS` → `device` target 头文件搜索路径）、`:70`（`DEEPGEMM_LIBRARY_ROOT_PATH` 编译宏）、`setup.py:361-363`（拷贝 `deep_gemm` 包为 `ksana_llm/deepseek_deepgemm`）。**本次改动不改变任何接口签名或变量取值路径，只改变被填充目录的内容完整性。**
- **兼容风险（compat_risks）**：无数据兼容面（无字段/序列化/proto 变更，故 plan §D 整节删除）。灰度天然受 `ENABLE_DEEPSEEK_DEEPGEMM_FLAG` 限定，仅 SM90/90a 且 CUDA ≥ 12.8 进入改动块。回滚 = `git revert b3077840`，单文件、无状态残留。**已知边界**：`${DEEPGEMM_SOURCE_DIR}/build` 存在的缓存树会整块跳过（plan §G R1），本修复对其无效，由用户 CI 侧兜底。
- **测试前置（test_prep）**：容器需 SM90/90a（H100/H800 类；本机为 H20 `compute_cap 9.0`）+ CUDA ≥ 12.8。**关键前置：构建目录必须全新**（`build/third_party/DeepGEMM` 不存在或至少无 `build/` marker），否则走 skip 分支测不到本次修复 —— 这是首轮验证最容易踩空的地方。首轮验证关注点：`fmt/base.h` 是否就位、`third-party/` 下是否残留 `deep_jit`。
- **需回源（needs_reread）**：`1-change-plan.md §B`（施工清单与「必须逐字不变」区域清单）、`§G R1`（缓存树不自愈的边界）、`§Env 已执行的静态校验`（编码侧结论边界）；`0-clarification.md §B`（根因与现场依据）。

## Verification Handoff【必填，本项目新增】

- **本地自检能力**：**部分自检 —— 未执行编译，T5 未验证。**
  - **已执行**：①CMake 控制流顺序夹具 4 场景（用 `cmake/nvidia.cmake` 的逐字抽取文本 + 记录调用参数的 git 桩，覆盖全新 clone / 缓存树 / 中间态树 / 非目标平台），全部符合预期；②不变区域字节比对（patch/apply + develop.sh + cache 变量段与 HEAD 版 md5 一致；被搬运的 submodule 块逐字一致，确认只位移未改写）。
  - **未执行**：真实 clone、真实 `submodule update`、`deepgemm.patch` 的真实 `git apply`、`develop.sh` 的真实构建、以及 **`device` target 的真实编译（T5，即原故障点）**。
  - **明确声明**：编码环境本机**具备**编译条件（8× H20 SM90 + CUDA 12.8.61，`build_bad/lib/libdevice.a` 表明 `device` target 曾在本机构建成功），但**本次按用户决定只做静态校验、未编译**。因此**不得**将本次结论表述为「已编译通过」或「已验证通过」。容器侧必须独立重新编译，且**不得**采信本节的静态结论替代编译。

- **增量单测范围（unit_test_targets）**：**空** —— 理由见下。本改动为 CMake 构建脚本，仓库内无适用于它的单测框架目标，**且本次未新增任何测试文件**（plan §Env 已明确「仓库内不新增测试文件，仅记录判据」）。若在此列出 `deepgemm_submodule_pin` 之类名称，容器侧会因找不到该 target 而失败，属误导，故如实置空。
  - **替代方案（可在容器内直接执行，全部为二元断言）**：完成 cmake 配置后，在仓库根执行下列断言；命令中 `<BUILD_DIR>` 替换为实际构建目录。
    ```bash
    DG=<BUILD_DIR>/third_party/DeepGEMM
    # T1 pin 生效
    test "$(git -C $DG rev-parse HEAD)" = "559d79fb6994a58b8a15b4b93bf13ccc16edf247"
    # T2 子模块按 pin 的 gitlink 解析
    git -C $DG submodule status | awk '{print $1}' | tr '\n' ' ' \
      | grep -q "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8 553ec11ec06fbe0beebfbb45f9dc3c9eabd83d28"
    # T3 报错头文件就位
    test -s $DG/third-party/fmt/include/fmt/base.h
    # T4 无默认分支残留
    test ! -e $DG/third-party/deep_jit
    ```
  - **T5（编译级，权威）**：编译 `device` target，断言成功且日志无 `fmt/base.h: No such file or directory`、无 `unable to rmdir 'third-party/deep_jit'`。GCC/CMake 有缓存时建议 `--clean-first` 或全新构建目录，避免命中旧对象掩盖问题。

- **覆盖缺口对照**（`1-change-plan.md §E` 逐条）：
  | 测试点 | 是否已覆盖 | 说明 |
  |---|---|---|
  | T1 pin 生效（HEAD == 559d79fb…） | 部分 | 编码侧夹具以桩 git 验证**调用次序**正确；真实网络 clone 后的 HEAD 值**未验证**，由容器侧断言 |
  | T2 子模块按 pin 的 gitlink 解析 | 部分 | 同上：夹具confirm了 `submodule update` 在 `checkout` **之后**执行；两个真实 SHA **未验证** |
  | T3 `fmt/base.h` 就位 | 部分 | 夹具confirm了命令次序与目标路径构造；真实文件**未验证** |
  | T4 无 `deep_jit` 残留 | 部分 | 夹具confirm了 clone 不再带 `--recursive`（残留的成因）；真实目录**未验证** |
  | **T5 编译通过（原故障点）** | **未覆盖** | **本次未编译**，需容器侧执行，见上 |
  | T6 非目标平台零影响 | 已覆盖（静态） | 夹具场景 4：`ENABLE_DEEPSEEK_DEEPGEMM_FLAG=0` 时零 git 调用、不产生 `DeepGEMM` 目录 |
  | T7 缓存树行为不变 | 已覆盖（静态） | 夹具场景 2：`build/` marker 存在时输出 `already built, skipping`，零 clone/checkout/submodule 调用 |
  - 另有夹具场景 3（目录存在但无 `build/` marker）为编码侧新增的边界发现：该中间态树会**跳过 clone 但仍执行 checkout + submodule**，即**可自愈**；只有 `build/` marker 存在的树才不会自愈（对应 plan §G R1）。

- **是否需要集成测试**：**是**；`integration_test_requested: true`，标注 **`pending_integration_decision`**（是否自动化未决，见 F7）。默认降级为「人工在 GPU 容器内触发一次全新构建 + 人工判定结果并回填 `3-verify-report.md §C`」。理由：修复正确性最终只能由「全新 clone 场景下 `device` target 能编译」证明，无法由单测覆盖。

- **已知不确定项（供容器侧失败归因参考）**：
  - **可能导致编译失败**：① `git clone` 去掉 `--recursive` 后，若上游在 **clone 与 submodule update 之间的极短窗口**内再次改动默认分支，不影响结果（`submodule update` 完全由 checkout 后的 gitlink 决定），此项**风险低**；② 真实风险在 `checkout` 阶段：若 pin 的 commit `559d79fb` 在上游被 force-push 移除，`checkout` 失败仅打印 `message(WARNING)` 并**继续**用默认分支构建（`cmake/nvidia.cmake:146-148`），会**静默构建错误版本**而非报错 —— 若容器侧观察到 `Failed to checkout` 警告，请按失败归因上报，不要当作良性噪声。
  - **可能导致测试失败**：③ 若容器复用已有构建树且 `${DEEPGEMM_SOURCE_DIR}/build` 存在，将走 skip 分支、**测不到本次修复**（假阳性/假阴性都可能）；请务必用全新构建目录。④ `deepgemm.patch` 的 `git apply` 在 `checkout` 之后执行（顺序未变），若上游 pin 版本上下文变动会导致 `git apply` 失败并仅打印 WARNING 后继续（`:168-169`）—— 属既有行为，非本次引入。
