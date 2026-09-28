# 1-change-plan — GDN triton 3.7.1 ABI 对齐

### A. 问题分析与方案总述【必填】

- **问题分析**：如 `0-clarification.md` §B 所述，两处版本要求互斥。设计阶段进一步定位到**改动的真正落点是实参约定，不是版本号**：

  - 用 PTX（`.param` 声明）与 `cuobjdump -elf`（`EIATTR_KPARAM_INFO`）逐 kernel 对比 **3.7.1 生成**与**仓库里既有的 <3.6 生成**产物（同几何 `merge_16x16_to_64x64_inverse_kernel_H_32_…`）：
    ```
    旧(<3.6):  [0x00/8/ptr] [0x08/8/ptr] [0x10/8/ptr] [0x18/8/ptr] [0x20/4/val]              = 5
    新(3.7.1): [0x00/8/ptr] [0x08/8/ptr] [0x10/8/ptr] [0x18/8/ptr] [0x20/4/val] [0x28/8/ptr] [0x30/8/ptr] = 7
                └──── 前 5 个逐字段完全一致 ────┘ └── 尾部多 2 个 8 字节全局指针 ──┘
    ```
    **12/12 个 kernel 一律尾部 +2，前面参数无剥无换序。**

  - ⇒ 断言注释说的 *"新版本 value-1 特化剥签名槽"* **方向写反了**：不是"剥"，是"尾部追加隐式 scratch 对"（`global_scratch` / `profile_scratch`）。
  - ⇒ 生产侧 `TritonArgs`（`triton_args.h:37`）本来就返回 `sizeof...(Args) + 2`，**新旧 cubin 都能跑**；真正受害的是按旧约定（+0）写死的手写实参数组，全仓 14 处**全在 `csrc/kernels/nvidia/gdn_kernel_launch_test.cpp`**。`InvokeTritonKernel` 不做任何补齐（`triton_wrapper.cpp:333` 直接 `cuLaunchKernelEx`），实参不足即驱动读越界 ⇒ SIGSEGV。

- **方案总体思路**：**对齐约定，而不是回退版本**。

  - 备选（已排除）—— **把 triton 退回 `[3.2, 3.6)`**：需同时改 `nvidia.cmake` 的钉，且下次谁再升又炸；CMake 侧钉是给 4 个 MoE 生成器用的，为 GDN 一个模块拉低全仓版本不划算。
  - 备选（已排除）—— **只删断言**：让生成能跑，但测试仍会因实参不足 SEGV（本阶段实测确认）。
  - **采用**：删掉与 CMake 互斥的版本断言，并让 14 个手写数组跟上「尾部 +2」这一**已成文的生产约定**（`triton_args.h` 的注释与实现都是这个约定，测试是唯一没跟上的）。选它是因为它把测试对齐到生产实际使用的约定，而不是新造一个约定。

  设计上刻意**不**去动 `TritonArgs` / `InvokeTritonKernel` —— 它们本来就对，改了反而引入新约定。

### B. 代码定位【必填】

- `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/_compat.py` — **删除版本断言**（第 32-35 行 `assert (3, 2) <= _triton_version.release[:2] < (3, 6)` 及其上方注释），同时删除随之无用的 `from packaging.version import Version` 导入（`Version` 在该文件其余部分无使用）
- `csrc/kernels/nvidia/gdn_kernel_launch_test.cpp` — **14 个手写实参数组对齐 +2**：
  - 文件级零变量：在匿名 namespace 常量区（`kNumSlots` 之后）新增 `static CUdeviceptr kScratchZero = 0;`；删除原 `TEST_F(…PackedDecode…)` 内的同名局部 `static CUdeviceptr kScratchZero = 0;`（其余测试取不到它）
  - 11 个定长数组：`fwd_args[16]→[18]`、`fps_args[17]→[19]`、`c1_args[25]→[27]`、`c1b_args[15]→[17]`、`clc_args[5]→[7]`、`csd_args[7]→[9]`、`str_args[5]→[7]`、`wyr_args[10]→[12]`、`ch_args[12]→[14]`、`co_args[10]→[12]`、`rng_args[12]→[14]`，并在初始化列表尾部追加 `&kScratchZero, &kScratchZero`
  - 2 个不定长 `c1d_args[]`（`GdnCausalConv1dUpdateLaunches` / `SpecCausalConv1dUpdateLaunches`）：追加 `&kScratchZero, &kScratchZero`
  - `pd_args[]`（`PackedDecodeLaunches`）：**本来就已含** `&kScratchZero, &kScratchZero`，**不改**
  - 2 处 `static_assert(sizeof(c1d_args) / sizeof(void*) == 17, "conv1d_update ABI = 17 slots")` → `== 19`、文案 `"conv1d_update ABI = 19 slots"`
  - **追加项必须是「指向 0 的指针」**（`&kScratchZero`），**不能**靠数组长度 +2 让多出元素零初始化为 `nullptr` —— `cuLaunchKernelEx` 的 `kernelParams` 是「指向参数值的指针」数组，`nullptr` 会导致驱动解引用空指针

无 Phase 拆分，两处改动必须同批（只删断言则测试 SEGV，只改测试则生成仍失败）。

### C. 调用链影响【必填】

- `_compat.py` 被 import 的链路：`gen_gdn_cubins.py` → `_model_cmds()` / `_universal_cmds()` → 子进程 `python3 cubin_gen/<kernel>.py` → `from gdn.ops…` → `gdn/_compat.py`。删除断言后该链路无其他行为变化。
- `gen_gdn_cubins.py ensure` 的调用方：`csrc/models/qwen3_5/qwen3_5_test_helper.h:106` `EnsureGdnCubinsForTest`（被 `qwen3_5_test.cpp:408`、`qwen3_5_moe_test.cpp:104` 调用）。
- `gdn_kernel_launch_test.cpp` 的实参数组只被本文件的 `InvokeTritonKernel(...)` 消费，**无外部调用方**。
- **生产推理路径不受影响**：`gated_deltanet_attention.cpp` / `gdn_kernel_wrapper.cpp` 走 `TritonArgs`（已 +2）。本机 0.8B 真实服务已验证（见 §E）。

### E. 测试要点【必填】

澄清为 `bugfix` 占位模板、无 `suggested_tests`，按 R-PLAN-03 在本节自补可验证测试点。每条二元可判：

- **T1** `gdn_kernel_launch_test` 全绿：`--gtest_filter` 不带过滤整跑，期望 **15/15 PASSED、0 FAILED**（修前为 SIGSEGV 全崩）。含 3 个此前因缺产物 SKIP 的用例：`SpecCausalConv1dUpdateLaunches` / `FusedRecurrentFwdLaunches` / `FusedRecurrentFwdLaunchesMtp2`（需 `ensure --mtp 1/2` 补齐变体）。**单元测试（unit）**
- **T2** `qwen3_5_test`：`Qwen35DenseTest.ForwardTest` 由 SKIP 转为 **PASSED**（真实 4B checkpoint 前向，含 MTP 路径）**单元/集成边界（unit，自带真实权重）**
- **T3** `qwen3_5_moe_test` / `qwen3_5_config_parser_test` / `qwen3_5_moe_config_parser_test`：期望 1/1、19/19、8/8，即 **0 FAILED**。**单元测试（unit）**
- **T4** 真实服务端到端：起 `qwen3.5-0.8B`（`/root/yaml/ks_08b_standalone.yaml`，TP1，`enable_auto_prefix_cache: true`），三条 prompt 全部 `finish_reason: stop` 且输出成句、无重复、不跑题；服务日志 **0 条** `Failed to load triton` / `CUDA error` / `Traceback`。**集成测试（integration）**
- **回归**：`gdn_kernel_launch_test` 修前是 SEGV（非 FAIL），修后必须从"崩溃"变为"通过"，不得出现"部分通过 + 部分 SKIP"以外的中间态。

### G. 风险待办【必填，可为空】

- **风险 R1｜清库后产物不全导致 SKIP 被误读为通过**：`ensure --mtp` 默认 0，只跑一遍会缺 `SISQ_2/3`、`conv SPEC_1` 变体，3 个用例 SKIP。**触发条件**：cubin 目录被清空或换机。**影响**：表面"无失败"，实际少验了 3 个用例。**处置**：CI/新机上按 `--mtp 0/1/2` 各跑一次；本次已在 0-context-snapshot §6 记录。
- **风险 R2｜CMake 侧仍钉 3.7.1**：本次只删了 GDN 侧断言，未动 `KSANA_REQUIRED_TRITON_VERSION`。若将来有人升级 triton，**同一类 ABI 漂移会再次发生在 `TritonArgs` 覆盖不到的手写数组上**（本次已清空该文件，但新增调用点若手写数组仍会踩）。**处置**：新增 triton 调用一律走 `TritonArgs`。
- **风险 R3｜两个独立预存问题未处理**（不在本次范围，见 `0-context-snapshot.md` §5）：`models` 库测试二进制的堆损坏、`Qwen35DenseFp8ForwardTest` 缺 ensure。**影响**：前者会让部分单元测试无法在本机跑完；后者是执行顺序依赖的 flaky 源。

### Env 执行环境提示【必填，本项目新增】

- **能否在编码环境内做语法/类型级自检？** 能 —— 本机（4×L40，SM89）具备完整编译条件，`./build_ksana.sh test <target>` 可编可跑；`-fsyntax-only` 亦可用于无目标文件时的语法级检查。
- **是否涉及需要容器内才能验证的行为？** 否 —— 依赖 GPU 与真实权重，本机（4×L40，SM89）具备完整条件，GDN kernel 发射正确性 / 4B dense 前向 / 0.8B 真实服务均在本机跑通。
- **建议的验证范围（增量单测目标）**：`gdn_kernel_launch_test`（主）、`qwen3_5_test`、`qwen3_5_moe_test`、`qwen3_5_config_parser_test`、`qwen3_5_moe_config_parser_test`。
- **是否预判需要集成测试**：是 —— 只跑单测无法排除"生产路径的 `TritonArgs` 与真实 cubin 不匹配"。**自动化程度**：可全自动（脚本起服务 + curl 三条 prompt + 断言 `finish_reason` 与日志无 triton 报错）。
