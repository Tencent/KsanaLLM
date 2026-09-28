# 0-context-snapshot — 代码侧现状勘察

> 澄清阶段的检索快照：改前代码长什么样、关键约束在哪。供 `ai-design` / `ai-review` 回读。

## 1. 版本要求的两处真源

| 位置 | 内容 | 性质 |
|---|---|---|
| `3rdparty/LLM_kernels/cmake/nvidia.cmake:67-130` | `KSANA_REQUIRED_TRITON_VERSION` 默认 `3.7.1`；configure 时读已装版本，不符即 `pip install --force-reinstall --no-deps triton==3.7.1`；可 `-D` 覆盖、`DISABLE_GENERATE_TRITON_KERNEL` 整段跳过；失败仅 WARNING | **强钉**（且会自动改环境） |
| `.../vllm/main/gdn/_compat.py:32-35` | `assert (3,2) <= triton < (3,6)`，注释原文「锁 Triton [3.2, 3.6)：新版本 value-1 特化剥签名槽，C++ 侧 ABI 错位」 | **断言**（阻碍生成） |

两者互斥。CMake 侧还管着 4 个 MoE 生成器（`fused_moe` / `fused_moe_kernel_gptq_awq` / `fused_moe_gptq_int4_fp8_kernel` / `humming_triton_fp8_quant`），但 GDN 生成器**不**经 CMake，由测试/运行时的 `EnsureGdnCubinsForTest` 按需调用。

## 2. 为什么平时不炸

`gen_gdn_cubins.py` 的 `ensure` 子命令（`:260` 起）：

```python
expected = _universal_cmds(dts) + _model_cmds(H_key, HV, D, mtp, dts)
missing  = [(cmd, path) for cmd, path in expected if not _kernel_complete(path)]
if not missing:
    return          # ← 提前返回，_compat 从未被 import
```

本机 cubin 已缓存 ⇒ 走这条 ⇒ 断言永不触发。CI 是干净缓存、必须真编 ⇒ 必炸。

## 3. 两条 CI 信号 = 一个根因（守卫有无之分）

| 测试 | 守卫 | 表现 |
|---|---|---|
| `Qwen35DenseTest.ForwardTest`（`qwen3_5_test.cpp:408`） | `if (!EnsureGdnCubinsForTest(16,32,8192)) GTEST_SKIP(...)` | **SKIP** —— 把问题掩盖 |
| `Qwen35DenseFp8ForwardTest.ForwardTest`（`:667`） | **无 ensure、无守卫** | **FAILED** —— 唯一把问题暴露出来的 |

## 4. C++ 侧的实参约定（改动的真正落点）

| 机制 | 位置 | 行为 |
|---|---|---|
| 生产路径 | `csrc/kernels/nvidia/triton_args.h:37` `TritonArgs(Args*...)` | 返回 `std::array<void*, sizeof...(Args) + 2>`，**尾部自动追加 `&kTritonScratchZero` 两次**（`:24-26` 注释：「Triton >= 3.x appends two implicit CUdeviceptr params (global_scratch, profile_scratch)」） |
| 调用 | `invoke` 侧 | `InvokeTritonKernel` 把 `args` 直接喂 `cuLaunchKernelEx`，**不做任何补齐/校验**（`triton_wrapper.cpp:333`） |
| 测试路径 | `csrc/kernels/nvidia/gdn_kernel_launch_test.cpp` | **14 个手写数组**，按旧约定（+0）写死；文件头注释明确写着 *"Every kernel invocation below must match the AOT cubin ABI … a drift is what this test catches."* |

⇒ 生产侧新旧 cubin 都能跑；**受害者只有那个测试**。

## 5. 独立发现（**不在本次修复范围**，单列备查）

**(a) 两个测试二进制预存堆损坏** —— 栈完全一致：

```
malloc(): invalid size (unsorted) → getpwuid → userHomeDir(misc/param.cc:21)
                                  → initEnv → initOnceFunc(init.cc:79)   ← NCCL 首次初始化
```
受害者是「谁先触发 NCCL init」：`qwen3_5_test` 里是 `Qwen35GdnSnapshotTaskTest::SetUp`、`qwen3_5_weight_loader_test` 里是 FP8 loader 用例。`module_kda_test`（链 `modules` 库）不崩；崩的两个都链 `models` 库。
**已排除**：triton/cubin（A/B 双向崩）、`getpwuid`/NSS/容器（python `pwd.getpwuid` 正常）、libgcov（`GCOV_PREFIX` 无效）、竞态（确定性复现）、用例顺序（单跑也崩）。
**嫌疑**：本机 build 树反复重配（`WITH_TESTING` 开/关 + 换分支）。**决定性验证 = `./build_ksana.sh clean`（未做）。**

**(b) `Qwen35DenseFp8ForwardTest` 缺 ensure** —— 它的 GDN 几何是 H=16/HV=16，与 dense 的 (16,32) 不是同一套，而它自己**不调 ensure**（两个兄弟都有）⇒ 依赖执行顺序，是 flaky 源。建议补 `EnsureGdnCubinsForTest(16, 16, 8192)`。

## 6. cubin 生成的几何与变体（清库后必须补全）

- 命令：`gen_gdn_cubins.py ensure --H_key X --HV Y --D Z [--mtp N]`（手写 argv 解析，非 argparse）
- **`--mtp` 默认 0，而变体按 mtp 展开**：`SISQ_{1+mtp}`、conv 的 `SPEC_1` 用 `SL_{3+mtp}` ⇒ **完整集合要跑 mtp=0/1/2 三遍**，否则 `gdn_kernel_launch_test` 会 SKIP 掉 `SpecCausalConv1dUpdateLaunches` / `FusedRecurrentFwdLaunches(Mtp2)`
- 输出目录优先 `KSANA_TRITON_KERNEL_PATH` env → `<it>/triton_kernel_files/gdn`；CMake 路径下由 `cmake/triton_gen_parallel.cmake:192-209` 收尾搬进 `<NAME>/`，手工跑需自己搬
- 本次涉及几何：`gdn_kernel_launch_test` 用 (H_key=8, HV=24, D=5120)；0.8B 服务用 (16, 16, 6144)
