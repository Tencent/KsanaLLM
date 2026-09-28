# 3-verify-report — 验证报告

**环境**：本机 4×L40（SM89），`triton 3.7.1`，commit `19e02ed4`（分支 `fix/triton-3.7.1-abi`）。
`ai-verify` 的环境说明：本次**编码环境与容器环境合一**（本机既有 GPU 又能编译），故未走跨环境 handoff 的实际搬运；`meta.yaml.handoff` 记 `pending: false`、produced/consumed 同 commit。

## 1. 变更生效性（T1，主）

**唯一能直接证明 ABI 对齐的测试**，也是修复前唯一崩溃的测试。

| | 修前 | 修后 |
|---|---|---|
| `gdn_kernel_launch_test` | **SIGSEGV**（`cuLaunchKernelEx` 内 libcuda，`FusedPostConvLaunches` 首个用例） | **15/15 PASSED**（30.2 s，0 FAILED / 0 SKIP） |

修后原文：
```
[==========] 15 tests from 1 test suite ran. (30173 ms total)
[  PASSED  ] 15 tests.
```

修前栈（gdb）：
```
#7 ksana_llm::TritonWrapper::InvokeTritonKernel  triton_wrapper.cpp:333   ← cuLaunchKernelEx
#8 gdn_kernel_launch_test.cpp:367 (lambda)
#13 ExpectLaunchOk                               gdn_kernel_launch_test.cpp:178
```

> 中间态记录（诚实）：只删断言、未改数组时，该测试仍 SEGV；只改数组、未补 `--mtp 1/2` 变体时，为 12 PASSED / 3 SKIP。**15/15 是在两项都完成后取得的。**

## 2. 回归（T2 / T3）

| 测试 | 结果 | 备注 |
|---|---|---|
| `qwen3_5_test` | **5 PASSED / 1 SKIP** | `Qwen35DenseTest.ForwardTest` 由修前的 **SKIP 转为 PASSED**（100.3 s，真实 4B checkpoint 前向含 MTP 路径）；SKIP 的是 `Qwen35DenseFp8ForwardTest`（本机 SM89） |
| `qwen3_5_moe_test` | **1/1 PASSED** | 39.9 s |
| `qwen3_5_config_parser_test` | **19/19 PASSED** | 不涉 triton |
| `qwen3_5_moe_config_parser_test` | **8/8 PASSED** | 不涉 triton |

**执行说明**：`qwen3_5_test` 本机需 `--gtest_filter='-Qwen35GdnSnapshotTaskTest.*'` —— 该套件在本机预存 `malloc(): invalid size` → core dump，会把二进制带崩。**与本次改动无关**：A/B 用旧 cubin（参数 5）与新 cubin（参数 7）双向复现同一崩溃；且该套件只调 host 侧 `MemcpyAsync`、不发射任何 kernel。详见 §4。

## 3. 端到端（T4，集成）

起真实服务（非 gtest）：`qwen3.5-0.8B`，`/root/yaml/ks_08b_standalone.yaml`，TP1，`enable_auto_prefix_cache: true`，端口 8086。

启动成功：`INFO: Uvicorn running on http://localhost:8086`，**启动日志 0 条** `Failed to load triton`。

| Prompt | `finish_reason` | 输出 |
|---|---|---|
| 你好，请用一句话介绍你自己。 | stop | 「你好！我是 Qwen3.5，由通义实验室自主研发的超大规模语言模型，能够处理复杂逻辑推理、多语言对话及代码生成等多种任务。」 |
| 1+1等于几？直接给答案。 | stop | `1+1=2` |
| 用一句话解释什么是光合作用。 | stop | 「光合作用是利用叶绿体中的色素将二氧化碳和水转化为有机物并释放氧气的过程。」 |

服务日志 `Failed to load triton` / `CUDA error` / `Traceback` / `FATAL` 命中数：**0**。

⇒ 证伪了"单测通过但生产路径 `TritonArgs` 与真实 cubin 不匹配"这一残余风险。

## 4. 独立问题（非本次引入，未在本次修改）

**(a) 本机预存堆损坏**：`qwen3_5_test` 的 `Qwen35GdnSnapshotTaskTest::SetUp` 与 `qwen3_5_weight_loader_test` 的 `Qwen35DenseFp8LoaderTest.PostProcessFaLayerFp8`，栈完全一致：
```
malloc(): invalid size (unsorted) → getpwuid → userHomeDir(misc/param.cc:21)
                                  → initEnv → initOnceFunc(init.cc:79)   ← NCCL 首次初始化
```
已排除：triton/cubin（A/B 双向崩）、`getpwuid`/NSS/容器（python `pwd.getpwuid` 正常、`/etc/passwd` 正常）、libgcov（`GCOV_PREFIX` 重定向无效）、竞态（确定性复现）、用例顺序（单跑也崩）。嫌疑：本机 build 树反复重配。**决定性验证 `./build_ksana.sh clean` 未执行。**

**(b) `Qwen35DenseFp8ForwardTest` 缺 ensure**：两个兄弟测试都有 `EnsureGdnCubinsForTest`，它没有 ⇒ 依赖执行顺序的 flaky 源。属独立缺口，未在本次修改。

## 5. 复现命令

```bash
# 生成（完整集合需 mtp 0/1/2 各一次；--H_key/--HV/--D 按几何）
cd /root/KsanaLLM
S=3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/tools/gen_gdn_cubins.py
for m in 0 1 2; do python3 $S ensure --H_key 8 --HV 24 --D 5120 --mtp $m; done

# 编译与单测
./build_ksana.sh test gdn_kernel_launch_test qwen3_5_moe_test qwen3_5_config_parser_test qwen3_5_moe_config_parser_test
export LD_LIBRARY_PATH="/data/miniconda3/envs/env-ksana/lib:/root/KsanaLLM/build/lib:$LD_LIBRARY_PATH"
/root/KsanaLLM/build/bin/gdn_kernel_launch_test
/root/KsanaLLM/build/bin/qwen3_5_test --gtest_filter='-Qwen35GdnSnapshotTaskTest.*'

# 端到端
cd /root/KsanaLLM/python
CUDA_VISIBLE_DEVICES=0 /data/miniconda3/envs/env-ksana/bin/python serving_server.py \
  --config_file /root/yaml/ks_08b_standalone.yaml --port 8086
```
