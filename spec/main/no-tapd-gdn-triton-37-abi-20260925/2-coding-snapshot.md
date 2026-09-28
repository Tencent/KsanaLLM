# 2-coding-snapshot — 编码阶段快照

> 编码环境（`claude-code`）产出，供容器侧 `ai-verify` 消费。**不含容器侧执行报告**（那属 `3-verify-report.md`）。

## 提交

- commit：`19e02ed4`（分支 `fix/triton-3.7.1-gdn-abi`，基于 master `47a0cb9e`/`origin/master`）
- 范围：**2 文件，+26 / −30**

```
 3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/_compat.py |  6 ---
 csrc/kernels/nvidia/gdn_kernel_launch_test.cpp                          | 50 +++++++++++-----------
```

## 逐文件改动

### `gdn/_compat.py`（−6）

删除：
```python
import torch
from packaging.version import Version

# 锁 Triton [3.2, 3.6)：新版本 value-1 特化剥签名槽，C++ 侧 ABI 错位
_triton_version = Version(triton.__version__)
assert (3, 2) <= _triton_version.release[:2] < (3, 6), \
    f"GDN cubins require Triton [3.2, 3.6), got {triton.__version__}"
```
改为仅 `import torch`。`Version` 在该文件其余部分无其它使用。

### `gdn_kernel_launch_test.cpp`（+26/−24）

1. 匿名 namespace 常量区（`kNumSlots` 之后）新增：
   ```cpp
   // Triton >= 3.x 的隐式 scratch 对：传「指向 0 的指针」，不能传 nullptr（驱动会解引用）。
   static CUdeviceptr kScratchZero = 0;
   ```
2. 删除 `TEST_F(GdnKernelLaunchTest, PackedDecodeLaunches)` 内的局部 `static CUdeviceptr kScratchZero = 0;`（作用域外的用例取不到）。
3. 11 个定长实参数组长度 +2 且尾部追加 `&kScratchZero, &kScratchZero`：
   `fwd_args[16→18]` `fps_args[17→19]` `c1_args[25→27]` `c1b_args[15→17]` `clc_args[5→7]` `csd_args[7→9]` `str_args[5→7]` `wyr_args[10→12]` `ch_args[12→14]` `co_args[10→12]` `rng_args[12→14]`
4. 2 个不定长 `c1d_args[]` 尾部追加 `&kScratchZero, &kScratchZero`（长度由初始化列表自动推导）。
5. `pd_args[]` **未改** —— 原本就含该两项。
6. 2 处 `static_assert(... == 17, "conv1d_update ABI = 17 slots")` → `== 19` / `"conv1d_update ABI = 19 slots"`。

## 未纳入本次提交的改动（同工作区，属另一条线）

KDA / Kimi-Linear 的 prefix cache 工作（19 文件）留在同一工作区、**未暂存**，不得混入本 commit。已核：`git diff --cached --name-only` 仅上列 2 文件。

## 编码环境自检结论

- 全量编译：`./build_ksana.sh test gdn_kernel_launch_test` → **BUILD OK**（非 cutlass 错误 0；`cutlass c4x patch failed` 为预存、脚本容忍）。
- 本机可跑：见 `3-verify-report.md`。

## 增量单测范围（供 `ai-verify` 消费）

```
gdn_kernel_launch_test            # 主：15 个用例，修前 SIGSEGV
qwen3_5_test                      # 注意：Qwen35GdnSnapshotTaskTest 在本机预存崩溃（见下）
qwen3_5_moe_test
qwen3_5_config_parser_test
qwen3_5_moe_config_parser_test
```

**执行提示（重要）**：本机 `qwen3_5_test` 的 `Qwen35GdnSnapshotTaskTest` 套件会 `malloc(): invalid size` → core dump，**把整个二进制带崩**。该现象与本次改动**无关**（A/B 双向复现、且该套件只调 host 侧 `MemcpyAsync`、不碰 triton），已单列在 `0-context-snapshot.md` §5(a)。本机跑 `qwen3_5_test` 需 `--gtest_filter='-Qwen35GdnSnapshotTaskTest.*'`。容器侧若无此现象则可整跑。

## cubin 前置

GDN cubin 不在 git 内，由构建期/`ensure` 生成。完整集合需 `--mtp 0/1/2` 各跑一次，否则 `gdn_kernel_launch_test` 会有 3 个用例 SKIP（详见 `0-context-snapshot.md` §6）。
