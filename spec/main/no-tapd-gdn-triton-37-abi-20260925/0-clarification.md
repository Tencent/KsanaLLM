---
spec_version: "1"
spec_type: change
id: "no-tapd-gdn-triton-37-abi-20260925"
status: draft
subdomain: main
cross_subdomains: []
complexity: M
work_type: bugfix
---

### A. 工作类型（work_type）【必填，先于目标】

`bugfix` — bug 修复（纠正错误行为，语义应对齐预期）。

交叉动机：无。本改动不做「升级 triton」也不做「支持新 triton 特性」，只修「版本要求自相矛盾导致 GDN cubin 生成失败」这一处错误行为。

### B. 目标（goal）

**修什么**：仓库对 triton 版本有两处互斥要求 —— `3rdparty/LLM_kernels/cmake/nvidia.cmake:67-130` 默认**强钉 `triton==3.7.1`**（版本不符即 `pip --force-reinstall --no-deps` 装回），而 `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/_compat.py:32-35` 断言 **`triton ∈ [3.2, 3.6)`**。3.7.1 必然落在 `< 3.6` 之外，于是 GDN cubin 生成脚本一 import 该模块就 `AssertionError`。

**期望行为**：在 triton 3.7.1 下，GDN cubin 能正常生成，qwen3.5 相关单测全绿，真实服务输出成句。
**实际行为**：`gen_gdn_cubins.py` 12/12 kernel 全部编译失败 → `EnsureGdnCubinsForTest` 返回 false → CI 上 `qwen3_5_test` 报 1 skipped + 1 failed。
**修复范围**：删掉该版本断言 + 让按旧 ABI 约定写死的调用点跟上新约定。不动 triton 版本本身，不动生成算法。

**现场依据**：

- **现象摘要**：CI/CD 上 `qwen3_5_test` 崩坏，输出为
  ```
  [  SKIPPED ] Qwen35DenseTest.ForwardTest
  [  FAILED  ] Qwen35DenseFp8ForwardTest.ForwardTest
   1 FAILED TEST
  ```
  ensure 侧原文：`AssertionError: GDN cubins require Triton [3.2, 3.6), got 3.7.1` / `[GDN] ensure FAILED: 12/12 kernels did not compile`。

- **触发条件**：triton 被换成 3.7.1（同事此次变更）；**且 GDN cubin 缓存未命中，必须真编**。缓存命中时不触发 —— 因为 `gen_gdn_cubins.py` 的 `ensure` 开头是 `if not missing: return`，**根本不 import `_compat`**，所以本地长期"看起来正常"。

- **现场材料**：CI job 日志（用户提供，含 `[GDN] ensure: 12/12 cubins missing (D=6144 mtp=0), generating` 与上述 AssertionError ×12）；本机（4×L40，triton 3.7.1）已 1:1 复现同一断言。

- **与已知模式的关系**：`ai_docs` 未见同类条目。历史上有过一次相邻问题（CI GDN ensure ABI 自检的 triton 版本约定互换，修法是"双 guard"），但本次的形态不同 —— 那次是校验逻辑本身，本次是**版本要求互斥**。

- **已排除的方向**：
  - 与 `blobfile`、KDA/Kimi-Linear 那条线无关（同期发现，独立问题）。
  - 与本机两个测试二进制（`qwen3_5_test` / `qwen3_5_weight_loader_test`）的 `malloc(): invalid size` 崩溃**无关** —— 那个 A/B 双向复现、且不碰 triton，已单列（见 0-context-snapshot.md §独立发现）。
  - 与硬件（SM89/SM90）无关 —— 本次全在本机 L40 上验证。
