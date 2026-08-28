---
spec_version: "1"
spec_type: change
id: "1070131059137615257"
status: draft
subdomain: models
cross_subdomains: []
complexity: L
work_type: perf
---

> TAPD：[修改代码加速编译](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059137615257)  
> 父需求：编译加速（1070131059137476238）。范围以会话约定为准：**建议 1（头文件/模板）+ 建议 2（静态库循环依赖）**；建议 2 落地后为恢复链接/gtest 所必须的 CMake 与 JIT 路径修正同属本单。  
> 复杂度：**L**（头文件图 + `runtime`/`models`/`layers` 链接图 + `cpp_test`/`cc_test` 链接形态，非单文件小改）。  
> 子域：`models`（`common_model` / layers 头；runtime 无独立子域，不升 `cross_subdomains`）。  
> 文档与 HEAD 对齐：`66ed2cfb`（建议 1+2 主改 `932edcb8`，后续为编译/链接修复）。

### A. 工作类型（work_type）【必填，先于目标】
`perf` — 性能优化（缩短 `kernels` 之后 `runtime → models → layers → engine` 段的 **host CXX 编译墙钟**；默认不改推理语义）

次要动机：降低每个 TU 解析 `attention_layer.h` / kernel 头的 CPU；去环后避免每个 gtest exe 再静态嵌一整份 serving。主类型仍是编译加速，不是重构业务行为。

### B. 目标（goal）

问题：全量 make（`temp/20260826-191938`）里 `runtime`/`models`/`layers`/`engine` 库本身分别只有约 32/83/66/2 个库 TU、各约 30s 级编译，但 **Built target 串成 879→968→1065→1162s**。原因两块：① `common_model.h` → `forwarding_context.h` → `layer_creation_context.h` → `attention_layer.h`（含 `rotary_embedding.h` 与头内 `CreateAttentionLayer` 模板）；② `runtime`/`models`/`layers` 静态库 `PUBLIC` 互链，Unix Makefiles 把「编 .o」排成等对方 `.a`。

优化对象：include 图与 CMake 目标依赖（含测试如何拿到 layer/serving 符号）。手段：

1. **建议 1**：抽 `PositionEncoding` / `NormType` / `AttentionForwardContext` 小头；去掉 `forwarding_context.h` 对 `layer_creation_context.h` 的无用 include；`common_model.h` 去掉未在头内使用的 layer include，值类型在使用点显式 include；`CreateAttentionLayer` 离开 `attention_layer.h` 热路径（落地为独立 `create_attention_layer.h`，非 `.cpp` 特化）。
2. **建议 2**：打断 `runtime`↔`models`↔`layers` 的 PUBLIC 静态库环，库 TU 在 `kernels` 之后可并行编译；符号在 `ksana_llm_libs` / `torch_serving` 汇合。去环后 `liblayers.a` 无法被静态 gtest 抽出对象 → **`ksana_llm_libs` 对 `layers` 使用 `--whole-archive`**。
3. **链接形态（去环后的必要修复，非另开需求）**：`cpp_test()` / 仓内 `cc_test()` 改为动态链接 `libtorch_serving.so`（`llm_kernels_cc_test_runtime`），避免每个测试 exe 再嵌 kernel/serving 静态库；DeepGEMM JIT 的 `-I` 用 `compiler.cuh` 源路径定位，不依赖 `ctest` 的 `WORKING_DIRECTORY`。

不做：Cutlass/`-g3`/测试 TU 让路/`inference_engine.cpp` 拆文件。墙钟预期是这条链上 **约 1～2 min 量级**（host 库并行），不是全量 22 min 腰斩。验收：cmake 依赖/头文件不再互相拖内核头；`runtime`/`models`/`layers` 库对象可重叠编译；`torch_serving` 与现有 `cpp_test`/`cc_test` 能链上且无 duplicate `layers` 符号。全量 make 对照为可选。

**收窄 `CommonModel`/attention 头文件图，拆开 runtime/models/layers 静态库循环依赖，并在汇合处/动态 serving 上补齐 layer 符号，使 host CXX 不再串行、gtest 不再静态嵌整库。**
