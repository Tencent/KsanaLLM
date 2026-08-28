## Summary Card【必读】
- 改动范围（implementation_scope）：`1-change-plan.md` §B 建议 1+2 全部施工点。建议 1：新建 `position_encoding.h`、`norm_type.h`、`attention_forward_context.h`、`create_attention_layer.h`、`attention_layer.cpp`；`attention_layer.h` 去掉内联 `CreateAttentionLayer`；`layer_creation_context.h` 不再为小类型拖入 attention 头；`forwarding_context.h` 仅显式 include `attention_forward_context.h`；`common_model.h` 仅显式 include `norm_type.h`，并去掉 flash/paged/add/silu 等未在头内使用的 layer include；`common_model.cpp` 补 EmbLookup 等实现头。建议 2：`runtime` 去掉 PUBLIC `models`；`layers` 去掉 PUBLIC `runtime`；`models` 去掉 PUBLIC `runtime` 与 `--whole-archive layers`；`model_base` 去掉 PUBLIC `layers`；`modules` 去掉 `--whole-archive layers`；`ksana_llm_libs` 对 `models/modules/model_base/layers/runtime/executor` 加 `--start-group`。未改 `cpp_test()`、`engine`→`pd_v2_*`、`setup.py`。
- 调用链摘要（call_chain_summary）：`ForwardingContext` 用户不再经由 `layer_creation_context.h` 拉到 `attention_layer.h`/`rotary_embedding.h`。`PositionEncoding` 经小头进入 `LayerCreationContext`/`ModelRunConfig`。`CreateAttentionLayer` 仅 `create_attention_layer.h`（无仓内调用方）。链接：库 `.o` 不再互等对方 `.a`；符号在 `ksana_llm_libs`/`torch_serving` 汇合。
- 兼容风险（compat_risks）：仓外若 `target_link_libraries(foo runtime)` 曾靠传递依赖拿到 `models`/`layers` 会缺符号。只链 `models` 不链 `ksana_llm_libs`/`torch_serving` 的目标会丢 layer 目标文件。头文件曾间接看见 `LayerCreationContext` 的 TU 需自己 include（多数已通过 `linear.h`/`common_model.h`）。回滚：revert 本单源与 CMake。
- 测试前置（test_prep）：容器已有 CUDA 构建树；先 cmake/ninja 编 `matmul_layers_test`、`attention_layers_test`（及当前 SM 已开的模型 cpp_test，能编即可）；再确认 `torch_serving` 无 duplicate `layers` 符号。T01/T02 可用 `g++ -E`/`-H`。不做全量 22 min make 闸门。
- 需回源（needs_reread）：`1-change-plan.md` §B、§E T01–T05；`0-clarification.md` 只做建议 1+2。

## Verification Handoff【必填，本项目新增】
- 本地自检能力：**部分自检 / 无完整 CUDA 编译条件，修复后未验证**。`temp/20260827-154130/02-build.log` 显示 `models` 编 `qwen_embedding_model.cpp` 时 `AssembleTokensHiddenLayer` 未定义。已在该 cpp 显式 include `layers/assemble_tokens_hidden_layer.h`。容器侧必须自己重新编译（F4）。
- 增量单测范围（unit_test_targets）：`matmul_layers_test`、`attention_layers_test`。compile 阶段请一并构建 `torch_serving`（T05）以及当前 SM 下 `csrc/models/CMakeLists.txt` 已启用的模型 `cpp_test`（能编即可，不要求 GPU 推理）。
- 覆盖缺口对照：
  - T01：编码侧仅静态核对 include；容器用 `-E`/`-H` 确认预处理不含 `rotary_embedding.h` / `CreateAttentionLayer`。
  - T02：编码侧静态核对无 `flash_attention_layer.h`；容器确认 `common_model.cpp` 仍能 `make_shared<EmbLookupLayer>`（编过即覆盖）。
  - T03：编码侧未 cmake；容器查 `models` 的 `.o` 不以 `runtime` Built target 为 order-only 前置。
  - T04：对应 `unit_test_targets`（能编即可）。
  - T05：不在 gtest 列表；compile 链 `torch_serving`。
  - 全量 22 min make / Cutlass / `-g3`：设计明确不做。
- 是否需要集成测试：**否**。
- 已知不确定项（供容器侧失败归因参考）：
  - `CreateAttentionLayer` 放在独立头而非可实例化的 `.cpp` 特化（模板无法无调用方导出符号）→ **不导致链接失败**（无调用方）；若有人 include 旧路径会 **编译失败**。
  - `common_model.h` 因 `MhcBuffers` 值成员仍 include `mhc.h`（其再 include `layer_creation_context.h`，仍含 matmul/moe factory）→ T02 只保证不含 flash attention 头；**不**保证 `common_model.h` 预处理极瘦。
  - 去掉 PUBLIC 环后，仅链 `layers` 的测试若缺 runtime 符号 → **可能导致链接失败**（`cpp_test` 的 DEPS 仍含 `runtime`，预期无此问题）。
  - `ksana_llm_libs` 的 `--start-group` 与 `torch_op` flatten+whole-archive 叠加 → **可能导致 duplicate layers 符号（T05）**。
  - 工作区改动相对 `produced_by_commit` 可能尚未 commit → 容器须带上同一工作区，否则 F5/漏改。

## 修复历史（仅 --redo 重入时追加，每次完整自包含）
- revision 2：针对外部构建日志 `temp/20260827-130747/02-build.log` 的 `compile_error`（无正式 `3-verify-report.md`）：`forwarding_context.h` 的值成员缺 `AttentionForwardContext` 完整定义，`common_model.h` 缺 `NormType` 定义。新增 `models/base/attention_forward_context.h` 与 `layers/norm_type.h`，将定义从原大头移入小头，并在直接使用点显式 include，避免把 `layer_creation_context.h` / `layernorm_layer.h` 加回热路径。
- revision 3：针对 `temp/20260827-144018/02-build.log` 的 `compile_error`：`multihead_latent_attention.cpp` 对前向声明的 `Layernorm` 做 `make_shared`/`Forward`。在该 cpp 及 glm4/hy_v3/mixtral/qwen2_moe/qwen3_moe/internlmxcomposer2 的 decoder cpp 补 `#include "modules/basic/layernorm.h"`。
- revision 4：针对 `temp/20260827-151419/02-build.log` 的 `compile_error`：`bge_reranker_minicpm_model.cpp` 对前向声明的 `InputRefitLayer` 调用 `Clear()`。在 bge 与 `qwen_embedding_model.cpp` 补 `#include "layers/input_refit_layer.h"`；`deepseek_v3_mtp_draft_model.cpp` 补 `layernorm.h`。
- revision 5：针对 `temp/20260827-154130/02-build.log` 的 `compile_error`：`qwen_embedding_model.cpp` 对 `AssembleTokensHiddenLayer` 做 `static_cast`。补 `#include "layers/assemble_tokens_hidden_layer.h"`。
