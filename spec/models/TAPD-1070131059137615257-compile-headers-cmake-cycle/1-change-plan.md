### A. 问题分析与方案总述【必填】

- 问题分析：
  1. Include 图：`models/common/model_interface.h` 与各 `*_model.h` include `common_model.h`；`common_model.h` 再拉 layer 头。`forwarding_context.h` 曾无使用却 include `layer_creation_context.h`；后者曾为 `PositionEncoding` include 整份 `attention_layer.h`（`rotary_embedding.h`、头内 `CreateAttentionLayer`）。瘦身后值成员仍需要完整类型：`ForwardingContext` 需要 `AttentionForwardContext`，`ModelRunConfig` 需要 `NormType`——必须小头，不能把大头加回热路径。
  2. `CommonModel` 值成员 `LayerCreationContext layer_creation_context_` 使 `common_model.h` 仍须看见该 struct；`emb_lookup_layer_` 等已是 `shared_ptr<BaseLayer>`，头内不必 include flash/paged 等。前向声明后，子类 `.cpp` 对 `Layernorm`/`InputRefitLayer`/`AssembleTokensHiddenLayer` 的 `make_shared`/`Forward`/`static_cast` 会 incomplete type。
  3. CMake 环（改前）：`runtime` PUBLIC `models`；`models` PUBLIC `layers`+`runtime`（并对 layers `--whole-archive`）；`layers` PUBLIC `runtime`；`model_base` PUBLIC `layers`；`modules` `--whole-archive layers`。去环后静态 `cc_test` 抽不出 `liblayers.a` 里未被直接引用的 .o。
  4. 测试 exe 若继续静态链 `ksana_llm_libs`/`kernels`，每个二进制会嵌 ~GB 级 DWARF+fatbin；`cpp_test` 的 `WORKING_DIRECTORY` 是各目标 binary dir，DeepGEMM JIT 原先用 `cwd/../3rdparty/...` 找头会失败。
  5. engine 2 个 TU 等 `pd_v2_prefill/decode` 不在本单。

- 方案总体思路：建议 1 用「小头 + 删无用 include + 前向声明 + 工厂离开热路径头」打断 kernel 头扩散，完整类型只在真正用到的 `.cpp` include。建议 2 编译期不互链，链接期在 `ksana_llm_libs` 对 `layers` `--whole-archive`，并在 `start-group` 内汇合 `models/modules/model_base/runtime/executor`。gtest 一律动态链 `torch_serving.so`（仓内 kernel `cc_test` 经 `llm_kernels_cc_test_runtime`），JIT include 用 `__FILE__` 锚定。不把 `LayerCreationContext` 改 pimpl。`CreateAttentionLayer` 是无调用方的函数模板，不能靠 `.cpp` 导出符号，故独立头 `create_attention_layer.h`。

### B. 代码定位【必填】

建议 1（头文件，已按此落地）：

- `csrc/layers/position_encoding.h`（新建）— `enum PositionEncoding` 离开 `attention_layer.h`。
- `csrc/layers/norm_type.h`（新建）— `enum class NormType` 离开 `layernorm_layer.h`；`common_model.h` 显式 include。
- `csrc/layers/attention_layer.h` — include `position_encoding.h`；删除内联 `CreateAttentionLayer`。
- `csrc/layers/create_attention_layer.h`（新建）— 原模板定义；调用方须显式 include（仓内暂无调用方）。
- `csrc/layers/attention_layer.cpp` — 仅 include 工厂头，保证该头进入 `layers` 源列表。
- `csrc/models/base/attention_forward_context.h`（新建）— `AttentionForwardContext` 离开 `layer_creation_context.h`。
- `csrc/models/base/layer_creation_context.h` — 只 include `position_encoding.h`，不再 include `attention_layer.h`。
- `csrc/models/base/forwarding_context.h` — 删除 `layer_creation_context.h`；显式 include `attention_forward_context.h`。
- `csrc/modules/basic/{flash_attention,paged_attention,flash_mla_attention,paged_mla_attention}.h` — 显式 include `attention_forward_context.h`。
- `csrc/models/common/common_model.h` — 去掉 flash/paged/add/silu/`matmul_layer_factory` 等头内未用的 layer include；`InputRefitLayer`/`Linear`/`Layernorm`/`Mhc` 前向声明；保留 `layer_creation_context.h` + `norm_type.h`。
- `csrc/models/common/common_model.cpp` — 补 EmbLookup 等实现头。
- 使用点补完整类型（不把大头加回 `common_model.h`）：
  - `#include "modules/basic/layernorm.h"`：`multihead_latent_attention.cpp`，以及 glm4_moe / hy_v3 / mixtral / qwen2_moe / qwen3_moe / internlmxcomposer2 / `deepseek_v3_mtp_draft_model.cpp`。
  - `#include "layers/input_refit_layer.h"`：`bge_reranker_minicpm_model.cpp`、`qwen_embedding_model.cpp`。
  - `#include "layers/assemble_tokens_hidden_layer.h"`：`qwen_embedding_model.cpp`。

建议 2（CMake 环 + 汇合，已落地）：

- `csrc/runtime/CMakeLists.txt` — `runtime` 不再 PUBLIC `models`。
- `csrc/layers/CMakeLists.txt` — `layers` 不再 PUBLIC `runtime`。
- `csrc/models/CMakeLists.txt` — `models` 不再 PUBLIC `runtime`，不再 `--whole-archive layers`。
- `csrc/models/base/CMakeLists.txt` — `model_base` 不再 PUBLIC `layers`。
- `csrc/modules/CMakeLists.txt` — `modules` 不再 `--whole-archive layers`。
- `csrc/CMakeLists.txt` `ksana_llm_libs` — `--start-group` 包 `model_loader`/`models`/`modules`/`model_base`/`runtime`/`executor`；其中 **`layers` 与 `ipc` 用 `--whole-archive`**（`c8538bf4`：静态 kernel 测试抽 layer 对象）。
- `csrc/model_loader/CMakeLists.txt` — `model_loader` 不再 PUBLIC `models`（头文件靠 `csrc/` include）；避免 `runtime`→`model_loader`→`models` 让 runtime 的 .o 等 `models.a`。

测试链接（去环后的必要修复，已落地；覆盖原「不改 cpp_test」表述）：

- `cmake/base.cmake` `cpp_test()` — 只链 `torch_serving` + gtest；`DEPS`/`ksana_llm_libs` 仅 `add_dependencies` + 传播 `INTERFACE_INCLUDE_DIRECTORIES`；`BUILD_RPATH` 指向 `${CMAKE_BINARY_DIR}/lib`。
- `cmake/LLM_kernels.cmake` — `WITH_TESTING` 时建 `llm_kernels_cc_test_runtime` INTERFACE（在 `add_subdirectory(3rdparty/LLM_kernels)` 之前）。
- `3rdparty/LLM_kernels/cmake/base.cmake` `cc_test()` — 若存在该 INTERFACE，则动态链它且对 DEPS 用 `$<COMPILE_ONLY:...>`；独立编 LLM_kernels 仍走原静态链接。
- `csrc/torch_op/CMakeLists.txt` — `llm_kernels_cc_test_runtime` INTERFACE 链 `torch_serving`；CUDA 路径 flatten `ksana_llm_libs` 后 `--whole-archive` 进 `.so`，使「只链 .so 的测试」能解析符号。
- `csrc/kernels/nvidia/CMakeLists.txt` — `llm_kernels_nvidia_kernel_triton` 不再 PUBLIC 链 `ksana_llm_libs`（避免 cc_test 再嵌 serving）。
- `3rdparty/LLM_kernels/.../deep_gemm/compiler.cuh` `getJitIncludeDirs()` — 优先 `DEEPGEMM_INCLUDE_DIR`，再用 `__FILE__` 上溯到含 `deep_gemm/nvrtc_cutlass.cuh` 的目录，不再假设 cwd 是 build 根。

不改：`setup.py`、`engine`→`pd_v2_*` 编译序、Cutlass/`-g3`。

### C. 调用链影响【必填】

- `PositionEncoding` / `NormType` / `AttentionForwardContext` — 定义在小头；`layer_creation_context.h`、`ModelRunConfig`、attention module 头、CreateLayers 改 include 路径后须全仓能编。
- `CreateAttentionLayer` — 仓内无调用方；include `attention_layer.h` 的 TU 不再实例化该模板；旧路径会编译失败。
- `ForwardingContext` — 不再间接提供 `LayerCreationContext`；用到的 `.cpp` 须自己 include。
- `Layernorm` / `InputRefitLayer` / `AssembleTokensHiddenLayer` — 头内前向声明；仅列出的子类/MLA `.cpp` 需要完整类型。
- `target_link_libraries(runtime)` 去掉 `models` — 只链 `runtime` 的仓外目标会缺符号；仓内入口是 `ksana_llm_libs`/`torch_serving`/`cpp_test`。
- `cpp_test`/`cc_test` 只链 `.so` — 测试进程依赖 `libtorch_serving.so` 的 RUNPATH；未进 `.so` 的内部符号会在测试链接或加载期失败（CUDA 路径已 flatten+whole-archive 缓解）。
- DeepGEMM JIT — `ctest` 任意 cwd 仍须找得到 `nvrtc_cutlass.cuh`；打包 wheel 时可靠 `DEEPGEMM_INCLUDE_DIR`。

### E. 测试要点【必填】

- T01（sandbox·编译）：`#include "models/base/forwarding_context.h"` 预处理后 **不含** `rotary_embedding.h` / `CreateAttentionLayer`（`-H` 或 `g++ -E`）。
- T02（sandbox·编译）：`#include "models/common/common_model.h"` 预处理后 **不含** `flash_attention_layer.h`；`common_model.cpp` 仍能 `make_shared<EmbLookupLayer>`。不要求预处理极瘦（`mhc.h` 仍可能带 factory 头）。
- T03（cmake）：`models` 的 `.o` **不以** `runtime` 的 Built target 为 order-only 前置；`ninja models runtime layers -j` 不因缺库失败。
- T04（unit）：`matmul_layers_test`、`attention_layers_test` 及当前 SM 已开的模型 `cpp_test` **能编、能链**（动态依赖 `libtorch_serving.so`）；本单不要求 GPU 推理正确性闸门。
- T05（link）：`torch_serving` 配置成功；`ksana_llm_libs` whole-archive `layers` 与 `torch_op` flatten 叠加后无 duplicate `layers` 符号。
- T06（link·gtest）：`cpp_test` 产物不静态嵌入整份 `kernels`/`ksana_llm_libs`（体积应远小于改前 GB 级）；`cc_test` 在仓内走 `llm_kernels_cc_test_runtime`。
- T07（runtime·JIT）：DeepGEMM 相关 `cc_test` 在 `WORKING_DIRECTORY=构建子目录` 时仍能解析 JIT include（或明确警告缺 `DEEPGEMM_INCLUDE_DIR`），不因 cwd 找不到 `nvrtc_cutlass.cuh` 失败。
- 不做：全量 22 min make 作为合并硬闸；不做 Cutlass/`-g3`。

### G. 风险待办【必填，可为空】

- 仓外 `target_link_libraries(foo runtime)` 曾靠传递依赖拿 `models`/`layers` → 缺符号。
- 只链 `models` 不链 `ksana_llm_libs`/`torch_serving` 的目标会丢 layer 目标文件。
- `common_model.h` 因 `MhcBuffers` 仍 include `mhc.h`，T02 不保证热路径头文件极瘦。
- CUDA `torch_serving` flatten+whole-archive 与 `ksana_llm_libs` 对 `layers` 再 whole-archive → 需盯 duplicate（T05）。
- 动态链测试依赖 `.so` 导出测试才引用的符号；Kunlun 路径已对 `runtime`/`model_base`/`utils`/`pd_v2_*` 额外 whole-archive，CUDA 路径靠 flatten 列表，漏库会表现为测试 undefined。
- DeepGEMM 源码树若与 `__FILE__` 布局不一致（例如只装 wheel 头），必须设 `DEEPGEMM_INCLUDE_DIR`。

### Env 执行环境提示【必填，本项目新增】

- 本次改动能否在编码环境内做语法/类型级自检？**部分能**：include 关系可用 `g++ -H`/`-E`；CMake 依赖与 `.so` 体积需一次 configure+link。
- 是否涉及需要容器内才能验证的行为？**是**：T03–T07 链接、gtest、JIT cwd 更稳在已有 CUDA 构建树。
- 建议的验证范围（增量单测目标）：`matmul_layers_test`、`attention_layers_test`；编 `torch_serving`；任选一个仓内 `cc_test`（如 fused_moe / DeepGEMM 相关）确认动态链与 JIT include。
- 是否预判需要集成测试：**否**（不改推理语义）。自动化：cmake + 增量 test 目标编译/链接。
