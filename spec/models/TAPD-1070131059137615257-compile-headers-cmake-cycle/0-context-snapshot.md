## 0. Summary Card【必读】
- 检索是否命中：是（模型框架 wiki 提到 `common_model.h`；无「静态库循环 / 编译墙钟」专项）
- 命中文档数：2
- 关键结论数：5；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — 相关原因：点名 `common_model.h` / `base_model.h` / `model_instance` — 结论摘要：文档讲运行时模型层次，不约束头文件 include 图。
- `ai_docs/code_wiki/1.1. 工程结构.md` — 相关原因：CMake 组织 — 结论摘要：只描述顶层构建，没有 runtime/models/layers 互链说明。
- `ai_docs/modules.md` — 相关原因：子域 — 结论摘要：layers/models 归 `models`；`csrc/runtime` 未单列。

## B. 关键结论（供 go 编码遵守）【必填】
- 建议 1 的真实税不在 `common_model.h` 那几行 layer include  alone：`forwarding_context.h:11` **无使用**却 include `layer_creation_context.h`；后者 `:6` 为 `PositionEncoding` include 整份 `attention_layer.h`。
- `CommonModel` 成员多为 `shared_ptr<BaseLayer>`，`InputRefitLayer`/`Linear`/`Layernorm`/`Mhc` 可前向声明（析构已在 `.cpp`）。
- `CreateAttentionLayer` 目前仅定义于 `attention_layer.h`，仓库内无其它调用点；移到 `.cpp` 不得改变仍被 include 该头的 TU 的链接需求（显式实例化若有调用再补）。
- 建议 2：`runtime` PUBLIC `models`，`models` PUBLIC `layers`+`runtime`，`layers` PUBLIC `runtime`；`modules`/`models` 对 `layers` 使用 `--whole-archive`。打断环时 **链接汇合点** 仍是 `csrc/CMakeLists.txt` 的 `ksana_llm_libs` / `torch_serving`，禁止留下未定义符号。
- 不改 `cpp_test` 的 `add_compile_options(-g -O0)`、不改全局 `-g3`。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- Unix Makefiles 是否因 PUBLIC 静态库依赖而禁止并行编 .o — 假设：是（日志上 models 库 TU 932s 才开始，runtime 已 879s 结束）— 影响：若生成器已是 Ninja 且本来并行，建议 2 墙钟收益更小，头文件收益仍在。
- `LayerCreationContext` 在 `common_model.h` 是值成员，不能只从 `common_model.h` 去掉该类型 — 假设：先瘦 `layer_creation_context.h`，本单不把该成员改成 `unique_ptr` — 影响：matmul/moe factory 头仍会进 `common_model.cpp` 的编译，但不再进所有只 include `forwarding_context.h` 的 TU。

## D. 供 review 核对的约束清单【必填】
- `forwarding_context.h` 不再 include `layer_creation_context.h`（除非后续成员真正用到该类型）。
- `layer_creation_context.h` 不再 include `attention_layer.h`；`PositionEncoding` 有独立小头。
- `common_model.h` 不 include `flash_attention_layer.h` / `paged_attention_layer.h` 等未在头文件 ODR 使用的 layer 头。
- `CreateAttentionLayer` 不在 `attention_layer.h` 内联定义。
- `runtime`/`models`/`layers` 的 `CMakeLists.txt` 不再形成 PUBLIC 静态库环；`ksana_llm_libs` 仍能链出 `torch_serving`。
- 推理路径：`CommonModel::Forward` / `FlashAttention` 构造 `FlashAttentionLayer` 的行为不变。
