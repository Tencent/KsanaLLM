## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：1（`ai_docs/modules.md`，用于子域归属）
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：design（design 已按代码调研补充）

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：确定子域归属 — 结论摘要：layer/算子编排、`csrc/layers/`、`csrc/kernels/` 属 `models` 子域，本需求（新增 KUNLUN 层实现）归 `models`。
- （无 BatchShared / KUNLUN gather 专项知识文档；`ai_docs/` 未覆盖该主题）

## B. 关键结论（供 go 编码遵守）【必填】
- BatchShared 平台无关部分已完成：`BatchSharedTrie`（`csrc/cache_manager/batch_shared/`）+ 索引映射（`ModelInput::PrepareBatchShared`，`csrc/models/base/model_input.cpp`）；本需求**只补 KUNLUN 算子层**。 [design 补充]
- KUNLUN 已有等价实现 `AssembleTokensHiddenLayer`（`csrc/layers/kunlun/assemble_tokens_hiddens_layer.cpp`），用 `XpuIndexSelect`（axis=0）在设备上 gather，直接照搬。 [design 补充]
- `XpuIndexSelect<T,TID>` 对 fp16/bf16/fp32 × int32/int64 均已在 `basic_kernel_wrapper.cpp` 显式实例化，无需新写 kernel；不支持原地（output 不可与 index 别名）。 [design 补充]
- 索引张量 `shared_idx_from_full_tensor` / `full_idx_from_shared_tensor` 为 `TYPE_INT32`（`model_input.cpp:231-232`）——与 assemble 层的 int64 不同，KUNLUN 实现须按 int32 取指针。 [design 补充]

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- 索引 dtype — 假设：固定 `TYPE_INT32` — 影响：若上游改 int64 且本层未 dispatch 索引类型，会读错偏移导致结果错误（缓解：加 dtype 断言）。
- KUNLUN 单测执行环境 — 假设：编码环境仅能编译级自检，实跑单测需带 XPU 卡的容器 — 影响：`ai-verify` 需在带卡容器完成 compile→unit。

## D. 供 review 核对的约束清单【必填】
- 新实现放独立文件 `csrc/layers/kunlun/gather_first_dim_layer.cpp`，且 `unsupported_layers_stub.cpp` 中对应桩已删除（避免重复符号）。
- 空索引（`indices.shape[0]==0`）早退，output.shape 置 `{0, hidden}`，不启动 kernel（与 NVIDIA 版对齐）。
- output 元数据（shape/dtype）在 kernel 调用前发布，错误路径不残留旧 shape。
- dtype 分派用 `DISPATCH_BY_3_DTYPE`；索引按 `int32_t` 传入 `XpuIndexSelect<T, int32_t>`。
- 不改动任何 `GatherFirstDimLayer::Forward` 调用点与层接口签名。
