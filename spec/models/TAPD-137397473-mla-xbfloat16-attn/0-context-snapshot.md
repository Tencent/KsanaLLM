## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5（高相关度）
- 关键结论数：6（clarify 4 + design 补充 2）
- 待确认缺口数：1（clarify 3，design 解决 2）
- 最近一次更新阶段：design

## A. 检索到的相关文档

- `ai_docs/code_wiki/8. 模型与算子框架.md` — 相关原因：描述 models→layers→modules→kernels→device 五层架构，本次改动横跨 layers/modules/kernels 三层 — 结论摘要：xbf16 适配需在 kernels（wrapper 显式实例化）、layers（ForwardT 分支）、modules（attention 编排）三层落点
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — 相关原因：描述 kernels 统一接口 + 各后端实现模式，nvidia/ascend/zixiao 三后端分目录，本次新增 kunlun 后端的 xbf16 wrapper — 结论摘要：xbf16 wrapper 应放在 `csrc/kernels/kunlun/` 目录，遵循"统一声明 + 后端实现"模式
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — 相关原因：描述 BaseModel/CommonModel 层级与 MLA attention_meta 工厂，MultiHeadLatentAttention 位于 `modules/attention/` — 结论摘要：开关传递路径为 runtime_config → MultiHeadLatentAttention 构造函数 → 子 layer（FlashMla/PagedMla）
- `ai_docs/code_wiki/6. KVCache缓存管理.md` — 相关原因：KV cache 布局与写入路径，本次涉及 reshape_and_cache 的 xbf16 版本 — 结论摘要：KV cache 写入需新增 cast 版 wrapper，存储格式由开关决定
- `ai_docs/modules.md` — 相关原因：子域划分，需求涉及模型 layer + 算子 + cache — 结论摘要：主子域 `models`，交叉子域 `cache_manager`

## B. 关键结论（供 go 编码遵守）

1. **不新增 DataType 枚举值**：xbf16 通过 `xbfloat16_t = uint16_t`（与 `bfloat16 = uint16_t` 同存储）+ `reinterpret_cast` 实现，buffer 分配不变。区别仅在传给 SDK kernel 时的模板参数（`::xbfloat16` vs `::bfloat16`）。参见 `ai_docs/code_wiki/8.2` 的"kernels 统一接口 + 后端实现"模式。
2. **开关传递遵循 runtime_config → 构造函数 → 成员变量**路径：参考现有 `enable_o_proj_out_of_dp` 的模式（`schedule_config_parser.cpp` 读 env → `runtime_config_` → 构造函数读取 → 成员变量），本次 `enable_fast_bfp16_attn` 沿用同样模式。参见 `multihead_latent_attention.cpp:21-24` 的 `enable_o_proj_out_of_dp_` 读取方式。
3. **ForwardT 内部分支，不改模板参数**：`DISPATCH_BY_DTYPE_AND_KVTYPE` 宏不改，`ForwardT<SCALAR_T=bfloat16>` 保持，在函数内部 `if (enable_fast_bfp16_attn_)` 分支，内部用 `using XT = xbfloat16_t` + `reinterpret_cast` 调用 xbf16 模板的 kernel。
4. **DSA 互斥**：`use_dsa_=true` 时强制忽略 `enable_fast_bfp16_attn`，走原 bf16 路径。DSA 路径（`sparse_mla_indexer_` 相关）本次不适配。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）

- ~~RoPE kernel 混合类型支持~~ — **[design 补充] 已确认**：`XpuDpskPrefillRotaryEmbedding<T, TR, TID>` 和 `XpuDpskDecodeRotaryEmbedding<T, TR, TID>` 是单一类型 `T`，不支持混合类型。方案：RoPE 前先 cast（多一次 launch）。见 `1-change-plan.md §A` 方案第5点 + §G 风险1。
- ~~int8 GEMM（bmm）输入类型~~ — **[design 补充] 已确认**：absorb bmm 走通用 `BatchedMatMulLayer`，其 `T` 由 `inter_data_type_` 决定。方案B：不修改通用 bmm，在 `multihead_latent_attention.cpp` 中 bmm 调用前 cast 回 bf16。见 `1-change-plan.md §A` 方案第3点 + Phase E。
- `ForwardMlaChunk` 文件局部函数的开关传递：`ForwardMlaChunk` 是 `flash_mla_attention_layer.cpp` 的文件局部自由函数（非成员），开关需通过参数传入 — 假设：在 `ForwardT` 内判断开关后选择调用 xbf16 版或 bf16 版的 chunk 函数 — 影响：代码量略增（需两个 ForwardMlaChunk 版本或参数化）。见 `1-change-plan.md §G` 风险2。

## D. 供 review 核对的约束清单

- 开关默认 false：`enable_fast_bfp16_attn` 在 `RuntimeConfig` 中默认初始化为 `false`
- DSA 互斥：`use_dsa_=true` 时不能进入 xbf16 分支（需在 ForwardT 入口加 `if (enable_fast_bfp16_attn_ && !use_dsa_)` 守卫）
- 输出 dtype 一致性：xbf16 路径的最终输出（交给 o_proj 前）必须 cast 回 bf16，不能让 xbf16 泄漏到 o_proj
- buffer 不变：不能新增 `TYPE_XBFLOAT16` 到 `DataType` 枚举，不能修改 `CreateBuffers` 的 buffer 分配 dtype
- 显式实例化齐全：所有被 xbf16 路径调用的 kernel wrapper 必须有 `xbfloat16_t` 的显式模板实例化，否则链接期报错
- 非昆仑后端不编译：xbf16 路径代码需在 `#ifdef ENABLE_KUNLUN` 守卫内，其他后端编译不受影响
- **[design 补充]** DSA 无需守卫：DSA 模型 dispatch 到专门 layer，不进入 `FlashMlaAttentionLayer`，`ForwardT` 入口只需 `if (enable_fast_bfp16_attn_)` 不需 `!use_dsa_`
- **[design 补充]** Prefill cast 时序：bf16→xbf16 cast 在 attention 入口做（RoPE 之后、KV cache write 之后），对标 xsglang `_forward_extend_mla:1048-1056`。RoPE 保持 `<bfloat16>` 模板
- **[design 补充]** `XpuMlaReshapeCachedKV` 不新增 cast 接口：内部根据 input dtype 和 cache dtype dispatch（bf16+xbf16 cache → `reshape_and_cache_cast` fused，xbf16+xbf16 cache → `reshape_and_cache` 直接拷贝）
- **[design 补充]** Prefill merge 默认用 `<bfloat16>`（与 xsglang 一致），保留 `<xbfloat16_t>` 可能性以省 cast
- **[design 补充]** Decode 引入 RoPE v2（`dpsk_decode_rotary_embedding_v2`）支持混合类型（bf16→xbf16 query out-of-place, key inplace）
- **[design 补充]** Decode q bmm 引入 xsglang `mla_int8_bmm` 算子，接收未 split 的 q（含 rope 预留），输出 xbf16
- **[design 补充]** Decode attention 输出不 cast 回 bf16（保持 xbf16 传给 w_uv bmm）
- **[design 补充]** absorb bmm 通过 tensor dtype dispatch：xbf16 数据标记 `dtype=TYPE_FP16`（`float16=int16_t`），bf16 数据标记 `dtype=TYPE_BF16`（`bfloat16=uint16_t`）。`BatchedMatMulLayer::Forward` 根据 `a.dtype != output.dtype` 判断混合类型，dispatch 到 `XpuBatchedMatMulInt8Mixed<T_IN, T_OUT>`。`Bmm` 类不改
- **[design 补充]** `XpuBf16ToXbf16` 不支持 inplace：需独立 output buffer（xsglang Python 层 `torch.empty_like` 新分配）
- **[design 补充]** `DISPATCH_BY_DTYPE_AND_KVTYPE` 宏不改：xbf16 派发在 `ForwardT` 内部 if 分支
