### A. 问题分析与方案总述

- **问题分析**：Ksana_kunlun 的 MLA attention 路径通过 `DISPATCH_BY_DTYPE_AND_KVTYPE(inter_data_type_, kv_cache_dtype_, ForwardT, ...)` 宏派发，当前只实例化 `float16` 和 `bfloat16` 两个模板。kernel wrapper（`attention_kernel_wrapper.cpp`）的 trait 结构体和显式模板实例化也只有这两个类型。底层 SDK（xBLAS/xflashinfer/xfa）已原生支持 `::xbfloat16` 模板参数，但 Ksana 侧的 `XdnnType` 映射和 wrapper 实例化未打通。absorb 路径的 `attn_w_uk_t_bmm_` / `attn_w_uv_bmm_` 走通用 `BatchedMatMulLayer`，其 `XpuBatchedMatMulInt8<T>` 把输入输出绑定到同一个模板参数 `T`，不支持混合类型。

- **方案总体思路**（基于 xsglang 实现调研 + 用户反馈修正）：
  1. **不新增 `DataType` 枚举值**，新增 `using xbfloat16_t = ::xbfloat16;` 类型别名（**SDK struct 本体**，非 `uint16_t`——与 `bfloat16=uint16_t` 撞类型会导致实例化冲突）。**无需 `XdnnType` 特化**：`XdnnType` 主模板 identity 已使 `xdnn_t<xbfloat16_t>==::xbfloat16`。
  2. **attention kernel 路径**：在 `ForwardT<SCALAR_T=bfloat16>` 内部通过 `if (enable_fast_bfp16_attn_)` 分支（**不需要加 `!use_dsa_`**，因为 DSA 模型会 dispatch 到专门的 layer，不会进入 `FlashMlaAttentionLayer`）。用 `reinterpret_cast` 调用 xbf16 模板的 kernel wrapper。不改 `DISPATCH_BY_DTYPE_AND_KVTYPE` 宏。
  3. **Prefill cast 时序**：对标 xsglang，bf16→xbf16 cast 在 **attention 之前**对 q/k/v 整体做（不是在 RoPE 之前）。RoPE 输入已是 xbf16，输出也是 xbf16。KV cache write 走 `XpuMlaReshapeCachedKV` **内部 dispatch**（根据 input dtype 和 cache dtype 选择 `reshape_and_cache<xbfloat16>` 直接拷贝或 `reshape_and_cache_cast<bfloat16, xbfloat16>` fused cast+write），**不新增 `XpuMlaReshapeCachedKVCast` 接口**。
  4. **Prefill merge**：默认使用 `<bfloat16>` 模板（与 xsglang 一致，merge 输入输出都是 bf16）。保留 xbf16 模板实例化的可能性（若后续想省一次 cast，可用 `<xbfloat16_t>`）。
  5. **Decode RoPE**：引入 `dpsk_decode_rotary_embedding_v2` 算子（支持 `T_IN=bfloat16, T_OUT=xbfloat16` 混合类型，query out-of-place，key inplace）。需给 query 分配独立的输出 buffer（`q_input`），q 的 bmm 输出直接写入该 buffer。
  6. **Decode q bmm**：引入 xsglang 的 `mla_int8_bmm` 算子，接收未 split 的 q（含 rope 维度预留空间），输入 bfloat16，输出 xbf16（`<bfloat16, xbfloat16>`）。不再用 split + 矩阵乘 + concat 的方式。
  7. **Decode attention 输出**：xbf16 路径下 attention output **不 cast 回 bfloat16**（对标 xsglang `is_attention_out_fast_bfp16` 或 `use_deep_gemm_bmm=True` 行为）。
  8. **Absorb bmm**：通过 `Bmm` 类的 layer 封装实现混合类型。`Bmm::Forward` 保持单参数接口，在 Kunlun 的 `BatchedMatMulLayer` 内部根据"这是哪个 bmm"（w_uk 还是 w_uv）判断输入输出类型，调用 `XpuBatchedMatMulInt8Mixed<T_IN, T_OUT>`。
  9. **开关传递**：`RuntimeConfig` 新增 `enable_fast_bfp16_attn` bool 字段，从 yaml `setting.global.enable_fast_bfp16_attn` 读取（**不新增环境变量**）。字段本身后端中立、不加 `ENABLE_KUNLUN` 守护（与 `RuntimeConfig` 其它字段约定一致）；守护只落在真正触碰 kunlun SDK 类型/kernel 的 layer 成员与 xbf16 分支上。在 yaml 示例中补充说明。

### B. 代码定位

#### Phase A: 基础设施（kernels 层）

- `csrc/kernels/kunlun/basic_kernel_wrapper.h` — 新增 `xbfloat16_t` 类型别名 + `#include <xpu/refactor/util/xtdk_xbf16.h>`
  - 新增：`using xbfloat16_t = ::xbfloat16;`（全局作用域，与 `xdnn_fp16`/`xdnn_bf16` 并列）。**无 `XdnnType` 特化**——主模板 `struct XdnnType { using type = T; }` 对 `xbfloat16_t`（即 `::xbfloat16`）identity 已足够。

- `csrc/kernels/kunlun/attention_kernel_wrapper.h` — 新增 cast helper 声明
  - 新增声明：`XpuBf16ToXbf16`（对标 xsglang `klx_to_xbf16` / `xdnn::init_te`，**不支持 inplace**，需独立 output buffer）/ `XpuXbf16ToBf16`（对标 xsglang `klx_to_bf16` / `cus_cast<xbfloat16, bfloat16>`）
  - **不新增** `XpuMlaReshapeCachedKVCast`——在 `XpuMlaReshapeCachedKV` 内部做 dispatch

- `csrc/kernels/kunlun/attention_kernel_wrapper.cpp` — 新增 xbf16 显式实例化 + cast helper 实现 + `XpuMlaReshapeCachedKV` `if constexpr` dispatch 改造
  - 涉及 trait（`FlashMlaAttnTrait`、`MlaPagedAttnTrait`）：**无需新增 `<xbfloat16_t>` 特化**——经二进制核验，已链接实例化是**全 xbf16 累加器 + TEW=float**，而两个 trait 的**主模板**（`xdnn_t<T>` 全字段 + `TEW=float`）对 `T=xbfloat16_t` 恰好产出该配置（与 fp16 同走主模板）。`bfloat16` 特化保留（它用 float 累加器，与主模板不同）。原方案写"累加器用 float"**有误**。
  - `XpuMlaReshapeCachedKV` 改造：模板签名改为 `<typename T, typename TCACHE = T>`，内部 `if constexpr (std::is_same<xdnn_t<T>, xdnn_t<TCACHE>>::value)` dispatch：
    - bf16 输入 + xbf16 cache → `reshape_and_cache_cast<bfloat16, xbfloat16, TID>`（fused cast+write）
    - xbf16 输入 + xbf16 cache → `reshape_and_cache<xbfloat16, TID>`（直接拷贝）
    - bf16 输入 + bf16 cache → `reshape_and_cache<bfloat16, TID>`（原路径，不变，单参数默认 `TCACHE=T`）
  - 新增实现：`XpuBf16ToXbf16`（调 `xdnn::init_te`，**out-of-place**）/ `XpuXbf16ToBf16`（调 `xdnn::init_te<xbfloat16, bfloat16>`，out-of-place。SDK **无** `cus_cast<xbfloat16,bfloat16>` 实例化，见第四节）
  - 新增显式实例化：所有 MLA kernel 的 `xbfloat16_t` 版本

- `csrc/kernels/kunlun/batched_matmul_wrapper.h` — 新增混合类型 int8 bmm 声明
  - 新增：`template <typename T_IN, typename T_OUT> int XpuBatchedMatMulInt8Mixed(...)` —— 参考 xsglang `mla_int8_bmm.cc`，输入用 `T_IN` 量化，输出用 `T_OUT` 做 gemm

- `csrc/kernels/kunlun/batched_matmul_wrapper.cpp` — 新增混合类型 int8 bmm 实现
  - 参考 xsglang `mla_int8_bmm.cc:22-144`：
    1. `quant2d_with_scale_transpose<xdnn_t<T_IN>>(ctx, xcast(a), ...)` — 用输入类型量化
    2. `xblas::fc_batch<..., xdnn_t<T_OUT>, ...>` — 用输出类型做 gemm
  - 新增 `BmmInt8MixedTypeTraits<T_OUT>` 特化（参考 xsglang `FC_BATCH_T`）
  - 新增显式实例化：`<bfloat16, xbfloat16_t>`（w_uk_t 用）、`<xbfloat16_t, bfloat16>`（w_uv 用）

#### Phase B: 新增 RoPE v2 + decode q bmm 算子引入

- `csrc/kernels/kunlun/attention_kernel_wrapper.h` — 新增 `XpuDpskDecodeRotaryEmbeddingV2` 声明
  - 模板：`template <typename T_IN, typename T_OUT, typename TR, typename TID = int64_t>`
  - 参数：`query_in(T_IN)`, `query_out(T_OUT)`, `key_inplace(T_IN)`, `cos_sin_cache(TR)`, `positions(TID)`
  - 底层调 `infer_ops::dpsk_decode_rotary_embedding_v2<T_IN, T_OUT, TR, TID>`

- `csrc/kernels/kunlun/attention_kernel_wrapper.cpp` — 实现 `XpuDpskDecodeRotaryEmbeddingV2`
  - 参考 xsglang `dpsk_decode_rotary_embedding_v2.cc:61-127`
  - 显式实例化：`<bfloat16, xbfloat16_t, float, int64_t>`

- 引入 xsglang `mla_int8_bmm` 算子到 Ksana wrapper
  - xsglang 的 `mla_int8_bmm.cc` 接收未 split 的 q（`[M, B, K+D]`，K=bmm 维度，D=rope 预留），输出 `[M, B, N+D]`（N=bmm 输出维度，D=rope 预留）
  - `do_copy_2d`：当 `out.dtype()==mat_a.dtype()` 且 D>0 时，把 mat_a 的 rope 部分拷到 out 的 rope 区域
  - Ksana 的 `XpuBatchedMatMulInt8Mixed` 需支持此"D 维预留"语义

#### Phase C: 开关传递

- `csrc/configure/schedule_config_parser.h` — `RuntimeConfig` 新增 `bool enable_fast_bfp16_attn = false;`（第 492 行 `enable_o_proj_out_of_dp` 旁）。**不加 `ENABLE_KUNLUN` 守护**——后端中立 bool，非 kunlun 后端无消费者即 no-op。

- `csrc/configure/schedule_config_parser.cpp` — 新增 yaml 读取
  - 仿照 `enable_full_shared_expert`（第 170-171 行），新增 `setting.global.enable_fast_bfp16_attn` 读取（默认 false）。**不使用环境变量**。
  - **集中做 inter_data_type 门控**：在 `runtime_config_.inter_data_type` 赋值后（第 1225 行旁），若 `inter_data_type != TYPE_BF16` 则强制关闭 `enable_fast_bfp16_attn`（xbf16 路径只适用于 bf16 compute）。这是最早同时知道开关与 dtype 的位置，下游 layer 无需再各自门控。

- `examples/ksana_llm_kimi_k26_kunlun.yaml` — 补充配置说明
- `examples/ksana_llm_kimi_k26_kunlun_light.yaml` — 同上

- `csrc/layers/attention_layer.h` — `AttentionLayer` 新增 `bool enable_fast_bfp16_attn_ = false;`（protected 成员区）

- `csrc/layers/kunlun/attention_layer.cpp` — `Init` 中读取 `enable_fast_bfp16_attn_ = runtime_config.enable_fast_bfp16_attn;`

#### Phase D: Prefill 路径（flash_mla_attention_layer.cpp）

- `csrc/layers/kunlun/flash_mla_attention_layer.cpp` — `ForwardT` + `ForwardMlaChunk` 新增 xbf16 分支
  - 改动点：
    1. `ForwardT` 入口加 `if (enable_fast_bfp16_attn_)` 守卫（**不加 `!use_dsa_`**）
    2. **Cast 时序与 Buffer 重规划**（对标 xsglang `_forward_extend_mla:1048-1056`）：
       - 在 attention 入口（RoPE 之后、KV cache write 之后）对 q/k/v 做 bf16→xbf16 cast
       - 具体：RoPE 仍用 `<bfloat16>` 模板（输入输出都 bf16），然后对 q/k/v 调 `XpuBf16ToXbf16`
       - **注意**：这与之前方案不同——RoPE 不改用 xbf16 模板，而是保持 bf16，在 RoPE 后 cast
       - **详细的 buffer 布局、链式 cast 流程、代码改动和约束验证见 [2-prefill-buffer-plan.md](./2-prefill-buffer-plan.md)**
       - 该方案的核心变化：
         - 统一 Step1 buffer 赋值（删除 prefix/no-prefix 分支），`kv_b_proj_combined_` 始终输出到 `output_tensors`
         - `GetWorkspaceSize` 新增 `max_step_token_num_ * num_heads_ * v_head_dim_ * 2` 的 layer_workspace 区域用于 o_new/v_cast/o_prefix
         - 链式 cast 复用 buffer：v→layer_ws后半, k→reduce_buffer(覆盖v), q→hidden_buffer_1(覆盖k)
         - Phase 8 的 o_prefix 覆盖 Phase 7 已消费的 v_xbf16
    3. KV cache write：调 `XpuMlaReshapeCachedKV<xbfloat16_t>`，内部 dispatch（bf16 输入 + xbf16 cache → fused cast+write）
    4. attention kernel：调 `XpuFlashMlaAttention<xbfloat16_t>` / `XpuFlashMlaAttentionWithLse<xbfloat16_t>`
    5. gather/split/k_pe_expand：用 `<xbfloat16_t>` 模板
    6. merge：默认用 `<bfloat16>` 模板（输入 xbf16 需先 cast 回 bf16 再 merge，与 xsglang 一致）
    7. 输出：merge 后是 bf16，直接返回
  - `ForwardMlaChunk`：参数化或新增 xbf16 版本

#### Phase E: Decode 路径（paged_mla_attention_layer.cpp）

- `csrc/layers/kunlun/paged_mla_attention_layer.cpp` — `ForwardT` 新增 xbf16 分支
  - 改动点：
    1. `ForwardT` 入口加 `if (enable_fast_bfp16_attn_)` 守卫
    2. **q bmm**：调 `XpuBatchedMatMulInt8Mixed<bfloat16, xbfloat16_t>`（接收未 split 的 q，输出到含 rope 预留的 buffer）
    3. **RoPE v2**：调 `XpuDpskDecodeRotaryEmbeddingV2<bfloat16, xbfloat16_t, float, int64_t>`（query out-of-place bf16→xbf16，key inplace bf16→bf16）
       - 需给 query 分配独立输出 buffer（`q_input`），q bmm 已写入前 kv_lora_rank 维，RoPE v2 写入后 qk_rope_head_dim 维
    4. **k concat + RoPE**：k 的 concat 仍用 bf16，RoPE 对 k 是 inplace bf16→bf16
    5. KV cache write：调 `XpuMlaReshapeCachedKV<xbfloat16_t>`，内部 dispatch（bf16 输入 k + xbf16 cache → fused cast+write）
    6. attention kernel：调 `XpuPagedMlaAttention<xbfloat16_t>`
    7. **输出不 cast**：attention output 保持 xbf16（对标 xsglang decode 路径），直接传给 w_uv bmm

#### Phase F: Absorb Bmm 封装（bmm layer 改造）

- `csrc/layers/kunlun/batched_matmul_layer.cpp` — `Forward` 内部根据 `a.dtype` 和 `output.dtype` dispatch 混合类型
  - **核心思路**：xbf16 数据的 tensor 标记为 `dtype = TYPE_FP16`（`float16 = int16_t`），bf16 数据的 tensor 标记为 `dtype = TYPE_BF16`（`bfloat16 = uint16_t`）。两者 layout 兼容（均 2 字节），但 `dtype` 不同可用于 dispatch。
  - `Forward`（第 22 行）改造：
    ```
    若 a.dtype != output.dtype 且 b.dtype == TYPE_INT8：
      → 混合类型 int8 bmm 路径
      → dispatch a.dtype + output.dtype 组合到 ForwardMixed<T_IN, T_OUT>
      → 调 XpuBatchedMatMulInt8Mixed<T_IN, T_OUT>
    否则：
      → 原 DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, ...) 路径（不变）
    ```
  - 需新增 `ForwardMixed<T_IN, T_OUT>` 模板方法（或直接在 `Forward` 内 inline 处理）
  - **不改 `Bmm` 类**：`Bmm::Forward` 保持 `Forward(const Tensor& input, Tensor& output)` 单参数接口。调用方（`multihead_latent_attention.cpp`）在 xbf16 路径下设置 `input.dtype` 和 `output.dtype` 为不同类型即可触发混合类型 dispatch

- `csrc/modules/attention/multihead_latent_attention.cpp` — 设置 bmm 输入输出 tensor 的 dtype
  - w_uk_t bmm 调用（第 356-360 行）：xbf16 路径下，`q_buffer_tensors[0].dtype = TYPE_BF16`（输入 bf16），`q_nope_tensors[0].dtype = TYPE_FP16`（输出 xbf16 标记为 fp16）
  - w_uv bmm 调用（第 451-455 行）：xbf16 路径下，`reduce_buffer_tensors[0].dtype = TYPE_FP16`（输入 xbf16 标记为 fp16），`absorb_attn_output_tensors[0].dtype = TYPE_BF16`（输出 bf16）

### C. 调用链影响

- `RuntimeConfig` 变更 — 调用方：所有 layer Init；新增字段默认 false
- `AttentionLayer::Init` 变更 — 调用方：FlashMla/PagedMla 子类 Init
- `FlashMlaAttentionLayer::ForwardT` 变更 — 调用方：`MultiHeadLatentAttention::Forward`（第 398 行）
- `PagedMlaAttentionLayer::ForwardT` 变更 — 调用方：`MultiHeadLatentAttention::Forward`（第 442 行）
- `BatchedMatMulLayer::Forward` 变更 — 调用方：`Bmm::Forward`；新增混合类型 dispatch（根据 `a.dtype` vs `output.dtype`）
- `Bmm` 类 — 不改（保持单参数 `Forward(const Tensor& input, Tensor& output)`）；调用方通过设置 tensor dtype 触发混合类型
- `MultiHeadLatentAttention` — bmm 调用时设置输入输出 tensor 的 dtype（xbf16 路径下标记为 `TYPE_FP16`）

### D. 数据兼容

- `RuntimeConfig` 新增 `enable_fast_bfp16_attn` 字段，默认 `false`，旧配置不受影响
- KV cache 存储格式：开关关闭存 bf16（不变），开关开启存 xbf16。开关在模型初始化时固定，运行中不能切换
- xbf16 和 bf16 共享 `uint16_t` 存储，buffer 分配不变

### E. 测试要点

- T01：开关关闭时，MLA attention 输出与基线一致（误差 ≤ 1e-3）
- T02：开关开启时，三路径输出 dtype=bf16（prefill）或 xbf16（decode），数值误差 < 1e-2
- T03：`XpuMlaReshapeCachedKV` 内部 dispatch 正确：bf16+xbf16 cache → fused cast+write，xbf16+xbf16 cache → 直接拷贝
- T04：absorb bmm 混合类型：w_uk_t 输入 bf16 输出 xbf16，w_uv 输入 xbf16 输出 bf16
- T05：decode q bmm 接收未 split 的 q，输出含 rope 预留空间
- T06：decode RoPE v2：query out-of-place bf16→xbf16，key inplace bf16→bf16
- T07：编译检查——所有 xbf16 显式实例化齐全
- T08：非昆仑后端编译不受影响

### G. 风险待办

- **风险1（Prefill RoPE 处理）**：当前方案中 prefill RoPE 保持 `<bfloat16>` 模板，RoPE 后再 cast q/k/v 到 xbf16。但 xsglang prefill 的 RoPE（`dpsk_prefill_rotary_embedding`）在 FAST 模式下也是 bf16→bf16（inplace），cast 在 attention 入口做。需确认 Ksana 的 `XpuDpskPrefillRotaryEmbedding<bfloat16>` 输出确实是 bf16，cast 后才传给 attention kernel。
- **风险2（ForwardMlaChunk 参数化）**：`ForwardMlaChunk` 是文件局部自由函数，开关需通过参数传入或新增 xbf16 版本。
- **风险3（SDK xbf16 实例化覆盖）**：~~xBLAS `quant2d_with_scale_transpose<xbfloat16>`、`xblas::fc_batch<..., xbfloat16, ...>`、xfa `flash_attention_context_vllm<xbfloat16>`、`infer_ops::dpsk_decode_rotary_embedding_v2<bfloat16, xbfloat16>`、`xdnn::init_te`、`xblas::cus_cast<xbfloat16, bfloat16>` 需 SDK 有实例化。xsglang 已验证大部分，但 xfa 的 `flash_attention_context_vllm<xbfloat16>` 需编译期确认。~~ **【2026-08-24 已核验解除】** 用 `nm -DC` 核对本地 SDK 二进制，除 `cus_cast<xbfloat16,bfloat16>` 不存在外全部命中（含 xfa `flash_attention_context_vllm<xbfloat16>` 6 个、`speculative_multi_latent_attention<xbfloat16>` 35 个实例化）。**唯一调整**：kernel 1.2 `XpuXbf16ToBf16` 底层从 `xblas::cus_cast<xbfloat16, bfloat16>` 改为 `baidu::xpu::api::init_te<xbfloat16, bfloat16>(ctx, const xbfloat16*, bfloat16*, len)`。详见 [kernel-list.md](./kernel-list.md) 第四节。
- **风险4（tensor dtype 标记 xbf16 的副作用）**：用 `TYPE_FP16`（float16=int16_t）标记 xbf16 数据后，需确保下游所有读取该 tensor dtype 的代码路径不受影响。特别是 `output.dtype = a.dtype`（`batched_matmul_layer.cpp:79`）——混合类型时 output dtype 由调用方预设，不能被覆盖为 a.dtype。需在 `Forward` 的混合类型分支中跳过 `output.dtype = a.dtype` 赋值。
- **风险5（decode q bmm 的 D 维预留语义）**：xsglang `mla_int8_bmm` 接收 `[M, B, K+D]` 的 q（K=bmm 维度，D=rope 预留），输出 `[M, B, N+D]`。Ksana 当前 decode 是 split + matmul + concat，改为 xsglang 方式需调整 q buffer 的分配方式。

### Env 执行环境提示

- 本次改动能否在编码环境内做语法/类型级自检？**不能**。依赖昆仑硬件 SDK，编码环境（macOS）无 SDK。
- 是否涉及需要容器内才能验证的行为？**是**。需昆仑硬件环境编译 + GPU 推理验证。
- 建议的验证范围：`kunlun_mla_xbf16_test.cpp`（新建），xbf16 路径 vs bf16 基线对比
- 是否预判需要集成测试：**是**。需真实昆仑硬件 + MLA 模型权重。建议自动化程度：需人工触发 + 人工判定结果。
