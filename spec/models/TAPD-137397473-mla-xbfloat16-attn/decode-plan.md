# Decode 阶段 xbfloat16 适配方案

> **范围**：仅讨论 decode 阶段（`PagedMlaAttentionLayer::ForwardT` + `MultiHeadLatentAttention::Forward` 中 decode 相关的 bmm 编排）。
>
> **对标**：xsglang decode 路径（`klx_forward_absorb_prepare` + `_forward_decode_mla` + `klx_forward_absorb_core`），详见 `一念适配方案/XBFLOAT16接入attention/attention_cast_flow.md` §四。
>
> **前置依赖**：`1-change-plan.md` Phase A/B/C（基础设施 + RoPE v2 + 开关传递）。
>
> **核心目标**：让 decode 路径在 `enable_fast_bfp16_attn_=true` 时复刻 xsglang 的 xbf16 cast 流向，并消除现有 `XpuConcat`（Step 1）冗余。

---

## 一、xsglang decode cast 流向（参照基线）

```
hidden_states(bf16)
  → fused_qkv_a_proj_with_mqa [int8×int8 → bf16]
  → rmsnorm_split_col [bf16 → bf16]
  → q_b_proj [int8×int8 → bf16] → q(bf16)                     [无 kv_b_proj，decode 走 absorb]

  → mla_int8_bmm(q, w_kc, w_scale_k, q_input)                 [q: bf16 → int8 → int8×int8 → q_input: xbf16]
      ★ 只写入 q_input[..., :kv_lora_rank]
      ★ q_input buffer 预分配为 [q_len, num_heads, kv_lora_rank + qk_rope_head_dim]，dtype=float16(=xbf16)
      ★ q 输入是未 split 的 [q_len, num_heads, qk_nope_head_dim + qk_rope_head_dim]，bf16
      ★ mla_int8_bmm 的 quant2d_with_scale_transpose 的 ldn = k + d（stride 读取，跳过 rope 部分）

  → dpsk_decode_rotary_embedding_v2:
      query_in = q (bf16, 未 split)                            [rope 部分读取 q[..., qk_nope_head_dim:]，nope 部分不读]
      query_out = q_input[..., kv_lora_rank:] (xbf16)          [out-of-place，写 rope 部分]
      key_inplace = k_input (bf16)                             [inplace]

  → q_input (xbf16，前 kv_lora_rank 来自 bmm，后 qk_rope_head_dim 来自 RoPE v2)
  → k_input (bf16)

  → _forward_decode_mla:
      [save_kv_cache=True]
      reshape_and_cache_cast<bfloat16, xbfloat16>              [k: bf16 → xbf16, fused cast+write]
      → KV cache 存储 xbf16

      → speculative_multi_latent_attention [q: xbf16, kv_cache: xbf16 → o: xbf16]
      → o 不 cast                                                [o.dtype==origin_q_dtype==float16]

  → attn_output (xbf16)

  → mla_int8_bmm(attn_output, w_vc, w_scale_v, attn_bmm_output) [xbf16 → int8 → int8×int8 → bf16]
      ★ attn_bmm_output.dtype=bf16 (预分配)

  → attn_bmm_output (bf16)
  → o_proj [int8×int8 → bf16]
```

**关键 dtype 速查**：

| Tensor | dtype | 来源 |
|---|---|---|
| `q` (q_b_proj 输出) | bf16 | q_b_proj |
| `q_input` (bmm 输出) | xbf16(dtype=float16) | mla_int8_bmm 前 kv_lora_rank + RoPE v2 后 qk_rope_head_dim |
| `k_input` | bf16 | RoPE v2 key_inplace |
| KV cache | xbf16 | reshape_and_cache_cast |
| `attn_output` | xbf16 | speculative_multi_latent_attention 输出 |
| `attn_bmm_output` | bf16 | w_uv bmm 输出 |

---

## 二、当前 Ksana decode 路径的问题

### 2.1 `paged_mla_attention_layer.cpp` 现有流程

```
Step 1: XpuConcat(q_nope, q_pe) → q_workspace          [bf16，冗余 concat]
Step 2: XpuConcat(compressed_kv, k_pe) → k_workspace     [bf16]
Step 3: XpuDpskDecodeRotaryEmbedding<T> (inplace, bf16)  [bf16]
Step 4: XpuMlaReshapeCachedKV<T,T> (直接拷贝)           [bf16 cache]
Step 5: XpuPagedMlaAttention<T>                           [bf16]
```

**问题**：
1. **Step 1 冗余**：xsglang 的 `mla_int8_bmm` 通过 stride 写入直接把 bmm 结果写到 `q_input[..., :kv_lora_rank]`，RoPE v2 再写 `q_input[..., kv_lora_rank:]`。Ksana 当前在 `multihead_latent_attention.cpp` 中先 split q → bmm q_nope → 再在 `paged_mla_attention_layer` 里 concat 回来，多了一次内存拷贝。
2. **不支持 xbf16**：所有 kernel 都是 bf16/fp16 模板，无 xbf16 路径。
3. **RoPE 是单类型**：`XpuDpskDecodeRotaryEmbedding<T>` 不支持 bf16→xbf16 混合类型。
4. **KV cache 写入不 cast**：`XpuMlaReshapeCachedKV<T,T>` 只做直接拷贝，不支持 bf16→xbf16 fused cast+write。

### 2.2 `batched_matmul_layer.cpp` 现有流程

```
Forward → DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT<T>)
ForwardT<T> → if (b.dtype == TYPE_INT8):
                 XpuBatchedMatMulInt8<T>(a, b, b_scales, c, m, n, k, bs)
              else:
                 XpuBatchedMatMul<T>(a, b, c, m, n, k, bs)
```

**问题**：
1. **不支持混合类型**：`XpuBatchedMatMulInt8<T>` 输入输出都是 `T`，无法 bf16→xbf16。
2. **`XpuBatchedMatMulInt8` 不支持 stride 写入**：D tensor stride 是 `{n, batch*n, 1}`（紧凑），不支持 xsglang 的 `{n+d, batch*(n+d), 1}`（D 维预留）。
3. **`XpuBatchedMatMulInt8Mixed` 也不支持 stride 写入**：同理，D tensor stride 也是 `{n, batch*n, 1}`。

### 2.3 `multihead_latent_attention.cpp` 现有 decode bmm 编排

```
q_b_proj → q_nope_rope_buffer [tokens, heads, qk_nope+qk_rope]
split → q_buffer_tensors[nope], q_rope_tensors[rope]
attn_w_uk_t_bmm_->Forward(q_buffer_tensors[nope], q_nope_tensors[0])  [输出 kv_lora_rank 维]
...
paged_mla_attention_layers_->Forward(..., q_nope_tensors, q_rope_tensors, ...)
  → Step 1: XpuConcat(q_nope, q_pe) → q_workspace
...
attn_w_uv_bmm_->Forward(reduce_buffer_tensors, absorb_attn_output_tensors)
```

**问题**：
1. **q 被 split 后再 concat**：与 xsglang 的未 split bmm 模式不一致。
2. **bmm 输入输出同类型**：无 xbf16 路径。
3. **w_uk_t bmm 输出 buffer 只分配 kv_lora_rank 维**：无 rope 预留空间。

---

## 三、Stride 写入确认（用户关注点 2）

### 3.1 现状核验

| Kernel | D tensor stride | 支持 stride 写入？ |
|---|---|---|
| `XpuBatchedMatMulInt8` | `{n, batch*n, 1}` | ❌ **不支持** |
| `XpuBatchedMatMulInt8Mixed` | `{n, batch*n, 1}` | ❌ **不支持** |
| xsglang `mla_int8_bmm` (fixed path) | `{n+d, batch*(n+d), 1}` | ✅ 支持 |

**结论**：`XpuBatchedMatMulInt8` 和 `XpuBatchedMatMulInt8Mixed` **当前都不支持 stride 写入**，需要修改 wrapper。

### 3.2 修改方案

给 `XpuBatchedMatMulInt8` 和 `XpuBatchedMatMulInt8Mixed` 新增 `int64_t out_stride` 参数（默认 `-1` 表示紧凑布局，向后兼容）：

```cpp
// 修改后签名
template <typename T>
int XpuBatchedMatMulInt8(xdnn::Context* ctx, const T* a, const int8_t* b,
                         const float* b_scales, T* c,
                         int64_t m, int64_t n, int64_t k, int64_t batch,
                         int64_t out_stride = -1);  // 新增：D 的 leading dim，-1=n（紧凑）

template <typename T_IN, typename T_OUT>
int XpuBatchedMatMulInt8Mixed(xdnn::Context* ctx, const T_IN* a, const int8_t* b,
                              const float* b_scales, T_OUT* c,
                              int64_t m, int64_t n, int64_t k, int64_t batch,
                              int64_t out_stride = -1);  // 新增
```

**实现改动**（以 `XpuBatchedMatMulInt8Mixed` 为例）：

```cpp
// D output stride: 紧凑时 {n, batch*n, 1}，stride 时 {out_stride, batch*out_stride, 1}
const int64_t d_stride = (out_stride > 0) ? out_stride : n;
const xblas::NdScaleTensor<3, XOUT, const float> D_nd{
    xcast_m(c), nullptr, {batch, m, n}, {d_stride, batch * d_stride, 1},
    nullptr, {1, 1, 1}, {1, 1, 1}, {1, 1, 1},
};
```

**A tensor stride 读取**（对标 xsglang `quant2d_with_scale_transpose` 的 `ldn` 参数）：

xsglang `mla_int8_bmm.cc:44` 中 `quant2d_with_scale_transpose` 的最后一个参数是 `k + d`（即输入的 leading dim），表示输入也是 stride 布局（`[M, B, K+D]`，跳过 D 维）。

Ksana 当前 `quant2d_with_scale_transpose` 的 `ldn=-1`（紧凑），需要改为传入 `k + d_in`：

```cpp
// 新增 in_stride 参数，传入 quant2d_with_scale_transpose 的 ldn
int ret = infer_ops::quant2d_with_scale_transpose<XIN>(
    ctx, xcast(a), a_int8, a_scale, m, batch, k,
    /*ldn=*/in_stride,  // -1=紧凑(k)，>0=k+d_in(stride 读取)
    /*force_sdnn=*/false);
```

**完整新增参数**：

```cpp
template <typename T_IN, typename T_OUT>
int XpuBatchedMatMulInt8Mixed(xdnn::Context* ctx, const T_IN* a, const int8_t* b,
                              const float* b_scales, T_OUT* c,
                              int64_t m, int64_t n, int64_t k, int64_t batch,
                              int64_t in_stride = -1,   // A 的 leading dim，-1=k（紧凑）
                              int64_t out_stride = -1); // D 的 leading dim，-1=n（紧凑）
```

> **注意**：`XpuBatchedMatMulInt8`（非 Mixed）也需要同样的参数，用于 decode q bmm 的 bf16→xbf16 路径（如果走非 Mixed 路径）。但根据方案，decode q bmm 统一走 `XpuBatchedMatMulInt8Mixed<bfloat16, xbfloat16_t>`，所以 `XpuBatchedMatMulInt8` 的 stride 支持主要用于**向后兼容/非 xbf16 路径的优化**（用户提到"Ksana 在之前的适配有一些遗漏，XpuBatchedMatMulInt8 应该也支持这个 stride 写入"）。

### 3.3 do_copy_2d 语义

xsglang 在 `mla_int8_bmm` 中有 `do_copy_2d` 逻辑（`mla_int8_bmm.cc:29,131-141`）：

```cpp
int64_t d = mat_a.size(2) - k;
bool do_copy_2d = d > 0 && out.dtype() == mat_a.dtype();
// 如果输出和输入同类型，且有 D 维预留，则把输入的 rope 部分拷到输出的 rope 区域
if (do_copy_2d) {
    copy2d(ctx, mat_a + k, out + n, m * batch, k + d, n + d, d);
}
```

**对 Ksana decode 路径的影响**：
- decode q bmm：`T_IN=bfloat16, T_OUT=xbfloat16_t`，`T_IN != T_OUT` → `do_copy_2d = false`。
- rope 部分由 `XpuDpskDecodeRotaryEmbeddingV2` 写入，不需要 `copy2d`。

**但 absorb bmm（w_uk_t / w_uv）路径**：
- w_uk_t：`T_IN=bfloat16, T_OUT=xbfloat16_t` → `do_copy_2d = false`（不需要，因为 absorb bmm 没有 D 维预留）。
- w_uv：`T_IN=xbfloat16_t, T_OUT=bfloat16` → `do_copy_2d = false`。

**结论**：Ksana 的 xbf16 路径不需要 `do_copy_2d`，因为所有混合类型 bmm 的 `T_IN != T_OUT`。但为了与非 xbf16 路径的 `XpuBatchedMatMulInt8` 保持一致（用户提到"XpuBatchedMatMulInt8 应该也支持这个 stride 写入"），建议在 `XpuBatchedMatMulInt8`（非 Mixed）中也实现 `do_copy_2d`，用于未来 bf16→bf16 的 stride 写入优化。

---

## 四、详细改动方案

### 4.1 `batched_matmul_wrapper.h` / `.cpp` — stride 写入支持

#### 改动点

1. **`XpuBatchedMatMulInt8`** 新增 `in_stride` / `out_stride` 参数（默认 -1 紧凑）+ `do_copy_2d` 逻辑
2. **`XpuBatchedMatMulInt8Mixed`** 新增 `in_stride` / `out_stride` 参数（默认 -1 紧凑）

#### 签名变更

```cpp
// batched_matmul_wrapper.h

template <typename T>
int XpuBatchedMatMulInt8(xdnn::Context* ctx,
                         const T* a, const int8_t* b, const float* b_scales, T* c,
                         int64_t m, int64_t n, int64_t k, int64_t batch,
                         int64_t in_stride = -1,   // A leading dim, -1=k
                         int64_t out_stride = -1); // D leading dim, -1=n

template <typename T_IN, typename T_OUT>
int XpuBatchedMatMulInt8Mixed(xdnn::Context* ctx,
                              const T_IN* a, const int8_t* b, const float* b_scales, T_OUT* c,
                              int64_t m, int64_t n, int64_t k, int64_t batch,
                              int64_t in_stride = -1,
                              int64_t out_stride = -1);
```

#### 实现要点

```cpp
// XpuBatchedMatMulInt8Mixed 实现改动
template <typename T_IN, typename T_OUT>
int XpuBatchedMatMulInt8Mixed(xdnn::Context* ctx, const T_IN* a, const int8_t* b,
                              const float* b_scales, T_OUT* c,
                              int64_t m, int64_t n, int64_t k, int64_t batch,
                              int64_t in_stride, int64_t out_stride) {
  // ...
  const int64_t a_ldn = (in_stride > 0) ? in_stride : k;
  int ret = infer_ops::quant2d_with_scale_transpose<XIN>(
      ctx, xcast(a), a_int8, a_scale, m, batch, k, /*ldn=*/a_ldn, /*force_sdnn=*/false);
  // ...

  const int64_t d_stride = (out_stride > 0) ? out_stride : n;
  const xblas::NdScaleTensor<3, XOUT, const float> D_nd{
      xcast_m(c), nullptr, {batch, m, n}, {d_stride, batch * d_stride, 1},
      nullptr, {1, 1, 1}, {1, 1, 1}, {1, 1, 1},
  };
  // ...
}
```

> `XpuBatchedMatMulInt8`（非 Mixed）同理，额外加 `do_copy_2d`（当 `T_IN==T_OUT` 且 `in_stride>0` 时 `copy2d` rope 部分）。

### 4.2 `batched_matmul_layer.cpp` — ForwardT dispatch 改造

#### 改动点

1. `Init` 中从 `runtime_config` 读取 `enable_fast_bfp16_attn`
2. `Forward` 入口根据 `enable_fast_bfp16_attn_` 和 tensor dtype 判断走 Mixed 路径
3. `ForwardT` 支持 stride 参数传递

#### 代码设计

```cpp
// batched_matmul_layer.h 新增成员
class BatchedMatMulLayer : public MatMulBaseLayer {
  // ...
 private:
  bool enable_fast_bfp16_attn_ = false;  // 新增
};

// batched_matmul_layer.cpp
Status BatchedMatMulLayer::Init(...) {
  context_ = context;
  rank_ = rank;
  inter_data_type_ = runtime_config.inter_data_type;
#ifdef ENABLE_KUNLUN
  enable_fast_bfp16_attn_ = runtime_config.enable_fast_bfp16_attn;
#endif
  return Status();
}

Status BatchedMatMulLayer::Forward(const Tensor* a, const Tensor* b, Tensor* output,
                                   const LayerExecContext& exec_ctx) {
#ifdef ENABLE_KUNLUN
  // xbf16 路径：根据 a.dtype 和 output.dtype 判断混合类型
  if (enable_fast_bfp16_attn_ && b->dtype == TYPE_INT8) {
    // xbf16 数据标记为 TYPE_FP16（float16=int16_t），bf16 数据标记为 TYPE_BF16
    // 混合类型 dispatch：a.dtype != output.dtype
    if (a->dtype != output->dtype) {
      return ForwardMixed(*a, *b, *output, exec_ctx);
    }
  }
#endif
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *a, *b, *output, exec_ctx);
}

// 新增 ForwardMixed 模板方法
template <typename T_IN, typename T_OUT>
Status BatchedMatMulLayer::ForwardMixed(const Tensor& a, const Tensor& b, Tensor& output,
                                        const LayerExecContext& exec_ctx) {
  // a: [M, B, K] or [M, B, K+D], b: [B, N, K] int8, output: [M, B, N] or [M, B, N+D]
  int64_t m = a.shape[0];
  int64_t bs = a.shape[1];
  int64_t k = b.shape[2];      // bmm 的 K 维
  int64_t n = b.shape[1];      // bmm 的 N 维
  int64_t a_stride = a.shape[2];  // 可能是 K（紧凑）或 K+D（stride）
  int64_t out_stride = output.shape[2];  // 可能是 N（紧凑）或 N+D（stride）

  // 传递 stride 到 wrapper
  int64_t in_stride = (a_stride > k) ? a_stride : -1;
  int64_t o_stride = (out_stride > n) ? out_stride : -1;

  xdnn::Context* xctx = ...;
  int ret = XpuBatchedMatMulInt8Mixed<T_IN, T_OUT>(
      xctx, a.GetPtr<T_IN>(), b.GetPtr<int8_t>(), b.weight_scales->GetPtr<float>(),
      output.GetPtr<T_OUT>(), m, n, k, bs, in_stride, o_stride);

  output.shape = {static_cast<size_t>(m), static_cast<size_t>(bs), static_cast<size_t>(out_stride)};
  // ⚠️ 不覆盖 output.dtype（由调用方预设）
  return Status();
}

// 显式实例化
template Status BatchedMatMulLayer::ForwardMixed<bfloat16, xbfloat16_t>(...);
template Status BatchedMatMulLayer::ForwardMixed<xbfloat16_t, bfloat16>(...);
```

**dispatch 策略**：
- `a.dtype == TYPE_BF16 && output.dtype == TYPE_FP16` → `ForwardMixed<bfloat16, xbfloat16_t>`（w_uk_t / decode q bmm）
- `a.dtype == TYPE_FP16 && output.dtype == TYPE_BF16` → `ForwardMixed<xbfloat16_t, bfloat16>`（w_uv）

> **注意**：`output.dtype = a.dtype` 赋值在 Mixed 路径中**跳过**（风险4），由调用方预设。

### 4.3 `paged_mla_attention_layer.cpp` — xbf16 decode 路径

#### 改动点

1. `ForwardT` 入口加 `if (enable_fast_bfp16_attn_)` 守卫
2. **移除 Step 1（XpuConcat q）**：q 已由 `multihead_latent_attention.cpp` 的 w_uk_t bmm stride 写入到 `q_nope_tensors`（含 rope 预留空间）
3. **RoPE**：替换为 `XpuDpskDecodeRotaryEmbeddingV2<bfloat16, xbfloat16_t, float, int64_t>`
4. **KV cache write**：使用 `XpuMlaReshapeCachedKV<bfloat16, xbfloat16_t>`（fused cast+write）
5. **attention kernel**：使用 `XpuPagedMlaAttention<xbfloat16_t>`
6. **输出**：xbf16 类型

#### 代码设计

```cpp
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status PagedMlaAttentionLayer::ForwardT(const PagedMlaAttentionInputs& inputs, Tensor* output) {
  using T = SCALAR_T;

#ifdef ENABLE_KUNLUN
  if (enable_fast_bfp16_attn_) {
    // xbf16 fast path：bfloat16 模板实例化进入此分支
    // q_nope_tensor 此时已经是 [tokens, num_heads, kv_lora_rank + qk_rope_head_dim]
    // 前 kv_lora_rank 由 w_uk_t bmm stride 写入（xbf16），后 qk_rope_head_dim 待 RoPE v2 写入
    return ForwardTFast(inputs, output);
  }
#endif

  // 原有 bf16/fp16 路径（不变）
  // ... 现有 Step 1-5 ...
}

// 新增 xbf16 fast path
Status PagedMlaAttentionLayer::ForwardTFast(const PagedMlaAttentionInputs& inputs, Tensor* output) {
  using T_IN = bfloat16;
  using T_OUT = xbfloat16_t;

  // q_nope_tensor: [total_tokens, num_heads, kv_lora_rank + qk_rope_head_dim]
  //   前 kv_lora_rank: xbf16（w_uk_t bmm stride 写入）
  //   后 qk_rope_head_dim: 未写入（待 RoPE v2）
  // q_pe_tensor: 不再使用（rope 部分在 q_nope_tensor 内，由 RoPE v2 写入）
  // compressed_kv_tensor: [total_tokens, kv_lora_rank] bf16
  // k_pe_tensor: [total_tokens, qk_rope_head_dim] bf16（或 [total_tokens, kv_lora+rope] 如果 rmsnorm_split_col）

  const size_t total_tokens = k_pe_tensor.shape[0];
  const int64_t q_head_dim = kv_lora_rank_ + qk_rope_head_dim_;
  const int64_t k_head_dim = kv_lora_rank_ + qk_rope_head_dim_;

  xdnn::Context* xctx = ...;

  // ===== Step 1 已移除：q 已由 w_uk_t bmm stride 写入，无需 concat =====

  // ===== Step 2: Prepare k = [total_tokens, kv_lora_rank + qk_rope_head_dim] (bf16) =====
  // 与原逻辑相同，k 保持 bf16
  T_IN* k_workspace = ...;  // bf16
  // 如果 k_pe_tensor 已是 [tokens, kv_lora+rope]（rmsnorm_split_col 路径），直接用
  // 否则 XpuConcat(compressed_kv, k_pe) → k_workspace

  // ===== Step 3: RoPE v2 (query out-of-place bf16→xbf16, key inplace bf16→bf16) =====
  // query_in: 原始 q_b_proj 输出 [tokens, num_heads, qk_nope+qk_rope] bf16
  //   ★ 但这里 q_b_proj 输出在 multihead_latent_attention.cpp 的 q_nope_rope_buffer_tensors
  //   ★ 需要传入原始未 split 的 q
  // query_out: q_nope_tensor [tokens, num_heads, kv_lora_rank+qk_rope] xbf16
  //   ★ RoPE v2 写入 q_nope_tensor[..., kv_lora_rank:]（rope 部分）
  // key_inplace: k_workspace [tokens, 1, kv_lora+rope] bf16

  // ⚠️ 问题：当前 PagedMlaAttentionInputs 只有 q_nope 和 q_pe，没有原始未 split 的 q
  // 解决方案见 §4.3.1

  const float* cos_sin_cache = reinterpret_cast<const float*>(cos_sin_cache_ptr_);
  int ret = XpuDpskDecodeRotaryEmbeddingV2<T_IN, T_OUT, float, int64_t>(
      xctx,
      /*query_in=*/原始_q_bf16_ptr,       // bf16 [tokens, num_heads, qk_nope+qk_rope]
      /*query_out=*/q_nope_tensor.GetPtr<xbfloat16_t>(),  // xbf16 [tokens, num_heads, kv_lora+qk_rope]
      /*key_inplace=*/k_workspace,         // bf16 [tokens, 1, kv_lora+rope]
      cos_sin_cache, positions,
      max_seq_len,
      /*rope_dim=*/qk_rope_head_dim_,
      /*nope_dim=*/qk_nope_head_dim_,       // query_in 的 nope 维度
      /*kv_lora_rank=*/kv_lora_rank_,      // key 的 nope 维度
      num_heads_, /*num_kv_heads=*/1, total_tokens);
  // RoPE v2 行为：
  //   query: 读取 query_in[..., qk_nope:] 的 rope 部分，旋转后写入 query_out[..., kv_lora_rank:]
  //          query_out 的前 kv_lora_rank（bmm 写入的 xbf16）不被 RoPE v2 触碰
  //   key: inplace 旋转 k_workspace[..., kv_lora_rank:] 的 rope 部分

  // ===== Step 4: KV cache write (bf16 k → xbf16 cache, fused cast+write) =====
  ret = XpuMlaReshapeCachedKV<T_IN, T_OUT>(  // <bfloat16, xbfloat16_t>
      xctx, k_workspace, kv_cache_base.GetPtr<xbfloat16_t>(),
      slot_mapping, total_tokens, kv_cache_block_num,
      kv_cache_dim, block_token_num_);
  // 内部 dispatch: bf16 input + xbf16 cache → reshape_and_cache_cast<bfloat16, xbfloat16>

  // ===== Step 5: MLA decode attention (xbf16) =====
  ret = XpuPagedMlaAttention<T_OUT, int32_t>(  // <xbfloat16_t>
      xctx, output->GetPtr<T_OUT>(),
      /*query=*/q_nope_tensor.GetPtr<T_OUT>(),  // xbf16 [tokens, num_heads, kv_lora+rope]
      /*kv_cache=*/kv_cache_base.GetPtr<T_OUT>(),  // xbf16
      block_table_ptr, context_len_device.GetPtr<int32_t>(),
      context_len_host, batch_size, q_seq_len,
      num_heads_, kv_lora_rank_, qk_rope_head_dim_,
      softmax_scale, block_token_num_, max_context_len, max_blocks_per_seq);

  // 输出: xbf16 [total_tokens, num_heads, kv_lora_rank]
  output->shape = {total_tokens, num_heads_, kv_lora_rank_};
  output->dtype = TYPE_FP16;  // xbf16 标记为 TYPE_FP16
  return Status();
}
```

#### 4.3.1 原始 q 传入问题

**问题**：RoPE v2 的 `query_in` 需要原始未 split 的 q（bf16, `[tokens, num_heads, qk_nope+qk_rope]`），但当前 `PagedMlaAttentionInputs` 只有 `q_nope`（已被 bmm 处理）和 `q_pe`（rope 部分）。

**解决方案**：在 `multihead_latent_attention.cpp` 中，xbf16 路径下**不 split q**，直接把 `q_nope_rope_buffer_tensors`（原始 q_b_proj 输出）传入 `PagedMlaAttentionInputs`。

具体：
- `PagedMlaAttentionInputs` 新增 `const Tensor* q_raw`（xbf16 路径专用，非 xbf16 路径为 nullptr）
- `multihead_latent_attention.cpp` xbf16 路径下设置 `inputs.q_raw = &q_nope_rope_buffer_tensors[0]`
- `paged_mla_attention_layer.cpp` ForwardTFast 中 `query_in = q_raw->GetPtr<bfloat16>()`

**q_raw 的 shape**：`[dp_absorb_tokens, head_num_per_atp, qk_nope_head_dim + qk_rope_head_dim]`（bf16）

> **注意**：`q_raw` 和 `q_nope`（bmm 输出）指向不同 buffer。`q_raw` 是 q_b_proj 的原始输出，`q_nope` 是 w_uk_t bmm 的输出（stride 写入，含 rope 预留）。

#### 4.3.2 k_workspace 的 dtype

k 在 RoPE v2 中是 inplace bf16，KV cache write 时 cast 到 xbf16。所以 `k_workspace` 是 bf16，与原路径一致。

**但 attention kernel 读取 k 时**：xsglang 的 `speculative_multi_latent_attention` 直接从 paged KV cache 读取（已是 xbf16），不读 k_workspace。所以 k_workspace 只用于 RoPE + KV cache write，不传给 attention kernel。

### 4.4 `multihead_latent_attention.cpp` — decode bmm 编排改造

#### 改动点

1. **w_uk_t bmm**：接收未 split 的 q（bf16），输出 xbf16 到含 rope 预留的 buffer
2. **w_uv bmm**：接收 xbf16（attention 输出），输出 bf16
3. **q_nope_tensors buffer 扩容**：从 `kv_lora_rank` 维扩展到 `kv_lora_rank + qk_rope_head_dim` 维
4. **q 不再 split**：xbf16 路径下跳过 split，直接把未 split 的 q 传给 bmm

#### 4.4.1 Buffer 扩容

`CreateBuffers` 中 `q_nope_buffer` 的 size 需要从 `kv_lora_rank` 扩展到 `kv_lora_rank + qk_rope_head_dim`：

```cpp
// multihead_latent_attention.cpp CreateBuffers
#ifdef ENABLE_KUNLUN
  // xbf16 路径：q_nope_buffer 需要容纳 bmm 输出(kv_lora_rank) + rope 预留(qk_rope_head_dim)
  const size_t q_nope_buffer_size = runtime_config.enable_fast_bfp16_attn
      ? max_decode_tokens * head_num_per_atp_ * (kv_lora_rank_ + qk_rope_head_dim_)
      : max_decode_tokens * head_num_per_atp_ * kv_lora_rank_;
#else
  const size_t q_nope_buffer_size = max_decode_tokens * head_num_per_atp_ * kv_lora_rank_;
#endif
```

> **注意**：`q_rope_buffer` 在 xbf16 路径下不再需要（rope 部分在 q_nope_buffer 内），但为保持非 xbf16 路径不变，保留分配。

#### 4.4.2 w_uk_t bmm 调用改造

```cpp
// multihead_latent_attention.cpp Forward 中 decode 段

if (dp_absorb_tokens > 0) {
  if (enable_fast_bfp16_attn_) {
    // xbf16 路径：不 split q，直接 bmm 未 split 的 q
    // q_nope_rope_buffer_tensors[0]: [dp_absorb_tokens, heads, qk_nope+qk_rope] bf16
    // q_nope_tensors[0]: [dp_absorb_tokens, heads, kv_lora_rank+qk_rope] xbf16 (标记为 TYPE_FP16)
    Tensor q_raw = q_nope_rope_buffer_tensors[0].GetView(
        {dp_absorb_tokens, head_num_per_atp_, qk_nope_head_dim_ + qk_rope_head_dim_},
        (dp_total_tokens - dp_absorb_tokens) * head_num_per_atp_ * (qk_nope_head_dim_ + qk_rope_head_dim_));

    // 设置 dtype 触发 Mixed dispatch
    q_raw.dtype = TYPE_BF16;  // 输入 bf16
    q_nope_tensors[0].shape = {dp_absorb_tokens, head_num_per_atp_, kv_lora_rank_ + qk_rope_head_dim_};
    q_nope_tensors[0].dtype = TYPE_FP16;  // 输出 xbf16 标记为 fp16

    STATUS_CHECK_RETURN(attn_w_uk_t_bmm_->Forward(q_raw, q_nope_tensors[0]));
    // bmm 通过 stride 写入：只写 q_nope_tensors[0] 的前 kv_lora_rank 维（xbf16）
    // 后 qk_rope_head_dim 维由 RoPE v2 写入

    // 不需要 q_rope_tensors（rope 在 q_nope_tensors 内）
  } else {
    // 原路径：split q → bmm q_nope
    Tensor q_nope_rope = q_nope_rope_buffer_tensors[0].GetView(...);
    q_buffer_tensors[0].shape = {dp_absorb_tokens * head_num_per_atp_, qk_nope_head_dim_};
    q_rope_tensors[0].shape = {dp_absorb_tokens * head_num_per_atp_, qk_rope_head_dim_};
    std::vector<Tensor> split_output_tensors = {q_buffer_tensors[0], q_rope_tensors[0]};
    split_->Forward(q_nope_rope, split_output_tensors);

    q_buffer_tensors[0].shape = {dp_absorb_tokens, head_num_per_atp_, qk_nope_head_dim_};
    STATUS_CHECK_RETURN(attn_w_uk_t_bmm_->Forward(q_buffer_tensors[0], q_nope_tensors[0]));

    q_rope_tensors[0].shape = {dp_absorb_tokens, head_num_per_atp_ * qk_rope_head_dim_};
    q_nope_tensors[0].shape = {dp_absorb_tokens, head_num_per_atp_ * kv_lora_rank_};
  }
}
```

#### 4.4.3 PagedMlaAttention 调用改造

```cpp
if (dp_decode_tokens > 0) {
  if (enable_fast_bfp16_attn_) {
    // xbf16 路径：传 q_raw（未 split 的 q）和 q_nope_tensors（bmm 输出，含 rope 预留）
    Tensor current_q_raw = q_nope_rope_buffer_tensors[0].GetView(
        {current_tokens, head_num_per_atp_, qk_nope_head_dim_ + qk_rope_head_dim_}, ...);
    Tensor current_q_nope = q_nope_tensors[0].GetView(
        {current_tokens, head_num_per_atp_, kv_lora_rank_ + qk_rope_head_dim_}, ...);
    // q_pe 传 nullptr（不再需要）
    // q_raw 传入供 RoPE v2 读取

    PagedMlaAttentionInputs inputs;
    inputs.q_nope = &current_q_nope;  // bmm 输出（xbf16，含 rope 预留）
    inputs.q_pe = nullptr;            // 不使用
    inputs.q_raw = &current_q_raw;    // 原始 q（bf16，供 RoPE v2 读取）
    // ...

    STATUS_CHECK_RETURN(paged_mla_attention_layers_->Forward(inputs, &current_output_tensors[0]));
    // current_output_tensors[0] 此时是 xbf16（dtype=TYPE_FP16）
  } else {
    // 原路径
    // ...
  }
}
```

#### 4.4.4 w_uv bmm 调用改造

```cpp
if (dp_absorb_tokens > 0) {
  if (enable_fast_bfp16_attn_) {
    // xbf16 路径：attention 输出是 xbf16，w_uv bmm 输入 xbf16 → 输出 bf16
    reduce_buffer_tensors[0].shape = {dp_absorb_tokens, head_num_per_atp_, kv_lora_rank_};
    reduce_buffer_tensors[0].dtype = TYPE_FP16;  // 输入 xbf16 标记为 fp16

    absorb_attn_output_tensors[0].dtype = TYPE_BF16;  // 输出 bf16

    STATUS_CHECK_RETURN(attn_w_uv_bmm_->Forward(reduce_buffer_tensors[0], absorb_attn_output_tensors[0]));
  } else {
    // 原路径
    reduce_buffer_tensors[0].shape = {dp_absorb_tokens, head_num_per_atp_, kv_lora_rank_};
    STATUS_CHECK_RETURN(attn_w_uv_bmm_->Forward(reduce_buffer_tensors[0], absorb_attn_output_tensors[0]));
  }
}
```

#### 4.4.5 attn_output_tensor 的 dtype

PagedMlaAttention 输出是 xbf16（dtype=TYPE_FP16），这个 tensor 就是 `reduce_buffer_tensors` 中的 `attn_output_tensor`。在传给 w_uv bmm 前，需要确保 dtype 被正确设置（TYPE_FP16 表示 xbf16）。

```cpp
// xbf16 路径下 attn_output_tensor 的 dtype 设置
Tensor attn_output_tensor = reduce_buffer_tensors[0].GetView(...);
if (enable_fast_bfp16_attn_) {
  attn_output_tensor.dtype = TYPE_FP16;  // PagedMlaAttention 输出 xbf16
}
```

> **注意**：`PagedMlaAttentionLayer::ForwardTFast` 内部会设置 `output->dtype = TYPE_FP16`，但 `reduce_buffer_tensors[0]` 的 dtype 可能被之前的操作覆盖。需要在 bmm 调用前显式设置。

---

## 五、数据流图（xbf16 decode 路径）

```
                                    xbf16 decode 路径数据流

multihead_latent_attention.cpp:
  q_b_proj → q_nope_rope_buffer [tokens, heads, qk_nope+qk_rope] (bf16)
                      │
                      │ (不 split，直接传给 bmm)
                      ▼
  attn_w_uk_t_bmm_->Forward(q_raw[bf16], q_nope_tensors[xbf16])
    XpuBatchedMatMulInt8Mixed<bfloat16, xbfloat16_t>
      in_stride = qk_nope+qk_rope (stride 读取，跳过 rope)
      out_stride = kv_lora_rank+qk_rope (stride 写入，预留 rope 空间)
                      │
                      ▼
  q_nope_tensors [tokens, heads, kv_lora_rank+qk_rope] (xbf16)
    前 kv_lora_rank: bmm 写入 (xbf16)
    后 qk_rope_head_dim: 未写入（待 RoPE v2）

paged_mla_attention_layer.cpp ForwardTFast:
                      │
  ┌───────────────────┤
  │                   │
  ▼                   ▼
  q_raw (bf16)    k_workspace (bf16)
  [tokens,heads,    [tokens,1,kv_lora+rope]
   qk_nope+qk_rope]    │
  │                   │
  │              Step 2: prepare k (XpuConcat or rmsnorm_split_col)
  │                   │
  ▼                   ▼
  Step 3: XpuDpskDecodeRotaryEmbeddingV2<bfloat16, xbfloat16_t, float, int64_t>
    query_in = q_raw (bf16)           →  query_out = q_nope_tensors[..., kv_lora_rank:] (xbf16)
    key_inplace = k_workspace (bf16)  →  k_workspace (bf16, inplace)
                      │
                      ▼
  q_nope_tensors (xbf16, 完整: bmm + RoPE)
  k_workspace (bf16)
                      │
                      ▼
  Step 4: XpuMlaReshapeCachedKV<bfloat16, xbfloat16_t>
    k_workspace (bf16) → KV cache (xbf16, fused cast+write)
                      │
                      ▼
  Step 5: XpuPagedMlaAttention<xbfloat16_t>
    q = q_nope_tensors (xbf16)
    kv_cache = KV cache (xbf16)
    output = attn_output (xbf16)
                      │
                      ▼
  attn_output [tokens, heads, kv_lora_rank] (xbf16, dtype=TYPE_FP16)

multihead_latent_attention.cpp:
                      │
                      ▼
  attn_w_uv_bmm_->Forward(attn_output[xbf16], absorb_attn_output[bf16])
    XpuBatchedMatMulInt8Mixed<xbfloat16_t, bfloat16>
      in_stride = -1 (紧凑)
      out_stride = -1 (紧凑)
                      │
                      ▼
  absorb_attn_output [tokens, o_proj_k_dim] (bf16)
                      │
                      ▼
  o_proj → output (bf16)
```

---

## 六、开关传递与成员变量

### 6.1 `BatchedMatMulLayer`

```cpp
// batched_matmul_layer.h
class BatchedMatMulLayer : public MatMulBaseLayer {
  // ...
 private:
  bool enable_fast_bfp16_attn_ = false;  // 新增
};

// batched_matmul_layer.cpp Init
Status BatchedMatMulLayer::Init(...) {
  context_ = context;
  rank_ = rank;
  inter_data_type_ = runtime_config.inter_data_type;
#ifdef ENABLE_KUNLUN
  enable_fast_bfp16_attn_ = runtime_config.enable_fast_bfp16_attn;
#endif
  return Status();
}
```

### 6.2 `PagedMlaAttentionLayer`

已继承 `AttentionLayer::enable_fast_bfp16_attn_`（`attention_layer.h:98`），`Init` 中已由 `AttentionLayer::Init` 读取（`attention_layer.cpp:107`）。

### 6.3 `MultiHeadLatentAttention`

```cpp
// multihead_latent_attention.h 新增成员
bool enable_fast_bfp16_attn_ = false;

// multihead_latent_attention.cpp 构造函数
enable_fast_bfp16_attn_ = creation_context.runtime_config.enable_fast_bfp16_attn;
```

---

## 七、q_split 问题确认（用户关注点 multihead_latent_attention.cpp.1）

**用户判断**：w_uk_t bmm 之前不需要 q_split，因为 xsglang `deepseek_v2.py:2517` 的 `if self.use_deep_gemm_bmm:` 分支是没有 split 的。

**核验结论**：✅ **正确**。

xsglang `deepseek_v2.py:2517-2520`：
```python
if self.use_deep_gemm_bmm:
    torch.ops.sgl_kernel.mla_int8_bmm(
        q.contiguous(), self.w_kc, self.w_scale_k, q_input
    )
```

- `q` 是未 split 的 `[q_len, num_heads, qk_nope_head_dim + qk_rope_head_dim]`
- `mla_int8_bmm` 通过 `quant2d_with_scale_transpose` 的 `ldn = k + d` 参数 stride 读取（跳过 rope 部分）
- `q_input` 是 `[q_len, num_heads, kv_lora_rank + qk_rope_head_dim]`，bmm 只写前 `kv_lora_rank`，后 `qk_rope_head_dim` 由 RoPE v2 写入

**else 分支**（`deepseek_v2.py:2521-2528`）才有 split：
```python
else:
    q_nope, q_pe = q.split([qk_nope_head_dim, qk_rope_head_dim], dim=-1)
    q_input[..., :kv_lora_rank] = klx_t_fc_t(q_nope, w_kc)
    q_input[..., kv_lora_rank:] = q_pe
```

这说明 `mla_int8_bmm`（对应 `XpuBatchedMatMulInt8` / `XpuBatchedMatMulInt8Mixed`）这个 kernel **本身支持 stride 读取和写入**，不需要 split。

**Ksana 适配**：通过新增 `in_stride` / `out_stride` 参数（§4.1），`XpuBatchedMatMulInt8Mixed` 即可支持未 split 的 q 输入和含 rope 预留的输出。

**`XpuMlaReshapeCachedKV` 接收的也是未 split 的 q**：确认。`speculative_multi_latent_attention` 的 `q` 参数是 `[batch, num_heads, kv_lora_rank + qk_rope_head_dim]`（完整 q_input），不是 split 的。

---

## 八、bmm 类型确认

### 8.1 w_uk_t bmm（用户关注点 multihead_latent_attention.cpp.2）

- **输入**：`q_nope_rope`（未 split 的 q，bf16）
- **输出**：`q_nope_tensors`（含 rope 预留，xbf16）
- **Kernel**：`XpuBatchedMatMulInt8Mixed<bfloat16, xbfloat16_t>`
- **stride**：`in_stride = qk_nope + qk_rope`，`out_stride = kv_lora_rank + qk_rope`

### 8.2 w_uv bmm（用户关注点 multihead_latent_attention.cpp.2）

- **输入**：`attn_output`（attention 输出，xbf16）
- **输出**：`absorb_attn_output`（bf16）
- **Kernel**：`XpuBatchedMatMulInt8Mixed<xbfloat16_t, bfloat16>`
- **stride**：`in_stride = -1`（紧凑），`out_stride = -1`（紧凑）

---

## 九、风险与待办

### 9.1 风险

1. **`XpuDpskDecodeRotaryEmbeddingV2` 的 `query_in` 布局**：RoPE v2 需要读取原始 q 的 rope 部分（`q[..., qk_nope:]`），但 `query_out` 写入的是 `q_nope_tensors[..., kv_lora_rank:]`。两者的 nope 维度不同（q 是 `qk_nope_head_dim`，q_nope_tensors 是 `kv_lora_rank`）。需确认 RoPE v2 的 `nope_dim` 参数语义：
   - xsglang `dpsk_decode_rotary_embedding_v2.cc:93`：`nope_dim = query_in.size(2) - rope_dim`（即 `qk_nope_head_dim`）
   - `kv_lora_rank` 是 key 的 nope 维度（`key_inplace.size(2) - rope_dim`）
   - **结论**：RoPE v2 的 `nope_dim` 和 `kv_lora_rank` 是分别针对 query 和 key 的，query 的 nope 是 `qk_nope_head_dim`（原始 q 的 nope 维度），key 的 nope 是 `kv_lora_rank`（bmm 后的维度）。这与现有 wrapper 签名一致。

2. **`PagedMlaAttentionInputs` 新增 `q_raw` 字段**：需要修改 `paged_mla_attention_layer.h` 的结构体定义。非 xbf16 路径设为 nullptr，不影响其他后端。

3. **`output.dtype` 覆盖问题**（风险4，延续 `1-change-plan.md`）：`BatchedMatMulLayer::ForwardMixed` 中不能执行 `output.dtype = a.dtype`，需跳过。

4. **`q_nope_buffer` 扩容影响**：非 xbf16 路径的 `q_nope_buffer` size 不变（`kv_lora_rank`），xbf16 路径扩容到 `kv_lora_rank + qk_rope_head_dim`。需在 `CreateBuffers` 中根据 `enable_fast_bfp16_attn` 判断。

5. **`q_rope_buffer` 在 xbf16 路径下未使用**：保留分配（非 xbf16 路径需要），但 xbf16 路径下 `q_rope_tensors` 不被读写。需确保 `CREATE_BUFFER_SCOPE` 不会因为 shape 不匹配报错。

### 9.2 待办

- [ ] 确认 `quant2d_with_scale_transpose` 的 `ldn` 参数语义（是否为输入的 leading dim）
- [ ] 确认 `XpuDpskDecodeRotaryEmbeddingV2` 对 `query_out` 的写入范围（只写 rope 部分，不碰 nope 部分）
- [ ] 容器内编译验证：xbf16 路径链接是否齐全
- [ ] 数值验证：xbf16 decode 输出 vs bf16 基线

---

## 十、文件改动清单

| 文件 | 改动类型 | 内容 |
|---|---|---|
| `csrc/kernels/kunlun/batched_matmul_wrapper.h` | 修改 | `XpuBatchedMatMulInt8` / `XpuBatchedMatMulInt8Mixed` 新增 `in_stride` / `out_stride` 参数 |
| `csrc/kernels/kunlun/batched_matmul_wrapper.cpp` | 修改 | 实现 stride 写入（D tensor stride 改为 `{out_stride, batch*out_stride, 1}`）+ `quant2d_with_scale_transpose` 的 `ldn` 传入 + `do_copy_2d` 逻辑（非 Mixed） |
| `csrc/layers/batched_matmul_layer.h` | 修改 | 新增 `enable_fast_bfp16_attn_` 成员 + `ForwardMixed` 模板方法声明 |
| `csrc/layers/kunlun/batched_matmul_layer.cpp` | 修改 | `Init` 读取开关 + `Forward` 入口 dispatch + `ForwardMixed` 实现（stride 传递 + dtype 不覆盖） |
| `csrc/layers/paged_mla_attention_layer.h` | 修改 | `PagedMlaAttentionInputs` 新增 `q_raw` 字段 |
| `csrc/layers/kunlun/paged_mla_attention_layer.cpp` | 修改 | `ForwardT` 入口 `if (enable_fast_bfp16_attn_)` 分支 → `ForwardTFast`：移除 Step 1 concat + RoPE v2 + KV cache cast + xbf16 attention |
| `csrc/modules/attention/multihead_latent_attention.h` | 修改 | 新增 `enable_fast_bfp16_attn_` 成员 |
| `csrc/modules/attention/multihead_latent_attention.cpp` | 修改 | 构造函数读取开关 + `CreateBuffers` q_nope_buffer 扩容 + decode bmm 编排（不 split + dtype 设置 + q_raw 传入） |

---

## 十一、测试要点

- T01：开关关闭时，decode 路径输出与基线一致（bf16，误差 ≤ 1e-3）
- T02：开关开启时，decode 路径输出 xbf16 传给 w_uv bmm，最终 o_proj 输出 bf16（误差 < 1e-2）
- T03：`XpuBatchedMatMulInt8Mixed` stride 写入：bmm 只写前 `kv_lora_rank` 维，后 `qk_rope_head_dim` 维不被覆盖
- T04：`XpuDpskDecodeRotaryEmbeddingV2`：query out-of-place bf16→xbf16，只写 rope 部分；key inplace bf16→bf16
- T05：`XpuMlaReshapeCachedKV<bfloat16, xbfloat16_t>`：fused cast+write，KV cache 存 xbf16
- T06：`XpuPagedMlaAttention<xbfloat16_t>`：q/kv_cache xbf16 → output xbf16
- T07：q_nope_buffer 扩容后，非 xbf16 路径不受影响（buffer size 由开关决定）
- T08：编译检查——`ForwardMixed` 显式实例化齐全
