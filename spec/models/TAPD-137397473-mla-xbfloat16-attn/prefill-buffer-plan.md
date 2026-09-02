# Phase D Buffer 重规划方案

> 本文档详细描述 xbf16 cast 引入后，`flash_mla_attention_layer.cpp` prefill 路径的 buffer 重新规划。
> 被 `1-change-plan.md` Phase D 改动点 2 引用。

## A. 背景与动机

### A.1 原始 buffer 布局（bf16-only）

```
flash_mla_attention.cpp (Step 0):
  kv_b_proj_combined_ → output_tensors (hidden_buffer_0)   [no prefix]
  kv_b_proj_combined_ → k_buffer (hidden_buffer_1)         [with prefix]

flash_mla_attention_layer.cpp (Step 1, RoPE):
  kv_ptr → k_workspace (new_k), v_workspace (new_v)
    no prefix:  kv=hidden_buffer_0, new_k=hidden_buffer_1
    with prefix: kv=hidden_buffer_1, new_k=hidden_buffer_0

Step 2.5 (no prefix, attention):
  q × (new_k=hidden_buffer_1, new_v=reduce_buffer) → output (hidden_buffer_0)

ForwardMlaChunk (with prefix):
  Phase 7: o_new → hidden_buffer_1 (k_buffer, kv input freed)
  Phase 8: o_prefix → hidden_buffer_1 (after o_new)
  Phase 10: merge o_new+o_prefix (hidden_buffer_1) → hidden_buffer_0
```

### A.2 xbf16 cast 带来的新需求

Change plan Phase D 要求在 attention 前对 q/k/v 做 bf16→xbf16 cast，在 attention 后对 output 做 xbf16→bf16 cast。这导致：

1. **q/k/v cast 需要 out-of-place buffer**（`XpuBf16ToXbf16` 不支持 inplace）
2. **attention output 需要 out-of-place buffer**（cast 回 bf16 前的 xbf16 中间结果）
3. **prefix 路径的 o_new/o_prefix 原本放在 hidden_buffer_1**，现在 attention 输出是 xbf16，cast 回 bf16 又需要额外 buffer

### A.3 设计目标

- 消除 `flash_mla_attention.cpp` 中 prefix/no-prefix 的 `kv_b_proj_combined_` 输出分支差异
- 在 `layer_workspace` 中统一管理 xbf16 attention 的中间 buffer
- 链式 cast 复用 buffer，最小化额外显存开销

## B. 统一后的 Buffer 布局

### B.1 统一 Step 0 / Step 1 buffer 赋值

**改动文件**: `csrc/modules/basic/flash_mla_attention.cpp`

删除 prefix/no-prefix 分支，`kv_b_proj_combined_` 统一输出到 `output_tensors`（hidden_buffer_0）：

```cpp
// flash_mla_attention.cpp — 修改前 (line 154-160)
if (dp_total_prefix_tokens > 0) {
  k_buffer[0].shape = {k_buffer[0].shape[0], kv_b_proj_output_dim_};
  STATUS_CHECK_RETURN(kv_b_proj_combined_->Forward(kv_buffer_tensor, k_buffer));
} else {
  output_tensors[0].shape = {output_tensors[0].shape[0], kv_b_proj_output_dim_};
  STATUS_CHECK_RETURN(kv_b_proj_combined_->Forward(kv_buffer_tensor, output_tensors));
}

// flash_mla_attention.cpp — 修改后
output_tensors[0].shape = {output_tensors[0].shape[0], kv_b_proj_output_dim_};
STATUS_CHECK_RETURN(kv_b_proj_combined_->Forward(kv_buffer_tensor, output_tensors));
```

**改动文件**: `csrc/layers/kunlun/flash_mla_attention_layer.cpp`

删除 line 188 的 `if (total_prefix_tokens > 0)` 分支，统一所有路径：

```cpp
// flash_mla_attention_layer.cpp — 修改前 (line 186-194)
T* kv_ptr;
T* k_workspace;
if (total_prefix_tokens > 0) {
  kv_ptr = k_buffer.GetPtr<T>();      // hidden_buffer_1
  k_workspace = output->GetPtr<T>();  // hidden_buffer_0
} else {
  kv_ptr = output->GetPtr<T>();        // hidden_buffer_0
  k_workspace = k_buffer.GetPtr<T>();  // hidden_buffer_1
}

// flash_mla_attention_layer.cpp — 修改后
T* kv_ptr = output->GetPtr<T>();        // hidden_buffer_0 (kv_b_proj_combined output)
T* k_workspace = k_buffer.GetPtr<T>();  // hidden_buffer_1 (new_k)
```

### B.2 统一后的 buffer 归属

| Buffer | 内容 | 生命周期 |
|--------|------|----------|
| `hidden_buffer_0` (output) | kv_b_proj_combined 输出 (bf16) → 最终 merge 输出 (bf16) | Step0 → Phase10 |
| `hidden_buffer_1` (k_buffer) | new_k (bf16) → cast 后为 q_xbf16 → cast 回的 o_new/o_prefix (bf16) | Step1 → Phase10 |
| `reduce_buffer` (v_buffer) | new_v (bf16) → cast 后为 k_xbf16 | Step1 → Phase7 |
| `q_nope_rope_tensor` (独立) | q (bf16) | Step1 input |
| `latent_cache` / `k_rope_buffer` (独立) | k_rope + LSE storage | Step1 → Phase9 |
| `layer_workspace` | prefix_kv_* (Phase 3-6) + qkvo_xbf16 + o_new/o_prefix_xbf16 | 全程 |

### B.3 layer_workspace 新增区域

**改动文件**: `csrc/layers/kunlun/flash_mla_attention_layer.cpp` — `GetWorkspaceSize()`

```cpp
// 修改前
size_t FlashMlaAttentionLayer::GetWorkspaceSize() {
  size_t elem_size = GetTypeSize(inter_data_type_);
  size_t per_token = (kv_lora_rank_ + qk_rope_head_dim_ +
                      num_heads_ * (qk_nope_head_dim_ + v_head_dim_ +
                                    qk_nope_head_dim_ + qk_rope_head_dim_ +
                                    v_head_dim_)) * elem_size;
  return max_chunked_kv_tokens_ * per_token;
}

// 修改后
size_t FlashMlaAttentionLayer::GetWorkspaceSize() {
  size_t elem_size = GetTypeSize(inter_data_type_);

  // --- Region A: prefix-related (Phase 3-6), sized by max_chunked_kv_tokens_ ---
  size_t per_prefix_token = (kv_lora_rank_ + qk_rope_head_dim_ +
                              num_heads_ * (qk_nope_head_dim_ + v_head_dim_ +
                                            qk_nope_head_dim_ + qk_rope_head_dim_ +
                                            v_head_dim_)) * elem_size;
  size_t prefix_region = max_chunked_kv_tokens_ * per_prefix_token;

  // --- Region B: qkvo_xbf16 + attention_output, sized by max_step_token_num_ ---
  // Layout (per Q token):
  //   [o_new_xbf16]     H * v_head_dim     — Phase 7/Step2.5 attention output (xbf16)
  //   [v_cast_xbf16]    H * v_head_dim     — Phase 7 v input (xbf16), reused as o_prefix in Phase 8
  //
  // v_cast 和 o_prefix 复用同一区域：
  //   Phase 7: 后半区域存放 v_xbf16 (cast 目标)
  //   Phase 8: v_xbf16 已消费，后半区域被 o_prefix_xbf16 覆盖
  //   Phase 10: o_new (前半) + o_prefix (后半) 同时被读取做 merge
  //
  // 注意: o_prefix 在 Phase 8 写入后半时, Phase 7 的 v_xbf16 已经不需要了 ✓
  size_t per_q_token = num_heads_ * v_head_dim_ * 2 * elem_size;  // o_new + v_cast/o_prefix
  size_t qkvo_region = max_step_token_num_ * per_q_token;

  return prefix_region + qkvo_region;
}
```

### B.4 layer_workspace 内存布局总览

```
layer_workspace
├── [0, prefix_region)
│   ├── prefix_kv_c        [T_p_ch * kv_lora_rank]
│   ├── prefix_k_pe        [T_p_ch * qk_rope]
│   ├── prefix_kv_proj     [T_p_ch * H * (qk_nope + v_head)]
│   ├── prefix_k           [T_p_ch * H * qk_head_dim]
│   └── prefix_v           [T_p_ch * H * v_head_dim]
│
└── [prefix_region, prefix_region + qkvo_region)   ← 新增
    ├── o_new_xbf16        [T_q * H * v_head]       — Phase 7 / Step2.5 attention 输出
    └── v_cast_xbf16       [T_q * H * v_head]       — Phase 7 v 输入 → Phase 8 被覆盖为 o_prefix
        (o_prefix 紧跟 o_new 实际数据打包, 按 total_q 而非 max_step 半区边界, 使 o_new‖o_prefix
         连续, 便于 output cast 融合为一次; region 仍按 2*max_step 预留最坏情况)
```

## C. 链式 Cast 详细流程

> **实现更新（2026-08-24）**：output 的 xbf16→bf16 cast 由原方案的 **两次**（④ o_new / ⑤ o_prefix）
> **融合为一次**。前提是把 `o_prefix` 紧跟 `o_new` 的实际数据打包（`o_prefix_ws = o_new_ws +
> total_q*H*v_head`，而非落在 `max_step` 半区边界）——这样 `o_new‖o_prefix` 源连续、目标
> `hidden_buffer_1` 前半+后半也连续，单次 `XpuXbf16ToBf16(2*total_q*H*v_head)` 即可完成。Region B
> 仍按 `2*max_step` 预留最坏情况（`2*total_q ≤ 2*max_step`），容量不变。下文 C.1/D.2/D.4/G.3 已反映
> 该融合；本节其余的链式覆盖时序（v→ws后半, k→reduce, q→hb1）保持不变。

### C.1 Cast 时序图

```
Step 1 (RoPE, bf16):
  kv_ptr(hidden_buffer_0) → k_workspace(hidden_buffer_1), v_workspace(reduce_buffer)
  q_ptr(独立buffer) → q_ptr(原地, RoPE 对 q 是 inplace 或同 buffer)

Step 2 (KV cache write, bf16):
  latent_cache(独立) → paged cache(独立)

── xbf16 cast 链 (bf16 → xbf16, out-of-place) ──
  ① cast v:  reduce_buffer(new_v, bf16) → layer_ws后半(v_xbf16)
  ② cast k:  hidden_buffer_1(new_k, bf16) → reduce_buffer(k_xbf16)    // k 覆盖 v 原位置
  ③ cast q:  q_ptr(q, bf16) → hidden_buffer_1(q_xbf16)                // q 覆盖 k 原位置

  验证链式依赖:
    ① output(layer_ws后半) 不被 ②③ 的 input 使用 ✓
    ② output(reduce_buffer) 是 ③ 之后的 Phase7 k 输入 ✓
       ② 的 input(hidden_buffer_1) 是 ③ 的 output ✓ — 但 ② 先执行, ③ 后执行, 不冲突 ✓
    ③ output(hidden_buffer_1) 是 Phase7 q 输入 ✓

── Attention (xbf16) ──
  Phase 7 / Step2.5:
    q = hidden_buffer_1 (q_xbf16)
    k = reduce_buffer   (k_xbf16)
    v = layer_ws后半    (v_xbf16)
    o → layer_ws前半    (o_new_xbf16)

  Phase 8 (prefix only):
    q = hidden_buffer_1 (同 Phase 7, 不需要重新 cast)
    k = layer_ws prefix_k (独立, 本来就是 xbf16)
    v = layer_ws prefix_v (独立, 本来就是 xbf16)
    o → layer_ws后半    (o_prefix_xbf16, 覆盖 v_xbf16)  ✓ v_xbf16 已消费

── xbf16 → bf16 cast (attention output) — 融合为一次 ──
  ④ cast o_new‖o_prefix: layer_ws(o_new_xbf16 ‖ o_prefix_xbf16, 连续) → hidden_buffer_1(o_new_bf16 前半 + o_prefix_bf16 后半)
     o_prefix_xbf16 紧跟在 o_new_xbf16 实际数据之后 (按 total_q 打包, 而非 max_step 半区边界),
     因此源 [2 * total_q * H * v_head] 连续、目标 hidden_buffer_1 也连续 → 单次 XpuXbf16ToBf16 完成
     (取代原方案的 ④⑤ 两次 cast)。

  注意: ④ 执行时, hidden_buffer_1 的 q_xbf16 已不需要 (self-attn / cross-attn 已完成) ✓

── Merge (bf16) ──
  Phase 10:
    o_new(hidden_buffer_1前半) + o_prefix(hidden_buffer_1后半) → hidden_buffer_0 (最终输出)
```

### C.2 无 Prefix 路径的 Cast

无 prefix 路径（Step 2.5）同样需要 cast。其 buffer 安排：

```
Step 2.5 (no prefix, xbf16):
  ① cast v:  reduce_buffer → layer_ws后半
  ② cast k:  hidden_buffer_1 → reduce_buffer
  ③ cast q:  q_ptr → hidden_buffer_1

  Attention (xbf16):
    q=hidden_buffer_1, k=reduce_buffer, v=layer_ws后半
    o → layer_ws前半

  ④ cast o: layer_ws前半(o_xbf16) → hidden_buffer_0 (output, bf16)
     — 无 prefix 无 merge, attention 输出直接 cast 回 hidden_buffer_0

  注意: 无 prefix 路径不需要后半区域 (无 o_prefix),
        但 ① 中 v_cast 仍使用后半, ④ 只用前半。
```

## D. 代码改动详述

### D.1 `flash_mla_attention_layer.cpp` — `ForwardT`

```cpp
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status FlashMlaAttentionLayer::ForwardT(const FlashMlaAttentionInputs& inputs, Tensor* output) {
  using T = SCALAR_T;

  // ... (现有 tensor 引用代码不变) ...

  // ── Step 1 buffer assignment — 统一所有路径 ─────────────────────────
  T* q_ptr = q_nope_rope_tensor.GetPtr<T>();
  T* latent_cache_ptr = k_rope_buffer.GetPtr<T>();
  int64_t* positions = rotary_embedding_pos.GetPtr<int64_t>();
  T* v_workspace = v_buffer.GetPtr<T>();  // reduce_buffer: new_v (always)

  // 统一: kv_ptr = hidden_buffer_0, k_workspace = hidden_buffer_1
  T* kv_ptr = output->GetPtr<T>();        // hidden_buffer_0
  T* k_workspace = k_buffer.GetPtr<T>();  // hidden_buffer_1

  // ── layer_workspace 指针 ──────────────────────────────────────────
  T* ws = workspace_buffer_->GetPtr<T>();
  // Region A: prefix-related (Phase 3-6), sized by max_chunked_kv_tokens_
  T* prefix_ws = ws;
  // Region B: qkvo + attention output, sized by max_step_token_num_
  size_t attn_out_elems = max_step_token_num_ * num_heads_ * v_head_dim_;
  T* o_new_ws = ws + prefix_ws_size_;       // 前半: o_new (xbf16)
  T* v_cast_ws = o_new_ws + attn_out_elems; // 后半: v_cast → o_prefix (xbf16)

  // ── Step 1: RoPE (bf16) ─────────────────────────────────────────────
  // 不变: kv_ptr → k_workspace, v_workspace
  ret = XpuDpskPrefillRotaryEmbedding<T, float, int64_t>(...);

  // ── Step 2: KV cache write (bf16) ───────────────────────────────────
  // 不变: latent_cache_ptr → paged cache
  ret = XpuMlaReshapeCachedKV<T>(xctx, latent_cache_ptr, ...);

  // ── xbf16 cast 链 (bf16 → xbf16) ────────────────────────────────────
  // 仅当 enable_fast_bfp16_attn_ 时执行
  T* q_xbf16 = nullptr;
  T* k_xbf16 = nullptr;
  T* v_xbf16 = nullptr;

  if (enable_fast_bfp16_attn_) {
    using XT = xbfloat16_t;  // = uint16_t, layout-compatible with bf16

    // ① cast v: reduce_buffer → layer_ws后半
    //    input bf16: v_workspace, total_q_tokens * H * v_head
    //    output xbf16: v_cast_ws
    ret = XpuBf16ToXbf16(xctx, v_workspace, v_cast_ws,
                         total_q_tokens * num_heads_ * v_head_dim_);
    // ② cast k: hidden_buffer_1 → reduce_buffer (覆盖 v 原位置)
    ret = XpuBf16ToXbf16(xctx, k_workspace, v_workspace,
                         total_q_tokens * num_heads_ * qk_head_dim);
    // ③ cast q: q_ptr → hidden_buffer_1 (覆盖 k 原位置)
    ret = XpuBf16ToXbf16(xctx, q_ptr, k_workspace,
                         total_q_tokens * num_heads_ * qk_head_dim);

    q_xbf16 = k_workspace;   // hidden_buffer_1, now holds q_xbf16
    k_xbf16 = v_workspace;   // reduce_buffer,  now holds k_xbf16
    v_xbf16 = v_cast_ws;     // layer_ws后半,   holds v_xbf16
  }

  // ── No prefix path (Step 2.5) ──────────────────────────────────────
  if (total_prefix_tokens == 0) {
    if (enable_fast_bfp16_attn_) {
      // xbf16 attention: q/k/v are xbf16, output to layer_ws前半
      ret = XpuFlashMlaAttention<xbfloat16_t>(
          xctx, q_xbf16, k_xbf16, v_xbf16, o_new_ws, ...);
      // cast output back: layer_ws前半(xbf16) → hidden_buffer_0 (bf16)
      ret = XpuXbf16ToBf16(xctx, o_new_ws, output->GetPtr<T>(),
                           total_q_tokens * num_heads_ * v_head_dim_);
    } else {
      // 原始 bf16 路径 (不变)
      ret = XpuFlashMlaAttention<T>(
          xctx, q_ptr, k_workspace, v_workspace, output->GetPtr<T>(), ...);
    }
  } else {
    // ── Prefix cache path: chunked processing ───────────────────────
    // ForwardMlaChunk 需接收 xbf16 指针和 layer_ws offset
    if (enable_fast_bfp16_attn_) {
      // 传 xbf16 指针 + layer_ws 区域
      for (size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        STATUS_CHECK_RETURN(ForwardMlaChunk<xbfloat16_t, ...>(
            inputs, chunk_start, chunk_end, ...,
            q_xbf16, k_xbf16, v_xbf16,         // xbf16 q/k/v
            o_new_ws, v_cast_ws,               // layer_ws o_new / v_cast→o_prefix
            ...));
      }
    } else {
      // 原始 bf16 路径 (不变, 但 kv_ptr/k_workspace 统一后指向变了)
      for (size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        STATUS_CHECK_RETURN(ForwardMlaChunk<T, ...>(
            inputs, chunk_start, chunk_end, ...,
            q_ptr, latent_cache_ptr, k_workspace, v_workspace,
            output->GetPtr<T>(), ...));
      }
    }
  }

  output->shape = {static_cast<size_t>(total_q_tokens), static_cast<size_t>(num_heads_ * v_head_dim_)};
  return Status();
}
```

### D.2 `flash_mla_attention_layer.cpp` — `ForwardMlaChunk` (xbf16 路径)

```cpp
template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
Status ForwardMlaChunk(const FlashMlaAttentionInputs& inputs,
                      int chunk_start, int chunk_end, ...,
                      // xbf16 特有参数 (bf16 路径传 nullptr):
                      SCALAR_T* q_xbf16,        // hidden_buffer_1 (q_xbf16)
                      SCALAR_T* k_xbf16,        // reduce_buffer   (k_xbf16)
                      SCALAR_T* v_xbf16_base,   // layer_ws后半    (v_xbf16)
                      SCALAR_T* o_new_ws,        // layer_ws前半    (o_new output)
                      ...) {
  using T = SCALAR_T;

  // ── Chunk-local offsets ─────────────────────────────────────────────
  const size_t chunk_q_tokens_offset = ...;
  const size_t chunk_q_tokens = ...;
  const size_t chunk_prefix_tokens = ...;

  const int64_t qk_head_dim = qk_nope_head_dim_ + qk_rope_head_dim_;

  // ── Chunk-local xbf16 q/k/v pointers ───────────────────────────────
  T* chunk_q_xbf16 = q_xbf16 + chunk_q_tokens_offset * num_heads_ * qk_head_dim;
  T* chunk_k_xbf16 = k_xbf16 + chunk_q_tokens_offset * num_heads_ * qk_head_dim;
  T* chunk_v_xbf16 = v_xbf16_base + chunk_q_tokens_offset * num_heads_ * v_head_dim_;

  // ── Chunk-local layer_ws pointers ───────────────────────────────────
  T* chunk_o_new = o_new_ws + chunk_q_tokens_offset * num_heads_ * v_head_dim_;
  T* chunk_o_prefix = chunk_o_new + chunk_q_tokens * num_heads_ * v_head_dim_;
  //   Phase 8: o_prefix 覆盖 v_xbf16 后半区域
  //   (v_xbf16 在 Phase 7 已消费, 可安全覆盖)

  // ── layer_workspace prefix region (Phase 3-6, 同原逻辑) ─────────────
  T* prefix_ws = ws;  // prefix_ws_base (Region A 起点)
  T* prefix_kv_c = prefix_ws;
  T* prefix_k_pe = prefix_ws + chunk_prefix_tokens * kv_lora_rank_;
  T* prefix_kv_proj = prefix_ws + chunk_prefix_tokens * (kv_lora_rank_ + qk_rope_head_dim_);
  T* prefix_k = prefix_ws + chunk_prefix_tokens * (kv_lora_rank_ + qk_rope_head_dim_ + num_heads_ * (qk_nope_head_dim_ + v_head_dim_));
  T* prefix_v = prefix_k + chunk_prefix_tokens * num_heads_ * qk_head_dim;

  // ── Phase 3-6: Gather / kv_b_proj / Split / k_pe expand ────────────
  // 同原逻辑, 但模板参数为 xbfloat16_t

  // ── Phase 7: Self-attention with LSE (xbf16) ────────────────────────
  // Input:  chunk_q_xbf16, chunk_k_xbf16, chunk_v_xbf16
  // Output: chunk_o_new → layer_ws前半
  //         lse_new → latent_cache (float, chunk-local offset)
  float* lse_new = reinterpret_cast<float*>(latent_cache_ptr) + chunk_q_tokens_offset * num_heads_;

  ret = XpuFlashMlaAttentionWithLse<xbfloat16_t, int32_t>(
      xctx, chunk_q_xbf16, chunk_k_xbf16, chunk_v_xbf16, chunk_o_new, lse_new,
      /*unpadded_lse=*/true, ...);

  // ── Phase 8: Cross-attention with LSE (xbf16) ──────────────────────
  // Input:  chunk_q_xbf16 (同 Phase 7, 不需重新 cast)
  //         prefix_k, prefix_v (layer_ws prefix region, 本来就是 xbf16)
  // Output: chunk_o_prefix → layer_ws后半 (覆盖 chunk_v_xbf16)
  //         lse_prefix → latent_cache (after lse_new)
  float* lse_prefix = lse_new + chunk_q_tokens * num_heads_;

  ret = XpuFlashMlaAttentionWithLse<xbfloat16_t, int32_t>(
      xctx, chunk_q_xbf16, prefix_k, prefix_v, chunk_o_prefix, lse_prefix,
      /*unpadded_lse=*/true, ...);

  // ── Phase 9: Permute LSE (同原逻辑, float 操作) ────────────────────

  // ── xbf16 → bf16 cast (attention output) — 融合为一次 ──────────────
  // o_prefix 紧跟 o_new 打包 (o_prefix_ws = o_new_ws + T_q*H*v_head), 因此 o_new‖o_prefix 连续,
  // 一次 cast 即可写入 hidden_buffer_1 前半(o_new_bf16) + 后半(o_prefix_bf16):
  //   cast o_new‖o_prefix: layer_ws(连续) → hidden_buffer_1(连续)
  //
  // 此时 hidden_buffer_1 的 q_xbf16 已不需要 (self-attn / cross-attn 已完成) ✓
  T* o_new_bf16 = k_buffer.GetPtr<T>() + chunk_q_tokens_offset * num_heads_ * v_head_dim_;
  T* o_prefix_bf16 = o_new_bf16 + chunk_q_tokens * num_heads_ * v_head_dim_;

  ret = XpuXbf16ToBf16(xctx, chunk_o_new, o_new_bf16,
                       2 * chunk_q_tokens * num_heads_ * v_head_dim_);

  // ── Phase 10: Merge (bf16, 同原逻辑) ───────────────────────────────
  // Input:  o_new_bf16 (hidden_buffer_1前半), o_prefix_bf16 (hidden_buffer_1后半)
  // Output: hidden_buffer_0 (chunk_output)
  T* chunk_output = output_ptr + chunk_q_tokens_offset * num_heads_ * v_head_dim_;
  ret = XpuAttentionMergeState<T>(xctx, o_new_bf16, lse_new_T,
                                  o_prefix_bf16, lse_prefix_T, chunk_output, ...);

  return Status();
}
```

### D.3 `flash_mla_attention.cpp` — 统一 `kv_b_proj_combined_` 输出

```cpp
// 修改前 (line 140-163):
#ifdef ENABLE_KUNLUN
    const size_t dp_total_prefix_tokens = attn_ctx.forward_shape.shape[11];
    if (dp_total_prefix_tokens > 0) {
      k_buffer[0].shape = {k_buffer[0].shape[0], kv_b_proj_output_dim_};
      STATUS_CHECK_RETURN(kv_b_proj_combined_->Forward(kv_buffer_tensor, k_buffer));
    } else {
      output_tensors[0].shape = {output_tensors[0].shape[0], kv_b_proj_output_dim_};
      STATUS_CHECK_RETURN(kv_b_proj_combined_->Forward(kv_buffer_tensor, output_tensors));
    }
#else
    const size_t dp_total_prefix_tokens = attn_ctx.forward_shape.shape[11];
#endif

// 修改后:
#ifdef ENABLE_KUNLUN
    const size_t dp_total_prefix_tokens = attn_ctx.forward_shape.shape[11];
    // 统一: kv_b_proj_combined_ 始终输出到 output_tensors (hidden_buffer_0)
    output_tensors[0].shape = {output_tensors[0].shape[0], kv_b_proj_output_dim_};
    STATUS_CHECK_RETURN(kv_b_proj_combined_->Forward(kv_buffer_tensor, output_tensors));
#else
    const size_t dp_total_prefix_tokens = attn_ctx.forward_shape.shape[11];
#endif
```

### D.4 文件头注释更新

`flash_mla_attention_layer.cpp` 文件头 (line 24-100) 的 Buffer Layout Overview 需要更新，反映统一后的布局：

```cpp
// ════════════════════════════════════════════════════════════════════════════
// Buffer Layout Overview (unified, xbf16-ready)
// ════════════════════════════════════════════════════════════════════════════
//
// Step 0 (flash_mla_attention.cpp):
//   kv_b_proj_combined_ → output (hidden_buffer_0)  [ALL paths, unified]
//
// Step 1 (ForwardT, RoPE, bf16):
//   Input:  kv (hidden_buffer_0), q_ptr (independent), latent_cache (independent)
//   Output: new_k → hidden_buffer_1, new_v → reduce_buffer
//   Constraint: kv input (hidden_buffer_0) ≠ k/v output (hidden_buffer_1/reduce_buffer) ✓
//
// [xbf16 cast chain] (if enable_fast_bfp16_attn_):
//   ① cast v: reduce_buffer → layer_ws[后半] (v_xbf16)
//   ② cast k: hidden_buffer_1 → reduce_buffer (k_xbf16, overwrites v bf16)
//   ③ cast q: q_ptr → hidden_buffer_1 (q_xbf16, overwrites k bf16)
//
// No prefix path (Step 2.5):
//   bf16:  q × (k=hidden_buffer_1, v=reduce_buffer) → output (hidden_buffer_0)
//   xbf16: q × (k=reduce_buffer, v=layer_ws后半) → layer_ws前半 → cast → output (hidden_buffer_0)
//
// Prefix path (ForwardMlaChunk, per chunk):
//   Phase 7 (self-attn, xbf16):
//     q=hidden_buffer_1, k=reduce_buffer, v=layer_ws后半
//     o_new → layer_ws前半
//   Phase 8 (cross-attn, xbf16):
//     q=hidden_buffer_1 (same), prefix_k/v=layer_ws prefix region
//     o_prefix → layer_ws后半 (overwrites v_xbf16) ✓
//   [cast back to bf16] — 融合为一次:
//     o_prefix 紧跟 o_new 打包 → o_new‖o_prefix 连续 → 单次 cast → hidden_buffer_1 前半+后半
//   Phase 10 (merge, bf16):
//     o_new + o_prefix (hidden_buffer_1) → hidden_buffer_0 (output)
// ════════════════════════════════════════════════════════════════════════════
```

## E. 约束验证汇总

| 约束 | 条件 | 验证 |
|------|------|------|
| Step1: kv input ≠ k/v output | hidden_buffer_0 ≠ hidden_buffer_1/reduce_buffer | ✅ |
| Cast ①: v output 不被 ②③ input 使用 | layer_ws后半 ≠ reduce_buffer/hidden_buffer_1 | ✅ |
| Cast ②: k output = ③ 之后的 k input | reduce_buffer 是 Phase7 k | ✅ |
| Cast ③: q output = Phase7 q input | hidden_buffer_1 是 Phase7 q | ✅ |
| Phase7: q/k/v input ≠ o_new output | hidden_buffer_1/reduce_buffer/layer_ws后半 ≠ layer_ws前半 | ✅ |
| Phase8: q/prefix_k/prefix_v input ≠ o_prefix output | hidden_buffer_1/prefix_ws ≠ layer_ws后半 | ✅ |
| Phase8: o_prefix 覆盖 v_xbf16 | v_xbf16 在 Phase7 后已不需要 | ✅ |
| Cast ④ (融合): output 覆盖 q_xbf16 | q_xbf16 在 cross-attn 后已不需要; o_new‖o_prefix 连续可一次 cast | ✅ |
| Phase10: o_new/o_prefix input ≠ merge output | hidden_buffer_1 ≠ hidden_buffer_0 | ✅ |

## F. 显存开销

新增 layer_workspace 区域 B 的大小：

```
max_step_token_num_ × num_heads_ × v_head_dim_ × 2 × elem_size
```

以 Kimi K2 为例（`num_heads=128, v_head_dim=512, max_step_token_num=8192, bf16`）：

```
8192 × 128 × 512 × 2 × 2 bytes = 2 GB
```

⚠️ 这是一个较大的开销。如果显存紧张，可考虑：
- 仅在 `enable_fast_bfp16_attn_` 时分配（通过 `GetWorkspaceSize` 条件判断）
- 或将 Region B 按 `max_chunked_kv_tokens_` 的 chunk 粒度分配（但需确保 chunk_q_tokens ≤ 分配大小）

## G. 四种组合的统一性分析

统一 buffer 赋值后（`kv_ptr=hidden_buffer_0, k_workspace=hidden_buffer_1, v_workspace=reduce_buffer`），四种组合的 buffer 安排如下：

### G.1 四种组合一览表

| 组合 | q attn input | k attn input | v attn input | attention 输出 | 后续处理 | 最终输出 |
|------|-------------|-------------|-------------|----------------|----------|----------|
| prefix + cast | hidden_buffer_1 (cast) | reduce_buffer (cast) | layer_ws后半 (cast) | layer_ws前半 (xbf16) | cast回hb1 → merge | merge → hb0 |
| prefix + non-cast | q_ptr (原始) | hidden_buffer_1 (Step1) | reduce_buffer (Step1) | layer_ws前半 (bf16) | merge | merge → hb0 |
| non-prefix + cast | hidden_buffer_1 (cast) | reduce_buffer (cast) | layer_ws后半 (cast) | layer_ws前半 (xbf16) | cast回hb0 | (直接) |
| non-prefix + non-cast | q_ptr (原始) | hidden_buffer_1 (Step1) | reduce_buffer (Step1) | hidden_buffer_0 (bf16) | (无) | (直接) |

### G.2 逐组合约束验证

#### 组合 1: prefix + cast（详见 C/D 节）

```
Step1: kv(hb0) → new_k(hb1), new_v(rb)
Cast:  v→ws后半, k→rb(覆盖v), q→hb1(覆盖k)
Phase7: q(hb1) × k(rb) × v(ws后半) → o_new(ws前半, xbf16)
Phase8: q(hb1) × prefix_k/v(ws prefix) → o_prefix(ws后半, 覆盖v, xbf16)
Cast回: o_new→hb1前半, o_prefix→hb1后半 (bf16)
Phase10: merge o_new+o_prefix(hb1) → hb0
```
✅ 所有约束通过（见 E 节）

#### 组合 2: prefix + non-cast

关键变化：attention 输出从 hidden_buffer_1 改为 layer_workspace。

```
Step1: kv(hb0) → new_k(hb1), new_v(rb)
[无 cast]
Phase7: q(q_ptr, 独立) × new_k(hb1) × new_v(rb) → o_new(ws前半, bf16)
Phase8: q(q_ptr) × prefix_k/v(ws prefix) → o_prefix(ws后半, bf16)
Phase10: merge o_new+o_prefix(ws前半+ws后半) → hb0
```

约束验证：
- Phase7: q/k/v input (q_ptr/hb1/rb) ≠ o_new output (ws前半) ✅
- Phase8: q/prefix_k/prefix_v (q_ptr/ws prefix) ≠ o_prefix (ws后半) ✅
  - prefix region 和 o_new/o_prefix region 在 layer_workspace 中不重叠 ✅
- Phase10: o_new/o_prefix (ws前半+ws后半) ≠ merge output (hb0) ✅

**与原 bf16 prefix 路径的区别**：原代码 `o_new`/`o_prefix` 放在 hidden_buffer_1，现在改为 layer_workspace。这对 merge 逻辑没有影响——`XpuAttentionMergeState` 的输入来源由指针参数决定，不关心是哪个 buffer。唯一影响是 `hidden_buffer_1` 在 Phase 7-10 期间空闲（new_k 在 Phase 7 后已不需要），但不再被使用。

✅ 自适应成立

#### 组合 3: non-prefix + cast

关键变化：无 prefix 意味着无 merge，attention 输出直接 cast 回 bf16。

```
Step1: kv(hb0) → new_k(hb1), new_v(rb)
Cast:  v→ws后半, k→rb(覆盖v), q→hb1(覆盖k)
Step2.5: q(hb1) × k(rb) × v(ws后半) → o(ws前半, xbf16)
Cast回: o(ws前半) → hb0 (xbf16→bf16)
```

约束验证：
- Cast 链：同 prefix+cast，v→ws后半, k→rb, q→hb1 ✅
- Step2.5: q/k/v (hb1/rb/ws后半) ≠ o (ws前半) ✅
- Cast回: o (ws前半) → hb0：hb0 此时存 kv_ptr (Step1 input)，Step1 完成后不再需要，可覆盖 ✅

注意：non-prefix 路径只使用 layer_workspace 的前半（o_new），后半（v_cast）在 attention 后已不需要，但 cast 回 bf16 时只读前半，不冲突。

✅ 自适应成立

#### 组合 4: non-prefix + non-cast

最简单的路径，不需要 layer_workspace 存 attention 输出。

```
Step1: kv(hb0) → new_k(hb1), new_v(rb)
[无 cast]
Step2.5: q(q_ptr, 独立) × new_k(hb1) × new_v(rb) → output(hb0, bf16)
```

约束验证：
- Step2.5: q/k/v (q_ptr/hb1/rb) ≠ output (hb0) ✅

这是唯一一个 attention 直接输出到 hidden_buffer_0 的路径。它不需要 layer_workspace 的 Region B。

✅ 完全不冲突，与原代码逻辑一致（唯一变化是 Step1 的 kv/new_k 互换，但约束不变）

### G.3 统一代码结构

四种组合可以用统一的代码结构处理：

```cpp
// ── 统一 buffer 指针 ──
T* kv_ptr = output->GetPtr<T>();        // hidden_buffer_0
T* k_workspace = k_buffer.GetPtr<T>();  // hidden_buffer_1
T* v_workspace = v_buffer.GetPtr<T>();  // reduce_buffer
T* q_ptr = q_nope_rope_tensor.GetPtr<T>();

// layer_workspace Region B 指针
T* o_new_ws = ws + prefix_region_size;      // 前半
T* v_cast_ws = o_new_ws + attn_out_elems;   // 后半 (cast v / o_prefix)

// ── xbf16 cast 链 (仅 cast 路径) ──
T* attn_q = q_ptr;        // bf16 默认
T* attn_k = k_workspace;  // bf16 默认
T* attn_v = v_workspace;  // bf16 默认
T* attn_o;                 // attention 输出目标

if (enable_fast_bfp16_attn_) {
  // 链式 cast: v→ws后半, k→rb, q→hb1
  XpuBf16ToXbf16(xctx, v_workspace, v_cast_ws, ...);
  XpuBf16ToXbf16(xctx, k_workspace, v_workspace, ...);
  XpuBf16ToXbf16(xctx, q_ptr, k_workspace, ...);
  attn_q = k_workspace;   // now q_xbf16
  attn_k = v_workspace;   // now k_xbf16
  attn_v = v_cast_ws;    // now v_xbf16
  attn_o = o_new_ws;     // xbf16 output → layer_ws前半
} else {
  // non-cast: 直接用原始 bf16 指针
  if (total_prefix_tokens == 0) {
    attn_o = output->GetPtr<T>();  // bf16 → hidden_buffer_0 直接输出
  } else {
    attn_o = o_new_ws;             // bf16 → layer_ws前半 (merge 需要两段输出)
  }
}

// ── Attention ──
if (total_prefix_tokens == 0) {
  // ── No prefix: single self-attention ──
  XpuFlashMlaAttention(xctx, attn_q, attn_k, attn_v, attn_o, ...);

  if (enable_fast_bfp16_attn_) {
    // cast output: ws前半(xbf16) → hidden_buffer_0 (bf16)
    XpuXbf16ToBf16(xctx, attn_o, output->GetPtr<T>(), ...);
  }
  // non-cast: attention 已直接写入 hidden_buffer_0, 无需额外操作
} else {
  // ── Prefix: chunked processing ──
  for (chunk_idx ...) {
    ForwardMlaChunk(..., attn_q, attn_k, attn_v,
                   o_new_ws, v_cast_ws,  // layer_ws 前半/后半
                   ...);
  }
}
```

```cpp
// ForwardMlaChunk 内部 (统一 cast / non-cast)
// ── Phase 7: self-attention ──
// attn_q × attn_k × attn_v → o_new (layer_ws前半)
//   cast:    q=hb1(xbf16), k=rb(xbf16), v=ws后半(xbf16), o=ws前半(xbf16)
//   non-cast: q=q_ptr(bf16), k=hb1(bf16), v=rb(bf16), o=ws前半(bf16)
XpuFlashMlaAttentionWithLse(xctx, chunk_attn_q, chunk_attn_k, chunk_attn_v,
                            chunk_o_new, lse_new, ...);

// ── Phase 8: cross-attention ──
// attn_q × prefix_k × prefix_v → o_prefix (layer_ws后半, 覆盖 v_cast)
//   cast:    o_prefix 是 xbf16, 覆盖 v_xbf16 (已消费) ✓
//   non-cast: o_prefix 是 bf16, 覆盖 ws后半 (此区域在 non-cast prefix 路径未被使用, 可写) ✓
XpuFlashMlaAttentionWithLse(xctx, chunk_attn_q, prefix_k, prefix_v,
                            chunk_o_prefix, lse_prefix, ...);

// ── [cast back, 仅 cast 路径] — 融合为一次 ──
if (enable_fast_bfp16_attn_) {
  // o_prefix 紧跟 o_new 打包 → o_new‖o_prefix 连续, 单次 cast 写入 hidden_buffer_1 前半+后半:
  //   o_new(ws, xbf16) ‖ o_prefix(ws, xbf16) → hb1(bf16) 连续
  XpuXbf16ToBf16(xctx, chunk_o_new, chunk_o_new_bf16,
                 2 * chunk_q_tokens * num_heads_ * v_head_dim_);
  chunk_o_prefix_bf16 = chunk_o_new_bf16 + chunk_q_tokens * num_heads_ * v_head_dim_;
} else {
  // non-cast: o_new/o_prefix 已经是 bf16, 直接从 layer_ws 读
  chunk_o_new_bf16 = chunk_o_new;
  chunk_o_prefix_bf16 = chunk_o_prefix;
}

// ── Phase 10: merge ──
// o_new + o_prefix → hidden_buffer_0
//   cast:    从 hb1 读 (cast 回的 bf16)
//   non-cast: 从 layer_ws 读 (原始 bf16)
XpuAttentionMergeState(xctx, chunk_o_new_bf16, lse_new_T,
                       chunk_o_prefix_bf16, lse_prefix_T, chunk_output, ...);
```

### G.4 统一性总结

四种组合完全自适应，核心原因是：

1. **cast 链的链式覆盖**（v→ws后半, k→rb, q→hb1）在任何组合中都成立——只要 cast 开启，就执行这条链；不开启则跳过。

2. **layer_workspace Region B 的复用**：
   - cast 路径：前半存 o_new (xbf16)，后半先存 v_cast (xbf16) 再被 o_prefix 覆盖
   - non-cast prefix 路径：前半存 o_new (bf16)，后半存 o_prefix (bf16)
   - non-cast non-prefix 路径：不使用 Region B（attention 直接输出到 hb0）

3. **Phase 10 merge 的输入来源灵活**：`XpuAttentionMergeState` 通过指针参数读取 o_new/o_prefix，不关心数据来自 layer_workspace 还是 hidden_buffer_1。

4. **唯一的分支差异**：non-cast non-prefix 路径的 attention 输出直接到 hidden_buffer_0，其余三种到 layer_workspace。这个分支由 `total_prefix_tokens == 0 && !enable_fast_bfp16_attn_` 控制，逻辑清晰。
