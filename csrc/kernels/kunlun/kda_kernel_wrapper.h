/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

#include "device/device_types.h"

namespace ksana_llm {

// Packed varlen KDA recurrence. q/k/v/raw_g are bf16 [num_tokens, num_heads, head_dim],
// raw_beta is fp32 [num_tokens, num_heads], state is fp32 [num_states, num_heads, head_dim, head_dim]
// in V-major layout. cu_seqlens is int32 [num_sequences + 1]. ctx is xdnn::Context*.
struct XpuKdaRecurrentParams {
  void* ctx{nullptr};
  // Compute stream that produced q/k/v/beta; the vendor prefill path allocates
  // its scratch on this stream.
  void* stream{nullptr};
  const bfloat16* q{nullptr};
  const bfloat16* k{nullptr};
  const bfloat16* v{nullptr};
  const bfloat16* raw_g{nullptr};
  const float* raw_beta{nullptr};
  const float* a_log{nullptr};
  const float* dt_bias{nullptr};
  void* state{nullptr};
  const int32_t* state_indices{nullptr};
  // Per-sequence flag: 0 = start from a zero SSM state (prefill), 1 = continue
  // from the cached slot (decode). nullptr means treat every sequence as initial.
  const uint8_t* has_initial_state{nullptr};
  bfloat16* output{nullptr};
  const int32_t* cu_seqlens{nullptr};
  // Host cu_seqlens [num_sequences + 1] and state slots [num_sequences]. The
  // layer builds both from request metadata (xsglang builds cu_seqlens_cpu the
  // same way), so the vendor path reads them directly and never copies them back
  // off the device. cu_host is required; slots_host is required for the
  // multi-token path.
  const int32_t* cu_host{nullptr};
  const int32_t* slots_host{nullptr};
  float scale{0.f};
  float lower_bound{0.f};
  bool has_dt_bias{false};
  bool has_lower_bound{false};
  int64_t num_sequences{0};
  // Step classification, decided once by the layer: true selects the multi-token
  // vendor kernel, and num_chunks is its 64-token chunk count. Mirrors xsglang's
  // separate extend/decode entry points and the builder-supplied num_chunks the
  // NVIDIA GDN layer consumes.
  bool multi_token{false};
  int64_t num_chunks{0};
  int64_t num_tokens{0};
  int64_t num_heads{0};
  int64_t head_dim{0};
  int64_t num_states{0};
  int64_t state_stride{0};
};

// Runs the vendor KDA recurrence, following xsglang: a sequence longer than one
// token uses xfa::kimi_delta_attention, and decode uses
// infer_ops::fused_recurrent_kda (which traps on a multi-token sequence). Both
// entries use the linked vendor libraries; no separate KDA library or cudart
// shim is needed. Returns 0 on success.
int XpuFusedRecurrentKda(const XpuKdaRecurrentParams& params);

// Copy indexed state rows with their actual byte strides. A null src_rows selects packed source rows.
int XpuKdaRowCopy(uint8_t* dst, const uint8_t* src, const int32_t* dst_rows, const int32_t* src_rows, int64_t num_rows,
                  int64_t row_bytes, int64_t src_row_stride, int64_t dst_row_stride, void* stream);

int XpuKdaSplitFusedA(const bfloat16* src, bfloat16* qkv, bfloat16* beta, bfloat16* f_a, bfloat16* g_a,
                      int64_t num_tokens, int64_t src_stride, int64_t qkv_cols, int64_t beta_cols, int64_t gate_dim,
                      void* stream);

int XpuKdaSplitQkv(const bfloat16* qkv, bfloat16* q, bfloat16* k, bfloat16* v, int64_t num_tokens, int64_t qkv_stride,
                   int64_t channels, void* stream);

// Request-major KDA verify chain. The SDK writes per-token state into compact scratch;
// the layer then publishes each version to its physical pool row without overwriting the seed early.
struct XpuKdaVerifyParams {
  void* ctx{nullptr};
  void* stream{nullptr};
  const bfloat16* qkv{nullptr};
  const bfloat16* q{nullptr};
  const bfloat16* k{nullptr};
  const bfloat16* v{nullptr};
  const bfloat16* raw_g{nullptr};
  const float* raw_beta{nullptr};
  const float* a_log{nullptr};
  const float* dt_bias{nullptr};
  bfloat16* output{nullptr};
  void* conv_state{nullptr};
  bfloat16* conv_weight_wd{nullptr};
  int64_t conv_row_stride_bytes{0};
  int64_t state_len{0};
  int64_t conv_dim{0};
  void* state{nullptr};
  int64_t state_row_stride_elems{0};
  const int32_t* state_indices{nullptr};
  // Compact batch positions (0..batch-1), not logical slots: state_indices above carries the slots. The name says
  // so because both are int32_t pointers and a swap would only fail at run time.
  const int32_t* compact_group_indices{nullptr};
  const int32_t* cu_seqlens{nullptr};
  int64_t num_sequences{0};
  int64_t tokens_per_sequence{0};
  int64_t num_heads{0};
  int64_t head_dim{0};
  int64_t num_states{0};
  float scale{0.f};
  float lower_bound{0.f};
  bool has_dt_bias{false};
  bool has_lower_bound{false};
  bool skip_conv_gather{false};
};

struct XpuKdaVerifyScratchView {
  void* conv_in{nullptr};
  void* conv_win{nullptr};
  void* rec_cache{nullptr};
};

int XpuKdaPrepareVerifyScratch(int64_t conv_rows, int64_t conv_steps, int64_t conv_row_bytes, int64_t rec_rows,
                               int64_t rec_row_bytes, void* stream, XpuKdaVerifyScratchView* out,
                               void* sync_stream = nullptr);
int XpuKdaConvVerify(const XpuKdaVerifyParams& params, void* scratch_conv_in, void* scratch_conv_win,
                     void* scratch_ids);
int XpuKdaRecurrentVerify(const XpuKdaVerifyParams& params, void* scratch_rec_cache);

}  // namespace ksana_llm
