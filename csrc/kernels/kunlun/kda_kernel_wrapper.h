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

}  // namespace ksana_llm
