/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/kda_attention_layer.h"


#include <cuda_runtime.h>
#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <xpudnn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "device/device_context.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "kernels/kunlun/kda_kernel_wrapper.h"
#include "kernels/kunlun/moe_kernel_wrapper.h"
#include "utils/logger.h"
#include "utils/utils.h"

namespace xpukernel = xpytorch::xpu::api;

namespace ksana_llm {
namespace {

constexpr int kConvWidth = 4;
constexpr int kConvStateLen = kConvWidth - 1;
constexpr size_t kAlign = 256;

size_t AlignUp(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

// Workspace for the xsglang-aligned KDA path: one xpudnn::causal_conv1d_fn on
// the packed qkv, then three XpuCopy2d splits into q/k/v for the recurrent.
struct KdaWorkspace {
  bfloat16* q{nullptr};
  bfloat16* k{nullptr};
  bfloat16* v{nullptr};
  float* beta{nullptr};
  int32_t* cu_seqlens{nullptr};
  int32_t* has_initial{nullptr};
  float* x_fp{nullptr};
};

size_t WorkspaceBytes(size_t max_tokens, size_t max_batch, size_t num_heads, size_t head_dim) {
  const size_t channels = num_heads * head_dim;
  const size_t qkv_dim = 3 * channels;
  const size_t token_elems = std::max(max_tokens, static_cast<size_t>(1));
  const size_t batch_elems = std::max(max_batch, static_cast<size_t>(1));
  size_t bytes = 0;
  auto take = [&](size_t elems, size_t elem_size) { bytes += AlignUp(elems * elem_size); };
  take(token_elems * channels, sizeof(bfloat16));  // q
  take(token_elems * channels, sizeof(bfloat16));  // k
  take(token_elems * channels, sizeof(bfloat16));  // v
  take(token_elems * num_heads, sizeof(float));    // beta
  take(batch_elems + 1, sizeof(int32_t));          // cu_seqlens
  take(batch_elems, sizeof(int32_t));              // has_initial
  take(token_elems * channels, sizeof(float));     // x_fp (o_norm)
  return bytes;
}

KdaWorkspace BindWorkspace(void* base, size_t max_tokens, size_t max_batch, size_t num_heads, size_t head_dim) {
  const size_t channels = num_heads * head_dim;
  const size_t qkv_dim = 3 * channels;
  const size_t token_elems = std::max(max_tokens, static_cast<size_t>(1));
  const size_t batch_elems = std::max(max_batch, static_cast<size_t>(1));
  auto* cursor = static_cast<unsigned char*>(base);
  auto take = [&](size_t elems, size_t elem_size) -> void* {
    void* out = cursor;
    cursor += AlignUp(elems * elem_size);
    return out;
  };
  KdaWorkspace ws;
  ws.q = static_cast<bfloat16*>(take(token_elems * channels, sizeof(bfloat16)));
  ws.k = static_cast<bfloat16*>(take(token_elems * channels, sizeof(bfloat16)));
  ws.v = static_cast<bfloat16*>(take(token_elems * channels, sizeof(bfloat16)));
  ws.beta = static_cast<float*>(take(token_elems * num_heads, sizeof(float)));
  ws.cu_seqlens = static_cast<int32_t*>(take(batch_elems + 1, sizeof(int32_t)));
  ws.has_initial = static_cast<int32_t*>(take(batch_elems, sizeof(int32_t)));
  ws.x_fp = static_cast<float*>(take(token_elems * channels, sizeof(float)));
  return ws;
}

Status CheckXpu(int ret, const char* what) {
  if (ret != 0) {
    return Status(RET_RUNTIME_FAILED, fmt::format("Kunlun KDA {} failed ({})", what, ret));
  }
  return Status();
}

// Packed [T, 3C] -> contiguous q/k/v [T, C] for the recurrent kernel. One token
// keeps each band contiguous, so the splits disappear.
Status SplitConvQkv(xpukernel::Context* xpu_ctx, bfloat16* qkv, int64_t num_tokens, int64_t qkv_dim,
                    int64_t channels, bfloat16*& q, bfloat16*& k, bfloat16*& v) {
  if (num_tokens == 1) {
    q = qkv;
    k = qkv + channels;
    v = qkv + 2 * channels;
    return Status();
  }
  STATUS_CHECK_RETURN(
      CheckXpu(XpuCopy2d<bfloat16>(xpu_ctx, qkv, q, num_tokens, qkv_dim, channels, channels), "conv split q"));
  STATUS_CHECK_RETURN(CheckXpu(
      XpuCopy2d<bfloat16>(xpu_ctx, qkv + channels, k, num_tokens, qkv_dim, channels, channels), "conv split k"));
  STATUS_CHECK_RETURN(CheckXpu(
      XpuCopy2d<bfloat16>(xpu_ctx, qkv + 2 * channels, v, num_tokens, qkv_dim, channels, channels), "conv split v"));
  return Status();
}

// Decode entry point matching xsglang's causal_conv1d_update call: one token per
// sequence, weights already in [width, dim] so the kernel skips its transpose.
Status VendorCausalConv1dUpdate(xdnn::Context* ctx, XPUStream stream, xpukernel::Context* xpu_ctx, bfloat16* qkv,
                               bfloat16* weight_wd_bf16, bfloat16* conv_state, int64_t num_cache_lines,
                               int64_t state_seq_stride, int32_t* slots_dev, int64_t num_sequences,
                               int64_t num_tokens, int64_t qkv_dim, bfloat16*& q, bfloat16*& k, bfloat16*& v) {
  static bool logged = false;
  if (!logged) {
    KLLM_LOG_INFO << "KDA conv is running on xpudnn::causal_conv1d_update (experimental)";
    logged = true;
  }
  const int64_t channels = qkv_dim / 3;
  baidu::xpu::api::VectorParam<int> cache_indices{nullptr, num_sequences, const_cast<int*>(slots_dev)};
  const int rc = baidu::xpu::xpudnn::causal_conv1d_update<::bfloat16, ::bfloat16, ::bfloat16, tfloat32>(
      ctx, reinterpret_cast<::bfloat16*>(qkv), reinterpret_cast<::bfloat16*>(weight_wd_bf16),
      reinterpret_cast<::bfloat16*>(qkv), reinterpret_cast<::bfloat16*>(conv_state), /*intermediate*/ nullptr,
      qkv_dim, kConvWidth, /*seqlen=*/1, static_cast<int>(num_cache_lines), kConvStateLen,
      static_cast<int>(num_tokens), /*bias=*/nullptr, nullptr, nullptr, nullptr, cache_indices,
      /*num_accepted*/ {}, /*cache_seqlens*/ {}, baidu::xpu::api::Activation_t::SWISH, /*pad_slot_id=*/-1,
      state_seq_stride, /*is_ncw=*/false, /*intermediate_state_indices*/ {}, /*trans_weight=*/true,
      /*conv_window_dedup=*/false);
  STATUS_CHECK_RETURN(CheckXpu(rc, "causal_conv1d_update"));
  return SplitConvQkv(xpu_ctx, qkv, num_tokens, qkv_dim, channels, q, k, v);
}

// Same launch as xsglang sgl-kernel causal_conv1d_fwd: one xpudnn kernel for the
// whole packed qkv batch. Sequence / token / channel parallel stays inside the
// vendor grid; the host no longer loops over sequences or taps.
Status VendorCausalConv1d(xdnn::Context* ctx, XPUStream stream, xpukernel::Context* xpu_ctx, bfloat16* qkv,
                          const float* weight_fp32, bfloat16* weight_bf16, bfloat16* conv_state,
                          int64_t num_cache_lines, int64_t state_seq_stride, const int32_t* cu_host,
                          size_t cu_host_n, int32_t* cu_dev, int32_t* slots_dev, int32_t* initial_dev,
                          int64_t num_sequences,
                          int64_t num_tokens, int64_t qkv_dim, bfloat16*& q, bfloat16*& k, bfloat16*& v) {
  static bool logged = false;
  if (!logged) {
    KLLM_LOG_INFO << "KDA conv is running on xpudnn::causal_conv1d_fn";
    logged = true;
  }
  const int64_t channels = qkv_dim / 3;


  baidu::xpu::api::VectorParam<int> query_start_loc{const_cast<int*>(cu_host), static_cast<int64_t>(cu_host_n),
                                                    cu_dev};
  baidu::xpu::api::VectorParam<int> cache_indices{nullptr, num_sequences, const_cast<int*>(slots_dev)};
  baidu::xpu::api::VectorParam<int> has_initial_state{nullptr, num_sequences, initial_dev};
  const baidu::xpu::api::Activation_t act = baidu::xpu::api::Activation_t::SWISH;

  // Match xsglang: TX=TY=TW=bf16, TGEMM=tfloat32, is_ncw=false ([T, dim]).
  const int rc = baidu::xpu::xpudnn::causal_conv1d_fn<::bfloat16, ::bfloat16, ::bfloat16, tfloat32>(
      ctx, reinterpret_cast<::bfloat16*>(qkv), reinterpret_cast<::bfloat16*>(qkv), qkv_dim, num_tokens,
      reinterpret_cast<::bfloat16*>(weight_bf16), kConvWidth, /*bias=*/nullptr,
      reinterpret_cast<::bfloat16*>(conv_state), static_cast<int>(num_cache_lines), kConvStateLen, query_start_loc,
      num_sequences, /*x_maxptr=*/nullptr, /*w_maxptr=*/nullptr, /*y_maxptr=*/nullptr, /*conv_states_maxptr=*/nullptr,
      cache_indices, has_initial_state, act, /*pad_slot_id=*/-1, state_seq_stride, /*is_ncw=*/false);
  STATUS_CHECK_RETURN(CheckXpu(rc, "causal_conv1d_fn"));

  return SplitConvQkv(xpu_ctx, qkv, num_tokens, qkv_dim, channels, q, k, v);
}

// Repack the already-cast BF16 cache, not the FP32 checkpoint bytes. The copy
// is 48 KiB at the model's geometry and is only rebuilt on a weight change.
Status PrepareTransposedConvWeight(const bfloat16* cast_weight, void* stream, void*& wd_bf16,
                                   int64_t qkv_dim) {
  const size_t elems = static_cast<size_t>(qkv_dim) * kConvWidth;
  if (wd_bf16 == nullptr && (xpu_malloc(&wd_bf16, elems * sizeof(bfloat16)) != 0 || wd_bf16 == nullptr)) {
    return Status(RET_RUNTIME_FAILED, "Kunlun KDA transposed conv weight allocation failed");
  }
  if (xpu_wait(static_cast<XPUStream>(stream)) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun KDA transposed conv weight wait failed");
  }
  std::vector<bfloat16> src(elems), dst(elems);
  if (xpu_memcpy(src.data(), cast_weight, elems * sizeof(bfloat16), XPU_DEVICE_TO_HOST) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun KDA transposed conv weight read failed");
  }
  for (size_t c = 0; c < static_cast<size_t>(qkv_dim); ++c) {
    for (size_t t = 0; t < kConvWidth; ++t) {
      dst[t * static_cast<size_t>(qkv_dim) + c] = src[c * kConvWidth + t];
    }
  }
  if (xpu_memcpy(wd_bf16, dst.data(), elems * sizeof(bfloat16), XPU_HOST_TO_DEVICE) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun KDA transposed conv weight upload failed");
  }
  return Status();
}

}  // namespace

KdaAttentionLayer::~KdaAttentionLayer() {
  if (conv_weight_bf16_ == nullptr && conv_weight_wd_bf16_ == nullptr) return;
  // Both caches are consumed on the compute stream. Drain it before releasing
  // the layer-owned allocations; never throw from teardown.
  if (xpu_wait(static_cast<XPUStream>(GetComputeStream({}))) != 0) {
    KLLM_LOG_ERROR << "Kunlun KDA conv cache teardown wait failed";
    return;
  }
  if (conv_weight_bf16_ != nullptr) xpu_free(conv_weight_bf16_);
  if (conv_weight_wd_bf16_ != nullptr) xpu_free(conv_weight_wd_bf16_);
}

Status KdaAttentionLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                               std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  const auto params = std::any_cast<const KdaAttentionLayerParameters>(parameters.front());
  num_heads_ = params.num_heads;
  head_dim_ = params.head_dim;
  gate_lower_bound_ = params.gate_lower_bound;
  norm_eps_ = params.norm_eps;
  max_step_token_num_ = runtime_config.max_step_token_num;
  max_batch_size_ = static_cast<size_t>(runtime_config.max_batch_size);
  const size_t capacity = std::max<size_t>(max_batch_size_, 1);
  decode_cu_host_.resize(capacity + 1);
  for (size_t i = 0; i <= capacity; ++i) decode_cu_host_[i] = static_cast<int32_t>(i);
  std::vector<int32_t> constants(capacity + 1, 1);
  std::copy(decode_cu_host_.begin(), decode_cu_host_.end(), constants.begin());
  // Decode has exactly one query per request and continues the previous state.
  // These constants must not alias scratch: prefill overwrites its LoD/mask.
  decode_constants_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {constants.size()});
  Memcpy(decode_constants_.GetPtr<void>(), constants.data(), constants.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);
  return Status();
}

size_t KdaAttentionLayer::GetWorkspaceSize() {
  return WorkspaceBytes(max_step_token_num_, std::max(max_batch_size_, static_cast<size_t>(1)), num_heads_, head_dim_);
}

Status KdaAttentionLayer::ForwardPrefill(const KdaPrefillInputs& inputs, Tensor* output,
                                         const LayerExecContext& exec_ctx) {
  return ForwardPacked(inputs.common, /*decode=*/false, output, exec_ctx,
                       KdaHostMeta{inputs.cu_host, inputs.cu_host_count, inputs.state_indices_host,
                                   inputs.state_indices_host_count, inputs.has_initial_state_host,
                                   inputs.has_initial_state_host_count});
}

Status KdaAttentionLayer::ForwardDecode(const KdaDecodeInputs& inputs, Tensor* output,
                                        const LayerExecContext& exec_ctx) {
  return ForwardPacked(inputs.common, /*decode=*/true, output, exec_ctx,
                       KdaHostMeta{nullptr, 0, inputs.state_indices_host, inputs.state_indices_host_count, nullptr, 0});
}

Status KdaAttentionLayer::ForwardVerify(const KdaVerifyInputs&, Tensor*, const LayerExecContext&) {
  return Status(RET_INVALID_ARGUMENT, "Kunlun KDA verify is not implemented");
}

namespace {

// Layer-level values the four phases of ForwardPacked need. ForwardPacked owns
// the members; the phases get a view, so they can stay free functions with short
// parameter lists and the staging caches stay in one place.
struct KdaLayerView {
  int num_heads{0};
  int head_dim{0};
  float norm_eps{0.f};
  bool has_lower_bound{false};
  float lower_bound{0.f};
  size_t max_batch_size{0};
  void** conv_weight_bf16{nullptr};
  const void** conv_weight_src{nullptr};
  void** conv_weight_wd_bf16{nullptr};
  const void** conv_weight_wd_src{nullptr};
  std::vector<int32_t>* decode_cu_host{nullptr};
  int32_t* decode_constants{nullptr};
  // Prefill widens the caller's uint8 mask to int32 every step. Keeping the
  // widened copy here (instead of a stack vector) lets the copy run on the
  // compute stream: the layer's own kernels are ordered behind it, and every
  // layer of a step writes the same bytes.
  std::vector<int32_t>* prefill_initial_i32{nullptr};
};

// What one KDA step derives from its inputs plus the caller's host metadata.
struct KdaStep {
  size_t num_tokens{0};
  size_t qkv_dim{0};
  size_t num_sequences{0};
  int64_t num_states{0};
  int64_t state_seq_stride{0};
  const int32_t* cu_host{nullptr};
  size_t cu_host_len{0};
  const int32_t* device_slots{nullptr};
  std::vector<uint8_t> initial_host;
};

// Stage the caller's host metadata onto the device and derive the geometry the
// conv and recurrent kernels read. Decode reads immutable member buffers;
// prefill reads the caller's cu_host and only rebuilds the widened initial-state
// mask, which is uploaded synchronously.
Status StageKdaHostMeta(const KdaAttentionInputs& inputs, const KdaHostMeta& host_meta, bool decode,
                        KdaLayerView& view, KdaWorkspace& ws, void* stream, KdaStep* st) {
  const int32_t*& cu_host = st->cu_host;
  size_t& cu_host_len = st->cu_host_len;
  size_t& num_sequences = st->num_sequences;
  bool decode_staging = false;
  std::vector<uint8_t> initial_host;
  std::vector<int32_t> initial_i32;
  if (decode) {
    num_sequences = st->num_tokens;
    // Init owns the host mirror and device constants for all captured buckets.
    cu_host = view.decode_cu_host->data();
    cu_host_len = num_sequences + 1;
    decode_staging = true;
  } else if (host_meta.cu_host != nullptr && host_meta.cu_host_n >= 2 && host_meta.cu_host[0] == 0) {
    num_sequences = host_meta.cu_host_n - 1;
    cu_host = host_meta.cu_host;
    cu_host_len = host_meta.cu_host_n;
    if (host_meta.initial_host != nullptr && host_meta.initial_host_n == num_sequences) {
      initial_host.assign(host_meta.initial_host, host_meta.initial_host + host_meta.initial_host_n);
    } else {
      initial_host.assign(num_sequences, 0);
    }
    initial_i32.resize(num_sequences);
    for (size_t i = 0; i < num_sequences; ++i) {
      initial_i32[i] = initial_host[i] != 0 ? 1 : 0;
    }
    if (view.prefill_initial_i32 == nullptr) {
      return Status(RET_INVALID_ARGUMENT, "Kunlun KDA prefill staging is missing");
    }
    *view.prefill_initial_i32 = initial_i32;
  } else {
    return Status(RET_INVALID_ARGUMENT, "Kunlun KDA prefill requires cu_host");
  }
  if (num_sequences > std::max(view.max_batch_size, static_cast<size_t>(1))) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun KDA batch exceeds workspace");
  }
  if (decode_staging) {
    // Decode always has one query per request and a nonempty previous state.
    // Keep these immutable inputs out of the workspace that prefill rewrites.
    // Only cu_seqlens is needed: the decode conv entry point takes no
    // initial-state mask and the fused recurrence reads none either.
    ws.cu_seqlens = view.decode_constants;
  } else if (xpu_memcpy_async(ws.cu_seqlens, cu_host, cu_host_len * sizeof(int32_t), XPU_HOST_TO_DEVICE,
                       static_cast<XPUStream>(stream)) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun KDA failed to write cu_seqlens");
  }

  // Only prefill uploads a changing per-request initial-state mask.
  if (!decode_staging && xpu_memcpy_async(ws.has_initial, view.prefill_initial_i32->data(),
                                         num_sequences * sizeof(int32_t), XPU_HOST_TO_DEVICE,
                                         static_cast<XPUStream>(stream)) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun KDA failed to upload conv initial-state mask");
  }
  if (host_meta.slots_host == nullptr || host_meta.slots_host_n != num_sequences) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun KDA requires state_indices_host");
  }
  // The module already supplies the same indices as a device int32 tensor; both
  // reference implementations pass that tensor to the conv op instead of
  // staging a host copy, so use it and keep the host array only for num_states.
  if (inputs.state_indices == nullptr || inputs.state_indices->dtype != DataType::TYPE_INT32 ||
      inputs.state_indices->location != MemoryLocation::LOCATION_DEVICE ||
      inputs.state_indices->GetElementNumber() < static_cast<size_t>(num_sequences)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun KDA requires a device int32 state-indices tensor");
  }
  st->device_slots = inputs.state_indices->GetPtr<int32_t>();
  // Only num_states is derived here: the slots themselves reach the kernels as a
  // device int32 tensor, so the caller's host array is read, never uploaded.
  int64_t num_states = inputs.num_cache_lines;
  for (size_t i = 0; i < host_meta.slots_host_n; ++i) {
    const int32_t slot = host_meta.slots_host[i];
    if (slot >= num_states) {
      num_states = static_cast<int64_t>(slot) + 1;
    }
  }
  st->num_states = num_states;
  st->initial_host = std::move(initial_host);

  const int64_t default_state_stride = static_cast<int64_t>(kConvStateLen) * static_cast<int64_t>(st->qkv_dim);
  const int64_t conv_stride =
      inputs.conv_state_slot_stride > 0 ? inputs.conv_state_slot_stride : default_state_stride;
  st->state_seq_stride = (conv_stride == default_state_stride) ? -1 : conv_stride;
  return Status();
}

// Conv weight cast plus the causal conv itself. The cast is cached per weight
// (S-1) instead of running once per forward.
Status RunKdaCausalConv(const KdaAttentionInputs& inputs, bool decode, KdaLayerView& view, const KdaStep& st,
                        KdaWorkspace& ws, void* stream, xpukernel::Context* xpu_ctx, xdnn::Context* xdnn_ctx) {
  const size_t qkv_dim = st.qkv_dim;
  void*& conv_weight_bf16_ = *view.conv_weight_bf16;
  const void*& conv_weight_src_ = *view.conv_weight_src;
  void*& conv_weight_wd_bf16_ = *view.conv_weight_wd_bf16;
  const int32_t* cu_host = st.cu_host;
  const size_t cu_host_len = st.cu_host_len;
  const int32_t* device_slots = st.device_slots;
  const int64_t num_sequences = static_cast<int64_t>(st.num_sequences);
  const int64_t num_tokens = static_cast<int64_t>(st.num_tokens);
  const int64_t num_states = st.num_states;
  const int64_t state_seq_stride = st.state_seq_stride;

  const void* conv_weight_src = inputs.conv_weight->GetPtr<void>();
  if (conv_weight_bf16_ == nullptr || conv_weight_src_ != conv_weight_src) {
    const size_t weight_bytes = static_cast<size_t>(qkv_dim) * kConvWidth * sizeof(bfloat16);
    if (conv_weight_bf16_ != nullptr) {
      STATUS_CHECK_RETURN(CheckXpu(xpu_wait(static_cast<XPUStream>(stream)), "conv cache reload wait"));
      xpu_free(conv_weight_bf16_);
      conv_weight_bf16_ = nullptr;
    }
    if (xpu_malloc(&conv_weight_bf16_, weight_bytes) != 0 || conv_weight_bf16_ == nullptr) {
      return Status(RET_RUNTIME_FAILED, "Kunlun KDA conv weight cache allocation failed");
    }
    STATUS_CHECK_RETURN(CheckXpu(XpuCast<float, bfloat16>(xpu_ctx, inputs.conv_weight->GetPtr<float>(),
                                                          static_cast<bfloat16*>(conv_weight_bf16_),
                                                          qkv_dim * kConvWidth),
                                 "conv weight cast"));
    conv_weight_src_ = conv_weight_src;
  }

  // Inplace on the projection buffer, same as xsglang causal_conv1d_fwd.
  auto* qkv = const_cast<bfloat16*>(inputs.qkv->GetPtr<bfloat16>());
  // Pure decode (one token per sequence) always uses the decode entry point the
  // reference engine uses; prefill and multi-token steps keep the varlen form.
  // This is unconditional: the 1319-question GSM8K comparison showed no accuracy
  // regression (1206 -> 1212; 26 worse / 32 better flips, binomial p=0.51). It
  // still changes conv numerics versus causal_conv1d_fn, so outputs are not
  // bit-identical to the frozen golden (see the KDA verification report).
  if (decode) {
    if (conv_weight_wd_bf16_ == nullptr || *view.conv_weight_wd_src != conv_weight_src_) {
      STATUS_CHECK_RETURN(PrepareTransposedConvWeight(static_cast<const bfloat16*>(conv_weight_bf16_), stream,
                                                       conv_weight_wd_bf16_, static_cast<int64_t>(qkv_dim)));
      *view.conv_weight_wd_src = conv_weight_src_;
    }
    return VendorCausalConv1dUpdate(xdnn_ctx, static_cast<XPUStream>(stream), xpu_ctx, qkv,
                                    static_cast<bfloat16*>(conv_weight_wd_bf16_),
                                    static_cast<bfloat16*>(inputs.conv_state), num_states, state_seq_stride,
                                    const_cast<int32_t*>(device_slots), num_sequences, num_tokens,
                                    static_cast<int64_t>(qkv_dim), ws.q, ws.k, ws.v);
  }
  STATUS_CHECK_RETURN(VendorCausalConv1d(
      xdnn_ctx, static_cast<XPUStream>(stream), xpu_ctx, qkv, inputs.conv_weight->GetPtr<float>(),
      static_cast<bfloat16*>(conv_weight_bf16_),
      static_cast<bfloat16*>(inputs.conv_state), num_states, state_seq_stride, cu_host, cu_host_len, ws.cu_seqlens,
      const_cast<int32_t*>(device_slots), ws.has_initial, num_sequences, num_tokens,
      static_cast<int64_t>(qkv_dim), ws.q, ws.k, ws.v));
  return Status();
}

// The fused recurrent kernel: fill its parameter block, then run it.
Status RunKdaRecurrence(const KdaAttentionInputs& inputs, bool decode, const KdaHostMeta& host_meta,
                        KdaLayerView& view, const KdaStep& st, KdaWorkspace& ws, void* stream,
                        xpukernel::Context* xpu_ctx, xdnn::Context* xdnn_ctx) {
  const size_t num_tokens = st.num_tokens;
  const size_t num_sequences = st.num_sequences;
  const int32_t* cu_host = st.cu_host;
  const size_t cu_host_len = st.cu_host_len;
  const std::vector<uint8_t>& initial_host = st.initial_host;
  const int num_heads_ = view.num_heads;
  const int head_dim_ = view.head_dim;

  STATUS_CHECK_RETURN(CheckXpu(XpuCast<bfloat16, float>(xpu_ctx, inputs.beta->GetPtr<bfloat16>(), ws.beta,
                                                        static_cast<int64_t>(num_tokens * num_heads_)),
                               "beta cast"));

  XpuKdaRecurrentParams recurrent;
  recurrent.ctx = xdnn_ctx;
  recurrent.stream = stream;
  recurrent.q = ws.q;
  recurrent.k = ws.k;
  recurrent.v = ws.v;
  recurrent.raw_g = inputs.forget_gate->GetPtr<bfloat16>();
  recurrent.raw_beta = ws.beta;
  recurrent.a_log = inputs.a_log->GetPtr<float>();
  recurrent.dt_bias = inputs.dt_bias != nullptr ? inputs.dt_bias->GetPtr<float>() : nullptr;
  recurrent.state = inputs.ssm_state;
  recurrent.state_indices = inputs.state_indices->GetPtr<int32_t>();
  // Vendor prefill reads this host array synchronously.
  recurrent.has_initial_state = initial_host.data();
  // Norm reads this scratch and writes the layer output. The two buffers do not alias.
  recurrent.output = reinterpret_cast<bfloat16*>(ws.x_fp);
  recurrent.cu_seqlens = ws.cu_seqlens;
  recurrent.cu_host = cu_host;
  recurrent.slots_host = host_meta.slots_host;
  // R-4: classify the step here, where decode/prefill is already known, instead
  // of letting the kernel wrapper copy and scan cu_seqlens on every layer and
  // every step. xsglang splits extend and decode into separate entry points and
  // the NVIDIA GDN layer reads num_chunks from the builder, so neither re-derives
  // it inside the wrapper.
  recurrent.multi_token = !decode;
  if (decode) {
    recurrent.num_chunks = static_cast<int64_t>(num_sequences);
  } else {
    int64_t n_chunks = 0;
    bool multi_token = false;
    for (size_t seq = 0; seq + 1 < cu_host_len; ++seq) {
      const int64_t length = static_cast<int64_t>(cu_host[seq + 1]) - static_cast<int64_t>(cu_host[seq]);
      multi_token = multi_token || length > 1;
      if (length > 0) {
        n_chunks += (length + 63) / 64;
      }
    }
    recurrent.multi_token = multi_token;
    recurrent.num_chunks = n_chunks;
  }
  recurrent.scale = 1.f / std::sqrt(static_cast<float>(head_dim_));
  recurrent.lower_bound = view.lower_bound;
  recurrent.has_dt_bias = recurrent.dt_bias != nullptr;
  recurrent.has_lower_bound = view.has_lower_bound;
  recurrent.num_sequences = static_cast<int64_t>(num_sequences);
  recurrent.num_tokens = static_cast<int64_t>(num_tokens);
  recurrent.num_heads = num_heads_;
  recurrent.head_dim = head_dim_;
  recurrent.num_states = st.num_states;
  recurrent.state_stride = inputs.ssm_state_slot_stride;
  STATUS_CHECK_RETURN(CheckXpu(XpuFusedRecurrentKda(recurrent), "fused_recurrent_kda"));
  return Status();
}

// GLM's o_norm is always bf16: glm5_next_weight_loader delegates to
// KimiLinearWeightLoader, which requires TYPE_BF16 [head_dim] for this weight and
// copies it through unchanged. An fp32 o_norm is therefore not reachable for this
// model, so only the bf16 instantiation is dispatched.
Status RunKdaOutputNorm(const KdaAttentionInputs& inputs, KdaLayerView& view, const KdaStep& st, KdaWorkspace& ws,
                        xdnn::Context* xdnn_ctx, Tensor* output) {
  const int64_t rows = static_cast<int64_t>(st.num_tokens * view.num_heads);
  const int64_t cols = view.head_dim;
  bfloat16* y = output->GetPtr<bfloat16>();
  const bfloat16* gate = inputs.output_gate->GetPtr<bfloat16>();
  auto* src = reinterpret_cast<bfloat16*>(ws.x_fp);
  if (inputs.norm_weight->dtype != DataType::TYPE_BF16) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun KDA o_norm weight must be bf16");
  }
  STATUS_CHECK_RETURN(CheckXpu(XpuRmsNormGatedSigmoid<bfloat16>(xdnn_ctx, src, y, gate, rows, cols, view.norm_eps,
                                                               inputs.norm_weight->GetPtr<bfloat16>()),
                               "kda o_norm"));
  return Status();
}

}  // namespace

Status KdaAttentionLayer::ForwardPacked(const KdaAttentionInputs& inputs, bool decode, Tensor* output,
                                        const LayerExecContext& exec_ctx, const KdaHostMeta& host_meta) {
  const size_t num_tokens = inputs.qkv->shape[0];
  const size_t channels = static_cast<size_t>(num_heads_) * head_dim_;
  const size_t qkv_dim = 3 * channels;
  output->shape = {num_tokens, static_cast<size_t>(num_heads_), static_cast<size_t>(head_dim_)};
  output->dtype = DataType::TYPE_BF16;
  if (num_tokens == 0) {
    return Status();
  }
  if (workspace_buffer_ == nullptr || workspace_buffer_->GetPtr<void>() == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun KDA workspace is not set");
  }
  if (num_tokens > std::max(max_step_token_num_, static_cast<size_t>(1)) || inputs.qkv->shape[1] != qkv_dim) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun KDA qkv shape does not match the layer");
  }
  if (inputs.conv_weight == nullptr || inputs.conv_weight->dtype != DataType::TYPE_FP32 ||
      inputs.conv_weight->shape.size() != 2 || inputs.conv_weight->shape[0] != qkv_dim ||
      inputs.conv_weight->shape[1] != static_cast<size_t>(kConvWidth)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun KDA conv weight must be fp32 [3*channels, 4]");
  }

  void* stream = GetComputeStream(exec_ctx);
  auto* xpu_ctx = static_cast<xpukernel::Context*>(context_->device->ext->GetXpuKernelContext(stream));
  auto* xdnn_ctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream));
  KdaWorkspace ws = BindWorkspace(workspace_buffer_->GetPtr<void>(), max_step_token_num_,
                                  std::max(max_batch_size_, static_cast<size_t>(1)), num_heads_, head_dim_);

  KdaLayerView view;
  view.num_heads = num_heads_;
  view.head_dim = head_dim_;
  view.norm_eps = norm_eps_;
  view.has_lower_bound = gate_lower_bound_.has_value();
  view.lower_bound = gate_lower_bound_.value_or(0.f);
  view.max_batch_size = max_batch_size_;
  view.conv_weight_bf16 = &conv_weight_bf16_;
  view.conv_weight_src = &conv_weight_src_;
  view.conv_weight_wd_bf16 = &conv_weight_wd_bf16_;
  view.conv_weight_wd_src = &conv_weight_wd_src_;
  view.decode_cu_host = &decode_cu_host_;
  view.decode_constants = decode_constants_.GetPtr<int32_t>(false);
  view.prefill_initial_i32 = &prefill_initial_i32_;
  KdaStep st;
  st.num_tokens = num_tokens;
  st.qkv_dim = qkv_dim;
  STATUS_CHECK_RETURN(StageKdaHostMeta(inputs, host_meta, decode, view, ws, stream, &st));
  STATUS_CHECK_RETURN(RunKdaCausalConv(inputs, decode, view, st, ws, stream, xpu_ctx, xdnn_ctx));
  STATUS_CHECK_RETURN(RunKdaRecurrence(inputs, decode, host_meta, view, st, ws, stream, xpu_ctx, xdnn_ctx));
  STATUS_CHECK_RETURN(RunKdaOutputNorm(inputs, view, st, ws, xdnn_ctx, output));
  return Status();
}

}  // namespace ksana_llm
