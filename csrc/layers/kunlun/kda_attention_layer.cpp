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

#include "configure/environment.h"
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
Status SplitConvQkv(xpukernel::Context* xpu_ctx, void* stream, bfloat16* qkv, int64_t num_tokens, int64_t qkv_dim,
                    int64_t channels, bfloat16*& q, bfloat16*& k, bfloat16*& v) {
  if (num_tokens == 1) {
    q = qkv;
    k = qkv + channels;
    v = qkv + 2 * channels;
    return Status();
  }
  if (num_tokens <= 16) {
    return CheckXpu(XpuKdaSplitQkv(qkv, q, k, v, num_tokens, qkv_dim, channels, stream), "conv split qkv");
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
  return SplitConvQkv(xpu_ctx, stream, qkv, num_tokens, qkv_dim, channels, q, k, v);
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

  return SplitConvQkv(xpu_ctx, stream, qkv, num_tokens, qkv_dim, channels, q, k, v);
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
  // Release the verify publish stream/events, whether or not the conv caches were ever built.
  if (publish_.side != nullptr) {
    (void)xpu_wait(static_cast<XPUStream>(publish_.side));
    if (publish_.ready != nullptr) xpu_event_destroy(static_cast<XPUEvent>(publish_.ready));
    if (publish_.done != nullptr) xpu_event_destroy(static_cast<XPUEvent>(publish_.done));
    if (publish_.prefetch_done != nullptr) xpu_event_destroy(static_cast<XPUEvent>(publish_.prefetch_done));
    xpu_stream_destroy(static_cast<XPUStream>(publish_.side));
    publish_ = Publish{};
  }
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
  // launch_kda_row_copy_kernel requires 512-byte state rows. Check the two row widths this layer will use here,
  // with the numbers, instead of returning a bare -1 from the launcher on the first verify.
  const int64_t kda_channels = static_cast<int64_t>(num_heads_) * static_cast<int64_t>(head_dim_);
  const int64_t kda_conv_row_bytes = static_cast<int64_t>(kConvStateLen) * 3 * kda_channels * sizeof(bfloat16);
  const int64_t kda_rec_row_bytes = kda_channels * static_cast<int64_t>(head_dim_) * sizeof(float);
  if (kda_conv_row_bytes % 512 != 0 || kda_rec_row_bytes % 512 != 0) {
    return Status(RET_INVALID_ARGUMENT, fmt::format("Kunlun KDA state rows must be 512-byte aligned: conv={}, rec={}",
                                                   kda_conv_row_bytes, kda_rec_row_bytes));
  }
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

  verify_capacity_ = capacity * GetDecodeTokenNumThreshold();
  verify_ids_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {capacity});
  Memcpy(verify_ids_.GetPtr<void>(), decode_cu_host_.data(), capacity * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);
  verify_cu_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {capacity + 1});
  verify_rows_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {verify_capacity_});
  verify_commit_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2 * capacity});
  verify_cu_host_.reserve(capacity + 1);
  verify_rows_host_.reserve(verify_capacity_);
  verify_commit_host_.reserve(2 * capacity);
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

// Verify shares the existing decode weight caches without running the single-token conv.
Status PrepareVerifyConvWeight(const KdaAttentionInputs& inputs, KdaLayerView& view, void* stream,
                               xpukernel::Context* xpu_ctx, size_t qkv_dim) {
  void*& cast_weight = *view.conv_weight_bf16;
  const void* source = inputs.conv_weight->GetPtr<void>();
  if (cast_weight == nullptr || *view.conv_weight_src != source) {
    if (cast_weight != nullptr) {
      STATUS_CHECK_RETURN(CheckXpu(xpu_wait(static_cast<XPUStream>(stream)), "conv cache reload wait"));
      xpu_free(cast_weight);
      cast_weight = nullptr;
    }
    STATUS_CHECK_RETURN(
        CheckXpu(xpu_malloc(&cast_weight, qkv_dim * kConvWidth * sizeof(bfloat16)), "conv weight allocation"));
    STATUS_CHECK_RETURN(CheckXpu(XpuCast<float, bfloat16>(xpu_ctx, inputs.conv_weight->GetPtr<float>(),
                                                          static_cast<bfloat16*>(cast_weight), qkv_dim * kConvWidth),
                                 "conv weight cast"));
    *view.conv_weight_src = source;
  }
  if (*view.conv_weight_wd_bf16 == nullptr || *view.conv_weight_wd_src != source) {
    STATUS_CHECK_RETURN(PrepareTransposedConvWeight(static_cast<const bfloat16*>(cast_weight), stream,
                                                    *view.conv_weight_wd_bf16, static_cast<int64_t>(qkv_dim)));
    *view.conv_weight_wd_src = source;
  }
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
  // Any non-verify packed forward (decode/prefill) advances the epoch and invalidates unconsumed prefetches.
  ++step_epoch_;
  publish_.prefetch_pending = false;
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

int KdaAttentionLayer::OpenPublish() {
  if (publish_.side != nullptr) return 0;
  XPUStream side = nullptr;
  XPUEvent ready = nullptr;
  XPUEvent done = nullptr;
  XPUEvent prefetch_done = nullptr;
  // Partial failure must not leak the handles it already created: publish_ is only populated on success, so the
  // destructor would never see them.
  const bool ok = xpu_stream_create(&side) == 0 && xpu_event_create(&ready) == 0 && xpu_event_create(&done) == 0 &&
                  xpu_event_create(&prefetch_done) == 0;
  if (!ok) {
    if (side != nullptr) xpu_stream_destroy(side);
    if (ready != nullptr) xpu_event_destroy(ready);
    if (done != nullptr) xpu_event_destroy(done);
    if (prefetch_done != nullptr) xpu_event_destroy(prefetch_done);
    return -1;
  }
  publish_.side = side;
  publish_.ready = ready;
  publish_.done = done;
  publish_.prefetch_done = prefetch_done;
  return 0;
}

void KdaAttentionLayer::DeferVerifyPublish() { defer_verify_publish_ = true; }

void KdaAttentionLayer::JoinDeferredVerifyPublish(void* compute_stream) {
  auto& publish = publish_;
  if (!publish.pending) {
    defer_verify_publish_ = false;
    return;
  }
  if (compute_stream != nullptr) {
    xpu_stream_wait_event(static_cast<XPUStream>(compute_stream), static_cast<XPUEvent>(publish.done));
  }
  publish.pending = false;
  defer_verify_publish_ = false;
}

void KdaAttentionLayer::PrefetchVerifyConvState(void* conv_state, int conv_state_slot_stride,
                                                const Tensor* state_indices, size_t tokens_per_sequence,
                                                size_t state_group_size, void* compute_stream) {
  if (conv_state == nullptr || state_indices == nullptr || compute_stream == nullptr) return;
  ++step_epoch_;
  publish_.prefetch_pending = false;
  const size_t batch = state_indices->GetElementNumber();
  const size_t num_tokens = batch * tokens_per_sequence;
  if (batch == 0 || tokens_per_sequence < 2 || tokens_per_sequence > state_group_size || batch > max_batch_size_ ||
      num_tokens > verify_capacity_ || num_tokens > max_step_token_num_) {
    return;
  }
  if (OpenPublish() != 0) return;
  if (xpu_event_record(static_cast<XPUEvent>(publish_.ready), static_cast<XPUStream>(compute_stream)) != 0 ||
      xpu_stream_wait_event(static_cast<XPUStream>(publish_.side), static_cast<XPUEvent>(publish_.ready)) != 0) {
    return;
  }
  const int64_t channels = static_cast<int64_t>(num_heads_) * head_dim_;
  const int64_t qkv_dim = 3 * channels;
  const int64_t conv_row_bytes = static_cast<int64_t>(kConvStateLen * qkv_dim * sizeof(bfloat16));
  const int64_t rec_row_bytes = static_cast<int64_t>(channels * head_dim_ * sizeof(float));
  const int64_t conv_row_stride_bytes =
      conv_state_slot_stride > 0 ? static_cast<int64_t>(conv_state_slot_stride) * sizeof(bfloat16) : conv_row_bytes;
  XpuKdaVerifyScratchView scratch;
  if (XpuKdaPrepareVerifyScratch(batch, tokens_per_sequence, conv_row_bytes, num_tokens, rec_row_bytes, publish_.side,
                                 &scratch, last_verify_compute_stream_) != 0) {
    return;
  }
  if (XpuKdaRowCopy(static_cast<uint8_t*>(scratch.conv_in), static_cast<const uint8_t*>(conv_state),
                    verify_ids_.GetPtr<int32_t>(), state_indices->GetPtr<int32_t>(), batch, conv_row_bytes,
                    conv_row_stride_bytes, conv_row_bytes, publish_.side) != 0) {
    return;
  }
  if (xpu_event_record(static_cast<XPUEvent>(publish_.prefetch_done), static_cast<XPUStream>(publish_.side)) != 0) {
    return;
  }
  publish_.prefetch_pending = true;
  publish_.prefetch_epoch = step_epoch_;
  publish_.prefetch_conv_state = conv_state;
  publish_.prefetch_indices = state_indices->GetPtr<int32_t>();
  publish_.prefetch_batch = batch;
  publish_.prefetch_steps = tokens_per_sequence;
}

Status KdaAttentionLayer::ForwardVerify(const KdaVerifyInputs& inputs, Tensor* output,
                                        const LayerExecContext& exec_ctx) {
  const auto& common = inputs.common;
  const size_t num_tokens = common.qkv->shape[0];
  const size_t channels = static_cast<size_t>(num_heads_) * head_dim_;
  const size_t qkv_dim = 3 * channels;
  const size_t steps = inputs.tokens_per_sequence;
  output->shape = {num_tokens, num_heads_, head_dim_};
  output->dtype = TYPE_BF16;
  if (num_tokens == 0) return Status();
  const size_t batch = common.state_indices->GetElementNumber();
  if (steps < 2 || steps > inputs.state_group_size || batch * steps != num_tokens || batch > max_batch_size_ ||
      num_tokens > verify_capacity_ || num_tokens > max_step_token_num_ || common.qkv->shape[1] != qkv_dim) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun KDA verify shape does not match the layer");
  }
  if (inputs.state_group_base_rows_host == nullptr || inputs.state_group_base_rows_host_count != batch ||
      (inputs.commit_dst_indices_host != nullptr && inputs.commit_dst_indices_host_count != batch)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun KDA verify requires per-request host group rows");
  }

  Stream& compute_stream =
      exec_ctx.HasStreamOverride() ? *exec_ctx.stream : context_->device->GetPrimaryComputeStream();
  void* stream = compute_stream.Get();
  auto* xpu_ctx = static_cast<xpukernel::Context*>(context_->device->ext->GetXpuKernelContext(stream));
  auto* xdnn_ctx = static_cast<xdnn::Context*>(context_->device->ext->GetXdnnContext(stream));
  KdaWorkspace ws = BindWorkspace(workspace_buffer_->GetPtr<void>(), max_step_token_num_,
                                  std::max(max_batch_size_, static_cast<size_t>(1)), num_heads_, head_dim_);
  KdaLayerView view;
  view.num_heads = num_heads_;
  view.head_dim = head_dim_;
  view.norm_eps = norm_eps_;
  view.conv_weight_bf16 = &conv_weight_bf16_;
  view.conv_weight_src = &conv_weight_src_;
  view.conv_weight_wd_bf16 = &conv_weight_wd_bf16_;
  view.conv_weight_wd_src = &conv_weight_wd_src_;

  // Share the per-step Verify row/cu/commit device upload across all 34 KDA layers on this stream.
  struct VerifyMetaCache {
    size_t steps{0};
    std::vector<int32_t> base_rows;
    std::vector<int32_t> commits_in;
    std::vector<int32_t> rows_host;
    std::vector<int32_t> cu_host;
    std::vector<int32_t> commit_host;
    Tensor rows_dev;
    Tensor cu_dev;
    Tensor commit_dev;
  };
  thread_local VerifyMetaCache vcache;
  const bool use_cache = !exec_ctx.HasStreamOverride();
  bool cache_hit = false;
  if (use_cache && vcache.steps == steps && vcache.base_rows.size() == batch &&
      std::equal(vcache.base_rows.begin(), vcache.base_rows.end(), inputs.state_group_base_rows_host)) {
    if (inputs.commit_dst_indices_host == nullptr) {
      cache_hit = vcache.commits_in.empty();
    } else if (vcache.commits_in.size() == batch &&
               std::equal(vcache.commits_in.begin(), vcache.commits_in.end(), inputs.commit_dst_indices_host)) {
      cache_hit = true;
    }
  }
  const int32_t* verify_rows_ptr = nullptr;
  const int32_t* verify_cu_ptr = nullptr;
  const int32_t* verify_commit_ptr = nullptr;
  size_t commit_count = 0;
  if (cache_hit) {
    verify_rows_ptr = vcache.rows_dev.GetPtr<int32_t>();
    verify_cu_ptr = vcache.cu_dev.GetPtr<int32_t>();
    commit_count = vcache.commit_host.size() / 2;
    verify_commit_ptr = commit_count > 0 ? vcache.commit_dev.GetPtr<int32_t>() : nullptr;
  } else if (use_cache) {
    vcache.steps = steps;
    vcache.base_rows.assign(inputs.state_group_base_rows_host, inputs.state_group_base_rows_host + batch);
    if (inputs.commit_dst_indices_host != nullptr) {
      vcache.commits_in.assign(inputs.commit_dst_indices_host, inputs.commit_dst_indices_host + batch);
    } else {
      vcache.commits_in.clear();
    }
    vcache.rows_host.resize(num_tokens);
    vcache.cu_host.resize(batch + 1);
    for (size_t i = 0; i < batch; ++i) {
      for (size_t t = 0; t < steps; ++t) {
        vcache.rows_host[i * steps + t] = inputs.state_group_base_rows_host[i] + static_cast<int32_t>(t);
      }
      vcache.cu_host[i] = static_cast<int32_t>(i * steps);
    }
    vcache.cu_host[batch] = static_cast<int32_t>(num_tokens);
    vcache.commit_host.clear();
    if (inputs.commit_dst_indices_host != nullptr) {
      for (size_t i = 0; i < batch; ++i) {
        if (inputs.commit_dst_indices_host[i] >= 0) {
          vcache.commit_host.push_back(inputs.state_group_base_rows_host[i] + static_cast<int32_t>(steps) - 1);
        }
      }
      for (size_t i = 0; i < batch; ++i) {
        if (inputs.commit_dst_indices_host[i] >= 0) vcache.commit_host.push_back(inputs.commit_dst_indices_host[i]);
      }
    }
    if (vcache.rows_dev.GetElementNumber() < max_step_token_num_) {
      vcache.rows_dev = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_step_token_num_});
    }
    if (vcache.cu_dev.GetElementNumber() < max_batch_size_ + 1) {
      vcache.cu_dev = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_batch_size_ + 1});
    }
    if (vcache.commit_dev.GetElementNumber() < 2 * max_batch_size_) {
      vcache.commit_dev = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2 * max_batch_size_});
    }
    MemcpyAsync(vcache.rows_dev.GetPtr<void>(), vcache.rows_host.data(), num_tokens * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, compute_stream);
    MemcpyAsync(vcache.cu_dev.GetPtr<void>(), vcache.cu_host.data(), (batch + 1) * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, compute_stream);
    commit_count = vcache.commit_host.size() / 2;
    if (commit_count > 0) {
      MemcpyAsync(vcache.commit_dev.GetPtr<void>(), vcache.commit_host.data(),
                  vcache.commit_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, compute_stream);
    }
    verify_rows_ptr = vcache.rows_dev.GetPtr<int32_t>();
    verify_cu_ptr = vcache.cu_dev.GetPtr<int32_t>();
    verify_commit_ptr = commit_count > 0 ? vcache.commit_dev.GetPtr<int32_t>() : nullptr;
  } else {
    // Scratch is compact [batch, steps]; the pool uses its physical group pitch, even for short chains.
    verify_rows_host_.resize(num_tokens);
    verify_cu_host_.resize(batch + 1);
    for (size_t i = 0; i < batch; ++i) {
      for (size_t t = 0; t < steps; ++t) {
        verify_rows_host_[i * steps + t] = inputs.state_group_base_rows_host[i] + static_cast<int32_t>(t);
      }
      verify_cu_host_[i] = static_cast<int32_t>(i * steps);
    }
    verify_cu_host_[batch] = static_cast<int32_t>(num_tokens);
    MemcpyAsync(verify_rows_.GetPtr<void>(), verify_rows_host_.data(), num_tokens * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, compute_stream);
    MemcpyAsync(verify_cu_.GetPtr<void>(), verify_cu_host_.data(), (batch + 1) * sizeof(int32_t),
                MEMCPY_HOST_TO_DEVICE, compute_stream);

    // Compact [all sources | all destinations], including buckets with only some context commits.
    verify_commit_host_.clear();
    if (inputs.commit_dst_indices_host != nullptr) {
      for (size_t i = 0; i < batch; ++i) {
        if (inputs.commit_dst_indices_host[i] >= 0) {
          verify_commit_host_.push_back(inputs.state_group_base_rows_host[i] + static_cast<int32_t>(steps) - 1);
        }
      }
      for (size_t i = 0; i < batch; ++i) {
        if (inputs.commit_dst_indices_host[i] >= 0) verify_commit_host_.push_back(inputs.commit_dst_indices_host[i]);
      }
    }
    commit_count = verify_commit_host_.size() / 2;
    if (commit_count > 0) {
      MemcpyAsync(verify_commit_.GetPtr<void>(), verify_commit_host_.data(),
                  verify_commit_host_.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE, compute_stream);
    }
    verify_rows_ptr = verify_rows_.GetPtr<int32_t>();
    verify_cu_ptr = verify_cu_.GetPtr<int32_t>();
    verify_commit_ptr = commit_count > 0 ? verify_commit_.GetPtr<int32_t>() : nullptr;
  }
  STATUS_CHECK_RETURN(PrepareVerifyConvWeight(common, view, stream, xpu_ctx, qkv_dim));

  const int64_t conv_row_bytes = static_cast<int64_t>(kConvStateLen * qkv_dim * sizeof(bfloat16));
  const int64_t rec_row_bytes = static_cast<int64_t>(channels * head_dim_ * sizeof(float));
  bool skip_conv_gather = false;
  if (publish_.prefetch_pending) {
    publish_.prefetch_pending = false;
    if (xpu_stream_wait_event(static_cast<XPUStream>(stream), static_cast<XPUEvent>(publish_.prefetch_done)) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun KDA verify could not join conv_state prefetch");
    }
    skip_conv_gather = (publish_.prefetch_epoch == step_epoch_ &&
                        publish_.prefetch_conv_state == common.conv_state &&
                        publish_.prefetch_indices == common.state_indices->GetPtr<int32_t>() &&
                        publish_.prefetch_batch == batch && publish_.prefetch_steps == steps);
  }
  last_verify_compute_stream_ = stream;
  last_verify_used_prefetch_ = skip_conv_gather;
  XpuKdaVerifyScratchView scratch;
  STATUS_CHECK_RETURN(CheckXpu(
      XpuKdaPrepareVerifyScratch(batch, steps, conv_row_bytes, num_tokens, rec_row_bytes, stream, &scratch,
                                 publish_.side),
      "verify scratch allocation"));
  XpuKdaVerifyParams params;
  params.skip_conv_gather = skip_conv_gather;
  params.ctx = xdnn_ctx;
  params.stream = stream;
  params.qkv = common.qkv->GetPtr<bfloat16>();
  params.raw_g = common.forget_gate->GetPtr<bfloat16>();
  params.a_log = common.a_log->GetPtr<float>();
  params.dt_bias = common.dt_bias != nullptr ? common.dt_bias->GetPtr<float>() : nullptr;
  params.output = reinterpret_cast<bfloat16*>(ws.x_fp);
  params.conv_state = common.conv_state;
  params.conv_weight_wd = static_cast<bfloat16*>(conv_weight_wd_bf16_);
  params.conv_row_stride_bytes =
      common.conv_state_slot_stride > 0
          ? static_cast<int64_t>(common.conv_state_slot_stride) * sizeof(bfloat16)
          : conv_row_bytes;
  params.state_len = kConvStateLen;
  params.conv_dim = qkv_dim;
  params.state = common.ssm_state;
  params.state_row_stride_elems =
      common.ssm_state_slot_stride > 0 ? common.ssm_state_slot_stride : static_cast<int64_t>(channels * head_dim_);
  params.state_indices = common.state_indices->GetPtr<int32_t>();
  params.compact_group_indices = verify_ids_.GetPtr<int32_t>();
  params.cu_seqlens = verify_cu_ptr;
  params.num_sequences = batch;
  params.tokens_per_sequence = steps;
  params.num_heads = num_heads_;
  params.head_dim = head_dim_;
  params.num_states = common.num_cache_lines;
  params.scale = 1.f / std::sqrt(static_cast<float>(head_dim_));
  params.lower_bound = gate_lower_bound_.value_or(0.f);
  params.has_dt_bias = params.dt_bias != nullptr;
  params.has_lower_bound = gate_lower_bound_.has_value();
  STATUS_CHECK_RETURN(CheckXpu(
      XpuKdaConvVerify(params, scratch.conv_in, scratch.conv_win, verify_ids_.GetPtr<int32_t>()), "verify conv"));
  STATUS_CHECK_RETURN(SplitConvQkv(xpu_ctx, stream, const_cast<bfloat16*>(params.qkv), num_tokens, qkv_dim, channels,
                                   ws.q, ws.k, ws.v));
  params.q = ws.q;
  params.k = ws.k;
  params.v = ws.v;
  STATUS_CHECK_RETURN(
      CheckXpu(XpuCast<bfloat16, float>(xpu_ctx, common.beta->GetPtr<bfloat16>(), ws.beta, num_tokens * num_heads_),
               "beta cast"));
  params.raw_beta = ws.beta;
  STATUS_CHECK_RETURN(CheckXpu(XpuKdaRecurrentVerify(params, scratch.rec_cache), "verify recurrence"));

  const int64_t rec_stride_bytes = params.state_row_stride_elems * sizeof(float);
  void* publish_stream = stream;
  auto& publish = publish_;
  if (publish.pending &&
      xpu_stream_wait_event(static_cast<XPUStream>(stream), static_cast<XPUEvent>(publish.done)) != 0) {
    return Status(RET_RUNTIME_FAILED, "Kunlun KDA verify could not join the previous state publish");
  }
  publish.pending = false;
  if (defer_verify_publish_) {
    if (OpenPublish() != 0 ||
        xpu_event_record(static_cast<XPUEvent>(publish.ready), static_cast<XPUStream>(stream)) != 0 ||
        xpu_stream_wait_event(static_cast<XPUStream>(publish.side), static_cast<XPUEvent>(publish.ready)) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun KDA verify side stream is unavailable");
    }
    publish_stream = static_cast<XPUStream>(publish.side);
  }
  auto publish_rows = [&](void* dst, const void* src, const int32_t* dst_rows, const int32_t* src_rows, int64_t rows,
                          int64_t row_bytes, int64_t src_stride, int64_t dst_stride, const char* name) {
    return CheckXpu(XpuKdaRowCopy(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), dst_rows, src_rows,
                                  rows, row_bytes, src_stride, dst_stride, publish_stream),
                    name);
  };
  STATUS_CHECK_RETURN(publish_rows(common.conv_state, scratch.conv_win, verify_rows_ptr, nullptr,
                                   num_tokens, conv_row_bytes, conv_row_bytes, params.conv_row_stride_bytes,
                                   "verify conv scatter"));
  STATUS_CHECK_RETURN(publish_rows(common.ssm_state, scratch.rec_cache, verify_rows_ptr, nullptr,
                                   num_tokens, rec_row_bytes, rec_row_bytes, rec_stride_bytes, "verify state scatter"));
  if (commit_count > 0) {
    const int32_t* src_rows = verify_commit_ptr;
    const int32_t* dst_rows = src_rows + commit_count;
    STATUS_CHECK_RETURN(publish_rows(common.ssm_state, common.ssm_state, dst_rows, src_rows, commit_count,
                                     rec_row_bytes, rec_stride_bytes, rec_stride_bytes, "verify state commit"));
    STATUS_CHECK_RETURN(publish_rows(common.conv_state, common.conv_state, dst_rows, src_rows, commit_count,
                                     conv_row_bytes, params.conv_row_stride_bytes, params.conv_row_stride_bytes,
                                     "verify conv commit"));
  }
  if (defer_verify_publish_) {
    if (xpu_event_record(static_cast<XPUEvent>(publish.done), static_cast<XPUStream>(publish.side)) != 0) {
      return Status(RET_RUNTIME_FAILED, "Kunlun KDA verify could not record the state publish");
    }
    publish.pending = true;
  }
  KdaStep st;
  st.num_tokens = num_tokens;
  return RunKdaOutputNorm(common, view, st, ws, xdnn_ctx, output);
}

}  // namespace ksana_llm
