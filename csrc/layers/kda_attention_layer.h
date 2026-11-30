/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "layers/base_layer.h"

namespace ksana_llm {

// Tensors shared by the two model-facing KDA execution modes. Keeping this
// contract free of CUDA types lets model code select KDA without depending on
// the NVIDIA kernel ABI; backend-only verify metadata remains in the wrapper.
struct KdaAttentionInputs {
  // Projection outputs and per-layer weights. qkv and beta are BF16 model
  // activations; conv_weight, a_log and dt_bias are FP32 kernel parameters.
  const Tensor* qkv{nullptr};
  const Tensor* forget_gate{nullptr};
  const Tensor* beta{nullptr};
  const Tensor* output_gate{nullptr};
  const Tensor* conv_weight{nullptr};
  const Tensor* a_log{nullptr};
  const Tensor* dt_bias{nullptr};
  const Tensor* norm_weight{nullptr};

  // Direct Cache: one request block holds every local KDA layer. The module
  // indexes that table and passes this layer's window; the layer does not parse
  // the host pointer table. Zero stride keeps the dense kernel fallback.
  void* conv_state{nullptr};
  void* ssm_state{nullptr};
  int num_cache_lines{0};
  DataType ssm_dtype{TYPE_FP32};
  int conv_state_slot_stride{0};
  int ssm_state_slot_stride{0};
  const Tensor* state_indices{nullptr};
};

struct KdaPrefillInputs {
  KdaAttentionInputs common;
  int max_seq_len{0};
  const Tensor* cu_seqlens{nullptr};
  const Tensor* chunk_indices{nullptr};
  const Tensor* chunk_offsets{nullptr};
  const Tensor* has_initial_state{nullptr};
  // Host copies already built for this step. When set, the Kunlun layer does not
  // drain the device to read them back.
  const int32_t* cu_host{nullptr};
  size_t cu_host_count{0};
  const int32_t* state_indices_host{nullptr};
  size_t state_indices_host_count{0};
  const uint8_t* has_initial_state_host{nullptr};
  size_t has_initial_state_host_count{0};
};

struct KdaDecodeInputs {
  KdaAttentionInputs common;
  // Host copy already built for this step. When set, the Kunlun layer does not
  // drain the device to read the same integers back.
  const int32_t* state_indices_host{nullptr};
  size_t state_indices_host_count{0};
};

struct KdaVerifyInputs {
  KdaAttentionInputs common;
  const Tensor* state_group_indices{nullptr};
  const Tensor* cu_seqlens{nullptr};
  size_t tokens_per_sequence{0};
  // Physical lines per request group, taken from mamba_state_buffer.shape[1].
  size_t state_group_size{0};
  // Optional DEVICE INT32 [batch]: canonical physical line for context rows,
  // -1 for verification rows. Null selects the kernel without context commits.
  const Tensor* commit_dst_indices{nullptr};
  // Kunlun builds compact scratch-to-pool row plans from the caller's host mirrors.
  const int32_t* state_group_base_rows_host{nullptr};
  size_t state_group_base_rows_host_count{0};
  const int32_t* commit_dst_indices_host{nullptr};
  size_t commit_dst_indices_host_count{0};
};

struct KdaAttentionLayerParameters : public BaseLayerParameters {
  uint32_t num_heads{0};
  uint32_t head_dim{0};
  std::optional<float> gate_lower_bound{std::nullopt};
  float norm_eps{1e-5f};
};

// The per-step host metadata a KDA step needs. These fields used to travel as six
// separate parameters through ForwardPacked, which is why anything split out of
// that function would have inherited a wide parameter list; grouping them keeps
// the helpers small. The pointers stay owned by the caller.
struct KdaHostMeta {
  const int32_t* cu_host{nullptr};
  size_t cu_host_n{0};
  const int32_t* slots_host{nullptr};
  size_t slots_host_n{0};
  const uint8_t* initial_host{nullptr};
  size_t initial_host_n{0};
};

class KdaAttentionLayer : public BaseLayer {
 public:
#ifdef ENABLE_KUNLUN
  ~KdaAttentionLayer();
#endif
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;

  size_t GetWorkspaceSize() override;

  Status ForwardPrefill(const KdaPrefillInputs& inputs, Tensor* output, const LayerExecContext& exec_ctx = {});
  Status ForwardDecode(const KdaDecodeInputs& inputs, Tensor* output, const LayerExecContext& exec_ctx = {});
  Status ForwardVerify(const KdaVerifyInputs& inputs, Tensor* output, const LayerExecContext& exec_ctx = {});
#ifdef ENABLE_KUNLUN
  // Publish the verify chain's conv and SSM rows on a side stream so o_proj can
  // run on the compute stream. JoinDeferredVerifyPublish waits for that copy.
  void DeferVerifyPublish();
  void JoinDeferredVerifyPublish(void* compute_stream);
  // Prefetch the verify chain's seed conv_state rows into scratch on the side
  // stream while Fused-A / gate projections execute on the compute stream.
  void PrefetchVerifyConvState(void* conv_state, int conv_state_slot_stride, const Tensor* state_indices,
                               size_t tokens_per_sequence, size_t state_group_size, void* compute_stream);
  bool LastVerifyUsedPrefetch() const { return last_verify_used_prefetch_; }
#endif

 private:
  Status ForwardPacked(const KdaAttentionInputs& inputs, bool decode, Tensor* output,
                       const LayerExecContext& exec_ctx, const KdaHostMeta& host_meta = {});

  uint32_t num_heads_{0};
  uint32_t head_dim_{0};
  size_t max_step_token_num_{0};
  size_t max_batch_size_{0};
  // Decode LoD host mirror has a fixed address for all captured batch buckets.
  // Prefill owns separate changing host staging and uses the shared workspace.
  std::vector<int32_t> decode_cu_host_;
  std::vector<int32_t> prefill_initial_i32_;
#ifdef ENABLE_KUNLUN
  Tensor decode_constants_;  // Immutable decode cu_seqlens; never used as scratch.
  Tensor verify_ids_;        // Compact batch positions, independent of physical state groups.
  Tensor verify_cu_;
  Tensor verify_rows_;
  Tensor verify_commit_;
  std::vector<int32_t> verify_cu_host_;
  std::vector<int32_t> verify_rows_host_;
  std::vector<int32_t> verify_commit_host_;
  size_t verify_capacity_{0};
  bool defer_verify_publish_{false};
  bool last_verify_used_prefetch_{false};
  uint64_t step_epoch_{0};
  void* last_verify_compute_stream_{nullptr};
  // Publish of verify state off the compute stream. Owned by the layer, so two layers (or the MTP draft and the
  // main forward) never share one pending event pair, and the side stream is released with the layer.
  struct Publish {
    void* side{nullptr};
    void* ready{nullptr};
    void* done{nullptr};
    void* prefetch_done{nullptr};
    bool pending{false};
    bool prefetch_pending{false};
    uint64_t prefetch_epoch{0};
    const void* prefetch_conv_state{nullptr};
    const int32_t* prefetch_indices{nullptr};
    size_t prefetch_batch{0};
    size_t prefetch_steps{0};
  } publish_;
  // Create the publish stream/events on first use; returns -1 (and stays closed) on failure.
  int OpenPublish();
#endif
  // Conv weight already cast to bf16. xsglang caches the same object
  // (kda_backend.py::_cached_weight_cast): the weight never changes after load,
  // so re-casting it on every forward was a fresh allocation plus the cast for
  // nothing. The cached source pointer invalidates the entry if the weight is
  // reloaded.
  void* conv_weight_bf16_{nullptr};
  const void* conv_weight_src_{nullptr};
  // [width, dim] BF16 copy that the decode conv entry point consumes without its
  // internal transpose. Built lazily on the first pure-decode step.
  void* conv_weight_wd_bf16_{nullptr};
  const void* conv_weight_wd_src_{nullptr};
  std::optional<float> gate_lower_bound_{std::nullopt};
  float norm_eps_{1e-5f};
};

}  // namespace ksana_llm
