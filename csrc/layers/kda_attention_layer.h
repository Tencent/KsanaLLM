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
};

struct KdaDecodeInputs {
  KdaAttentionInputs common;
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
};

struct KdaAttentionLayerParameters : public BaseLayerParameters {
  uint32_t num_heads{0};
  uint32_t head_dim{0};
  std::optional<float> gate_lower_bound{std::nullopt};
  float norm_eps{1e-5f};
};

class KdaAttentionLayer : public BaseLayer {
 public:
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;

  size_t GetWorkspaceSize() override;

  Status ForwardPrefill(const KdaPrefillInputs& inputs, Tensor* output, const LayerExecContext& exec_ctx = {});
  Status ForwardDecode(const KdaDecodeInputs& inputs, Tensor* output, const LayerExecContext& exec_ctx = {});
  Status ForwardVerify(const KdaVerifyInputs& inputs, Tensor* output, const LayerExecContext& exec_ctx = {});

 private:
  uint32_t num_heads_{0};
  uint32_t head_dim_{0};
  size_t max_step_token_num_{0};
  size_t max_batch_size_{0};
  std::optional<float> gate_lower_bound_{std::nullopt};
  float norm_eps_{1e-5f};
};

}  // namespace ksana_llm
