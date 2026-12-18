/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "layers/cast_layer.h"
#include "layers/compressor_layer.h"
#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "modules/basic/linear.h"

namespace ksana_llm {

class CpCommunicator;

// CompressorV41 module for DeepSeek-V4.1 token compression (ratios 1 and 2).
class CompressorV41 {
 public:
  CompressorV41(int layer_idx, const LayerCreationContext& creation_context,
                const ModelCreationConfig& model_creation_config);

  ~CompressorV41() = default;

  // Full forward pass:
  //   ratio 1: kv_compressed_output = C1_store(wkv(x))          [T, head_dim]
  //   ratio 2: kv_compressed_output = C2(wkv_gate(x) -> state dtype) [T, head_dim]
  // Inputs:
  //   - x: hidden states [total_tokens, hidden_dim]
  //   - workspace: intermediate buffer for the projection and its optional FP32 cast
  // Outputs:
  //   - kv_compressed_output: [total_tokens, head_dim] (token layout);
  //     holds the published pre-RoPE latent for the indexer's wk.
  Status Forward(const Tensor& x, const Tensor& workspace, Tensor& kv_compressed_output,
                 ForwardingContext& forwarding_context, const Tensor* projected_input = nullptr);

  Status Project(const Tensor& x, Tensor& output) { return proj_->Forward(x, output); }

#ifdef ENABLE_KUNLUN
  Status NormalizeProjectedC1(const Tensor& projected, Tensor& latent) {
    if (projected.shape[0] == 0) return Status();
    return compressor_layer_->NormalizeC1(projected, norm_weight_, latent);
  }
  // Fields were projected/normalized on SP token owners and gathered once.
  Status ForwardPcpPrepared(const Tensor& full_projection, const Tensor& workspace, Tensor& compressed,
                            CpCommunicator& communicator, ForwardingContext& context);
  Status ForwardPcp(const Tensor& projected, const Tensor& projection_scratch, const Tensor& workspace,
                    Tensor& compressed, CpCommunicator& communicator, ForwardingContext& forwarding_context);
#endif

 private:
#ifdef ENABLE_KUNLUN
  Status ForwardPcpImpl(const Tensor& projected, const Tensor& projection_scratch, const Tensor& workspace,
                        Tensor& compressed, CpCommunicator& communicator, ForwardingContext& context, bool prepared);
#endif
  const int local_layer_idx_;
  const uint32_t compress_ratio_;    // 1 or 2
  const uint32_t head_dim_;          // always 512 (V4.1 compressed head)
  const DataType compressor_dtype_;  // internal state dtype (fp32 or bf16)

  // ratio 1: wkv [hidden_size -> head_dim]
  // ratio 2: wkv_gate [hidden_size -> 2 * head_dim], row | kv | score |
  std::unique_ptr<Linear> proj_;

  // compress + norm + rope + store entries
  std::unique_ptr<CompressorLayer> compressor_layer_;

  // bf16 -> fp32 cast for the pooling input (ratio 2, fp32 state only)
  std::unique_ptr<CastLayer> cast_layer_;

  Tensor norm_weight_;  // the fused RMSNorm weight
};

}  // namespace ksana_llm
