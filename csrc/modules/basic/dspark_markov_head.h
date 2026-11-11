/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <string>

#include "layers/dspark_layer.h"
#include "models/base/layer_creation_context.h"
#include "modules/basic/linear.h"

namespace ksana_llm {

// DSpark Markov head: additive logits-bias generator on the DSpark serial path.
//
// Weights are replicated on every TP rank (no TP split):
//   * markov_w1.weight  shape [V, R]
//   * markov_w2.weight  shape [V, R] on Kunlun, [R, V] on CUDA
//   * confidence_head.proj.weight  shape [hidden_dim + R, 1], only required for adaptive MTP
class DSparkMarkovHead {
 public:
  DSparkMarkovHead(const std::string& w1_weight_name, const std::string& w2_weight_name,
                   const std::string& confidence_weight_name, LayerCreationContext& creation_context,
                   const LinearComputeBackend& linear_compute_backend);

  ~DSparkMarkovHead() = default;

  // Full markov bias correction: embed lookup -> w2 matmul -> out = cast<float>(logits) + bias.
  Status Forward(const uint32_t* token_ids_dev, size_t batch_size, const Tensor& logits_row, Tensor& out_logits_row,
                 Tensor& scratch, const Tensor& head_hidden = Tensor(), const Tensor& confidence_out = Tensor(),
                 size_t out_stride = 1);

 private:
  // markov_w1 lookup
  Status ForwardEmbed(const uint32_t* token_ids_dev, size_t batch_size, Tensor& embed_out);

  std::shared_ptr<Context> context_;

  Tensor markov_w1_weight_;
  Tensor markov_w2_weight_;
  Tensor confidence_weight_;
  std::unique_ptr<Linear> markov_w2_;
  std::unique_ptr<DSparkLayer> dspark_layer_;
};

}  // namespace ksana_llm
