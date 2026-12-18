/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "configure/dflash_config.h"
#include "models/base/layer_creation_context.h"
#include "modules/basic/linear.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// DFlash2 transition scorer and path sampler. Candidate generation from the
// target lm_head is intentionally a separate stage: this module consumes its
// global top-k ids/unary logits and applies the checkpoint's learned codebooks.
class DFlashCandidateSelector {
 public:
  DFlashCandidateSelector(const DFlashConfig& config, const LayerCreationContext& creation_context);

  // Correctness path over global target-model logits. TP deployments may use
  // CommonModel's existing full-vocabulary gather before this call; a later
  // optimization can replace that with local top-k + O(tp*k) exchange.
  Status ComputeCandidates(const Tensor& logits, Tensor& candidate_ids, Tensor& unary_logits);

  // hidden_states: [batch, slots, hidden]
  // projected_hidden: [batch, slots, selector_rank] BF16 scratch
  // candidate_ids/unary_logits: [batch, slots, top_k]
  // anchor_token_ids: [batch]
  // scores: [batch, slots, top_k, top_k]
  Status BuildLattice(const Tensor& hidden_states, const Tensor& candidate_ids, const Tensor& unary_logits,
                      const Tensor& anchor_token_ids, Tensor& projected_hidden, Tensor& scores);

  // uniforms: [batch, slots], temperatures/greedy: [batch]
  // tokens: [batch, slots], q_rows: [batch, slots, top_k]
  Status SamplePath(const Tensor& scores, const Tensor& candidate_ids, const Tensor& uniforms,
                    const Tensor& temperatures, const Tensor& greedy, Tensor& tokens, Tensor& q_rows);

 private:
  std::shared_ptr<Context> context_;
  size_t hidden_size_ = 0;
  size_t vocab_size_ = 0;
  size_t state_rank_ = 0;
  size_t top_k_ = 0;
  std::unique_ptr<Linear> hidden_projection_;
  Tensor predecessor_codebook_;
  Tensor successor_codebook_;
};

}  // namespace ksana_llm
