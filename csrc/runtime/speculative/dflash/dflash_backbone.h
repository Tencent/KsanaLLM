/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "configure/dflash_config.h"
#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "modules/basic/add_norm.h"
#include "modules/basic/linear.h"
#include "runtime/speculative/dflash/dflash_candidate_selector.h"
#include "runtime/speculative/dflash/dflash_context_projector.h"
#include "runtime/speculative/dflash/dflash_decoder_layer.h"

namespace ksana_llm {

// Standalone DFlash transformer backbone. Decoder input is the target model's
// embedding of [anchor_token, mask_token, ...]. Packed target hidden features
// are projected separately and used only to materialize the draft KV cache.
class DFlashBackbone {
 public:
  DFlashBackbone(const DFlashConfig& config, LayerCreationContext& creation_context,
                 ModelCreationConfig& model_creation_config);

  Status ProjectTargetHidden(const Tensor& target_hidden, Tensor& projected, Tensor& output);

  // Project all draft layers' context KV with one GEMM, then normalize and
  // rotate every layer's K in one device launch. Output layout is
  // [tokens, layers, K | V].
  Status ProjectContextKv(const Tensor& context_hidden, const Tensor& positions, Tensor& stacked_kv,
                          ForwardingContext& forwarding_context);

  Status Forward(const Tensor& input_embeddings, std::vector<Tensor>& output, DFlashDecoderWorkspace& workspace,
                 bool is_multi_token_forward, ForwardingContext& forwarding_context);

  // Convenience entry backed by one persistent scratch allocation shared by
  // all layers. The returned tensor remains valid until the next Forward.
  Status Forward(const Tensor& input_embeddings, std::vector<Tensor>& output, bool is_multi_token_forward,
                 ForwardingContext& forwarding_context);

  DFlashCandidateSelector& CandidateSelector() { return *candidate_selector_; }

 private:
  DFlashDecoderWorkspace BuildWorkspaceViews() const;

  DFlashConfig config_;
  size_t max_token_num_ = 0;
  size_t tensor_parallel_size_ = 0;
  Tensor workspace_storage_;
  std::unique_ptr<DFlashContextProjector> context_projector_;
  std::unique_ptr<Linear> context_kv_proj_;
  Tensor context_k_norm_weight_;
  std::unique_ptr<DFlashCandidateSelector> candidate_selector_;
  std::vector<std::unique_ptr<DFlashDecoderLayer>> layers_;
  std::shared_ptr<AddNorm> final_add_norm_;
};

}  // namespace ksana_llm
