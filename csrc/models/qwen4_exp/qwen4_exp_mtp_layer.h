/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "layers/assemble_tokens_hidden_layer.h"
#include "models/base/forwarding_context.h"
#include "models/qwen4_exp/qwen4_exp_config.h"
#include "modules/basic/add.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "utils/status.h"

namespace ksana_llm {

class Qwen4ExpDecoderLayer;  // complete in qwen4_exp_model.h

// Qwen4-Exp MTP layer — the `_fuse_residual_linear_shared` path of sglang's
// Qwen4ExpForCausalLMMTP (hc_count > 1):
//
//   emb_norm      = pre_fc_norm_embedding(embeds)          [T, hs]    (Gemma, +1 at load)
//   bank_norm     = pre_fc_norm_hidden(main bank)          [T, hc*hs] (Gemma, +1 at load)
//   encoder       = fc_hidden(bank_norm.view[T*hc, hs])    [T*hc, hs]
//   fused         = (emb_fc + encoder) broadcast over hc   [T, hc*hs]
//     where emb_fc = fc_embedding(emb_norm)                [T, hs]
//
// The broadcast add maps to AddLayer's bias mode: a=[T*hc, hs], b=[T, hs]
// (b row repeats hc consecutive a-rows, bias_stride = hs*hc), matching
// `(input_embeds.unsqueeze(-2) + encoder_inputs).view(orig_shape)`.
//
// The fused bank then runs one bank-mode FA decoder layer
// (mtp.layers.0.* remapped to model.layers.{num_layer}.*), which leaves the
// MTP output bank in the residual for SaveNextStepHiddenBuffer + the mtp
// mixer squeeze (Qwen4ExpMtpDraftModel::ForwardMhcNormLmHead).
class Qwen4ExpMtpLayer {
 public:
  Qwen4ExpMtpLayer(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config,
                   std::shared_ptr<Qwen4ExpDecoderLayer> decoder_layer, uint32_t hc_count);

  ~Qwen4ExpMtpLayer() = default;

  // residual_buffer[0]: token embeds [T, hs] in; fused→decoded bank [T, hc*hs] out.
  Status Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context);

 private:
  std::shared_ptr<Layernorm> pre_fc_norm_embedding_;  // mtp.pre_fc_norm_embedding.weight [hs]
  std::shared_ptr<Layernorm> pre_fc_norm_hidden_;     // mtp.pre_fc_norm_hidden.weight    [hc*hs]
  std::shared_ptr<Linear> fc_embedding_;              // mtp.fc_embedding.weight [hs, hs] replicated
  std::shared_ptr<Linear> fc_hidden_;                 // mtp.fc_hidden.weight    [hs, hs] replicated
  std::shared_ptr<Add> add_;                          // unequal-shape broadcast add
  std::shared_ptr<AssembleTokensHiddenLayer> gather_layer_;  // next-step bank gather
  std::shared_ptr<Qwen4ExpDecoderLayer> decoder_layer_;
  uint32_t hc_count_;
};

}  // namespace ksana_llm
