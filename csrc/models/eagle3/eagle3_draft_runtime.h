/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "layers/assemble_tokens_hidden_layer.h"
#include "models/eagle3/eagle3_decoder_layer.h"
#include "models/llama/llama_model_config.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "utils/tensor.h"

namespace ksana_llm {

struct Eagle3DraftHead {
  std::unique_ptr<Layernorm> norm;
  std::shared_ptr<Linear> lm_head;
};

class Eagle3DraftRuntime {
 public:
  Status Init(LayerCreationContext& target_creation_context, ModelCreationConfig& target_creation_config,
              const Tensor& compress_cos_sin_cache, Eagle3DraftHead& draft_head);

  int GetAuxSlot(int target_layer_idx) const;
  Status CaptureAuxHidden(int slot, const std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context);
  void MarkAuxHiddenCaptured() { has_unconsumed_aux_hidden_ = true; }

  Status Forward(std::vector<Tensor>& residual_buffer, Tensor& nextn_hidden_idx, bool is_multi_token_forward,
                 ForwardingContext& forwarding_context);

 private:
  Eagle3DraftConfig eagle3_config_;
  std::unique_ptr<LlamaModelConfig> draft_cfg_;
  std::shared_ptr<Eagle3DecoderLayer> layer_;
  std::unique_ptr<AssembleTokensHiddenLayer> gather_layer_;
  // Draft YaRN table: [head_dim, original_max_position_embeddings * factor], inter_data_type.
  Tensor cos_sin_cache_;
  // Holds three different things in sequence within one draft cycle: the target's [T, 3H] aux capture,
  // then the normed embedding buffer, then the chain hidden. After Forward it is the chain hidden.
  Tensor aux_storage_;
  // Widened to max(3H, 2H) because it takes the gather output first and the Llama-MHA 2H
  // attention concat after. Other draft architectures will size this from their own attention input.
  Tensor gathered_storage_;
  // Tracked separately because they differ: one counts the target forward's rows, the other the previous
  // draft step's output rows, and gather derives its stride from whichever view is used.
  size_t aux_hidden_token_num_ = 0;
  size_t chain_hidden_token_num_ = 0;
  bool has_unconsumed_aux_hidden_ = false;
};

}  // namespace ksana_llm
