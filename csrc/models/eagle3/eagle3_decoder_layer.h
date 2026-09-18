/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "models/base/layer_creation_context.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

class ForwardingContext;
struct Eagle3DraftConfig;

// Decoder-layer interface for an EAGLE3 draft block. Aux capture, gather and chain hidden stay in
// Eagle3DraftRuntime; attention-family siblings implement this.
class Eagle3DecoderLayer {
 public:
  virtual ~Eagle3DecoderLayer() = default;

  // @param residual_buffer  On entry, the draft token embeddings [T, hidden_size]. On exit, the layer
  //                         output, which is both the hidden state the next draft step chains from and
  //                         the input to the draft's final norm + lm_head.
  // @param aux_hidden       When `consumes_aux_hidden`, the concatenated target residual streams
  //                         [T, aux_layer_inputs * hidden_size]. Otherwise the previous step's chain
  //                         hidden [T, hidden_size].
  // @param consumes_aux_hidden  True on the first draft step after a target forward, which is the only
  //                             step whose input needs `fc`. Later steps chain from their own output.
  // @param normed_embed_buffer  Caller-owned [T, hidden_size] buffer. This is the aux_storage prefix,
  //                             free after gather, used as the left-hand concat input.
  // @param attention_input_buffer  Caller-owned attention-input buffer. Llama-MHA uses [T, 2 * hidden_size].
  virtual Status Forward(std::vector<Tensor>& residual_buffer, const Tensor& aux_hidden, Tensor& normed_embed_buffer,
                         Tensor& attention_input_buffer, bool consumes_aux_hidden, bool is_multi_token_forward,
                         ForwardingContext& forwarding_context) = 0;
};

std::shared_ptr<Eagle3DecoderLayer> CreateEagle3DecoderLayer(const Eagle3DraftConfig& eagle3_config, int layer_idx,
                                                             LayerCreationContext& draft_creation_context,
                                                             ModelCreationConfig& draft_creation_config);

}  // namespace ksana_llm
