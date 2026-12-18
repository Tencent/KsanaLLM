/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "layers/concat_layer.h"
#include "layers/copy_layer.h"
#include "models/base/layer_creation_context.h"
#include "models/eagle3/eagle3_decoder_layer.h"
#include "modules/attention/multihead_attention.h"
#include "modules/basic/all_reduce_fused_norm_add.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "modules/ffn/two_layered_ffn.h"

namespace ksana_llm {

// The EAGLE3 Llama-MHA draft decoder layer (`LlamaForCausalLMEagle3`).
//
// Llama in the name is the draft block, not the target: the same draft ships against Qwen, GLM and
// DeepSeek. A later MLA draft is a sibling Eagle3DecoderLayer, not a branch here. The only
// target-dependent piece of EAGLE3 is the aux hidden capture, which stays in the target's model.
//
// It differs from SimpleDecoderLayer in three ways, which is why that class cannot be reused:
//   - two input norms instead of one: the token embedding and the incoming hidden state are normed
//     separately, with separate weights, and concatenated. Attention therefore consumes 2 * hidden_size.
//   - an `fc` projection that reduces the concatenated aux hidden states to one hidden_size.
//   - the residual is `fc`'s output, not the normed embedding, so the pre-attention fused add+norm path
//     does not apply.
class Eagle3LlamaDecoderLayer : public Eagle3DecoderLayer {
 public:
  // `draft_creation_context` and `draft_creation_config` must be built from FillEagle3DraftModelConfig,
  // not from the target's: ModelCreationConfig::Init derives the whole attention geometry from a single
  // BaseModelConfig, and the target's would silently give the draft MLA head dimensions and the wrong RoPE.
  Eagle3LlamaDecoderLayer(int layer_idx, LayerCreationContext& draft_creation_context,
                          ModelCreationConfig& draft_creation_config);
  ~Eagle3LlamaDecoderLayer() override = default;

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
  // @param attention_input_buffer  Caller-owned [T, 2 * hidden_size] buffer. Keeping concat outside the
  //                                global forwarding buffers lets their Eagle3 contribution return to H.
  Status Forward(std::vector<Tensor>& residual_buffer, const Tensor& aux_hidden, Tensor& normed_embed_buffer,
                 Tensor& attention_input_buffer, bool consumes_aux_hidden, bool is_multi_token_forward,
                 ForwardingContext& forwarding_context) override;

 private:
  // Reduces the concatenated aux hidden states to one hidden_size. Replicated rather than sharded, so its
  // output needs no all-reduce.
  std::shared_ptr<Linear> fc_;
  std::shared_ptr<Layernorm> input_layernorm_;
  std::shared_ptr<Layernorm> hidden_norm_;
  std::shared_ptr<BaseLayer> concat_layer_;
  // Kernel-based device copy on KUNLUN (DMA MemcpyAsync is unordered against kernels); plain MemcpyAsync elsewhere.
  std::shared_ptr<CopyLayer> copy_layer_;
  std::shared_ptr<MultiHeadAttention> mha_;
  std::shared_ptr<TwoLayeredFFN> mlp_;
  // All-reduce + residual add (+ norm) after attention and after the MLP respectively.
  std::shared_ptr<FusedAllReduceNormAdd> post_attention_add_norm_;
  std::shared_ptr<FusedAllReduceNormAdd> post_mlp_add_;
};

}  // namespace ksana_llm
