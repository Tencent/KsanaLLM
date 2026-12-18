/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/eagle3/eagle3_llama_decoder_layer.h"

#include <memory>
#include <vector>

#include "fmt/core.h"
#include "runtime/profile_metrics.h"
#include "utils/logger.h"

namespace ksana_llm {

Eagle3LlamaDecoderLayer::Eagle3LlamaDecoderLayer(int layer_idx, LayerCreationContext& draft_creation_context,
                                                 ModelCreationConfig& draft_creation_config) {
  const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  const float norm_eps = draft_creation_config.layernorm_config.layernorm_eps;

  // `fc`, `norm` and `lm_head` live outside the draft's single decoder layer and carry the eagle3. prefix
  // assigned by the draft weight mapping, because their unprefixed names collide with the target's.
  fc_ = std::make_shared<Linear>("eagle3.fc.weight", draft_creation_context,
                                 draft_creation_config.attn_config.layer_info.quant_backend);

  input_layernorm_ =
      std::make_shared<Layernorm>(layer_prefix + ".input_layernorm.weight", norm_eps, draft_creation_context);
  hidden_norm_ = std::make_shared<Layernorm>(layer_prefix + ".hidden_norm.weight", norm_eps, draft_creation_context);

  concat_layer_ = std::make_shared<ConcatLayer>();
  // Concatenate along the feature dimension, giving attention its 2 * hidden_size input.
  concat_layer_->Init({size_t{1}}, draft_creation_context.runtime_config, draft_creation_context.context,
                      draft_creation_context.rank);

  copy_layer_ = std::make_shared<CopyLayer>();
  copy_layer_->Init({}, draft_creation_context.runtime_config, draft_creation_context.context,
                    draft_creation_context.rank);

  // The draft is neox-style with full-dimension RoPE and no QKV bias; its fused QKV weight is stored under
  // the name MultiHeadAttention derives from layer_idx, so the module works unchanged despite the input
  // being twice as wide as usual -- the BF16 matmul takes its shapes from the tensors, not from
  // hidden_units.
  mha_ = std::make_shared<MultiHeadAttention>(layer_idx, /*is_neox=*/true, /*add_qkv_bias=*/false,
                                              /*use_qk_norm=*/false, draft_creation_context, draft_creation_config);
  mlp_ = std::make_shared<TwoLayeredFFN>(layer_idx, draft_creation_context, draft_creation_config);

  post_attention_add_norm_ = std::make_shared<FusedAllReduceNormAdd>(layer_prefix + ".post_attention_layernorm.weight",
                                                                     norm_eps, draft_creation_context);
  // Reuses the same weight because this call only all-reduces and adds; the norm is switched off at the
  // call site. FusedAllReduceNormAdd selects its residual variant from the weight name, and
  // "post_attention" is the variant that adds into the residual buffer.
  post_mlp_add_ = std::make_shared<FusedAllReduceNormAdd>(layer_prefix + ".post_attention_layernorm.weight", norm_eps,
                                                          draft_creation_context);
}

Status Eagle3LlamaDecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const Tensor& aux_hidden,
                                        Tensor& normed_embed_buffer, Tensor& attention_input_buffer,
                                        bool consumes_aux_hidden, bool is_multi_token_forward,
                                        ForwardingContext& forwarding_context) {
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);

  // Normalise the embeddings first, while residual_buffer still holds them: the next step overwrites it
  // with the hidden state, which is what the residual connection uses.
  STATUS_CHECK_RETURN(input_layernorm_->Forward(residual_buffer[0], normed_embed_buffer));

  if (consumes_aux_hidden) {
    // `fc` is replicated across ranks, so every rank produces the same hidden state and no all-reduce is
    // needed before it is used as the residual.
    STATUS_CHECK_RETURN(fc_->Forward(aux_hidden, residual_buffer));
  } else {
    // Later draft steps chain from their own previous output. Copying it into residual_buffer keeps the
    // rest of this function identical between the two cases. CopyLayer launches a copy kernel on KUNLUN,
    // where a DMA MemcpyAsync is not ordered against this stream's surrounding kernels.
    STATUS_CHECK_RETURN(copy_layer_->Forward(&aux_hidden, &residual_buffer[0]));
  }

  // reduce_buffer is free until attention writes into it, so it can hold the normed hidden state.
  STATUS_CHECK_RETURN(hidden_norm_->Forward(residual_buffer[0], reduce_buffer_tensors[0]));
  STATUS_CHECK_RETURN(static_cast<ConcatLayer*>(concat_layer_.get())
                          ->Forward(&normed_embed_buffer, &reduce_buffer_tensors[0], &attention_input_buffer));

  // MHA consumes the caller-owned 2H concat and returns to H-wide global buffers after its QKV projection.
  std::vector<Tensor> attention_input_tensors = {attention_input_buffer};

  MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, attn_t);
  STATUS_CHECK_RETURN(
      mha_->Forward(attention_input_tensors, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
  MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kAttn, attn_t);

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  // residual_buffer += attention output, then normalise into hidden_buffer_0 for the MLP.
  if (forwarding_context.GetModelCommunicator()) {
    STATUS_CHECK_RETURN(post_attention_add_norm_->Forward(reduce_buffer_tensors, residual_buffer,
                                                          hidden_buffer_tensors_0, is_multi_token_forward,
                                                          forwarding_context, /*need_add_residual=*/true,
                                                          /*need_apply_norm=*/true));
  } else {
    CREATE_BUFFER_SCOPE(attention_output_tensors, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
    // Without TP reduction CommonAttention leaves o_proj in the caller vector and the external scratch in
    // hidden_buffer_1; swap them back so the managed buffer keeps its physical allocation after this call.
    std::swap(attention_output_tensors, attention_input_tensors);
    // Without a TP collective the unfused add+norm reads the attention output from `output_tensors`, so it
    // must be given the vector that holds o_proj; hidden_buffer_0 still holds an unrelated stale tensor.
    STATUS_CHECK_RETURN(post_attention_add_norm_->Forward(reduce_buffer_tensors, residual_buffer,
                                                          attention_output_tensors, is_multi_token_forward,
                                                          forwarding_context, /*need_add_residual=*/true,
                                                          /*need_apply_norm=*/true));
    // The MLP consumes hidden_buffer_0 and keeps hidden_buffer_1 as its scratch, so move the normalised
    // hidden state there; handing it hidden_buffer_1 itself would alias its own scratch.
    std::swap(hidden_buffer_tensors_0, attention_output_tensors);
  }

  MODEL_PERF_OP_BEGIN(forwarding_context.current_forward_metrics, ffn_t);
  STATUS_CHECK_RETURN(
      mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
  MODEL_PERF_OP_END(forwarding_context.current_forward_metrics, ForwardProfileOp::kFfn, ffn_t);

  // residual_buffer += MLP output and stop there: the draft's final norm is applied once by the caller
  // before lm_head, and the unnormed sum is what the next draft step chains from.
  STATUS_CHECK_RETURN(post_mlp_add_->Forward(reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0,
                                             is_multi_token_forward, forwarding_context,
                                             /*need_add_residual=*/true, /*need_apply_norm=*/false));
  return Status();
}

}  // namespace ksana_llm
