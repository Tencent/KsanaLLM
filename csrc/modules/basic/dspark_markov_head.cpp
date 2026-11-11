/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/dspark_markov_head.h"

namespace ksana_llm {

DSparkMarkovHead::DSparkMarkovHead(const std::string& w1_weight_name, const std::string& w2_weight_name,
                                   const std::string& confidence_weight_name, LayerCreationContext& creation_context,
                                   const LinearComputeBackend& linear_compute_backend)
    : context_(creation_context.context) {
  markov_w1_weight_ = creation_context.base_weight->GetModelWeights(w1_weight_name);
  KLLM_CHECK_WITH_INFO(markov_w1_weight_.dtype == TYPE_BF16, "DSpark markov_w1 embedding requires BF16 weights");
  markov_w2_weight_ = creation_context.base_weight->GetModelWeights(w2_weight_name);
  if (creation_context.runtime_config.enable_adaptive_mtp) {
    confidence_weight_ = creation_context.base_weight->GetModelWeights(confidence_weight_name);
    KLLM_CHECK_WITH_INFO(confidence_weight_.dtype == TYPE_BF16, "DSpark confidence weight requires BF16");
  }
  markov_w2_ = std::make_unique<Linear>(w2_weight_name, creation_context, linear_compute_backend);
  dspark_layer_ = std::make_unique<DSparkLayer>();
  dspark_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
}

Status DSparkMarkovHead::Forward(const uint32_t* token_ids_dev, size_t batch_size, const Tensor& logits_row,
                                 Tensor& out_logits_row, Tensor& scratch, const Tensor& head_hidden,
                                 const Tensor& confidence_out, size_t out_stride) {
  const size_t vocab_size = logits_row.shape[1];
#ifdef ENABLE_KUNLUN
  // Kunlun GEMM uses trans_b=true with the checkpoint layout [V, R].
  const size_t w2_output_width = markov_w2_weight_.shape[0];
#else
  const size_t w2_output_width = markov_w2_weight_.shape[1];
#endif

  // The bias GEMM writes [B, w2_out] rows that ForwardLogitsAdd later reads with the logits row
  // stride (vocab_size); a mismatched w2 output width silently corrupts or overruns the bias.
  KLLM_CHECK_WITH_INFO(w2_output_width == vocab_size,
                       fmt::format("DSpark markov_w2 output width {} != logits row width {}; markov bias row stride "
                                   "would differ from the logits row stride (checkpoint vocab must match the padded "
                                   "vocab, e.g. vocab %% tp == 0)",
                                   w2_output_width, vocab_size));

  // Carve the scratch into non-overlapping embed [B, R] and bias [B, V] regions; keeping the
  // GEMM input and output apart matters because both live in the same buffer.
  Tensor embed = scratch.GetView({batch_size, markov_w1_weight_.shape[1]}, 0);
  Tensor bias = scratch.GetView({batch_size, vocab_size}, batch_size * markov_w1_weight_.shape[1]);

  // markov_w1 lookup (full [V, R] replicated) -> embed: [B, R].
  STATUS_CHECK_RETURN(ForwardEmbed(token_ids_dev, batch_size, embed));

  if (confidence_out.GetPtr<void>() != nullptr && head_hidden.GetPtr<void>() != nullptr) {
    STATUS_CHECK_RETURN(dspark_layer_->ForwardConfidence(
        confidence_out.GetPtr<float>(), head_hidden.GetPtr<void>(), embed.GetPtr<void>(),
        confidence_weight_.GetPtr<void>(), batch_size, head_hidden.shape[1], markov_w1_weight_.shape[1], out_stride));
  }

  // markov_w2 matmul (replicated [V, R] on Kunlun, [R, V] on CUDA) -> bias: [B, V].
  STATUS_CHECK_RETURN(markov_w2_->Forward(embed, bias));

  // out (fp32) = cast<float>(logits bf16) + cast<float>(bias).
  return dspark_layer_->ForwardLogitsAdd(logits_row.GetPtr<void>(), bias.GetPtr<void>(), out_logits_row.GetPtr<float>(),
                                         logits_row.shape[0], logits_row.shape[1]);
}

Status DSparkMarkovHead::ForwardEmbed(const uint32_t* token_ids_dev, size_t batch_size, Tensor& embed_out) {
  const size_t markov_rank = markov_w1_weight_.shape[1];

  STATUS_CHECK_RETURN(dspark_layer_->ForwardMarkovEmbedLookup(embed_out.GetPtr<void>(), token_ids_dev,
                                                              markov_w1_weight_.GetPtr<void>(), batch_size, markov_rank,
                                                              markov_w1_weight_.shape[0]));

  embed_out.shape = {batch_size, markov_rank};
  embed_out.dtype = markov_w1_weight_.dtype;
  return Status();
}

}  // namespace ksana_llm
