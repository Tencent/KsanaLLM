/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen4_exp/qwen4_exp_mtp_layer.h"

#include <memory>
#include <utility>
#include <vector>

#include "models/qwen4_exp/qwen4_exp_model.h"
#include "utils/logger.h"

namespace ksana_llm {

Qwen4ExpMtpLayer::Qwen4ExpMtpLayer(LayerCreationContext& creation_context,
                                   ModelCreationConfig& model_creation_config,
                                   std::shared_ptr<Qwen4ExpDecoderLayer> decoder_layer, uint32_t hc_count)
    : decoder_layer_(std::move(decoder_layer)), hc_count_(hc_count) {
  // Gemma (1+w) semantics are applied at load (LoadShiftedNormWeight in the
  // base qwen3_5 loader handles mtp.pre_fc_norm_*), so plain norms here.
  const float eps = creation_context.base_cfg->layernorm_eps;
  pre_fc_norm_embedding_ = std::make_shared<Layernorm>("mtp.pre_fc_norm_embedding.weight", eps, creation_context);
  pre_fc_norm_hidden_ = std::make_shared<Layernorm>("mtp.pre_fc_norm_hidden.weight", eps, creation_context);

  // Replicated [in, out] projections (loader Permute2D'd the HF [out, in]).
  fc_embedding_ = std::make_shared<Linear>("mtp.fc_embedding.weight", creation_context,
                                           model_creation_config.attn_config.layer_info.quant_backend);
  fc_hidden_ = std::make_shared<Linear>("mtp.fc_hidden.weight", creation_context,
                                        model_creation_config.attn_config.layer_info.quant_backend);

  add_ = std::make_shared<Add>(creation_context);
  gather_layer_ = std::make_shared<AssembleTokensHiddenLayer>();
  gather_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);
}

Status Qwen4ExpMtpLayer::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) {
  auto& mtp_hidden_buffer = forwarding_context.GetForwardingBuffers()->GetNextStepHiddenBuffer();
  const auto& model_input = forwarding_context.GetModelInput();

  const int64_t rows = static_cast<int64_t>(residual_buffer[0].shape[0]);  // draft tokens T
  const int64_t hs = static_cast<int64_t>(residual_buffer[0].shape[1]);    // dense hidden size

  // emb_norm = pre_fc_norm_embedding(embeds) — in-place on the [T, hs] embeds
  // the kNextN entry (MtpDecoder Step 1 / engine CommonModel::Forward) left in
  // the residual.
  STATUS_CHECK_RETURN(pre_fc_norm_embedding_->Forward(residual_buffer[0], residual_buffer[0]));

  {
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
    CREATE_BUFFER_SCOPE(shared_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);

    // emb_fc = fc_embedding(emb_norm) -> [T, hs] (replicated linear).
    STATUS_CHECK_RETURN(fc_embedding_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0]));

    // Gather the main model's last hidden BANK at the draft positions:
    // [T_saved, hc*hs] -> [T, hc*hs] into the bank-width shared buffer.
    STATUS_CHECK_RETURN(static_cast<AssembleTokensHiddenLayer*>(gather_layer_.get())
                            ->Forward(&mtp_hidden_buffer[0], model_input->GetEffectiveNextNGatherIdxTensor(),
                                      &shared_buffer_tensors[0]));

    // bank_norm = pre_fc_norm_hidden(bank) — the [hc*hs] norm.  Written back
    // into the next-step buffer (its pre-norm content is dead after the
    // gather; MtpDecoder Step 3 re-saves the draft output bank there once this
    // layer finishes).
    STATUS_CHECK_RETURN(pre_fc_norm_hidden_->Forward(shared_buffer_tensors[0], mtp_hidden_buffer[0]));

    // encoder = fc_hidden(bank_norm viewed [T*hc, hs]) -> [T*hc, hs], staged
    // across the full bank-width region of the residual (its dense embed
    // prefix is dead once fc_embedding consumed it above).
    mtp_hidden_buffer[0].shape = {static_cast<size_t>(rows * hc_count_), static_cast<size_t>(hs)};
    residual_buffer[0].shape = {static_cast<size_t>(rows * hc_count_), static_cast<size_t>(hs)};
    STATUS_CHECK_RETURN(fc_hidden_->Forward(mtp_hidden_buffer[0], residual_buffer[0]));

    // fused = encoder + emb_fc, broadcast over hc (AddLayer bias mode: b row t
    // repeats over hc consecutive a rows == `(emb.unsqueeze(-2) +
    // encoder.view(T, hc, hs)).view(orig)`), in-place on a.
    STATUS_CHECK_RETURN(add_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0], residual_buffer));
  }

  // Fused bank [T, hc*hs] -> the bank-mode FA+MoE decoder layer (no PLE:
  // sglang clears ple_layer_ids for the MTP config).
  residual_buffer[0].shape = {static_cast<size_t>(rows), static_cast<size_t>(hs * hc_count_)};
  const bool is_multi_token_forward = model_input->multi_token_request_num > 0;
  auto* shared_meta =
      static_cast<Qwen35SharedAttentionMeta*>(model_input->shared_attention_meta.get());
  auto* flash_meta = static_cast<Qwen35FlashAttentionMeta*>(model_input->flash_meta.get());
  STATUS_CHECK_RETURN(decoder_layer_->Forward(residual_buffer, is_multi_token_forward, forwarding_context,
                                              *shared_meta, *flash_meta, nullptr));
  return Status();
}

}  // namespace ksana_llm
