/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <type_traits>

#include "layers/assemble_tokens_hidden_layer.h"
#include "layers/concat_layer.h"
#include "models/base/forwarding_context.h"
#include "models/common/simple_decoder_layer.h"
#include "models/communicator/tp_communicator.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "utils/status.h"

namespace ksana_llm {

class Qwen35MoeDecoderLayer;  // forward decl; complete at instantiation (qwen3_5_moe_model.h)

// Qwen35MtpLayer — single MTP (multi-token prediction) layer for Qwen3.5/3.6
// (dense or MoE decoder). Mirrors DeepSeekV3MtpLayer structure, adapted to
// Qwen3.5 weight naming:
//   pre_fc_norm_embedding / pre_fc_norm_hidden / mtp.fc / mtp.layers.0 (FA) / mtp.norm.
// This layer returns after the FA decoder layer. The parent-owned mtp.norm runs
// in the draft model's ForwardMhcNormLmHead, followed by CommonModel::LmHeadPost
// for row gathering and logits projection.
//
// DecoderLayerT = SimpleDecoderLayer (dense) or Qwen35MoeDecoderLayer (MoE);
// only the trailing decoder-layer call differs, dispatched via if constexpr.
template <typename DecoderLayerT>
class Qwen35MtpLayer {
 public:
  Qwen35MtpLayer(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config,
                  std::shared_ptr<DecoderLayerT> decoder_layer) {
    // Qwen3.5 MTP weight naming (kept under mtp.*, not remapped to model.layers.*):
    //   mtp.pre_fc_norm_embedding / mtp.pre_fc_norm_hidden / mtp.fc / mtp.norm.
    // The mtp.layers.0.* subtree was remapped to model.layers.{num_layer}.* by the
    // weight loader, so decoder_layer_ (built with layer_idx = num_layer) loads its
    // self_attn / mlp / layernorm normally.
    const float eps = creation_context.base_cfg->layernorm_eps;
    pre_fc_norm_ = std::make_shared<Layernorm>("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
                                              eps, creation_context);

    concat_layer_ = std::make_shared<ConcatLayer>();
    concat_layer_->Init({size_t{1}}, creation_context.runtime_config, creation_context.context, creation_context.rank);

    gather_layer_ = std::make_shared<AssembleTokensHiddenLayer>();
    gather_layer_->Init({}, creation_context.runtime_config, creation_context.context, creation_context.rank);

    // mtp.fc.weight [H, 2H]: concat(emb_norm, hidden_norm) -> H.
    fc_ = std::make_shared<Linear>("mtp.fc.weight", creation_context,
                                   model_creation_config.attn_config.layer_info.quant_backend);

    decoder_layer_ = decoder_layer;
    tp_comm_ = std::make_shared<TpCommunicator>();
  }

  ~Qwen35MtpLayer() = default;

  Status Forward(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) {
    auto& mtp_hidden_buffer = forwarding_context.GetForwardingBuffers()->GetNextStepHiddenBuffer();
    const auto& model_input = forwarding_context.GetModelInput();
    {
      CREATE_BUFFER_SCOPE(shared_buffer, forwarding_context.GetForwardingBuffers()->shared_buffer);

      // Gather first so both paths share token count for fused RMSNorm.
      STATUS_CHECK_RETURN(static_cast<AssembleTokensHiddenLayer*>(gather_layer_.get())
                              ->Forward(&mtp_hidden_buffer[0],
                                        model_input->GetEffectiveNextNGatherIdxTensor(), &shared_buffer[0]));
      STATUS_CHECK_RETURN(pre_fc_norm_->ForwardParallel(residual_buffer[0], shared_buffer[0], residual_buffer[0],
                                                        mtp_hidden_buffer[0]));

      // Concat [emb_norm || hidden_norm] -> [2H].
      STATUS_CHECK_RETURN(static_cast<ConcatLayer*>(concat_layer_.get())
                              ->Forward(&residual_buffer[0], &mtp_hidden_buffer[0], &shared_buffer[0]));

      // mtp.fc: [2H] -> [H/TP] (ColPara + transpose). AllGather -> [T, H] for decoder.
      STATUS_CHECK_RETURN(fc_->Forward(shared_buffer[0], residual_buffer[0]));
      STATUS_CHECK_RETURN(tp_comm_->AllGather(residual_buffer[0], mtp_hidden_buffer[0], forwarding_context));
    }

    const bool is_multi_token_forward = model_input->multi_token_request_num > 0;
    if constexpr (std::is_same_v<DecoderLayerT, SimpleDecoderLayer>) {
      STATUS_CHECK_RETURN(decoder_layer_->Forward(residual_buffer, is_multi_token_forward, forwarding_context));
    } else {
      // MoE decoder is is_full_attn=true: the GDN branch never runs, but the
      // Forward signature still requires the GDN meta (取 model_input 的实例)。
      auto* shared_meta =
          static_cast<Qwen35SharedAttentionMeta*>(model_input->shared_attention_meta.get());
      auto* flash_meta = static_cast<Qwen35FlashAttentionMeta*>(model_input->flash_meta.get());
      STATUS_CHECK_RETURN(decoder_layer_->Forward(residual_buffer, is_multi_token_forward, forwarding_context,
                                                  *shared_meta, *flash_meta));
    }
    return Status();
  }

 private:
  std::shared_ptr<Layernorm> pre_fc_norm_;
  std::shared_ptr<ConcatLayer> concat_layer_;
  std::shared_ptr<Linear> fc_;
  std::shared_ptr<BaseLayer> gather_layer_;
  std::shared_ptr<DecoderLayerT> decoder_layer_;
  // mtp.fc is ColPara (split dim0 + transpose): each rank outputs [T, H/TP].
  // AllGather reassembles [T, H] before the decoder layer.
  std::shared_ptr<TpCommunicator> tp_comm_;
};

}  // namespace ksana_llm
