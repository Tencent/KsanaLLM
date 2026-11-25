/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/qwen3_5/qwen3_5_model.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "configure/context.h"
#include "executor/inflight_resource.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta_creator.h"
#include "models/qwen3_5/attention_meta/qwen3_5_compressor_slot_resource.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "models/qwen3_5/qwen3_5_mtp_draft_model.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

// ===== Qwen35DecoderLayer =====

Qwen35DecoderLayer::Qwen35DecoderLayer(int layer_idx, bool is_full_attn, LayerCreationContext& creation_context,
                                       ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx), is_full_attn_(is_full_attn) {
  const BaseModelConfig& model_config = *creation_context.base_cfg;
  const float layernorm_eps = model_config.layernorm_eps;

  if (is_full_attn_) {
    // Full-attention layer: standard SimpleDecoderLayer (language_model. prefix
    // stripped, keys aligned to common modules).
    const bool is_neox = true;
    const bool add_qkv_bias = model_config.enable_add_qkv_bias;
    full_attention_ =
        std::make_shared<SimpleDecoderLayer>(layer_idx, is_neox, add_qkv_bias, creation_context, model_creation_config);
    return;
  }

  // DeltaNet module（投影 + kernel layer）。The weight loader strips the
  // language_model. prefix, so the tensor key is model.layers.{idx}.linear_attn.*
  // per-rank 几何由 module 从 model_config.gdn + attn_tp 内嵌现算。
  deltanet_ = std::make_shared<GatedDeltaNetAttention>(layer_idx, creation_context, model_creation_config);

  const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  mlp_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config);
  pre_attn_norm_ = std::make_shared<FusePreAttentionAddNorm>(layer_prefix + ".input_layernorm.weight", layernorm_eps,
                                                             creation_context);
  fused_pre_attn_norm_ = std::make_shared<FusedAllReduceNormAdd>(layer_prefix + ".input_layernorm.weight",
                                                                 layernorm_eps, creation_context);
  fused_post_attn_norm_ = std::make_shared<FusedAllReduceNormAdd>(layer_prefix + ".post_attention_layernorm.weight",
                                                                  layernorm_eps, creation_context);

  // 延迟残差规则同 SimpleDecoderLayer：非首层在 attn 前折上层层残差，非末层把
  // MLP 残差延迟到下一层入层 norm。
  if (layer_idx != creation_context.pipeline_config.lower_layer_idx) {
    need_add_residual_before_attn_ = true;
  }
  if (layer_idx != creation_context.pipeline_config.upper_layer_idx) {
    need_add_residual_after_mlp_ = false;
  }
}

Status Qwen35DecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                   ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                                   Qwen35FlashAttentionMeta& flash) {
  if (is_full_attn_) {
    return full_attention_->Forward(residual_buffer, is_multi_token_forward, forwarding_context);
  }

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);

  if (need_add_residual_before_attn_) {
    STATUS_CHECK_RETURN(fused_pre_attn_norm_->Forward(reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0,
                                                      is_multi_token_forward, forwarding_context,
                                                      /*need_add_residual=*/true));
  } else {
    STATUS_CHECK_RETURN(pre_attn_norm_->Forward(hidden_buffer_tensors_0, residual_buffer,
                                                /*need_add_residual_before_attn=*/false));
  }

  // module：投影 GEMM → kernel layer → out_proj。TP1 时 out_proj 直接写
  // hidden_buffer_0（module 内处理），无需额外拷贝。
  STATUS_CHECK_RETURN(
      deltanet_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context, shared, flash));

  STATUS_CHECK_RETURN(fused_post_attn_norm_->Forward(reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0,
                                                     is_multi_token_forward, forwarding_context,
                                                     /*need_add_residual=*/true));

  STATUS_CHECK_RETURN(
      mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));

  if (need_add_residual_after_mlp_) {
    STATUS_CHECK_RETURN(fused_pre_attn_norm_->Forward(reduce_buffer_tensors, residual_buffer, hidden_buffer_tensors_0,
                                                      is_multi_token_forward, forwarding_context,
                                                      /*need_add_residual=*/true,
                                                      /*need_apply_norm=*/false));
  }
  return Status();
}

// ===== Qwen35Model =====

Qwen35Model::Qwen35Model(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                         std::shared_ptr<BaseWeight> base_weight,
                         std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.layernorm_position = LayerNormPosition::PRE_NORM;
  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
  AttachQwen35SharedMetaToAllSlots(forwarding_context_.get());
}

void Qwen35Model::RegisterInflightResources(InflightResourceManager& mgr) {
  auto slot_res = std::make_shared<Qwen35CompressorSlotResource>();
  slot_res->Init(runtime_config_);
  mgr.RegisterResource("mamba_slot", std::move(slot_res));
}

std::unique_ptr<AttentionMetaCreator> Qwen35Model::CreateCustomAttentionMetaCreator(
    const AttentionMetaCreator::Config& config) {
  // GDN 布局 + state 池随 shared meta 构建（InitGdnStatePool，KimiK3 同款）；
  // CreateLayers 从 shared meta 取 layout 指针装配各 GDN layer。
  return std::make_unique<Qwen35AttentionMetaCreator>(config);
}

Status Qwen35Model::CreateLayers(LayerCreationContext& creation_context, ModelCreationConfig& model_creation_config) {
  const BaseModelConfig& model_config = *creation_context.base_cfg;

  // GDN geometry + layer_types from BaseModelConfig::gdn, normalized by
  // PrepareQwen35Attributes (missing keys fall back to the largest family
  // config at parse time; wrong-length layer_types fail loudly below).
  num_layers_ = static_cast<int>(model_config.num_layer);
  // GDN head 切分跟 FA 同源用 attn_tp（= tp/attn_dp，layer_creation_context 同款），
  // attn_dp>1 时 dp 组内各 rank 持相同 head 子集；MLP 仍按全局 tp 切。
  // 几何由消费方（module / meta）从 BaseModelConfig::gdn + attn_tp 现算。
  KLLM_CHECK_WITH_INFO(model_config.gdn != nullptr,
                       "Qwen35Model: BaseModelConfig::gdn is not bound (qwen3_5 parser must run first).");
  const GdnConfig& gdn = *model_config.gdn;
  const int attn_tp = static_cast<int>(creation_context.runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  const int mtp_step_num = static_cast<int>(creation_context.runtime_config.mtp_step_num);
  KLLM_CHECK_WITH_INFO(gdn.num_key_heads % attn_tp == 0 && gdn.num_value_heads % attn_tp == 0,
                       fmt::format("GDN heads ({}/{}) must be divisible by attn_tp ({})", gdn.num_key_heads,
                                   gdn.num_value_heads, attn_tp));
  // 混合层调度表由 PrepareQwen35Attributes 归一化进 full_attention_layers 集合
  // （缺失回退 interval 模式，集合恒有效）。
  layers_.resize(num_layers_);

  // GDN 布局 + state 池由 shared meta 自持（InitGdnStatePool，KimiK3 同款）；
  // state 寻址每 forward 经 GdnForwardMeta 注入 layer（module 从 shared meta
  // 组装），模型侧无装配状态（KDA 模式，GetDeltanet/SetBlockLayout 链已除）。
  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; ++layer_idx) {
    const bool is_full_attn = gdn.IsFullAttentionLayer(layer_idx);
    layers_[layer_idx] =
        std::make_shared<Qwen35DecoderLayer>(layer_idx, is_full_attn, creation_context, model_creation_config);
  }

  // MTP layer (kNextN path via MtpDecoder / DraftModelInterface). Built only
  // when the pipeline has a nextn range. The MTP FA decoder layer is a
  // SimpleDecoderLayer at layer_idx = num_layer (mtp.layers.0.* weights were
  // remapped to model.layers.{num_layer}.* by the loader). kNextN runs only
  // this FA layer, so draft generation skips the main GDN backbone. Draft
  // verification happens on the next kMain step, which DOES feed draft tokens
  // into the main GDN spec-decode path (gated_deltanet_layer.cpp:ForwardTDecode).
  // MTP 构建以 mtp_step_num 为唯一开关；测试 helper 只看模型是否声明 MTP 层，range 可能不带 mtp 配置。
  if (mtp_step_num > 0 && creation_context.pipeline_config.lower_nextn_layer_idx >= num_layers_) {
    const int mtp_idx = creation_context.pipeline_config.lower_nextn_layer_idx;
    const bool is_neox = true;
    const bool add_qkv_bias = model_config.enable_add_qkv_bias;
    auto mtp_decoder =
        std::make_shared<SimpleDecoderLayer>(mtp_idx, is_neox, add_qkv_bias, creation_context, model_creation_config);
    // MTP is a standalone layer: no deferred-residual handoff from/to the main
    // pipeline. Residual strategy 由 SimpleDecoderLayer 内部按 nextn range
    // 推导（standalone 默认 before=false / after=true），无需外部覆盖。
    nextn_layers_[mtp_idx] =
        std::make_shared<Qwen35MtpLayer<SimpleDecoderLayer>>(creation_context, model_creation_config, mtp_decoder);

    // Reuse the parent-owned mtp.norm in both full-model and draft-interface forwards.
    if (context_->global->IsSamplingNode()) {
      nextn_shared_head_norm_ =
          std::make_unique<Layernorm>("mtp.norm.weight", model_config.layernorm_eps, creation_context);
    }

    // Inject the next-step hidden buffer so the main LmHead saves the last-token
    // hidden (MtpDecoder Step 3 also refreshes it between MTP steps).
    const size_t max_token_num = creation_context.runtime_config.max_step_token_num;
    next_step_hidden_tensors_ = {Tensor(MemoryLocation::LOCATION_DEVICE, model_config.weight_data_type,
                                        {max_token_num * static_cast<size_t>(model_config.hidden_units)})};
    forwarding_context_->GetForwardingBuffers()->SetExternalNextStepHiddenBuffer(&next_step_hidden_tensors_);

    draft_model_ = std::make_unique<Qwen35MtpDraftModel<Qwen35MtpLayer<SimpleDecoderLayer>>>(
        &nextn_layers_, static_cast<int16_t>(creation_context.pipeline_config.lower_nextn_layer_idx),
        static_cast<int16_t>(creation_context.pipeline_config.upper_nextn_layer_idx), nextn_shared_head_norm_.get());

    // 观测点：MTP 装配成功信号——nextn 层、next-step hidden 注入。
    KLLM_LOG_INFO << fmt::format(
        "Qwen35Model MTP assembled: mtp_step_num={} nextn_idx={} nextn_layers={} "
        "next_step_hidden_bytes={}",
        creation_context.runtime_config.mtp_step_num, mtp_idx, nextn_layers_.size(),
        next_step_hidden_tensors_[0].GetTotalBytes());
  }
  return Status();
}

Status Qwen35Model::LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode) {
  // kNextN 只跑 nextn 层（draft 跳过主 GDN backbone，见 CreateLayers 的装配说明）。
  if (run_mode == RunMode::kNextN) {
    if (nextn_layers_.empty()) {
      return Status();
    }
    forwarding_context.SetIsForwardingLayers(false);
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
    return draft_model_->ForwardLayer(residual_buffer, forwarding_context);
  }

  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferTensors(forwarding_context);
  const bool is_multi_token_forward = forwarding_context.GetModelInput()->multi_token_request_num > 0;

  // GDN meta 由 Qwen35FlashAttentionMetaBuilder 构建（slot/cu_seqlens/spec/
  // prefill kernel 元数据），每层 module 消费同一份；block layout 由 creator
  // 在 BuildAttentionMetas 注入（见 Qwen35AttentionMetaCreator）。
  auto* shared_meta =
      dynamic_cast<Qwen35SharedAttentionMeta*>(forwarding_context.GetModelInput()->shared_attention_meta.get());
  auto* flash_meta = dynamic_cast<Qwen35FlashAttentionMeta*>(forwarding_context.GetModelInput()->flash_meta.get());
  // 先确认 meta 类型，再检查 GDN state 池，避免通过错误类型读取派生字段。
  KLLM_CHECK_WITH_INFO(shared_meta != nullptr && flash_meta != nullptr && shared_meta->block_layout != nullptr &&
                           shared_meta->state_buffer.GetPtr<void>() != nullptr,
                       "Qwen35: ModelInput slot requires initialized Qwen35 attention meta.");

  // 快照 D2D 已下移到 GDN 层：首个 GDN 层 restore、末个 GDN 层 publish（见 GatedDeltaNetAttention::Forward）。
  for (int layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx;
       layer_idx <= forwarding_context.GetPipelineConfig().upper_layer_idx; ++layer_idx) {
    STATUS_CHECK_RETURN(layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context,
                                                    *shared_meta, *flash_meta));
  }

  return Status();
}

}  // namespace ksana_llm
