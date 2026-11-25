/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/qwen3_5_moe/qwen3_5_moe_model.h"

#include <algorithm>

#include "executor/inflight_resource.h"
#include "models/qwen3_5/attention_meta/qwen3_5_attention_meta_creator.h"
#include "models/qwen3_5/attention_meta/qwen3_5_compressor_slot_resource.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "models/qwen3_5/qwen3_5_mtp_draft_model.h"
#include "utils/logger.h"
#include "utils/ret_code.h"
#include "utils/singleton.h"

namespace ksana_llm {

Qwen35MoeDecoderLayer::Qwen35MoeDecoderLayer(int layer_idx, bool is_full_attn, TensorBuffer* moe_buffer,
                                             TensorBuffer* share_gating_buffer, LayerCreationContext& creation_context,
                                             ModelCreationConfig& model_creation_config)
    : layer_idx_(layer_idx),
      is_full_attn_(is_full_attn),
      moe_buffer_(moe_buffer),
      share_gating_buffer_(share_gating_buffer) {
  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);

  add_ = std::make_shared<Add>(creation_context);
  tp_comm_ = std::make_shared<TpCommunicator>();

  if (creation_context.context->device->PrefersFusedResidualNorm()) {
    pre_attention_add_norm_ = std::make_shared<FusePreAttentionAddNorm>(
        layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps,
        creation_context);
    post_attention_add_norm_ =
        std::make_shared<AddNorm>(layer_prefix + ".post_attention_layernorm.weight",
                                  model_creation_config.layernorm_config.layernorm_eps, creation_context);
    const auto& pipeline = creation_context.pipeline_config;
    const bool is_main_layer = layer_idx >= pipeline.lower_layer_idx && layer_idx <= pipeline.upper_layer_idx;
    if (is_main_layer && (creation_context.weight_type == TYPE_FP16 || creation_context.weight_type == TYPE_BF16)) {
      need_add_residual_before_attn_ = layer_idx != pipeline.lower_layer_idx;
      need_add_residual_after_mlp_ = layer_idx == pipeline.upper_layer_idx;
    }
    // The standalone MTP layer retains false/true: it cannot inherit a main-layer residual.
  } else {
    input_layernorm_ =
        std::make_shared<Layernorm>(layer_prefix + ".input_layernorm.weight",
                                    model_creation_config.layernorm_config.layernorm_eps, creation_context);
    post_attention_layernorm_ =
        std::make_shared<Layernorm>(layer_prefix + ".post_attention_layernorm.weight",
                                    model_creation_config.layernorm_config.layernorm_eps, creation_context);
  }

  if (is_full_attn_) {
    mha_ = std::make_shared<MultiHeadAttention>(layer_idx, /*is_neox=*/true, /*add_qkv_bias=*/false,
                                                /*use_qk_norm=*/false, creation_context, model_creation_config);
  } else {
    // per-rank 几何由 module 从 model_config.gdn + attn_tp 内嵌现算。
    deltanet_ = std::make_shared<GatedDeltaNetAttention>(layer_idx, creation_context, model_creation_config);
  }

  expert_gate_ = std::make_shared<Linear>(layer_prefix + ".mlp.gate.weight", creation_context,
                                          model_creation_config.attn_config.layer_info.quant_backend);
  moe_ = std::make_shared<MoE>(layer_idx, layer_prefix + ".mlp.experts.up_gate_proj.weight",
                               layer_prefix + ".mlp.experts.down_proj.weight", creation_context,
                               MoeScaleNormMode::RE_NORM);

  shared_expert_gate_ = std::make_shared<Linear>(layer_prefix + ".mlp.shared_expert_gate.weight", creation_context,
                                                 model_creation_config.attn_config.layer_info.quant_backend);
  sigmoid_ = std::make_shared<Sigmoid>(creation_context);
  if (creation_context.context->device->SupportsSharedExpertFusion()) {
    const auto* qwen_cfg = dynamic_cast<const Qwen35Config*>(creation_context.base_cfg);
    const Tensor& fused_up = moe_->GetUpGateProjWeight();
    const bool supported_fused_weight =
        fused_up.dtype == TYPE_BF16 ||
        (fused_up.dtype == TYPE_INT8 && qwen_cfg != nullptr && qwen_cfg->quant_config.method == QUANT_W8A8_DCU &&
         fused_up.weight_scales != nullptr);
    enable_shared_expert_fusion_ =
        qwen_cfg != nullptr && qwen_cfg->has_shared_experts && supported_fused_weight &&
        qwen_cfg->moe_config.shared_expert_inter_size == qwen_cfg->moe_config.moe_inter_size &&
        qwen_cfg->moe_config.routed_scaling_factor == 1.0f &&
        !creation_context.runtime_config.enable_full_shared_expert &&
        creation_context.runtime_config.parallel_basic_config.expert_parallel_size == 1 &&
        creation_context.runtime_config.parallel_basic_config.expert_world_size == 1 && fused_up.shape.size() == 3 &&
        fused_up.shape[0] == qwen_cfg->moe_config.num_experts + 1;
  }
  if (!enable_shared_expert_fusion_) {
    shared_mlp_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config,
                                                  ".mlp.shared_expert.{}.weight");
    mul_ = std::make_shared<Mul>(creation_context);
  } else {
    KLLM_LOG_INFO << fmt::format("Qwen3.5 layer {} enabled shared-expert fusion", layer_idx);
  }
}

Status Qwen35MoeDecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                      ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                                      Qwen35FlashAttentionMeta& flash) {
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);
  CREATE_BUFFER_SCOPE(moe_buffer_tensors, moe_buffer_);
  CREATE_BUFFER_SCOPE(share_gating_buffer_tensors, share_gating_buffer_);

  if (pre_attention_add_norm_) {
    STATUS_CHECK_RETURN(
        pre_attention_add_norm_->Forward(hidden_buffer_tensors_0, residual_buffer, need_add_residual_before_attn_));
  } else {
    input_layernorm_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0]);
  }
  if (is_full_attn_) {
    STATUS_CHECK_RETURN(
        mha_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
  } else {
    STATUS_CHECK_RETURN(
        deltanet_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context, shared, flash));
  }
  tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
  if (post_attention_add_norm_) {
    STATUS_CHECK_RETURN(post_attention_add_norm_->Forward(&hidden_buffer_tensors_0[0], &residual_buffer[0],
                                                          &hidden_buffer_tensors_0[0]));
  } else {
    STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], residual_buffer[0], residual_buffer));
    post_attention_layernorm_->Forward(residual_buffer[0], hidden_buffer_tensors_0[0]);
  }

  STATUS_CHECK_RETURN(expert_gate_->Forward(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0]));
  if (enable_shared_expert_fusion_) {
    // The fused expert dispatch consumes the activated shared gate.
    STATUS_CHECK_RETURN(shared_expert_gate_->Forward(hidden_buffer_tensors_0[0], share_gating_buffer_tensors[0]));
    STATUS_CHECK_RETURN(sigmoid_->Forward(share_gating_buffer_tensors, share_gating_buffer_tensors));
    auto& output = forwarding_context.GetModelCommunicator() ? reduce_buffer_tensors : hidden_buffer_tensors_0;
    STATUS_CHECK_RETURN(moe_->ForwardFusedSharedExpert(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0],
                                                       share_gating_buffer_tensors[0], moe_buffer_tensors[0], output));
  } else {
    STATUS_CHECK_RETURN(moe_->Forward(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0], reduce_buffer_tensors[0],
                                      moe_buffer_tensors));
    STATUS_CHECK_RETURN(shared_expert_gate_->Forward(hidden_buffer_tensors_0[0], share_gating_buffer_tensors[0]));
    STATUS_CHECK_RETURN(shared_mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward,
                                             forwarding_context));
    STATUS_CHECK_RETURN(sigmoid_->Forward(share_gating_buffer_tensors, share_gating_buffer_tensors));

    // TwoLayeredFFN releases hidden_buffer_1 before it is reused for the gated shared output.
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);
    if (forwarding_context.GetModelCommunicator()) {
      STATUS_CHECK_RETURN(
          mul_->Forward(share_gating_buffer_tensors[0], reduce_buffer_tensors[0], hidden_buffer_tensors_1));
      STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_1[0], moe_buffer_tensors[0], reduce_buffer_tensors));
    } else {
      // TP1 TwoLayeredFFN leaves its output in hidden_buffer_0 after swapping its work buffers.
      STATUS_CHECK_RETURN(
          mul_->Forward(share_gating_buffer_tensors[0], hidden_buffer_tensors_0[0], hidden_buffer_tensors_1));
      STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_1[0], moe_buffer_tensors[0], hidden_buffer_tensors_0));
    }
  }
  tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
  if (need_add_residual_after_mlp_) {
    STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], residual_buffer[0], residual_buffer));
  }
  return Status();
}

// ---------------------------------------------------------------------------
// Qwen35MoeModel
// ---------------------------------------------------------------------------
Qwen35MoeModel::Qwen35MoeModel(const RuntimeConfig& runtime_config, const int rank, std::shared_ptr<Context> context,
                               std::shared_ptr<BaseWeight> base_weight,
                               std::shared_ptr<BaseModelCacheLayout> block_cache_layout)
    : CommonModel(runtime_config, rank, context) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.layernorm_position = LayerNormPosition::PRE_NORM;
  CommonModel::InitRunConfig(model_run_config, base_weight, block_cache_layout);
  AttachQwen35SharedMetaToAllSlots(forwarding_context_.get());
}

void Qwen35MoeModel::RegisterInflightResources(InflightResourceManager& mgr) {
  auto slot_res = std::make_shared<Qwen35CompressorSlotResource>();
  slot_res->Init(runtime_config_);
  mgr.RegisterResource("mamba_slot", std::move(slot_res));
}

std::unique_ptr<AttentionMetaCreator> Qwen35MoeModel::CreateCustomAttentionMetaCreator(
    const AttentionMetaCreator::Config& config) {
  // GDN 布局 + state 池随 shared meta 构建（InitGdnStatePool，KimiK3 同款）；
  // CreateLayers 从 shared meta 取 layout 指针装配各 GDN layer。
  return std::make_unique<Qwen35AttentionMetaCreator>(config);
}

Status Qwen35MoeModel::CreateLayers(LayerCreationContext& creation_context,
                                    ModelCreationConfig& model_creation_config) {
  auto& model_config = *model_creation_config.attn_config.layer_info.base_cfg;
  num_layers_ = model_config.num_layer;

  KLLM_LOG_DEBUG << "Qwen35MoeModel::CreateLayers START, num_layers=" << num_layers_
                 << ", hidden_units=" << model_config.hidden_units;

  // 混合层调度表由 PrepareQwen35MoeAttributes 归一化进 full_attention_layers
  // 集合（缺失回退 interval 模式，集合恒有效）。

  // Allocate MoE buffers.
  DataType weight_type = model_config.weight_data_type;
  size_t max_token_num = creation_context.runtime_config.max_step_token_num;
  size_t moe_buffer_size = max_token_num * model_config.hidden_units;
  moe_buffer_ = creation_context.buffer_mgr_->CreateBufferTensor("moe_buffer_", {moe_buffer_size}, weight_type);
  share_gating_buffer_ =
      creation_context.buffer_mgr_->CreateBufferTensor("share_gating_buffer_", {max_token_num, 1}, weight_type);

  // Enable QK pre-norm for FA layers：parser 已在解析期设置
  // （Qwen35ConfigParser 设 enable_qk_pre_norm_before_rotary_pos=true，MoE 复用其主干解析）。

  // GDN head 切分跟 FA 同源用 attn_tp（= tp/attn_dp，layer_creation_context 同款），
  // attn_dp>1 时 dp 组内各 rank 持相同 head 子集；MoE 专家/MLP 仍按全局 tp 切。
  // 几何由消费方（module / meta）从 BaseModelConfig::gdn + attn_tp 现算。
  KLLM_CHECK_WITH_INFO(model_config.gdn != nullptr,
                       "Qwen35MoeModel: BaseModelConfig::gdn is not bound (qwen3_5_moe parser must run first).");
  const GdnConfig& gdn = *model_config.gdn;
  const int attn_tp = static_cast<int>(creation_context.runtime_config.parallel_basic_config.attn_tensor_parallel_size);
  const int mtp_step_num = static_cast<int>(creation_context.runtime_config.mtp_step_num);
  KLLM_CHECK_WITH_INFO(gdn.num_key_heads % attn_tp == 0 && gdn.num_value_heads % attn_tp == 0,
                       fmt::format("GDN heads ({}/{}) must be divisible by attn_tp ({})", gdn.num_key_heads,
                                   gdn.num_value_heads, attn_tp));
  // GDN 布局 + state 池由 shared meta 自持（InitGdnStatePool，KimiK3 同款）；
  // state 寻址每 forward 经 GdnForwardMeta 注入 layer（module 从 shared meta
  // 组装），模型侧无装配状态（KDA 模式，GetDeltanet/SetBlockLayout 链已除）。
  layers_.resize(num_layers_);
  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; ++layer_idx) {
    const bool is_full_attn = gdn.IsFullAttentionLayer(layer_idx);
    KLLM_LOG_DEBUG << "Qwen35MoeModel::CreateLayers creating layer " << layer_idx
                   << (is_full_attn ? " (FA)" : " (GDN)");
    layers_[layer_idx] = std::make_shared<Qwen35MoeDecoderLayer>(
        layer_idx, is_full_attn, moe_buffer_, share_gating_buffer_, creation_context, model_creation_config);
  }
  KLLM_LOG_INFO << "Qwen35MoeModel::CreateLayers DONE, created " << layers_.size() << " layers";

  // MTP layer (kNextN path via MtpDecoder / DraftModelInterface). The MTP
  // decoder layer is a Qwen35MoeDecoderLayer with is_full_attn=true at
  // layer_idx = num_layer (mtp.layers.0.* weights were remapped to
  // model.layers.{num_layer}.* by the loader, incl. routed/shared experts).
  // kNextN runs only this FA+MoE layer; main GDN backbone untouched.
  if (creation_context.pipeline_config.lower_nextn_layer_idx >= num_layers_) {
    // 配置一致性：nextn 区间存在（>= num_layer）意味着 MTP 已配置（scheduler
    // 仅在 mtp_step_num > 0 时设置 nextn range）；不符直接诊断。
    KLLM_CHECK_WITH_INFO(mtp_step_num > 0, "Qwen35MoeModel: nextn range configured but mtp_step_num == 0.");
    const int mtp_idx = creation_context.pipeline_config.lower_nextn_layer_idx;
    auto mtp_decoder = std::make_shared<Qwen35MoeDecoderLayer>(
        mtp_idx, /*is_full_attn=*/true, moe_buffer_, share_gating_buffer_, creation_context, model_creation_config);
    nextn_layers_[mtp_idx] =
        std::make_shared<Qwen35MtpLayer<Qwen35MoeDecoderLayer>>(creation_context, model_creation_config, mtp_decoder);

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

    draft_model_ = std::make_unique<Qwen35MtpDraftModel<Qwen35MtpLayer<Qwen35MoeDecoderLayer>>>(
        &nextn_layers_, static_cast<int16_t>(creation_context.pipeline_config.lower_nextn_layer_idx),
        static_cast<int16_t>(creation_context.pipeline_config.upper_nextn_layer_idx), nextn_shared_head_norm_.get());

    // 观测点：MTP 装配成功信号——nextn 层、next-step hidden 注入。
    KLLM_LOG_INFO << fmt::format(
        "Qwen35MoeModel MTP assembled: mtp_step_num={} nextn_idx={} nextn_layers={} "
        "next_step_hidden_bytes={}",
        creation_context.runtime_config.mtp_step_num, mtp_idx, nextn_layers_.size(),
        next_step_hidden_tensors_[0].GetTotalBytes());
  }
  return Status();
}

Status Qwen35MoeModel::LayerForward(ForwardingContext& forwarding_context, const RunMode run_mode) {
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
