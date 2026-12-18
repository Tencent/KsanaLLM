/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/qwen3_5_moe/qwen3_5_moe_model.h"

#include <algorithm>

#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "configure/dflash_config.h"
#include "device/device_utils.h"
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

  pre_attention_add_norm_ = std::make_shared<FusePreAttentionAddNorm>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);
  post_attention_add_norm_ =
      std::make_shared<AddNorm>(layer_prefix + ".post_attention_layernorm.weight",
                                model_creation_config.layernorm_config.layernorm_eps, creation_context);
  // Delaying the MoE residual to the next layer is safe only when the next
  // input norm can consume it with a fused add + RMSNorm. Other dtypes retain
  // the original layer-local residual schedule.
  enable_delayed_mlp_residual_ = creation_context.weight_type == TYPE_FP16 || creation_context.weight_type == TYPE_BF16;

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
#ifdef ENABLE_DCU
  const auto* qwen_cfg = dynamic_cast<const Qwen35Config*>(creation_context.base_cfg);
  const Tensor& fused_up = moe_->GetUpGateProjWeight();
  const bool supported_fused_weight =
      fused_up.dtype == TYPE_BF16 ||
      (fused_up.dtype == TYPE_INT8 && qwen_cfg != nullptr && qwen_cfg->quant_config.method == QUANT_W8A8_DCU &&
       fused_up.weight_scales != nullptr);
  enable_shared_expert_fusion_ = qwen_cfg != nullptr && qwen_cfg->has_shared_experts && supported_fused_weight &&
                                 qwen_cfg->moe_config.shared_expert_inter_size == qwen_cfg->moe_config.moe_inter_size &&
                                 qwen_cfg->moe_config.routed_scaling_factor == 1.0f &&
                                 !creation_context.runtime_config.enable_full_shared_expert &&
                                 creation_context.runtime_config.parallel_basic_config.expert_parallel_size == 1 &&
                                 creation_context.runtime_config.parallel_basic_config.expert_world_size == 1 &&
                                 fused_up.shape.size() == 3 &&
                                 fused_up.shape[0] == qwen_cfg->moe_config.num_experts + 1;
#endif
  if (!enable_shared_expert_fusion_) {
    shared_mlp_ = std::make_shared<TwoLayeredFFN>(layer_idx, creation_context, model_creation_config,
                                                  ".mlp.shared_expert.{}.weight");
    mul_ = std::make_shared<Mul>(creation_context);
  } else {
    KLLM_LOG_INFO << fmt::format(
        "Qwen3.5 layer {} enabled DCU AITER shared-expert fusion (routed top-k + shared route)", layer_idx);
  }
}

Status Qwen35MoeDecoderLayer::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                      ForwardingContext& forwarding_context, Qwen35SharedAttentionMeta& shared,
                                      Qwen35FlashAttentionMeta& flash, bool need_add_residual_before_attn,
                                      bool need_add_residual_after_mlp, Tensor* dflash_target_hidden,
                                      size_t dflash_capture_slot, size_t dflash_capture_count) {
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.GetForwardingBuffers()->shared_buffer);
  CREATE_BUFFER_SCOPE(moe_buffer_tensors, moe_buffer_);
  CREATE_BUFFER_SCOPE(share_gating_buffer_tensors, share_gating_buffer_);

  // --- Pre-norm + Attention ---
  // For every non-first layer in a pipeline stage, hidden_buffer_tensors_0
  // still contains the previous layer's all-reduced MoE output. Fold it into
  // the residual stream and compute input RMSNorm in one launch. The first
  // layer (and unsupported dtypes) keeps the standalone RMSNorm path.
  const bool fuse_previous_mlp_residual = enable_delayed_mlp_residual_ && need_add_residual_before_attn;
  STATUS_CHECK_RETURN(
      pre_attention_add_norm_->Forward(hidden_buffer_tensors_0, residual_buffer, fuse_previous_mlp_residual));

  // At this point residual_buffer is the unnormalized hidden state at the
  // configured Qwen3.5 capture boundary. Copy it before post-attention AddNorm
  // mutates the residual stream in place.
  if (dflash_target_hidden != nullptr) {
    if (residual_buffer[0].shape.size() < 2 || dflash_capture_count == 0 ||
        dflash_capture_slot >= dflash_capture_count) {
      return Status(RET_INVALID_ARGUMENT,
                    fmt::format("Invalid DFlash2 capture at layer {}: hidden={}, slot={}/{}", layer_idx_,
                                residual_buffer[0].ToString(), dflash_capture_slot, dflash_capture_count));
    }
    const size_t token_num = residual_buffer[0].shape[0];
    const size_t hidden_size = residual_buffer[0].shape[1];
    const size_t feature_bytes = hidden_size * GetTypeSize(residual_buffer[0].dtype);
    const size_t packed_pitch = dflash_capture_count * feature_bytes;
    auto* dst = dflash_target_hidden->GetPtr<uint8_t>() + dflash_capture_slot * feature_bytes;
    Memcpy2DAsync(dst, packed_pitch, residual_buffer[0].GetPtr<void>(), feature_bytes, feature_bytes, token_num,
                  MEMCPY_DEVICE_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());
    dflash_target_hidden->shape = {token_num, dflash_capture_count * hidden_size};
  }

  if (is_full_attn_) {
    STATUS_CHECK_RETURN(
        mha_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));
  } else {
    // module：投影 GEMM → kernel layer → out_proj。TP1 时 out_proj 直接写
    // hidden_buffer_0（module 内处理），无需额外拷贝。
    STATUS_CHECK_RETURN(
        deltanet_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context, shared, flash));
  }

  tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
  // Fold the attention output into the residual stream and normalize it in a
  // single kernel. AddNorm updates residual_buffer[0] in place and writes the
  // normalized activation back to hidden_buffer_tensors_0[0].
  STATUS_CHECK_RETURN(
      post_attention_add_norm_->Forward(&hidden_buffer_tensors_0[0], &residual_buffer[0], &hidden_buffer_tensors_0[0]));

  // Router: use reduce_buffer_tensors as temporary for gating output.
  STATUS_CHECK_RETURN(expert_gate_->Forward(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0]));

  // Shared expert gate.
  STATUS_CHECK_RETURN(shared_expert_gate_->Forward(hidden_buffer_tensors_0[0], share_gating_buffer_tensors[0]));
  STATUS_CHECK_RETURN(sigmoid_->Forward(share_gating_buffer_tensors, share_gating_buffer_tensors));

  if (enable_shared_expert_fusion_) {
    // TP>1 writes the local partial result to the all-reduce input. TP=1
    // writes directly to hidden_buffer_0, matching the legacy combined path.
    std::vector<Tensor>& fused_output =
        forwarding_context.GetModelCommunicator() ? reduce_buffer_tensors : hidden_buffer_tensors_0;
    STATUS_CHECK_RETURN(moe_->ForwardFusedSharedExpert(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0],
                                                       share_gating_buffer_tensors[0], moe_buffer_tensors[0],
                                                       fused_output));
  } else {
    // Routed experts → moe_buffer_tensors.
    STATUS_CHECK_RETURN(moe_->Forward(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0], reduce_buffer_tensors[0],
                                      moe_buffer_tensors));

    // Shared MLP → reduce_buffer_tensors.
    STATUS_CHECK_RETURN(shared_mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward,
                                             forwarding_context));

    // TwoLayeredFFN owns hidden_buffer_1 for the duration of its Forward call.
    // Acquire it only after that scope has been released.
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.GetForwardingBuffers()->hidden_buffer_1);

    if (forwarding_context.GetModelCommunicator()) {
      // TP>1: shared MLP output is in reduce_buffer_tensors.
      STATUS_CHECK_RETURN(
          mul_->Forward(share_gating_buffer_tensors[0], reduce_buffer_tensors[0], hidden_buffer_tensors_1));
      STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_1[0], moe_buffer_tensors[0], reduce_buffer_tensors));
    } else {
      // TP=1: TwoLayeredFFN swaps hidden_buffer_0 and hidden_buffer_1 internally.
      STATUS_CHECK_RETURN(
          mul_->Forward(share_gating_buffer_tensors[0], hidden_buffer_tensors_0[0], hidden_buffer_tensors_1));
      STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_1[0], moe_buffer_tensors[0], hidden_buffer_tensors_0));
    }
  }

  tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
  // Intermediate layers leave the all-reduced MoE output in hidden_buffer_0;
  // the next layer's fused pre-attention AddNorm consumes it. The last layer
  // in each pipeline stage must materialize the residual before handing its
  // output to the next stage / final norm. Unsupported dtypes also preserve
  // the original layer-local add schedule.
  if (need_add_residual_after_mlp || !enable_delayed_mlp_residual_) {
    STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], residual_buffer[0], residual_buffer));
  }

  return Status();
}

// ---------------------------------------------------------------------------
// Qwen3_5MoeModel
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

  KLLM_LOG_DEBUG << "Qwen3_5MoeModel::CreateLayers START, num_layers=" << num_layers_
                 << ", hidden_units=" << model_config.hidden_units;

  // 混合层调度表由 PrepareQwen3_5MoeAttributes 归一化进 full_attention_layers
  // 集合（缺失回退 interval 模式，集合恒有效）。

  // Allocate MoE buffers.
  DataType weight_type = model_config.weight_data_type;
  size_t max_token_num = creation_context.runtime_config.max_step_token_num;
  size_t moe_buffer_size = max_token_num * model_config.hidden_units;
  moe_buffer_ = creation_context.buffer_mgr_->CreateBufferTensor("moe_buffer_", {moe_buffer_size}, weight_type);
  share_gating_buffer_ =
      creation_context.buffer_mgr_->CreateBufferTensor("share_gating_buffer_", {max_token_num, 1}, weight_type);

  if (creation_context.runtime_config.dflash_config != nullptr) {
    const auto& dflash = *creation_context.runtime_config.dflash_config;
    KLLM_CHECK_WITH_INFO(dflash.hidden_size == static_cast<size_t>(model_config.hidden_units),
                         fmt::format("DFlash2 hidden_size ({}) must match target hidden_units ({})", dflash.hidden_size,
                                     model_config.hidden_units));
    dflash_hidden_size_ = static_cast<size_t>(model_config.hidden_units);
    for (size_t slot = 0; slot < dflash.target_layer_ids.size(); ++slot) {
      const size_t capture_id = dflash.target_layer_ids[slot];
      KLLM_CHECK_WITH_INFO(
          capture_id > 0 && capture_id < static_cast<size_t>(num_layers_),
          fmt::format("DFlash2 Qwen3.5 capture boundary {} must be in [1, {})", capture_id, num_layers_));
      KLLM_CHECK_WITH_INFO(
          capture_id >= static_cast<size_t>(creation_context.pipeline_config.lower_layer_idx) &&
              capture_id <= static_cast<size_t>(creation_context.pipeline_config.upper_layer_idx),
          fmt::format("DFlash2 target-hidden capture currently requires every boundary on one pipeline stage; "
                      "boundary {} is outside local range [{}, {}]",
                      capture_id, creation_context.pipeline_config.lower_layer_idx,
                      creation_context.pipeline_config.upper_layer_idx));
      dflash_capture_slots_.emplace(static_cast<int>(capture_id), slot);
    }
    dflash_target_hidden_tensors_ = {Tensor(MemoryLocation::LOCATION_DEVICE, weight_type,
                                            {max_token_num, dflash.target_layer_ids.size() * dflash_hidden_size_},
                                            "dflash_target_hidden")};
    KLLM_LOG_INFO << fmt::format(
        "Qwen3.5 DFlash2 target capture enabled: boundaries={}, hidden_size={}, max_tokens={}, bytes={}",
        dflash.target_layer_ids.size(), dflash_hidden_size_, max_token_num,
        dflash_target_hidden_tensors_[0].GetTotalBytes());
  }

  // Enable QK pre-norm for FA layers：parser 已在解析期设置
  // （Qwen3_5ConfigParser 设 enable_qk_pre_norm_before_rotary_pos=true，MoE 复用其主干解析）。

  // GDN head 切分跟 FA 同源用 attn_tp（= tp/attn_dp，layer_creation_context 同款），
  // attn_dp>1 时 dp 组内各 rank 持相同 head 子集；MoE 专家/MLP 仍按全局 tp 切。
  // 几何由消费方（module / meta）从 BaseModelConfig::gdn + attn_tp 现算。
  KLLM_CHECK_WITH_INFO(model_config.gdn != nullptr,
                       "Qwen3_5MoeModel: BaseModelConfig::gdn is not bound (qwen3_5_moe parser must run first).");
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
    KLLM_LOG_DEBUG << "Qwen3_5MoeModel::CreateLayers creating layer " << layer_idx
                   << (is_full_attn ? " (FA)" : " (GDN)");
    layers_[layer_idx] = std::make_shared<Qwen35MoeDecoderLayer>(
        layer_idx, is_full_attn, moe_buffer_, share_gating_buffer_, creation_context, model_creation_config);
  }
  KLLM_LOG_INFO << "Qwen3_5MoeModel::CreateLayers DONE, created " << layers_.size() << " layers";

  // MTP layer (kNextN path via MtpDecoder / DraftModelInterface). The MTP
  // decoder layer is a Qwen3_5MoeDecoderLayer with is_full_attn=true at
  // layer_idx = num_layer (mtp.layers.0.* weights were remapped to
  // model.layers.{num_layer}.* by the loader, incl. routed/shared experts).
  // kNextN runs only this FA+MoE layer; main GDN backbone untouched.
  if (creation_context.pipeline_config.lower_nextn_layer_idx >= num_layers_) {
    // 配置一致性：nextn 区间存在（>= num_layer）意味着 MTP 已配置（scheduler
    // 仅在 mtp_step_num > 0 时设置 nextn range）；不符直接诊断。
    KLLM_CHECK_WITH_INFO(mtp_step_num > 0, "Qwen3_5MoeModel: nextn range configured but mtp_step_num == 0.");
    const int mtp_idx = creation_context.pipeline_config.lower_nextn_layer_idx;
    auto mtp_decoder = std::make_shared<Qwen35MoeDecoderLayer>(
        mtp_idx, /*is_full_attn=*/true, moe_buffer_, share_gating_buffer_, creation_context, model_creation_config);
    nextn_layers_[mtp_idx] =
        std::make_shared<Qwen35MtpLayer<Qwen35MoeDecoderLayer>>(creation_context, model_creation_config, mtp_decoder);

    // mtp.norm -> CommonModel::nextn_shared_head_norm_ (applied in LmHead for kNextN).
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
        "Qwen3_5MoeModel MTP assembled: mtp_step_num={} nextn_idx={} nextn_layers={} "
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

  // GDN meta 由 Qwen3_5FlashAttentionMetaBuilder 构建（slot/cu_seqlens/spec/
  // prefill kernel 元数据），每层 module 消费同一份；block layout 由 creator
  // 在 BuildAttentionMetas 注入（见 Qwen3_5AttentionMetaCreator）。
  auto* shared_meta =
      static_cast<Qwen35SharedAttentionMeta*>(forwarding_context.GetModelInput()->shared_attention_meta.get());
  auto* flash_meta = static_cast<Qwen35FlashAttentionMeta*>(forwarding_context.GetModelInput()->flash_meta.get());

  const int lower_layer_idx = forwarding_context.GetPipelineConfig().lower_layer_idx;
  const int upper_layer_idx = forwarding_context.GetPipelineConfig().upper_layer_idx;
  for (int layer_idx = lower_layer_idx; layer_idx <= upper_layer_idx; ++layer_idx) {
    Tensor* dflash_target_hidden = nullptr;
    size_t dflash_capture_slot = 0;
    const auto capture_it = dflash_capture_slots_.find(layer_idx);
    if (capture_it != dflash_capture_slots_.end()) {
      dflash_target_hidden = &dflash_target_hidden_tensors_[0];
      dflash_capture_slot = capture_it->second;
    }
    STATUS_CHECK_RETURN(layers_[layer_idx]->Forward(
        residual_buffer, is_multi_token_forward, forwarding_context, *shared_meta, *flash_meta,
        /*need_add_residual_before_attn=*/
        layer_idx != lower_layer_idx,
        /*need_add_residual_after_mlp=*/
        layer_idx == upper_layer_idx, dflash_target_hidden, dflash_capture_slot, dflash_capture_slots_.size()));
  }

  return Status();
}

}  // namespace ksana_llm
