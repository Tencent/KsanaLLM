/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v4/deepseek_v4_weight_loader.h"

#include <charconv>
#include <cstdint>
#include <cstring>
#include <unordered_map>

#include "configure/json_config_utils.h"
#include "configure/moe_parallel_utils.h"
#ifdef ENABLE_KUNLUN
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#endif  // ENABLE_KUNLUN
#include "kernels/trans_layout.h"
#include "model_loader/model_loader_utils.h"
#include "models/base/host_weight_utils.h"
#include "models/base/weight_status.h"
#include "models/weight_method/w4a8_klx_expert_names.h"
#include "models/weight_method/w4a8_klx_method.h"
#include "utils/indexer_skip_config.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/string_utils.h"

#ifdef ENABLE_CUDA
#  include "csrc/kernels/nvidia/moe/fp8_to_mxfp4_quant/fp8_to_mxfp4_quant.h"
#  include "csrc/kernels/nvidia/others/humming/launcher/kernel_meta.h"
#  include "csrc/kernels/nvidia/others/humming/preprocess/humming_preprocess.h"
#  include "csrc/kernels/nvidia/others/sglang/main/marlin_moe_wna16/marlin_moe_wna16_preprocess.h"
#  include "kernels/nvidia/kernel_wrapper.h"
#endif

namespace ksana_llm {
DeepSeekV4WeightLoader::DeepSeekV4WeightLoader(std::shared_ptr<BaseModelConfig> model_config,
                                               std::shared_ptr<Environment> env, std::shared_ptr<Context> context)
    : DeepSeekV3WeightLoader(model_config, env, context),
      common_weight_loader_(model_config, env, context, /*host_weight_processing=*/true) {
  // Parent constructor already initializes pipeline_config_, runtime_config_, weights_to_permute_, and weight_impl_.
  deepseek_v4_config_ = std::dynamic_pointer_cast<DeepSeekV4Config>(model_config_);
}

DeepSeekV4WeightLoader::~DeepSeekV4WeightLoader() {}

size_t DeepSeekV4WeightLoader::GetLayerNumRoutedExperts(int layer_idx) const {
  // The rule itself lives on BaseModelConfig so that the runtime MoE layer factory applies the
  // very same one (BaseModelConfig::NumRoutedExpertsForLayer). A DeepSeek-V4.1 DSpark stage routes
  // over fewer experts than the backbone (128 vs 384), and the loader (tensor shapes + per-rank
  // expert window) and the runtime (gate width + expert-map kernel range) must agree on that
  // number or the stage silently uses the backbone's slice.
  return deepseek_v4_config_->NumRoutedExpertsForLayer(layer_idx);
}

bool DeepSeekV4WeightLoader::IsKunlunModel() const {
  // The quantization method is currently the only platform evidence:
  // the config parser rejects W4A8_KLX outside a KUNLUN build.
  return deepseek_v4_config_ != nullptr && deepseek_v4_config_->quant_config.method == QUANT_W4A8_KLX;
}

// Returns true if the raw weight name belongs to an MTP layer.
// DSv4 raw weight maps emit MTP weights with prefix "mtp." (no "model." prefix);
// also accept "model.mtp." in case the weight name has already been remapped (defensive).
static bool IsRawMtpWeightName(const std::string& weight_name) {
  return weight_name.rfind("mtp.", 0) == 0 || weight_name.find("model.mtp.") != std::string::npos;
}

Status DeepSeekV4WeightLoader::FilterWeightNames(std::vector<std::string>& weight_names) {
  const std::vector<std::string> skip_list = {"self_attn.rotary_emb.inv_freq", "vision_tower.", "mm_projector."};

  const int lower_layer_idx = pipeline_config_.lower_layer_idx;
  const int upper_layer_idx = pipeline_config_.upper_layer_idx;
  const int lower_nextn_layer_idx = pipeline_config_.lower_nextn_layer_idx;
  const int upper_nextn_layer_idx = pipeline_config_.upper_nextn_layer_idx;
  KLLM_LOG_DEBUG << fmt::format(
      "V4: pipeline config: lower_layer_idx={}, upper_layer_idx={}, lower_nextn_layer_idx={}, upper_nextn_layer_idx={}",
      lower_layer_idx, upper_layer_idx, lower_nextn_layer_idx, upper_nextn_layer_idx);

  const std::unordered_set<int> indexer_skip_layers =
      GetIndexerSkipLayers(deepseek_v4_config_->num_layer, deepseek_v4_config_->num_nextn_predict_layers,
                           deepseek_v4_config_->dsa_config, deepseek_v4_config_->dsv4_attn_config);

  // NOTE: Weight names are not mapped yet
  for (auto it = weight_names.begin(); it != weight_names.end();) {
    if (!runtime_config_.enable_adaptive_mtp && it->find("confidence_head.proj.weight") != std::string::npos) {
      it = weight_names.erase(it);
      continue;
    }
    if (CheckWeightNameMatched(*it, skip_list, false)) {
      it = weight_names.erase(it);
      continue;
    }

    const int raw_layer_idx = GetLayerIdxFromName(*it);

    // Skip some layers in distributed mode.
    //
    // 关键: 必须把"原始主干权重 layers.N"和"MTP 权重 mtp.K"分开来分别判定。
    // 否则当 json_model_override_args 把 num_layer 改小到 N == lower_nextn_layer_idx 时,
    // 原始 layers.N (主干) 会因为 layer_idx 落入 nextn range 而被错误保留, 最终与 mtp.K
    // (rename 后 effective_idx == N) 冲突。
    if (lower_layer_idx >= 0 && upper_layer_idx >= 0) {
      if (raw_layer_idx >= 0) {
        const bool is_mtp_weight = IsRawMtpWeightName(*it);

        bool should_keep = false;
        if (is_mtp_weight) {
          // MTP 权重在 ProcessModelWeights 阶段会被 rename 到 layers.<num_layer + mtp_idx>,
          // 因此只能落到 [lower_nextn, upper_nextn] 槽位。
          const int effective_idx = raw_layer_idx + static_cast<int>(deepseek_v4_config_->num_layer);
          should_keep = (lower_nextn_layer_idx >= 0 && effective_idx >= lower_nextn_layer_idx &&
                         effective_idx <= upper_nextn_layer_idx);
          // 仅 sampling node 真正承载 MTP 层的权重。
          if (should_keep && !context_->global->IsSamplingNode()) {
            should_keep = false;
          }
        } else {
          // 原始主干权重必须严格落入主干 range。即便 raw_layer_idx 因为 num_layer override
          // 同时落入 nextn range, 也必须 skip —— 它不是 MTP 权重, 绝不能被错误地装到 MTP 槽位。
          should_keep = (raw_layer_idx >= lower_layer_idx && raw_layer_idx <= upper_layer_idx);
        }

        if (!should_keep) {
          KLLM_LOG_DEBUG << fmt::format("V4: Skip layer (is_mtp={}, raw_layer_idx={}): {}", is_mtp_weight,
                                        raw_layer_idx, *it);
          it = weight_names.erase(it);
          continue;
        }
      }
    }

    // Skip the weights of unused c4 indexers
    if (raw_layer_idx >= 0 && indexer_skip_layers.count(raw_layer_idx) &&
        CheckWeightNameMatched(*it, {fmt::format("layers.{}.attn.indexer.", raw_layer_idx)}, MatchMode::PartialMatch)) {
      KLLM_LOG_DEBUG << fmt::format("V4: indexer skip, layer {}: {}", raw_layer_idx, *it);
      it = weight_names.erase(it);
      continue;
    }

    if (!context_->global->IsStandalone()) {
      // Skip embedding if not master mode.
      if (context_->global->IsDistributedWorker() &&
          !(context_->global->IsSamplingNode() && runtime_config_.mtp_step_num > 0)) {
        if (CheckWeightNameMatched(*it, {"embed.weight"}, true)) {
          it = weight_names.erase(it);
          continue;
        }
      }

      // Skip lm_head/hc_head/final_norm if not tail mode.
      if (!context_->global->IsDistributedLastWorker()) {
        if (CheckWeightNameMatched(*it, {"head.weight"}, true) || CheckWeightNameMatched(*it, {"hc_head_"}, false) ||
            CheckWeightNameMatched(*it, {"norm.weight"}, true)) {
          it = weight_names.erase(it);
          continue;
        }
      }
    }
    ++it;
  }
  return Status();
}

// Helper: simple device copy without any transformation
static void CopyToDevice(const Tensor& host_tensor, Tensor& dev_tensor, std::shared_ptr<Context>& context) {
  dev_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, host_tensor.dtype, host_tensor.shape, nullptr,
                      &(context->device->GetMemoryManageStream()));
  MemcpyAsync(dev_tensor.GetPtr<void>(), host_tensor.GetPtr<void>(), host_tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              context->device->GetMemoryManageStream());
}

// Helper: fuse two weights along dim=0 by matching first_name/second_name in file_weight_name,
// replacing with fused_name. first_name goes to the first half, second_name goes to the second half.
void DeepSeekV4WeightLoader::CombineWeightByRow(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                                const std::string& first_name, const std::string& second_name,
                                                const std::string& final_name,
                                                std::unordered_map<std::string, Tensor>& device_model_weights,
                                                int dev_rank, size_t fused_dim0) {
  std::string fused_name = file_weight_name;
  auto first_pos = fused_name.find(first_name + ".");
  auto second_pos = fused_name.find(second_name + ".");
  if (first_pos != std::string::npos) {
    fused_name.replace(first_pos, (first_name + ".").size(), final_name + ".");
  } else if (second_pos != std::string::npos) {
    fused_name.replace(second_pos, (second_name + ".").size(), final_name + ".");
  }

  if (device_model_weights.find(fused_name) == device_model_weights.end()) {
    std::vector<size_t> fused_shape = host_weight_tensor.shape;
    fused_shape[0] = (fused_dim0 > 0) ? fused_dim0 : fused_shape[0] * 2;
    device_model_weights[fused_name] = Tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype, fused_shape,
                                              nullptr, &(context_->device->GetMemoryManageStream()));
  }

  Tensor& fused_tensor = device_model_weights.at(fused_name);
  size_t single_size = host_weight_tensor.GetTotalBytes();
  // first_name goes to the beginning, second_name goes after the first part.
  // When fused_dim0 != shape[0]*2, the two parts may have different sizes,
  // so offset for second_name = fused_total - second_size (i.e., first part's size).
  size_t offset =
      (file_weight_name.find(first_name) != std::string::npos) ? 0 : (fused_tensor.GetTotalBytes() - single_size);
  MemcpyAsync(fused_tensor.GetPtr<uint8_t>() + offset, host_weight_tensor.GetPtr<void>(), single_size,
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());

  // Kunlun GEMM uses trans_b=true and consumes the fused [N, K] checkpoint layout directly.
  if (!fc_use_transb_layout_ &&
      (fused_tensor.dtype == DataType::TYPE_FP16 || fused_tensor.dtype == DataType::TYPE_BF16)) {
    weights_to_permute_[dev_rank].insert(fused_name);
  }
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [CombineWeightByRow] {} -> {}, shape: {}, dtype: {}", dev_rank,
                                file_weight_name, fused_name, Vector2Str(std::vector<size_t>(fused_tensor.shape)),
                                fused_tensor.dtype);
}

// Load FP4 MoE expert weights for DeepSeek V4.
// Original per-expert weight layout:
//   gate weight: [moe_intermediate_size, hidden_size / 2], dtype int8 (FP4 packed)
//   gate scales: [moe_intermediate_size, hidden_size / 32], dtype float8_e8m0fnu
//   up weight:   [moe_intermediate_size, hidden_size / 2], dtype int8
//   up scales:   [moe_intermediate_size, hidden_size / 32], dtype float8_e8m0fnu
//   down weight: [hidden_size, moe_intermediate_size / 2], dtype int8
//   down scales: [hidden_size, moe_intermediate_size / 32], dtype float8_e8m0fnu
//
// GPU layout (all experts merged per layer):
//   up_gate weight: [num_experts, moe_intermediate_size * 2, hidden_size / 2], gate first then up
//   up_gate scales: [num_experts, moe_intermediate_size * 2, hidden_size / 32]
//   down weight:    [num_experts, hidden_size, moe_intermediate_size / 2]
//   down scales:    [num_experts, hidden_size, moe_intermediate_size / 32]
// `num_experts` here is the *layer's own* routed expert count on this rank: DSpark stages may route
// over fewer experts than the backbone, and sizing them from the backbone would waste device memory.
bool DeepSeekV4WeightLoader::CanAbsorbSharedExpertWeights(std::string* reject_reason) const {
  auto reject = [&](std::string reason) -> bool {
    if (reject_reason != nullptr) {
      *reject_reason = std::move(reason);
    }
    return false;
  };
#ifdef ENABLE_CUDA
  bool blocked_by_fast_moe = false;
  if (!ResolveDecodeSharedExpertAbsorption(runtime_config_, &blocked_by_fast_moe)) {
    if (blocked_by_fast_moe) {
      return reject("setting.moe.decode_fast_moe=off (KSANA_HUMMING_DECODE_MAX_M=0)");
    }
    return reject("switch_disabled (setting.moe.enable_decode_shared_expert_absorption=false)");
  }
  if (deepseek_v4_config_ == nullptr) {
    return reject("deepseek_v4_config_ is null");
  }
  if (deepseek_v4_config_->activation_function == "situ") {
    return reject(fmt::format("unsupported activation_function='{}'", deepseek_v4_config_->activation_function));
  }
  if (runtime_config_.enable_full_shared_expert || runtime_config_.enable_load_eplb_config) {
    return reject(fmt::format("incompatible runtime flags (enable_full_shared_expert={}, enable_load_eplb_config={})",
                              runtime_config_.enable_full_shared_expert, runtime_config_.enable_load_eplb_config));
  }
  if (runtime_config_.fp4_moe_backend != FP4_MOE_BACKEND_TYPE::FP4HummingW4A8 ||
      deepseek_v4_config_->quant_config.expert_dtype != "fp4" ||
      !deepseek_v4_config_->quant_config.is_fp8_blockwise ||
      deepseek_v4_config_->quant_config.weight_block_size.size() != 2) {
    return reject(fmt::format(
        "incompatible quant/backend (fp4_backend={}, expert_dtype='{}', is_fp8_blockwise={}, block_size_dims={})",
        static_cast<int>(runtime_config_.fp4_moe_backend), deepseek_v4_config_->quant_config.expert_dtype,
        deepseek_v4_config_->quant_config.is_fp8_blockwise,
        deepseek_v4_config_->quant_config.weight_block_size.size()));
  }
  if (deepseek_v4_config_->moe_config.moe_inter_size == 0 ||
      deepseek_v4_config_->moe_config.shared_expert_inter_size != deepseek_v4_config_->moe_config.moe_inter_size) {
    return reject(fmt::format("inter_size mismatch (moe_inter_size={}, shared_expert_inter_size={})",
                              deepseek_v4_config_->moe_config.moe_inter_size,
                              deepseek_v4_config_->moe_config.shared_expert_inter_size));
  }
  const ExpertParallelConfig& ep = deepseek_v4_config_->expert_parallel_config;
  const size_t global_ep = static_cast<size_t>(ep.expert_world_size) * static_cast<size_t>(ep.expert_para_size);
  if (global_ep != 1) {
    return reject(fmt::format("EP active (expert_world_size={}, expert_para_size={}, global_ep={})",
                              ep.expert_world_size, ep.expert_para_size, global_ep));
  }
  const size_t shared_tp = GetSharedExpertTensorParallelSize();
  if (shared_tp != deepseek_v4_config_->moe_tensor_para_size || deepseek_v4_config_->moe_tensor_para_size == 0) {
    return reject(fmt::format("TP mismatch (shared_tp={}, moe_tp={})",
                              shared_tp, deepseek_v4_config_->moe_tensor_para_size));
  }
  const size_t block_n = deepseek_v4_config_->quant_config.weight_block_size[0];
  const size_t block_k = deepseek_v4_config_->quant_config.weight_block_size[1];
  if (block_n == 0 || block_k == 0) {
    return reject(fmt::format("invalid quant block_size ({}, {})", block_n, block_k));
  }
  const size_t inter = deepseek_v4_config_->moe_config.moe_inter_size;
  const size_t inter_per_rank = DivRoundUp(inter, deepseek_v4_config_->moe_tensor_para_size);
  const size_t hidden = deepseek_v4_config_->hidden_units;
  if (inter_per_rank == 0 || hidden == 0 || (inter_per_rank % 32) != 0 || (hidden % 32) != 0) {
    return reject(fmt::format("shape not 32-aligned (inter_per_rank={}, hidden={})", inter_per_rank, hidden));
  }
  if (shared_tp > 1 &&
      ((inter % shared_tp) != 0 || (inter_per_rank % block_n) != 0 || (inter_per_rank % block_k) != 0)) {
    return reject(fmt::format("TP>1 block alignment failed (inter={}, shared_tp={}, inter_per_rank={}, block={}x{})",
                              inter, shared_tp, inter_per_rank, block_n, block_k));
  }
  return true;
#else
  return reject("ENABLE_CUDA is disabled");
#endif
}

bool DeepSeekV4WeightLoader::LoadFp4MoeWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                              int dev_rank, int layer_idx, int expert_idx_,
                                              std::unordered_map<std::string, Tensor>& device_model_weights) {
  ExpertParallelConfig& expert_parallel_config = deepseek_v4_config_->expert_parallel_config;
  size_t global_expert_para_size = expert_parallel_config.expert_world_size * expert_parallel_config.expert_para_size;
  // Each layer owns `num_experts_per_rank` expert slots on this rank; a DSpark stage owns fewer
  // experts than the backbone, so size its tensors from the stage's own count.
#if defined(HAS_SM120) || defined(HAS_SM120A)
  KLLM_CHECK_WITH_INFO(
      global_expert_para_size > 0 && GetLayerNumRoutedExperts(layer_idx) % global_expert_para_size == 0,
      fmt::format("FP4 layer {} expert count must divide EP exactly", layer_idx));
#endif
#if defined(HAS_SM120) || defined(HAS_SM120A)
  size_t num_experts_per_rank = GetLayerNumRoutedExperts(layer_idx) / global_expert_para_size;
#else
  size_t num_experts_per_rank = DivRoundUp(GetLayerNumRoutedExperts(layer_idx), global_expert_para_size);
#endif
  const size_t alloc_experts_per_rank =
      (CanAbsorbSharedExpertWeights() && (num_experts_per_rank + 1 <= 1024)) ? (num_experts_per_rank + 1)
                                                                           : num_experts_per_rank;
  size_t moe_inter_size = deepseek_v4_config_->moe_config.moe_inter_size;
#if defined(HAS_SM120) || defined(HAS_SM120A)
  KLLM_CHECK_WITH_INFO(
      deepseek_v4_config_->moe_tensor_para_size > 0 &&
          moe_inter_size % deepseek_v4_config_->moe_tensor_para_size == 0 &&
          (moe_inter_size / deepseek_v4_config_->moe_tensor_para_size) % 32 == 0,
      fmt::format("FP4 layer {} intermediate partition must preserve complete scale groups", layer_idx));
#endif
#if defined(HAS_SM120) || defined(HAS_SM120A)
  size_t moe_inter_size_per_rank = moe_inter_size / deepseek_v4_config_->moe_tensor_para_size;
#else
  size_t moe_inter_size_per_rank = DivRoundUp(moe_inter_size, deepseek_v4_config_->moe_tensor_para_size);
#endif
  size_t hidden_units = deepseek_v4_config_->hidden_units;
  size_t moe_tp_rank =
      (deepseek_v4_config_->moe_tensor_para_size > 1) ? (dev_rank / expert_parallel_config.expert_para_size) : 0;

  bool is_weight = file_weight_name.find(".weight") != std::string::npos &&
                   file_weight_name.find("weight_scale_inv") == std::string::npos;
  bool is_scale = file_weight_name.find(".weight_scale_inv") != std::string::npos;

  if (!is_weight && !is_scale) {
    return false;
  }

  std::string suffix = is_weight ? "weight" : "weight_scale_inv";

  // Determine dimensions based on weight vs scale
  // weight: dim1 = hidden_size / 2 (for up_gate) or moe_intermediate_size / 2 (for down)
  // scale:  dim1 = hidden_size / 32 (for up_gate) or moe_intermediate_size / 32 (for down)

  if (file_weight_name.find(".up_proj.") != std::string::npos ||
      file_weight_name.find(".gate_proj.") != std::string::npos) {
    // up_gate: [num_experts, moe_inter_size_per_rank * 2, col_dim]
    // TP splits along moe_intermediate_size (rows), col_dim stays full.
    // For weight: col_dim = hidden_size / 2; for scale: col_dim = hidden_size / 32
    size_t col_dim = host_weight_tensor.shape[1];  // hidden_size/2 or hidden_size/32

    std::string up_gate_name = fmt::format("model.layers.{}.mlp.experts.up_gate_proj.{}", layer_idx, suffix);
    if (device_model_weights.find(up_gate_name) == device_model_weights.end()) {
      device_model_weights[up_gate_name] = Tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype,
                                                  {alloc_experts_per_rank, moe_inter_size_per_rank * 2, col_dim},
                                                  nullptr, &(context_->device->GetMemoryManageStream()));
    }

    Tensor& up_gate_tensor = device_model_weights.at(up_gate_name);
    // Each expert half: moe_inter_size_per_rank rows × col_dim columns
    size_t expert_pitch = moe_inter_size_per_rank * col_dim * GetTypeSize(host_weight_tensor.dtype);
    size_t double_expert_pitch = expert_pitch * 2;
    // TP offset: skip to this rank's row slice in the source
    size_t src_offset = (deepseek_v4_config_->moe_tensor_para_size > 1)
                            ? moe_tp_rank * moe_inter_size_per_rank * col_dim * GetTypeSize(host_weight_tensor.dtype)
                            : 0;

    // gate goes first, up goes second
    if (file_weight_name.find(".gate_proj.") != std::string::npos) {
      MemcpyAsync(up_gate_tensor.GetPtr<uint8_t>() + static_cast<size_t>(expert_idx_) * double_expert_pitch,
                  host_weight_tensor.GetPtr<uint8_t>() + src_offset, expert_pitch, MEMCPY_HOST_TO_DEVICE,
                  context_->device->GetMemoryManageStream());
    } else {  // up_proj
      MemcpyAsync(
          up_gate_tensor.GetPtr<uint8_t>() + static_cast<size_t>(expert_idx_) * double_expert_pitch + expert_pitch,
          host_weight_tensor.GetPtr<uint8_t>() + src_offset, expert_pitch, MEMCPY_HOST_TO_DEVICE,
          context_->device->GetMemoryManageStream());
    }
    // Mark the combined tensor as FP4 packed type (only for weight, not scale)
    if (up_gate_tensor.dtype != DataType::TYPE_FP4_E2M1FN_x2 && is_weight) {
      up_gate_tensor.dtype = DataType::TYPE_FP4_E2M1FN_x2;
    }
    KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [FP4 MoE up_gate] {} -> {}, expert_idx_={}, shape: {}, dtype: {}",
                                  dev_rank, file_weight_name, up_gate_name, expert_idx_,
                                  Vector2Str(std::vector<size_t>(up_gate_tensor.shape)), up_gate_tensor.dtype);
    return true;
  }

  if (file_weight_name.find(".down_proj.") != std::string::npos) {
    // down: [num_experts, hidden_size, col_dim]
    // For weight: col_dim = moe_intermediate_size / 2; for scale: col_dim = moe_intermediate_size / 32
    size_t col_dim = host_weight_tensor.shape[1];  // moe_inter_size/2 or moe_inter_size/32
#if defined(HAS_SM120) || defined(HAS_SM120A)
    KLLM_CHECK_WITH_INFO(col_dim % deepseek_v4_config_->moe_tensor_para_size == 0,
                         fmt::format("FP4 {} columns cannot be partitioned evenly", file_weight_name));
#endif
#if defined(HAS_SM120) || defined(HAS_SM120A)
    size_t col_dim_per_rank = col_dim / deepseek_v4_config_->moe_tensor_para_size;
#else
    size_t col_dim_per_rank = DivRoundUp(col_dim, deepseek_v4_config_->moe_tensor_para_size);
#endif

    std::string down_name = fmt::format("model.layers.{}.mlp.experts.down_proj.{}", layer_idx, suffix);
    if (device_model_weights.find(down_name) == device_model_weights.end()) {
      device_model_weights[down_name] = Tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype,
                                               {alloc_experts_per_rank, hidden_units, col_dim_per_rank}, nullptr,
                                               &(context_->device->GetMemoryManageStream()));
    }

    Tensor& down_tensor = device_model_weights.at(down_name);
    size_t dst_row_bytes = col_dim_per_rank * GetTypeSize(host_weight_tensor.dtype);
    size_t src_row_bytes = col_dim * GetTypeSize(host_weight_tensor.dtype);
    size_t expert_pitch = hidden_units * col_dim_per_rank * GetTypeSize(host_weight_tensor.dtype);
    size_t src_col_offset = (deepseek_v4_config_->moe_tensor_para_size > 1)
                                ? moe_tp_rank * col_dim_per_rank * GetTypeSize(host_weight_tensor.dtype)
                                : 0;

    // Use 2D memcpy: each row of the expert copies col_dim_per_rank elements
    Memcpy2DAsync(down_tensor.GetPtr<uint8_t>() + static_cast<size_t>(expert_idx_) * expert_pitch, dst_row_bytes,
                  host_weight_tensor.GetPtr<uint8_t>() + src_col_offset, src_row_bytes, dst_row_bytes, hidden_units,
                  MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
    // Mark the combined tensor as FP4 packed type (only for weight, not scale)
    if (down_tensor.dtype != DataType::TYPE_FP4_E2M1FN_x2 && is_weight) {
      down_tensor.dtype = DataType::TYPE_FP4_E2M1FN_x2;
    }
    KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [FP4 MoE down] {} -> {}, expert_idx_={}, shape: {}, dtype: {}",
                                  dev_rank, file_weight_name, down_name, expert_idx_,
                                  Vector2Str(std::vector<size_t>(down_tensor.shape)), down_tensor.dtype);
    return true;
  }

  return false;
}

void DeepSeekV4WeightLoader::LoadW4A8KlxMoeWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                                  int dev_rank, int layer_idx, int expert_idx_,
                                                  size_t layer_num_experts_per_rank,
                                                  std::unordered_map<std::string, Tensor>& device_model_weights) {
  ExpertParallelConfig& expert_parallel_config = deepseek_v4_config_->expert_parallel_config;
  const size_t moe_tp_size = deepseek_v4_config_->moe_tensor_para_size;
  const size_t moe_inter_size_per_rank = DivRoundUp(deepseek_v4_config_->moe_config.moe_inter_size, moe_tp_size);
  const size_t hidden_units = deepseek_v4_config_->hidden_units;
  const size_t moe_tp_rank = (moe_tp_size > 1) ? (dev_rank / expert_parallel_config.expert_para_size) : 0;
  const size_t elem = GetTypeSize(host_weight_tensor.dtype);

  // Name classification lives in w4a8_klx_expert_names.h, shared with the unit test.
  const W4A8KlxExpertSlot slot = ClassifyW4A8KlxExpertTensor(file_weight_name);
  if (!slot.is_weight && !slot.is_scale) {
    KLLM_LOG_DEBUG << fmt::format("V4 W4A8_KLX: skip non-weight expert tensor: {}", file_weight_name);
    return;
  }
  const std::string suffix = slot.is_weight ? "weight" : "weight_scale_inv";

  if (slot.is_up_gate) {
    // gate and up stack along the output rows: [experts, 2 * inter_per_rank, cols]. TP splits those rows, so each
    // rank's slice is contiguous in the source.
    KLLM_CHECK_WITH_INFO(host_weight_tensor.shape[0] >= (moe_tp_rank + 1) * moe_inter_size_per_rank,
                         fmt::format("V4 W4A8_KLX: expert tensor {} has too few rows for moe_tp", file_weight_name));
    const size_t cols = host_weight_tensor.shape[1];
    // Routed experts are INT4 packed: the weight holds half of hidden_size columns. Checked on the weight only,
    // because a per-row scale has a single column by design.
    KLLM_CHECK_WITH_INFO(
        !slot.is_weight || cols * 2 == hidden_units,
        fmt::format("V4 W4A8_KLX: {} is not INT4 packed (cols {}, hidden {})", file_weight_name, cols, hidden_units));
    const size_t expert_pitch = moe_inter_size_per_rank * cols * elem;
    const std::string up_gate_name = fmt::format("model.layers.{}.mlp.experts.up_gate_proj.{}", layer_idx, suffix);
    if (device_model_weights.find(up_gate_name) == device_model_weights.end()) {
      device_model_weights[up_gate_name] = Tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype,
                                                  {layer_num_experts_per_rank, moe_inter_size_per_rank * 2, cols},
                                                  nullptr, &(context_->device->GetMemoryManageStream()));
    }
    Tensor& up_gate_tensor = device_model_weights.at(up_gate_name);
    // gate fills the first half of each expert, up the second, i.e. the slot is [gate, up]. That is the order the
    // Kunlun MoE kernel reads: XpuSwiglu / XpuSiluAndMulQuantUnt both pass turn=true, documented as "layout is
    // [gate|up] (first half is gate, second half is up)" (kernels/kunlun/moe_kernel_wrapper.cpp:62, :80). xsglang
    // feeds the same kernels the same way (its _silu_and_mul_kernel reads the first half as gate).
    //
    // Unlike the generic `.up_proj.` / `.gate_proj.` path further down, this placement does not consult
    // use_vllm_moe: `use_vllm_moe == true` is what makes a [gate, up] slot the correct convention, and DeepSeek-V4.1
    // always sets it (config_parser sets it whenever n_routed_experts > 1). If a future config turns it off, the
    // expected layout flips and this hardcoded half would be silently transposed, so fail loudly instead of
    // producing wrong weights. The check is a guard, not a layout switch: the placement below is unchanged.
    KLLM_CHECK_WITH_INFO(deepseek_v4_config_->moe_config.use_vllm_moe,
                         fmt::format("V4 W4A8_KLX: {} requires use_vllm_moe=true, which is what fixes the "
                                     "up_gate_proj layout as [gate, up]",
                                     file_weight_name));
    const size_t half = slot.is_gate ? 0 : 1;
    MemcpyAsync(
        up_gate_tensor.GetPtr<uint8_t>() + static_cast<size_t>(expert_idx_) * 2 * expert_pitch + half * expert_pitch,
        host_weight_tensor.GetPtr<uint8_t>() + moe_tp_rank * expert_pitch, expert_pitch, MEMCPY_HOST_TO_DEVICE,
        context_->device->GetMemoryManageStream());
    return;
  }

  if (slot.is_down) {
    // down is [hidden, K] with K INT4 packed. TP splits K for the weight only: the per-row scale is shared by every K
    // shard, so it is copied whole.
    const size_t src_cols = host_weight_tensor.shape[1];
    // Weight only, as above: the packed K is half of the full moe_inter_size, and the TP split of that K must be exact,
    // or the last rank's Memcpy2D would read past the end of a row.
    KLLM_CHECK_WITH_INFO(!slot.is_weight || src_cols * 2 == deepseek_v4_config_->moe_config.moe_inter_size,
                         fmt::format("V4 W4A8_KLX: {} is not INT4 packed (cols {}, moe_inter {})", file_weight_name,
                                     src_cols, deepseek_v4_config_->moe_config.moe_inter_size));
    KLLM_CHECK_WITH_INFO(!slot.is_weight || src_cols % moe_tp_size == 0,
                         fmt::format("V4 W4A8_KLX: packed K {} is not divisible by moe_tp {}", src_cols, moe_tp_size));
    const size_t cols_per_rank = slot.is_weight ? DivRoundUp(src_cols, moe_tp_size) : src_cols;
    const size_t src_col_offset = slot.is_weight ? moe_tp_rank * cols_per_rank * elem : 0;
    const size_t dst_row_bytes = cols_per_rank * elem;
    const size_t src_row_bytes = src_cols * elem;
    const size_t expert_pitch = hidden_units * dst_row_bytes;
    const std::string down_name = fmt::format("model.layers.{}.mlp.experts.down_proj.{}", layer_idx, suffix);
    if (device_model_weights.find(down_name) == device_model_weights.end()) {
      device_model_weights[down_name] = Tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype,
                                               {layer_num_experts_per_rank, hidden_units, cols_per_rank}, nullptr,
                                               &(context_->device->GetMemoryManageStream()));
    }
    Tensor& down_tensor = device_model_weights.at(down_name);
    Memcpy2DAsync(down_tensor.GetPtr<uint8_t>() + static_cast<size_t>(expert_idx_) * expert_pitch, dst_row_bytes,
                  host_weight_tensor.GetPtr<uint8_t>() + src_col_offset, src_row_bytes, dst_row_bytes, hidden_units,
                  MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
    return;
  }

  // A routed expert tensor classified as a weight or scale but matching neither up_gate nor down is a
  // checkpoint-format change: ProcessMoeExpertWeight marks the tensor handled unconditionally on this branch, so
  // no later section will pick it up. Failing the load is the only outcome that surfaces the mistake -- a warning
  // here leaves the corresponding device slot holding uninitialised memory while the model still loads.
  KLLM_THROW(fmt::format("V4 W4A8_KLX: unrecognized routed expert tensor, refusing to load: {}", file_weight_name));
}

Status DeepSeekV4WeightLoader::PreProcessModelWeights(
    const std::unordered_map<std::string, Tensor>& host_model_weights) {
  // Convert all weight_scale_inv tensors from TYPE_FP8_E8M0 to TYPE_FP32 in-place.
  // Safe to const_cast here because the actual object passed in is non-const
  // (see model_weight_loader.cpp: *host_model_weights is a shared_ptr-owned map).
  auto& mutable_weights = const_cast<std::unordered_map<std::string, Tensor>&>(host_model_weights);
  for (auto& [weight_name, weight_tensor] : mutable_weights) {
    if (GetWeightStagingLocation() == MemoryLocation::LOCATION_HOST &&
        (weight_tensor.dtype == TYPE_FP16 || weight_tensor.dtype == TYPE_BF16) &&
        (weight_name.find("gate.e_score_correction_bias") != std::string::npos ||
         (deepseek_v4_config_->quant_config.method == QUANT_W4A8_KLX &&
          weight_name.find("weight_scale_inv") != std::string::npos))) {
      weight_tensor = CastHostWeight(weight_tensor, TYPE_FP32);
    }
    if ((weight_name.find("scale") != std::string::npos && weight_name.find(".experts.") == std::string::npos) &&
        weight_tensor.dtype == DataType::TYPE_FP8_E8M0) {
      size_t n = weight_tensor.GetTotalBytes();  // 1 byte per element for E8M0
      Tensor fp32_tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP32, weight_tensor.shape);
      const uint8_t* src = static_cast<const uint8_t*>(weight_tensor.GetPtr<void>());
      float* dst = static_cast<float*>(fp32_tensor.GetPtr<void>());
      for (size_t i = 0; i < n; ++i) {
        uint32_t bits = static_cast<uint32_t>(src[i]) << 23;
        memcpy(&dst[i], &bits, sizeof(float));
      }
      weight_tensor = fp32_tensor;
      KLLM_LOG_DEBUG << fmt::format("V4: [PreProcess] converted E8M0->FP32: {}", weight_name);
    }
  }
  return Status();
}

// Builds expert_map and this rank's expert window. Layers that route over the backbone count share one window
// (the unchanged path); a DSpark stage with fewer routed experts gets per-layer windows instead.
void DeepSeekV4WeightLoader::BuildExpertMap(int dev_rank, size_t num_layers, std::vector<std::vector<int>>& expert_map,
                                            std::unordered_map<std::string, Tensor>& device_model_weights) {
  ExpertParallelConfig& expert_parallel_config = deepseek_v4_config_->expert_parallel_config;
  size_t expert_node_rank = expert_parallel_config.expert_node_rank;
  size_t global_expert_para_size = expert_parallel_config.expert_world_size * expert_parallel_config.expert_para_size;
  size_t num_experts = deepseek_v4_config_->moe_config.num_experts;
  // Contiguous global-id window [start, end) this rank owns for a layer routing over `count`
  // experts. Contiguous (not interleaved) to match the local slot numbering used everywhere else.
  auto expert_window = [&](size_t count, size_t& start, size_t& end) {
    const size_t per_rank = DivRoundUp(count, global_expert_para_size);
    const size_t rank_expert_offset = expert_node_rank * expert_parallel_config.expert_para_size * per_rank;
    const size_t expert_offset =
        (global_expert_para_size > 1) ? ((dev_rank % deepseek_v4_config_->expert_para_size) * per_rank) : 0;
    start = rank_expert_offset + expert_offset;
    end = std::min(count, start + per_rank);
  };
  size_t expert_start_id = 0, expert_end_id = 0;
  expert_window(num_experts, expert_start_id, expert_end_id);

  // A layer's window is derived from *that layer's* routed-expert count, because a DeepSeek-V4.1
  // DSpark stage owns fewer experts than the backbone (128 vs 384). A single backbone-wide window
  // would slice such a stage by backbone ids — and since the stage's tensors are sized from its
  // own count, it would even be written past.
  bool uniform_expert_count = true;
  for (size_t layer = 0; layer < num_layers; ++layer) {
    if (GetLayerNumRoutedExperts(static_cast<int>(layer)) != num_experts) {
      uniform_expert_count = false;
      break;
    }
  }

  expert_map.assign(num_layers, std::vector<int>(num_experts, -1));
  if (uniform_expert_count) {
    // Unchanged path: every layer routes over the backbone count, so one window describes the
    // whole model. V4.1 without a DSpark head, and every non-V4 model, come through here.
    InitExpertMap(num_experts, expert_start_id, expert_end_id, dev_rank, expert_map, device_model_weights);
  } else {
    // Per-layer windows. EPLB cannot express this: its device map is a dense [layer, num_experts]
    // table and the MoE layer reads its row width as the layer's expert count
    // (ExecuteTopkSoftplusSqrt uses eplb_map->shape[1]), which one width cannot serve for rows of
    // different lengths. Refuse rather than silently mix two conventions.
    KLLM_CHECK_WITH_INFO(!runtime_config_.enable_load_eplb_config,
                         "this model has layers routing over different expert counts (a DeepSeek-V4.1 "
                         "DSpark stage owns fewer experts than the backbone), which the EPLB expert-map "
                         "table cannot express; turn EPLB off (setting.global.enable_load_eplb_config)");
    for (size_t layer = 0; layer < num_layers; ++layer) {
      size_t layer_start = 0, layer_end = 0;
      expert_window(GetLayerNumRoutedExperts(static_cast<int>(layer)), layer_start, layer_end);
      for (size_t i = layer_start; i < layer_end; ++i) {
        expert_map[layer][i] = static_cast<int>(i - layer_start);
      }
    }
    // Same placeholder the no-EPLB branch of InitExpertMap installs: the tensor is only consulted
    // when EPLB is enabled, and that combination is rejected above.
    Tensor dev_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {0}, nullptr,
                               &(context_->device->GetMemoryManageStream()), "expert_map");
    device_model_weights["expert_map"] = dev_tensor;
    KLLM_LOG_INFO << fmt::format(
        "Per-layer expert windows in effect ({} layers, {} backbone experts, {} experts on draft "
        "stages): rank {} node_rank {} owns [{}, {}) on the backbone",
        num_layers, num_experts, GetLayerNumRoutedExperts(static_cast<int>(num_layers - 1)), dev_rank, expert_node_rank,
        expert_start_id, expert_end_id);
  }

  KLLM_LOG_DEBUG << fmt::format("expert_world_size = {}, expert_para_size = {}, global_expert_para_size = {}",
                                expert_parallel_config.expert_world_size, expert_parallel_config.expert_para_size,
                                global_expert_para_size);
  KLLM_LOG_DEBUG << fmt::format("In rank {} node_rank {}, valid experts is [{}, {})", dev_rank, expert_node_rank,
                                expert_start_id, expert_end_id);
}

Status DeepSeekV4WeightLoader::ProcessMoeExpertWeight(
    const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank, size_t moe_inter_size_per_rank,
    size_t hidden_units, bool use_vllm_moe, const std::vector<std::vector<int>>& expert_map,
    std::unordered_map<std::string, Tensor>& device_model_weights, bool& handled) {
  // Expert-parallel layout and this tensor's expert slot, shared by the expert branches below.
  std::shared_ptr<DeepSeekV3Config> base_config = deepseek_v4_config_;
  ExpertParallelConfig& expert_parallel_config = deepseek_v4_config_->expert_parallel_config;
  size_t global_expert_para_size = expert_parallel_config.expert_world_size * expert_parallel_config.expert_para_size;
  int32_t layer_idx = -1, expert_idx = -1;

  STATUS_CHECK_RETURN(weight_impl_->GetExpertsIdx(file_weight_name, layer_idx, expert_idx));
  if (layer_idx < 0 || expert_idx < 0) {
    handled = true;
    return Status();
  }
  int expert_idx_ = expert_map[layer_idx][expert_idx];
  if (expert_idx_ < 0) {
    handled = true;
    return Status();
  }
  // This layer's own expert slot count on this rank: a DSpark stage routes over fewer experts
  // than the backbone, and `layer_idx` is already absolute here (MTP stages were rewritten to
  // `num_layer + stage` above). Sizing the stage from the backbone would allocate storage the
  // stage can never fill.
  const size_t layer_num_experts_per_rank = DivRoundUp(GetLayerNumRoutedExperts(layer_idx), global_expert_para_size);
  if (deepseek_v4_config_->quant_config.method == QUANT_W4A8_KLX) {
    LoadW4A8KlxMoeWeight(file_weight_name, host_weight_tensor, dev_rank, layer_idx, expert_idx_,
                         layer_num_experts_per_rank, device_model_weights);
    handled = true;
    return Status();
  }
  if (deepseek_v4_config_->quant_config.expert_dtype == "fp4") {
    if (LoadFp4MoeWeight(file_weight_name, host_weight_tensor, dev_rank, layer_idx, expert_idx_,
                         device_model_weights)) {
      handled = true;
      return Status();
    }
  }
#ifdef ENABLE_FP8
  if (deepseek_v4_config_->quant_config.is_fp8_blockwise &&
      weight_impl_->LoadMoeFp8E4m3BlockWiseScale(file_weight_name, host_weight_tensor, dev_rank, base_config,
                                                 device_model_weights, expert_idx_)) {
    handled = true;
    return Status();
  }
#endif
  if (deepseek_v4_config_->quant_config.method == QUANT_FP8_E4M3 &&
      (file_weight_name.find("input_scale") != std::string::npos ||
       file_weight_name.find("weight_scale") != std::string::npos)) {
    handled = true;
    return Status();
  }

  if (file_weight_name.find(".up_proj.") != std::string::npos ||
      file_weight_name.find(".gate_proj.") != std::string::npos) {
    std::string up_gate_experts_name = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.up_gate_proj.weight";
    if (device_model_weights.find(up_gate_experts_name) == device_model_weights.end()) {
      std::vector<size_t> up_gate_experts_shape = {layer_num_experts_per_rank,
                                                   /* up & gate*/ moe_inter_size_per_rank * 2, hidden_units};
      device_model_weights[up_gate_experts_name] =
          Tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype, up_gate_experts_shape, nullptr,
                 &(context_->device->GetMemoryManageStream()));
    }

    size_t expert_pitch = moe_inter_size_per_rank * hidden_units * GetTypeSize(host_weight_tensor.dtype);
    size_t double_expert_pitch = expert_pitch * 2;
    size_t src_upgate_offset = deepseek_v4_config_->moe_tensor_para_size > 1
                                   ? (dev_rank / expert_parallel_config.expert_para_size) * expert_pitch
                                   : 0;

    Tensor& up_gate_experts_tensor = device_model_weights.at(up_gate_experts_name);
    if (file_weight_name.find(".up_proj.") != std::string::npos) {
      MemcpyAsync(up_gate_experts_tensor.GetPtr<uint8_t>() + static_cast<size_t>(expert_idx_) * double_expert_pitch +
                      (use_vllm_moe ? expert_pitch : 0),
                  host_weight_tensor.GetPtr<uint8_t>() + src_upgate_offset, expert_pitch, MEMCPY_HOST_TO_DEVICE,
                  context_->device->GetMemoryManageStream());
    } else if (file_weight_name.find(".gate_proj.") != std::string::npos) {
      MemcpyAsync(up_gate_experts_tensor.GetPtr<uint8_t>() + static_cast<size_t>(expert_idx_) * double_expert_pitch +
                      (use_vllm_moe ? 0 : expert_pitch),
                  host_weight_tensor.GetPtr<uint8_t>() + src_upgate_offset, expert_pitch, MEMCPY_HOST_TO_DEVICE,
                  context_->device->GetMemoryManageStream());
    }
    KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [MoE up_gate] stored: {}, shape: {}, dtype: {}", dev_rank,
                                  up_gate_experts_name, Vector2Str(std::vector<size_t>(up_gate_experts_tensor.shape)),
                                  up_gate_experts_tensor.dtype);
    handled = true;
    return Status();
  }

  if (file_weight_name.find(".down_proj.") != std::string::npos) {
    std::string down_experts_name = "model.layers." + std::to_string(layer_idx) + ".mlp.experts.down_proj.weight";
    if (device_model_weights.find(down_experts_name) == device_model_weights.end()) {
      std::vector<size_t> down_experts_shape = {layer_num_experts_per_rank, hidden_units, moe_inter_size_per_rank};
      device_model_weights[down_experts_name] =
          Tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype, down_experts_shape, nullptr,
                 &(context_->device->GetMemoryManageStream()));
    }

    size_t dst_pitch = moe_inter_size_per_rank * GetTypeSize(host_weight_tensor.dtype);
    size_t src_pitch =
        moe_inter_size_per_rank * deepseek_v4_config_->moe_tensor_para_size * GetTypeSize(host_weight_tensor.dtype);
    size_t expert_pitch = moe_inter_size_per_rank * hidden_units * GetTypeSize(host_weight_tensor.dtype);
    size_t src_down_offset = deepseek_v4_config_->moe_tensor_para_size > 1
                                 ? (dev_rank / expert_parallel_config.expert_para_size) * dst_pitch
                                 : 0;
    Tensor& down_expert_tensor = device_model_weights.at(down_experts_name);
    Memcpy2DAsync(down_expert_tensor.GetPtr<uint8_t>() + static_cast<size_t>(expert_idx_) * expert_pitch, dst_pitch,
                  host_weight_tensor.GetPtr<uint8_t>() + src_down_offset, src_pitch, dst_pitch, hidden_units,
                  MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
    KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [MoE down] stored: {}, shape: {}, dtype: {}", dev_rank,
                                  down_experts_name, Vector2Str(std::vector<size_t>(down_expert_tensor.shape)),
                                  down_expert_tensor.dtype);
    handled = true;
    return Status();
  }
  return Status();
}

size_t DeepSeekV4WeightLoader::GetSharedExpertTensorParallelSize() const {
  return runtime_config_.enable_full_shared_expert ? 1 : context_->global->GetModelTensorParallelSize();
}

void DeepSeekV4WeightLoader::ProcessSharedExpertGateUpWeight(
    const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  // KLLM_PCP_OPT_8CARD: shared expert is node-wide-sharded, independent of CP's sequence sharding
  // -- under the "cp add-card" topology it must shard on the CP GROUP's width, not the full node
  // width (see GlobalContext::GetModelTensorParallelSize). Flag off is bit-identical to before.
  const size_t mlp_tensor_para_size = GetSharedExpertTensorParallelSize();
  bool is_this_weight_quant = deepseek_v4_config_->quant != nullptr && !deepseek_v4_config_->is_compressed_tensors;
  STATUS_CHECK_FAILURE(common_weight_loader_.SplitOptTrans(host_weight_tensor, dev_tensor, dev_rank,
                                                           mlp_tensor_para_size, !is_this_weight_quant,
                                                           GetWeightStagingLocation()));
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [shared expert gate_up fused] processed: {}, shape: {}, dtype: {}",
                                dev_rank, file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)),
                                dev_tensor.dtype);
  // Combine gate & up proj
  const bool is_gate = file_weight_name.find("gate_proj") != std::string::npos;
  const auto fused_name = GetReplacedName(file_weight_name, is_gate ? "gate_proj" : "up_proj", "gate_up_proj");
  STATUS_CHECK_FAILURE(common_weight_loader_.ConcatWeightSlice(dev_tensor, device_model_weights[fused_name],
                                                               is_this_weight_quant ? 0 : 1, is_gate ? 0 : 1));
}

void DeepSeekV4WeightLoader::ProcessSharedExpertDownWeight(
    const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  // KLLM_PCP_OPT_8CARD: see ProcessSharedExpertGateUpWeight's comment above.
  const size_t mlp_tensor_para_size = GetSharedExpertTensorParallelSize();
  bool is_this_weight_quant = deepseek_v4_config_->quant != nullptr && !deepseek_v4_config_->is_compressed_tensors;
  // W4A8_KLX: the per-row scale [out, 1] is replicated on every rank.
  const bool is_w4a8_klx_scale = deepseek_v4_config_->quant_config.method == QUANT_W4A8_KLX &&
                                 file_weight_name.find("weight_scale_inv") != std::string::npos;
  if (is_w4a8_klx_scale) {
    CopyToDevice(host_weight_tensor, dev_tensor, context_);
  } else {
    common_weight_loader_.TransSplitOptTrans(host_weight_tensor, dev_tensor, dev_rank, mlp_tensor_para_size,
                                             is_this_weight_quant);
  }
  device_model_weights[file_weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [shared expert down] stored: {}, shape: {}, dtype: {}", dev_rank,
                                file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

void DeepSeekV4WeightLoader::ProcessWqAWkvWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                                 int dev_rank, size_t q_lora_rank, size_t head_dim, bool has_block_size,
                                                 size_t block_n, int extracted_layer_idx,
                                                 std::unordered_map<std::string, Tensor>& device_model_weights) {
  // Fuse attn.wq_a and attn.wkv along dim=0 into attn.wqkv_a
  size_t loaded_first_dim = q_lora_rank + head_dim;
  // FP8 blockwise scales have one row per block_n weight rows; W4A8_KLX scales are per-row (shape [N, 1]),
  // so the row count is unchanged.
  if (file_weight_name.find("scale") != std::string::npos && has_block_size) {
    loaded_first_dim /= block_n;
  }
  CombineWeightByRow(file_weight_name, host_weight_tensor, "attn.wq_a", "attn.wkv", "attn.wqkv_a", device_model_weights,
                     dev_rank, loaded_first_dim);

  // For DSpark MTP layers (layer_id >= num_layer), after fusing wqkv_a, also expose
  // attn.wkv as a separate entry pointing to the wkv portion inside the fused wqkv_a tensor.
  // This avoids extra device memory allocation — the wkv view shares the same
  // underlying buffer as wqkv_a, offset by the wq_a portion's byte size.
  if (deepseek_v4_config_->dspark_config.dspark_block_size > 0 &&
      file_weight_name.find("attn.wkv") != std::string::npos &&
      extracted_layer_idx >= static_cast<int>(deepseek_v4_config_->num_layer)) {
    // Construct the fused name to look up the already-allocated wqkv_a tensor.
    std::string fused_name = file_weight_name;
    auto wkv_pos = fused_name.find("attn.wkv.");
    if (wkv_pos != std::string::npos) {
      fused_name.replace(wkv_pos, strlen("attn.wkv."), "attn.wqkv_a.");
      auto fused_it = device_model_weights.find(fused_name);
      if (fused_it != device_model_weights.end()) {
        const Tensor& fused_tensor = fused_it->second;
        // wkv portion starts after the wq_a portion: offset in bytes = fused_total - wkv_size
        size_t wkv_bytes = host_weight_tensor.GetTotalBytes();
        size_t fused_total_bytes = fused_tensor.GetTotalBytes();
        size_t offset_bytes = fused_total_bytes - wkv_bytes;
        size_t elem_size = GetTypeSize(host_weight_tensor.dtype);
        size_t offset_elems = offset_bytes / elem_size;
        // Create a view with the original wkv shape, sharing the fused tensor's memory.
        Tensor wkv_view = fused_tensor.GetView(host_weight_tensor.shape, offset_elems);
        // Construct the wkv name from the original file_weight_name (it already contains attn.wkv).
        device_model_weights[file_weight_name] = wkv_view;
        KLLM_LOG_DEBUG << fmt::format(
            "V4: Dev_rank: {}, [DSpark wkv view] stored: {}, shape: {}, offset_bytes: {}, dtype: {}", dev_rank,
            file_weight_name, Vector2Str(std::vector<size_t>(wkv_view.shape)), offset_bytes, wkv_view.dtype);
      }
    }
  }
}

void DeepSeekV4WeightLoader::ProcessWqBWoAWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                                 int dev_rank, size_t attn_tp_size, size_t o_local_groups,
                                                 size_t o_lora_rank,
                                                 std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  bool is_this_weight_quant = deepseek_v4_config_->quant != nullptr && !deepseek_v4_config_->is_compressed_tensors;
  common_weight_loader_.SplitOptTrans(host_weight_tensor, dev_tensor, dev_rank, attn_tp_size, !is_this_weight_quant);
  const bool is_wo_a = file_weight_name.find("attn.wo_a") != std::string::npos;
  if (is_wo_a && (dev_tensor.dtype == DataType::TYPE_FP16 || dev_tensor.dtype == DataType::TYPE_BF16)) {
    KLLM_CHECK_WITH_INFO(o_local_groups * o_lora_rank == dev_tensor.shape[0],
                         "o_local_groups * o_lora_rank != wo_a shape[0]");
    dev_tensor.shape = {o_local_groups, o_lora_rank, dev_tensor.shape[1]};
    if (!fc_use_transb_layout_) {
      weights_to_permute_[dev_rank].insert(file_weight_name);
    }
  } else if (is_wo_a && IsKunlunModel() && dev_tensor.dtype == DataType::TYPE_INT8) {
    // KUNLUN wo_a is INT8: present it in the 3-D [o_local_groups, o_lora_rank, K] form
    // the mla_int8_bmm kernel consumes. Only the shape metadata changes — a presentation
    // convention, hence IsKunlunModel() instead of the transb flag.
    KLLM_CHECK_WITH_INFO(o_local_groups * o_lora_rank == dev_tensor.shape[0],
                         "o_local_groups * o_lora_rank != wo_a shape[0]");
    dev_tensor.shape = {o_local_groups, o_lora_rank, dev_tensor.shape[1]};
  } else if (file_weight_name.find("attn.wo_a.weight_scale_inv") != std::string::npos && IsKunlunModel() &&
             dev_tensor.dtype == DataType::TYPE_FP32) {
    // The wo_a per-row scale mirrors the weight: [o_local_groups * o_lora_rank, 1] ->
    // [o_local_groups, o_lora_rank, 1]; shape only, bytes unchanged.
    KLLM_CHECK_WITH_INFO(o_local_groups * o_lora_rank == dev_tensor.shape[0],
                         "o_local_groups * o_lora_rank != wo_a scale shape[0]");
    dev_tensor.shape = {o_local_groups, o_lora_rank, dev_tensor.shape[1]};
  }
  device_model_weights[file_weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [attn q_b or wo_a fused] processed: {}, shape: {}, dtype: {}",
                                dev_rank, file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)),
                                dev_tensor.dtype);
}

void DeepSeekV4WeightLoader::ProcessWoBWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                              int dev_rank, size_t attn_tp_size,
                                              std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  bool is_this_weight_quant = deepseek_v4_config_->quant != nullptr && !deepseek_v4_config_->is_compressed_tensors;
  // W4A8_KLX: the per-row scale [out, 1] is replicated on every rank.
  const bool is_w4a8_klx_scale = deepseek_v4_config_->quant_config.method == QUANT_W4A8_KLX &&
                                 file_weight_name.find("weight_scale_inv") != std::string::npos;
  if (is_w4a8_klx_scale) {
    CopyToDevice(host_weight_tensor, dev_tensor, context_);
  } else {
    common_weight_loader_.TransSplitOptTrans(host_weight_tensor, dev_tensor, dev_rank, attn_tp_size,
                                             is_this_weight_quant);
  }
  device_model_weights[file_weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [attn wo_b] stored: {}, shape: {}, dtype: {}", dev_rank,
                                file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

void DeepSeekV4WeightLoader::ProcessGateWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                               int dev_rank,
                                               std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  // tid2eid on disk is int64 shape [vocab, topk], but the hash topk kernel reads it
  // as int32. Expert IDs fit in int32, so narrow at load time. Without this, every
  // other output slot of topk_ids gets the high 32 bits of the int64 (= 0 for small
  // expert IDs), producing a [id, 0, id, 0, ...] pattern.
  const bool is_tid2eid = file_weight_name.find("gate.tid2eid") != std::string::npos;
  if (is_tid2eid && host_weight_tensor.dtype == TYPE_INT64) {
    const int64_t* src = static_cast<const int64_t*>(host_weight_tensor.GetPtr<void>());
    const size_t n = host_weight_tensor.GetTotalBytes() / sizeof(int64_t);
    Tensor host_i32(MemoryLocation::LOCATION_HOST, TYPE_INT32, host_weight_tensor.shape);
    int32_t* dst = static_cast<int32_t*>(host_i32.GetPtr<void>());
    for (size_t i = 0; i < n; ++i) {
      dst[i] = static_cast<int32_t>(src[i]);
    }
    CopyToDevice(host_i32, dev_tensor, context_);
    KLLM_LOG_DEBUG << fmt::format("V4: tid2eid narrowed int64 -> int32 at load ({} elements)", n);
  } else {
    CopyToDevice(host_weight_tensor, dev_tensor, context_);
  }
  // KUNLUN trans_b keeps the router weight [experts, hidden] untransposed;
  // CUDA keeps the historical [hidden, experts] permute.
  if (file_weight_name.find("gate.weight") != std::string::npos && !fc_use_transb_layout_) {
    common_weight_loader_.PermuteWeight(dev_tensor, {1, 0}, dev_rank);
  }
  device_model_weights[file_weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [gate] stored: {}, shape: {}, dtype: {}", dev_rank, file_weight_name,
                                Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

void DeepSeekV4WeightLoader::ProcessHcWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                             int dev_rank, size_t hc_mult,
                                             std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  if (file_weight_name.find("hc_head_fn") != std::string::npos) {
    if (IsKunlunModel()) {
      // KUNLUN: the mHC backend consumes the hc_head_fn table unexpanded — no doubling, no assert.
      CopyToDevice(host_weight_tensor, dev_tensor, context_);
      KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [hc_head_fn] stored unexpanded: {}, shape: {}, dtype: {}",
                                    dev_rank, file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)),
                                    dev_tensor.dtype);
    } else {
      // For hc_head_fn, allocate a device tensor with shape[0]*2 to reserve space for the second half.
      // Copy the original data into the first half.
      std::vector<size_t> expanded_shape = host_weight_tensor.shape;
      expanded_shape[0] = expanded_shape[0] * 2;
      dev_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype, expanded_shape, nullptr,
                          &(context_->device->GetMemoryManageStream()));
      // Copy original host data to the first half of the expanded device tensor
      MemcpyAsync(dev_tensor.GetPtr<void>(), host_weight_tensor.GetPtr<void>(), host_weight_tensor.GetTotalBytes(),
                  MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
      if (expanded_shape[0] != hc_mult * 2) {
        KLLM_THROW(fmt::format("V4: hc_head_fn expanded shape[0]={} does not equal hc_mult*2={}, weight: {}",
                               expanded_shape[0], hc_mult * 2, file_weight_name));
      }
      KLLM_LOG_DEBUG << fmt::format(
          "V4: Dev_rank: {}, [hc_head_fn] expanded: {}, shape: {} (original shape[0]={}), dtype: {}", dev_rank,
          file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)), host_weight_tensor.shape[0],
          dev_tensor.dtype);
    }
  } else {
    CopyToDevice(host_weight_tensor, dev_tensor, context_);
    KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [hc_*] stored: {}, shape: {}, dtype: {}", dev_rank,
                                  file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)),
                                  dev_tensor.dtype);
  }
  device_model_weights[file_weight_name] = dev_tensor;
}

void DeepSeekV4WeightLoader::ProcessEmbedTokensWeight(const std::string& file_weight_name,
                                                      const Tensor& host_weight_tensor, int dev_rank,
                                                      std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  // KLLM_PCP_OPT_8CARD: unlike shared-expert (whose AllReduce was moved to attn_tp_comm, the CP
  // group's own width), embed_tokens' post-lookup merge is an AllGather on
  // forwarding_context.GetModelCommunicator() (see CommonModel::EmbedTokensUseGpu) -- that
  // communicator is always node-wide (every rank), NOT scoped to the CP group, so this weight's
  // shard width must stay GetTensorParallelSize() (the full device count) to match how many pieces
  // that AllGather actually reassembles. Using the narrower GetModelTensorParallelSize() here would
  // under-shard the weight relative to the AllGather's real width, inflating the reassembled hidden
  // dimension by a factor of cp_size. (Bug found 2026-11-03: this mismatch surfaced as MhcLayer's
  // "hidden.shape[1] == fn_w.shape[1]" assertion firing with hidden exactly cp_size x too wide.)
  common_weight_loader_.TransSplitOptTrans(host_weight_tensor, dev_tensor, dev_rank,
                                           context_->global->GetTensorParallelSize(), true);
  device_model_weights[file_weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [embed_tokens] stored: {}, shape: {}, dtype: {}", dev_rank,
                                file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

void DeepSeekV4WeightLoader::ProcessLmHeadWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                                 int dev_rank,
                                                 std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor permute_dev_tensor;
  // KUNLUN trans_b keeps the [V/tp, K] row slice untransposed;
  // CUDA keeps the historical post-split transpose to [K, V/tp].
  // KLLM_PCP_OPT_8CARD: lm_head's vocab shard must match CommonModel::Forward's pre-lm_head
  // ReduceSum/post-processing, which runs on forwarding_context.GetModelCommunicator() -- always
  // node-wide, never scoped to the CP group (see ProcessEmbedTokensWeight's comment for the same
  // reasoning and the bug this class of mismatch caused). GetTensorParallelSize() (full device
  // count), not GetModelTensorParallelSize(), is therefore correct here too.
  common_weight_loader_.SplitOptTrans(host_weight_tensor, permute_dev_tensor, dev_rank,
                                      context_->global->GetTensorParallelSize(), !fc_use_transb_layout_);
  device_model_weights[file_weight_name] = permute_dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [lm_head] stored: {}, shape: {}, dtype: {}", dev_rank,
                                file_weight_name, Vector2Str(std::vector<size_t>(permute_dev_tensor.shape)),
                                permute_dev_tensor.dtype);
}

void DeepSeekV4WeightLoader::ProcessMtpProjWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                                  int dev_rank,
                                                  std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  CopyToDevice(host_weight_tensor, dev_tensor, context_);
  device_model_weights[file_weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [MTP e/h_proj] stored: {}, shape: {}, dtype: {}", dev_rank,
                                file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

void DeepSeekV4WeightLoader::ProcessDsparkMainProjWeight(
    const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  CopyToDevice(host_weight_tensor, dev_tensor, context_);
  device_model_weights[file_weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [DSpark main_proj] stored: {}, shape: {}, dtype: {}", dev_rank,
                                file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

void DeepSeekV4WeightLoader::ProcessDsparkMarkovW1Weight(
    const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  CopyToDevice(host_weight_tensor, dev_tensor, context_);
  device_model_weights[file_weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [DSpark markov_w1] stored: {}, shape: {}, dtype: {}", dev_rank,
                                file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

void DeepSeekV4WeightLoader::ProcessDsparkMarkovW2Weight(
    const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  CopyToDevice(host_weight_tensor, dev_tensor, context_);
  // KUNLUN trans_b keeps markov_w2 as the untransposed [V, R] table;
  // CUDA keeps the historical [R, V] permute.
  if (!fc_use_transb_layout_) {
    common_weight_loader_.PermuteWeight(dev_tensor, {1, 0}, dev_rank);
  }
  device_model_weights[file_weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [DSpark markov_w2] stored: {}, shape: {}, dtype: {}", dev_rank,
                                file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

void DeepSeekV4WeightLoader::ProcessDsparkConfidenceHeadWeight(
    const std::string& file_weight_name, const Tensor& host_weight_tensor, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor;
  CopyToDevice(host_weight_tensor, dev_tensor, context_);
  common_weight_loader_.PermuteWeight(dev_tensor, {1, 0}, dev_rank);
  device_model_weights[file_weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [DSpark confidence_head] stored: {}, shape: {}, dtype: {}", dev_rank,
                                file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

void DeepSeekV4WeightLoader::ProcessApeWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                              int dev_rank,
                                              std::unordered_map<std::string, Tensor>& device_model_weights) {
  // Apply APE hotfix: equivalent to Python apply_ape_hotfix().
  // ape shape: [ratio, coff * head_dim], where coff = 1 + (ratio == 4).
  // When overlap (ratio == 4, coff == 2):
  //   1. chunk(ape, 2, dim=-1) → left [ratio, head_dim], right [ratio, head_dim]
  //   2. cat([left, right], dim=0) → [2*ratio, head_dim]
  //   3. view(ratio, -1) → [ratio, 2*head_dim]
  // For ratio != 4 (no overlap), just copy as-is.
  const size_t ratio = host_weight_tensor.shape[0];
  const size_t last_dim = host_weight_tensor.shape[1];
  const bool overlap = (ratio == 4);
  if (overlap) {
    const size_t half_dim = last_dim / 2;  // = head_dim
    const size_t elem_size = GetTypeSize(host_weight_tensor.dtype);

    // Create a host buffer for the transformed ape
    Tensor host_ape_transformed(MemoryLocation::LOCATION_HOST, host_weight_tensor.dtype, host_weight_tensor.shape);
    const char* src = static_cast<const char*>(host_weight_tensor.GetPtr<void>());
    char* dst = static_cast<char*>(host_ape_transformed.GetPtr<void>());

    // orders = [0, 1] (is_model_2604 = true)
    // concat([left, right], dim=0) → [2*ratio, half_dim], then view(ratio, last_dim)
    // Result row i = [concat_row[2*i], concat_row[2*i+1]]
    // concat_row[j] for j < ratio: left[j] = src[j * last_dim ... j * last_dim + half_dim - 1]
    // concat_row[j] for j >= ratio: right[j-ratio] = src[(j-ratio) * last_dim + half_dim ... ]
    for (size_t i = 0; i < ratio; ++i) {
      size_t concat_row_0 = 2 * i;  // index into [2*ratio, half_dim]
      size_t concat_row_1 = 2 * i + 1;

      // First half of dst row i ← concat_row_0
      const char* src_ptr_0;
      if (concat_row_0 < ratio) {
        // from left: src[concat_row_0 * last_dim], length half_dim
        src_ptr_0 = src + concat_row_0 * last_dim * elem_size;
      } else {
        // from right: src[(concat_row_0 - ratio) * last_dim + half_dim], length half_dim
        src_ptr_0 = src + (concat_row_0 - ratio) * last_dim * elem_size + half_dim * elem_size;
      }
      memcpy(dst + i * last_dim * elem_size, src_ptr_0, half_dim * elem_size);

      // Second half of dst row i ← concat_row_1
      const char* src_ptr_1;
      if (concat_row_1 < ratio) {
        src_ptr_1 = src + concat_row_1 * last_dim * elem_size;
      } else {
        src_ptr_1 = src + (concat_row_1 - ratio) * last_dim * elem_size + half_dim * elem_size;
      }
      memcpy(dst + i * last_dim * elem_size + half_dim * elem_size, src_ptr_1, half_dim * elem_size);
    }

    Tensor dev_tensor;
    CopyToDevice(host_ape_transformed, dev_tensor, context_);
    device_model_weights[file_weight_name] = dev_tensor;
  } else {
    // No overlap, just copy as-is
    Tensor dev_tensor;
    CopyToDevice(host_weight_tensor, dev_tensor, context_);
    device_model_weights[file_weight_name] = dev_tensor;
  }
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [APE hotfix] {}, shape: {}, overlap: {}", dev_rank, file_weight_name,
                                Vector2Str(std::vector<size_t>(host_weight_tensor.shape)), overlap);
}

void DeepSeekV4WeightLoader::ProcessCsaHcaWeight(const std::string& file_weight_name, const Tensor& host_weight_tensor,
                                                 int dev_rank, size_t attn_tp_size,
                                                 std::unordered_map<std::string, Tensor>& device_model_weights) {
  // Fuse compressor.wkv and compressor.wgate along dim=0 into compressor.wkv_gate
  if (file_weight_name.find("compressor.wkv") != std::string::npos ||
      file_weight_name.find("compressor.wgate") != std::string::npos) {
    CombineWeightByRow(file_weight_name, host_weight_tensor, "compressor.wkv", "compressor.wgate",
                       "compressor.wkv_gate", device_model_weights, dev_rank);
  } else {
    Tensor dev_tensor;
    if (file_weight_name.find("attn_sink") != std::string::npos && attn_tp_size > 1) {
      // Rotate attn_sink so this rank's local heads are at the front.
      // The attention kernel reads the first n_local_heads entries.
      const size_t head_num = host_weight_tensor.shape[0];
      const size_t n_local_heads = head_num / attn_tp_size;
      const size_t attn_dev_rank = dev_rank % attn_tp_size;
      const size_t elem_size = GetTypeSize(host_weight_tensor.dtype);
      KLLM_CHECK_WITH_INFO(
          head_num % attn_tp_size == 0,
          fmt::format("attn_sink head_num {} not divisible by attn_tp_size {}", head_num, attn_tp_size));

      Tensor host_reordered(MemoryLocation::LOCATION_HOST, host_weight_tensor.dtype, host_weight_tensor.shape);
      const char* src = static_cast<const char*>(host_weight_tensor.GetPtr<void>());
      char* dst = static_cast<char*>(host_reordered.GetPtr<void>());

      const size_t local_bytes = n_local_heads * elem_size;
      const size_t rank_offset = attn_dev_rank * local_bytes;
      memcpy(dst, src + rank_offset, local_bytes);
      memcpy(dst + local_bytes, src, rank_offset);
      memcpy(dst + local_bytes + rank_offset, src + rank_offset + local_bytes,
             head_num * elem_size - local_bytes - rank_offset);

      CopyToDevice(host_reordered, dev_tensor, context_);
      KLLM_LOG_DEBUG << fmt::format(
          "V4: Dev_rank: {}, [attn_sink reorder] head_num={}, n_local_heads={}, attn_dev_rank={}", dev_rank, head_num,
          n_local_heads, attn_dev_rank);
    } else {
      CopyToDevice(host_weight_tensor, dev_tensor, context_);
    }
    // KUNLUN trans_b keeps both indexer projections untransposed; CUDA permutes.
    if (file_weight_name.find("attn.indexer.weights_proj") != std::string::npos && !fc_use_transb_layout_) {
      common_weight_loader_.PermuteWeight(dev_tensor, {1, 0}, dev_rank);
    }
    if (file_weight_name.find("attn.indexer.wk.weight") != std::string::npos && !fc_use_transb_layout_ &&
        host_weight_tensor.dtype != DataType::TYPE_FP8_E4M3 &&
        host_weight_tensor.dtype != DataType::TYPE_BLOCK_FP8_E4M3) {
      common_weight_loader_.PermuteWeight(dev_tensor, {1, 0}, dev_rank);
    }
    device_model_weights[file_weight_name] = dev_tensor;
    KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [CSA/HCA *] stored: {}, shape: {}, dtype: {}", dev_rank,
                                  file_weight_name, Vector2Str(std::vector<size_t>(dev_tensor.shape)),
                                  dev_tensor.dtype);
  }
}

Status DeepSeekV4WeightLoader::ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights,
                                                   int dev_rank,
                                                   std::unordered_map<std::string, Tensor>& device_model_weights,
                                                   std::unordered_map<std::string, Tensor>& left_host_weights) {
  // The W4A8_KLX checkpoint is not FP8 blockwise, but shares the V4 loader: its INT8 / INT4 weights carry
  // per-row fp32 scales, handled by the W4A8_KLX branch in PostProcessModelWeights.
  const bool is_w4a8_klx = deepseek_v4_config_->quant_config.method == QUANT_W4A8_KLX;
  if (!deepseek_v4_config_->quant_config.is_fp8_blockwise && !is_w4a8_klx) {
    KLLM_THROW("DeepSeekV4 only supports fp8_blockwise or w4a8_int4 (Kunlun) quantization");
  }
  // Backstop for the check in the config parser: W4A8_KLX scales are only converted under ENABLE_KUNLUN.
#ifndef ENABLE_KUNLUN
  if (is_w4a8_klx) {
    KLLM_THROW("W4A8_KLX requires a Kunlun build");
  }
#endif  // ENABLE_KUNLUN
  // GetAttentionWeightShardSize() (= tp/(dp*cp)) rather than GetAttentionTensorParallelSize() (= tp/dp):
  // under PCP the CP group already consumes the token dimension, so attention weights must NOT also be
  // head-sharded on the same ranks -- the CP group has no spare rank to hold a matching head shard.
  // Concretely, tp=2/cp=2 would otherwise load head 0-31 on rank0 and 32-63 on rank1 while the two ranks
  // also hold disjoint token subsets, so O_PROJ's cross-head partial sum could never be completed (its
  // attn_tp_comm sub-group degenerates to width 1 for that topology, making the AllReduce a no-op and
  // dropping half the heads' contribution). Sharding on tp/(dp*cp) leaves every rank with the full head
  // set (64 at tp=2/cp=2, i.e. no head sharding at all), which is exactly what MLA's PCP does -- see
  // GlobalContext::GetAttentionWeightShardSize's doc comment. CP disabled: tp/(dp*cp) == tp/dp, so the
  // non-CP path is bit-identical to before.
  size_t attn_tp_size = context_->global->GetAttentionWeightShardSize();

  size_t num_experts = deepseek_v4_config_->moe_config.num_experts;
  bool use_vllm_moe = deepseek_v4_config_->moe_config.use_vllm_moe;
  KLLM_LOG_DEBUG << fmt::format("num_experts = {}, use_vllm_moe = {}", num_experts, use_vllm_moe);
  KLLM_LOG_DEBUG << "is_fp8_blockwise: " << deepseek_v4_config_->quant_config.is_fp8_blockwise;
  size_t num_layers = deepseek_v4_config_->num_layer;
  if (pipeline_config_.lower_nextn_layer_idx >= num_layers) {
    num_layers += pipeline_config_.upper_nextn_layer_idx - pipeline_config_.lower_nextn_layer_idx + 1;
  }

  // Expert map and this rank's expert window; see BuildExpertMap.
  std::vector<std::vector<int>> expert_map;
  BuildExpertMap(dev_rank, num_layers, expert_map, device_model_weights);
  KLLM_LOG_DEBUG << fmt::format("V4: num_layers={}, upper_nextn_layer_idx={}, lower_nextn_layer_idx={}", num_layers,
                                pipeline_config_.upper_nextn_layer_idx, pipeline_config_.lower_nextn_layer_idx);

  // MoE shape calculations. The expert dimension is resolved per layer inside ProcessMoeExpertWeight,
  // since a DSpark stage owns fewer experts than the backbone.
  size_t moe_inter_size_per_rank =
      DivRoundUp(deepseek_v4_config_->moe_config.moe_inter_size, deepseek_v4_config_->moe_tensor_para_size);
  size_t hidden_units = deepseek_v4_config_->hidden_units;

  size_t q_lora_rank = static_cast<size_t>(deepseek_v4_config_->dsv4_attn_config.q_lora_rank);
  size_t o_groups = static_cast<size_t>(deepseek_v4_config_->dsv4_attn_config.o_groups);
  size_t o_local_groups = DivRoundUp(o_groups, attn_tp_size);
  size_t o_lora_rank = static_cast<size_t>(deepseek_v4_config_->dsv4_attn_config.o_lora_rank);
  size_t head_dim = static_cast<size_t>(deepseek_v4_config_->size_per_head);
  // Only FP8 blockwise carries a 2-D block size. W4A8_KLX scales are per-row and leave it empty, so reading
  // [0]/[1] unconditionally would be out of bounds there.
  const bool has_block_size = deepseek_v4_config_->quant_config.weight_block_size.size() == 2;
  size_t block_n = has_block_size ? deepseek_v4_config_->quant_config.weight_block_size[0] : 0;
  size_t block_k = has_block_size ? deepseek_v4_config_->quant_config.weight_block_size[1] : 0;
  KLLM_LOG_DEBUG << fmt::format("V4: block_n={}, block_k={}", block_n, block_k);
  // Attention config (V4 uses CSA, not MLA — no kv_lora_rank or v_head_dim)
  // size_t attn_tp_size = context_->global->GetAttentionTensorParallelSize();
  // size_t attn_dev_rank = dev_rank % attn_tp_size;
  // size_t qk_rope_head_dim = deepseek_v4_config_->csa_config.qk_rope_head_dim;
  // size_t qk_nope_head_dim = deepseek_v4_config_->size_per_head - qk_rope_head_dim;
  // size_t head_num = deepseek_v4_config_->head_num;
  // size_t head_num_tp = static_cast<size_t>(DivRoundUp(deepseek_v4_config_->head_num, attn_tp_size));
  size_t hc_mult = static_cast<size_t>(deepseek_v4_config_->mhc_config.hc_mult);

  for (auto& [origin_file_weight_name, host_weight_tensor] : host_model_weights) {
    std::string file_weight_name = origin_file_weight_name;

    // Rewrite MTP weight names: model.mtp.<idx>.xxx → model.layers.<num_layer+idx>.xxx
    // so that MTP weights get unique layer indices and avoid collision with
    // regular layer-0 weights in GetExpertsIdx.
    if (auto mtp_pos = file_weight_name.find("model.mtp."); mtp_pos != std::string::npos) {
      // Skip mtp layers when dsiabled
      if (num_layers == deepseek_v4_config_->num_layer) {
        continue;
      }
      if (auto dot_pos = file_weight_name.find('.', mtp_pos + strlen("model.mtp.")); dot_pos != std::string::npos) {
        int mtp_idx = std::stoi(
            file_weight_name.substr(mtp_pos + strlen("model.mtp."), dot_pos - mtp_pos - strlen("model.mtp.")));
        int mapped_layer = static_cast<int>(deepseek_v4_config_->num_layer) + mtp_idx;
        file_weight_name = file_weight_name.substr(0, mtp_pos) + "model.layers." + std::to_string(mapped_layer) + "." +
                           file_weight_name.substr(dot_pos + 1);
        KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, MTP rewrite: {} -> {}", dev_rank, origin_file_weight_name,
                                      file_weight_name);
      }
    }

    // Skip weights whose layer_idx >= num_layers
    int extracted_layer_idx = GetLayerIdxFromName(file_weight_name);
    if (extracted_layer_idx >= 0 && static_cast<size_t>(extracted_layer_idx) >= num_layers) {
      KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, skipping weight (layer_idx={} >= num_layers={}): {}", dev_rank,
                                    extracted_layer_idx, num_layers, file_weight_name);
      continue;
    }

    KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, processing weight: {}, shape: {}, dtype: {}", dev_rank,
                                  file_weight_name, Vector2Str(std::vector<size_t>(host_weight_tensor.shape)),
                                  host_weight_tensor.dtype);

    // =====================================================================
    // 1. MoE expert weights (gate_proj, up_proj, down_proj + their FP8 scales)
    // =====================================================================
    if (file_weight_name.find(".experts.") != std::string::npos) {
      bool handled = false;
      STATUS_CHECK_RETURN(ProcessMoeExpertWeight(file_weight_name, host_weight_tensor, dev_rank,
                                                 moe_inter_size_per_rank, hidden_units, use_vllm_moe, expert_map,
                                                 device_model_weights, handled));
      if (handled) {
        continue;
      }
    }

    // =====================================================================
    // 2. Shared expert (gate_proj, up_proj, down_proj)
    //    V4 ALL layers are MoE, so no dense MLP layer handling needed.
    // =====================================================================
    if (CheckWeightNameMatched(file_weight_name, {".mlp.shared_expert.gate_proj", ".mlp.shared_expert.up_proj"},
                               false)) {
      ProcessSharedExpertGateUpWeight(file_weight_name, host_weight_tensor, dev_rank, device_model_weights);
      continue;
    }

    if (CheckWeightNameMatched(file_weight_name, {".mlp.shared_expert.down_proj"}, false)) {
      ProcessSharedExpertDownWeight(file_weight_name, host_weight_tensor, dev_rank, device_model_weights);
      continue;
    }

    // =====================================================================
    // 3. CSA/HCA attention weights
    //    compressor, indexer, attn_sink, wq_a, wq_b, wo_a, wo_b, wkv
    // =====================================================================
    if (file_weight_name.find("attn.indexer") != std::string::npos ||
        file_weight_name.find("attn.compressor") != std::string::npos ||
        file_weight_name.find("attn_sink") != std::string::npos || file_weight_name.find("norm") != std::string::npos) {
      if (file_weight_name.find(".ape") != std::string::npos) {
        ProcessApeWeight(file_weight_name, host_weight_tensor, dev_rank, device_model_weights);
      } else {
        ProcessCsaHcaWeight(file_weight_name, host_weight_tensor, dev_rank, attn_tp_size, device_model_weights);
      }
      continue;
    }

    if (file_weight_name.find("attn.wq_a") != std::string::npos ||
        file_weight_name.find("attn.wkv") != std::string::npos) {
      ProcessWqAWkvWeight(file_weight_name, host_weight_tensor, dev_rank, q_lora_rank, head_dim, has_block_size,
                          block_n, extracted_layer_idx, device_model_weights);
      continue;
    }

    if (file_weight_name.find("attn.wq_b") != std::string::npos ||
        file_weight_name.find("attn.wo_a") != std::string::npos) {
      ProcessWqBWoAWeight(file_weight_name, host_weight_tensor, dev_rank, attn_tp_size, o_local_groups, o_lora_rank,
                          device_model_weights);
      continue;
    }

    if (file_weight_name.find("attn.wo_b") != std::string::npos) {
      ProcessWoBWeight(file_weight_name, host_weight_tensor, dev_rank, attn_tp_size, device_model_weights);
      continue;
    }

    // =====================================================================
    // 4. Gate layers, gate weight, gate bias, gate.tid2eid
    // =====================================================================
    if (file_weight_name.find("gate.weight") != std::string::npos ||
        file_weight_name.find("gate.e_score_correction_bias") != std::string::npos ||
        file_weight_name.find("gate.tid2eid") != std::string::npos) {
      ProcessGateWeight(file_weight_name, host_weight_tensor, dev_rank, device_model_weights);
      continue;
    }

    // =====================================================================
    // 5. Hyper-Connection weights (hc_attn_*, hc_ffn_*, hc_head_*)
    //    Directly loaded to each device without splitting or transposing.
    // =====================================================================
    // NOTICE(winminkong): mhc中的权重可能也有需要转置的权重
    if (file_weight_name.find("hc_") != std::string::npos) {
      ProcessHcWeight(file_weight_name, host_weight_tensor, dev_rank, hc_mult, device_model_weights);
      continue;
    }

    // =====================================================================
    // 6. model.embed_tokens.weight: transpose, split by TP, transpose back
    // =====================================================================
    if (CheckWeightNameMatched(file_weight_name, {"model.embed_tokens.weight"}, true)) {
      ProcessEmbedTokensWeight(file_weight_name, host_weight_tensor, dev_rank, device_model_weights);
      continue;
    }

    // =====================================================================
    // 7. lm_head.weight: split along axis=0, then transpose
    // =====================================================================
    if (CheckWeightNameMatched(file_weight_name, {"lm_head.weight"}, true)) {
      ProcessLmHeadWeight(file_weight_name, host_weight_tensor, dev_rank, device_model_weights);
      continue;
    }

    // =====================================================================
    // 8. MTP-specific weights
    //     e_proj/h_proj: independent weights, no fuse, no split
    // =====================================================================
    if (file_weight_name.find("e_proj.weight") != std::string::npos ||
        file_weight_name.find("h_proj.weight") != std::string::npos) {
      ProcessMtpProjWeight(file_weight_name, host_weight_tensor, dev_rank, device_model_weights);
      continue;
    }

    // =====================================================================
    // 8b. DSpark MTP weights (main_proj, markov_head, confidence_head)
    // =====================================================================
    // main_proj: direct copy to each device, no TP split
    if (file_weight_name.find("main_proj.weight") != std::string::npos) {
      ProcessDsparkMainProjWeight(file_weight_name, host_weight_tensor, dev_rank, device_model_weights);
      continue;
    }

    // markov_head.markov_w1: replicate full weight on every rank.
    if (file_weight_name.find("markov_head.markov_w1.weight") != std::string::npos) {
      ProcessDsparkMarkovW1Weight(file_weight_name, host_weight_tensor, dev_rank, device_model_weights);
      continue;
    }

    // markov_head.markov_w2: replicate full weight on every rank
    // (CUDA transposes [V, R] -> [R, V]; KUNLUN trans_b keeps [V, R]).
    if (file_weight_name.find("markov_head.markov_w2.weight") != std::string::npos) {
      ProcessDsparkMarkovW2Weight(file_weight_name, host_weight_tensor, dev_rank, device_model_weights);
      continue;
    }

    // confidence_head.proj: adaptive MTP only, no TP split, copy then transpose
    if (file_weight_name.find("confidence_head.proj.weight") != std::string::npos) {
      if (runtime_config_.enable_adaptive_mtp) {
        ProcessDsparkConfidenceHeadWeight(file_weight_name, host_weight_tensor, dev_rank, device_model_weights);
      }
      continue;
    }

    // =====================================================================
    // 9. Fallback: any unmatched weight, log warning and direct copy
    // =====================================================================
    KLLM_LOG_WARNING << fmt::format("V4: Unhandled weight: {}, shape: {}, doing direct copy.", file_weight_name,
                                    Vector2Str(std::vector<size_t>(host_weight_tensor.shape)));
    Tensor dev_tensor;
    CopyToDevice(host_weight_tensor, dev_tensor, context_);
    device_model_weights[file_weight_name] = dev_tensor;
  }

  return Status();
}

#ifdef ENABLE_KUNLUN
Status DeepSeekV4WeightLoader::CreateW4A8KlxScales(std::unordered_set<std::string>& post_processed_weights,
                                                   std::unordered_map<std::string, Tensor>& dev_weights_map,
                                                   int dev_rank) {
  // W4A8_KLX: each INT8 weight carries a per-row fp32 dequant scale; the Kunlun kernels expect the
  // max-abs form, so it is converted once in place (routed experts INT4 packed -> * 7; true INT8 -> * 127).
  // Not idempotent; guarded by w4a8_klx_scales_converted_.
  KLLM_CHECK_WITH_INFO(!w4a8_klx_scales_converted_,
                       "V4: W4A8_KLX scale conversion already ran on this loader; the in-place multiply would "
                       "compound the factor");
  w4a8_klx_scales_converted_ = true;

  auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(
      context_->device->ext->GetXpuKernelContext(context_->device->GetMemoryManageStream().Get()));

  for (auto& [weight_name, weight_tensor] : dev_weights_map) {
    if (weight_tensor.dtype != DataType::TYPE_INT8) {
      continue;
    }
    const std::string weight_scale_name = weight_name + "_scale_inv";
    auto scale_iter = dev_weights_map.find(weight_scale_name);
    if (scale_iter == dev_weights_map.end()) {
      // Same as the V3 loader: a weight without a scale is left unbound rather than failing the load.
      continue;
    }
    Tensor& scale_tensor = scale_iter->second;
    KLLM_CHECK_WITH_INFO(scale_tensor.dtype == DataType::TYPE_FP32,
                         fmt::format("V4: W4A8_KLX weight scale must be fp32: {}", weight_scale_name));
    // The draft wkv scale aliases the tail of wqkv_a's scale. Convert the fused buffer only;
    // both weights are bound below, independently of their iteration order.
    const float factor = W4A8KlxScaleFactor(weight_name);
    float* scale_ptr = scale_tensor.GetPtr<float>();
    const int64_t scale_len = static_cast<int64_t>(scale_tensor.GetElementNumber());
    std::string fused_scale_name = weight_scale_name;
    const auto wkv_pos = fused_scale_name.find("attn.wkv.");
    if (wkv_pos != std::string::npos) {
      fused_scale_name.replace(wkv_pos, strlen("attn.wkv."), "attn.wqkv_a.");
    }
    const auto fused_scale = dev_weights_map.find(fused_scale_name);
    const bool is_wkv_scale_view =
        wkv_pos != std::string::npos && fused_scale != dev_weights_map.end() &&
        fused_scale->second.GetElementNumber() >= scale_tensor.GetElementNumber() &&
        scale_ptr == fused_scale->second.GetPtr<float>() +
                         (fused_scale->second.GetElementNumber() - scale_tensor.GetElementNumber());
    if (!is_wkv_scale_view) {
      KLLM_CHECK_WITH_INFO(XpuMulScalar<float>(xpuctx, scale_ptr, scale_ptr, factor, scale_len) == 0,
                           fmt::format("V4: W4A8_KLX scale conversion failed: {}", weight_scale_name));
    }

    // Bind the scale, then publish the quant mode + layout so MatMulLayerFactory routes exactly the
    // bound weights to KunlunInt8MatMulLayer. Without the status the factory falls back on
    // quant_config.method alone, which would also catch INT8 tensors that never got a scale bound.
    weight_tensor.weight_scales = &scale_tensor;
    WeightStatus weight_status;
    weight_status.quant_mode = QuantMode::QUANT_W4A8_KLX;
    if (weight_tensor.shape.size() == 3) {
      // Stacked routed experts [E, N, K/2] are INT4 packed: the real K is twice the stored dim. Any
      // other 3-D INT8 tensor (attn.wo_a) is true INT8 with no packing.
      weight_status.layout["n"] = weight_tensor.shape[1];
      weight_status.layout["k"] =
          IsW4A8KlxRoutedExpertName(weight_name) ? weight_tensor.shape[2] * 2 : weight_tensor.shape[2];
    } else if (weight_tensor.shape.size() == 2) {
      // trans_b layout: the weight stays [N, K].
      weight_status.layout["n"] = weight_tensor.shape[0];
      weight_status.layout["k"] = weight_tensor.shape[1];
    }
    context_->device->SetWeightStatus(weight_name, weight_status);

    KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [PostProcess] W4A8_KLX bound scale {} (x{}) -> {} (shape: {})",
                                  dev_rank, weight_scale_name, factor, weight_name,
                                  Vector2Str(std::vector<size_t>(weight_tensor.shape)));
    post_processed_weights.insert(weight_scale_name);
    post_processed_weights.insert(weight_name);
  }
  return Status();
}
#endif  // ENABLE_KUNLUN

#ifdef ENABLE_CUDA
// Decode shared-expert absorption: quantize FP8 shared_expert weights into expert slot E
// (appended after the E routed experts) before Humming repack/preprocess, keeping the
// original FP8 shared_expert weights intact for prefill and fallback paths.
Status DeepSeekV4WeightLoader::AbsorbSharedExpertWeights(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                                         int dev_rank) {
  if (deepseek_v4_config_ == nullptr || deepseek_v4_config_->quant_config.expert_dtype != "fp4" ||
      runtime_config_.fp4_moe_backend != FP4_MOE_BACKEND_TYPE::FP4HummingW4A8) {
    return Status();
  }
  cudaStream_t stream = context_->device->GetMemoryManageStream().Get();
  const ExpertParallelConfig& ep = deepseek_v4_config_->expert_parallel_config;
  const size_t global_ep = static_cast<size_t>(ep.expert_world_size) * static_cast<size_t>(ep.expert_para_size);
  const size_t moe_inter_size_per_rank =
      DivRoundUp(deepseek_v4_config_->moe_config.moe_inter_size, deepseek_v4_config_->moe_tensor_para_size);
  const size_t hidden_units = deepseek_v4_config_->hidden_units;
  std::string absorb_reject_reason;
  if (!CanAbsorbSharedExpertWeights(&absorb_reject_reason)) {
    bool blocked_by_fast_moe = false;
    const bool switch_on = ResolveDecodeSharedExpertAbsorption(runtime_config_, &blocked_by_fast_moe);
    if (!switch_on && !blocked_by_fast_moe) {
      KLLM_LOG_INFO << fmt::format("V4: Dev_rank: {}, [PostProcess] decode shared-expert absorption skipped: {}",
                                   dev_rank, absorb_reject_reason);
    } else {
      KLLM_LOG_WARNING << fmt::format("V4: Dev_rank: {}, [PostProcess] decode shared-expert absorption rejected: {}",
                                      dev_rank, absorb_reject_reason);
    }
    return Status();
  }

  const int64_t block_n =
      deepseek_v4_config_->quant_config.weight_block_size.size() == 2
          ? static_cast<int64_t>(deepseek_v4_config_->quant_config.weight_block_size[0])
          : 0;
  const int64_t block_k =
      deepseek_v4_config_->quant_config.weight_block_size.size() == 2
          ? static_cast<int64_t>(deepseek_v4_config_->quant_config.weight_block_size[1])
          : 0;
  const size_t scale_h_blocks = (block_k > 0) ? DivRoundUp(hidden_units, static_cast<size_t>(block_k)) : 0;
  const size_t scale_i_blocks = (block_n > 0) ? DivRoundUp(moe_inter_size_per_rank, static_cast<size_t>(block_n)) : 0;
  const size_t down_scale_h_blocks = (block_n > 0) ? DivRoundUp(hidden_units, static_cast<size_t>(block_n)) : 0;
  const size_t down_scale_i_blocks =
      (block_k > 0) ? DivRoundUp(moe_inter_size_per_rank, static_cast<size_t>(block_k)) : 0;

  std::vector<std::pair<int, std::string>> candidate_layers;
  const std::string kPrefix = "model.layers.";
  const std::string kSuffix = ".mlp.experts.up_gate_proj.weight";
  for (const auto& [wname, wt] : dev_weights_map) {
    if (wt.dtype != DataType::TYPE_FP4_E2M1FN_x2 || wt.shape.size() != 3) continue;
    if (wname.rfind(kPrefix, 0) != 0) continue;
    const size_t suf_pos = wname.find(kSuffix, kPrefix.size());
    if (suf_pos == std::string::npos || suf_pos + kSuffix.size() != wname.size()) continue;
    const char* num_begin = wname.data() + kPrefix.size();
    const char* num_end = wname.data() + suf_pos;
    int layer_idx = -1;
    const auto [ptr, ec] = std::from_chars(num_begin, num_end, layer_idx);
    if (ec != std::errc() || ptr != num_end || layer_idx < 0) {
      KLLM_LOG_WARNING << fmt::format("V4: Dev_rank: {}, [PostProcess] skipping unexpected weight key '{}'",
                                      dev_rank, wname);
      continue;
    }
    candidate_layers.emplace_back(layer_idx, wname);
  }

  size_t absorbed_layers = 0;
  for (const auto& [layer_idx, up_gate_w_name] : candidate_layers) {
    const size_t routed_per_rank =
        (global_ep > 0) ? DivRoundUp(GetLayerNumRoutedExperts(layer_idx), global_ep) : 0;
    const std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
    const std::string up_gate_s_name = layer_prefix + ".mlp.experts.up_gate_proj.weight_scale_inv";
    const std::string down_w_name = layer_prefix + ".mlp.experts.down_proj.weight";
    const std::string down_s_name = layer_prefix + ".mlp.experts.down_proj.weight_scale_inv";

    auto up_gate_w_it = dev_weights_map.find(up_gate_w_name);
    auto up_gate_s_it = dev_weights_map.find(up_gate_s_name);
    auto down_w_it = dev_weights_map.find(down_w_name);
    auto down_s_it = dev_weights_map.find(down_s_name);
    if (up_gate_w_it == dev_weights_map.end() || up_gate_w_it->second.shape[0] != routed_per_rank + 1) {
      continue;
    }

    auto shrink_to_routed = [&]() {
      if (up_gate_w_it != dev_weights_map.end() && !up_gate_w_it->second.shape.empty() &&
          up_gate_w_it->second.shape[0] == routed_per_rank + 1) {
        up_gate_w_it->second.shape[0] = routed_per_rank;
      }
      if (up_gate_s_it != dev_weights_map.end() && !up_gate_s_it->second.shape.empty() &&
          up_gate_s_it->second.shape[0] == routed_per_rank + 1) {
        up_gate_s_it->second.shape[0] = routed_per_rank;
      }
      if (down_w_it != dev_weights_map.end() && !down_w_it->second.shape.empty() &&
          down_w_it->second.shape[0] == routed_per_rank + 1) {
        down_w_it->second.shape[0] = routed_per_rank;
      }
      if (down_s_it != dev_weights_map.end() && !down_s_it->second.shape.empty() &&
          down_s_it->second.shape[0] == routed_per_rank + 1) {
        down_s_it->second.shape[0] = routed_per_rank;
      }
    };

    const bool expert_shapes_ok =
        block_n > 0 && block_k > 0 &&
        up_gate_s_it != dev_weights_map.end() && down_w_it != dev_weights_map.end() &&
        down_s_it != dev_weights_map.end() &&
        up_gate_w_it->second.shape ==
            std::vector<size_t>({routed_per_rank + 1, moe_inter_size_per_rank * 2, hidden_units / 2}) &&
        up_gate_s_it->second.shape ==
            std::vector<size_t>({routed_per_rank + 1, moe_inter_size_per_rank * 2, hidden_units / 32}) &&
        down_w_it->second.shape ==
            std::vector<size_t>({routed_per_rank + 1, hidden_units, moe_inter_size_per_rank / 2}) &&
        down_s_it->second.shape ==
            std::vector<size_t>({routed_per_rank + 1, hidden_units, moe_inter_size_per_rank / 32});
    if (!expert_shapes_ok) {
      shrink_to_routed();
      continue;
    }

    const std::string sh_gu_w_name = layer_prefix + ".mlp.shared_expert.gate_up_proj.weight";
    const std::string sh_gu_s_name = layer_prefix + ".mlp.shared_expert.gate_up_proj.weight_scale_inv";
    const std::string sh_dn_w_name = layer_prefix + ".mlp.shared_expert.down_proj.weight";
    const std::string sh_dn_s_name = layer_prefix + ".mlp.shared_expert.down_proj.weight_scale_inv";

    auto sh_gu_w_it = dev_weights_map.find(sh_gu_w_name);
    auto sh_gu_s_it = dev_weights_map.find(sh_gu_s_name);
    auto sh_dn_w_it = dev_weights_map.find(sh_dn_w_name);
    auto sh_dn_s_it = dev_weights_map.find(sh_dn_s_name);
    auto is_fp8 = [](DataType dt) {
      return dt == DataType::TYPE_FP8_E4M3 || dt == DataType::TYPE_BLOCK_FP8_E4M3;
    };
    const bool shared_ok =
        sh_gu_w_it != dev_weights_map.end() && sh_gu_s_it != dev_weights_map.end() &&
        sh_dn_w_it != dev_weights_map.end() && sh_dn_s_it != dev_weights_map.end() &&
        is_fp8(sh_gu_w_it->second.dtype) && is_fp8(sh_dn_w_it->second.dtype) &&
        sh_gu_s_it->second.dtype == DataType::TYPE_FP32 && sh_dn_s_it->second.dtype == DataType::TYPE_FP32 &&
        sh_gu_w_it->second.shape == std::vector<size_t>({moe_inter_size_per_rank * 2, hidden_units}) &&
        sh_gu_s_it->second.shape == std::vector<size_t>({scale_i_blocks * 2, scale_h_blocks}) &&
        sh_dn_w_it->second.shape == std::vector<size_t>({hidden_units, moe_inter_size_per_rank}) &&
        sh_dn_s_it->second.shape == std::vector<size_t>({down_scale_h_blocks, down_scale_i_blocks});
    if (!shared_ok) {
      KLLM_LOG_INFO << fmt::format(
          "V4: Dev_rank: {}, [PostProcess] skip shared-expert absorption for layer {} (missing or incompatible "
          "shared_expert weights), keeping {} routed experts",
          dev_rank, layer_idx, routed_per_rank);
      shrink_to_routed();
      continue;
    }

    const size_t gu_half_w_bytes = moe_inter_size_per_rank * (hidden_units / 2);
    const size_t gu_half_s_bytes = moe_inter_size_per_rank * (hidden_units / 32);
    uint8_t* dst_gu_w = up_gate_w_it->second.GetPtr<uint8_t>() + routed_per_rank * (gu_half_w_bytes * 2);
    uint8_t* dst_gu_s = up_gate_s_it->second.GetPtr<uint8_t>() + routed_per_rank * (gu_half_s_bytes * 2);
    const uint8_t* src_gu_w = sh_gu_w_it->second.GetPtr<uint8_t>();
    const float* src_gu_s = sh_gu_s_it->second.GetPtr<float>();
    const size_t src_gu_half_w_bytes = moe_inter_size_per_rank * hidden_units;
    const size_t src_gu_half_s_elems = scale_i_blocks * scale_h_blocks;

    auto check_quant_status = [&](cudaError_t err, const std::string& w_name, int64_t q_rows, int64_t q_cols,
                                  const std::string& err_detail) -> Status {
      if (err != cudaSuccess) {
        return Status(RET_RUNTIME_FAILED,
                      fmt::format("V4: Dev_rank: {}, [PostProcess] FP8->MXFP4 quant failed for {} "
                                  "(rows={}, cols={}, block={}x{}): {} ({})",
                                  dev_rank, w_name, q_rows, q_cols, block_n, block_k,
                                  cudaGetErrorString(err), err_detail));
      }
      return Status();
    };
    std::string quant_err;
    // Gate half [0..inter_per_rank)
    cudaError_t qerr = llm_kernels::nvidia::moe::LaunchQuantizeFp8BlockwiseToMxfp4(
        stream, src_gu_w, src_gu_s, dst_gu_w, dst_gu_s, static_cast<int64_t>(moe_inter_size_per_rank),
        static_cast<int64_t>(hidden_units), block_n, block_k, -1, -1, &quant_err);
    STATUS_CHECK_RETURN(check_quant_status(qerr, sh_gu_w_name + " [gate_half]",
                                           static_cast<int64_t>(moe_inter_size_per_rank),
                                           static_cast<int64_t>(hidden_units), quant_err));
    // Up half [inter_per_rank..2*inter_per_rank)
    qerr = llm_kernels::nvidia::moe::LaunchQuantizeFp8BlockwiseToMxfp4(
        stream, src_gu_w + src_gu_half_w_bytes, src_gu_s + src_gu_half_s_elems, dst_gu_w + gu_half_w_bytes,
        dst_gu_s + gu_half_s_bytes, static_cast<int64_t>(moe_inter_size_per_rank),
        static_cast<int64_t>(hidden_units), block_n, block_k, -1, -1, &quant_err);
    STATUS_CHECK_RETURN(check_quant_status(qerr, sh_gu_w_name + " [up_half]",
                                           static_cast<int64_t>(moe_inter_size_per_rank),
                                           static_cast<int64_t>(hidden_units), quant_err));

    const size_t dn_w_bytes = hidden_units * (moe_inter_size_per_rank / 2);
    const size_t dn_s_bytes = hidden_units * (moe_inter_size_per_rank / 32);
    uint8_t* dst_dn_w = down_w_it->second.GetPtr<uint8_t>() + routed_per_rank * dn_w_bytes;
    uint8_t* dst_dn_s = down_s_it->second.GetPtr<uint8_t>() + routed_per_rank * dn_s_bytes;
    qerr = llm_kernels::nvidia::moe::LaunchQuantizeFp8BlockwiseToMxfp4(
        stream, sh_dn_w_it->second.GetPtr<uint8_t>(), sh_dn_s_it->second.GetPtr<float>(), dst_dn_w, dst_dn_s,
        static_cast<int64_t>(hidden_units), static_cast<int64_t>(moe_inter_size_per_rank), block_n, block_k, -1, -1,
        &quant_err);
    STATUS_CHECK_RETURN(check_quant_status(qerr, sh_dn_w_name, static_cast<int64_t>(hidden_units),
                                           static_cast<int64_t>(moe_inter_size_per_rank), quant_err));
    ++absorbed_layers;
  }
  if (absorbed_layers > 0) {
    const cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess) {
      return Status(
          RET_RUNTIME_FAILED,
          fmt::format("V4: Dev_rank: {}, [PostProcess] shared-expert quant stream sync failed: {}",
                      dev_rank, cudaGetErrorString(sync_err)));
    }
    KLLM_LOG_INFO << fmt::format(
        "V4: Dev_rank: {}, [PostProcess] absorbed FP8 shared_expert into MXFP4 slot for {} MoE layers", dev_rank,
        absorbed_layers);
  }
  return Status();
}
#endif  // ENABLE_CUDA

Status DeepSeekV4WeightLoader::PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                                       int dev_rank) {
  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [PostProcess] start, total weights: {}", dev_rank,
                                dev_weights_map.size());
  // For passing to weight_impl_ functions that take std::shared_ptr<DeepSeekV3Config>&
  std::shared_ptr<DeepSeekV3Config> base_config = deepseek_v4_config_;

  std::unordered_set<std::string> post_processed_weights;

#ifdef ENABLE_KUNLUN
  // W4A8_KLX (Kunlun-only): scale conversion + binding; see CreateW4A8KlxScales.
  if (deepseek_v4_config_->quant_config.method == QUANT_W4A8_KLX) {
    STATUS_CHECK_RETURN(CreateW4A8KlxScales(post_processed_weights, dev_weights_map, dev_rank));
  }
#endif  // ENABLE_KUNLUN

  if (deepseek_v4_config_->quant_config.is_fp8_blockwise) {
    // Bind FP8 weight scales for all FP8 weights
    for (auto& [weight_name, weight_tensor] : dev_weights_map) {
      if (weight_tensor.dtype == DataType::TYPE_FP8_E4M3 || weight_tensor.dtype == DataType::TYPE_BLOCK_FP8_E4M3) {
        std::string weight_scale_name = weight_name + "_scale_inv";
        // wo_a: keep the blockwise FP8 weight quantized and hand it to the grouped FP8 BMM.
        // Dequantizing all layers to BF16 here costs 64 MiB per layer (8 groups x 1024 x 4096)
        // that the KV pool can use instead; the CUDA Bmm feeds the quantized 3-D weight and its
        // 3-D block scales straight to the blockwise GEMM. Shapes the grouped kernel cannot
        // consume keep the historical dequantize-and-permute fallback.
#ifdef ENABLE_CUDA
        if (weight_name.find("attn.wo_a") != std::string::npos) {
          size_t o_groups = static_cast<size_t>(deepseek_v4_config_->dsv4_attn_config.o_groups);
          size_t attn_tp_size = context_->global->GetAttentionWeightShardSize();
          size_t o_local_groups = DivRoundUp(o_groups, attn_tp_size);
          size_t o_lora_rank = static_cast<size_t>(deepseek_v4_config_->dsv4_attn_config.o_lora_rank);
          const bool has_block_size = deepseek_v4_config_->quant_config.weight_block_size.size() >= 2;
          const size_t block_n = has_block_size ? deepseek_v4_config_->quant_config.weight_block_size[0] : 0;
          const size_t block_k = has_block_size ? deepseek_v4_config_->quant_config.weight_block_size[1] : 0;
          auto quant_scale_iter = dev_weights_map.find(weight_scale_name);
          const bool grouped_fp8_supported =
              has_block_size && quant_scale_iter != dev_weights_map.end() && block_n == block_k &&
              (block_k == 32 || block_k == 128) && weight_tensor.shape.size() == 2 &&
              weight_tensor.shape[1] % block_k == 0 && o_local_groups * o_lora_rank == weight_tensor.shape[0] &&
              o_lora_rank % block_n == 0;
          if (grouped_fp8_supported) {
            Tensor& quant_weight = weight_tensor;
            Tensor& quant_weight_scale = quant_scale_iter->second;
            const size_t k_dim = quant_weight.shape[1];
            const size_t scale_rows = DivRoundUp(o_lora_rank, block_n);
            const size_t scale_cols = DivRoundUp(k_dim, block_k);
            if (quant_weight_scale.shape.size() == 2 &&
                quant_weight_scale.shape[0] == o_local_groups * scale_rows &&
                quant_weight_scale.shape[1] == scale_cols) {
              // Shape-only presentation: [o_local_groups * N, K] -> [G, N, K], and the same
              // grouping for the [o_local_groups * N / block_n, K / block_k] scales.
              quant_weight.shape = {o_local_groups, o_lora_rank, k_dim};
              quant_weight_scale.shape = {o_local_groups, scale_rows, scale_cols};
              quant_weight.weight_scales = &quant_weight_scale;
              post_processed_weights.insert(weight_name);
              post_processed_weights.insert(weight_scale_name);
              KLLM_LOG_DEBUG << fmt::format(
                  "V4: [PostProcess] keep quantized wo_a: {}, shape: [{}], scale: [{}], dtype: {}", weight_name,
                  Vector2Str(std::vector<size_t>(quant_weight.shape)),
                  Vector2Str(std::vector<size_t>(quant_weight_scale.shape)), quant_weight.dtype);
              continue;
            }
          }
          Tensor dev_tensor = weight_impl_->DequantFp8E4m3BlockWiseTensor(
              weight_tensor, dev_weights_map.at(weight_scale_name), dev_rank, base_config);
          KLLM_CHECK_WITH_INFO(o_local_groups * o_lora_rank == dev_tensor.shape[0],
                               "o_local_groups * o_lora_rank != wo_a shape[0]");
          dev_tensor.shape = {o_local_groups, o_lora_rank, dev_tensor.shape[1]};
          dev_weights_map[weight_name] = dev_tensor;
          dev_weights_map.erase(weight_scale_name);
          weights_to_permute_[dev_rank].insert(weight_name);
          KLLM_LOG_DEBUG << fmt::format("V4: [PostProcess] dequant wo_a: {}, shape: [{}], dtype: {}", weight_name,
                                        Vector2Str(std::vector<size_t>(dev_weights_map[weight_name].shape)),
                                        dev_weights_map[weight_name].dtype);
          continue;
        }
#endif  // ENABLE_CUDA
        auto scale_iter = dev_weights_map.find(weight_scale_name);
        if (scale_iter != dev_weights_map.end()) {
          weight_tensor.weight_scales = &(scale_iter->second);
          KLLM_LOG_DEBUG << fmt::format(
              "V4: Dev_rank: {}, [PostProcess] bind fp8 scale {} (shape: {}) -> {} (shape: {})", dev_rank,
              weight_scale_name, Vector2Str(std::vector<size_t>(weight_tensor.weight_scales->shape)), weight_name,
              Vector2Str(std::vector<size_t>(weight_tensor.shape)));
          post_processed_weights.insert(weight_scale_name);
          post_processed_weights.insert(weight_name);
        } else {
          KLLM_THROW(fmt::format("V4: weight scale inv not found: {}", weight_scale_name));
        }
      }
    }
  }

  // Bind FP4 MoE weight scales (E8M0 format stored as weight_scale_inv)
  // NOTE: For Marlin path, scales are only bound here (Marlin block re-processes and re-binds).
  // For Humming path, we MUST NOT mark weights as post-processed here — the humming block
  // needs to run repack_weight_wgmma and process_scales before the weights are usable.
  if (deepseek_v4_config_->quant_config.expert_dtype == "fp4") {
    const bool is_humming_backend = (runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A16 ||
#if (defined(HAS_SM120) || defined(HAS_SM120A))
                                     runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A8 ||
                                     runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A4 ||
                                     runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingFusedW4A4);
#else
                                     runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A8);
#endif
    for (auto& [weight_name, weight_tensor] : dev_weights_map) {
      if (weight_tensor.dtype == DataType::TYPE_FP4_E2M1FN_x2) {
        // up_gate_proj.weight → up_gate_proj.weight_scale_inv
        std::string scale_name = weight_name;
        size_t weight_pos = scale_name.rfind("weight");
        if (weight_pos != std::string::npos) {
          scale_name.replace(weight_pos, 6, "weight_scale_inv");
        }
        auto scale_iter = dev_weights_map.find(scale_name);
        if (scale_iter != dev_weights_map.end()) {
          weight_tensor.weight_scales = &(scale_iter->second);
          KLLM_LOG_DEBUG << fmt::format(
              "V4: Dev_rank: {}, [PostProcess] bind FP4 scale {} (shape: {}) -> {} (shape: {})", dev_rank, scale_name,
              Vector2Str(std::vector<size_t>(scale_iter->second.shape)), weight_name,
              Vector2Str(std::vector<size_t>(weight_tensor.shape)));
          // Only mark as post-processed for non-humming backends.
          // The humming block needs to run its own repack + scale processing.
          if (!is_humming_backend) {
            post_processed_weights.insert(scale_name);
            post_processed_weights.insert(weight_name);
          }
        } else {
          KLLM_LOG_WARNING << fmt::format("V4: FP4 weight scale not found: {}", scale_name);
        }
      }
    }
  }

  // Marlin FP4 weight preprocessing: repack weights + process scales
#ifdef ENABLE_CUDA
  if (deepseek_v4_config_->quant_config.expert_dtype == "fp4" &&
      runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4Marlin) {
    cudaStream_t stream = context_->device->GetMemoryManageStream().Get();
    size_t moe_inter_size_per_rank =
        DivRoundUp(deepseek_v4_config_->moe_config.moe_inter_size, deepseek_v4_config_->moe_tensor_para_size);
    size_t hidden_units = deepseek_v4_config_->hidden_units;
    int64_t group_size = 32;  // MXFP4 group size

    for (auto& [weight_name, weight_tensor] : dev_weights_map) {
      if (weight_tensor.dtype != DataType::TYPE_FP4_E2M1FN_x2) continue;

      // Determine dimensions per expert
      int64_t num_experts = weight_tensor.shape[0];
      int64_t size_n, size_k;
      bool is_up_gate = (weight_name.find("up_gate_proj") != std::string::npos);
      if (is_up_gate) {
        // up_gate: [num_experts, inter*2, hidden/2] (FP4 packed, 2 vals/byte)
        size_n = moe_inter_size_per_rank * 2;
        size_k = hidden_units;
      } else {
        // down: [num_experts, hidden, inter/2] (FP4 packed)
        size_n = hidden_units;
        size_k = moe_inter_size_per_rank;
      }

      // ===== Step 1: Transpose weight [E, N, K/2] bytes → [E, K/2, N] bytes =====
      // Viewed as uint32: [E, N, K/8] → [E, K/8, N]
      // The repack kernel indexes as ptr[(k_packed) * size_n + n], i.e. expects K-major (transposed).
      // sglang does: qweight.view(int32).T.contiguous() before gptq_marlin_repack.
      int64_t rows_uint32 = size_n;      // N rows when viewed as uint32
      int64_t cols_uint32 = size_k / 8;  // K/8 columns (32/4=8 elements per uint32)
      size_t weight_bytes = num_experts * rows_uint32 * cols_uint32 * sizeof(uint32_t);

      void* transposed_buf = nullptr;
      cudaMalloc(&transposed_buf, weight_bytes);
      llm_kernels::nvidia::marlin_moe_wna16::transpose_2d_batched(stream, weight_tensor.GetPtr<void>(), transposed_buf,
                                                                  num_experts, rows_uint32, cols_uint32,
                                                                  sizeof(uint32_t));

      // ===== Step 2: Repack transposed weight =====
      // Input: [E, K/8, N] uint32 (K-major), Output: [E, K/16, N*16/8] uint32
      auto repack_shape = llm_kernels::nvidia::marlin_moe_wna16::marlin_moe_repack_meta(size_k, size_n, 4);
      size_t repack_expert_size = repack_shape[0] * repack_shape[1] * sizeof(uint32_t);
      size_t total_repack_size = num_experts * repack_expert_size;

      void* repack_buf = nullptr;
      cudaMalloc(&repack_buf, total_repack_size);

      llm_kernels::nvidia::marlin_moe_wna16::marlin_moe_repack(reinterpret_cast<const uint32_t*>(transposed_buf),
                                                               reinterpret_cast<uint32_t*>(repack_buf), num_experts,
                                                               size_k, size_n, 4, dev_rank, stream);

      cudaFree(transposed_buf);

      // ===== Step 3: Copy repacked weight back =====
      cudaStreamSynchronize(stream);
      KLLM_CHECK_WITH_INFO(
          total_repack_size <= weight_bytes,
          fmt::format("Marlin repack size {} exceeds weight buffer {}", total_repack_size, weight_bytes));
      cudaMemcpy(weight_tensor.GetPtr<void>(), repack_buf, total_repack_size, cudaMemcpyDeviceToDevice);
      cudaFree(repack_buf);

      // Update tensor shape to Marlin layout
      weight_tensor.shape = {static_cast<size_t>(num_experts), static_cast<size_t>(repack_shape[0]),
                             static_cast<size_t>(repack_shape[1])};

      // ===== Step 4: Process scales =====
      // Scale tensor is E8M0 (1 byte/element), shape [E, N, K/32] on GPU.
      // Need: transpose → permute → mxfp4_process_scales, all on uint8 E8M0 data.
      std::string scale_name = weight_name;
      size_t wpos = scale_name.rfind("weight");
      if (wpos != std::string::npos) {
        scale_name.replace(wpos, 6, "weight_scale_inv");
      }
      auto scale_iter = dev_weights_map.find(scale_name);
      if (scale_iter != dev_weights_map.end()) {
        Tensor& scale_tensor = scale_iter->second;
        int64_t scale_rows = size_n;                                       // N
        int64_t scale_cols = size_k / group_size;                          // K/32
        size_t total_scale_bytes = num_experts * scale_rows * scale_cols;  // 1 byte per E8M0 element

        // Step 4a: Transpose scales [E, N, K/32] → [E, K/32, N] (uint8)
        void* scale_transposed = nullptr;
        cudaMalloc(&scale_transposed, total_scale_bytes);
        llm_kernels::nvidia::marlin_moe_wna16::transpose_2d_batched(stream, scale_tensor.GetPtr<void>(),
                                                                    scale_transposed, num_experts, scale_rows,
                                                                    scale_cols, sizeof(uint8_t));

        // Step 4b: Permute scales (on transposed E8M0 uint8 data)
        void* scale_permuted = nullptr;
        cudaMalloc(&scale_permuted, total_scale_bytes);
        llm_kernels::nvidia::marlin_moe_wna16::marlin_moe_permute_scales<uint8_t>(
            stream, reinterpret_cast<const uint8_t*>(scale_transposed), reinterpret_cast<uint8_t*>(scale_permuted),
            num_experts, size_k, size_n, group_size);
        cudaFree(scale_transposed);

        // Step 4c: Apply MXFP4 swizzle [0,2,1,3] + exponent bias +6 (in-place on permuted data)
        llm_kernels::nvidia::marlin_moe_wna16::mxfp4_process_scales(stream, reinterpret_cast<uint8_t*>(scale_permuted),
                                                                    static_cast<int64_t>(total_scale_bytes));

        // Step 4d: Copy processed scales back to scale tensor
        cudaStreamSynchronize(stream);
        cudaMemcpy(scale_tensor.GetPtr<void>(), scale_permuted, total_scale_bytes, cudaMemcpyDeviceToDevice);
        cudaFree(scale_permuted);

        // Update scale shape to [E, K/32, N] after transpose+permute
        scale_tensor.shape = {static_cast<size_t>(num_experts), static_cast<size_t>(scale_cols),
                              static_cast<size_t>(scale_rows)};

        // Bind scale to weight
        weight_tensor.weight_scales = &(scale_iter->second);
        post_processed_weights.insert(scale_name);
      }

      post_processed_weights.insert(weight_name);
      KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [PostProcess] Marlin FP4 repack done: {}, new shape: [{},{},{}]",
                                    dev_rank, weight_name, weight_tensor.shape[0], weight_tensor.shape[1],
                                    weight_tensor.shape[2]);
    }
    cudaStreamSynchronize(stream);
  }
#endif  // ENABLE_CUDA

#ifdef ENABLE_CUDA
  STATUS_CHECK_RETURN(AbsorbSharedExpertWeights(dev_weights_map, dev_rank));
#endif  // ENABLE_CUDA

  // Humming FP4 weight preprocessing: repack weights + process scales
#ifdef ENABLE_CUDA
  if (deepseek_v4_config_->quant_config.expert_dtype == "fp4" &&
      (runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A16 ||
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
       runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A8 ||
       runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A4 ||
       runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingFusedW4A4)) {
#  else
       runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A8)) {
#  endif
    cudaStream_t stream = context_->device->GetMemoryManageStream().Get();
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
    // W4A16 = bf16 activations, W4A8 = fp8 activations, W4A4 = fp4 activations (MXMMA).
    const auto backend = runtime_config_.fp4_moe_backend;
    auto compute_dtype = (backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A16)
#  else
    auto compute_dtype = (runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A16)
#  endif
                             ? llm_kernels::nvidia::humming::ComputeDtype::BF16
#  if (defined(HAS_SM120) || defined(HAS_SM120A))
                             : (backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A8)
                                   ? llm_kernels::nvidia::humming::ComputeDtype::FP8
                                   : llm_kernels::nvidia::humming::ComputeDtype::FP4;
#  else
                             : llm_kernels::nvidia::humming::ComputeDtype::FP8;
#  endif
    size_t moe_inter_size_per_rank =
        DivRoundUp(deepseek_v4_config_->moe_config.moe_inter_size, deepseek_v4_config_->moe_tensor_para_size);
    size_t hidden_units = deepseek_v4_config_->hidden_units;

    // Collect global_scale entries to insert into map after iteration (avoid invalidating iterators)
    struct GlobalScaleEntry {
      std::string tensor_name;  // key for dev_weights_map
      std::string weight_name;  // corresponding weight tensor to bind to
      float* device_ptr;
      int64_t num_experts;
    };
    std::vector<GlobalScaleEntry> global_scale_entries;

    for (auto& [weight_name, weight_tensor] : dev_weights_map) {
      if (weight_tensor.dtype != DataType::TYPE_FP4_E2M1FN_x2) continue;
      if (post_processed_weights.count(weight_name)) continue;

      int64_t num_experts = weight_tensor.shape[0];
      int64_t size_n, size_k;
      bool is_up_gate = (weight_name.find("up_gate_proj") != std::string::npos);
      if (is_up_gate) {
        size_n = moe_inter_size_per_rank * 2;
        size_k = hidden_units;
      } else {
        size_n = hidden_units;
        size_k = moe_inter_size_per_rank;
      }

      // Step 0 (W4A8 only): Preprocess weights before repacking
      // Normalizes E8M0 scales, adjusts FP4 values, computes per-expert global_scale.
      // Must run BEFORE repack_weight_wgmma since it modifies raw weight values.
      if (runtime_config_.fp4_moe_backend == FP4_MOE_BACKEND_TYPE::FP4HummingW4A8) {
        std::string scale_name = weight_name;
        size_t wpos = scale_name.rfind("weight");
        if (wpos != std::string::npos) {
          scale_name.replace(wpos, 6, "weight_scale_inv");
        }
        auto scale_iter = dev_weights_map.find(scale_name);
        if (scale_iter != dev_weights_map.end()) {
          Tensor& scale_tensor = scale_iter->second;

          // Allocate per-expert global_scale [num_experts] on device
          float* global_scale_ptr = nullptr;
          cudaMalloc(&global_scale_ptr, num_experts * sizeof(float));

          llm_kernels::nvidia::humming::process_mxfp4_w4a8_weight(
              stream,
              weight_tensor.GetPtr<void>(),  // weight (in-place modification)
              scale_tensor.GetPtr<void>(),   // weight_scale (in-place normalization)
              global_scale_ptr,              // global_scale output [E]
              num_experts, size_n, size_k, 32);
          cudaStreamSynchronize(stream);

          // Derive a unique name for this global_scale tensor
          std::string gs_name = weight_name;
          size_t gpos = gs_name.rfind("weight");
          if (gpos != std::string::npos) {
            gs_name.replace(gpos, 6, "weight_global_scale");
          }
          global_scale_entries.push_back({gs_name, weight_name, global_scale_ptr, num_experts});

          KLLM_LOG_DEBUG << fmt::format(
              "V4: Dev_rank: {}, [PostProcess] W4A8 process_mxfp4_w4a8_weight done: {}, global_scale stored as: {}",
              dev_rank, weight_name, gs_name);
        }
      }

      // Step 1: repack_weight_wgmma (with temp buffer)
      // Input: FP4 packed [E, N, K/2] — the repack kernel handles kPackedInput=1
      size_t weight_bytes = weight_tensor.shape[0] * weight_tensor.shape[1] * weight_tensor.shape[2] * sizeof(uint8_t);
      void* repack_buf = nullptr;
      cudaMalloc(&repack_buf, weight_bytes);

      llm_kernels::nvidia::humming::repack_weight_wgmma(stream, weight_tensor.GetPtr<void>(), repack_buf, num_experts,
                                                        size_n, size_k, compute_dtype);

      cudaStreamSynchronize(stream);
      cudaMemcpy(weight_tensor.GetPtr<void>(), repack_buf, weight_bytes, cudaMemcpyDeviceToDevice);
      cudaFree(repack_buf);

      // Step 2: process_scales (libtorch transpose + permute)
      std::string scale_name = weight_name;
      size_t wpos = scale_name.rfind("weight");
      if (wpos != std::string::npos) {
        scale_name.replace(wpos, 6, "weight_scale_inv");
      }
      auto scale_iter = dev_weights_map.find(scale_name);
      if (scale_iter != dev_weights_map.end()) {
        Tensor& scale_tensor = scale_iter->second;
        size_t scale_bytes = num_experts * size_n * (size_k / 32);  // E8M0: 1 byte per group

        void* processed_scales = nullptr;
        cudaMalloc(&processed_scales, scale_bytes);

        llm_kernels::nvidia::humming::process_scales(stream, scale_tensor.GetPtr<void>(), processed_scales, num_experts,
                                                     size_n, size_k, 32, compute_dtype);

        cudaStreamSynchronize(stream);
        cudaMemcpy(scale_tensor.GetPtr<void>(), processed_scales, scale_bytes, cudaMemcpyDeviceToDevice);
        cudaFree(processed_scales);

        // Update scale shape to [E, K/32, N] after transpose+permute
        scale_tensor.shape = {static_cast<size_t>(num_experts), static_cast<size_t>(size_k / 32),
                              static_cast<size_t>(size_n)};

        weight_tensor.weight_scales = &(scale_iter->second);
        post_processed_weights.insert(scale_name);
      }

      post_processed_weights.insert(weight_name);
      KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [PostProcess] Humming FP4 repack done: {}", dev_rank,
                                    weight_name);
    }

    // Insert global_scale tensors into the map and bind to corresponding weight tensors.
    // Done after the for-loop to avoid invalidating unordered_map iterators during insertion.
    for (auto& entry : global_scale_entries) {
      // Create a Tensor wrapping the device pointer (is_shared_buffer=true since data_ptr != nullptr)
      auto [iter, inserted] =
          dev_weights_map.emplace(entry.tensor_name, Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
                                                            std::vector<size_t>{static_cast<size_t>(entry.num_experts)},
                                                            static_cast<void*>(entry.device_ptr), entry.tensor_name));
      if (inserted) {
        // Bind global_scale to the weight tensor
        auto weight_iter = dev_weights_map.find(entry.weight_name);
        if (weight_iter != dev_weights_map.end()) {
          weight_iter->second.weight_global_scale = &(iter->second);
        }
        post_processed_weights.insert(entry.tensor_name);
      }
    }
  }
#endif  // ENABLE_CUDA

  // Permute weights that need transposition
  for (auto& [weight_name, weight_tensor] : dev_weights_map) {
    if (weights_to_permute_[dev_rank].find(weight_name) != weights_to_permute_[dev_rank].end()) {
      KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [PostProcess] permute: {}, shape before: {}, dtype: {}",
                                    dev_rank, weight_name, Vector2Str(std::vector<size_t>(weight_tensor.shape)),
                                    weight_tensor.dtype);
      if (weight_name.find("attn.wo_a") != std::string::npos) {
        KLLM_CHECK_WITH_INFO(weight_tensor.shape.size() == 3, "attn.wo_a shape size must be 3");
        common_weight_loader_.PermuteWeight(weight_tensor, {0, 2, 1}, dev_rank);
      } else {
        common_weight_loader_.PermuteWeight(weight_tensor, {1, 0}, dev_rank);
      }
      KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [PostProcess] permute done: {}, shape after: {}", dev_rank,
                                    weight_name, Vector2Str(std::vector<size_t>(weight_tensor.shape)));
    }

    if (post_processed_weights.find(weight_name) != post_processed_weights.end()) {
      continue;
    }

    if (!(weight_tensor.dtype == DataType::TYPE_FP32 || weight_tensor.dtype == DataType::TYPE_FP16 ||
          weight_tensor.dtype == DataType::TYPE_BF16)) {
      continue;
    }

    // Gate bias (e_score_correction_bias) should be cast to fp32 for performance
    if (weight_name.find("gate.e_score_correction_bias") != std::string::npos) {
      if (weight_tensor.dtype != TYPE_FP32) {
        KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [PostProcess] cast {} from {} to {}", dev_rank, weight_name,
                                      weight_tensor.dtype, TYPE_FP32);
        CastDeviceTensorType(weight_tensor, TYPE_FP32, dev_rank);
      }
      continue;
    }

    // NOTICE(winminkong): 需确定剩余的权重为什么要转换类型
    // Cast to target data type
    // if (weight_tensor.dtype != deepseek_v4_config_->weight_data_type) {
    //   KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [PostProcess] cast {} from {} to {}", dev_rank, weight_name,
    //                                 weight_tensor.dtype, deepseek_v4_config_->weight_data_type);
    //   CastDeviceTensorType(weight_tensor, deepseek_v4_config_->weight_data_type, dev_rank);
    // }
  }

  KLLM_LOG_DEBUG << fmt::format("V4: Dev_rank: {}, [PostProcess] complete, total weights: {}", dev_rank,
                                dev_weights_map.size());
  return Status();
}

}  // namespace ksana_llm
