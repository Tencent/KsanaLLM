/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/qwen3_5_moe/qwen3_5_moe_weight_loader.h"

#include <torch/torch.h>
#include <cstring>

#include "configure/environment.h"
#include "model_loader/model_loader_utils.h"
#include "models/base/utils.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "utils/logger.h"

namespace ksana_llm {
Qwen3_5MoeWeightLoader::Qwen3_5MoeWeightLoader(std::shared_ptr<BaseModelConfig> model_config,
                                               std::shared_ptr<Environment> env,
                                               std::shared_ptr<Context> context)
    : Qwen3_5WeightLoader(model_config, env, context) {
  RuntimeConfig runtime_config;
  env->GetRuntimeConfig(runtime_config);
  // attn_tensor_parallel_size = tp / attn_dp；解析时已校验 tp >= attn_dp 且整除（恒 >= 1）。
  attn_tp_ = runtime_config.parallel_basic_config.attn_tensor_parallel_size;

  auto cfg = std::dynamic_pointer_cast<Qwen3_5Config>(model_config_);
  if (cfg) {
    has_shared_experts_ = cfg->has_shared_experts;
  }
}

Status Qwen3_5MoeWeightLoader::FilterWeightNames(std::vector<std::string>& weight_names) {
  int lower_layer_idx = pipeline_config_.lower_layer_idx;
  int upper_layer_idx = pipeline_config_.upper_layer_idx;
  const bool mtp_enabled = pipeline_config_.lower_nextn_layer_idx >= 0;
  const bool is_sampling_node = context_->global->IsSamplingNode();

  for (auto it = weight_names.begin(); it != weight_names.end();) {
    if (it->find("model.visual.") == 0) {
      it = weight_names.erase(it);
      continue;
    }
    // 仅 MTP 启用且为本采样节点时保留（mtp.layers.0.* 重映射为 model.layers.{num_layer}.*）。
    if (it->find("mtp.") == 0) {
      if (!(mtp_enabled && is_sampling_node)) {
        it = weight_names.erase(it);
        continue;
      }
      ++it;
      continue;
    }
    int layer_idx = GetLayerIdxFromName(*it);
    if (layer_idx >= 0 && (layer_idx < lower_layer_idx || layer_idx > upper_layer_idx)) {
      it = weight_names.erase(it);
      continue;
    }
    ++it;
  }
  return Status();
}

Status Qwen3_5MoeWeightLoader::ProcessModelWeights(
    const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights,
    std::unordered_map<std::string, Tensor>& left_host_weights) {
  (void)left_host_weights;

  KLLM_LOG_DEBUG << "ProcessModelWeights START, dev_rank=" << dev_rank
                 << ", host_weight_count=" << host_model_weights.size();

  for (const auto& [host_weight_name, host_weight_tensor] : host_model_weights) {
    std::string canonical_name = StripLanguageModelPrefix(host_weight_name);
    canonical_name = RemapMtpLayers(canonical_name);

    Status st = ProcessCommonWeights(canonical_name, host_weight_tensor, dev_rank, device_model_weights);
    if (st.OK()) continue;

    // router gate 不 TP 分裂。
    if (CheckWeightNameMatched(canonical_name, {".mlp.gate"}, MatchMode::PartialMatch) &&
        !CheckWeightNameMatched(canonical_name, {".mlp.gate_proj", ".mlp.gate_up_proj"},
                                MatchMode::PartialMatch) &&
        !CheckWeightNameMatched(canonical_name, {"shared_expert_gate"}, MatchMode::PartialMatch)) {
      device_model_weights[canonical_name] = common_weight_loader_->MoveToDevice(host_weight_tensor, dev_rank);
      continue;
    }

    // 专家权重两种格式：(a) fused 3D gate_up_proj [E, 2*moe_inter, hidden]；
    // (b) 逐专家 2D .mlp.experts.{idx}.gate_proj [moe_inter, hidden]。
    if (CheckWeightNameMatched(canonical_name, {".mlp.experts."}, MatchMode::PartialMatch)) {
      if (host_weight_tensor.shape.size() == 3) {
        // Fused 3D：按需重排后 reshape→TensorParallelSplit→reshape 还原。
        if (CheckWeightNameMatched(canonical_name, {".gate_up_proj"}, MatchMode::PartialMatch)) {
          // 块序按后端约定：DEFAULT_MOE_BACKEND（silu_and_mul，对前半 SiLU）保持
          // [gate|up]；CUTLASS/Triton fused MoE（block0=up）翻转 [up|gate]。
          const size_t E  = host_weight_tensor.shape[0];
          const size_t d1 = host_weight_tensor.shape[1];  // 2*moe_inter
          const size_t H  = host_weight_tensor.shape[2];  // hidden
          const size_t mi = d1 / 2;                       // moe_inter
          const size_t local_mi = mi / tp_;
          const size_t elem_bytes = GetTypeSize(host_weight_tensor.dtype);
          const size_t row_bytes = H * elem_bytes;

          Tensor host_out(MemoryLocation::LOCATION_HOST, host_weight_tensor.dtype,
                          {E, 2 * local_mi, H});
          const auto* src = static_cast<const uint8_t*>(host_weight_tensor.GetPtr<void>());
          auto* dst = static_cast<uint8_t*>(host_out.GetPtr<void>());

          for (size_t e = 0; e < E; ++e) {
            const uint8_t* src_e = src + e * (2 * mi) * row_bytes;
            uint8_t* dst_e = dst + e * (2 * local_mi) * row_bytes;

            // gate/up 各取本 rank 的 [mi + dev_rank*local_mi .. mi + (dev_rank+1)*local_mi) 行。
            const uint8_t* gate_src = src_e + (dev_rank * local_mi) * row_bytes;
            const uint8_t* up_src   = src_e + (mi + dev_rank * local_mi) * row_bytes;

            if (host_weight_tensor.dtype == TYPE_BF16 || host_weight_tensor.dtype == TYPE_FP16 ||
                host_weight_tensor.dtype == TYPE_FP32) {
              // DEFAULT_MOE_BACKEND 保持 HF [gate|up]。
              std::memcpy(dst_e, gate_src, local_mi * row_bytes);
              std::memcpy(dst_e + local_mi * row_bytes, up_src, local_mi * row_bytes);
            } else {
              // CUTLASS/Triton 翻转为 [up|gate]。
              std::memcpy(dst_e, up_src, local_mi * row_bytes);
              std::memcpy(dst_e + local_mi * row_bytes, gate_src, local_mi * row_bytes);
            }
          }

          // MoE 模块期望的 key 为 up_gate_proj。
          const std::string& ks_key = canonical_name;
          size_t pos = ks_key.find(".gate_up_proj");
          std::string store_key = (pos != std::string::npos)
              ? ks_key.substr(0, pos) + ".up_gate_proj" + ks_key.substr(pos + 13)
              : ks_key;
          device_model_weights[store_key + ".weight"] =
              common_weight_loader_->MoveToDevice(host_out, dev_rank);
          continue;
        }
        if (CheckWeightNameMatched(canonical_name, {".down_proj"}, MatchMode::PartialMatch)) {
          // 整块 H2D 上传（连续 25 GB/s）再 D2D 列切片（50 GB/s），避免逐列 H2D 走 PCIe（2 GB/s）。
          const size_t E  = host_weight_tensor.shape[0];
          const size_t H  = host_weight_tensor.shape[1];
          const size_t ch = host_weight_tensor.shape[2];
          const size_t local_ch = ch / tp_;
          const size_t e2 = GetTypeSize(host_weight_tensor.dtype);

          Tensor dev_full = common_weight_loader_->MoveToDevice(host_weight_tensor, dev_rank);
          // rank r 取每行列区间 [r*local_ch, (r+1)*local_ch)。
          Tensor dev_out(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype, {E, H, local_ch});
          Memcpy2DAsync(dev_out.GetPtr<void>(), local_ch * e2,
                        static_cast<const uint8_t*>(dev_full.GetPtr<void>()) + dev_rank * local_ch * e2,
                        ch * e2, local_ch * e2, E * H, MEMCPY_DEVICE_TO_DEVICE,
                        context_->device->GetMemoryManageStream());
          device_model_weights[canonical_name + ".weight"] = std::move(dev_out);
          continue;
        }
      } else {
        // 逐专家 2D：单独加载，PostProcess 合并。
        if (CheckWeightNameMatched(canonical_name, {".gate_proj", ".up_proj"}, MatchMode::PartialMatch)) {
          device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
              host_weight_tensor, dev_rank, tp_, TensorParallelMode::RowPara);
          continue;
        }
        if (CheckWeightNameMatched(canonical_name, {".down_proj"}, MatchMode::PartialMatch)) {
          device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
              host_weight_tensor, dev_rank, tp_, TensorParallelMode::ColPara);
          continue;
        }
      }
    }

    if (CheckWeightNameMatched(canonical_name, {".mlp.shared_expert.gate_proj"}, MatchMode::PartialMatch)) {
      device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
          host_weight_tensor, dev_rank, tp_, TensorParallelMode::RowPara);
      continue;
    }
    if (CheckWeightNameMatched(canonical_name, {".mlp.shared_expert.up_proj"}, MatchMode::PartialMatch)) {
      device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
          host_weight_tensor, dev_rank, tp_, TensorParallelMode::RowPara);
      continue;
    }
    if (CheckWeightNameMatched(canonical_name, {".mlp.shared_expert.down_proj"}, MatchMode::PartialMatch)) {
      device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
          host_weight_tensor, dev_rank, tp_, TensorParallelMode::ColPara);
      continue;
    }

    // shared_expert_gate 为 [1, hidden] 标量 gate，各 rank 全量复制，不 TP 分裂。
    if (CheckWeightNameMatched(canonical_name, {".mlp.shared_expert_gate"}, MatchMode::PartialMatch)) {
      device_model_weights[canonical_name] = common_weight_loader_->MoveToDevice(host_weight_tensor, dev_rank);
      continue;
    }

    KLLM_LOG_WARNING << fmt::format("Qwen3.5 MoE weight loader: unrecognized key {} (canonical {})",
                                    host_weight_name, canonical_name);
  }
  KLLM_LOG_DEBUG << "ProcessModelWeights DONE, dev_rank=" << dev_rank
                 << ", device_weights_count=" << device_model_weights.size();
  return Status();
}

Status Qwen3_5MoeWeightLoader::ProcessExpertsProj(
    std::unordered_map<std::string, Tensor>& device_model_weights,
    const std::string& weight_prefix_name, int dev_rank) {
  // 已 fused 3D（ProcessModelWeights 存为 up_gate_proj.weight）则跳过合并。
  if (device_model_weights.find(fmt::format("{}up_gate_proj.weight", weight_prefix_name)) !=
      device_model_weights.end()) {
    return Status();
  }

  auto cfg = std::dynamic_pointer_cast<Qwen3_5Config>(model_config_);
  size_t num_experts = cfg ? cfg->moe_config.num_experts : 256;
  size_t moe_inter = cfg ? cfg->moe_config.moe_inter_size : 512;
  size_t hidden = cfg ? cfg->hidden_units : 2048;

  // 按权重实际 dtype 判 fp8（config 的 quant 会在 text_config flatten 时丢失）。
  const std::string fp8_probe = fmt::format("{}0.down_proj.weight", weight_prefix_name);
  auto fp8_it = device_model_weights.find(fp8_probe);
  const bool is_fp8 = fp8_it != device_model_weights.end() &&
                      fp8_it->second.dtype == DataType::TYPE_FP8_E4M3;

  // 逐专家合并 gate_up → [E, 2*moe_inter/tp, hidden]；block scale 同序，fp8 kernel 要求对齐。
  {
    const std::string gate_up_proj_name = fmt::format("{}up_gate_proj.", weight_prefix_name);
    std::vector<std::string> concat_names;
    for (size_t expert_idx = 0; expert_idx < num_experts; ++expert_idx) {
      concat_names.push_back(fmt::format("{}{}.gate_proj.weight", weight_prefix_name, expert_idx));
      concat_names.push_back(fmt::format("{}{}.up_proj.weight", weight_prefix_name, expert_idx));
    }
    STATUS_CHECK_RETURN(common_weight_loader_->AutoMergeWeight(concat_names, gate_up_proj_name + "weight",
                                                              device_model_weights, dev_rank));
    const auto& merged = device_model_weights.at(gate_up_proj_name + "weight");
    const std::vector<size_t> new_shape = {num_experts, 2 * moe_inter / tp_, hidden};
    KLLM_CHECK(merged.shape[0] == new_shape[0] * new_shape[1] && merged.shape[1] == new_shape[2]);
    device_model_weights.at(gate_up_proj_name + "weight").shape = new_shape;
  }

  // 合并 down → [E, hidden, moe_inter/tp]。
  {
    const std::string down_proj_name = fmt::format("{}down_proj.", weight_prefix_name);
    std::vector<std::string> concat_names;
    for (size_t expert_idx = 0; expert_idx < num_experts; ++expert_idx) {
      concat_names.push_back(fmt::format("{}{}.down_proj.weight", weight_prefix_name, expert_idx));
    }
    STATUS_CHECK_RETURN(common_weight_loader_->AutoMergeWeight(concat_names, down_proj_name + "weight",
                                                              device_model_weights, dev_rank));
    const auto& merged = device_model_weights.at(down_proj_name + "weight");
    const std::vector<size_t> new_shape = {num_experts, hidden, moe_inter / tp_};
    KLLM_CHECK(merged.shape[0] == new_shape[0] * new_shape[1] && merged.shape[1] == new_shape[2]);
    device_model_weights.at(down_proj_name + "weight").shape = new_shape;
  }

  // 逐专家把各投影 2D block scale 按 dim0 拼接、堆成 3D [E, rows, cols]，指针绑定到合并权重；
  // 顺序与权重合并一致（gate 在前）。
  if (is_fp8) {
    auto stack_expert_scales = [&](const std::string& proj_name, const std::vector<std::string>& parts) {
      std::vector<torch::Tensor> per_expert;
      for (size_t e = 0; e < num_experts; ++e) {
        std::vector<torch::Tensor> segs;
        for (const auto& part : parts) {
          segs.push_back(common_weight_loader_->GetTorchTensorFromTensor(
              device_model_weights.at(fmt::format("{}{}.{}.weight_scale_inv", weight_prefix_name, e, part))));
        }
        per_expert.push_back(torch::cat(segs, 0));
      }
      torch::Tensor batched = torch::stack(per_expert, 0).contiguous();
      const std::string scale_name = proj_name + "weight_scale_inv";
      device_model_weights[scale_name] = Tensor(
          MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
          {num_experts, static_cast<size_t>(batched.size(1)), static_cast<size_t>(batched.size(2))});
      common_weight_loader_->GetTorchTensorFromTensor(device_model_weights[scale_name]).copy_(batched);
      device_model_weights[proj_name + "weight"].weight_scales = &device_model_weights[scale_name];
      for (size_t e = 0; e < num_experts; ++e) {
        for (const auto& part : parts) {
          device_model_weights.erase(fmt::format("{}{}.{}.weight_scale_inv", weight_prefix_name, e, part));
        }
      }
    };
    stack_expert_scales(fmt::format("{}up_gate_proj.", weight_prefix_name), {"gate_proj", "up_proj"});
    stack_expert_scales(fmt::format("{}down_proj.", weight_prefix_name), {"down_proj"});
  }

  return Status();
}

Status Qwen3_5MoeWeightLoader::PostProcessModelWeights(
    std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank) {
  KLLM_LOG_DEBUG << "PostProcessModelWeights START, dev_rank=" << dev_rank
                << ", layer_range=[" << pipeline_config_.lower_layer_idx
                << "," << pipeline_config_.upper_layer_idx << "]";

  // 层循环前统一 cast（fp8 blockgemm 按 float* 读 scale，需先转 FP32）。
  {
    auto cfg = std::dynamic_pointer_cast<Qwen3_5Config>(model_config_);
    if (cfg) {
      STATUS_CHECK_RETURN(CastGdnFp32ParamsAndTargetDtype(dev_weights_map, dev_rank, cfg->weight_data_type));
    }
  }

  for (int layer_idx = pipeline_config_.lower_layer_idx;
       layer_idx <= pipeline_config_.upper_layer_idx; ++layer_idx) {
    KLLM_LOG_DEBUG << "PostProcess layer " << layer_idx << " START";
    // FA：q_proj 解交织 + QKV 融合 + 转置。
    STATUS_CHECK_RETURN(PostProcessFaLayer(dev_weights_map, layer_idx, dev_rank));
    KLLM_LOG_DEBUG << "PostProcess layer " << layer_idx << " FA done";

    // GDN in_proj b+a merge → in_proj_ba（消 1 GEMM/步；FP8 scale 一并合并）。
    STATUS_CHECK_RETURN(PostProcessInProjBA(dev_weights_map, layer_idx, dev_rank));

    // MoE 专家：gate_up + down 合并为 3D。
    const std::string experts_prefix = fmt::format("model.layers.{}.mlp.experts.", layer_idx);
    STATUS_CHECK_RETURN(ProcessExpertsProj(dev_weights_map, experts_prefix, dev_rank));
    KLLM_LOG_DEBUG << "PostProcess layer " << layer_idx << " experts done";

    // Shared expert：gate/up 合并为 gate_up_proj。
    if (has_shared_experts_) {
      STATUS_CHECK_RETURN(PostProcessSharedExpert(dev_weights_map, layer_idx, dev_rank));
      KLLM_LOG_DEBUG << "PostProcess layer " << layer_idx << " shared_expert done";
    }
    KLLM_LOG_DEBUG << "PostProcess layer " << layer_idx << " DONE";
  }

  // MTP 层后处理：显式 nextn 范围，与主层同走三个分支（FA/expert/shared 合并）。
  for (int layer_idx = pipeline_config_.lower_nextn_layer_idx;
       layer_idx <= pipeline_config_.upper_nextn_layer_idx; ++layer_idx) {
    if (layer_idx < 0) continue;  // MTP disabled
    KLLM_LOG_DEBUG << "PostProcess MTP layer " << layer_idx << " START";
    STATUS_CHECK_RETURN(PostProcessFaLayer(dev_weights_map, layer_idx, dev_rank));
    const std::string experts_prefix = fmt::format("model.layers.{}.mlp.experts.", layer_idx);
    STATUS_CHECK_RETURN(ProcessExpertsProj(dev_weights_map, experts_prefix, dev_rank));
    if (has_shared_experts_) {
      STATUS_CHECK_RETURN(PostProcessSharedExpert(dev_weights_map, layer_idx, dev_rank));
    }
    KLLM_LOG_DEBUG << "PostProcess MTP layer " << layer_idx << " DONE";
  }

  // 转置 MoE MLP 权重（router gate / shared expert）。须在层循环后执行：
  // gate_up_proj 由 PostProcessSharedExpert 创建，且 MatMulLayer 以 shape[1] 为输出维。
  {
    std::vector<std::string> all_keys;
    all_keys.reserve(dev_weights_map.size());
    for (const auto& [k, _] : dev_weights_map) all_keys.push_back(k);
    int permuted = 0;
    for (const auto& key : all_keys) {
      // block scale（[out/128, in/128]）绝不能转置：下方 .weight 子串匹配会误中
      // .weight_scale_inv，把 [8,16] 转成 [16,8] 破坏 GEMM。
      if (key.find("weight_scale") != std::string::npos) continue;
      bool need_permute =
          (key.find(".mlp.gate.weight") != std::string::npos) ||
          (key.find(".mlp.shared_expert_gate.weight") != std::string::npos) ||
          (key.find(".mlp.shared_expert.down_proj.weight") != std::string::npos) ||
          (key.find(".mlp.shared_expert.gate_up_proj.weight") != std::string::npos);
      if (!need_permute) continue;
      // FP8 走 BlockwiseMatMulLayer 需 [out,in]（不转置）。
      if (dev_weights_map[key].dtype == DataType::TYPE_FP8_E4M3) continue;
      common_weight_loader_->Permute2D(dev_weights_map[key], dev_rank);
      ++permuted;
    }
    KLLM_LOG_INFO << "PostProcess MoE MLP permute done: " << permuted << " weights transposed";
  }

  // lm_head 转置。
  auto lm_it = dev_weights_map.find("lm_head.weight");
  if (lm_it != dev_weights_map.end()) {
    common_weight_loader_->Permute2D(lm_it->second, dev_rank);
  }

  STATUS_CHECK_RETURN(BindFp8WeightScales(dev_weights_map));

  KLLM_LOG_INFO << "PostProcessModelWeights DONE, dev_rank=" << dev_rank;
  return Status();
}

}  // namespace ksana_llm
