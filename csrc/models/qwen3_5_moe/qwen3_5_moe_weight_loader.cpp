/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/qwen3_5_moe/qwen3_5_moe_weight_loader.h"

#include <torch/torch.h>
#include <algorithm>
#include <cstring>

#include "configure/environment.h"
#include "configure/json_config_utils.h"
#include "model_loader/model_loader_utils.h"
#include "models/base/utils.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {
Qwen35MoeWeightLoader::Qwen35MoeWeightLoader(std::shared_ptr<BaseModelConfig> model_config,
                                               std::shared_ptr<Environment> env,
                                               std::shared_ptr<Context> context)
    : Qwen35WeightLoader(model_config, env, context) {
  // 工厂按 model_type=qwen3_5_moe 分发，model_config_ 必为 Qwen35Config。
  auto cfg = std::static_pointer_cast<Qwen35Config>(model_config_);
  has_shared_experts_ = cfg->has_shared_experts;
  const bool supported_quant = cfg->quant_config.method == QUANT_NONE || cfg->quant_config.method == QUANT_W8A8_DCU;
  enable_shared_expert_fusion_ =
      context_->device->SupportsSharedExpertFusion() && has_shared_experts_ && cfg->weight_data_type == TYPE_BF16 &&
      supported_quant && cfg->moe_config.shared_expert_inter_size == cfg->moe_config.moe_inter_size &&
      cfg->moe_config.routed_scaling_factor == 1.0f && !runtime_config_.enable_full_shared_expert &&
      runtime_config_.parallel_basic_config.expert_parallel_size == 1 &&
      runtime_config_.parallel_basic_config.expert_world_size == 1;
}

Status Qwen35MoeWeightLoader::FilterWeightNames(std::vector<std::string>& weight_names) {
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

// 解析全局 expert 下标（canonical 形如 model.layers.N.mlp.experts.E.gate_proj.weight）。
static int ParseExpertIdx(const std::string& weight_name) {
  const std::string marker = ".mlp.experts.";
  size_t pos = weight_name.find(marker);
  if (pos == std::string::npos) return -1;
  pos += marker.size();
  size_t end = weight_name.find('.', pos);
  if (end == std::string::npos || end == pos) return -1;
  return std::stoi(weight_name.substr(pos, end - pos));
}

Status Qwen35MoeWeightLoader::ProcessModelWeights(
    const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights,
    std::unordered_map<std::string, Tensor>& left_host_weights) {

  KLLM_LOG_DEBUG << "ProcessModelWeights START, dev_rank=" << dev_rank
                 << ", host_weight_count=" << host_model_weights.size();

  // EP 切分（K3/DSv3 同式）：本 rank 持有的全局 expert 区间 + expert_map；
  // 专家 inter 维按 moe_tensor_para_size（= tp / ep）切，moe_tp_rank = dev_rank / ep。
  auto cfg = std::dynamic_pointer_cast<Qwen35Config>(model_config_);
  const size_t num_experts = cfg ? cfg->moe_config.num_experts : 256;
  const size_t expert_world_size = runtime_config_.parallel_basic_config.expert_world_size;
  const size_t expert_para_size = runtime_config_.parallel_basic_config.expert_parallel_size;
  const size_t global_expert_para_size = expert_world_size * expert_para_size;
  const size_t num_experts_per_rank = DivRoundUp(num_experts, global_expert_para_size);
  const size_t expert_node_rank = context_->global->GetExpertParallelExpertNodeRank();
  const size_t rank_expert_offset = expert_node_rank * expert_para_size * num_experts_per_rank;
  const size_t expert_offset =
      (global_expert_para_size > 1) ? ((static_cast<size_t>(dev_rank) % expert_para_size) * num_experts_per_rank) : 0;
  const size_t expert_start_id = rank_expert_offset + expert_offset;
  const size_t expert_end_id = std::min(num_experts, expert_start_id + num_experts_per_rank);
  const size_t moe_tp_size = runtime_config_.parallel_basic_config.moe_tensor_para_size;
  const size_t moe_tp_rank = (moe_tp_size > 1) ? (static_cast<size_t>(dev_rank) / expert_para_size) : 0;
  const size_t num_local_experts = expert_end_id - std::min(expert_start_id, expert_end_id);

  if (global_expert_para_size > 1) {
    // expert_map 行数含 MTP 层（DSv3 nextn 扩展式），供 EPLB 重映射按 layer_idx 索引。
    size_t num_layers = cfg ? static_cast<size_t>(cfg->num_layer) : 0;
    if (pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(num_layers)) {
      num_layers += pipeline_config_.upper_nextn_layer_idx - pipeline_config_.lower_nextn_layer_idx + 1;
    }
    std::vector<std::vector<int>> expert_map(num_layers, std::vector<int>(num_experts, -1));
    InitExpertMap(num_experts, expert_start_id, expert_end_id, dev_rank, expert_map, device_model_weights);
    KLLM_LOG_INFO << fmt::format("Dev_rank: {}, EP experts [{}, {}) of {}, moe_tp {}/{}", dev_rank, expert_start_id,
                                 expert_end_id, num_experts, moe_tp_rank, moe_tp_size);
  }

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
      // Fused INT8 channel scales follow output rows, not the down projection's K split.
      if (IsW8A8() && CheckWeightNameEndMatched(canonical_name, {".down_proj_scale"}) &&
          host_weight_tensor.dtype == TYPE_FP32) {
        if (host_weight_tensor.shape.size() != 3 || host_weight_tensor.shape[2] != 1) {
          return Status(RetCode::RET_INVALID_ARGUMENT, "Invalid fused MoE down channel scale: " + canonical_name);
        }
        const std::string key = canonical_name.substr(0, canonical_name.size() - 6) + ".weight_scale";
        device_model_weights[key] = common_weight_loader_->MoveToDevice(host_weight_tensor, dev_rank);
        continue;
      }
      if (host_weight_tensor.shape.size() == 3) {
        // Fused 3D：按需重排后 reshape→TensorParallelSplit→reshape 还原。
        if (CheckWeightNameMatched(canonical_name, {".gate_up_proj"}, MatchMode::PartialMatch)) {
          // 块序按后端约定：DEFAULT_MOE_BACKEND（silu_and_mul，对前半 SiLU）保持
          // [gate|up]；CUTLASS/Triton fused MoE（block0=up）翻转 [up|gate]。
          // EP：expert 维只取本 rank 区间；inter 行按 moe_tp 切（ep=1 时与原 tp 切分等价）。
          const size_t d1 = host_weight_tensor.shape[1];  // 2*moe_inter
          const size_t H  = host_weight_tensor.shape[2];  // hidden
          if (IsW8A8() && (moe_tp_size == 0 || d1 == 0 || d1 % (2 * moe_tp_size) != 0 || H == 0)) {
            return Status(RetCode::RET_INVALID_ARGUMENT, "Invalid fused INT8 MoE gate/up shape: " + canonical_name);
          }
          const size_t mi = d1 / 2;                       // moe_inter
          const size_t local_mi = mi / moe_tp_size;
          const size_t elem_bytes = GetTypeSize(host_weight_tensor.dtype);
          const size_t row_bytes = H * elem_bytes;

          Tensor host_out(MemoryLocation::LOCATION_HOST, host_weight_tensor.dtype,
                          {num_local_experts, 2 * local_mi, H});
          const auto* src = static_cast<const uint8_t*>(host_weight_tensor.GetPtr<void>());
          auto* dst = static_cast<uint8_t*>(host_out.GetPtr<void>());

          for (size_t le = 0; le < num_local_experts; ++le) {
            const size_t e = expert_start_id + le;
            const uint8_t* src_e = src + e * (2 * mi) * row_bytes;
            uint8_t* dst_e = dst + le * (2 * local_mi) * row_bytes;

            // gate/up 各取本 moe_tp 组的 [mi + moe_tp_rank*local_mi .. +local_mi) 行。
            const uint8_t* gate_src = src_e + (moe_tp_rank * local_mi) * row_bytes;
            const uint8_t* up_src   = src_e + (mi + moe_tp_rank * local_mi) * row_bytes;

            if ((IsW8A8() && host_weight_tensor.dtype == TYPE_INT8) || host_weight_tensor.dtype == TYPE_BF16 ||
                host_weight_tensor.dtype == TYPE_FP16 || host_weight_tensor.dtype == TYPE_FP32) {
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
          std::string output_key = store_key + ".weight";
          if (IsW8A8() && CheckWeightNameEndMatched(canonical_name, {".gate_up_proj_scale"}) &&
              host_weight_tensor.dtype == TYPE_FP32) {
            if (H != 1) {
              return Status(RetCode::RET_INVALID_ARGUMENT,
                            "Invalid fused MoE gate/up channel scale: " + canonical_name);
            }
            output_key = store_key.substr(0, store_key.size() - 6) + ".weight_scale";
          }
          device_model_weights[output_key] = common_weight_loader_->MoveToDevice(host_out, dev_rank);
          continue;
        }
        if (CheckWeightNameMatched(canonical_name, {".down_proj"}, MatchMode::PartialMatch)) {
          // 整块 H2D 上传（连续 25 GB/s）再 D2D 列切片（50 GB/s），避免逐列 H2D 走 PCIe（2 GB/s）。
          const size_t H  = host_weight_tensor.shape[1];
          const size_t ch = host_weight_tensor.shape[2];
          const size_t local_ch = ch / moe_tp_size;
          const size_t e2 = GetTypeSize(host_weight_tensor.dtype);

          Tensor dev_full = common_weight_loader_->MoveToDevice(host_weight_tensor, dev_rank);
          Tensor dev_out(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype, {num_local_experts, H, local_ch});
          if (global_expert_para_size == 1) {
            // ep=1：expert 维全量保留，行主序单次切片（rank r 取每行列区间 [r*local_ch, +local_ch)）。
            Memcpy2DAsync(dev_out.GetPtr<void>(), local_ch * e2,
                          static_cast<const uint8_t*>(dev_full.GetPtr<void>()) + moe_tp_rank * local_ch * e2,
                          ch * e2, local_ch * e2, num_local_experts * H, MEMCPY_DEVICE_TO_DEVICE,
                          context_->device->GetMemoryManageStream());
          } else {
            // EP>1：expert 维只取本 rank 区间，逐专家拷列切片。
            for (size_t le = 0; le < num_local_experts; ++le) {
              const size_t e = expert_start_id + le;
              Memcpy2DAsync(static_cast<uint8_t*>(dev_out.GetPtr<void>()) + le * H * local_ch * e2, local_ch * e2,
                            static_cast<const uint8_t*>(dev_full.GetPtr<void>()) + e * H * ch * e2 +
                                moe_tp_rank * local_ch * e2,
                            ch * e2, local_ch * e2, H, MEMCPY_DEVICE_TO_DEVICE,
                            context_->device->GetMemoryManageStream());
            }
          }
          device_model_weights[canonical_name + ".weight"] = std::move(dev_out);
          continue;
        }
      } else {
        // 逐专家 2D。
        const bool is_gate_up =
            CheckWeightNameMatched(canonical_name, {".gate_proj", ".up_proj"}, MatchMode::PartialMatch);
        const bool is_down_2d = CheckWeightNameMatched(canonical_name, {".down_proj"}, MatchMode::PartialMatch);
        if (is_gate_up || is_down_2d) {
          const bool channel_scale = IsW8A8() && CheckWeightNameEndMatched(canonical_name, {".weight_scale"});
          if (channel_scale) {
            const size_t rows = is_down_2d ? cfg->hidden_units : cfg->moe_config.moe_inter_size;
            if (host_weight_tensor.shape != std::vector<size_t>{rows, 1}) {
              return Status(RET_MODEL_LOAD_FAILED, "Invalid per-expert INT8 channel scale: " + canonical_name);
            }
          }
          if (global_expert_para_size == 1) {
            // Every down shard has the same output rows and needs all their channel scales.
            if (channel_scale && is_down_2d) {
              device_model_weights[canonical_name] = common_weight_loader_->MoveToDevice(host_weight_tensor, dev_rank);
              continue;
            }
            // ep=1：单独加载，PostProcess 合并。
            if (is_gate_up) {
              device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
                  host_weight_tensor, dev_rank, tp_, TensorParallelMode::RowPara);
              continue;
            }
            device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
                host_weight_tensor, dev_rank, tp_, TensorParallelMode::ColPara);
            continue;
          }

          // EP>1：K3 式直存最终布局，非本地专家跳过（PostProcess 的 ProcessExpertsProj
          // 因 up_gate_proj.weight 已存在而 early-return）。weight 与 weight_scale_inv 同式。
          const int expert_idx = ParseExpertIdx(canonical_name);
          if (expert_idx < 0) continue;
          if (static_cast<size_t>(expert_idx) < expert_start_id ||
              static_cast<size_t>(expert_idx) >= expert_end_id) {
            continue;  // 非本 rank 专家。
          }
          const size_t local_expert_idx = static_cast<size_t>(expert_idx) - expert_start_id;
          const bool is_scale = canonical_name.find("weight_scale_inv") != std::string::npos;
          const bool is_up = canonical_name.find(".up_proj.") != std::string::npos;
          const std::string experts_base = canonical_name.substr(0, canonical_name.find(".mlp.experts.") + 13);
          const std::string dest_key = experts_base + (is_down_2d ? "down_proj." : "up_gate_proj.") +
                                       (channel_scale ? "weight_scale" : (is_scale ? "weight_scale_inv" : "weight"));
          const auto& host = host_weight_tensor;
          const size_t elem = GetTypeSize(host.dtype);

          if (!is_down_2d) {
            // gate/up [rows, cols]：行按 moe_tp 切；gate → 前半、up → 后半（[gate|up] 对齐 SiluMul）。
            const size_t cols = host.shape.size() > 1 ? host.shape[1] : 1;
            const size_t rows_per = host.shape[0] / moe_tp_size;
            if (device_model_weights.find(dest_key) == device_model_weights.end()) {
              device_model_weights[dest_key] =
                  Tensor(MemoryLocation::LOCATION_DEVICE, host.dtype, {num_local_experts, rows_per * 2, cols}, nullptr,
                         &(context_->device->GetMemoryManageStream()));
            }
            Tensor& w13 = device_model_weights.at(dest_key);
            const size_t expert_pitch = rows_per * cols * elem;
            MemcpyAsync(w13.GetPtr<uint8_t>() + local_expert_idx * expert_pitch * 2 + (is_up ? expert_pitch : 0),
                        host.GetPtr<uint8_t>() + moe_tp_rank * expert_pitch, expert_pitch, MEMCPY_HOST_TO_DEVICE,
                        context_->device->GetMemoryManageStream());
          } else {
            // down [rows, cols]：列按 moe_tp 切。
            const size_t rows = host.shape[0];
            const size_t cols = host.shape.size() > 1 ? host.shape[1] : 1;
            const size_t cols_per = channel_scale ? cols : cols / moe_tp_size;
            const size_t first_col = channel_scale ? 0 : moe_tp_rank * cols_per;
            if (device_model_weights.find(dest_key) == device_model_weights.end()) {
              device_model_weights[dest_key] = Tensor(MemoryLocation::LOCATION_DEVICE, host.dtype,
                                                      {num_local_experts, rows, cols_per}, nullptr,
                                                      &(context_->device->GetMemoryManageStream()));
            }
            Tensor& down = device_model_weights.at(dest_key);
            Memcpy2DAsync(down.GetPtr<uint8_t>() + local_expert_idx * rows * cols_per * elem, cols_per * elem,
                          host.GetPtr<uint8_t>() + first_col * elem, cols * elem, cols_per * elem, rows,
                          MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
          }
          continue;
        }
      }
    }

    // shared expert 切分开关（K3/DSv3 同式）：enable_full_shared_expert 时全量复制不切分。
    const size_t shared_mlp_tp = runtime_config_.enable_full_shared_expert ? 1 : tp_;
    if (CheckWeightNameMatched(canonical_name, {".mlp.shared_expert.gate_proj"}, MatchMode::PartialMatch)) {
      device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
          host_weight_tensor, dev_rank, shared_mlp_tp, TensorParallelMode::RowPara);
      continue;
    }
    if (CheckWeightNameMatched(canonical_name, {".mlp.shared_expert.up_proj"}, MatchMode::PartialMatch)) {
      device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
          host_weight_tensor, dev_rank, shared_mlp_tp, TensorParallelMode::RowPara);
      continue;
    }
    if (CheckWeightNameMatched(canonical_name, {".mlp.shared_expert.down_proj"}, MatchMode::PartialMatch)) {
      if (IsW8A8() && CheckWeightNameEndMatched(canonical_name, {".weight_scale"})) {
        device_model_weights[canonical_name] = common_weight_loader_->MoveToDevice(host_weight_tensor, dev_rank);
        continue;
      }
      device_model_weights[canonical_name] = common_weight_loader_->TensorParallelSplit(
          host_weight_tensor, dev_rank, shared_mlp_tp, TensorParallelMode::ColPara);
      continue;
    }

    // shared_expert_gate 为 [1, hidden] 标量 gate，各 rank 全量复制，不 TP 分裂。
    if (CheckWeightNameMatched(canonical_name, {".mlp.shared_expert_gate"}, MatchMode::PartialMatch)) {
      device_model_weights[canonical_name] = common_weight_loader_->MoveToDevice(host_weight_tensor, dev_rank);
      continue;
    }

    // K3 式留档：框架（model_loader L100-102）会把 left_host_weights 回灌下一分片续处理。
    KLLM_LOG_WARNING << fmt::format("Qwen3.5 MoE weight loader: unrecognized key {} (canonical {}), left to next file",
                                    host_weight_name, canonical_name);
    left_host_weights[host_weight_name] = host_weight_tensor;
  }
  KLLM_LOG_DEBUG << "ProcessModelWeights DONE, dev_rank=" << dev_rank
                 << ", device_weights_count=" << device_model_weights.size();
  return Status();
}

Status Qwen35MoeWeightLoader::ProcessExpertsProj(
    std::unordered_map<std::string, Tensor>& device_model_weights,
    const std::string& weight_prefix_name, int dev_rank) {
  // 已 fused 3D（ProcessModelWeights 存为 up_gate_proj.weight）则跳过合并。
  if (device_model_weights.find(fmt::format("{}up_gate_proj.weight", weight_prefix_name)) !=
      device_model_weights.end()) {
    if (IsW8A8() && device_model_weights.at(weight_prefix_name + "up_gate_proj.weight").dtype == TYPE_INT8) {
      std::vector<std::pair<Tensor*, Tensor*>> bindings;
      for (const std::string op : {"up_gate_proj", "down_proj"}) {
        auto w = device_model_weights.find(weight_prefix_name + op + ".weight");
        auto s = device_model_weights.find(weight_prefix_name + op + ".weight_scale");
        if (w == device_model_weights.end() || s == device_model_weights.end() || w->second.shape.size() != 3 ||
            !HasValidQwenInt8ChannelScales(w->second, s->second)) {
          return Status(RetCode::RET_INVALID_ARGUMENT,
                        "Invalid fused INT8 MoE weight/scale: " + weight_prefix_name + op);
        }
        bindings.emplace_back(&w->second, &s->second);
      }
      const auto& up = bindings[0].first->shape;
      const auto& down = bindings[1].first->shape;
      if (up[0] != down[0] || up[1] != 2 * down[2] || up[2] != down[1]) {
        return Status(RetCode::RET_INVALID_ARGUMENT, "Inconsistent fused INT8 MoE projections: " + weight_prefix_name);
      }
      for (const auto& [weight, scale] : bindings) weight->weight_scales = scale;
    }
    return Status();
  }

  auto cfg = std::dynamic_pointer_cast<Qwen35Config>(model_config_);
  size_t num_experts = cfg ? cfg->moe_config.num_experts : 256;
  size_t moe_inter = cfg ? cfg->moe_config.moe_inter_size : 512;
  size_t hidden = cfg ? cfg->hidden_units : 2048;

  // 按权重实际 dtype 判 fp8（config 的 quant 会在 text_config flatten 时丢失）。
  const std::string fp8_probe = fmt::format("{}0.down_proj.weight", weight_prefix_name);
  auto fp8_it = device_model_weights.find(fp8_probe);
  const bool is_fp8 = fp8_it != device_model_weights.end() &&
                      fp8_it->second.dtype == DataType::TYPE_FP8_E4M3;

  const bool is_int8 = IsW8A8() && fp8_it != device_model_weights.end() && fp8_it->second.dtype == TYPE_INT8;
  // Keep channel scales and weights in exactly the same expert and gate/up row order.
  auto merge_projection = [&](const std::string& output, const std::vector<std::string>& parts,
                              size_t rows, size_t cols) -> Status {
    std::vector<std::string> weights, scales;
    std::vector<Tensor> sources;
    for (size_t expert = 0; expert < num_experts; ++expert) {
      for (const auto& part : parts) {
        const std::string key = fmt::format("{}{}.{}.weight", weight_prefix_name, expert, part);
        weights.push_back(key);
        if (is_int8) {
          const auto w = device_model_weights.find(key);
          const auto s = device_model_weights.find(key + "_scale");
          if (w == device_model_weights.end() || s == device_model_weights.end() ||
              w->second.shape != std::vector<size_t>{rows / parts.size(), cols} ||
              !HasValidQwenInt8ChannelScales(w->second, s->second)) {
            return Status(RET_MODEL_LOAD_FAILED, "Invalid per-expert INT8 weight/channel scale: " + key);
          }
          scales.push_back(s->first);
          // AutoMergeWeight erases its inputs after scheduling asynchronous device copies.
          sources.push_back(w->second);
          sources.push_back(s->second);
        }
      }
    }
    const std::string key = weight_prefix_name + output + ".weight";
    STATUS_CHECK_RETURN(common_weight_loader_->AutoMergeWeight(weights, key, device_model_weights, dev_rank));
    Tensor& merged = device_model_weights.at(key);
    KLLM_CHECK(merged.shape == (std::vector<size_t>{num_experts * rows, cols}));
    merged.shape = {num_experts, rows, cols};
    if (is_int8) {
      const Status status =
          common_weight_loader_->AutoMergeWeight(scales, key + "_scale", device_model_weights, dev_rank);
      StreamSynchronize(context_->device->GetMemoryManageStream());
      STATUS_CHECK_RETURN(status);
      Tensor& scale = device_model_weights.at(key + "_scale");
      scale.shape = {num_experts, rows, 1};
      merged.weight_scales = &scale;
    }
    return Status();
  };
  STATUS_CHECK_RETURN(merge_projection("up_gate_proj", {"gate_proj", "up_proj"}, 2 * moe_inter / tp_, hidden));
  STATUS_CHECK_RETURN(merge_projection("down_proj", {"down_proj"}, hidden, moe_inter / tp_));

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

Status Qwen35MoeWeightLoader::FuseSharedExpertWeights(std::unordered_map<std::string, Tensor>& device_model_weights,
                                                      int layer_idx, int dev_rank) {
  if (!enable_shared_expert_fusion_) return Status();

  const std::string routed_up_key = fmt::format("model.layers.{}.mlp.experts.up_gate_proj.weight", layer_idx);
  const std::string routed_down_key = fmt::format("model.layers.{}.mlp.experts.down_proj.weight", layer_idx);
  const std::string shared_up_key = fmt::format("model.layers.{}.mlp.shared_expert.gate_up_proj.weight", layer_idx);
  const std::string shared_down_key = fmt::format("model.layers.{}.mlp.shared_expert.down_proj.weight", layer_idx);
  for (const auto& key : {routed_up_key, routed_down_key, shared_up_key, shared_down_key}) {
    if (device_model_weights.find(key) == device_model_weights.end()) {
      return Status(RET_MODEL_LOAD_FAILED, "Missing weight required for shared-expert fusion: " + key);
    }
  }

  const Tensor& routed_up = device_model_weights.at(routed_up_key);
  const Tensor& routed_down = device_model_weights.at(routed_down_key);
  const Tensor& shared_up = device_model_weights.at(shared_up_key);
  const Tensor& shared_down = device_model_weights.at(shared_down_key);
  const bool is_bf16 = routed_up.dtype == TYPE_BF16 && routed_down.dtype == TYPE_BF16 && shared_up.dtype == TYPE_BF16 &&
                       shared_down.dtype == TYPE_BF16;
  const bool is_w8a8 = IsW8A8() && routed_up.dtype == TYPE_INT8 && routed_down.dtype == TYPE_INT8 &&
                       shared_up.dtype == TYPE_INT8 && shared_down.dtype == TYPE_INT8;
  if ((!is_bf16 && !is_w8a8) || routed_up.shape.size() != 3 || routed_down.shape.size() != 3 ||
      shared_up.shape.size() != 2 || shared_down.shape.size() != 2 ||
      shared_up.shape != std::vector<size_t>{routed_up.shape[1], routed_up.shape[2]} ||
      shared_down.shape != std::vector<size_t>{routed_down.shape[1], routed_down.shape[2]} ||
      routed_up.shape[0] != routed_down.shape[0]) {
    return Status(RET_MODEL_LOAD_FAILED,
                  fmt::format("Incompatible shared/routed expert weights at layer {}", layer_idx));
  }

  const size_t routed_experts = routed_up.shape[0];
  Tensor fused_up(MemoryLocation::LOCATION_DEVICE, routed_up.dtype,
                  {routed_experts + 1, routed_up.shape[1], routed_up.shape[2]}, nullptr,
                  &(context_->device->GetMemoryManageStream()));
  Tensor fused_down(MemoryLocation::LOCATION_DEVICE, routed_down.dtype,
                    {routed_experts + 1, routed_down.shape[1], routed_down.shape[2]}, nullptr,
                    &(context_->device->GetMemoryManageStream()));
  MemcpyAsync(fused_up.GetPtr<void>(), routed_up.GetPtr<void>(), routed_up.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(fused_up.GetPtr<uint8_t>() + routed_up.GetTotalBytes(), shared_up.GetPtr<void>(),
              shared_up.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(fused_down.GetPtr<void>(), routed_down.GetPtr<void>(), routed_down.GetTotalBytes(),
              MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(fused_down.GetPtr<uint8_t>() + routed_down.GetTotalBytes(), shared_down.GetPtr<void>(),
              shared_down.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());

  Tensor fused_up_scale;
  Tensor fused_down_scale;
  const std::string routed_up_scale_key = routed_up_key + "_scale";
  const std::string routed_down_scale_key = routed_down_key + "_scale";
  const std::string shared_up_scale_key = shared_up_key + "_scale";
  const std::string shared_down_scale_key = shared_down_key + "_scale";
  if (is_w8a8) {
    for (const auto& key : {routed_up_scale_key, routed_down_scale_key, shared_up_scale_key, shared_down_scale_key}) {
      if (device_model_weights.find(key) == device_model_weights.end()) {
        return Status(RET_MODEL_LOAD_FAILED, "Missing scale required for shared-expert fusion: " + key);
      }
    }
    const Tensor& routed_up_scale = device_model_weights.at(routed_up_scale_key);
    const Tensor& routed_down_scale = device_model_weights.at(routed_down_scale_key);
    const Tensor& shared_up_scale = device_model_weights.at(shared_up_scale_key);
    const Tensor& shared_down_scale = device_model_weights.at(shared_down_scale_key);
    if (routed_up_scale.dtype != TYPE_FP32 || routed_down_scale.dtype != TYPE_FP32 ||
        shared_up_scale.dtype != TYPE_FP32 || shared_down_scale.dtype != TYPE_FP32 ||
        routed_up_scale.shape != std::vector<size_t>{routed_experts, routed_up.shape[1], 1} ||
        routed_down_scale.shape != std::vector<size_t>{routed_experts, routed_down.shape[1], 1} ||
        shared_up_scale.shape != std::vector<size_t>{shared_up.shape[0], 1} ||
        shared_down_scale.shape != std::vector<size_t>{shared_down.shape[0], 1}) {
      return Status(RET_MODEL_LOAD_FAILED,
                    fmt::format("Incompatible shared/routed expert scales at layer {}", layer_idx));
    }
    fused_up_scale = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {routed_experts + 1, routed_up.shape[1], 1},
                            nullptr, &(context_->device->GetMemoryManageStream()));
    fused_down_scale = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {routed_experts + 1, routed_down.shape[1], 1},
                              nullptr, &(context_->device->GetMemoryManageStream()));
    MemcpyAsync(fused_up_scale.GetPtr<void>(), routed_up_scale.GetPtr<void>(), routed_up_scale.GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());
    MemcpyAsync(fused_up_scale.GetPtr<uint8_t>() + routed_up_scale.GetTotalBytes(), shared_up_scale.GetPtr<void>(),
                shared_up_scale.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());
    MemcpyAsync(fused_down_scale.GetPtr<void>(), routed_down_scale.GetPtr<void>(), routed_down_scale.GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());
    MemcpyAsync(fused_down_scale.GetPtr<uint8_t>() + routed_down_scale.GetTotalBytes(),
                shared_down_scale.GetPtr<void>(), shared_down_scale.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                context_->device->GetMemoryManageStream());
  }
  StreamSynchronize(context_->device->GetMemoryManageStream());

  device_model_weights.insert_or_assign(routed_up_key, std::move(fused_up));
  device_model_weights.insert_or_assign(routed_down_key, std::move(fused_down));
  if (is_w8a8) {
    device_model_weights.insert_or_assign(routed_up_scale_key, std::move(fused_up_scale));
    device_model_weights.insert_or_assign(routed_down_scale_key, std::move(fused_down_scale));
    device_model_weights.at(routed_up_key).weight_scales = &device_model_weights.at(routed_up_scale_key);
    device_model_weights.at(routed_down_key).weight_scales = &device_model_weights.at(routed_down_scale_key);
    device_model_weights.erase(shared_up_scale_key);
    device_model_weights.erase(shared_down_scale_key);
  }
  device_model_weights.erase(shared_up_key);
  device_model_weights.erase(shared_down_key);
  KLLM_LOG_INFO << fmt::format(
      "Layer {} fused {} shared expert weights into DCU AITER MoE (routed_experts={}, total_experts={})", layer_idx,
      is_w8a8 ? "W8A8" : "BF16", routed_experts, routed_experts + 1);
  return Status();
}

Status Qwen35MoeWeightLoader::PostProcessModelWeights(
    std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank) {
  KLLM_LOG_DEBUG << "PostProcessModelWeights START, dev_rank=" << dev_rank
                << ", layer_range=[" << pipeline_config_.lower_layer_idx
                << "," << pipeline_config_.upper_layer_idx << "]";

  // 层循环前统一 cast（fp8 blockgemm 按 float* 读 scale，需先转 FP32）。
  {
    auto cfg = std::dynamic_pointer_cast<Qwen35Config>(model_config_);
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

#ifdef ENABLE_DCU
    // DCU consumes the Q/K/V/Z projection through one dense GEMM.
    bool merged_qkvz = false;
    STATUS_CHECK_RETURN(PostProcessInProjQkvz(dev_weights_map, layer_idx, dev_rank, &merged_qkvz));
#endif
    // GDN in_proj b+a merge → in_proj_ba（消 1 GEMM/步；FP8 scale 一并合并）。
    STATUS_CHECK_RETURN(PostProcessInProjBA(dev_weights_map, layer_idx, dev_rank));

    // MoE 专家：gate_up + down 合并为 3D。
    const std::string experts_prefix = fmt::format("model.layers.{}.mlp.experts.", layer_idx);
    STATUS_CHECK_RETURN(ProcessExpertsProj(dev_weights_map, experts_prefix, dev_rank));
    KLLM_LOG_DEBUG << "PostProcess layer " << layer_idx << " experts done";

    // Shared expert：gate/up 合并为 gate_up_proj。
    if (has_shared_experts_) {
      STATUS_CHECK_RETURN(PostProcessSharedExpert(dev_weights_map, layer_idx, dev_rank));
      STATUS_CHECK_RETURN(FuseSharedExpertWeights(dev_weights_map, layer_idx, dev_rank));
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
      STATUS_CHECK_RETURN(FuseSharedExpertWeights(dev_weights_map, layer_idx, dev_rank));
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
      // GDN 投影走 MatMulLayer(CUBLAS_OP_N)，HF 的 [out,in] 需转置为 [in,out]。
      if (!need_permute) {
        need_permute = (key.find(".linear_attn.in_proj_") != std::string::npos) ||
                       (key.find(".linear_attn.out_proj.") != std::string::npos);
      }
      if (!need_permute) continue;
      // FP8 走 BlockwiseMatMulLayer 需 [out,in]（不转置）。
      if (dev_weights_map[key].dtype == DataType::TYPE_FP8_E4M3) continue;
      if (IsW8A8() && dev_weights_map[key].dtype == TYPE_INT8) continue;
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

  STATUS_CHECK_RETURN(BindGdnInt8WeightScales(dev_weights_map));
  STATUS_CHECK_RETURN(BindFp8WeightScales(dev_weights_map));

  KLLM_LOG_INFO << "PostProcessModelWeights DONE, dev_rank=" << dev_rank;
  return Status();
}

Status Qwen35MoeWeightLoader::InitExpertMap(const size_t num_experts, const size_t expert_start_id,
                                             const size_t expert_end_id, int dev_rank,
                                             std::vector<std::vector<int>>& expert_map,
                                             std::unordered_map<std::string, Tensor>& device_model_weights) {
  // EPLB 映射 json：{"layer_N": [expert_id, ...]}，值为全局 expert id 的重排。
  std::unordered_map<int, std::vector<int>> eplb_map;
  if (runtime_config_.enable_load_eplb_config) {
    nlohmann::json json_config = ReadJsonFromFile(runtime_config_.eplb_config_path);
    if (json_config.empty()) {
      KLLM_LOG_ERROR << fmt::format("Failed to load EPLB config file: {}. File not found or empty.",
                                    runtime_config_.eplb_config_path);
    } else {
      for (auto& [key, value] : json_config.items()) {
        if (key.substr(0, 6) == "layer_" && value.is_array()) {
          int layer_idx = std::stoi(key.substr(6));
          std::vector<int> eplb_data = value.get<std::vector<int>>();
          if (eplb_data.size() != num_experts) {
            KLLM_LOG_ERROR << fmt::format(
                "EPLB config file {} load failed in {}: wrong expert nums {} vs {}(actual model expert nums)",
                runtime_config_.eplb_config_path, key, eplb_data.size(), num_experts);
          } else {
            eplb_map[layer_idx] = eplb_data;
          }
        }
      }
      KLLM_LOG_DEBUG << fmt::format("Successed to load EPLB map from {}.", runtime_config_.eplb_config_path);
    }
  }

  const int layer_num = static_cast<int>(expert_map.size());
  if (!eplb_map.empty()) {
    // 有 EPLB：expert_map[layer][eplb 重排后位置] = 本地槽位；全量映射上卡供 MoeLayer 按层索引。
    std::vector<int> full_expert_map(static_cast<size_t>(layer_num) * num_experts);
    for (int layer_idx = 0; layer_idx < layer_num; layer_idx++) {
      for (size_t i = 0; i < num_experts; ++i) {
        if (eplb_map.find(layer_idx) != eplb_map.end()) {
          if (i >= expert_start_id && i < expert_end_id) {
            expert_map[layer_idx][eplb_map[layer_idx][i]] = static_cast<int>(i - expert_start_id);
          }
          full_expert_map[layer_idx * num_experts + eplb_map[layer_idx][i]] = static_cast<int>(i);
        } else {
          if (i >= expert_start_id && i < expert_end_id) {
            expert_map[layer_idx][i] = static_cast<int>(i - expert_start_id);
          }
          full_expert_map[layer_idx * num_experts + i] = static_cast<int>(i);
        }
      }
    }
    Tensor dev_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                               {static_cast<size_t>(layer_num), num_experts},
                               nullptr, &(context_->device->GetMemoryManageStream()));
    MemcpyAsync(dev_tensor.GetPtr<void>(), full_expert_map.data(), full_expert_map.size() * sizeof(int),
                MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
    device_model_weights["expert_map"] = std::move(dev_tensor);
  } else {
    // 无 EPLB：本地区间恒等映射；expert_map 存空占位（MoeLayer 按 enable_load_eplb_config 门控消费）。
    for (int layer_idx = 0; layer_idx < layer_num; layer_idx++) {
      for (size_t i = expert_start_id; i < expert_end_id; ++i) {
        expert_map[layer_idx][i] = static_cast<int>(i - expert_start_id);
      }
    }
    Tensor dev_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {0}, nullptr,
                               &(context_->device->GetMemoryManageStream()), "expert_map");
    device_model_weights["expert_map"] = std::move(dev_tensor);
  }
  (void)dev_rank;
  return Status();
}

}  // namespace ksana_llm
