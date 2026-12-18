/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/eagle3/eagle3_draft_weight_loader.h"

#include <utility>
#include <vector>

#include "fmt/core.h"
#include "model_loader/file_loader/model_file_loader.h"
#include "model_loader/model_loader_utils.h"
#include "models/eagle3/eagle3_draft_config.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"

namespace ksana_llm {
namespace {

constexpr char kMidlayerPrefix[] = "midlayer.";

Status FuseQkv(const std::unordered_map<std::string, Tensor>& host_draft_weights,
               CommonModelWeightLoader& weight_loader, std::shared_ptr<Context> context, size_t attn_tp_size,
               int dev_rank, bool fc_use_transb_layout, std::unordered_map<std::string, Tensor>& dev_weights_map) {
  const std::string qkv_names[] = {"midlayer.self_attn.q_proj.weight", "midlayer.self_attn.k_proj.weight",
                                   "midlayer.self_attn.v_proj.weight"};
  std::vector<Tensor> qkv_slices(3);
  size_t total_rows = 0;
  for (size_t i = 0; i < qkv_slices.size(); ++i) {
    STATUS_CHECK_RETURN(
        weight_loader.SplitOptTrans(host_draft_weights.at(qkv_names[i]), qkv_slices[i], dev_rank, attn_tp_size, false));
    total_rows += qkv_slices[i].shape[0];
  }

  Tensor fused_tensor(MemoryLocation::LOCATION_DEVICE, qkv_slices[0].dtype, {total_rows, qkv_slices[0].shape[1]},
                      nullptr, &(context->device->GetMemoryManageStream()));
  size_t row_offset_bytes = 0;
  for (const Tensor& slice : qkv_slices) {
    MemcpyAsync(fused_tensor.GetPtr<uint8_t>() + row_offset_bytes, slice.GetPtr<void>(), slice.GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context->device->GetMemoryManageStream());
    row_offset_bytes += slice.GetTotalBytes();
  }
  // The q/k/v slices are stacked along dim0 (out features), giving the fused [3N/tp, K] in HF layout.
  // CUDA transposes it to [K, 3N/tp]; Kunlun keeps [N, K] for trans_b=true.
  if (!fc_use_transb_layout) {
    STATUS_CHECK_RETURN(weight_loader.PermuteWeight(fused_tensor, {1, 0}, dev_rank));
  }

  const std::string runtime_name =
      "eagle3.model.layers." + std::to_string(kEagle3DraftLocalLayerIdx) + ".self_attn.query_key_value.weight";
  dev_weights_map[runtime_name] = fused_tensor;
  return Status();
}

}  // namespace

Eagle3DraftWeightLoader::Eagle3DraftWeightLoader(const Eagle3DraftConfig& eagle3_config, ModelFormat model_format,
                                                 DataType weight_data_type,
                                                 std::shared_ptr<BaseModelConfig> model_config,
                                                 std::shared_ptr<Environment> env, std::shared_ptr<Context> context)
    : eagle3_config_(eagle3_config),
      model_format_(model_format),
      weight_data_type_(weight_data_type),
      context_(std::move(context)),
      common_weight_loader_(std::move(model_config), std::move(env), context_) {
#ifdef ENABLE_KUNLUN
  fc_use_transb_layout_ = true;
#endif
}

Status Eagle3DraftWeightLoader::Load(std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank) {
  std::vector<std::string> draft_files;
  STATUS_CHECK_RETURN(GetModelFileList(eagle3_config_.draft_model_path, draft_files));
  STATUS_CHECK_RETURN(FilterModelFormatFiles(model_format_, draft_files));
  // FileLoader may mmap; keep it until H2D finishes.
  std::vector<FileLoader> file_loaders;
  file_loaders.reserve(draft_files.size());
  std::unordered_map<std::string, Tensor> host_draft_weights;
  for (const std::string& draft_file : draft_files) {
    auto& file_loader = file_loaders.emplace_back(draft_file);
    std::vector<std::string> weight_names;
    STATUS_CHECK_RETURN(file_loader.LoadWeightNames(model_format_, weight_names));
    STATUS_CHECK_RETURN(file_loader.LoadModelWeights(model_format_, weight_names, host_draft_weights));
  }
  // Vocabulary handling. A pruned draft (draft_vocab_size != vocab_size) ships BOTH `d2t`
  // (int64 diffs: hot_token_id[i] = d2t[i] + i) and `t2d` (bool mask over the target vocab); only d2t is consumed
  // at runtime (draft sampling maps ids back to the target space right after topk), t2d is skipped.
  // A full-vocab draft (draft_vocab_size == vocab_size) must not carry either tensor.
  const bool pruned_draft_vocab = eagle3_config_.draft_vocab_size != eagle3_config_.vocab_size;
  const auto d2t_it = host_draft_weights.find("d2t");
  const auto t2d_it = host_draft_weights.find("t2d");

  if (pruned_draft_vocab) {
    KLLM_CHECK_WITH_INFO(d2t_it != host_draft_weights.end() && t2d_it != host_draft_weights.end(),
                         "EAGLE3 draft has draft_vocab_size != vocab_size but is missing the 'd2t'/'t2d' mapping "
                         "tensors; both must ship together with a pruned draft.");
    KLLM_LOG_INFO << fmt::format("[EAGLE3] 't2d' present; not consumed at runtime (verify compares target-space ids "
                                 "directly), skipping its load.");
  } else {
    KLLM_CHECK_WITH_INFO(d2t_it == host_draft_weights.end() && t2d_it == host_draft_weights.end(),
                         "EAGLE3 draft tensor 'd2t'/'t2d' found while draft_vocab_size == vocab_size; a full-vocab "
                         "draft must not carry vocabulary remapping tensors.");
  }

  // Build the resident device hot-token map: hot_token_id[i] = d2t[i] + i. Stored as int32.
  // the map length follows the d2t tensor's own shape. The loader tail-cast loop must NOT touch it
  // (weight_data_type_ is bf16), hence it never enters loaded_runtime_names.
  if (pruned_draft_vocab) {
    const int64_t* d2t_values = d2t_it->second.GetPtr<int64_t>();
    const size_t d2t_len = d2t_it->second.shape[0];
    // Every draft-vocab id [0, draft_vocab_size) must have a row: the sampler maps topk ids through this
    // table, so a shorter map would let the highest ids read past its end.
    KLLM_CHECK_WITH_INFO(d2t_len >= static_cast<size_t>(eagle3_config_.draft_vocab_size),
                         fmt::format("EAGLE3 draft d2t has {} entries but draft_vocab_size is {}; every draft-vocab "
                                     "id must be mapped to the target vocabulary.",
                                     d2t_len, eagle3_config_.draft_vocab_size));
    std::vector<int32_t> hot_token_id(d2t_len);
    for (size_t i = 0; i < d2t_len; ++i) {
      hot_token_id[i] = static_cast<int32_t>(d2t_values[i] + static_cast<int64_t>(i));
    }

    Tensor hot_token_id_host(MemoryLocation::LOCATION_HOST, TYPE_INT32, {d2t_len});
    memcpy(hot_token_id_host.GetPtr<void>(), hot_token_id.data(), hot_token_id.size() * sizeof(int32_t));
    Tensor hot_token_id_dev = common_weight_loader_.MoveToDevice(hot_token_id_host, dev_rank);
    StreamSynchronize(context_->device->GetMemoryManageStream());
    dev_weights_map["eagle3.d2t.hot_token_id"] = hot_token_id_dev;
    KLLM_LOG_INFO << fmt::format("[EAGLE3] d2t loaded: {} hot tokens map into the {} target vocabulary.", d2t_len,
                                 eagle3_config_.vocab_size);
  }

  const size_t attn_tp_size = context_->global->GetAttentionTensorParallelSize();
  const size_t tensor_tp_size = context_->global->GetTensorParallelSize();
  const size_t q_dim = static_cast<size_t>(eagle3_config_.head_num) * eagle3_config_.size_per_head;
  const size_t kv_dim = static_cast<size_t>(eagle3_config_.kv_head_num) * eagle3_config_.size_per_head;
  KLLM_CHECK_WITH_INFO(q_dim % attn_tp_size == 0 && kv_dim % attn_tp_size == 0,
                       fmt::format("EAGLE3 attention dimensions q={} and kv={} must divide attention TP {}.", q_dim,
                                   kv_dim, attn_tp_size));

  // This is the Target's weight table, which already holds Target layer 0 as `model.layers.0.*`. Keep the draft
  // layer under `eagle3.` so it cannot overwrite them; Eagle3DraftWeight redirects the draft's lookups here.
  const std::string layer_prefix = "eagle3.model.layers." + std::to_string(kEagle3DraftLocalLayerIdx) + ".";
  STATUS_CHECK_RETURN(
      FuseQkv(host_draft_weights, common_weight_loader_, context_, attn_tp_size, dev_rank, fc_use_transb_layout_,
              dev_weights_map));
  std::vector<std::string> loaded_runtime_names = {layer_prefix + "self_attn.query_key_value.weight"};

  for (const auto& [checkpoint_name, host_tensor] : host_draft_weights) {
    if (checkpoint_name == "embed_tokens.weight") {
      // Draft reuses target embedding: either the tensor is absent or it must match the target embedding weight.
      KLLM_CHECK_WITH_INFO((host_tensor.shape == std::vector<size_t>{eagle3_config_.vocab_size,
                                                                     eagle3_config_.hidden_size}),
                           fmt::format("EAGLE3 draft embed_tokens shape {} does not match the target embedding "
                                       "[{}, {}]; only supports reusing target embedding.",
                                       Vector2Str(host_tensor.shape), eagle3_config_.vocab_size,
                                       eagle3_config_.hidden_size));
      continue;
    }
    if (checkpoint_name == "d2t" || checkpoint_name == "t2d") {
      // Consumed above: d2t became the resident hot-token map, t2d skipped.
      continue;
    }
    if (checkpoint_name == "midlayer.self_attn.q_proj.weight" ||
        checkpoint_name == "midlayer.self_attn.k_proj.weight" ||
        checkpoint_name == "midlayer.self_attn.v_proj.weight") {
      continue;
    }

    Tensor dev_tensor;
    std::string runtime_name;
    // Draft tensors outside midlayer use the eagle3. prefix so `norm` / `lm_head` cannot overwrite the
    // target's identically named weights.
    if (checkpoint_name == "fc.weight") {
      runtime_name = "eagle3.fc.weight";
      dev_tensor = common_weight_loader_.MoveToDevice(host_tensor, dev_rank);
      // fc is replicated (no TP split). CUDA transposes to [K, N]; Kunlun keeps HF [N, K] for trans_b=true.
      if (!fc_use_transb_layout_) {
        STATUS_CHECK_RETURN(common_weight_loader_.PermuteWeight(dev_tensor, {1, 0}, dev_rank));
      }
    } else if (checkpoint_name == "norm.weight") {
      runtime_name = "eagle3.norm.weight";
      dev_tensor = common_weight_loader_.MoveToDevice(host_tensor, dev_rank);
    } else if (checkpoint_name == "lm_head.weight") {
      // Head-width invariant: the draft head must produce exactly draft_vocab_size logits, whatever the
      // value is relative to the target vocab (the cast layout and the sampler both key off it).
      KLLM_CHECK_WITH_INFO(host_tensor.shape[0] == eagle3_config_.draft_vocab_size,
                           fmt::format("EAGLE3 draft lm_head rows {} do not match draft_vocab_size {}.",
                                       host_tensor.shape[0], eagle3_config_.draft_vocab_size));
      runtime_name = "eagle3.lm_head.weight";
      // Column parallel (split out features). CUDA transposes each slice to [K, N/tp]; Kunlun keeps [N/tp, K].
      STATUS_CHECK_RETURN(common_weight_loader_.SplitOptTrans(host_tensor, dev_tensor, dev_rank, tensor_tp_size,
                                                              !fc_use_transb_layout_));
    } else if (checkpoint_name.rfind(kMidlayerPrefix, 0) == 0) {
      const std::string suffix = checkpoint_name.substr(sizeof(kMidlayerPrefix) - 1);
      runtime_name = layer_prefix + suffix;
      if (suffix == "input_layernorm.weight" || suffix == "hidden_norm.weight" ||
          suffix == "post_attention_layernorm.weight") {
        dev_tensor = common_weight_loader_.MoveToDevice(host_tensor, dev_rank);
      } else if (suffix == "self_attn.o_proj.weight") {
        // Row parallel (split in features): transpose, split dim0, then transpose back only for CUDA.
        STATUS_CHECK_RETURN(common_weight_loader_.TransSplitOptTrans(host_tensor, dev_tensor, dev_rank, attn_tp_size,
                                                                     fc_use_transb_layout_));
      } else if (suffix == "mlp.gate_proj.weight" || suffix == "mlp.up_proj.weight") {
        // Column parallel (split out features). CUDA transposes each slice; Kunlun keeps [N/tp, K].
        STATUS_CHECK_RETURN(common_weight_loader_.SplitOptTrans(host_tensor, dev_tensor, dev_rank, tensor_tp_size,
                                                                !fc_use_transb_layout_));
        dev_weights_map[runtime_name] = dev_tensor;
        continue;
      } else if (suffix == "mlp.down_proj.weight") {
        // Row parallel (split in features): transpose, split dim0, then transpose back only for CUDA.
        STATUS_CHECK_RETURN(common_weight_loader_.TransSplitOptTrans(host_tensor, dev_tensor, dev_rank, tensor_tp_size,
                                                                     fc_use_transb_layout_));
      } else {
        KLLM_LOG_WARNING << fmt::format("[EAGLE3] ignoring unknown draft tensor '{}'.", checkpoint_name);
        continue;
      }
    } else {
      KLLM_LOG_WARNING << fmt::format("[EAGLE3] ignoring unknown draft tensor '{}'.", checkpoint_name);
      continue;
    }
    dev_weights_map[runtime_name] = dev_tensor;
    loaded_runtime_names.push_back(runtime_name);
  }

  const std::string gate_name = layer_prefix + "mlp.gate_proj.weight";
  const std::string up_name = layer_prefix + "mlp.up_proj.weight";
  const std::string gate_up_name = layer_prefix + "mlp.gate_up_proj.weight";
  // Fuse along the out-feature axis: CUDA stores [K, N/tp] so out is dim1; Kunlun stores [N/tp, K] so out is dim0.
  const int gate_up_merge_dim = fc_use_transb_layout_ ? 0 : 1;
  STATUS_CHECK_RETURN(common_weight_loader_.AutoMergeWeight({gate_name, up_name}, gate_up_name, dev_weights_map,
                                                            dev_rank, gate_up_merge_dim));
  loaded_runtime_names.push_back(gate_up_name);

  for (const std::string& runtime_name : loaded_runtime_names) {
    Tensor& weight = dev_weights_map.at(runtime_name);
    if (weight.dtype != weight_data_type_) {
      STATUS_CHECK_RETURN(common_weight_loader_.CastDeviceTensorType(weight, weight_data_type_, dev_rank));
    }
  }

  StreamSynchronize(context_->device->GetMemoryManageStream());
  KLLM_LOG_INFO << fmt::format("[EAGLE3] draft weights loaded from {}.", eagle3_config_.draft_model_path);
  return Status();
}

}  // namespace ksana_llm
