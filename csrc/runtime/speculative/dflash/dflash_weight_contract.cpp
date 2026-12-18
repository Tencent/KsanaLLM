/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_weight_contract.h"

#include <fmt/format.h>

#include <algorithm>
#include <filesystem>
#include <unordered_set>

#include "model_loader/file_loader/model_file_loader.h"
#include "model_loader/model_loader_utils.h"
#include "models/base/model_format.h"
#include "utils/ret_code.h"
#include "utils/string_utils.h"

namespace ksana_llm {
namespace {

Status Invalid(const std::string& message) {
  return Status(RET_MODEL_INVALID, "Invalid DFlash2 checkpoint: " + message);
}

void Add(std::vector<DFlashWeightSpec>* specs, std::string name, std::vector<size_t> shape,
         DFlashTensorParallelMode tp_mode, DataType expected_dtype) {
  specs->push_back({std::move(name), std::move(shape), tp_mode, expected_dtype});
}

void Add(std::vector<DFlashWeightSpec>* specs, std::string name, std::vector<size_t> shape, DataType expected_dtype) {
  Add(specs, std::move(name), std::move(shape), DFlashTensorParallelMode::kReplicated, expected_dtype);
}

bool IsIgnored(const DFlashConfig& config, const std::string& name) {
  return std::find(config.quant_config.ignored_layers.begin(), config.quant_config.ignored_layers.end(), name) !=
         config.quant_config.ignored_layers.end();
}

void AddLinear(std::vector<DFlashWeightSpec>* specs, const DFlashConfig& config, const std::string& name,
               std::vector<size_t> shape, DFlashTensorParallelMode tp_mode = DFlashTensorParallelMode::kReplicated) {
  const bool quantized = config.is_w8a8_int8 && !IsIgnored(config, name);
  Add(specs, name, shape, tp_mode, quantized ? TYPE_INT8 : config.weight_data_type);
  if (quantized) {
    const auto scale_tp_mode = tp_mode == DFlashTensorParallelMode::kSplitOutput
                                   ? DFlashTensorParallelMode::kSplitOutput
                                   : DFlashTensorParallelMode::kReplicated;
    Add(specs, name + "_scale", {shape[0], 1}, scale_tp_mode, TYPE_FP32);
  }
}

}  // namespace

std::vector<size_t> DFlashWeightSpec::LocalShape(size_t tensor_parallel_size) const {
  auto local = shape;
  if (tensor_parallel_size <= 1 || tp_mode == DFlashTensorParallelMode::kReplicated) return local;
  const size_t axis = tp_mode == DFlashTensorParallelMode::kSplitOutput ? 0 : 1;
  if (local.size() != 2 || local[axis] % tensor_parallel_size != 0) return {};
  local[axis] /= tensor_parallel_size;
  return local;
}

std::vector<DFlashWeightSpec> BuildDFlashWeightSpecs(const DFlashConfig& config) {
  const size_t h = config.hidden_size;
  const size_t i = config.intermediate_size;
  const size_t q = config.num_attention_heads * config.head_dim;
  const size_t kv = config.num_key_value_heads * config.head_dim;
  const size_t groups = h / config.conv_group_size;
  const size_t conv_projection = 2 * config.conv_kernel_size * groups;
  const size_t context_features = config.target_layer_ids.size();

  std::vector<DFlashWeightSpec> specs;
  specs.reserve(8 + config.num_hidden_layers * (config.is_w8a8_int8 ? 23 : 16));
  AddLinear(&specs, config, "fc.weight", {h, context_features * h});
  Add(&specs, "hidden_norm.weight", {h}, config.weight_data_type);
  Add(&specs, "norm.weight", {h}, config.weight_data_type);
  AddLinear(&specs, config, "candidate_selector.hidden_projection.weight", {config.selector_rank, h});
  // Candidate IDs are global after TP top-k exchange, therefore both tables
  // must be replicated on every rank (matching the SGLang reference).
  Add(&specs, "candidate_selector.predecessor_codebook", {config.vocab_size, config.selector_rank},
      config.weight_data_type);
  Add(&specs, "candidate_selector.successor_codebook", {config.vocab_size, config.selector_rank},
      config.weight_data_type);

  for (size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
    const std::string p = fmt::format("layers.{}.", layer);
    Add(&specs, p + "input_layernorm.weight", {h}, config.weight_data_type);
    Add(&specs, p + "post_attention_layernorm.weight", {h}, config.weight_data_type);
    Add(&specs, p + "self_attn.q_norm.weight", {config.head_dim}, config.weight_data_type);
    Add(&specs, p + "self_attn.k_norm.weight", {config.head_dim}, config.weight_data_type);
    AddLinear(&specs, config, p + "self_attn.q_proj.weight", {q, h}, DFlashTensorParallelMode::kSplitOutput);
    AddLinear(&specs, config, p + "self_attn.k_proj.weight", {kv, h}, DFlashTensorParallelMode::kSplitOutput);
    AddLinear(&specs, config, p + "self_attn.v_proj.weight", {kv, h}, DFlashTensorParallelMode::kSplitOutput);
    AddLinear(&specs, config, p + "self_attn.o_proj.weight", {h, q}, DFlashTensorParallelMode::kSplitInput);
    AddLinear(&specs, config, p + "mlp.gate_proj.weight", {i, h}, DFlashTensorParallelMode::kSplitOutput);
    AddLinear(&specs, config, p + "mlp.up_proj.weight", {i, h}, DFlashTensorParallelMode::kSplitOutput);
    AddLinear(&specs, config, p + "mlp.down_proj.weight", {h, i}, DFlashTensorParallelMode::kSplitInput);
    for (const char* conv : {"attention_conv", "mlp_conv"}) {
      Add(&specs, p + conv + ".base_kernel", {2, config.conv_kernel_size, h}, config.weight_data_type);
      AddLinear(&specs, config, p + conv + ".kernel_projection.weight", {conv_projection, h});
    }
  }
  return specs;
}

Status ValidateDFlashWeightMetadata(const DFlashConfig& config, const DFlashWeightMetadataMap& metadata,
                                    size_t tensor_parallel_size) {
  if (tensor_parallel_size == 0) return Invalid("tensor_parallel_size must be positive");
  if (config.num_attention_heads % tensor_parallel_size != 0) {
    return Invalid("num_attention_heads is not divisible by tensor_parallel_size");
  }
  if (config.num_key_value_heads >= tensor_parallel_size) {
    if (config.num_key_value_heads % tensor_parallel_size != 0) {
      return Invalid("num_key_value_heads is not divisible by tensor_parallel_size");
    }
  } else if (tensor_parallel_size % config.num_key_value_heads != 0) {
    return Invalid("tensor_parallel_size is not divisible by num_key_value_heads");
  }

  for (const auto& spec : BuildDFlashWeightSpecs(config)) {
    const auto it = metadata.find(spec.name);
    if (it == metadata.end()) return Invalid("missing weight '" + spec.name + "'");
    if (it->second.shape != spec.shape) {
      return Invalid(fmt::format("weight '{}' has shape {}, expected {}", spec.name, Vector2Str(it->second.shape),
                                 Vector2Str(spec.shape)));
    }
    if (it->second.dtype != spec.expected_dtype) {
      return Invalid(fmt::format("weight '{}' has dtype {}, expected {}", spec.name, static_cast<int>(it->second.dtype),
                                 static_cast<int>(spec.expected_dtype)));
    }
    if (spec.LocalShape(tensor_parallel_size).empty()) {
      return Invalid("weight '" + spec.name + "' cannot be evenly split for tensor parallelism");
    }
  }
  return Status();
}

Status InspectDFlashCheckpoint(const DFlashConfig& config, size_t tensor_parallel_size,
                               DFlashWeightMetadataMap* metadata) {
  std::vector<std::string> files;
  STATUS_CHECK_RETURN(GetModelFileList(config.model_dir, files));
  STATUS_CHECK_RETURN(FilterModelFormatFiles(ModelFormat::PYTORCH_SAFETENSOR, files));

  DFlashWeightMetadataMap found;
  std::unordered_set<std::string> needed;
  for (const auto& spec : BuildDFlashWeightSpecs(config)) needed.insert(spec.name);

  // Keep every loader alive until validation finishes because loaded tensors
  // point into the loader's mmap region.
  std::vector<FileLoader> loaders;
  loaders.reserve(files.size());
  for (const auto& file : files) {
    auto& loader = loaders.emplace_back(file);
    std::vector<std::string> names;
    STATUS_CHECK_RETURN(loader.LoadWeightNames(ModelFormat::PYTORCH_SAFETENSOR, names));
    std::vector<std::string> selected;
    for (const auto& name : names) {
      if (needed.count(name)) selected.push_back(name);
    }
    std::unordered_map<std::string, Tensor> tensors;
    STATUS_CHECK_RETURN(loader.LoadModelWeights(ModelFormat::PYTORCH_SAFETENSOR, selected, tensors));
    for (const auto& [name, tensor] : tensors) {
      if (!found.emplace(name, DFlashWeightMetadata{tensor.dtype, tensor.shape}).second) {
        return Invalid("duplicate weight '" + name + "'");
      }
    }
  }

  STATUS_CHECK_RETURN(ValidateDFlashWeightMetadata(config, found, tensor_parallel_size));
  if (metadata != nullptr) *metadata = std::move(found);
  return Status();
}

}  // namespace ksana_llm
