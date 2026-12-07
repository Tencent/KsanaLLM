/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_weight_loader.h"

#include <fmt/format.h>

#include <unordered_map>
#include <unordered_set>

#include "device/device_utils.h"
#include "model_loader/file_loader/model_file_loader.h"
#include "model_loader/model_loader_utils.h"
#include "models/base/common_model_weight_loader.h"
#include "models/base/model_format.h"
#include "runtime/speculative/dflash/dflash_weight_contract.h"
#include "utils/memory_utils.h"
#include "utils/ret_code.h"

namespace ksana_llm {
namespace {

bool IsLinearWeight(const std::string& name) {
  if (name == "fc.weight" || name == "candidate_selector.hidden_projection.weight") return true;
  return name.find(".self_attn.q_proj.weight") != std::string::npos ||
         name.find(".self_attn.k_proj.weight") != std::string::npos ||
         name.find(".self_attn.v_proj.weight") != std::string::npos ||
         name.find(".self_attn.o_proj.weight") != std::string::npos ||
         name.find(".mlp.gate_proj.weight") != std::string::npos ||
         name.find(".mlp.up_proj.weight") != std::string::npos ||
         name.find(".mlp.down_proj.weight") != std::string::npos ||
         name.find(".kernel_projection.weight") != std::string::npos;
}

bool IsFusedSourceWeight(const std::string& name) {
  return name.find(".self_attn.q_proj.weight") != std::string::npos ||
         name.find(".self_attn.k_proj.weight") != std::string::npos ||
         name.find(".self_attn.v_proj.weight") != std::string::npos ||
         name.find(".mlp.gate_proj.weight") != std::string::npos ||
         name.find(".mlp.up_proj.weight") != std::string::npos;
}

Status PostProcessLinearWeights(const DFlashConfig& config, int tensor_parallel_rank,
                                CommonModelWeightLoader* common_loader, DFlashWeight* weights, Stream& memory_stream) {
  // MatMulBaseLayer expects dense linear weights in [K,N] on DCU/CUDA.
  // Source matrices merged below remain in checkpoint [N,K] layout. Avoid
  // transposing them only to discard them after fusion.
  for (const auto& spec : BuildDFlashWeightSpecs(config)) {
    if (spec.expected_dtype == TYPE_FP32 || !IsLinearWeight(spec.name) || IsFusedSourceWeight(spec.name)) continue;
    Tensor* tensor = weights->GetMutableModelWeights(spec.name);
    if (tensor == nullptr) return Status(RET_MODEL_INVALID, "Missing DFlash2 linear weight: " + spec.name);
    // Dense BF16 matmul consumes [K,N], whereas the DCU W8A8 hipBLASLt layer
    // deliberately keeps checkpoint [N,K] layout.
    if (tensor->dtype != TYPE_INT8) {
      STATUS_CHECK_RETURN(common_loader->Permute2D(*tensor, tensor_parallel_rank));
    }
  }

  Tensor stacked_context_kv;
  Tensor stacked_context_kv_scale;
  Tensor stacked_context_k_norm;

  // Fuse, transpose, and release one layer at a time. Context KV is copied
  // directly into its final cross-layer [K, layers * (K|V)] matrix so we never
  // retain six per-layer KV projections plus the stacked replacement.
  for (size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
    const std::string source = fmt::format("layers.{}.self_attn.", layer);
    const Tensor q = weights->GetModelWeights(source + "q_proj.weight");
    const Tensor k = weights->GetModelWeights(source + "k_proj.weight");
    const Tensor v = weights->GetModelWeights(source + "v_proj.weight");
    const std::string model = fmt::format("model.layers.{}.self_attn.", layer);

    Tensor fused_qkv;
    STATUS_CHECK_RETURN(common_loader->Concat({q, k, v}, fused_qkv, tensor_parallel_rank, 0));
    STATUS_CHECK_RETURN(weights->Insert(model + "query_key_value.weight", std::move(fused_qkv)));
    Tensor* qkv_weight = weights->GetMutableModelWeights(model + "query_key_value.weight");
    if (qkv_weight->dtype != TYPE_INT8) {
      STATUS_CHECK_RETURN(common_loader->Permute2D(*qkv_weight, tensor_parallel_rank));
    }

    Tensor fused_qkv_scale;
    Tensor fused_kv_scale;
    if (config.is_w8a8_int8) {
      const Tensor q_scale = weights->GetModelWeights(source + "q_proj.weight_scale");
      const Tensor k_scale = weights->GetModelWeights(source + "k_proj.weight_scale");
      const Tensor v_scale = weights->GetModelWeights(source + "v_proj.weight_scale");
      STATUS_CHECK_RETURN(common_loader->Concat({q_scale, k_scale, v_scale}, fused_qkv_scale, tensor_parallel_rank, 0));
      STATUS_CHECK_RETURN(weights->Insert(model + "query_key_value.weight_scale", std::move(fused_qkv_scale)));
      STATUS_CHECK_RETURN(common_loader->Concat({k_scale, v_scale}, fused_kv_scale, tensor_parallel_rank, 0));
    }

    Tensor fused_kv;
    STATUS_CHECK_RETURN(common_loader->Concat({k, v}, fused_kv, tensor_parallel_rank, 0));
    if (fused_kv.dtype != TYPE_INT8) {
      STATUS_CHECK_RETURN(common_loader->Permute2D(fused_kv, tensor_parallel_rank));
    }
    if (fused_kv.shape.size() != 2) {
      return Status(RET_MODEL_INVALID, "DFlash2 fused context KV weight must be two-dimensional");
    }
    const size_t hidden_size = config.is_w8a8_int8 ? fused_kv.shape[1] : fused_kv.shape[0];
    const size_t layer_width = config.is_w8a8_int8 ? fused_kv.shape[0] : fused_kv.shape[1];
    const Tensor k_norm = weights->GetModelWeights(source + "k_norm.weight");
    if (k_norm.shape.size() != 1) {
      return Status(RET_MODEL_INVALID, "DFlash2 context K norm weight must be one-dimensional");
    }
    if (layer == 0) {
      const std::vector<size_t> stacked_shape =
          config.is_w8a8_int8 ? std::vector<size_t>{config.num_hidden_layers * layer_width, hidden_size}
                              : std::vector<size_t>{hidden_size, config.num_hidden_layers * layer_width};
      stacked_context_kv = Tensor(MemoryLocation::LOCATION_DEVICE, fused_kv.dtype, stacked_shape);
      if (config.is_w8a8_int8) {
        stacked_context_kv_scale =
            Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {config.num_hidden_layers * layer_width, 1});
      }
      stacked_context_k_norm =
          Tensor(MemoryLocation::LOCATION_DEVICE, k_norm.dtype, {config.num_hidden_layers, k_norm.shape[0]});
    } else if ((!config.is_w8a8_int8 && (stacked_context_kv.shape[0] != hidden_size ||
                                         stacked_context_kv.shape[1] != config.num_hidden_layers * layer_width)) ||
               (config.is_w8a8_int8 && (stacked_context_kv.shape[0] != config.num_hidden_layers * layer_width ||
                                        stacked_context_kv.shape[1] != hidden_size)) ||
               stacked_context_k_norm.shape[1] != k_norm.shape[0]) {
      return Status(RET_MODEL_INVALID, "DFlash2 context KV geometry differs across draft layers");
    }
    const size_t type_size = GetTypeSize(fused_kv.dtype);
    if (config.is_w8a8_int8) {
      MemcpyAsync(stacked_context_kv.GetPtr<uint8_t>() + layer * layer_width * hidden_size * type_size,
                  fused_kv.GetPtr<void>(), fused_kv.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, memory_stream);
      MemcpyAsync(stacked_context_kv_scale.GetPtr<float>() + layer * layer_width, fused_kv_scale.GetPtr<void>(),
                  fused_kv_scale.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, memory_stream);
    } else {
      Memcpy2DAsync(stacked_context_kv.GetPtr<uint8_t>() + layer * layer_width * type_size,
                    stacked_context_kv.shape[1] * type_size, fused_kv.GetPtr<void>(), layer_width * type_size,
                    layer_width * type_size, hidden_size, MEMCPY_DEVICE_TO_DEVICE, memory_stream);
    }
    MemcpyAsync(stacked_context_k_norm.GetPtr<uint8_t>() + layer * k_norm.shape[0] * GetTypeSize(k_norm.dtype),
                k_norm.GetPtr<void>(), k_norm.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, memory_stream);

    const std::string mlp = fmt::format("layers.{}.mlp.", layer);
    const Tensor gate = weights->GetModelWeights(mlp + "gate_proj.weight");
    const Tensor up = weights->GetModelWeights(mlp + "up_proj.weight");
    Tensor fused_gate_up;
    STATUS_CHECK_RETURN(common_loader->Concat({gate, up}, fused_gate_up, tensor_parallel_rank, 0));
    STATUS_CHECK_RETURN(weights->Insert(mlp + "gate_up_proj.weight", std::move(fused_gate_up)));
    Tensor* gate_up_weight = weights->GetMutableModelWeights(fmt::format("layers.{}.mlp.gate_up_proj.weight", layer));
    if (gate_up_weight->dtype != TYPE_INT8) {
      STATUS_CHECK_RETURN(common_loader->Permute2D(*gate_up_weight, tensor_parallel_rank));
    }

    if (config.is_w8a8_int8) {
      Tensor fused_gate_up_scale;
      STATUS_CHECK_RETURN(common_loader->Concat({weights->GetModelWeights(mlp + "gate_proj.weight_scale"),
                                                 weights->GetModelWeights(mlp + "up_proj.weight_scale")},
                                                fused_gate_up_scale, tensor_parallel_rank, 0));
      STATUS_CHECK_RETURN(weights->Insert(mlp + "gate_up_proj.weight_scale", std::move(fused_gate_up_scale)));
    }

    STATUS_CHECK_RETURN(weights->Insert(model + "o_proj.weight", weights->GetModelWeights(source + "o_proj.weight")));
    if (config.is_w8a8_int8) {
      STATUS_CHECK_RETURN(
          weights->Insert(model + "o_proj.weight_scale", weights->GetModelWeights(source + "o_proj.weight_scale")));
    }
    STATUS_CHECK_RETURN(
        weights->Insert(model + "query_layernorm.weight", weights->GetModelWeights(source + "q_norm.weight")));
    STATUS_CHECK_RETURN(
        weights->Insert(model + "key_layernorm.weight", weights->GetModelWeights(source + "k_norm.weight")));

    // Concat and permute are asynchronous. Keep source matrices alive until
    // all three fused replacements for this layer are complete.
    StreamSynchronize(memory_stream);
    weights->Erase(source + "q_proj.weight");
    weights->Erase(source + "k_proj.weight");
    weights->Erase(source + "v_proj.weight");
    weights->Erase(mlp + "gate_proj.weight");
    weights->Erase(mlp + "up_proj.weight");
    if (config.is_w8a8_int8) {
      weights->Erase(source + "q_proj.weight_scale");
      weights->Erase(source + "k_proj.weight_scale");
      weights->Erase(source + "v_proj.weight_scale");
      weights->Erase(mlp + "gate_proj.weight_scale");
      weights->Erase(mlp + "up_proj.weight_scale");
    }
  }
  STATUS_CHECK_RETURN(weights->Insert("context_kv_proj.weight", std::move(stacked_context_kv)));
  if (config.is_w8a8_int8) {
    STATUS_CHECK_RETURN(weights->Insert("context_kv_proj.weight_scale", std::move(stacked_context_kv_scale)));
  }
  STATUS_CHECK_RETURN(weights->Insert("context_k_norm.weight", std::move(stacked_context_k_norm)));

  if (config.is_w8a8_int8) {
    auto bind_scale = [&](const std::string& weight_name) -> Status {
      Tensor* weight = weights->GetMutableModelWeights(weight_name);
      Tensor* scale = weights->GetMutableModelWeights(weight_name + "_scale");
      if (weight == nullptr || scale == nullptr || weight->dtype != TYPE_INT8 || scale->dtype != TYPE_FP32 ||
          weight->shape.size() != 2 || scale->shape != std::vector<size_t>{weight->shape[0], 1}) {
        return Status(RET_MODEL_INVALID, "Invalid DFlash2 W8A8 weight/scale binding: " + weight_name);
      }
      weight->weight_scales = scale;
      return Status();
    };
    STATUS_CHECK_RETURN(bind_scale("context_kv_proj.weight"));
    for (size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
      STATUS_CHECK_RETURN(bind_scale(fmt::format("model.layers.{}.self_attn.query_key_value.weight", layer)));
      STATUS_CHECK_RETURN(bind_scale(fmt::format("model.layers.{}.self_attn.o_proj.weight", layer)));
      STATUS_CHECK_RETURN(bind_scale(fmt::format("layers.{}.mlp.gate_up_proj.weight", layer)));
      STATUS_CHECK_RETURN(bind_scale(fmt::format("layers.{}.mlp.down_proj.weight", layer)));
    }
  }
  return Status();
}

}  // namespace

DFlashWeightLoader::DFlashWeightLoader(std::shared_ptr<Environment> env, std::shared_ptr<Context> context)
    : env_(std::move(env)), context_(std::move(context)) {}

Status DFlashWeightLoader::Load(const DFlashConfig& config, std::shared_ptr<DFlashWeight>* device_weight) {
  if (device_weight == nullptr) return Status(RET_INVALID_ARGUMENT, "DFlash2 device weight output is null");
  if (context_ == nullptr || context_->device == nullptr || context_->global == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "DFlash2 weight loader context is incomplete");
  }
  const size_t tp_size = context_->global->GetTensorParallelSize();
  STATUS_CHECK_RETURN(InspectDFlashCheckpoint(config, tp_size));

  const int device_id = context_->device->GetDeviceId();
  SetDevice(device_id);
  auto result = std::make_shared<DFlashWeight>();
  // The helper only dereferences model_config for model-specific transforms;
  // DFlash uses its generic split/copy methods exclusively.
  auto common_loader = std::make_unique<CommonModelWeightLoader>(nullptr, env_, context_);

  std::unordered_map<std::string, DFlashWeightSpec> specs;
  for (auto spec : BuildDFlashWeightSpecs(config)) specs.emplace(spec.name, std::move(spec));

  std::vector<std::string> files;
  STATUS_CHECK_RETURN(GetModelFileList(config.model_dir, files));
  STATUS_CHECK_RETURN(FilterModelFormatFiles(ModelFormat::PYTORCH_SAFETENSOR, files));

  // Keep mmap owners alive until all asynchronous H2D copies are complete.
  std::vector<FileLoader> loaders;
  loaders.reserve(files.size());
  for (const auto& file : files) {
    auto& loader = loaders.emplace_back(file);
    std::vector<std::string> names;
    STATUS_CHECK_RETURN(loader.LoadWeightNames(ModelFormat::PYTORCH_SAFETENSOR, names));
    std::vector<std::string> selected;
    for (const auto& name : names) {
      if (specs.count(name)) selected.push_back(name);
    }
    std::unordered_map<std::string, Tensor> host_weights;
    STATUS_CHECK_RETURN(loader.LoadModelWeights(ModelFormat::PYTORCH_SAFETENSOR, selected, host_weights));
    for (const auto& [name, host_tensor] : host_weights) {
      const auto& spec = specs.at(name);
      Tensor local_tensor;
      switch (spec.tp_mode) {
        case DFlashTensorParallelMode::kReplicated:
          local_tensor = common_loader->MoveToDevice(host_tensor, device_id);
          break;
        case DFlashTensorParallelMode::kSplitOutput:
          local_tensor =
              common_loader->TensorParallelSplit(host_tensor, device_id, tp_size, TensorParallelMode::RowPara);
          break;
        case DFlashTensorParallelMode::kSplitInput:
          local_tensor =
              common_loader->TensorParallelSplit(host_tensor, device_id, tp_size, TensorParallelMode::ColPara);
          break;
      }
      STATUS_CHECK_RETURN(result->Insert(name, std::move(local_tensor)));
    }
  }
  StreamSynchronize(context_->device->GetMemoryManageStream());
  if (result->Size() != specs.size()) {
    return Status(RET_MODEL_INVALID, "DFlash2 device weight count changed after checkpoint validation");
  }
  auto& memory_stream = context_->device->GetMemoryManageStream();
  STATUS_CHECK_RETURN(
      PostProcessLinearWeights(config, device_id % tp_size, common_loader.get(), result.get(), memory_stream));
  StreamSynchronize(memory_stream);
  *device_weight = std::move(result);
  return Status();
}

}  // namespace ksana_llm
