/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "ksana_llm/models/base/base_model.h"
#include "ksana_llm/utils/device_types.h"

#ifdef ENABLE_CUDA
#  include "csrc/utils/nvidia/cuda_utils.h"
#endif

#include <iostream>
#include <random>
#include <type_traits>

namespace ksana_llm {

class FakeWeight : public BaseWeight {
 public:
  FakeWeight(std::shared_ptr<Context> context, int rank) : context_(context), rank_(rank) {}
  ~FakeWeight() {
    for (auto& [key, weight] : weights_map_) {
      DestroyTensor(weight, rank_);
    }
  }

  Tensor GetModelWeights(const std::string& weight_name) override {
    if (!weights_map_.count(weight_name)) {
      KLLM_LOG_WARNING << fmt::format("weight name {} not in weights map", weight_name);
      return Tensor();
    }
    return weights_map_[weight_name];
  }

  Status LoadWeightsFromFile(std::shared_ptr<BaseFileTensorLoader>& weights_loader,
                             std::vector<std::string>& weight_name_list, std::vector<std::string>& custom_name_list) {
    return Status();
  }

  void ProcessWeights() {}

  void SetEmbeddingsConfig() {}

 public:
  bool CreateWeight(const std::string& weight_name, const std::vector<size_t> shape, const DataType dtype,
                    const MemoryDevice memory_device) {
    KLLM_CHECK_WITH_INFO(!weights_map_.count(weight_name),
                         fmt::format("weight name {} is in weights map already", weight_name));
    Tensor host_weight;

    // All values is regular.
    // val = fmodf(idx * step, (max_val - min_val)) + min_val;
    float max_val = 1.0f;
    float min_val = -1.0f;
    float step = 0.000001f;

    if (memory_device == MEMORY_HOST) {
      CreateTensor(host_weight, shape, dtype, rank_, MEMORY_HOST);
      InitHostTensor(host_weight, dtype, max_val, min_val, step);
      weights_map_[weight_name] = host_weight;
    } else {
      Tensor device_weight;
      CreateTensor(device_weight, shape, dtype, rank_, memory_device);

#ifdef ENABLE_CUDA
      InitCudaTensor(device_weight, dtype, max_val, min_val, step);
#else
      // For ACL and zixiao, memset buffer for better speed.
      // CAUTION: result related to value check will different from CUDA
      Memset(device_weight.GetPtr<void>(), 1, device_weight.GetTotalBytes());
#endif
      weights_map_[weight_name] = device_weight;
    }
    return true;
  }

 private:
  void InitHostTensor(Tensor host_tensor, DataType dtype, const float max_val, const float min_val, const float step) {
    for (size_t idx = 0; idx < host_tensor.GetElementNumber(); idx++) {
      float val = fmodf(idx * step, (max_val - min_val)) + min_val;
      switch (dtype) {
        case DataType::TYPE_FP32: {
          float* arr = host_tensor.GetPtr<float>();
          arr[idx] = val;
          break;
        }
        case DataType::TYPE_FP16: {
          float16* arr = host_tensor.GetPtr<float16>();
#ifdef ENABLE_ACL
          arr[idx] = aclFloatToFloat16(val);
#else
          arr[idx] = __float2half(val);
#endif
          break;
        }
#ifdef ENABLE_BFLOAT16
        case DataType::TYPE_BF16: {
          bfloat16* arr = host_tensor.GetPtr<bfloat16>();
          arr[idx] = (bfloat16)val;
          break;
        }
#endif
        default:
          assert(false);
      }
    }
  }

#ifdef ENABLE_CUDA
  void InitCudaTensor(Tensor cuda_tensor, DataType dtype, const float max_val, const float min_val, const float step) {
    switch (dtype) {
      case DataType::TYPE_FP32: {
        llm_kernels::utils::ResetGPUBufferWithStep(cuda_tensor.GetPtr<float>(), cuda_tensor.GetElementNumber(), max_val,
                                                   min_val, step);
        break;
      }
      case DataType::TYPE_FP16: {
        llm_kernels::utils::ResetGPUBufferWithStep(cuda_tensor.GetPtr<float16>(), cuda_tensor.GetElementNumber(),
                                                   max_val, min_val, step);
        break;
      }
#  ifdef ENABLE_BFLOAT16
      case DataType::TYPE_BF16: {
        llm_kernels::utils::ResetGPUBufferWithStep(cuda_tensor.GetPtr<bfloat16>(), cuda_tensor.GetElementNumber(),
                                                   max_val, min_val, step);
        break;
      }
#  endif
      default:
        assert(false);
    }
  }
#endif

 public:
  std::shared_ptr<Context> context_;
  int rank_;

  std::map<std::string, Tensor> weights_map_;
};

class FakeLlamaWeight : public FakeWeight {
 public:
  FakeLlamaWeight(const ModelConfig& model_config, std::shared_ptr<Context> context, int rank)
      : FakeWeight(context, rank) {
    DataType dtype = model_config.weight_data_type;
    KLLM_CHECK_WITH_INFO(model_config.tensor_para_size == 1,
                         fmt::format("only tensor_para_size == 1 supported, given {}", model_config.tensor_para_size));
    // embedding
    CreateWeight("model.embed_tokens.weight", {model_config.vocab_size, model_config.hidden_units}, dtype,
                 MEMORY_DEVICE);
    // lm_head_proj_
    CreateWeight("lm_head.weight", {model_config.hidden_units, model_config.vocab_size}, dtype, MEMORY_DEVICE);
    // norm
    CreateWeight("model.norm.weight", {model_config.hidden_units}, dtype, MEMORY_DEVICE);

    for (uint32_t layer_idx = 0; layer_idx < model_config.num_layer; layer_idx++) {
      InitOneLayer(layer_idx, dtype, (size_t)model_config.hidden_units, (size_t)model_config.head_num,
                   (size_t)model_config.inter_size);
    }
  }

 private:
  void InitOneLayer(int layer_idx, DataType dtype, size_t hidden_size, size_t total_head_num, size_t intermedia_size) {
    size_t head_dim = hidden_size / total_head_num;

    std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
    MemoryDevice location = MEMORY_DEVICE;
    // attn_qkv_proj_
    CreateWeight(layer_prefix + ".self_attn.query_key_value.weight", {hidden_size, head_dim * total_head_num}, dtype,
                 location);
    // attn_o_proj_
    CreateWeight(layer_prefix + ".self_attn.o_proj.weight", {head_dim * total_head_num, hidden_size}, dtype, location);
    // mlp_gate_proj_
    CreateWeight(layer_prefix + ".mlp.gate_proj.weight", {hidden_size, intermedia_size}, dtype, location);
    // mlp_up_proj_
    CreateWeight(layer_prefix + ".mlp.up_proj.weight", {hidden_size, intermedia_size}, dtype, location);
    // mlp_down_proj_
    CreateWeight(layer_prefix + ".mlp.down_proj.weight", {intermedia_size, hidden_size}, dtype, location);
    // input_layernorm
    CreateWeight(layer_prefix + ".input_layernorm.weight", {hidden_size}, dtype, location);
    // post_attention_layernorm
    CreateWeight(layer_prefix + ".post_attention_layernorm.weight", {hidden_size}, dtype, location);
  }
};

}  // namespace ksana_llm
