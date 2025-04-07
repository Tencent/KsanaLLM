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

inline void CopyVectorToHostTensor(Tensor host_tensor, DataType dtype, std::vector<float>& values) {
  KLLM_CHECK(host_tensor.GetElementNumber() == values.size());
  for (size_t idx = 0; idx < host_tensor.GetElementNumber(); idx++) {
    float val = values[idx];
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

// Custom random number generator that doesn't use std library's random functions
class CustomRandomGenerator {
 public:
  // Constructor with seed
  explicit CustomRandomGenerator(uint32_t seed = 42) : state_(seed) {}

  // Generate a uniform random number in [0, 1)
  float Uniform() {
    // Linear Congruential Generator parameters
    // Using parameters from Numerical Recipes
    const uint64_t a = 1664525;
    const uint64_t c = 1013904223;
    const uint64_t m = 0xFFFFFFFF;  // 2^32

    // Update state
    state_ = (a * state_ + c) & m;

    // Convert to float in [0, 1)
    return static_cast<float>(state_) / static_cast<float>(m + 1);
  }

  // Generate a normal distributed random number using Box-Muller transform
  float Normal(float mean = 0.0f, float stddev = 0.02f) {
    // Box-Muller transform requires two uniform random numbers
    float u1, u2;

    // Ensure u1 is not exactly 0
    do {
      u1 = Uniform();
    } while (u1 <= 0.0f);

    u2 = Uniform();

    // Box-Muller transform (using 3.14159265358979323846 as π)
    float z0 = std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * 3.14159265358979323846f * u2);

    // Scale and shift to get desired mean and standard deviation
    return mean + z0 * stddev;
  }

  // Fill a vector with normal distributed random numbers
  void FillNormal(std::vector<float>& values, size_t size, float mean = 0.0f, float stddev = 0.02f) {
    values.resize(size);
    for (size_t i = 0; i < size; ++i) {
      values[i] = Normal(mean, stddev);
    }
  }

 private:
  uint32_t state_;  // Random number generator state
};

class FakeWeightValueInitializer {
 public:
  FakeWeightValueInitializer() {}
  ~FakeWeightValueInitializer() = default;
  virtual void InitValues(const std::string& weight_name, int rank, Tensor& weight) {
    // Set to none zero values
    Memset(weight.GetPtr<void>(), 1, weight.GetTotalBytes());
  }
};

class DefaultWeightValueInitializer : public FakeWeightValueInitializer {
 public:
  DefaultWeightValueInitializer() : rng(42) {}
  ~DefaultWeightValueInitializer() = default;
  void InitValues(const std::string& weight_name, int rank, Tensor& weight) override {
    SetDevice(rank);
    std::vector<float> fp32_values;
    InitVector(weight_name, weight.GetElementNumber(), fp32_values);
    Tensor host_weight;
    CreateTensor(host_weight, weight.shape, weight.dtype, rank, MEMORY_HOST);
    CopyVectorToHostTensor(host_weight, host_weight.dtype, fp32_values);
    Memcpy(weight.GetPtr<void>(), host_weight.GetPtr<void>(), weight.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  }

 private:
  void InitVector(const std::string& weight_name, size_t len, std::vector<float>& values) {
    values.resize(len);

    // When weight_name contains "layernorm.weight", all values should be 1
    if (weight_name.find("layernorm.weight") != std::string::npos) {
      std::fill(values.begin(), values.end(), 1.0f);
      return;
    }
    // When weight_name contains ".bias", all values should be 0

    if (weight_name.find(".bias") != std::string::npos) {
      rng.FillNormal(values, len, 0.0f, 0.002f);
      return;
    }
    // For all other cases, values should follow a normal distribution with standard deviation 0.02
    rng.FillNormal(values, len, 0.0f, 0.02f);
  }

 private:
  CustomRandomGenerator rng;
};

class FakeWeight : public BaseWeight {
 public:
  FakeWeight(std::shared_ptr<Context> context, int rank, FakeWeightValueInitializer* value_initializer = nullptr)
      : context_(context), rank_(rank), value_initializer_(value_initializer) {}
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
    Tensor weight;
    CreateTensor(weight, shape, dtype, rank_, memory_device);
    if (value_initializer_) {
      value_initializer_->InitValues(weight_name, rank_, weight);
    } else {
      non_zero_intializer_.InitValues(weight_name, rank_, weight);
    }
    weights_map_[weight_name] = weight;
    return true;
  }

 public:
  std::shared_ptr<Context> context_;
  int rank_;

  std::map<std::string, Tensor> weights_map_;

  FakeWeightValueInitializer* value_initializer_;
  FakeWeightValueInitializer non_zero_intializer_;
};

class FakeSimpleDecoderWeight : public FakeWeight {
 public:
  FakeSimpleDecoderWeight(const ModelConfig& model_config, std::shared_ptr<Context> context, int rank,
                          bool add_qkv_bias, FakeWeightValueInitializer* value_initializer = nullptr)
      : FakeWeight(context, rank, value_initializer), add_qkv_bias_(add_qkv_bias) {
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
    if (add_qkv_bias_) {
      CreateWeight(layer_prefix + ".self_attn.query_key_value.bias", {1, head_dim * total_head_num}, dtype, location);
    }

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

 private:
  bool add_qkv_bias_;
};

}  // namespace ksana_llm
