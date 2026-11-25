/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "models/base/base_model_weight_loader.h"
#include "models/base/common_model_weight_loader.h"
#include "models/weight_method/weight_method.h"

namespace ksana_llm {

// INT8 matrices/experts use one FP32 scale per output channel, independent of the backend layout.
bool HasValidQwenInt8ChannelScales(const Tensor& weight, const Tensor& scales);

// BF16/FP16 位级转换：loader shift 还原与测试造数共用（模块内私有工具）。
inline float Bf16BitsToFloat(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t FloatToBf16Bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);  // NaN
  }
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float Fp16BitsToFloat(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t f_bits;
  if (exp == 0) {
    if (mant == 0) {
      f_bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3ffu;
      f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    f_bits = sign | 0x7f800000u | (mant << 13);
  } else {
    f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &f_bits, sizeof(f));
  return f;
}

inline uint16_t FloatToFp16Bits(float f) {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = x & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t result_mant = mant >> shift;
    if ((mant >> (shift - 1)) & 1u) {
      uint32_t tail_mask = (1u << (shift - 1)) - 1u;
      if ((mant & tail_mask) != 0 || (result_mant & 1u) != 0) ++result_mant;
    }
    return static_cast<uint16_t>(sign | result_mant);
  }
  if (exp >= 31) {
    if (((x >> 23) & 0xffu) == 0xffu && mant != 0)
      return static_cast<uint16_t>(sign | 0x7c00u | (mant >> 13) | ((mant >> 13) == 0 ? 1u : 0u));
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  uint32_t result_mant = mant >> 13;
  if ((mant & 0x1000u) != 0) {
    if ((mant & 0x0fffu) != 0 || (result_mant & 1u) != 0) {
      ++result_mant;
      if (result_mant == 0x400u) {
        result_mant = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
      }
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | result_mant);
}

// Norm 权重判定：input/post_attention_layernorm、FA 层 q_norm/k_norm、
// model.norm、mtp 三个 norm。
inline bool IsNormWeightName(const std::string& name) {
  return name.find(".input_layernorm.") != std::string::npos ||
         name.find(".post_attention_layernorm.") != std::string::npos || name.find("q_norm") != std::string::npos ||
         name.find("k_norm") != std::string::npos || name == "model.norm.weight" ||
         name.find("mtp.pre_fc_norm") != std::string::npos || name.find("mtp.norm") != std::string::npos;
}

// HF checkpoint 的 RMSNorm 权重存偏移量 (w-1)，加载时 host 原地 +1 还原。
inline void AddOneToRmsNormWeightInPlace(const Tensor& w) {
  const size_t numel = w.GetElementNumber();
  switch (w.dtype) {
    case DataType::TYPE_FP32: {
      float* p = w.GetPtr<float>();
      for (size_t i = 0; i < numel; ++i) p[i] += 1.0f;
      break;
    }
    case DataType::TYPE_BF16: {
      uint16_t* p = w.GetPtr<uint16_t>();
      for (size_t i = 0; i < numel; ++i) p[i] = FloatToBf16Bits(Bf16BitsToFloat(p[i]) + 1.0f);
      break;
    }
    case DataType::TYPE_FP16: {
      uint16_t* p = w.GetPtr<uint16_t>();
      for (size_t i = 0; i < numel; ++i) p[i] = FloatToFp16Bits(Fp16BitsToFloat(p[i]) + 1.0f);
      break;
    }
    default:
      KLLM_LOG_ERROR << fmt::format("AddOneToRmsNormWeightInPlace: unsupported dtype {}", w.dtype);
      break;
  }
}

// Qwen3.5/3.6 weight loader：混合布局（linear_attn.* + self_attn.*），
// 按 TP 分裂加载；跳过 visual 权重。
class Qwen35WeightLoader : public BaseModelWeightLoader {
 public:
  Qwen35WeightLoader(std::shared_ptr<BaseModelConfig> model_config, std::shared_ptr<Environment> env,
                      std::shared_ptr<Context> context);

  Status FilterWeightNames(std::vector<std::string>& weight_names) override;

  Status PreProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights) override;

  Status ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
                             std::unordered_map<std::string, Tensor>& device_model_weights,
                             std::unordered_map<std::string, Tensor>& left_host_weights) override;

  Status PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank) override;

 protected:
  // DeltaNet 专用：单个 linear_attn.* 权重按各自 TP 策略分裂。
  Status LoadLinearAttnWeight(const std::string& weight_name, const Tensor& weight_tensor,
                              std::unordered_map<std::string, Tensor>& device_model_weights, int dev_rank);

  // 去掉 language_model. 前缀 / mtp.layers.0.* 重映射，供 ProcessModelWeights 使用。
  std::string StripLanguageModelPrefix(const std::string& key);
  std::string RemapMtpLayers(const std::string& key);

  // ProcessModelWeights 公共分支（linear_attn/FA/norm/embed/lm_head/mtp），处理过返回 true。
  Status ProcessCommonWeights(const std::string& canonical_name, const Tensor& host_weight_tensor, int dev_rank,
                              std::unordered_map<std::string, Tensor>& device_model_weights);

  // norm 权重拷贝 +1 后上卡：host 权重可能是 safetensors 只读 mmap 视图，不能原地写；
  // clone 保留在 shifted_host_tensors_（异步上卡期间保活）。
  Status LoadShiftedNormWeight(const std::string& canonical_name, const Tensor& host_weight_tensor, int dev_rank,
                               std::unordered_map<std::string, Tensor>& device_model_weights);

  // A_log/dt_bias 强制 FP32（cubin 用 fp32 读取，BF16 升位无损）；其余转 weight_data_type。
  Status CastGdnFp32ParamsAndTargetDtype(std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank,
                                         DataType target_dtype);

  // 所有权重入 map 后，把 FP8 权重绑定到各自 FP32 block scale。
  Status BindFp8WeightScales(std::unordered_map<std::string, Tensor>& weights);
  bool IsW8A8() const;
  Status BindGdnInt8WeightScales(std::unordered_map<std::string, Tensor>& weights);
  Status MergeInt8Projections(std::unordered_map<std::string, Tensor>& weights, const std::string& first,
                              const std::string& second, const std::string& merged, int dev_rank);

  // HF 名为 q_norm/k_norm，MHA 查 query_layernorm/key_layernorm，注册别名。
  bool RegisterFaLayerNormAlias(const std::string& canonical_name,
                                std::unordered_map<std::string, Tensor>& device_model_weights);

  // q_proj 解交织为 q_part/gate_part，与 k/v 融合为 query_key_value 并转置。
  Status PostProcessFaLayer(std::unordered_map<std::string, Tensor>& dev_weights_map, int layer_idx, int dev_rank);

  // shared_expert gate_proj+up_proj 合并为 gate_up_proj（gate 在前，对齐 SiluMul）。
  Status PostProcessSharedExpert(std::unordered_map<std::string, Tensor>& dev_weights_map, int layer_idx,
                                 int dev_rank);

  // in_proj_b+a 合并为 in_proj_ba（dim0 vstack，b 在前，单 GEMM 输出按 token 交织 [b|a]）；
  // 存在时 FP8 weight_scale_inv 一并合并。
  Status PostProcessInProjBA(std::unordered_map<std::string, Tensor>& dev_weights_map, int layer_idx, int dev_rank);

  // in_proj_qkv + in_proj_z 合并为 in_proj_qkvz（dim0 vstack，顺序 qkv|z）。
  // **故意不含 ba**：qkvzba 三合一实测精度异常（见 .cpp 里的说明）。默认路径（昆仑），
  // 与 enable_gdn_int8 可共存（INT8 是 per-channel scale）。
  // *merged 置 false = 该层没有 in_proj_qkv / in_proj_z（可预期，checkpoint 差异）；
  // 返回非 OK = 真的合并失败，调用方必须上抛，不能当成"跳过"。
  Status PostProcessInProjQkvz(std::unordered_map<std::string, Tensor>& dev_weights_map, int layer_idx, int dev_rank,
                               bool* merged);

  PipelineConfig pipeline_config_;
  RuntimeConfig runtime_config_;
  std::shared_ptr<CommonModelWeightLoader> common_weight_loader_;
  std::shared_ptr<WeightMethod> weight_method_;

  size_t tp_;
  size_t attn_tp_;  // attention tensor parallel size（= tp / attn_dp；FA/GDN head 切分随它）

  // norm (1+w) 还原的 host clone 保活区：host 权重可能是 safetensors 只读 mmap 视图，
  // 不能原地 +1；clone 经 MoveToDevice 异步上卡，须活到 LoadWeight 的 StreamSynchronize。
  std::vector<Tensor> shifted_host_tensors_;
};

}  // namespace ksana_llm
