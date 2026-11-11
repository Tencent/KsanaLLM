/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <regex>
#include <string>

#include "device/device_types.h"
#include "kernels/trans_layout.h"
#include "model_loader/model_loader_utils.h"
#include "models/base/model_arch.h"
#include "models/base/model_format.h"
#include "models/eagle3/eagle3_draft_config.h"
#include "models/eagle3/eagle3_draft_weight_loader.h"
#include "models/qwen/qwen_config.h"
#include "models/qwen/qwen_weight_loader.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/ret_code.h"
#include "utils/status.h"
#include "utils/string_utils.h"
#include "utils/tensor.h"

#ifdef ENABLE_CUDA
#  include "kernels/nvidia/kernel_wrapper.h"
#endif
#ifdef ENABLE_KUNLUN
// QuantizeWeightToInt8: the W side of enable_mlp_int8 / enable_lm_head_int8.
#  include "models/quant/kunlun_int8_weight_quant.h"
#endif

namespace ksana_llm {

QwenWeightLoader::QwenWeightLoader(std::shared_ptr<BaseModelConfig> model_config, std::shared_ptr<Environment> env,
                                   std::shared_ptr<Context> context)
    : BaseModelWeightLoader(model_config, env, context),
      common_weight_loader_(std::make_shared<CommonModelWeightLoader>(model_config, env, context)) {
  env->GetPipelineConfig(pipeline_config_);
  env->GetRuntimeConfig(runtime_config_);
  tp_ = runtime_config_.parallel_basic_config.tensor_parallel_size;

  // Initialize WeightMethod with QuantConfig for FP8/AWQ/GPTQ support
  std::shared_ptr<QwenConfig> qwen_config = std::dynamic_pointer_cast<QwenConfig>(model_config);
  if (qwen_config && qwen_config->quant != nullptr) {
    weight_method_ = std::make_shared<WeightMethod>(common_weight_loader_, tp_, qwen_config->quant_config);
  } else {
    weight_method_ = std::make_shared<WeightMethod>(common_weight_loader_, tp_);
  }
}

QwenWeightLoader::~QwenWeightLoader() {}

Status QwenWeightLoader::FilterWeightNames(std::vector<std::string>& weight_names) {
  std::vector<std::string> skip_list = {"self_attn.rotary_emb.inv_freq"};
  std::vector<std::string> master_only_list = {"model.embed_tokens.weight"};
  std::vector<std::string> tail_only_list = {"lm_head.weight"};

  std::shared_ptr<QwenConfig> qwen_config = std::dynamic_pointer_cast<QwenConfig>(model_config_);

  int lower_layer_idx = pipeline_config_.lower_layer_idx;
  int upper_layer_idx = pipeline_config_.upper_layer_idx;
  int lower_nextn_layer_idx = pipeline_config_.lower_nextn_layer_idx;
  int upper_nextn_layer_idx = pipeline_config_.upper_nextn_layer_idx;

  for (auto it = weight_names.begin(); it != weight_names.end();) {
    if (CheckWeightNameMatched(*it, skip_list, MatchMode::PartialMatch)) {
      weight_names.erase(it);
      continue;
    }

    // Skip some layers in distributed mode.
    if (lower_layer_idx >= 0 && upper_layer_idx >= 0) {
      int layer_idx = GetLayerIdxFromName(*it);
      if (layer_idx >= 0 && ((layer_idx < lower_layer_idx || layer_idx > upper_layer_idx) &&
                             (layer_idx < lower_nextn_layer_idx || layer_idx > upper_nextn_layer_idx))) {
        weight_names.erase(it);
        continue;
      }
    }

    if (!context_->global->IsStandalone()) {
      // Skip embedding on if it's not master mode or tail mode when tie_word_embeddings is true.
      if (context_->global->IsDistributedWorker()) {
        if (CheckWeightNameMatched(*it, master_only_list, false)) {
          if (!(qwen_config && qwen_config->tie_word_embeddings && context_->global->IsDistributedLastWorker())) {
            weight_names.erase(it);
            continue;
          }
        }
      }

      // Skip lm_head if not tail mode.
      if (!context_->global->IsDistributedLastWorker()) {
        if (CheckWeightNameMatched(*it, tail_only_list, false)) {
          weight_names.erase(it);
          continue;
        }
      }
    }
    ++it;
  }
  return Status();
}

Status QwenWeightLoader::PreProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights) {
  std::shared_ptr<QwenConfig> qwen_config = std::dynamic_pointer_cast<QwenConfig>(model_config_);

#define REGISTER_COMMON(key, weight_name)                                                        \
  weight_method_->GetRegistry()[#key][#weight_name].Add(weight_method_->GetCommonMethod().get(), \
                                                        &CommonMethod::key##_##weight_name)
#define REGISTER_AWQ(key, weight_name)                                                        \
  weight_method_->GetRegistry()[#key][#weight_name].Add(weight_method_->GetAwqMethod().get(), \
                                                        &AwqMethod::key##_##weight_name)
#define REGISTER_W4A8AWQ(key, weight_name)                                                        \
  weight_method_->GetRegistry()[#key][#weight_name].Add(weight_method_->GetW4A8AWQMethod().get(), \
                                                        &W4A8AWQMethod::key##_##weight_name)
#define REGISTER_GPTQ(key, weight_name)                                                        \
  weight_method_->GetRegistry()[#key][#weight_name].Add(weight_method_->GetGptqMethod().get(), \
                                                        &GptqMethod::key##_##weight_name)
#define REGISTER_FP8E4M3(key, weight_name)                                                        \
  weight_method_->GetRegistry()[#key][#weight_name].Add(weight_method_->GetFp8E4m3Method().get(), \
                                                        &Fp8E4m3Method::key##_##weight_name)

  if (qwen_config->quant_config.method == QUANT_AWQ) {
    REGISTER_AWQ(load, attn_q_k_v_proj);
    REGISTER_AWQ(load, attn_o_proj);
    REGISTER_AWQ(load, mlp_gate_up_proj);
    REGISTER_AWQ(load, mlp_down_proj);
    REGISTER_AWQ(process, attn_qkv_proj);
    REGISTER_AWQ(process, attn_o_proj);
    REGISTER_AWQ(process, mlp_gate_up_proj);
    REGISTER_AWQ(process, mlp_down_proj);
  } else if (qwen_config->quant_config.method == QUANT_W4A8_AWQ) {
    REGISTER_W4A8AWQ(load, attn_q_k_v_proj);
    REGISTER_W4A8AWQ(load, attn_o_proj);
    REGISTER_W4A8AWQ(load, mlp_gate_up_proj);
    REGISTER_W4A8AWQ(load, mlp_down_proj);
    REGISTER_W4A8AWQ(process, attn_qkv_proj);
    REGISTER_W4A8AWQ(process, attn_o_proj);
    REGISTER_W4A8AWQ(process, mlp_gate_up_proj);
    REGISTER_W4A8AWQ(process, mlp_down_proj);
  } else if (qwen_config->quant_config.method == QUANT_GPTQ) {
    REGISTER_GPTQ(load, attn_q_k_v_proj);
    REGISTER_GPTQ(load, attn_o_proj);
    REGISTER_GPTQ(load, mlp_gate_up_proj);
    REGISTER_GPTQ(load, mlp_down_proj);
    REGISTER_GPTQ(process, attn_qkv_proj);
    REGISTER_GPTQ(process, attn_o_proj);
    REGISTER_GPTQ(process, mlp_gate_up_proj);
    REGISTER_GPTQ(process, mlp_down_proj);
  } else if (qwen_config->quant_config.method == QUANT_FP8_E4M3 ||
             qwen_config->quant_config.method == QUANT_BLOCK_FP8_E4M3) {
    REGISTER_FP8E4M3(load, attn_q_k_v_proj);
    REGISTER_FP8E4M3(load, attn_o_proj);
    REGISTER_FP8E4M3(load, mlp_gate_up_proj);
    REGISTER_FP8E4M3(load, mlp_down_proj);
    REGISTER_FP8E4M3(process, attn_qkv_proj);
    REGISTER_FP8E4M3(process, attn_o_proj);
    REGISTER_FP8E4M3(process, mlp_gate_up_proj);
    REGISTER_FP8E4M3(process, mlp_down_proj);
  } else {
    REGISTER_COMMON(load, attn_q_k_v_proj);
    REGISTER_COMMON(load, attn_o_proj);
    REGISTER_COMMON(load, mlp_gate_up_proj);
    REGISTER_COMMON(load, mlp_down_proj);
    REGISTER_COMMON(process, attn_qkv_proj);
    REGISTER_COMMON(process, attn_o_proj);
    REGISTER_COMMON(process, mlp_gate_up_proj);
    REGISTER_COMMON(process, mlp_down_proj);
  }

  REGISTER_COMMON(load, attn_norm);
  REGISTER_COMMON(load, norm);
  REGISTER_COMMON(load, embed_tokens);
  REGISTER_COMMON(load, lm_head);

  REGISTER_COMMON(process, attn_qkv_bias);
  REGISTER_COMMON(process, lm_head);

#undef REGISTER_COMMON
#undef REGISTER_AWQ
#undef REGISTER_W4A8AWQ
#undef REGISTER_GPTQ
#undef REGISTER_FP8E4M3

  return Status();
}

Status QwenWeightLoader::ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights,
                                             int dev_rank,
                                             std::unordered_map<std::string, Tensor>& device_model_weights,
                                             std::unordered_map<std::string, Tensor>& left_host_weights) {
  auto registry = weight_method_->GetRegistry()["load"];
  auto qwen_config = std::dynamic_pointer_cast<QwenConfig>(model_config_);

  for (auto& [host_weight_name, host_weight_tensor] : host_model_weights) {
    KLLM_LOG_DEBUG << fmt::format("Dev_rank: {}, processing weight: {}, shape: {}", dev_rank, host_weight_name,
                                  Vector2Str(std::vector<size_t>(host_weight_tensor.shape)));
    // 1. attn weights
    if (CheckWeightNameMatched(host_weight_name, {".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj"},
                               MatchMode::PartialMatch)) {
      registry["attn_q_k_v_proj"].Run<Status>(device_model_weights, host_weight_name, host_weight_tensor, dev_rank);
      continue;
    }
    if (CheckWeightNameMatched(host_weight_name, {".self_attn.o_proj"}, MatchMode::PartialMatch)) {
      registry["attn_o_proj"].Run<Status>(device_model_weights, host_weight_name, host_weight_tensor, dev_rank);
      continue;
    }
    if (CheckWeightNameMatched(host_weight_name, {".self_attn.key_layernorm", ".self_attn.query_layernorm"},
                               MatchMode::PartialMatch)) {
      registry["attn_norm"].Run<Status>(device_model_weights, host_weight_name, host_weight_tensor, dev_rank);
      continue;
    }

    // 2. mlp weights
    if (CheckWeightNameMatched(host_weight_name, {".mlp.gate_proj", ".mlp.up_proj"}, MatchMode::PartialMatch)) {
      registry["mlp_gate_up_proj"].Run<Status>(device_model_weights, host_weight_name, host_weight_tensor, dev_rank);
      continue;
    }
    if (CheckWeightNameMatched(host_weight_name, {".mlp.down_proj"}, MatchMode::PartialMatch)) {
      registry["mlp_down_proj"].Run<Status>(device_model_weights, host_weight_name, host_weight_tensor, dev_rank);
      continue;
    }

    // 3. norm weights
    if (CheckWeightNameMatched(host_weight_name, {"model.norm", ".input_layernorm", ".post_attention_layernorm"},
                               MatchMode::PartialMatch)) {
      registry["norm"].Run<Status>(device_model_weights, host_weight_name, host_weight_tensor, dev_rank);
      continue;
    }

    // 4. embedding weights && lm_head weights
    if (CheckWeightNameMatched(host_weight_name, {"model.embed_tokens"}, MatchMode::PartialMatch)) {
      // Load embed_tokens if it's the master node
      if (!context_->global->IsDistributedWorker()) {
        registry["embed_tokens"].Run<Status>(device_model_weights, host_weight_name, host_weight_tensor, dev_rank);
      }
      // When tie_word_embeddings is true, standalone or tail worker needs to load lm_head as well
      if (qwen_config->tie_word_embeddings &&
          (context_->global->IsDistributedLastWorker() || context_->global->IsStandalone())) {
        const std::string lm_head_weight_name = "lm_head.weight";
        registry["lm_head"].Run<Status>(device_model_weights, lm_head_weight_name, host_weight_tensor, dev_rank);
      }
      continue;
    }

    if (CheckWeightNameMatched(host_weight_name, {"lm_head"}, MatchMode::PartialMatch)) {
      registry["lm_head"].Run<Status>(device_model_weights, host_weight_name, host_weight_tensor, dev_rank);
      continue;
    }

    // TODO(jinxcwu) 后续找到具体模型再优化这一部份
    if (CheckWeightNameMatched(host_weight_name,
                               {".self_attn.q_proj.bias", ".self_attn.k_proj.bias", ".self_attn.v_proj.bias"},
                               MatchMode::PartialMatch)) {
      const std::string query_key_value_bias_name =
          host_weight_name.substr(0, host_weight_name.find(".self_attn.")) + ".self_attn.query_key_value.bias";
      size_t host_shape0_split = DivRoundUp(host_weight_tensor.shape[0], tp_);
      if (device_model_weights.find(query_key_value_bias_name) == device_model_weights.end()) {
        Tensor query_key_value_bias =
            Tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype, {1, 3, host_shape0_split});
        device_model_weights[query_key_value_bias_name] = query_key_value_bias;
      }

      Tensor& query_key_value_bias_tensor = device_model_weights.at(query_key_value_bias_name);
      size_t host_offset = host_shape0_split * GetTypeSize(host_weight_tensor.dtype) * dev_rank;
      size_t dev_offset = 0;
      if (host_weight_name.find("q_proj.bias") != std::string::npos) {
        dev_offset = 0;
      } else if (host_weight_name.find("k_proj.bias") != std::string::npos) {
        dev_offset = host_shape0_split * GetTypeSize(host_weight_tensor.dtype);
      } else if (host_weight_name.find("v_proj.bias") != std::string::npos) {
        dev_offset = host_shape0_split * GetTypeSize(host_weight_tensor.dtype) * 2;
      }
      MemcpyAsync(static_cast<char*>(query_key_value_bias_tensor.GetPtr<void>()) + dev_offset,
                  static_cast<char*>(host_weight_tensor.GetPtr<void>()) + host_offset,
                  host_shape0_split * GetTypeSize(host_weight_tensor.dtype), MEMCPY_HOST_TO_DEVICE,
                  context_->device->GetMemoryManageStream());
      continue;
    }
  }
  return Status();
}

Status QwenWeightLoader::PostProcessModelWeights(std::unordered_map<std::string, Tensor>& dev_weights_map,
                                                 int dev_rank) {
  auto registry = weight_method_->GetRegistry()["process"];

  auto qwen_config = std::dynamic_pointer_cast<QwenConfig>(model_config_);

  // Cast weights that need to match config.torch_dtype.
  for (auto& [weight_name, dev_tensor] : dev_weights_map) {
    // Get the filter suffixes for current quantization method.
    // Skip quantization-specific weights based on the filter dictionary.
    if (qwen_config->quant != nullptr) {
      auto it = kQuantWeightSuffixFilters.find(qwen_config->quant_config.method);
      if (it != kQuantWeightSuffixFilters.end() &&
          CheckWeightNameMatched(weight_name, it->second, MatchMode::PartialMatch)) {
        continue;
      }
    }

    // Only cast FP32/FP16/BF16 weights to the target weight_data_type.
    if (!(dev_tensor.dtype == DataType::TYPE_FP16 || dev_tensor.dtype == DataType::TYPE_BF16 ||
          dev_tensor.dtype == DataType::TYPE_FP32)) {
      continue;
    }

    DataType target_dtype = qwen_config->weight_data_type;
    // NOTE: The Kunlun norm layers (LayernormLayer, AddNormLayer, and the QK-Norm paths in
    // Flash/Paged attention) now read the norm affine weights as native 16-bit (TW=T) — the
    // 16-bit-norm optimization. Norm weights are therefore stored in the 16-bit weight_data_type,
    // NOT forced to fp32. (The former ENABLE_KUNLUN fp32-forcing block here was the pre-optimization
    // workaround and has been removed; keeping it would reinterpret 16-bit-read kernels' weights.)

    if (dev_tensor.dtype == target_dtype) {
      continue;
    }

    KLLM_LOG_DEBUG << fmt::format("Dev_rank {}, cast weight {}, from {} to {}", dev_rank, weight_name, dev_tensor.dtype,
                                  target_dtype);
    STATUS_CHECK_RETURN(common_weight_loader_->CastDeviceTensorType(dev_tensor, target_dtype, dev_rank));
  }

  for (int layer_idx = pipeline_config_.lower_layer_idx; layer_idx <= pipeline_config_.upper_layer_idx; layer_idx++) {
    // 1. attn weights
    const std::string q_proj_name = fmt::format("model.layers.{}.self_attn.q_proj.", layer_idx);
    STATUS_CHECK_RETURN(registry["attn_qkv_proj"].Run<Status>(dev_weights_map, q_proj_name, dev_rank));
    registry["attn_qkv_bias"].Run<Status>(dev_weights_map, q_proj_name, dev_rank);

    const std::string o_proj_name = fmt::format("model.layers.{}.self_attn.o_proj.", layer_idx);
    registry["attn_o_proj"].Run<Status>(dev_weights_map, o_proj_name, dev_rank);

    // 2. mlp weights
    const std::string gate_proj_name = fmt::format("model.layers.{}.mlp.gate_proj.", layer_idx);
    registry["mlp_gate_up_proj"].Run<Status>(dev_weights_map, gate_proj_name, dev_rank);

    // Should process gate_proj and up_proj separately in awq quant mode
    // TODO(winminkong): int4量化合并gate_proj和up_proj同时计算
    if (qwen_config->quant_config.method == QUANT_AWQ || qwen_config->quant_config.method == QUANT_GPTQ) {
      const std::string up_proj_name = fmt::format("model.layers.{}.mlp.up_proj.", layer_idx);
      registry["mlp_gate_up_proj"].Run<Status>(dev_weights_map, up_proj_name, dev_rank);
    }

    const std::string down_proj_name = fmt::format("model.layers.{}.mlp.down_proj.", layer_idx);
    registry["mlp_down_proj"].Run<Status>(dev_weights_map, down_proj_name, dev_rank);
  }

#ifdef ENABLE_KUNLUN
  // --- 稠密 MLP 的 INT8 量化（yaml setting.global.enable_mlp_int8，默认关；昆仑专属）---
  //
  // 量化 **gate_up_proj**（[2*inter/tp, hidden]）与 **down_proj**（[hidden, inter/tp]）两个权重：
  // 它们就是稠密 MLP 的全部 GEMM。`gate_proj`/`up_proj` 已被上面循环里的
  // `process_mlp_gate_up_proj` 合并掉，所以这里只需处理 merged key。
  //
  // 位置约束：必须在上面那个逐层循环**之后** —— 合并（AutoMergeWeight）完成后才有
  // `mlp.gate_up_proj.weight`；提前量化只会拿到两个未合并的权重。
  //
  // 布局：昆仑上 MLP 权重保持 HF 的 [n, k]（`process_*` 里的 Permute2D 被 `#ifndef ENABLE_KUNLUN`
  // 跳过），正好是 KunlunInt8MatMulLayer / XpuInt8ScaledMM 要求的 `w [n, k]` + trans_b=true，
  // 所以量化前无需任何重排。
  //
  // forward 侧无需改动：MatMulLayerFactory::AutoCreateLayer 看到
  // (TYPE_INT8 且 weight_scales != nullptr) 就把该 Linear 路由到 KunlunInt8MatMulLayer，
  // 激活的 per-token 动态量化在 kernel 内做（W8A8）。
  //
  // 与 MLP 的算子融合的关系：**不冲突**。bf16/fp16 的 gate_up GEMM 会把 SwiGLU 折进 epilogue
  // （TwoLayeredFFN → MatMulLayer::SetSwigluEpilogue）；INT8 层不实现该接口（返回 false），
  // 融合自动回退成独立的 SiluMul 单 kernel（XpuRowBasedSiluMul），结果正确、只是少一次融合。
  if (runtime_config_.enable_mlp_int8) {
    const std::vector<std::string> projections = {"gate_up_proj", "down_proj"};
    int quantized = 0;
    int skipped = 0;
    for (int layer_idx = pipeline_config_.lower_layer_idx; layer_idx <= pipeline_config_.upper_layer_idx;
         ++layer_idx) {
      for (const std::string& proj : projections) {
        const std::string key = fmt::format("model.layers.{}.mlp.{}.weight", layer_idx, proj);
        auto it = dev_weights_map.find(key);
        if (it == dev_weights_map.end()) continue;
        if (it->second.dtype != DataType::TYPE_BF16 && it->second.dtype != DataType::TYPE_FP16) {
          KLLM_LOG_WARNING << fmt::format("enable_mlp_int8: skip {} (dtype {} is neither BF16 nor FP16)", key,
                                          static_cast<int>(it->second.dtype));
          ++skipped;
          continue;
        }
        STATUS_CHECK_RETURN(QuantizeWeightToInt8(context_, dev_weights_map, key));
        ++quantized;
      }
    }
    KLLM_LOG_INFO << fmt::format("Qwen PostProcess MLP int8 quant done: {} weights (skipped {})", quantized,
                                 skipped);
    // `QuantizeWeightToInt8` 对不存在的 key 是静默 no-op：权重名写错时开关看起来"生效了"，
    // 但实际什么都没做。稠密 MLP 必然有这两个权重，量化到 0 个就是 bug。
    if (quantized == 0) {
      KLLM_LOG_WARNING << "enable_mlp_int8 is ON but no MLP weight was quantized — check the weight names "
                          "(expected model.layers.*.mlp.{gate_up_proj,down_proj}.weight).";
    }
  }
#endif

  // 3. lm_head weights (skip for embedding models which have no lm_head)
  if (!model_config_->is_embedding_model) {
    const std::string lm_head_name = "lm_head.";
    registry["lm_head"].Run<Status>(dev_weights_map, lm_head_name, dev_rank);
  }

#ifdef ENABLE_KUNLUN
  // --- lm_head 的 INT8 量化（yaml setting.global.enable_lm_head_int8，默认关；昆仑专属）---
  //
  // 位置必须在 `registry["lm_head"]`（process_lm_head）**之后**：那是权重布局的最后一道工序
  // （昆仑上是 no-op），量化要读最终布局。`load_lm_head` 得到 [vocab/tp, hidden]（= `w [n, k]`），
  // 昆仑不转置，正是 KunlunInt8MatMulLayer 要求的布局。
  //
  // **与 embed_tokens 的 tie 是安全的**：`load_lm_head` 走 TensorParallelSplit /
  // LmHeadTensorParallelSplit，**新建**一个 device 张量；`QuantizeWeightToInt8` 也是新建 INT8
  // 张量后替换 map 里那一项。embed 查找（XpuEmbeddingLookup 要 bf16/fp16）读的仍是原来那份
  // 权重 buffer，不受影响。
  //
  // forward 侧无需改动：lm_head 就是一个 `Linear("lm_head.weight", ...)`（common_model.cpp），
  // 工厂按 (TYPE_INT8, weight_scales) 自动路由到 KunlunInt8MatMulLayer。
  // 注意 logits 仍是 fp32：INT8 GEMM 先写 bf16/fp16 到 hidden buffer，再由 CastLayer 转 fp32
  // （与 MLP 的 INT8 路径相同），所以这里不会碰到 "xblas 没有 fp32 INT8 GEMM" 的限制。
  if (runtime_config_.enable_lm_head_int8 && !model_config_->is_embedding_model) {
    // `process_lm_head` 上面已经对这个 key 做过 at()（CommonMethod::process_lm_head 无条件取
    // `lm_head.weight`），所以"缺 key"的分支到不了这里 —— 直接用 at()，不再做一次无效的判空。
    const std::string key = "lm_head.weight";
    const DataType lm_head_dtype = dev_weights_map.at(key).dtype;
    if (lm_head_dtype != DataType::TYPE_BF16 && lm_head_dtype != DataType::TYPE_FP16) {
      KLLM_LOG_WARNING << fmt::format("enable_lm_head_int8: skip {} (dtype {} is neither BF16 nor FP16)", key,
                                      static_cast<int>(lm_head_dtype));
    } else {
      STATUS_CHECK_RETURN(QuantizeWeightToInt8(context_, dev_weights_map, key));
      KLLM_LOG_INFO << fmt::format("Qwen PostProcess lm_head int8 quant done: [{}]",
                                   Vector2Str(std::vector<size_t>(dev_weights_map[key].shape)));
    }
  }
#endif

  // 4. EAGLE3 draft weights. They live in <model_dir>/draft_model and are published under the
  // eagle3.* namespace so they cannot collide with the target's identically named tensors.
  if (IsEagle3Active(qwen_config->eagle3, runtime_config_.eagle3_step_num)) {
    Eagle3DraftWeightLoader draft_loader(*qwen_config->eagle3, qwen_config->model_format,
                                         qwen_config->weight_data_type, model_config_, env_, context_);
    STATUS_CHECK_RETURN(draft_loader.Load(dev_weights_map, dev_rank));
  }

  return Status();
}

}  // namespace ksana_llm
