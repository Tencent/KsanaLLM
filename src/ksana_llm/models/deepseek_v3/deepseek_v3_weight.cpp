/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/models/deepseek_v3/deepseek_v3_weight.h"
#include <numeric>

#include "ksana_llm/utils/singleton.h"

#ifdef ENABLE_CUDA
#  include "ksana_llm/kernels/nvidia/kernel_wrapper.h"
#endif

namespace ksana_llm {

template <typename T>
DeepSeekV3Weight<T>::DeepSeekV3Weight(const ModelConfig& model_config, int rank, std::shared_ptr<Context> context)
    : CommonWeight<T>(model_config, rank, context),
      CommonMlaWeight<T>(model_config, rank, context),
      CommonMoeWeight<T>(model_config, rank, context) {}

template <typename T>
Status DeepSeekV3Weight<T>::LoadWeightsFromFile(std::shared_ptr<BaseFileTensorLoader>& weights_loader,
                                                std::vector<std::string>& weight_name_list,
                                                std::vector<std::string>& custom_name_list) {
  CommonMoeWeight<T>::LoadWeightsFromFile(weights_loader, weight_name_list, custom_name_list);
  CommonMlaWeight<T>::LoadWeightsFromFile(weights_loader, weight_name_list, custom_name_list);
  SetDevice(rank_);
  return Status();
}

template <typename T>
void DeepSeekV3Weight<T>::ProcessWeights() {
#ifdef ENABLE_CUDA
  CommonMoeWeight<T>::ProcessWeights();
  CommonMlaWeight<T>::ProcessWeights();
  CommonWeight<T>::ProcessWeights();
  CommonWeight<T>::PrintDebugMessage();
  // Cast some quant model's e_score_correction_bias to float32 type
  for (auto it = weights_map_.begin(); it != weights_map_.end(); ++it) {
    if ((it->first.find("e_score_correction_bias") != std::string::npos) && (it->second.dtype != DataType::TYPE_FP32)) {
      tensor_manager_->AddWeightTensor("empty_score_bias", it->second.shape, DataType::TYPE_FP32);

      if (it->second.dtype == DataType::TYPE_BF16) {
#  ifdef ENABLE_BFLOAT16
        DataToFloat<__nv_bfloat16>(it->second.template GetPtr<void>(), it->second.shape[0], 1, 1,
                                   weights_map_["empty_score_bias"].template GetPtr<void>(),
                                   context_->GetMemoryManageStreams()[rank_].Get());
#  endif
      } else if (it->second.dtype == DataType::TYPE_FP16) {
        DataToFloat<half>(it->second.template GetPtr<void>(), it->second.shape[0], 1, 1,
                          weights_map_["empty_score_bias"].template GetPtr<void>(),
                          context_->GetMemoryManageStreams()[rank_].Get());
      } else {
        KLLM_LOG_ERROR << "Unsupported e_score_correction_bias data type: " << it->second.dtype;
      }
      it->second = weights_map_["empty_score_bias"];
      weights_map_.erase("empty_score_bias");
    }
  }
  KLLM_LOG_DEBUG << "******************-------------******************";
  // Absorb

  static const char* enable_compressed_kv = std::getenv("ENABLE_COMPRESSED_KV");
  if (enable_compressed_kv != nullptr && strcmp(enable_compressed_kv, "1") == 0) {
    size_t max_token_num = model_config_.max_scheduler_token_num;
    size_t max_batch_size = model_config_.max_batch_size;
    int head_num = model_config_.head_num;
    size_t tensor_para_size = model_config_.tensor_para_size;
    uint32_t head_num_per_tp = head_num / Singleton<Environment>::GetInstance()->GetAttentionTensorParallel();
    uint32_t qk_rope_head_dim = model_config_.mla_config.qk_rope_head_dim;
    uint32_t qk_nope_head_dim = model_config_.mla_config.qk_nope_head_dim;
    uint32_t q_lora_rank = model_config_.mla_config.q_lora_rank;
    uint32_t kv_lora_rank = model_config_.mla_config.kv_lora_rank;
    uint32_t v_head_dim = model_config_.mla_config.v_head_dim;

    // "kv_lora_rank": 512,
    // "hidden_size": 2048,
    // "qk_nope_head_dim": 128,
    // "qk_rope_head_dim": 64,
    // "v_head_dim": 128,
    for (const auto layer_idx : required_layer_idx_.all) {
      // // W_QR
      // Tensor q_b_rope_proj_weight =
      //     weights_map_[fmt::format("model.layers.{}.self_attn.q_b_rope_proj.weight", layer_idx)]; // (2048, 1024)
      //     (shape : q_lora_rank, num_attn_heads, qk_rope_head_dim)
      // W_Q
      std::string q_b_lora_proj_name = fmt::format("model.layers.{}.self_attn.q_b_nope_proj.weight", layer_idx);
      Tensor q_b_lora_proj_weight =
          weights_map_[q_b_lora_proj_name];  // (2048, 2048)  (shape : q_lora_rank, num_attn_heads, qk_nope_head_dim)
      // W_UK
      std::string kv_b_nope_proj_name = fmt::format("model.layers.{}.self_attn.kv_b_nope_proj.weight", layer_idx);
      Tensor kv_b_nope_proj_weight =
          weights_map_[kv_b_nope_proj_name];  // (512, 2048) （shape : kv_lora_rank, num_attn_heads, qk_nope_head_dim)
      // W_UV
      std::string v_head_proj_name = fmt::format("model.layers.{}.self_attn.v_head_proj.weight", layer_idx);
      Tensor v_head_proj_weight =
          weights_map_[v_head_proj_name];  // (512, 2048) (shape : kv_lora_rank, num_attn_heads, v_head_dim)
      // W_O
      std::string attn_o_proj_name = fmt::format("model.layers.{}.self_attn.o_proj.weight", layer_idx);
      Tensor attn_o_proj_weight =
          weights_map_[attn_o_proj_name];  // (2048, 2048)(shape : num_attn_heads, qk_rope_head_dim, hidden_size)

      size_t q = q_b_lora_proj_weight.shape[0];
      size_t n = head_num_per_tp;
      size_t d = qk_nope_head_dim;
      size_t l = kv_lora_rank;
      size_t h = attn_o_proj_weight.shape[1];
      std::string is_dequant = "";
      bool transpose_matrix = false;
      if (model_config_.quant_config.is_fp8_blockwise) {
        q = q_b_lora_proj_weight.shape[1];
        h = attn_o_proj_weight.shape[0];
        is_dequant = "_dequant";
        q_b_lora_proj_weight = quant_weight_solver_->DequantMlaFp8E4m3BlockWiseTensor(q_b_lora_proj_name);
        kv_b_nope_proj_weight = quant_weight_solver_->DequantMlaFp8E4m3BlockWiseTensor(kv_b_nope_proj_name);
        v_head_proj_weight = quant_weight_solver_->DequantMlaFp8E4m3BlockWiseTensor(v_head_proj_name);
        attn_o_proj_weight = quant_weight_solver_->DequantMlaFp8E4m3BlockWiseTensor(attn_o_proj_name);
        transpose_matrix = true;
      } else if (model_config_.quant_config.method == QUANT_GPTQ) {
        int pack_factor = 32 / model_config_.quant_config.bits;
        q *= pack_factor;
        is_dequant = "_dequant";
        q_b_lora_proj_weight = quant_weight_solver_->CommonDequantTensor(q_b_lora_proj_name);
        kv_b_nope_proj_weight = quant_weight_solver_->CommonDequantTensor(kv_b_nope_proj_name);
        v_head_proj_weight = quant_weight_solver_->CommonDequantTensor(v_head_proj_name);
        attn_o_proj_weight = quant_weight_solver_->CommonDequantTensor(attn_o_proj_name);
      }
      std::string w_q_uk_name = fmt::format("model.layers.{}.self_attn.w_q_uk.weight", layer_idx);
      // W_Q_UK [2048, 8192]
      tensor_manager_->AddWeightTensor(w_q_uk_name + is_dequant, {q, head_num_per_tp * kv_lora_rank},
                                       q_b_lora_proj_weight.dtype);
      Tensor& w_q_uk_weight = weights_map_[w_q_uk_name + is_dequant];
      // W_UV_O [8192, 2048]
      std::string w_uv_o_name = fmt::format("model.layers.{}.self_attn.w_uv_o.weight", layer_idx);
      tensor_manager_->AddWeightTensor(w_uv_o_name + is_dequant, {head_num_per_tp * kv_lora_rank, h},
                                       attn_o_proj_weight.dtype);
      Tensor& w_uv_o_weight = weights_map_[w_uv_o_name + is_dequant];

      MlaAbsorbWeight<T>(q_b_lora_proj_weight.template GetPtr<void>(), kv_b_nope_proj_weight.template GetPtr<void>(),
                         v_head_proj_weight.template GetPtr<void>(), attn_o_proj_weight.template GetPtr<void>(),
                         w_q_uk_weight.template GetPtr<void>(), w_uv_o_weight.template GetPtr<void>(), q, n, d, l, h,
                         transpose_matrix, rank_, context_->GetMemoryManageStreams()[rank_].Get());
      if (model_config_.quant_config.is_fp8_blockwise) {
        is_dequant = "_dequant";
        std::swap(w_q_uk_weight.shape[0], w_q_uk_weight.shape[1]);
        std::swap(w_uv_o_weight.shape[0], w_uv_o_weight.shape[1]);
        // w_q_uk_weight.SaveToFile("d.w_q_uk_d");
        // w_uv_o_weight.SaveToFile("d.w_uv_o_d");
        Tensor quant_w_q_uk_weight = quant_weight_solver_->QuantMlaFp8E4m3BlockWiseTensor(w_q_uk_name);
        Tensor quant_w_uv_o_weight = quant_weight_solver_->QuantMlaFp8E4m3BlockWiseTensor(w_uv_o_name);
        // quant_w_q_uk_weight.SaveToFile("d.w_q_uk_quant");
        // quant_w_uv_o_weight.SaveToFile("d.w_uv_o_quant");
        // quant_w_q_uk_weight.weight_scales->SaveToFile("d.w_q_uk_quant.weight_scales");
        // quant_w_uv_o_weight.weight_scales->SaveToFile("d.w_uv_o_quant.weight_scales");
      } else if (model_config_.quant_config.method == QUANT_GPTQ) {
        is_dequant = "_dequant";
        weights_map_[w_q_uk_name] = weights_map_[w_q_uk_name + is_dequant];
        weights_map_.erase(w_q_uk_name + is_dequant);
        weights_map_[w_uv_o_name] = weights_map_[w_uv_o_name + is_dequant];
        weights_map_.erase(w_uv_o_name + is_dequant);
      }

      for (auto it = weights_map_.begin(); it != weights_map_.end();) {
        // free unused dequant weight
        if ((!is_dequant.empty()) && (it->first.find(is_dequant) != std::string::npos)) {
          it = weights_map_.erase(it);
        } else {
          ++it;
        }
      }
      KLLM_LOG_DEBUG << "******************-------------******************";
    }
  }

  CommonWeight<T>::PrintDebugMessage();
#endif
}

template class DeepSeekV3Weight<float>;
template class DeepSeekV3Weight<float16>;
#ifdef ENABLE_BFLOAT16
template class DeepSeekV3Weight<bfloat16>;
#endif
}  // namespace ksana_llm
