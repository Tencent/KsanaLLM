/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/layers/moe_layer.h"
#include "csrc/kernels/nvidia/asymmetric_gemm/cutlass_preprocessors.h"
#include "ksana_llm/kernels/nvidia/kernel_wrapper.h"
#include "ksana_llm/utils/environment.h"
#include "ksana_llm/utils/singleton.h"
#include "ksana_llm/utils/utils.h"

namespace ksana_llm {
#ifdef ENABLE_CUDA
template <typename T>
Status MoeLayer<T>::Init(const std::vector<std::any>& parameters, std::shared_ptr<Context> context, int rank) {
  context_ = context;
  rank_ = rank;

  int parameter_index = 0;
  moe_scale_norm_mode_ = std::any_cast<const MoeScaleNormMode>(parameters[parameter_index++]);
  max_token_num_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  expert_num_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  expert_hidden_size_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  expert_inter_size_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  expert_topk_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  tp_size_ = std::any_cast<const int>(parameters[parameter_index++]);
  use_vllm_moe_ = std::any_cast<bool>(parameters[parameter_index++]);
  num_expert_group_ = std::any_cast<uint32_t>(parameters[parameter_index++]);
  expert_groups_topk_ = std::any_cast<uint32_t>(parameters[parameter_index++]);
  scoring_func_ = std::any_cast<std::string>(parameters[parameter_index++]);
  topk_method_ = std::any_cast<std::string>(parameters[parameter_index++]);
  norm_topk_prob_ = std::any_cast<bool>(parameters[parameter_index++]);
  routed_scaling_factor_ = std::any_cast<float>(parameters[parameter_index++]);
  use_e_score_correction_bias_ = std::any_cast<bool>(parameters[parameter_index++]);
  use_fp8_w8a8_ = std::any_cast<bool>(parameters[parameter_index++]);
  use_int4_w4a16_ = std::any_cast<bool>(parameters[parameter_index++]);

  block_shape_.resize(2);
  if (use_fp8_w8a8_) {
    block_shape_ = {128, 128};
  } else if (use_int4_w4a16_) {
    block_shape_ = {0, 128};
  }
  return Status();
}
#  define VLLM_FUSED_MOE_CHUNK_SIZE (32 * 1024)

inline size_t AlignAddress(size_t size) { return (size + 255) & (~255); }

template <typename T>
size_t MoeLayer<T>::GetWorkSpaceSize() {
  GetMoeGemmWorkspaceSize<T, T, T>(max_token_num_, expert_num_, expert_hidden_size_, expert_inter_size_, expert_topk_,
                                   tp_size_, rank_, use_lora_, max_ws_bytes_);
  if (use_vllm_moe_) {
    topk_weights_ptr_size = AlignAddress(max_token_num_ * expert_topk_ * sizeof(float));
    topk_ids_ptr_size = AlignAddress(max_token_num_ * expert_topk_ * sizeof(int64_t));
    size_t m = VLLM_FUSED_MOE_CHUNK_SIZE;
    intermediate_cache1_size = AlignAddress(m * expert_topk_ * expert_inter_size_ * 2 * sizeof(T));
    intermediate_cache2_size = AlignAddress(m * expert_topk_ * expert_inter_size_ * sizeof(T));
    intermediate_cache3_size = AlignAddress(m * expert_topk_ * expert_hidden_size_ * sizeof(T));
    if (use_fp8_w8a8_) {
      a1_q_size = AlignAddress(m * expert_hidden_size_ * sizeof(char));
      a2_q_size = AlignAddress(m * expert_topk_ * expert_inter_size_ * 2 * sizeof(char));
      a1_scale_size = AlignAddress(m * expert_hidden_size_ / 128 * sizeof(float));
      a2_scale_size = AlignAddress(m * expert_topk_ * expert_inter_size_ * 2 / 128 * sizeof(float));
    }
    max_fused_id_buffer_size = 2 * m * expert_topk_ * sizeof(int32_t);
    return topk_weights_ptr_size + topk_ids_ptr_size + intermediate_cache1_size + intermediate_cache2_size +
           intermediate_cache3_size + a1_q_size + a2_q_size + a1_scale_size + a2_scale_size + max_fused_id_buffer_size;
  }
  return max_ws_bytes_;
}

template <typename T>
Status MoeLayer<T>::SetWorkSpaceBuffer(const std::shared_ptr<Tensor>& workspace_buffer) {
  workspace_buffer_ = workspace_buffer;
  size_t scale_probabilities_size = max_token_num_ * expert_num_ * sizeof(float);
  size_t src_to_dest_map_size = expert_topk_ * max_token_num_ * sizeof(int);
  size_t selected_expert_size = expert_topk_ * max_token_num_ * sizeof(int);
  size_t lora_workspace_size = 0;  // NO support for lora
  size_t moe_workspace_size =
      max_ws_bytes_ - scale_probabilities_size - src_to_dest_map_size - selected_expert_size - lora_workspace_size;

  void* ws = workspace_buffer_->GetPtr<void>();
  if (ws) {
    workspace_info_.size = max_ws_bytes_;
    workspace_info_.workspace = ws;
    workspace_info_.scale_probs =
        llm_kernels::utils::nextWorkspacePtr(reinterpret_cast<int8_t*>(workspace_info_.workspace), moe_workspace_size);
    workspace_info_.src_to_dest_map = llm_kernels::utils::nextWorkspacePtr(
        reinterpret_cast<int8_t*>(workspace_info_.scale_probs), scale_probabilities_size);
    workspace_info_.selected_experts = llm_kernels::utils::nextWorkspacePtr(
        reinterpret_cast<int8_t*>(workspace_info_.src_to_dest_map), src_to_dest_map_size);
    workspace_info_.lora_workspace = llm_kernels::utils::nextWorkspacePtr(
        reinterpret_cast<int8_t*>(workspace_info_.selected_experts), selected_expert_size);
  }
  if (use_vllm_moe_) {
    topk_weights_ptr_ = workspace_buffer->GetPtr<void>();
    topk_ids_ptr_ = topk_weights_ptr_ + topk_weights_ptr_size;
    intermediate_cache1_ = topk_ids_ptr_ + topk_ids_ptr_size;
    intermediate_cache2_ = intermediate_cache1_ + intermediate_cache1_size;
    intermediate_cache3_ = intermediate_cache2_ + intermediate_cache2_size;
    if (use_fp8_w8a8_) {
      a1_q_ = intermediate_cache3_ + intermediate_cache3_size;
      a2_q_ = a1_q_ + a1_q_size;
      a1_scale_ = a2_q_ + a2_q_size;
      a2_scale_ = a1_scale_ + a1_scale_size;
      fused_id_buffer_ = a2_scale_ + a2_scale_size;
    } else {
      fused_id_buffer_ = intermediate_cache3_ + intermediate_cache3_size;
    }
  }
  KLLM_LOG_DEBUG << fmt::format("Check workspace buffer address is aligned: {} {} {} {} {} {} {} {} {} {}",
                                static_cast<void*>(topk_weights_ptr_), static_cast<void*>(topk_ids_ptr_),
                                static_cast<void*>(intermediate_cache1_), static_cast<void*>(intermediate_cache2_),
                                static_cast<void*>(intermediate_cache3_), static_cast<void*>(a1_q_),
                                static_cast<void*>(a2_q_), static_cast<void*>(a1_scale_), static_cast<void*>(a2_scale_),
                                static_cast<void*>(fused_id_buffer_));
  return Status();
}

template <typename T>
Status MoeLayer<T>::Preprocess(const ModelConfig& model_config_) {
  config_map_.resize(model_config_.max_batch_size + 1);
  for (size_t m = 1; m <= static_cast<size_t>(model_config_.max_batch_size); m++) {
    size_t best_config_index = InvokeMoeGemmConfigProfile<T, T, T>();
    config_map_[m] = best_config_index;
  }
  return Status();
}

template <typename T>
Status MoeLayer<T>::Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
  const size_t num_tokens = input_tensors[0].shape[0];
  size_t best_config_index = 0;  // TODO(winminkong): op optimization
  void* e_score_correction_bias_weight_void = nullptr;
  if (use_e_score_correction_bias_) {
    e_score_correction_bias_weight_void = input_tensors[5].GetPtr<void>();
  }
  if (use_vllm_moe_) {
    // input_tensors: 0.hidden states 1.routing_out 2.up_gate_experts 3.down_experts 4.bias
    void* w1_scale = nullptr;
    void* w2_scale = nullptr;
    if (use_fp8_w8a8_) {
      w1_scale = input_tensors[2].weight_scales->GetPtr<void>();
      w2_scale = input_tensors[3].weight_scales->GetPtr<void>();
    } else if (use_int4_w4a16_) {
      w1_scale = input_tensors[2].scales->GetPtr<void>();
      w2_scale = input_tensors[3].scales->GetPtr<void>();
    }
    int expert_para_size = Singleton<Environment>::GetInstance()->GetExpertParallelSize();
    if (expert_para_size == 1) {
      InvokeFusedMoe<T, false>(input_tensors[0].GetPtr<void>(),              // hidden_states
                               input_tensors[2].GetPtr<void>(),              // w1
                               input_tensors[3].GetPtr<void>(),              // w2
                               input_tensors[1].GetPtr<void>(),              // gating_output
                               input_tensors[4].GetPtr<int>(),               // expert_map
                               expert_topk_,                                 // topk
                               norm_topk_prob_,                              // renormalize
                               scoring_func_,                                // scoring_func_
                               e_score_correction_bias_weight_void,          // e_bias
                               true,                                         // inplace
                               num_expert_group_ != 1,                       // use_grouped_topk
                               num_expert_group_,                            // num_expert_group
                               expert_groups_topk_,                          // topk_group
                               use_fp8_w8a8_,                                // use_fp8_w8a8
                               false,                                        // use_int8_w8a16
                               use_int4_w4a16_,                              // use_int4_w4a16
                               false,                                        // is_marlin
                               false,                                        // use_triton
                               w1_scale,                                     // w1_scale
                               w2_scale,                                     // w2_scale
                               nullptr,                                      // w1_zp
                               nullptr,                                      // w2_zp
                               a1_q_,                                        // a1_q
                               a2_q_,                                        // a2_q
                               a1_scale_,                                    // a1_scale
                               a2_scale_,                                    // a2_scale
                               block_shape_,                                 // block_shape
                               topk_weights_ptr_,                            // topk_weights_ptr
                               topk_ids_ptr_,                                // topk_ids_ptr
                               routed_scaling_factor_,                       // routed_scaling_factor
                               output_tensors[0].GetPtr<void>(),             // output_hidden_states
                               intermediate_cache1_,                         // intermediate_cache1
                               intermediate_cache2_,                         // intermediate_cache2
                               intermediate_cache3_,                         // intermediate_cache3
                               fused_id_buffer_,                             // buffer_of_ids_in_kernel
                               num_tokens,                                   // num_tokens
                               expert_num_,                                  // num_experts
                               expert_hidden_size_,                          // hidden_size
                               expert_inter_size_,                           // inter_size
                               rank_,                                        // rank
                               context_->GetComputeStreams()[rank_].Get());  // stream
    } else {
      InvokeFusedMoe<T, true>(input_tensors[0].GetPtr<void>(),              // hidden_states
                              input_tensors[2].GetPtr<void>(),              // w1
                              input_tensors[3].GetPtr<void>(),              // w2
                              input_tensors[1].GetPtr<void>(),              // gating_output
                              input_tensors[4].GetPtr<int>(),               // expert_map
                              expert_topk_,                                 // topk
                              norm_topk_prob_,                              // renormalize
                              scoring_func_,                                // scoring_func_
                              e_score_correction_bias_weight_void,          // e_bias
                              true,                                         // inplace
                              num_expert_group_ != 1,                       // use_grouped_topk
                              num_expert_group_,                            // num_expert_group
                              expert_groups_topk_,                          // topk_group
                              use_fp8_w8a8_,                                // use_fp8_w8a8
                              false,                                        // use_int8_w8a16
                              use_int4_w4a16_,                              // use_int4_w4a16
                              false,                                        // is_marlin
                              false,                                        // use_triton
                              w1_scale,                                     // w1_scale
                              w2_scale,                                     // w2_scale
                              nullptr,                                      // w1_zp
                              nullptr,                                      // w2_zp
                              a1_q_,                                        // a1_q
                              a2_q_,                                        // a2_q
                              a1_scale_,                                    // a1_scale
                              a2_scale_,                                    // a2_scale
                              block_shape_,                                 // block_shape
                              topk_weights_ptr_,                            // topk_weights_ptr
                              topk_ids_ptr_,                                // topk_ids_ptr
                              routed_scaling_factor_,                       // routed_scaling_factor
                              output_tensors[0].GetPtr<void>(),             // output_hidden_states
                              intermediate_cache1_,                         // intermediate_cache1
                              intermediate_cache2_,                         // intermediate_cache2
                              intermediate_cache3_,                         // intermediate_cache3
                              fused_id_buffer_,                             // buffer_of_ids_in_kernel
                              num_tokens,                                   // num_tokens
                              expert_num_,                                  // num_experts
                              expert_hidden_size_,                          // hidden_size
                              expert_inter_size_,                           // inter_size
                              rank_,                                        // rank
                              context_->GetComputeStreams()[rank_].Get());  // stream
    }
    // template void InvokeFusedMoe<T>(
    //   void* hidden_states, void* w1, void* w2, void* gating_output, int topk, bool renormalize,
    //   const std::string& scoring_func_, void* e_bias, bool inplace, bool use_grouped_topk, int num_expert_group,
    //   int topk_group, bool use_fp8_w8a8, bool use_int8_w8a16, bool use_int4_w4a16, bool is_marlin,
    //   bool use_triton, void* w1_scale, void* w2_scale, void* w1_zp, void* w2_zp, void* a1_q, void* a2_q,
    //   void* a1_scale, void* a2_scale, std::vector<int> block_shape, void* topk_weights_ptr, void* topk_ids_ptr,
    //   float routed_scaling_factor, void* output_hidden_states, void* intermediate_cache1, void* intermediate_cache2,
    //   void* intermediate_cache3, int num_tokens, int num_experts, int hidden_size, int inter_size, int rank,
    //   cudaStream_t stream)
  } else {
    // input_tensors: 0.hidden states 1.routing_out 2.up_gate_experts 3.down_experts 4.bias
    if (moe_scale_norm_mode_ == MoeScaleNormMode::RE_NORM) {
      InvokeMoeCutlassGemm<T, T, T, llm_kernels::nvidia::MOEExpertScaleNormalizationMode::RENORMALIZE>(
          input_tensors[0].GetPtr<void>(), input_tensors[1].GetPtr<void>(), input_tensors[2].GetPtr<void>(),
          input_tensors[3].GetPtr<void>(), e_score_correction_bias_weight_void, num_tokens, expert_hidden_size_,
          expert_inter_size_, expert_num_, expert_topk_, static_cast<char*>(workspace_info_.workspace),
          output_tensors[0].GetPtr<void>(), workspace_info_.scale_probs,
          static_cast<int*>(workspace_info_.src_to_dest_map), static_cast<int*>(workspace_info_.selected_experts),
          tp_size_, rank_, use_lora_, best_config_index, use_vllm_moe_, num_expert_group_, expert_groups_topk_,
          scoring_func_, topk_method_, norm_topk_prob_, routed_scaling_factor_, use_e_score_correction_bias_,
          context_->GetComputeStreams()[rank_].Get());
    } else if (moe_scale_norm_mode_ == MoeScaleNormMode::NO_NORM) {
      InvokeMoeCutlassGemm<T, T, T, llm_kernels::nvidia::MOEExpertScaleNormalizationMode::NONE>(
          input_tensors[0].GetPtr<void>(), input_tensors[1].GetPtr<void>(), input_tensors[2].GetPtr<void>(),
          input_tensors[3].GetPtr<void>(), e_score_correction_bias_weight_void, num_tokens, expert_hidden_size_,
          expert_inter_size_, expert_num_, expert_topk_, static_cast<char*>(workspace_info_.workspace),
          output_tensors[0].GetPtr<void>(), workspace_info_.scale_probs,
          static_cast<int*>(workspace_info_.src_to_dest_map), static_cast<int*>(workspace_info_.selected_experts),
          tp_size_, rank_, use_lora_, best_config_index, use_vllm_moe_, num_expert_group_, expert_groups_topk_,
          scoring_func_, topk_method_, norm_topk_prob_, routed_scaling_factor_, use_e_score_correction_bias_,
          context_->GetComputeStreams()[rank_].Get());
    }
  }
  output_tensors[0].shape = input_tensors[0].shape;
  output_tensors[0].dtype = input_tensors[0].dtype;

  return Status();
}

template class MoeLayer<float>;
template class MoeLayer<half>;
#  ifdef ENABLE_BFLOAT16
template class MoeLayer<__nv_bfloat16>;
#  endif

#endif
}  // namespace ksana_llm
