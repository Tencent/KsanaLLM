/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/common_mla/common_mla_model.h"
#include "ksana_llm/layers/flash_mla_attention_layer.h"
#include "ksana_llm/layers/paged_mla_attention_layer.h"
#include "ksana_llm/utils/common_tensor.h"

namespace ksana_llm {

template <typename T>
CommonMlaModel<T>::CommonMlaModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context)
    : CommonModel<T>(model_config, rank, context) {}

template <typename T>
void CommonMlaModel<T>::InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight) {
  GetBlockManager()->SetDeviceId(rank_);

  // CommonModel<T>::InitRunConfig(model_run_config, base_weight);
  layer_num_on_node_ = pipeline_config_.upper_layer_idx - pipeline_config_.lower_layer_idx + 1;
  if (pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(model_config_.num_layer)) {
    layer_num_on_node_ += pipeline_config_.upper_nextn_layer_idx - pipeline_config_.lower_nextn_layer_idx + 1;
  }

  vocab_size_ = model_config_.vocab_size;
  vocab_size_pad_ =
      DivRoundUp(model_config_.vocab_size, model_config_.tensor_para_size) * model_config_.tensor_para_size;

  int head_num = model_config_.head_num;
  int size_per_head = model_config_.size_per_head;
  int hidden_units = size_per_head * head_num;
  int tensor_para_size = model_config_.tensor_para_size;
  int rotary_embedding = model_config_.rotary_embedding;
  int head_num_per_tp = head_num / tensor_para_size;
  int num_kv_heads_per_tp = model_config_.num_key_value_heads / tensor_para_size;
  int stride_size = (head_num_per_tp + num_kv_heads_per_tp * 2) * size_per_head;
  int max_position_embeddings = model_config_.max_position_embeddings;
  float rope_theta = model_config_.rope_theta;
  size_t max_token_num = model_config_.max_scheduler_token_num;
  size_t max_batch_size = model_config_.max_batch_size;
  uint32_t qk_rope_head_dim = model_config_.mla_config.qk_rope_head_dim;
  uint32_t qk_nope_head_dim = model_config_.mla_config.qk_nope_head_dim;
  uint32_t q_lora_rank = model_config_.mla_config.q_lora_rank;
  uint32_t kv_lora_rank = model_config_.mla_config.kv_lora_rank;
  uint32_t v_head_dim = model_config_.mla_config.v_head_dim;

#ifdef ENABLE_CUDA

  flash_mla_attention_layers_.resize(layer_num_on_node_);
  paged_mla_attention_layers_.resize(layer_num_on_node_);
  void* cos_sin_cache_ptr = cos_sin_cache_tensor_.template GetPtr<void>();
  for (int idx = 0; idx < layer_num_on_node_; ++idx) {
    flash_mla_attention_layers_[idx] = CreateAttentionLayer<T, FlashMlaAttentionLayer>(GetBlockManager()->GetDtype());
    paged_mla_attention_layers_[idx] = CreateAttentionLayer<T, PagedMlaAttentionLayer>(GetBlockManager()->GetDtype());
    // NOTE(karlluo): acsends's image g++ is 9.4.0, it do not support convert from ‘<brace-enclosed initializer list>’
    // to ‘std::vector<std::any>’ so we use push back to make it work.
    std::vector<std::any> attention_param;
    attention_param.push_back(model_config_.layernorm_eps);  // for q k layernorm
    attention_param.push_back(model_config_.use_qk_norm);
    attention_param.push_back(idx);
    attention_param.push_back(layer_num_on_node_);
    attention_param.push_back(max_position_embeddings);
    attention_param.push_back(head_num_per_tp);
    attention_param.push_back(num_kv_heads_per_tp);
    attention_param.push_back(size_per_head);
    attention_param.push_back(stride_size);
    attention_param.push_back(tensor_para_size);
    attention_param.push_back(GetBlockManager()->GetDtype());
    // TODO(lijiajieli): optimize, use map record idx -> layer_idx
    size_t scale_idx = idx + pipeline_config_.lower_layer_idx;
    if (scale_idx >= (pipeline_config_.upper_layer_idx - pipeline_config_.lower_layer_idx + 1)) {
      scale_idx = scale_idx - (pipeline_config_.upper_layer_idx - pipeline_config_.lower_layer_idx + 1) +
                  pipeline_config_.lower_nextn_layer_idx;
    }
    attention_param.push_back(model_config_.k_scales[scale_idx]);
    attention_param.push_back(model_config_.v_scales[scale_idx]);
    attention_param.push_back(rotary_embedding);
    attention_param.push_back(rope_theta);
    // new add for mla
    attention_param.push_back(qk_rope_head_dim);
    attention_param.push_back(qk_nope_head_dim);
    attention_param.push_back(q_lora_rank);
    attention_param.push_back(kv_lora_rank);
    attention_param.push_back(v_head_dim);
    // end new add for mla
    attention_param.push_back(model_run_config_.is_neox);
    attention_param.push_back(model_run_config_.position_encoding);
    attention_param.push_back(std::any(cos_sin_cache_ptr));
    attention_param.push_back(model_config_.rope_scaling_factor_config);
    attention_param.push_back(max_batch_size);
    std::vector<std::any> flash_attention_param = attention_param;
    std::vector<std::any> paged_attention_param = attention_param;
    // NOTE(karlluo): bool for is_multi_token_forward
    flash_attention_param.push_back(true);
    flash_attention_param.push_back(model_input_->mrotary_section_tensor.template GetPtr<const int>());
    paged_attention_param.push_back(false);
    flash_mla_attention_layers_[idx]->Init(flash_attention_param, context_, rank_);
    paged_mla_attention_layers_[idx]->Init(paged_attention_param, context_, rank_);
  }
  // cos_sin_cache_tensor_.SaveToFile(fmt::format("d.{}.cos_sin_mla", 0));
  CreateProjLayer(base_weight);

  for (int idx = 0; idx < layer_num_on_node_; ++idx) {
    flash_mla_attention_layers_[idx]->SetWorkSpaceBuffer(matmul_layer_factory_->GetWorkspaceBuffer());
    paged_mla_attention_layers_[idx]->SetWorkSpaceBuffer(matmul_layer_factory_->GetWorkspaceBuffer());
  }

#endif
}

template <typename T>
Status CommonMlaModel<T>::CreateProjLayer(std::shared_ptr<BaseWeight>& base_weight) {
  DataType weight_type = model_config_.weight_data_type;
  DataType input_type = weight_type;
  DataType output_type = weight_type;

  size_t max_token_num = model_config_.max_scheduler_token_num;
  size_t max_batch_size = model_config_.max_batch_size;
  int head_num = model_config_.head_num;
  int tensor_para_size = model_config_.tensor_para_size;
  head_num_per_tp_ = head_num / tensor_para_size;
  uint32_t qk_rope_head_dim = model_config_.mla_config.qk_rope_head_dim;
  qk_nope_head_dim_ = model_config_.mla_config.qk_nope_head_dim;
  uint32_t q_lora_rank = model_config_.mla_config.q_lora_rank;
  uint32_t kv_lora_rank = model_config_.mla_config.kv_lora_rank;
  uint32_t v_head_dim = model_config_.mla_config.v_head_dim;
  // 权重吸收后要考虑decode的q维度有变化需要对比。
  size_t q_buffer_size = max_token_num * head_num_per_tp_ * qk_nope_head_dim_;
  q_buffer_size = std::max(q_buffer_size, max_batch_size * head_num_per_tp_ * kv_lora_rank);
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(q_buffer_[0], {q_buffer_size}, weight_type));
  size_t q_rope_buffer_size = max_token_num * head_num_per_tp_ * qk_rope_head_dim;
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(q_rope_buffer_[0], {q_rope_buffer_size}, weight_type));
  size_t kv_buffer_size = max_token_num * head_num_per_tp_ * qk_nope_head_dim_;
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(kv_buffer_[0], {kv_buffer_size}, weight_type));
  size_t k_rope_buffer_size = max_token_num * qk_rope_head_dim;
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(k_rope_buffer_[0], {k_rope_buffer_size}, weight_type));
  std::string layer_prefix = fmt::format("model.layers.{}", pipeline_config_.lower_layer_idx);

  size_t prefill_qkv_buffer_size = max_token_num * head_num_per_tp_ * (qk_nope_head_dim_ + qk_rope_head_dim);
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(prefix_q_buffer_, {prefill_qkv_buffer_size}, weight_type));
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(prefix_k_buffer_, {prefill_qkv_buffer_size}, weight_type));
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(prefix_v_buffer_, {prefill_qkv_buffer_size}, weight_type));
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(prefix_o_buffer_, {prefill_qkv_buffer_size}, weight_type));

  size_t prefix_kv_buffer_size = max_token_num * head_num_per_tp_ * kv_lora_rank;
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(prefix_kv_buffer_, {prefix_kv_buffer_size}, weight_type));

  size_t prefix_k_up_buffer_size = max_token_num * head_num_per_tp_ * qk_nope_head_dim_;
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(prefix_k_up_buffer_, {prefix_k_up_buffer_size}, weight_type));

  size_t prefix_v_up_buffer_size = max_token_num * head_num_per_tp_ * v_head_dim;
  STATUS_CHECK_FAILURE(CommonModel<T>::CreateBufferTensor(prefix_v_up_buffer_, {prefix_v_up_buffer_size}, weight_type));

#ifdef ENABLE_CUDA
  // q_a不做拆分，在q_b阶段拆分
  attn_q_a_proj_layer_ =
      matmul_layer_factory_->AutoCreateLayer(base_weight, layer_prefix + ".self_attn.q_a_proj.weight", weight_type,
                                             input_type, output_type, model_config_.quant_config.backend, {});
  attn_kv_a_lora_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(
      base_weight, layer_prefix + ".self_attn.kv_a_lora_proj.weight", weight_type, input_type, output_type,
      model_config_.quant_config.backend, {});
  attn_kv_a_rope_layer_ = matmul_layer_factory_->AutoCreateLayer(
      base_weight, layer_prefix + ".self_attn.kv_a_rope_proj.weight", weight_type, input_type, output_type,
      model_config_.quant_config.backend, {});
  attn_q_b_lora_proj_layer_ =
      matmul_layer_factory_->AutoCreateLayer(base_weight, layer_prefix + ".self_attn.q_b_nope_proj.weight", weight_type,
                                             input_type, output_type, model_config_.quant_config.backend, {});
  attn_q_b_rope_proj_layer_ =
      matmul_layer_factory_->AutoCreateLayer(base_weight, layer_prefix + ".self_attn.q_b_rope_proj.weight", weight_type,
                                             input_type, output_type, model_config_.quant_config.backend, {});
  attn_kv_b_nope_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(
      base_weight, layer_prefix + ".self_attn.kv_b_nope_proj.weight", weight_type, input_type, output_type,
      model_config_.quant_config.backend, {});
  attn_v_head_proj_layer_ =
      matmul_layer_factory_->AutoCreateLayer(base_weight, layer_prefix + ".self_attn.v_head_proj.weight", weight_type,
                                             input_type, output_type, model_config_.quant_config.backend, {});
  // 用于保证workspace的空间开辟
  attn_w_q_uk_layer_ =
      matmul_layer_factory_->AutoCreateLayer(base_weight, layer_prefix + ".self_attn.w_q_uk.weight", weight_type,
                                             input_type, output_type, model_config_.quant_config.backend, {});
  auto attnw_uv_o_layer =
      matmul_layer_factory_->AutoCreateLayer(base_weight, layer_prefix + ".self_attn.w_uv_o.weight", weight_type,
                                             input_type, output_type, model_config_.quant_config.backend, {});

#endif

  return Status();
}

template <typename T>
Status CommonMlaModel<T>::CommonAttention(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                          const std::vector<Tensor>& attention_input,
                                          const bool is_multi_token_forward) {
  size_t seq_len = attention_input[0].shape[0];
  size_t hidden_units = attention_input[0].shape[1];
  BaseModel::PushProfileEvent(fmt::format("CommonAttention_seq_len_{}_hidden_units_{}", seq_len, hidden_units));
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  std::vector<Tensor> empty_tensors;
  set_torch_stream_layer_->Forward(empty_tensors, empty_tensors);
#endif
  // const_cast<Tensor&>(attention_input[0]).SaveToFile(fmt::format("d.{}.att_in", layer_idx));

  // kv_a_lora proj MatMul
  Tensor kv_a_lora_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.kv_a_lora_proj.weight", layer_idx));
  BaseModel::PushProfileEvent("attn_kv_a_lora_proj");
  STATUS_CHECK_RETURN(
      attn_kv_a_lora_proj_layer_->Forward({attention_input[0], kv_a_lora_proj_weight}, hidden_buffer_1_));
  BaseModel::PopProfileEvent();
  // hidden_buffer_1_[0].SaveToFile(fmt::format("d.{}.kv_a_lora", layer_idx));
  BaseModel::PushProfileEvent("kv_a_layernorm");
  CommonModel<T>::LayerNormForward(fmt::format("model.layers.{}.self_attn.kv_a_layernorm.weight", layer_idx),
                                   base_weight, hidden_buffer_1_, kv_buffer_);
  BaseModel::PopProfileEvent();
  // kv_buffer_[0].SaveToFile(fmt::format("d.{}.kv_a_lora_n", layer_idx));

  // kv_a_rope_lora proj MatMul
  Tensor kv_a_rope_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.kv_a_rope_proj.weight", layer_idx));
  BaseModel::PushProfileEvent("kv_a_rope_proj");
  STATUS_CHECK_RETURN(attn_kv_a_rope_layer_->Forward({attention_input[0], kv_a_rope_proj_weight}, k_rope_buffer_));
  BaseModel::PopProfileEvent();
  // k_rope_buffer_[0].SaveToFile(fmt::format("d.{}.kv_a_rope", layer_idx));
  Tensor prefill_hidden_buffer_1;
  Tensor decode_hidden_buffer_1;
  Tensor q_b_rope_input;

  size_t decode_tokens = model_input_->single_token_request_num;
  size_t context_tokens = model_input_->input_ids_cpu.size() - decode_tokens;
  // 降维度，q_lora_rank存在
  if (model_config_.mla_config.q_lora_rank != 0) {
    // q_a proj MatMul
    Tensor q_a_proj_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.q_a_proj.weight", layer_idx));
    BaseModel::PushProfileEvent("q_a_proj");
    STATUS_CHECK_RETURN(attn_q_a_proj_layer_->Forward({attention_input[0], q_a_proj_weight}, q_buffer_));
    BaseModel::PopProfileEvent();
    // q_buffer_[0].SaveToFile(fmt::format("d.{}.q_a", layer_idx));
    BaseModel::PushProfileEvent("q_a_layernorm");
    CommonModel<T>::LayerNormForward(fmt::format("model.layers.{}.self_attn.q_a_layernorm.weight", layer_idx),
                                     base_weight, q_buffer_, hidden_buffer_1_);
    BaseModel::PopProfileEvent();
    // hidden_buffer_1_[0].SaveToFile(fmt::format("d.{}.q_a_n", layer_idx));
    prefill_hidden_buffer_1 = hidden_buffer_1_[0];
    decode_hidden_buffer_1 = hidden_buffer_1_[0];
    q_b_rope_input = hidden_buffer_1_[0];
  }
  if (model_config_.mla_config.q_lora_rank == 0) {
    prefill_hidden_buffer_1 = attention_input[0];
    decode_hidden_buffer_1 = attention_input[0];
    q_b_rope_input = attention_input[0];
  }

  // q_b_rope proj MatMul
  BaseModel::PushProfileEvent("q_b_rope_proj_weight");
  Tensor q_b_rope_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.q_b_rope_proj.weight", layer_idx));
  STATUS_CHECK_RETURN(attn_q_b_rope_proj_layer_->Forward({q_b_rope_input, q_b_rope_proj_weight}, q_rope_buffer_));
  BaseModel::PopProfileEvent();
  // q_rope_buffer_[0].SaveToFile(fmt::format("d.{}.q_rope", layer_idx));

  prefill_hidden_buffer_1.shape[0] = context_tokens;
  decode_hidden_buffer_1.shape[0] = decode_tokens;
  decode_hidden_buffer_1.refer_ptr = decode_hidden_buffer_1.GetPtr<void>() + prefill_hidden_buffer_1.GetTotalBytes();
  // 已经统一输入到prefill_hidden_buffer_1和decode_hidden_buffer_1

  /*
    对于mla，由于两个阶段的升维度操作不一致，需要提前进行拆分，
    将q_buffer拆分成 prefill_q_buffer 和 decode_q_buffer。
  */
  prefill_q_buffer_[0] = q_buffer_[0];
  decode_q_buffer_[0] = q_buffer_[0];
  prefill_q_buffer_[0].shape = {context_tokens, head_num_per_tp_ * qk_nope_head_dim_};
  prefill_q_buffer_[0].shape[0] = context_tokens;
  prefill_q_buffer_[0].shape[1] = head_num_per_tp_ * qk_nope_head_dim_;
  decode_q_buffer_[0].refer_ptr = decode_q_buffer_[0].GetPtr<void>() + prefill_q_buffer_[0].GetTotalBytes();
  KLLM_LOG_DEBUG << "prefill_q_buffer_[0].shape " << Vector2Str(prefill_q_buffer_[0].shape);

  KLLM_LOG_DEBUG << "prefill " << context_tokens << " decode " << decode_tokens;

  /*
  -----------prefiil
  */
  if (context_tokens) {
    // q_b_lora proj MatMul
    Tensor q_b_lora_proj_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.q_b_nope_proj.weight", layer_idx));
    BaseModel::PushProfileEvent("context_tokens q_b_nope_proj");
    STATUS_CHECK_RETURN(
        attn_q_b_lora_proj_layer_->Forward({prefill_hidden_buffer_1, q_b_lora_proj_weight}, prefill_q_buffer_));
    // prefill_q_buffer_[0].SaveToFile(fmt::format("d.{}.q_nope", layer_idx));
    KLLM_LOG_DEBUG << "prefill_q_buffer_[0].shape " << Vector2Str(prefill_q_buffer_[0].shape);
    BaseModel::PopProfileEvent();
  }

  /*
  -----------decode
  */
  if (decode_tokens) {
    static const char* enable_compressed_kv = std::getenv("ENABLE_COMPRESSED_KV");
    if (enable_compressed_kv != nullptr && strcmp(enable_compressed_kv, "1") == 0) {
      Tensor attn_w_q_uk_weight =
          base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.w_q_uk.weight", layer_idx));
      BaseModel::PushProfileEvent(" decode_tokens w_q_uk");
      STATUS_CHECK_RETURN(attn_w_q_uk_layer_->Forward({decode_hidden_buffer_1, attn_w_q_uk_weight}, decode_q_buffer_));
      // decode_q_buffer_[0].SaveToFile(fmt::format("d.{}.q_nope_decode", layer_idx));
      KLLM_LOG_DEBUG << "decode_q_buffer_[0].shape " << Vector2Str(decode_q_buffer_[0].shape);
      BaseModel::PopProfileEvent();
    } else {
      BaseModel::PushProfileEvent(" decode_tokens q_b_nope_proj");
      Tensor q_b_lora_proj_weight =
          base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.q_b_nope_proj.weight", layer_idx));
      STATUS_CHECK_RETURN(
          attn_q_b_lora_proj_layer_->Forward({decode_hidden_buffer_1, q_b_lora_proj_weight}, decode_q_buffer_));
      // decode_q_buffer_[0].SaveToFile(fmt::format("d.{}.q_nope_decode", layer_idx));
      KLLM_LOG_DEBUG << "decode_q_buffer_[0].shape " << Vector2Str(decode_q_buffer_[0].shape);
      BaseModel::PopProfileEvent();
    }
  }

  // DeviceSynchronize();
  // KLLM_LOG_DEBUG <<"";
  // exit(0);
  if (model_input_->multi_token_request_num) {
    BaseModel::PushProfileEvent("FlashAttentionForward");
    FlashAttentionForward(base_weight, layer_idx);
    if (model_input_->single_token_request_num) {
      std::swap(hidden_buffer_1_, hidden_buffer_0_);
    }
    BaseModel::PopProfileEvent();
  }

  if (model_input_->single_token_request_num) {
    BaseModel::PushProfileEvent("PagedAttentionForward");
    PagedAttentionForward(base_weight, layer_idx);
    BaseModel::PopProfileEvent();
  }
  // hidden_buffer_0_[0].SaveToFile(fmt::format("d.{}.attn", layer_idx));
  // Attn o_proj MatMul
  // CommonModel<T>::CommonAttnOut(layer_idx, base_weight);
  // hidden_buffer_0_[0].SaveToFile(fmt::format("d.{}.attn_final_o", layer_idx));
  // AllReduce Sum
  // reduce_buffer_[0].SaveToFile(fmt::format("d.{}.{}.reb", layer_idx, rank_));
  BaseModel::PushProfileEvent("CommonAllReduce");
  CommonModel<T>::CommonAllReduce(is_multi_token_forward);
  BaseModel::PopProfileEvent();
  // hidden_buffer_0_[0].SaveToFile(fmt::format("d.{}.{}.re", layer_idx, rank_));
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layer_->Clear();
#endif
  // DeviceSynchronize();
  // KLLM_LOG_DEBUG <<"";
  BaseModel::PopProfileEvent();
  return Status();
}

template <typename T>
Status CommonMlaModel<T>::FlashAttentionForward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                                const int layer_idx) {
  Tensor kv_b_nope_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.kv_b_nope_proj.weight", layer_idx));
  Tensor v_head_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.v_head_proj.weight", layer_idx));
  Tensor attn_o_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.o_proj.weight", layer_idx));
  // cos_sin_cache_tensor_.SaveToFile(fmt::format("d.{}.cos_sin", layer_idx));
  // q_buffer_[0].SaveToFile(fmt::format("d.{}.q_buffer_", layer_idx));
  // q_rope_buffer_[0].SaveToFile(fmt::format("d.{}.q_rope_buffer_", layer_idx));
  // kv_buffer_[0].SaveToFile(fmt::format("d.{}.kv_buffer_", layer_idx));
  // k_rope_buffer_[0].SaveToFile(fmt::format("d.{}.k_rope_buffer_", layer_idx));
  if (model_communicator_) {
    std::swap(hidden_buffer_1_, reduce_buffer_);
  }
#ifdef ENABLE_CUDA
  size_t layer_offset = layer_idx - pipeline_config_.lower_layer_idx;
  if (layer_idx >= model_config_.num_layer) {
    layer_offset =
        pipeline_config_.upper_layer_idx - pipeline_config_.lower_layer_idx + layer_idx - model_config_.num_layer + 1;
  }
  STATUS_CHECK_RETURN(
      flash_mla_attention_layers_[layer_offset]->Forward({hidden_buffer_0_[0],
                                                          model_input_->input_offset_uint64_tensor,
                                                          model_input_->kv_list,
                                                          model_input_->input_prefix_uint64_tensor,
                                                          model_input_->kv_cache_offset_tensor,
                                                          model_input_->rotary_embedding_pos,
                                                          model_input_->rotary_embedding_mask,
                                                          model_input_->flexible_rotary_embedding_pos,
                                                          model_input_->flexible_rotary_embedding_mask,
                                                          model_input_->dst_flexible_kv_cache_tensor,
                                                          model_input_->src_flexible_kv_cache_tensor,
                                                          model_input_->dst_flexible_token_idx_tensor,
                                                          model_input_->src_flexible_token_idx_tensor,
                                                          model_input_->flexible_offset_uint64_tensor,
                                                          forward_shape_,
                                                          query_layernorm_weight_, /* for use_qk_norm */
                                                          key_layernorm_weight_,   /* for use_qk_norm */
                                                          flag_tensor_
#  ifdef ENABLE_FLASH_ATTN_WITH_CACHE
                                                          ,
                                                          model_input_->layer_kv_cache_ptr_tensor,
                                                          model_input_->multi_token_request_block_table,
                                                          model_input_->input_without_prefix_uint64_tensor
#  endif
                                                          ,
                                                          prefill_q_buffer_[0],
                                                          q_rope_buffer_[0],
                                                          kv_buffer_[0],
                                                          k_rope_buffer_[0],
                                                          kv_b_nope_proj_weight,
                                                          v_head_proj_weight,
                                                          attn_o_proj_weight,
                                                          prefix_q_buffer_,
                                                          prefix_k_buffer_,
                                                          prefix_v_buffer_,
                                                          prefix_o_buffer_,
                                                          prefix_kv_buffer_,
                                                          prefix_k_up_buffer_,
                                                          prefix_v_up_buffer_},
                                                         hidden_buffer_1_));

  if (model_communicator_) {
    std::swap(hidden_buffer_1_, reduce_buffer_);
  }

#endif
  std::swap(hidden_buffer_1_, hidden_buffer_0_);
  // cos_sin_cache_tensor_.SaveToFile(fmt::format("d.{}.cos_sin_e", layer_idx));

  return Status();
}

template <typename T>
Status CommonMlaModel<T>::PagedAttentionForward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                                const int layer_idx) {
  Tensor kv_b_nope_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.kv_b_nope_proj.weight", layer_idx));
  Tensor v_head_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.v_head_proj.weight", layer_idx));
  Tensor attn_o_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.o_proj.weight", layer_idx));
  // q_buffer_[0].SaveToFile(fmt::format("d.{}.page_q_buffer_", layer_idx));
  // q_rope_buffer_[0].SaveToFile(fmt::format("d.{}.page_q_rope_buffer_", layer_idx));
  // kv_buffer_[0].SaveToFile(fmt::format("d.{}.page_kv_buffer_", layer_idx));
  // k_rope_buffer_[0].SaveToFile(fmt::format("d.{}.page_k_rope_buffer_", layer_idx));

  Tensor attn_w_q_uk_weight;
  Tensor attn_w_uv_o_weight;

  static const char* enable_compressed_kv = std::getenv("ENABLE_COMPRESSED_KV");
  if (enable_compressed_kv != nullptr && strcmp(enable_compressed_kv, "1") == 0) {
    attn_w_q_uk_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.w_q_uk.weight", layer_idx));
    attn_w_uv_o_weight =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.w_uv_o.weight", layer_idx));
  }
#ifdef ENABLE_CUDA
  {
    if (model_communicator_) {
      std::swap(hidden_buffer_1_, reduce_buffer_);
    }

    size_t layer_offset = layer_idx - pipeline_config_.lower_layer_idx;
    if (layer_idx >= model_config_.num_layer) {
      layer_offset =
          pipeline_config_.upper_layer_idx - pipeline_config_.lower_layer_idx + layer_idx - model_config_.num_layer + 1;
    }
    STATUS_CHECK_RETURN(
        paged_mla_attention_layers_[layer_offset]->Forward({hidden_buffer_0_[0],
                                                            model_input_->input_length_int32_tensor,
                                                            model_input_->kv_list,
                                                            model_input_->kv_cache_offset_tensor,
                                                            model_input_->rotary_embedding_pos,
                                                            model_input_->rotary_embedding_mask,
                                                            model_input_->kv_cache_buffer,
                                                            forward_shape_,
                                                            paged_buffer_[0],        /* workspace */
                                                            query_layernorm_weight_, /* for use_qk_norm */
                                                            key_layernorm_weight_    /* for use_qk_norm */
#  ifdef ENABLE_FLASH_ATTN_WITH_CACHE
                                                            ,
                                                            model_input_->layer_kv_cache_ptr_tensor,
                                                            model_input_->single_token_request_block_table
#  endif
                                                            ,
                                                            decode_q_buffer_[0],
                                                            q_rope_buffer_[0],
                                                            kv_buffer_[0],
                                                            k_rope_buffer_[0],
                                                            kv_b_nope_proj_weight,
                                                            v_head_proj_weight,
                                                            attn_o_proj_weight,
                                                            attn_w_q_uk_weight,
                                                            attn_w_uv_o_weight,
                                                            model_input_->tile_scheduler_metadata_tensor,
                                                            model_input_->num_splits_tensor},
                                                           hidden_buffer_1_));
    if (model_communicator_) {
      std::swap(hidden_buffer_1_, reduce_buffer_);
    }
    std::swap(hidden_buffer_1_, hidden_buffer_0_);
  }
#endif
  return Status();
}

template class CommonMlaModel<float>;
template class CommonMlaModel<float16>;
#ifdef ENABLE_BFLOAT16
template class CommonMlaModel<bfloat16>;
#endif

}  // namespace ksana_llm
