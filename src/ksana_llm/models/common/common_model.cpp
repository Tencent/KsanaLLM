/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/models/common/common_model.h"

#include <memory>
#include <vector>

#include "fmt/core.h"
#include "ksana_llm/data_hub/data_hub.h"
#include "ksana_llm/runtime/infer_stage.h"
#include "ksana_llm/utils/common_device.h"
#include "ksana_llm/utils/logger.h"
#include "ksana_llm/utils/memory_utils.h"
#include "ksana_llm/utils/request.h"
#include "ksana_llm/utils/singleton.h"
#include "ksana_llm/utils/string_utils.h"

namespace ksana_llm {

template <typename T>
CommonModel<T>::CommonModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context) {
  model_config_ = model_config;
  context_ = context;
  rank_ = rank;
  GetBufferManager()->SetRank(rank_);
  GetPerfProfiler()->SetRank(rank_);

  // auto create matmul layers
  matmul_layer_factory_ =
      std::make_shared<MatMulLayerFactory<T>>(shared_matmul_workspace_buffer_, model_config_, rank_, context_);

  KLLM_LOG_DEBUG << "Working mode info, is_standalone:" << context_->IsStandalone()
                 << ", is_chief:" << context_->IsChief();
}

template <typename T>
CommonModel<T>::~CommonModel() {}

template <typename T>
void CommonModel<T>::InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight) {
  GetBlockManager()->SetDeviceId(rank_);

  prefix_caching_enabled_ = Singleton<Environment>::GetInstance()->IsPrefixCachingEnabled();
  speculative_decoding_enabled_ = Singleton<Environment>::GetInstance()->IsSpeculativeDecodingEnabled();

  Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline_config_);
  Singleton<Environment>::GetInstance()->GetAttnBackendConfig(attn_backend_config_);

  model_run_config_ = model_run_config;

  // Note: better get return_hidden_states flag from RunConfig
  model_run_config_.return_hidden_states = Singleton<Environment>::GetInstance()->IsMTPEnabled();

  layer_num_on_node_ = pipeline_config_.upper_layer_idx - pipeline_config_.lower_layer_idx + 1;
  if (pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(model_config_.num_layer)) {
    layer_num_on_node_ += pipeline_config_.upper_nextn_layer_idx - pipeline_config_.lower_nextn_layer_idx + 1;
  }

  vocab_size_ = model_config_.vocab_size;
  vocab_size_pad_ =
      DivRoundUp(model_config_.vocab_size, model_config_.tensor_para_size) * model_config_.tensor_para_size;

  const int head_num = model_config_.head_num;
  const int size_per_head = model_config_.size_per_head;
  const size_t hidden_units = size_per_head * head_num;
  const int tensor_para_size = model_config_.tensor_para_size;
  int rotary_embedding = model_config_.rotary_embedding;
  const size_t head_num_per_tp = head_num / tensor_para_size;
  const int num_kv_heads_per_tp = model_config_.num_key_value_heads / tensor_para_size;
  const size_t stride_size = (head_num_per_tp + num_kv_heads_per_tp * 2) * size_per_head;
  int max_position_embeddings = model_config_.max_position_embeddings;
  const float rope_theta = model_config_.rope_theta;

  qkv_pitch_ = (head_num_per_tp + num_kv_heads_per_tp * 2) * size_per_head * sizeof(T);
  q_pitch_ = head_num_per_tp * size_per_head * sizeof(T);
  kv_pitch_ = num_kv_heads_per_tp * size_per_head * sizeof(T);

  BlockManagerConfig block_manager_config;
  STATUS_CHECK_FAILURE(Singleton<Environment>::GetInstance()->GetBlockManagerConfig(block_manager_config));

  const size_t max_token_num = model_config_.max_scheduler_token_num;
  const size_t max_batch_size = model_config_.max_batch_size;
  KLLM_LOG_DEBUG << fmt::format("Max Batch Size = {}, Max Seq Len = {}, Max Token Num = {}",
                                model_config_.max_batch_size, model_config_.max_token_num, max_token_num);

  size_t inter_size_per_tp = model_config_.inter_size / tensor_para_size;
  if (model_config_.has_shared_experts) {
    size_t shared = model_config_.moe_config.shared_expert_inter_size / tensor_para_size;
    inter_size_per_tp = std::max(inter_size_per_tp, shared);
  }

  size_t max_dim =
      std::max(std::max((head_num_per_tp + 2 * num_kv_heads_per_tp) * size_per_head, hidden_units), inter_size_per_tp);

  if (model_config_.use_mla) {
    uint32_t qk_nope_head_dim = model_config_.mla_config.qk_nope_head_dim;
    uint32_t qk_rope_head_dim = model_config_.mla_config.qk_rope_head_dim;
    uint32_t v_head_dim = model_config_.mla_config.v_head_dim;
    uint32_t kv_lora_rank = model_config_.mla_config.kv_lora_rank;

    max_dim = std::max(std::max(max_dim, head_num_per_tp * v_head_dim), head_num_per_tp * qk_nope_head_dim);

    size_t mla_attn_wrapper_size =
        std::max((qk_nope_head_dim * 3 + qk_rope_head_dim * 2), (v_head_dim + qk_nope_head_dim + qk_rope_head_dim * 3));
    size_t mla_absorb_size = (kv_lora_rank + qk_rope_head_dim) * 2;
    max_dim = std::max(max_dim, head_num_per_tp * mla_attn_wrapper_size);
    max_dim = std::max(max_dim, head_num_per_tp * mla_absorb_size);
    KLLM_LOG_INFO << fmt::format("inter_size_per_tp = {}, head_num_per_tp = {}, v_head_dim = {}, qk_nope_head_dim = {}",
                                 inter_size_per_tp, head_num_per_tp, v_head_dim, qk_nope_head_dim);
  }
  const size_t hidden_buffer_size = std::max(max_batch_size * vocab_size_pad_, max_token_num * max_dim);
  const size_t residual_buffer_size = max_token_num * hidden_units;
  // `shared_buffer_` is shared by `gated_buffer_`, `reduce_buffer_` and `paged_buffer_`.
  const size_t shared_buffer_size = max_token_num * std::max(inter_size_per_tp, hidden_units * 2);

  KLLM_LOG_INFO << fmt::format("max_batch_size = {}, max_token_num = {}, hidden_units = {}, max_dim = {}",
                               max_batch_size, max_token_num, hidden_units, max_dim);
  const DataType weight_type = model_config_.weight_data_type;
  // TODO(karlluo): all create tensor used dynamic memory pool
  STATUS_CHECK_FAILURE(CreateBufferTensor(hidden_buffer_0_[0], {hidden_buffer_size}, weight_type));
  STATUS_CHECK_FAILURE(CreateBufferTensor(hidden_buffer_1_[0], {hidden_buffer_size}, weight_type));
  STATUS_CHECK_FAILURE(CreateBufferTensor(shared_buffer_[0], {shared_buffer_size}, weight_type));
  STATUS_CHECK_FAILURE(CreateBufferTensor(mtp_hidden_buffer_[0], {2 * max_token_num, hidden_units}, weight_type));

  // For distributed mode, the device buffer is used directly.
  if (context_->IsStandalone()) {
    STATUS_CHECK_FAILURE(CreateBufferTensor(residual_buffer_[0], {residual_buffer_size}, weight_type));
  }

  float scale_factor = model_config_.rope_scaling_factor_config.factor;

#ifdef ENABLE_CUDA
  if (Singleton<Environment>::GetInstance()->IsCudagraphEnabled()) {
    KLLM_LOG_INFO << "rank: " << rank_ << " start to create cudagraph runner";
    cudagraph_runner = std::make_shared<CudaGraphRunner>();
    is_cudagraph_enabled = true;
    // current only support max_batch_size = 1
    size_t cudagraph_buffer_size = std::max(2 * vocab_size_pad_, max_token_num * max_dim);
    STATUS_CHECK_FAILURE(CreateBufferTensor(cuda_graph_input_[0], {cudagraph_buffer_size}, weight_type));
    STATUS_CHECK_FAILURE(CreateBufferTensor(cuda_graph_output_[0], {cudagraph_buffer_size}, weight_type));
  }
#endif
  std::unordered_set<std::string> possible_rope_types = {"su", "longrope", "llama3"};
  if (possible_rope_types.find(model_config_.rope_scaling_factor_config.type) == possible_rope_types.end() &&
      !model_config_.rope_scaling_factor_config.has_alpha) {
    if (model_config_.rope_scaling_factor_config.type == "yarn") {
      max_position_embeddings = model_config_.rope_scaling_factor_config.original_max_position_embeddings;
      if (model_config_.rope_scaling_factor_config.use_deepseek_yarn) {
        rotary_embedding = model_config_.mla_config.qk_rope_head_dim;
      }
    }
    STATUS_CHECK_FAILURE(
        CreateBufferTensor(cos_sin_cache_tensor_,
                           {static_cast<size_t>(max_position_embeddings) * static_cast<size_t>(scale_factor),
                            static_cast<size_t>(rotary_embedding)},
                           weight_type));
  } else {
    STATUS_CHECK_FAILURE(CreateBufferTensor(
        cos_sin_cache_tensor_, {static_cast<size_t>(rotary_embedding), static_cast<size_t>(max_position_embeddings)},
        weight_type));
  }

  // TODO(karlluo): we needn't tensor's shape to transfer attribute
  STATUS_CHECK_FAILURE(CreateBufferTensor(forward_shape_, {1}, TYPE_INT32));

  KLLM_LOG_DEBUG << "Total buffer tensors memory used: " << (GetBufferTensorsMemoryUsed() >> 20) << " MB";

  // Initialize instances for each layer.
  emb_lookup_layer_ = std::make_shared<EmbLookupLayer<T>>();
  if (model_run_config_.position_encoding == PositionEncoding::LEARNED_ABSOLUTE) {
    Tensor position_weight = base_weight->GetModelWeights("model.embed_positions.weight");
    emb_lookup_layer_->Init({static_cast<T>(model_run_config_.emb_scale), position_weight.GetPtr<void>()}, context_,
                            rank_);
  } else {
    emb_lookup_layer_->Init({}, context_, rank_);
  }

  cpu_emb_lookup_layer_ = std::make_shared<CpuEmbLookupLayer<T>>();
  cpu_emb_lookup_layer_->Init({}, context_, rank_);

  layernorm_layer_ = std::make_shared<LayernormLayer<T>>();
  layernorm_layer_->Init({model_config_.layernorm_eps}, context_, rank_);

  add_layer_ = std::make_shared<AddLayer<T>>();
  add_layer_->Init({}, context_, rank_);

  silu_mul_layer_ = std::make_shared<SiluMulLayer<T>>();
  silu_mul_layer_->Init({}, context_, rank_);

  // create matmul layer
  CreateProjLayer(base_weight);

  assemble_tokens_hidden_layer_ = std::make_shared<AssembleTokensHiddenLayer<T>>();
  assemble_tokens_hidden_layer_->Init({}, context_, rank_);

  cast_layer_ = std::make_shared<CastLayer<T>>();
  cast_layer_->Init({}, context_, rank_);

  input_refit_layer_ = std::make_shared<InputRefitLayer<T>>();
  input_refit_layer_->Init({}, context_, rank_);

  mtp_concat_layer_ = std::make_shared<ConcatLayer<T>>();
  mtp_concat_layer_->Init({size_t{1}}, context_, rank_);

#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layer_ = std::make_shared<SetTorchStreamLayer<T>>();
  set_torch_stream_layer_->Init({}, context_, rank_);
#endif

  model_input_ = std::make_shared<ModelInput>(model_config_, rank_, context_);

  STATUS_CHECK_FAILURE(CreateTensor(flag_tensor_, {1}, TYPE_BOOL, rank_, MemoryDevice::MEMORY_HOST));

  if (Singleton<Environment>::GetInstance()->EmbedTokensUseCpu()) {
    STATUS_CHECK_FAILURE(CreateTensor(cpu_input_tokens_tensor_, model_input_->input_ids.shape,
                                      model_input_->input_ids.dtype, rank_, MemoryDevice::MEMORY_HOST));
    STATUS_CHECK_FAILURE(CreateTensor(cpu_tokens_emb_tensor_, {model_input_->input_ids.shape[0] * hidden_units},
                                      model_input_->input_ids.dtype, rank_, MemoryDevice::MEMORY_HOST));
  }
  model_output_ = std::make_shared<ModelOutput>(max_batch_size, vocab_size_pad_, rank_, context_, residual_buffer_size,
                                                weight_type);

  // Model communicator is only required when tp size is greater than 1.
  if (tensor_para_size > 1) {
    // Currently, custom all reduce is only enabled when `tp == 2`, so the `hidden_buffer_0_` will not be used.
    model_communicator_ = std::make_shared<ModelCommunicator<T>>(/* buffer */ &hidden_buffer_0_[0],
                                                                 /* input */ &reduce_buffer_[0], rank_, context_);
  } else {
    model_communicator_ = nullptr;
  }

  if (!model_config_.use_mla) {
    uint32_t qk_nope_head_dim = 0;
    uint32_t v_head_dim = 0;
    uint32_t qk_rope_head_dim = 0;
    uint32_t q_lora_rank = 0;
    uint32_t kv_lora_rank = 0;
    flash_attention_layers_.resize(layer_num_on_node_);
    paged_attention_layers_.resize(layer_num_on_node_);
    void* cos_sin_cache_ptr = cos_sin_cache_tensor_.GetPtr<void>();
    for (int idx = 0; idx < layer_num_on_node_; ++idx) {
      flash_attention_layers_[idx] = CreateAttentionLayer<T, FlashAttentionLayer>(GetBlockManager()->GetDtype());
      paged_attention_layers_[idx] = CreateAttentionLayer<T, PagedAttentionLayer>(GetBlockManager()->GetDtype());
      // NOTE(karlluo): acsends's image g++ is 9.4.0, it do not support convert from ‘<brace-enclosed initializer list>’
      // to ‘std::vector<std::any>’ so we use push back to make it work.
      std::vector<std::any> attention_param;
      attention_param.push_back(model_config_.layernorm_eps);  // for q k layernorm
      attention_param.push_back(model_config_.use_qk_norm);
      attention_param.push_back(idx);
      attention_param.push_back(layer_num_on_node_);
      attention_param.push_back(max_position_embeddings);
      attention_param.push_back(static_cast<int>(head_num_per_tp));
      attention_param.push_back(num_kv_heads_per_tp);
      attention_param.push_back(size_per_head);
      attention_param.push_back(static_cast<int>(stride_size));
      attention_param.push_back(tensor_para_size);
      attention_param.push_back(GetBlockManager()->GetDtype());
      attention_param.push_back(model_config_.k_scales[idx + pipeline_config_.lower_layer_idx]);
      attention_param.push_back(model_config_.v_scales[idx + pipeline_config_.lower_layer_idx]);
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
      flash_attention_param.push_back(model_input_->mrotary_section_tensor.GetPtr<const int>());
      paged_attention_param.push_back(false);
      flash_attention_layers_[idx]->Init(flash_attention_param, context_, rank_);
      paged_attention_layers_[idx]->Init(paged_attention_param, context_, rank_);
    }
  }
}

template <typename T>
float* CommonModel<T>::GetLogitsPtr() {
  GetBlockManager()->SetDeviceId(rank_);
  return model_output_->logits_tensor.GetPtr<float>();
}

template <typename T>
Status CommonModel<T>::CreateProjLayer(std::shared_ptr<BaseWeight>& base_weight) {
  DataType weight_type = model_config_.weight_data_type;
  DataType input_type = weight_type;
  DataType output_type = weight_type;

  std::string layer_prefix = fmt::format("model.layers.{}", pipeline_config_.lower_layer_idx);
  if (!model_config_.use_mla) {
    attn_qkv_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(
        base_weight, layer_prefix + ".self_attn.query_key_value.weight", weight_type, input_type, output_type,
        model_config_.quant_config.backend, {});
  }
  attn_o_proj_layer_ =
      matmul_layer_factory_->AutoCreateLayer(base_weight, layer_prefix + ".self_attn.o_proj.weight", weight_type,
                                             input_type, output_type, model_config_.quant_config.backend, {});

  if (!model_config_.is_moe ||
      (static_cast<int16_t>(model_config_.moe_config.first_k_dense_replace) - 1) >= pipeline_config_.lower_layer_idx) {
    mlp_gate_proj_layer_ =
        matmul_layer_factory_->AutoCreateLayer(base_weight, layer_prefix + ".mlp.gate_proj.weight", weight_type,
                                               input_type, output_type, model_config_.quant_config.backend, {});
    // Only gated activation has up_proj.
    if (base_weight->GetModelWeights(layer_prefix + ".mlp.up_proj.weight").GetBlockId() >= 0) {
      mlp_up_proj_layer_ =
          matmul_layer_factory_->AutoCreateLayer(base_weight, layer_prefix + ".mlp.up_proj.weight", weight_type,
                                                 input_type, output_type, model_config_.quant_config.backend, {});
    } else {
      mlp_up_proj_layer_ = nullptr;
    }
    mlp_down_proj_layer_ =
        matmul_layer_factory_->AutoCreateLayer(base_weight, layer_prefix + ".mlp.down_proj.weight", weight_type,
                                               input_type, output_type, model_config_.quant_config.backend, {});
  }

  if (pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(model_config_.num_layer)) {
    mtp_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(
        base_weight, fmt::format("model.layers.{}.eh_proj.weight", pipeline_config_.lower_nextn_layer_idx), weight_type,
        input_type, output_type, model_config_.quant_config.backend, {});
  }

  if (context_->IsChief()) {
    lm_head_proj_layer_ = matmul_layer_factory_->AutoCreateLayer(base_weight, "lm_head.weight", weight_type, input_type,
                                                                 output_type, model_config_.quant_config.backend, {});
  }

#ifdef ENABLE_ACL
  attn_qkv_proj_layer_->Init({}, context_, rank_);
  attn_o_proj_layer_->Init({}, context_, rank_);
  mlp_gate_proj_layer_->Init({}, context_, rank_);
  if (mlp_up_proj_layer_) {
    mlp_up_proj_layer_->Init({}, context_, rank_);
  }
  mlp_down_proj_layer_->Init({}, context_, rank_);

  if (context_->IsChief()) {
    lm_head_proj_layer_->Init({}, context_, rank_);
  }
#endif

  return Status();
}

template <typename T>
Status CommonModel<T>::AddAttentionPrefixCache() {
  // The input shape for Flash Attention must match the actual token_num, which includes the lengths of both prefix and
  // speculative tokens
  // The mmha_prefix_input reserves space for all tokens. Here, the tokens from mmha_origin_input are copied to their
  // corresponding positions in mmha_prefix_input. For the remaining tokens in mmha_prefix_input, their key-value (KV)
  // pairs will be copied from the KV cache during Flash Attention, while the query (Q) can remain unused.
  const auto& mmha_origin_input = hidden_buffer_0_[0];  // [token_num_without_prefix, hidden]
  auto& mmha_prefix_input = hidden_buffer_1_[0];        // [token_num_with_prefix, hidden]
  size_t total_token_num = 0;                           // 包含prefix、speculate的实际token总数
  const size_t dtype_size = GetTypeSize(mmha_origin_input.dtype);
  const size_t size_per_token = mmha_origin_input.shape[1] * dtype_size;
  for (size_t idx = 0; idx < model_input_->batch_size; ++idx) {
    const size_t src_offset =
        (model_input_->input_offset_list[idx] - model_input_->input_prefix_list[idx]) * size_per_token;
    const size_t input_length = model_input_->input_offset_list[idx + 1] - model_input_->input_offset_list[idx];
    const size_t prefix_length = model_input_->input_prefix_list[idx + 1] - model_input_->input_prefix_list[idx];
    const size_t copy_size = (input_length - prefix_length) * size_per_token;
    const size_t dst_offset = (model_input_->input_offset_list[idx] + prefix_length) * size_per_token;

    // Copy all single token requests to shared_buffer and then break.
    // Here we assume all the single-token requires are organized after multi_token requests.
    if (idx >= model_input_->multi_token_request_num && model_input_->single_token_request_num > 0) {
      MemcpyAsync(shared_buffer_[0].GetPtr<void>(), mmha_origin_input.GetPtr<void>() + src_offset,
                  copy_size * model_input_->single_token_request_num, MEMCPY_DEVICE_TO_DEVICE,
                  context_->GetComputeStreams()[rank_]);
      shared_buffer_[0].shape = {copy_size / dtype_size, model_input_->single_token_request_num};
      total_token_num += model_input_->single_token_request_num;
      break;
    }
    // Copy multi tokens
    MemcpyAsync(mmha_prefix_input.GetPtr<void>() + dst_offset, mmha_origin_input.GetPtr<void>() + src_offset, copy_size,
                MEMCPY_DEVICE_TO_DEVICE, context_->GetComputeStreams()[rank_]);
    total_token_num += input_length;
  }
  mmha_prefix_input.shape = {total_token_num, mmha_origin_input.shape[1]};
  mmha_prefix_input.dtype = mmha_origin_input.dtype;
  StreamSynchronize(context_->GetComputeStreams()[rank_]);

  std::swap(hidden_buffer_1_, hidden_buffer_0_);
  return Status();
}

template <typename T>
Status CommonModel<T>::RemoveAttentionPrefixCache() {
  // After the completion of MMHA inference, copy the data from the MMHA output results,
  // excluding the Prefix Cache section, and continue with the subsequent inference.
  auto& mmha_prefix_output = hidden_buffer_0_[0];
  auto& mmha_output = hidden_buffer_1_[0];
  auto attention_input_shape = hidden_buffer_1_[0].shape;
  size_t total_token_num_without_prefix = 0;
  size_t dst_offset = 0;
  size_t src_offset = 0;
  size_t dtype_size = GetTypeSize(mmha_prefix_output.dtype);
  size_t size_per_token = mmha_prefix_output.shape[1] * dtype_size;
  for (size_t idx = 0; idx < model_input_->multi_token_request_num; ++idx) {
    size_t prefix_length = model_input_->input_prefix_list[idx + 1] - model_input_->input_prefix_list[idx];
    size_t input_length = model_input_->input_offset_list[idx + 1] - model_input_->input_offset_list[idx];
    src_offset += prefix_length * size_per_token;
    size_t copy_size = size_per_token * (input_length - prefix_length);

    MemcpyAsync(mmha_output.GetPtr<void>() + dst_offset, mmha_prefix_output.GetPtr<void>() + src_offset, copy_size,
                MEMCPY_DEVICE_TO_DEVICE, context_->GetComputeStreams()[rank_]);
    src_offset += copy_size;
    dst_offset += copy_size;
    total_token_num_without_prefix += input_length - prefix_length;
  }
  mmha_output.shape = {total_token_num_without_prefix, mmha_prefix_output.shape[1]};
  mmha_output.dtype = mmha_prefix_output.dtype;
  if (model_input_->single_token_request_num > 0) {
    MemcpyAsync(hidden_buffer_0_[0].GetPtr<void>() + shared_buffer_[0].GetTotalBytes() /
                                                         model_input_->single_token_request_num *
                                                         total_token_num_without_prefix,
                shared_buffer_[0].GetPtr<void>(), shared_buffer_[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                context_->GetComputeStreams()[rank_]);
    hidden_buffer_0_[0].shape = {total_token_num_without_prefix + model_input_->single_token_request_num,
                                 attention_input_shape[1]};
  }
  StreamSynchronize(context_->GetComputeStreams()[rank_]);

  std::swap(hidden_buffer_1_, hidden_buffer_0_);
  return Status();
}

template <typename T>
Status CommonModel<T>::FlashAttentionForward(const int layer_idx) {
  // Flash Attention requires the input shape to match the actual token length. When dealing with prefix_cache or
  // speculative decoding, it is necessary to first fill in the missing parts
  const bool reuse_prefix_caching = prefix_caching_enabled_ || speculative_decoding_enabled_;

  if (!attn_backend_config_.enable_blocked_multi_token_forwarding_kv && reuse_prefix_caching) {
    AddAttentionPrefixCache();
  }

#ifdef ENABLE_CUDA
  STATUS_CHECK_RETURN(flash_attention_layers_[layer_idx - pipeline_config_.lower_layer_idx]->Forward(
      {hidden_buffer_0_[0],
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
       flag_tensor_,
       model_input_->layer_kv_cache_ptr_tensor,        // Used for blocked_prefill.
       model_input_->multi_token_request_block_table,  // Used for blocked_prefill.
       model_input_->input_without_prefix_uint64_tensor},
      hidden_buffer_1_));
#elif defined(ENABLE_ACL)

  // inference on NPU with ATB
  STATUS_CHECK_RETURN(flash_attention_layers_[layer_idx - pipeline_config_.lower_layer_idx]->Forward(
      {hidden_buffer_0_[0], model_input_->rotary_embedding_pos, model_input_->layers_slot_mapping,
       model_input_->k_cache_blocks_base, model_input_->v_cache_blocks_base, model_input_->seq_len_host, forward_shape_,
       model_input_->atb_attention_attr},
      hidden_buffer_1_));
#endif
  std::swap(hidden_buffer_1_, hidden_buffer_0_);

  if (!attn_backend_config_.enable_blocked_multi_token_forwarding_kv && reuse_prefix_caching) {
    RemoveAttentionPrefixCache();
  }

  return Status();
}

template <typename T>
Status CommonModel<T>::PagedAttentionForward(const int layer_idx) {
#ifdef ENABLE_CUDA
  if (is_cudagraph_enabled && model_input_->is_cudagraph_batchsize_matched) {
    STATUS_CHECK_RETURN(paged_attention_layers_[layer_idx - pipeline_config_.lower_layer_idx]->Forward(
        {
            hidden_buffer_0_[0], model_input_->input_length_int32_tensor, model_input_->kv_list,
            model_input_->kv_cache_offset_tensor, model_input_->rotary_embedding_pos,
            model_input_->rotary_embedding_mask, model_input_->kv_cache_buffer, forward_shape_,
            paged_buffer_[0],        /* workspace */
            query_layernorm_weight_, /* for use_qk_norm */
            key_layernorm_weight_,   /* for use_qk_norm */
        },
        cuda_graph_input_));
  } else {
    STATUS_CHECK_RETURN(paged_attention_layers_[layer_idx - pipeline_config_.lower_layer_idx]->Forward(
        {hidden_buffer_0_[0], model_input_->input_length_int32_tensor, model_input_->kv_list,
         model_input_->kv_cache_offset_tensor, model_input_->rotary_embedding_pos, model_input_->rotary_embedding_mask,
         model_input_->kv_cache_buffer, forward_shape_, paged_buffer_[0], /* workspace */
         query_layernorm_weight_,                                         /* for use_qk_norm */
         key_layernorm_weight_,                                           /* for use_qk_norm */
         // blocked_multi_token_forwarding_kv
         model_input_->layer_kv_cache_ptr_tensor, model_input_->single_token_request_block_table},
        hidden_buffer_1_));
    std::swap(hidden_buffer_1_, hidden_buffer_0_);
  }
#elif defined(ENABLE_ACL)
  // inference on NPU with ATB
  STATUS_CHECK_RETURN(paged_attention_layers_[layer_idx - pipeline_config_.lower_layer_idx]->Forward(
      {hidden_buffer_0_[0], model_input_->rotary_embedding_pos, model_input_->layers_slot_mapping,
       model_input_->layers_block_table, model_input_->k_cache_blocks_base, model_input_->v_cache_blocks_base,
       model_input_->seq_len_host, forward_shape_, model_input_->atb_attention_attr},
      hidden_buffer_1_));
  std::swap(hidden_buffer_1_, hidden_buffer_0_);
#endif
  return Status();
}

template <typename T>
Status CommonModel<T>::LayerNormForward(const std::string& layer_name,
                                        std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                        const std::vector<Tensor>& layernorm_input,
                                        std::vector<Tensor>& layernorm_output) {
  Tensor layernorm_weight = base_weight->GetModelWeights(layer_name);
  STATUS_CHECK_RETURN(layernorm_layer_->Forward({layernorm_input[0], layernorm_weight}, layernorm_output));
  return Status();
}

template <typename T>
Status CommonModel<T>::CommonAttnOut(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight) {
  Tensor attn_o_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.o_proj.weight", layer_idx));

  if (model_communicator_) {
    // Put output to `reduce_buffer_` to ensure that the input for custom reduce sum is always in `reduce_buffer_`.
    if (is_cudagraph_enabled && model_input_->is_cudagraph_batchsize_matched) {
      STATUS_CHECK_RETURN(attn_o_proj_layer_->Forward({cuda_graph_input_[0], attn_o_proj_weight}, reduce_buffer_));
    } else {
      STATUS_CHECK_RETURN(attn_o_proj_layer_->Forward({hidden_buffer_0_[0], attn_o_proj_weight}, reduce_buffer_));
    }
  } else {
    if (is_cudagraph_enabled && model_input_->is_cudagraph_batchsize_matched) {
      STATUS_CHECK_RETURN(attn_o_proj_layer_->Forward({cuda_graph_input_[0], attn_o_proj_weight}, cuda_graph_output_));
    } else {
      STATUS_CHECK_RETURN(attn_o_proj_layer_->Forward({hidden_buffer_0_[0], attn_o_proj_weight}, hidden_buffer_1_));
      std::swap(hidden_buffer_1_, hidden_buffer_0_);
    }
  }
  return Status();
}

template <typename T>
Status CommonModel<T>::CommonAllReduce(const bool is_multi_token_forward) {
  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!context_->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(model_output_->compute_ready_event, context_->GetComputeStreams()[rank_]);
    StreamWaitEvent(context_->GetCommStreams()[rank_], model_output_->compute_ready_event);
  }

  // Attn AllReduceSum
  if (model_communicator_) {
    model_communicator_->ReduceSum(reduce_buffer_, hidden_buffer_0_, is_multi_token_forward, true);
  }
  return Status();
}

template <typename T>
Status CommonModel<T>::CommonAttention(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                       const std::vector<Tensor>& attention_input, const bool is_multi_token_forward) {
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  std::vector<Tensor> empty_tensors;
  set_torch_stream_layer_->Forward(empty_tensors, empty_tensors);
#endif
  // Attn proj MatMul
  Tensor attn_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.query_key_value.weight", layer_idx));
  STATUS_CHECK_RETURN(attn_qkv_proj_layer_->Forward({attention_input[0], attn_proj_weight}, hidden_buffer_1_));
  if (model_run_config_.qkv_add_bias) {
    Tensor attn_proj_bias =
        base_weight->GetModelWeights(fmt::format("model.layers.{}.self_attn.query_key_value.bias", layer_idx));
    STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_1_[0], attn_proj_bias}, hidden_buffer_1_));
  }
  std::swap(hidden_buffer_1_, hidden_buffer_0_);

  // MMHA Flash/Paged Attention
  if (!model_input_->is_cudagraph_capture_request && layer_idx == 0) {
    // only need sync in the first layer
    StreamWaitEvent(context_->GetComputeStreams()[rank_], model_input_->kvcache_offset_event);
    StreamWaitEvent(context_->GetComputeStreams()[rank_], model_input_->rotary_embedding_event);
  }
  if (model_input_->multi_token_request_num) {
    FlashAttentionForward(layer_idx);
    if (model_input_->single_token_request_num) {
      std::swap(hidden_buffer_1_, hidden_buffer_0_);
    }
  }

  if (model_input_->single_token_request_num) {
    PagedAttentionForward(layer_idx);
  }

#ifdef ENABLE_CUDA
  if (is_cudagraph_enabled) {
    std::string cudagraph_batch_size = fmt::format("{}_{}", model_input_->input_ids.shape[0], layer_idx);
    if (model_input_->is_cudagraph_capture_request && !is_multi_token_forward &&
        cudagraph_runner->captured_batch_sizes.find(cudagraph_batch_size) ==
            cudagraph_runner->captured_batch_sizes.end()) {
      KLLM_LOG_DEBUG << "rank: " << rank_ << "cudagraph start to capture batch size " << cudagraph_batch_size;
      cudagraph_runner->BeginCapture(context_->GetComputeStreams()[rank_].Get(), rank_);
      cudagraph_runner->captured_batch_sizes.insert(cudagraph_batch_size);
      cudagraph_runner->is_capturing_graph = true;
    }
    if (!is_multi_token_forward && cudagraph_runner->CheckIfGraphExec(cudagraph_batch_size)) {
      cudagraph_runner->LaunchGraph(cudagraph_batch_size, context_->GetComputeStreams()[rank_].Get());
      return Status();
    }
  }
#endif
  // Attn o_proj MatMul
  CommonAttnOut(layer_idx, base_weight);
  // AllReduce Sum
  CommonAllReduce(is_multi_token_forward);

#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layer_->Clear();
#endif
  return Status();
}

template <typename T>
Status CommonModel<T>::CommonMlp(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                 const std::vector<Tensor>& mlp_input, const bool is_multi_token_forward) {
  // Mlp gate_proj MatMul
  Tensor gate_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.gate_proj.weight", layer_idx));
  STATUS_CHECK_RETURN(mlp_gate_proj_layer_->Forward({mlp_input[0], gate_proj_weight}, hidden_buffer_1_));

  // Mlp up_proj MatMul 由于 gate_proj 与 up_proj 为并行关系,因此此处使用额外空间存储 matmul 结果
  Tensor up_proj_weight = base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.up_proj.weight", layer_idx));
  STATUS_CHECK_RETURN(mlp_up_proj_layer_->Forward({mlp_input[0], up_proj_weight}, gated_buffer_));

  std::swap(hidden_buffer_1_, hidden_buffer_0_);

  // Activation is an in-place operation, just put the output in `hidden_buffer_0_`, the same as the input.
  STATUS_CHECK_RETURN(silu_mul_layer_->Forward({hidden_buffer_0_[0], gated_buffer_[0]}, hidden_buffer_0_));

  // Mlp down_proj MatMul
  Tensor down_proj_weight =
      base_weight->GetModelWeights(fmt::format("model.layers.{}.mlp.down_proj.weight", layer_idx));
  if (model_communicator_) {
    // Put output to `reduce_buffer_` to ensure that the input for custom reduce sum is always in `reduce_buffer_`.
    STATUS_CHECK_RETURN(mlp_down_proj_layer_->Forward({hidden_buffer_0_[0], down_proj_weight}, reduce_buffer_));

  } else {
    STATUS_CHECK_RETURN(mlp_down_proj_layer_->Forward({hidden_buffer_0_[0], down_proj_weight}, hidden_buffer_1_));
    std::swap(hidden_buffer_1_, hidden_buffer_0_);
  }
  // AllReduce Sum
  CommonAllReduce(is_multi_token_forward);

  return Status();
}

template <typename T>
Status CommonModel<T>::CommonDecoderPreNorm(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                            const bool is_multi_token_forward) {
  KLLM_CHECK_WITH_INFO(model_run_config_.layernorm_position == LayerNormPosition::PRE_NORM,
                       "CommonDecoderPreNorm should be called by pre norm models");

  // Copy to residual_buffer_ if first layer and not chief.
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferRef();
  if (!context_->IsChief() && layer_idx == pipeline_config_.lower_layer_idx) {
    Status status = RecvHiddenUnits(rank_ == 0);
    if (!status.OK()) {
      KLLM_LOG_ERROR << status.ToString();
    }

    CopyFromHiddenUnitBuffer(residual_buffer[0], GetCurrentHiddenUnitBuffer());
  }

  // Pre attn layernorm
  // Pre layernorm uses layernorm input for residual connection.
  LayerNormForward(fmt::format("model.layers.{}.input_layernorm.weight", layer_idx), base_weight, residual_buffer,
                   hidden_buffer_0_);

  // Common attention
  STATUS_CHECK_RETURN(CommonAttention(layer_idx, base_weight, hidden_buffer_0_, is_multi_token_forward));

  // If this is cudagraph request, then graph is replayed, no need to do following steps
  if (is_cudagraph_enabled && !is_multi_token_forward && model_input_->is_cudagraph_batchsize_matched &&
      !model_input_->is_cudagraph_capture_request) {
    return Status();
  }

  // Attn residual add
  // Cudagraph capture request requires fixed address I/O tensor
  if (!model_communicator_ && is_cudagraph_enabled && model_input_->is_cudagraph_batchsize_matched) {
    STATUS_CHECK_RETURN(add_layer_->Forward({cuda_graph_output_[0], residual_buffer[0]}, residual_buffer));
  } else {
    STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_0_[0], residual_buffer[0]}, residual_buffer));
  }

  // Pre mlp layernorm
  // Pre layernorm uses layernorm input for residual connection.
  LayerNormForward(fmt::format("model.layers.{}.post_attention_layernorm.weight", layer_idx), base_weight,
                   residual_buffer, hidden_buffer_0_);

  // Common mlp
  STATUS_CHECK_RETURN(CommonMlp(layer_idx, base_weight, hidden_buffer_0_, is_multi_token_forward));

  // Mlp residual add
  STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_0_[0], residual_buffer[0]}, residual_buffer));

  // Copy to hidden_unit_buffer if last layer and not standalone.
  if (!context_->IsStandalone() && layer_idx == pipeline_config_.upper_layer_idx) {
    CopyToHiddenUnitBuffer(GetCurrentHiddenUnitBuffer(), residual_buffer[0]);
  }

#ifdef ENABLE_CUDA
  if (is_cudagraph_enabled && cudagraph_runner->is_capturing_graph) {
    cudaGraphExec_t graph_exec = cudagraph_runner->EndCapture(context_->GetComputeStreams()[rank_].Get(), rank_);
    std::string cudagraph_batch_size = fmt::format("{}_{}", model_input_->input_ids.shape[0], layer_idx);
    KLLM_LOG_DEBUG << "rank: " << rank_ << "cudagraph end to capture batch size " << cudagraph_batch_size;
    cudagraph_runner->SetGraphInstance(cudagraph_batch_size, graph_exec);
    cudagraph_runner->is_capturing_graph = false;
  }
#endif

  return Status();
}

template <typename T>
Status CommonModel<T>::CommonDecoderPostNorm(const int layer_idx, std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                             const bool is_multi_token_forward) {
  KLLM_CHECK_WITH_INFO(model_run_config_.layernorm_position == LayerNormPosition::POST_NORM,
                       "CommonDecoderPostNorm should be called by post norm models");

  // Copy to residual_buffer_ if first layer and not chief.
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferRef();
  if (!context_->IsChief() && layer_idx == pipeline_config_.lower_layer_idx) {
    Status status = RecvHiddenUnits(rank_ == 0);
    if (!status.OK()) {
      KLLM_LOG_ERROR << status.ToString();
    }

    CopyFromHiddenUnitBuffer(residual_buffer[0], GetCurrentHiddenUnitBuffer());
  }

  // Common attention
  // Post layernorm uses attention input for residual connection.
  STATUS_CHECK_RETURN(CommonAttention(layer_idx, base_weight, residual_buffer, is_multi_token_forward));

  // Attn residual add
  STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_0_[0], residual_buffer[0]}, hidden_buffer_0_));

  // Post attn layernorm
  LayerNormForward(fmt::format("model.layers.{}.input_layernorm.weight", layer_idx), base_weight, hidden_buffer_0_,
                   residual_buffer);

  // Common mlp
  // Post layernorm uses mlp input for residual connection.
  STATUS_CHECK_RETURN(CommonMlp(layer_idx, base_weight, residual_buffer, is_multi_token_forward));

  // Mlp residual add
  STATUS_CHECK_RETURN(add_layer_->Forward({hidden_buffer_0_[0], residual_buffer[0]}, hidden_buffer_0_));

  // Post mlp layernorm
  LayerNormForward(fmt::format("model.layers.{}.post_attention_layernorm.weight", layer_idx), base_weight,
                   hidden_buffer_0_, residual_buffer);

  // Copy to hidden_unit_buffer if last layer and not standalone.
  if (!context_->IsStandalone() && layer_idx == pipeline_config_.upper_layer_idx) {
    CopyToHiddenUnitBuffer(GetCurrentHiddenUnitBuffer(), residual_buffer[0]);
  }

  return Status();
}

template <typename T>
Status CommonModel<T>::EmbedTokensUseCpu(Tensor& embedding_weight, std::vector<ForwardRequest>& forward_reqs) {
  void* input_tokens_ptr = cpu_input_tokens_tensor_.GetPtr<void>();
  memcpy(input_tokens_ptr, model_input_->input_ids_cpu.data(), model_input_->input_ids_cpu.size() * sizeof(int));
  cpu_input_tokens_tensor_.shape = {model_input_->input_ids_cpu.size()};

  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferRef();
  cpu_emb_lookup_layer_->Forward({cpu_input_tokens_tensor_, cpu_tokens_emb_tensor_, embedding_weight}, residual_buffer);
  return Status();
}

template <typename T>
Status CommonModel<T>::EmbedTokensUseGpu(Tensor& embedding_weight) {
  // Wait the computation of input_ids.
  StreamWaitEvent(context_->GetComputeStreams()[rank_], model_input_->input_ids_event);

  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferRef();
  STATUS_CHECK_RETURN(emb_lookup_layer_->Forward({model_input_->input_ids, model_input_->input_offset_uint64_tensor,
                                                  model_input_->input_prefix_uint64_tensor, embedding_weight},
                                                 residual_buffer));

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!context_->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(model_output_->compute_ready_event, context_->GetComputeStreams()[rank_]);
    StreamWaitEvent(context_->GetCommStreams()[rank_], model_output_->compute_ready_event);
  }

  if (model_communicator_) {
    model_communicator_->AllGather({residual_buffer[0], hidden_buffer_1_[0]}, residual_buffer);
  }
  return Status();
}

template <typename T>
bool CommonModel<T>::UpdateResponse(std::vector<ForwardRequest>& forward_reqs, Tensor& output,
                                    const std::string& stage) {
  bool ret = true;
  int req_offset = 0;
  for (ForwardRequest& req : forward_reqs) {
    int output_token_num = req.forwarding_tokens->size();
    req_offset += output_token_num;
    if (!req.request_target) {
      ret = false;
      continue;
    }
    auto it = req.request_target->find(stage);
    if (it == req.request_target->end()) {
      ret = false;
      continue;
    }
    // Determine whether to exit early
    ret &= req.request_target->size() == req.response->size();
    if (rank_ != 0) continue;
    int output_len = 0;
    std::vector<std::pair<int, int>> slice_pos = it->second.slice_pos;
    // If specific token IDs are provided, add their positions to slice_pos.
    if (it->second.token_id.size() != 0) {
      std::set<int> token_id_set(it->second.token_id.begin(), it->second.token_id.end());
      for (int i = 0; i < output_token_num; i++) {
        if (token_id_set.count(req.forwarding_tokens->at(i)) > 0) {
          slice_pos.push_back({i, i});
        }
      }
    }
    // Calculate the total output length based on slice positions.
    for (auto [l, r] : slice_pos) {
      output_len += r - l + 1;
    }
    // Calculate the size of each chunk based on the output tensor's data type and shape.
    size_t chunk_size = GetTypeSize(output.dtype) * output.shape[1];
    // Update the response tensor with the sliced data.
    PythonTensor& ret_tensor = (*req.response)[stage];
    ret_tensor.shape = {static_cast<size_t>(output_len), output.shape[1]};
    ret_tensor.dtype = GetTypeString(output.dtype);
    ret_tensor.data.resize(output_len * chunk_size);
    output_len = 0;
    // Copy data from the output tensor to the output_data buffer based on slice positions.
    for (auto [l, r] : slice_pos) {
      MemcpyAsync(ret_tensor.data.data() + output_len * chunk_size,
                  output.GetPtr<void>() + (req_offset - output_token_num + l) * chunk_size, (r - l + 1) * chunk_size,
                  MEMCPY_DEVICE_TO_HOST, context_->GetComputeStreams()[rank_]);
      output_len += r - l + 1;
    }
    StreamSynchronize(context_->GetComputeStreams()[rank_]);
  }
  return ret;
}

template <typename T>
std::vector<Tensor>& CommonModel<T>::GetHiddenUnitBufferRef() {
  if (context_->IsStandalone()) {
    return residual_buffer_;
  }

#ifdef ENABLE_ACL
  if (model_input_->infer_stage == InferStage::STAGE_CONTEXT) {
    if (distributed_device_buffer_prefill_.empty()) {
      HiddenUnitDeviceBuffer* device_buffer = GetCurrentHiddenUnitBuffer();
      distributed_device_buffer_prefill_.push_back(device_buffer->prefill_tensors[rank_]);
    }

    return distributed_device_buffer_prefill_;
  } else {
#endif
    HiddenUnitDeviceBuffer* device_buffer = GetCurrentHiddenUnitBuffer();
    if (distributed_device_buffer_.empty()) {
      distributed_device_buffer_.push_back(device_buffer->tensors[rank_]);
    }

    return distributed_device_buffer_;
#ifdef ENABLE_ACL
  }
#endif
}

template <typename T>
Status CommonModel<T>::CopyFromHiddenUnitBuffer(Tensor& tensor, HiddenUnitDeviceBuffer* device_buffer) {
#ifdef ENABLE_ACL
  if (model_input_->infer_stage == InferStage::STAGE_CONTEXT) {
    tensor.shape = device_buffer->prefill_tensors[rank_].shape;
    tensor.dtype = device_buffer->prefill_tensors[rank_].dtype;
  } else {
#endif
    tensor.shape = device_buffer->tensors[rank_].shape;
    tensor.dtype = device_buffer->tensors[rank_].dtype;
#ifdef ENABLE_ACL
  }
#endif

  return Status();
}

template <typename T>
Status CommonModel<T>::CopyToHiddenUnitBuffer(HiddenUnitDeviceBuffer* device_buffer, Tensor& tensor) {
  // Must sync before memcpy.
  StreamSynchronize(context_->GetComputeStreams()[rank_]);

#ifdef ENABLE_ACL
  if (model_input_->infer_stage == InferStage::STAGE_CONTEXT) {
    device_buffer->prefill_tensors[rank_].shape = tensor.shape;
    device_buffer->prefill_tensors[rank_].dtype = tensor.dtype;

    device_buffer->prefill_enabled = true;
  } else {
#endif
    device_buffer->tensors[rank_].shape = tensor.shape;
    device_buffer->tensors[rank_].dtype = tensor.dtype;

#ifdef ENABLE_ACL
    device_buffer->decode_enabled = true;
  }
#endif

  return Status();
}

template <typename T>
Status CommonModel<T>::Forward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                               std::vector<ForwardRequest>& forward_reqs, bool epilogue, RunMode run_mode) {
  model_input_->ParseFromRequests(forward_reqs, run_mode);
  run_mode_ = run_mode;

  // Set shape and type of hidden unit.
  SetHiddenUnitMeta({model_input_->input_ids.shape[0], model_config_.hidden_units}, model_config_.weight_data_type);

  // create forward shape tensor
  forward_shape_.shape = {model_input_->multi_token_request_num,
                          model_input_->multi_token_request_max_tokens,
                          model_input_->multi_token_request_total_block_num,
                          model_input_->single_token_request_num,
                          model_input_->single_token_request_max_tokens,
                          model_input_->single_token_request_total_block_num,
                          model_input_->max_forwarding_tokens,  // used for blocked_prefill
                          model_input_->total_prefix_len};

#ifdef ENABLE_ACL
  forward_shape_.shape = {
      std::max(model_input_->multi_token_request_num, model_input_->single_token_request_num),
      std::max(model_input_->multi_token_request_max_tokens, model_input_->single_token_request_max_tokens),
      static_cast<size_t>(model_input_->kv_cache_offset_list.back())};
#endif
  // Pass the `use_cache` flag to `flag_tensor_`.
  flag_tensor_.GetPtr<bool>()[0] = model_input_->use_cache;

  if (!epilogue && run_mode == RunMode::kMain) {
    if (context_->IsChief()) {
      LookupEmbedding(base_weight, forward_reqs);
    }
    LayerForward(base_weight);
  }

  // Invode lm head only in standalone mode.
  if (context_->IsStandalone() || epilogue) {
    if (run_mode == RunMode::kNextN) {
      MultiTokenPredictForward(base_weight);
    }
    LmHead(base_weight, forward_reqs);
  }

  return Status();
}

template <typename T>
Status CommonModel<T>::LookupEmbedding(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                       std::vector<ForwardRequest>& forward_reqs) {
  const bool is_multi_token_forward = model_input_->multi_token_request_num > 0;

  // CPU embedding lookup
  // The output is stored in `residual_buffer_` for residual connection in common decoder.
  Tensor embedding_weight = base_weight->GetModelWeights("model.embed_tokens.weight");
  if (embedding_weight.device == MemoryDevice::MEMORY_HOST) {
    EmbedTokensUseCpu(embedding_weight, forward_reqs);
  }

  if (model_input_->is_cudagraph_capture_request) {
    StreamWaitEvent(context_->GetComputeStreams()[rank_], model_input_->kvcache_offset_event);
    StreamWaitEvent(context_->GetComputeStreams()[rank_], model_input_->rotary_embedding_event);
  }

  // GPU embedding lookup
  // The output is stored in `residual_buffer_` for residual connection in common decoder.
  if (embedding_weight.device == MemoryDevice::MEMORY_DEVICE) {
    EmbedTokensUseGpu(embedding_weight);
  }

  // refit input needs to be processed only in the multi-token forwarding.
  if (is_multi_token_forward) {
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferRef();
    input_refit_layer_->Forward({model_input_->cpu_input_refit_tensor.pos_pair_tensor,
                                 model_input_->cpu_input_refit_tensor.emb_fp32_ptr_tensor},
                                residual_buffer);
  }

  return Status();
}

template <typename T>
Status CommonModel<T>::LayerForward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight) {
  const bool is_multi_token_forward = model_input_->multi_token_request_num > 0;
  if (model_run_config_.layernorm_position == LayerNormPosition::PRE_NORM) {
    for (int layer_idx = pipeline_config_.lower_layer_idx; layer_idx <= pipeline_config_.upper_layer_idx; ++layer_idx) {
      STATUS_CHECK_RETURN(CommonDecoderPreNorm(layer_idx, base_weight, is_multi_token_forward));
    }
  } else {  // LayerNormPosition::POST_NORM
    for (int layer_idx = pipeline_config_.lower_layer_idx; layer_idx <= pipeline_config_.upper_layer_idx; ++layer_idx) {
      STATUS_CHECK_RETURN(CommonDecoderPostNorm(layer_idx, base_weight, is_multi_token_forward));
    }
  }

  return Status();
}

template <typename T>
Status CommonModel<T>::MultiTokenPredictForward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight) {
  const size_t layer_idx = pipeline_config_.lower_nextn_layer_idx;
  if (static_cast<int>(layer_idx) < static_cast<int>(model_config_.num_layer)) {
    return Status();
  }
  KLLM_CHECK(pipeline_config_.lower_nextn_layer_idx == pipeline_config_.upper_nextn_layer_idx);  // only 1 layer now

  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferRef();

  // gather last token hidden
  STATUS_CHECK_RETURN(assemble_tokens_hidden_layer_->Forward(
      {mtp_hidden_buffer_[0], model_input_->nextn_hidden_idx_uint64_tensor}, residual_buffer));

  // last token hidden norm
  LayerNormForward(fmt::format("model.layers.{}.hnorm.weight", layer_idx), base_weight, residual_buffer,
                   mtp_hidden_buffer_);

  // get embedding, store in residual_buffer_
  const Tensor& embedding_weight = base_weight->GetModelWeights("model.embed_tokens.weight");
  // only support gpu lookup
  STATUS_CHECK_RETURN(emb_lookup_layer_->Forward({model_input_->input_ids, model_input_->input_offset_uint64_tensor,
                                                  model_input_->input_prefix_uint64_tensor, embedding_weight},
                                                 residual_buffer));
  if (model_communicator_) {
    model_communicator_->AllGather({residual_buffer[0], hidden_buffer_1_[0]}, residual_buffer);
  }

  // Embedding Norm
  LayerNormForward(fmt::format("model.layers.{}.enorm.weight", layer_idx), base_weight, residual_buffer,
                   residual_buffer);

  // concat embedding_norm and hidden norm
  mtp_concat_layer_->Forward({residual_buffer[0], mtp_hidden_buffer_[0]}, shared_buffer_);

  // linear, no bias. hidden_units * 2 -> hidden_units
  const Tensor& eh_proj_weight = base_weight->GetModelWeights(fmt::format("model.layers.{}.eh_proj.weight", layer_idx));
  STATUS_CHECK_RETURN(mtp_proj_layer_->Forward({shared_buffer_[0], eh_proj_weight}, residual_buffer));

  if (model_communicator_) {
    model_communicator_->AllGather({residual_buffer[0], mtp_hidden_buffer_[0]}, residual_buffer);
  }

  const bool is_multi_token_forward = model_input_->multi_token_request_num > 0;
  CommonDecoderPreNorm(layer_idx, base_weight, is_multi_token_forward);
  return Status();
}

template <typename T>
Status CommonModel<T>::LmHead(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                              std::vector<ForwardRequest>& forward_reqs) {
  const bool is_multi_token_forward = model_input_->multi_token_request_num > 0;
  // Copy to residual_buffer_ if in distributed mode and as master node.
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferRef();
  if (!context_->IsStandalone() && context_->IsChief() && run_mode_ == RunMode::kMain) {
    Status status = RecvHiddenUnits(rank_ == 0);
    if (!status.OK()) {
      KLLM_LOG_ERROR << status.ToString();
    }

    CopyFromHiddenUnitBuffer(residual_buffer[0], GetCurrentHiddenUnitBuffer());
  }

  // save hidden result if enable MTP model
  if (model_run_config_.return_hidden_states && context_->IsChief() && run_mode_ == RunMode::kMain) {
    mtp_hidden_buffer_[0].shape = residual_buffer[0].shape;
    mtp_hidden_buffer_[0].dtype = residual_buffer[0].dtype;
    MemcpyAsync(mtp_hidden_buffer_[0].GetPtr<void>(), residual_buffer[0].GetPtr<void>(),
                residual_buffer[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, context_->GetComputeStreams()[rank_]);
  }

  if (is_multi_token_forward && run_mode_ == RunMode::kMain) {
    if (UpdateResponse(forward_reqs, residual_buffer[0], "transformer")) {
      StreamSynchronize(context_->GetComputeStreams()[rank_]);
      input_refit_layer_->Clear();
      return Status();
    }
  }

  // final norm
  // Only pre norm model performs final norm.
  // Both input and output are in `residual_buffer_`.
  if (model_run_config_.layernorm_position == LayerNormPosition::PRE_NORM) {
    LayerNormForward("model.norm.weight", base_weight, residual_buffer, residual_buffer);
  }

  if (is_multi_token_forward && run_mode_ == RunMode::kMain) {
    if (UpdateResponse(forward_reqs, residual_buffer[0], "layernorm")) {
      StreamSynchronize(context_->GetComputeStreams()[rank_]);
      input_refit_layer_->Clear();
      return Status();
    }
  }

// assemble last token
// The input is stored in `residual_buffer_`.
#ifdef ENABLE_CUDA
  STATUS_CHECK_RETURN(assemble_tokens_hidden_layer_->Forward(
      {residual_buffer[0], model_input_->logits_idx_uint64_tensor}, hidden_buffer_0_));
#elif defined(ENABLE_ACL)
  STATUS_CHECK_RETURN(assemble_tokens_hidden_layer_->Forward(
      {residual_buffer[0], model_input_->last_token_index_tensor, model_input_->input_prefix_uint64_tensor},
      hidden_buffer_0_));
#endif

  // lm_head
  Tensor lm_head_weight = base_weight->GetModelWeights("lm_head.weight");
  STATUS_CHECK_RETURN(lm_head_proj_layer_->Forward({hidden_buffer_0_[0], lm_head_weight}, hidden_buffer_1_));
  std::swap(hidden_buffer_1_, hidden_buffer_0_);

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!context_->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(model_output_->compute_ready_event, context_->GetComputeStreams()[rank_]);
    StreamWaitEvent(context_->GetCommStreams()[rank_], model_output_->compute_ready_event);
  }

  if (model_communicator_) {
    model_communicator_->AllGather({hidden_buffer_0_[0], hidden_buffer_1_[0]}, hidden_buffer_0_);
  }

  // Cast to float & Copy to logits buffer
  forward_shape_.shape = {forward_reqs[0].logits_offset * vocab_size_ * sizeof(float), vocab_size_, vocab_size_pad_};
  std::vector<Tensor> logits_buffer{model_output_->logits_tensor};
  STATUS_CHECK_RETURN(cast_layer_->Forward({hidden_buffer_0_[0], forward_shape_}, logits_buffer));
  StreamSynchronize(context_->GetComputeStreams()[rank_]);

  input_refit_layer_->Clear();
  return Status();
}

template class CommonModel<float>;
template class CommonModel<float16>;
#ifdef ENABLE_BFLOAT16
template class CommonModel<bfloat16>;
#endif

}  // namespace ksana_llm
