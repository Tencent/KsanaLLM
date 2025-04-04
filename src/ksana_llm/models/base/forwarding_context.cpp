/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/base/forwarding_context.h"

namespace ksana_llm {

template <typename T>
void ForwardingContext<T>::Init(std::shared_ptr<Context> context, int rank, const ModelConfig& model_config,
                                const PipelineConfig& pipeline_config, BufferManager* buffer_mgr,
                                PerfProfiler* perf_profiler) {
  pipeline_config_ = pipeline_config;
  context_ = context;
  rank_ = rank;
  perf_profiler_ = perf_profiler;

  vocab_size_ = model_config.vocab_size;
  vocab_size_pad_ = DivRoundUp(model_config.vocab_size, model_config.tensor_para_size) * model_config.tensor_para_size;

  int head_num = model_config.head_num;
  int size_per_head = model_config.size_per_head;
  int hidden_units = size_per_head * head_num;
  int tensor_para_size = model_config.tensor_para_size;
  int head_num_per_tp = head_num / tensor_para_size;
  int num_kv_heads_per_tp = model_config.num_key_value_heads / tensor_para_size;
  int rotary_embedding = model_config.rotary_embedding;
  int max_position_embeddings = model_config.max_position_embeddings;
  float scale_factor = model_config.rope_scaling_factor_config.factor;

  size_t max_token_num = model_config.max_scheduler_token_num;
  size_t max_batch_size = model_config.max_batch_size;
  KLLM_LOG_DEBUG << fmt::format("Max Batch Size = {}, Max Seq Len = {}, Max Token Num = {}",
                                model_config.max_batch_size, model_config.max_token_num, max_token_num);

  int inter_size_per_tp = model_config.inter_size / tensor_para_size;
  if (model_config.has_shared_experts) {
    inter_size_per_tp = model_config.moe_config.shared_expert_inter_size / tensor_para_size;
  }
  int max_dim =
      std::max(std::max((head_num_per_tp + 2 * num_kv_heads_per_tp) * size_per_head, hidden_units), inter_size_per_tp);
  const size_t hidden_buffer_size = std::max(max_batch_size * vocab_size_pad_, max_token_num * max_dim);

  const size_t residual_buffer_size = max_token_num * hidden_units;
  // `f_buffers_.shared_buffer_` is shared by `gated_buffer_`, `reduce_buffer_` and `paged_buffer_`.
  const size_t shared_buffer_size = max_token_num * std::max(inter_size_per_tp, hidden_units * 2);

  const DataType weight_type = model_config.weight_data_type;
  // TODO(karlluo): all create tensor used dynamic memory pool
  STATUS_CHECK_FAILURE(
      buffer_mgr->CreateBufferTensor(f_buffers_.hidden_buffer_0_[0], {hidden_buffer_size}, weight_type));
  STATUS_CHECK_FAILURE(
      buffer_mgr->CreateBufferTensor(f_buffers_.hidden_buffer_1_[0], {hidden_buffer_size}, weight_type));
  STATUS_CHECK_FAILURE(buffer_mgr->CreateBufferTensor(f_buffers_.shared_buffer_[0], {shared_buffer_size}, weight_type));

  if (pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(model_config.num_layer)) {
    // mtp_hidden_buffer_ will used across main forward and nextn forward
    STATUS_CHECK_FAILURE(
        buffer_mgr->CreateBufferTensor(f_buffers_.mtp_hidden_buffer_[0], {2 * residual_buffer_size}, weight_type));
  }

  // For distributed mode, the device buffer is used directly.
  if (context_->IsStandalone()) {
    STATUS_CHECK_FAILURE(
        buffer_mgr->CreateBufferTensor(local_residual_buffer_[0], {residual_buffer_size}, weight_type));
  }

  // TODO(karlluo): we needn't tensor's shape to transfer attribute
  STATUS_CHECK_FAILURE(buffer_mgr->CreateBufferTensor(attn_ctx_.forward_shape, {1}, TYPE_INT32));

  std::unordered_set<std::string> possible_rope_types = {"su", "longrope", "llama3"};
  if (possible_rope_types.find(model_config.rope_scaling_factor_config.type) == possible_rope_types.end() &&
      !model_config.rope_scaling_factor_config.has_alpha) {
    if (model_config.rope_scaling_factor_config.type == "yarn") {
      max_position_embeddings = model_config.rope_scaling_factor_config.original_max_position_embeddings;
      if (model_config.rope_scaling_factor_config.use_deepseek_yarn) {
        rotary_embedding = model_config.mla_config.qk_rope_head_dim;
      }
    }
    STATUS_CHECK_FAILURE(buffer_mgr->CreateBufferTensor(
        cos_sin_cache_tensor_,
        {static_cast<size_t>(rotary_embedding),
         static_cast<size_t>(max_position_embeddings) * static_cast<size_t>(scale_factor)},
        weight_type));
  } else {
    STATUS_CHECK_FAILURE(buffer_mgr->CreateBufferTensor(
        cos_sin_cache_tensor_, {static_cast<size_t>(rotary_embedding), static_cast<size_t>(max_position_embeddings)},
        weight_type));
  }

  model_input_ = std::make_shared<ModelInput>(model_config, rank_, context_);

  STATUS_CHECK_FAILURE(CreateTensor(attn_ctx_.flag_tensor, {1}, TYPE_BOOL, rank_, MemoryDevice::MEMORY_HOST));

  model_output_ = std::make_shared<ModelOutput>(max_batch_size, vocab_size_pad_, rank_, context_,
                                                max_token_num * hidden_units, weight_type);

  // Model communicator is only required when tp size is greater than 1.
  if (tensor_para_size > 1) {
    // Currently, custom all reduce is only enabled when `tp == 2`, so the
    // `f_buffers_.hidden_buffer_0_` will not be used.
    model_communicator_ = std::make_shared<ModelCommunicator<T>>(
        /* buffer */ &f_buffers_.hidden_buffer_0_[0],
        /* input */ &f_buffers_.reduce_buffer_[0], rank_, context_);
  } else {
    model_communicator_ = nullptr;
  }
}

template <typename T>
void ForwardingContext<T>::UpdateBeforeForward(std::vector<ForwardRequest>& forward_reqs, RunMode run_mode) {
  model_input_->ParseFromRequests(forward_reqs, run_mode);

  // create forward shape tensor
  attn_ctx_.forward_shape.shape = {model_input_->multi_token_request_num,
                                   model_input_->multi_token_request_max_tokens,
                                   model_input_->multi_token_request_total_block_num,
                                   model_input_->single_token_request_num,
                                   model_input_->single_token_request_max_tokens,
                                   model_input_->single_token_request_total_block_num,
                                   model_input_->max_forwarding_tokens,  // used for blocked_prefill
                                   model_input_->total_prefix_len};
#ifdef ENABLE_ACL
  attn_ctx_.forward_shape.shape = {
      std::max(model_input_->multi_token_request_num, model_input_->single_token_request_num),
      std::max(model_input_->multi_token_request_max_tokens, model_input_->single_token_request_max_tokens),
      static_cast<size_t>(model_input_->kv_cache_offset_list.back())};
#endif
  // Pass the `use_cache` flag to `flag_tensor_`.
  ((Tensor)attn_ctx_.flag_tensor).GetPtr<bool>()[0] = model_input_->use_cache;
}

template <typename T>
void ForwardingContext<T>::UpdateAfterForward(std::vector<ForwardRequest>& forward_reqs) {
  // Cast to float & Copy to logits buffer
  attn_ctx_.forward_shape.shape = {forward_reqs[0].logits_offset * vocab_size_ * sizeof(float), vocab_size_,
                                   vocab_size_pad_};
}

template class ForwardingContext<float>;
template class ForwardingContext<float16>;
#ifdef ENABLE_BFLOAT16
template class ForwardingContext<bfloat16>;
#endif

}  // namespace ksana_llm
