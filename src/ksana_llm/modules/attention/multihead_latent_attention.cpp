/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/modules/attention/multihead_latent_attention.h"

#include "ksana_llm/utils/common_tensor.h"

namespace ksana_llm {

template <typename T>
uint32_t MultiHeadLatentAttention<T>::qk_nope_head_dim_ = 0;

template <typename T>
int MultiHeadLatentAttention<T>::head_num_per_tp_ = 0;

template <typename T>
MultiHeadLatentAttention<T>::MultiHeadLatentAttention(int layer_idx, bool is_neox,
                                                      LayerCreationContext<T>& creation_context,
                                                      ModelCreationConfig& model_creation_config,
                                                      MlaBuffers& mla_buffers)
    : layer_idx_(layer_idx), mla_buffers_(mla_buffers) {
  auto& attn_config = model_creation_config.attn_config;
  const char* env_enable_compressed_kv = std::getenv("ENABLE_COMPRESSED_KV");
  enable_compressed_kv_ = (env_enable_compressed_kv != nullptr && strcmp(env_enable_compressed_kv, "1") == 0);

  use_q_lora_ = (attn_config.model_config.mla_config.q_lora_rank != 0);

  // attn_config.idx is the offset in kv_cache list.
  // e.g., master has normal layer 0-30 and nextn layer 61, the offset of layer_idx_61 is 31
  // e.g., master has normal layer 31-60, the offset of layer_idx_31 is 0
  attn_config.idx = layer_idx - creation_context.pipeline_config.lower_layer_idx;
  if (layer_idx >= model_creation_config.attn_config.model_config.num_layer) {
    attn_config.idx = creation_context.pipeline_config.upper_layer_idx -
                      creation_context.pipeline_config.lower_layer_idx + layer_idx -
                      model_creation_config.attn_config.model_config.num_layer + 1;
  }

  flash_mla_attention_layers_ =
      std::make_shared<FlashMlaAttention<T>>(layer_idx, is_neox, creation_context, attn_config);
  paged_mla_attention_layers_ =
      std::make_shared<PagedMlaAttention<T>>(layer_idx, is_neox, enable_compressed_kv_, creation_context, attn_config);

  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  kv_a_layernorms_ =
      std::make_shared<Layernorm<T>>(layer_prefix + ".self_attn.kv_a_layernorm.weight",
                                     model_creation_config.layernorm_config.layernorm_eps, creation_context);
  q_a_layernorms_ =
      std::make_shared<Layernorm<T>>(layer_prefix + ".self_attn.q_a_layernorm.weight",
                                     model_creation_config.layernorm_config.layernorm_eps, creation_context);

  GroupQuantBackend linear_group_quant_backend = model_creation_config.attn_config.model_config.quant_config.backend;
  attn_q_a_projs_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.q_a_proj.weight", creation_context,
                                                linear_group_quant_backend);
  attn_kv_a_lora_projs_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.kv_a_lora_proj.weight",
                                                      creation_context, linear_group_quant_backend);
  attn_kv_a_ropes_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.kv_a_rope_proj.weight", creation_context,
                                                 linear_group_quant_backend);
  attn_q_b_lora_projs_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.q_b_nope_proj.weight", creation_context,
                                                     linear_group_quant_backend);
  attn_q_b_rope_projs_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.q_b_rope_proj.weight", creation_context,
                                                     linear_group_quant_backend);
  attn_v_head_projs_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.v_head_proj.weight", creation_context,
                                                   linear_group_quant_backend);
  attn_w_q_uks_ = std::make_shared<Linear<T>>(layer_prefix + ".self_attn.w_q_uk.weight", creation_context,
                                              linear_group_quant_backend);

#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layers_ = std::make_shared<SetTorchStreamLayer<T>>();
  set_torch_stream_layers_->Init({}, creation_context.context, creation_context.rank);
#endif
}

template <typename T>
Status MultiHeadLatentAttention<T>::CreateBuffers(BufferManager* buffer_mgr, const AttentionCreationConfig& attn_config,
                                                  MlaBuffers& mla_buffers) {
  DataType weight_type = attn_config.model_config.weight_data_type;

  size_t max_token_num = attn_config.model_config.max_scheduler_token_num;
  size_t max_batch_size = attn_config.model_config.max_batch_size;
  int head_num = attn_config.model_config.head_num;
  int tensor_para_size = attn_config.model_config.tensor_para_size;
  head_num_per_tp_ = head_num / tensor_para_size;
  uint32_t qk_rope_head_dim = attn_config.model_config.mla_config.qk_rope_head_dim;
  qk_nope_head_dim_ = attn_config.model_config.mla_config.qk_nope_head_dim;
  uint32_t kv_lora_rank = attn_config.model_config.mla_config.kv_lora_rank;
  uint32_t v_head_dim = attn_config.model_config.mla_config.v_head_dim;
  // 权重吸收后要考虑decode的q维度有变化需要对比。
  size_t q_buffer_size = max_token_num * head_num_per_tp_ * qk_nope_head_dim_;
  q_buffer_size = std::max(q_buffer_size, max_batch_size * head_num_per_tp_ * kv_lora_rank);
  STATUS_CHECK_FAILURE(buffer_mgr->CreateBufferTensor(mla_buffers.q_buffer_[0], {q_buffer_size}, weight_type));
  size_t q_rope_buffer_size = max_token_num * head_num_per_tp_ * qk_rope_head_dim;
  STATUS_CHECK_FAILURE(
      buffer_mgr->CreateBufferTensor(mla_buffers.q_rope_buffer_[0], {q_rope_buffer_size}, weight_type));
  size_t kv_buffer_size = max_token_num * head_num_per_tp_ * qk_nope_head_dim_;
  STATUS_CHECK_FAILURE(buffer_mgr->CreateBufferTensor(mla_buffers.kv_buffer_[0], {kv_buffer_size}, weight_type));
  size_t k_rope_buffer_size = max_token_num * qk_rope_head_dim;
  STATUS_CHECK_FAILURE(
      buffer_mgr->CreateBufferTensor(mla_buffers.k_rope_buffer_[0], {k_rope_buffer_size}, weight_type));

  const size_t prefill_qkv_buffer_size = max_token_num * head_num_per_tp_ * (qk_nope_head_dim_ + qk_rope_head_dim);
  STATUS_CHECK_FAILURE(
      buffer_mgr->CreateBufferTensor(mla_buffers.prefix_k_buffer_, {prefill_qkv_buffer_size}, weight_type));
  STATUS_CHECK_FAILURE(
      buffer_mgr->CreateBufferTensor(mla_buffers.prefix_v_buffer_, {prefill_qkv_buffer_size}, weight_type));
  STATUS_CHECK_FAILURE(
      buffer_mgr->CreateBufferTensor(mla_buffers.prefix_o_buffer_, {prefill_qkv_buffer_size}, weight_type));

  size_t prefix_kv_buffer_size = max_token_num * head_num_per_tp_ * kv_lora_rank;
  STATUS_CHECK_FAILURE(
      buffer_mgr->CreateBufferTensor(mla_buffers.prefix_kv_buffer_, {prefix_kv_buffer_size}, weight_type));

  size_t prefix_k_up_buffer_size = max_token_num * head_num_per_tp_ * qk_nope_head_dim_;
  STATUS_CHECK_FAILURE(
      buffer_mgr->CreateBufferTensor(mla_buffers.prefix_k_up_buffer_, {prefix_k_up_buffer_size}, weight_type));

  size_t prefix_v_up_buffer_size = max_token_num * head_num_per_tp_ * v_head_dim;
  STATUS_CHECK_FAILURE(
      buffer_mgr->CreateBufferTensor(mla_buffers.prefix_v_up_buffer_, {prefix_v_up_buffer_size}, weight_type));

  return Status();
}

template <typename T>
Status MultiHeadLatentAttention<T>::Forward(const std::vector<Tensor>& attention_input,
                                            ForwardingContext<T>& forwarding_context_) {
  const Tensor& input = attention_input[0];
  const size_t seq_len = input.shape[0];
  const size_t hidden_units = input.shape[1];
  forwarding_context_.perf_profiler_->PushProfileEvent(
      fmt::format("CommonAttention_seq_len_{}_hidden_units_{}", seq_len, hidden_units));
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  std::vector<Tensor> empty_tensors;
  set_torch_stream_layers_->Forward(empty_tensors, empty_tensors);
#endif
  // const_cast<Tensor&>(input).SaveToFile(fmt::format("d.{}.att_in", layer_idx));

  // kv_a_lora proj MatMul
  forwarding_context_.perf_profiler_->PushProfileEvent("attn_kv_a_lora_proj");
  STATUS_CHECK_RETURN(attn_kv_a_lora_projs_->Forward(input, forwarding_context_.f_buffers_.hidden_buffer_1_));
  forwarding_context_.perf_profiler_->PopProfileEvent();
  // forwarding_context_.f_buffers_.hidden_buffer_1_[0].SaveToFile(fmt::format("d.{}.kv_a_lora", layer_idx));
  forwarding_context_.perf_profiler_->PushProfileEvent("kv_a_layernorm");
  kv_a_layernorms_->Forward(forwarding_context_.f_buffers_.hidden_buffer_1_, mla_buffers_.kv_buffer_);
  forwarding_context_.perf_profiler_->PopProfileEvent();
  // kv_buffer_[0].SaveToFile(fmt::format("d.{}.kv_a_lora_n", layer_idx));

  // kv_a_rope_lora proj MatMul
  forwarding_context_.perf_profiler_->PushProfileEvent("kv_a_rope_proj");
  STATUS_CHECK_RETURN(attn_kv_a_ropes_->Forward(input, mla_buffers_.k_rope_buffer_));
  forwarding_context_.perf_profiler_->PopProfileEvent();
  // k_rope_buffer_[0].SaveToFile(fmt::format("d.{}.kv_a_rope", layer_idx));
  Tensor prefill_hidden_buffer_1 = input;
  Tensor decode_hidden_buffer_1 = input;
  Tensor q_b_rope_input = input;

  // 降维度，q_lora_rank存在
  if (use_q_lora_) {
    // q_a proj MatMul
    forwarding_context_.perf_profiler_->PushProfileEvent("q_a_proj");
    STATUS_CHECK_RETURN(attn_q_a_projs_->Forward(input, mla_buffers_.q_buffer_));
    forwarding_context_.perf_profiler_->PopProfileEvent();
    // q_buffer_[0].SaveToFile(fmt::format("d.{}.q_a", layer_idx));
    forwarding_context_.perf_profiler_->PushProfileEvent("q_a_layernorm");
    q_a_layernorms_->Forward(mla_buffers_.q_buffer_, forwarding_context_.f_buffers_.hidden_buffer_1_);
    forwarding_context_.perf_profiler_->PopProfileEvent();
    // forwarding_context_.f_buffers_.hidden_buffer_1_[0].SaveToFile(fmt::format("d.{}.q_a_n", layer_idx));
    prefill_hidden_buffer_1 = forwarding_context_.f_buffers_.hidden_buffer_1_[0];
    decode_hidden_buffer_1 = forwarding_context_.f_buffers_.hidden_buffer_1_[0];
    q_b_rope_input = forwarding_context_.f_buffers_.hidden_buffer_1_[0];
  }

  // q_b_rope proj MatMul
  forwarding_context_.perf_profiler_->PushProfileEvent("q_b_rope_proj_weight");
  STATUS_CHECK_RETURN(attn_q_b_rope_projs_->Forward(q_b_rope_input, mla_buffers_.q_rope_buffer_));
  forwarding_context_.perf_profiler_->PopProfileEvent();
  // q_rope_buffer_[0].SaveToFile(fmt::format("d.{}.q_rope", layer_idx));

  const size_t decode_tokens = forwarding_context_.model_input_->single_token_request_num;
  const size_t context_tokens = forwarding_context_.model_input_->input_ids_cpu.size() - decode_tokens;
  prefill_hidden_buffer_1.shape[0] = context_tokens;
  decode_hidden_buffer_1.shape[0] = decode_tokens;
  decode_hidden_buffer_1.refer_ptr = decode_hidden_buffer_1.GetPtr<void>() + prefill_hidden_buffer_1.GetTotalBytes();
  // 已经统一输入到prefill_hidden_buffer_1和decode_hidden_buffer_1

  /*
    对于mla，由于两个阶段的升维度操作不一致，需要提前进行拆分，
    将q_buffer拆分成 prefill_q_buffer 和 decode_q_buffer。
  */
  mla_buffers_.prefill_q_buffer_[0] = mla_buffers_.q_buffer_[0];
  mla_buffers_.prefill_q_buffer_[0].shape = {context_tokens, head_num_per_tp_ * qk_nope_head_dim_};
  mla_buffers_.decode_q_buffer_[0] = mla_buffers_.q_buffer_[0];
  mla_buffers_.decode_q_buffer_[0].refer_ptr =
      mla_buffers_.decode_q_buffer_[0].GetPtr<void>() + mla_buffers_.prefill_q_buffer_[0].GetTotalBytes();
  KLLM_LOG_DEBUG << "prefill_q_buffer_[0].shape " << Vector2Str(mla_buffers_.prefill_q_buffer_[0].shape);
  KLLM_LOG_DEBUG << "prefill " << context_tokens << " decode " << decode_tokens;

  /*
  -----------prefiil
  */
  if (context_tokens) {
    // q_b_lora proj MatMul
    forwarding_context_.perf_profiler_->PushProfileEvent("context_tokens q_b_nope_proj");
    STATUS_CHECK_RETURN(attn_q_b_lora_projs_->Forward(prefill_hidden_buffer_1, mla_buffers_.prefill_q_buffer_));
    // prefill_q_buffer_[0].SaveToFile(fmt::format("d.{}.q_nope", layer_idx));
    KLLM_LOG_DEBUG << "prefill_q_buffer_[0].shape " << Vector2Str(mla_buffers_.prefill_q_buffer_[0].shape);
    forwarding_context_.perf_profiler_->PopProfileEvent();
  }

  /*
  -----------decode
  */
  if (decode_tokens) {
    if (enable_compressed_kv_) {
      forwarding_context_.perf_profiler_->PushProfileEvent(" decode_tokens w_q_uk");
      STATUS_CHECK_RETURN(attn_w_q_uks_->Forward(decode_hidden_buffer_1, mla_buffers_.decode_q_buffer_));
      // decode_q_buffer_[0].SaveToFile(fmt::format("d.{}.q_nope_decode", layer_idx));
      KLLM_LOG_DEBUG << "decode_q_buffer_[0].shape " << Vector2Str(mla_buffers_.decode_q_buffer_[0].shape);
      forwarding_context_.perf_profiler_->PopProfileEvent();
    } else {
      forwarding_context_.perf_profiler_->PushProfileEvent(" decode_tokens q_b_nope_proj");
      STATUS_CHECK_RETURN(attn_q_b_lora_projs_->Forward(decode_hidden_buffer_1, mla_buffers_.decode_q_buffer_));
      // decode_q_buffer_[0].SaveToFile(fmt::format("d.{}.q_nope_decode", layer_idx));
      KLLM_LOG_DEBUG << "decode_q_buffer_[0].shape " << Vector2Str(mla_buffers_.decode_q_buffer_[0].shape);
      forwarding_context_.perf_profiler_->PopProfileEvent();
    }
  }

  if (forwarding_context_.model_input_->multi_token_request_num) {
    forwarding_context_.perf_profiler_->PushProfileEvent("FlashAttentionForward");
    FlashAttentionForward(forwarding_context_);
    if (forwarding_context_.model_input_->single_token_request_num) {
      std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_0_);
    }
    forwarding_context_.perf_profiler_->PopProfileEvent();
  }

  if (forwarding_context_.model_input_->single_token_request_num) {
    forwarding_context_.perf_profiler_->PushProfileEvent("PagedAttentionForward");
    PagedAttentionForward(forwarding_context_);
    forwarding_context_.perf_profiler_->PopProfileEvent();
  }

#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layers_->Clear();
#endif

  forwarding_context_.perf_profiler_->PopProfileEvent();
  return Status();
}

template <typename T>
Status MultiHeadLatentAttention<T>::FlashAttentionForward(ForwardingContext<T>& forwarding_context_) {
  // TODO(robertyuan): swap with reduce_buffer_ needs optimize.
  if (forwarding_context_.model_communicator_) {
    std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.reduce_buffer_);
  }

  STATUS_CHECK_RETURN(flash_mla_attention_layers_->Forward(
      forwarding_context_.f_buffers_.hidden_buffer_0_, forwarding_context_.model_input_,
      forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.attn_ctx_, mla_buffers_.prefill_q_buffer_[0],
      mla_buffers_.q_rope_buffer_[0], mla_buffers_.kv_buffer_[0], mla_buffers_.k_rope_buffer_[0],
      mla_buffers_.prefix_k_buffer_, mla_buffers_.prefix_v_buffer_, mla_buffers_.prefix_o_buffer_,
      mla_buffers_.prefix_kv_buffer_, mla_buffers_.prefix_k_up_buffer_, mla_buffers_.prefix_v_up_buffer_));

  if (forwarding_context_.model_communicator_) {
    std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.reduce_buffer_);
  }

  std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_0_);

  return Status();
}

template <typename T>
Status MultiHeadLatentAttention<T>::PagedAttentionForward(ForwardingContext<T>& forwarding_context_) {
  // TODO(robertyuan): swap with reduce_buffer_ needs optimize.
  if (forwarding_context_.model_communicator_) {
    std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.reduce_buffer_);
  }
  STATUS_CHECK_RETURN(paged_mla_attention_layers_->Forward(
      forwarding_context_.f_buffers_.hidden_buffer_0_, forwarding_context_.model_input_,
      forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.attn_ctx_,
      forwarding_context_.f_buffers_.paged_buffer_[0], /* workspace */
      mla_buffers_.decode_q_buffer_[0], mla_buffers_.q_rope_buffer_[0], mla_buffers_.kv_buffer_[0],
      mla_buffers_.k_rope_buffer_[0]));

  if (forwarding_context_.model_communicator_) {
    std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.reduce_buffer_);
  }
  std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_0_);

  return Status();
}

template class MultiHeadLatentAttention<float>;
template class MultiHeadLatentAttention<float16>;
#ifdef ENABLE_BFLOAT16
template class MultiHeadLatentAttention<bfloat16>;
#endif

}  // namespace ksana_llm
