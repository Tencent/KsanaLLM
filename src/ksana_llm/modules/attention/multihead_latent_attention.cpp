/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/modules/attention/multihead_latent_attention.h"

#include "ksana_llm/utils/tensor.h"

namespace ksana_llm {

template <typename T>
uint32_t MultiHeadLatentAttention<T>::qk_nope_head_dim_ = 0;

template <typename T>
uint32_t MultiHeadLatentAttention<T>::kv_lora_rank_ = 0;

template <typename T>
int MultiHeadLatentAttention<T>::head_num_per_tp_ = 0;

template <typename T>
MultiHeadLatentAttention<T>::MultiHeadLatentAttention(int layer_idx, bool is_neox,
                                                      LayerCreationContext<T>& creation_context,
                                                      ModelCreationConfig& model_creation_config,
                                                      MlaBuffers& mla_buffers)
    : layer_idx_(layer_idx), mla_buffers_(mla_buffers) {
  auto& attn_config = model_creation_config.attn_config;
  absorb_type_ = GetAbsorbWeightsType();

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
      std::make_shared<PagedMlaAttention<T>>(layer_idx, is_neox, absorb_type_, creation_context, attn_config);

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
  if (absorb_type_ == AbsorbWeightsType::kAbsorbTypeBMM) {
    attn_w_uk_t_bmm_ = std::make_shared<Bmm<T>>(layer_prefix + ".self_attn.w_uk_t.weight", creation_context,
                                                linear_group_quant_backend);
  }

#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layers_ = std::make_shared<SetTorchStreamLayer<T>>();
  set_torch_stream_layers_->Init({}, creation_context.context, creation_context.rank);
#endif
}

template <typename T>
Status MultiHeadLatentAttention<T>::CreateBuffers(BufferManager* buffer_mgr, const AttentionCreationConfig& attn_config,
                                                  MlaBuffers& mla_buffers) {
  DataType weight_type = attn_config.model_config.weight_data_type;

  size_t max_token_num = attn_config.model_config.max_step_token_num;
  size_t max_batch_size = attn_config.model_config.max_batch_size;
  int head_num = attn_config.model_config.head_num;
  size_t tensor_para_size = attn_config.model_config.tensor_para_size;
  head_num_per_tp_ = head_num / Singleton<Environment>::GetInstance()->GetAttentionTensorParallel();
  uint32_t qk_rope_head_dim = attn_config.model_config.mla_config.qk_rope_head_dim;
  qk_nope_head_dim_ = attn_config.model_config.mla_config.qk_nope_head_dim;
  kv_lora_rank_ = attn_config.model_config.mla_config.kv_lora_rank;
  uint32_t v_head_dim = attn_config.model_config.mla_config.v_head_dim;
  // 权重吸收后要考虑decode的q维度有变化需要对比。
  size_t q_buffer_size =
      max_token_num * head_num_per_tp_ * qk_nope_head_dim_ + max_batch_size * head_num_per_tp_ * kv_lora_rank_;
  mla_buffers.q_buffer = buffer_mgr->CreateBufferTensor("mla_buffers.q_buffer", {q_buffer_size}, weight_type);

  size_t q_rope_buffer_size = max_token_num * head_num_per_tp_ * qk_rope_head_dim;
  mla_buffers.q_rope_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.q_rope_buffer", {q_rope_buffer_size}, weight_type);

  size_t kv_buffer_size = max_token_num * head_num_per_tp_ * qk_nope_head_dim_;
  mla_buffers.kv_buffer = buffer_mgr->CreateBufferTensor("mla_buffers.kv_buffer", {kv_buffer_size}, weight_type);

  size_t k_rope_buffer_size = max_token_num * qk_rope_head_dim;
  mla_buffers.k_rope_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.k_rope_buffer", {k_rope_buffer_size}, weight_type);

  // TODO(jinxcwu) prefix部分与上面的buffer可能还有潜在的共享可能性
  size_t prefix_k_buffer_size = max_token_num * head_num_per_tp_ * (qk_nope_head_dim_ + qk_rope_head_dim);
  size_t prefix_v_buffer_size = prefix_k_buffer_size;
  size_t prefix_o_buffer_size = 0;
  size_t prefix_kv_buffer_size = max_token_num * head_num_per_tp_ * kv_lora_rank_;
  size_t prefix_k_up_buffer_size = max_token_num * head_num_per_tp_ * qk_nope_head_dim_;
  size_t prefix_v_up_buffer_size = max_token_num * head_num_per_tp_ * v_head_dim;

  // 不启用prefix cache时不创建prefix buffer节约显存
  if (!attn_config.model_config.enable_prefix_caching) {
    KLLM_LOG_INFO << "Not using prefix cache, so set all prefix buffer to 0 for saving vram";
    prefix_k_buffer_size = 0;
    prefix_v_buffer_size = 0;
    prefix_o_buffer_size = 0;
    prefix_kv_buffer_size = 0;
    prefix_k_up_buffer_size = 0;
    prefix_v_up_buffer_size = 0;
  }

  // 非共享buffer
  mla_buffers.prefix_o_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.prefix_o_buffer", {prefix_o_buffer_size}, weight_type);
  mla_buffers.prefix_k_up_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.prefix_k_up_buffer", {prefix_k_up_buffer_size}, weight_type);
  mla_buffers.prefix_v_up_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.prefix_v_up_buffer", {prefix_v_up_buffer_size}, weight_type);

  // 共享buffer
  const size_t shared_prefix_k_and_prefix_v_with_prefix_kv_buffer_size =
      std::max(prefix_k_buffer_size + prefix_v_buffer_size, prefix_kv_buffer_size);
  KLLM_LOG_INFO << fmt::format("Sharing prefix_k_buffer[{}]+prefix_v_buffer[{}] with prefix_kv_buffer[{}]",
                               prefix_k_buffer_size, prefix_v_buffer_size, prefix_kv_buffer_size);
  mla_buffers.shared_prefix_k_v_kv_buffer =
      buffer_mgr->CreateBufferTensor("mla_buffers.shared_prefix_k_v_kv_buffer",
                                     {shared_prefix_k_and_prefix_v_with_prefix_kv_buffer_size}, weight_type);

  mla_buffers.prefix_k_buffer_size = prefix_k_buffer_size;
  mla_buffers.prefix_v_buffer_size = prefix_v_buffer_size;

  return Status();
}

template <typename T>
Status MultiHeadLatentAttention<T>::Forward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                            std::vector<Tensor>& reduce_buffer_tensors,
                                            ForwardingContext<T>& forwarding_context) {
  Tensor& layer_kv_cache_ptr_tensor = forwarding_context.model_input_->dp_layer_kv_cache_ptr_tensor;
  int64_t kv_cache_block_num = *(layer_kv_cache_ptr_tensor.GetPtr<int64_t>());
  reduce_buffer_tensors[0].shape = hidden_buffer_tensors_0[0].shape;

  int rank = forwarding_context.rank_;
  int attn_dp_atp_size = Singleton<Environment>::GetInstance()->GetAttentionTensorParallel();
  int attn_dp_group_id = rank / attn_dp_atp_size;
  int attn_dp_rank_id = rank % attn_dp_atp_size;

  // if no request in this dp group, skip.
  if (forwarding_context.model_input_->dp_multi_token_request_num +
          forwarding_context.model_input_->dp_single_token_request_num ==
      0) {
    Singleton<Environment>::GetInstance()->SetDataParaGroupStatus(attn_dp_group_id, false);
    return Status();
  }

  Singleton<Environment>::GetInstance()->SetDataParaGroupStatus(attn_dp_group_id, true);

  const Tensor& input = hidden_buffer_tensors_0[0];
  const size_t seq_len = input.shape[0];
  const size_t hidden_units = input.shape[1];
  forwarding_context.perf_profiler_->PushProfileEvent(
      fmt::format("CommonAttention_seq_len_{}_hidden_units_{}", seq_len, hidden_units));
#ifdef ENABLE_VLLM_FLASH_ATTN_2
  std::vector<Tensor> empty_tensors;
  set_torch_stream_layers_->Forward(empty_tensors, empty_tensors);
#endif

  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_1, forwarding_context.buffers_->hidden_buffer_1);
  CREATE_BUFFER_SCOPE(kv_buffer_tensors, mla_buffers_.kv_buffer);
  CREATE_BUFFER_SCOPE(k_rope_buffer_tensors, mla_buffers_.k_rope_buffer);
  CREATE_BUFFER_SCOPE(q_buffer_tensors, mla_buffers_.q_buffer);
  CREATE_BUFFER_SCOPE(q_rope_buffer_tensors, mla_buffers_.q_rope_buffer);

  // kv_a_lora proj MatMul
  forwarding_context.perf_profiler_->PushProfileEvent("attn_kv_a_lora_proj");
  STATUS_CHECK_RETURN(attn_kv_a_lora_projs_->Forward(input, hidden_buffer_tensors_1));
  forwarding_context.perf_profiler_->PopProfileEvent();

  forwarding_context.perf_profiler_->PushProfileEvent("kv_a_layernorm");
  kv_a_layernorms_->Forward(hidden_buffer_tensors_1, kv_buffer_tensors);
  forwarding_context.perf_profiler_->PopProfileEvent();

  // kv_a_rope_lora proj MatMul
  forwarding_context.perf_profiler_->PushProfileEvent("kv_a_rope_proj");
  STATUS_CHECK_RETURN(attn_kv_a_ropes_->Forward(input, k_rope_buffer_tensors));
  forwarding_context.perf_profiler_->PopProfileEvent();
  Tensor prefill_hidden_buffer_1 = input;
  Tensor decode_hidden_buffer_1 = input;
  Tensor q_b_rope_input = input;

  // 降维度，q_lora_rank存在
  if (use_q_lora_) {
    // q_a proj MatMul
    forwarding_context.perf_profiler_->PushProfileEvent("q_a_proj");
    STATUS_CHECK_RETURN(attn_q_a_projs_->Forward(input, q_buffer_tensors));
    forwarding_context.perf_profiler_->PopProfileEvent();
    forwarding_context.perf_profiler_->PushProfileEvent("q_a_layernorm");
    q_a_layernorms_->Forward(q_buffer_tensors, hidden_buffer_tensors_1);
    forwarding_context.perf_profiler_->PopProfileEvent();
    prefill_hidden_buffer_1 = hidden_buffer_tensors_1[0];
    decode_hidden_buffer_1 = hidden_buffer_tensors_1[0];
    q_b_rope_input = hidden_buffer_tensors_1[0];
  }

  // q_b_rope proj MatMul
  forwarding_context.perf_profiler_->PushProfileEvent("q_b_rope_proj_weight");
  STATUS_CHECK_RETURN(attn_q_b_rope_projs_->Forward(q_b_rope_input, q_rope_buffer_tensors));
  forwarding_context.perf_profiler_->PopProfileEvent();

  const size_t decode_tokens = forwarding_context.model_input_->page_single_input.total_dp_input_ids_len +
                               forwarding_context.model_input_->page_dual_input.total_dp_input_ids_len;
  const size_t context_tokens = forwarding_context.model_input_->flash_input.total_dp_input_ids_len;
  KLLM_LOG_DEBUG << "decode_tokens " << decode_tokens << ", context token " << context_tokens;

  prefill_hidden_buffer_1.shape[0] = context_tokens;
  decode_hidden_buffer_1.shape[0] = decode_tokens;

  Tensor decode_hidden_buffer_1_tmp(decode_hidden_buffer_1.location, decode_hidden_buffer_1.dtype,
                                    std::vector<size_t>(decode_hidden_buffer_1.shape), decode_hidden_buffer_1.device_id,
                                    decode_hidden_buffer_1.GetPtr<void>() + prefill_hidden_buffer_1.GetTotalBytes());
  // 已经统一输入到prefill_hidden_buffer_1和decode_hidden_buffer_1

  /*
    对于mla，由于两个阶段的升维度操作不一致，需要提前进行拆分，
    将q_buffer拆分成 prefill_q_buffer 和 decode_q_buffer。
  */
  std::vector<Tensor> prefill_q_buffer_tensors{1}, decode_q_buffer_tensors{1};
  prefill_q_buffer_tensors[0] = q_buffer_tensors[0];
  prefill_q_buffer_tensors[0].shape = {context_tokens, head_num_per_tp_ * qk_nope_head_dim_};
  decode_q_buffer_tensors[0] = q_buffer_tensors[0];

  Tensor decode_q_buffer_tmp(decode_q_buffer_tensors[0].location, decode_q_buffer_tensors[0].dtype,
                             std::vector<size_t>(decode_q_buffer_tensors[0].shape),
                             decode_q_buffer_tensors[0].device_id,
                             decode_q_buffer_tensors[0].GetPtr<void>() + prefill_q_buffer_tensors[0].GetTotalBytes());
  std::vector<Tensor> decode_q_buffer_tensors_tmp = {decode_q_buffer_tmp};

  // For prefill
  if (context_tokens) {
    // q_b_lora proj MatMul
    forwarding_context.perf_profiler_->PushProfileEvent("context_tokens q_b_nope_proj");
    STATUS_CHECK_RETURN(attn_q_b_lora_projs_->Forward(prefill_hidden_buffer_1, prefill_q_buffer_tensors));
    forwarding_context.perf_profiler_->PopProfileEvent();
  }

  // For decode
  if (decode_tokens) {
    if (absorb_type_ == AbsorbWeightsType::kAbsorbTypeUKV) {
      forwarding_context.perf_profiler_->PushProfileEvent("decode_tokens w_q_uk");
      STATUS_CHECK_RETURN(attn_w_q_uks_->Forward(decode_hidden_buffer_1_tmp, decode_q_buffer_tensors_tmp));
      forwarding_context.perf_profiler_->PopProfileEvent();
    } else if (absorb_type_ == AbsorbWeightsType::kAbsorbTypeBMM) {
      forwarding_context.perf_profiler_->PushProfileEvent("decode_tokens q_b_nope_proj");
      STATUS_CHECK_RETURN(attn_q_b_lora_projs_->Forward(decode_hidden_buffer_1_tmp, decode_q_buffer_tensors_tmp));
      forwarding_context.perf_profiler_->PopProfileEvent();

      // transpose and w_uk_t bmm
      forwarding_context.perf_profiler_->PushProfileEvent("decode_tokens attn_w_uk_t_bmm");
      int decode_tokens_num = decode_q_buffer_tensors_tmp[0].shape[0];
      decode_q_buffer_tensors_tmp[0].shape = {decode_tokens_num, head_num_per_tp_, qk_nope_head_dim_};
      STATUS_CHECK_RETURN(attn_w_uk_t_bmm_->Forward(
          {decode_q_buffer_tensors_tmp[0], hidden_buffer_tensors_1[0], hidden_buffer_tensors_0[0]},
          decode_q_buffer_tensors_tmp));
      forwarding_context.perf_profiler_->PopProfileEvent();

      hidden_buffer_tensors_0[0].shape[0] = seq_len;
      hidden_buffer_tensors_1[0].shape[0] = seq_len;
    } else {
      forwarding_context.perf_profiler_->PushProfileEvent("decode_tokens q_b_nope_proj");
      STATUS_CHECK_RETURN(attn_q_b_lora_projs_->Forward(decode_hidden_buffer_1_tmp, decode_q_buffer_tensors_tmp));
      forwarding_context.perf_profiler_->PopProfileEvent();
    }
  }

  if (context_tokens) {
    forwarding_context.perf_profiler_->PushProfileEvent("FlashAttentionForward");
    FlashAttentionForward(hidden_buffer_tensors_0, hidden_buffer_tensors_1, reduce_buffer_tensors,
                          prefill_q_buffer_tensors[0], q_rope_buffer_tensors[0], kv_buffer_tensors[0],
                          k_rope_buffer_tensors[0], forwarding_context);
    if (decode_tokens != 0) {
      std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);
    }
    forwarding_context.perf_profiler_->PopProfileEvent();
  }

  if (decode_tokens != 0) {
    forwarding_context.perf_profiler_->PushProfileEvent("PagedAttentionForward");
    PagedAttentionForward(hidden_buffer_tensors_0, hidden_buffer_tensors_1, reduce_buffer_tensors,
                          decode_q_buffer_tensors_tmp[0], q_rope_buffer_tensors[0], kv_buffer_tensors[0],
                          k_rope_buffer_tensors[0], forwarding_context);
    forwarding_context.perf_profiler_->PopProfileEvent();
  }

#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layers_->Clear();
#endif

  forwarding_context.perf_profiler_->PopProfileEvent();
  return Status();
}

template <typename T>
Status MultiHeadLatentAttention<T>::FlashAttentionForward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                                          std::vector<Tensor>& hidden_buffer_tensors_1,
                                                          std::vector<Tensor>& reduce_buffer_tensors,
                                                          Tensor& prefill_q_buffer_tensor, Tensor& q_rope_buffer_tensor,
                                                          Tensor& kv_buffer_tensor, Tensor& k_rope_buffer_tensor,
                                                          ForwardingContext<T>& forwarding_context) {
  // TODO(robertyuan): swap with reduce_buffer_tensors needs optimize.
  if (forwarding_context.model_communicator_ &&
      Singleton<Environment>::GetInstance()->GetAttentionTensorParallel() > 1) {
    std::swap(hidden_buffer_tensors_1, reduce_buffer_tensors);
  }
  {
    CREATE_BUFFER_SCOPE(prefix_o_buffer_tensors, mla_buffers_.prefix_o_buffer);
    CREATE_BUFFER_SCOPE(prefix_k_up_buffer_tensors, mla_buffers_.prefix_k_up_buffer);
    CREATE_BUFFER_SCOPE(prefix_v_up_buffer_tensors, mla_buffers_.prefix_v_up_buffer);

    CREATE_BUFFER_SCOPE(prefix_kv_buffer_tensors, mla_buffers_.shared_prefix_k_v_kv_buffer);
    Tensor prefix_k_buffer(prefix_kv_buffer_tensors[0].location, prefix_kv_buffer_tensors[0].dtype,
                           {mla_buffers_.prefix_k_buffer_size}, prefix_kv_buffer_tensors[0].device_id,
                           prefix_kv_buffer_tensors[0].GetPtr<void>());
    Tensor prefix_v_buffer(prefix_kv_buffer_tensors[0].location, prefix_kv_buffer_tensors[0].dtype,
                           {mla_buffers_.prefix_v_buffer_size}, prefix_kv_buffer_tensors[0].device_id,
                           prefix_kv_buffer_tensors[0].GetPtr<void>() +
                               mla_buffers_.prefix_k_buffer_size * prefix_kv_buffer_tensors[0].GetDTypeSize());

    STATUS_CHECK_RETURN(flash_mla_attention_layers_->Forward(
        hidden_buffer_tensors_0, forwarding_context.model_input_, hidden_buffer_tensors_1, forwarding_context.attn_ctx_,
        prefill_q_buffer_tensor, q_rope_buffer_tensor, kv_buffer_tensor, k_rope_buffer_tensor, prefix_k_buffer,
        prefix_v_buffer, prefix_o_buffer_tensors[0], prefix_kv_buffer_tensors[0], prefix_k_up_buffer_tensors[0],
        prefix_v_up_buffer_tensors[0]));
  }
  if (forwarding_context.model_communicator_ &&
      Singleton<Environment>::GetInstance()->GetAttentionTensorParallel() > 1) {
    std::swap(hidden_buffer_tensors_1, reduce_buffer_tensors);
  }

  std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);

  return Status();
}

template <typename T>
Status MultiHeadLatentAttention<T>::PagedAttentionForward(std::vector<Tensor>& hidden_buffer_tensors_0,
                                                          std::vector<Tensor>& hidden_buffer_tensors_1,
                                                          std::vector<Tensor>& reduce_buffer_tensors,
                                                          Tensor& decode_q_buffer_tensor, Tensor& q_rope_buffer_tensor,
                                                          Tensor& kv_buffer_tensor, Tensor& k_rope_buffer_tensor,
                                                          ForwardingContext<T>& forwarding_context) {
  // TODO(robertyuan): swap with reduce_buffer_tensors needs optimize.
  auto& paged_buffer_tensors = reduce_buffer_tensors;

  if (forwarding_context.model_communicator_ &&
      Singleton<Environment>::GetInstance()->GetAttentionTensorParallel() > 1) {
    std::swap(hidden_buffer_tensors_1, reduce_buffer_tensors);
  }
  {
    CREATE_BUFFER_SCOPE(kv_cache_buffer_tensors, forwarding_context.buffers_->kv_cache_buffer);

    // Process seq1 and seq2 separately
    if (!forwarding_context.model_input_->page_single_input.reqs.empty()) {
      Tensor decode_one_seq(decode_q_buffer_tensor.location, decode_q_buffer_tensor.dtype,
                            std::vector<size_t>(decode_q_buffer_tensor.shape), decode_q_buffer_tensor.device_id,
                            decode_q_buffer_tensor.GetPtr<void>() +
                                decode_q_buffer_tensor.GetTotalBytes() / decode_q_buffer_tensor.shape[0] *
                                    forwarding_context.model_input_->page_dual_input.reqs.size() * 2);

      STATUS_CHECK_RETURN(paged_mla_attention_layers_->Forward(
          hidden_buffer_tensors_0, forwarding_context.model_input_->page_single_input, hidden_buffer_tensors_1,
          kv_cache_buffer_tensors[0], forwarding_context.attn_ctx_, paged_buffer_tensors[0], /* workspace */
          decode_one_seq, q_rope_buffer_tensor, kv_buffer_tensor, k_rope_buffer_tensor));
    }

    if (!forwarding_context.model_input_->page_dual_input.reqs.empty()) {
      STATUS_CHECK_RETURN(paged_mla_attention_layers_->Forward(
          hidden_buffer_tensors_0, forwarding_context.model_input_->page_dual_input, hidden_buffer_tensors_1,
          kv_cache_buffer_tensors[0], forwarding_context.attn_ctx_, paged_buffer_tensors[0], /* workspace */
          decode_q_buffer_tensor, q_rope_buffer_tensor, kv_buffer_tensor, k_rope_buffer_tensor));
    }
  }
  if (forwarding_context.model_communicator_ &&
      Singleton<Environment>::GetInstance()->GetAttentionTensorParallel() > 1) {
    std::swap(hidden_buffer_tensors_1, reduce_buffer_tensors);
  }
  std::swap(hidden_buffer_tensors_1, hidden_buffer_tensors_0);

  return Status();
}

template class MultiHeadLatentAttention<float>;
template class MultiHeadLatentAttention<float16>;
#ifdef ENABLE_BFLOAT16
template class MultiHeadLatentAttention<bfloat16>;
#endif

}  // namespace ksana_llm
