/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/deepseek_v3/deepseek_v3_model.h"

#include <vector>

#include "ksana_llm/layers/assemble_tokens_hidden_layer.h"
#include "ksana_llm/layers/concat_layer.h"
#include "ksana_llm/layers/emb_lookup_layer.h"
#include "ksana_llm/utils/common_device.h"
#include "ksana_llm/utils/device_utils.h"

namespace ksana_llm {

template <typename T>
DeepSeekV3DecoderLayer<T>::DeepSeekV3DecoderLayer(int layer_idx, bool is_moe, LayerCreationContext<T>& creation_context,
                                                  ModelCreationConfig& model_creation_config, MlaBuffers& mla_buffers,
                                                  TensorBuffer* moe_buffer)
    : is_moe_(is_moe), mla_buffers_(mla_buffers), moe_buffer_(moe_buffer) {
  bool is_neox = false;

  MoeScaleNormMode moe_scale_norm_mode;
  if (model_creation_config.attn_config.model_config.mla_config.q_lora_rank != 0) {
    moe_scale_norm_mode = MoeScaleNormMode::RE_NORM;
  } else {
    moe_scale_norm_mode = MoeScaleNormMode::NO_NORM;
  }

  std::string layer_prefix = fmt::format("model.layers.{}", layer_idx);
  input_layernorm_ = std::make_shared<Layernorm<T>>(
      layer_prefix + ".input_layernorm.weight", model_creation_config.layernorm_config.layernorm_eps, creation_context);

  post_attention_layernorm_ =
      std::make_shared<Layernorm<T>>(layer_prefix + ".post_attention_layernorm.weight",
                                     model_creation_config.layernorm_config.layernorm_eps, creation_context);

  add_ = std::make_shared<Add<T>>(creation_context);

  if (is_moe) {
    shared_mlp_ = std::make_shared<TwoLayeredFFN<T>>(layer_idx, creation_context, model_creation_config,
                                                     ".mlp.shared_expert.{}.weight");
    expert_gate_ = std::make_shared<Linear<T>>(layer_prefix + ".mlp.gate.weight", creation_context,
                                               model_creation_config.attn_config.model_config.quant_config.backend);
    if (model_creation_config.attn_config.model_config.moe_config.use_e_score_correction_bias) {
      moe_ = std::make_shared<MoE<T>>(
          layer_prefix + ".mlp.experts.up_gate_proj.weight", layer_prefix + ".mlp.experts.down_proj.weight",
          layer_prefix + ".mlp.gate.e_score_correction_bias", creation_context, moe_scale_norm_mode);
    } else {
      moe_ = std::make_shared<MoE<T>>(layer_prefix + ".mlp.experts.up_gate_proj.weight",
                                      layer_prefix + ".mlp.experts.down_proj.weight", creation_context,
                                      moe_scale_norm_mode);
    }
  } else {
    mlp_ = std::make_shared<TwoLayeredFFN<T>>(layer_idx, creation_context, model_creation_config);
  }

  // mla should be init after linear, because mla will reuse workspace buffer which is created by linear layers
  mla_ = std::make_shared<MultiHeadLatentAttention<T>>(layer_idx, is_neox, creation_context, model_creation_config,
                                                       mla_buffers_);

  tp_comm_ = std::make_shared<TpCommunicator<T>>();
}

template <typename T>
Status DeepSeekV3DecoderLayer<T>::Forward(std::vector<Tensor>& residual_buffer, const bool is_multi_token_forward,
                                          ForwardingContext<T>& forwarding_context) {
  CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.buffers_->hidden_buffer_0);
  CREATE_BUFFER_SCOPE(reduce_buffer_tensors, forwarding_context.buffers_->shared_buffer);
  CREATE_BUFFER_SCOPE(dp_input_buffer_tensors, forwarding_context.buffers_->dp_input_buffer);
  // Pre attn layernorm
  input_layernorm_->Forward(residual_buffer, hidden_buffer_tensors_0);

  STATUS_CHECK_RETURN(
      PrepareAttnDataParallelInput(dp_input_buffer_tensors, hidden_buffer_tensors_0, forwarding_context));

  // Common attention
  mla_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, forwarding_context);

  forwarding_context.perf_profiler_->PushProfileEvent("PostAttentionAllReduce");
  if (forwarding_context.attn_data_parallel_size_ > 1) {
    // NOTE(karlluo): for attention data parallel, we need to do allreduce inner attention dp and then allgather the
    // alreduce result. for example, if we have 4 GPUs(tensor_para_size = 4), and each 2 GPUs relate to 1 attention
    // dp(attn_data_para_size = 2).
    // |-----------------TP 4------------------|
    // |  GPU 0  |  GPU 1  |  GPU 2  |  GPU 3  |
    // |  attn dp size = 2 |  attn dp size = 2 |
    // |  dp group id = 0  |  dp group id = 1  |
    // |    embedding tensor para forward      |
    // |              all gather               |
    // |----------------barrier----------------|
    // |    layernorm tensor para forward      |
    // |---------------------------------------|
    // |   attn data para  |   attn data para  |
    // |---------------------------------------|
    // | group all reduce  | group all reduce  |
    // |---------------------------------------|
    // |              all gather               |
    // |----------------barrier----------------|
    // |       MOE tensor para forward         |
    // |---------------------------------------|
    STATUS_CHECK_RETURN(ReorderAttnDataParallelOutput(reduce_buffer_tensors, hidden_buffer_tensors_0,
                                                      dp_input_buffer_tensors, forwarding_context));
  } else {
    tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
  }
  forwarding_context.perf_profiler_->PopProfileEvent();

  // Attn residual add
  STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], residual_buffer[0], residual_buffer));

  // Pre mlp layernorm
  post_attention_layernorm_->Forward(residual_buffer, hidden_buffer_tensors_0);

  // Common mlp
  STATUS_CHECK_RETURN(
      CommonMlp(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context));

  forwarding_context.perf_profiler_->PushProfileEvent("CommonAllReduce");
  tp_comm_->AllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, is_multi_token_forward, forwarding_context);
  forwarding_context.perf_profiler_->PopProfileEvent();

  // Mlp residual add
  STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], residual_buffer[0], residual_buffer));

  return Status();
}

template <typename T>
Status DeepSeekV3DecoderLayer<T>::CommonMlp(std::vector<Tensor>& hidden_buffer_tensors_0,
                                            std::vector<Tensor>& reduce_buffer_tensors,
                                            const bool is_multi_token_forward,
                                            ForwardingContext<T>& forwarding_context) {
  size_t seq_len = hidden_buffer_tensors_0[0].shape[0];
  size_t hidden_units = hidden_buffer_tensors_0[0].shape[1];
  auto& gated_buffer_ = reduce_buffer_tensors;

  forwarding_context.perf_profiler_->PushProfileEvent(
      fmt::format("CommonMlp_seq_len_{}_hidden_units_{}", seq_len, hidden_units));

  if (!is_moe_) {
    forwarding_context.perf_profiler_->PushProfileEvent("CommonMlp");
    mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward, forwarding_context);
    forwarding_context.perf_profiler_->PopProfileEvent();
  } else {
    CREATE_BUFFER_SCOPE(moe_buffer_tensors, moe_buffer_);
    // Expert gating MatMul
    forwarding_context.perf_profiler_->PushProfileEvent("gate");
    STATUS_CHECK_RETURN(expert_gate_->Forward(hidden_buffer_tensors_0, gated_buffer_));
    forwarding_context.perf_profiler_->PopProfileEvent();

    forwarding_context.perf_profiler_->PushProfileEvent("MOE");
    STATUS_CHECK_RETURN(moe_->Forward(hidden_buffer_tensors_0[0], gated_buffer_[0], moe_buffer_tensors));
    forwarding_context.perf_profiler_->PopProfileEvent();

    forwarding_context.perf_profiler_->PushProfileEvent("CommonShareMlp");
    STATUS_CHECK_RETURN(shared_mlp_->Forward(hidden_buffer_tensors_0, reduce_buffer_tensors, is_multi_token_forward,
                                             forwarding_context));
    forwarding_context.perf_profiler_->PopProfileEvent();

    // Add moe output and share_expert output
    if (forwarding_context.model_communicator_) {
      STATUS_CHECK_RETURN(add_->Forward(reduce_buffer_tensors[0], moe_buffer_tensors[0], reduce_buffer_tensors));
    } else {
      forwarding_context.perf_profiler_->PushProfileEvent("add_layer_");
      STATUS_CHECK_RETURN(add_->Forward(hidden_buffer_tensors_0[0], moe_buffer_tensors[0], hidden_buffer_tensors_0));
      forwarding_context.perf_profiler_->PopProfileEvent();
    }
  }

  forwarding_context.perf_profiler_->PopProfileEvent();
  return Status();
}

template <typename T>
Status DeepSeekV3DecoderLayer<T>::PrepareAttnDataParallelInput(std::vector<Tensor>& dp_input_buffer_tensors,
                                                               std::vector<Tensor>& hidden_buffer_tensors_0,
                                                               ForwardingContext<T>& forwarding_context) {
  // Extract tokens of current dp group.
  if (Singleton<Environment>::GetInstance()->GetAttnDataParallelSize() > 1) {
    forwarding_context.perf_profiler_->PushProfileEvent("PostAttentionDataParallelDataPrepare");
    int dp_group_id = forwarding_context.model_input_->attn_dp_group_id_;
    std::vector<int> dp_token_offset = forwarding_context.model_input_->attn_dp_group_offsets_;
    int total_token_num = hidden_buffer_tensors_0[0].shape[0];
    size_t token_hidden_stat_bytes = hidden_buffer_tensors_0[0].GetTotalBytes() / total_token_num;
    int prefill_beg = dp_token_offset[dp_group_id * 4];
    int prefill_end = dp_token_offset[dp_group_id * 4 + 1];
    int decode_beg = dp_token_offset[dp_group_id * 4 + 2];
    int decode_end = dp_token_offset[dp_group_id * 4 + 3];
    if (prefill_beg != prefill_end) {
      MemcpyAsync(dp_input_buffer_tensors[0].GetPtr<void>(),
                  hidden_buffer_tensors_0[0].GetPtr<void>() + prefill_beg * token_hidden_stat_bytes,
                  (prefill_end - prefill_beg) * token_hidden_stat_bytes, MEMCPY_DEVICE_TO_DEVICE,
                  forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_]);
    }
    if (decode_beg != decode_end) {
      MemcpyAsync(dp_input_buffer_tensors[0].GetPtr<void>() + (prefill_end - prefill_beg) * token_hidden_stat_bytes,
                  hidden_buffer_tensors_0[0].GetPtr<void>() + decode_beg * token_hidden_stat_bytes,
                  (decode_end - decode_beg) * token_hidden_stat_bytes, MEMCPY_DEVICE_TO_DEVICE,
                  forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_]);
    }
    dp_input_buffer_tensors[0].shape = hidden_buffer_tensors_0[0].shape;
    dp_input_buffer_tensors[0].shape[0] = (prefill_end - prefill_beg) + (decode_end - decode_beg);
    std::swap(hidden_buffer_tensors_0, dp_input_buffer_tensors);
    forwarding_context.perf_profiler_->PopProfileEvent();
  }

  return Status();
}

template <typename T>
Status DeepSeekV3DecoderLayer<T>::ReorderAttnDataParallelOutput(std::vector<Tensor>& reduce_buffer_tensors,
                                                                std::vector<Tensor>& hidden_buffer_tensors_0,
                                                                std::vector<Tensor>& dp_input_buffer_tensors,
                                                                ForwardingContext<T>& forwarding_context) {
  if (Singleton<Environment>::GetInstance()->GetAttentionTensorParallel() > 1) {
    // Skip if group is not active.
    int rank = forwarding_context.rank_;
    int attn_dp_atp_size = Singleton<Environment>::GetInstance()->GetAttentionTensorParallel();
    int attn_dp_group_id = rank / attn_dp_atp_size;
    if (Singleton<Environment>::GetInstance()->GetDataParaGroupStatus(attn_dp_group_id)) {
      tp_comm_->GroupAllReduce(reduce_buffer_tensors, hidden_buffer_tensors_0, forwarding_context);
    }
  }

  if (Singleton<Environment>::GetInstance()->GetAttnDataParallelSize() > 1) {
    tp_comm_->BatchAllGather(hidden_buffer_tensors_0[0], reduce_buffer_tensors[0], forwarding_context);

    // Restore memory layout.
    // Note: Here should restore data of all dp groups.
    for (int dp_group_id = 0; dp_group_id < forwarding_context.model_input_->attn_dp_group_size_; ++dp_group_id) {
      std::vector<int> dp_token_offset = forwarding_context.model_input_->attn_dp_group_offsets_;
      int total_token_num = hidden_buffer_tensors_0[0].shape[0];
      size_t token_hidden_stat_bytes = hidden_buffer_tensors_0[0].GetTotalBytes() / total_token_num;
      int prefill_beg = dp_token_offset[dp_group_id * 4];
      int prefill_end = dp_token_offset[dp_group_id * 4 + 1];
      int decode_beg = dp_token_offset[dp_group_id * 4 + 2];
      int decode_end = dp_token_offset[dp_group_id * 4 + 3];
      if (prefill_beg != prefill_end) {
        MemcpyAsync(dp_input_buffer_tensors[0].GetPtr<void>() + prefill_beg * token_hidden_stat_bytes,
                    hidden_buffer_tensors_0[0].GetPtr<void>(), (prefill_end - prefill_beg) * token_hidden_stat_bytes,
                    MEMCPY_DEVICE_TO_DEVICE,
                    forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_]);
      }
      if (decode_beg != decode_end) {
        MemcpyAsync(dp_input_buffer_tensors[0].GetPtr<void>() + decode_beg * token_hidden_stat_bytes,
                    hidden_buffer_tensors_0[0].GetPtr<void>() + (prefill_end - prefill_beg) * token_hidden_stat_bytes,
                    (decode_end - decode_beg) * token_hidden_stat_bytes, MEMCPY_DEVICE_TO_DEVICE,
                    forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_]);
      }
    }
    std::swap(hidden_buffer_tensors_0, dp_input_buffer_tensors);
  }

  return Status();
}

template <typename T>
DeepSeekV3MtpLayer<T>::DeepSeekV3MtpLayer(const int layer_idx, LayerCreationContext<T>& creation_context,
                                          ModelCreationConfig& model_creation_config,
                                          std::shared_ptr<DeepSeekV3DecoderLayer<T>> decoder_layer) {
  enorm_ =
      std::make_shared<Layernorm<T>>(fmt::format("model.layers.{}.enorm.weight", layer_idx),
                                     model_creation_config.attn_config.model_config.layernorm_eps, creation_context);
  hnorm_ =
      std::make_shared<Layernorm<T>>(fmt::format("model.layers.{}.hnorm.weight", layer_idx),
                                     model_creation_config.attn_config.model_config.layernorm_eps, creation_context);

  concat_layer_ = std::make_shared<ConcatLayer<T>>();
  concat_layer_->Init({size_t{1}}, creation_context.context, creation_context.rank);

  gather_layer_ = std::make_shared<AssembleTokensHiddenLayer<T>>();
  gather_layer_->Init({}, creation_context.context, creation_context.rank);

  emb_lookup_layer_ = std::make_shared<EmbLookupLayer<T>>();
  emb_lookup_layer_->Init({}, creation_context.context, creation_context.rank);

  eh_proj_ = std::make_shared<Linear<T>>(fmt::format("model.layers.{}.eh_proj.weight", layer_idx), creation_context,
                                         model_creation_config.attn_config.model_config.quant_config.backend);

  decoder_layer_ = decoder_layer;

  tp_comm_ = std::make_shared<TpCommunicator<T>>();
}

template <typename T>
Status DeepSeekV3MtpLayer<T>::Forward(std::vector<Tensor>& residual_buffer, ForwardingContext<T>& forwarding_context) {
  auto& mtp_hidden_buffer = forwarding_context.buffers_->mtp_hidden_buffer_tensors;
  const auto& model_input = forwarding_context.model_input_;
  {
    CREATE_BUFFER_SCOPE(shared_buffer, forwarding_context.buffers_->shared_buffer);

    // Embedding Norm
    enorm_->Forward(residual_buffer, residual_buffer);

    // gather last token hidden
    STATUS_CHECK_RETURN(gather_layer_->Forward(
        {mtp_hidden_buffer[0], forwarding_context.model_input_->nextn_hidden_idx_uint64_tensor}, shared_buffer));

    // last token hidden norm
    hnorm_->Forward(shared_buffer, mtp_hidden_buffer);

    // concat embedding_norm and hidden norm
    concat_layer_->Forward({residual_buffer[0], mtp_hidden_buffer[0]}, shared_buffer);

    // linear, no bias. hidden_units * 2 -> hidden_units
    STATUS_CHECK_RETURN(eh_proj_->Forward(shared_buffer[0], residual_buffer));
    tp_comm_->AllGather(residual_buffer[0], mtp_hidden_buffer[0], forwarding_context);
  }
  const bool is_multi_token_forward = model_input->multi_token_request_num > 0;
  STATUS_CHECK_RETURN(decoder_layer_->Forward(residual_buffer, is_multi_token_forward, forwarding_context));

  return Status();
}

/**********************************************************
 * DeepSeekV3Model
 ***********************************************************/

template <typename T>
DeepSeekV3Model<T>::DeepSeekV3Model(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                                    std::shared_ptr<BaseWeight> base_weight)
    : CommonModel<T>(model_config, rank, context),
      first_k_dense_replace_(model_config.moe_config.first_k_dense_replace) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;

  CommonModel<T>::InitRunConfig(model_run_config, base_weight);
}

template <typename T>
Status DeepSeekV3Model<T>::CreateLayers(LayerCreationContext<T>& creation_context,
                                        ModelCreationConfig& model_creation_config) {
  MultiHeadLatentAttention<T>::CreateBuffers(CommonModel<T>::GetBufferManager(), model_creation_config.attn_config,
                                             mla_buffers_);
  const DataType weight_type = model_creation_config.attn_config.model_config.weight_data_type;
  const size_t max_token_num = model_creation_config.attn_config.model_config.max_step_token_num;
  const size_t moe_buffer_size = max_token_num * model_creation_config.attn_config.model_config.hidden_units;
  moe_buffer_ = CommonModel<T>::GetBufferManager()->CreateBufferTensor("moe_buffer_", {moe_buffer_size}, weight_type);

  for (int layer_idx = creation_context.pipeline_config.lower_layer_idx;
       layer_idx <= creation_context.pipeline_config.upper_layer_idx; ++layer_idx) {
    const bool is_moe = layer_idx >= first_k_dense_replace_;
    layers_[layer_idx] = std::make_shared<DeepSeekV3DecoderLayer<T>>(layer_idx, is_moe, creation_context,
                                                                     model_creation_config, mla_buffers_, moe_buffer_);
  }

  if (creation_context.pipeline_config.lower_nextn_layer_idx >=
      static_cast<int>(model_creation_config.attn_config.model_config.num_layer)) {
    for (int layer_idx = creation_context.pipeline_config.lower_nextn_layer_idx;
         layer_idx <= creation_context.pipeline_config.upper_nextn_layer_idx; ++layer_idx) {
      const bool is_moe = layer_idx >= first_k_dense_replace_;
      layers_[layer_idx] = std::make_shared<DeepSeekV3DecoderLayer<T>>(
          layer_idx, is_moe, creation_context, model_creation_config, mla_buffers_, moe_buffer_);

      // create nextn layer, give decoder layer
      nextn_layers_[layer_idx] = std::make_shared<DeepSeekV3MtpLayer<T>>(layer_idx, creation_context,
                                                                         model_creation_config, layers_[layer_idx]);
    }
  }
  return Status();
}

template <typename T>
Status DeepSeekV3Model<T>::LayerForward(ForwardingContext<T>& forwarding_context, const RunMode run_mode) {
  const bool is_multi_token_forward = forwarding_context.model_input_->multi_token_request_num > 0;
  const bool need_recv = !forwarding_context.context_->IsChief() && run_mode == RunMode::kMain;
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBuffer(forwarding_context, need_recv);

  if (run_mode == RunMode::kMain) {
    time_t start_time_ms = ProfileTimer::GetCurrentTimeInMs();
    for (int layer_idx = forwarding_context.pipeline_config_.lower_layer_idx;
         layer_idx <= forwarding_context.pipeline_config_.upper_layer_idx; ++layer_idx) {
      STATUS_CHECK_RETURN(layers_[layer_idx]->Forward(residual_buffer, is_multi_token_forward, forwarding_context));
    }
    time_t end_time_ms = ProfileTimer::GetCurrentTimeInMs();
    size_t batch_size = forwarding_context.model_input_->batch_size;
    size_t forwarding_token_num = forwarding_context.model_input_->input_ids.shape[0];
    time_t time_cost_ms = end_time_ms - start_time_ms;
    KLLM_LOG_DEBUG << "Forward layer[" << forwarding_context.pipeline_config_.lower_layer_idx << ", "
                   << forwarding_context.pipeline_config_.upper_layer_idx << "] cost " << time_cost_ms
                   << "ms, reqs throughput(req/s): " << batch_size * 1000 / time_cost_ms
                   << ", forwarding_token throughput(token/s): " << forwarding_token_num * 1000 / time_cost_ms;

    SetHiddenUnitBuffer(residual_buffer, forwarding_context);
  } else if (run_mode == RunMode::kNextN && !nextn_layers_.empty()) {
    for (int layer_idx = forwarding_context.pipeline_config_.lower_nextn_layer_idx;
         layer_idx <= forwarding_context.pipeline_config_.upper_nextn_layer_idx; ++layer_idx) {
      STATUS_CHECK_RETURN(nextn_layers_[layer_idx]->Forward(residual_buffer, forwarding_context));
    }
  }

  return Status();
}

template class DeepSeekV3Model<float>;
template class DeepSeekV3Model<float16>;
#ifdef ENABLE_BFLOAT16
template class DeepSeekV3Model<bfloat16>;
#endif
}  // namespace ksana_llm
