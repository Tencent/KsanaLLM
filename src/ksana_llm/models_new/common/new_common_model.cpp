/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/models_new/common/new_common_model.h"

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
NewCommonModel<T>::NewCommonModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context) {
  model_config_ = model_config;
  context_ = context;
  rank_ = rank;
  GetBufferManager()->SetRank(rank_);
  GetPerfProfiler()->SetRank(rank_);

  KLLM_LOG_DEBUG << "Working mode info, is_standalone:" << context_->IsStandalone()
                 << ", is_chief:" << context_->IsChief();
}

template <typename T>
NewCommonModel<T>::~NewCommonModel() {}

template <typename T>
void NewCommonModel<T>::InitRunConfig(const NewModelRunConfig& model_run_config,
                                      std::shared_ptr<BaseWeight> base_weight) {
  GetBlockManager()->SetDeviceId(rank_);

  prefix_caching_enabled_ = Singleton<Environment>::GetInstance()->IsPrefixCachingEnabled();
  speculative_decoding_enabled_ = Singleton<Environment>::GetInstance()->IsSpeculativeDecodingEnabled();

  Singleton<Environment>::GetInstance()->GetPipelineConfig(pipeline_config_);

  model_run_config_ = model_run_config;

  // Note: better get return_hidden_states flag from RunConfig
  model_run_config_.return_hidden_states =
      pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(model_config_.num_layer);

  forwarding_context_.Init(context_, rank_, model_config_, pipeline_config_, GetBufferManager(), GetPerfProfiler());

  layer_num_on_node_ = pipeline_config_.upper_layer_idx - pipeline_config_.lower_layer_idx + 1;
  if (pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(model_config_.num_layer)) {
    layer_num_on_node_ += pipeline_config_.upper_nextn_layer_idx - pipeline_config_.lower_nextn_layer_idx + 1;
  }

  int head_num = model_config_.head_num;
  int size_per_head = model_config_.size_per_head;
  int hidden_units = size_per_head * head_num;

  BlockManagerConfig block_manager_config;
  STATUS_CHECK_FAILURE(Singleton<Environment>::GetInstance()->GetBlockManagerConfig(block_manager_config));

  // Initialize instances for each layer.
  layer_creation_context_.Init(base_weight, shared_matmul_workspace_buffer_, context_, rank_, pipeline_config_,
                               model_config_);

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

  assemble_tokens_hidden_layer_ = std::make_shared<AssembleTokensHiddenLayer<T>>();
  assemble_tokens_hidden_layer_->Init({}, context_, rank_);

  cast_layer_ = std::make_shared<CastLayer<T>>();
  cast_layer_->Init({}, context_, rank_);

  input_refit_layer_ = std::make_shared<InputRefitLayer<T>>();
  input_refit_layer_->Init({}, context_, rank_);

#ifdef ENABLE_VLLM_FLASH_ATTN_2
  set_torch_stream_layer_ = std::make_shared<SetTorchStreamLayer<T>>();
  set_torch_stream_layer_->Init({}, context_, rank_);
#endif

  if (Singleton<Environment>::GetInstance()->EmbedTokensUseCpu()) {
    STATUS_CHECK_FAILURE(CreateTensor(cpu_input_tokens_tensor_, forwarding_context_.model_input_->input_ids.shape,
                                      forwarding_context_.model_input_->input_ids.dtype, rank_,
                                      MemoryDevice::MEMORY_HOST));
    STATUS_CHECK_FAILURE(
        CreateTensor(cpu_tokens_emb_tensor_, {forwarding_context_.model_input_->input_ids.shape[0] * hidden_units},
                     forwarding_context_.model_input_->input_ids.dtype, rank_, MemoryDevice::MEMORY_HOST));
  }

  KLLM_LOG_DEBUG << "Total buffer tensors memory used: " << (GetBufferTensorsMemoryUsed() >> 20) << " MB";

  ModelCreationConfig model_creation_config;
  // Flash Attention requires the input shape to match the actual token length.
  // When dealing with prefix_cache or speculative decoding, it is necessary to
  // first fill in the missing parts
  bool reuse_prefix_config = prefix_caching_enabled_ || speculative_decoding_enabled_;
  model_creation_config.Init(model_config_, forwarding_context_.GetCosSinCacheTensor(),
                             model_run_config_.position_encoding, reuse_prefix_config, layer_num_on_node_,
                             forwarding_context_.model_input_);

  // create matmul layer
  CreateLayers(layer_creation_context_, model_creation_config);

  if (context_->IsChief()) {
    lm_head_ = std::make_shared<Linear<T>>("lm_head.weight", layer_creation_context_,
                                           model_creation_config.attn_config.model_config.quant_config.backend);
    if (model_run_config_.layernorm_position == NewLayerNormPosition::PRE_NORM) {
      lm_head_prenorm_ =
          std::make_shared<Layernorm<T>>("model.norm.weight", model_config_.layernorm_eps, layer_creation_context_);
    }
  }
}

template <typename T>
float* NewCommonModel<T>::GetLogitsPtr() {
  GetBlockManager()->SetDeviceId(rank_);
  return ((Tensor)forwarding_context_.model_output_->logits_tensor).GetPtr<float>();
}

template <typename T>
Status NewCommonModel<T>::EmbedTokensUseCpu(Tensor& embedding_weight, std::vector<ForwardRequest>& forward_reqs) {
  void* input_tokens_ptr = cpu_input_tokens_tensor_.GetPtr<void>();
  memcpy(input_tokens_ptr, forwarding_context_.model_input_->input_ids_cpu.data(),
         forwarding_context_.model_input_->input_ids_cpu.size() * sizeof(int));
  cpu_input_tokens_tensor_.shape = {forwarding_context_.model_input_->input_ids_cpu.size()};

  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferRef();
  cpu_emb_lookup_layer_->Forward({cpu_input_tokens_tensor_, cpu_tokens_emb_tensor_, embedding_weight}, residual_buffer);
  return Status();
}

template <typename T>
Status NewCommonModel<T>::EmbedTokensUseGpu(Tensor& embedding_weight) {
  // Wait the computation of input_ids.
  StreamWaitEvent(context_->GetComputeStreams()[rank_], forwarding_context_.model_input_->input_ids_event);

  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferRef();
  STATUS_CHECK_RETURN(emb_lookup_layer_->Forward(
      {forwarding_context_.model_input_->input_ids, forwarding_context_.model_input_->input_offset_uint64_tensor,
       forwarding_context_.model_input_->input_prefix_uint64_tensor, embedding_weight},
      residual_buffer));

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!context_->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(forwarding_context_.model_output_->compute_ready_event, context_->GetComputeStreams()[rank_]);
    StreamWaitEvent(context_->GetCommStreams()[rank_], forwarding_context_.model_output_->compute_ready_event);
  }

  if (forwarding_context_.model_communicator_) {
    forwarding_context_.model_communicator_->AllGather(
        {residual_buffer[0], forwarding_context_.f_buffers_.hidden_buffer_1_[0]}, residual_buffer);
  }
  return Status();
}

template <typename T>
bool NewCommonModel<T>::UpdateResponse(std::vector<ForwardRequest>& forward_reqs, Tensor& output,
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
std::vector<Tensor>& NewCommonModel<T>::GetHiddenUnitBufferRef() {
  if (context_->IsStandalone()) {
    return forwarding_context_.local_residual_buffer_;
  }

#ifdef ENABLE_ACL
  if (forwarding_context_.model_input_->infer_stage == InferStage::STAGE_CONTEXT) {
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
std::vector<Tensor>& NewCommonModel<T>::GetHiddenUnitBuffer(ForwardingContext<T>& forwarding_context_, bool do_recv) {
  // Copy to residual_buffer_ if first layer and not chief.
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferRef();
  if (do_recv) {
    Status status = RecvHiddenUnits(forwarding_context_.rank_ == 0);
    if (!status.OK()) {
      KLLM_LOG_ERROR << status.ToString();
    }
    bool is_prefill = forwarding_context_.model_input_->infer_stage == InferStage::STAGE_CONTEXT;
    CopyFromHiddenUnitBuffer(residual_buffer[0], GetCurrentHiddenUnitBuffer(), forwarding_context_.rank_, is_prefill);
  }
  return residual_buffer;
}

template <typename T>
void NewCommonModel<T>::SetHiddenUnitBuffer(std::vector<Tensor>& residual_buffer,
                                            ForwardingContext<T>& forwarding_context_) {
  // Copy to hidden_unit_buffer if not standalone.
  if (!forwarding_context_.context_->IsStandalone()) {
    bool is_prefill = forwarding_context_.model_input_->infer_stage == InferStage::STAGE_CONTEXT;
    StreamSynchronize(forwarding_context_.context_->GetComputeStreams()[forwarding_context_.rank_]);
    CopyToHiddenUnitBuffer(GetCurrentHiddenUnitBuffer(), residual_buffer[0], forwarding_context_.rank_, is_prefill);
  }
}

template <typename T>
Status NewCommonModel<T>::Forward(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                  std::vector<ForwardRequest>& forward_reqs, bool epilogue, const RunMode run_mode) {
  forwarding_context_.UpdateBeforeForward(forward_reqs, run_mode);

  // Set shape and type of hidden unit.
  SetHiddenUnitMeta({forwarding_context_.model_input_->input_ids.shape[0], model_config_.hidden_units},
                    model_config_.weight_data_type);

  if (!epilogue || run_mode == RunMode::kNextN) {
    if (context_->IsChief()) {
      LookupEmbedding(base_weight, forward_reqs);
    }
    LayerForward(forwarding_context_, run_mode);
  }

  // Invode lm head only in standalone mode.
  if (context_->IsStandalone() || epilogue) {
    LmHead(base_weight, forward_reqs, run_mode);
  }

  return Status();
}

template <typename T>
Status NewCommonModel<T>::LookupEmbedding(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                          std::vector<ForwardRequest>& forward_reqs, const RunMode run_mode) {
  // CPU embedding lookup
  // The output is stored in `residual_buffer` for residual connection in common
  // decoder.
  Tensor embedding_weight = base_weight->GetModelWeights("model.embed_tokens.weight");
  if (embedding_weight.device == MemoryDevice::MEMORY_HOST) {
    EmbedTokensUseCpu(embedding_weight, forward_reqs);
  }

  if (forwarding_context_.model_input_->is_cudagraph_capture_request) {
    StreamWaitEvent(context_->GetComputeStreams()[rank_], forwarding_context_.model_input_->kvcache_offset_event);
    StreamWaitEvent(context_->GetComputeStreams()[rank_], forwarding_context_.model_input_->rotary_embedding_event);
  }

  // GPU embedding lookup
  // The output is stored in `residual_buffer` for residual connection in common
  // decoder.
  if (embedding_weight.device == MemoryDevice::MEMORY_DEVICE) {
    EmbedTokensUseGpu(embedding_weight);
  }

  // refit input needs to be processed only in the multi-token forwarding.
  const bool is_multi_token_forward = forwarding_context_.model_input_->multi_token_request_num > 0;
  if (is_multi_token_forward && run_mode == RunMode::kMain) {
    std::vector<Tensor>& residual_buffer = GetHiddenUnitBufferRef();
    input_refit_layer_->Forward({forwarding_context_.model_input_->cpu_input_refit_tensor.pos_pair_tensor,
                                 forwarding_context_.model_input_->cpu_input_refit_tensor.emb_fp32_ptr_tensor},
                                residual_buffer);
  }

  return Status();
}

template <typename T>
Status NewCommonModel<T>::LmHead(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                 std::vector<ForwardRequest>& forward_reqs, RunMode run_mode) {
  const bool is_multi_token_forward = forwarding_context_.model_input_->multi_token_request_num > 0;
  std::vector<Tensor>& residual_buffer = GetHiddenUnitBuffer(
      forwarding_context_, !context_->IsStandalone() && context_->IsChief() && run_mode == RunMode::kMain);

  // save hidden result if enable MTP model
  if (model_run_config_.return_hidden_states && context_->IsChief() && run_mode == RunMode::kMain) {
    forwarding_context_.f_buffers_.mtp_hidden_buffer_[0].shape = residual_buffer[0].shape;
    forwarding_context_.f_buffers_.mtp_hidden_buffer_[0].dtype = residual_buffer[0].dtype;
    MemcpyAsync(forwarding_context_.f_buffers_.mtp_hidden_buffer_[0].template GetPtr<void>(),
                residual_buffer[0].template GetPtr<void>(), residual_buffer[0].GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                context_->GetComputeStreams()[rank_]);
  }

  if (is_multi_token_forward && run_mode == RunMode::kMain) {
    if (UpdateResponse(forward_reqs, residual_buffer[0], "transformer")) {
      StreamSynchronize(context_->GetComputeStreams()[rank_]);
      input_refit_layer_->Clear();
      return Status();
    }
  }

  // final norm
  // Only pre norm model performs final norm.
  // Both input and output are in `residual_buffer`.
  if (lm_head_prenorm_) {
    lm_head_prenorm_->Forward(residual_buffer, residual_buffer);
  }

  if (is_multi_token_forward && run_mode == RunMode::kMain) {
    if (UpdateResponse(forward_reqs, residual_buffer[0], "layernorm")) {
      StreamSynchronize(context_->GetComputeStreams()[rank_]);
      input_refit_layer_->Clear();
      return Status();
    }
  }

// assemble last token
// The input is stored in `residual_buffer`.
#ifdef ENABLE_CUDA
  STATUS_CHECK_RETURN(assemble_tokens_hidden_layer_->Forward(
      {residual_buffer[0], forwarding_context_.model_input_->logits_idx_uint64_tensor},
      forwarding_context_.f_buffers_.hidden_buffer_0_));
#elif defined(ENABLE_ACL)
  STATUS_CHECK_RETURN(assemble_tokens_hidden_layer_->Forward(
      {residual_buffer[0], forwarding_context_.model_input_->last_token_index_tensor,
       forwarding_context_.model_input_->input_prefix_uint64_tensor},
      forwarding_context_.f_buffers_.hidden_buffer_0_));
#endif

  // lm_head
  STATUS_CHECK_RETURN(lm_head_->Forward(forwarding_context_.f_buffers_.hidden_buffer_0_,
                                        forwarding_context_.f_buffers_.hidden_buffer_1_));
  std::swap(forwarding_context_.f_buffers_.hidden_buffer_1_, forwarding_context_.f_buffers_.hidden_buffer_0_);

  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl multiple event just enable when context.IsRunContextDecodeAndDecodeSerially() == false
  if (!context_->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(forwarding_context_.model_output_->compute_ready_event, context_->GetComputeStreams()[rank_]);
    StreamWaitEvent(context_->GetCommStreams()[rank_], forwarding_context_.model_output_->compute_ready_event);
  }

  if (forwarding_context_.model_communicator_) {
    forwarding_context_.model_communicator_->AllGather(
        {forwarding_context_.f_buffers_.hidden_buffer_0_[0], forwarding_context_.f_buffers_.hidden_buffer_1_[0]},
        forwarding_context_.f_buffers_.hidden_buffer_0_);
  }

  forwarding_context_.UpdateAfterForward(forward_reqs);

  std::vector<Tensor> logits_buffer{forwarding_context_.model_output_->logits_tensor};
  STATUS_CHECK_RETURN(cast_layer_->Forward(
      {forwarding_context_.f_buffers_.hidden_buffer_0_[0], forwarding_context_.attn_ctx_.forward_shape},
      logits_buffer));
  StreamSynchronize(context_->GetComputeStreams()[rank_]);

  input_refit_layer_->Clear();
  return Status();
}

template class NewCommonModel<float>;
template class NewCommonModel<float16>;
#ifdef ENABLE_BFLOAT16
template class NewCommonModel<bfloat16>;
#endif

}  // namespace ksana_llm
