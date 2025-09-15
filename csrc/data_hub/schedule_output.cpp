/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "data_hub/schedule_output.h"

#include "data_hub/data_hub.h"
#include "distributed/packet_util.h"
#include "ipc/ipc_func_serialization.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

static Status SerializeSamplingConfig(const SamplingConfig& sampling_config, void* ptr, size_t& offset) {
  // topk
  SerializePod<int>(sampling_config.topk, ptr, offset);

  // num_beams
  SerializePod<int>(sampling_config.num_beams, ptr, offset);

  // num_return_sequences
  SerializePod<int>(sampling_config.num_return_sequences, ptr, offset);

  // topp
  SerializePod<float>(sampling_config.topp, ptr, offset);

  // temperature
  SerializePod<float>(sampling_config.temperature, ptr, offset);

  // repetition_penalty
  SerializePod<float>(sampling_config.repetition_penalty, ptr, offset);

  // length_penalty
  SerializePod<float>(sampling_config.length_penalty, ptr, offset);

  // stop_token_ids
  SerializeVector<int>(sampling_config.stop_token_ids, ptr, offset);

  // ignore_eos
  SerializePod<bool>(sampling_config.ignore_eos, ptr, offset);

  // max_new_tokens
  SerializePod<int>(sampling_config.max_new_tokens, ptr, offset);

  // logprobs_num
  SerializePod<int>(sampling_config.logprobs_num, ptr, offset);

  // no_repeat_ngram_size
  SerializePod<int>(sampling_config.no_repeat_ngram_size, ptr, offset);

  // encoder_no_repeat_ngram_size
  SerializePod<int>(sampling_config.encoder_no_repeat_ngram_size, ptr, offset);

  // decoder_no_repeat_ngram_size
  SerializePod<int>(sampling_config.decoder_no_repeat_ngram_size, ptr, offset);

  // stop_strings
  SerializeVector<std::string>(sampling_config.stop_strings, ptr, offset);

  // json_schema
  SerializeString(sampling_config.json_schema, ptr, offset);

  // enable_structured_output
  SerializePod<bool>(sampling_config.enable_structured_output, ptr, offset);

  return Status();
}

static Status DeserializeSamplingConfig(SamplingConfig& sampling_config, const void* ptr, size_t& offset) {
  // topk
  sampling_config.topk = DeserializePod<int>(ptr, offset);

  // num_beams
  sampling_config.num_beams = DeserializePod<int>(ptr, offset);

  // num_return_sequences
  sampling_config.num_return_sequences = DeserializePod<int>(ptr, offset);

  // topp
  sampling_config.topp = DeserializePod<float>(ptr, offset);

  // temperature
  sampling_config.temperature = DeserializePod<float>(ptr, offset);

  // repetition_penalty
  sampling_config.repetition_penalty = DeserializePod<float>(ptr, offset);

  // length_penalty
  sampling_config.length_penalty = DeserializePod<float>(ptr, offset);

  // stop_token_ids
  DeserializeVector<int>(sampling_config.stop_token_ids, ptr, offset);

  // ignore_eos
  sampling_config.ignore_eos = DeserializePod<bool>(ptr, offset);

  // max_new_tokens
  sampling_config.max_new_tokens = DeserializePod<int>(ptr, offset);

  // logprobs_num
  sampling_config.logprobs_num = DeserializePod<int>(ptr, offset);

  // no_repeat_ngram_size
  sampling_config.no_repeat_ngram_size = DeserializePod<int>(ptr, offset);

  // encoder_no_repeat_ngram_size
  sampling_config.encoder_no_repeat_ngram_size = DeserializePod<int>(ptr, offset);

  // decoder_no_repeat_ngram_size
  sampling_config.decoder_no_repeat_ngram_size = DeserializePod<int>(ptr, offset);

  // top_strings
  DeserializeVector<std::string>(sampling_config.stop_strings, ptr, offset);

  // json_schema
  sampling_config.json_schema = DeserializeString(ptr, offset);

  // enable_structured_output
  sampling_config.enable_structured_output = DeserializePod<bool>(ptr, offset);

  return Status();
}

static Status SerializeInferRequests(const std::vector<std::shared_ptr<InferRequest>>& infer_reqs, void* ptr,
                                     size_t& offset) {
  // vec size
  SerializePod<size_t>(infer_reqs.size(), ptr, offset);

  for (auto req : infer_reqs) {
    // req_id
    SerializePod<int64_t>(req->req_id, ptr, offset);

    // model_name
    SerializeString(req->model_name, ptr, offset);

    // logits_custom_length
    SerializePod<size_t>(req->logits_custom_length, ptr, offset);

    // sampling_token_num
    SerializePod<size_t>(req->sampling_token_num, ptr, offset);

    // last_step_token_num
    SerializePod<size_t>(req->last_step_token_num, ptr, offset);

    // input_tokens
    SerializeVector<int>(req->input_tokens, ptr, offset);

    // mrotary_embedding_pos_offset
    SerializePod<int64_t>(req->mrotary_embedding_pos_offset, ptr, offset);

    // output_tokens
    SerializeVector<int>(req->output_tokens, ptr, offset);

    // draft_tokens, not supported.

    // accepted_hidden_states, not supported.

    // suggested_draft_num, not supported.

    // accepted_tokens
    SerializeVector<int>(req->accepted_tokens, ptr, offset);

    // forwarding_tokens_draft_num
    SerializePod<int64_t>(req->forwarding_tokens_draft_num, ptr, offset);

    // generated_token
    SerializePod<int>(req->generated_token, ptr, offset);

    // logprobs, not supported

    // request_target, not supported.

    // response, not supported.

    // cumulative_score
    SerializePod<float>(req->cumulative_score, ptr, offset);

    // sampling_config
    SerializeSamplingConfig(req->sampling_config, ptr, offset);

    // attn_dp_group_id
    SerializePod<uint32_t>(req->attn_dp_group_id, ptr, offset);

    // kv_comm_request_id
    SerializePod<int64_t>(req->kv_comm_request_id, ptr, offset);

    // kv_comm_group_key
    SerializeString(req->kv_comm_group_key, ptr, offset);

    // forwarding_tokens
    SerializeVector<int>(req->forwarding_tokens, ptr, offset);

    // sampling_result_tokens
    SerializeVector<int>(req->sampling_result_tokens, ptr, offset);

    // infer_stage
    SerializeEnum<InferStage>(req->infer_stage, ptr, offset);

    // step
    SerializePod<int>(req->step, ptr, offset);

    // kv_cached_token_num
    SerializePod<int>(req->kv_cached_token_num, ptr, offset);

    // mtp_kv_cached_token_num
    SerializePod<int>(req->mtp_kv_cached_token_num, ptr, offset);

    // kv_cache_blocks
    SerializeVectorOfVector<int>(req->kv_cache_blocks, ptr, offset);

    // block_token_num
    SerializePod<size_t>(req->block_token_num, ptr, offset);

    // logits_offset
    SerializePod<size_t>(req->logits_offset, ptr, offset);

    // swap_pending
    SerializePod<bool>(req->swap_pending, ptr, offset);

    // is_use_prefix_cache
    SerializePod<bool>(req->is_use_prefix_cache, ptr, offset);

    // prefix_cache_len
    SerializePod<int>(req->prefix_cache_len, ptr, offset);

    // flexible_cached_copy_tasks, not supported

    // ngram_dict, not supported.

    // is_cudagraph_capture_request, not supported.

    // timestamp_in_ms, not supported.

    // req_ctx, not supported.

    // incremental_decoded_str
    SerializeString(req->incremental_decoded_str, ptr, offset);

    // req_fsm, not supported.

    // fsm_state_id
    SerializePod<size_t>(req->fsm_state_id, ptr, offset);
  }

  return Status();
}

static Status SerializeExecutorInferRequests(const std::vector<std::shared_ptr<ExecutorInferRequest>>& infer_reqs,
                                             void* ptr, size_t& offset) {
  // vec size
  SerializePod<size_t>(infer_reqs.size(), ptr, offset);

  for (auto req : infer_reqs) {
    // req_id
    SerializePod<int64_t>(req->req_id, ptr, offset);

    // model_name
    SerializeString(req->model_name, ptr, offset);

    // logits_custom_length
    SerializePod<size_t>(req->logits_custom_length, ptr, offset);

    // sampling_token_num
    SerializePod<size_t>(req->sampling_token_num, ptr, offset);

    // last_step_token_num
    SerializePod<size_t>(req->last_step_token_num, ptr, offset);

    // input_tokens
    SerializeVector<int>(req->input_tokens, ptr, offset);

    // mrotary_embedding_pos_offset
    SerializePod<int64_t>(req->mrotary_embedding_pos_offset, ptr, offset);

    // output_tokens
    SerializeVector<int>(req->output_tokens, ptr, offset);

    // draft_tokens, not supported.

    // accepted_hidden_states, not supported.

    // suggested_draft_num, not supported.

    // accepted_tokens
    SerializeVector<int>(req->accepted_tokens, ptr, offset);

    // forwarding_tokens_draft_num
    SerializePod<int64_t>(req->forwarding_tokens_draft_num, ptr, offset);

    // generated_token
    SerializePod<int>(req->generated_token, ptr, offset);

    // logprobs, not supported

    // request_target, not supported.

    // response, not supported.

    // cumulative_score
    SerializePod<float>(req->cumulative_score, ptr, offset);

    // sampling_config
    SerializeSamplingConfig(req->sampling_config, ptr, offset);

    // attn_dp_group_id
    SerializePod<uint32_t>(req->attn_dp_group_id, ptr, offset);

    // kv_comm_request_id
    SerializePod<int64_t>(req->kv_comm_request_id, ptr, offset);

    // kv_comm_group_key
    SerializeString(req->kv_comm_group_key, ptr, offset);

    // forwarding_tokens
    SerializeVector<int>(req->forwarding_tokens, ptr, offset);

    // sampling_result_tokens
    SerializeVector<int>(req->sampling_result_tokens, ptr, offset);

    // infer_stage
    SerializeEnum<InferStage>(req->infer_stage, ptr, offset);

    // step
    SerializePod<int>(req->step, ptr, offset);

    // kv_cached_token_num
    SerializePod<int>(req->kv_cached_token_num, ptr, offset);

    // mtp_kv_cached_token_num
    SerializePod<int>(req->mtp_kv_cached_token_num, ptr, offset);

    // kv_cache_blocks
    SerializeVectorOfVector<int>(req->kv_cache_blocks, ptr, offset);

    // block_token_num
    SerializePod<size_t>(req->block_token_num, ptr, offset);

    // logits_offset
    SerializePod<size_t>(req->logits_offset, ptr, offset);

    // swap_pending
    SerializePod<bool>(req->swap_pending, ptr, offset);

    // is_use_prefix_cache
    SerializePod<bool>(req->is_use_prefix_cache, ptr, offset);

    // prefix_cache_len
    SerializePod<int>(req->prefix_cache_len, ptr, offset);

    // flexible_cached_copy_tasks, not supported

    // ngram_dict, not supported.

    // is_cudagraph_capture_request, not supported.

    // timestamp_in_ms, not supported.

    // req_ctx, not supported.

    // incremental_decoded_str
    SerializeString(req->incremental_decoded_str, ptr, offset);

    // req_fsm, not supported.

    // fsm_state_id
    SerializePod<size_t>(req->fsm_state_id, ptr, offset);
  }

  return Status();
}

static Status DeserializeInferRequests(std::vector<std::shared_ptr<ExecutorInferRequest>>& infer_reqs, const void* ptr,
                                       size_t& offset) {
  // vec size
  size_t vec_size = DeserializePod<size_t>(ptr, offset);

  for (size_t i = 0; i < vec_size; ++i) {
    std::shared_ptr<ExecutorInferRequest> req = std::make_shared<ExecutorInferRequest>();

    // req_id
    req->req_id = DeserializePod<int64_t>(ptr, offset);

    // model_name
    req->model_name = DeserializeString(ptr, offset);

    // logits_custom_length
    req->logits_custom_length = DeserializePod<size_t>(ptr, offset);

    // sampling_token_num
    req->sampling_token_num = DeserializePod<size_t>(ptr, offset);

    // last_step_token_num
    req->last_step_token_num = DeserializePod<size_t>(ptr, offset);

    // input_tokens
    DeserializeVector<int>(req->input_tokens, ptr, offset);

    // mrotary_embedding_pos_offset
    req->mrotary_embedding_pos_offset = DeserializePod<int64_t>(ptr, offset);

    // output_tokens
    DeserializeVector<int>(req->output_tokens, ptr, offset);

    // draft_tokens, not supported.

    // accepted_hidden_states, not supported.

    // suggested_draft_num, not supported.

    // accepted_tokens
    DeserializeVector<int>(req->accepted_tokens, ptr, offset);

    // forwarding_tokens_draft_num
    req->forwarding_tokens_draft_num = DeserializePod<int64_t>(ptr, offset);

    // generated_token
    req->generated_token = DeserializePod<int>(ptr, offset);

    // logprobs, not supported

    // request_target, not supported.

    // response, not supported.

    // cumulative_score
    req->cumulative_score = DeserializePod<float>(ptr, offset);

    // sampling_config
    DeserializeSamplingConfig(req->sampling_config, ptr, offset);

    // attn_dp_group_id
    req->attn_dp_group_id = DeserializePod<uint32_t>(ptr, offset);

    // kv_comm_request_id
    req->kv_comm_request_id = DeserializePod<int64_t>(ptr, offset);

    // kv_comm_group_key
    req->kv_comm_group_key = DeserializeString(ptr, offset);

    // forwarding_tokens
    DeserializeVector<int>(req->forwarding_tokens, ptr, offset);

    // sampling_result_tokens
    DeserializeVector<int>(req->sampling_result_tokens, ptr, offset);

    // infer_stage
    req->infer_stage = DeserializeEnum<InferStage>(ptr, offset);

    // step
    req->step = DeserializePod<int>(ptr, offset);

    // kv_cached_token_num
    req->kv_cached_token_num = DeserializePod<int>(ptr, offset);

    // mtp_kv_cached_token_num
    req->mtp_kv_cached_token_num = DeserializePod<int>(ptr, offset);

    // kv_cache_blocks
    DeserializeVectorOfVector<int>(req->kv_cache_blocks, ptr, offset);

    // block_token_num
    req->block_token_num = DeserializePod<size_t>(ptr, offset);

    // logits_offset
    req->logits_offset = DeserializePod<size_t>(ptr, offset);

    // swap_pending
    req->swap_pending = DeserializePod<bool>(ptr, offset);

    // is_use_prefix_cache
    req->is_use_prefix_cache = DeserializePod<bool>(ptr, offset);

    // prefix_cache_len
    req->prefix_cache_len = DeserializePod<int>(ptr, offset);

    // flexible_cached_copy_tasks, not supported

    // ngram_dict, not supported.

    // is_cudagraph_capture_request, not supported.

    // timestamp_in_ms, not supported.

    // req_ctx, not supported.

    // incremental_decoded_str
    req->incremental_decoded_str = DeserializeString(ptr, offset);

    // req_fsm, not supported.

    // fsm_state_id
    req->fsm_state_id = DeserializePod<size_t>(ptr, offset);

    infer_reqs.push_back(req);
  }

  return Status();
}

size_t ScheduleOutputParser::GetSerializedSize(const ScheduleOutput* schedule_output) {
  // Use a large enough memory temporarily, change to really size layer.
  return 64 * 1024 * 1024;
}

Status ScheduleOutputParser::SerializeScheduleOutput(const ScheduleOutput* schedule_output, void* ptr, size_t* bytes) {
  SerializeInit(*bytes);

  // multi_batch_id
  SerializePod<size_t>(schedule_output->multi_batch_id, ptr, *bytes);

  // is_sampling
  SerializePod<bool>(schedule_output->is_sampling, ptr, *bytes);

  // running reqs or executor running reqs.
  if (!schedule_output->running_reqs.empty()) {
    SerializeInferRequests(schedule_output->running_reqs, ptr, *bytes);
  } else if (!schedule_output->executor_running_reqs.empty()) {
    SerializeExecutorInferRequests(schedule_output->executor_running_reqs, ptr, *bytes);
  }

  return Status();
}

Status ScheduleOutputParser::DeserializeScheduleOutput(const void* ptr, ScheduleOutput* schedule_output) {
  size_t offset = 0;

  // multi_batch_id
  schedule_output->multi_batch_id = DeserializePod<size_t>(ptr, offset);

  // is_sampling
  schedule_output->is_sampling = DeserializePod<bool>(ptr, offset);

  // running reqs.
  DeserializeInferRequests(schedule_output->executor_running_reqs, ptr, offset);

  return Status();
}

ScheduleOutput* ScheduleOutputPool::GetScheduleOutput() {
  if (schedule_output_free_buffers_.Empty()) {
    ScheduleOutput* schedule_output = new ScheduleOutput();
    return schedule_output;
  }

  return schedule_output_free_buffers_.Get();
}

Status ScheduleOutputPool::FreeScheduleOutput(ScheduleOutput* schedule_output) {
  schedule_output->Clear();
  schedule_output_free_buffers_.Put(schedule_output);

  return Status();
}

Status ScheduleOutputPool::PutToRecvQueue(ScheduleOutput* schedule_output) {
  schedule_output_recv_buffers_.Put(schedule_output);
  return Status();
}

ScheduleOutput* ScheduleOutputPool::GetFromRecvQueue() { return schedule_output_recv_buffers_.Get(); }

Status ScheduleOutputPool::PutToSendQueue(ScheduleOutput* schedule_output) {
  size_t schedule_output_size = ScheduleOutputParser::GetSerializedSize(schedule_output);

  Packet* packet = GetRawPacket(schedule_output_size);
  if (packet == nullptr) {
    throw std::runtime_error("ControlChannel::ProcessSendScheduleLoop allocate memory error.");
  }

  size_t serialized_bytes;
  packet->type = PacketType::CONTROL_REQ_SCHEDULE;
  ScheduleOutputParser::SerializeScheduleOutput(schedule_output, packet->body, &serialized_bytes);
  packet->size = serialized_bytes;

  schedule_output_send_buffers_.Put(packet);
  return Status();
}

Packet* ScheduleOutputPool::GetFromSendQueue() { return schedule_output_send_buffers_.Get(); }

Status ScheduleOutputPool::Stop() {
  schedule_output_free_buffers_.Stop();
  schedule_output_send_buffers_.Stop();
  schedule_output_recv_buffers_.Stop();

  return Status();
}

}  // namespace ksana_llm
