/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/schedule_output.h"

#include "batch_scheduler/batch_scheduler_interface.h"
#include "distributed/packet_util.h"
#include "ipc/core/ipc_func_serialization.h"
#include "runtime/executor_infer_request.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

// The global batch scheduler, used to make mutex of serialization and schedule.
std::shared_ptr<BatchSchedulerInterface> ScheduleOutputParser::batch_scheduler_ = nullptr;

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

    // draft_tokens
    SerializeVector<int>(req->draft_tokens.mtp, ptr, offset);

    // accepted_hidden_states, not supported.

    // suggested_draft_num, not supported.

    // accepted_tokens
    SerializeVector<int>(req->accepted_tokens, ptr, offset);

    // forwarding_tokens_draft_num
    SerializePod<int64_t>(req->forwarding_tokens_draft_num, ptr, offset);

    // generated_tokens
    SerializeVector<int>(req->generated_tokens, ptr, offset);

    // logprobs, not supported

    // request_target, not supported.

    // response, not supported.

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

    // kv_cache_blocks
    SerializeVectorOfVector<int>(req->kv_cache_blocks, ptr, offset);

    // block_token_num
    SerializePod<size_t>(req->block_token_num, ptr, offset);

    // logits_offset
    SerializePod<size_t>(req->logits_offset, ptr, offset);

    // swap_pending
    SerializePod<bool>(req->swap_pending, ptr, offset);

    // prefix_cache_len
    SerializePod<int>(req->prefix_cache_len, ptr, offset);

    // flexible_cached_copy_tasks, not supported

    // ngram_dict, not supported.

    // is_cudagraph_capture_request, not supported.

    // timestamp_in_ms, not supported.

    // req_ctx, not supported.

    // incremental_decoded_str
    SerializeString(req->incremental_decoded_str, ptr, offset);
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

    // draft_tokens
    DeserializeVector<int>(req->draft_tokens.mtp, ptr, offset);

    // accepted_hidden_states, not supported.

    // suggested_draft_num, not supported.

    // accepted_tokens
    DeserializeVector<int>(req->accepted_tokens, ptr, offset);

    // forwarding_tokens_draft_num
    req->forwarding_tokens_draft_num = DeserializePod<int64_t>(ptr, offset);

    // generated_tokens
    DeserializeVector<int>(req->generated_tokens, ptr, offset);

    // logprobs, not supported

    // request_target, not supported.

    // response, not supported.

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

    // kv_cache_blocks
    DeserializeVectorOfVector<int>(req->kv_cache_blocks, ptr, offset);

    // block_token_num
    req->block_token_num = DeserializePod<size_t>(ptr, offset);

    // logits_offset
    req->logits_offset = DeserializePod<size_t>(ptr, offset);

    // swap_pending
    req->swap_pending = DeserializePod<bool>(ptr, offset);

    // prefix_cache_len
    req->prefix_cache_len = DeserializePod<int>(ptr, offset);

    // flexible_cached_copy_tasks, not supported

    // ngram_dict, not supported.

    // is_cudagraph_capture_request, not supported.

    // timestamp_in_ms, not supported.

    // req_ctx, not supported.

    // incremental_decoded_str
    req->incremental_decoded_str = DeserializeString(ptr, offset);

    infer_reqs.push_back(req);
  }

  return Status();
}

static Status SerializeInferRequestPatches(const std::vector<std::shared_ptr<InferRequestPatch>>& infer_req_patches,
                                           void* ptr, size_t& offset) {
  // vec size
  SerializePod<size_t>(infer_req_patches.size(), ptr, offset);

  for (auto req : infer_req_patches) {
    // req_id
    SerializePod<int64_t>(req->req_id, ptr, offset);

    // delta_forwarding_tokens
    SerializeVector<int>(req->delta_forwarding_tokens, ptr, offset);

    // forwarding_tokens_offset
    SerializePod<size_t>(req->forwarding_tokens_offset, ptr, offset);

    // forwarding_tokens_draft_num
    SerializePod<size_t>(req->forwarding_tokens_draft_num, ptr, offset);

    // kv_cached_token_num
    SerializePod<size_t>(req->kv_cached_token_num, ptr, offset);

    // prefix_cache_len
    SerializePod<int>(req->prefix_cache_len, ptr, offset);

    // delta_kv_cache_blocks
    SerializeVectorOfVector<int>(req->delta_kv_cache_blocks, ptr, offset);

    // kv_cache_blocks_offset
    SerializePod<size_t>(req->kv_cache_blocks_offset, ptr, offset);

    // infer_stage
    SerializeEnum<InferStage>(req->infer_stage, ptr, offset);

    // step
    req->step = DeserializePod<int>(ptr, offset);
  }

  return Status();
}

static Status DeserializeInferRequestPatches(std::vector<std::shared_ptr<InferRequestPatch>>& infer_req_patches,
                                             const void* ptr, size_t& offset) {
  // vec size
  size_t vec_size = DeserializePod<size_t>(ptr, offset);

  for (size_t i = 0; i < vec_size; ++i) {
    std::shared_ptr<InferRequestPatch> req_patch = std::make_shared<InferRequestPatch>();

    // req_id
    req_patch->req_id = DeserializePod<int64_t>(ptr, offset);

    // delta_forwarding_tokens
    DeserializeVector<int>(req_patch->delta_forwarding_tokens, ptr, offset);

    // forwarding_tokens_offset
    req_patch->forwarding_tokens_offset = DeserializePod<size_t>(ptr, offset);

    // forwarding_tokens_draft_num
    req_patch->forwarding_tokens_draft_num = DeserializePod<size_t>(ptr, offset);

    // kv_cached_token_num
    req_patch->kv_cached_token_num = DeserializePod<size_t>(ptr, offset);

    // prefix_cache_len
    req_patch->prefix_cache_len = DeserializePod<int>(ptr, offset);

    // delta_kv_cache_blocks
    DeserializeVectorOfVector<int>(req_patch->delta_kv_cache_blocks, ptr, offset);

    // kv_cache_blocks_offset
    req_patch->kv_cache_blocks_offset = DeserializePod<size_t>(ptr, offset);

    // infer_stage
    req_patch->infer_stage = DeserializeEnum<InferStage>(ptr, offset);

    // step
    req_patch->step = DeserializePod<int>(ptr, offset);

    infer_req_patches.push_back(req_patch);
  }

  return Status();
}

size_t ScheduleOutputParser::GetSerializedSize(const ScheduleOutput* schedule_output) {
  // Use a large enough memory temporarily, change to really size layer.
  return 64 * 1024 * 1024;
}

void ScheduleOutputParser::SetBatchScheduler(const std::shared_ptr<BatchSchedulerInterface> batch_scheduler) {
  batch_scheduler_ = batch_scheduler;
}

Status ScheduleOutputParser::SerializeScheduleOutput(const ScheduleOutput* schedule_output, void* ptr, size_t* bytes) {
  // Process full and patch requests.
  std::vector<std::shared_ptr<InferRequest>> full_running_reqs;
  std::vector<std::shared_ptr<InferRequestPatch>> patch_running_reqs;
  for (const auto& req : schedule_output->running_reqs) {
    if (!req->patch_transfer) {
      full_running_reqs.push_back(req);
      continue;
    }

    std::shared_ptr<InferRequestPatch> patch_req = std::make_shared<InferRequestPatch>();

    patch_req->step = req->step;
    patch_req->req_id = req->req_id;
    patch_req->infer_stage = req->infer_stage;
    patch_req->prefix_cache_len = req->prefix_cache_len;
    patch_req->kv_cached_token_num = req->kv_cached_token_num;
    patch_req->forwarding_tokens_draft_num = req->forwarding_tokens_draft_num;

    // TODO: transfer full forwarding_tokens & kv_cache_blocks now, change to incremental later.
    patch_req->forwarding_tokens_offset = 0;
    patch_req->delta_forwarding_tokens = req->forwarding_tokens;

    patch_req->kv_cache_blocks_offset = 0;
    patch_req->delta_kv_cache_blocks = req->kv_cache_blocks;

    patch_running_reqs.push_back(patch_req);
  }

  SerializeInit(*bytes);

  // schedule_id
  SerializePod<size_t>(schedule_output->schedule_id, ptr, *bytes);

  // finish_req_ids
  SerializeVectorOfVector(schedule_output->finish_req_ids, ptr, *bytes);

  // running reqs or executor running reqs.
  // NOTE: Use lock & unlock here, because running_reqs maybe modified in scheduler thread.
  // And this will cause wrong serialized bytes.
  batch_scheduler_->Lock();
  SerializeInferRequests(full_running_reqs, ptr, *bytes);
  SerializeInferRequestPatches(patch_running_reqs, ptr, *bytes);
  batch_scheduler_->Unlock();

  return Status();
}

Status ScheduleOutputParser::DeserializeScheduleOutput(const void* ptr, ScheduleOutput* schedule_output) {
  size_t offset = 0;

  // schedule_id
  schedule_output->schedule_id = DeserializePod<size_t>(ptr, offset);

  // finish_req_ids
  DeserializeVectorOfVector(schedule_output->finish_req_ids, ptr, offset);

  // running reqs.
  DeserializeInferRequests(schedule_output->executor_running_reqs, ptr, offset);
  DeserializeInferRequestPatches(schedule_output->running_req_patches, ptr, offset);

  return Status();
}

ScheduleOutput* ScheduleOutputPool::GetFreeScheduleOutput() {
  if (free_queue_.Empty()) {
    ScheduleOutput* schedule_output = new ScheduleOutput();
    return schedule_output;
  }

  return free_queue_.Get();
}

Status ScheduleOutputPool::FreeScheduleOutput(ScheduleOutput* schedule_output) {
  schedule_output->Clear();
  free_queue_.Put(schedule_output);

  return Status();
}

void ScheduleOutputPool::PutSendScheduleOutput(ScheduleOutput* schedule_output) {
  size_t schedule_output_size = ScheduleOutputParser::GetSerializedSize(schedule_output);

  Packet* packet = GetRawPacket(schedule_output_size);
  if (packet == nullptr) {
    throw std::runtime_error("ScheduleOutputPool::PutToSendQueue allocate memory error.");
  }

  size_t serialized_bytes;
  packet->type = PacketType::CONTROL_REQ_SCHEDULE;
  ScheduleOutputParser::SerializeScheduleOutput(schedule_output, packet->body, &serialized_bytes);
  packet->size = serialized_bytes;

  serialized_send_queue_.Put(packet);
}

Packet* ScheduleOutputPool::GetSendSerializedPacket() { return serialized_send_queue_.Get(); }

void ScheduleOutputPool::PutRecvSerializedPacket(Packet* packet) { serialized_recv_queue_.Put(packet); }

Packet* ScheduleOutputPool::GetRecvSerializedPacket() { return serialized_recv_queue_.Get(); }

Status ScheduleOutputPool::Stop() {
  free_queue_.Stop();

  serialized_send_queue_.Stop();
  serialized_recv_queue_.Stop();

  return Status();
}

}  // namespace ksana_llm
