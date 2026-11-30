/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/schedule_output.h"

#include <torch/torch.h>

#include "batch_scheduler/schedule_processor_interface.h"
#include "distributed/packet_util.h"
#include "ipc/core/ipc_func_serialization.h"
#include "multimodal/embedding_store.h"
#include "profiler/profile_event.h"
#include "runtime/executor_infer_request.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

// The global schedule processor, used to make mutex of serialization and schedule.
std::shared_ptr<ScheduleProcessorInterface> ScheduleOutputParser::schedule_processor_ = nullptr;

bool CanShareLocalEmbeddingMemory() {
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  return true;
#else
  return false;
#endif
}

void SerializeTensor(const Tensor& tensor, void* ptr, size_t& offset, bool local_shared_memory = true) {
  KLLM_CHECK_WITH_INFO(tensor.location == MemoryLocation::LOCATION_HOST, "Only supports serializing host tensor.");

  SerializeVector<size_t>(tensor.shape, ptr, offset);

  int32_t dtype_value = static_cast<int32_t>(tensor.dtype);
  SerializePod<int32_t>(dtype_value, ptr, offset);

  size_t data_size = tensor.GetTotalBytes();
  SerializePod<size_t>(data_size, ptr, offset);

  const auto region =
      (local_shared_memory && CanShareLocalEmbeddingMemory()) ? tensor.GetEmbeddingReference() : nullptr;
  SerializePod<bool>(region != nullptr, ptr, offset);
  if (region) {
    KLLM_CHECK_WITH_INFO(region->bytes == data_size, "Shared embedding tensor byte size mismatch");
    SerializeString(region->embedding_store_id, ptr, offset);
    SerializeString(region->name, ptr, offset);
    SerializePod<uint64_t>(region->capacity, ptr, offset);
    SerializePod<uint64_t>(region->generation, ptr, offset);
    SerializePod<uint64_t>(region->offset, ptr, offset);
    SerializePod<uint64_t>(region->bytes, ptr, offset);
    return;
  }

  uint8_t* dst = reinterpret_cast<uint8_t*>(ptr);
  std::memcpy(dst + offset, tensor.GetPtr<void>(), data_size);
  offset += data_size;
}

void DeserializeTensor(Tensor& tensor, const void* ptr, size_t& offset) {
  std::vector<size_t> shape;
  DeserializeVector<size_t>(shape, ptr, offset);

  int32_t dtype_value = DeserializePod<int32_t>(ptr, offset);
  DataType dtype = static_cast<DataType>(dtype_value);

  size_t data_size = DeserializePod<size_t>(ptr, offset);

  if (DeserializePod<bool>(ptr, offset)) {
    EmbeddingReference region;
    region.embedding_store_id = DeserializeString(ptr, offset);
    region.name = DeserializeString(ptr, offset);
    region.capacity = DeserializePod<uint64_t>(ptr, offset);
    region.generation = DeserializePod<uint64_t>(ptr, offset);
    region.offset = DeserializePod<uint64_t>(ptr, offset);
    region.bytes = DeserializePod<uint64_t>(ptr, offset);
    KLLM_CHECK_WITH_INFO(region.bytes == data_size, "Shared embedding tensor byte size mismatch");
    auto mapped = EmbeddingStore::MapForTensor(region);
    tensor = Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, dtype, shape, mapped.get(), mapped,
                                        std::make_shared<EmbeddingReference>(std::move(region)));
    return;
  }

  const uint8_t* src = reinterpret_cast<const uint8_t*>(ptr);

  tensor = Tensor(MemoryLocation::LOCATION_HOST, dtype, shape);
  std::memcpy(tensor.GetPtr<void>(), src + offset, data_size);
  offset += data_size;
}

void SerializeVectorOfTensor(const std::vector<Tensor>& tensors, void* ptr, size_t& offset, bool local_shared_memory) {
  SerializePod<size_t>(tensors.size(), ptr, offset);
  for (size_t i = 0; i < tensors.size(); i++) {
    SerializeTensor(tensors[i], ptr, offset, local_shared_memory);
  }
}

void DeserializeVectorOfTensor(std::vector<Tensor>& tensors, const void* ptr, size_t& offset) {
  size_t nums = DeserializePod<size_t>(ptr, offset);
  tensors.resize(nums);
  for (size_t i = 0; i < nums; ++i) {
    DeserializeTensor(tensors[i], ptr, offset);
  }
}

static Status SerializeEmbeddingSlice(const EmbeddingSlice& embedding_slice, void* ptr, size_t& offset,
                                      bool local_shared_memory) {
  // pos
  SerializeVector<int>(embedding_slice.pos, ptr, offset);

  // embeddings
  SerializeVectorOfVector<float>(embedding_slice.embeddings, ptr, offset);

  // embedding_tensors
  SerializeVectorOfTensor(embedding_slice.embedding_tensors, ptr, offset, local_shared_memory);

  // additional_tensors
  SerializeVectorOfTensor(embedding_slice.additional_tensors, ptr, offset, local_shared_memory);

  return Status();
}

static Status DeserializeEmbeddingSlice(EmbeddingSlice& embedding_slice, const void* ptr, size_t& offset) {
  // pos
  DeserializeVector<int>(embedding_slice.pos, ptr, offset);

  // embeddings
  DeserializeVectorOfVector<float>(embedding_slice.embeddings, ptr, offset);

  // embedding_tensors
  DeserializeVectorOfTensor(embedding_slice.embedding_tensors, ptr, offset);

  // additional_tensors
  DeserializeVectorOfTensor(embedding_slice.additional_tensors, ptr, offset);

  return Status();
}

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

  // regex
  SerializeString(sampling_config.regex, ptr, offset);

  // grammar
  SerializeString(sampling_config.grammar, ptr, offset);

  // structural_tag
  SerializeString(sampling_config.structural_tag, ptr, offset);

  // enable_structured_output
  SerializePod<bool>(sampling_config.enable_structured_output, ptr, offset);

  // enable_thinking
  SerializePod<bool>(sampling_config.enable_thinking, ptr, offset);

  // ptp_token_num
  SerializePod<int>(sampling_config.ptp_token_num, ptr, offset);

  return Status();
}

static Status SerializeStructuredGeneratorConfig(const StructuredGeneratorConfig& config, void* ptr, size_t& offset) {
  // constraint_type
  SerializeEnum<StructuredConstraintType>(config.constraint_type, ptr, offset);

  // constraint_spec
  SerializeString(config.constraint_spec, ptr, offset);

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

  // regex
  sampling_config.regex = DeserializeString(ptr, offset);

  // grammar
  sampling_config.grammar = DeserializeString(ptr, offset);

  // structural_tag
  sampling_config.structural_tag = DeserializeString(ptr, offset);

  // enable_structured_output
  sampling_config.enable_structured_output = DeserializePod<bool>(ptr, offset);

  // enable_thinking
  sampling_config.enable_thinking = DeserializePod<bool>(ptr, offset);

  // ptp_token_num
  sampling_config.ptp_token_num = DeserializePod<int>(ptr, offset);

  return Status();
}

static Status DeserializeStructuredGeneratorConfig(StructuredGeneratorConfig& config, const void* ptr, size_t& offset) {
  // constraint_type
  config.constraint_type = DeserializeEnum<StructuredConstraintType>(ptr, offset);

  // constraint_spec
  config.constraint_spec = DeserializeString(ptr, offset);

  KLLM_LOG_DEBUG << "Deserialized StructuredGeneratorConfig: " << "constraint_type="
                 << static_cast<int>(config.constraint_type) << ", constraint_spec=" << config.constraint_spec;

  return Status();
}

// full transfer 序列化时优先读 Launch 时刻快照中的易竞态字段 (forwarding_tokens / kv_cached_token_num 等),
// 避免异步序列化线程读到后续 LaunchPlanningTask 已修改的 req->*.
static const InferRequestSerializationSnapshot* FindReqSnapshot(
    const std::unordered_map<int64_t, InferRequestSerializationSnapshot>* req_snapshots, int64_t req_id) {
  if (req_snapshots == nullptr) {
    return nullptr;
  }
  auto it = req_snapshots->find(req_id);
  if (it == req_snapshots->end()) {
    return nullptr;
  }
  return &it->second;
}

static Status SerializeInferRequests(
    const std::vector<std::shared_ptr<InferRequest>>& infer_reqs,
    const std::unordered_map<int64_t, InferRequestSerializationSnapshot>* req_snapshots, void* ptr, size_t& offset,
    bool local_shared_memory) {
  // vec size
  SerializePod<size_t>(infer_reqs.size(), ptr, offset);

  for (auto req : infer_reqs) {
    const InferRequestSerializationSnapshot* snap = FindReqSnapshot(req_snapshots, req->req_id);
    // req_id
    SerializePod<int64_t>(req->req_id, ptr, offset);
    SerializePod<uint8_t>(static_cast<uint8_t>(req->internal_warmup), ptr, offset);

    // logits_custom_length
    SerializePod<size_t>(req->logits_custom_length, ptr, offset);

    // sampling_token_num
    SerializePod<size_t>(snap ? snap->sampling_token_num : req->sampling_token_num, ptr, offset);

    // last_step_token_num
    SerializePod<size_t>(req->last_step_token_num, ptr, offset);

    // input_tokens
    SerializeVector<int>(req->input_tokens, ptr, offset);

    // mrotary_embedding_pos_offset
    SerializePod<int64_t>(req->mrotary_embedding_pos_offset, ptr, offset);

    // xdrotary_embedding_pos_offset
    SerializePod<int64_t>(req->xdrotary_embedding_pos_offset, ptr, offset);

    // output_tokens
    SerializeVector<int>(req->output_tokens, ptr, offset);

    // draft_tokens
    SerializeVector<int>(req->draft_tokens.mtp, ptr, offset);
    SerializeVector<int>(req->draft_tokens.spec, ptr, offset);
    SerializeVector<int>(req->draft_tokens.ptp, ptr, offset);

    // accepted_hidden_states, not supported.

    // suggested_draft_num, not supported.

    // accepted_tokens
    SerializeVector<int>(req->accepted_tokens, ptr, offset);

    // forwarding_tokens_draft_num
    SerializePod<int64_t>(snap ? snap->forwarding_tokens_draft_num : req->forwarding_tokens_draft_num, ptr, offset);

    // generated_tokens
    SerializeVector<int>(req->generated_tokens, ptr, offset);

    // logprobs, not supported

    // request_target
    // Serialize std::unordered_map<std::string, TargetDescribe>
    SerializePod<size_t>(req->request_target.size(), ptr, offset);
    for (const auto& [target, request_describe] : req->request_target) {
      SerializeString(target, ptr, offset);
      SerializeVector<int>(request_describe.cutoff_layer, ptr, offset);
      SerializeVector<int>(request_describe.token_id, ptr, offset);
      SerializeVector<std::pair<int, int>>(request_describe.slice_pos, ptr, offset);
      SerializeEnum<TokenReduceMode>(request_describe.token_reduce_mode, ptr, offset);
      SerializePod<int>(request_describe.input_top_logprobs_num, ptr, offset);
    }

    // response doesn't need to be transferred

    // sampling_config
    SerializeSamplingConfig(req->sampling_config, ptr, offset);

    // attn_dp_group_id
    SerializePod<uint32_t>(req->attn_dp_group_id, ptr, offset);

    // kv_comm_group_key
    SerializeString(req->kv_comm_group_key, ptr, offset);

    // forwarding_tokens
    if (snap) {
      SerializeVector<int>(snap->forwarding_tokens, ptr, offset);
    } else {
      SerializeVector<int>(req->forwarding_tokens, ptr, offset);
    }

    // sampling_result_tokens
    SerializeVector<int>(req->sampling_result_tokens, ptr, offset);

    // infer_stage
    SerializeEnum<InferStage>(snap ? snap->infer_stage : req->infer_stage, ptr, offset);

    // step
    SerializePod<int>(snap ? snap->step : req->step, ptr, offset);

    // kv_cached_token_num
    SerializePod<int>(snap ? snap->kv_cached_token_num : req->kv_cached_token_num, ptr, offset);
    SerializePod<size_t>(snap ? snap->fa_cached_token_num : req->fa_cached_token_num, ptr, offset);
    // kv_from_remote (pd_v2). Mirrors the patch path; see SerializeInferRequestPatches.
    // Without this, the FIRST-time send of a PD request lands on the
    // Executor with kv_from_remote=false, which routes ForwardRequest::GetType
    // to kFlash (prefill kernel) — Decode then re-prefills the prompt and
    // overwrites the bytes peer Prefill RDMA-wrote, producing degenerate
    // output.
    SerializePod<bool>(req->pd_v2.kv_from_remote, ptr, offset);

    // is_last_prefill_step (pd_v2 split-fuse). Read from snapshot like `step`
    // so a next-step overwrite (chunk k -> k+1) can't leak a premature
    // last-chunk flag into this step's KV write decision.
    SerializePod<bool>(snap ? snap->is_last_prefill_step : req->is_last_prefill_step, ptr, offset);

    // kv_cache_blocks
    if (snap) {
      SerializeVector<int>(snap->kv_cache_blocks, ptr, offset);
    } else {
      SerializeVector<int>(req->kv_cache_blocks, ptr, offset);
    }

    // swa_kv_cache_blocks
    if (snap) {
      SerializeVector<int>(snap->swa_kv_cache_blocks, ptr, offset);
    } else {
      SerializeVector<int>(req->swa_kv_cache_blocks, ptr, offset);
    }

    // swa_kv_cache_block_idx_offsets
    if (snap) {
      SerializeVector<size_t>(snap->swa_kv_cache_block_idx_offsets, ptr, offset);
    } else {
      SerializeVector<size_t>(req->swa_kv_cache_block_idx_offsets, ptr, offset);
    }

    SerializePod<int>(snap ? snap->mamba_kv_cache_block_id : req->mamba_kv_cache_block_id, ptr, offset);

    // block_token_num
    SerializePod<size_t>(req->block_token_num, ptr, offset);

    // logits_offset
    SerializePod<size_t>(req->logits_offset, ptr, offset);

    // prefix_cache_len
    SerializePod<int>(snap ? snap->prefix_cache_len : req->prefix_cache_len, ptr, offset);
    SerializePod<int>(snap ? snap->nextn_boundary_src_block : req->nextn_boundary_src_block, ptr, offset);

    // shared_req_ids (intra-batch prefix sharing)
    SerializeVector<int64_t>(req->shared_req_ids, ptr, offset);

    // flexible_cached_copy_tasks, not supported

    // ngram_dict, not supported.

    // timestamp_in_us, not supported.

    // req_ctx, not supported.

    // incremental_decoded_str
    SerializeString(req->incremental_decoded_str, ptr, offset);

    // input_refit_embedding
    // NOTE(jinxcwu) 只在context需要多模态数据，需要放在infer_stage后面
    // TODO(jinxcwu) 这里好像只调用一次，可以不用做判断
    if ((snap ? snap->infer_stage : req->infer_stage) == InferStage::kContext) {
      SerializeEmbeddingSlice(req->input_refit_embedding, ptr, offset, local_shared_memory);
    }

    // need_recreate_generator (serialize first to decide whether to serialize config)
    SerializePod<bool>(req->need_recreate_generator, ptr, offset);

    // structured_generator_config (only serialize if need_recreate_generator is true)
    if (req->need_recreate_generator) {
      SerializeStructuredGeneratorConfig(req->structured_generator_config, ptr, offset);
    }

    // pd_v2 DecodeTopology: Decode-side KV pool routing (folds DeepSeek-V4
    // SWA/compressor-state targets into the PP stages model). Travels with
    // the **first** (full) ExecutorInferRequest only — same convention as
    // structured_generator_config above. Empty stages = non-pd_v2, no overhead.
    const auto& topo = req->pd_v2.decode_topology;
    SerializePod<uint32_t>(topo.attn_tp_decode, ptr, offset);
    SerializePod<uint32_t>(topo.attn_dp_group_id, ptr, offset);
    SerializePod<uint64_t>(topo.element_size, ptr, offset);
    SerializePod<uint32_t>(topo.cached_block_count, ptr, offset);
    SerializePod<uint32_t>(topo.decode_prefix_cache_offset, ptr, offset);
    SerializeVector<int>(topo.kv_block_ids, ptr, offset);
    // DeepSeek-V4 SWA shared fields (mirror deserialize side below).
    SerializeVector<int>(topo.swa_kv_block_ids, ptr, offset);
    SerializeVector<uint32_t>(topo.swa_block_idx_offsets, ptr, offset);
    SerializePod<uint32_t>(topo.swa_cached_block_count, ptr, offset);
    // DeepSeek-V4 PP cross-stage compressor slot (chief-authority). The ONLY channel that
    // carries the adopted slot to the remote PP-worker decode executor (the per-stage
    // state_targets slot lives only in the Prefill-bound topology). -1 when absent.
    SerializePod<int32_t>(topo.pd_v2_compressor_slot, ptr, offset);
    SerializePod<size_t>(topo.stages.size(), ptr, offset);
    for (const auto& st : topo.stages) {
      SerializePod<uint32_t>(st.stage_idx, ptr, offset);
      SerializePod<uint32_t>(st.layer_lo, ptr, offset);
      SerializePod<uint32_t>(st.layer_hi, ptr, offset);
      SerializePod<uint32_t>(st.nextn_lo, ptr, offset);
      SerializePod<uint32_t>(st.nextn_hi, ptr, offset);
      SerializePod<uint32_t>(st.node_layer_num, ptr, offset);
      SerializeString(st.inference_addr, ptr, offset);
      SerializePod<uint64_t>(st.block_size, ptr, offset);
      SerializePod<size_t>(st.kv_pool_base_va.size(), ptr, offset);
      for (uint64_t va : st.kv_pool_base_va) {
        SerializePod<uint64_t>(va, ptr, offset);
      }
      // Per-layer prefix-sum KV offsets inside one block (non-uniform models;
      // empty ⇒ legacy element_size stride). Both ends of this IPC are the same
      // build, so no schema-evolution concern — only keep the two sides in sync.
      SerializeVector<uint64_t>(st.layer_offsets, ptr, offset);
      // DeepSeek-V4 per-rank SWA/compressor-state targets.
      SerializePod<size_t>(st.state_targets.size(), ptr, offset);
      for (const auto& t : st.state_targets) {
        SerializePod<uint64_t>(t.swa_kv_pool_base_va, ptr, offset);
        SerializePod<uint64_t>(t.c128_state_base_va, ptr, offset);
        SerializePod<int32_t>(t.decode_compressor_slot_id, ptr, offset);
        SerializePod<uint64_t>(t.c128_slot_stride_bytes, ptr, offset);
        SerializePod<uint64_t>(t.c4_state_base_va, ptr, offset);
        SerializePod<uint64_t>(t.c4_slot_stride_bytes, ptr, offset);
        SerializePod<uint64_t>(t.c4_indexer_state_base_va, ptr, offset);
        SerializePod<uint64_t>(t.c4_indexer_slot_stride_bytes, ptr, offset);
      }
    }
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
    req->internal_warmup = static_cast<InternalWarmupType>(DeserializePod<uint8_t>(ptr, offset));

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

    // xdrotary_embedding_pos_offset
    req->xdrotary_embedding_pos_offset = DeserializePod<int64_t>(ptr, offset);

    // output_tokens
    DeserializeVector<int>(req->output_tokens, ptr, offset);

    // draft_tokens
    DeserializeVector<int>(req->spec_state.draft_tokens.mtp, ptr, offset);
    DeserializeVector<int>(req->spec_state.draft_tokens.spec, ptr, offset);
    DeserializeVector<int>(req->spec_state.draft_tokens.ptp, ptr, offset);

    // accepted_hidden_states, not supported.

    // suggested_draft_num, not supported.

    // accepted_tokens
    DeserializeVector<int>(req->spec_state.accepted_tokens, ptr, offset);

    // forwarding_tokens_draft_num
    req->spec_state.forwarding_tokens_draft_num = DeserializePod<int64_t>(ptr, offset);

    // generated_tokens
    DeserializeVector<int>(req->generated_tokens, ptr, offset);

    // logprobs, not supported

    // request_target
    // Deserialize std::unordered_map<std::string, TargetDescribe>
    const size_t request_target_size = DeserializePod<size_t>(ptr, offset);
    for (size_t i = 0; i < request_target_size; i++) {
      const std::string target = DeserializeString(ptr, offset);
      TargetDescribe request_describe;
      DeserializeVector<int>(request_describe.cutoff_layer, ptr, offset);
      DeserializeVector<int>(request_describe.token_id, ptr, offset);
      DeserializeVector<std::pair<int, int>>(request_describe.slice_pos, ptr, offset);
      request_describe.token_reduce_mode = DeserializeEnum<TokenReduceMode>(ptr, offset);
      request_describe.input_top_logprobs_num = DeserializePod<int>(ptr, offset);
      req->request_target.emplace(target, request_describe);
    }

    // response doesn't need to be transferred

    // sampling_config
    DeserializeSamplingConfig(req->sampling_config, ptr, offset);

    // attn_dp_group_id
    req->attn_dp_group_id = DeserializePod<uint32_t>(ptr, offset);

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
    req->fa_cached_token_num = DeserializePod<size_t>(ptr, offset);

    // kv_from_remote (pd_v2). See SerializeInferRequests for rationale.
    req->kv_from_remote = DeserializePod<bool>(ptr, offset);

    // is_last_prefill_step (pd_v2 split-fuse). See SerializeInferRequests.
    req->is_last_prefill_step = DeserializePod<bool>(ptr, offset);

    // kv_cache_blocks
    DeserializeVector<int>(req->kv_cache_blocks, ptr, offset);

    // swa_kv_cache_blocks
    DeserializeVector<int>(req->swa_kv_cache_blocks, ptr, offset);

    // swa_kv_cache_block_idx_offsets
    DeserializeVector<size_t>(req->swa_kv_cache_block_idx_offsets, ptr, offset);

    req->mamba_kv_cache_block_id = DeserializePod<int>(ptr, offset);

    // block_token_num
    req->block_token_num = DeserializePod<size_t>(ptr, offset);

    // logits_offset
    req->logits_offset = DeserializePod<size_t>(ptr, offset);

    // prefix_cache_len
    req->prefix_cache_len = DeserializePod<int>(ptr, offset);
    req->nextn_boundary_src_block = DeserializePod<int>(ptr, offset);
    InheritNextnCacheFromPrefixHit(req->spec_state, req->prefix_cache_len);

    // shared_req_ids (intra-batch prefix sharing)
    DeserializeVector<int64_t>(req->shared_req_ids, ptr, offset);

    // flexible_cached_copy_tasks, not supported

    // ngram_dict, not supported.

    // timestamp_in_us, not supported.

    // req_ctx, not supported.

    // incremental_decoded_str
    req->incremental_decoded_str = DeserializeString(ptr, offset);

    // input_refit_embedding
    if (req->infer_stage == InferStage::kContext) {
      DeserializeEmbeddingSlice(req->input_refit_embedding, ptr, offset);
    }

    // need_create_generator (deserialize first to decide whether to deserialize config)
    req->need_create_generator = DeserializePod<bool>(ptr, offset);

    // structured_generator_config (only deserialize if need_create_generator is true)
    if (req->need_create_generator) {
      DeserializeStructuredGeneratorConfig(req->structured_generator_config, ptr, offset);
    }

    {
      auto& topo = req->pd_v2_decode_topology;
      topo.attn_tp_decode = DeserializePod<uint32_t>(ptr, offset);
      topo.attn_dp_group_id = DeserializePod<uint32_t>(ptr, offset);
      topo.element_size = DeserializePod<uint64_t>(ptr, offset);
      topo.cached_block_count = DeserializePod<uint32_t>(ptr, offset);
      topo.decode_prefix_cache_offset = DeserializePod<uint32_t>(ptr, offset);
      DeserializeVector<int>(topo.kv_block_ids, ptr, offset);
      // DeepSeek-V4 SWA shared fields (mirror serialize side above).
      DeserializeVector<int>(topo.swa_kv_block_ids, ptr, offset);
      DeserializeVector<uint32_t>(topo.swa_block_idx_offsets, ptr, offset);
      topo.swa_cached_block_count = DeserializePod<uint32_t>(ptr, offset);
      // DeepSeek-V4 PP cross-stage compressor slot (chief-authority) — mirror serialize.
      topo.pd_v2_compressor_slot = DeserializePod<int32_t>(ptr, offset);
      const size_t stage_count = DeserializePod<size_t>(ptr, offset);
      topo.stages.resize(stage_count);
      for (size_t i = 0; i < stage_count; ++i) {
        auto& st = topo.stages[i];
        st.stage_idx = DeserializePod<uint32_t>(ptr, offset);
        st.layer_lo = DeserializePod<uint32_t>(ptr, offset);
        st.layer_hi = DeserializePod<uint32_t>(ptr, offset);
        st.nextn_lo = DeserializePod<uint32_t>(ptr, offset);
        st.nextn_hi = DeserializePod<uint32_t>(ptr, offset);
        st.node_layer_num = DeserializePod<uint32_t>(ptr, offset);
        st.inference_addr = DeserializeString(ptr, offset);
        st.block_size = DeserializePod<uint64_t>(ptr, offset);
        const size_t va_count = DeserializePod<size_t>(ptr, offset);
        st.kv_pool_base_va.resize(va_count);
        for (size_t j = 0; j < va_count; ++j) {
          st.kv_pool_base_va[j] = DeserializePod<uint64_t>(ptr, offset);
        }
        // Per-layer prefix-sum KV offsets inside one block (see serialize side).
        DeserializeVector<uint64_t>(st.layer_offsets, ptr, offset);
        // DeepSeek-V4 per-rank SWA/compressor-state targets.
        const size_t state_count = DeserializePod<size_t>(ptr, offset);
        st.state_targets.resize(state_count);
        for (size_t k = 0; k < state_count; ++k) {
          auto& t = st.state_targets[k];
          t.swa_kv_pool_base_va = DeserializePod<uint64_t>(ptr, offset);
          t.c128_state_base_va = DeserializePod<uint64_t>(ptr, offset);
          t.decode_compressor_slot_id = DeserializePod<int32_t>(ptr, offset);
          t.c128_slot_stride_bytes = DeserializePod<uint64_t>(ptr, offset);
          t.c4_state_base_va = DeserializePod<uint64_t>(ptr, offset);
          t.c4_slot_stride_bytes = DeserializePod<uint64_t>(ptr, offset);
          t.c4_indexer_state_base_va = DeserializePod<uint64_t>(ptr, offset);
          t.c4_indexer_slot_stride_bytes = DeserializePod<uint64_t>(ptr, offset);
        }
      }
    }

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
    SerializePod<size_t>(req->fa_cached_token_num, ptr, offset);

    // kv_from_remote (pd_v2)
    SerializePod<bool>(req->kv_from_remote, ptr, offset);

    // is_last_prefill_step (pd_v2 split-fuse)
    SerializePod<bool>(req->is_last_prefill_step, ptr, offset);

    // prefix_cache_len
    SerializePod<int>(req->prefix_cache_len, ptr, offset);

    // shared_req_ids (intra-batch prefix sharing)
    SerializeVector<int64_t>(req->shared_req_ids, ptr, offset);

    // delta_kv_cache_blocks
    SerializeVector<int>(req->delta_kv_cache_blocks, ptr, offset);

    // kv_cache_blocks_offset
    SerializePod<size_t>(req->kv_cache_blocks_offset, ptr, offset);

    // swa_kv_cache_blocks (full list, not incremental)
    SerializeVector<int>(req->swa_kv_cache_blocks, ptr, offset);

    // swa_kv_cache_block_idx_offsets
    SerializeVector<size_t>(req->swa_kv_cache_block_idx_offsets, ptr, offset);

    SerializePod<int>(req->mamba_kv_cache_block_id, ptr, offset);

    // infer_stage
    SerializeEnum<InferStage>(req->infer_stage, ptr, offset);

    // step
    SerializePod<int>(req->step, ptr, offset);

    // sampling_token_num
    SerializePod<size_t>(req->sampling_token_num, ptr, offset);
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
    req_patch->fa_cached_token_num = DeserializePod<size_t>(ptr, offset);

    // kv_from_remote (pd_v2)
    req_patch->kv_from_remote = DeserializePod<bool>(ptr, offset);

    // is_last_prefill_step (pd_v2 split-fuse)
    req_patch->is_last_prefill_step = DeserializePod<bool>(ptr, offset);

    // prefix_cache_len
    req_patch->prefix_cache_len = DeserializePod<int>(ptr, offset);

    // shared_req_ids (intra-batch prefix sharing)
    DeserializeVector<int64_t>(req_patch->shared_req_ids, ptr, offset);

    // delta_kv_cache_blocks
    DeserializeVector<int>(req_patch->delta_kv_cache_blocks, ptr, offset);

    // kv_cache_blocks_offset
    req_patch->kv_cache_blocks_offset = DeserializePod<size_t>(ptr, offset);

    // swa_kv_cache_blocks (full list, not incremental)
    DeserializeVector<int>(req_patch->swa_kv_cache_blocks, ptr, offset);

    // swa_kv_cache_block_idx_offsets
    DeserializeVector<size_t>(req_patch->swa_kv_cache_block_idx_offsets, ptr, offset);

    req_patch->mamba_kv_cache_block_id = DeserializePod<int>(ptr, offset);

    // infer_stage
    req_patch->infer_stage = DeserializeEnum<InferStage>(ptr, offset);

    // step
    req_patch->step = DeserializePod<int>(ptr, offset);

    // sampling_token_num
    req_patch->sampling_token_num = DeserializePod<size_t>(ptr, offset);

    infer_req_patches.push_back(req_patch);
  }

  return Status();
}

size_t ScheduleOutputParser::GetSerializedSize(const ScheduleOutput* schedule_output) {
  if (!schedule_output->build_ahead_tokens.empty()) {
    return 2 * sizeof(uint32_t) + 2 * sizeof(size_t) +
           schedule_output->build_ahead_tokens.size() * sizeof(std::pair<int64_t, int>);
  }
  // Use a large enough memory temporarily, change to really size layer.
  return 64 * 1024 * 1024;
}

void ScheduleOutputParser::SetScheduleProcessor(const std::shared_ptr<ScheduleProcessorInterface> schedule_processor) {
  schedule_processor_ = schedule_processor;
}

Status ScheduleOutputParser::SnapshotTransferState(ScheduleOutput* schedule_output) {
  PROFILE_EVENT_SCOPE(snapshot_transfer_state_total, "Engine.SnapshotTransferState.Total");
  KLLM_CHECK_WITH_INFO(schedule_processor_ != nullptr,
                       "ScheduleOutputParser::schedule_processor_ is nullptr. "
                       "Call SetScheduleProcessor before SnapshotTransferState.");

  schedule_output->running_reqs_full.clear();
  schedule_output->running_req_patches.clear();

  // 按 patch_transfer 分流: full transfer 走 InferRequest, 增量走 InferRequestPatch.
  // patch_transfer 与 forwarding_tokens 等字段均优先读 req_serialization_snapshots (见 schedule_output.h).
  {
    PROFILE_EVENT_SCOPE(snapshot_lock_wait, "Engine.SnapshotTransferState.LockWait");
    schedule_processor_->Lock();
  }
  {
    PROFILE_EVENT_SCOPE(snapshot_under_lock, "Engine.SnapshotTransferState.UnderLock");
    for (const auto& req : schedule_output->running_reqs) {
      bool patch_transfer = req->patch_transfer;
      auto snap_it_pt = schedule_output->req_serialization_snapshots.find(req->req_id);
      if (snap_it_pt != schedule_output->req_serialization_snapshots.end() &&
          snap_it_pt->second.patch_transfer_populated) {
        patch_transfer = snap_it_pt->second.patch_transfer;
      }
      if (!patch_transfer) {
        schedule_output->running_reqs_full.push_back(req);
        // Advance forwarding_tokens_synced_num to the
        // serialized token count so the first patch after a full transfer
        // resumes from this offset instead of resending the whole prompt.
        req->forwarding_tokens_synced_num = snap_it_pt != schedule_output->req_serialization_snapshots.end()
                                                ? snap_it_pt->second.forwarding_tokens.size()
                                                : req->forwarding_tokens.size();
        continue;
      }

      std::shared_ptr<InferRequestPatch> patch_req = std::make_shared<InferRequestPatch>();

      patch_req->step = req->step;
      patch_req->req_id = req->req_id;
      patch_req->infer_stage = req->infer_stage;
      patch_req->prefix_cache_len = req->prefix_cache_len;
      // shared_req_ids (intra-batch prefix sharing, recomputed each Schedule)
      patch_req->shared_req_ids = req->shared_req_ids;
      // pd_v2: kv_from_remote is per-request (not snapshot-tracked), so it is set
      // directly here; the remaining fields are populated from the snapshot below.
      patch_req->kv_from_remote = req->pd_v2.kv_from_remote;
      // pd_v2 split-fuse: default to live; overridden by snapshot below when
      // present (snapshot is the race-free source, same as `step`).
      patch_req->is_last_prefill_step = req->is_last_prefill_step;
      // kv_cache_blocks are transferred in full, not incrementally.
      patch_req->kv_cache_blocks_offset = 0;

      // forwarding_tokens follows the launch-time snapshot (race-free source)
      // when present, same as the full-transfer path.
      const std::vector<int>* forwarding_tokens = &req->forwarding_tokens;
      size_t kv_cached_token_num = req->kv_cached_token_num;

      auto snap_it = schedule_output->req_serialization_snapshots.find(req->req_id);
      if (snap_it != schedule_output->req_serialization_snapshots.end()) {
        const auto& snap = snap_it->second;
        forwarding_tokens = &snap.forwarding_tokens;
        kv_cached_token_num = snap.kv_cached_token_num;
        patch_req->infer_stage = snap.infer_stage;
        patch_req->kv_cached_token_num = snap.kv_cached_token_num;
        patch_req->fa_cached_token_num = snap.fa_cached_token_num;
        patch_req->forwarding_tokens_draft_num = snap.forwarding_tokens_draft_num;
        patch_req->sampling_token_num = snap.sampling_token_num;
        patch_req->delta_kv_cache_blocks = snap.kv_cache_blocks;
        patch_req->swa_kv_cache_blocks = snap.swa_kv_cache_blocks;
        patch_req->swa_kv_cache_block_idx_offsets = snap.swa_kv_cache_block_idx_offsets;
        patch_req->mamba_kv_cache_block_id = snap.mamba_kv_cache_block_id;
        patch_req->prefix_cache_len = snap.prefix_cache_len;
        patch_req->step = snap.step;
        patch_req->is_last_prefill_step = snap.is_last_prefill_step;
      } else {
        patch_req->kv_cached_token_num = req->kv_cached_token_num;
        patch_req->fa_cached_token_num = req->fa_cached_token_num;
        patch_req->forwarding_tokens_draft_num = req->forwarding_tokens_draft_num;
        patch_req->sampling_token_num = req->sampling_token_num;
        patch_req->delta_kv_cache_blocks = req->kv_cache_blocks;
        patch_req->swa_kv_cache_blocks = req->swa_kv_cache_blocks;
        patch_req->swa_kv_cache_block_idx_offsets = req->swa_kv_cache_block_idx_offsets;
        patch_req->mamba_kv_cache_block_id = req->mamba_kv_cache_block_id;
      }

      // Incremental forwarding_tokens transfer: only send tokens not yet synced
      // to the executor side. Clamp synced_num to kv_cached_token_num so
      // draft-token rejection (which shrinks forwarding_tokens) resends from a
      // safe prefix.
      const size_t safe_tokens_synced =
          std::min(std::min(req->forwarding_tokens_synced_num, kv_cached_token_num), forwarding_tokens->size());
      patch_req->forwarding_tokens_offset = safe_tokens_synced;
      patch_req->delta_forwarding_tokens.assign(forwarding_tokens->begin() + safe_tokens_synced,
                                                forwarding_tokens->end());
      req->forwarding_tokens_synced_num = forwarding_tokens->size();

      schedule_output->running_req_patches.push_back(std::move(patch_req));
    }
  }
  schedule_processor_->Unlock();

  return Status();
}

Status ScheduleOutputParser::SerializeScheduleOutput(const ScheduleOutput* schedule_output, void* ptr, size_t* bytes,
                                                     bool local_shared_memory) {
  PROFILE_EVENT_SCOPE(serialize_schedule_output_total, "Engine.SerializeScheduleOutput.Total");
  SerializeInit(*bytes);

  SerializePod<uint32_t>(kScheduleOutputIpcMagic, ptr, *bytes);
  SerializePod<uint32_t>(kScheduleOutputIpcVersion, ptr, *bytes);

  // schedule_id
  SerializePod<size_t>(schedule_output->schedule_id, ptr, *bytes);
  SerializeVector<std::pair<int64_t, int>>(schedule_output->build_ahead_tokens, ptr, *bytes);
  if (!schedule_output->build_ahead_tokens.empty()) {
    return Status();
  }
  SerializeVector<std::pair<int64_t, size_t>>(schedule_output->build_ahead_dependencies, ptr, *bytes);

  KLLM_CHECK_WITH_INFO(schedule_processor_ != nullptr,
                       "ScheduleOutputParser::schedule_processor_ is nullptr when serializing. "
                       "Please call ScheduleOutputParser::SetScheduleProcessor(...) before SerializeScheduleOutput.");

  // enable_profile_metrics + schedule_dispatch_time_ns + ModelPerf capture range
  SerializePod<bool>(schedule_output->enable_profile_metrics, ptr, *bytes);
  SerializePod<int64_t>(schedule_output->schedule_dispatch_time_ns, ptr, *bytes);
  SerializePod<bool>(schedule_output->model_perf_config.capture_start, ptr, *bytes);
  SerializePod<bool>(schedule_output->model_perf_config.capture_stop, ptr, *bytes);
  SerializePod<bool>(schedule_output->model_perf_config.sync_ops, ptr, *bytes);
  SerializePod<bool>(schedule_output->model_perf_config.tensor_save.enabled, ptr, *bytes);
  SerializeString(schedule_output->model_perf_config.tensor_save.batch_id, ptr, *bytes);
  SerializePod<uint32_t>(schedule_output->model_perf_config.tensor_save.round, ptr, *bytes);
  SerializeString(schedule_output->model_perf_config.tensor_save.output_dir, ptr, *bytes);
  SerializeString(schedule_output->model_perf_config.tensor_save.format, ptr, *bytes);
  SerializePod<uint32_t>(schedule_output->model_perf_config.tensor_save.txt_elemt_size, ptr, *bytes);

  // finish_req_ids
  SerializeVectorOfVector(schedule_output->finish_req_ids, ptr, *bytes);

  // recompute_req_ids（必须在 finish_req_ids 之后，反序列化顺序需保持一致）
  SerializeVectorOfVector<int64_t>(schedule_output->recompute_req_ids, ptr, *bytes);

  // live_req_ids（引擎侧全量存活请求集合，见 ScheduleOutput::live_req_ids）
  SerializeVector<int64_t>(schedule_output->live_req_ids, ptr, *bytes);

  // running reqs or executor running reqs, precomputed by SnapshotTransferState.
  // NOTE: Use lock & unlock here, because running_reqs maybe modified in scheduler thread.
  // And this will cause wrong serialized bytes.
  {
    PROFILE_EVENT_SCOPE(serialize_full_reqs, "Engine.SerializeScheduleOutput.FullReqs");
    schedule_processor_->Lock();
    SerializeInferRequests(schedule_output->running_reqs_full, &schedule_output->req_serialization_snapshots, ptr,
                           *bytes, local_shared_memory);
    schedule_processor_->Unlock();
  }
  // The patches were snapshotted by SnapshotTransferState and are immutable
  // afterwards, so no lock is needed here. This keeps repeated serialization
  // (local dispatch + distributed send) idempotent.
  SerializeInferRequestPatches(schedule_output->running_req_patches, ptr, *bytes);

  // NOTE: structured_generator_configs and need_create_generator_req_ids are now
  // embedded in each ExecutorInferRequest, so we don't need to serialize them separately

  return Status();
}

Status ScheduleOutputParser::DeserializeScheduleOutput(const void* ptr, ScheduleOutput* schedule_output) {
  PROFILE_EVENT_SCOPE(deserialize_schedule_output_total, "Executor.DeserializeScheduleOutput.Total");
  size_t offset = 0;

  schedule_output->ResetDataForWorkers();

  const uint32_t magic = DeserializePod<uint32_t>(ptr, offset);
  const uint32_t version = DeserializePod<uint32_t>(ptr, offset);
  KLLM_CHECK_WITH_INFO(magic == kScheduleOutputIpcMagic,
                       "ScheduleOutput IPC magic mismatch; engine and executor may be from different builds.");
  KLLM_CHECK_WITH_INFO(version == kScheduleOutputIpcVersion,
                       "ScheduleOutput IPC version mismatch; engine and executor must be upgraded together.");

  // schedule_id
  schedule_output->schedule_id = DeserializePod<size_t>(ptr, offset);

  DeserializeVector<std::pair<int64_t, int>>(schedule_output->build_ahead_tokens, ptr, offset);
  if (!schedule_output->build_ahead_tokens.empty()) {
    schedule_output->ClearRunningReqs();
    return Status();
  }
  DeserializeVector<std::pair<int64_t, size_t>>(schedule_output->build_ahead_dependencies, ptr, offset);

  // enable_profile_metrics + schedule_dispatch_time_ns + ModelPerf capture range
  schedule_output->enable_profile_metrics = DeserializePod<bool>(ptr, offset);
  schedule_output->schedule_dispatch_time_ns = DeserializePod<int64_t>(ptr, offset);
  schedule_output->model_perf_config.capture_start = DeserializePod<bool>(ptr, offset);
  schedule_output->model_perf_config.capture_stop = DeserializePod<bool>(ptr, offset);
  schedule_output->model_perf_config.sync_ops = DeserializePod<bool>(ptr, offset);
  schedule_output->model_perf_config.tensor_save.enabled = DeserializePod<bool>(ptr, offset);
  schedule_output->model_perf_config.tensor_save.batch_id = DeserializeString(ptr, offset);
  schedule_output->model_perf_config.tensor_save.round = DeserializePod<uint32_t>(ptr, offset);
  schedule_output->model_perf_config.tensor_save.output_dir = DeserializeString(ptr, offset);
  schedule_output->model_perf_config.tensor_save.format = DeserializeString(ptr, offset);
  schedule_output->model_perf_config.tensor_save.txt_elemt_size = DeserializePod<uint32_t>(ptr, offset);

  // finish_req_ids
  DeserializeVectorOfVector(schedule_output->finish_req_ids, ptr, offset);

  // recompute_req_ids（与序列化顺序保持一致）
  DeserializeVectorOfVector<int64_t>(schedule_output->recompute_req_ids, ptr, offset);

  // live_req_ids（与序列化顺序保持一致）
  DeserializeVector<int64_t>(schedule_output->live_req_ids, ptr, offset);

  // running reqs.
  {
    PROFILE_EVENT_SCOPE(deserialize_full_reqs, "Executor.DeserializeScheduleOutput.FullReqs");
    DeserializeInferRequests(schedule_output->executor_running_reqs, ptr, offset);
  }
  {
    PROFILE_EVENT_SCOPE(deserialize_patch_reqs, "Executor.DeserializeScheduleOutput.PatchReqs");
    DeserializeInferRequestPatches(schedule_output->running_req_patches, ptr, offset);
  }

  // NOTE: structured_generator_configs and need_create_generator_req_ids are now
  // embedded in each ExecutorInferRequest, so we extract them from the requests
  schedule_output->structured_generator_configs.clear();
  schedule_output->need_create_generator_req_ids.clear();
  for (const auto& req : schedule_output->executor_running_reqs) {
    if (req->structured_generator_config.HasConstraint()) {
      schedule_output->structured_generator_configs[req->req_id] = req->structured_generator_config;
      if (req->need_create_generator) {
        schedule_output->need_create_generator_req_ids.insert(req->req_id);
      }
    }
  }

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
  // A POSIX shm name is only valid on this worker. Keep the byte payload for
  // distributed engine-to-engine transport until receiver-local arenas exist.
  ScheduleOutputParser::SerializeScheduleOutput(schedule_output, packet->body, &serialized_bytes, false);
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
