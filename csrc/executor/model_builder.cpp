/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_builder.h"

namespace ksana_llm {

#ifdef ENABLE_CUDA
// In a CUDA environment, it's necessary to compute perfill and decode together.
// Therefore, kGroupStageMap is required to map to a single stage for synchronized processing.
static std::unordered_map<InferStage, InferStage> kGroupStageMap = {
    {InferStage::STAGE_CONTEXT, InferStage::STATE_DECODE}, {InferStage::STATE_DECODE, InferStage::STATE_DECODE}};
#else
static std::unordered_map<InferStage, InferStage> kGroupStageMap = {
    {InferStage::STAGE_CONTEXT, InferStage::STAGE_CONTEXT}, {InferStage::STATE_DECODE, InferStage::STATE_DECODE}};
#endif

ModelBuilder::ModelBuilder(std::shared_ptr<Context> context) { context_ = context; }

void ModelBuilder::SetModelInstance(std::shared_ptr<ModelInstance> model_instance) { model_instance_ = model_instance; }

void ModelBuilder::SetBlockAllocatorManager(std::shared_ptr<BlockAllocatorManager> block_allocator_manager) {
  block_allocator_manager_ = block_allocator_manager;
}

void ModelBuilder::ReorderInferRequests(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs) {
  // Due to the different calculation logic used for multi-token and single-token in the Attention layer,
  // the requests are first sorted to utilize contiguous space for accelerated inference.
  // Sort the infer_reqs list based on the number of tokens that need to be calculated for the KV cache.
  std::sort(reqs.begin(), reqs.end(), [this](const auto& a, const auto& b) {
    // For dp case, the order is: [group1_prefill, group1_decode, group2_prefill, group2_decode, ...]
    // NOTE: prefill may appear after decode (if they are in different dp groups)
    if (a->attn_dp_group_id != b->attn_dp_group_id) {
      return a->attn_dp_group_id < b->attn_dp_group_id;
    }

    // For non-dp case, the order is: [prefill, decode]
    const size_t a_token_num = a->forwarding_tokens.size() - a->kv_cached_token_num;
    const size_t b_token_num = b->forwarding_tokens.size() - b->kv_cached_token_num;

    const static int decode_threshold_len = IsAbsorbWeightsEnabled() ? 2 : 1;

    const bool is_a_decode = a_token_num <= decode_threshold_len && a->kv_cached_token_num != 0;
    const bool is_b_decode = b_token_num <= decode_threshold_len && b->kv_cached_token_num != 0;

    if (is_a_decode == is_b_decode) {
      // Both prefill or decode, sort the infer_reqs list based on a_token_num and b_token_num,
      // i.e., the number of tokens that need to be calculated for the KV cache.
      // NOTE: a_token_num or b_token_num may be zero
      if (a_token_num != b_token_num) {
        return a_token_num > b_token_num;
      }
      if (a->kv_cached_token_num != b->kv_cached_token_num) {
        return a->kv_cached_token_num < b->kv_cached_token_num;
      }
      return a->req_id < b->req_id;
    } else {
      // One is prefill, another is decode, prefill before decode
      return !is_a_decode;
    }
  });
}

void ModelBuilder::BuildForwardRequests(size_t multi_batch_id, std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                                        std::unordered_map<InferStage, std::vector<ForwardRequest>>& grouped_reqs) {
  // maybe async
  int logits_offset = 0;
  for (auto& req_ptr : reqs) {
    req_ptr->block_allocator_manager = block_allocator_manager_;
    req_ptr->model_instance = model_instance_;

    req_ptr->step += 1;
    req_ptr->logits_offset = logits_offset;
    logits_offset += req_ptr->sampling_token_num;

    InferStage grouped_stage = kGroupStageMap[req_ptr->infer_stage];

    if (grouped_reqs.find(grouped_stage) == grouped_reqs.end()) {
      grouped_reqs[grouped_stage] = {};
    }

    ForwardRequest forward_req;
    BuildForwardRequestFromInferRequest(forward_req, req_ptr, model_instance_->GetLayerNum(),
                                        model_instance_->GetLogitsPtr(multi_batch_id));
    grouped_reqs[grouped_stage].push_back(forward_req);
  }
}

void ModelBuilder::BuildForwardRequestFromInferRequest(ForwardRequest& forward_req,
                                                       std::shared_ptr<ExecutorInferRequest>& req_ptr,
                                                       uint32_t layer_num, std::vector<float*> logits_buf) {
  int attn_dp_group_id = context_->device->GetDeviceId() / context_->global->GetAttentionTensorParallelSize();
  int attn_dp_rank_id = context_->device->GetDeviceId() % context_->global->GetAttentionTensorParallelSize();

  // Skip all kv blocks that not belong to current db group.
  if (attn_dp_group_id == req_ptr->attn_dp_group_id) {
    forward_req.kv_cache_ptrs = req_ptr->GetBlockPtrs(attn_dp_rank_id);
  }

  forward_req.req_id = req_ptr->req_id;
  forward_req.infer_stage = req_ptr->infer_stage;
  forward_req.step = req_ptr->step;
  forward_req.kv_cached_token_num = req_ptr->kv_cached_token_num;
  forward_req.logits_custom_length = req_ptr->logits_custom_length;
  forward_req.sampling_token_num = req_ptr->sampling_token_num;
  forward_req.last_step_token_num = req_ptr->last_step_token_num;
  forward_req.logits_buf = logits_buf;
  forward_req.logits_offset = req_ptr->logits_offset;
  forward_req.request_target = std::make_shared<const std::map<std::string, TargetDescribe>>(req_ptr->request_target);
  forward_req.response = &req_ptr->response;
  forward_req.draft_token_num = req_ptr->draft_tokens.size();
  forward_req.forwarding_tokens = std::shared_ptr<std::vector<int>>(req_ptr, &req_ptr->forwarding_tokens);
  forward_req.origin_tokens = &(req_ptr->forwarding_tokens);
  forward_req.flexible_cached_copy_tasks = &(req_ptr->flexible_cached_copy_tasks);
  forward_req.input_refit_embedding = &(req_ptr->input_refit_embedding);
  forward_req.mrotary_embedding_pos_offset = &(req_ptr->mrotary_embedding_pos_offset);
  forward_req.flexible_cache_len = req_ptr->flexible_cached_copy_tasks.size();
  forward_req.prefix_cache_len = req_ptr->prefix_cache_len + forward_req.flexible_cache_len;
  forward_req.is_cudagraph_capture_request = req_ptr->is_cudagraph_capture_request;
  forward_req.sampling_config = &(req_ptr->sampling_config);
  forward_req.timestamp_in_ms = req_ptr->timestamp_in_ms;
  forward_req.req_ctx = req_ptr->req_ctx;
  forward_req.attn_dp_group_id = req_ptr->attn_dp_group_id;
  forward_req.block_allocator_manager = block_allocator_manager_;

  forward_req.accepted_hidden_states_ptr = &(req_ptr->accepted_hidden_states);

  // Skip all kv blocks that not belong to current db group.
  if (attn_dp_group_id == req_ptr->attn_dp_group_id) {
    BuildFlatKVCacheBlkIds(layer_num, req_ptr->kv_cache_blocks, forward_req.atb_kv_cache_base_blk_ids,
                           block_allocator_manager_->GetBlockAllocatorGroup(forward_req.attn_dp_group_id)
                               ->GetDeviceBlockAllocator(attn_dp_rank_id));
  }
}

// NOTE(karlluo): for ATB, all device blocks locate on a flatten plane memory space.
// The Ksana kv cache consists of blocks, each of which is an independent storage space. The blocks are not
// guaranteed to be contiguous in memory. Each block has a shape of [2, layer_num, block_token_num, head_num,
// head_dim], where 2 represents key and value. The Ascend ATB kv cache consists of kcache and vcache, which are
// independent contiguous storage spaces. The shapes of kcache and vcache are [num_blocks * layer_num,
// block_token_num, head_num, head_dim]. Each block has a size of [block_token_num, head_num, head_dim]. To
// interface with the NPU, Ascend ATB (hereinafter referred to as ATB) needs to be used. In order for the NPU's
// self/paged attention to utilize Ksana's kv cache and share the underlying memory/GPU memory management
// capabilities, the Ksana kv cache needs to be converted to the Ascend ATB kv cache format.
// 1. Change the block allocation method so that the blocks are contiguous in physical memory, while the upper-level
// pointers point to different storage spaces. Originally, each block in the Ksana kv cache called malloc once. This
// should be changed to pre-allocate a contiguous storage space of size [num_blocks, 2, layer_num, block_token_num,
// head_num, head_dim]. The pointers of each block should then point to cache_base_ptr + (block index * 2 *
// layer_num * block_token_num * head_num * head_dim * sizeof(DTYPE)).
// 2. During each inference process, each prompt will carry an array of block IDs, which can be used to obtain the
// pointers to the storage space. For ATB, conversion is required to use these pointers. The conversion process is
// as follows:
//    - Given a block ID array [b0, b1, b2, b3, b4] and the base address pointer of the Ksana kv cache after the
//    modification in step 1, cache_base_ptr.
//    - For ATB: The Ksana kv cache has a total of num_blocks * 2 * layer_num blocks.
//    - Therefore, the block ID array for ATB is [b0 * layer_num * 2, b1 * layer_num * 2, b2 * layer_num * 2, b3 *
//    layer_num * 2, b4 * layer_num * 2].
//    - Ksana's kv cache swaps memory/GPU memory at the block level, so to reuse Ksana's kv cache's underlying
//    memory/GPU memory management capabilities, ATB's kcache and vcache share the same Ksana kv cache.
//    - Since each block in Ksana is divided into K and V parts, each part having a size of [layer_num,
//    block_token_num, head_num, head_dim].
//    - To allow ATB's kcache and vcache to share the same block ID array, the kcache pointer is cache_base_ptr, and
//    the vcache pointer is cache_base_ptr + (layer_num * block_token_num * head_num * head_dim * sizeof(DTYPE)).
//    - Therefore, the block ID array for kcache/vcache is [b0 * layer_num * 2 + layer_idx, b1 * layer_num * 2 +
//    layer_idx, b2 * layer_num * 2 + layer_idx, b3 * layer_num * 2 + layer_idx, b4 * layer_num * 2 + layer_idx].
// More detail refer to docs/Technology/kvcache-relationship-between-ascend-atb-and-ksana.md
void ModelBuilder::BuildFlatKVCacheBlkIds(uint32_t layer_num, const std::vector<std::vector<int>>& device_block_ids,
                                          std::vector<std::vector<int32_t>>& atb_block_ids,
                                          std::shared_ptr<BlockAllocatorInterface> block_allocator) {
  size_t rank_num = device_block_ids.size();
  atb_block_ids.resize(rank_num);
  for (size_t rank = 0; rank < rank_num; ++rank) {
    atb_block_ids[rank].clear();
    // for dedicate device kv blocks
    size_t base_id = block_allocator->GetBlocksBaseId();
    atb_block_ids[rank].reserve(device_block_ids[rank].size());
    std::transform(device_block_ids[rank].begin(), device_block_ids[rank].end(),
                   std::back_inserter(atb_block_ids[rank]), [base_id, layer_num](int block_id) {
                     size_t original_block_id = block_id - base_id;
                     // NOTE(karlluo): only support bfloat16 or float16, so we just dedicate sizeof(float16) here
                     return original_block_id * layer_num * 2;
                   });
  }
}

Status ModelBuilder::BuildModelInput(std::shared_ptr<ScheduleOutput> schedule_output,
                                     std::shared_ptr<NewModelInput> model_input) {
  model_input->schedule_output = schedule_output;
  model_input->multi_batch_id = schedule_output->multi_batch_id;

  ReorderInferRequests(model_input->schedule_output->executor_running_reqs);

  BuildForwardRequests(model_input->multi_batch_id, model_input->schedule_output->executor_running_reqs,
                       model_input->grouped_reqs);
  return Status();
}

}  // namespace ksana_llm
