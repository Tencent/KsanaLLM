/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <vector>

#include "ksana_llm/models/base/base_model.h"
#include "ksana_llm/runtime/forward_request.h"
#include "ksana_llm/runtime/infer_stage.h"
#include "ksana_llm/utils/environment.h"
#include "ksana_llm/utils/tensor.h"

namespace ksana_llm {

struct InputRefitCPUTensor {
  // Tensor to hold pairs(pos, data_length) of positions for input_refit on the CPU.
  Tensor pos_pair_tensor;
  Tensor emb_fp32_ptr_tensor;
};

// Convert input ids to expected format.
class ModelInput {
 public:
  ModelInput(const ModelConfig& model_config, int rank, std::shared_ptr<Context> context);
  ~ModelInput();

  // Parse forward request.
  void ParseFromRequests(const std::vector<ForwardRequest>& forward_reqs, const RunMode run_mode = RunMode::kMain);

 private:
  // Prepare the kv cache blocks, in CSR format.
  void PrepareKVCacheBlocks(const std::vector<ForwardRequest>& forward_reqs, size_t begin_idx, size_t end_idx,
                            size_t total_block_num);

  // Get the offser of k & v in one layer of the cache block.
  int GetKoffsetInBlockLayer();
  int GetVoffsetInBlockLayer();

  // Prepare the kv cache block_table, for blocked_prefill.
  void PrepareKVCacheBlockTable(const std::vector<ForwardRequest>& forward_reqs, size_t begin_idx, size_t end_idx,
                                size_t total_block_num, Tensor& block_table);

  void PrepareMultiTokenRequestPositionIds(const std::vector<ForwardRequest>& forward_reqs);

  void PrepareSingleTokenRequestPositionIds(const std::vector<ForwardRequest>& forward_reqs);

  void PrepareMultiTokenRequestInputIds(const std::vector<ForwardRequest>& forward_reqs);

  void PrepareSingleTokenRequestInputIds(const std::vector<ForwardRequest>& forward_reqs);

  void PrepareInputRefit(const std::vector<ForwardRequest>& forward_reqs);

  void PrepareVLInputRefit(const std::vector<ForwardRequest>& forward_reqs);
  void CreateVLTensors();
  void DestroyVLTensors();
  void PrepareVLRequest(const std::vector<ForwardRequest>& forward_reqs);
  void PrepareNetxnGatherIdx(const std::vector<ForwardRequest>& forward_reqs, const RunMode run_mode);

  void PrepareMRopePos(const std::vector<ForwardRequest>& forward_reqs);

#ifdef ENABLE_CUDA
  template <typename T>
  void PrepareImgMask(size_t pos_num);

  void PrepareCudagraphParams(const std::vector<ForwardRequest>& forward_reqs);
  void PrepareFlashMla();
#endif

#ifdef ENABLE_ACL
  void PrepareATBKVCache(const std::vector<ForwardRequest>& forward_reqs, bool is_multi_token_forward);
#endif

  // Determine whether to use cache for the current batch of multi token requests.
  void CheckUseCache(const std::vector<ForwardRequest>& forward_reqs);

 public:
  // The input batch size.
  size_t batch_size;
  size_t dp_batch_size;

  // The multi-token forwarding request total sequence length.
  size_t multi_token_request_total_seq_len = 0;
  size_t dp_multi_token_request_total_seq_len = 0;

  // Number of requests who are forwarding multi-tokens in this step.
  size_t multi_token_request_num = 0;
  size_t dp_multi_token_request_num = 0;

  // Number of requests who are forwarding single-token in this step.
  size_t single_token_request_num = 0;
  size_t dp_single_token_request_num = 0;

  // The total block number.
  size_t dp_multi_token_request_total_block_num = 0;
  size_t dp_single_token_request_total_block_num = 0;

  // The max tokens.
  size_t multi_token_request_max_tokens = 0;
  size_t single_token_request_max_tokens = 0;
  size_t dp_multi_token_request_max_tokens = 0;
  size_t dp_single_token_request_max_tokens = 0;

  // The total prefix length.
  size_t total_prefix_len = 0;
  size_t dp_total_prefix_len = 0;

  size_t cudagraph_batch_size = 0;

  // current request batchsize matches cudagraph catpure range
  bool is_cudagraph_batchsize_matched = false;

  // if current req is cudagraph capture request
  bool is_cudagraph_capture_request = false;

  // Whether to use kv cache.
  bool use_cache = true;

  // The cache offset list.
  std::vector<int> dp_kv_cache_offset_list;

  std::vector<size_t> input_offset_list_uint64;
  std::vector<size_t> dp_input_offset_list_uint64;

  std::vector<size_t> input_prefix_list_uint64;
  std::vector<size_t> dp_input_prefix_list_uint64;

  std::vector<int> input_ids_cpu;

  // The infer stage, context decode or decode.
  InferStage infer_stage;

  // The input ids, int32
  Tensor input_ids;

  // The ids offset tensor, uint64
  Tensor input_offset_uint64_tensor;
  Tensor dp_input_offset_uint64_tensor;

  Tensor dp_prefill_q_offset_uint64_tensor;

  // The input length tensor, int32
  Tensor dp_input_length_int32_tensor;

  // Flag to indicate if custom logits length is used.
  bool use_logits_custom_length = false;

  // Indicate the corresponding index position of the input during rotary_embedding kernel.
  Tensor dp_rotary_embedding_pos;

  // Due to the optimization of PrefixCaching for computation reuse, a mask is used during
  // rotary_embedding computation to avoid multiple executions of rotary_embedding on the prefix block.
  Tensor dp_rotary_embedding_mask;
  // Indicate the corresponding index position of the input during the flexible rotary_embedding kernel computation,
  // considering the impact of flexible cache optimization.
  Tensor dp_flexible_rotary_embedding_pos;

  // Due to the optimization of PrefixCaching for computation reuse, incorporating the effects of flexible caching, a
  // mask is used during the flexible rotary_embedding computation to avoid multiple executions of flexible
  // rotary_embedding on the prefix block.
  Tensor dp_flexible_rotary_embedding_mask;

  // The 3-dimentional index position for multimodal rotarty embedding.
  Tensor dp_mrotary_embedding_pos;

  // The input's prefix length
  Tensor input_prefix_uint64_tensor;
  Tensor dp_input_prefix_uint64_tensor;

  // Record which logits in the output of all tokens need to be extracted for subsequent sampling calculations
  // Due to the presence of logits_custom_length and speculative_decoding, a single request may require extracting more
  // than one logit. In the standard case, only the last logit of each request needs to be retrieved
  Tensor logits_idx_uint64_tensor;

  Tensor nextn_hidden_idx_uint64_tensor;

  // Input offset sequence and input prefix sequence on the CPU
  // TODO(lijiajieli): The input_offset_list_uint64 is redundant and can potentially be removed, keeping only one
  // instance
  std::vector<int> input_offset_list;
  std::vector<int> input_prefix_list;

  std::vector<int> dp_input_offset_list;
  std::vector<int> dp_input_prefix_list;

  Tensor dp_kv_cache_offset_tensor;
  Tensor dp_kv_list;
  std::vector<void*> dp_cpu_kv_list;

  Tensor dp_dst_flexible_kv_cache_tensor;
  Tensor dp_src_flexible_kv_cache_tensor;
  Tensor dp_dst_flexible_token_idx_tensor;
  Tensor dp_src_flexible_token_idx_tensor;
  Tensor dp_flexible_offset_uint64_tensor;

  // MLA metadata tensors
  Tensor tile_scheduler_metadata_tensor;
  Tensor num_splits_tensor;

  // Tensors to hold pairs(pos, data_length) and embeddings ptr of positions for input_refit on the CPU.
  InputRefitCPUTensor cpu_input_refit_tensor;

  // IXC model use PLoRA
  bool is_mask = false;
  Tensor im_mask;

  Event kvcache_offset_event;
  Event rotary_embedding_event;
  Event input_ids_event;

#ifdef ENABLE_ACL
  // record all reqs token number on host, shape: [batch_size]
  Tensor seq_len_host;
  // Tensor to save kv cache base. detail doc please refer:
  // docs/Technology/kvcache-relationship-between-ascend-atb-and-ksana.md shape: [total_k/v_blocks, block_token_num,
  // kv_head_num, head_dim]
  Tensor k_cache_blocks_base;
  Tensor v_cache_blocks_base;

  // for multi-token forwarding: layers_slot_mapping shape is [num_layers, all_reqs_tokens_num]
  // for single-token forwarding: layers_block_table shape is [num_layers, batch_size]
  std::vector<int32_t> layers_slot_mapping_host;
  Tensor layers_slot_mapping;

  // only used for single-token forwarding: layers_block_table shape is [num_layers, batch_size *
  // max_num_blocks_per_query]
  std::vector<int32_t> layers_block_table_host;
  Tensor layers_block_table;

  // since layer's forward only support Tensor as input (nothing to do with karlluo), such crappy design ignore runtime
  // attribute, so we need a tensor to be attribute.
  // shape: [2]; 0: layers_slot_mapping_dim_1; 1: max_num_blocks_per_query
  Tensor atb_attention_attr;

  // assemble last token index for gather, dtype is int64_t
  Tensor last_token_index_tensor;

  std::vector<void*> kv_cache_ptrs;
  Tensor kv_cache_ptrs_tensor;
#endif

  // For blocked_prefill.
  std::vector<int32_t> block_table_host;
  Tensor dp_multi_token_request_block_table;
  Tensor dp_single_token_request_block_table;
  Tensor dp_layer_kv_cache_ptr_tensor;
  std::vector<size_t> dp_input_without_prefix_list_uint64;
  Tensor dp_input_without_prefix_uint64_tensor;
  size_t dp_max_forwarding_tokens = 0;

  // data parallel ranks number
  size_t dp_num_ = 1;
  // current rank related attention data para group id
  // NOTE(karlluo): for example: machine has 4 GPUs, Attention Data Parallelism is 2, Tensor Parallelism is 2.
  // |----Attn DP Group id 0----|----Attn DP Group id 1----|
  // |     TP 0   |     TP1     |     TP0    |     TP1     |
  // |     GPU0   |     GPU1    |     GPU2   |     GPU3    |
  size_t attn_dp_group_id_ = 0;
  int attn_dp_rank_id_ = 0;

  size_t attn_dp_group_size_;

  // The beg and end token offset of every dp group,
  // in format [dp0_prefill_beg, dp0_prefill_end, dp0_decode_beg, dp0_decode_end,
  //            dp1_prefill_beg, dp1_prefill_end, dp1_decode_beg, dp1_decode_end ...]
  std::vector<int> attn_dp_group_offsets_;

 private:
  ModelConfig model_config_;
  PipelineConfig pipeline_config_;
  AttnBackendConfig attn_backend_config_;

  const int rank_;
  std::shared_ptr<Context> context_;

  int block_size_;
  size_t max_batch_size_;
  size_t max_token_num_;
  int layer_num_on_node_;
  size_t total_sampling_token_num_ = 0;

  // Used for assisant.
  std::vector<int64_t> dp_multi_token_cpu_rotary_pos_;
  std::vector<int64_t> dp_multi_token_cpu_rotary_mask_;
  std::vector<int64_t> dp_single_token_cpu_rotary_pos_;
  std::vector<int64_t> dp_single_token_cpu_rotary_mask_;

  // for nextn layer(MTP), record each req's first token index in hidden output
  std::unordered_map<size_t, size_t> mtp_req_id_to_pos_;

  // cache manager for this model_input。
  std::shared_ptr<CacheManagerInterface> cache_manager_ = nullptr;
};

}  // namespace ksana_llm
