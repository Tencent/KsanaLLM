/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "configure/environment.h"
#include "models/common/common_model.h"
#include "utils/status.h"
#include "utils/utils.h"

#include "layers/mla_output_gate_layer.h"
#include "models/communicator/cp_communicator.h"
#include "models/communicator/dcp_communicator.h"
#include "models/communicator/tp_communicator.h"
#include "modules/attention/sparse_mla_indexer.h"
#include "modules/basic/bmm.h"
#include "modules/basic/flash_mla_attention.h"
#include "modules/basic/linear.h"
#include "modules/basic/mem_adjuster.h"
#include "modules/basic/paged_mla_attention.h"
#include "modules/basic/split.h"

#ifdef ENABLE_KUNLUN
#  include "layers/kunlun_rmsnorm_split_col_layer.h"
#endif

namespace ksana_llm {

// Buffers used in mla.
// TODO(robertyuan): Some maybe reused with other modules
struct MlaBuffers {
  TensorBuffer* kv_lora_or_q_nope_rope_buffer;
  TensorBuffer* kv_buffer;
  TensorBuffer* k_rope_buffer;
  TensorBuffer* q_nope_buffer;
  TensorBuffer* q_rope_buffer;
  TensorBuffer* topk_indices_buffer = nullptr;
  TensorBuffer* g_buffer = nullptr;

  // DSA (index_kpool == 1) + DCP only: scratch for the cross-rank indexer top-K merge (see
  // DcpCommunicator::MergeDcpTopK) and its downstream consumer. Same [max_token_num,
  // topk_indices_cols] shape as topk_indices_buffer; zero-sized otherwise.
  // dcp_raw_topk_indices_buffer/dcp_local_topk_scores_buffer: this rank's local top-K LOGICAL
  //   positions (TopKLayer's raw_indices_output) and their scores -- transient inputs to the merge.
  // dcp_global_topk_positions_buffer: the merge's output (GLOBAL LOGICAL positions, identical on
  //   every rank), fed to PagedSparseMlaAttentionLayer's `indices` input INSTEAD of topk_indices_buffer
  //   when dcp_size_ > 1 -- see PagedSparseMlaAttentionLayer::ForwardT's DCP branch, which filters and
  //   localizes it to this rank's own physical cache slots.
  TensorBuffer* dcp_raw_topk_indices_buffer = nullptr;
  TensorBuffer* dcp_local_topk_scores_buffer = nullptr;
  TensorBuffer* dcp_global_topk_positions_buffer = nullptr;

  // Context parallelism (prefill): scratch for CpCommunicator::AllGatherKv's output, the
  // full-sequence KV reconstructed from every CP rank's local zigzag shard. Sized for the whole CP
  // group's worst case (cp_size * max_token_num); zero-sized when cp_size <= 1.
  TensorBuffer* cp_full_kv_buffer = nullptr;
  TensorBuffer* cp_full_k_rope_buffer = nullptr;
  // Dedicated full-sequence destinations for the kv_b_nope_proj_ / v_head_proj_ absorb outputs
  // computed from cp_full_kv_buffer; see FlashMlaAttention::Forward. Zero-sized when cp_size <= 1.
  TensorBuffer* cp_full_k_nope_buffer = nullptr;
  TensorBuffer* cp_full_v_buffer = nullptr;

  // DSA only: dedicated scratch for SparseMlaIndexer's projected indexer Q (see
  // SparseMlaIndexer::Forward's q_indexer_out). Without it the Q is scratch-written over the indexer's
  // `x` input, which only fits while index_n_heads * index_head_dim <= hidden_units. Zero-sized otherwise.
  TensorBuffer* q_indexer_buffer = nullptr;

  // Context parallelism (prefill): the local-row scratch DeepSeekV3DecoderLayer::Forward selects
  // this rank's zigzag-chunk rows into (from the full-sequence hidden_buffer_tensors_0/residual_buffer)
  // before calling MultiHeadLatentAttention::Forward and FusedAllReduceNormAdd's post-attn reduce --
  // both only ever see local-row counts, unchanged from before the trunk carried full-sequence rows.
  // Sized for one rank's local worst case (max_token_num rows is always >= that); zero-sized when
  // cp_size <= 1.
  TensorBuffer* cp_local_hidden_buffer = nullptr;
  TensorBuffer* cp_local_residual_buffer = nullptr;
  // Destination for gathering every cp_rank's local (hidden_buffer_0, residual_buffer) pair -- see
  // cp_local_hidden_buffer/cp_local_residual_buffer above -- back into full-sequence rows, replicated
  // on every rank. Same sizing convention as cp_full_kv_buffer; reused sequentially for both gathers.
  // Zero-sized when cp_size <= 1.
  TensorBuffer* cp_full_attn_output_buffer = nullptr;
};

class MultiHeadLatentAttention {
 public:
  MultiHeadLatentAttention(int layer_idx, bool is_neox, LayerCreationContext& creation_context,
                           ModelCreationConfig& model_creation_config, MlaBuffers& mla_buffers);

  Status Forward(std::vector<Tensor>& hidden_buffer_tensors_0, std::vector<Tensor>& reduce_buffer_tensors,
                 std::shared_ptr<TpCommunicator> tp_comm, std::shared_ptr<CpCommunicator> cp_communicator,
                 bool is_multi_token_forward, ForwardingContext& forwarding_context,
                 std::shared_ptr<DcpCommunicator> dcp_communicator = nullptr);

  static Status CreateBuffers(BufferManager* buffer_mgr, const AttentionCreationConfig& attn_config,
                              const RuntimeConfig& runtime_config, MlaBuffers& mla_buffers);

 private:
  const int layer_idx_;
  const size_t tensor_parallel_size_;
  MlaBuffers& mla_buffers_;

  // Context parallelism (prefill): only used to reject unsupported combinations (DSA) up front;
  // the actual gather is driven by the cp_communicator passed into Forward() each step.
  int cp_size_ = 1;
  int cp_rank_ = 0;
  // Decode context parallelism: only used to reject unsupported combinations (DSA) up front; the
  // actual write-sharding/merge is driven by dcp_communicator passed into Forward() each step.
  int dcp_size_ = 1;

 protected:
#ifdef ENABLE_CUDA
  std::shared_ptr<BaseLayer> set_torch_stream_layers_;
#endif

  bool use_dsa_ = false;
  bool use_q_lora_ = false;
  // TODO(huicongyao, jinxcwu): suppport INT4 model to keep use_fused_lora_a_ always true
  bool use_fused_lora_a_ = false;
  // compute o_proj out of dp group
  bool o_proj_out_of_dp_ = false;
  bool use_output_gate_ = false;

  std::shared_ptr<Linear> attn_fused_lora_a_projs_;
  std::shared_ptr<Linear> attn_q_a_projs_;
  std::shared_ptr<Linear> attn_kv_a_lora_projs_;
  std::shared_ptr<Linear> attn_kv_a_ropes_;
  std::shared_ptr<Linear> attn_q_b_projs_;
  std::shared_ptr<Linear> attn_q_b_lora_projs_;
  std::shared_ptr<Linear> attn_q_b_rope_projs_;
  std::shared_ptr<Linear> attn_o_proj_;
  std::shared_ptr<Linear> attn_g_proj_;
  std::shared_ptr<Split> split_;
  std::shared_ptr<Bmm> attn_w_uk_t_bmm_;
  std::shared_ptr<Bmm> attn_w_uv_bmm_;
  std::shared_ptr<FlashMlaAttention> flash_mla_attention_layers_;
  std::shared_ptr<PagedMlaAttention> paged_mla_attention_layers_;
  std::shared_ptr<MemAdjuster> mem_adjuster_;
  std::shared_ptr<Layernorm> kv_a_layernorms_;
  std::shared_ptr<Layernorm> q_a_layernorms_;
  std::shared_ptr<SparseMlaIndexer> sparse_mla_indexer_;
  std::unique_ptr<MlaOutputGateLayer> mla_output_gate_;

  // True only on the first NextN layer when index_share_for_mtp_iteration is set.
  // Draft step 0 stores each request's last indexer row; later draft steps reuse it.
  bool index_share_nextn_steps_ = false;
  std::unordered_map<int64_t, std::vector<int32_t>> nextn_saved_topk_;

  Status CaptureNextnIndexShare(const Tensor& indices, ForwardingContext& forwarding_context);
  Status ReuseNextnIndexShare(Tensor& indices, ForwardingContext& forwarding_context);

#ifdef ENABLE_KUNLUN
  std::shared_ptr<KunlunRmsnormSplitColLayer> rmsnorm_split_col_layer_;
  Tensor q_a_layernorm_weight_;
  Tensor kv_a_layernorm_weight_;
  // Fast-bf16 (xbfloat16) decode attention switch. When on, the decode absorb bmms run mixed-dtype
  // (w_uk_t: bf16→xbf16, w_uv: xbf16→bf16), the w_uk_t bmm stride-writes q into a rope-reserved
  // buffer (no q split), and paged MLA attention runs in xbf16. Upper layer guarantees this is only
  // true when inter_data_type is bf16.
  bool enable_fast_xbfp16_attn_ = false;
#endif

  // Use dsa only if input_length > context_dsa_threshold_ for efficiency
  size_t context_dsa_threshold_ = 0;

  inline static size_t qk_nope_head_dim_ = 0;
  inline static size_t qk_rope_head_dim_ = 0;
  inline static size_t kv_lora_rank_ = 0;
  inline static size_t q_lora_rank_ = 0;
  inline static size_t head_num_per_atp_ = 0;
  inline static size_t o_proj_k_dim_ = 0;
};

}  // namespace ksana_llm
