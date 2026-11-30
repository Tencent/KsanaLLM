/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>

#include "layers/attention_layer.h"
#include "layers/gather_first_dim_layer.h"

namespace ksana_llm {

#ifdef ENABLE_KUNLUN
struct KunlunSparseMlaDecodeMeta;
#endif

struct PagedSparseMlaAttentionInputs {
  const Tensor* rotary_embedding_pos;
  const Tensor* rotary_embedding_mask;
  const Tensor* q_pe;
  const Tensor* k_pe;
  const Tensor* q_nope;
  const Tensor* q;
  const Tensor* compressed_kv;
  const Tensor* kv_list;
  const Tensor* kv_seq_len;
  const Tensor* cache_offset;
  const Tensor* layer_kv_cache;
  const Tensor* block_table;
  const Tensor* tile_scheduler_metadata;
  const Tensor* num_splits;
  // Already-physical per-rank-local cache slots, used directly.
  const Tensor* indices;
  // Optional host mirrors. When both cover this batch, decode does not copy them back.
  const int32_t* kv_len_host = nullptr;
  size_t kv_len_host_count = 0;
  const int32_t* block_table_host = nullptr;
  size_t block_table_host_count = 0;
#ifdef ENABLE_KUNLUN
  const KunlunSparseMlaDecodeMeta* kunlun_decode_meta = nullptr;
  size_t q_seq_len = 1;
#endif
  // Contract: true only when the caller already folded invalid/out-of-range slots to 0 and `indices`
  // has an even row stride matching `launch_cols` (see Glm5Int8ShouldPreFoldSlots / Glm5Int8CanSkipFold).
  bool indices_folded = false;
};

class PagedSparseMlaAttentionLayer : public AttentionLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  Status Forward(const PagedSparseMlaAttentionInputs& inputs, Tensor* output);

 private:
#ifdef ENABLE_KUNLUN
  Status RunPagedChain(const PagedSparseMlaAttentionInputs& inputs, Tensor* output, int batch, int tokens_per_seq,
                       int q_tokens);
#endif
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardT(const PagedSparseMlaAttentionInputs& inputs, Tensor* output);
};

}  // namespace ksana_llm
