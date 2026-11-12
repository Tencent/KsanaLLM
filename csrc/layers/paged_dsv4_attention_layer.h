/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "layers/attention_layer.h"
#include "layers/dsv4_attention_types.h"
#include "utils/tensor.h"
#include "layers/dsv4_attention_workspace.h"

namespace ksana_llm {

#ifdef ENABLE_KUNLUN
struct Dsv4KunlunPcpScratch;
#endif

// Paged attention layer for DeepSeek-V4.
// Handles decode phase with SWA (Sliding Window Attention) +
// optional extra (C4/C128 compressed paths) K cache.
class PagedDsv4AttentionLayer : public AttentionLayer {
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  Status Forward(const Dsv4AttentionInputs& inputs, Tensor* output);
#ifdef ENABLE_KUNLUN
  // DSpark split-group two-phase path (see the Dsv41Mqa caller). ForwardAttendOnly is not implemented on Kunlun yet.
  Status ForwardWriteOnly(const Dsv4AttentionInputs& inputs, Tensor* expanded_q_out);
  Status ForwardAttendOnly(const Dsv4AttentionInputs& inputs, Tensor& expanded_q_in, Tensor* output);
#endif

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // sm120 path (vendored flashinfer sparse MLA) needs a mid_out/mid_lse
  // workspace sized by (tokens, heads, splits); sm90 path needs none.
  size_t GetWorkspaceSize() override;

#endif

 private:
  template <typename SCALAR_T, typename CACHE_T, llm_kernels::utils::KVCacheType KV_DTYPE>
  Status ForwardT(const Dsv4AttentionInputs& inputs, Tensor* output);
#if defined(HAS_SM120) || defined(HAS_SM120A)
  Status PrepareSm120Indices(const Dsv4AttentionInputs& inputs, size_t tokens, int*& indices, int*& swa_lengths,
                             int*& extra_lengths);
#endif

  uint32_t page_bits_;              // log2(block_token_num)
  int compressed_block_token_num_;  // block_token_num / compress_ratio
  bool has_compressed_cache_ = false;
#if (defined(HAS_SM120) || defined(HAS_SM120A))
  size_t max_token_num_ = 0;
  bool is_sm120_sparse_mla_ = false;
  Dsv4AttentionCapacity sm120_capacity_;
  size_t sm120_kernel_workspace_bytes_ = 0;
  size_t sm120_q_workspace_bytes_ = 0;
#endif
#ifdef ENABLE_KUNLUN
  // Kunlun two-phase (PCP) attend scratch, shared by layers of one geometry. Created in Init.
  std::shared_ptr<Dsv4KunlunPcpScratch> kunlun_pcp_scratch_;
#endif
};

}  // namespace ksana_llm
