/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "utils/tensor.h"

namespace ksana_llm {

// Page size of the identity page table handed to the kpool expand kernel.
constexpr int kKpoolPageSize = 64;

// xsglang packs one pooled row per token position, so physical block blk starts
// block_token_num rows later (its BLOCK_SIZE_K page stride). Each row is a
// 128-wide bf16 index row.
inline int32_t KpoolWriteLoc(int32_t physical_block, int pool_in_block, int32_t block_token_num) {
  return physical_block * block_token_num + pool_in_block;
}

// Device columns of the per-pool assemble plan. All columns have shape [n_pools].
struct KpoolAssemblePlan {
  Tensor req;
  Tensor n_from_tail;
  Tensor chunk_src_start;
  Tensor tail_logical_base;
  Tensor write_loc;
};

// Device columns of the tail update plan. All columns have shape [n_rows].
// Each row writes at most pool_size tokens to the request's tail ring.
struct KpoolTailScatterPlan {
  Tensor req;
  Tensor dst_logical_start;
  Tensor chunk_src_start;
  Tensor n_write;
};

// One row per request in a fixed-length paged bucket. The kernel derives the
// pool boundaries and reads every pool from the tail ring after writing it.
struct KpoolWritePlan {
  Tensor req;          // INT32, [batch]
  Tensor write_start;  // INT32, [batch], logical position of the first input token
  Tensor write_loc;    // INT32, [batch, ceil(max_decode_tokens / pool_size)]
};

}  // namespace ksana_llm
