/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "utils/tensor.h"

namespace ksana_llm {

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
