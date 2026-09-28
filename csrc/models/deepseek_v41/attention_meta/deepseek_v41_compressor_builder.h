/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "configure/context.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "runtime/forward_request.h"

namespace ksana_llm {

// Prepares per-batch V4.1 compressor metadata.
void PrepareCompressorV41(const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id,
                          CompressorV41SharedAttentionMeta& compressor_shared,
                          CompressorV41AttentionMeta& flash_compressor, CompressorV41AttentionMeta* paged_compressor,
                          std::shared_ptr<Context> context);

}  // namespace ksana_llm
