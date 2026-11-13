/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "configure/context.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "runtime/forward_request.h"

namespace ksana_llm {

// Resolves the compressor store slot of one token. Returns -1 when the token sits below the
// FA-cached boundary of an encoder-replay request: those rows are shared with the prefix tree
// and must not be rewritten. -1 only skips the store — the C1 kernel still publishes the
// pre-RoPE latent and the C2 pooling/parking passes do not read out_loc, so the ratio-2 state
// ring keeps ingesting the full replay window. Shared by PrepareV41Tokens and unit tests.
int32_t ResolveV41StoreLoc(const std::vector<int32_t>& block_ids, int pos, int compress_ratio, int block_token_num,
                           uint32_t fa_cached);

// Resolves the ratio-2 (C2) store slot of one token. ratio 2 pools token pairs, so only the odd
// position of a pair completes it and stores: even positions return -1 regardless of the FA boundary.
// Same contract as ResolveV41StoreLoc otherwise.
int32_t ResolveV41C2StoreLoc(const std::vector<int32_t>& block_ids, int pos, int block_token_num, uint32_t fa_cached);

// Builds routing and host payloads without accessing device tensors or streams.
void PrepareCompressorV41Host(const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id,
                              const CompressorV41SharedAttentionMeta& compressor_shared,
                              CompressorV41AttentionMeta& flash_compressor,
                              CompressorV41AttentionMeta* paged_compressor, bool global_prefill = false);

// Prepares per-batch V4.1 compressor metadata.
void PrepareCompressorV41(const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id,
                          CompressorV41SharedAttentionMeta& compressor_shared,
                          CompressorV41AttentionMeta& flash_compressor, CompressorV41AttentionMeta* paged_compressor,
                          std::shared_ptr<Context> context, bool global_prefill = false);

}  // namespace ksana_llm
