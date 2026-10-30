/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/base/attention_meta/attention_meta.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "models/base/attention_meta/dsa_shared_attention_meta.h"

namespace ksana_llm {

// Compute the per-token KV cache write location (store_out_loc) for the DSA path.
// For each forwarding token, calculates the absolute slot index within its KV cache block
// and uploads the result to the device.
//
// apply_dcp_filter: true only for the decode (paged) caller. DCP (like dense MLA's DCP -- see
// StandardPagedAttentionMetaBuilder::PrepareDcpWriteBatch, which the prefill/flash builder never
// calls either) only shards the KV storage GROWTH during decode; the prompt written during prefill
// is always fully replicated on every rank. When true and config.dcp_size > 1, positions this rank
// does not own (global_pos % dcp_size != dcp_rank) get -1, which
// fused_k_indexer_norm_rope_store's kernel treats as "skip the physical write" (see indexer_k.cu).
//
// Caller must ensure config.model_config.dsa != nullptr before calling.
//
// dcp_mtp_token_index: forwarded from PagedAttentionMeta::dcp_mtp_token_index (-1 for every other
// caller, including every FlashAttentionMeta caller, which has no such field). When >= 0, `input`
// is one of the N single-token metas AttentionMetaCreator::BuildAttentionMetas splits a multi-token
// DCP+MTP verify request into; the global position is req->kv_cached_token_num + dcp_mtp_token_index,
// not req->GetInputIdsLength()'s full range (which still reports the ORIGINAL request's full
// extend_len on every split meta) -- see PrepareStoreOutLoc's .cpp for why getting this wrong
// corrupts dsa_shared.store_out_loc's cursor.
void PrepareStoreOutLoc(DSAAttentionMeta& dsa_meta, DSASharedAttentionMeta& dsa_shared, const AttentionMeta& input,
                        const AttentionBuilderConfig& config, bool apply_dcp_filter,
                        int dcp_mtp_token_index = -1);

// Build and upload expanded_block_table for the DSA MTP decode path.
// max_num_blocks_per_query is derived internally from input.dp_reqs.
// Caller must ensure config.model_config.dsa != nullptr before calling.
void PrepareDSAExpandedBlockTable(DSAAttentionMeta& dsa_meta, DSASharedAttentionMeta& dsa_shared,
                                  const AttentionMeta& input, const AttentionBuilderConfig& config);

}  // namespace ksana_llm
