/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>

namespace ksana_llm {

// Correctness-first top-k over already-global FP32 target logits. Results are
// ordered by descending value, then ascending token id for deterministic ties.
// The initial implementation supports top_k <= 64.
hipError_t InvokeDFlashLogitsTopK(const float* logits, float* values, uint32_t* token_ids, int rows, int vocab_size,
                                  int logits_stride, int top_k, hipStream_t stream);

// Select top-k from a TP-local BF16 vocabulary shard and encode each result as
// three BF16 storage words: {logit_bits, token_id_low16, token_id_high16}.
// This keeps the graph-safe BF16 last-dimension all-gather path while reducing
// communication from O(vocab) to O(tp * top_k).
hipError_t InvokeDFlashLocalLogitsTopKPackedBf16(const void* logits, void* packed, void* workspace, int rows,
                                                 int local_vocab_size, int logits_stride, int packed_stride, int top_k,
                                                 uint32_t vocab_offset, int valid_vocab_size, hipStream_t stream);

// Number of 16-bit workspace words required by the tiled local top-k path.
// The workspace is caller-owned so graph capture never allocates memory.
size_t GetDFlashLocalTopKWorkspaceWords(int rows, int local_vocab_size, int top_k);

// Merge the gathered TP-local candidates into the global deterministic top-k.
hipError_t InvokeDFlashMergePackedTopK(const void* gathered, float* values, uint32_t* token_ids, int rows,
                                       int candidate_count, int packed_stride, int top_k, hipStream_t stream);

// scores[b,s,p,c] = unary[b,s,c] +
//   dot(predecessor[pred_id] * projected_hidden[b,s], successor[candidate_id]).
// All embeddings are BF16; unary logits and scores are FP32; token ids are UINT32.
hipError_t InvokeDFlashSelectorLatticeBf16(const void* predecessor, const void* successor, const void* projected_hidden,
                                           const uint32_t* candidate_ids, const float* unary_logits,
                                           const uint32_t* anchor_token_ids, float* scores, int batch_size, int slots,
                                           int top_k, int state_rank, int vocab_size, hipStream_t stream);

// Walk one candidate path. scores is [batch, slots, top_k, top_k]. For slot 0
// predecessor row 0 is used; later slots use the selected row from the previous
// slot. q_rows contains the actual categorical distribution used by verification.
hipError_t InvokeDFlashSelectorWalk(const float* scores, const uint32_t* candidate_ids, const float* uniforms,
                                    const float* temperatures, const bool* greedy, uint32_t* tokens, float* q_rows,
                                    int batch_size, int slots, int top_k, hipStream_t stream);

}  // namespace ksana_llm
