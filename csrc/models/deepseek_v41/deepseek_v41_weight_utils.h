/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "model_loader/model_loader_utils.h"

namespace ksana_llm {

// Weight-name classification helpers shared by DeepSeekV41WeightLoader and its unit tests.
// All of them take the name *after* the weight map has been applied, i.e. in the framework's
// internal `model.layers.<N>.<...>` / `model.mtp.<N>.<...>` namespace.

// Tensors that belong to the vision tower / aligner / image placeholders. The released
// DeepSeek-V4.1 checkpoint is a VL model, and only the text backbone is adapted here.
inline bool IsV41VlmWeightName(const std::string& weight_name) {
  static const char* kVlmMarkers[] = {"vision.", "aligner.",       "image_start",
                                      "image_end", "image_newline", "bias_vl"};
  for (const char* marker : kVlmMarkers) {
    if (weight_name.find(marker) != std::string::npos) {
      return true;
    }
  }
  return false;
}

// Whether the weight belongs to an Engram module (V4.1 only).
inline bool IsV41EngramWeightName(const std::string& weight_name) {
  return weight_name.find(".engram.") != std::string::npos;
}

// Whether the weight is the hashed n-gram table, i.e. the only Engram weight that is sharded
// (`engram.embed.weight` and its `engram.embed.weight_scale_inv` scale).
inline bool IsV41EngramEmbedWeightName(const std::string& weight_name) {
  return weight_name.find("engram.embed.") != std::string::npos;
}

// Whether the weight is a KV compressor `wkv` projection that has no companion `wgate` because the
// layer's compress ratio is <= 1. Those must stay standalone: the shared V4 loader always fuses
// `compressor.wkv` + `compressor.wgate` into a double-height `compressor.wkv_gate`, which would
// leave half of the fused tensor uninitialised when no `wgate` exists.
inline bool IsV41UnfusedCompressorWeightName(const std::string& weight_name,
                                             const std::vector<uint32_t>& compress_ratios) {
  // Only the KV compressor; the (V4-only) indexer compressor keeps the shared behaviour.
  if (weight_name.find("compressor.wkv") == std::string::npos ||
      weight_name.find("indexer.compressor") != std::string::npos) {
    return false;
  }
  // `compress_ratios` is indexed by the *absolute* backbone layer id, while `GetLayerIdxFromName`
  // returns the *relative* stage index for `model.mtp.<K>.*` names (both match the same regex). MTP
  // stages never carry a KV compressor, so never claim them: without this the stage index would be
  // read as a backbone layer id and could pick the wrong ratio.
  if (weight_name.find(".mtp.") != std::string::npos) {
    return false;
  }
  const int layer_idx = GetLayerIdxFromName(weight_name);
  if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= compress_ratios.size()) {
    // Unknown layer: keep the V4 fusion so DeepSeek-V4 checkpoints behave unchanged.
    return false;
  }
  return compress_ratios[layer_idx] <= 1;
}

// Weights this loader must handle itself instead of delegating to DeepSeekV4WeightLoader.
inline bool IsV41OwnedWeightName(const std::string& weight_name, const std::vector<uint32_t>& compress_ratios) {
  return IsV41EngramWeightName(weight_name) || IsV41UnfusedCompressorWeightName(weight_name, compress_ratios);
}

// Row-range shard of a 2D table across TP ranks, matching the reference ParallelEngramEmbedding:
// every rank *stores* `part_rows = ceil(total_rows / tp)` rows starting at source row
// `row_start = rank * part_rows`; when the table does not divide evenly the tail of the last rank is
// zero padding (`part_rows > local_rows`) that is never looked up.
struct RowShard {
  size_t part_rows = 0;   // rows stored on every rank, including the zero-padded tail
  size_t row_start = 0;   // first source row copied into this rank
  size_t local_rows = 0;  // source rows actually copied into this rank
};

// Pure helper so the row math can be unit-tested without a device (no context / no GPU needed).
// The ceiling division mirrors DivRoundUp(total_rows, tp_size) for the non-negative inputs used here.
inline RowShard ComputeRowShard(size_t total_rows, size_t tp_size, size_t tp_rank) {
  RowShard shard;
  if (tp_size == 0) {
    return shard;
  }
  shard.part_rows = (total_rows + tp_size - 1) / tp_size;
  shard.row_start = tp_rank * shard.part_rows;
  shard.local_rows = shard.row_start >= total_rows ? 0 : std::min(shard.part_rows, total_rows - shard.row_start);
  return shard;
}

}  // namespace ksana_llm
