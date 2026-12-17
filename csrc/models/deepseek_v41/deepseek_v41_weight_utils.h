/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "model_loader/model_loader_utils.h"

namespace ksana_llm {

// Only the four measured replicated BF16 projections keep [N,K] for tiny GEMM.
inline bool IsV41TinyGemmWeight(const std::string& name, const std::vector<size_t>& shape) {
  if (shape.size() != 2) return false;
  const size_t n = shape[0], k = shape[1];
  const auto ends_with = [&name](const char* suffix) {
    const std::string s(suffix);
    return name.size() >= s.size() && name.compare(name.size() - s.size(), s.size(), s) == 0;
  };
  return (k == 5120 && (n == 384 || n == 128) && ends_with(".mlp.gate.weight")) ||
         (k == 5120 && n == 32 && ends_with(".self_attn.indexer.weights_proj.weight")) ||
         (k == 512 && n == 128 && ends_with(".self_attn.indexer.wk.weight"));
}

// Weight-name classification helpers shared by DeepSeekV41WeightLoader and its unit tests.
// All of them take the name *after* the weight map has been applied, i.e. in the framework's
// internal `model.layers.<N>.<...>` / `model.mtp.<N>.<...>` namespace.

// Tensors owned by the Python vision plugin. The C++ backbone still loads gate.bias_vl
// because image-span expert routing happens inside the text model.
inline bool IsV41VlmWeightName(const std::string& weight_name) {
  static const char* kVlmMarkers[] = {"vision.", "aligner.", "image_start", "image_end", "image_newline"};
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

// Whether the weight is the hashed n-gram table. The table always stays on host — it is dropped
// from the weight-loading path (see DeepSeekV41WeightLoader::FilterWeightNames) because the Engram
// module mmaps the safetensors files itself and gathers from host.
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

}  // namespace ksana_llm
