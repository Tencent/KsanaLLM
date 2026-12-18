/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "utils/status.h"

namespace ksana_llm {

// The subset of the model config that the engram hash parameters are derived from.
// Mirrors the fields tools/gen_engram_meta.py reads out of config.json, so both sides
// compute the same fingerprint and agree on whether a cached blob is stale.
struct EngramMetaSpec {
  std::string model_dir;
  std::vector<int> layer_ids;
  std::vector<int64_t> num_embeddings;

  int vocab_size = 0;
  int max_ngram_size = 1;
  int engram_vocab_size = 0;
  int n_heads = 0;
  int head_dim = 0;
  int pad_token_id = 2;
  int compressed_vocab_size = 0;
};

// Static hash parameters consumed by the Engram module.
//
// The n-gram hash table is addressed by a hash built from a token-id compression map,
// per-layer multipliers and per-(n-gram, head) prime moduli. The compression map needs
// the HuggingFace tokenizers normalizers and the multipliers need numpy's PCG64 stream,
// neither of which is practical to reproduce in C++, so the values are generated once by
// tools/gen_engram_meta.py and shipped as a binary blob.
struct EngramMeta {
  int n_vocab = 0;
  int compressed_vocab_size = 0;
  int n_layers = 0;
  int max_ngram_size = 0;
  int n_heads = 0;
  int head_dim = 0;
  int pad_id = 2;

  std::vector<int64_t> num_embeddings;  // [n_layers] table rows per engram layer
  std::vector<int32_t> token_map;       // [n_vocab] raw token id -> compressed id
  std::vector<int64_t> multipliers;     // [n_layers][max_ngram_size]
  std::vector<int64_t> primes;          // [n_layers][n_hash_cols]
  std::vector<int64_t> offsets;         // [n_layers][n_hash_cols]

  // Number of table lookups per token per engram layer: one per (n-gram size, head).
  int n_hash_cols() const { return (max_ngram_size - 1) * n_heads; }
};

// Fill `spec` from the engram_* fields of a HuggingFace config.
//
// Accepts either the top-level config.json or its text_config section, so callers do not need
// to know where the fields live. `spec.model_dir` is not touched -- the caller sets it, since
// it is a filesystem path rather than a config field.
//
// A missing or malformed field is an error rather than a silent default: every one of these
// values feeds the hash, so a wrong one produces plausible-looking but wrong lookups.
Status ParseEngramMetaSpec(const nlohmann::json& config_json, EngramMetaSpec& spec);

class EngramMetaLoader {
 public:
  // Resolve the blob for `spec`, generating it with the python helper on first use.
  //
  // Fast path: a blob already exists in the model dir or the cache and passes validation.
  // Slow path: take an exclusive lock, re-check (another process may have won the race),
  // invoke the generator, publish it with an atomic rename and load it.
  //
  // Safe to call concurrently from every executor process: each runner writes its own
  // pid-suffixed temp file, and the blob content is a deterministic function of the spec,
  // so whichever process publishes last produces a byte-identical file.
  static Status LoadOrGenerate(const EngramMetaSpec& spec, EngramMeta& meta);

 private:
  static uint64_t ComputeFingerprint(const EngramMetaSpec& spec);

  // Load and fully validate `path`. Returns false (leaving `meta` untouched) when the file
  // is missing or stale, so the caller can fall through to regeneration.
  static bool TryLoad(const std::string& path, const EngramMetaSpec& spec, EngramMeta& meta);

  static std::string FindGeneratorScript();
  static std::string GetCacheDir();
};

}  // namespace ksana_llm
