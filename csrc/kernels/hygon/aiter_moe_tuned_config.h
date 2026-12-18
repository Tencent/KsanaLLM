/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace ksana_llm {

struct AiterAsmMoeTuningConfig {
  size_t token_num;
  int stage1_solution;
  int stage2_solution;
  int64_t block_size;
};

namespace aiter_moe_detail {
// Validate supplied CSV with the production parser, without changing the embedded table.
bool ValidateTuningTable(const std::string& csv, std::string* error = nullptr);
bool SelectTuningTable(const std::string& csv, size_t token_num, size_t hidden_size, size_t inter_size,
                       size_t expert_num, size_t topk, AiterAsmMoeTuningConfig& config);
}  // namespace aiter_moe_detail

// Load the standalone FP16 ASM MoE table selected for this DCU architecture.
// The resolved path or load error can be returned for diagnostics.
bool LoadTunedConfig(std::string* detail = nullptr);

// Look up a tuned entry. The token dimension follows AITER's nearest-bucket
// rule; an exact tie selects the smaller bucket. Returns false when loading
// failed or the model shape is absent, without mutating config.
bool GetTunedAiterMoeConfig(size_t token_num, size_t hidden_size, size_t inter_size, size_t expert_num, size_t topk,
                            AiterAsmMoeTuningConfig& config);

// Return the tuned config when present, otherwise AITER's generic W16A16
// fallback (stage1=11000, stage2=21001, sorting block size=32).
AiterAsmMoeTuningConfig GetAiterMoeConfig(size_t token_num, size_t hidden_size, size_t inter_size, size_t expert_num,
                                          size_t topk);

// Log the token buckets available for the current model shape once per rank.
// A missing shape is reported through the same once-only warning path used by
// GetAiterMoeConfig.
void LogTunedAiterMoeTokenBucketsOnce(size_t hidden_size, size_t inter_size, size_t expert_num, size_t topk, int rank,
                                      bool canonical = false);

AiterAsmMoeTuningConfig GetAiterBf16MoeConfig(size_t token_num, size_t hidden_size, size_t inter_size,
                                              size_t expert_num, size_t topk);
bool GetTunedAiterW8A8MoeConfig(size_t token_num, size_t hidden_size, size_t inter_size, size_t expert_num, size_t topk,
                                AiterAsmMoeTuningConfig& config);
void LogTunedAiterW8A8MoeTokenBucketsOnce(size_t hidden_size, size_t inter_size, size_t expert_num, size_t topk,
                                          int rank);

}  // namespace ksana_llm
