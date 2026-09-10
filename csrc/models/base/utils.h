/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace ksana_llm {

// Forward declaration
class Tensor;

// Weight name matching mode
enum MatchMode {
  FullMatch,     // Exact match of the entire weight name
  PartialMatch,  // Partial match (substring) of the weight name
};

// Check if weight name matches any name in the list
bool CheckWeightNameMatched(const std::string& weight_name, const std::vector<std::string>& name_list, bool full_match);

// Check if weight name matches any name in the list with match mode
bool CheckWeightNameMatched(const std::string& weight_name, const std::vector<std::string>& name_list,
                            MatchMode match_mode);

// Check if all weights exist in the host model weights
bool CheckAllWeightsExist(const std::unordered_map<std::string, Tensor>& host_model_weights,
                          const std::vector<std::string>& name_list);

// Check if weight name ends with any suffix in the list
bool CheckWeightNameEndMatched(const std::string& weight_name, const std::vector<std::string>& suffix_list);

// Replace match_name in weight_name with replace_name using regex
std::string WeightNameReplace(const std::string& weight_name, const std::string& match_name,
                              const std::string& replace_name);

// Cut prefix from weight_name if it starts with the given prefix
// Returns the weight_name without the prefix if it matches, otherwise returns the original weight_name
std::string RemoveStringPrefix(const std::string& weight_name, const std::string& prefix);

// Shared-expert / MoE overlap (SBO) mode selection.
//   NONE     : serial (default).
//   FULL     : SharedExpert overlaps with the entire MoE forward
//              (legacy SHARED_EXPERT_PARALLEL=1 behavior).
//   DISPATCH : SharedExpert overlaps only with MoE Dispatch (all-to-all);
//              avoids contending for SMs against ProcessTokens GEMMs.
enum class SboMode { NONE = 0, FULL = 1, DISPATCH = 2 };

// Decide the SBO mode from runtime flags. DISPATCH takes precedence over FULL.
SboMode DecideSboMode(bool enable_dispatch_overlap, bool enable_shared_expert_parallel);

}  // namespace ksana_llm
