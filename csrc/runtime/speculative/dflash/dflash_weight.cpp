/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/dflash/dflash_weight.h"

#include "utils/ret_code.h"

namespace ksana_llm {

Tensor DFlashWeight::GetModelWeights(const std::string& weight_name) {
  const auto it = weights_map_.find(weight_name);
  return it == weights_map_.end() ? empty_tensor_ : it->second;
}

Tensor* DFlashWeight::GetMutableModelWeights(const std::string& weight_name) {
  const auto it = weights_map_.find(weight_name);
  return it == weights_map_.end() ? nullptr : &it->second;
}

Status DFlashWeight::Insert(const std::string& weight_name, Tensor tensor) {
  if (!weights_map_.emplace(weight_name, std::move(tensor)).second) {
    return Status(RET_MODEL_INVALID, "Duplicate DFlash2 device weight: " + weight_name);
  }
  return Status();
}

bool DFlashWeight::Erase(const std::string& weight_name) { return weights_map_.erase(weight_name) != 0; }

bool DFlashWeight::Contains(const std::string& weight_name) const { return weights_map_.count(weight_name) != 0; }

std::vector<std::string> DFlashWeight::Names() const {
  std::vector<std::string> names;
  names.reserve(weights_map_.size());
  for (const auto& [name, _] : weights_map_) names.push_back(name);
  return names;
}

}  // namespace ksana_llm
