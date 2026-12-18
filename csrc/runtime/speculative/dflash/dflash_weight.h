/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "models/base/base_weight.h"

namespace ksana_llm {

// Device-resident standalone DFlash draft weights.  They intentionally do not
// share the target ModelWeight: the draft has different hidden dimensions and
// an independent transformer stack.
class DFlashWeight : public BaseWeight {
 public:
  Tensor GetModelWeights(const std::string& weight_name) override;
  Tensor* GetMutableModelWeights(const std::string& weight_name);
  Status Insert(const std::string& weight_name, Tensor tensor);
  bool Erase(const std::string& weight_name);
  bool Contains(const std::string& weight_name) const;
  size_t Size() const { return weights_map_.size(); }
  std::vector<std::string> Names() const;

 private:
  Tensor empty_tensor_;
};

}  // namespace ksana_llm
