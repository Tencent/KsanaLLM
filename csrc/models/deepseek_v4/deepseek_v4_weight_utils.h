/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <optional>
#include <string>

namespace ksana_llm {

// Shared by the V4 loader and the V4.1 tiny-GEMM path. Names have already passed through the weight map.
// A disabled MTP weight returns nullopt; backbone names are unchanged. Preserve any prefix and tensor suffix
// while mapping the relative MTP stage onto a unique layer index.
inline std::optional<std::string> RewriteV4MtpWeightName(const std::string& weight_name, size_t num_layer,
                                                         bool mtp_enabled) {
  static const std::string kMtpPrefix = "model.mtp.";
  const auto mtp_pos = weight_name.find(kMtpPrefix);
  if (mtp_pos == std::string::npos) return weight_name;
  if (!mtp_enabled) return std::nullopt;
  const auto dot_pos = weight_name.find('.', mtp_pos + kMtpPrefix.size());
  if (dot_pos == std::string::npos) return weight_name;

  const int stage = std::stoi(weight_name.substr(mtp_pos + kMtpPrefix.size(), dot_pos - mtp_pos - kMtpPrefix.size()));
  const int mapped_layer = static_cast<int>(num_layer) + stage;
  return weight_name.substr(0, mtp_pos) + "model.layers." + std::to_string(mapped_layer) + weight_name.substr(dot_pos);
}

}  // namespace ksana_llm
