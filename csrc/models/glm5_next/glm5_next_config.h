/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/kimi_linear/kimi_linear_config.h"
#include "utils/tensor.h"

namespace ksana_llm {

// GLM-5-next text backbone: DeepSeek-style MoE + pure-nope MLA + hybrid
// KDA / DSA-kPool layers + hyper-connections (mHC).
// The KDA geometry reuses KimiLinearAttnConfig;
// the MLA/MoE/DSA fields come from DeepSeekV3Config through KimiLinearConfig.
struct Glm5NextConfig : public KimiLinearConfig {
  ~Glm5NextConfig() override = default;

  MhcConfig mhc_config;
};

void ParseGlm5NextAttributes(const nlohmann::json& config_json, Glm5NextConfig& model_config);

// How one tensor in a native w4a8_int4 GLM-5.3 checkpoint is stored.
// Precedence matches xsglang W4A8Int4Config.get_quant_method: ignore (BF16)
// wins over modules_to_not_convert (unpacked INT8); routed experts that hit
// neither list are INT4 packed into INT8 on the K axis.
enum class Glm5NextW4A8Kind {
  kBf16,
  kInt8PerChannel,
  kInt4Packed,
};

Glm5NextW4A8Kind ClassifyGlm5NextW4A8Weight(const std::string& weight_name, const QuantConfig& quant);

// Reject a GPTQ layout and check host-tensor dtype/shape against the w4a8_int4
// classification. Routed experts are INT8 storage with K packed by 2 and an
// FP32 per-channel scale. modules_to_not_convert stay full-width INT8.
// ignore stays floating point. Does not upload or unpack the tensor.
Status ValidateGlm5NextW4A8HostTensor(const std::string& weight_name, const Tensor& tensor,
                                      const Glm5NextConfig& config);

}  // namespace ksana_llm
