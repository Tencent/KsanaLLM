/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/deepseek_v4/deepseek_v4_config.h"

namespace ksana_llm {

// DeepSeek-V4.1 keeps the DeepSeek-V4 backbone (DSv4 attention + MHC + DSpark) and adds an
// Engram n-gram memory on a few layers, so it derives from DeepSeekV4Config and only owns the
// Engram sub-config. Deriving (rather than starting a new hierarchy) also keeps the existing
// `dynamic_cast<DeepSeekV4Config *>` based dispatch in environment.cpp / schedule_config_parser.cpp
// working for DSpark block size, compress-ratio realignment and quant/MoE resolution.
struct DeepSeekV41Config : public DeepSeekV4Config {
  virtual ~DeepSeekV41Config() {}

  EngramConfig engram_config;
};

}  // namespace ksana_llm
