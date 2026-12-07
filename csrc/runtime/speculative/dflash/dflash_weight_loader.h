/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "configure/context.h"
#include "configure/dflash_config.h"
#include "configure/environment.h"
#include "runtime/speculative/dflash/dflash_weight.h"
#include "utils/status.h"

namespace ksana_llm {

// Loads one tensor-parallel rank of the standalone DFlash checkpoint.  The
// physical device id is also used as the TP shard selector, matching Ksana's
// existing ModelWeightLoader convention (rank % tp_size).
class DFlashWeightLoader {
 public:
  DFlashWeightLoader(std::shared_ptr<Environment> env, std::shared_ptr<Context> context);

  Status Load(const DFlashConfig& config, std::shared_ptr<DFlashWeight>* device_weight);

 private:
  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
};

}  // namespace ksana_llm
