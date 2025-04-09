/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once
#include <cstdint>
#include "ksana_llm/utils/environment.h"

namespace ksana_llm {

// The memory block information.
struct MemoryBlock {
  // The physical address of this block.
  void *address = nullptr;
};

}  // namespace ksana_llm
