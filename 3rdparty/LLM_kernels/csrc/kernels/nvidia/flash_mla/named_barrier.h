#pragma once

#include "cutlass/barrier.h"

namespace llm_kernels {
namespace nvidia {
namespace flash {

////////////////////////////////////////////////////////////////////////////////////////////////////
// Enumerates the reserved named barriers to avoid potential conflicts

enum class NamedBarriers {
    SReady = 1,
    SoftmaxReady = 2,
};

} // flash
}  // namespace nvidia
}  // namespace llm_kernels
