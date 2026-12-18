/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * ==============================================================================*/
#include "csrc/kernels/nvidia/blockwise_gemm/blockwise_gemm_dispatch.h"

#include <stdexcept>
#include <string>

namespace ksana_llm {

namespace {

[[noreturn]] void ThrowArchNotCompiled(const char* arch) {
  throw std::runtime_error(std::string(arch) + " blockwise FP8 GEMM was not compiled into this binary");
}

}  // namespace

#ifdef BLOCKWISE_GEMM_STUB_SM90
void DispatchBlockwiseGemmSm90Fp8Half(void* /*a*/, float* /*a_scales*/, void* /*b*/, float* /*b_scales*/, void* /*out*/,
                                      void* /*workspace*/, size_t /*workspace_size*/, int /*m*/, int /*k*/, int /*n*/,
                                      cudaStream_t& /*stream*/) {
  ThrowArchNotCompiled("SM90");
}

void DispatchBlockwiseGemmSm90Fp8Bf16(void* /*a*/, float* /*a_scales*/, void* /*b*/, float* /*b_scales*/, void* /*out*/,
                                     void* /*workspace*/, size_t /*workspace_size*/, int /*m*/, int /*k*/, int /*n*/,
                                     cudaStream_t& /*stream*/) {
  ThrowArchNotCompiled("SM90");
}

size_t GetBlockwiseGemmSm90Fp8HalfWorkspace(int /*m*/, int /*k*/, int /*n*/) { ThrowArchNotCompiled("SM90"); }

size_t GetBlockwiseGemmSm90Fp8Bf16Workspace(int /*m*/, int /*k*/, int /*n*/) { ThrowArchNotCompiled("SM90"); }
#endif

#ifdef BLOCKWISE_GEMM_STUB_SM120
void DispatchBlockwiseGemmSm120Fp8Half(void* /*a*/, float* /*a_scales*/, void* /*b*/, float* /*b_scales*/, void* /*out*/,
                                       void* /*workspace*/, size_t /*workspace_size*/, int /*m*/, int /*k*/, int /*n*/,
                                       cudaStream_t& /*stream*/) {
  ThrowArchNotCompiled("SM120");
}

void DispatchBlockwiseGemmSm120Fp8Bf16(void* /*a*/, float* /*a_scales*/, void* /*b*/, float* /*b_scales*/, void* /*out*/,
                                      void* /*workspace*/, size_t /*workspace_size*/, int /*m*/, int /*k*/, int /*n*/,
                                      cudaStream_t& /*stream*/) {
  ThrowArchNotCompiled("SM120");
}

size_t GetBlockwiseGemmSm120Fp8HalfWorkspace(int /*m*/, int /*k*/, int /*n*/) { ThrowArchNotCompiled("SM120"); }

size_t GetBlockwiseGemmSm120Fp8Bf16Workspace(int /*m*/, int /*k*/, int /*n*/) { ThrowArchNotCompiled("SM120"); }
#endif

}  // namespace ksana_llm
