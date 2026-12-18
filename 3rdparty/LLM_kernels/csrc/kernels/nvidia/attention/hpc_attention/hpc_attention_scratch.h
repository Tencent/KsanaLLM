/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * Grow-on-demand device scratch shared by the four hpc-ops attention bridges.
 *
 * Each bridge needs a handful of buffers whose size depends on the current batch / sequence shape
 * (split-k accumulators, the dynamic scheduler's task_map, the batched TMA descriptors). They lived
 * as a copy of the same struct per bridge, which meant a fix had to be made four times.
 * ==============================================================================*/
#pragma once

#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>

namespace llm_kernels {
namespace nvidia {

// Aborts on a failed CUDA call, as hpc_moe_impl.cu's CudaOrDie does. LLM_kernels is built
// independently of ksana's logging, hence stderr; and these calls sit mid-forward-pass, where there
// is no useful way to carry on.
inline void HpcAttnCudaOrDie(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "[hpc_attn] CUDA error (%s): %s\n", what, cudaGetErrorString(e));
    std::fflush(stderr);
    std::abort();
  }
}

// One device buffer that grows to the largest size asked of it and never shrinks: the high-water
// mark stays resident for the life of the process. That is deliberate — a decode step's shape is
// stable once a deployment's batch settles, so reallocation stops happening after warm-up, and the
// alternative (free + malloc per step) puts a synchronizing allocator call on every forward pass.
//
// The cost is that a batch which sets a new high-water mark pays one cudaFree + cudaMalloc, both
// synchronizing, inside that step. It also makes these buffers unsafe under CUDA graphs, and not only
// during capture: a captured graph bakes in the pointer, so any later growth — e.g. an eager step at a
// larger batch — frees memory the graph still replays into. ksana's NVIDIA decode path captures no
// graphs today; one that does must size these for its largest batch up front instead of growing them.
//
// `bytes` is updated only after cudaMalloc succeeds — updating it first would let a failed
// allocation leave a nullptr behind a size that reads as "already big enough", handing the kernel a
// null pointer on every later call instead of failing here.
class HpcAttnScratchBuffer {
 public:
  HpcAttnScratchBuffer() = default;
  ~HpcAttnScratchBuffer() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }

  HpcAttnScratchBuffer(const HpcAttnScratchBuffer&) = delete;
  HpcAttnScratchBuffer& operator=(const HpcAttnScratchBuffer&) = delete;

  void* Ensure(size_t need_bytes, const char* what) {
    if (need_bytes > bytes_) {
      if (ptr_ != nullptr) {
        HpcAttnCudaOrDie(cudaFree(ptr_), what);
        ptr_ = nullptr;
      }
      HpcAttnCudaOrDie(cudaMalloc(&ptr_, need_bytes), what);
      bytes_ = need_bytes;
    }
    return ptr_;
  }

  void* get() const { return ptr_; }

 private:
  void* ptr_ = nullptr;
  size_t bytes_ = 0;
};

}  // namespace nvidia
}  // namespace llm_kernels
