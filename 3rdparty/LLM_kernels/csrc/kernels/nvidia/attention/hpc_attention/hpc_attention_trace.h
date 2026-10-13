/* Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * One-shot "which hpc attention path is live" marker, shared by the four bridges.
 * ==============================================================================*/
#pragma once

#include <cstdio>
#include <mutex>

namespace llm_kernels {
namespace nvidia {

// Print `name` once per rank per process, the first time that path executes.
//
// Which attention backend runs is resolved from the model config (ksana's
// ResolveUseHpcAttention) and again from the KV-cache dtype inside the kernel wrapper, so the
// config log alone cannot prove which kernel a given deployment ended up on. This marker is
// emitted from the kernel itself, making it the ground truth. stderr rather than KLLM_LOG:
// LLM_kernels is built independently of ksana's logging.
//
// Two limits worth knowing before reading the log as gospel. It fires on first execution only, so
// in a process serving several models (or re-initializing one) the line reflects whichever model got
// there first, not the current one. And each bridge carries its own marker, so a full picture of a
// run is "prefill X + decode Y" read off two lines rather than one.
//
// Usage: a function-local `static HpcAttentionPathMarker marker;` then `marker.Announce(rank, ...)`.
class HpcAttentionPathMarker {
 public:
  // `name` must have static storage duration: it is captured by pointer and only read when the
  // once_flag first fires, which may be after a caller-owned string would have died.
  void Announce(int rank, const char* name) {
    std::call_once(flag_, [rank, name] {
      std::fprintf(stderr, "[hpc_attn] rank=%d ACTIVE: %s\n", rank, name);
      std::fflush(stderr);
    });
  }

 private:
  std::once_flag flag_;
};

}  // namespace nvidia
}  // namespace llm_kernels
