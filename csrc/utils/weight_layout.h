/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdlib>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_set>

namespace ksana_llm {

// Terminology:
//   * transposed   (default): weight stored as [k, n], i.e. after the Permute2D applied at load time.
//   * untransposed (opt-in) : weight stored as [n, k], exactly the layout that comes out of the
//     checkpoint, with no Permute2D applied.
//
// KsanaLLM transposes each projection weight from its loaded [n, k] layout to [k, n] at load time
// and feeds cuBLASLt with (CUBLAS_OP_N, CUBLAS_OP_N). This header carries the opt-in switch and the
// load-time -> compute-time handshake for skipping that transpose: the weight stays [n, k] and the
// GEMM reads it with CUBLAS_OP_T, which saves the load-time copy of the large projection weights
// and lets cuBLASLt pick kernels for this shape.
//
// The layout decision is made while weights are loaded (CommonMethod::process_*), long before the
// layers that consume those weights are constructed (Linear -> MatMulLayer). A weight is recorded
// here at load time and only a recorded weight is ever fed to the GEMM untransposed, so a missed
// handshake degrades to the old [k, n] path or throws, never to silent wrong numbers.
//
// KLLM_FC_TRANS_B selects which operators keep [n, k]. Names are lower case, comma separated and
// without spaces:
//   unset / "" / "0" / "off"  -> none (default: historical [k, n] behaviour)
//   "1" / "all"               -> qkv, o, gate_up, down, lm_head
//   "down,lm_head"            -> the listed subset (qkv|o|gate_up|down|lm_head)
// The switch applies to every CUDA architecture when enabled; so far it has only been benchmarked on
// L20 (sm_89), which is also the only architecture where the cuBLASLt workspace defaults on.
inline bool IsUntransposedLayoutSupported() {
#ifdef ENABLE_CUDA
  return true;
#else
  return false;
#endif
}

// Parses the KLLM_FC_TRANS_B value (see the format above) into the enabled operator set. Unknown
// tokens are kept verbatim, so IsUntransposedOpEnabled simply never matches them. Kept free of the
// environment and of function-local statics so unit tests can exercise every accepted form.
inline std::unordered_set<std::string> ParseUntransposedOps(const std::string& spec) {
  std::unordered_set<std::string> enabled;
  if (spec.empty() || spec == "0" || spec == "off" || spec == "none") {
    return enabled;
  }
  if (spec == "1" || spec == "all") {
    return {"qkv", "o", "gate_up", "down", "lm_head"};
  }
  std::stringstream stream(spec);
  std::string token;
  while (std::getline(stream, token, ',')) {
    if (!token.empty()) {
      enabled.insert(token);
    }
  }
  return enabled;
}

inline const std::unordered_set<std::string>& UntransposedOps() {
  static const std::unordered_set<std::string> ops = [] {
    if (!IsUntransposedLayoutSupported()) {
      return std::unordered_set<std::string>{};
    }
    const char* raw = std::getenv("KLLM_FC_TRANS_B");
    if (raw == nullptr) {
      return std::unordered_set<std::string>{};
    }
    return ParseUntransposedOps(raw);
  }();
  return ops;
}

inline bool IsUntransposedOpEnabled(const std::string& op) {
  return UntransposedOps().count(op) > 0;
}

// Weight names (including the ".weight" suffix) kept in [n, k].
inline std::unordered_set<std::string>& UntransposedWeightRegistry() {
  static std::unordered_set<std::string> weights;
  return weights;
}

inline std::mutex& UntransposedWeightRegistryMutex() {
  static std::mutex mutex;
  return mutex;
}

inline void MarkUntransposedWeight(const std::string& weight_name) {
  std::lock_guard<std::mutex> lock(UntransposedWeightRegistryMutex());
  UntransposedWeightRegistry().insert(weight_name);
}

inline bool IsUntransposedWeight(const std::string& weight_name) {
  std::lock_guard<std::mutex> lock(UntransposedWeightRegistryMutex());
  return UntransposedWeightRegistry().count(weight_name) > 0;
}

}  // namespace ksana_llm
