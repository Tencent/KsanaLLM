/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "layers/base_layer.h"
#include "layers/nvidia/low_precision_all_reduce.h"

namespace ksana_llm {

// Historical calibration: RTX PRO 5000 / PHB / NCCL 2.31.2 (not an enablement requirement). Two isolated five-group
// complete-call scans per NUMA group, including shared MAX, host finite check and conversions. First consistently
// faster sampled byte sizes on both NUMA groups: TP4 432*4096 (3.375 MiB BF16), TP8 704*5120 (6.875 MiB BF16). Every
// sampled larger size through 256 MiB has worst E4M3 < best BF16. These are complete-call measurements, not a
// theoretical global optimum.
size_t LparMinElements(LparMode mode, int world = 8);
inline constexpr size_t kLparMaxElements = 128ul * 1024 * 1024;  // 256 MiB BF16, sweep limit.
uint64_t LparThresholdBytes(const LparThreshold& threshold, int world);
bool LparThresholdMatches(const LparThreshold& threshold, uint64_t original_bytes, int world);
inline constexpr const char* kLparPolicyId = "sm120-phb-e4m3-bytes-threshold-v5";

struct LparMatch {
  bool matched{true};
  std::string reason;
  void Require(bool condition, const std::string& failure) {
    if (condition) return;
    matched = false;
    if (!reason.empty()) reason += "; ";
    reason += failure;
  }
};
struct LparMatches {
  LparMatch hardware, config, software;
};
LparMatch LparHardwareMatch(int sm, bool full_nvlink);
LparMatch LparConfigMatch(bool supported_model, int world, int tp, int adp, bool graph, bool full_shared, bool bf16);
LparMatch LparSoftwareMatch(bool supported_build, const Status& nccl_support, const char* p2p);
Status DecideLparStartup(const LparThreshold& threshold, int tp_size, const LparMatches& matches, bool* fp8_required);

struct LparStartup {
  size_t capacity{0}, hidden_units{0};
  int layers{0}, world{1};
  LparMode mode{LparMode::kBf16};
  LparThreshold threshold;
  LparMatches matches;
  bool fp8_required{false};
  bool Needed() const { return fp8_required; }
};

class LowPrecisionAllReduceSumLayer : public BaseLayer {
 public:
  ~LowPrecisionAllReduceSumLayer() override = default;
  Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
              std::shared_ptr<Context> context, int rank) override;
  // No layer or scratch are created until this decision succeeds.
  // Builds/devices outside SM120 bypass even the LPAR-specific environment.
  static Status Prepare(size_t capacity, const RuntimeConfig& runtime_config, const std::shared_ptr<Context>& context,
                        int rank, LparStartup* startup);
  size_t GetWorkspaceSize() override;
  Status SetWorkspaceBuffer(const std::shared_ptr<Tensor>& workspace_buffer) override;
  Status Select(const Tensor& input, bool* low_precision) const;
  bool Fp8Required() const { return fp8_required_; }
  uint64_t ThresholdBytes() const { return LparThresholdBytes(threshold_, world_); }
  Status Forward(const Tensor* input, Tensor* output);

 private:
  friend struct LparLayerTestPeer;
  LparMode mode_{LparMode::kBf16};
  LparThreshold threshold_;
  std::unique_ptr<LowPrecisionAllReduce> collective_;
  size_t capacity_{0};
  int layers_{0};
  size_t hidden_units_{0};
  int world_{1};
  LparMatches matches_;
  bool fp8_required_{false};
  std::atomic<bool> first_use_logged_{false};
};

}  // namespace ksana_llm
