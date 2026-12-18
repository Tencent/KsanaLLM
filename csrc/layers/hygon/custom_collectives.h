/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "configure/context.h"
#include "kernels/hygon/aiter_custom_all_reduce_wrapper.h"
#include "utils/tensor.h"

namespace ksana_llm {

// One fixed-address IPC allocation shared by the Hygon AR and AG layers.
// Construct before the existing engine IPC exchange; attach peers only afterwards.
class DcuCustomCollectives {
 public:
  DcuCustomCollectives(size_t max_bytes, size_t max_rows, const RuntimeConfig& runtime_config,
                       std::shared_ptr<Context> context, int rank);
  ~DcuCustomCollectives();
  DcuCustomCollectives(const DcuCustomCollectives&) = delete;
  DcuCustomCollectives& operator=(const DcuCustomCollectives&) = delete;

  bool CanReduce(const Tensor& input, bool is_multi_token_forward, bool use_custom) const;
  bool CanGather(const std::vector<Tensor>& input_tensors) const;
  bool EnsureReady();
  bool PrepareGraph();
  Status Reduce(const Tensor& input, Tensor& output);
  Status Gather(const Tensor& input, Tensor& output);

 private:
  std::shared_ptr<Context> context_;
  int rank_;
  size_t tp_size_ = 1;
  size_t aiter_custom_all_reduce_max_bytes_;
  size_t aiter_custom_all_gather_max_rows_;
  bool aiter_custom_all_reduce_candidate_ = false;
  bool aiter_custom_all_gather_enabled_ = false;
  bool aiter_custom_all_reduce_init_attempted_ = false;
  bool aiter_custom_all_reduce_ready_ = false;
  Tensor tp_custom_all_reduce_rank_tensor_;
  Tensor readiness_status_;
  std::unique_ptr<void, decltype(&FreeAiterCustomAllReduceBuffer)> aiter_custom_all_reduce_meta_{
      nullptr, FreeAiterCustomAllReduceBuffer};
  std::unique_ptr<void, decltype(&FreeAiterCustomAllReduceBuffer)> aiter_custom_all_reduce_input_{
      nullptr, FreeAiterCustomAllReduceBuffer};
  // Declared last so peer handles close before either exported buffer is freed.
  std::unique_ptr<void, decltype(&DestroyAiterCustomAllReduce)> aiter_custom_all_reduce_handle_{
      nullptr, DestroyAiterCustomAllReduce};
};

}  // namespace ksana_llm
