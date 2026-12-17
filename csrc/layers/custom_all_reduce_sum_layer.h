/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <array>

#include "layers/base_layer.h"

namespace ksana_llm {

class CustomAllReduceSumLayer : public BaseLayer {
  friend struct CustomAllReduceTestPeer;

 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  Status Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx = {});

  void Clear() override;

  static size_t GetSignalBufferBytes(size_t max_message_bytes, uint32_t world_size, size_t max_push_message_bytes = 0);

  bool CanAllGather(const Tensor& input) const;
  Status AllGather(const Tensor& input, Tensor& output, size_t row_bytes = 0);

  size_t GetMaxMessageBytes() const { return max_message_bytes_; }
  bool SupportsPrivateBuffers() const;
  // Includes the buffer contract of the kernel selected internally by Forward.
  bool CanUse(const Tensor& input, const Tensor* output = nullptr) const;

 private:
  template <typename T>
  Status ForwardT(const Tensor& input, Tensor& output);
  Status CheckSignalBuffers(size_t required_bytes) const;
  void InitializeReduceOp();
  bool IsPackedInput(const Tensor& input) const;
  bool IsValidInput(const Tensor& input) const;
  bool CanUseV2(const Tensor& input) const;

 private:
  void** signals_{nullptr};
  void* owned_signal_{nullptr};
  size_t signal_bytes_{0};
  size_t max_message_bytes_{0};
  size_t max_push_message_bytes_{0};
  std::array<void*, 8> bound_signals_{};
  std::array<size_t, 8> bound_signal_bytes_{};
  std::array<void*, 8> bound_ipc_inputs_{};
  void* rank_data_{nullptr};
  size_t rank_data_sz_{0};
  void** input_handles_{nullptr};
  void* exported_input_{nullptr};
  void* reduce_op_{nullptr};
  bool is_init_ = false;
  bool is_full_nvlink_ = true;
  bool need_sync_{false};

  uint32_t root_rank_{0};
  uint32_t world_size_{1};

  // NOTE(karlluo): For attention data parallelism, we do all reduce as group allreduce: just do allreduce with between
  // some gpus. The root rank is the first rank of the attention data parallel group. For example, if the rank is 0, 1,
  // 2, 3, and the attention data parallel size is 2, the root rank is 0. If the rank is 4, 5, 6, 7, and the attention
  // data parallel size is 2, the root rank is 4. The root rank is used to determine the group of ranks that will
  // perform the all-reduce operation. The root rank is the first rank of the attention data parallel group.
  bool is_group_custom_all_reduce_{false};
};

}  // namespace ksana_llm
