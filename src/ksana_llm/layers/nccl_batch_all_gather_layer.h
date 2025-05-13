/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <condition_variable>

#include "ksana_llm/layers/base_layer.h"

namespace ksana_llm {

class ThreadBarrier {
 public:
  explicit ThreadBarrier(std::size_t num) : thread_num_(num) {}

  ThreadBarrier(const ThreadBarrier &) = delete;
  ThreadBarrier &operator=(const ThreadBarrier &) = delete;

  void Wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (thread_num_ == 0) {
      return;
    }

    size_t cur_inst = instance_;
    if (++wait_num_ == thread_num_) {
      wait_num_ = 0;
      instance_++;
      cv_.notify_all();
    } else {
      cv_.wait(lock, [this, &cur_inst]() {
        // Protects against spurious wakeups.
        return instance_ != cur_inst;
      });
    }
  }

 private:
  size_t thread_num_;
  size_t wait_num_ = 0;
  size_t instance_ = 0;
  std::mutex mutex_;
  std::condition_variable cv_;
};

template <typename T>
class NcclBatchAllGatherLayer : public BaseLayer {
 public:
  virtual Status Forward(const std::vector<Tensor> &input_tensors, std::vector<Tensor> &output_tensors) override;
};

}  // namespace ksana_llm
