/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <mutex>

#include "layers/base_layer.h"

namespace ksana_llm {

class TrtAllReduceSumLayer : public BaseLayer {
  friend struct TrtAllReduceTestPeer;
 public:
  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  Status Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx = {});

  // The same reduction, issued on an explicit stream instead of the shared compute/comm stream.
  // Callers that own a cross-rank collective inside their own layer (CP's decode-TP sum runs on
  // PrimaryComputeStream, interleaved with the layer that produced its input) must not be moved onto
  // the comm stream and must not pay the cross-stream event pair a separate NCCL call needs.
  Status ForwardOnStream(const Tensor* input, Tensor* output, cudaStream_t stream);

  // True when ForwardOnStream can reduce `tensor` as-is: the layer's own inter dtype and a 2D tile
  // whose row width is a 16-byte multiple (see the definition -- the kernel checks hidden_dim, not
  // just the element count).
  bool CanReduceOnStream(const Tensor& tensor) const;

  // True when every reduction synchronizes its stream (the cudaMallocAsync allocator workaround).
  // Callers that run this collective tens of times per step must not inherit that sync.
  bool NeedSync() const { return need_sync_; }

  // True when the TRT plumbing reaches every node rank: the buffer/flag/workspace vectors hold a
  // non-null entry for each of them. The engine fills the peer entries during the IPC bootstrap
  // (InitCustomCommunication); before that a reduction would dereference a null peer pointer, so any
  // caller that did not construct this layer through that bootstrap must check this first.
  bool PeersReady() const;

  void Clear() override;

 private:
  template <typename T>
  Status ForwardT(const Tensor& input, Tensor& output);

  template <typename T>
  Status ForwardTOnStream(const Tensor& input, Tensor& output, cudaStream_t stream);

 private:
  bool is_init_ = false;
  std::mutex init_mutex_;
  bool need_sync_{false};
};

}  // namespace ksana_llm
