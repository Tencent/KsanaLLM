/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <limits>
#include <vector>

#include "configure/context.h"
#include "utils/tensor.h"

#ifdef ENABLE_CUDA
#  include "layers/custom_all_reduce_sum_layer.h"
#  if defined(HAS_SM120) || defined(HAS_SM120A)
#    include "layers/low_precision_all_reduce_sum_layer.h"
#  endif
#  include "layers/nccl_all_gather_layer.h"
#  include "layers/nccl_all_reduce_sum_layer.h"
#  include "layers/trt_all_reduce_sum_layer.h"
#elif defined(ENABLE_DCU)
#  include "layers/rccl_all_gather_layer.h"
#  include "layers/rccl_all_reduce_sum_layer.h"
#elif defined(ENABLE_ACL)
#  include "layers/hccl_all_gather_layer.h"
#  include "layers/hccl_all_reduce_sum_layer.h"
#elif defined(ENABLE_TOPS)
#  include "layers/eccl_all_gather_layer.h"
#  include "layers/eccl_all_reduce_sum_layer.h"
#elif defined(ENABLE_KUNLUN)
#  include "layers/bkcl_all_gather_layer.h"
#  include "layers/bkcl_all_reduce_sum_layer.h"
#endif

namespace ksana_llm {

#ifdef ENABLE_CUDA
struct NCCLSubComm;  // Forward declaration from device/nvidia/nccl_utils.h
class LayerWorkspaceManager;
#elif defined(ENABLE_KUNLUN)
struct BKCLSubComm;  // Forward declaration from device/kunlun/bkcl_utils.h
#endif

// The collective communicator library.
class ModelCommunicator {
  friend struct ModelCommunicatorTestPeer;
 public:
  ModelCommunicator(Tensor* input, int rank, const RuntimeConfig& runtime_config, std::shared_ptr<Context> context);
  ~ModelCommunicator();

#ifdef ENABLE_CUDA
  static size_t GetCustomAllReduceMessageLimit(bool select_by_size) {
    return select_by_size ? kAllReduceThreshold : std::numeric_limits<size_t>::max();
  }
#endif

  // The all-gather reduce.
  Status AllGather(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors);

  // The reduce-sum reduce. sub_comm (CUDA: NCCLSubComm, Kunlun: BKCLSubComm) restricts the collective
  // to a CP ATTN_TP sub-group instead of the node-wide TP group -- see NCCLParam::attn_tp_comm /
  // BKCLParam::attn_tp_comm; nullptr (default) keeps every existing caller's behavior unchanged.
  // Forces the plain NCCL/BKCL path (bypasses custom/TRT, which aren't wired for an arbitrary
  // sub-communicator) whenever non-null, regardless of use_custom. Other backends (ACL/TOPS) don't
  // take this parameter at all yet -- CP is CUDA/Kunlun only today.
#ifdef ENABLE_CUDA
  Status ReduceSum(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                   bool is_multi_token_forward, bool use_custom, const NCCLSubComm* sub_comm = nullptr);
#elif defined(ENABLE_KUNLUN)
  Status ReduceSum(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                   bool is_multi_token_forward, bool use_custom, const BKCLSubComm* sub_comm = nullptr);
#else
  Status ReduceSum(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                   bool is_multi_token_forward, bool use_custom);
#endif

#if defined(ENABLE_CUDA) && (defined(HAS_SM120) || defined(HAS_SM120A))
  Status InitializeWorkspace(const std::shared_ptr<LayerWorkspaceManager>& workspace_manager);
#endif

#ifdef ENABLE_DCU
  // Resolve the TP2 decode collective before HIP graph capture starts. The
  // AITER path opens peer IPC handles and performs an all-rank readiness
  // handshake on its first use; neither operation is legal inside capture.
  // Returning false rejects capture admission; eager collectives remain available.
  bool PrepareDecodeGraphCollective();
#endif

 private:
#ifdef ENABLE_CUDA
  // The default all reduce layer.
  std::shared_ptr<NcclAllReduceSumLayer> nccl_all_reduce_sum_layer_;
#  if defined(HAS_SM120) || defined(HAS_SM120A)
  std::shared_ptr<LowPrecisionAllReduceSumLayer> low_precision_all_reduce_sum_layer_;
#  endif

  // The all gather layer
  std::shared_ptr<NcclAllGatherLayer> nccl_all_gather_layer_;

  // The custom all reduce layer.
  std::shared_ptr<CustomAllReduceSumLayer> tp_custom_all_reduce_sum_layer_;

  // Base pointer that was IPC-exported as this rank's custom-all-reduce input
  // (= ForwardingBuffers::shared_buffer base, see InitTensorParaCustomAllReduceSumLayer).
  //
  // CustomAllReduceSumLayer refreshes ONLY its own `input_handles_[rank_]` on every forward
  // (custom_all_reduce_sum_layer.cpp: ForwardT). Peer entries stay bound to whatever each peer
  // exported once at startup, so the kernel can only be correct when the current reduce input is
  // exactly that exported base pointer on every rank. Any other buffer (attention-DP's
  // dp_reduce_buffer, enable_full_shared_expert's hidden_buffer_1, ...) would make each rank read
  // its peers' shared_buffer instead -- silently wrong results, no error. ReduceSum therefore
  // requires an exact match before selecting the custom path.
  void* custom_reduce_base_ptr_ = nullptr;

  // Count silent downgrades from custom all-reduce to TRT/NCCL for periodic logging.
  uint64_t custom_reduce_fallback_count_ = 0;

  // The trt all reduce layer.
  std::shared_ptr<TrtAllReduceSumLayer> tp_trt_all_reduce_sum_layer_;

  // Perf-tested threshold (bytes) for switching from trt-allreduce to custom/nccl allreduce.
  static constexpr size_t kTrtReduceThreshold2GPU = 5 * 1024 * 1024;  // 5 MB
  static constexpr size_t kTrtReduceThreshold4GPU = 1 * 1024 * 1024;  // 1 MB
  size_t kTrtReduceThreshold = 0;                                     // set at runtime based on tp_size_
#elif defined(ENABLE_ACL)
  // The default all reduce layer.
  std::shared_ptr<HcclAllReduceSumLayer> hccl_all_reduce_sum_layer_;

  // The all gather layer
  std::shared_ptr<HcclAllGatherLayer> hccl_all_gather_layer_;
#elif defined(ENABLE_DCU)
  std::shared_ptr<RcclAllReduceSumLayer> rccl_all_reduce_sum_layer_;
  std::shared_ptr<RcclAllGatherLayer> rccl_all_gather_layer_;
#elif defined(ENABLE_KUNLUN)
  std::shared_ptr<BkclAllReduceSumLayer> bkcl_all_reduce_sum_layer_;
  std::shared_ptr<BkclAllGatherLayer> bkcl_all_gather_layer_;
#endif

 private:
  int rank_;
  std::shared_ptr<Context> context_;

  // For custom all reduce layer.
  Tensor tp_signal_tensor_;
  Tensor tp_custom_all_reduce_rank_tensor_;

  // Use for custom all reduce layer.
  Tensor* input_;

  // Whether the communication is finished.
  Event comm_finish_event_;

  uint32_t tp_size_ = 1;

  bool is_full_nvlink_ = false;

  bool select_all_reduce_by_size_ = false;

  static constexpr size_t kAllReduceThreshold = 8 * 1024 * 1024;  // 8MB

 private:
#ifdef ENABLE_CUDA
  void InitTensorParaCustomAllReduceSumLayer(Tensor* input, const RuntimeConfig& runtime_config);
#endif
};

}  // namespace ksana_llm
