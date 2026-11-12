/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/nccl_all_reduce_sum_layer.h"

#include "device/nvidia/nccl_utils.h"
#include "kernels/nvidia/kernel_wrapper.h"

namespace ksana_llm {

Status NcclAllReduceSumLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                   std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
#if defined(HAS_SM120) || defined(HAS_SM120A)
  // ModelCommunicator installs the guard only after LPAR Prepare/Init succeeds.
  // An inherited threshold alone must not change native NCCL on other devices
  // or on models/configurations for which LPAR is not active.
  explicit_lpar_threshold_ = false;
  lpar_threshold_bytes_ = 0;
#endif

  // When using cudaMalloc and reduce operations with P2P enabled, the system may hang. This issue may be a bug in NCCL
  // or CUDA. Resolving it requires switching PyTorch's memory allocator to asynchronous mode. Alternatively, adding a
  // synchronization operation can prevent concurrent execution of malloc and reduce to avoid the hang.
  const char* const torch_alloc_config = std::getenv("PYTORCH_CUDA_ALLOC_CONF");
  const std::string torch_alloc_config_str = torch_alloc_config == nullptr ? "" : std::string(torch_alloc_config);
  need_sync_ = torch_alloc_config_str.find("backend:cudaMallocAsync") == std::string::npos;
  return Status();
}

Status NcclAllReduceSumLayer::Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx,
                                      const NCCLSubComm* sub_comm) {
  // NOTE(karlluo): multiple event in nccl will cause preformance regression
  // nccl stream just enable when IsRunContextDecodeAndDecodeSerially == false
  cudaStream_t* stream;
  if (context_->global->IsRunContextDecodeAndDecodeSerially()) {
    stream = &(context_->device->GetPrimaryComputeStream().Get());
  } else {
    stream = &(context_->device->GetCommStream().Get());
  }

  ncclComm_t comm = context_->device->ext->GetNCCLParam().nccl_comm;
  size_t group_size = context_->global->GetTensorParallelSize();
  if (sub_comm != nullptr) {
    comm = sub_comm->comm;
    group_size = sub_comm->world_size;
  }

  if (group_size > 1 && comm != nullptr) {
#if defined(HAS_SM120) || defined(HAS_SM120A)
    // A forced-scoring run must fail instead of issuing a hidden BF16 SUM.
    if (sub_comm == nullptr && explicit_lpar_threshold_ && inter_data_type_ == TYPE_BF16 &&
        input->GetTotalBytes() > lpar_threshold_bytes_) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "BF16 SUM above required LPAR threshold is forbidden");
    }
#endif
    // To avoid getting stuck during ncclAllReduce.
    if (need_sync_) {
      CUDA_CHECK(cudaStreamSynchronize(*stream));
    }
    ncclResult_t ncclError =
        ncclAllReduce(reinterpret_cast<const void*>(input->GetPtr<void>()), output->GetPtr<void>(),
                      input->GetElementNumber(), GetNcclDataType(inter_data_type_), ncclSum, comm, *stream);
    if (ncclError != ncclSuccess) {
      KLLM_LOG_ERROR << fmt::format("NCCL error: {}\n", ncclGetErrorString(ncclError));
      return Status(RetCode::RET_INFER_FAILED, "NCCL error");
    }
  } else {
    void* src = input->GetPtr<void>();
    void* dst = output->GetPtr<void>();
    CUDA_CHECK(cudaMemcpyAsync(dst, src, input->GetTotalBytes(), cudaMemcpyDeviceToDevice, *stream));
  }
  output->shape = input->shape;
  output->dtype = input->dtype;
  return Status();
}

}  // namespace ksana_llm
