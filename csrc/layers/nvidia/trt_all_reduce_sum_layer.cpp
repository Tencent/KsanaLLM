/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/trt_all_reduce_sum_layer.h"

#include <algorithm>

#include "kernels/nvidia/basic_kernel_wrapper.h"

namespace ksana_llm {

Status TrtAllReduceSumLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                  std::shared_ptr<Context> context, int rank) {
  context_ = context;
  rank_ = rank;
  inter_data_type_ = runtime_config.inter_data_type;

  // No need to initialize custom reduce sum when `tp == 1`.
  if (context_->global->GetTensorParallelSize() == 1) {
    return Status();
  }

  int parameter_index = 0;
  const size_t max_buffer_size = std::any_cast<const size_t>(parameters[parameter_index++]);

  // For DeepSeek-V3, roughly 28MB of extra memory is allocated
  AllocTrtAllReduceWorkspace(rank_, max_buffer_size, context_->device->ext->GetTrtAllReduceBuffers(),
                             context_->device->ext->GetTrtAllReduceFlags(),
                             context_->device->ext->GetTrtAllReduceWorkspaces(),
                             context_->device->GetPrimaryComputeStream().Get());

  // When using cudaMalloc and reduce operations with P2P enabled, the system may hang. This issue may be a bug in NCCL
  // or CUDA. Resolving it requires switching PyTorch's memory allocator to asynchronous mode. Alternatively, adding a
  // synchronization operation can prevent concurrent execution of malloc and reduce to avoid the hang.
  const char* const torch_alloc_config = std::getenv("PYTORCH_CUDA_ALLOC_CONF");
  const std::string torch_alloc_config_str = torch_alloc_config == nullptr ? "" : std::string(torch_alloc_config);
  need_sync_ = torch_alloc_config_str.find("backend:cudaMallocAsync") == std::string::npos;
  return Status();
}

void TrtAllReduceSumLayer::Clear() {
  if (is_init_) {
    FreeTrtAllReduceWorkspace(rank_, context_->device->ext->GetTrtAllReduceBuffers(),
                              context_->device->ext->GetTrtAllReduceFlags(),
                              context_->device->ext->GetTrtAllReduceWorkspaces());
    is_init_ = false;
  }
}

bool TrtAllReduceSumLayer::PeersReady() const {
  if (context_ == nullptr || context_->device == nullptr || context_->device->ext == nullptr) {
    return false;
  }
  const auto& ext = context_->device->ext;
  const auto& workspaces = ext->GetTrtAllReduceWorkspaces();
  const auto& flags = ext->GetTrtAllReduceFlags();
  const auto& buffers = ext->GetTrtAllReduceBuffers();
  // Every rank needs all three of its workspace pieces: the pointer table, the flag cell and the three
  // communication buffers (data / non-lamport flag / lamport triple buffer).
  if (workspaces.empty() || flags.size() != workspaces.size() || buffers.size() != 3 * workspaces.size()) {
    return false;
  }
  const auto non_null = [](void* pointer) { return pointer != nullptr; };
  return std::all_of(workspaces.begin(), workspaces.end(), non_null) &&
         std::all_of(flags.begin(), flags.end(), non_null) && std::all_of(buffers.begin(), buffers.end(), non_null);
}

bool TrtAllReduceSumLayer::CanReduceOnStream(const Tensor& tensor) const {
  // ForwardOnStream dispatches on this layer's inter dtype, so a tensor of any other type would be
  // reinterpreted (a silently wrong sum).
  if (tensor.dtype != inter_data_type_) {
    return false;
  }
  // trtllm_all_reduce asserts params.size % params.hidden_dim == 0 and
  // params.hidden_dim % kElemsPerAccess<T> == 0: a 2D tile whose ROW width is a 16-byte multiple.
  // The element count alone does not imply that (bf16 [2, 12] has 24 elements, 24 % 8 == 0, yet
  // 12 % 8 != 0 is rejected by the kernel).
  if (tensor.shape.size() != 2 || tensor.shape[0] == 0 || tensor.shape[1] == 0) {
    return false;
  }
  const size_t dtype_size = tensor.GetDTypeSize();
  if (dtype_size == 0) {
    return false;
  }
  return tensor.shape[1] % (16 / dtype_size) == 0;
}

template <typename T>
Status TrtAllReduceSumLayer::ForwardTOnStream(const Tensor& input, Tensor& output, cudaStream_t stream) {
  if (context_->global->GetTensorParallelSize() > 1) {
    void* inp = input.GetPtr<void>();
    void* result = output.GetPtr<void>();
    // Initialize the workspace on the first forward
    {
      std::lock_guard<std::mutex> lock(init_mutex_);
      if (!is_init_) {
        InitTrtAllReduceWorkspace(rank_, context_->device->ext->GetTrtAllReduceBuffers(),
                                  context_->device->ext->GetTrtAllReduceFlags(),
                                  context_->device->ext->GetTrtAllReduceWorkspaces(), stream);
        is_init_ = true;
      }
    }
    const size_t token_num = input.shape[0];
    const size_t hidden_dim = input.shape[1];
    RunTrtAllReduce<T>(inp, rank_, token_num, hidden_dim, context_->device->ext->GetTrtAllReduceWorkspaces(), result,
                       stream);
    // To avoid getting stuck during TrtAllReduce.
    if (need_sync_) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
  } else {
    void* src = input.GetPtr<void>();
    void* dst = output.GetPtr<void>();
    CUDA_CHECK(cudaMemcpyAsync(dst, src, input.GetTotalBytes(), cudaMemcpyDeviceToDevice, stream));
  }
  output.shape = input.shape;
  output.dtype = input.dtype;
  return Status();
}

template <typename T>
Status TrtAllReduceSumLayer::ForwardT(const Tensor& input, Tensor& output) {
  cudaStream_t* stream;
  if (context_->global->IsRunContextDecodeAndDecodeSerially()) {
    stream = &(context_->device->GetPrimaryComputeStream().Get());
  } else {
    stream = &(context_->device->GetCommStream().Get());
  }
  return ForwardTOnStream<T>(input, output, *stream);
}

Status TrtAllReduceSumLayer::Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *input, *output);
}

Status TrtAllReduceSumLayer::ForwardOnStream(const Tensor* input, Tensor* output, cudaStream_t stream) {
  if (context_->global->GetTensorParallelSize() > 1) {
    KLLM_CHECK_WITH_INFO(
        CanReduceOnStream(*input),
        "TrtAllReduceSumLayer::ForwardOnStream requires a compatible 2D tensor with matching dtype and 16-byte "
        "alignment");
  }
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardTOnStream, *input, *output, stream);
}

}  // namespace ksana_llm
