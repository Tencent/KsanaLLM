/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/custom_all_reduce_sum_layer.h"

#include <unistd.h>
#include <limits>

#include "csrc/kernels/nvidia/all_gather/custom_all_gather.h"
#include "csrc/kernels/nvidia/all_reduce/custom_all_reduce.h"
#include "kernels/nvidia/kernel_wrapper.h"

namespace ksana_llm {

using llm_kernels::nvidia::kCustomAllGatherMaxBytes;
using llm_kernels::nvidia::kCustomAllGatherRanks;

size_t CustomAllReduceSumLayer::GetSignalBufferBytes(size_t max_message_bytes, uint32_t world_size,
                                                     size_t max_push_message_bytes) {
  KLLM_CHECK_WITH_INFO(world_size > 0 && world_size <= 8, "Invalid Custom AllReduce world size");
  const size_t push_bytes =
      llm_kernels::nvidia::CustomAllreduce::GetPushWorkspaceBytes(world_size, max_push_message_bytes);
  const size_t overhead = push_bytes + sizeof(llm_kernels::nvidia::Signal) + 16 * world_size;
  const size_t quotient = max_message_bytes / world_size;
  const size_t remainder = max_message_bytes % world_size;
  KLLM_CHECK_WITH_INFO(quotient <= std::numeric_limits<size_t>::max() - overhead - remainder,
                       "Custom AllReduce signal size overflow");
  return overhead + quotient + remainder;
}

bool CustomAllReduceSumLayer::IsPackedInput(const Tensor& input) const {
  if (input.dtype != TYPE_FP16 && input.dtype != TYPE_BF16 && input.dtype != TYPE_FP32) {
    return false;
  }
  const size_t bytes = input.GetTotalBytes();
  return input.GetPtr<void>(false) != nullptr && bytes > 0 && bytes % 16 == 0;
}

bool CustomAllReduceSumLayer::IsValidInput(const Tensor& input) const {
  return input.dtype == inter_data_type_ && IsPackedInput(input) &&
         reinterpret_cast<uintptr_t>(input.GetPtr<void>(false)) % 16 == 0;
}

bool CustomAllReduceSumLayer::SupportsPrivateBuffers() const {
  return max_message_bytes_ > 0 &&
         llm_kernels::nvidia::CustomAllreduce::CanUsePush(world_size_, is_full_nvlink_, 16, max_push_message_bytes_);
}

bool CustomAllReduceSumLayer::CanUse(const Tensor& input, const Tensor* output) const {
  // Legacy pull may overwrite an input before its peers read it. Push supports in-place output.
  return CanUseV2(input) || (IsValidInput(input) && input.GetTotalBytes() <= max_message_bytes_ &&
                             input.GetPtr<void>(false) == exported_input_ &&
                             (output == nullptr || output->GetPtr<void>(false) != input.GetPtr<void>(false)));
}

bool CustomAllReduceSumLayer::CanUseV2(const Tensor& input) const {
  return SupportsPrivateBuffers() && IsValidInput(input) && input.GetTotalBytes() <= max_push_message_bytes_;
}

Status CustomAllReduceSumLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context, int rank) {
  context_ = context;
  rank_ = rank;
  inter_data_type_ = runtime_config.inter_data_type;

  // No need to initialize custom reduce sum when `tp == 1`.
  if (context_->global->GetTensorParallelSize() == 1) {
    return Status();
  }

  size_t parameter_index = 0;
  void* input = std::any_cast<void*>(parameters[parameter_index++]);
  exported_input_ = input;
  void* signal = std::any_cast<void*>(parameters[parameter_index++]);
  size_t signal_sz = std::any_cast<size_t>(parameters[parameter_index++]);
  rank_data_ = std::any_cast<void*>(parameters[parameter_index++]);
  rank_data_sz_ = std::any_cast<size_t>(parameters[parameter_index++]);
  is_group_custom_all_reduce_ = std::any_cast<bool>(parameters[parameter_index++]);
  max_message_bytes_ = std::any_cast<size_t>(parameters[parameter_index++]);
  max_push_message_bytes_ = std::any_cast<size_t>(parameters[parameter_index++]);
  owned_signal_ = signal;
  signal_bytes_ = signal_sz;

  // NOTE(karlluo): For attention data parallelism, we do all reduce as group allreduce: just do allreduce with between
  // some gpus. The root rank is the first rank of the attention data parallel group. For example, if the rank is 0, 1,
  // 2, 3, and the attention data parallel size is 2, the root rank is 0. If the rank is 4, 5, 6, 7, and the attention
  // data parallel size is 2, the root rank is 4. The root rank is used to determine the group of ranks that will
  // perform the all-reduce operation. The root rank is the first rank of the attention data parallel group.
  uint32_t attn_dp_para_size = runtime_config.parallel_basic_config.attn_data_parallel_size;
  if (attn_dp_para_size > 1 && is_group_custom_all_reduce_) {
    uint32_t tp_para_size = context_->global->GetTensorParallelSize();
    uint32_t world_size = tp_para_size / attn_dp_para_size;
    uint32_t attn_dp_group_id = rank_ / world_size;
    world_size_ = world_size;
    if (world_size_ == 1) {
      // NOTE(karlluo): We do not need to do all reduce for attention data parallelism when the world size is 1.
      return Status();
    }
    root_rank_ = attn_dp_group_id * world_size;
  } else {
    world_size_ = context_->global->GetTensorParallelSize();
  }
  KLLM_CHECK_WITH_INFO(world_size_ > 0 && root_rank_ + world_size_ <= 8,
                       "Custom AllReduce group exceeds the Signal pointer array");

  if (signal != nullptr) {
    CUDA_CHECK(cudaMemset(signal, 0x0, signal_sz));
  }
  CUDA_CHECK(cudaMemset(rank_data_, 0x0, rank_data_sz_));

  signals_ = context_->device->ext->GetCustomAllReduceSignals();
  input_handles_ = context_->device->ext->GetCustomAllReduceInputs();

  signals_[rank_] = signal;
  context_->device->ext->GetCustomAllReduceSignalSizes()[rank_] = signal_sz;
  input_handles_[rank_] = input;

  // is full nvlink on each device
  is_full_nvlink_ = context_->device->ext->IsFullNvLink();

  // When using cudaMalloc and reduce operations with P2P enabled, the system may hang. This issue may be a bug in NCCL
  // or CUDA. Resolving it requires switching PyTorch's memory allocator to asynchronous mode. Alternatively, adding a
  // synchronization operation can prevent concurrent execution of malloc and reduce to avoid the hang.
  const char* const torch_alloc_config = std::getenv("PYTORCH_CUDA_ALLOC_CONF");
  const std::string torch_alloc_config_str = torch_alloc_config == nullptr ? "" : std::string(torch_alloc_config);
  need_sync_ = torch_alloc_config_str.find("backend:cudaMallocAsync") == std::string::npos;
  return Status();
}

bool CustomAllReduceSumLayer::CanAllGather(const Tensor& input) const {
  if (!SupportsPrivateBuffers() || world_size_ != kCustomAllGatherRanks || root_rank_ != 0 || !IsPackedInput(input)) {
    return false;
  }
  // AllGather needs world_size_ * bytes in a phase of world_size_ * slot_bytes.
  // GetPushSlotBytes reserves >= kCustomAllGatherMaxBytes per slot, so this per-rank limit fits.
  return input.GetTotalBytes() <= std::min(kCustomAllGatherMaxBytes, max_push_message_bytes_) && signals_ != nullptr &&
         std::all_of(signals_, signals_ + world_size_, [](void* signal) { return signal != nullptr; });
}

void CustomAllReduceSumLayer::InitializeReduceOp() {
  if (is_init_) return;
  const auto& sizes = context_->device->ext->GetCustomAllReduceSignalSizes();
  void** ipc_backup = context_->device->ext->GetCustomAllReduceInputsBackup();
  for (uint32_t rank = root_rank_; rank < root_rank_ + world_size_; ++rank) {
    bound_signals_[rank] = signals_[rank];
    bound_signal_bytes_[rank] = sizes[rank];
    bound_ipc_inputs_[rank] = ipc_backup[rank] != nullptr ? ipc_backup[rank] : input_handles_[rank];
  }
  CustomAllReduceInit(&reduce_op_, rank_data_, rank_data_sz_, rank_, world_size_, is_full_nvlink_, root_rank_,
                      max_push_message_bytes_);
  CustomAllReduceRegisterSignalBuffer(reduce_op_, signals_);
  is_init_ = true;
}

Status CustomAllReduceSumLayer::AllGather(const Tensor& input, Tensor& output, size_t row_bytes) {
  if (!CanAllGather(input)) {
    return Status(RET_INVALID_ARGUMENT, "Custom AllGather requires a prepared TP4 push workspace");
  }
  STATUS_CHECK_RETURN(CheckSignalBuffers(GetSignalBufferBytes(0, world_size_, max_push_message_bytes_)));
  InitializeReduceOp();
  CustomAllGatherRun(reduce_op_, input.dtype, input.GetPtr<void>(), output.GetPtr<void>(), input.GetTotalBytes(),
                     context_->device->ext->GetSmCount(), context_->device->GetPrimaryComputeStream().Get(), row_bytes);
  return Status();
}

Status CustomAllReduceSumLayer::CheckSignalBuffers(size_t required_bytes) const {
  if (context_ == nullptr || signals_ == nullptr || signal_bytes_ == 0) {
    return Status(RET_INVALID_ARGUMENT, "Custom AllReduce signals are not initialized");
  }
  const auto& sizes = context_->device->ext->GetCustomAllReduceSignalSizes();
  if (signals_[rank_] != owned_signal_ || sizes[rank_] != signal_bytes_) {
    return Status(RET_INVALID_ARGUMENT, "Custom AllReduce local Signal binding was replaced");
  }
  for (uint32_t rank = root_rank_; rank < root_rank_ + world_size_; ++rank) {
    if (signals_[rank] == nullptr || sizes[rank] < required_bytes) {
      return Status(RET_INVALID_ARGUMENT, "Custom AllReduce peer Signal capacity is insufficient");
    }
    if (is_init_ && (signals_[rank] != bound_signals_[rank] || sizes[rank] != bound_signal_bytes_[rank])) {
      return Status(RET_INVALID_ARGUMENT, "Custom AllReduce peer Signal binding was replaced");
    }
  }
  return Status();
}

void CustomAllReduceSumLayer::Clear() {
  max_message_bytes_ = 0;
  max_push_message_bytes_ = 0;
  if (reduce_op_ != nullptr) {
    delete static_cast<llm_kernels::nvidia::CustomAllreduce*>(reduce_op_);
    reduce_op_ = nullptr;
    for (uint32_t rank = root_rank_; rank < root_rank_ + world_size_; rank++) {
      if (static_cast<int>(rank) == rank_) {
        continue;
      }
      if (bound_signals_[rank] != nullptr) {
        CUDA_CHECK(cudaIpcCloseMemHandle(bound_signals_[rank]));
      }
      // Shared registries may have changed since this operation bound its imports.
      if (bound_ipc_inputs_[rank] != nullptr) {
        CUDA_CHECK(cudaIpcCloseMemHandle(bound_ipc_inputs_[rank]));
      }
    }
    is_init_ = false;
  }
}

template <typename T>
Status CustomAllReduceSumLayer::ForwardT(const Tensor& input, Tensor& output) {
  cudaStream_t* stream = &context_->device->GetPrimaryComputeStream().Get();
  if (context_->global->GetTensorParallelSize() > 1) {
    const size_t bytes = input.GetTotalBytes();
    if (max_message_bytes_ == 0 || !IsValidInput(input) ||
        bytes > std::max(max_message_bytes_, max_push_message_bytes_)) {
      return Status(RET_INVALID_ARGUMENT, "Custom AllReduce message exceeds its initialized capacity or pack contract");
    }
    const bool use_push = CanUseV2(input);
    STATUS_CHECK_RETURN(
        CheckSignalBuffers(GetSignalBufferBytes(use_push ? 0 : bytes, world_size_, max_push_message_bytes_)));
    void* inp = input.GetPtr<void>();
    void* result = output.GetPtr<void>();
    int data_size = input.GetElementNumber();
    // Initialize reduce_op and signal buffers only once.
    InitializeReduceOp();
    // Restore peer IPC device pointers before registering.
    // When NVLS multicast is supported, init_multicast_communication.cpp overwrites
    // input_handles_[peer] with UC VAS before the first ForwardT. The backup array
    // preserves the imported base addresses. Without multicast, input_handles_ can
    // contain valid request views and must be left unchanged; the backups are then
    // used only to close the original IPC mappings during cleanup.
    void** ipc_backup = context_->device->ext->GetCustomAllReduceInputsBackup();
    for (uint32_t i = 0; i < world_size_; ++i) {
      if (context_->device->ext->IsMulticastSupported() && static_cast<int>(i) != rank_ && ipc_backup[i] != nullptr) {
        input_handles_[i] = ipc_backup[i];
      }
    }
    // Only legacy pull kernels need the peer input table; push reads the local input directly.
    input_handles_[rank_] = inp;
    if (!use_push) {
      CustomAllReduceRegisterBuffer(reduce_op_, input_handles_, *stream);
    }
    CustomAllReduceRun<T>(reduce_op_, inp, result, data_size, *stream);
    // To avoid getting stuck during CustomAllReduce.
    if (need_sync_) {
      CUDA_CHECK(cudaStreamSynchronize(*stream));
    }
  } else {
    void* src = input.GetPtr<void>();
    void* dst = output.GetPtr<void>();
    CUDA_CHECK(cudaMemcpyAsync(dst, src, input.GetTotalBytes(), cudaMemcpyDeviceToDevice, *stream));
  }
  output.shape = input.shape;
  output.dtype = input.dtype;
  return Status();
}

Status CustomAllReduceSumLayer::Forward(const Tensor* input, Tensor* output, const LayerExecContext& exec_ctx) {
  DISPATCH_BY_3_DTYPE(inter_data_type_, ForwardT, *input, *output);
}

}  // namespace ksana_llm
