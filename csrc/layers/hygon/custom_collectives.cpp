/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "layers/hygon/custom_collectives.h"

#include <string>
#include <utility>

#include "3rdparty/LLM_kernels/csrc/utils/hygon/env_utils.h"
#include "configure/environment.h"
#include "device/hygon/hip_utils.h"
#include "profiler/profile_event.h"
#include "utils/singleton.h"

namespace ksana_llm {
DcuCustomCollectives::DcuCustomCollectives(size_t max_bytes, size_t max_rows, const RuntimeConfig& runtime_config,
                                           std::shared_ptr<Context> context, int rank)
    : context_(std::move(context)),
      rank_(rank),
      aiter_custom_all_reduce_max_bytes_(max_bytes),
      aiter_custom_all_gather_max_rows_(max_rows) {
  tp_size_ = context_->global->GetTensorParallelSize();
  const auto base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  // Qwen3.5/3.6 checkpoints with a nested text_config are exposed by the
  // parser as qwen3_5_moe_text, while text-only configurations may retain the
  // original qwen3_5_moe type. Both names describe the same GDN/MoE runtime.
  const bool is_qwen_gdn_moe =
      base_cfg != nullptr && (base_cfg->type == "qwen3_5_moe" || base_cfg->type == "qwen3_5_moe_text");
  static const bool disable_custom_ar = llm_kernels::hygon::ReadBoolFromEnv("KSANA_DCU_DISABLE_AITER_CUSTOM_AR");
  static const bool disable_custom_ag = llm_kernels::hygon::ReadBoolFromEnv("KSANA_DCU_DISABLE_AITER_CUSTOM_AG");
  aiter_custom_all_reduce_candidate_ =
      !disable_custom_ar && is_qwen_gdn_moe && runtime_config.inter_data_type == TYPE_BF16 && tp_size_ == 2;
  aiter_custom_all_gather_enabled_ = aiter_custom_all_reduce_candidate_ && !disable_custom_ag;
  if (aiter_custom_all_reduce_candidate_) {
    const size_t meta_bytes = GetAiterCustomAllReduceMetaSize() + 2 * aiter_custom_all_reduce_max_bytes_;
    Stream* stream = &(context_->device->GetMemoryManageStream());
    constexpr size_t kRankDataBytes = 8 * 1024 * 1024;
    tp_custom_all_reduce_rank_tensor_ =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {kRankDataBytes}, nullptr, stream);

    readiness_status_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});
    std::string allocation_error;
    void* meta = nullptr;
    void* registered_input = nullptr;
    const bool meta_allocated = AllocateAiterCustomAllReduceBuffer(&meta, meta_bytes, &allocation_error);
    aiter_custom_all_reduce_meta_.reset(meta);
    const bool input_allocated =
        meta_allocated &&
        AllocateAiterCustomAllReduceBuffer(&registered_input, aiter_custom_all_reduce_max_bytes_, &allocation_error);
    aiter_custom_all_reduce_input_.reset(registered_input);
    if (!input_allocated) {
      aiter_custom_all_reduce_meta_.reset();
      KLLM_LOG_WARNING << fmt::format(
          "Qwen decode AITER custom all-reduce uncached buffer allocation failed; initialization will collectively "
          "fall back to RCCL: {}",
          allocation_error);
    } else {
      Memset(aiter_custom_all_reduce_meta_.get(), 0, meta_bytes);
    }
    Memset(tp_custom_all_reduce_rank_tensor_.GetPtr<void>(), 0, kRankDataBytes);
    context_->device->ext->GetCustomAllReduceSignals()[rank_] = aiter_custom_all_reduce_meta_.get();
    context_->device->ext->GetCustomAllReduceInputs()[rank_] = aiter_custom_all_reduce_input_.get();
    KLLM_LOG_INFO << fmt::format(
        "Qwen decode collective candidate: AITER custom TP2 BF16, max_bytes={}, last_dim_all_gather={}; "
        "initialization deferred until IPC handles are exchanged",
        aiter_custom_all_reduce_max_bytes_, aiter_custom_all_gather_enabled_ ? "enabled" : "RCCL control path");
  } else if (is_qwen_gdn_moe) {
    KLLM_LOG_INFO << "Qwen decode all-reduce backend: RCCL (AITER custom path is not eligible)";
  }
}

DcuCustomCollectives::~DcuCustomCollectives() {
  auto* ext = context_->device->ext;
  if (ext->GetCustomAllReduceSignals()[rank_] == aiter_custom_all_reduce_meta_.get()) {
    ext->GetCustomAllReduceSignals()[rank_] = nullptr;
  }
  if (ext->GetCustomAllReduceInputs()[rank_] == aiter_custom_all_reduce_input_.get()) {
    ext->GetCustomAllReduceInputs()[rank_] = nullptr;
  }
}

bool DcuCustomCollectives::CanReduce(const Tensor& input, bool is_multi_token_forward, bool use_custom) const {
  const size_t bytes = input.GetTotalBytes();
  // AITER's prefill path needs additional scratch capacity. Keep large
  // prefill tensors on RCCL and admit only shapes that fit in half of the
  // registered buffer, matching SGLang's conservative prefill policy.
  const size_t byte_limit =
      is_multi_token_forward ? aiter_custom_all_reduce_max_bytes_ / 2 : aiter_custom_all_reduce_max_bytes_;
  return aiter_custom_all_reduce_candidate_ && use_custom && input.dtype == TYPE_BF16 && bytes != 0 &&
         bytes <= byte_limit && bytes % 16 == 0;
}

bool DcuCustomCollectives::CanGather(const std::vector<Tensor>& input_tensors) const {
  if (!aiter_custom_all_gather_enabled_ || input_tensors.size() < 2 || input_tensors[0].dtype != TYPE_BF16 ||
      input_tensors[0].shape.size() != 2 || input_tensors[0].shape[0] == 0 ||
      input_tensors[0].shape[0] > aiter_custom_all_gather_max_rows_) {
    return false;
  }
  const size_t bytes = input_tensors[0].GetTotalBytes();
  return bytes <= aiter_custom_all_reduce_max_bytes_ && bytes % 16 == 0;
}

bool DcuCustomCollectives::EnsureReady() {
  if (!aiter_custom_all_reduce_candidate_) return false;
  if (aiter_custom_all_reduce_init_attempted_) return aiter_custom_all_reduce_ready_;
  aiter_custom_all_reduce_init_attempted_ = true;

  std::string error;
  void* handle = nullptr;
  const bool local_ok = CreateAiterCustomAllReduce(
      &handle, aiter_custom_all_reduce_meta_.get(), tp_custom_all_reduce_rank_tensor_.GetPtr<void>(),
      tp_custom_all_reduce_rank_tensor_.GetTotalBytes(), aiter_custom_all_reduce_input_.get(),
      context_->device->ext->GetCustomAllReduceSignalIpcHandles(),
      context_->device->ext->GetCustomAllReduceInputIpcHandles(), rank_, static_cast<int>(tp_size_), &error);

  aiter_custom_all_reduce_handle_.reset(handle);

  // Initialization must be an all-rank decision. If a rank cannot attach a
  // peer IPC handle, every rank falls back to RCCL instead of letting one rank
  // enter the custom kernel and deadlock its peer.
  // Allocated before IPC exchange so a local allocation cannot strand a peer here.
  int* device_status = readiness_status_.GetPtr<int>();
  int host_status = local_ok ? 1 : 0;
  hipStream_t stream = context_->device->GetPrimaryComputeStream().Get();
  HIP_CHECK(hipMemcpyAsync(device_status, &host_status, sizeof(int), hipMemcpyHostToDevice, stream));
  const ncclResult_t nccl_status = ncclAllReduce(device_status, device_status, 1, ncclInt32, ncclSum,
                                                 context_->device->ext->GetNCCLParam().nccl_comm, stream);
  if (nccl_status == ncclSuccess) {
    HIP_CHECK(hipMemcpyAsync(&host_status, device_status, sizeof(int), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
  } else {
    host_status = 0;
    if (error.empty()) error = ncclGetErrorString(nccl_status);
  }

  aiter_custom_all_reduce_ready_ = host_status == static_cast<int>(tp_size_);
  if (!aiter_custom_all_reduce_ready_) {
    aiter_custom_all_reduce_handle_.reset();
    KLLM_LOG_WARNING << fmt::format("Qwen decode all-reduce backend: RCCL; AITER initialization failed: {}",
                                    error.empty() ? "peer rank initialization failed" : error);
  } else {
    KLLM_LOG_INFO << fmt::format(
        "Qwen TP collective backend: AITER custom all-reduce, last-dim all-gather={}; "
        "large prefill tensors retain RCCL fallback",
        aiter_custom_all_gather_enabled_ ? "AITER" : "RCCL control path");
  }
  return aiter_custom_all_reduce_ready_;
}

bool DcuCustomCollectives::PrepareGraph() {
  if (tp_size_ <= 1) return true;
  if (!context_->global->IsRunContextDecodeAndDecodeSerially()) return false;
  // Qwen TP2 graphs deliberately capture only the fixed-address AITER
  // collective. RCCL remains the eager fallback, but is not admitted into
  // this graph path until its multi-rank capture ordering is validated.
  return aiter_custom_all_reduce_candidate_ && aiter_custom_all_gather_enabled_ && EnsureReady();
}

Status DcuCustomCollectives::Reduce(const Tensor& input, Tensor& output) {
  PROFILE_EVENT_SCOPE(D2D_CommunicationStaging_AiterCustomAllReduce, "D2D.CommunicationStaging.AiterCustomAllReduce",
                      rank_);
  hipStream_t stream = context_->global->IsRunContextDecodeAndDecodeSerially()
                           ? context_->device->GetPrimaryComputeStream().Get()
                           : context_->device->GetCommStream().Get();
  std::string error;
  if (!InvokeAiterCustomAllReduceBf16(
          aiter_custom_all_reduce_handle_.get(), input.GetPtr<void>(), output.GetPtr<void>(), input.GetElementNumber(),
          aiter_custom_all_reduce_input_.get(), aiter_custom_all_reduce_max_bytes_, stream, &error)) {
    return Status(RetCode::RET_INFER_FAILED, fmt::format("AITER custom all-reduce failed: {}", error));
  }
  output.shape = input.shape;
  output.dtype = input.dtype;
  return Status();
}

Status DcuCustomCollectives::Gather(const Tensor& input, Tensor& output) {
  PROFILE_EVENT_SCOPE(D2D_CommunicationStaging_AiterCustomAllGather, "D2D.CommunicationStaging.AiterCustomAllGather",
                      rank_);
  hipStream_t stream = context_->global->IsRunContextDecodeAndDecodeSerially()
                           ? context_->device->GetPrimaryComputeStream().Get()
                           : context_->device->GetCommStream().Get();
  std::string error;
  if (!InvokeAiterCustomAllGatherLastDimBf16(
          aiter_custom_all_reduce_handle_.get(), input.GetPtr<void>(), output.GetPtr<void>(), input.GetElementNumber(),
          input.shape[1], aiter_custom_all_reduce_input_.get(), aiter_custom_all_reduce_max_bytes_, stream, &error)) {
    return Status(RetCode::RET_INFER_FAILED, fmt::format("AITER custom all-gather failed: {}", error));
  }
  output.shape = {input.shape[0], input.shape[1] * tp_size_};
  output.dtype = input.dtype;
  return Status();
}

}  // namespace ksana_llm
