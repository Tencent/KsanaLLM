/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "models/communicator/sp_communicator.h"

#ifdef ENABLE_KUNLUN
#  include <algorithm>
#  include <cstdint>

#  include "device/kunlun/bkcl_utils.h"
#  include "device/kunlun/kunlun_device_context_impl.h"
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#  include "kernels/permute.h"
#  include "utils/logger.h"
#  include "utils/memory_utils.h"
#  include "utils/status.h"

namespace ksana_llm {
namespace {

Status SdkStatus(int ret, const char* call) {
  return ret == 0 ? Status() : Status(RET_RUNTIME_FAILED, fmt::format("{} failed: {}", call, ret));
}

void CheckCollectiveBuffers(const Tensor& full, const Tensor& local, size_t rows, size_t shard_rows) {
  KLLM_CHECK_WITH_INFO(full.shape.size() == 2 && local.shape.size() == 2,
                       "SP collective buffers must be two-dimensional");
  KLLM_CHECK_WITH_INFO(local.shape[0] == shard_rows && local.shape[1] == full.shape[1],
                       "SP local buffer shape mismatch");
  KLLM_CHECK_WITH_INFO(full.shape[0] >= rows, "SP full buffer shape mismatch");
  KLLM_CHECK_WITH_INFO(local.dtype == full.dtype, "SP collective buffer dtype mismatch");
}

}  // namespace

SpCommunicator::SpCommunicator(const RuntimeConfig& cfg, const MhcConfig& mhc, std::shared_ptr<Context> context,
                               size_t min_tokens, bool require_shift_mhc)
    : SpCommunicator(cfg, mhc, context, min_tokens, require_shift_mhc, /*allow_pcp=*/false) {}

SpCommunicator::SpCommunicator(const RuntimeConfig& cfg, const MhcConfig& mhc, std::shared_ptr<Context> context,
                               size_t min_tokens, bool require_shift_mhc, bool allow_pcp)
    : context_(context),
      dtype_(cfg.inter_data_type),
      tp_size_(cfg.parallel_basic_config.tensor_parallel_size),
      rank_(context->device->ext->GetBKCLParam().rank),
      min_tokens_(min_tokens) {
  const auto& parallel = cfg.parallel_basic_config;
  // The production BKCL communicator is node-local. SP requires it to cover the complete TP group;
  // a TP layout spanning multiple node communicators must not use these collectives.
  const auto& bkcl = context_->device->ext->GetBKCLParam();
  enabled_ = tp_size_ > 1 && static_cast<size_t>(bkcl.world_size) == tp_size_ &&
             parallel.attn_data_parallel_size == 1 &&
             (parallel.attn_cp_size == 1 || (allow_pcp && parallel.IsPcpTp4Topology())) &&
             !cfg.enable_full_shared_expert && dtype_ == TYPE_BF16 && (!require_shift_mhc || mhc.hc_use_shift);
  if (!enabled_) return;
  KLLM_CHECK_WITH_INFO(rank_ < tp_size_, "SP TP rank is outside the communicator");
  copy_layer_ = std::make_unique<CopyLayer>();
  KLLM_CHECK(copy_layer_->Init({}, cfg, context_, context_->device->GetDeviceId()).OK());
  KLLM_LOG_INFO << fmt::format("SP enabled: TP{}, min_tokens={}", tp_size_, min_tokens_);
}

SpCommunicator::~SpCommunicator() = default;

Status SpCommunicator::Reserve(size_t max_tokens, size_t max_residual_width, size_t max_hidden_width) {
  if (!enabled_) return Status();
  if (max_tokens % tp_size_ != 0) {
    return Status(RET_INVALID_ARGUMENT, "SP max_tokens must be divisible by TP");
  }
  const size_t max_shard_rows = max_tokens / tp_size_;
  const size_t local_bytes = max_shard_rows * max_hidden_width * GetTypeSize(dtype_);
  // Scratch holds either an overlapping gather's local send or both projection packets.
  const size_t scratch_bytes =
      std::max(max_shard_rows * max_residual_width * GetTypeSize(dtype_), local_bytes * (tp_size_ + 1));
  max_rows_ = max_tokens;
  input_buffer_ = Tensor(LOCATION_DEVICE, dtype_, {max_shard_rows, max_residual_width});
  scratch_buffer_ = Tensor(LOCATION_DEVICE, TYPE_UINT8, {scratch_bytes});
  // Local hidden is consumed before packing or staging pre coefficients; reuse its storage.
  output_buffer_ = Tensor(LOCATION_DEVICE, dtype_, {max_shard_rows, max_hidden_width}, scratch_buffer_.GetPtr<void>());
  return Status();
}

bool SpCommunicator::Active(size_t rows, bool graph_capturing) {
  if (!enabled_ || active_ || graph_capturing || rows < min_tokens_ || rows > max_rows_) return false;
  rows_ = rows;
  shard_rows_ = DivRoundUp(rows_, tp_size_);
  const size_t offset = RowOffset();
  valid_rows_ = offset < rows_ ? std::min(shard_rows_, rows_ - offset) : 0;
  active_ = true;
  return true;
}

Tensor SpCommunicator::InputBuffer(size_t width) const { return input_buffer_.GetView({shard_rows_, width}); }

Tensor SpCommunicator::OutputBuffer(size_t width) const { return output_buffer_.GetView({shard_rows_, width}); }

Status SpCommunicator::ScatterToLocal(const Tensor& full, Tensor& local) {
  KLLM_CHECK_WITH_INFO(active_, "SP collective called without an active shard layout");
  CheckCollectiveBuffers(full, local, rows_, shard_rows_);
  const size_t width = full.shape[1];
  Tensor src = full.GetView({shard_rows_, width}, RowOffset() * width);
  return copy_layer_->Forward(&src, &local);
}

Status SpCommunicator::AllGather(const Tensor& local, Tensor& full) {
  KLLM_CHECK_WITH_INFO(active_, "SP collective called without an active shard layout");
  CheckCollectiveBuffers(full, local, rows_, shard_rows_);
  const size_t send_bytes = local.GetTotalBytes();
  const auto send_addr = reinterpret_cast<uintptr_t>(local.GetPtr<void>());
  const auto recv_addr = reinterpret_cast<uintptr_t>(full.GetPtr<void>());
  const void* send = local.GetPtr<void>();
  // mHC pre views share storage. Preserve only the local send before gathering into full.
  if (send_addr < recv_addr + send_bytes * tp_size_ && recv_addr < send_addr + send_bytes) {
    Tensor staged(LOCATION_DEVICE, local.dtype, local.shape, scratch_buffer_.GetPtr<void>());
    STATUS_CHECK_RETURN(copy_layer_->Forward(&local, &staged));
    send = staged.GetPtr<void>();
  }
  auto& stream = context_->device->GetPrimaryComputeStream();
  return SdkStatus(bkcl_all_gather(context_->device->ext->GetBKCLParam().bkcl_comm, send, local.GetElementNumber(),
                                   full.GetPtr<void>(), GetBkclDataType(local.dtype), stream.Get()),
                   "bkcl_all_gather");
}

Status SpCommunicator::ReduceScatter(const Tensor& full, Tensor& local) {
  KLLM_CHECK_WITH_INFO(active_, "SP collective called without an active shard layout");
  CheckCollectiveBuffers(full, local, rows_, shard_rows_);
  auto& stream = context_->device->GetPrimaryComputeStream();
  return SdkStatus(
      bkcl_reduce_scatter(context_->device->ext->GetBKCLParam().bkcl_comm, full.GetPtr<void>(), local.GetPtr<void>(),
                          local.GetElementNumber(), GetBkclDataType(local.dtype), BKCL_ADD, stream.Get()),
      "bkcl_reduce_scatter");
}

Status SpCommunicator::AllToAllColumns(const Tensor& columns, Tensor& local, Tensor& workspace) {
  KLLM_CHECK_WITH_INFO(active_, "SP column exchange called without an active shard layout");
  KLLM_CHECK_WITH_INFO(columns.shape.size() == 2 && columns.shape[0] == rows_ && columns.shape[1] > 0,
                       "SP column exchange input must contain all token rows");
  const size_t slice_width = columns.shape[1];
  KLLM_CHECK_WITH_INFO(
      local.shape == std::vector<size_t>({shard_rows_, slice_width * tp_size_}) && workspace.shape == local.shape,
      "SP column exchange output/workspace shape mismatch");

  // The caller reserves max_step_token rows, a TP multiple, so the padded send
  // (shard_rows_ * tp_size_) fits even on uneven steps. Gates ignore trailing padding.
  auto& stream = context_->device->GetPrimaryComputeStream();
  STATUS_CHECK_RETURN(SdkStatus(bkcl_all_to_all(context_->device->ext->GetBKCLParam().bkcl_comm, columns.GetPtr<void>(),
                                                shard_rows_ * slice_width, workspace.GetPtr<void>(),
                                                GetBkclDataType(columns.dtype), stream.Get()),
                                "bkcl_all_to_all"));

  // Convert [source_rank, local_row, column] to token-major gate input.
  Tensor received = workspace.GetView({tp_size_, shard_rows_, slice_width});
  Tensor output = local.GetView({shard_rows_, tp_size_, slice_width});
  return Permute(received, output, {1, 0, 2}, stream, context_->device->ext->GetXdnnContext(stream.Get()));
}

Status SpCommunicator::GatherInputs(const std::vector<Tensor*>& inputs) {
  KLLM_CHECK_WITH_INFO(active_, "SP collective called without an active shard layout");
  if (inputs.empty()) return Status(RET_INVALID_ARGUMENT, "SP input fields must not be empty");

  size_t row_bytes = 0;
  for (const auto* input : inputs) {
    // Callers pass either a full-row view (Rows()) or a valid-row view; the documented contract is a
    // Rows()-row reservation, so the logical row count only has to cover this rank's valid rows.
    KLLM_CHECK_WITH_INFO(input != nullptr && input->shape.size() == 2 && input->shape[0] >= valid_rows_,
                         "SP input field must contain this rank's valid rows");
    row_bytes += input->shape[1] * input->GetDTypeSize();
  }
  if (row_bytes > output_buffer_.shape[1] * GetTypeSize(dtype_)) {
    return Status(RET_INVALID_ARGUMENT, "SP packed input row exceeds reserved capacity");
  }

  const size_t send_bytes = shard_rows_ * row_bytes;
  auto& stream = context_->device->GetPrimaryComputeStream();
  auto* kernel_ctx =
      static_cast<xpytorch::xpu::api::Context*>(context_->device->ext->GetXpuKernelContext(stream.Get()));
  auto* send = scratch_buffer_.GetPtr<uint8_t>();
  auto* recv = send + send_bytes;

  // Pack fields into token rows, preserving each field's dtype bit pattern.
  auto* packet = send;
  for (const auto* input : inputs) {
    const size_t bytes = input->shape[1] * input->GetDTypeSize();
    STATUS_CHECK_RETURN(SdkStatus(
        XpuCopy2d<uint8_t>(kernel_ctx, input->GetPtr<uint8_t>(), packet, shard_rows_, bytes, row_bytes, bytes),
        "XpuCopy2d pack"));
    packet += bytes;
  }

  STATUS_CHECK_RETURN(SdkStatus(bkcl_all_gather(context_->device->ext->GetBKCLParam().bkcl_comm, send, send_bytes, recv,
                                                BKCL_UINT8, stream.Get()),
                                "bkcl_all_gather"));

  // Restore only real token rows into the caller's field buffers.
  packet = recv;
  for (auto* input : inputs) {
    const size_t bytes = input->shape[1] * input->GetDTypeSize();
    STATUS_CHECK_RETURN(
        SdkStatus(XpuCopy2d<uint8_t>(kernel_ctx, packet, input->GetPtr<uint8_t>(), rows_, row_bytes, bytes, bytes),
                  "XpuCopy2d unpack"));
    input->shape[0] = rows_;
    packet += bytes;
  }
  return Status();
}

}  // namespace ksana_llm

#endif
