/* Copyright 2026 Tencent Inc. All rights reserved. */
#include <climits>
#include <limits>
#include <memory>
#include <vector>

#include "device/hygon/graph/graph_executor.h"
#include "kernels/hygon/w8a8_kernel_wrapper.h"
#include "layers/hygon_int8_matmul_layer.h"

namespace ksana_llm {
namespace {

Status QuantizeDcuInt8Input(const Tensor& input, Tensor& quantized, Tensor& scales, int rank, hipStream_t stream) {
  if (input.dtype != TYPE_BF16 || input.shape.size() != 2 || input.shape[1] == 0 ||
      input.shape[0] > std::numeric_limits<int>::max() || input.shape[1] > std::numeric_limits<int>::max() ||
      quantized.dtype != TYPE_INT8 || quantized.shape != input.shape || scales.dtype != TYPE_FP32 ||
      scales.shape != std::vector<size_t>{input.shape[0], 1}) {
    return Status(RetCode::RET_INVALID_ARGUMENT, "Invalid W8A8 quantization buffers or shapes");
  }
  const int rows = input.shape[0], cols = input.shape[1];
  if (rows == 0) return Status();
  const Tensor* buffers[] = {&input, &quantized, &scales};
  for (const auto* buffer : buffers) {
    if (buffer->location != MemoryLocation::LOCATION_DEVICE &&
        buffer->location != MemoryLocation::LOCATION_DEVICE_IPC) {
      return Status(RetCode::RET_INVALID_ARGUMENT, "W8A8 buffer is not on the layer device");
    }
    if (!GraphCaptureContext::IsCapturing()) {
      hipPointerAttribute_t attrs{};
      const hipError_t status = hipPointerGetAttributes(&attrs, buffer->GetPtr<void>());
      if (status != hipSuccess || attrs.device != rank) {
        return Status(RetCode::RET_INVALID_ARGUMENT, "W8A8 buffer is not on the layer device");
      }
    }
  }
  for (int i = 0; i < 3; ++i)
    for (int j = i + 1; j < 3; ++j) {
      const uintptr_t a = reinterpret_cast<uintptr_t>(buffers[i]->GetPtr<void>());
      const uintptr_t b = reinterpret_cast<uintptr_t>(buffers[j]->GetPtr<void>());
      if (a <= b ? b - a < buffers[i]->GetTotalBytes() : a - b < buffers[j]->GetTotalBytes()) {
        return Status(RetCode::RET_INVALID_ARGUMENT, "W8A8 quantization buffers overlap");
      }
    }
  return InvokeAiterPerTokenW8A8Quantize(input.GetPtr<void>(), scales.GetPtr<float>(), quantized.GetPtr<int8_t>(), rows,
                                         cols, stream, rank);
}

}  // namespace

Status DcuInt8MatMulLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                std::shared_ptr<Context> context, int rank) {
  if (parameters.size() != 1 || parameters[0].type() != typeid(DcuInt8MatMulParameters)) {
    return Status(RET_INVALID_ARGUMENT, "W8A8 Dense requires typed parameters");
  }
  STATUS_CHECK_RETURN(BaseLayer::Init(parameters, runtime_config, context, rank));
  params_ = std::any_cast<DcuInt8MatMulParameters>(parameters[0]);
  if (tp_size_ < 1 || !params_.max_tokens || !params_.n || !params_.k || params_.max_tokens > INT_MAX ||
      params_.n > INT_MAX || params_.k > INT_MAX) {
    return Status(RET_INVALID_ARGUMENT, "W8A8 Dense requires positive geometry");
  }
  KLLM_LOG_INFO << "DCU W8A8 Dense backend=hipBLASLt INT8, TP=" << tp_size_ << ", N=" << params_.n
                << ", K=" << params_.k << ", rank=" << rank;
  return Status();
}

size_t DcuInt8MatMulLayer::GetWorkspaceSize() {
  return (params_.max_tokens * params_.k + 255) / 256 * 256 + (params_.max_tokens * sizeof(float) + 255) / 256 * 256 +
         params_.max_tokens * params_.n * sizeof(int32_t);
}

Status DcuInt8MatMulLayer::Forward(const Tensor* input, const Tensor* weight, Tensor* output,
                                   const LayerExecContext& exec_ctx) {
  try {
    if (!input || !weight || !output || input->dtype != TYPE_BF16 || weight->dtype != TYPE_INT8 ||
        output->dtype != TYPE_BF16 || input->shape.size() != 2 || input->shape[1] != params_.k ||
        input->shape[0] > params_.max_tokens || weight->shape != std::vector<size_t>{params_.n, params_.k} ||
        !weight->weight_scales || weight->weight_scales->dtype != TYPE_FP32 ||
        weight->weight_scales->shape != std::vector<size_t>{params_.n, 1}) {
      return Status(RET_INVALID_ARGUMENT, "W8A8 Dense BF16/INT8/FP32 shape or dtype mismatch");
    }
    const size_t m = input->shape[0];
    if (!m) {
      output->shape = {0, params_.n};
      return Status();
    }
    if (!workspace_buffer_ || workspace_buffer_->GetTotalBytes() < GetWorkspaceSize()) {
      return Status(RET_INVALID_ARGUMENT, "W8A8 Dense workspace is too small");
    }
    const Tensor* buffers[] = {input, weight, weight->weight_scales, output, workspace_buffer_.get()};
    for (size_t i = 0; i < std::size(buffers); ++i) {
      const Tensor* t = buffers[i];
      if (t->location != MemoryLocation::LOCATION_DEVICE && t->location != MemoryLocation::LOCATION_DEVICE_IPC) {
        return Status(RET_INVALID_ARGUMENT, "W8A8 Dense buffer is not device memory: buffer=" + std::to_string(i));
      }
      if (!GraphCaptureContext::IsCapturing()) {
        hipPointerAttribute_t attrs{};
        const auto status = hipPointerGetAttributes(&attrs, t->GetPtr<void>());
        if (status == hipSuccess && attrs.device == rank_) continue;
        return Status(RET_INVALID_ARGUMENT, "W8A8 Dense device mismatch: buffer=" + std::to_string(i) + ", device=" +
                                                std::to_string(attrs.device) + ", rank=" + std::to_string(rank_) +
                                                ", error=" + hipGetErrorString(status));
      }
    }
    const size_t scale_offset = (params_.max_tokens * params_.k + 255) / 256 * 256;
    Tensor q(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {m, params_.k}, workspace_buffer_->GetPtr<void>());
    Tensor scales(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {m, 1},
                  workspace_buffer_->GetPtr<uint8_t>() + scale_offset);
    STATUS_CHECK_RETURN(QuantizeDcuInt8Input(*input, q, scales, rank_, GetComputeStream(exec_ctx)));
    output->shape = {m, params_.n};
    void* c_buffer =
        workspace_buffer_->GetPtr<uint8_t>() + scale_offset + (params_.max_tokens * sizeof(float) + 255) / 256 * 256;
    return InvokeHipblasLtW8A8Gemm(context_->device->ext->GetHipblasLtHandle(), q, *weight, scales, *output, c_buffer,
                                   rank_, GetComputeStream(exec_ctx));
  } catch (const std::exception& error) {
    return Status(RET_INFER_FAILED, error.what());
  }
}

}  // namespace ksana_llm
