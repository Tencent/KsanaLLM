/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/bkcl_all_reduce_sum_layer.h"

#include "configure/environment.h"
#include "device/kunlun/bkcl_utils.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/basic_kernel_wrapper.h"
#include "utils/singleton.h"

namespace ksana_llm {

Status BkclAllReduceSumLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                                   std::shared_ptr<Context> context, int rank) {
  BaseLayer::Init(parameters, runtime_config, context, rank);
  const auto config = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  const char* fp32_env = std::getenv("KSANA_GLM_BF16_AR_FP32");
  // BF16 allreduce is the default for MTP and MTP0. FP32 is an explicit numerical control only, and it changes
  // the model's numerics, so a value we do not recognize must not silently turn it on.
  const std::string fp32_value = fp32_env == nullptr ? std::string() : std::string(fp32_env);
  if (!fp32_value.empty() && fp32_value != "0" && fp32_value != "1") {
    KLLM_LOG_WARNING << "KSANA_GLM_BF16_AR_FP32 expects 0 or 1, got \"" << fp32_value << "\"; treating it as off";
  }
  const bool force_fp32 = fp32_value == "1";
  reduce_in_fp32_ = config && config->type == "glm5_next" && inter_data_type_ == TYPE_BF16 && force_fp32;
  if (reduce_in_fp32_) {
    KLLM_LOG_WARNING << "KSANA_GLM_BF16_AR_FP32=1: GLM5 BF16 allreduce runs in FP32 and changes model numerics";
  }
  copy_layer_ = std::make_shared<CopyLayer>();
  copy_layer_->Init({}, runtime_config, context_, rank);
  return Status();
}

Status BkclAllReduceSumLayer::Forward(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                                      const LayerExecContext& exec_ctx, const BKCLSubComm* sub_comm) {
  if (input_tensors.empty() || output_tensors.empty()) {
    return Status(RET_INVALID_ARGUMENT, "BKCL allreduce requires input and output tensors");
  }
  const DataType input_dtype = input_tensors[0].dtype;
  XPUStream stream;
  if (context_->global->IsRunContextDecodeAndDecodeSerially()) {
    stream = context_->device->GetPrimaryComputeStream().Get();
  } else {
    stream = context_->device->GetCommStream().Get();
  }

  // CP's ATTN_TP sub-group reduces over its own communicator and rank count instead of the
  // node-wide TP ones (mirrors NcclAllReduceSumLayer::Forward); a sub-group stays identity-sized
  // (world_size 1, comm nullptr) while CP is disabled.
  BKCLContext_t comm = context_->device->ext->GetBKCLParam().bkcl_comm;
  size_t group_size = context_->global->GetTensorParallelSize();
  if (sub_comm != nullptr) {
    comm = sub_comm->comm;
    group_size = static_cast<size_t>(sub_comm->world_size);
  }

  if (group_size > 1 && comm != nullptr) {
    BKCLDataType dtype = GetBkclDataType(input_dtype);
    size_t count = input_tensors[0].GetElementNumber();

    if (count == 0) {
      // Zero-element reduce (a 1-token request leaves the CP ranks' prefill share empty). There is
      // nothing to sum, and unlike ncclAllReduce -- which accepts count == 0 as a no-op, so the CUDA
      // layers need no such guard -- bkcl_all_reduce rejects it with "invalid argument, count=0".
      //
      // Skipping is only correct while every rank of the sub-group skips together.
      // The counts observed so far are symmetric (all CP ranks see 0 for a 1-token step).
      KLLM_LOG_DEBUG << fmt::format("BKCL allreduce skipped on rank {}: zero-element input (group_size={})", rank_,
                                    group_size);
      output_tensors[0].shape = input_tensors[0].shape;
      output_tensors[0].dtype = input_tensors[0].dtype;
      return Status();
    }

    const void* input = input_tensors[0].GetPtr<void>();
    void* output = output_tensors[0].GetPtr<void>();
    auto* xctx = static_cast<xpytorch::xpu::api::Context*>(context_->device->ext->GetXpuKernelContext(stream));
    if (reduce_in_fp32_) {
      if (reduce_input_fp32_.GetElementNumber() < count) {
        XPU_CHECK(xpu_wait(stream));
        reduce_input_fp32_.ReallocateMemory(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {count});
        reduce_output_fp32_.ReallocateMemory(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {count});
      }
      const int rc = XpuCast<bfloat16, float>(xctx, input_tensors[0].GetPtr<bfloat16>(),
                                              reduce_input_fp32_.GetPtr<float>(), count);
      if (rc != 0) return Status(RET_INFER_FAILED, "BKCL FP32 input cast failed");
      input = reduce_input_fp32_.GetPtr<void>();
      output = reduce_output_fp32_.GetPtr<void>();
      dtype = BKCL_FLOAT;
    }
    BKCLResult_t ret = bkcl_all_reduce(comm, input, output, count, dtype, BKCL_ADD, stream);
    if (ret != BKCL_SUCCESS) {
      KLLM_LOG_ERROR << fmt::format("BKCL allreduce error: {}", GetBKCLErrorString(ret));
      return Status(RetCode::RET_INFER_FAILED, "BKCL allreduce error");
    }
    if (reduce_in_fp32_) {
      const int rc = XpuCast<float, bfloat16>(xctx, reduce_output_fp32_.GetPtr<float>(),
                                              output_tensors[0].GetPtr<bfloat16>(), count);
      if (rc != 0) return Status(RET_INFER_FAILED, "BKCL FP32 output cast failed");
    }
  } else {
    STATUS_CHECK_RETURN(copy_layer_->Forward(&input_tensors[0], &output_tensors[0]));
  }
  output_tensors[0].shape = input_tensors[0].shape;
  output_tensors[0].dtype = input_tensors[0].dtype;
  return Status();
}

}  // namespace ksana_llm
