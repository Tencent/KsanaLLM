/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <cstdint>
#include <random>

#include "samplers/topk/topk_sampling.h"
#include "utils/logger.h"

#ifdef ENABLE_CUDA
#  include "3rdparty/LLM_kernels/csrc/kernels/nvidia/samplers/sampling_topk_kernels.h"
#elif defined(ENABLE_DCU)
#  include "kernels/hygon/kernel_wrapper.h"
#elif defined(ENABLE_KUNLUN)
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#endif

#include "kernels/argmax.h"

namespace ksana_llm {

TopkSampling::TopkSampling(size_t max_batch_size, size_t max_vocab_size, RandState* device_curandstates)
    : BaseSampling(max_batch_size, max_vocab_size) {
#ifdef ENABLE_CUDA
  float* logits = nullptr;
  CUDA_CHECK_LAST_ERROR(tensorrt_llm::kernels::invoke_batch_topk_sampling(
      nullptr, workspace_size_, logits, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1024, nullptr, 0,
      nullptr, static_cast<int>(max_vocab_size), nullptr, nullptr, nullptr, static_cast<int>(max_batch_size), 0,
      nullptr, false, false));

  KLLM_LOG_DEBUG << "TopkSampling workspace_size_ " << workspace_size_;

  Malloc(&workspace_, workspace_size_ + sizeof(uint64_t) * max_batch_size);
  std::random_device rd;
  std::mt19937_64 gen(rd());
  std::uniform_int_distribution<uint64_t> dis;
  std::vector<uint64_t> host_random_seeds(max_batch_size);
  for (auto& i : host_random_seeds) i = dis(gen);
  Memcpy(workspace_ + workspace_size_, host_random_seeds.data(), sizeof(uint64_t) * max_batch_size,
         MEMCPY_HOST_TO_DEVICE);

  CUDA_CHECK_LAST_ERROR(tensorrt_llm::kernels::InvokeCurandBatchInitialize(
      device_curandstates, nullptr, max_batch_size, static_cast<uint64_t*>(workspace_ + workspace_size_), 0));
#elif defined(ENABLE_DCU)
  workspace_size_ = GetArgMaxWorkspaceSize(static_cast<int32_t>(max_batch_size));
  if (workspace_size_ > 0) Malloc(&workspace_, workspace_size_);
#elif defined(ENABLE_ACL)
  // TODO(karlluo): support topk > 1 and toppp
  int32_t rank;
  GetDevice(&rank);
  atb_executor_.Init(rank, max_batch_size);
  atb_executors_ptr_ = &atb_executor_;
#elif defined(ENABLE_KUNLUN)
  // Two float[batch, vocab] buffers for probs/renorm_probs, plus bool[batch] sampling validity flags.
  workspace_size_ = 2 * sizeof(float) * max_batch_size * max_vocab_size + sizeof(bool) * max_batch_size;
  Malloc(&workspace_, workspace_size_);
  std::random_device rd;
  std::mt19937_64 gen(rd());
  philox_seed_ = gen();
#endif
}

TopkSampling::~TopkSampling() {
  if (workspace_size_ > 0) {
    Free(workspace_);
  }
}

#ifdef ENABLE_DCU
Status TopkSampling::RunGreedyBf16(const void* logits, uint32_t* output_token,
                                   SamplingDeviceParameter sampling_device_parameter, Stream& stream) {
  return ArgMax(reinterpret_cast<const hip_bfloat16*>(logits), sampling_device_parameter.bs,
                sampling_device_parameter.vocab_size_padded, output_token, stream, nullptr, workspace_);
}
#endif

Status TopkSampling::RunSampling(float* logits, uint32_t* output_token, const SamplingConfig* sampling_config,
                                 SamplingDeviceParameter sampling_device_parameter, Stream& stream) {
#ifdef ENABLE_DCU
  if (sampling_device_parameter.logits_dtype == TYPE_BF16) {
    return ArgMax(reinterpret_cast<const hip_bfloat16*>(logits), sampling_device_parameter.bs,
                  sampling_device_parameter.vocab_size_padded, output_token, stream, nullptr, workspace_);
  }
  return InvokeGreedySampling(logits, output_token, sampling_device_parameter.bs,
                              sampling_device_parameter.vocab_size_padded, sampling_device_parameter.device_topKs,
                              sampling_device_parameter.device_topPs, sampling_device_parameter.device_temperatures,
                              stream, workspace_);
#else
  if (sampling_device_parameter.device_topKs == nullptr) {
#  ifdef ENABLE_CUDA
    ArgMax(logits, sampling_device_parameter.bs, sampling_device_parameter.vocab_size_padded, output_token, stream);
#  elif defined(ENABLE_ACL)
    ArgMax(logits, sampling_device_parameter.bs, sampling_device_parameter.vocab_size_padded, output_token, stream,
           nullptr, atb_executors_ptr_);
#  elif defined(ENABLE_KUNLUN)
    return ArgMax(logits, sampling_device_parameter.bs, sampling_device_parameter.vocab_size_padded, output_token,
                  stream, sampling_device_parameter.device_ctx);
#  else
    ArgMax(logits, sampling_device_parameter.bs, sampling_device_parameter.vocab_size_padded, output_token, stream);
#  endif
  } else {
#  ifdef ENABLE_CUDA
    CUDA_CHECK_LAST_ERROR(tensorrt_llm::kernels::invoke_batch_topk_sampling(
        workspace_, workspace_size_, logits, sampling_device_parameter.device_output_tokens_ptrs, nullptr, nullptr,
        nullptr, nullptr, nullptr, sampling_device_parameter.device_curandstates, sampling_device_parameter.max_topK,
        sampling_device_parameter.device_topKs, 1.0, sampling_device_parameter.device_topPs,
        static_cast<int>(sampling_device_parameter.vocab_size_padded), nullptr, nullptr, stream.Get(),
        static_cast<int>(sampling_device_parameter.bs), 0, nullptr, false, sampling_device_parameter.logits_softmax));
#  elif defined(ENABLE_KUNLUN)
    float* probs = static_cast<float*>(workspace_);
    float* renorm_probs = probs + max_batch_size_ * max_vocab_size_;
    bool* valid = reinterpret_cast<bool*>(renorm_probs + max_batch_size_ * max_vocab_size_);
    const int bs = sampling_device_parameter.bs;
    const int vocab_size = sampling_device_parameter.vocab_size_padded;
    if (!sampling_device_parameter.logits_softmax) {
      auto* ctx = static_cast<xpytorch::xpu::api::Context*>(sampling_device_parameter.device_ctx);
      const int ret = XpuSoftmax<float>(ctx, logits, probs, {bs, vocab_size}, /*axis=*/1);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, fmt::format("XpuSoftmax failed ret={}", ret));
    } else {
      probs = logits;
    }
    auto* ctx = static_cast<xdnn::Context*>(sampling_device_parameter.device_xdnn_ctx);
    const int ret = XpuBatchTopkSampling(ctx, probs, renorm_probs, output_token, valid, bs, vocab_size,
                                         sampling_device_parameter.max_topK, sampling_device_parameter.device_topKs,
                                         sampling_device_parameter.device_topPs, philox_seed_, philox_offset_);
    // Follow XSGLANG's top_k_top_p_sampling_from_probs in sgl-kernel/csrc/flashinfer/sampling.cc,
    // which reserves Philox offsets via gen->philox_cuda_state(32 * batch_size) for the same infer_ops API.
    philox_offset_ += 32 * static_cast<uint64_t>(bs);
    if (ret != 0) return Status(RET_RUNTIME_FAILED, fmt::format("XpuBatchTopkSampling failed ret={}", ret));
#  else
    KLLM_THROW("Not support topk > 1 in Ascend NPU.");
#  endif
  }

  return Status();
#endif
}

}  // namespace ksana_llm
