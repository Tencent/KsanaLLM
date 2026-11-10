/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#include "kernels/hygon/aiter_moe_wrapper.h"

#include <ATen/ATen.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#include <torch/torch.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>

#include "fmt/format.h"
#include "kernels/hygon/aiter_moe_tuned_config.h"
#include "moe_asm.h"
#include "moe_c_activation.h"
#include "moe_c_sum.h"
#include "moe_sorting.h"
#include "topk_gate.h"
#include "utils/logger.h"

#ifndef KSANA_AITER_DIR
#  error "KSANA_AITER_DIR must be provided by the DCU build"
#endif
#ifndef KSANA_AITER_GPU_ARCH
#  error "KSANA_AITER_GPU_ARCH must be provided by the DCU build"
#endif

namespace ksana_llm {
namespace {

constexpr int kUseAiterAsmMoeWeightShuffle = 1;

at::Tensor FromBlob(const void* ptr, at::IntArrayRef sizes, at::ScalarType dtype, int device_rank) {
  auto options = at::TensorOptions().dtype(dtype).device(torch::kCUDA, device_rank);
  return torch::from_blob(const_cast<void*>(ptr), sizes, options);
}

at::Tensor ShuffleFp16Weight(const at::Tensor& weight, int stage) {
  constexpr int64_t kN = 16;
  constexpr int64_t kK = 8;
  constexpr int64_t kInnerK = 32;
  constexpr int64_t kInnerN = 64;
  constexpr int64_t kBlockN = 64;
  const int64_t block_k = stage == 1 ? 128 : 32;
  const int64_t n_dim = weight.size(-2);
  const int64_t k_dim = weight.size(-1);

  return weight
      .view({-1, n_dim / kBlockN, kBlockN / kInnerN, kInnerN / kN, kN, k_dim / block_k, block_k / kInnerK, kInnerK / kK,
             kK})
      .permute({0, 1, 5, 2, 6, 3, 7, 4, 8})
      .contiguous()
      .view(weight.sizes());
}

}  // namespace

bool InitializeAiterAsmEnvironment(std::string* error) {
  // Model initialization calls this before worker threads or graph capture can use AITER.
  static const std::string configure_error = []() {
    const char* override_dir = std::getenv("AITER_ASM_DIR");
    const std::string asm_dir = override_dir != nullptr
                                    ? std::string(override_dir)
                                    : std::string(KSANA_AITER_DIR) + "/aiter_meta/hsa/" + KSANA_AITER_GPU_ARCH + "/";
    std::error_code ec;
    if (!std::filesystem::is_directory(asm_dir, ec)) {
      return fmt::format("AITER ASM directory is not accessible: '{}' ({})", asm_dir, ec.message());
    }
    if (override_dir == nullptr && setenv("AITER_ASM_DIR", asm_dir.c_str(), 0) != 0) {
      return std::string("failed to set AITER_ASM_DIR: ") + std::strerror(errno);
    }
    KLLM_LOG_INFO << "AITER ASM directory: " << asm_dir << (override_dir ? " (explicit override)" : " (build default)");
    return std::string();
  }();
  if (configure_error.empty()) return true;
  if (error != nullptr) *error = configure_error;
  return false;
}

bool ShuffleAiterAsmGptMoeWeightsFp16(void* w1, void* w2, size_t hidden_size, size_t inter_size, size_t expert_num,
                                      int device_rank, hipStream_t stream, std::string* error) {
  try {
    if (w1 == nullptr || w2 == nullptr || hidden_size == 0 || inter_size == 0 || expert_num == 0) {
      if (error) *error = "invalid GPT-MoE weights or dimensions";
      return false;
    }
    // These are the exact W16A16 constraints imposed by AITER's
    // asm_shuffle_weight_b8: stage 1 uses BN=64/BK=128 and stage 2
    // uses BN=64/BK=32.
    if (inter_size % 64 != 0 || hidden_size % 128 != 0) {
      if (error) {
        *error = fmt::format(
            "unsupported fp16 shuffle dimensions: hidden={} (multiple of 128 required), "
            "inter={} (multiple of 64 required)",
            hidden_size, inter_size);
      }
      return false;
    }

    auto torch_stream =
        c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
    c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
    const at::NoGradGuard no_grad;

    {
      at::Tensor expert_w1 = FromBlob(
          w1, {static_cast<int64_t>(expert_num), static_cast<int64_t>(inter_size), static_cast<int64_t>(hidden_size)},
          at::kHalf, device_rank);
      expert_w1.copy_(ShuffleFp16Weight(expert_w1, /*stage=*/1));
    }
    {
      at::Tensor expert_w2 = FromBlob(
          w2, {static_cast<int64_t>(expert_num), static_cast<int64_t>(hidden_size), static_cast<int64_t>(inter_size)},
          at::kHalf, device_rank);
      expert_w2.copy_(ShuffleFp16Weight(expert_w2, /*stage=*/2));
    }

    const hipError_t sync_status = hipStreamSynchronize(stream);
    if (sync_status != hipSuccess) {
      if (error) {
        *error = fmt::format("weight shuffle stream synchronization failed: {}", hipGetErrorString(sync_status));
      }
      return false;
    }
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool InvokeAiterAsmGptMoeFp16(const void* hidden_states, const void* gating_output, const void* w1, const void* w2,
                              void* output, size_t token_num, size_t hidden_size, size_t inter_size, size_t expert_num,
                              size_t topk, bool renormalize, float routed_scaling_factor, int device_rank,
                              hipStream_t stream, std::string* error) {
  try {
    if (token_num == 0) return true;
    if (topk == 0 || topk > expert_num || expert_num == 0 || hidden_size == 0 || inter_size == 0) {
      if (error) *error = "invalid GPT-MoE dimensions";
      return false;
    }
    if (!InitializeAiterAsmEnvironment(error)) return false;

    auto torch_stream =
        c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
    c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
    const auto dev = at::Device(torch::kCUDA, device_rank);
    const auto half_opts = at::TensorOptions().dtype(at::kHalf).device(dev);
    const auto float_opts = at::TensorOptions().dtype(at::kFloat).device(dev);
    const auto int_opts = at::TensorOptions().dtype(at::kInt).device(dev);

    at::Tensor x = FromBlob(hidden_states, {static_cast<int64_t>(token_num), static_cast<int64_t>(hidden_size)},
                            at::kHalf, device_rank);
    at::Tensor logits_half = FromBlob(
        gating_output, {static_cast<int64_t>(token_num), static_cast<int64_t>(expert_num)}, at::kHalf, device_rank);
    at::Tensor expert_w1 = FromBlob(
        w1, {static_cast<int64_t>(expert_num), static_cast<int64_t>(inter_size), static_cast<int64_t>(hidden_size)},
        at::kHalf, device_rank);
    at::Tensor expert_w2 = FromBlob(
        w2, {static_cast<int64_t>(expert_num), static_cast<int64_t>(hidden_size), static_cast<int64_t>(inter_size)},
        at::kHalf, device_rank);
    at::Tensor out =
        FromBlob(output, {static_cast<int64_t>(token_num), static_cast<int64_t>(hidden_size)}, at::kHalf, device_rank);

    at::Tensor logits = logits_half.to(at::kFloat);
    at::Tensor topk_weights = at::empty({static_cast<int64_t>(token_num), static_cast<int64_t>(topk)}, float_opts);
    at::Tensor topk_ids = at::empty({static_cast<int64_t>(token_num), static_cast<int64_t>(topk)}, int_opts);
    at::Tensor token_expert_indices = at::empty_like(topk_ids);
    aiter::native::topk_softmax(topk_weights, topk_ids, token_expert_indices, logits, renormalize);

    const AiterAsmMoeTuningConfig tuning_config =
        GetAiterMoeConfig(token_num, hidden_size, inter_size, expert_num, topk);
    const int64_t asm_sort_block_size = tuning_config.block_size;
    const int64_t routed_token_num = static_cast<int64_t>(token_num * topk);
    const int64_t max_padded =
        routed_token_num + static_cast<int64_t>(expert_num) * asm_sort_block_size - static_cast<int64_t>(topk);
    const int64_t max_blocks = (max_padded + asm_sort_block_size - 1) / asm_sort_block_size;
    at::Tensor sorted_ids = at::empty({max_padded}, int_opts);
    at::Tensor sorted_weights = at::empty({max_padded}, float_opts);
    at::Tensor sorted_experts = at::empty({max_blocks}, int_opts);
    at::Tensor expert_positions = at::empty({static_cast<int64_t>(expert_num * 2)}, int_opts);
    at::Tensor num_valid_ids = at::empty({1}, int_opts);
    std::optional<at::Tensor> no_tensor;
    // Sorting clears its optional output before the first GEMM. GPT2's residual
    // handoff can alias input and output; the final expert sum overwrites every
    // output element, so this path must not clear that buffer while x is live.
    aiter::native::moe_sorting_fwd(topk_ids, topk_weights, sorted_ids, sorted_weights, sorted_experts, expert_positions,
                                   num_valid_ids, no_tensor, static_cast<int>(expert_num),
                                   static_cast<int>(asm_sort_block_size), no_tensor);

    at::Tensor fc1 = at::empty({routed_token_num, static_cast<int64_t>(inter_size)}, half_opts);
    at::Tensor fc2 = at::empty(
        {static_cast<int64_t>(token_num), static_cast<int64_t>(topk), static_cast<int64_t>(hidden_size)}, half_opts);
    asm_fmoe_a8(fc1, x, expert_w1, expert_w1, sorted_ids, topk_weights, sorted_experts, num_valid_ids,
                static_cast<uint32_t>(topk), no_tensor, no_tensor, no_tensor, 20, tuning_config.stage1_solution, 0, 0,
                kUseAiterAsmMoeWeightShuffle);
    at::Tensor activated = at::empty_like(fc1);
    moe_c_activation_gelu_tanh(activated, fc1, 1, 2);
    asm_fmoe_a8(fc2, activated, expert_w2, expert_w2, sorted_ids, topk_weights, sorted_experts, num_valid_ids,
                static_cast<uint32_t>(topk), no_tensor, no_tensor, no_tensor, 21, tuning_config.stage2_solution, 0, 0,
                kUseAiterAsmMoeWeightShuffle);

    moe_c_sum_moe_sum_opt_v2(fc2, out, routed_scaling_factor);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

}  // namespace ksana_llm
