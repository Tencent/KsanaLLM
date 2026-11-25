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
#include "kernels/hygon/kernel_wrapper.h"
#include "moe_asm.h"
#include "moe_c_activation.h"
#include "moe_c_sum.h"
#include "moe_sorting.h"
#include "topk_gate.h"
#include "utils/logger.h"

#ifndef KSANA_AITER_ASM_DIR
#  error "KSANA_AITER_ASM_DIR must be provided by the DCU build"
#endif

namespace ksana_llm {
namespace {

constexpr int kUseAiterAsmMoeWeightShuffle = 1;
constexpr int kUseCanonicalAiterAsmMoeWeights = 0;
constexpr int kAiterAsmOutputBf16 = 1;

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
    const std::string asm_dir = KSANA_AITER_ASM_DIR;
    std::error_code ec;
    if (!std::filesystem::is_directory(asm_dir, ec)) {
      return fmt::format("AITER ASM directory is not accessible: '{}' ({})", asm_dir, ec.message());
    }
    // AITER's precompiled MoE loader reads this environment variable directly.
    // Supply the installed package path internally rather than accepting an override.
    if (setenv("AITER_ASM_DIR", asm_dir.c_str(), 1) != 0) {
      return std::string("failed to set AITER_ASM_DIR: ") + std::strerror(errno);
    }
    KLLM_LOG_INFO << "AITER ASM directory: " << asm_dir;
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

bool InvokeAiterAsmQwenW8A8Stage(at::Tensor& output, at::Tensor& input, at::Tensor& weight, at::Tensor& input_scale,
                                 at::Tensor& weight_scale, at::Tensor& sorted_ids, at::Tensor& routing_weights,
                                 at::Tensor& sorted_experts, at::Tensor& num_valid, int stage, int device_rank,
                                 int solution, int block_size, int expert_num, int topk, hipStream_t stream,
                                 std::string* error) {
  try {
    TORCH_CHECK(stage == 0 || stage == 1, "Qwen ASM stage must be 0 or 1");
    TORCH_CHECK(solution != 23002, "Qwen W8A8 ASM solution 23002 is disabled due to incorrect output");
    TORCH_CHECK(device_rank >= 0, "Qwen ASM device rank must be nonnegative");
    for (const auto* t : {&output, &input, &weight, &input_scale, &weight_scale, &sorted_ids, &routing_weights,
                          &sorted_experts, &num_valid}) {
      TORCH_CHECK(t->defined() && t->is_cuda() && t->get_device() == device_rank && t->is_contiguous(),
                  "Qwen ASM tensors must be contiguous and on the requested device");
    }
    TORCH_CHECK(
        input.scalar_type() == at::kChar && weight.scalar_type() == at::kChar && output.scalar_type() == at::kBFloat16,
        "Qwen ASM requires INT8 input/weight and BF16 output");
    TORCH_CHECK(input_scale.scalar_type() == at::kFloat && weight_scale.scalar_type() == at::kFloat &&
                    routing_weights.scalar_type() == at::kFloat,
                "Qwen ASM scales/routing must be FP32");
    TORCH_CHECK(sorted_ids.scalar_type() == at::kInt && sorted_experts.scalar_type() == at::kInt &&
                    num_valid.scalar_type() == at::kInt,
                "Qwen ASM sorting metadata must be INT32");
    TORCH_CHECK(expert_num > 0 && topk > 0 && topk <= expert_num, "Qwen ASM expert/top-k dimensions are invalid");
    TORCH_CHECK(routing_weights.dim() == 2 && routing_weights.size(1) == topk,
                "Qwen ASM routing shape does not match top-k");
    const int64_t tokens = routing_weights.size(0);
    TORCH_CHECK(tokens < (1 << 24), "Qwen ASM token count exceeds packed-ID encoding");
    TORCH_CHECK(block_size > 0, "Qwen ASM sorting block size must be positive");
    const int64_t rows = stage == 0 ? tokens : tokens * topk;
    TORCH_CHECK(weight.dim() == 3, "Qwen ASM weight must have three dimensions");
    const int64_t intermediate = stage == 0 ? weight.size(1) / 2 : weight.size(2);
    TORCH_CHECK(intermediate > 0, "Qwen W8A8 ASM requires positive local intermediate size");
    const int64_t n = stage == 0 ? intermediate * 2 : 2048;
    const int64_t k = stage == 0 ? 2048 : intermediate;
    TORCH_CHECK(input.sizes() == at::IntArrayRef({rows, k}) && output.sizes() == at::IntArrayRef({tokens * topk, n}) &&
                    weight.sizes() == at::IntArrayRef({expert_num, n, k}),
                "Qwen ASM matrix shape mismatch");
    TORCH_CHECK(input_scale.sizes() == at::IntArrayRef({rows, 1}) &&
                    weight_scale.sizes() == at::IntArrayRef({expert_num, n, 1}),
                "Qwen ASM scale shape mismatch");
    TORCH_CHECK(sorted_ids.dim() == 1 && sorted_experts.dim() == 1 && num_valid.sizes() == at::IntArrayRef({1}),
                "Qwen ASM sorting metadata shape mismatch");
    if (tokens == 0) return true;
    const int64_t capacity = tokens * topk + expert_num * block_size - topk;
    TORCH_CHECK(sorted_ids.numel() >= capacity && sorted_experts.numel() >= (capacity + block_size - 1) / block_size,
                "Qwen ASM sorting buffer capacity is too small");
    if (!InitializeAiterAsmEnvironment(error)) return false;
    auto torch_stream =
        c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
    c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
    const at::NoGradGuard no_grad;
    asm_fmoe_a8(output, input, weight, weight, sorted_ids, routing_weights, sorted_experts, num_valid, topk,
                input_scale, weight_scale, std::nullopt, stage, solution, 1, 0, 0);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

namespace {

bool InvokeAiterAsmQwenMoeBf16Impl(const void* hidden_states, const void* gating_output, const void* shared_expert_gate,
                                   const void* w1, const void* w2, void* output, size_t token_num, size_t hidden_size,
                                   size_t inter_size, size_t routed_expert_num, size_t expert_num, size_t routed_topk,
                                   bool renormalize, float routed_scaling_factor, int device_rank, hipStream_t stream,
                                   std::string* error) {
  try {
    if (token_num == 0) return true;
    const bool fuse_shared = shared_expert_gate != nullptr;
    if (routed_topk == 0 || routed_topk > routed_expert_num || routed_expert_num == 0 ||
        expert_num != routed_expert_num + (fuse_shared ? 1 : 0) || hidden_size == 0 || inter_size == 0) {
      if (error) *error = "invalid Qwen BF16 gated MoE dimensions";
      return false;
    }
    // The sum kernel applies one scale to every selected expert. A non-unit
    // routed scale must not leak onto the shared expert.
    if (fuse_shared && routed_scaling_factor != 1.0f) {
      if (error) *error = "shared-expert fusion requires routed_scaling_factor == 1";
      return false;
    }
    if (!InitializeAiterAsmEnvironment(error)) return false;
    auto torch_stream =
        c10::hip::getStreamFromExternalMasqueradingAsCUDA(stream, static_cast<c10::DeviceIndex>(device_rank));
    c10::hip::HIPStreamGuardMasqueradingAsCUDA guard(torch_stream);
    const at::NoGradGuard no_grad;
    const auto dev = at::Device(torch::kCUDA, device_rank);
    const auto bf16_opts = at::TensorOptions().dtype(at::kBFloat16).device(dev);
    const auto float_opts = at::TensorOptions().dtype(at::kFloat).device(dev);
    const auto int_opts = at::TensorOptions().dtype(at::kInt).device(dev);

    at::Tensor x = FromBlob(hidden_states, {static_cast<int64_t>(token_num), static_cast<int64_t>(hidden_size)},
                            at::kBFloat16, device_rank);
    at::Tensor logits_bf16 =
        FromBlob(gating_output, {static_cast<int64_t>(token_num), static_cast<int64_t>(routed_expert_num)},
                 at::kBFloat16, device_rank);
    at::Tensor expert_w1 = FromBlob(
        w1, {static_cast<int64_t>(expert_num), static_cast<int64_t>(2 * inter_size), static_cast<int64_t>(hidden_size)},
        at::kBFloat16, device_rank);
    at::Tensor expert_w2 = FromBlob(
        w2, {static_cast<int64_t>(expert_num), static_cast<int64_t>(hidden_size), static_cast<int64_t>(inter_size)},
        at::kBFloat16, device_rank);
    at::Tensor out = FromBlob(output, {static_cast<int64_t>(token_num), static_cast<int64_t>(hidden_size)},
                              at::kBFloat16, device_rank);

    // Qwen routing performs softmax in FP32 followed by greedy top-k. AITER
    // retains the selected weights in FP32 for the final expert reduction.
    at::Tensor logits = logits_bf16.to(at::kFloat);
    at::Tensor topk_weights =
        at::empty({static_cast<int64_t>(token_num), static_cast<int64_t>(routed_topk)}, float_opts);
    at::Tensor topk_ids = at::empty({static_cast<int64_t>(token_num), static_cast<int64_t>(routed_topk)}, int_opts);
    at::Tensor token_expert_indices = at::empty_like(topk_ids);
    aiter::native::topk_softmax(topk_weights, topk_ids, token_expert_indices, logits, renormalize);

    size_t actual_topk = routed_topk;
    if (fuse_shared) {
      at::Tensor shared_gate_bf16 =
          FromBlob(shared_expert_gate, {static_cast<int64_t>(token_num), 1}, at::kBFloat16, device_rank);
      at::Tensor shared_gate_fp32 = shared_gate_bf16.to(at::kFloat);
      at::Tensor shared_ids =
          at::full({static_cast<int64_t>(token_num), 1}, static_cast<int64_t>(routed_expert_num), int_opts);
      topk_weights = at::cat({topk_weights, shared_gate_fp32}, 1).contiguous();
      topk_ids = at::cat({topk_ids, shared_ids}, 1).contiguous();
      actual_topk += 1;
    }

    // The appended shared expert has the same matrix geometry as a routed
    // expert, so retain the tuned routed (E, top-k) GEMM solution.
    const AiterAsmMoeTuningConfig tuning_config =
        GetAiterBf16MoeConfig(token_num, hidden_size, inter_size, routed_expert_num, routed_topk);
    const int64_t asm_sort_block_size = tuning_config.block_size;
    const int64_t routed_token_num = static_cast<int64_t>(token_num * actual_topk);
    const int64_t max_padded =
        routed_token_num + static_cast<int64_t>(expert_num) * asm_sort_block_size - static_cast<int64_t>(actual_topk);
    const int64_t max_blocks = (max_padded + asm_sort_block_size - 1) / asm_sort_block_size;
    at::Tensor sorted_ids = at::empty({max_padded}, int_opts);
    at::Tensor sorted_weights = at::empty({max_padded}, float_opts);
    at::Tensor sorted_experts = at::empty({max_blocks}, int_opts);
    at::Tensor expert_positions = at::empty({static_cast<int64_t>(expert_num * 2)}, int_opts);
    at::Tensor num_valid_ids = at::empty({1}, int_opts);
    std::optional<at::Tensor> no_tensor;
    // Sorting clears its optional output buffer, which can alias x in TP1.
    // The final reduction overwrites out, so no initialization is needed here.
    aiter::native::moe_sorting_fwd(topk_ids, topk_weights, sorted_ids, sorted_weights, sorted_experts, expert_positions,
                                   num_valid_ids, no_tensor, static_cast<int>(expert_num),
                                   static_cast<int>(asm_sort_block_size), no_tensor);

    // Qwen uses the checkpoint's canonical [gate | up] layout. It must not
    // use the legacy GPT-MoE FP16 weight shuffle.
    at::Tensor gate_up = at::empty({routed_token_num, static_cast<int64_t>(2 * inter_size)}, bf16_opts);
    asm_fmoe_a8(gate_up, x, expert_w1, expert_w1, sorted_ids, topk_weights, sorted_experts, num_valid_ids,
                static_cast<uint32_t>(actual_topk), no_tensor, no_tensor, no_tensor, 20, tuning_config.stage1_solution,
                kAiterAsmOutputBf16, 0, kUseCanonicalAiterAsmMoeWeights);

    at::Tensor activated = at::empty({routed_token_num, static_cast<int64_t>(inter_size)}, bf16_opts);
    InvokeRowBasedGatedActivation<SiluActivation, hip_bfloat16>(gate_up.data_ptr(), static_cast<int>(routed_token_num),
                                                                static_cast<int>(2 * inter_size), activated.data_ptr(),
                                                                stream);

    at::Tensor fc2 = at::empty(
        {static_cast<int64_t>(token_num), static_cast<int64_t>(actual_topk), static_cast<int64_t>(hidden_size)},
        bf16_opts);
    asm_fmoe_a8(fc2, activated, expert_w2, expert_w2, sorted_ids, topk_weights, sorted_experts, num_valid_ids,
                static_cast<uint32_t>(actual_topk), no_tensor, no_tensor, no_tensor, 21, tuning_config.stage2_solution,
                kAiterAsmOutputBf16, 0, kUseCanonicalAiterAsmMoeWeights);

    moe_c_sum_moe_sum_opt_v2(fc2, out, routed_scaling_factor);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

}  // namespace

bool InvokeAiterAsmQwenMoeBf16(const void* hidden_states, const void* gating_output, const void* w1, const void* w2,
                               void* output, size_t token_num, size_t hidden_size, size_t inter_size, size_t expert_num,
                               size_t topk, bool renormalize, float routed_scaling_factor, int device_rank,
                               hipStream_t stream, std::string* error) {
  return InvokeAiterAsmQwenMoeBf16Impl(hidden_states, gating_output, nullptr, w1, w2, output, token_num, hidden_size,
                                       inter_size, expert_num, expert_num, topk, renormalize, routed_scaling_factor,
                                       device_rank, stream, error);
}

bool InvokeAiterAsmQwenMoeBf16FusedShared(const void* hidden_states, const void* gating_output,
                                          const void* shared_expert_gate, const void* w1, const void* w2, void* output,
                                          size_t token_num, size_t hidden_size, size_t inter_size,
                                          size_t routed_expert_num, size_t routed_topk, bool renormalize,
                                          int device_rank, hipStream_t stream, std::string* error) {
  return InvokeAiterAsmQwenMoeBf16Impl(hidden_states, gating_output, shared_expert_gate, w1, w2, output, token_num,
                                       hidden_size, inter_size, routed_expert_num, routed_expert_num + 1, routed_topk,
                                       renormalize, 1.0f, device_rank, stream, error);
}

}  // namespace ksana_llm
