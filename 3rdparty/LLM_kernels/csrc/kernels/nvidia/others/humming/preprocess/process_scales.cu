/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 *
 * E8M0 scale processing for humming WGMMA layout.
 * Performs: transpose [E, N, K/gs] -> [E, K/gs, N] then index permutation.
 * Uses libtorch for tensor operations (matches humming's prepare_humming_weight_scale).
 */

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/torch.h>

#include "csrc/kernels/nvidia/others/humming/launcher/kernel_meta.h"
#include "csrc/utils/nvidia/assert.h"
#include "humming_preprocess.h"

namespace llm_kernels {
namespace nvidia {
namespace humming {

void process_scales(cudaStream_t stream, const void* input, void* output,
                    int64_t num_experts, int64_t size_n, int64_t size_k,
                    int64_t group_size, ComputeDtype compute_dtype) {
  // Input scale shape: [E, N, K/group_size] uint8 (E8M0 format)
  // Output (BF16/FP8): [E, K/group_size, N] uint8 with permuted indices within groups of 8
  // Output (SM120 FP4, MXMMA): [E, K/(group_size*4), N] uint32 — each word packs the 4
  //   consecutive K-group e8m0 bytes of one N column (byte j = group 4w+j).

  // torch ops below (transpose/contiguous/index_select) launch on torch's
  // CURRENT stream, not on `stream` — without switching, the trailing
  // cudaMemcpyAsync on `stream` would race with them (same pattern as
  // ProfileSingleGemm in the humming MoE layers).
  c10::cuda::CUDAStreamGuard stream_guard(at::cuda::getStreamFromExternal(stream, at::cuda::current_device()));

  int64_t num_groups_k = size_k / group_size;
  auto options = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);

  // Wrap input as tensor (no copy)
  auto scale_tensor = torch::from_blob(const_cast<void*>(input),
                                       {num_experts, size_n, num_groups_k}, options);
#if (defined(HAS_SM120) || defined(HAS_SM120A))

  if (compute_dtype == ComputeDtype::FP4) {
    // MXMMA packed BS layout — humming transform.py transform_humming_weight_scale
    // with is_mxmma=True, mxmma_scale_vec = 256/4/32 = 2 (!= 1):
    //   weight_scale.view(torch.int32).transpose(-1, -2).contiguous()
    // Requires K/group_size % 4 == 0 (i.e. K % 128 == 0 for group_size=32).
    KLLM_KERNEL_CHECK_WITH_INFO(num_groups_k % 4 == 0,
                                "FP4 (MXMMA) BS pack requires K/32 %% 4 == 0 (K multiple of 128), got K=%ld",
                                (long)size_k);
    auto packed = scale_tensor.view(torch::kInt32).transpose(1, 2).contiguous();  // [E, K/128, N]
    const auto copy_status =
        cudaMemcpyAsync(output, packed.data_ptr(), packed.nbytes(), cudaMemcpyDeviceToDevice, stream);
    KLLM_KERNEL_CHECK(copy_status == cudaSuccess);
    return;
  }
#endif

  // Step 1: Transpose [E, N, K/gs] -> [E, K/gs, N]
  auto transposed = scale_tensor.transpose(1, 2).contiguous();

  // Step 2: Permutation — matches humming's prepare_humming_weight_scale(to_apply_on_c=false)
  // Base pattern: perm = [0, 8, 16, 24, 32, 40, 48, 56]
  // count = number of elements < 8 = 1
  // Expanded: for i in range(8/1=8): perm_new += [v + 1*i for v in base_perm]
  // Result: 64-element permutation
  std::vector<int64_t> base_perm = {0, 8, 16, 24, 32, 40, 48, 56};
  int64_t count = 0;
  for (auto v : base_perm) {
    if (v < 8) count++;
  }
  // count = 1

  std::vector<int64_t> perm_new;
  for (int64_t i = 0; i < 8 / count; i++) {
    for (auto v : base_perm) {
      perm_new.push_back(v + count * i);
    }
  }
  // perm_new = [0,8,16,24,32,40,48,56, 1,9,17,25,33,41,49,57, ..., 7,15,23,31,39,47,55,63]

  auto perm_tensor = torch::tensor(perm_new,
      torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));

  auto orig_shape = transposed.sizes().vec();
  int64_t perm_size = static_cast<int64_t>(perm_new.size());

  // Reshape to [..., perm_size], apply permutation on last dim, reshape back
  auto permuted = transposed.reshape({-1, perm_size})
                            .index_select(1, perm_tensor)
                            .contiguous()
                            .reshape(orig_shape);

  // Copy result to output buffer
  cudaMemcpyAsync(output, permuted.data_ptr(), permuted.nbytes(),
                  cudaMemcpyDeviceToDevice, stream);
}

}  // namespace humming
}  // namespace nvidia
}  // namespace llm_kernels
