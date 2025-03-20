/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include <gtest/gtest.h>
#include <torch/script.h>
#include "csrc/utils/nvidia/cuda_utils.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

#include "csrc/kernels/nvidia/expand/expand.h"

namespace llm_kernels {
namespace nvidia {
namespace test {

class LlamaNvidiaExpandTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override { NvidiaTestSuitBase::SetUp(); }

  void TearDown() override { NvidiaTestSuitBase::TearDown(); }

 protected:
  using NvidiaTestSuitBase::device;
  using NvidiaTestSuitBase::stream;

  template <typename T>
  void TestExpand(const size_t m, const size_t n, const size_t expand_size) {
    std::string type_str = "float";
    torch::ScalarType tensor_type = torch::kFloat32;
    if (std::is_same<T, half>::value) {
      type_str = "half";
      tensor_type = torch::kFloat16;
    } else if (std::is_same<T, __nv_bfloat16>::value) {
      type_str = "bfloat16";
      tensor_type = torch::kBFloat16;
    }
    BufferMeta input_meta = CreateBuffer<T>(MemoryType::MEMORY_GPU, {m, n}, /*is_random_init*/ true);
    BufferMeta expand_output_meta =
        CreateBuffer<T>(MemoryType::MEMORY_GPU, {m, expand_size, n}, /*is_random_init*/ false);
    BufferMeta expand_output_torch_meta =
        CreateBuffer<T>(MemoryType::MEMORY_GPU, {m, expand_size, n}, /*is_random_init*/ false);

    InvokeExpand<T>(reinterpret_cast<const T*>(input_meta.data_ptr), reinterpret_cast<T*>(expand_output_meta.data_ptr),
                    m, expand_size, n, 0, stream);

    auto options = torch::TensorOptions().device(torch::kCUDA, device).dtype(tensor_type);
    torch::Tensor input_tensor =
        torch::from_blob(input_meta.data_ptr, {static_cast<int64_t>(m), 1, static_cast<int64_t>(n)}, options);

    torch::Tensor output_tensor_expanded =
        input_tensor.expand({static_cast<int64_t>(m), static_cast<int64_t>(expand_size), static_cast<int64_t>(n)})
            .contiguous();

    CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(expand_output_torch_meta.data_ptr, output_tensor_expanded.data_ptr(),
                                       sizeof(T) * m * n * expand_size, cudaMemcpyDeviceToDevice));
    CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());

    EXPECT_TRUE(CheckResult<T>("expand_" + type_str + "_m_" + std::to_string(m) + "_n_" + std::to_string(n),
                               expand_output_torch_meta, expand_output_meta, 0.0f, 0.0f));

    DeleteBuffer(input_meta);
    DeleteBuffer(expand_output_meta);
    DeleteBuffer(expand_output_torch_meta);
  }
};

TEST_F(LlamaNvidiaExpandTestSuit, HalfExpandTest) { TestExpand<half>(4096, 64, 128); }

TEST_F(LlamaNvidiaExpandTestSuit, FloatExpandTest) { TestExpand<float>(4096, 64, 128); }

#ifdef ENABLE_BF16
TEST_F(LlamaNvidiaExpandTestSuit, BFloat16ExpandTest) { TestExpand<__nv_bfloat16>(4096, 64, 128); }
TEST_F(LlamaNvidiaExpandTestSuit, BFloat16Expand64KTest) { TestExpand<__nv_bfloat16>(65536, 64, 128); }
#endif

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
