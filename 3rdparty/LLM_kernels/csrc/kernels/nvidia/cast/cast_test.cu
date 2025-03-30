/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include <random>
#include <sstream>

#include <gtest/gtest.h>

#include "3rdparty/half/include/half.hpp"
#include "cast.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

namespace llm_kernels {
namespace nvidia {
namespace test {
class LlamaNvidiaCastTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override { NvidiaTestSuitBase::SetUp(); }

  void TearDown() override { NvidiaTestSuitBase::TearDown(); }

 protected:
  using NvidiaTestSuitBase::stream;
  const std::vector<size_t> test_data_size = {1ul, 4ul, 33ul, 1024ul, 32768ul};
  size_t warmup_times = 10;
  size_t test_times = 50;

  cudaEvent_t start;
  cudaEvent_t stop;
};

TEST_F(LlamaNvidiaCastTestSuit, TestCastFloatToHalf) {
  for (size_t input_data_size : test_data_size) {
    BufferMeta input = CreateBuffer<float>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ true);
    BufferMeta input_host_reference = CopyToHost<float>(input);
    BufferMeta output_device = CreateBuffer<half>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ false);
    FloatToHalf(reinterpret_cast<float*>(input.data_ptr), input_data_size,
                reinterpret_cast<half*>(output_device.data_ptr), stream);
    BufferMeta output_host = CopyToHost<half>(output_device);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    for (size_t run_it = 0; run_it < warmup_times; ++run_it) {
      FloatToHalf(reinterpret_cast<float*>(input.data_ptr), input_data_size,
                  reinterpret_cast<half*>(output_device.data_ptr), stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    float time_elapsed_ms = 0;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start));
    for (size_t run_it = 0; run_it < test_times; ++run_it) {
      FloatToHalf(reinterpret_cast<float*>(input.data_ptr), input_data_size,
                  reinterpret_cast<half*>(output_device.data_ptr), stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&time_elapsed_ms, start, stop));
    std::cout << "FloatToHalf tensor shape: [" << input_data_size << "] time elapsed: " << time_elapsed_ms / test_times
              << " ms" << std::endl;

    // Release CUDA event resources
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(stop));

    for (size_t idx = 0ul; idx < input_data_size; ++idx) {
      half* output_ptr = reinterpret_cast<half*>(output_host.data_ptr);
      float* output_ref_ptr = reinterpret_cast<float*>(input_host_reference.data_ptr);
      EXPECT_TRUE((half_float::half)(output_ptr[idx]) == (half_float::half)(output_ref_ptr[idx]));
    }
  }
}

TEST_F(LlamaNvidiaCastTestSuit, TestCastFloatToBFloat16) {
  for (size_t input_data_size : test_data_size) {
    BufferMeta input = CreateBuffer<float>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ true);
    BufferMeta input_host_reference = CopyToHost<float>(input);
    BufferMeta output_device =
        CreateBuffer<__nv_bfloat16>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ false);
    FloatToBFloat16(reinterpret_cast<float*>(input.data_ptr), input_data_size,
                    reinterpret_cast<__nv_bfloat16*>(output_device.data_ptr), stream);
    BufferMeta output_host = CopyToHost<__nv_bfloat16>(output_device);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    for (size_t run_it = 0; run_it < warmup_times; ++run_it) {
      FloatToBFloat16(reinterpret_cast<float*>(input.data_ptr), input_data_size,
                      reinterpret_cast<__nv_bfloat16*>(output_device.data_ptr), stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    float time_elapsed_ms = 0;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start));
    for (size_t run_it = 0; run_it < test_times; ++run_it) {
      FloatToBFloat16(reinterpret_cast<float*>(input.data_ptr), input_data_size,
                      reinterpret_cast<__nv_bfloat16*>(output_device.data_ptr), stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&time_elapsed_ms, start, stop));
    std::cout << "FloatToBFloat16 tensor shape: [" << input_data_size
              << "] time elapsed: " << time_elapsed_ms / test_times << " ms" << std::endl;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(stop));

    for (size_t idx = 0ul; idx < input_data_size; ++idx) {
      __nv_bfloat16* output_ptr = reinterpret_cast<__nv_bfloat16*>(output_host.data_ptr);
      float* output_ref_ptr = reinterpret_cast<float*>(input_host_reference.data_ptr);
      // Due to the lower precision of BFloat16, we need to use approximate comparison
      float output_val = __bfloat162float(output_ptr[idx]);
      float ref_val = output_ref_ptr[idx];
      // For BFloat16, we allow a certain margin of error
      float abs_diff = std::abs(output_val - ref_val);
      float rel_diff = abs_diff / (std::abs(ref_val) + 1e-5f);
      EXPECT_TRUE(rel_diff < 1e-2f || abs_diff < 1e-2f);
    }
  }
}

TEST_F(LlamaNvidiaCastTestSuit, TestCastHalfToFloat) {
  for (size_t input_data_size : test_data_size) {
    BufferMeta input = CreateBuffer<half>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ true);
    BufferMeta input_host_reference = CopyToHost<half>(input);
    BufferMeta output_device = CreateBuffer<float>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ false);
    HalfToFloat(reinterpret_cast<half*>(input.data_ptr), input_data_size,
                reinterpret_cast<float*>(output_device.data_ptr), stream, 4ul, 2ul);
    BufferMeta output_host = CopyToHost<float>(output_device);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    for (size_t run_it = 0; run_it < warmup_times; ++run_it) {
      HalfToFloat(reinterpret_cast<half*>(input.data_ptr), input_data_size,
                  reinterpret_cast<float*>(output_device.data_ptr), stream, 4ul, 2ul);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    float time_elapsed_ms = 0;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start));
    for (size_t run_it = 0; run_it < test_times; ++run_it) {
      HalfToFloat(reinterpret_cast<half*>(input.data_ptr), input_data_size,
                  reinterpret_cast<float*>(output_device.data_ptr), stream, 4ul, 2ul);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&time_elapsed_ms, start, stop));
    std::cout << "HalfToFloat tensor shape: [" << input_data_size << "] time elapsed: " << time_elapsed_ms / test_times
              << " ms" << std::endl;

    // Release CUDA event resources
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(stop));

    for (size_t idx = 0ul; idx < input_data_size / 2; ++idx) {
      float* output_ptr = reinterpret_cast<float*>(output_host.data_ptr);
      half* output_ref_ptr = reinterpret_cast<half*>(input_host_reference.data_ptr);
      float output_val = output_ptr[idx];
      float ref_val = static_cast<float>(static_cast<half_float::half>(output_ref_ptr[idx / 2 * 4 + idx % 2]));
      // For Half to Float conversion, precision should be exact, but for code consistency, we also use relative and absolute error metrics
      float abs_diff = std::abs(output_val - ref_val);
      float rel_diff = abs_diff / (std::abs(ref_val) + 1e-5f);
      EXPECT_TRUE(rel_diff < 1e-5f || abs_diff < 1e-5f);
    }
  }
}

TEST_F(LlamaNvidiaCastTestSuit, TestCastHalfToFloatWithStrides) {
  for (size_t input_data_size : test_data_size) {
    BufferMeta input = CreateBuffer<half>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ true);
    BufferMeta input_host_reference = CopyToHost<half>(input);
    BufferMeta output_device =
        CreateBuffer<float>(MemoryType::MEMORY_GPU, {input_data_size * 2}, /*is_random_init*/ false);
    HalfToFloat(reinterpret_cast<half*>(input.data_ptr), input_data_size,
                reinterpret_cast<float*>(output_device.data_ptr), stream, 2ul, 4ul);
    BufferMeta output_host = CopyToHost<float>(output_device);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    for (size_t run_it = 0; run_it < warmup_times; ++run_it) {
      HalfToFloat(reinterpret_cast<half*>(input.data_ptr), input_data_size,
                  reinterpret_cast<float*>(output_device.data_ptr), stream, 2ul, 4ul);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    float time_elapsed_ms = 0;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start));
    for (size_t run_it = 0; run_it < test_times; ++run_it) {
      HalfToFloat(reinterpret_cast<half*>(input.data_ptr), input_data_size,
                  reinterpret_cast<float*>(output_device.data_ptr), stream, 2ul, 4ul);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&time_elapsed_ms, start, stop));
    std::cout << "HalfToFloatWithStrides tensor shape: [" << input_data_size
              << "] time elapsed: " << time_elapsed_ms / test_times << " ms" << std::endl;

    // Release CUDA event resources
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(stop));

    for (size_t idx = 0ul; idx < input_data_size; ++idx) {
      float* output_ptr = reinterpret_cast<float*>(output_host.data_ptr);
      half* output_ref_ptr = reinterpret_cast<half*>(input_host_reference.data_ptr);
      float output_val = output_ptr[idx / 2 * 4 + idx % 2];
      float ref_val = static_cast<float>(static_cast<half_float::half>((output_ref_ptr[idx])));
      // For Half to Float conversion, precision should be exact, but for code consistency, we also use relative and absolute error metrics
      float abs_diff = std::abs(output_val - ref_val);
      float rel_diff = abs_diff / (std::abs(ref_val) + 1e-5f);
      EXPECT_TRUE(rel_diff < 1e-5f || abs_diff < 1e-5f);
    }
  }
}

TEST_F(LlamaNvidiaCastTestSuit, TestCastHalfToBFloat16) {
  for (size_t input_data_size : test_data_size) {
    BufferMeta input = CreateBuffer<half>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ true);
    BufferMeta input_host = CopyToHost<half>(input);
    HalfToBFloat16(input.data_ptr, input_data_size, stream);
    BufferMeta output_host = CopyToHost<__nv_bfloat16>(input);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    for (size_t run_it = 0; run_it < warmup_times; ++run_it) {
      HalfToBFloat16(input.data_ptr, input_data_size, stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    float time_elapsed_ms = 0;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start));
    for (size_t run_it = 0; run_it < test_times; ++run_it) {
      HalfToBFloat16(input.data_ptr, input_data_size, stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&time_elapsed_ms, start, stop));
    std::cout << "HalfToBFloat16 tensor shape: [" << input_data_size
              << "] time elapsed: " << time_elapsed_ms / test_times << " ms" << std::endl;

    // Release CUDA event resources
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(stop));

    for (size_t idx = 0ul; idx < input_data_size; ++idx) {
      half* input_ptr = reinterpret_cast<half*>(input_host.data_ptr);
      __nv_bfloat16* output_ptr = reinterpret_cast<__nv_bfloat16*>(output_host.data_ptr);
      EXPECT_TRUE(fabs((float)input_ptr[idx] - (float)(output_ptr[idx])) < 1e-3);
    }
  }
}

TEST_F(LlamaNvidiaCastTestSuit, TestCastBFloat16ToFloat) {
  for (size_t input_data_size : test_data_size) {
    BufferMeta input = CreateBuffer<__nv_bfloat16>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ true);
    BufferMeta input_host_reference = CopyToHost<__nv_bfloat16>(input);
    BufferMeta output_device = CreateBuffer<float>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ false);
    BFloat16ToFloat(reinterpret_cast<__nv_bfloat16*>(input.data_ptr), input_data_size,
                    reinterpret_cast<float*>(output_device.data_ptr), stream, 4ul, 2ul);
    BufferMeta output_host = CopyToHost<float>(output_device);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    for (size_t run_it = 0; run_it < warmup_times; ++run_it) {
      BFloat16ToFloat(reinterpret_cast<__nv_bfloat16*>(input.data_ptr), input_data_size,
                      reinterpret_cast<float*>(output_device.data_ptr), stream, 4ul, 2ul);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    float time_elapsed_ms = 0;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start));
    for (size_t run_it = 0; run_it < test_times; ++run_it) {
      BFloat16ToFloat(reinterpret_cast<__nv_bfloat16*>(input.data_ptr), input_data_size,
                      reinterpret_cast<float*>(output_device.data_ptr), stream, 4ul, 2ul);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&time_elapsed_ms, start, stop));
    std::cout << "BFloat16ToFloat tensor shape: [" << input_data_size
              << "] time elapsed: " << time_elapsed_ms / test_times << " ms" << std::endl;

    // Release CUDA event resources
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(stop));

    for (size_t idx = 0ul; idx < input_data_size / 2; ++idx) {
      float* output_ptr = reinterpret_cast<float*>(output_host.data_ptr);
      __nv_bfloat16* output_ref_ptr = reinterpret_cast<__nv_bfloat16*>(input_host_reference.data_ptr);
      EXPECT_TRUE(output_ptr[idx] == static_cast<float>(output_ref_ptr[idx / 2 * 4 + idx % 2]));
    }
  }
}

TEST_F(LlamaNvidiaCastTestSuit, TestCastBFloat16ToFloatWithStrides) {
  for (size_t input_data_size : test_data_size) {
    BufferMeta input = CreateBuffer<__nv_bfloat16>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ true);
    BufferMeta input_host_reference = CopyToHost<__nv_bfloat16>(input);
    BufferMeta output_device =
        CreateBuffer<float>(MemoryType::MEMORY_GPU, {input_data_size * 2}, /*is_random_init*/ false);
    BFloat16ToFloat(reinterpret_cast<__nv_bfloat16*>(input.data_ptr), input_data_size,
                    reinterpret_cast<float*>(output_device.data_ptr), stream, 2ul, 4ul);
    BufferMeta output_host = CopyToHost<float>(output_device);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    for (size_t run_it = 0; run_it < warmup_times; ++run_it) {
      BFloat16ToFloat(reinterpret_cast<__nv_bfloat16*>(input.data_ptr), input_data_size,
                      reinterpret_cast<float*>(output_device.data_ptr), stream, 2ul, 4ul);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    float time_elapsed_ms = 0;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start));
    for (size_t run_it = 0; run_it < test_times; ++run_it) {
      BFloat16ToFloat(reinterpret_cast<__nv_bfloat16*>(input.data_ptr), input_data_size,
                      reinterpret_cast<float*>(output_device.data_ptr), stream, 2ul, 4ul);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&time_elapsed_ms, start, stop));
    std::cout << "BFloat16ToFloatWithStrides tensor shape: [" << input_data_size
              << "] time elapsed: " << time_elapsed_ms / test_times << " ms" << std::endl;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(stop));

    for (size_t idx = 0ul; idx < input_data_size; ++idx) {
      float* output_ptr = reinterpret_cast<float*>(output_host.data_ptr);
      __nv_bfloat16* output_ref_ptr = reinterpret_cast<__nv_bfloat16*>(input_host_reference.data_ptr);
      float output_val = output_ptr[idx / 2 * 4 + idx % 2];
      float ref_val = __bfloat162float(output_ref_ptr[idx]);
      // For BFloat16 to Float conversion, precision should be exact, but for code consistency, we also use relative and absolute error metrics
      float abs_diff = std::abs(output_val - ref_val);
      float rel_diff = abs_diff / (std::abs(ref_val) + 1e-5f);
      EXPECT_TRUE(rel_diff < 1e-5f || abs_diff < 1e-5f);
    }
  }
}

TEST_F(LlamaNvidiaCastTestSuit, TestCastBFloat16ToHalf) {
  for (size_t input_data_size : test_data_size) {
    BufferMeta input = CreateBuffer<__nv_bfloat16>(MemoryType::MEMORY_GPU, {input_data_size}, /*is_random_init*/ true);
    BufferMeta input_host = CopyToHost<__nv_bfloat16>(input);
    BFloat16ToHalf(input.data_ptr, input_data_size, stream);
    BufferMeta output_host = CopyToHost<half>(input);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    for (size_t run_it = 0; run_it < warmup_times; ++run_it) {
      BFloat16ToHalf(input.data_ptr, input_data_size, stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    float time_elapsed_ms = 0;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start));
    for (size_t run_it = 0; run_it < test_times; ++run_it) {
      BFloat16ToHalf(input.data_ptr, input_data_size, stream);
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(stop));
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&time_elapsed_ms, start, stop));
    std::cout << "BFloat16ToHalf tensor shape: [" << input_data_size
              << "] time elapsed: " << time_elapsed_ms / test_times << " ms" << std::endl;
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(start));
    CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(stop));

    for (size_t idx = 0ul; idx < input_data_size; ++idx) {
      __nv_bfloat16* input_ptr = reinterpret_cast<__nv_bfloat16*>(input_host.data_ptr);
      half* output_ptr = reinterpret_cast<half*>(output_host.data_ptr);
      EXPECT_TRUE((float)input_ptr[idx] == (float)(output_ptr[idx]));
    }
  }
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
