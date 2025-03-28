/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include <gtest/gtest.h>

#include "csrc/utils/nvidia/cuda_utils.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

#include "machete_wrapper.h"

#include "csrc/kernels/nvidia/permute/permute.h"
#include "csrc/kernels/nvidia/cast/cast.h"
#include "csrc/kernels/nvidia/gemm_wrapper/gemm_wrapper.h"

using namespace llm_kernels::nvidia;

namespace llm_kernels {
namespace nvidia {
namespace test {

__global__ void unpackInt4x2Kernel(const uint8_t* packed, float* unpacked, size_t len, int8_t zero) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < len) {
    unpacked[2 * idx] = static_cast<float>(static_cast<int8_t>(packed[idx] % 16) - zero);
    unpacked[2 * idx + 1] = static_cast<float>(static_cast<int8_t>(packed[idx] / 16) - zero);
  }
}

void unpackInt4x2(cudaStream_t stream, const uint8_t* packed, float* unpacked, const size_t len, const size_t bits) {
  const int8_t zero = static_cast<int8_t>(std::pow(2, bits - 1));
  int threadsPerBlock = 128;
  int blocksPerGrid = (len + threadsPerBlock - 1) / threadsPerBlock;
  unpackInt4x2Kernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(packed, unpacked, len, zero);
}

__global__ void unpackScaleKernel(const float* packed, float* unpacked, size_t packedRows, size_t n, size_t groupsize) {
  size_t i = blockIdx.x;
  size_t j = blockIdx.y;
  size_t g = threadIdx.x;
  if (i < packedRows && j < n && g < groupsize) {
    size_t unpackedIndex = (i * groupsize + g) * n + j;
    size_t packedIndex = i * n + j;
    unpacked[unpackedIndex] = packed[packedIndex];
  }
}

void unpackScale(cudaStream_t stream, const float* packed, float* unpacked, size_t k, size_t n, size_t groupsize) {
  size_t packedRows = k / groupsize;
  dim3 blockSize(groupsize);
  dim3 gridSize(packedRows, n);
  unpackScaleKernel<<<gridSize, blockSize, 0, stream>>>(packed, unpacked, packedRows, n, groupsize);
}

__global__ void elementwiseMulKernel(const float* A, const float* B, float* C, size_t len) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < len) {
      C[idx] = A[idx] * B[idx];
  }
}

void elementwiseMul(cudaStream_t stream, const float* A, const float* B, float* C, size_t len) {
  size_t blockSize = 128;
  size_t gridSize = (len + blockSize - 1) / blockSize;
  elementwiseMulKernel<<<gridSize, blockSize, 0, stream>>>(A, B, C, len);
}

class NvidiaMacheteTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override {
    NvidiaTestSuitBase::SetUp();
    cublasCreate(&cublas_handle);
  }

  void TearDown() override {
    NvidiaTestSuitBase::TearDown();
    cublasDestroy(cublas_handle);
  }

 protected:
  using NvidiaTestSuitBase::stream;
  cublasHandle_t cublas_handle;
  const size_t warmup = 100;
  const size_t iters = 1000;

 protected:
  void TestMacheteInt4GPTQ(const size_t m, const size_t n, const size_t k, const size_t groupsize) {
    cudaEvent_t begin, end;
    cudaEventCreate(&begin);
    cudaEventCreate(&end);

    // TODO:目前只做了4bit GPTQ的测试
    const size_t bits = 4;
    const size_t pack_factor = 32 / bits;

    // 生成随机数据
    BufferMeta a = CreateBuffer<half>(MemoryType::MEMORY_GPU, {m, k}, true);
    BufferMeta w_q_src = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {k/pack_factor, n}, true);
    BufferMeta w_g_s = CreateBuffer<half>(MemoryType::MEMORY_GPU, {k/groupsize, n}, true);

    // 测试schedules
    std::vector<std::string> schedules = machete::machete_supported_schedules(
      machete::kHalf, machete::kU4B8, machete::kHalf, std::nullopt);
    printf("supported_schedules: %zu\n",schedules.size());

    // 权重预处理
    // preprack需要的B是列主序的，所以用转置处理一下
    BufferMeta w_q_col = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {k/pack_factor, n}, false);
    BufferMeta w_q = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {k/pack_factor, n}, false);
    InvokePermute<2ul, sizeof(int32_t)>(w_q_src.data_ptr, w_q_col.data_ptr, {k/pack_factor,n}, {1,0}, stream);
    machete::machete_prepack_weight(
      reinterpret_cast<const void*>(w_q_col.data_ptr), {k/pack_factor,n},
      reinterpret_cast<void*>(w_q.data_ptr),
      machete::kHalf, machete::kU4B8, machete::kHalf,
      stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    BufferMeta device_D = CreateBuffer<half>(MemoryType::MEMORY_GPU, {m, n}, false);
    for (std::string schedule : schedules) {
      // 第一次跑确定workspace，workspace_size==-1时，不会真实计算mm
      int64_t workspace_size = -1;
      machete::machete_gemm(
        workspace_size, nullptr, stream,
        m, n, k,
        reinterpret_cast<const void*>(a.data_ptr),
        reinterpret_cast<const void*>(w_q.data_ptr),
        reinterpret_cast<void*>(device_D.data_ptr),
        machete::kHalf, machete::kU4B8,
        reinterpret_cast<void*>(w_g_s.data_ptr), std::optional<std::vector<size_t>>({k/groupsize, n}), machete::kHalf,
        std::nullopt, std::nullopt, std::nullopt,
        groupsize, schedule);
      CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
      
      // 开辟workspace
      BufferMeta device_workspace = CreateBuffer<char>(MemoryType::MEMORY_GPU, {static_cast<size_t>(workspace_size)}, false);

      // 真实mm计算
      for (size_t it = 0; it < warmup; it++) {
        machete::machete_gemm(
          workspace_size, reinterpret_cast<void*>(device_workspace.data_ptr), stream,
          m, n, k,
          reinterpret_cast<const void*>(a.data_ptr),
          reinterpret_cast<const void*>(w_q.data_ptr),
          reinterpret_cast<void*>(device_D.data_ptr),
          machete::kHalf, machete::kU4B8,
          reinterpret_cast<void*>(w_g_s.data_ptr), std::optional<std::vector<size_t>>({k/groupsize, n}), machete::kHalf,
          std::nullopt, std::nullopt, std::nullopt,
          groupsize, schedule);
      }
      CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
      cudaEventRecord(begin, stream);
      for (size_t it = 0; it < iters; it++) {
        machete::machete_gemm(
          workspace_size, reinterpret_cast<void*>(device_workspace.data_ptr), stream,
          m, n, k,
          reinterpret_cast<const void*>(a.data_ptr),
          reinterpret_cast<const void*>(w_q.data_ptr),
          reinterpret_cast<void*>(device_D.data_ptr),
          machete::kHalf, machete::kU4B8,
          reinterpret_cast<void*>(w_g_s.data_ptr), std::optional<std::vector<size_t>>({k/groupsize, n}), machete::kHalf,
          std::nullopt, std::nullopt, std::nullopt,
          groupsize, schedule);   
      }
      cudaEventRecord(end, stream);
      CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
      float schedule_time;
      cudaEventElapsedTime(&schedule_time, begin, end);
      schedule_time = schedule_time / iters;

      // 卸载workspace
      DeleteBuffer(device_workspace);

      printf("mnk=(%zu,%zu,%zu), schedule:(%s), workspace_size:%ld, time:%f us\n",m,n,k,schedule.c_str(),workspace_size,1000*schedule_time);
    }


    // 按照GPTQ计算逻辑计算参考基准结果
    BufferMeta d_unpacked = CreateBuffer<float>(MemoryType::MEMORY_GPU, {k*n}, false);
    BufferMeta d_w_q_unpacked = CreateBuffer<float>(MemoryType::MEMORY_GPU, {k*n}, false);
    BufferMeta d_w_g_s = CreateBuffer<float>(MemoryType::MEMORY_GPU, {k/groupsize,n}, false);
    BufferMeta d_unpacked_s = CreateBuffer<float>(MemoryType::MEMORY_GPU, {k,n}, false);
    BufferMeta d_ws = CreateBuffer<float>(MemoryType::MEMORY_GPU, {k,n}, false);
    BufferMeta d_a = CreateBuffer<float>(MemoryType::MEMORY_GPU, {m,k}, false);
    BufferMeta d_o = CreateBuffer<float>(MemoryType::MEMORY_GPU, {m,n}, false);
    unpackInt4x2(stream, 
                 reinterpret_cast<const uint8_t*>(w_q_col.data_ptr),
                 reinterpret_cast<float*>(d_unpacked.data_ptr),
                 k*n/2, bits);
    InvokePermute<2ul, sizeof(float)>(d_unpacked.data_ptr,
                                      d_w_q_unpacked.data_ptr,
                                      {n,k}, {1,0}, stream);
    HalfToFloat(reinterpret_cast<half*>(w_g_s.data_ptr),
                k/groupsize*n,
                reinterpret_cast<float*>(d_w_g_s.data_ptr),
                stream);
    unpackScale(stream,
                reinterpret_cast<const float*>(d_w_g_s.data_ptr), 
                reinterpret_cast<float*>(d_unpacked_s.data_ptr),
                k,n,groupsize);
    elementwiseMul(stream,
                   reinterpret_cast<float*>(d_w_q_unpacked.data_ptr),
                   reinterpret_cast<float*>(d_unpacked_s.data_ptr),
                   reinterpret_cast<float*>(d_ws.data_ptr),
                   k*n);
    HalfToFloat(reinterpret_cast<half*>(a.data_ptr),
                m*k,
                reinterpret_cast<float*>(d_a.data_ptr),
                stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    float alpha = 1.0f;
    float beta = 0.0f;
    CHECK_NVIDIA_CUDA_ERROR(cublasGemmEx(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, (const void*)&alpha, d_ws.data_ptr, CUDA_R_32F, n,
                                         d_a.data_ptr, CUDA_R_32F, k, (const void*)&beta, d_o.data_ptr, CUDA_R_32F, n, CUDA_R_32F,
                                         CUBLAS_GEMM_DEFAULT));
    CHECK_NVIDIA_CUDA_ERROR(cudaDeviceSynchronize());


    // 全部统一到float精度上结果对比
    BufferMeta device_D_float = CreateBuffer<float>(MemoryType::MEMORY_GPU, {m, n}, false);
    HalfToFloat(reinterpret_cast<half*>(device_D.data_ptr), m*n,
                reinterpret_cast<float*>(device_D_float.data_ptr), stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    EXPECT_TRUE(CheckResult<float>("TestMacheteInt4GPTQ", device_D_float, d_o, 1e-2f, 1e-5f, 0.01f, true));

    cudaEventDestroy(begin);
    cudaEventDestroy(end);

    DeleteBuffer(a);
    DeleteBuffer(w_q_src);
    DeleteBuffer(w_g_s);
    DeleteBuffer(w_q_col);
    DeleteBuffer(w_q);
    DeleteBuffer(device_D);
    DeleteBuffer(d_unpacked);
    DeleteBuffer(d_w_q_unpacked);
    DeleteBuffer(d_w_g_s);
    DeleteBuffer(d_unpacked_s);
    DeleteBuffer(d_ws);
    DeleteBuffer(d_a);
    DeleteBuffer(d_o);
    DeleteBuffer(device_D_float);
  }
};

TEST_F(NvidiaMacheteTestSuit, MacheteTest) {
#if defined(ENABLE_MACHETE)
  TestMacheteInt4GPTQ(1, 4096, 4096, 128);
  TestMacheteInt4GPTQ(16, 8192, 4096, 128);
  TestMacheteInt4GPTQ(32, 8192, 28672, 128);
#else
  std::cerr << "SM version is lower than 90. skipping Machete Kernel." << std::endl;
#endif
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels