/*
 * Copyright 2024 Tencent Inc.  All rights reserved.
 */

#include <algorithm>
#include <limits>
#include <type_traits>

#include <gtest/gtest.h>

#include "csrc/kernels/nvidia/samplers/apply_token_bitmask_inplace.h"
#include "csrc/kernels/nvidia/samplers/greedy.h"
#include "csrc/kernels/nvidia/samplers/repetition_penalty.h"
#include "csrc/kernels/nvidia/samplers/sampling_topk_kernels.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

namespace llm_kernels {
namespace nvidia {
namespace test {

class LlamaNvidiaSamplersTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override { NvidiaTestSuitBase::SetUp(); }

  void TearDown() override { NvidiaTestSuitBase::TearDown(); }

 protected:
  using NvidiaTestSuitBase::stream;

  template <typename T>
  uint32_t RefArgMax(const T* input_data, const size_t elem_num) {
    if (input_data == nullptr || elem_num == 0) {
      return 0;
    }
    T max_value = input_data[0];
    uint32_t max_index = 0;
    for (size_t idx = 0; idx < elem_num; ++idx) {
      if (max_value < input_data[idx]) {
        max_value = input_data[idx];
        max_index = idx;
      }
    }
    return max_index;
  }

  template <typename T>
  void TestGreedyCommon() {
    // create kernel's buffer
    int32_t batch_size = 2;
    int32_t vocab_size = 10;
    T max_logit = 5.0;
    T logit_range = 4.0;
    std::vector<uint32_t> base_result = {5, 7};

    // [batch_size, vocab_size]
    BufferMeta cpu_input =
        CreateBuffer<T>(MemoryType::MEMORY_CPU_PINNED,
                        {static_cast<size_t>(batch_size), static_cast<size_t>(vocab_size)}, true, 0, logit_range);
    T* intput_data = static_cast<T*>(cpu_input.data_ptr);
    for (size_t i = 0; i < base_result.size(); i++) {
      uint32_t index = i * vocab_size + base_result[i];
      intput_data[index] = max_logit;
    }
    BufferMeta input = CopyToDevice<T>(cpu_input);
    // [batch_size]
    BufferMeta result = CreateBuffer<uint32_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size)});

    InvokeArgMaxReduce<T>(static_cast<T*>(input.data_ptr), batch_size, vocab_size,
                          static_cast<uint32_t*>(result.data_ptr), stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    BufferMeta cpu_result = CopyToHost<int32_t>(result);
    int32_t* cpu_result_ptr = static_cast<int32_t*>(cpu_result.data_ptr);
    for (int i = 0; i < batch_size; i++) {
      EXPECT_EQ(base_result[i], cpu_result_ptr[i]);
    }

    DeleteBuffer(cpu_result);
    DeleteBuffer(result);
    DeleteBuffer(input);
    DeleteBuffer(cpu_input);
  }

  template <typename T>
  void TestGreedyPreserveReductionOrder() {
    constexpr int32_t batch_size = 9;
    constexpr int32_t vocab_size = 2049;
    // Preserve the existing 512-thread tree's tie order, rather than selecting the smallest token index.
    const std::vector<uint32_t> expected = {512, 100, 0, 0, 512, 0, 2048, 2048, 1};
    BufferMeta cpu_input = CreateBuffer<T>(MemoryType::MEMORY_CPU_PINNED, {batch_size, vocab_size});
    T* data = static_cast<T*>(cpu_input.data_ptr);
    std::fill_n(data, batch_size * vocab_size, static_cast<T>(-5.0f));
    for (uint32_t index : {1u, 512u}) data[index] = static_cast<T>(1.0f);
    for (uint32_t index : {31u, 45u, 99u, 100u}) data[vocab_size + index] = static_cast<T>(1.0f);
    std::fill_n(data + 2 * vocab_size, vocab_size, static_cast<T>(-std::numeric_limits<float>::infinity()));
    for (int row : {3, 4, 7}) {
      std::fill_n(data + row * vocab_size, vocab_size, static_cast<T>(std::numeric_limits<float>::quiet_NaN()));
    }
    for (uint32_t index : {1u, 512u}) {
      data[4 * vocab_size + index] = static_cast<T>(std::numeric_limits<float>::infinity());
    }
    for (int index = 0; index < vocab_size; ++index) {
      data[5 * vocab_size + index] = static_cast<T>(index % 2 == 0 ? -0.0f : 0.0f);
    }
    data[6 * vocab_size + 2048] = static_cast<T>(1.0f);
    data[7 * vocab_size + 2048] = static_cast<T>(1.0f);
    // Keep native comparisons for half/bfloat16 subnormal values, including with --use_fast_math.
    constexpr float tiny = std::is_same<T, float>::value  ? std::numeric_limits<float>::min()
                           : std::is_same<T, half>::value ? 0x1p-24f
                                                          : 0x1p-133f;
    std::fill_n(data + 8 * vocab_size, vocab_size, static_cast<T>(0.0f));
    data[8 * vocab_size + 1] = static_cast<T>(tiny * 2.0f);
    data[8 * vocab_size + 512] = static_cast<T>(tiny);

    BufferMeta input = CopyToDevice<T>(cpu_input);
    BufferMeta result = CreateBuffer<uint32_t>(MemoryType::MEMORY_GPU, {batch_size});
    InvokeArgMaxReduce<T>(static_cast<T*>(input.data_ptr), batch_size, vocab_size,
                          static_cast<uint32_t*>(result.data_ptr), stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    BufferMeta cpu_result = CopyToHost<uint32_t>(result);
    const uint32_t* actual = static_cast<uint32_t*>(cpu_result.data_ptr);
    for (int row = 0; row < batch_size; ++row) EXPECT_EQ(expected[row], actual[row]) << "row=" << row;
    DeleteBuffer(cpu_result);
    DeleteBuffer(result);
    DeleteBuffer(input);
    DeleteBuffer(cpu_input);
  }

  template <typename T>
  void TestGreedyEqual() {
    // create kernel's buffer
    int32_t batch_size = 3;
    int32_t vocab_size = 120;
    T max_logit = -0.5;
    // construct multiple maximum values for each batch
    std::vector<std::vector<uint32_t>> max_pos = {{1, 23}, {8, 87, 119}, {31, 45, 99, 100}};
    // Equal maxima follow the existing 512-thread tree's tie order.
    std::vector<uint32_t> base_result = {1, 8, 100};

    // [batch_size, vocab_size]
    BufferMeta cpu_input =
        CreateBuffer<T>(MemoryType::MEMORY_CPU_PINNED,
                        {static_cast<size_t>(batch_size), static_cast<size_t>(vocab_size)}, true, -5.0, -1.0);
    T* intput_data = static_cast<T*>(cpu_input.data_ptr);
    for (size_t i = 0; i < base_result.size(); i++) {
      for (size_t j = 0; j < max_pos[i].size(); j++) {
        uint32_t index = i * vocab_size + max_pos[i][j];
        intput_data[index] = max_logit;
      }
    }
    BufferMeta input = CopyToDevice<T>(cpu_input);
    // [batch_size]
    BufferMeta result = CreateBuffer<uint32_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size)});

    InvokeArgMaxReduce<T>(static_cast<T*>(input.data_ptr), batch_size, vocab_size,
                          static_cast<uint32_t*>(result.data_ptr), stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

    BufferMeta cpu_result = CopyToHost<int32_t>(result);
    int32_t* cpu_result_ptr = static_cast<int32_t*>(cpu_result.data_ptr);
    for (int i = 0; i < batch_size; i++) {
      EXPECT_EQ(base_result[i], cpu_result_ptr[i]);
    }

    DeleteBuffer(cpu_result);
    DeleteBuffer(result);
    DeleteBuffer(input);
    DeleteBuffer(cpu_input);
  }
};

TEST_F(LlamaNvidiaSamplersTestSuit, LlamaGreedyCommonTest) {
  TestGreedyCommon<float>();
  TestGreedyCommon<half>();
  TestGreedyCommon<__nv_bfloat16>();
}

TEST_F(LlamaNvidiaSamplersTestSuit, LlamaGreedyEqualTest) {
  TestGreedyEqual<float>();
  TestGreedyEqual<half>();
  TestGreedyEqual<__nv_bfloat16>();
}

TEST_F(LlamaNvidiaSamplersTestSuit, LlamaGreedyPreserveReductionOrderTest) {
  TestGreedyPreserveReductionOrder<float>();
  TestGreedyPreserveReductionOrder<half>();
  TestGreedyPreserveReductionOrder<__nv_bfloat16>();
}

TEST_F(LlamaNvidiaSamplersTestSuit, LlamaGreedyLargeVocabSizeTest) {
  using DataType = float;
  // prepare input data
  BufferMeta input_data;
  input_data.LoadNpy<DataType>("/tmp/tests/kernels/data/sampler/greedy/input_float.npy", MemoryType::MEMORY_GPU);
  int32_t batch_size = input_data.shape[0];
  int32_t vocab_size = input_data.shape[1];
  // prepare output data
  BufferMeta result = CreateBuffer<uint32_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size)});

  InvokeArgMaxReduce<DataType>(static_cast<DataType*>(input_data.data_ptr), batch_size, vocab_size,
                               static_cast<uint32_t*>(result.data_ptr), stream);
  CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

  BufferMeta cpu_result = CopyToHost<int32_t>(result);
  int32_t* cpu_result_ptr = static_cast<int32_t*>(cpu_result.data_ptr);
  BufferMeta input_data_host = CopyToHost<DataType>(input_data);
  for (int32_t i = 0; i < batch_size; i++) {
    EXPECT_EQ(
        cpu_result_ptr[i],
        RefArgMax<DataType>(reinterpret_cast<const DataType*>(input_data_host.data_ptr) + i * vocab_size, vocab_size));
  }

  DeleteBuffer(input_data_host);
  DeleteBuffer(cpu_result);
  DeleteBuffer(result);
  DeleteBuffer(input_data);
}

TEST_F(LlamaNvidiaSamplersTestSuit, LlamaGreedyMultipleShapesTest) {
  using DataType = float;
  std::vector<std::pair<int32_t, int32_t>> shapes = {{1, 65536},  {2, 65536},  {4, 65536},  {8, 65536},
                                                     {16, 65536}, {32, 65536}, {1, 152064}, {2, 152064},
                                                     {4, 152064}, {8, 152064}, {2, 304128}};

  for (const auto& s : shapes) {
    const int32_t batch_size = s.first;
    const int32_t vocab_size = s.second;

    // Prepare random input directly on GPU
    BufferMeta input = CreateBuffer<DataType>(MemoryType::MEMORY_GPU,
                                              {static_cast<size_t>(batch_size), static_cast<size_t>(vocab_size)},
                                              /*is_random_init*/ true, /*low*/ -5.0, /*high*/ 5.0);

    // Output buffer on GPU
    BufferMeta result = CreateBuffer<uint32_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size)});

    // Measure kernel execution
    auto argmax_lambda = [&]() {
      InvokeArgMaxReduce<DataType>(static_cast<DataType*>(input.data_ptr), batch_size, vocab_size,
                                   static_cast<uint32_t*>(result.data_ptr), stream);
    };
    float elapsed_time_ms = MeasureCudaExecutionTime(argmax_lambda, stream);
    // Validate correctness vs CPU reference
    BufferMeta cpu_result = CopyToHost<int32_t>(result);
    int32_t* cpu_result_ptr = static_cast<int32_t*>(cpu_result.data_ptr);
    BufferMeta cpu_input = CopyToHost<DataType>(input);
    DataType* cpu_input_ptr = static_cast<DataType*>(cpu_input.data_ptr);
    for (int32_t i = 0; i < batch_size; i++) {
      EXPECT_EQ(cpu_result_ptr[i],
                RefArgMax<DataType>(cpu_input_ptr + static_cast<size_t>(i) * vocab_size, vocab_size));
    }

    DeleteBuffer(cpu_result);
    DeleteBuffer(result);
    DeleteBuffer(input);
    DeleteBuffer(cpu_input);
  }
}

TEST_F(LlamaNvidiaSamplersTestSuit, InvokeTopKSampling) {
  using DataType = float;
  void* workspace = nullptr;
  size_t workspaceSize = 0;
  BufferMeta logProbs;
  logProbs.LoadNpy<DataType>("/tmp/tests/kernels/data/sampler/greedy/input_float_10x32000.npy", MemoryType::MEMORY_GPU);
  int32_t batch_size = logProbs.shape[0];
  int32_t vocab_size = logProbs.shape[1];
  int32_t maxTopK = std::min(batch_size, vocab_size);  // Set the top K value
  BufferMeta topKs = CreateBuffer<int32_t>(MemoryType::MEMORY_CPU_PINNED, {static_cast<size_t>(batch_size)});
  int32_t* topKs_ptr = static_cast<int32_t*>(topKs.data_ptr);
  for (int32_t i = 0; i < batch_size; i++) {
    topKs_ptr[i] = std::min(i + 1, maxTopK);
  }
  BufferMeta d_topKs = CopyToDevice<int32_t>(topKs);
  BufferMeta randomSeeds = CreateBuffer<uint64_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size)});
  curandState_t* d_state;
  cudaMalloc(&d_state, batch_size * sizeof(curandState_t));
  tensorrt_llm::kernels::InvokeCurandBatchInitialize(d_state, nullptr, batch_size,
                                                     static_cast<uint64_t*>(randomSeeds.data_ptr), 0);
  float topP = 1;  // Set the top P value

  bool normalizeLogProbs = false;  // Set whether to normalize log probabilities
  bool logitsHasProbs = false;     // Set whether logits already have probabilities
  BufferMeta ids = CreateBuffer<uintptr_t>(MemoryType::MEMORY_CPU_PINNED, {static_cast<size_t>(batch_size)});
  int** ids_ptr = reinterpret_cast<int**>(ids.data_ptr);
  BufferMeta d_id_vec = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size)});
  int32_t* d_id_vec_ptr = static_cast<int32_t*>(d_id_vec.data_ptr);
  for (int32_t i = 0; i < batch_size; i++) {
    ids_ptr[i] = reinterpret_cast<int*>(d_id_vec_ptr + i);
  }
  BufferMeta d_ids = CopyToDevice<uintptr_t>(ids);

  tensorrt_llm::kernels::invoke_batch_topk_sampling(
      workspace, workspaceSize, static_cast<float*>(logProbs.data_ptr), reinterpret_cast<int**>(d_ids.data_ptr),
      nullptr, nullptr, nullptr, nullptr, nullptr, d_state, maxTopK, static_cast<int*>(d_topKs.data_ptr), topP, nullptr,
      vocab_size, nullptr, nullptr, 0, batch_size, 0, nullptr, normalizeLogProbs, logitsHasProbs);
  cudaMalloc(&workspace, workspaceSize);
  tensorrt_llm::kernels::invoke_batch_topk_sampling(
      workspace, workspaceSize, static_cast<float*>(logProbs.data_ptr), reinterpret_cast<int**>(d_ids.data_ptr),
      nullptr, nullptr, nullptr, nullptr, nullptr, d_state, maxTopK, static_cast<int*>(d_topKs.data_ptr), topP, nullptr,
      vocab_size, nullptr, nullptr, 0, batch_size, 0, nullptr, normalizeLogProbs, logitsHasProbs);
  cudaFree(workspace);
  cudaFree(d_state);
  BufferMeta h_ids = CopyToHost<int32_t>(d_id_vec);
  int32_t* h_ids_ptr = static_cast<int32_t*>(h_ids.data_ptr);
  std::vector<int32_t> result = {29871, 338, 338, 29873, 29873, 413, 413, 29872, 29872, 29872};
  for (int32_t i = 0; i < batch_size; i++) {
    EXPECT_EQ(h_ids_ptr[i], result[i]);
  }

  DeleteBuffer(h_ids);
  DeleteBuffer(d_ids);
  DeleteBuffer(d_id_vec);
  DeleteBuffer(ids);
  DeleteBuffer(randomSeeds);
  DeleteBuffer(d_topKs);
  DeleteBuffer(topKs);
  DeleteBuffer(logProbs);
}

TEST_F(LlamaNvidiaSamplersTestSuit, InvokeTopKTopPSampling) {
  using DataType = float;
  void* workspace = nullptr;
  size_t workspaceSize = 0;
  BufferMeta logProbs;
  logProbs.LoadNpy<DataType>("/tmp/tests/kernels/data/sampler/greedy/input_float_10x32000.npy", MemoryType::MEMORY_GPU);
  int32_t batch_size = logProbs.shape[0];
  int32_t vocab_size = logProbs.shape[1];
  int32_t maxTopK = std::min(batch_size, vocab_size);  // Set the top K value
  BufferMeta topKs = CreateBuffer<int32_t>(MemoryType::MEMORY_CPU_PINNED, {static_cast<size_t>(batch_size)});
  BufferMeta topPs = CreateBuffer<float>(MemoryType::MEMORY_CPU_PINNED, {static_cast<size_t>(batch_size)});
  int32_t* topKs_ptr = static_cast<int32_t*>(topKs.data_ptr);
  float* topPs_ptr = static_cast<float*>(topPs.data_ptr);
  BufferMeta randomSeeds = CreateBuffer<uint64_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size)});
  curandState_t* d_state;
  cudaMalloc(&d_state, batch_size * sizeof(curandState_t));
  tensorrt_llm::kernels::InvokeCurandBatchInitialize(d_state, nullptr, batch_size,
                                                     static_cast<uint64_t*>(randomSeeds.data_ptr), 0);

  bool normalizeLogProbs = false;  // Set whether to normalize log probabilities
  bool logitsHasProbs = true;      // Set whether logits already have probabilities
  BufferMeta ids = CreateBuffer<uintptr_t>(MemoryType::MEMORY_CPU_PINNED, {static_cast<size_t>(batch_size)});
  BufferMeta batch_slots = CreateBuffer<int32_t>(MemoryType::MEMORY_CPU_PINNED, {static_cast<size_t>(batch_size)});
  int** ids_ptr = reinterpret_cast<int**>(ids.data_ptr);
  BufferMeta d_id_vec = CreateBuffer<int32_t>(MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size)});
  BufferMeta temperatures = CreateBuffer<float>(MemoryType::MEMORY_CPU_PINNED, {static_cast<size_t>(batch_size)});
  int32_t* d_id_vec_ptr = static_cast<int32_t*>(d_id_vec.data_ptr);
  for (int32_t i = 0; i < batch_size; i++) {
    ids_ptr[i] = reinterpret_cast<int*>(d_id_vec_ptr + i);
    int offset = (i + 2) % batch_size;
    static_cast<int32_t*>(batch_slots.data_ptr)[i] = offset;
    topKs_ptr[offset] = std::min(i + 1, maxTopK);
    topPs_ptr[offset] = 1.0 - (i / 10.0);
    static_cast<float*>(temperatures.data_ptr)[offset] = (i + 0.5) * 2.0;
  }
  BufferMeta d_ids = CopyToDevice<uintptr_t>(ids);
  BufferMeta d_batch_slots = CopyToDevice<int32_t>(batch_slots);
  BufferMeta d_temperatures = CopyToDevice<float>(temperatures);
  BufferMeta d_topKs = CopyToDevice<int32_t>(topKs);
  BufferMeta d_topPs = CopyToDevice<int32_t>(topPs);
  tensorrt_llm::kernels::InvokeAddBiasSoftMax<float>(static_cast<float*>(logProbs.data_ptr), nullptr,
                                                     static_cast<float*>(d_temperatures.data_ptr), nullptr, nullptr,
                                                     nullptr, static_cast<int32_t*>(d_batch_slots.data_ptr), batch_size,
                                                     0, 1, vocab_size, vocab_size, false, false, nullptr);

  tensorrt_llm::kernels::invoke_batch_topk_sampling(
      workspace, workspaceSize, static_cast<float*>(logProbs.data_ptr), reinterpret_cast<int**>(d_ids.data_ptr),
      nullptr, nullptr, nullptr, nullptr, nullptr, d_state, maxTopK, static_cast<int*>(d_topKs.data_ptr), 1.0,
      static_cast<float*>(d_topPs.data_ptr), vocab_size, nullptr, static_cast<int32_t*>(d_batch_slots.data_ptr), 0,
      batch_size, 0, nullptr, normalizeLogProbs, logitsHasProbs);
  cudaMalloc(&workspace, workspaceSize);
  tensorrt_llm::kernels::invoke_batch_topk_sampling(
      workspace, workspaceSize, static_cast<float*>(logProbs.data_ptr), reinterpret_cast<int**>(d_ids.data_ptr),
      nullptr, nullptr, nullptr, nullptr, nullptr, d_state, maxTopK, static_cast<int*>(d_topKs.data_ptr), 1.0,
      static_cast<float*>(d_topPs.data_ptr), vocab_size, nullptr, static_cast<int32_t*>(d_batch_slots.data_ptr), 0,
      batch_size, 0, nullptr, normalizeLogProbs, logitsHasProbs);
  BufferMeta h_ids = CopyToHost<int32_t>(d_id_vec);
  int32_t* h_ids_ptr = static_cast<int32_t*>(h_ids.data_ptr);
  std::vector<int32_t> result = {338, 29871, 29871, 338, 338, 338, 29873, 29873, 338, 338};
  for (int32_t i = 0; i < batch_size; i++) {
    EXPECT_EQ(h_ids_ptr[i], result[i]);
  }
  cudaFree(workspace);
  cudaFree(d_state);

  DeleteBuffer(h_ids);
  DeleteBuffer(d_topPs);
  DeleteBuffer(d_topKs);
  DeleteBuffer(d_temperatures);
  DeleteBuffer(d_batch_slots);
  DeleteBuffer(d_ids);
  DeleteBuffer(temperatures);
  DeleteBuffer(d_id_vec);
  DeleteBuffer(batch_slots);
  DeleteBuffer(ids);
  DeleteBuffer(randomSeeds);
  DeleteBuffer(topPs);
  DeleteBuffer(topKs);
  DeleteBuffer(logProbs);
}

TEST_F(LlamaNvidiaSamplersTestSuit, InvokeRepetitionPenaltyTest) {
  using DataType = float;
  const std::vector<size_t> test_data_size = {1ul, 1024ul, 32768ul};
  for (size_t vocab_size : test_data_size) {
    BufferMeta logits = CreateBuffer<DataType>(MemoryType::MEMORY_GPU, {vocab_size}, true);
    BufferMeta repetition_penalties = CreateBuffer<DataType>(MemoryType::MEMORY_GPU, {vocab_size}, true);
    BufferMeta output = CreateBuffer<DataType>(MemoryType::MEMORY_GPU, {vocab_size}, true);

    BufferMeta logits_host = CopyToHost<DataType>(logits);
    BufferMeta repetition_penalties_host = CopyToHost<DataType>(repetition_penalties);
    BufferMeta output_ref = CopyToHost<DataType>(output);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    DataType* logits_ptr = reinterpret_cast<DataType*>(logits_host.data_ptr);
    DataType* repetition_penalties_ptr = reinterpret_cast<DataType*>(repetition_penalties_host.data_ptr);
    DataType* output_ptr = reinterpret_cast<DataType*>(output_ref.data_ptr);
    for (size_t i = 0; i < vocab_size; ++i) {
      output_ptr[i] = logits_ptr[i] > 0 ? (logits_ptr[i] / repetition_penalties_ptr[i])
                                        : (logits_ptr[i] * repetition_penalties_ptr[i]);
    }
    BufferMeta output_ref_device = CopyToDevice<DataType>(output_ref);
    InvokeRepetitionPenalty(static_cast<const DataType*>(logits.data_ptr),
                            static_cast<const DataType*>(repetition_penalties.data_ptr),
                            static_cast<DataType*>(output.data_ptr), vocab_size, stream);
    CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
    EXPECT_TRUE(CheckResult<DataType>("get_repetition_penalty_float_vocab_size_" + std::to_string(vocab_size),
                                      output_ref_device, output, 1e-5f, 1e-5f));
    DeleteBuffer(logits);
    DeleteBuffer(repetition_penalties);
    DeleteBuffer(output);
    DeleteBuffer(logits_host);
    DeleteBuffer(repetition_penalties_host);
    DeleteBuffer(output_ref);
    DeleteBuffer(output_ref_device);
  }
}

TEST_F(LlamaNvidiaSamplersTestSuit, ApplyTokenBitmaskInplaceHalfTest) {
  using DataType = __half;

  // 使用batch_size=2来验证多batch场景，不再验证 batch = 1 的情况
  int32_t batch_size = 2;
  int32_t vocab_size = 16;
  int32_t logits_stride = vocab_size;
  // 计算bitmask步长：每个int32可以存储32个bit，所以需要(vocab_size + 31) / 32个int32来存储所有vocab的掩码
  int32_t bitmask_stride = (vocab_size + 31) / 32;

  // 创建logits数据 - 扩展范围包含负值以验证负值掩码场景
  BufferMeta logits = CreateBuffer<DataType>(
      MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size), static_cast<size_t>(vocab_size)}, true, -1.5, 1.5);

  // 创建bitmask数据：为每个batch设置不同的掩码模式
  BufferMeta cpu_bitmask = CreateBuffer<int32_t>(
      MemoryType::MEMORY_CPU_PINNED, {static_cast<size_t>(batch_size), static_cast<size_t>(bitmask_stride)});
  int32_t* bitmask_ptr = static_cast<int32_t*>(cpu_bitmask.data_ptr);

  // batch 0: mask所有偶数位置的token (0xAAAA = 1010101010101010)
  bitmask_ptr[0] = 0xAAAA;
  // batch 1: mask所有奇数位置的token (0x5555 = 0101010101010101)
  bitmask_ptr[1] = 0x5555;

  BufferMeta bitmask = CopyToDevice<int32_t>(cpu_bitmask);

  // 复制原始logits用于验证
  BufferMeta original_logits = CopyToHost<DataType>(logits);

  // 调用kernel
  ApplyTokenBitmaskInplace<DataType>(static_cast<DataType*>(logits.data_ptr),
                                     static_cast<const int32_t*>(bitmask.data_ptr), nullptr, vocab_size, logits_stride,
                                     bitmask_stride, batch_size, stream);

  CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

  // 验证结果
  BufferMeta result_logits = CopyToHost<DataType>(logits);
  DataType* original_ptr = static_cast<DataType*>(original_logits.data_ptr);
  DataType* result_ptr = static_cast<DataType*>(result_logits.data_ptr);

  // 验证batch 0: 偶数位置应该被mask，奇数位置保持不变
  for (int i = 0; i < vocab_size; i++) {
    int batch0_idx = 0 * vocab_size + i;
    if (i % 2 == 0) {
      // 偶数位置应该被mask为负无穷
      EXPECT_TRUE(std::isinf(static_cast<float>(result_ptr[batch0_idx])) &&
                  static_cast<float>(result_ptr[batch0_idx]) < 0)
          << "Batch 0, position " << i << " should be masked (negative infinity)";
    } else {
      // 奇数位置应该保持不变
      EXPECT_EQ(static_cast<float>(result_ptr[batch0_idx]), static_cast<float>(original_ptr[batch0_idx]))
          << "Batch 0, position " << i << " should remain unchanged";
    }
  }

  // 验证batch 1: 奇数位置应该被mask，偶数位置保持不变
  for (int i = 0; i < vocab_size; i++) {
    int batch1_idx = 1 * vocab_size + i;
    if (i % 2 == 1) {
      // 奇数位置应该被mask为负无穷
      EXPECT_TRUE(std::isinf(static_cast<float>(result_ptr[batch1_idx])) &&
                  static_cast<float>(result_ptr[batch1_idx]) < 0)
          << "Batch 1, position " << i << " should be masked (negative infinity)";
    } else {
      // 偶数位置应该保持不变
      EXPECT_EQ(static_cast<float>(result_ptr[batch1_idx]), static_cast<float>(original_ptr[batch1_idx]))
          << "Batch 1, position " << i << " should remain unchanged";
    }
  }

  // 清理内存
  DeleteBuffer(result_logits);
  DeleteBuffer(original_logits);
  DeleteBuffer(bitmask);
  DeleteBuffer(cpu_bitmask);
  DeleteBuffer(logits);
}

TEST_F(LlamaNvidiaSamplersTestSuit, ApplyTokenBitmaskInplaceFloatTest) {
  using DataType = float;

  // 测试参数 - 使用batch_size=2来验证多batch独立处理
  int32_t batch_size = 2;
  int32_t vocab_size =
      32;  // 验证vocab_size为32的情况下，测试更复杂的掩码模式（32正好是一个int32的位数，便于测试完整的位掩码）
  int32_t logits_stride = vocab_size;

  // 计算bitmask步长：每个int32可以存储32个bit，所以需要(vocab_size + 31) / 32个int32来存储所有vocab的掩码
  int32_t bitmask_stride = (vocab_size + 31) / 32;

  // 创建logits数据 - 扩展范围包含负值以验证负值掩码场景
  BufferMeta logits = CreateBuffer<DataType>(
      MemoryType::MEMORY_GPU, {static_cast<size_t>(batch_size), static_cast<size_t>(vocab_size)}, true, -1.5, 1.5);

  // 创建bitmask数据：为每个batch设置不同的掩码模式
  BufferMeta cpu_bitmask = CreateBuffer<int32_t>(
      MemoryType::MEMORY_CPU_PINNED, {static_cast<size_t>(batch_size), static_cast<size_t>(bitmask_stride)});
  int32_t* bitmask_ptr = static_cast<int32_t*>(cpu_bitmask.data_ptr);

  // batch 0: mask前16位 (0xFFFF0000)
  bitmask_ptr[0] = 0xFFFF0000;
  // batch 1: mask后16位 (0x0000FFFF)
  bitmask_ptr[1] = 0x0000FFFF;

  BufferMeta bitmask = CopyToDevice<int32_t>(cpu_bitmask);

  // 复制原始logits用于验证
  BufferMeta original_logits = CopyToHost<DataType>(logits);

  // 调用kernel
  ApplyTokenBitmaskInplace<DataType>(static_cast<DataType*>(logits.data_ptr),
                                     static_cast<const int32_t*>(bitmask.data_ptr), nullptr, vocab_size, logits_stride,
                                     bitmask_stride, batch_size, stream);

  CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));

  // 验证结果
  BufferMeta result_logits = CopyToHost<DataType>(logits);
  DataType* original_ptr = static_cast<DataType*>(original_logits.data_ptr);
  DataType* result_ptr = static_cast<DataType*>(result_logits.data_ptr);

  // 验证batch 0: 前16位应该被mask，后16位保持不变
  for (int i = 0; i < vocab_size; i++) {
    int batch0_idx = 0 * vocab_size + i;
    if (i < 16) {
      // 前16位应该被mask为负无穷
      EXPECT_TRUE(std::isinf(result_ptr[batch0_idx]) && result_ptr[batch0_idx] < 0)
          << "Batch 0, position " << i << " should be masked (negative infinity)";
    } else {
      // 后16位应该保持不变
      EXPECT_EQ(result_ptr[batch0_idx], original_ptr[batch0_idx])
          << "Batch 0, position " << i << " should remain unchanged";
    }
  }

  // 验证batch 1: 后16位应该被mask，前16位保持不变
  for (int i = 0; i < vocab_size; i++) {
    int batch1_idx = 1 * vocab_size + i;
    if (i >= 16) {
      // 后16位应该被mask为负无穷
      EXPECT_TRUE(std::isinf(result_ptr[batch1_idx]) && result_ptr[batch1_idx] < 0)
          << "Batch 1, position " << i << " should be masked (negative infinity)";
    } else {
      // 前16位应该保持不变
      EXPECT_EQ(result_ptr[batch1_idx], original_ptr[batch1_idx])
          << "Batch 1, position " << i << " should remain unchanged";
    }
  }

  // 清理内存
  DeleteBuffer(result_logits);
  DeleteBuffer(original_logits);
  DeleteBuffer(bitmask);
  DeleteBuffer(cpu_bitmask);
  DeleteBuffer(logits);
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
