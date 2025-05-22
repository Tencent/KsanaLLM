/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <stdlib.h>
#include <atomic>
#include <filesystem>

#include "ksana_llm/cache_manager/direct_cache_manager.h"
#include "ksana_llm/models/deepseek_v3/deepseek_v3_model.h"
#include "ksana_llm/models/deepseek_v3/deepseek_v3_weight.h"
#include "ksana_llm/runtime/layer_progress_tracker.h"
#include "ksana_llm/runtime/llm_runtime.h"
#include "ksana_llm/samplers/sampler.h"
#include "ksana_llm/utils/get_custom_weight_name.h"
#include "ksana_llm/utils/memory_allocator.h"
#include "ksana_llm/utils/search_path.h"
#include "ksana_llm/utils/singleton.h"
#include "test.h"

#include "ksana_llm/utils/gguf_file_tensor_loader.h"
#include "ksana_llm/utils/pytorch_file_tensor_loader.h"
#include "ksana_llm/utils/safetensors_file_tensor_loader.h"

using namespace ksana_llm;

class AttnDpCommunicatorTest : public testing::Test {
 protected:
  ModelConfig model_config;
  std::shared_ptr<BlockAllocatorGroupInterface> block_allocator_group;
  std::shared_ptr<DirectCacheManager> cache_manager{nullptr};
  std::shared_ptr<Context> context{nullptr};

  const size_t tensor_parallel_size = 2;
  const size_t attn_data_parallel_size = 2;
  const size_t hidden_size = 128;
  const size_t total_token_num = 16;
  std::atomic<uint32_t> mutext = 0ul;

 protected:
  void SetUp() override {
    InitLoguru();

    context = std::make_shared<Context>(tensor_parallel_size, attn_data_parallel_size);
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../../examples/llama7b/ksana_llm.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();

    const auto& env = Singleton<Environment>::GetInstance();
    env->ParseConfig(config_path);
    env->SetAttnDataParallelSize(attn_data_parallel_size);
    env->SetTensorParallelSize(tensor_parallel_size);
    env->GetModelConfig("", model_config);

    BlockManagerConfig block_manager_config;
    env->InitializeBlockManagerConfig();
    env->GetBlockManagerConfig(block_manager_config);

    block_manager_config.device_allocator_config.blocks_num = 32;
    block_manager_config.host_allocator_config.blocks_num = block_manager_config.device_allocator_config.blocks_num;

    BlockAllocatorGroupConfig group_config;
    group_config.devices = {0};
    group_config.device_block_num = block_manager_config.device_allocator_config.blocks_num;
    group_config.host_block_num = block_manager_config.host_allocator_config.blocks_num;
    group_config.block_size = block_manager_config.device_allocator_config.block_size;

    BlockAllocatorManagerConfig block_allocator_manager_config;
    block_allocator_manager_config[1] = group_config;

    std::shared_ptr<MemoryAllocatorInterface> memory_allocator_ = std::make_shared<MemoryAllocator>();
    BlockAllocatorManager block_allocator_manager(block_allocator_manager_config, memory_allocator_, context);
    block_allocator_group = block_allocator_manager.GetBlockAllocatorGroup(1);

    CacheManagerConfig cache_manager_config;
    cache_manager_config.block_token_num = block_manager_config.device_allocator_config.block_token_num;
    cache_manager_config.tensor_para_size = tensor_parallel_size;
    cache_manager = std::make_shared<DirectCacheManager>(cache_manager_config, block_allocator_group);
  }

  void CheckTestCondition() {
    int device_count;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (static_cast<size_t>(device_count) != tensor_parallel_size) {
      GTEST_SKIP() << "Device count " << device_count << " is not equal " << tensor_parallel_size << ", skip.";
    }
  }

  template <typename T>
  void PrepareInputTest(const size_t tp_size) {
    std::vector<std::vector<Tensor>> dp_input_buffer_tensors(tp_size);
    std::vector<std::vector<Tensor>> hidden_buffer_tensors(tp_size);

    DataType data_type = TYPE_BF16;
    if (std::is_same<T, float>::value) {
      data_type = TYPE_FP32;
    } else if (std::is_same<T, bfloat16>::value) {
      data_type = TYPE_BF16;
    } else if (std::is_same<T, float16>::value) {
      data_type = TYPE_FP16;
    }

    // dp0: prefill range [0, 8), decode range [10, 12)
    // dp1: prefill range [8, 10), decode range [12, 16)
    std::vector<int> dp_token_offset = {0, 8, 10, 12, 8, 10, 12, 16};
    std::vector<int> dp_token_gather_offset = {0, 8, 8, 10, 10, 12, 12, 16};

    for (size_t device_id = 0; device_id < tp_size; ++device_id) {
      CUDA_CHECK(cudaSetDevice(device_id));
      std::vector<Tensor> dp_input_buffer_tensors_device;
      std::vector<Tensor> hidden_buffer_tensors_device;
      std::vector<T> hidden_buffer_tensors_cpu_data(total_token_num * hidden_size);

      Tensor hidden_tensor =
          Tensor(MemoryLocation::LOCATION_DEVICE, data_type, {total_token_num, hidden_size}, device_id);
      for (size_t i = 0; i < total_token_num * hidden_size; ++i) {
        hidden_buffer_tensors_cpu_data[i] = static_cast<T>(std::sin(i));
      }
      T* hidden_buffer_tensors_gpu_data = hidden_tensor.GetPtr<T>();
      CUDA_CHECK(cudaMemcpy(hidden_buffer_tensors_gpu_data, hidden_buffer_tensors_cpu_data.data(),
                            total_token_num * hidden_size * sizeof(T), cudaMemcpyHostToDevice));
      hidden_buffer_tensors_device.push_back(hidden_tensor);

      Tensor dp_input_tensor =
          Tensor(MemoryLocation::LOCATION_DEVICE, data_type, {total_token_num, hidden_size}, device_id);
      dp_input_buffer_tensors_device.push_back(dp_input_tensor);

      PerfProfiler perf_profiler;
      BufferManager buffer_mgr;
      buffer_mgr.SetRank(device_id);
      ModelBuffers model_buffer;
      model_buffer.Init(context, device_id, model_config, false, &buffer_mgr);
      ForwardingContext<T> forwarding_context;
      forwarding_context.Init(context, device_id, model_config, context->pipeline_config_, model_buffer.buffers_.get(),
                              &buffer_mgr, nullptr);

      size_t each_attn_dp_group_size = tp_size / attn_data_parallel_size;
      forwarding_context.model_input_->attn_dp_group_id_ = device_id / each_attn_dp_group_size;
      forwarding_context.model_input_->attn_dp_group_size_ = attn_data_parallel_size;
      forwarding_context.model_input_->attn_dp_group_offsets_ = dp_token_offset;
      forwarding_context.model_input_->attn_dp_group_gather_offsets_ = dp_token_gather_offset;
      forwarding_context.perf_profiler_ = &perf_profiler;

      std::shared_ptr<AttnDpCommunicator<T>> attn_dp_communicator = std::make_shared<AttnDpCommunicator<T>>();
      attn_dp_communicator->PrepareInput(dp_input_buffer_tensors_device, hidden_buffer_tensors_device,
                                         forwarding_context);
      CUDA_CHECK(cudaDeviceSynchronize());
      size_t attn_dp_group_id = forwarding_context.model_input_->attn_dp_group_id_;
      size_t group_token_num = dp_token_offset[attn_dp_group_id * 4 + 1] - dp_token_offset[attn_dp_group_id * 4 + 0] +
                               dp_token_offset[attn_dp_group_id * 4 + 3] - dp_token_offset[attn_dp_group_id * 4 + 2];
      EXPECT_EQ(hidden_buffer_tensors_device[0].shape[0], group_token_num);

      std::vector<T> dp_input_buffer_tensors_cpu_data(group_token_num * hidden_size);
      T* dp_input_buffer_tensors_gpu_data = hidden_buffer_tensors_device[0].GetPtr<T>();
      CUDA_CHECK(cudaMemcpy(dp_input_buffer_tensors_cpu_data.data(), dp_input_buffer_tensors_gpu_data,
                            group_token_num * hidden_size * sizeof(T), cudaMemcpyDeviceToHost));

      int prefill_beg = dp_token_offset[attn_dp_group_id * 4 + 0];
      int prefill_end = dp_token_offset[attn_dp_group_id * 4 + 1];
      int decode_beg = dp_token_offset[attn_dp_group_id * 4 + 2];
      int decode_end = dp_token_offset[attn_dp_group_id * 4 + 3];
      CUDA_CHECK(cudaDeviceSynchronize());
      // check prefill
      for (int i = prefill_beg; i < prefill_end; ++i) {
        for (size_t j = 0; j < hidden_size; ++j) {
          EXPECT_EQ(static_cast<float>(dp_input_buffer_tensors_cpu_data[(i - prefill_beg) * hidden_size + j]),
                    static_cast<float>(hidden_buffer_tensors_cpu_data[i * hidden_size + j]));
        }
      }
      // check decode
      for (int i = decode_beg; i < decode_end; ++i) {
        for (size_t j = 0; j < hidden_size; ++j) {
          EXPECT_EQ(
              static_cast<float>(
                  dp_input_buffer_tensors_cpu_data[(i - decode_beg + (prefill_end - prefill_beg)) * hidden_size + j]),
              static_cast<float>(hidden_buffer_tensors_cpu_data[i * hidden_size + j]));
        }
      }

      cudaEvent_t start, stop;
      CUDA_CHECK(cudaEventCreate(&start));
      CUDA_CHECK(cudaEventCreate(&stop));
      if (device_id == 0) {
        size_t run_times = 10;
        float duration_ms = 0;
        CUDA_CHECK(
            cudaEventRecord(start, forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_].Get()));
        for (size_t i = 0; i < run_times; ++i) {
          attn_dp_communicator->PrepareInput(dp_input_buffer_tensors_device, hidden_buffer_tensors_device,
                                             forwarding_context);
        }
        CUDA_CHECK(
            cudaEventRecord(stop, forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_].Get()));
        CUDA_CHECK(
            cudaStreamSynchronize(forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_].Get()));
        cudaEventElapsedTime(&duration_ms, start, stop);
        float avg_time = duration_ms / run_times;
        std::cout << "PrepareInput average time: " << avg_time << " ms" << std::endl;
      }

      CUDA_CHECK(cudaEventDestroy(stop));
      CUDA_CHECK(cudaEventDestroy(start));
    }
  }

  template <typename T>
  void RunReorderOutputThread(const size_t device_id, const size_t tp_size, const size_t attn_dp_size,
                              const int group_size, Tensor* reduce_buffer_tensors, Tensor* hidden_buffer_tensors,
                              Tensor* dp_input_buffer_tensors, size_t* dp_token_num, int* dp_token_offset,
                              int* dp_token_gather_offset, bool is_perf_test) {
    CUDA_CHECK(cudaSetDevice(device_id));
    for (size_t i = 0; i < tp_size; i++) {
      if (i != device_id) {
        auto err = cudaDeviceEnablePeerAccess(static_cast<int>(i), 0);
        if (err != cudaErrorPeerAccessAlreadyEnabled) {
          CUDA_CHECK(err);
        }
      }
    }

    mutext++;
    while (mutext != tp_size) {
    }

    PerfProfiler perf_profiler;
    BufferManager buffer_mgr;
    buffer_mgr.SetRank(device_id);
    ModelBuffers model_buffer;
    model_buffer.Init(context, device_id, model_config, false, &buffer_mgr);
    ForwardingContext<T> forwarding_context;
    forwarding_context.Init(context, device_id, model_config, context->pipeline_config_, model_buffer.buffers_.get(),
                            &buffer_mgr, nullptr);

    std::vector<int> dp_token_offset_vec(attn_dp_size * 4, 0);
    memcpy(dp_token_offset_vec.data(), dp_token_offset, dp_token_offset_vec.size() * sizeof(int));

    std::vector<int> dp_token_gather_offset_vec(attn_dp_size * 4, 0);
    memcpy(dp_token_gather_offset_vec.data(), dp_token_gather_offset, dp_token_gather_offset_vec.size() * sizeof(int));

    size_t each_attn_dp_group_size = tp_size / attn_dp_size;
    forwarding_context.model_input_->attn_dp_group_id_ = device_id / group_size;
    forwarding_context.model_input_->attn_dp_group_size_ = attn_dp_size;
    forwarding_context.model_input_->attn_dp_group_offsets_ = dp_token_offset_vec;
    forwarding_context.model_input_->attn_dp_group_gather_offsets_ = dp_token_gather_offset_vec;
    forwarding_context.perf_profiler_ = &perf_profiler;
    forwarding_context.rank_ = device_id;

    std::shared_ptr<AttnDpCommunicator<T>> attn_dp_communicator = std::make_shared<AttnDpCommunicator<T>>();

    std::vector<Tensor> reduce_buffer_tensors_vec = {*reduce_buffer_tensors};
    std::vector<Tensor> hidden_buffer_tensors_vec = {*hidden_buffer_tensors};
    std::vector<Tensor> dp_input_buffer_tensors_vec = {*dp_input_buffer_tensors};

    attn_dp_communicator->ReorderOutput(reduce_buffer_tensors_vec, hidden_buffer_tensors_vec,
                                        dp_input_buffer_tensors_vec, forwarding_context);
    CUDA_CHECK(cudaDeviceSynchronize());

    mutext--;
    while (mutext != 0) {
    }

    if (is_perf_test && device_id == 0) {
      cudaEvent_t start, stop;
      CUDA_CHECK(cudaEventCreate(&start));
      CUDA_CHECK(cudaEventCreate(&stop));
      size_t run_times = 10;
      float duration_ms = 0;
      CUDA_CHECK(
          cudaEventRecord(start, forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_].Get()));
      for (size_t i = 0; i < run_times; ++i) {
        attn_dp_communicator->ReorderOutput(reduce_buffer_tensors_vec, hidden_buffer_tensors_vec,
                                            dp_input_buffer_tensors_vec, forwarding_context);
      }
      CUDA_CHECK(
          cudaEventRecord(stop, forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_].Get()));
      CUDA_CHECK(
          cudaStreamSynchronize(forwarding_context.context_->GetComputeStreams()[forwarding_context.rank_].Get()));
      cudaEventElapsedTime(&duration_ms, start, stop);
      float avg_time = duration_ms / run_times;
      std::cout << "ReorderOutput average time: " << avg_time << " ms" << std::endl;
    }

    for (size_t i = 0; i < tp_size; ++i) {
      if (i != device_id) {
        CUDA_CHECK(cudaDeviceDisablePeerAccess(static_cast<int>(i)));
      }
    }
  }

  template <typename T>
  void ReorderOutputTest(const size_t tp_size) {
    std::vector<std::vector<Tensor>> dp_input_buffer_tensors;
    std::vector<std::vector<Tensor>> hidden_buffer_tensors;
    std::vector<std::vector<Tensor>> reduce_buffer_tensors;

    DataType data_type = TYPE_BF16;
    if (std::is_same<T, float>::value) {
      data_type = TYPE_FP32;
    } else if (std::is_same<T, bfloat16>::value) {
      data_type = TYPE_BF16;
    } else if (std::is_same<T, float16>::value) {
      data_type = TYPE_FP16;
    }

    std::vector<int> dp_token_offset = {0, 8, 10, 12, 8, 10, 12, 16};
    std::vector<int> dp_token_gather_offset = {0, 8, 8, 10, 10, 12, 12, 16};
    std::vector<size_t> dp_token_num = {10, 6};
    std::vector<std::shared_ptr<std::thread>> run_threads;
    size_t each_attn_dp_group_size = tp_size / attn_data_parallel_size;

    for (size_t device_id = 0; device_id < tp_size; ++device_id) {
      CUDA_CHECK(cudaSetDevice(device_id));
      std::vector<Tensor> dp_input_buffer_tensors_device;
      std::vector<Tensor> hidden_buffer_tensors_device;
      std::vector<Tensor> reduce_buffer_tensors_device;
      std::vector<T> hidden_buffer_tensors_cpu_data(total_token_num * hidden_size);
      Tensor hidden_tensor =
          Tensor(MemoryLocation::LOCATION_DEVICE, data_type, {total_token_num, hidden_size}, device_id);
      for (size_t i = 0; i < total_token_num * hidden_size; ++i) {
        hidden_buffer_tensors_cpu_data[i] = static_cast<T>(std::sin(i));
      }
      T* hidden_buffer_tensors_gpu_data = hidden_tensor.GetPtr<T>();
      CUDA_CHECK(cudaMemcpy(hidden_buffer_tensors_gpu_data, hidden_buffer_tensors_cpu_data.data(),
                            total_token_num * hidden_size * sizeof(T), cudaMemcpyHostToDevice));
      hidden_buffer_tensors_device.push_back(hidden_tensor);

      Tensor dp_input_tensor =
          Tensor(MemoryLocation::LOCATION_DEVICE, data_type, {total_token_num, hidden_size}, device_id);
      dp_input_buffer_tensors_device.push_back(dp_input_tensor);

      Tensor reduce_tensor =
          Tensor(MemoryLocation::LOCATION_DEVICE, data_type, {total_token_num, hidden_size}, device_id);
      reduce_buffer_tensors_device.push_back(reduce_tensor);

      dp_input_buffer_tensors.push_back(dp_input_buffer_tensors_device);
      hidden_buffer_tensors.push_back(hidden_buffer_tensors_device);
      reduce_buffer_tensors.push_back(reduce_buffer_tensors_device);
    }

    for (size_t device_id = 0; device_id < tp_size; ++device_id) {
      run_threads.emplace_back(std::shared_ptr<std::thread>(new std::thread(
          &AttnDpCommunicatorTest::RunReorderOutputThread<T>, this, device_id, tp_size, attn_data_parallel_size,
          each_attn_dp_group_size, reduce_buffer_tensors[device_id].data(), hidden_buffer_tensors[device_id].data(),
          dp_input_buffer_tensors[device_id].data(), dp_token_num.data(), dp_token_offset.data(),
          dp_token_gather_offset.data(), /*is perf test*/ false)));
    }
    for (size_t device_id = 0; device_id < tp_size; ++device_id) {
      run_threads[device_id]->join();
    }

    std::vector<std::vector<T>> hidden_buffer_tensors_cpu_data;
    for (size_t i = 0; i < tp_size; ++i) {
      std::vector<T> hidden_buffer_tensors_cpu_data_device(total_token_num * hidden_size);
      T* hidden_buffer_tensors_gpu_data = hidden_buffer_tensors[i][0].GetPtr<T>();
      CUDA_CHECK(cudaMemcpy(hidden_buffer_tensors_cpu_data_device.data(), hidden_buffer_tensors_gpu_data,
                            total_token_num * hidden_size * sizeof(T), cudaMemcpyDeviceToHost));
      hidden_buffer_tensors_cpu_data.push_back(hidden_buffer_tensors_cpu_data_device);
    }

    for (size_t i = 0; i < tp_size; ++i) {
      for (size_t j = 0; j < total_token_num * hidden_size; ++j) {
        if (i != 0) {
          EXPECT_EQ(static_cast<float>(hidden_buffer_tensors_cpu_data[i][j]),
                    static_cast<float>(hidden_buffer_tensors_cpu_data[0][j]));
        }
      }
    }
  }
};

TEST_F(AttnDpCommunicatorTest, PrepareInputFloatTest) {
  CheckTestCondition();
  PrepareInputTest<float>(tensor_parallel_size);
}

TEST_F(AttnDpCommunicatorTest, PrepareInputFloat16Test) {
  CheckTestCondition();
  PrepareInputTest<float16>(tensor_parallel_size);
}

TEST_F(AttnDpCommunicatorTest, PrepareInputBFloat16Test) {
  CheckTestCondition();
  PrepareInputTest<bfloat16>(tensor_parallel_size);
}

TEST_F(AttnDpCommunicatorTest, ReorderOutputFloatTest) {
  CheckTestCondition();
  ReorderOutputTest<float>(tensor_parallel_size);
}

TEST_F(AttnDpCommunicatorTest, ReorderOutputFloat16Test) {
  CheckTestCondition();
  ReorderOutputTest<float16>(tensor_parallel_size);
}

TEST_F(AttnDpCommunicatorTest, ReorderOutputBFloat16Test) {
  CheckTestCondition();
  ReorderOutputTest<bfloat16>(tensor_parallel_size);
}
