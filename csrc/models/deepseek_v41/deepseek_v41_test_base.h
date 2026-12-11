/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <numeric>

#include "device/nvidia/cuda_utils.h"
#include "models/deepseek_v4/deepseek_v4_test_base.h"
#include "models/deepseek_v41/deepseek_v41_model.h"

namespace ksana_llm {

class DeepSeekV41TestBase : public DeepSeekV4TestBaseT<DeepSeekV41Model> {
 protected:
  void SetUp() override {
    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess || device_count <= kDeviceId) {
      GTEST_SKIP() << "DeepSeekV41 forward requires a visible CUDA device; device_count=" << device_count
                   << ", CUDA status=" << cudaGetErrorString(status);
    }
    cudaDeviceProp properties{};
    ASSERT_EQ(cudaGetDeviceProperties(&properties, kDeviceId), cudaSuccess);
    const int sm = properties.major * 10 + properties.minor;
    if (sm != 90) {
      GTEST_SKIP() << "DeepSeekV41 forward requires SM90; current device is SM" << sm;
    }
    SetDevice(kDeviceId);
    model_path_ = "/model/DeepSeek-V4.1-Flash-3L-31404";
    // The 3-layer V4.1 fixture lives outside this repository (CI mounts it at /model). Without it
    // Environment::ParseConfig has nothing to read and the fixture dies with "model_config not
    // initialized" instead of reporting a missing external fixture, so skip by convention here --
    // the host-only cases in the same binaries still run.
    if (!std::filesystem::exists(model_path_)) {
      GTEST_SKIP() << "DeepSeek-V4.1 3-layer checkpoint not found at " << model_path_
                   << "; set up the fixture (see SKIP_TEST_IF_MODEL_NOT_FOUND) to run this forward";
    }
    Initialize();
  }

  virtual void CheckPrefill(DeepSeekV41Model& /*model*/, const std::vector<int>& /*input_ids*/) {}

  void RunForward(const std::vector<int>& input_ids = kInputIds) {
    CheckModelPathOrSkip();
    if (HasFatalFailure() || IsSkipped()) return;

    ASSERT_NE(std::dynamic_pointer_cast<DeepSeekV41Config>(model_config), nullptr);
    std::shared_ptr<BaseWeight> weight;
    auto model = CreateModel(&weight);
    ASSERT_FALSE(HasFailure());

    std::vector<FlexibleCachedCopyTask> flex_tasks;
    EmbeddingSlice embedding_slice;
    auto forward_reqs = BuildContextDecodeReqs(input_ids, &flex_tasks, &embedding_slice);
    // Prefill populates the KV cache before decode reuses the same request and compressor slot.
    forward_reqs.resize(1);
    auto& req = forward_reqs.front();
    if (swa_block_group_) {
      const int block_num = (input_ids.size() + 1 + runtime_config.attn_backend_config.block_token_num - 1) /
                            runtime_config.attn_backend_config.block_token_num;
      // Encoder replay reserves physical SWA block 0 for its zero row.
      const int first_block = runtime_config.enable_swa_encoder_replay ? 1 : 0;
      ASSERT_LE(first_block + block_num, swa_block_group_->GetBlockAllocatorGroupConfig().device_block_num);
      req.swa_kv_cache_blocks.resize(block_num);
      req.swa_kv_cache_block_idx_offsets.resize(block_num);
      std::iota(req.swa_kv_cache_blocks.begin(), req.swa_kv_cache_blocks.end(), first_block);
      std::iota(req.swa_kv_cache_block_idx_offsets.begin(), req.swa_kv_cache_block_idx_offsets.end(), 0);
    }

    std::vector<std::vector<int>> prefill_tokens;
    RunMainForwardAndSample(model, weight, forward_reqs, input_ids, &prefill_tokens);
    ASSERT_FALSE(HasFailure());
    ASSERT_EQ(prefill_tokens.size(), 1u);
    ASSERT_EQ(prefill_tokens.front().size(), 1u);
    EXPECT_GE(prefill_tokens[0][0], 0);
    EXPECT_LT(prefill_tokens[0][0], model_config->vocab_size);
    CheckPrefill(*model, input_ids);
    ASSERT_FALSE(HasFailure());

    req.infer_stage = InferStage::kDecode;
    req.kv_cached_token_num = req.forwarding_tokens->size();
    req.forwarding_tokens->push_back(prefill_tokens[0][0]);
    std::vector<std::vector<int>> decode_tokens;
    RunMainForwardAndSample(model, weight, forward_reqs, *req.forwarding_tokens, &decode_tokens);
    ASSERT_FALSE(HasFailure());
    ASSERT_EQ(decode_tokens.size(), 1u);
    ASSERT_EQ(decode_tokens.front().size(), 1u);
    EXPECT_GE(decode_tokens[0][0], 0);
    EXPECT_LT(decode_tokens[0][0], model_config->vocab_size);
    std::cout << fmt::format("V4.1 forward: prefill_token={}, decode_token={}", prefill_tokens[0][0],
                             decode_tokens[0][0])
              << std::endl;

    Finalize(model, weight);
  }
};

}  // namespace ksana_llm
