/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/layer_test_base.h"

#include "layers/add_layer.h"
#include "layers/add_norm_layer.h"
#include "layers/all_reduce_residual_add_norm_layer.h"
#include "layers/assemble_tokens_hidden_layer.h"
#include "layers/emb_lookup_layer.h"
#include "layers/input_refit_layer.h"
#include "layers/nccl_all_reduce_sum_layer.h"

namespace ksana_llm {

#ifdef ENABLE_CUDA
TEST_F(LayerTest, NativeNcclSumWithUnactivatedLparThreshold) {
  int count = 0;
  GetDeviceCount(&count);
  if (count < 2) GTEST_SKIP() << "Native NCCL SUM regression needs two GPUs";
  const char* original = std::getenv("KSANA_LPAR_THRESHOLD");
  const bool present = original != nullptr;
  const std::string saved = present ? original : "";
  // Exercise actual BF16 SUM above each inherited numeric threshold. No LPAR
  // policy has been activated, so both architectures must keep native NCCL.
  for (const char* threshold : {"0", "2"}) {
    setenv("KSANA_LPAR_THRESHOLD", threshold, 1);
    // A newly created communicator group needs its own bootstrap identity.
    const auto uid = GenerateNCCLUniqueID();
    std::vector<std::thread> threads;
    for (int rank = 0; rank < 2; ++rank) {
      threads.emplace_back([&, rank] {
        SetDevice(rank);
        auto context = std::make_shared<Context>();
        context->global = std::make_shared<GlobalContext>(2, 1, 1, Singleton<Environment>::GetInstance());
        context->device = std::make_shared<DeviceContext>(2);
        context->device->ext->InitNcclParam(uid);
        RuntimeConfig config;
        config.inter_data_type = TYPE_BF16;
        config.enable_cuda_graph = true;
        Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {16});
        Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {16});
        std::vector<bfloat16> host(16, static_cast<bfloat16>(rank + 1));
        auto& stream = context->device->GetPrimaryComputeStream();
        MemcpyAsync(input.GetPtr<void>(), host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
        StreamSynchronize(stream);
        NcclAllReduceSumLayer layer;
        EXPECT_TRUE(layer.Init({}, config, context, rank).OK());
        EXPECT_TRUE(layer.Forward(&input, &output).OK());
        StreamSynchronize(context->device->GetCommStream());
        MemcpyAsync(host.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, stream);
        StreamSynchronize(stream);
        for (auto value : host) EXPECT_FLOAT_EQ(static_cast<float>(value), 3.0f);
#  if defined(HAS_SM120) || defined(HAS_SM120A)
        // The installed policy must still forbid a hidden SUM above threshold.
        layer.SetLparGuard(true, 2);
        EXPECT_EQ(layer.Forward(&input, &output).GetCode(), RET_INVALID_ARGUMENT);
#  endif
      });
    }
    for (auto& thread : threads) thread.join();
  }
  if (present)
    setenv("KSANA_LPAR_THRESHOLD", saved.c_str(), 1);
  else
    unsetenv("KSANA_LPAR_THRESHOLD");
}
#endif

#ifndef ENABLE_DCU
TEST_F(LayerTest, AddLayerTest) {
#  ifndef ENABLE_TOPS

  constexpr int kDeviceRank = 0;
  using dtype = half_float::half;

  // 初始化tensor
  Tensor input, bias_a, bias_b;
  std::vector<Tensor> output(1);
  input = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {32, 64});
  bias_a = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {32, 64});
  bias_b = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {1, 4, 16});
  output[0] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {32, 64});

  // 赋初值并拷贝到device
  std::vector<dtype> input_host(input.GetElementNumber());
  std::vector<dtype> bias_a_host(bias_a.GetElementNumber());
  std::vector<dtype> bias_b_host(bias_b.GetElementNumber());
  std::default_random_engine eng;
  std::uniform_real_distribution<float> random_range(-1, 1);
  for (size_t i = 0; i < input.GetElementNumber(); ++i) {
    input_host[i] = static_cast<dtype>(random_range(eng));
  }
  MemcpyAsync(input.GetPtr<void>(), input_host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  for (size_t i = 0; i < bias_a.GetElementNumber(); ++i) {
    bias_a_host[i] = static_cast<dtype>(random_range(eng));
  }
  MemcpyAsync(bias_a.GetPtr<void>(), bias_a_host.data(), bias_a.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  for (size_t i = 0; i < bias_b.GetElementNumber(); ++i) {
    bias_b_host[i] = static_cast<dtype>(random_range(eng));
  }
  MemcpyAsync(bias_b.GetPtr<void>(), bias_b_host.data(), bias_b.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  // 测试相同shape
  AddLayer add_layer = AddLayer();
  ASSERT_TRUE(add_layer.Init({}, runtime_config, context_, kDeviceRank).OK());
  ASSERT_TRUE(add_layer.Forward(&input, &bias_a, &output[0]).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  // 验证结果
  std::vector<dtype> output_host(output[0].GetElementNumber());
  MemcpyAsync(output_host.data(), output[0].GetPtr<void>(), output[0].GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  for (size_t i = 0; i < output[0].GetElementNumber(); ++i) {
    EXPECT_FLOAT_EQ(output_host[i], input_host[i] + bias_a_host[i]);
  }

  // 测试broadcast shape
  ASSERT_TRUE(add_layer.Forward(&input, &bias_b, &output[0]).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  // 验证结果
  MemcpyAsync(output_host.data(), output[0].GetPtr<void>(), output[0].GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  const size_t bias_b_elements = bias_b.GetElementNumber();
  for (size_t i = 0; i < output[0].GetElementNumber(); ++i) {
    EXPECT_FLOAT_EQ(output_host[i], input_host[i] + bias_b_host[i % bias_b_elements]);
  }
#  endif
}

#else
TEST_F(LayerTest, DcuAddLayerSupportsRowBiasAndRejectsLegacyRankThreeBias) {
  using dtype = half_float::half;
  Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {2, 4});
  Tensor row_bias(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {1, 4});
  Tensor rank_three_bias(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {1, 2, 2});
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {2, 4});
  std::vector<dtype> input_host(8);
  std::vector<dtype> bias_host(4);
  for (size_t i = 0; i < input_host.size(); ++i) input_host[i] = static_cast<dtype>(i);
  for (size_t i = 0; i < bias_host.size(); ++i) bias_host[i] = static_cast<dtype>(i + 1);
  MemcpyAsync(input.GetPtr<void>(), input_host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(row_bias.GetPtr<void>(), bias_host.data(), row_bias.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());
  AddLayer layer;
  ASSERT_TRUE(layer.Init({}, runtime_config, context_, 0).OK());
  std::vector<dtype> actual(input_host.size());
  auto copy_output = [&]() {
    MemcpyAsync(actual.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                context_->device->GetPrimaryComputeStream());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  };

  ASSERT_TRUE(layer.Forward(&input, &input, &output).OK());
  copy_output();
  for (size_t i = 0; i < actual.size(); ++i) EXPECT_FLOAT_EQ(actual[i], 2 * static_cast<float>(input_host[i]));
  ASSERT_TRUE(layer.Forward(&input, &row_bias, &output).OK());
  copy_output();
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_FLOAT_EQ(actual[i], static_cast<float>(input_host[i]) + static_cast<float>(bias_host[i % bias_host.size()]));
  }
  EXPECT_EQ(layer.Forward(&input, &rank_three_bias, &output).GetCode(), RET_INVALID_ARGUMENT);
}
#endif

namespace {
// Host fp32 references for the fused add-norm kernels (FP16 data).
// residual = input + residual; normed = norm(residual) * gamma,
// where norm is mean-subtracting LayerNorm or RMSNorm depending on is_layernorm.
struct AddNormHostRef {
  std::vector<float> residual;
  std::vector<float> normed;
};

AddNormHostRef ComputeAddNormRef(const std::vector<float>& input, const std::vector<float>& residual,
                                 const std::vector<float>& weight, size_t m, size_t n, float eps, bool is_layernorm) {
  AddNormHostRef ref;
  ref.residual.resize(m * n);
  ref.normed.resize(m * n);
  for (size_t r = 0; r < m; ++r) {
    float mean = 0.0f;
    float sq_sum = 0.0f;
    for (size_t c = 0; c < n; ++c) {
      const float sum = input[r * n + c] + residual[r * n + c];
      ref.residual[r * n + c] = sum;
      mean += sum;
      sq_sum += sum * sum;
    }
    mean /= static_cast<float>(n);
    const float ms = sq_sum / static_cast<float>(n);
    const float rstd = is_layernorm ? 1.0f / std::sqrt(ms - mean * mean + eps) : 1.0f / std::sqrt(ms + eps);
    for (size_t c = 0; c < n; ++c) {
      const float centered = is_layernorm ? (ref.residual[r * n + c] - mean) : ref.residual[r * n + c];
      ref.normed[r * n + c] = centered * rstd * weight[c];
    }
  }
  return ref;
}
}  // namespace

// AddNormLayer: FP16 correctness for both norm flavors plus the optional
// norm_type parameter; verifies the normed output and the in-place residual
// update, and the in-place (input == output) requirement.
TEST_F(LayerTest, AddNormLayerTest) {
#ifndef ENABLE_TOPS
  constexpr int kDeviceRank = 0;
  using dtype = half_float::half;

  const size_t m = 32;
  const size_t n = 64;
  const float eps = 1e-6f;

  // Random FP16 host data.
  std::default_random_engine eng;
  std::uniform_real_distribution<float> random_range(-1, 1);
  std::vector<float> input_f(m * n);
  std::vector<float> residual_f(m * n);
  std::vector<float> weight_f(n);
  for (size_t i = 0; i < m * n; ++i) {
    input_f[i] = random_range(eng);
    residual_f[i] = random_range(eng);
  }
  for (size_t i = 0; i < n; ++i) {
    weight_f[i] = random_range(eng);
  }

  auto run_and_check = [&](AddNormLayer& add_norm_layer, bool is_layernorm) {
    Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, n});
    Tensor residual(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, n});
    Tensor weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {n});
    std::vector<dtype> input_host(m * n);
    std::vector<dtype> residual_host(m * n);
    std::vector<dtype> weight_host(n);
    for (size_t i = 0; i < m * n; ++i) {
      input_host[i] = static_cast<dtype>(input_f[i]);
      residual_host[i] = static_cast<dtype>(residual_f[i]);
    }
    for (size_t i = 0; i < n; ++i) {
      weight_host[i] = static_cast<dtype>(weight_f[i]);
    }
    MemcpyAsync(input.GetPtr<void>(), input_host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    MemcpyAsync(residual.GetPtr<void>(), residual_host.data(), residual.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    MemcpyAsync(weight.GetPtr<void>(), weight_host.data(), weight.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());

    // In-place: output tensor must be the input tensor.
    EXPECT_TRUE(add_norm_layer.Forward(&input, &residual, &weight, &input).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    std::vector<dtype> normed_host(m * n);
    std::vector<dtype> residual_out_host(m * n);
    // Streamless Memcpy is an async copy on the default stream, so the CPU could
    // read partially-copied data. Issue the D2H copies on the compute stream
    // (ordered after pending kernels) and wait for completion before asserting.
    MemcpyAsync(normed_host.data(), input.GetPtr<void>(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                context_->device->GetPrimaryComputeStream());
    MemcpyAsync(residual_out_host.data(), residual.GetPtr<void>(), residual.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                context_->device->GetPrimaryComputeStream());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    const AddNormHostRef ref = ComputeAddNormRef(input_f, residual_f, weight_f, m, n, eps, is_layernorm);
    const float atol_norm = 2e-2f;
    const float atol_residual = 1e-2f;
    for (size_t i = 0; i < m * n; ++i) {
      EXPECT_NEAR(static_cast<float>(residual_out_host[i]), ref.residual[i], atol_residual) << "residual idx " << i;
      EXPECT_NEAR(static_cast<float>(normed_host[i]), ref.normed[i], atol_norm) << "normed idx " << i;
    }
  };

  // Case 1: legacy single-parameter Init -> default RMSNORM (backward compatibility).
  {
    AddNormLayer add_norm_layer;
    EXPECT_TRUE(add_norm_layer.Init({eps}, runtime_config, context_, kDeviceRank).OK());
    run_and_check(add_norm_layer, /*is_layernorm=*/false);
  }

  // Case 2: explicit RMSNORM, equivalent to the legacy default.
  {
    AddNormLayer add_norm_layer;
    EXPECT_TRUE(add_norm_layer.Init({eps, NormType::RMSNORM}, runtime_config, context_, kDeviceRank).OK());
    run_and_check(add_norm_layer, /*is_layernorm=*/false);
  }

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  // Case 3: LAYERNORM selects the mean-subtracting fused kernel.
  {
    AddNormLayer add_norm_layer;
    EXPECT_TRUE(add_norm_layer.Init({eps, NormType::LAYERNORM}, runtime_config, context_, kDeviceRank).OK());
    run_and_check(add_norm_layer, /*is_layernorm=*/true);
  }

  // Case 4: output must alias input (in-place requirement), otherwise it throws.
  {
    AddNormLayer add_norm_layer;
    EXPECT_TRUE(add_norm_layer.Init({eps, NormType::LAYERNORM}, runtime_config, context_, kDeviceRank).OK());
    Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, n});
    Tensor residual(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, n});
    Tensor weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {n});
    Tensor separate_output(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, n});
    EXPECT_ANY_THROW(add_norm_layer.Forward(&input, &residual, &weight, &separate_output));
  }
#endif
#endif
}

TEST_F(LayerTest, AssembleAcceptedTokensHiddenTest) {
#ifdef ENABLE_CUDA
  constexpr int kDeviceRank = 0;
  using dtype = half_float::half;
  using device_type = half;

  // 初始化tensor
  constexpr int batch_size = 2;
  constexpr size_t hidden_size = 1;
  Tensor input, accepted_tokens_idx;
  std::vector<Tensor> output(1);
  std::vector<int32_t> input_tokens_host = {2, 3};
  std::vector<int32_t> accepted_tokens_num_host = {2, 1};
  std::vector<size_t> accepted_tokens_idx_host;
  const size_t input_tokens_size = std::accumulate(input_tokens_host.begin(), input_tokens_host.end(), 0);
  const size_t accepted_tokens_size =
      std::accumulate(accepted_tokens_num_host.begin(), accepted_tokens_num_host.end(), 0);
  accepted_tokens_idx_host.reserve(accepted_tokens_size);
  int32_t input_token_offset = 0;
  int32_t output_token_offset = 0;
  std::vector<size_t> input_token_offsets;
  std::vector<size_t> output_token_offsets;
  for (int i = 0; i < batch_size; ++i) {
    for (int j = 0; j < accepted_tokens_num_host[i]; ++j) {
      accepted_tokens_idx_host.push_back(input_token_offset + j);
      printf("accepted_tokens_idx_host %d\n", input_token_offset + j);
    }
    input_token_offsets.push_back(input_token_offset);
    output_token_offsets.push_back(output_token_offset);
    input_token_offset += input_tokens_host[i];
    output_token_offset += accepted_tokens_num_host[i];
  }

  input = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {input_tokens_size, hidden_size});
  accepted_tokens_idx = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {accepted_tokens_size});
  output[0] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {accepted_tokens_size, hidden_size});

  // 赋初值并拷贝到device
  std::vector<dtype> input_host(input.GetElementNumber());
  std::default_random_engine eng;
  std::uniform_real_distribution<float> random_range(-1, 1);
  for (size_t i = 0; i < input.GetElementNumber(); ++i) {
    input_host[i] = static_cast<dtype>(random_range(eng));
  }
  MemcpyAsync(input.GetPtr<void>(), input_host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());
  MemcpyAsync(accepted_tokens_idx.GetPtr<void>(), accepted_tokens_idx_host.data(), accepted_tokens_idx.GetTotalBytes(),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  AssembleTokensHiddenLayer test_layer = AssembleTokensHiddenLayer();
  test_layer.Init({}, runtime_config, context_, kDeviceRank);
  test_layer.Forward(&input, &accepted_tokens_idx, &output[0]);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 验证结果
  std::vector<dtype> output_host(output[0].GetElementNumber());
  MemcpyAsync(output_host.data(), output[0].GetPtr<void>(), output[0].GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  for (int sample_idx = 0; sample_idx < batch_size; ++sample_idx) {
    size_t accepted_num = accepted_tokens_num_host[sample_idx];
    for (size_t h = 0; h < hidden_size * accepted_num; ++h) {
      size_t in_start_offset = input_token_offsets[sample_idx] * hidden_size;
      size_t ou_start_offset = output_token_offsets[sample_idx] * hidden_size;
      EXPECT_FLOAT_EQ(input_host[in_start_offset + h], output_host[ou_start_offset + h]);
    }
  }

#endif
}

TEST_F(LayerTest, InputRefitLayerTest) {
#ifdef ENABLE_CUDA
  constexpr int kDeviceRank = 0;
  using dtype = half_float::half;
  using device_type = half;

  // 测试参数
  const size_t num_tokens = 4;
  const size_t hidden_size = 128;
  const size_t num_embeddings = 2;  // 测试2个embedding的refit

  // 创建 InputRefitLayer
  InputRefitLayer input_refit_layer;
  EXPECT_TRUE(input_refit_layer.Init({}, runtime_config, context_, kDeviceRank).OK());

  // 准备输出张量 - 初始化为全0
  Tensor output_tensor;
  output_tensor = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {num_tokens, hidden_size});
  Memset(output_tensor.GetPtr<void>(), 0, output_tensor.GetTotalBytes());

  // 准备位置张量 - 指定每个embedding要写入的位置
  Tensor pos_tensor;
  pos_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {num_embeddings});
  int64_t* pos_ptr = pos_tensor.GetPtr<int64_t>();
  pos_ptr[0] = 1;  // 第一个embedding写入位置1
  pos_ptr[1] = 3;  // 第二个embedding写入位置3

  // 准备embedding张量 - 在host上创建，因为InputRefitLayer会从host拷贝到device
  std::vector<dtype> emb0_host(hidden_size);
  std::vector<dtype> emb1_host(hidden_size);
  std::default_random_engine eng(42);
  std::uniform_real_distribution<float> random_range(-1, 1);

  for (size_t i = 0; i < hidden_size; ++i) {
    emb0_host[i] = static_cast<dtype>(random_range(eng));
    emb1_host[i] = static_cast<dtype>(random_range(eng));
  }

  Tensor emb0_tensor;
  emb0_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_FP16, {hidden_size});
  Memcpy(emb0_tensor.GetPtr<void>(), emb0_host.data(), hidden_size * sizeof(dtype), MEMCPY_HOST_TO_HOST);

  Tensor emb1_tensor;
  emb1_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_FP16, {hidden_size});
  Memcpy(emb1_tensor.GetPtr<void>(), emb1_host.data(), hidden_size * sizeof(dtype), MEMCPY_HOST_TO_HOST);

  // 执行Forward
  EXPECT_TRUE(input_refit_layer.Forward({&emb0_tensor, &emb1_tensor}, &pos_tensor, &output_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 验证结果
  std::vector<dtype> output_host(num_tokens * hidden_size);
  MemcpyAsync(output_host.data(), output_tensor.GetPtr<void>(), output_tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 验证位置0应该是0（未被写入）
  for (size_t i = 0; i < hidden_size; ++i) {
    EXPECT_FLOAT_EQ(static_cast<float>(output_host[0 * hidden_size + i]), 0.0f);
  }

  // 验证位置1应该是emb0的值
  for (size_t i = 0; i < hidden_size; ++i) {
    EXPECT_FLOAT_EQ(static_cast<float>(output_host[1 * hidden_size + i]), static_cast<float>(emb0_host[i]));
  }

  // 验证位置2应该是0（未被写入）
  for (size_t i = 0; i < hidden_size; ++i) {
    EXPECT_FLOAT_EQ(static_cast<float>(output_host[2 * hidden_size + i]), 0.0f);
  }

  // 验证位置3应该是emb1的值
  for (size_t i = 0; i < hidden_size; ++i) {
    EXPECT_FLOAT_EQ(static_cast<float>(output_host[3 * hidden_size + i]), static_cast<float>(emb1_host[i]));
  }

  // 测试Clear功能
  input_refit_layer.Clear();
  EXPECT_TRUE(input_refit_layer.cast_cache_.empty());

  // 测试空输入情况（只有pos张量）
  EXPECT_TRUE(input_refit_layer.Forward({}, &pos_tensor, &output_tensor).OK());

  // 测试数据类型转换功能 - 使用FP32输入，FP16输出
  Tensor emb_fp32_tensor;
  emb_fp32_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_FP32, {hidden_size});
  std::vector<float> emb_fp32_host(hidden_size);
  for (size_t i = 0; i < hidden_size; ++i) {
    emb_fp32_host[i] = random_range(eng);
  }
  Memcpy(emb_fp32_tensor.GetPtr<void>(), emb_fp32_host.data(), hidden_size * sizeof(float), MEMCPY_HOST_TO_HOST);

  // 重置输出张量
  Memset(output_tensor.GetPtr<void>(), 0, output_tensor.GetTotalBytes());

  // 只使用一个embedding进行类型转换测试
  Tensor single_pos_tensor;
  single_pos_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1});
  single_pos_tensor.GetPtr<int64_t>()[0] = 2;  // 写入位置2

  EXPECT_TRUE(input_refit_layer.Forward({&emb_fp32_tensor}, &single_pos_tensor, &output_tensor).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 验证类型转换后的结果
  MemcpyAsync(output_host.data(), output_tensor.GetPtr<void>(), output_tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  for (size_t i = 0; i < hidden_size; ++i) {
    // FP32转FP16会有精度损失，使用EXPECT_NEAR
    EXPECT_NEAR(static_cast<float>(output_host[2 * hidden_size + i]), emb_fp32_host[i], 1e-2);
  }

  // 验证cast_cache不为空（因为进行了类型转换）
  EXPECT_FALSE(input_refit_layer.cast_cache_.empty());

  KLLM_LOG_INFO << "InputRefitLayerTest passed successfully!";
#else
  GTEST_SKIP() << "InputRefitLayer requires CUDA support";
#endif
}

TEST_F(LayerTest, AllReduceResidualAddNormLayerTest) {
  int device_count = 0;
  GetDeviceCount(&device_count);
  if (device_count < 2) {
    GTEST_SKIP() << "Skip all reduce test since device count less than 2";
  }
  device_count = std::min(2, device_count);
#ifdef ENABLE_MULTICAST
  using dtype = half_float::half;
  for (int rank = 0; rank < device_count; rank++) {
    int multicast_supported = 0;
    CU_CHECK(cuDeviceGetAttribute(&multicast_supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, rank));
    if (!multicast_supported) {
      GTEST_SKIP() << "Skip all reduce test since device does not support multicast";
    }
  }

  ncclUniqueId nccl_uid = GenerateNCCLUniqueID();

  // Collect ipc handles from all ranks
  std::vector<IpcMemHandle> global_ipc_handles(device_count + 1);

  const float rms_norm_eps = 1e-6;
  const size_t token_num = 4;
  const size_t hidden_size = 1024;
  auto RunAllReduce = [&](const int rank) {
    SetDevice(rank);
    std::default_random_engine eng;
    std::uniform_real_distribution<float> random_range(-1, 1);

    auto context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(device_count, 1, 1, Singleton<Environment>::GetInstance()));
    context->global->InitDistributedConfig();

    context->device = std::make_shared<DeviceContext>(device_count);
    context->device->ext->InitNcclParam(nccl_uid);
    // Force multicast for testing
    context->device->ext->is_multicast_supported_ = true;

    Tensor rms_norm_weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {hidden_size});
    std::vector<dtype> rms_norm_weight_host(hidden_size);
    for (auto& val : rms_norm_weight_host) {
      val = static_cast<dtype>(random_range(eng));
    }
    MemcpyAsync(rms_norm_weight.GetPtr<void>(), rms_norm_weight_host.data(), rms_norm_weight.GetTotalBytes(),
                MEMCPY_HOST_TO_DEVICE, context->device->GetPrimaryComputeStream());

    // Use a local instance instead of the global singleton
    NvlsMcastMemory nvls_mcast_memory;
    nvls_mcast_memory.Initialize(device_count);
    // Wait NCCL init
    static_cast<void>(context->device->ext->GetNCCLParam());

    nvls_mcast_memory.AllocMcastMemory(token_num * hidden_size * GetTypeSize(TYPE_FP16));
    Tensor input(MemoryLocation::LOCATION_MULTICAST, TYPE_FP16, {token_num, hidden_size},
                 reinterpret_cast<void*>(nvls_mcast_memory.GetNvlsHandle()->uc_ptr));
    Tensor residual(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {token_num, hidden_size});
    std::vector<dtype> input_host(token_num * hidden_size);
    for (auto& val : input_host) {
      val = static_cast<dtype>(random_range(eng));
    }
    MemcpyAsync(input.GetPtr<void>(), input_host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context->device->GetPrimaryComputeStream());
    std::vector<dtype> residual_host(token_num * hidden_size);
    for (auto& val : residual_host) {
      val = static_cast<dtype>(random_range(eng));
    }
    MemcpyAsync(residual.GetPtr<void>(), residual_host.data(), residual.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context->device->GetPrimaryComputeStream());

    auto& ipc_handles = nvls_mcast_memory.GetIpcHandles();
    EXPECT_TRUE(ipc_handles.size() == static_cast<size_t>(device_count + 1));
    global_ipc_handles[rank].fd = ipc_handles[rank].fd;
    if (rank == 0) {
      global_ipc_handles[device_count].fd = ipc_handles[device_count].fd;
    }
    // Sync after setting global_ipc_handles
    static std::atomic<size_t> wg_ipc_handle{0};
    for (wg_ipc_handle.fetch_add(1, std::memory_order_relaxed);
         wg_ipc_handle.load(std::memory_order_relaxed) % device_count > 0;) {
      std::this_thread::yield();
    }

    for (int peer = 0; peer < device_count; peer++) {
      if (peer != rank) {
        ipc_handles[peer].fd = global_ipc_handles[peer].fd;
      }
    }
    if (rank != 0) {
      ipc_handles[device_count].fd = global_ipc_handles[device_count].fd;
    }
    // Init multicast memory before forwarding
    nvls_mcast_memory.InitMcastMemory();
    // Sync after initializing multicast memory
    static std::atomic<size_t> wg_mcast_init{0};
    for (wg_mcast_init.fetch_add(1, std::memory_order_relaxed);
         wg_mcast_init.load(std::memory_order_relaxed) % device_count > 0;) {
      std::this_thread::yield();
    }

    AllReduceResidualAddNormLayer all_reduce_residual_add_norm_layer;
    EXPECT_TRUE(
        all_reduce_residual_add_norm_layer.Init({rms_norm_eps, rms_norm_weight}, runtime_config, context, rank).OK());
    all_reduce_residual_add_norm_layer.nvls_mcast_memory_ = &nvls_mcast_memory;

    // Reduce + Residual
    std::vector<Tensor> outputs{residual};
    EXPECT_TRUE(all_reduce_residual_add_norm_layer.Forward(&input, &outputs[0]).OK());
    // Verify output
    std::vector<dtype> output_host(token_num * hidden_size);
    MemcpyAsync(output_host.data(), outputs[0].GetPtr<void>(), outputs[0].GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                context->device->GetPrimaryComputeStream());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    for (size_t i = 0; i < token_num * hidden_size; i++) {
      EXPECT_NEAR(output_host[i], input_host[i] * device_count + residual_host[i], 1e-3);
    }

    // Reduce + Residual + Norm
    outputs[0] = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {token_num, hidden_size});
    EXPECT_TRUE(all_reduce_residual_add_norm_layer.Forward(&input, &residual, &outputs[0]).OK());
    // Validate the first few elements
    MemcpyAsync(output_host.data(), outputs[0].GetPtr<void>(), outputs[0].GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                context->device->GetPrimaryComputeStream());
    std::vector<float> output_ref_host{0.58203,  -0.88671, 0.00791,  0.16882,  0.03298,
                                       0.108398, -0.10589, -0.30102, -0.31982, 1.52344};
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    for (size_t i = 0; i < output_ref_host.size(); i++) {
      EXPECT_NEAR(output_host[i], output_ref_host[i], 1e-3);
    }

    nvls_mcast_memory.FreeMcastMemory();
  };

  std::vector<std::unique_ptr<std::thread>> run_threads;
  for (int cur_rank = 0; cur_rank < device_count; cur_rank++) {
    run_threads.emplace_back(std::make_unique<std::thread>(RunAllReduce, cur_rank));
  }
  for (int cur_rank = 0; cur_rank < device_count; cur_rank++) {
    run_threads[cur_rank]->join();
  }
#endif
}

// ============================================================================
// EmbLookupLayer — learned-absolute position embedding (GPT-2 style, e.g. gpt_moe).
//
// Cross-platform test (CUDA + KUNLUN). Both backends must satisfy the same contract:
//   output[i] = emb_weight[ids[i]] + pos_weight[steps[i]]
// NVIDIA folds the position add into its fused LookupEmbedding kernel; KUNLUN gathers
// pos_weight[steps[i], :] (XpuIndexSelect) and adds it (XpuAdd). With prefix_offsets all
// zero and emb_scale == 1.0 (gpt_moe's config), the two backends compute bit-for-bit the
// same math, so a single CPU reference validates both.
//
// NOTE: emb_scale is deliberately 1.0 here. NVIDIA's fused kernel scales the token embedding
// by emb_scale even on the position-encoding path, whereas KUNLUN never applies a scale — so
// with emb_scale != 1.0 the two backends would diverge. gpt_moe uses emb_scale == 1.0, which
// is the configuration this test locks in.
// ============================================================================
TEST_F(LayerTest, EmbLookupPositionEncodingTest) {
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  constexpr int kDeviceRank = 0;
  using dtype = half_float::half;

  // Small but non-trivial shapes. vocab/pos rows chosen so ids and steps hit distinct rows.
  constexpr size_t vocab_size = 16;
  constexpr size_t max_pos = 8;  // learned position table row count
  constexpr size_t hidden = 32;
  const std::vector<int32_t> ids_host = {0, 5, 10, 15, 3};
  // Absolute positions for each token (single sequence, positions 0..4). Stored as int64:
  // byte-compatible with NVIDIA's size_t* read and required by KUNLUN's XpuIndexSelect.
  const std::vector<int64_t> steps_host = {0, 1, 2, 3, 4};
  const size_t token_num = ids_host.size();

  // Host-side embedding and position tables (deterministic random).
  std::default_random_engine eng(1234);
  std::uniform_real_distribution<float> random_range(-1, 1);
  std::vector<dtype> emb_host(vocab_size * hidden);
  std::vector<dtype> pos_host(max_pos * hidden);
  for (auto& v : emb_host) v = static_cast<dtype>(random_range(eng));
  for (auto& v : pos_host) v = static_cast<dtype>(random_range(eng));

  // Device tensors.
  Tensor emb_weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {vocab_size, hidden});
  Tensor pos_weight(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {max_pos, hidden});
  Tensor input_ids(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {token_num});
  Tensor steps(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {token_num});
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {token_num, hidden});

  // CSR offsets for a single sequence of length token_num. prefix_offsets all zero so the
  // fused NVIDIA kernel's per-token index equals the flat token index (matching KUNLUN).
  Tensor ids_offsets(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {2});
  Tensor prefix_offsets(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {2});
  const std::vector<size_t> ids_offsets_host = {0, token_num};
  const std::vector<size_t> prefix_offsets_host = {0, 0};

  auto stream = context_->device->GetMemoryManageStream();
  MemcpyAsync(emb_weight.GetPtr<void>(), emb_host.data(), emb_weight.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(pos_weight.GetPtr<void>(), pos_host.data(), pos_weight.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(input_ids.GetPtr<void>(), ids_host.data(), input_ids.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(steps.GetPtr<void>(), steps_host.data(), steps.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
  MemcpyAsync(ids_offsets.GetPtr<void>(), ids_offsets_host.data(), ids_offsets.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              stream);
  MemcpyAsync(prefix_offsets.GetPtr<void>(), prefix_offsets_host.data(), prefix_offsets.GetTotalBytes(),
              MEMCPY_HOST_TO_DEVICE, stream);
  StreamSynchronize(stream);

  // Init the layer exactly as common_model.cpp does on the LEARNED_ABSOLUTE path:
  //   {use_emb_scale=false, emb_scale=1.0f, pos_weight_ptr, pos_num=max_pos, pos_hidden=hidden}
  // NVIDIA Init reads the first three and ignores the rest; KUNLUN reads all five. Both param
  // loops are length-guarded, so passing five is safe on both backends.
  EmbLookupLayer emb_layer;
  const float emb_scale = 1.0f;
  ASSERT_TRUE(emb_layer
                  .Init({/*use_emb_scale=*/false, emb_scale, pos_weight.GetPtr<void>(), pos_weight.shape[0],
                         pos_weight.shape[1]},
                        runtime_config, context_, kDeviceRank)
                  .OK());

  ASSERT_TRUE(emb_layer.Forward(&input_ids, &ids_offsets, &prefix_offsets, &emb_weight, &output, &steps).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // Verify output shape.
  ASSERT_EQ(output.shape.size(), 2u);
  EXPECT_EQ(output.shape[0], token_num);
  EXPECT_EQ(output.shape[1], hidden);

  // Compare against CPU reference: output[i] = emb[ids[i]] + pos[steps[i]].
  std::vector<dtype> output_host(token_num * hidden);
  MemcpyAsync(output_host.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
              context_->device->GetPrimaryComputeStream());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  for (size_t t = 0; t < token_num; ++t) {
    const int32_t id = ids_host[t];
    const int64_t step = steps_host[t];
    for (size_t h = 0; h < hidden; ++h) {
      const float expected =
          static_cast<float>(emb_host[id * hidden + h]) + static_cast<float>(pos_host[step * hidden + h]);
      const float actual = static_cast<float>(output_host[t * hidden + h]);
      EXPECT_NEAR(actual, expected, 1e-2) << "mismatch at token " << t << " (id=" << id << ", step=" << step
                                          << "), hidden " << h;
    }
  }

  // Sanity: token 0 (position 0) must include the position-0 row, i.e. output != token embedding alone.
  bool differs_from_token_only = false;
  for (size_t h = 0; h < hidden; ++h) {
    const float diff = static_cast<float>(output_host[h]) - static_cast<float>(emb_host[ids_host[0] * hidden + h]);
    if (diff > 1e-3 || diff < -1e-3) {
      differs_from_token_only = true;
      break;
    }
  }
  EXPECT_TRUE(differs_from_token_only) << "position-0 embedding was not added onto token 0";

  KLLM_LOG_INFO << "EmbLookupPositionEncodingTest passed successfully!";
#else
  GTEST_SKIP() << "EmbLookupLayer position-encoding test requires CUDA or KUNLUN";
#endif
}

}  // namespace ksana_llm
