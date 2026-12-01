/* Copyright 2026 Tencent Inc.  All rights reserved.
==============================================================================*/
#include "layers/layer_test_base.h"

// specific includes for matmul tests
#include "layers/batched_matmul_layer.h"
#include "layers/blockwise_matmul_layer.h"
#include "layers/cutlass_matmul_layer.h"
#include "layers/finegrained_mixed_dtype_gemm_layer.h"
#include "layers/machete_matmul_layer.h"
#include "layers/marlin_matmul_layer.h"
#include "layers/matmul_layer.h"
#include "layers/matmul_layer_factory.h"
#ifdef ENABLE_KUNLUN
#  include "layers/kunlun_int8_matmul_layer.h"
#endif
#include "models/base/layer_creation_context.h"
#include "tests/scoped_env.h"
#include "utils/search_status.h"

namespace ksana_llm {

#ifdef ENABLE_CUDA
torch::Tensor GetRefGptq(torch::Tensor a, torch::Tensor pack_b, torch::Tensor b_scale) {
  int n = b_scale.size(1);
  int k = a.size(1);
  int groupsize = a.size(1) / b_scale.size(0);

  torch::Tensor w_packed_int4x2 = pack_b.t().contiguous().view(torch::kUInt8);
  torch::Tensor w_unpacked = torch::zeros({w_packed_int4x2.size(0), w_packed_int4x2.size(1) * 2},
                                          torch::TensorOptions().device(w_packed_int4x2.device()).dtype(torch::kInt8));
  w_unpacked.index_put_({torch::indexing::Slice(), torch::indexing::Slice(0, torch::indexing::None, 2)},
                        w_packed_int4x2 % 16);
  w_unpacked.index_put_({torch::indexing::Slice(), torch::indexing::Slice(1, torch::indexing::None, 2)},
                        w_packed_int4x2 / 16);
  w_unpacked = w_unpacked.t().contiguous();

  b_scale = b_scale.unsqueeze(1).repeat({1, groupsize, 1}).reshape({k, n}).contiguous();

  torch::Tensor b = b_scale * (w_unpacked - 8);

  return torch::matmul(a, b);
}
#endif

#ifdef ENABLE_KUNLUN
class KunlunInt8FactoryTest : public LayerTest {
 protected:
  class TestWeight : public BaseWeight {
   public:
    Tensor GetModelWeights(const std::string&) override { return weight; }
    Tensor weight;
  };

  void SetUp() override {
    LayerTest::SetUp();
    auto env = Singleton<Environment>::GetInstance();
    saved_config_ = env->GetBaseModelConfig();
    config_ = std::make_shared<BaseModelConfig>();
    env->SetBaseModelConfig(config_);
    runtime_config.max_step_token_num = 8;
  }

  void TearDown() override {
    Singleton<Environment>::GetInstance()->SetBaseModelConfig(saved_config_);
    LayerTest::TearDown();
  }

  std::shared_ptr<BaseModelConfig> saved_config_;
  std::shared_ptr<BaseModelConfig> config_;
  QuantConfig quant_config_;
};

TEST_F(KunlunInt8FactoryTest, KeepsW4A8W8A8AndLoadTimeDispatchKeys) {
  struct DispatchCase {
    QuantMode model_mode;
    QuantMode weight_mode;
    bool bind_scales;
    QuantMode expected_mode;
  };
  const std::vector<DispatchCase> cases{{QUANT_W8A8_KLX, QUANT_NONE, false, QUANT_W8A8_KLX},
                                      {QUANT_W4A8_KLX, QUANT_NONE, false, QUANT_W4A8_KLX},
                                      {QUANT_NONE, QUANT_W8A8_KLX, false, QUANT_W8A8_KLX},
                                      {QUANT_NONE, QUANT_W4A8_KLX, false, QUANT_W4A8_KLX},
                                      {QUANT_W8A8_KLX, QUANT_W4A8_KLX, false, QUANT_W4A8_KLX},
                                      {QUANT_W4A8_KLX, QUANT_W8A8_KLX, false, QUANT_W8A8_KLX},
                                      {QUANT_NONE, QUANT_NONE, true, QUANT_W4A8_KLX}};
  auto weights = std::make_shared<TestWeight>();
  weights->weight = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT8, {32, 64});
  Tensor scales(MemoryLocation::LOCATION_HOST, TYPE_FP32, {32});
  for (DataType dtype : {TYPE_BF16, TYPE_FP16}) {
    runtime_config.inter_data_type = dtype;
    for (const auto& test_case : cases) {
      SCOPED_TRACE(GetTypeString(dtype) + ":" + GetQuantModeString(test_case.model_mode) + ":" +
                   GetQuantModeString(test_case.weight_mode));
      quant_config_.method = test_case.model_mode;
      config_->quant = test_case.model_mode == QUANT_NONE ? nullptr : &quant_config_;
      context_->device->GetWeightStatus("factory_int8.weight").quant_mode = test_case.weight_mode;
      weights->weight.weight_scales = test_case.bind_scales ? &scales : nullptr;
      MatMulLayerFactory factory(runtime_config, 0, context_);
      const QuantMode other_mode = test_case.expected_mode == QUANT_W8A8_KLX ? QUANT_W4A8_KLX : QUANT_W8A8_KLX;
      factory.builder_map_.erase({TYPE_INT8, dtype, dtype, other_mode, DEFAULT_LINEAR_BACKEND});
      std::shared_ptr<MatMulBaseLayer> layer;
      ASSERT_NO_THROW(layer = factory.AutoCreateLayer(weights, "factory_int8.weight", TYPE_INT8, dtype, dtype,
                                                       DEFAULT_LINEAR_BACKEND, {false, 0.f}));
      ASSERT_NE(std::dynamic_pointer_cast<KunlunInt8MatMulLayer>(layer), nullptr);
      EXPECT_EQ(layer->GetWorkspaceSize(), 8u * 64u + 8u * sizeof(float));
    }
  }
}

TEST_F(KunlunInt8FactoryTest, ExplicitModesAndFloatingPointFallback) {
  config_->quant = &quant_config_;
  auto weights = std::make_shared<TestWeight>();
  for (DataType dtype : {TYPE_BF16, TYPE_FP16}) {
    runtime_config.inter_data_type = dtype;
    MatMulLayerFactory factory(runtime_config, 0, context_);
    for (QuantMode mode : {QUANT_W8A8_KLX, QUANT_W4A8_KLX}) {
      auto layer = factory.CreateLayer(TYPE_INT8, dtype, dtype, {size_t{64}}, mode, DEFAULT_LINEAR_BACKEND);
      EXPECT_NE(std::dynamic_pointer_cast<KunlunInt8MatMulLayer>(layer), nullptr);
      weights->weight = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT8, {32, 64});
      layer = factory.CreateLayer(weights, "factory_int8.weight", dtype, dtype, {size_t{64}}, mode,
                                  DEFAULT_LINEAR_BACKEND);
      EXPECT_NE(std::dynamic_pointer_cast<KunlunInt8MatMulLayer>(layer), nullptr);
      quant_config_.method = mode;
      weights->weight = Tensor(MemoryLocation::LOCATION_HOST, dtype, {32, 64});
      layer = factory.AutoCreateLayer(weights, "factory_float.weight", dtype, dtype, dtype,
                                      DEFAULT_LINEAR_BACKEND, {});
      EXPECT_NE(std::dynamic_pointer_cast<MatMulLayer>(layer), nullptr);
    }
  }
}
#endif

TEST_F(LayerTest, MacheteMatMulLayerTest) {
#ifdef ENABLE_CUDA

  if (context_->device->ext->GetComputeCapacity() != 90) {
    return;
  }

  constexpr int kDeviceRank = 0;
  using dtype = half_float::half;
  using device_type = half;
  runtime_config.inter_data_type = TYPE_FP16;

  // 初始化参数
  const size_t max_m = 1024;
  const size_t max_n = 8192;
  const size_t max_k = 28672;
  const size_t groupsize = 128;
  const bool is_awq = false;
  const bool is_gptq_desc = false;
  const bool is_k_full = false;
  const bool cutlass_use_gemv_cuda_core = false;

  // 创建MacheteMatMulLayer实例
  MacheteMatMulLayer machete_matmul_layer;
  machete_matmul_layer.Init(
      {max_m, max_n, max_k, groupsize, is_awq, is_gptq_desc, is_k_full, cutlass_use_gemv_cuda_core, TYPE_I4_GROUP},
      runtime_config, context_, kDeviceRank);

  // 获取工作空间大小并分配
  std::shared_ptr<LayerWorkspaceManager> workspace_mgr = std::make_shared<LayerWorkspaceManager>(kDeviceRank);
  machete_matmul_layer.SetWorkspaceBuffer(workspace_mgr->GetWorkspace(machete_matmul_layer.GetWorkspaceSize()));

  // 准备输入张量
  const size_t m = 96;  // 实际使用的m值，小于max_m
  const size_t bits = 4;
  const size_t pack_factor = 32 / bits;

  // 创建输入数据
  Tensor input_activation = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, max_k});
  Tensor weight = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_k / pack_factor, max_n});
  Tensor scales = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {max_k / groupsize, max_n});

  // 赋初值并拷贝到device，必要的步骤
  {
    std::default_random_engine eng;
    std::uniform_real_distribution<float> random_range(-1, 1);

    std::vector<dtype> input_activation_host(input_activation.GetElementNumber());
    for (size_t i = 0; i < input_activation.GetElementNumber(); ++i) {
      input_activation_host[i] = static_cast<dtype>(random_range(eng));
    }
    MemcpyAsync(input_activation.GetPtr<void>(), input_activation_host.data(), input_activation.GetTotalBytes(),
                MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());

    std::vector<dtype> scales_host(scales.GetElementNumber());
    for (size_t i = 0; i < scales.GetElementNumber(); ++i) {
      scales_host[i] = static_cast<dtype>(random_range(eng));
    }
    MemcpyAsync(scales.GetPtr<void>(), scales_host.data(), scales.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());

    std::vector<int32_t> weight_host(weight.GetElementNumber());
    for (size_t i = 0; i < weight.GetElementNumber(); ++i) {
      weight_host[i] = static_cast<int32_t>(1000 * random_range(eng));
    }
    MemcpyAsync(weight.GetPtr<void>(), weight_host.data(), weight.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());

    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }

  // 权重预处理
  Tensor weightT = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_k / pack_factor, max_n});
  Tensor weightPrePack = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_k / pack_factor, max_n});
  llm_kernels::nvidia::InvokePermute<2ul, sizeof(int32_t)>(weight.GetPtr<void>(), weightT.GetPtr<void>(),
                                                           {max_k / pack_factor, max_n}, {1, 0},
                                                           context_->device->GetPrimaryComputeStream().Get());
  llm_kernels::nvidia::machete::machete_prepack_weight(
      weightT.GetPtr<void>(), {max_k / pack_factor, max_n}, weightPrePack.GetPtr<void>(),
      llm_kernels::nvidia::vllm_dtype::kHalf, llm_kernels::nvidia::vllm_dtype::kU4B8,
      llm_kernels::nvidia::vllm_dtype::kHalf, context_->device->GetPrimaryComputeStream().Get());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 绑定scale
  weightPrePack.scales = &scales;

  // 执行默认矩阵计算
  Tensor output0 = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, max_n});
  int64_t default_duration = 0;
  {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto begin_time = std::chrono::high_resolution_clock::now();
    for (size_t it = 0; it < 100; it++) {
      machete_matmul_layer.Forward(&input_activation, &weightPrePack, &output0);
    }
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto end_time = std::chrono::high_resolution_clock::now();
    default_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - begin_time).count();
  }

  auto layer_info = ConvertModelConfigToLayerCreateInfo(model_config);
  machete_matmul_layer.Preprocess(layer_info, runtime_config);
  machete_matmul_layer.Preprocess(layer_info, runtime_config);

  // 执行最优矩阵计算
  Tensor output1 = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, max_n});
  int64_t best_duration = 0;
  {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto begin_time = std::chrono::high_resolution_clock::now();
    for (size_t it = 0; it < 100; it++) {
      machete_matmul_layer.Forward(&input_activation, &weightPrePack, &output1);
    }
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto end_time = std::chrono::high_resolution_clock::now();
    best_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - begin_time).count();
  }

  printf("MacheteMatMulLayerTest default time: %ld ms, best time: %ld ms\n", default_duration, best_duration);
  EXPECT_TRUE((best_duration < default_duration) ||
              (std::abs(best_duration - default_duration) <
               0.01 * best_duration));  // 最优配置有可能刚好是默认配置，因此要允许1%的误差，不能强制小于

  // 按照GPTQ计算逻辑计算基准结果
  torch::Tensor t_weight =
      torch::from_blob(weight.GetPtr<void>(), {max_k / pack_factor, max_n}, torch::TensorOptions().dtype(torch::kInt32))
          .to(torch::Device(torch::kCUDA, kDeviceRank));
  torch::Tensor t_scale = torch::from_blob(scales.GetPtr<void>(), {max_k / groupsize, max_n},
                                           torch::TensorOptions().dtype(GetTorchDataType<device_type>()))
                              .to(torch::Device(torch::kCUDA, kDeviceRank));
  torch::Tensor t_a = torch::from_blob(input_activation.GetPtr<void>(), {m, max_k},
                                       torch::TensorOptions().dtype(GetTorchDataType<device_type>()))
                          .to(torch::Device(torch::kCUDA, kDeviceRank));
  torch::Tensor ref = GetRefGptq(t_a, t_weight, t_scale);

  // 验证输出形状
  EXPECT_EQ(output0.shape[0], m);
  EXPECT_EQ(output0.shape[1], max_n);
  EXPECT_EQ(output1.shape[0], m);
  EXPECT_EQ(output1.shape[1], max_n);

  // 验证结果
  std::vector<dtype> ref_host(m * max_n);
  std::vector<dtype> output0_host(m * max_n);
  std::vector<dtype> output1_host(m * max_n);
  Memcpy(ref_host.data(), ref.data_ptr(), ref_host.size() * sizeof(dtype), MEMCPY_DEVICE_TO_HOST);
  Memcpy(output0_host.data(), output0.GetPtr<void>(), output0_host.size() * sizeof(dtype), MEMCPY_DEVICE_TO_HOST);
  Memcpy(output1_host.data(), output1.GetPtr<void>(), output1_host.size() * sizeof(dtype), MEMCPY_DEVICE_TO_HOST);
  StreamSynchronize(context_->device->GetMemoryManageStream());
  for (size_t idx = 0; idx < m * max_n; idx++) {
    EXPECT_NEAR(ref_host[idx], output0_host[idx], 1.0);  // 算出来的结果数量级较大，不能用EXPECT_FLOAT_EQ完全比较
    EXPECT_NEAR(ref_host[idx], output1_host[idx], 1.0);
  }

#endif
}

TEST_F(LayerTest, CutlassMatMulLayerTest) {
#ifdef ENABLE_CUDA
  constexpr int kDeviceRank = 0;
  using dtype = half_float::half;
  runtime_config.inter_data_type = TYPE_FP16;

  // 初始化参数
  const size_t max_m = 1024;
  const size_t max_n = 8192;
  const size_t max_k = 28672;
  const size_t groupsize = 128;
  const bool is_awq = false;
  const bool is_gptq_desc = false;
  const bool is_k_full = false;
  const bool cutlass_use_gemv_cuda_core = true;

  // 创建CutlassMatMulLayer实例
  CutlassMatMulLayer cutlass_matmul_layer;
  cutlass_matmul_layer.Init(
      {max_m, max_n, max_k, groupsize, is_awq, is_gptq_desc, is_k_full, cutlass_use_gemv_cuda_core, TYPE_I4_GROUP},
      runtime_config, context_, kDeviceRank);

  // 获取工作空间大小并分配
  std::shared_ptr<LayerWorkspaceManager> workspace_mgr = std::make_shared<LayerWorkspaceManager>(kDeviceRank);
  cutlass_matmul_layer.SetWorkspaceBuffer(workspace_mgr->GetWorkspace(cutlass_matmul_layer.GetWorkspaceSize()));

  // 准备输入张量
  const size_t m = 96;  // 实际使用的m值，小于max_m
  const size_t bits = 4;
  const size_t pack_factor = 32 / bits;

  Tensor input_activation = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, max_k});
  Tensor output0 = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, max_n});
  Tensor output1 = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, max_n});
  Tensor weight = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {max_k, max_n / 2});
  Tensor scales = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {max_k / groupsize, max_n});
  weight.scales = &scales;

  // 执行默认矩阵计算
  int64_t default_duration = 0;
  {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto begin_time = std::chrono::high_resolution_clock::now();
    for (size_t it = 0; it < 100; it++) {
      cutlass_matmul_layer.Forward(&input_activation, &weight, &output0);
    }
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto end_time = std::chrono::high_resolution_clock::now();
    default_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - begin_time).count();
  }

  auto layer_info = ConvertModelConfigToLayerCreateInfo(model_config);
  cutlass_matmul_layer.Preprocess(layer_info, runtime_config);
  cutlass_matmul_layer.Preprocess(layer_info, runtime_config);

  // 执行最优矩阵计算
  int64_t best_duration = 0;
  {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto begin_time = std::chrono::high_resolution_clock::now();
    for (size_t it = 0; it < 100; it++) {
      cutlass_matmul_layer.Forward(&input_activation, &weight, &output1);
    }
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto end_time = std::chrono::high_resolution_clock::now();
    best_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - begin_time).count();
  }

  printf("CutlassMatMulLayerTest default time: %ld ms, best time: %ld ms\n", default_duration, best_duration);
  EXPECT_TRUE((best_duration < default_duration) ||
              (std::abs(best_duration - default_duration) <
               0.01 * best_duration));  // 最优配置有可能刚好只默认配置，因此要允许1%的误差，不能强制小于

  // 验证输出形状
  EXPECT_EQ(output0.shape[0], m);
  EXPECT_EQ(output0.shape[1], max_n);
  EXPECT_EQ(output1.shape[0], m);
  EXPECT_EQ(output1.shape[1], max_n);

  // 验证结果
  std::vector<dtype> output0_host(output0.GetElementNumber());
  std::vector<dtype> output1_host(output1.GetElementNumber());
  Memcpy(output0_host.data(), output0.GetPtr<void>(), output0.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  Memcpy(output1_host.data(), output1.GetPtr<void>(), output1.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  StreamSynchronize(context_->device->GetMemoryManageStream());
  for (size_t idx = 0; idx < m * max_n; idx++) {
    EXPECT_FLOAT_EQ(output0_host[idx], output1_host[idx]);
  }
#endif
}

TEST_F(LayerTest, MarlinMatMulLayerTest) {
#ifdef ENABLE_CUDA
  constexpr int kDeviceRank = 0;
  using dtype = half_float::half;
  using device_type = half;
  runtime_config.inter_data_type = TYPE_FP16;

  // 初始化参数
  const size_t max_m = 1024;
  const size_t max_n = 8192;
  const size_t max_k = 28672;
  const size_t groupsize = 128;
  const bool is_awq = false;
  const bool is_gptq_desc = false;
  const bool is_k_full = true;
  const bool cutlass_use_gemv_cuda_core = false;

  // 创建MarlinMatMulLayer实例
  MarlinMatMulLayer marlin_matmul_layer;
  marlin_matmul_layer.Init(
      {max_m, max_n, max_k, groupsize, is_awq, is_gptq_desc, is_k_full, cutlass_use_gemv_cuda_core, TYPE_I4_GROUP},
      runtime_config, context_, kDeviceRank);

  // 获取工作空间大小并分配
  std::shared_ptr<LayerWorkspaceManager> workspace_mgr = std::make_shared<LayerWorkspaceManager>(kDeviceRank);
  marlin_matmul_layer.SetWorkspaceBuffer(workspace_mgr->GetWorkspace(marlin_matmul_layer.GetWorkspaceSize()));

  // 准备输入张量
  const size_t m = 96;  // 实际使用的m值，小于max_m
  const size_t bits = 4;
  const size_t pack_factor = 32 / bits;

  Tensor input_activation = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, max_k});
  Tensor weight = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {max_k / pack_factor, max_n});
  Tensor scales = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {max_k / groupsize, max_n});

  // 赋初值并拷贝到device，必要的步骤
  {
    std::default_random_engine eng;
    std::uniform_real_distribution<float> random_range(-1, 1);

    std::vector<dtype> input_activation_host(input_activation.GetElementNumber());
    for (size_t i = 0; i < input_activation.GetElementNumber(); ++i) {
      input_activation_host[i] = static_cast<dtype>(random_range(eng));
    }
    MemcpyAsync(input_activation.GetPtr<void>(), input_activation_host.data(), input_activation.GetTotalBytes(),
                MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());

    std::vector<dtype> scales_host(scales.GetElementNumber());
    for (size_t i = 0; i < scales.GetElementNumber(); ++i) {
      scales_host[i] = static_cast<dtype>(random_range(eng));
    }
    MemcpyAsync(scales.GetPtr<void>(), scales_host.data(), scales.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());

    std::vector<int32_t> weight_host(weight.GetElementNumber());
    for (size_t i = 0; i < weight.GetElementNumber(); ++i) {
      weight_host[i] = static_cast<int32_t>(1000 * random_range(eng));
    }
    MemcpyAsync(weight.GetPtr<void>(), weight_host.data(), weight.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetMemoryManageStream());

    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }

  // 权重预处理
  std::vector<int64_t> repack_shape = GetMarlinGptqRepackMeta(max_k, max_n, bits);
  Tensor weightPrePack = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                                {static_cast<uint64_t>(repack_shape[0]), static_cast<uint64_t>(repack_shape[1])});
  InvokeMarlinGptqRepack(weight.GetPtr<void>(), nullptr, weightPrePack.GetPtr<void>(), 1, max_k, max_n, bits, false,
                         kDeviceRank, context_->device->GetPrimaryComputeStream().Get());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // scale预处理
  Tensor scalesPrePack = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {max_k / groupsize, max_n});
  InvokeMarlinPermuteScales<device_type>(context_->device->GetPrimaryComputeStream().Get(), scales.GetPtr<void>(),
                                         scalesPrePack.GetPtr<void>(), max_k, max_n, groupsize);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 绑定scale
  weightPrePack.scales = &scalesPrePack;

  // 执行矩阵计算
  Tensor output = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, max_n});
  int64_t default_duration = 0;
  {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto begin_time = std::chrono::high_resolution_clock::now();
    for (size_t it = 0; it < 100; it++) {
      marlin_matmul_layer.Forward(&input_activation, &weightPrePack, &output);
    }
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto end_time = std::chrono::high_resolution_clock::now();
    default_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - begin_time).count();
  }

  printf("MarlinMatMulLayerTest time: %ld ms\n", default_duration);

  // 按照GPTQ计算逻辑计算基准结果
  torch::Tensor t_weight =
      torch::from_blob(weight.GetPtr<void>(), {max_k / pack_factor, max_n}, torch::TensorOptions().dtype(torch::kInt32))
          .to(torch::Device(torch::kCUDA, kDeviceRank));
  torch::Tensor t_scale = torch::from_blob(scales.GetPtr<void>(), {max_k / groupsize, max_n},
                                           torch::TensorOptions().dtype(GetTorchDataType<device_type>()))
                              .to(torch::Device(torch::kCUDA, kDeviceRank));
  torch::Tensor t_a = torch::from_blob(input_activation.GetPtr<void>(), {m, max_k},
                                       torch::TensorOptions().dtype(GetTorchDataType<device_type>()))
                          .to(torch::Device(torch::kCUDA, kDeviceRank));
  torch::Tensor ref = GetRefGptq(t_a, t_weight, t_scale);

  // 验证输出形状
  EXPECT_EQ(output.shape[0], m);
  EXPECT_EQ(output.shape[1], max_n);

  // 验证结果
  std::vector<dtype> ref_host(m * max_n);
  std::vector<dtype> output_host(m * max_n);
  Memcpy(ref_host.data(), ref.data_ptr(), ref_host.size() * sizeof(dtype), MEMCPY_DEVICE_TO_HOST);
  Memcpy(output_host.data(), output.GetPtr<void>(), output_host.size() * sizeof(dtype), MEMCPY_DEVICE_TO_HOST);
  StreamSynchronize(context_->device->GetMemoryManageStream());
  for (size_t idx = 0; idx < m * max_n; idx++) {
    EXPECT_NEAR(ref_host[idx], output_host[idx], 1.0);  // 算出来的结果数量级较大，不能用EXPECT_FLOAT_EQ完全比较
  }

#endif
}

TEST_F(LayerTest, BatchedMatMulLayerTest) {
#ifdef ENABLE_CUDA
  constexpr int kDeviceRank = 0;
  using dtype = half_float::half;
  using device_type = half;
  cublasHandle_t cublas_handle;
  cublasLtHandle_t cublaslt_handle;
  cublasCreate(&cublas_handle);
  cublasLtCreate(&cublaslt_handle);

  const int batch_size = 4;
  const int m = 32;
  const int n = 64;
  const int k = 128;

  BatchedMatMulLayer batched_matmul_layer;
  batched_matmul_layer.Init({}, runtime_config, context_, kDeviceRank);

  Tensor input_a = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, batch_size, k});
  Tensor input_b = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {batch_size, k, n});
  Tensor output = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, batch_size, n});

  std::vector<dtype> input_a_host(input_a.GetElementNumber());
  std::vector<dtype> input_b_host(input_b.GetElementNumber());
  std::default_random_engine eng;
  std::uniform_real_distribution<float> random_range(-1, 1);

  for (size_t i = 0; i < input_a.GetElementNumber(); ++i) {
    input_a_host[i] = static_cast<dtype>(random_range(eng));
  }
  MemcpyAsync(input_a.GetPtr<void>(), input_a_host.data(), input_a.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());

  for (size_t i = 0; i < input_b.GetElementNumber(); ++i) {
    input_b_host[i] = static_cast<dtype>(random_range(eng));
  }
  MemcpyAsync(input_b.GetPtr<void>(), input_b_host.data(), input_b.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetMemoryManageStream());

  StreamSynchronize(context_->device->GetMemoryManageStream());

  EXPECT_TRUE(batched_matmul_layer.Forward(&input_a, &input_b, &output).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 验证输出形状
  EXPECT_EQ(output.shape.size(), 3);
  EXPECT_EQ(output.shape[0], m);
  EXPECT_EQ(output.shape[1], batch_size);
  EXPECT_EQ(output.shape[2], n);

  // 使用cublas计算参考结果进行验证
  Tensor ref_output = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, batch_size, n});

  // 对每个batch单独计算矩阵乘法作为参考
  for (int b = 0; b < batch_size; ++b) {
    float alpha = 1.0f;
    float beta = 0.0f;

    void* a_ptr = static_cast<char*>(input_a.GetPtr<void>()) + b * k * sizeof(device_type);
    void* b_ptr = static_cast<char*>(input_b.GetPtr<void>()) + b * k * n * sizeof(device_type);
    void* c_ptr = static_cast<char*>(ref_output.GetPtr<void>()) + b * n * sizeof(device_type);

    cublasGemmEx(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, b_ptr, CUDA_R_16F, n, a_ptr, CUDA_R_16F,
                 batch_size * k, &beta, c_ptr, CUDA_R_16F, batch_size * n, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
  }

  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 比较结果
  std::vector<dtype> output_host(output.GetElementNumber());
  std::vector<dtype> ref_output_host(ref_output.GetElementNumber());

  Memcpy(output_host.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  Memcpy(ref_output_host.data(), ref_output.GetPtr<void>(), ref_output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);

  for (size_t i = 0; i < output.GetElementNumber(); ++i) {
    EXPECT_NEAR(static_cast<float>(output_host[i]), static_cast<float>(ref_output_host[i]), 1e-2);
  }

  cublasDestroy(cublas_handle);
  cublasLtDestroy(cublaslt_handle);
#endif
}

TEST_F(LayerTest, MacheteSearchStatusTest) {
#ifdef ENABLE_CUDA
  if (context_->device->ext->GetComputeCapacity() != 90) {
    return;
  }
  constexpr int kDeviceRank = 0;

  // 初始化参数
  const size_t max_m = 32768;  // 32K
  std::vector<std::pair<const size_t, const size_t>> n_k_pairs = {
      {1024, 2048}, {2048, 1024}, {1024, 1024}, {2048, 2048}};
  const size_t groupsize = 128;
  const bool is_awq = false;
  const bool is_gptq_desc = false;
  const bool is_k_full = false;
  const bool cutlass_use_gemv_cuda_core = false;

  std::shared_ptr<LayerWorkspaceManager> workspace_mgr = std::make_shared<LayerWorkspaceManager>(kDeviceRank);
  auto layer_info = ConvertModelConfigToLayerCreateInfo(model_config);
  auto t1 = std::chrono::high_resolution_clock::now();
  {
    std::shared_ptr<MatMulLayerFactory> matmul_layer_factory =
        std::make_shared<MatMulLayerFactory>(runtime_config, kDeviceRank, context_);
    for (const auto& nk : n_k_pairs) {
      std::shared_ptr<BaseLayer> layer =
          matmul_layer_factory->CreateLayer(TYPE_I4_GROUP, TYPE_FP16, TYPE_FP16,
                                            {max_m, nk.first, nk.second, groupsize, is_awq, is_gptq_desc, is_k_full,
                                             cutlass_use_gemv_cuda_core, TYPE_I4_GROUP},
                                            QUANT_GPTQ, MACHETE_LINEAR_BACKEND);
      layer->SetWorkspaceBuffer(workspace_mgr->GetWorkspace(layer->GetWorkspaceSize()));
      layer->Preprocess(layer_info, runtime_config);
    }
  }

  Singleton<MacheteSearchStatus>::GetInstance()->ClearMacheteSchedule();
  Singleton<MacheteSearchStatus>::GetInstance()->ClearMacheteWorkspace();

  auto t2 = std::chrono::high_resolution_clock::now();
  {
    std::shared_ptr<MatMulLayerFactory> matmul_layer_factory =
        std::make_shared<MatMulLayerFactory>(runtime_config, kDeviceRank, context_);

    auto func = [&]() {
      for (size_t layer_idx = 0; layer_idx < model_config.num_layer; layer_idx++) {
        for (const auto& nk : n_k_pairs) {
          std::shared_ptr<BaseLayer> layer =
              matmul_layer_factory->CreateLayer(TYPE_I4_GROUP, TYPE_FP16, TYPE_FP16,
                                                {max_m, nk.first, nk.second, groupsize, is_awq, is_gptq_desc, is_k_full,
                                                 cutlass_use_gemv_cuda_core, TYPE_I4_GROUP},
                                                QUANT_GPTQ, MACHETE_LINEAR_BACKEND);
          layer->SetWorkspaceBuffer(workspace_mgr->GetWorkspace(layer->GetWorkspaceSize()));
          layer->Preprocess(layer_info, runtime_config);
        }
      }
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
      threads.emplace_back(func);
    }
    for (auto& t : threads) {
      t.join();
    }
  }

  auto t3 = std::chrono::high_resolution_clock::now();
  auto duration12 = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1);
  auto duration23 = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2);

  printf("time1: %ld, time2: %ld\n", duration12.count(), duration23.count());

  // 有缓存，创建多次耗时不应该增加太多
  EXPECT_TRUE(2 * duration12.count() > duration23.count());

#endif
}

TEST_F(LayerTest, CutlassSearchStatusTest) {
#ifdef ENABLE_CUDA
  constexpr int kDeviceRank = 0;

  // 初始化参数
  const size_t max_m = 8192;  // 8K
  std::vector<std::pair<const size_t, const size_t>> n_k_pairs = {
      {1024, 2048}, {2048, 1024}, {1024, 1024}, {2048, 2048}};
  const size_t groupsize = 128;
  const bool is_awq = false;
  const bool is_gptq_desc = false;
  const bool is_k_full = false;
  const bool cutlass_use_gemv_cuda_core = true;
  std::shared_ptr<LayerWorkspaceManager> workspace_mgr = std::make_shared<LayerWorkspaceManager>(kDeviceRank);
  auto layer_info = ConvertModelConfigToLayerCreateInfo(model_config);
  auto t1 = std::chrono::high_resolution_clock::now();
  {
    std::shared_ptr<MatMulLayerFactory> matmul_layer_factory =
        std::make_shared<MatMulLayerFactory>(runtime_config, kDeviceRank, context_);
    for (const auto& nk : n_k_pairs) {
      std::shared_ptr<BaseLayer> layer =
          matmul_layer_factory->CreateLayer(TYPE_I4_GROUP, TYPE_FP16, TYPE_FP16,
                                            {max_m, nk.first, nk.second, groupsize, is_awq, is_gptq_desc, is_k_full,
                                             cutlass_use_gemv_cuda_core, TYPE_I4_GROUP},
                                            QUANT_GPTQ, CUTLASS_LINEAR_BACKEND);
      layer->SetWorkspaceBuffer(workspace_mgr->GetWorkspace(layer->GetWorkspaceSize()));
      layer->Preprocess(layer_info, runtime_config);
    }
  }

  Singleton<CutlassSearchStatus>::GetInstance()->ClearCutlassSchedule();
  Singleton<CutlassSearchStatus>::GetInstance()->ClearCutlassWorkspace();

  auto t2 = std::chrono::high_resolution_clock::now();
  {
    std::shared_ptr<MatMulLayerFactory> matmul_layer_factory =
        std::make_shared<MatMulLayerFactory>(runtime_config, kDeviceRank, context_);

    auto func = [&]() {
      for (size_t layer_idx = 0; layer_idx < model_config.num_layer; layer_idx++) {
        for (const auto& nk : n_k_pairs) {
          std::shared_ptr<BaseLayer> layer =
              matmul_layer_factory->CreateLayer(TYPE_I4_GROUP, TYPE_FP16, TYPE_FP16,
                                                {max_m, nk.first, nk.second, groupsize, is_awq, is_gptq_desc, is_k_full,
                                                 cutlass_use_gemv_cuda_core, TYPE_I4_GROUP},
                                                QUANT_GPTQ, CUTLASS_LINEAR_BACKEND);
          layer->SetWorkspaceBuffer(workspace_mgr->GetWorkspace(layer->GetWorkspaceSize()));
          layer->Preprocess(layer_info, runtime_config);
        }
      }
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
      threads.emplace_back(func);
    }
    for (auto& t : threads) {
      t.join();
    }
  }

  auto t3 = std::chrono::high_resolution_clock::now();
  auto duration12 = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1);
  auto duration23 = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2);

  printf("time1: %ld, time2: %ld\n", duration12.count(), duration23.count());

  // 有缓存，创建多次耗时不应该增加太多
  EXPECT_TRUE(2 * duration12.count() > duration23.count());

#endif
}

TEST_F(LayerTest, FinegrainedMixedDtypeGemmLayerTest) {
#ifdef ENABLE_CUDA
  // 仅在 SM90 架构上运行此测试
  if (context_->device->ext->GetComputeCapacity() != 90) {
    return;
  }

  constexpr int kDeviceRank = 0;
  runtime_config.inter_data_type = TYPE_BF16;

  // ============================================================================
  // 第一部分：初始化层参数和工作空间
  // ============================================================================

  // GEMM 参数配置
  // - max_m: 最大 batch size，用于分配工作空间
  // - n, k: 矩阵维度
  // - group_size: 量化分组大小
  // - decode_tactic.size() = max_batch_size + 1 = 129，用于区分 decode/prefill 分支
  const size_t max_m = 1024;
  const size_t n = 1024;
  const size_t k = 1024;
  const size_t group_size = 128;
  const bool has_zero = false;

  // 创建层实例并初始化
  FinegrainedMixedDtypeGemmLayer finegrained_gemm_layer;
  FinegrainedMixedDtypeGemmLayerParameters params{.m = max_m,
                                                  .n = n,
                                                  .k = k,
                                                  .group_size = group_size,
                                                  .has_zero = has_zero,
                                                  .activation_type = TYPE_FP8_E4M3,
                                                  .output_type = TYPE_BF16};
  finegrained_gemm_layer.Init({params}, runtime_config, context_, kDeviceRank);

  // 分配工作空间
  size_t workspace_size = finegrained_gemm_layer.GetWorkspaceSize();
  Tensor workspace = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {workspace_size});
  std::shared_ptr<Tensor> workspace_ptr = std::make_shared<Tensor>(workspace);
  finegrained_gemm_layer.SetWorkspaceBuffer(workspace_ptr);

  // ============================================================================
  // 第二部分：准备共享的权重张量
  // ============================================================================

  Tensor weight = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, {k, n / 2});
  Tensor input_scale = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1});
  Tensor weight_scale = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {k / group_size, n});

  // 绑定 scales 和 alpha 到权重张量
  weight.input_scales = &input_scale;
  weight.weight_scales = &weight_scale;
  weight.alpha = 1.0f;

  // ============================================================================
  // 第三部分：测试默认 tactic（跳过算子搜索）
  // ============================================================================

  // 设置环境变量跳过算子搜索，使用默认 tactic
  auto layer_info = ConvertModelConfigToLayerCreateInfo(model_config);
  {
    ScopedEnv quant_profile("QUANT_PROFILE");
    setenv("QUANT_PROFILE", "0", 1);
    finegrained_gemm_layer.Preprocess(layer_info, runtime_config);
  }

  // 测试 decode 分支：m=16 < max_batch_size=128
  const size_t m_decode = 16;
  Tensor input_decode = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m_decode, k});
  Tensor output_default = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m_decode, n});
  EXPECT_TRUE(finegrained_gemm_layer.Forward(&input_decode, &weight, &output_default).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 验证输出形状
  EXPECT_EQ(output_default.shape[0], m_decode);
  EXPECT_EQ(output_default.shape[1], n);

  // ============================================================================
  // 第四部分：测试算子搜索和最优 tactic
  // ============================================================================

  // 执行算子搜索
  finegrained_gemm_layer.Preprocess(layer_info, runtime_config);
  // 再次调用验证缓存复用
  finegrained_gemm_layer.Preprocess(layer_info, runtime_config);

  // 使用最优 tactic 执行 Forward
  Tensor output_optimized = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m_decode, n});
  EXPECT_TRUE(finegrained_gemm_layer.Forward(&input_decode, &weight, &output_optimized).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 验证输出形状
  EXPECT_EQ(output_optimized.shape[0], m_decode);
  EXPECT_EQ(output_optimized.shape[1], n);

  // ============================================================================
  // 第五部分：测试带 pre_quant_scales 的情况
  // ============================================================================

  Tensor pre_quant_scales = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {k});
  weight.pre_quant_scales = &pre_quant_scales;

  Tensor output_with_prequant = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m_decode, n});
  EXPECT_TRUE(finegrained_gemm_layer.Forward(&input_decode, &weight, &output_with_prequant).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 验证输出形状
  EXPECT_EQ(output_with_prequant.shape[0], m_decode);
  EXPECT_EQ(output_with_prequant.shape[1], n);

  // 重置 pre_quant_scales
  weight.pre_quant_scales = nullptr;

  // ============================================================================
  // 第六部分：测试 prefill 分支
  // ============================================================================

  // m=256 > max_batch_size=128，命中 prefill 分支
  const size_t m_prefill = 256;
  Tensor input_prefill = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m_prefill, k});
  Tensor output_prefill = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m_prefill, n});
  EXPECT_TRUE(finegrained_gemm_layer.Forward(&input_prefill, &weight, &output_prefill).OK());
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  // 验证输出形状
  EXPECT_EQ(output_prefill.shape[0], m_prefill);
  EXPECT_EQ(output_prefill.shape[1], n);
#endif
}

TEST_F(LayerTest, BlockwiseMatMulLayerBackendSweepTest) {
#ifdef ENABLE_CUDA
  if (context_->device->ext->GetComputeCapacity() != 90) {
    GTEST_SKIP() << "BlockwiseMatMulLayer requires SM90 (Hopper) architecture";
  }

  constexpr int kDeviceRank = 0;
  constexpr size_t block_size = 128;
  runtime_config.inter_data_type = TYPE_BF16;
  ScopedEnv quant_profile("QUANT_PROFILE");
  setenv("QUANT_PROFILE", "0", 1);

  // All 4 backends
  const std::vector<BlockwiseMatMulLayer::Fp8GemmType> all_types = {
      BlockwiseMatMulLayer::Fp8GemmType::Cutlass,
      BlockwiseMatMulLayer::Fp8GemmType::DeepGemm,
      BlockwiseMatMulLayer::Fp8GemmType::DeepGemmSwapAB,
      BlockwiseMatMulLayer::Fp8GemmType::BridgeDeepGemm,
  };

  auto type_name = [](BlockwiseMatMulLayer::Fp8GemmType t) -> const char* {
    switch (t) {
      case BlockwiseMatMulLayer::Fp8GemmType::Cutlass:
        return "Cutlass";
      case BlockwiseMatMulLayer::Fp8GemmType::DeepGemm:
        return "DeepGemm";
      case BlockwiseMatMulLayer::Fp8GemmType::DeepGemmSwapAB:
        return "SwapAB";
      case BlockwiseMatMulLayer::Fp8GemmType::BridgeDeepGemm:
        return "BridgeDG";
      default:
        return "Unknown";
    }
  };

  auto test_one_nk = [&](const char* label, size_t n, size_t k) {
    const size_t n_groups = n / block_size;
    const size_t k_groups = k / block_size;
    constexpr size_t max_m = 8192;

    // Create random FP8 weight + scales on GPU
    Tensor weight = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E4M3, {n, k});
    Tensor weight_scales = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {n_groups, k_groups});
    weight.weight_scales = &weight_scales;
    {
      auto dev = torch::Device(torch::kCUDA, kDeviceRank);
      auto w = torch::randint(-128, 127, {static_cast<int64_t>(n), static_cast<int64_t>(k)},
                              torch::TensorOptions().dtype(torch::kFloat32).device(dev));
      MemcpyAsync(weight.GetPtr<void>(), w.to(torch::kFloat8_e4m3fn).data_ptr(), weight.GetTotalBytes(),
                  MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());
      auto ws = torch::rand({static_cast<int64_t>(n_groups), static_cast<int64_t>(k_groups)},
                            torch::TensorOptions().dtype(torch::kFloat32).device(dev))
                    .abs() +
                0.1f;
      MemcpyAsync(weight_scales.GetPtr<void>(), ws.data_ptr(), weight_scales.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                  context_->device->GetMemoryManageStream());
      StreamSynchronize(context_->device->GetMemoryManageStream());
    }

    // Init layer (QUANT_PROFILE=0 skips search, SetGemmType overrides per measurement)
    BlockwiseMatMulLayer layer;
    layer.Init({max_m, n, k, block_size, weight}, runtime_config, context_, kDeviceRank);
    std::shared_ptr<LayerWorkspaceManager> wm = std::make_shared<LayerWorkspaceManager>(kDeviceRank);
    layer.SetWorkspaceBuffer(wm->GetWorkspace(layer.GetWorkspaceSize()));
    auto layer_info = ConvertModelConfigToLayerCreateInfo(model_config);
    layer.Preprocess(layer_info, runtime_config);

    cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
    constexpr int kWarmup = 10;
    constexpr int kMeasure = 20;

    // Pre-allocate max-sized tensors, reuse across all m (only shapes change)
    auto dev = torch::Device(torch::kCUDA, kDeviceRank);
    auto big_act = torch::randn({static_cast<int64_t>(max_m), static_cast<int64_t>(k)},
                                torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
    Tensor input = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_m, k});
    MemcpyAsync(input.GetPtr<void>(), big_act.data_ptr(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());

    Tensor output = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_m, n});
    std::vector<Tensor> in_tensors = {input, weight};
    std::vector<Tensor> out_tensors = {output};

    printf("\n========== %s N=%-4zu K=%-4zu  m=1..256 ==========\n", label, n, k);
    printf("%-6s", "m");
    for (auto t : all_types) printf(" %-12s", type_name(t));
    printf(" %-12s\n", "Best");

    std::vector<size_t> best_counts(all_types.size(), 0);

    for (size_t m = 1; m <= 256; m++) {
      // Slice to first m rows: update shapes, buffer pointers unchanged
      in_tensors[0].shape = {m, k};
      out_tensors[0].shape = {m, n};

      float best_us = std::numeric_limits<float>::max();
      size_t best_idx = 0;
      std::vector<float> times_us;

      for (size_t ti = 0; ti < all_types.size(); ++ti) {
        layer.SetGemmType(all_types[ti]);
        float ms = MeasureCudaExecutionTime([&] { layer.Forward(&in_tensors[0], &in_tensors[1], &out_tensors[0]); },
                                            stream, kWarmup, kMeasure,
                                            /*flush_l2=*/false);
        float us = ms * 1000.0f;
        times_us.push_back(us);
        if (ms < best_us) {
          best_us = ms;
          best_idx = ti;
        }
      }
      ++best_counts[best_idx];

      printf("%-6zu", m);
      for (float us : times_us) printf(" %-12.1f", us);
      printf(" %-12s\n", type_name(all_types[best_idx]));
    }

    // Summary
    printf("\n--- Best backend counts for %s N=%-4zu K=%-4zu ---\n", label, n, k);
    for (size_t ti = 0; ti < all_types.size(); ++ti) {
      printf("  %-12s: %3zu / 256 (%.1f%%)\n", type_name(all_types[ti]), best_counts[ti],
             100.0f * best_counts[ti] / 256.0f);
    }
  };

  // DSv4 Flash (TP=4) shapes (from model config)
  const size_t hidden = 4096, moe_inter = 2048, head_dim = 512, num_heads = 64;
  const size_t q_lora_rank = 1024, o_lora_rank = 1024, o_groups = 8, tp = 4;
  test_one_nk("wq_b       ", num_heads * head_dim / tp, q_lora_rank);
  test_one_nk("wo_b       ", hidden, o_groups * o_lora_rank / tp);
  test_one_nk("gate_up_proj", moe_inter * 2 / tp, hidden);
  test_one_nk("down_proj  ", hidden, moe_inter / tp);
  test_one_nk("wqkv_a     ", q_lora_rank + head_dim, hidden);
#endif
}

// The SM90 sweep test above drives the full backend search, so on SM90 the Init
// fallback (deepgemm_enabled_ = false when built without DeepGEMM) is already
// exercised there. On SM120, block-128 keeps the Cutlass FP8 path while
// block-32 uses the independent DeepSeek bridge.
TEST_F(LayerTest, BlockwiseMatMulLayerInitFallbackTest) {
#ifdef ENABLE_CUDA
  if (context_->device->ext->GetComputeCapacity() == 90) {
    GTEST_SKIP() << "covered by BlockwiseMatMulLayerBackendSweepTest on SM90";
  }

  constexpr int kDeviceRank = 0;
  constexpr size_t block_size = 128;
  constexpr size_t max_m = 2048;  // multiple of the 256 alignment Init requires
  constexpr size_t n = 2048;
  constexpr size_t k = 4096;
  runtime_config.inter_data_type = TYPE_BF16;

  // FP8 blockwise weight (+ per-block scales) with shapes only, nothing read in Init.
  Tensor weight = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E4M3, {n, k});
  Tensor weight_scales = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {n / block_size, k / block_size});
  weight.weight_scales = &weight_scales;

  BlockwiseMatMulLayer layer;
  Status st = layer.Init({max_m, n, k, block_size, weight}, runtime_config, context_, kDeviceRank);
  EXPECT_TRUE(st.OK()) << st.GetMessage();
#else
  GTEST_SKIP() << "requires CUDA support";
#endif
}

// 32x32-block FP8: block-32 blockwise matmul is forced onto the patched
// official DeepGEMM bridge (sm90_fp8_gemm_1d2d SF_GRAN=32). Verifies forced
// routing (no search, every m picks BridgeDeepGemm) and bridge correctness
// across decode/prefill m buckets (including K not divisible by 128).
TEST_F(LayerTest, BlockwiseMatMulLayerW32A32Test) {
#ifdef ENABLE_CUDA
  const int compute_capacity = context_->device->ext->GetComputeCapacity();
  if (compute_capacity != 90 && compute_capacity != 120) {
    GTEST_SKIP() << "Block-32 requires the SM90 or SM120 DeepSeek bridge";
  }

  constexpr int kDeviceRank = 0;
  constexpr size_t block_size = 32;
  constexpr size_t n = 512;
  constexpr size_t k = 768;
  constexpr size_t max_m = 1024;
  runtime_config.inter_data_type = TYPE_BF16;

  auto run_block32_case = [&](size_t n_case, size_t k_case, size_t max_m_case) {
    // Seed 0 exercises FP8 rounding boundaries, including the TP8 K=288 case.
    torch::manual_seed(0);
    const size_t n_g = (n_case + block_size - 1) / block_size;
    const size_t k_g = (k_case + block_size - 1) / block_size;
    Tensor weight = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E4M3, {n_case, k_case});
    Tensor weight_scales = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {n_g, k_g});
    weight.weight_scales = &weight_scales;
    auto dev = torch::Device(torch::kCUDA, kDeviceRank);
    auto w = torch::randint(-100, 100, {static_cast<int64_t>(n_case), static_cast<int64_t>(k_case)},
                            torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto w_fp8 = w.to(torch::kFloat8_e4m3fn);
    MemcpyAsync(weight.GetPtr<void>(), w_fp8.data_ptr(), weight.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    auto ws = torch::rand({static_cast<int64_t>(n_g), static_cast<int64_t>(k_g)},
                          torch::TensorOptions().dtype(torch::kFloat32).device(dev)) *
              0.1f;
    if (compute_capacity == 120) ws = torch::exp2(torch::ceil(torch::log2(ws)));
    MemcpyAsync(weight_scales.GetPtr<void>(), ws.data_ptr(), weight_scales.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());

    BlockwiseMatMulLayer layer;
    layer.Init({max_m_case, n_case, k_case, block_size, weight}, runtime_config, context_, kDeviceRank);
    std::shared_ptr<LayerWorkspaceManager> wm = std::make_shared<LayerWorkspaceManager>(kDeviceRank);
    layer.SetWorkspaceBuffer(wm->GetWorkspace(layer.GetWorkspaceSize()));
    auto layer_info = ConvertModelConfigToLayerCreateInfo(model_config);
    // Forced routing: Preprocess only warms the bridge JIT (no search) and every m must
    // pick the bridge backend.
    layer.Preprocess(layer_info, runtime_config);
    for (size_t m : {size_t(1), size_t(4), size_t(64), size_t(512), size_t(max_m_case)}) {
      auto picked = layer.PickGemmType(m);
      EXPECT_EQ(picked, BlockwiseMatMulLayer::Fp8GemmType::BridgeDeepGemm)
          << "n=" << n_case << " k=" << k_case << " m=" << m << " picked=" << static_cast<int>(picked);
    }

    Tensor input = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_m_case, k_case});
    Tensor output = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_m_case, n_case});
    for (size_t m : {size_t(1), size_t(4), size_t(37), size_t(128), size_t(1000)}) {
      if (m > max_m_case) continue;
      auto act = torch::randn({static_cast<int64_t>(m), static_cast<int64_t>(k_case)},
                              torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
      MemcpyAsync(input.GetPtr<void>(), act.data_ptr(), m * k_case * GetTypeSize(TYPE_BF16), MEMCPY_DEVICE_TO_DEVICE,
                  context_->device->GetMemoryManageStream());
      StreamSynchronize(context_->device->GetMemoryManageStream());
      input.shape = {m, k_case};
      output.shape = {m, n_case};

      EXPECT_TRUE(layer.Forward(&input, &weight, &output).OK());
      StreamSynchronize(context_->device->GetPrimaryComputeStream());

      // Reference: emulate the layer's per-token-group fp8 activation quant,
      // then dequantized block matmul in fp32.
      auto act_f = act.to(torch::kFloat32);
      auto act_g = act_f.view({static_cast<int64_t>(m), static_cast<int64_t>(k_g), static_cast<int64_t>(block_size)});
      auto absmax = std::get<0>(act_g.abs().max(/*dim=*/-1));
      // Tensor/scalar division multiplies by a rounded reciprocal in PyTorch.
      // Use tensor/tensor division to match the CUDA quantizer's amax / 448;
      // a one-ULP scale difference can change rounding at FP8 midpoints.
      auto a_scale = absmax.clamp_min(1e-10f) / torch::full_like(absmax, 448.0f);
      if (compute_capacity == 120) a_scale = torch::exp2(torch::ceil(torch::log2(a_scale)));
      auto a_q = ((act_g / a_scale.unsqueeze(-1)).clamp(-448.0f, 448.0f)).to(torch::kFloat8_e4m3fn).to(torch::kFloat32);
      auto a_deq = a_q * a_scale.unsqueeze(-1);
      auto w_deq = w_fp8.to(torch::kFloat32) * ws.repeat_interleave(static_cast<int64_t>(block_size), /*dim=*/0)
                                                   .repeat_interleave(static_cast<int64_t>(block_size), /*dim=*/1);
      auto ref = torch::zeros({static_cast<int64_t>(m), static_cast<int64_t>(n_case)},
                              torch::TensorOptions().dtype(torch::kFloat32).device(dev));
      for (int64_t g = 0; g < static_cast<int64_t>(k_g); ++g) {
        ref += a_deq.select(1, g).matmul(
            w_deq.narrow(1, g * static_cast<int64_t>(block_size), static_cast<int64_t>(block_size)).transpose(0, 1));
      }

      auto out = torch::from_blob(output.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(n_case)},
                                  torch::TensorOptions().dtype(torch::kBFloat16).device(dev))
                     .to(torch::kFloat32);
      const float ref_max = ref.abs().max().item<float>();
      auto within_tol = (out - ref).abs() <= (0.02f * ref.abs() + 0.01f * ref_max);
      EXPECT_TRUE(within_tol.all().item<bool>()) << "bridge n=" << n_case << " k=" << k_case << " m=" << m;
    }
  };

  // Regular shape (K % 128 == 0) and a K that only satisfies K % 32 == 0
  // (800 = 32 * 25), which only the patched bridge kernel supports.
  run_block32_case(n, k, max_m);
  run_block32_case(n, 800, 512);
  run_block32_case(5120, 288, 128);  // V4.1 shared expert down projection under TP8
#endif
}

// Regression test for the KLLM_FC_TRANS_B weight layout (KSAN-203): the same logical weight must
// produce the same GEMM whether it is consumed as [k, n] with (CUBLAS_OP_N, N) or kept as the
// checkpoint's [n, k] and read with (CUBLAS_OP_T, N). Covers a non-square (qkv-like) n and the
// fp32-output variant, which shares the same leading-dimension / op selection.
TEST_F(LayerTest, MatMulLayerUntransposedWeightTest) {
#ifdef ENABLE_CUDA
  constexpr int kDeviceRank = 0;
  constexpr size_t k = 256;
  constexpr size_t n = 384;  // non-square N != K, as in a fused qkv projection
  runtime_config.inter_data_type = TYPE_FP16;

  auto dev = torch::Device(torch::kCUDA, kDeviceRank);
  auto fp16_opts = torch::TensorOptions().dtype(torch::kFloat16).device(dev);
  // The checkpoint layout is [n, k]; the historical path consumes the Permute2D output [k, n].
  auto weight_nk = torch::randn({static_cast<int64_t>(n), static_cast<int64_t>(k)}, fp16_opts);
  auto weight_kn = weight_nk.transpose(0, 1).contiguous();

  Tensor weight_transposed = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {k, n});
  Tensor weight_untransposed = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {n, k});
  MemcpyAsync(weight_transposed.GetPtr<void>(), weight_kn.data_ptr(), weight_transposed.GetTotalBytes(),
              MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());
  MemcpyAsync(weight_untransposed.GetPtr<void>(), weight_nk.data_ptr(), weight_untransposed.GetTotalBytes(),
              MEMCPY_DEVICE_TO_DEVICE, context_->device->GetMemoryManageStream());
  StreamSynchronize(context_->device->GetMemoryManageStream());

  auto create_layer = [&](bool untransposed) {
    auto layer = std::make_shared<MatMulLayer>();
    std::vector<std::any> params;
    if (untransposed) {
      // MatMulLayer reads the layout flag at index 2, behind (skip_quant, swiglu_limit).
      params = {std::any(), std::any(), true};
    }
    EXPECT_TRUE(layer->Init(params, runtime_config, context_, kDeviceRank).OK());
    auto workspace_mgr = std::make_shared<LayerWorkspaceManager>(kDeviceRank);
    layer->SetWorkspaceBuffer(workspace_mgr->GetWorkspace(layer->GetWorkspaceSize()));
    return layer;
  };
  auto transposed_layer = create_layer(false);
  auto untransposed_layer = create_layer(true);
  EXPECT_FALSE(transposed_layer->ConsumesUntransposedWeight());
  EXPECT_TRUE(untransposed_layer->ConsumesUntransposedWeight());

  // m=1 exercises the GEMV-shaped decode GEMM, m=7 a prefill-shaped one.
  for (const size_t m : {size_t(1), size_t(7)}) {
    auto a = torch::randn({static_cast<int64_t>(m), static_cast<int64_t>(k)}, fp16_opts);
    auto ref = torch::matmul(a.to(torch::kFloat32), weight_nk.to(torch::kFloat32).transpose(0, 1));

    Tensor input = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, k});
    MemcpyAsync(input.GetPtr<void>(), a.data_ptr(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());

    Tensor output_transposed = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, n});
    Tensor output_untransposed = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {m, n});
    output_transposed.shape = {m, n};
    output_untransposed.shape = {m, n};
    EXPECT_TRUE(transposed_layer->Forward(&input, &weight_transposed, &output_transposed).OK());
    EXPECT_TRUE(untransposed_layer->Forward(&input, &weight_untransposed, &output_untransposed).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());

    const float ref_max = ref.abs().max().item<float>();
    for (const Tensor* output : {&output_transposed, &output_untransposed}) {
      auto out = torch::from_blob(output->GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(n)}, fp16_opts)
                     .to(torch::kFloat32);
      auto within_tol = (out - ref).abs() <= (0.02f * ref.abs() + 0.01f * ref_max);
      EXPECT_TRUE(within_tol.all().item<bool>()) << "m=" << m << " k=" << k << " n=" << n;
      EXPECT_EQ(output->shape[0], m);
      EXPECT_EQ(output->shape[1], n);
    }

    // The fp32-output variant uses the same untransposed flag and leading dimension.
    Tensor output_fp32 = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {m, n});
    output_fp32.shape = {m, n};
    EXPECT_TRUE(untransposed_layer->Forward(&input, &weight_untransposed, &output_fp32).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    auto out_fp32 = torch::from_blob(output_fp32.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(n)},
                                     torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto fp32_ok = (out_fp32 - ref).abs() <= (0.01f * ref.abs() + 0.005f * ref_max);
    EXPECT_TRUE(fp32_ok.all().item<bool>()) << "fp32 out m=" << m;
  }
#endif
}

TEST_F(LayerTest, MatMulLayerSmallNBf16FastPathTest) {
#ifdef ENABLE_CUDA
  if (context_->device->ext->GetComputeCapacity() < 80) {
    GTEST_SKIP() << "BF16 MMA fast path requires SM80+";
  }
  ScopedEnv ws_env_guard("MATMUL_LAYER_USE_WORKSPACE");
  unsetenv("MATMUL_LAYER_USE_WORKSPACE");

  constexpr int kDeviceRank = 0;
  constexpr size_t k = 5120;
  runtime_config.inter_data_type = TYPE_BF16;

  // Default switch is OFF: SM90 must not enable cuBLASLt workspace by default (unless tuned).
  EXPECT_FALSE(runtime_config.enable_small_n_bf16_gemm);
  if (context_->device->ext->GetComputeCapacity() == 90 && !context_->device->ext->GetGPUGemmAlgoHelper().IsInit()) {
    auto default_layer = std::make_shared<MatMulLayer>();
    EXPECT_TRUE(default_layer->Init({}, runtime_config, context_, kDeviceRank).OK());
    EXPECT_EQ(default_layer->GetWorkspaceSize(), 0u);
  }

  // Enabling the YAML-backed switch opens both InvokeSmallNMmaBf16Gemm and SM90 workspace together.
  runtime_config.enable_small_n_bf16_gemm = true;

  auto dev = torch::Device(torch::kCUDA, kDeviceRank);
  auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
  auto workspace_mgr = std::make_shared<LayerWorkspaceManager>(kDeviceRank);

  for (const size_t n : {size_t(128), size_t(384)}) {
    auto layer = std::make_shared<MatMulLayer>();
    EXPECT_TRUE(layer->Init({}, runtime_config, context_, kDeviceRank).OK());
    const size_t ws_size = layer->GetWorkspaceSize();
    if (context_->device->ext->GetComputeCapacity() == 90) {
      EXPECT_GT(ws_size, 0u);
    }
    layer->SetWorkspaceBuffer(workspace_mgr->GetWorkspace(ws_size));

    auto weight_kn = torch::randn({static_cast<int64_t>(k), static_cast<int64_t>(n)}, bf16_opts) * 0.1f;
    Tensor weight = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {k, n});
    MemcpyAsync(weight.GetPtr<void>(), weight_kn.data_ptr(), weight.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());

    for (const size_t m : {size_t(1), size_t(6), size_t(12), size_t(16), size_t(17), size_t(24), size_t(30),
                           size_t(32), size_t(36), size_t(48)}) {
      auto a = torch::randn({static_cast<int64_t>(m), static_cast<int64_t>(k)}, bf16_opts) * 0.1f;
      auto ref = torch::matmul(a.to(torch::kFloat32), weight_kn.to(torch::kFloat32));
      Tensor input = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, k});
      MemcpyAsync(input.GetPtr<void>(), a.data_ptr(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                  context_->device->GetMemoryManageStream());
      StreamSynchronize(context_->device->GetMemoryManageStream());

      Tensor output = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {m, n});
      // Run twice consecutively to verify semaphore reset across invocations.
      for (int iter = 0; iter < 2; ++iter) {
        EXPECT_TRUE(layer->Forward(&input, &weight, &output).OK());
        StreamSynchronize(context_->device->GetPrimaryComputeStream());
        EXPECT_EQ(output.shape[0], m);
        EXPECT_EQ(output.shape[1], n);
        auto out = torch::from_blob(output.GetPtr<void>(), {static_cast<int64_t>(m), static_cast<int64_t>(n)},
                                    bf16_opts)
                       .to(torch::kFloat32);
        const float max_err = (out - ref).abs().max().item<float>();
        const float ref_max = ref.abs().max().item<float>();
        EXPECT_LE(max_err, 0.02f * ref_max + 0.02f) << "n=" << n << " m=" << m << " iter=" << iter;
      }
    }

    // Init() pre-allocates semaphores so small-N fast path captures inside CUDA Graph without lazy cudaMalloc.
    auto cap_layer = std::make_shared<MatMulLayer>();
    EXPECT_TRUE(cap_layer->Init({}, runtime_config, context_, kDeviceRank).OK());
    const size_t cap_ws_size = cap_layer->GetWorkspaceSize();
    cap_layer->SetWorkspaceBuffer(workspace_mgr->GetWorkspace(cap_ws_size));
    constexpr size_t kCapM = 4;
    auto cap_a = torch::randn({static_cast<int64_t>(kCapM), static_cast<int64_t>(k)}, bf16_opts) * 0.1f;
    auto cap_ref = torch::matmul(cap_a.to(torch::kFloat32), weight_kn.to(torch::kFloat32));
    Tensor cap_in = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kCapM, k});
    Tensor cap_out = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kCapM, n});
    MemcpyAsync(cap_in.GetPtr<void>(), cap_a.data_ptr(), cap_in.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                context_->device->GetMemoryManageStream());
    StreamSynchronize(context_->device->GetMemoryManageStream());

    cudaStream_t cap_stream = context_->device->GetPrimaryComputeStream().Get();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    EXPECT_TRUE(cap_layer->Forward(&cap_in, &weight, &cap_out).OK());
    ASSERT_EQ(cudaStreamEndCapture(cap_stream, &graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(graph_exec, cap_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(cap_stream), cudaSuccess);
    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);

    auto cap_out_f32 =
        torch::from_blob(cap_out.GetPtr<void>(), {static_cast<int64_t>(kCapM), static_cast<int64_t>(n)}, bf16_opts)
            .to(torch::kFloat32);
    EXPECT_LE((cap_out_f32 - cap_ref).abs().max().item<float>(), 0.02f * cap_ref.abs().max().item<float>() + 0.02f)
        << "CUDA Graph capture n=" << n;

    // Exercise non-capturing lazy EnsureSmallNGemmSemaphores(compute_stream, /*async_memset=*/true) path
    // and MATMUL_LAYER_USE_WORKSPACE=1 branch in Init/GetWorkspaceSize.
    {
      cap_layer->ResetSmallNSemaphoresForTesting();
      EXPECT_TRUE(cap_layer->Forward(&cap_in, &weight, &cap_out).OK());
      ASSERT_EQ(cudaStreamSynchronize(cap_stream), cudaSuccess);

      setenv("MATMUL_LAYER_USE_WORKSPACE", "1", 1);
      auto env_layer = std::make_shared<MatMulLayer>();
      EXPECT_TRUE(env_layer->Init({}, runtime_config, context_, kDeviceRank).OK());
      EXPECT_GT(env_layer->GetWorkspaceSize(), 0u);
      unsetenv("MATMUL_LAYER_USE_WORKSPACE");
    }

    // Exercise the !small_n_gemm_semaphores_ capture-guard branch: Forward must skip lazy cudaMalloc
    // inside cudaStreamIsCapturing and fall back cleanly to cuBLAS.
    cap_layer->ResetSmallNSemaphoresForTesting();
    cudaGraph_t fallback_graph = nullptr;
    cudaGraphExec_t fallback_exec = nullptr;
    ASSERT_EQ(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    EXPECT_TRUE(cap_layer->Forward(&cap_in, &weight, &cap_out).OK());
    ASSERT_EQ(cudaStreamEndCapture(cap_stream, &fallback_graph), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&fallback_exec, fallback_graph, nullptr, nullptr, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(fallback_exec, cap_stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(cap_stream), cudaSuccess);
    cudaGraphExecDestroy(fallback_exec);
    cudaGraphDestroy(fallback_graph);

    auto fb_out_f32 =
        torch::from_blob(cap_out.GetPtr<void>(), {static_cast<int64_t>(kCapM), static_cast<int64_t>(n)}, bf16_opts)
            .to(torch::kFloat32);
    EXPECT_LE((fb_out_f32 - cap_ref).abs().max().item<float>(), 0.02f * cap_ref.abs().max().item<float>() + 0.02f)
        << "CUDA Graph capture fallback n=" << n;
  }
#endif
}

}  // namespace ksana_llm
