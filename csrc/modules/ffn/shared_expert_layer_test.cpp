/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/ffn/shared_expert_layer.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "3rdparty/half/include/half.hpp"
#include "configure/context.h"
#include "configure/environment.h"
#include "models/base/fake_weight_for_test.h"
#include "tests/test.h"

using namespace ksana_llm;

namespace {

std::vector<float> RandomValues(size_t count, uint32_t seed) {
  CustomRandomGenerator rng(seed);
  std::vector<float> values(count);
  for (auto& value : values) {
    value = static_cast<float>(half_float::half(rng.Normal(0.0f, 0.125f)));
  }
  return values;
}

// FP32 accumulation with FP16 output, using logical weights [n, k].
std::vector<float> MatMulRef(const std::vector<float>& input, const std::vector<float>& weight, size_t m, size_t n,
                             size_t k) {
  std::vector<float> output(m * n);
  for (size_t row = 0; row < m; ++row) {
    for (size_t col = 0; col < n; ++col) {
      float sum = 0.0f;
      for (size_t idx = 0; idx < k; ++idx) {
        sum += input[row * k + idx] * weight[col * k + idx];
      }
      output[row * n + col] = static_cast<float>(half_float::half(sum));
    }
  }
  return output;
}

}  // namespace

class SharedExpertLayerTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    SetDevice(0);
    buffer_mgr.SetRank(0);
    model_config->hidden_units = 256;
    model_config->weight_data_type = TYPE_FP16;
    model_config->activation_function = "silu";
    model_config->moe = &moe_config;
    runtime_config.inter_data_type = TYPE_FP16;
    runtime_config.max_step_token_num = 4;

    auto env = Singleton<Environment>::GetInstance();
    env->SetBaseModelConfig(model_config);
    env->schedule_config_parser_.runtime_config_ = runtime_config;
    context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(1, 1, 1, env));
    context->global->InitDistributedConfig();
    context->device = std::make_shared<DeviceContext>(1);
#ifdef ENABLE_KUNLUN
    context->device->ext->InitBkcl(context->device->GetDeviceId(), 1);
#else
    context->device->ext->InitNcclParam(GenerateNCCLUniqueID());
#endif
  }

  void FillTensor(Tensor& tensor, std::vector<float> values) {
    Tensor host(MemoryLocation::LOCATION_HOST, TYPE_FP16, tensor.shape);
    CopyVectorToHostTensor(host, TYPE_FP16, values);
    auto& stream = context->device->GetPrimaryComputeStream();
    MemcpyAsync(tensor.GetPtr<void>(), host.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
    StreamSynchronize(stream);
  }

  void CreateWeight(FakeWeight& weight, const std::string& proj, const std::vector<float>& values, size_t n, size_t k) {
    const std::string name = "model.layers.0.mlp.shared_expert." + proj + ".weight";
#ifdef ENABLE_KUNLUN
    weight.CreateWeight(name, {n, k}, TYPE_FP16, MemoryLocation::LOCATION_DEVICE);
    Tensor tensor = weight.GetModelWeights(name);
    FillTensor(tensor, values);
#else
    // CUDA stores linear weights [k, n]; Kunlun keeps the original [n, k] layout.
    weight.CreateWeight(name, {k, n}, TYPE_FP16, MemoryLocation::LOCATION_DEVICE);
    std::vector<float> transposed(values.size());
    for (size_t row = 0; row < n; ++row) {
      for (size_t col = 0; col < k; ++col) {
        transposed[col * n + row] = values[row * k + col];
      }
    }
    Tensor tensor = weight.GetModelWeights(name);
    FillTensor(tensor, transposed);
#endif
  }

  void RunAndCheck(size_t tokens, size_t inter_size, bool parallel) {
    SCOPED_TRACE(testing::Message() << "tokens=" << tokens << ", inter_size=" << inter_size);
    const size_t hidden = model_config->hidden_units;
    moe_config.shared_expert_inter_size = inter_size;
    const auto input_values = RandomValues(tokens * hidden, 42);
    const auto gate_weight = RandomValues(inter_size * hidden, 43);
    const auto up_weight = RandomValues(inter_size * hidden, 44);
    const auto down_weight = RandomValues(hidden * inter_size, 45);
    auto weight = std::make_shared<FakeWeight>(0);
    if (GetParam()) {
      auto gate_up_weight = gate_weight;
      gate_up_weight.insert(gate_up_weight.end(), up_weight.begin(), up_weight.end());
      CreateWeight(*weight, "gate_up_proj", gate_up_weight, 2 * inter_size, hidden);
    } else {
      CreateWeight(*weight, "gate_proj", gate_weight, inter_size, hidden);
      CreateWeight(*weight, "up_proj", up_weight, inter_size, hidden);
    }
    CreateWeight(*weight, "down_proj", down_weight, hidden, inter_size);

    PipelineConfig pipeline_config;
    LayerCreationContext creation_context;
    creation_context.Init(weight, context, 0, pipeline_config, runtime_config, &buffer_mgr);
    ModelCreationConfig model_creation_config;
    model_creation_config.attn_config.layer_info = ConvertModelConfigToLayerCreateInfo(*model_config);
    auto* parallel_buffer =
        SharedExpertLayer::CreateParallelBuffer(&buffer_mgr, creation_context, model_creation_config, TYPE_FP16);
    EXPECT_EQ(parallel_buffer->PeekTensor().shape,
              (std::vector<size_t>{runtime_config.max_step_token_num, std::max(2 * inter_size, hidden) + inter_size}));
    SharedExpertLayer layer(0, creation_context, model_creation_config, ".mlp.shared_expert.{}.weight",
                            parallel_buffer);

    const std::vector<size_t> buffer_shape{runtime_config.max_step_token_num, std::max(2 * inter_size, hidden)};
    std::vector<Tensor> input{Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, buffer_shape)};
    std::vector<Tensor> reduce{Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, buffer_shape)};
    input[0].shape = {tokens, hidden};
    FillTensor(input[0], input_values);
    ForwardingBuffers buffers;
    buffers.hidden_buffer_1 = buffer_mgr.CreateBufferTensor("hidden_buffer_1", buffer_shape, TYPE_FP16);
    ForwardingContext forwarding_context;
    forwarding_context.buffers_ = &buffers;
    LayerExecContext exec_ctx;
    if (parallel) {
      exec_ctx = LayerExecContext(context->device->GetSecondaryComputeStream());
    }
    ASSERT_TRUE(layer.Forward(input, reduce, tokens > 1, forwarding_context, exec_ctx).OK());

    const Tensor& output = parallel ? parallel_buffer->PeekTensor() : input[0];
    ASSERT_EQ(output.shape, (std::vector<size_t>{tokens, hidden}));
    EXPECT_EQ(output.dtype, TYPE_FP16);
    std::vector<half_float::half> actual(output.GetElementNumber());
    auto& stream = parallel ? context->device->GetSecondaryComputeStream() : context->device->GetPrimaryComputeStream();
    MemcpyAsync(actual.data(), output.GetPtr<void>(), output.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, stream);
    StreamSynchronize(stream);
    EXPECT_FALSE(parallel_buffer->IsInUse());
    if (parallel) {
      EXPECT_EQ(input[0].shape, (std::vector<size_t>{tokens, hidden}));
    }

    auto gate = MatMulRef(input_values, gate_weight, tokens, inter_size, hidden);
    const auto up = MatMulRef(input_values, up_weight, tokens, inter_size, hidden);
    for (size_t i = 0; i < gate.size(); ++i) {
      gate[i] = static_cast<float>(half_float::half(gate[i] / (1.0f + std::exp(-gate[i])) * up[i]));
    }
    const auto expected = MatMulRef(gate, down_weight, tokens, hidden, inter_size);
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_NEAR(static_cast<float>(actual[i]), expected[i], 2e-3f + 1e-2f * std::fabs(expected[i])) << "index=" << i;
    }
  }

  MoeConfig moe_config;
  std::shared_ptr<BaseModelConfig> model_config = std::make_shared<BaseModelConfig>();
  RuntimeConfig runtime_config;
  std::shared_ptr<Context> context;
  BufferManager buffer_mgr;
};

TEST_P(SharedExpertLayerTest, Forward) {
  for (size_t tokens : {1ul, 4ul}) {
    for (size_t inter_size : {64ul, 256ul}) {
      RunAndCheck(tokens, inter_size, false);
    }
  }
}

TEST_P(SharedExpertLayerTest, ForwardWithStreamOverride) {
  for (size_t tokens : {1ul, 4ul}) {
    for (size_t inter_size : {64ul, 256ul}) {
      RunAndCheck(tokens, inter_size, true);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(SplitAndFusedGateUp, SharedExpertLayerTest, testing::Bool());
