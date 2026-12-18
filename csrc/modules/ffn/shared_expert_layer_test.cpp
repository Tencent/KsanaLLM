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
#include "models/base/model_communicator.h"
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

TEST_P(SharedExpertLayerTest, PreserveInputAndHelperAccessors) {
  const size_t tokens = 4;
  const size_t inter_size = 128;
  const size_t hidden = model_config->hidden_units;
  moe_config.shared_expert_inter_size = inter_size;

  // Without QUANT_BLOCK_FP8_E4M3 / FP8 weights, fuse_silu_mul_ is false so CanPreserveInput returns false.
  {
    auto weight = std::make_shared<FakeWeight>(0);
    if (GetParam()) {
      CreateWeight(*weight, "gate_up_proj", std::vector<float>(2 * inter_size * hidden, 0.0f), 2 * inter_size, hidden);
    } else {
      CreateWeight(*weight, "gate_proj", std::vector<float>(inter_size * hidden, 0.0f), inter_size, hidden);
      CreateWeight(*weight, "up_proj", std::vector<float>(inter_size * hidden, 0.0f), inter_size, hidden);
    }
    CreateWeight(*weight, "down_proj", std::vector<float>(hidden * inter_size, 0.0f), hidden, inter_size);

    PipelineConfig pipeline_config;
    LayerCreationContext creation_context;
    creation_context.Init(weight, context, 0, pipeline_config, runtime_config, &buffer_mgr);
    ModelCreationConfig model_creation_config;
    model_creation_config.attn_config.layer_info = ConvertModelConfigToLayerCreateInfo(*model_config);
    SharedExpertLayer layer(0, creation_context, model_creation_config, ".mlp.shared_expert.{}.weight", nullptr);

    EXPECT_TRUE(layer.UsesSwiglu());
    EXPECT_FALSE(layer.CanPreserveInput(false));
    EXPECT_FALSE(layer.CanPreserveInput(true));
  }

#ifdef ENABLE_CUDA
  if (!GetParam()) {
    return;
  }
  const int cc = context->device->ext->GetComputeCapacity();
  if (cc != 90 && cc != 120) {
    GTEST_SKIP() << "QUANT_BLOCK_FP8_E4M3 BlockwiseMatMulLayer requires SM90 or SM120, got SM" << cc;
  }
  // With fused gate_up + blockwise FP8 down_proj, fuse_silu_mul_ is true so CanPreserveInput(true) holds.
  QuantConfig fp8_quant;
  fp8_quant.method = QUANT_BLOCK_FP8_E4M3;
  fp8_quant.weight_block_size = {128, 128};
  model_config->quant = &fp8_quant;
  model_config->weight_data_type = TYPE_FP8_E4M3;

  RuntimeConfig fp8_rc = runtime_config;
  fp8_rc.inter_data_type = TYPE_BF16;
  fp8_rc.max_step_token_num = 128;
  auto env = Singleton<Environment>::GetInstance();
  env->SetBaseModelConfig(model_config);
  env->schedule_config_parser_.runtime_config_ = fp8_rc;

  auto weight = std::make_shared<FakeWeight>(0);
  auto make_fp8_weight = [&](const std::string& proj, size_t n, size_t k, uint8_t val) {
    const std::string wname = "model.layers.0.mlp.shared_expert." + proj + ".weight";
    const std::string sname = wname + "_scale_inv";
    Tensor w(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E4M3, {n, k});
    Tensor s(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {n / 128, k / 128});
    Tensor w_host(MemoryLocation::LOCATION_HOST, TYPE_FP8_E4M3, {n, k});
    std::memset(w_host.GetPtr<void>(), val, w_host.GetTotalBytes());
    Tensor s_host(MemoryLocation::LOCATION_HOST, TYPE_FP32, {n / 128, k / 128});
    for (size_t i = 0; i < s_host.GetElementNumber(); ++i) s_host.GetPtr<float>()[i] = 1.0f;
    auto& st = context->device->GetPrimaryComputeStream();
    MemcpyAsync(w.GetPtr<void>(), w_host.GetPtr<void>(), w.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, st);
    MemcpyAsync(s.GetPtr<void>(), s_host.GetPtr<void>(), s.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, st);
    StreamSynchronize(st);
    weight->weights_map_[sname] = s;
    w.weight_scales = &weight->weights_map_[sname];
    weight->weights_map_[wname] = w;
  };
  make_fp8_weight("gate_up_proj", 2 * inter_size, hidden, 0x38);
  make_fp8_weight("down_proj", hidden, inter_size, 0x38);

  PipelineConfig pipeline_config;
  LayerCreationContext creation_context;
  creation_context.Init(weight, context, 0, pipeline_config, fp8_rc, &buffer_mgr);
  creation_context.weight_type = TYPE_FP8_E4M3;
  creation_context.input_type = TYPE_BF16;
  creation_context.output_type = TYPE_BF16;
  ModelCreationConfig model_creation_config;
  model_creation_config.attn_config.layer_info = ConvertModelConfigToLayerCreateInfo(*model_config);
  SharedExpertLayer layer(0, creation_context, model_creation_config, ".mlp.shared_expert.{}.weight", nullptr);

  EXPECT_TRUE(layer.UsesSwiglu());
  EXPECT_FALSE(layer.CanPreserveInput(false));
  EXPECT_TRUE(layer.CanPreserveInput(true));

  const std::vector<size_t> buffer_shape{fp8_rc.max_step_token_num, std::max(2 * inter_size, hidden)};
  Tensor input_ref_buf(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, buffer_shape);
  Tensor input_pres_buf(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, buffer_shape);
  Tensor reduce_ref_buf(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, buffer_shape);
  Tensor reduce_pres_buf(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, buffer_shape);
  input_ref_buf.shape = {tokens, hidden};
  input_pres_buf.shape = {tokens, hidden};
  const auto bf16_in = RandomValues(tokens * hidden, 142);
  Tensor host_bf16(MemoryLocation::LOCATION_HOST, TYPE_BF16, {tokens, hidden});
  for (size_t i = 0; i < bf16_in.size(); ++i) host_bf16.GetPtr<bfloat16>()[i] = static_cast<bfloat16>(bf16_in[i]);
  auto& stream = context->device->GetPrimaryComputeStream();
  MemcpyAsync(input_ref_buf.GetPtr<void>(), host_bf16.GetPtr<void>(), host_bf16.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              stream);
  MemcpyAsync(input_pres_buf.GetPtr<void>(), host_bf16.GetPtr<void>(), host_bf16.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              stream);
  StreamSynchronize(stream);

  ForwardingBuffers buffers;
  buffers.hidden_buffer_1 = buffer_mgr.CreateBufferTensor("hidden_buffer_1_preserve", buffer_shape, TYPE_BF16);
  ForwardingContext forwarding_context;
  forwarding_context.buffers_ = &buffers;
  forwarding_context.GetModelCommunicator() = std::make_shared<ModelCommunicator>(&reduce_ref_buf, 0, fp8_rc, context);

  std::vector<Tensor> in_ref{input_ref_buf};
  std::vector<Tensor> red_ref{reduce_ref_buf};
  ASSERT_TRUE(layer.Forward(in_ref, red_ref, false, forwarding_context, {}).OK());

  std::vector<Tensor> in_pres{input_pres_buf};
  std::vector<Tensor> red_pres{reduce_pres_buf};
  void* const pres_ptr_before = in_pres[0].GetPtr<void>();
  LayerExecContext exec_ctx;
  exec_ctx.preserve_shared_expert_input = true;
  ASSERT_TRUE(layer.Forward(in_pres, red_pres, false, forwarding_context, exec_ctx).OK());

  EXPECT_EQ(in_pres[0].GetPtr<void>(), pres_ptr_before);
  EXPECT_EQ(in_pres[0].shape, (std::vector<size_t>{tokens, hidden}));
  EXPECT_EQ(red_pres[0].shape, (std::vector<size_t>{tokens, hidden}));

  Tensor pres_in_host(MemoryLocation::LOCATION_HOST, TYPE_BF16, {tokens, hidden});
  Tensor ref_out_host(MemoryLocation::LOCATION_HOST, TYPE_BF16, {tokens, hidden});
  Tensor pres_out_host(MemoryLocation::LOCATION_HOST, TYPE_BF16, {tokens, hidden});
  MemcpyAsync(pres_in_host.GetPtr<void>(), in_pres[0].GetPtr<void>(), pres_in_host.GetTotalBytes(),
              MEMCPY_DEVICE_TO_HOST, stream);
  MemcpyAsync(ref_out_host.GetPtr<void>(), red_ref[0].GetPtr<void>(), ref_out_host.GetTotalBytes(),
              MEMCPY_DEVICE_TO_HOST, stream);
  MemcpyAsync(pres_out_host.GetPtr<void>(), red_pres[0].GetPtr<void>(), pres_out_host.GetTotalBytes(),
              MEMCPY_DEVICE_TO_HOST, stream);
  StreamSynchronize(stream);

  for (size_t i = 0; i < tokens * hidden; ++i) {
    EXPECT_EQ(static_cast<float>(pres_in_host.GetPtr<bfloat16>()[i]),
              static_cast<float>(host_bf16.GetPtr<bfloat16>()[i]))
        << "input mutated at index=" << i;
    EXPECT_NEAR(static_cast<float>(pres_out_host.GetPtr<bfloat16>()[i]),
                static_cast<float>(ref_out_host.GetPtr<bfloat16>()[i]), 1e-4f)
        << "output mismatch at index=" << i;
  }
  model_config->quant = nullptr;
#endif
}

INSTANTIATE_TEST_SUITE_P(SplitAndFusedGateUp, SharedExpertLayerTest, testing::Bool());
