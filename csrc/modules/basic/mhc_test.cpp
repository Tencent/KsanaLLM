/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <torch/torch.h>

#include <cstring>
#include <algorithm>
#include <array>
#include <iterator>

#include "layers/mhc_layer.h"
#include "models/base/base_weight.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "modules/basic/mhc.h"
#include "tests/test.h"
#include "utils/random_generator.h"

using namespace ksana_llm;

template <typename T>
class MhcWeight : public BaseWeight {
  using BaseWeight::context_;
  using BaseWeight::weights_map_;

 public:
  MhcWeight(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context)
      : BaseWeight(runtime_config, rank, context) {}

  ~MhcWeight() override = default;

  Tensor GetModelWeights(const std::string& weight_name) override {
    if (weights_map_.count(weight_name)) return weights_map_[weight_name];
    return Tensor();
  }

  void AddWeight(size_t hidden_size = 7168) {
    std::unordered_map<std::string, std::vector<size_t>> add_tensor_map;
    // mhc weight
    add_tensor_map["model.layers.0.hc_attn_fn"] = {24, hidden_size * 4};
    add_tensor_map["model.layers.0.hc_attn_scale"] = {3};
    add_tensor_map["model.layers.0.hc_attn_base"] = {24};
    add_tensor_map["hc_head_fn"] = {8 /*pad from 4 to 8*/, hidden_size * 4};
    add_tensor_map["hc_head_scale"] = {1};
    add_tensor_map["hc_head_base"] = {4};
    for (const auto& [tensor_name, shape] : add_tensor_map) {
      Tensor tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32, shape);
      weights_map_.emplace(tensor_name, tensor);
      std::vector<float> input_data(tensor.GetElementNumber());
      for (size_t i = 0; i < input_data.size(); i++) {
        input_data[i] = 1.0f / (i % 97 * 0.1f + 1.0f) * pow(-1, (i % 7));
      }
      Memcpy(tensor.template GetPtr<void>(), input_data.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    }
    // norm weight for fused test (bf16)
    Tensor tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_BF16, {hidden_size});
    weights_map_.emplace("model.layers.0.input_layernorm.weight", tensor);
    std::vector<bfloat16> norm_data(hidden_size);
    for (size_t i = 0; i < hidden_size; i++) {
      norm_data[i] = static_cast<bfloat16>(1.0f / (i % 37 * 0.05f + 0.5f));
    }
    Memcpy(tensor.template GetPtr<void>(), norm_data.data(), tensor.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  }
};

class MhcTest : public testing::Test {
 protected:
  void SetUp() override {
    // Initialize the relevant
    model_config->hidden_units = fixture_hidden_size_;
    model_config->layernorm_eps = 1e-6;
    model_config->mhc = &model_config->mhc_config;
    model_config->mhc_config.hc_mult = 4;
    model_config->mhc_config.hc_sinkhorn_iters = 20;
    model_config->mhc_config.hc_eps = 1e-6;
    model_config->mhc_config.hc_use_shift = true;

    runtime_config.max_step_token_num = fixture_max_step_tokens_;

    context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(1, 1, 1, Singleton<Environment>::GetInstance()));
    context->global->InitDistributedConfig();
    Singleton<Environment>::GetInstance()->SetBaseModelConfig(model_config);

    ncclUniqueId nccl_uid = GenerateNCCLUniqueID();
    context->device = std::make_shared<DeviceContext>(1);
    context->device->ext->InitNcclParam(nccl_uid);
  }

  void TearDown() override {}

 protected:
  size_t fixture_hidden_size_ = 7168;
  size_t fixture_token_num_ = 6;
  size_t fixture_max_step_tokens_ = 10;

  std::shared_ptr<DeepSeekV4Config> model_config = std::make_shared<DeepSeekV4Config>();
  RuntimeConfig runtime_config;
  PipelineConfig pipeline_config;
  std::shared_ptr<Context> context;

  template <typename T>
  void TestMhcForward(const int rank = 0) {
    static_assert(std::is_same_v<T, bfloat16>, "Only support bfloat16");

    SetDevice(rank);

    // Prepare model weight
    auto mhc_weight = std::make_shared<MhcWeight<T>>(runtime_config, rank, context);
    mhc_weight->AddWeight();

    BufferManager buffer_mgr;
    buffer_mgr.SetRank(rank);

    LayerCreationContext creation_ctx;
    creation_ctx.Init(mhc_weight, context, rank, pipeline_config, runtime_config, &buffer_mgr);

    // Allocate buffers
    MhcBuffers mhc_buffers;
    Mhc::CreateBuffers(&buffer_mgr, model_config->mhc_config, creation_ctx, mhc_buffers);

    // Prepare test data
    const size_t token_num = 6;
    const size_t hidden_size = model_config->hidden_units;
    Tensor input(MemoryLocation::LOCATION_DEVICE, model_config->weight_data_type, {token_num, hidden_size});
    std::vector<T> input_host(token_num * hidden_size);
    static RandomGenerator<float> gen(42);
    for (auto& val : input_host) {
      val = static_cast<T>(gen());
    }
    MemcpyAsync(input.GetPtr<void>(), input_host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context->device->GetPrimaryComputeStream());

    const size_t hc_mult = model_config->mhc_config.hc_mult;
    std::vector<Tensor> output{
        Tensor(MemoryLocation::LOCATION_DEVICE, model_config->weight_data_type, {token_num, hc_mult * hidden_size})};

    // Test initial forward
    Mhc initial_mhc("", creation_ctx, mhc_buffers);
    EXPECT_TRUE(initial_mhc.InitialForward({input}, output).OK());
    EXPECT_EQ(output[0].shape[0], token_num);
    EXPECT_EQ(output[0].shape[1], hc_mult * hidden_size);
    std::vector<T> output_host(output[0].GetElementNumber());
    MemcpyAsync(output_host.data(), output[0].GetPtr<void>(), output[0].GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                context->device->GetPrimaryComputeStream());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    // Verify some results
    std::vector<float> output_ref{0.753906, 0.640625, 0.753906, 0.136719, 0.902344};
    for (size_t i = 0; i < output_ref.size(); i++) {
      EXPECT_NEAR(output_ref[i], static_cast<float>(output_host[i]), 1e-3);
    }
    std::swap(output[0], input);

    // Test final forward
    Mhc final_mhc("hc_head", creation_ctx, mhc_buffers);
    EXPECT_TRUE(final_mhc.FinalForward({input}, output).OK());
    EXPECT_EQ(output[0].shape[0], token_num);
    EXPECT_EQ(output[0].shape[1], hidden_size);
    output_host.resize(output[0].GetElementNumber());
    MemcpyAsync(output_host.data(), output[0].GetPtr<void>(), output[0].GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                context->device->GetPrimaryComputeStream());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    output_ref = {3.015625, 2.5625, 3.015625, 0.546875, 3.609375};
    for (size_t i = 0; i < output_ref.size(); i++) {
      EXPECT_NEAR(output_ref[i], static_cast<float>(output_host[i]), 1e-3);
    }

    // Test final forward in-place
    Tensor workspace(MemoryLocation::LOCATION_DEVICE, model_config->weight_data_type, {token_num, hidden_size});
    std::vector<Tensor> inplace_tensors{input};
    // Without a workspace the in-place call must fail loudly instead of corrupting rows.
    EXPECT_ANY_THROW(final_mhc.FinalForward(inplace_tensors, inplace_tensors));
    EXPECT_TRUE(final_mhc.FinalForward(inplace_tensors, inplace_tensors, &workspace).OK());
    EXPECT_EQ(inplace_tensors[0].shape[0], token_num);
    EXPECT_EQ(inplace_tensors[0].shape[1], hidden_size);
    output_host.resize(inplace_tensors[0].GetElementNumber());
    MemcpyAsync(output_host.data(), inplace_tensors[0].GetPtr<void>(), inplace_tensors[0].GetTotalBytes(),
                MEMCPY_DEVICE_TO_HOST, context->device->GetPrimaryComputeStream());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    for (size_t i = 0; i < output_ref.size(); i++) {
      EXPECT_NEAR(output_ref[i], static_cast<float>(output_host[i]), 1e-3);
    }

    // Test final forward without hc_head weights (GLM5-next style): squeeze by
    // averaging over the hc axis. Only the in-place path with workspace is tested.
    Mhc mean_final_mhc("", creation_ctx, mhc_buffers);
    Tensor mean_input(MemoryLocation::LOCATION_DEVICE, model_config->weight_data_type,
                      {token_num, hc_mult * hidden_size});
    std::vector<T> mean_input_host(mean_input.GetElementNumber());
    for (auto& val : mean_input_host) {
      val = static_cast<T>(gen());
    }
    MemcpyAsync(mean_input.GetPtr<void>(), mean_input_host.data(), mean_input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                context->device->GetPrimaryComputeStream());
    std::vector<Tensor> mean_inplace_tensors{mean_input};
    EXPECT_TRUE(mean_final_mhc.FinalForward(mean_inplace_tensors, mean_inplace_tensors, &workspace).OK());
    EXPECT_EQ(mean_inplace_tensors[0].shape[0], token_num);
    EXPECT_EQ(mean_inplace_tensors[0].shape[1], hidden_size);
    MemcpyAsync(output_host.data(), mean_inplace_tensors[0].GetPtr<void>(), mean_inplace_tensors[0].GetTotalBytes(),
                MEMCPY_DEVICE_TO_HOST, context->device->GetPrimaryComputeStream());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    for (size_t t = 0; t < token_num; ++t) {
      for (size_t h = 0; h < hidden_size; ++h) {
        float acc = 0.0f;
        for (size_t m = 0; m < hc_mult; ++m) {
          acc += static_cast<float>(mean_input_host[t * hc_mult * hidden_size + m * hidden_size + h]);
        }
        EXPECT_NEAR(acc / hc_mult, static_cast<float>(output_host[t * hidden_size + h]), 1e-2)
            << "t=" << t << " h=" << h;
      }
    }
  }

  // Test that PreShiftForwardWithNorm collapses the residual with the previous
  // sublayer's pre coefficients — the shared one-hot identity mix when
  // is_first_sublayer = true, otherwise the pre stored in the shared
  // h_pre_buffer by the previous sublayer — instead of the one freshly
  // computed from the residual itself, and that the h_post/h_res it stores
  // drive the subsequent PostForward like the non-shifted path.
  template <typename T>
  void TestMhcPreShiftForwardWithNorm(const int rank = 0) {
    static_assert(std::is_same_v<T, bfloat16>, "Only support bfloat16");

    SetDevice(rank);

    auto mhc_weight = std::make_shared<MhcWeight<T>>(runtime_config, rank, context);
    mhc_weight->AddWeight();

    BufferManager buffer_mgr;
    buffer_mgr.SetRank(rank);

    LayerCreationContext creation_ctx;
    creation_ctx.Init(mhc_weight, context, rank, pipeline_config, runtime_config, &buffer_mgr);

    MhcBuffers mhc_buffers;
    Mhc::CreateBuffers(&buffer_mgr, model_config->mhc_config, creation_ctx, mhc_buffers);

    const size_t token_num = 6;
    const size_t hidden_size = model_config->hidden_units;
    const size_t hc_mult = model_config->mhc_config.hc_mult;
    const auto dtype = model_config->weight_data_type;
    const auto& stream = context->device->GetPrimaryComputeStream();

    // Prepare residual [t, hc * d]
    Tensor input(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hc_mult * hidden_size});
    std::vector<T> input_host(token_num * hc_mult * hidden_size);
    static RandomGenerator<float> gen(321);
    for (auto& val : input_host) {
      val = static_cast<T>(gen());
    }
    MemcpyAsync(input.GetPtr<void>(), input_host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
    StreamSynchronize(stream);

    auto clone_input = [&]() {
      Tensor in_copy(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hc_mult * hidden_size});
      MemcpyAsync(in_copy.GetPtr<void>(), input.GetPtr<void>(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE, stream);
      return in_copy;
    };
    auto make_shift_output = [&]() {
      return std::vector<Tensor>{Tensor(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hidden_size})};
    };
    auto download = [&](const Tensor& tensor, std::vector<T>& host) {
      MemcpyAsync(host.data(), tensor.GetPtr<void>(), tensor.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, stream);
    };

    Mhc mhc_shift("model.layers.0.hc_attn", creation_ctx, mhc_buffers, "model.layers.0.input_layernorm.weight");
    Mhc mhc_ref("model.layers.0.hc_attn", creation_ctx, mhc_buffers, "model.layers.0.input_layernorm.weight");

    // The identity buffer holds the one-hot pre mix the first sublayer
    // consumes: each row [1, 0, ..., 0].
    {
      CREATE_BUFFER_SCOPE(h_pre_identity_tensors, mhc_buffers.h_pre_identity_buffer);
      Tensor identity = h_pre_identity_tensors[0];
      identity.shape = {token_num, hc_mult};
      std::vector<float> identity_host(identity.GetElementNumber());
      MemcpyAsync(identity_host.data(), identity.GetPtr<void>(), identity.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                  stream);
      StreamSynchronize(stream);
      for (size_t t = 0; t < token_num; t++) {
        EXPECT_FLOAT_EQ(identity_host[t * hc_mult], 1.0f);
        for (size_t h = 1; h < hc_mult; h++) {
          EXPECT_FLOAT_EQ(identity_host[t * hc_mult + h], 0.0f);
        }
      }
    }

    // First sublayer: is_first_sublayer = true, applies the identity pre.
    auto output_first = make_shift_output();
    EXPECT_TRUE(mhc_shift.PreShiftForwardWithNorm({clone_input()}, output_first, /*is_first_sublayer=*/true).OK());
    EXPECT_EQ(output_first[0].shape, (std::vector<size_t>{token_num, hidden_size}));

    // The working buffer now holds this sublayer's own pre coefficients.
    std::vector<float> pre_host(token_num * hc_mult);
    {
      CREATE_BUFFER_SCOPE(h_pre_buffer_tensors, mhc_buffers.h_pre_buffer);
      Tensor working_pre = h_pre_buffer_tensors[0];
      working_pre.shape = {token_num, hc_mult};
      MemcpyAsync(pre_host.data(), working_pre.GetPtr<void>(), working_pre.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST,
                  stream);
    }
    StreamSynchronize(stream);
    // pre = sigmoid(...) + eps must stay within (0, 1 + eps].
    const float pre_eps = model_config->mhc_config.hc_eps;
    for (float v : pre_host) {
      EXPECT_GT(v, 0.0f);
      EXPECT_LE(v, 1.0f + pre_eps);
    }

    // Second sublayer: is_first_sublayer = false, applies the working pre
    // stored above; feeding a residual's own pre back must reproduce the
    // non-shifted fused path on the same residual.
    auto output_own = make_shift_output();
    EXPECT_TRUE(mhc_shift.PreShiftForwardWithNorm({clone_input()}, output_own, /*is_first_sublayer=*/false).OK());

    std::vector<Tensor> output_ref{Tensor(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hidden_size})};
    EXPECT_TRUE(mhc_ref.PreForwardWithNorm({clone_input()}, output_ref).OK());
    StreamSynchronize(stream);

    std::vector<T> out_first(output_first[0].GetElementNumber());
    std::vector<T> out_own(output_own[0].GetElementNumber());
    std::vector<T> out_ref(output_ref[0].GetElementNumber());
    download(output_first[0], out_first);
    download(output_own[0], out_own);
    download(output_ref[0], out_ref);
    StreamSynchronize(stream);

    // The two pre sources differ: identity vs. the residual's own pre.
    float mean_diff = 0.f;
    for (size_t i = 0; i < out_first.size(); i++) {
      mean_diff += std::abs(static_cast<float>(out_first[i]) - static_cast<float>(out_own[i]));
    }
    EXPECT_GT(mean_diff / out_first.size(), 1e-2f);

    // Same tolerance policy as the PreForwardWithNorm fused test.
    constexpr float kAtol = 5e-3f;
    constexpr float kRtol = 5e-3f;
    auto count_mismatches = [&](const std::vector<T>& got, const std::vector<T>& ref) {
      size_t mismatch_count = 0;
      for (size_t i = 0; i < got.size(); i++) {
        float a = static_cast<float>(got[i]);
        float b = static_cast<float>(ref[i]);
        if (std::abs(a - b) > kAtol + kRtol * std::abs(b)) {
          if (mismatch_count < 5) {
            KLLM_LOG_WARNING << fmt::format("Mismatch at index {}: got={}, ref={}", i, a, b);
          }
          mismatch_count++;
        }
      }
      return mismatch_count;
    };
    EXPECT_LE(count_mismatches(out_own, out_ref), out_own.size() / 1000)
        << "shifted with own pre differs from PreForwardWithNorm";

    // The h_post/h_res stored by the shifted pre drive the subsequent
    // PostForward exactly like the non-shifted one: feed both PostForward
    // calls the same sublayer output, and pre-fill both output tensors with
    // the current residual (PostForward updates it in place).
    std::vector<Tensor> sublayer_output{Tensor(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hidden_size})};
    EXPECT_TRUE(mhc_ref.PreForwardWithNorm({clone_input()}, sublayer_output).OK());

    std::vector<Tensor> residual_ref{
        Tensor(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hc_mult * hidden_size})};
    MemcpyAsync(residual_ref[0].GetPtr<void>(), input.GetPtr<void>(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                stream);
    EXPECT_TRUE(mhc_ref.PostForward(sublayer_output, residual_ref).OK());

    EXPECT_TRUE(mhc_shift.PreShiftForwardWithNorm({clone_input()}, output_first, /*is_first_sublayer=*/true).OK());
    std::vector<Tensor> residual_shift{
        Tensor(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hc_mult * hidden_size})};
    MemcpyAsync(residual_shift[0].GetPtr<void>(), input.GetPtr<void>(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                stream);
    EXPECT_TRUE(mhc_shift.PostForward(sublayer_output, residual_shift).OK());
    StreamSynchronize(stream);

    std::vector<T> res_ref(residual_ref[0].GetElementNumber());
    std::vector<T> res_shift(residual_shift[0].GetElementNumber());
    download(residual_ref[0], res_ref);
    download(residual_shift[0], res_shift);
    StreamSynchronize(stream);

    EXPECT_EQ(res_ref.size(), res_shift.size());
    EXPECT_LE(count_mismatches(res_shift, res_ref), res_shift.size() / 1000)
        << "PostForward residual differs after shifted pre";
  }

  // Test that FinalShiftForward collapses the residual with the pre stored in
  // the shared h_pre_buffer by the last sublayer:
  //   out[t][h] = sum_k pre[t][k] * residual[t][k][h]
  // without any RMSNorm, both out-of-place and in-place (the latter requiring
  // a workspace tensor).
  template <typename T>
  void TestMhcFinalShiftForward(const int rank = 0) {
    static_assert(std::is_same_v<T, bfloat16>, "Only support bfloat16");

    SetDevice(rank);

    auto mhc_weight = std::make_shared<MhcWeight<T>>(runtime_config, rank, context);

    BufferManager buffer_mgr;
    buffer_mgr.SetRank(rank);

    LayerCreationContext creation_ctx;
    creation_ctx.Init(mhc_weight, context, rank, pipeline_config, runtime_config, &buffer_mgr);

    MhcBuffers mhc_buffers;
    Mhc::CreateBuffers(&buffer_mgr, model_config->mhc_config, creation_ctx, mhc_buffers);

    const size_t token_num = 6;
    const size_t hidden_size = model_config->hidden_units;
    const size_t hc_mult = model_config->mhc_config.hc_mult;
    const auto dtype = model_config->weight_data_type;
    const auto& stream = context->device->GetPrimaryComputeStream();

    // Residual [t, hc * d]
    Tensor input(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hc_mult * hidden_size});
    std::vector<T> input_host(input.GetElementNumber());
    static RandomGenerator<float> gen(222);
    for (auto& val : input_host) {
      val = static_cast<T>(gen());
    }
    MemcpyAsync(input.GetPtr<void>(), input_host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
    StreamSynchronize(stream);

    // prev_pre stored by the last sublayer: sigmoid-like values in (0, 1).
    static RandomGenerator<float> pre_gen(333);
    std::vector<float> pre_host(token_num * hc_mult);
    for (auto& v : pre_host) {
      v = 0.05f + 0.9f * pre_gen();
    }
    {
      CREATE_BUFFER_SCOPE(h_pre_buffer_tensors, mhc_buffers.h_pre_buffer);
      h_pre_buffer_tensors[0].shape = {token_num, hc_mult};
      MemcpyAsync(h_pre_buffer_tensors[0].GetPtr<void>(), pre_host.data(), pre_host.size() * sizeof(float),
                  MEMCPY_HOST_TO_DEVICE, stream);
    }
    StreamSynchronize(stream);

    auto check_against_reference = [&](const Tensor& out) {
      ASSERT_EQ(out.shape, (std::vector<size_t>{token_num, hidden_size}));
      std::vector<T> out_host(out.GetElementNumber());
      MemcpyAsync(out_host.data(), out.GetPtr<void>(), out.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, stream);
      StreamSynchronize(stream);
      // Same tolerance policy as the other mHC tests.
      constexpr float kAtol = 5e-3f;
      constexpr float kRtol = 5e-3f;
      for (size_t t = 0; t < token_num; ++t) {
        for (size_t h = 0; h < hidden_size; ++h) {
          float ref = 0.0f;
          for (size_t k = 0; k < hc_mult; ++k) {
            ref += pre_host[t * hc_mult + k] *
                   static_cast<float>(input_host[t * hc_mult * hidden_size + k * hidden_size + h]);
          }
          const float got = static_cast<float>(out_host[t * hidden_size + h]);
          EXPECT_NEAR(ref, got, kAtol + kRtol * std::abs(ref)) << "t=" << t << " h=" << h;
        }
      }
    };

    Mhc final_shift_mhc("", creation_ctx, mhc_buffers);

    // Out-of-place: output[0] = prev_pre * input[0].
    std::vector<Tensor> output{Tensor(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hidden_size})};
    EXPECT_TRUE(final_shift_mhc.FinalShiftForward({input}, output).OK());
    check_against_reference(output[0]);

    // In-place without a workspace must fail loudly instead of corrupting rows.
    Tensor inplace_input(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hc_mult * hidden_size});
    MemcpyAsync(inplace_input.GetPtr<void>(), input.GetPtr<void>(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                stream);
    std::vector<Tensor> inplace_tensors{inplace_input};
    EXPECT_ANY_THROW(final_shift_mhc.FinalShiftForward(inplace_tensors, inplace_tensors));

    // In-place with a workspace.
    Tensor workspace(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hidden_size});
    EXPECT_TRUE(final_shift_mhc.FinalShiftForward(inplace_tensors, inplace_tensors, &workspace).OK());
    check_against_reference(inplace_tensors[0]);
  }

  // Run the production layer entry points with a full CPU FP32 reference.
  // The measured PRO5000 shapes dispatch to 16 splits by default; inspect
  // the actual GEMM buffer shape after Forward, rather than testing a copy
  // of SelectMhcPreNumSplits in isolation.
  template <typename T>
  void TestMhcSplitRealShape(bool shifted, const int rank = 0) {
    static_assert(std::is_same_v<T, bfloat16>, "Only support bfloat16");
    SetDevice(rank);
    if (context->device->ext->GetComputeCapacity() != 120) {
      GTEST_SKIP() << "SM120 mHC split tuning regression";
    }
    const size_t token_num = fixture_token_num_;
    const size_t hidden_size = model_config->hidden_units;
    const uint32_t hc_mult = model_config->mhc_config.hc_mult;
    const uint32_t sinkhorn_iters = model_config->mhc_config.hc_sinkhorn_iters;
    const float eps = model_config->mhc_config.hc_eps;
    const auto& stream = context->device->GetPrimaryComputeStream();
    auto mhc_weight = std::make_shared<MhcWeight<T>>(runtime_config, rank, context);
    mhc_weight->AddWeight(hidden_size);
    Tensor fn = mhc_weight->GetModelWeights("model.layers.0.hc_attn_fn");
    Tensor scale = mhc_weight->GetModelWeights("model.layers.0.hc_attn_scale");
    Tensor base = mhc_weight->GetModelWeights("model.layers.0.hc_attn_base");
    Tensor norm = mhc_weight->GetModelWeights("model.layers.0.input_layernorm.weight");

    MhcLayer layer;
    ASSERT_TRUE(
        layer
            .Init({model_config->layernorm_eps, hc_mult, sinkhorn_iters, eps, static_cast<uint32_t>(hidden_size)},
                  runtime_config, context, rank)
            .OK());
    Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {token_num, hc_mult * hidden_size});
    Tensor out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {token_num, hidden_size});
    Tensor residual_out(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {token_num, hc_mult * hidden_size});
    Tensor mix(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {MhcLayer::kMaxNumSplits, token_num, 24});
    Tensor sqr_sum(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {MhcLayer::kMaxNumSplits, token_num});
    Tensor pre(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {token_num, hc_mult});
    Tensor previous_pre(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {token_num, hc_mult});
    Tensor post(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {token_num, hc_mult});
    Tensor comb(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {token_num, hc_mult * hc_mult});
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCPU);
    auto dimensions = [](const Tensor& tensor) {
      return std::vector<int64_t>(tensor.shape.begin(), tensor.shape.end());
    };
    auto download_f32 = [&](const Tensor& tensor) {
      std::vector<float> host(tensor.GetElementNumber());
      MemcpyAsync(host.data(), tensor.GetPtr<void>(), host.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST, stream);
      StreamSynchronize(stream);
      return torch::from_blob(host.data(), dimensions(tensor), f32).clone();
    };
    auto download_bf16 = [&](const Tensor& tensor) {
      std::vector<T> host(tensor.GetElementNumber());
      MemcpyAsync(host.data(), tensor.GetPtr<void>(), host.size() * sizeof(T), MEMCPY_DEVICE_TO_HOST, stream);
      StreamSynchronize(stream);
      return torch::from_blob(host.data(), dimensions(tensor), bf16).to(torch::kFloat32);
    };
    std::unordered_map<std::string, double> max_relative_errors;
    auto expect_reference = [&](const torch::Tensor& got, const torch::Tensor& reference, double tolerance,
                                const char* stage) {
      ASSERT_TRUE(torch::isfinite(got).all().item<bool>()) << stage;
      const double relative = ((got - reference).norm() / reference.norm().clamp_min(1e-20)).item<double>();
      max_relative_errors[stage] = std::max(max_relative_errors[stage], relative);
      RecordProperty(stage, fmt::format("{:.9e}", max_relative_errors[stage]));
      EXPECT_LT(relative, tolerance) << stage << " hidden=" << hidden_size << " M=" << token_num;
    };
    const auto fn_cpu = download_f32(fn);
    // SM120 sets allow_tf32 on fn's TMA descriptor: TMA rounds FP32 to
    // TF32 (10 mantissa bits, nearest even) before the MMA reads shared memory.
    // Reproduce that operand precision independently, then use CPU FP32 GEMM.
    // Also retain the complete-FP32 prenorm GEMM error bound below.
    torch::Tensor fn_tf32_cpu = fn_cpu.clone();
    float* fn_tf32_data = fn_tf32_cpu.data_ptr<float>();
    for (int64_t i = 0; i < fn_tf32_cpu.numel(); ++i) {
      uint32_t bits;
      std::memcpy(&bits, fn_tf32_data + i, sizeof(bits));
      // Test weights are finite normal FP32 values. Ties retain an even
      // TF32 mantissa; BF16 input values already fit exactly in TF32.
      bits = (bits + 0xfffu + ((bits >> 13) & 1u)) & 0xffffe000u;
      std::memcpy(fn_tf32_data + i, &bits, sizeof(bits));
    }
    RecordProperty("reference_weight_precision", "SM120 TMA TF32 round-to-nearest-even");
    const double fn_quantization_error = ((fn_tf32_cpu - fn_cpu).norm() / fn_cpu.norm()).template item<double>();
    RecordProperty("tf32_fn_quantization_relative_l2", fmt::format("{:.9e}", fn_quantization_error));
    const auto scale_cpu = download_f32(scale);
    const auto base_cpu = download_f32(base);
    const auto norm_cpu = download_bf16(norm);
    auto previous_pre_cpu = torch::zeros({static_cast<int64_t>(token_num), hc_mult}, f32);
    previous_pre_cpu.select(1, 0).fill_(1.0f);
    MemcpyAsync(previous_pre.GetPtr<void>(), previous_pre_cpu.data_ptr<float>(), previous_pre.GetTotalBytes(),
                MEMCPY_HOST_TO_DEVICE, stream);

    RandomGenerator<float> generator(419);
    std::vector<T> input_host(input.GetElementNumber());
    for (int iteration = 0; iteration < 2; ++iteration) {
      SCOPED_TRACE(::testing::Message() << "hidden=" << hidden_size << " M=" << token_num << " shifted=" << shifted
                                        << " iteration=" << iteration);
      for (auto& value : input_host) value = static_cast<T>(generator(-1.0f, 1.0f));
      const auto input_cpu = torch::from_blob(input_host.data(), dimensions(input), bf16).to(torch::kFloat32);
      const auto gemm_cpu = torch::matmul(input_cpu, fn_cpu.t());
      const auto gemm_tf32_cpu = torch::matmul(input_cpu, fn_tf32_cpu.t());
      const auto sqr_cpu = input_cpu.square().sum(1);
      const auto mixes =
          gemm_tf32_cpu * torch::rsqrt(sqr_cpu / (hc_mult * hidden_size) + model_config->layernorm_eps).unsqueeze(1);
      const auto pre_cpu =
          torch::sigmoid(mixes.narrow(1, 0, hc_mult) * scale_cpu[0] + base_cpu.narrow(0, 0, hc_mult)) + eps;
      const auto post_cpu =
          torch::sigmoid(mixes.narrow(1, hc_mult, hc_mult) * scale_cpu[1] + base_cpu.narrow(0, hc_mult, hc_mult)) *
          2.0f;
      auto comb_cpu = torch::softmax((mixes.narrow(1, hc_mult * 2, hc_mult * hc_mult) * scale_cpu[2] +
                                      base_cpu.narrow(0, hc_mult * 2, hc_mult * hc_mult))
                                         .reshape({static_cast<int64_t>(token_num), hc_mult, hc_mult}),
                                     -1) +
                      eps;
      comb_cpu = comb_cpu / (comb_cpu.sum(1, true) + eps);
      for (uint32_t repeat = 1; repeat < sinkhorn_iters; ++repeat) {
        comb_cpu = comb_cpu / (comb_cpu.sum(2, true) + eps);
        comb_cpu = comb_cpu / (comb_cpu.sum(1, true) + eps);
      }
      const auto residual_cpu =
          input_cpu.reshape({static_cast<int64_t>(token_num), hc_mult, static_cast<int64_t>(hidden_size)});
      const auto applied_pre = shifted ? previous_pre_cpu : pre_cpu;
      const auto collapsed = (residual_cpu * applied_pre.unsqueeze(2)).sum(1);
      // Existing kernels keep FP32 collapse sumsq, but stash the numerator as
      // BF16 shared memory before multiplying by rsqrt and the BF16 norm weight.
      const auto out_cpu = (collapsed.to(torch::kBFloat16).to(torch::kFloat32) *
                            torch::rsqrt(collapsed.square().mean(1, true) + model_config->layernorm_eps) * norm_cpu)
                               .to(torch::kBFloat16)
                               .to(torch::kFloat32);
      MemcpyAsync(input.GetPtr<void>(), input_host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
      if (shifted) {
        // Match the module order: use the preceding sublayer's pre first,
        // then publish this input's new pre/post/comb for the next sublayer.
        ASSERT_TRUE(layer.ForwardApplyWithNormShift(&input, &previous_pre, &norm, &out).OK());
        ASSERT_TRUE(layer.ForwardPreShift(&input, &fn, &scale, &base, &pre, &post, &comb, &mix, &sqr_sum).OK());
      } else {
        ASSERT_TRUE(
            layer.ForwardPreWithNorm(&input, &fn, &scale, &base, &norm, &out, &mix, &sqr_sum, &post, &comb).OK());
      }
      ASSERT_EQ(mix.shape.size(), 3);
      ASSERT_EQ(mix.shape[1], token_num);
      ASSERT_EQ(mix.shape[2], 24);
      ASSERT_EQ(sqr_sum.shape, (std::vector<size_t>{mix.shape[0], token_num}));
      if (llm_kernels::utils::GetSMCount() == 110) {
        EXPECT_EQ(mix.shape[0], 16u) << "Actual production Forward split dispatch";
      }
      RecordProperty("num_splits", static_cast<int>(mix.shape[0]));
      // Read back the buffers filled by the real MhcLayer policy and reduce
      // their actual split dimension independently on CPU.
      const auto actual_gemm = download_f32(mix).sum(0);
      expect_reference(actual_gemm, gemm_cpu, 5e-4, "prenorm GEMM");
      expect_reference(actual_gemm, gemm_tf32_cpu, 5e-5, "TF32 prenorm GEMM");
      expect_reference(download_f32(sqr_sum).sum(0), sqr_cpu, 2e-5, "prenorm sumsq");
      expect_reference(download_f32(post), post_cpu, 3e-4, "post coefficients");
      expect_reference(download_f32(comb).reshape_as(comb_cpu), comb_cpu, 3e-4, "Sinkhorn");
      expect_reference(download_bf16(out), out_cpu, 1e-3, "collapse + RMSNorm");
      if (shifted) expect_reference(download_f32(pre), pre_cpu, 3e-4, "new pre coefficients");

      // Identity sublayer: the independently normed pre output feeds post.
      // Use the existing PostForward FP32 formula and check the whole result.
      MemcpyAsync(residual_out.GetPtr<void>(), input.GetPtr<void>(), input.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                  stream);
      ASSERT_TRUE(layer.ForwardPost(&out, &post, &comb, &residual_out).OK());
      const auto residual_reference = (torch::matmul(residual_cpu.transpose(1, 2), comb_cpu).transpose(1, 2) +
                                       out_cpu.unsqueeze(1) * post_cpu.unsqueeze(2))
                                          .reshape_as(input_cpu)
                                          .to(torch::kBFloat16)
                                          .to(torch::kFloat32);
      expect_reference(download_bf16(residual_out), residual_reference, 3e-3, "post full residual");
      if (shifted) {
        MemcpyAsync(previous_pre.GetPtr<void>(), pre.GetPtr<void>(), pre.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
                    stream);
        previous_pre_cpu = pre_cpu.clone();
      }
      StreamSynchronize(stream);
    }
  }

  // hidden size of the mHC matrix: H=4096 always takes the persistent split
  // kernel, while H=5120/7168 with small token counts take the vec plan
  // kernel (5120 is newly added), and that all paths agree with the CPU
  // reference
  //   out[t][j][h] = x[t][h] * post[t][j]
  //                + sum_k residual[t][k][h] * comb[t][k*hc_mult + j].
  template <typename T>
  void TestMhcPostHiddenSizes(const int rank = 0) {
    static_assert(std::is_same_v<T, bfloat16>, "Only support bfloat16");

    SetDevice(rank);

    auto mhc_weight = std::make_shared<MhcWeight<T>>(runtime_config, rank, context);

    BufferManager buffer_mgr;
    buffer_mgr.SetRank(rank);

    LayerCreationContext creation_ctx;
    creation_ctx.Init(mhc_weight, context, rank, pipeline_config, runtime_config, &buffer_mgr);

    MhcBuffers mhc_buffers;
    Mhc::CreateBuffers(&buffer_mgr, model_config->mhc_config, creation_ctx, mhc_buffers);

    const size_t token_num = 6;
    const size_t hc_mult = model_config->mhc_config.hc_mult;
    const auto dtype = model_config->weight_data_type;
    const auto& stream = context->device->GetPrimaryComputeStream();

    for (const int hidden_size : {4096, 5120, 7168}) {
      // MhcLayer captures hidden_units at construction; re-create per size.
      model_config->hidden_units = hidden_size;
      Mhc post_mhc("", creation_ctx, mhc_buffers);

      // Random post/comb mixes and sublayer input/residual.
      static RandomGenerator<float> post_gen(456);
      static RandomGenerator<float> comb_gen(654);
      static RandomGenerator<float> input_gen(789);
      std::vector<float> post_host(token_num * hc_mult);
      std::vector<float> comb_host(token_num * hc_mult * hc_mult);
      for (auto& v : post_host) {
        v = post_gen();
      }
      for (auto& v : comb_host) {
        v = comb_gen();
      }

      Tensor x(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, static_cast<size_t>(hidden_size)});
      std::vector<T> x_host(token_num * hidden_size);
      for (auto& v : x_host) {
        v = static_cast<T>(input_gen());
      }
      MemcpyAsync(x.GetPtr<void>(), x_host.data(), x.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);

      // PostForward updates the residual in place: out aliases residual.
      Tensor residual(MemoryLocation::LOCATION_DEVICE, dtype, {token_num, hc_mult * hidden_size});
      std::vector<T> res_host(residual.GetElementNumber());
      for (auto& v : res_host) {
        v = static_cast<T>(input_gen());
      }
      MemcpyAsync(residual.GetPtr<void>(), res_host.data(), residual.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);

      {
        CREATE_BUFFER_SCOPE(h_post_buffer_tensors, mhc_buffers.h_post_buffer);
        CREATE_BUFFER_SCOPE(h_res_buffer_tensors, mhc_buffers.h_res_buffer);
        MemcpyAsync(h_post_buffer_tensors[0].GetPtr<void>(), post_host.data(), post_host.size() * sizeof(float),
                    MEMCPY_HOST_TO_DEVICE, stream);
        MemcpyAsync(h_res_buffer_tensors[0].GetPtr<void>(), comb_host.data(), comb_host.size() * sizeof(float),
                    MEMCPY_HOST_TO_DEVICE, stream);
      }
      StreamSynchronize(stream);

      std::vector<Tensor> output{residual};
      EXPECT_TRUE(post_mhc.PostForward({x}, output).OK());
      EXPECT_EQ(output[0].shape, (std::vector<size_t>{token_num, hc_mult * hidden_size}));
      StreamSynchronize(stream);

      std::vector<T> out_host(output[0].GetElementNumber());
      MemcpyAsync(out_host.data(), output[0].GetPtr<void>(), output[0].GetTotalBytes(), MEMCPY_DEVICE_TO_HOST, stream);
      StreamSynchronize(stream);

      // Same tolerance policy as the fused tests.
      constexpr float kAtol = 5e-3f;
      constexpr float kRtol = 5e-3f;
      size_t mismatch_count = 0;
      for (size_t t = 0; t < token_num; ++t) {
        for (size_t j = 0; j < hc_mult; ++j) {
          for (size_t h = 0; h < static_cast<size_t>(hidden_size); ++h) {
            float ref = static_cast<float>(x_host[t * hidden_size + h]) * post_host[t * hc_mult + j];
            for (size_t k = 0; k < hc_mult; ++k) {
              ref += static_cast<float>(res_host[t * hc_mult * hidden_size + k * hidden_size + h]) *
                     comb_host[t * hc_mult * hc_mult + k * hc_mult + j];
            }
            const float got = static_cast<float>(out_host[t * hc_mult * hidden_size + j * hidden_size + h]);
            if (std::abs(got - ref) > kAtol + kRtol * std::abs(ref)) {
              if (mismatch_count < 5) {
                KLLM_LOG_WARNING << fmt::format("Post mismatch hidden={} t={} j={} h={}: got={}, ref={}", hidden_size,
                                                t, j, h, got, ref);
              }
              mismatch_count++;
            }
          }
        }
      }
      EXPECT_LE(mismatch_count, out_host.size() / 1000) << "hidden_size=" << hidden_size;
    }
  }
};

TEST_F(MhcTest, ForwardBf16Test) {
  // Set data type
  model_config->weight_data_type = TYPE_BF16;
  runtime_config.inter_data_type = TYPE_BF16;
  auto env = Singleton<Environment>::GetInstance();
  env->schedule_config_parser_.runtime_config_ = runtime_config;

  TestMhcForward<bfloat16>();
}

TEST_F(MhcTest, PreShiftForwardWithNormBf16Test) {
  model_config->weight_data_type = TYPE_BF16;
  runtime_config.inter_data_type = TYPE_BF16;
  auto env = Singleton<Environment>::GetInstance();
  env->schedule_config_parser_.runtime_config_ = runtime_config;

  TestMhcPreShiftForwardWithNorm<bfloat16>();
}

TEST_F(MhcTest, PostForwardHiddenSizesBf16Test) {
  model_config->weight_data_type = TYPE_BF16;
  runtime_config.inter_data_type = TYPE_BF16;
  auto env = Singleton<Environment>::GetInstance();
  env->schedule_config_parser_.runtime_config_ = runtime_config;

  TestMhcPostHiddenSizes<bfloat16>();
}

TEST_F(MhcTest, FinalShiftForwardBf16Test) {
  model_config->weight_data_type = TYPE_BF16;
  runtime_config.inter_data_type = TYPE_BF16;
  auto env = Singleton<Environment>::GetInstance();
  env->schedule_config_parser_.runtime_config_ = runtime_config;

  TestMhcFinalShiftForward<bfloat16>();
}

struct MhcRealSplitShape {
  size_t hidden_size;
  size_t token_num;
  bool shifted;
};

class MhcRealSplitShapeTest : public MhcTest, public testing::WithParamInterface<MhcRealSplitShape> {
 protected:
  void SetUp() override {
    fixture_hidden_size_ = GetParam().hidden_size;
    fixture_token_num_ = GetParam().token_num;
    fixture_max_step_tokens_ = GetParam().token_num;
    MhcTest::SetUp();
  }
};

TEST_P(MhcRealSplitShapeTest, FullPrenormSinkhornNormAndPostBf16) {
  model_config->weight_data_type = TYPE_BF16;
  runtime_config.inter_data_type = TYPE_BF16;
  Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_ = runtime_config;
  TestMhcSplitRealShape<bfloat16>(GetParam().shifted);
}

INSTANTIATE_TEST_SUITE_P(Sm120, MhcRealSplitShapeTest,
                         testing::Values(MhcRealSplitShape{4096, 512, false}, MhcRealSplitShape{4096, 512, true},
                                         MhcRealSplitShape{5120, 512, false}, MhcRealSplitShape{5120, 512, true},
                                         MhcRealSplitShape{4096, 1024, false}, MhcRealSplitShape{4096, 1024, true},
                                         MhcRealSplitShape{5120, 1024, false}, MhcRealSplitShape{5120, 1024, true}),
                         [](const testing::TestParamInfo<MhcRealSplitShape>& info) {
                           return "Hidden" + std::to_string(info.param.hidden_size) + "M" +
                                  std::to_string(info.param.token_num) + (info.param.shifted ? "Shift" : "Standard");
                         });

#ifdef ENABLE_CUDA
TEST(MhcScratchPolicyTest, PreservesArchitectureRoundingAndWidthLimits) {
  // Target three lies in the gap between supported split counts two and sixteen.
  EXPECT_EQ(MhcLayer::SelectMhcPreNumSplits(1, 1024, 3, 90), 2u);
  EXPECT_EQ(MhcLayer::SelectMhcPreNumSplits(1, 1024, 3, 120), 16u);
  EXPECT_EQ(MhcLayer::SelectMhcPreNumSplits(1, 256, 192, 90), 1u);
  EXPECT_EQ(MhcLayer::SelectMhcPreNumSplits(1, 256, 192, 120), 1u);
  EXPECT_EQ(MhcLayer::SelectMhcPreNumSplits(129, 65536, 1, 90), 1u);
  EXPECT_EQ(MhcLayer::SelectMhcPreNumSplits(1, 65536, 192, 90), 64u);
  EXPECT_EQ(MhcLayer::SelectMhcPreNumSplits(1, 65536, 192, 120), 64u);
}

TEST(MhcScratchPolicyTest, MatchesOriginalSplitSelection) {
  constexpr size_t supported[] = {1, 2, 16, 32, 64};
  for (int arch : {90, 120}) {
    for (int sms : {1, 8, 78, 132, 192}) {
      for (int width : {256, 512, 20480, 65536}) {
        for (int tokens = 0; tokens <= 9216; ++tokens) {
          const int grid = std::max(1, (tokens + 63) / 64);
          const size_t target = std::max(1, std::min(sms / grid, ((width + 63) / 64) / 4));
          const auto it = std::lower_bound(std::begin(supported), std::end(supported), target);
          const size_t original =
              arch == 120 ? (it == std::end(supported) ? supported[4] : *it)
                          : *std::prev(std::upper_bound(std::begin(supported), std::end(supported), target));
          ASSERT_EQ(MhcLayer::SelectMhcPreNumSplits(tokens, width, sms, arch), original);
        }
      }
    }
  }
}

class MhcScratchCapacityTest : public MhcTest {
 protected:
  void SetUp() override {
    fixture_hidden_size_ = 5120;
    fixture_max_step_tokens_ = 9216;
    MhcTest::SetUp();
    model_config->weight_data_type = TYPE_BF16;
    runtime_config.inter_data_type = TYPE_BF16;
    Singleton<Environment>::GetInstance()->schedule_config_parser_.runtime_config_ = runtime_config;
  }
};

TEST_F(MhcScratchCapacityTest, TightAllocationMatchesLegacyAcrossConsecutiveShapes) {
  constexpr size_t max_tokens = 9216, hidden_dim = 5120, hc_width = 4 * hidden_dim, mix_width = 24;
  SetDevice(0);
  const size_t rows = MhcLayer::GetPreScratchRows(max_tokens, hc_width, context, 0);
  ASSERT_LT(rows, 64 * max_tokens);
  ASSERT_GE(rows, max_tokens);
  auto weights = std::make_shared<MhcWeight<bfloat16>>(runtime_config, 0, context);
  weights->AddWeight(hidden_dim);
  Tensor fn = weights->GetModelWeights("model.layers.0.hc_attn_fn");
  Tensor scale = weights->GetModelWeights("model.layers.0.hc_attn_scale");
  Tensor base = weights->GetModelWeights("model.layers.0.hc_attn_base");
  Tensor norm_w = weights->GetModelWeights("model.layers.0.input_layernorm.weight");
  Tensor head_fn = weights->GetModelWeights("hc_head_fn");
  Tensor head_scale = weights->GetModelWeights("hc_head_scale");
  Tensor head_base = weights->GetModelWeights("hc_head_base");
  Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_tokens, hc_width});
  std::vector<bfloat16> input_host(max_tokens * hc_width);
  for (size_t i = 0; i < input_host.size(); ++i) {
    input_host[i] = static_cast<bfloat16>((static_cast<int>(i % 31) - 15) * 0.01f);
  }
  Memcpy(input.GetPtr<void>(), input_host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
  auto& stream = context->device->GetPrimaryComputeStream();
  const auto same_bytes = [](const Tensor& a, const Tensor& b, size_t bytes) {
    std::vector<uint8_t> ah(bytes), bh(bytes);
    Memcpy(ah.data(), a.GetPtr<void>(), bytes, MEMCPY_DEVICE_TO_HOST);
    Memcpy(bh.data(), b.GetPtr<void>(), bytes, MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(std::memcmp(ah.data(), bh.data(), bytes), 0) << "Compared bytes: " << bytes;
  };

  // The first pass has exact physical boundaries for memcheck; the second adds write canaries.
  for (size_t guard : {size_t{0}, size_t{64}}) {
    struct Run {
      Tensor mix, norm, out, pre, post, res;
      MhcLayer layer;
    };
    std::array<Run, 2> runs;
    for (size_t i = 0; i < runs.size(); ++i) {
      auto& r = runs[i];
      const size_t allocated_rows = i == 0 ? 64 * max_tokens : rows;
      r.mix = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {allocated_rows * mix_width + guard});
      r.norm = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {allocated_rows + guard});
      r.out = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_tokens, hidden_dim});
      r.pre = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {max_tokens, 4});
      r.post = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {max_tokens, 4});
      r.res = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {max_tokens, 16});
      r.layer.Init({1e-6f, uint32_t{4}, uint32_t{20}, 1e-6f, uint32_t{hidden_dim}}, runtime_config, context, 0);
      r.layer.SetPreScratchCapacity(allocated_rows, mix_width);
      CUDA_CHECK(cudaMemsetAsync(r.mix.GetPtr<void>(), 0x5a, (allocated_rows * mix_width + guard) * 4, stream.Get()));
      CUDA_CHECK(cudaMemsetAsync(r.norm.GetPtr<void>(), 0x5a, (allocated_rows + guard) * 4, stream.Get()));
    }
    for (size_t tokens : {1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 2495, 2496, 2497, 8192, 9216, 65, 9216, 1}) {
      input.shape = {tokens, hc_width};
      const size_t splits = runs[1].layer.GetMhcPreNumSplits(tokens, hc_width);
      ASSERT_LE(splits * tokens, rows);
      for (int mode = 0; mode < 3; ++mode) {
        SCOPED_TRACE(testing::Message() << "guard=" << guard << " tokens=" << tokens << " mode=" << mode);
        for (auto& r : runs) {
          if (mode == 0) {
            ASSERT_TRUE(r.layer.ForwardPreWithNorm(&input, &fn, &scale, &base, &norm_w, &r.out, &r.mix, &r.norm,
                                                   &r.post, &r.res).OK());
          } else if (mode == 1) {
            ASSERT_TRUE(
                r.layer.ForwardPreShift(&input, &fn, &scale, &base, &r.pre, &r.post, &r.res, &r.mix, &r.norm).OK());
          } else {
            ASSERT_TRUE(r.layer.ForwardFinal(&input, &head_fn, &head_scale, &head_base, &r.out, &r.mix, &r.norm).OK());
          }
        }
        StreamSynchronize(stream);
        same_bytes(runs[0].mix, runs[1].mix, splits * tokens * (mode == 2 ? 8 : mix_width) * 4);
        same_bytes(runs[0].norm, runs[1].norm, splits * tokens * 4);
        if (mode != 1) same_bytes(runs[0].out, runs[1].out, tokens * hidden_dim * sizeof(bfloat16));
        if (mode != 2) {
          same_bytes(runs[0].post, runs[1].post, tokens * 4 * 4);
          same_bytes(runs[0].res, runs[1].res, tokens * 16 * 4);
        }
        if (mode == 1) same_bytes(runs[0].pre, runs[1].pre, tokens * 4 * 4);
      }
    }
    // Undersized contracts must fail before submission, using otherwise valid physical buffers.
    auto& tight = runs[1];
    input.shape = {65, hc_width};
    tight.layer.SetPreScratchCapacity(1, mix_width);
    EXPECT_THROW(tight.layer.ForwardPreShift(&input, &fn, &scale, &base, &tight.pre, &tight.post, &tight.res,
                                             &tight.mix, &tight.norm),
                 std::runtime_error);
    tight.layer.SetPreScratchCapacity(rows, 7);
    EXPECT_THROW(tight.layer.ForwardFinal(&input, &head_fn, &head_scale, &head_base, &tight.out, &tight.mix,
                                          &tight.norm),
                 std::runtime_error);
    tight.layer.SetPreScratchCapacity(rows, mix_width);
    StreamSynchronize(stream);
    if (guard > 0) {
      std::vector<uint32_t> canary(guard);
      for (const auto& r : runs) {
        const size_t allocated_rows = &r == &runs[0] ? 64 * max_tokens : rows;
        Memcpy(canary.data(), r.mix.GetPtr<uint32_t>() + allocated_rows * mix_width, guard * 4, MEMCPY_DEVICE_TO_HOST);
        for (auto value : canary) EXPECT_EQ(value, 0x5a5a5a5au);
        Memcpy(canary.data(), r.norm.GetPtr<uint32_t>() + allocated_rows, guard * 4, MEMCPY_DEVICE_TO_HOST);
        for (auto value : canary) EXPECT_EQ(value, 0x5a5a5a5au);
      }
    }
  }
}
#endif
