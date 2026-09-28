/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/basic/mhc.h"
#include "models/base/base_weight.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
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

  void AddWeight() {
    const size_t hidden_size = 7168;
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
    model_config->hidden_units = 7168;
    model_config->layernorm_eps = 1e-6;
    model_config->mhc = &model_config->mhc_config;
    model_config->mhc_config.hc_mult = 4;
    model_config->mhc_config.hc_sinkhorn_iters = 20;
    model_config->mhc_config.hc_eps = 1e-6;
    model_config->mhc_config.hc_use_shift = true;

    runtime_config.max_step_token_num = 10;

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
    Mhc::CreateBuffers(&buffer_mgr, model_config->mhc_config, runtime_config, mhc_buffers);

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
    Mhc::CreateBuffers(&buffer_mgr, model_config->mhc_config, runtime_config, mhc_buffers);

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
    Mhc::CreateBuffers(&buffer_mgr, model_config->mhc_config, runtime_config, mhc_buffers);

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
    Mhc::CreateBuffers(&buffer_mgr, model_config->mhc_config, runtime_config, mhc_buffers);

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
