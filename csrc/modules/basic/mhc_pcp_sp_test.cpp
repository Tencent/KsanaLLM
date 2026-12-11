/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>

#include "layers/mhc_layer.h"
#include "models/base/base_weight.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "modules/basic/mhc.h"
#ifdef ENABLE_KUNLUN
#  include "device/kunlun/bkcl_utils.h"
#  include "models/communicator/sp_communicator.h"
#endif
#include "tests/test.h"
#include "utils/random_generator.h"

#ifdef ENABLE_KUNLUN
using namespace ksana_llm;

template <typename T>
class MhcPcpSpWeight : public BaseWeight {
  using BaseWeight::context_;
  using BaseWeight::weights_map_;

 public:
  MhcPcpSpWeight(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context)
      : BaseWeight(runtime_config, rank, context) {}

  ~MhcPcpSpWeight() override = default;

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

class MhcPcpSpTest : public testing::Test {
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

    context->device = std::make_shared<DeviceContext>(1);
    context->device->ext->InitBkclParam(GenerateBKCLUniqueID(), {}, {}, 1, 1);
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

#  ifdef ENABLE_KUNLUN
  // Simulate all SP4 shard layouts on one device. No fake collectives: only
  // scatter and per-token mHC run here; multi-rank gathers are covered separately.
  void TestPcpMhcShards(bool seed_pre) {
    constexpr size_t hidden = 5120;
    constexpr size_t capacity = 68;
    constexpr size_t hc = 4;
    model_config->hidden_units = hidden;
    runtime_config.max_step_token_num = capacity;
    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.parallel_basic_config.tensor_parallel_size = 4;
    runtime_config.parallel_basic_config.attn_cp_size = 4;
    runtime_config.enable_full_shared_expert = false;
    auto weight = std::make_shared<MhcPcpSpWeight<bfloat16>>(runtime_config, 0, context);
    weight->AddWeight(hidden);
    BufferManager full_mgr, shard_mgr;
    full_mgr.SetRank(0);
    shard_mgr.SetRank(0);
    LayerCreationContext full_ctx, shard_ctx;
    full_ctx.InitStandalone(weight, model_config.get(), context, 0, pipeline_config, runtime_config, &full_mgr);
    shard_ctx.InitStandalone(weight, model_config.get(), context, 0, pipeline_config, runtime_config, &shard_mgr);
    MhcBuffers full_buf{}, shard_buf{};
    ASSERT_TRUE(Mhc::CreateBuffers(&full_mgr, model_config->mhc_config, full_ctx, full_buf).OK());
    ASSERT_TRUE(Mhc::CreateBuffers(&shard_mgr, model_config->mhc_config, shard_ctx, shard_buf).OK());
    Mhc full_mhc("model.layers.0.hc_attn", full_ctx, full_buf, "model.layers.0.input_layernorm.weight");
    Mhc shard_mhc("model.layers.0.hc_attn", shard_ctx, shard_buf, "model.layers.0.input_layernorm.weight");
    auto& stream = context->device->GetPrimaryComputeStream();
    auto compare = [&](const Tensor& full, const Tensor& local, size_t offset, size_t rows) {
      if (!rows) return;
      const size_t width = full.shape[1];
      std::vector<bfloat16> a(rows * width), b(a.size());
      MemcpyAsync(a.data(), full.GetPtr<bfloat16>() + offset * width, a.size() * sizeof(bfloat16),
                  MEMCPY_DEVICE_TO_HOST, stream);
      MemcpyAsync(b.data(), local.GetPtr<void>(), b.size() * sizeof(bfloat16), MEMCPY_DEVICE_TO_HOST, stream);
      StreamSynchronize(stream);
      for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_EQ(static_cast<float>(a[i]), static_cast<float>(b[i])) << "element " << i;
      }
    };
    // Covers tiny/empty shards, uneven padding, prefill-sized and decode-sized
    // layouts, and shrinking after a larger step. Values depend on absolute row.
    for (size_t rows : {1u, 3u, 5u, 32u, 67u, 3u}) {
      for (size_t rank = 0; rank < 4; ++rank) {
        SCOPED_TRACE(testing::Message() << "rows=" << rows << " rank=" << rank << " seeded=" << seed_pre);
        context->device->ext->GetBKCLParam().rank = rank;
        context->device->ext->GetBKCLParam().world_size = 4;
        SpCommunicator sp(runtime_config, model_config->mhc_config, context, 1, true, true);
        ASSERT_TRUE(sp.Reserve(capacity, hc * hidden, hidden).OK());
        ASSERT_TRUE(sp.Active(rows));
        Tensor full_res(LOCATION_DEVICE, TYPE_BF16, {capacity, hc * hidden});
        Tensor full_out(LOCATION_DEVICE, TYPE_BF16, {capacity, hidden});
        std::vector<bfloat16> values(full_res.GetElementNumber());
        for (size_t i = 0; i < values.size(); ++i)
          values[i] = static_cast<bfloat16>((static_cast<int>(i % 97) - 48) * 0.03125f);
        MemcpyAsync(full_res.GetPtr<void>(), values.data(), full_res.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
        StreamSynchronize(stream);
        full_res.shape[0] = full_out.shape[0] = rows;
        Tensor local_res = sp.InputBuffer();
        Tensor local_out = sp.OutputBuffer();
        ASSERT_TRUE(sp.ScatterToLocal(full_res, local_res).OK());
        if (seed_pre) {
          CREATE_BUFFER_SCOPE(full_pre, full_buf.h_pre_buffer);
          CREATE_BUFFER_SCOPE(local_pre, shard_buf.h_pre_buffer);
          std::vector<float> pre(capacity * hc);
          for (size_t i = 0; i < pre.size(); ++i) pre[i] = 0.2f + (i % 13) * 0.01f;
          MemcpyAsync(full_pre[0].GetPtr<void>(), pre.data(), pre.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE,
                      stream);
          StreamSynchronize(stream);
          Tensor src = full_pre[0].GetView({rows, hc});
          Tensor dst = local_pre[0].GetView({sp.ShardRows(), hc});
          ASSERT_TRUE(sp.ScatterToLocal(src, dst).OK());
        }
        std::vector<Tensor> fr{full_res}, fh{full_out};
        std::vector<Tensor> lr{local_res.GetView({sp.ValidRows(), hc * hidden})};
        std::vector<Tensor> lh{local_out.GetView({sp.ValidRows(), hidden})};
        ASSERT_TRUE(full_mhc.PreShiftForwardWithNorm(fr, fh, !seed_pre).OK());
        if (sp.ValidRows()) {
          ASSERT_TRUE(shard_mhc.PreShiftForwardWithNorm(lr, lh, !seed_pre).OK());
        }
        compare(fh[0], lh[0], sp.RowOffset(), sp.ValidRows());
        // Use normalized attention output as a deterministic stand-in. Fused
        // attention post/FFN pre must leave both residual and hidden equivalent.
        ASSERT_TRUE(full_mhc.PostPreShiftForwardWithNorm(fh, fr).OK());
        if (sp.ValidRows()) {
          ASSERT_TRUE(shard_mhc.PostPreShiftForwardWithNorm(lh, lr).OK());
        }
        compare(fr[0], lr[0], sp.RowOffset(), sp.ValidRows());
        compare(fh[0], lh[0], sp.RowOffset(), sp.ValidRows());
        ASSERT_TRUE(full_mhc.PostForward(fh, fr).OK());
        if (sp.ValidRows()) {
          ASSERT_TRUE(shard_mhc.PostForward(lh, lr).OK());
        }
        compare(fr[0], lr[0], sp.RowOffset(), sp.ValidRows());
        ASSERT_TRUE(full_mhc.FinalShiftForward(fr, fh).OK());
        if (sp.ValidRows()) {
          ASSERT_TRUE(shard_mhc.FinalShiftForward(lr, lh).OK());
        }
        compare(fh[0], lh[0], sp.RowOffset(), sp.ValidRows());
        StreamSynchronize(stream);
      }
    }
    context->device->ext->GetBKCLParam().rank = 0;
    context->device->ext->GetBKCLParam().world_size = 1;
  }
#  endif
};

TEST_F(MhcPcpSpTest, IdentityMhcMatchesFullTokenCompute) { TestPcpMhcShards(false); }
TEST_F(MhcPcpSpTest, SeededMhcMatchesFullTokenCompute) { TestPcpMhcShards(true); }

#endif  // ENABLE_KUNLUN
