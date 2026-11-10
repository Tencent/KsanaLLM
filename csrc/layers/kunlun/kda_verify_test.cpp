/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "configure/context.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"
#include "layers/kda_attention_layer.h"
#include "tests/test.h"
#include "utils/utils.h"

namespace ksana_llm {
namespace {

class KunlunKdaVerifyTest : public testing::Test {
 protected:
  static constexpr size_t kHeads = 16;
  static constexpr size_t kDim = 128;
  static constexpr size_t kChannels = kHeads * kDim;
  static constexpr size_t kQkvDim = 3 * kChannels;
  // MTP2 state-row envelope: max_batch_size(32) * (mtp_step_num(2) + 1) = 96, rounded up to the production
  // block's 99 rows. Keep in sync with setting.batch_scheduler.max_batch_size and mtp_step_num.
  static constexpr size_t kRows = 99;
  // State rows one production KDA cache block holds (setting.block_manager.block_token_num 64 is unrelated: this
  // is the KDA state block stride, 34 rows per block in the shipped layout).
  static constexpr size_t kKdaStateRowsPerBlock = 34;
  static constexpr size_t kConvBytes = 3 * kQkvDim * sizeof(uint16_t);
  static constexpr size_t kRecBytes = kChannels * kDim * sizeof(float);
  static constexpr size_t kBlockBytes = kKdaStateRowsPerBlock * (kConvBytes + kRecBytes);  // Production stride.

  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->global = std::make_shared<GlobalContext>(1, 1, 8, nullptr);
    runtime_.inter_data_type = TYPE_BF16;
    runtime_.max_step_token_num = 64;
    runtime_.max_batch_size = 32;
    KdaAttentionLayerParameters params;
    params.num_heads = kHeads;
    params.head_dim = kDim;
    for (auto* layer : {&verify_, &serial_}) {
      ASSERT_TRUE(layer->Init({std::any(params)}, runtime_, context_, 0).OK());
      auto workspace = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES,
                                                std::vector<size_t>{layer->GetWorkspaceSize()});
      ASSERT_TRUE(layer->SetWorkspaceBuffer(workspace).OK());
    }
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> weights(kQkvDim * 4);
    for (auto& value : weights) value = dist(rng);
    conv_weight_ = Upload(weights, TYPE_FP32, {kQkvDim, 4});
    a_log_ = Upload(std::vector<float>(kHeads, -1.f), TYPE_FP32, {kHeads});
    dt_bias_ = Upload(std::vector<float>(kChannels, 0.05f), TYPE_FP32, {kChannels});
    norm_ = Upload(std::vector<uint16_t>(kDim, kunlun_host::Fp32ToBf16Rounded(1.f)), TYPE_BF16, {kDim});
    initial_.resize(kRows * kBlockBytes);
    for (size_t row = 0; row < kRows; ++row) {
      std::vector<uint16_t> conv(kConvBytes / sizeof(uint16_t));
      std::vector<float> rec(kRecBytes / sizeof(float));
      for (auto& value : conv) value = kunlun_host::Fp32ToBf16Rounded(dist(rng));
      for (auto& value : rec) value = dist(rng) * 0.05f;
      std::memcpy(initial_.data() + row * kBlockBytes, conv.data(), kConvBytes);
      std::memcpy(initial_.data() + row * kBlockBytes + kConvBytes, rec.data(), kRecBytes);
    }
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
  }

  template <typename T>
  Tensor Upload(const std::vector<T>& host, DataType dtype, std::vector<size_t> shape) {
    Tensor tensor(MemoryLocation::LOCATION_DEVICE, dtype, shape);
    Memcpy(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE);
    return tensor;
  }

  template <typename T>
  std::vector<T> Read(const void* device, size_t count) {
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<T> host(count);
    Memcpy(host.data(), device, count * sizeof(T), MEMCPY_DEVICE_TO_HOST);
    return host;
  }

  KdaAttentionInputs Common(Tensor& pool, Tensor& qkv, Tensor& gate, Tensor& beta, Tensor& out_gate, Tensor& seeds) {
    KdaAttentionInputs common;
    common.qkv = &qkv;
    common.forget_gate = &gate;
    common.beta = &beta;
    common.output_gate = &out_gate;
    common.conv_weight = &conv_weight_;
    common.a_log = &a_log_;
    common.dt_bias = &dt_bias_;
    common.norm_weight = &norm_;
    common.conv_state = pool.GetPtr<void>();
    common.ssm_state = pool.GetPtr<uint8_t>() + kConvBytes;
    common.num_cache_lines = kRows;
    common.conv_state_slot_stride = kBlockBytes / sizeof(uint16_t);
    common.ssm_state_slot_stride = kBlockBytes / sizeof(float);
    common.state_indices = &seeds;
    return common;
  }

  void RunCase(size_t steps, bool commit_first, size_t kBatch = 2, size_t rounds = 1) {
    std::vector<int32_t> bases(kBatch), commits(kBatch, -1);
    for (size_t b = 0; b < kBatch; ++b) bases[b] = static_cast<int32_t>(3 * (b + 1));
    commits[0] = 3;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    std::vector<uint16_t> qkv_host(kBatch * steps * kQkvDim), gate_host(kBatch * steps * kChannels);
    std::vector<uint16_t> beta_host(kBatch * steps * kHeads), out_gate_host(kBatch * steps * kChannels);
    for (auto* values : {&qkv_host, &gate_host, &beta_host, &out_gate_host}) {
      for (auto& value : *values) value = kunlun_host::Fp32ToBf16Rounded(dist(rng));
    }
    Tensor pool = Upload(initial_, TYPE_BYTES, {initial_.size()});
    Tensor reference = Upload(initial_, TYPE_BYTES, {initial_.size()});
    Tensor qkv = Upload(qkv_host, TYPE_BF16, {kBatch * steps, kQkvDim});
    Tensor gate = Upload(gate_host, TYPE_BF16, {kBatch * steps, kChannels});
    Tensor beta = Upload(beta_host, TYPE_BF16, {kBatch * steps, kHeads});
    Tensor out_gate = Upload(out_gate_host, TYPE_BF16, {kBatch * steps, kChannels});
    Tensor seeds = Upload(bases, TYPE_INT32, {kBatch});
    Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kBatch * steps, kHeads, kDim});
    KdaVerifyInputs input;
    input.common = Common(pool, qkv, gate, beta, out_gate, seeds);
    input.tokens_per_sequence = steps;
    input.state_group_size = 3;
    input.state_group_base_rows_host = bases.data();
    input.state_group_base_rows_host_count = bases.size();
    if (commit_first) {
      input.commit_dst_indices_host = commits.data();
      input.commit_dst_indices_host_count = commits.size();
    }
    std::vector<int32_t> round_seeds = bases;
    for (size_t round = 0; round < rounds; ++round) {
      for (size_t b = 0; b < kBatch; ++b) round_seeds[b] = bases[b] + (round == 0 ? 0 : steps - 1);
      auto& stream = context_->device->GetPrimaryComputeStream();
      MemcpyAsync(seeds.GetPtr<void>(), round_seeds.data(), round_seeds.size() * sizeof(int32_t),
                  MEMCPY_HOST_TO_DEVICE, stream);
      // Conv overwrites qkv. Refill it on the same stream, without reading the previous verify back.
      MemcpyAsync(qkv.GetPtr<void>(), qkv_host.data(), qkv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE,
                  stream);
      ASSERT_TRUE(verify_.ForwardVerify(input, &output).OK());
    }
    const auto after = Read<uint8_t>(pool.GetPtr<void>(), initial_.size());
    const auto actual = Read<uint16_t>(output.GetPtr<void>(), kBatch * steps * kChannels);
    for (size_t row = 0; row < kRows; ++row) {
      bool written = false;
      for (int32_t base : bases) written |= row >= static_cast<size_t>(base) && row < base + steps;
      if (!written) {
        EXPECT_TRUE(std::equal(initial_.begin() + row * kBlockBytes, initial_.begin() + (row + 1) * kBlockBytes,
                               after.begin() + row * kBlockBytes))
            << "foreign or unused version row " << row;
      }
    }
    if (commit_first) {
      EXPECT_TRUE(std::equal(after.begin() + 3 * kBlockBytes, after.begin() + 4 * kBlockBytes,
                             after.begin() + (3 + steps - 1) * kBlockBytes));
      EXPECT_FALSE(std::equal(after.begin() + 6 * kBlockBytes, after.begin() + 7 * kBlockBytes,
                              after.begin() + (6 + steps - 1) * kBlockBytes));
      return;
    }
    auto slice = [&](const std::vector<uint16_t>& host, size_t width, size_t t) {
      std::vector<uint16_t> rows(kBatch * width);
      for (size_t b = 0; b < kBatch; ++b) {
        std::copy_n(host.data() + (b * steps + t) * width, width, rows.data() + b * width);
      }
      return Upload(rows, TYPE_BF16, {kBatch, width});
    };
    // The reference keeps its canonical seed row while the verify pool checkpoints every candidate.
    Tensor serial_seeds = Upload(bases, TYPE_INT32, {kBatch});
    for (size_t total_t = 0; total_t < steps * rounds; ++total_t) {
      const size_t t = total_t % steps;
      Tensor sqkv = slice(qkv_host, kQkvDim, t);
      Tensor sgate = slice(gate_host, kChannels, t);
      Tensor sbeta = slice(beta_host, kHeads, t);
      Tensor sout_gate = slice(out_gate_host, kChannels, t);
      Tensor serial_output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kBatch, kHeads, kDim});
      KdaDecodeInputs decode;
      decode.common = Common(reference, sqkv, sgate, sbeta, sout_gate, serial_seeds);
      decode.state_indices_host = bases.data();
      decode.state_indices_host_count = bases.size();
      ASSERT_TRUE(serial_.ForwardDecode(decode, &serial_output).OK());
      const auto serial_bits = Read<uint16_t>(serial_output.GetPtr<void>(), kBatch * kChannels);
      if (total_t < steps * (rounds - 1)) continue;
      for (size_t b = 0; b < kBatch; ++b) {
        const size_t row = static_cast<size_t>(bases[b]) + t;
        const auto conv = Read<uint16_t>(pool.GetPtr<uint8_t>() + row * kBlockBytes, kConvBytes / sizeof(uint16_t));
        const auto ref_conv =
            Read<uint16_t>(reference.GetPtr<uint8_t>() + bases[b] * kBlockBytes, kConvBytes / sizeof(uint16_t));
        EXPECT_EQ(conv, ref_conv);
        const auto rec =
            Read<float>(pool.GetPtr<uint8_t>() + row * kBlockBytes + kConvBytes, kRecBytes / sizeof(float));
        const auto ref_rec =
            Read<float>(reference.GetPtr<uint8_t>() + bases[b] * kBlockBytes + kConvBytes, kRecBytes / sizeof(float));
        for (size_t c = 0; c < rec.size(); ++c) {
          ASSERT_TRUE(std::isfinite(rec[c]) && std::isfinite(ref_rec[c]));
          ASSERT_NEAR(rec[c], ref_rec[c], 1e-2f) << "version " << t << " state element " << c;
        }
        for (size_t c = 0; c < kChannels; ++c) {
          const float got = kunlun_host::HalfToFp32<bfloat16>(actual[(b * steps + t) * kChannels + c]);
          const float want = kunlun_host::HalfToFp32<bfloat16>(serial_bits[b * kChannels + c]);
          ASSERT_TRUE(std::isfinite(got) && std::isfinite(want));
          ASSERT_NEAR(got, want, 0.02f) << "version " << t << " output element " << c;
        }
      }
    }
  }

  std::shared_ptr<Context> context_;
  RuntimeConfig runtime_;
  KdaAttentionLayer verify_, serial_;
  Tensor conv_weight_, a_log_, dt_bias_, norm_;
  std::vector<uint8_t> initial_;
};

TEST_F(KunlunKdaVerifyTest, TwoTokenChainMatchesSequentialDecodeAndKeepsUnusedVersions) { RunCase(2, false); }
TEST_F(KunlunKdaVerifyTest, ThreeTokenChainMatchesSequentialDecode) { RunCase(3, false); }
TEST_F(KunlunKdaVerifyTest, FourRequestThreeTokenChainMatchesSequentialDecode) { RunCase(3, false, 4); }
TEST_F(KunlunKdaVerifyTest, PartialContextCommitUsesItsOwnGroupAndCompactDestinationTable) { RunCase(2, true); }
TEST_F(KunlunKdaVerifyTest, BackToBackThreeTokenChainsKeepAllVersionsWithoutReadback) {
  RunCase(3, false, 4, 2);
}

}  // namespace
}  // namespace ksana_llm
