/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// Kunlun InputRefitLayer tests. The layer mirrors layers/nvidia/input_refit_layer.cpp: each host embedding segment is
// copied into its token rows of the output, cast to the output dtype on the host first when the dtypes differ.

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "configure/context.h"
#include "configure/global_context.h"
#include "device/common_device.h"
#include "device/device_context.h"
#include "layers/input_refit_layer.h"
#include "test.h"

namespace ksana_llm {

// File-local helpers: static, not an anonymous namespace (banned by the repo lint standard).
static constexpr uint16_t kRefitSentinelBf16 = 0xBEEF;

static uint16_t RefitFloatToBf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<uint16_t>(u >> 16);  // exact for the small integers used below
}

static uint16_t RefitFloatToFp16(float f) {
  // Exact for the values used here (+-1.0, +-2.0, +-1.5, 0.5): normal fp16 with a short mantissa.
  if (f == 0.0f) return 0;
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFF) - 127 + 15;
  const uint32_t man = (u >> 13) & 0x3FFu;
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | man);
}

// Copies host data to a fresh device tensor and waits for it; the source vector is only read during the copy.
static Tensor RefitUpload(const std::shared_ptr<Context>& context, const void* host, DataType dtype,
                          const std::vector<size_t>& shape) {
  Tensor t(MemoryLocation::LOCATION_DEVICE, dtype, shape);
  MemcpyAsync(t.GetPtr<void>(), host, t.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
              context->device->GetMemoryManageStream());
  StreamSynchronize(context->device->GetMemoryManageStream());
  return t;
}

static std::vector<uint16_t> RefitDownloadBits(const std::shared_ptr<Context>& context, const Tensor& t, size_t n) {
  std::vector<uint16_t> host(n);
  StreamSynchronize(context->device->GetPrimaryComputeStream());
  Memcpy(host.data(), t.GetPtr<void>(), n * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  return host;
}

class InputRefitKunlunTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    // BaseLayer::Init dereferences context_->global, so the fixture must provide it (as mhc_layer_test.cpp does).
    context_->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/1, /*env=*/nullptr);
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.inter_data_type = TYPE_BF16;
  }

  // Creates the layer for the output dtype set in runtime_config_.
  void InitLayer(InputRefitLayer& layer) {
    ASSERT_TRUE(layer.Init({}, runtime_config_, context_, /*rank=*/0).OK());
  }

  // bf16 output [tokens, hidden], pre-filled with a sentinel so untouched rows are detectable.
  Tensor MakeBf16Output(size_t tokens, size_t hidden, std::vector<uint16_t>& host_sentinel) {
    host_sentinel.assign(tokens * hidden, kRefitSentinelBf16);
    return RefitUpload(context_, host_sentinel.data(), TYPE_BF16, {tokens, hidden});
  }

  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_{nullptr};
};

// No segments: Forward is a no-op and leaves the output untouched.
TEST_F(InputRefitKunlunTest, EmptyEmbeddingsLeaveOutputUntouched) {
  InputRefitLayer layer;
  InitLayer(layer);
  constexpr size_t kTokens = 4, kHidden = 8;
  std::vector<uint16_t> sentinel;
  Tensor output = MakeBf16Output(kTokens, kHidden, sentinel);
  Tensor pos(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1});
  pos.GetPtr<int64_t>()[0] = 0;

  ASSERT_TRUE(layer.Forward({}, &pos, &output).OK());
  EXPECT_EQ(RefitDownloadBits(context_, output, kTokens * kHidden), sentinel);
}

// bf16 embeddings into a bf16 output need no cast: each segment lands in its rows, a multi-token segment spans
// consecutive rows, and every other row keeps the sentinel.
TEST_F(InputRefitKunlunTest, Bf16SegmentsWriteTheirRowsWithoutCast) {
  InputRefitLayer layer;
  InitLayer(layer);
  constexpr size_t kTokens = 6, kHidden = 8;
  std::vector<uint16_t> sentinel;
  Tensor output = MakeBf16Output(kTokens, kHidden, sentinel);

  std::vector<uint16_t> emb0(kHidden), emb1(2 * kHidden);
  for (size_t i = 0; i < kHidden; ++i) emb0[i] = RefitFloatToBf16(static_cast<float>(i + 1));
  for (size_t i = 0; i < 2 * kHidden; ++i) emb1[i] = RefitFloatToBf16(-static_cast<float>(i + 1));
  Tensor e0(MemoryLocation::LOCATION_HOST, TYPE_BF16, {1, kHidden});
  Tensor e1(MemoryLocation::LOCATION_HOST, TYPE_BF16, {2, kHidden});
  std::memcpy(e0.GetPtr<void>(), emb0.data(), emb0.size() * sizeof(uint16_t));
  std::memcpy(e1.GetPtr<void>(), emb1.data(), emb1.size() * sizeof(uint16_t));
  Tensor pos(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2});
  pos.GetPtr<int64_t>()[0] = 1;  // emb0 -> row 1
  pos.GetPtr<int64_t>()[1] = 4;  // emb1 -> rows 4, 5

  ASSERT_TRUE(layer.Forward({&e0, &e1}, &pos, &output).OK());
  const std::vector<uint16_t> got = RefitDownloadBits(context_, output, kTokens * kHidden);
  for (size_t t = 0; t < kTokens; ++t) {
    for (size_t j = 0; j < kHidden; ++j) {
      uint16_t want = kRefitSentinelBf16;
      if (t == 1) want = emb0[j];
      if (t == 4) want = emb1[j];
      if (t == 5) want = emb1[kHidden + j];
      EXPECT_EQ(got[t * kHidden + j], want) << "row " << t << " col " << j;
    }
  }
  EXPECT_TRUE(layer.cast_cache_.empty()) << "bf16 into bf16 must not cast";
}

// fp32 embeddings into a bf16 output go through a host-side cast, which is kept alive in cast_cache_ until Clear().
TEST_F(InputRefitKunlunTest, Fp32EmbeddingIsCastToBf16AndCacheIsReleasedByClear) {
  InputRefitLayer layer;
  InitLayer(layer);
  constexpr size_t kTokens = 3, kHidden = 8;
  std::vector<uint16_t> sentinel;
  Tensor output = MakeBf16Output(kTokens, kHidden, sentinel);

  std::vector<float> emb(kHidden);
  for (size_t i = 0; i < kHidden; ++i) emb[i] = (i % 2 == 0) ? 1.5f : -2.0f;  // exact in bf16
  Tensor e(MemoryLocation::LOCATION_HOST, TYPE_FP32, {1, kHidden});
  std::memcpy(e.GetPtr<void>(), emb.data(), emb.size() * sizeof(float));
  Tensor pos(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1});
  pos.GetPtr<int64_t>()[0] = 2;

  ASSERT_TRUE(layer.Forward({&e}, &pos, &output).OK());
  const std::vector<uint16_t> got = RefitDownloadBits(context_, output, kTokens * kHidden);
  for (size_t j = 0; j < kHidden; ++j) {
    EXPECT_EQ(got[2 * kHidden + j], RefitFloatToBf16(emb[j])) << "col " << j;
  }
  EXPECT_EQ(got[0], kRefitSentinelBf16) << "row 0 must keep the sentinel";
  EXPECT_FALSE(layer.cast_cache_.empty()) << "the converted copy must stay alive until the copy completes";

  layer.Clear();
  EXPECT_TRUE(layer.cast_cache_.empty());
}

// A segment that runs past the end of the output is skipped whole, not truncated, so no row is partially written.
// This is the same guard as the CUDA layer.
TEST_F(InputRefitKunlunTest, OutOfRangeSegmentIsSkippedWhole) {
  InputRefitLayer layer;
  InitLayer(layer);
  constexpr size_t kTokens = 3, kHidden = 8;
  std::vector<uint16_t> sentinel;
  Tensor output = MakeBf16Output(kTokens, kHidden, sentinel);

  std::vector<uint16_t> emb(2 * kHidden, RefitFloatToBf16(3.0f));
  Tensor e(MemoryLocation::LOCATION_HOST, TYPE_BF16, {2, kHidden});
  std::memcpy(e.GetPtr<void>(), emb.data(), emb.size() * sizeof(uint16_t));
  Tensor pos(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1});
  pos.GetPtr<int64_t>()[0] = 2;  // rows 2 and 3, but only 3 rows exist

  ASSERT_TRUE(layer.Forward({&e}, &pos, &output).OK());
  EXPECT_EQ(RefitDownloadBits(context_, output, kTokens * kHidden), sentinel);
}

// Each embedding needs exactly one position; a mismatch is an upstream bug and must fail loudly.
TEST_F(InputRefitKunlunTest, MismatchedEmbeddingAndPositionCountThrows) {
  InputRefitLayer layer;
  InitLayer(layer);
  std::vector<uint16_t> sentinel;
  Tensor output = MakeBf16Output(2, 8, sentinel);
  Tensor e(MemoryLocation::LOCATION_HOST, TYPE_BF16, {1, 8});
  Tensor pos(MemoryLocation::LOCATION_HOST, TYPE_INT64, {2});
  EXPECT_THROW(layer.Forward({&e}, &pos, &output), std::runtime_error);
}

// The fp32 output dtype takes the no-cast branch for fp32 embeddings.
TEST_F(InputRefitKunlunTest, Fp32OutputCopiesFp32EmbeddingWithoutCast) {
  runtime_config_.inter_data_type = TYPE_FP32;
  InputRefitLayer layer;
  InitLayer(layer);
  constexpr size_t kTokens = 2, kHidden = 4;
  std::vector<float> zeros(kTokens * kHidden, -7.0f);
  Tensor output = RefitUpload(context_, zeros.data(), TYPE_FP32, {kTokens, kHidden});

  std::vector<float> emb = {0.25f, -0.5f, 1.0f, 2.0f};
  Tensor e(MemoryLocation::LOCATION_HOST, TYPE_FP32, {1, kHidden});
  std::memcpy(e.GetPtr<void>(), emb.data(), emb.size() * sizeof(float));
  Tensor pos(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1});
  pos.GetPtr<int64_t>()[0] = 1;

  ASSERT_TRUE(layer.Forward({&e}, &pos, &output).OK());
  std::vector<float> got(kTokens * kHidden);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  Memcpy(got.data(), output.GetPtr<void>(), got.size() * sizeof(float), MEMCPY_DEVICE_TO_HOST);
  for (size_t j = 0; j < kHidden; ++j) EXPECT_EQ(got[kHidden + j], emb[j]) << "col " << j;
  EXPECT_FLOAT_EQ(got[0], -7.0f) << "row 0 must be untouched";
  EXPECT_TRUE(layer.cast_cache_.empty());
}

// The fp16 output dtype casts fp32 embeddings through the same host path, covering the third dispatch branch.
TEST_F(InputRefitKunlunTest, Fp16OutputCastsFp32Embedding) {
  runtime_config_.inter_data_type = TYPE_FP16;
  InputRefitLayer layer;
  InitLayer(layer);
  constexpr size_t kTokens = 2, kHidden = 4;
  std::vector<uint16_t> sentinel(kTokens * kHidden, kRefitSentinelBf16);
  Tensor output = RefitUpload(context_, sentinel.data(), TYPE_FP16, {kTokens, kHidden});

  std::vector<float> emb = {1.0f, -2.0f, 0.5f, -1.5f};  // exact in fp16
  Tensor e(MemoryLocation::LOCATION_HOST, TYPE_FP32, {1, kHidden});
  std::memcpy(e.GetPtr<void>(), emb.data(), emb.size() * sizeof(float));
  Tensor pos(MemoryLocation::LOCATION_HOST, TYPE_INT64, {1});
  pos.GetPtr<int64_t>()[0] = 0;

  ASSERT_TRUE(layer.Forward({&e}, &pos, &output).OK());
  const std::vector<uint16_t> got = RefitDownloadBits(context_, output, kTokens * kHidden);
  for (size_t j = 0; j < kHidden; ++j) {
    EXPECT_EQ(got[j], RefitFloatToFp16(emb[j])) << "col " << j;
  }
  EXPECT_EQ(got[kHidden], kRefitSentinelBf16) << "row 1 must keep the sentinel";
  EXPECT_FALSE(layer.cast_cache_.empty());
}

}  // namespace ksana_llm
