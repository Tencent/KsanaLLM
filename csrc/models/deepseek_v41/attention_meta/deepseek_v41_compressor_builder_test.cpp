/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "models/deepseek_v41/attention_meta/deepseek_v41_compressor_builder.h"

#include <cstdint>
#include <vector>

#ifdef ENABLE_CUDA
#  include <cuda_runtime.h>
#endif

#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "pd_v2/public/pd_v2_device_checksum.h"

namespace {

// The probe's gates are cached in function-local statics on first use, so they
// have to be in place before the first PrepareCompressorV41Host call anywhere in
// this binary -- i.e. before main(). KLLM_PD_KVCHK is the operator opt-in and
// KLLM_LOG_LEVEL=DEBUG is the second gate (the probe is a per-request D2H copy,
// so it only runs when someone is explicitly debugging).
struct ProbeEnvInit {
  ProbeEnvInit() {
    setenv("KLLM_PD_KVCHK", "1", /*overwrite=*/1);
    setenv("KLLM_LOG_LEVEL", "DEBUG", /*overwrite=*/1);
  }
};
const ProbeEnvInit kProbeEnvInit;

}  // namespace
#include "test.h"

using namespace ksana_llm;

namespace {

constexpr int kBlockTokenNum = 256;
// atb_kv_cache_base_blk_ids is indexed by the *global* FA block index, so the vector must cover every
// block the tested positions fall into. Identity ids keep the expected ratio-1 slot equal to the token
// position, which makes the assertions below readable.
const std::vector<int32_t> kBlockIds = {0, 1, 2, 3, 4, 5};

}  // namespace

// Encoder replay must not rewrite the rows of the shared prefix blocks: the store slot of every
// token below fa_cached resolves to -1 (the kernels skip the store while still publishing the
// latent and parking the ratio-2 ring state).
TEST(DeepSeekV41CompressorBuilderTest, StoreLocSkipsFaCachedRows) {
  constexpr uint32_t kFaCached = 1024;

  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 768, 1, kBlockTokenNum, kFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1023, 1, kBlockTokenNum, kFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1024, 1, kBlockTokenNum, kFaCached), 1024);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1030, 1, kBlockTokenNum, kFaCached), 1030);

  // Ratio 2 packs a pair into one row: block_ids[pos / 256] * 128 + (pos / 2) % 128.
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1023, 2, kBlockTokenNum, kFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1025, 2, kBlockTokenNum, kFaCached), 512);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1281, 2, kBlockTokenNum, kFaCached), 640);
}

// Without a replay boundary the mapping is exactly the pre-existing one.
TEST(DeepSeekV41CompressorBuilderTest, StoreLocWithoutFaCachedMatchesPlainMapping) {
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 768, 1, kBlockTokenNum, /*fa_cached=*/0), 768);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1023, 1, kBlockTokenNum, /*fa_cached=*/0), 1023);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1024, 1, kBlockTokenNum, /*fa_cached=*/0), 1024);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1025, 2, kBlockTokenNum, /*fa_cached=*/0), 512);
}

// The boundary itself is a new token: only positions strictly below fa_cached are filtered, and an odd
// boundary still filters purely by position (the caller keeps the ratio-2 pair gate).
TEST(DeepSeekV41CompressorBuilderTest, StoreLocOddFaCachedBoundary) {
  constexpr uint32_t kOddFaCached = 1023;

  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1022, 1, kBlockTokenNum, kOddFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1023, 1, kBlockTokenNum, kOddFaCached), 1023);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1024, 1, kBlockTokenNum, kOddFaCached), 1024);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1025, 2, kBlockTokenNum, kOddFaCached), 512);
}

// A cached boundary that covers the whole extend filters every row (the extend is pure replay), while a
// boundary beyond the sequence is equally harmless.
TEST(DeepSeekV41CompressorBuilderTest, StoreLocFiltersWholeExtend) {
  constexpr uint32_t kFaCached = 1280;  // == end of the tested positions

  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1024, 1, kBlockTokenNum, kFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1279, 1, kBlockTokenNum, kFaCached), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1280, 1, kBlockTokenNum, kFaCached), 1280);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 1281, 2, kBlockTokenNum, kFaCached), 640);
}

// Block boundaries and the invalid-position path.
TEST(DeepSeekV41CompressorBuilderTest, StoreLocBlockBoundariesAndInvalidPos) {
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, -1, 1, kBlockTokenNum, /*fa_cached=*/0), -1);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, -1, 1, kBlockTokenNum, /*fa_cached=*/512), -1);
  // 512 = first row of block 2 → block_ids[2] * 256 + 0.
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 512, 1, kBlockTokenNum, /*fa_cached=*/0), 512);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 512, 2, kBlockTokenNum, /*fa_cached=*/0), 256);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 255, 1, kBlockTokenNum, /*fa_cached=*/0), 255);
  EXPECT_EQ(ResolveV41StoreLoc(kBlockIds, 256, 1, kBlockTokenNum, /*fa_cached=*/0), 256);
}

// ratio 2 pools token pairs, so even positions never store regardless of the FA boundary; the odd
// positions follow the replay filter. The C2 host payload is built through this helper.
TEST(DeepSeekV41CompressorBuilderTest, C2StoreLocPairGateAndReplayFilter) {
  // Even positions are always -1, both outside and inside the FA boundary.
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 0, kBlockTokenNum, /*fa_cached=*/0), -1);
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 1024, kBlockTokenNum, /*fa_cached=*/0), -1);
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 1024, kBlockTokenNum, /*fa_cached=*/512), -1);

  // Odd positions follow ResolveV41StoreLoc: filtered below the boundary, mapped above it.
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 511, kBlockTokenNum, /*fa_cached=*/512), -1);
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 513, kBlockTokenNum, /*fa_cached=*/512), 513 / 2);
  EXPECT_EQ(ResolveV41C2StoreLoc(kBlockIds, 1025, kBlockTokenNum, /*fa_cached=*/0), 1025 / 2);

  // Whole-extend sweep: every even position stays -1; odd positions are filtered exactly below fa_cached.
  for (int pos = 0; pos < 2048; ++pos) {
    const int32_t loc = ResolveV41C2StoreLoc(kBlockIds, pos, kBlockTokenNum, /*fa_cached=*/128);
    if ((pos & 1) == 0) {
      EXPECT_EQ(loc, -1) << "even position " << pos << " must never store";
    } else {
      EXPECT_EQ(loc < 0, pos < 128) << "odd position " << pos << " replay filter mismatch";
    }
  }
}

class DeepSeekV41CompressorRoutingTest : public testing::TestWithParam<uint32_t> {
 protected:
  void SetUp() override {
    RuntimeConfig runtime;
    runtime.max_batch_size = 8;
    slots_.Init(runtime);
    shared_.slot_resource_ = &slots_;
    shared_.c2_layer_num_on_node = 1;
    shared_.block_token_num = kBlockTokenNum;
  }

  ForwardRequest Request(int64_t id, uint32_t group, size_t length, size_t cached = 0) {
    ForwardRequest request;
    request.req_id = id;
    request.attn_dp_group_id = group;
    request.forwarding_tokens = std::make_shared<std::vector<int>>(length, 233);
    request.kv_cached_token_num = cached;
    // The remote-KV contract forces kPage independently of the global decode threshold.
    request.kv_from_remote = cached > 0;
    request.atb_kv_cache_base_blk_ids = {2};
    slots_.Alloc(id);
    return request;
  }

  CompressorSlotResource slots_;
  CompressorV41SharedAttentionMeta shared_;
  CompressorV41AttentionMeta flash_;
  CompressorV41AttentionMeta paged_;
};

TEST_P(DeepSeekV41CompressorRoutingTest, AddCardSharesPrefillAndKeepsDecodeLocal) {
  const uint32_t group = GetParam() - 1;
  std::vector<ForwardRequest> requests{Request(1, 0, 6),    Request(2, 1, 4),        Request(3, group, 9, 6),
                                       Request(4, 0, 9, 6), Request(5, group, 8, 7), Request(6, 0, 8, 7)};
  PrepareCompressorV41Host(requests, group, shared_, flash_, &paged_, /*global_prefill=*/true);
  ASSERT_EQ(flash_.dp_reqs.size(), 3u);
  EXPECT_EQ(flash_.dp_tokens, 13u);
  EXPECT_EQ(flash_.positions_host, (std::vector<int>{0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 6, 7, 8}));
  EXPECT_EQ(flash_.c2_out_loc_host, (std::vector<int>{-1, 256, -1, 257, -1, 258, -1, 256, -1, 257, -1, 259, -1}));
  EXPECT_EQ(flash_.c1_out_loc_host,
            (std::vector<int>{512, 513, 514, 515, 516, 517, 512, 513, 514, 515, 518, 519, 520}));
  ASSERT_EQ(paged_.dp_reqs.size(), 1u);
  EXPECT_EQ(paged_.dp_reqs[0]->req_id, 5);
  EXPECT_EQ(paged_.positions_host, (std::vector<int>{7}));
  EXPECT_EQ(paged_.indices_host, (std::vector<int>{slots_.Get(5)}));
  EXPECT_EQ(paged_.c1_out_loc_host, (std::vector<int>{519}));
  EXPECT_EQ(paged_.c2_out_loc_host, (std::vector<int>{259}));
}

TEST_P(DeepSeekV41CompressorRoutingTest, OrdinaryDpKeepsPrefillLocal) {
  const uint32_t group = GetParam() - 1;
  std::vector<ForwardRequest> requests{Request(1, 0, 6), Request(2, group, 4), Request(3, 0, 8, 7)};
  PrepareCompressorV41Host(requests, group, shared_, flash_, &paged_);
  ASSERT_EQ(flash_.dp_reqs.size(), 1u);
  EXPECT_EQ(flash_.dp_reqs[0]->req_id, 2);
  EXPECT_EQ(flash_.positions_host, (std::vector<int>{0, 1, 2, 3}));
  EXPECT_EQ(flash_.indices_host, std::vector<int>(4, slots_.Get(2)));
  EXPECT_EQ(flash_.c1_out_loc_host, (std::vector<int>{512, 513, 514, 515}));
  EXPECT_EQ(flash_.c2_out_loc_host, (std::vector<int>{-1, 256, -1, 257}));
  EXPECT_TRUE(paged_.dp_reqs.empty());
}

INSTANTIATE_TEST_SUITE_P(AddCardGroups, DeepSeekV41CompressorRoutingTest, testing::Values(2u, 4u, 8u));

// The probe is the only thing that can tell "Prefill shipped a slot that was
// never written" (the C2 double-registration bug) from "Prefill shipped real
// bytes". With KLLM_PD_KVCHK=1 and DEBUG on, a paged (pd_v2 decode) request must
// drive it over a live ring, and the scan must not disturb the ring -- it is a
// read-only diagnostic on the serving path.
class DeepSeekV41CompressorProbeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // The ring below is a real device allocation, so this fixture needs a *visible*
    // GPU: on a CUDA build running on a card-less runner (CI CPU queue,
    // CUDA_VISIBLE_DEVICES="") cudaMalloc would fail and report an environment gap
    // as a code defect. Only the absence of a device is skipped -- once one is
    // visible, a later failure (cudaMalloc included) is genuine and must still FAIL.
#ifdef ENABLE_CUDA
    int device_count = 0;
    const cudaError_t cuda_status = cudaGetDeviceCount(&device_count);
    if (cuda_status != cudaSuccess || device_count == 0) {
      GTEST_SKIP() << "no CUDA device available; device_count=" << device_count
                   << ", CUDA status=" << cudaGetErrorString(cuda_status);
    }
#endif
    RuntimeConfig runtime;
    runtime.max_batch_size = 8;
    slots_.Init(runtime);
    shared_.slot_resource_ = &slots_;
    shared_.c2_layer_num_on_node = 1;
    shared_.block_token_num = kBlockTokenNum;
    // [slot_pool_capacity, ring_size, row_bytes]. slot_pool_capacity must match
    // CompressorSlotResource's pool (max_batch_size), or the probe strides past
    // the allocation for a high slot id -- the same class of bug it exists to find.
    shared_.state_ring_buffer = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {8, 2, 8});
  }

  CompressorSlotResource slots_;
  CompressorV41SharedAttentionMeta shared_;
  CompressorV41AttentionMeta flash_;
  CompressorV41AttentionMeta paged_;
};

TEST_F(DeepSeekV41CompressorProbeTest, PagedRequestDrivesProbeOverLiveRing) {
  ASSERT_TRUE(pd_v2::PdKvChecksumEnabled()) << "KLLM_PD_KVCHK must be set before the first probe call";
  ASSERT_FALSE(shared_.state_ring_buffer.shape.empty());

  ForwardRequest request;
  request.req_id = 11;
  request.attn_dp_group_id = 0;
  request.forwarding_tokens = std::make_shared<std::vector<int>>(3, 233);
  request.kv_cached_token_num = 2;  // forces kPage through the remote-KV contract
  request.kv_from_remote = true;
  request.atb_kv_cache_base_blk_ids = {2};
  slots_.Alloc(11);
  std::vector<ForwardRequest> requests{request};

  PrepareCompressorV41Host(requests, 0, shared_, flash_, &paged_);
  ASSERT_EQ(paged_.dp_reqs.size(), 1u);

  // The probe is read-only: whatever the ring held before, it still holds after.
  const size_t slot = static_cast<size_t>(slots_.Get(11));
  const size_t stride = shared_.state_ring_buffer.GetTotalBytes() / shared_.state_ring_buffer.shape[0];
  size_t nz = 1;
  size_t first = 0;
  // ring is [8 slots, 2 ring rows, 8 B] = 128 B total, so one slot is 16 B.
  ASSERT_EQ(stride, 16u);
  ASSERT_NE(shared_.state_ring_buffer.GetPtr<uint8_t>(), nullptr) << "ring must be device-allocated";
  const uint8_t* slot_ptr = shared_.state_ring_buffer.GetPtr<uint8_t>() + slot * stride;
#ifdef ENABLE_CUDA
  ASSERT_TRUE(pd_v2::DeviceScanNonZero(slot_ptr, stride, &nz, &first))
      << "ring_ptr=" << static_cast<const void*>(slot_ptr) << " stride=" << stride
      << " slot=" << slot << " total=" << shared_.state_ring_buffer.GetTotalBytes();
  EXPECT_EQ(nz, 0u) << "probe must not write into the ring it inspects";
#else
  // Non-CUDA backends have no device buffer to scan: DeviceScanNonZero's stub
  // reports failure rather than fabricating "zero non-zero bytes". This target
  // is registered on every backend, so the assertion must branch, not assume
  // the CUDA path.
  EXPECT_FALSE(pd_v2::DeviceScanNonZero(slot_ptr, stride, &nz, &first));
#endif
}
