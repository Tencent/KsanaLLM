/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "pd_v2/decode/pd_v2_decode_topology_sync.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "pd_v2/wire/prefill_request_wire.h"

namespace ksana_llm {
namespace pd_v2 {

namespace {

// Append one length-prefixed serialized stage (mirrors the master's aggregation
// wire format: uint32 length + msgpack DecodeTopology).
void AppendStage(std::string* buf, const DecodeStagePlacementLite& st, uint64_t element_size) {
  DecodeTopologyLite lite;
  lite.element_size = element_size;
  lite.stages.push_back(st);
  std::vector<uint8_t> bytes;
  SerializeMsg(DecodeTopology::FromLite(lite), &bytes);
  uint32_t n = static_cast<uint32_t>(bytes.size());
  buf->append(reinterpret_cast<const char*>(&n), sizeof(n));
  buf->append(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

void AppendStageSegment(std::string* buf, uint32_t stage_idx, uint32_t layer_lo, uint32_t layer_hi,
                        const std::string& addr, uint64_t element_size) {
  DecodeStagePlacementLite st;
  st.stage_idx = stage_idx;
  st.layer_lo = layer_lo;
  st.layer_hi = layer_hi;
  st.inference_addr = addr;
  AppendStage(buf, st, element_size);
}

// A stage that is internally consistent by construction: node_layer_num and
// block_size both follow from [layer_lo, layer_hi]. Tests then break exactly one
// field to pin exactly one diagnostic.
DecodeStagePlacementLite ConsistentStage(uint32_t stage_idx, uint32_t layer_lo, uint32_t layer_hi,
                                         const std::string& addr, uint64_t element_size) {
  DecodeStagePlacementLite st;
  st.stage_idx = stage_idx;
  st.layer_lo = layer_lo;
  st.layer_hi = layer_hi;
  st.node_layer_num = layer_hi - layer_lo + 1;
  st.inference_addr = addr;
  st.block_size = element_size * st.node_layer_num;
  st.kv_pool_base_va = {0x1000 + static_cast<uint64_t>(stage_idx) * 0x1000};
  return st;
}

// Append a 0-length entry: a missing rank in the all-gather blob.
void AppendEmptySegment(std::string* buf) {
  uint32_t n = 0;
  buf->append(reinterpret_cast<const char*>(&n), sizeof(n));
}

}  // namespace

TEST(SynchronizeDecodeTopology, WorldSizeOneReturnsLocalStageWithoutCoordinator) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 2;
  in.element_size = 128;
  in.world_size = 1;
  in.node_rank = 0;
  in.local.stage_idx = 0;
  in.local.layer_lo = 0;
  in.local.layer_hi = 7;
  in.local.nextn_lo = 1;
  in.local.nextn_hi = 0;
  in.local.node_layer_num = 8;
  in.local.inference_addr = "decode0";
  in.local.block_size = 1024;
  in.local.kv_pool_base_va = {0x1000, 0x2000};

  DecodeTopologyLite out;
  Status s = SynchronizeDecodeTopology(in, /*coordinator=*/nullptr, &out);
  ASSERT_TRUE(s.OK());
  EXPECT_EQ(out.attn_tp_decode, 2u);
  EXPECT_EQ(out.element_size, 128u);
  ASSERT_EQ(out.stages.size(), 1u);
  EXPECT_EQ(out.stages[0].inference_addr, "decode0");
  EXPECT_EQ(out.stages[0].layer_hi, 7u);
  EXPECT_EQ(out.stages[0].kv_pool_base_va, (std::vector<uint64_t>{0x1000, 0x2000}));
}

TEST(SynchronizeDecodeTopology, NullCoordinatorShortCircuitsEvenIfWorldSizeGreaterThanOne) {
  DecodeTopologySyncInput in;
  in.world_size = 3;
  in.node_rank = 1;
  in.local.stage_idx = 0;
  in.local.inference_addr = "decode-worker";

  DecodeTopologyLite out;
  Status s = SynchronizeDecodeTopology(in, /*coordinator=*/nullptr, &out);
  ASSERT_TRUE(s.OK());
  ASSERT_EQ(out.stages.size(), 1u);
  EXPECT_EQ(out.stages[0].stage_idx, 1u);
  EXPECT_EQ(out.stages[0].inference_addr, "decode-worker");
}

// The single-stage shortcut (PP=1, or no coordinator) must fail closed on a stage
// that is internally inconsistent, like the all-gather path does.
TEST(SynchronizeDecodeTopology, WorldSizeOneRejectsLayerOffsetsTotalMismatch) {
  DecodeTopologySyncInput in;
  in.world_size = 1;
  in.local = ConsistentStage(0, 0, 1, "decode0", /*element_size=*/0);
  in.local.block_size = 300;
  in.local.layer_offsets = {0, 100, 200};  // back() != block_size

  DecodeTopologyLite out;
  Status s = SynchronizeDecodeTopology(in, /*coordinator=*/nullptr, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("layer_offsets total"), std::string::npos) << s.GetMessage();
  EXPECT_TRUE(out.stages.empty());
}

TEST(SynchronizeDecodeTopology, WorldSizeOneRejectsStrideMismatch) {
  DecodeTopologySyncInput in;
  in.world_size = 1;
  in.element_size = 128;
  in.local = ConsistentStage(0, 0, 7, "decode0", /*element_size=*/128);
  in.local.block_size = 128 * 6;  // implies 6 layers per block, stage owns 8

  DecodeTopologyLite out;
  EXPECT_FALSE(SynchronizeDecodeTopology(in, /*coordinator=*/nullptr, &out).OK());
  EXPECT_TRUE(out.stages.empty());
}

// Cross-stage tiling is not judged from one stage: a partial layer range held by a
// null-coordinator node is still accepted when the stage itself is consistent.
TEST(SynchronizeDecodeTopology, NullCoordinatorAcceptsConsistentPartialStage) {
  DecodeTopologySyncInput in;
  in.world_size = 2;
  in.node_rank = 1;
  in.element_size = 64;
  in.local = ConsistentStage(1, 4, 7, "decode-worker", /*element_size=*/64);

  DecodeTopologyLite out;
  ASSERT_TRUE(SynchronizeDecodeTopology(in, /*coordinator=*/nullptr, &out).OK());
  ASSERT_EQ(out.stages.size(), 1u);
  EXPECT_EQ(out.stages[0].layer_lo, 4u);
}

TEST(SynchronizeDecodeTopology, NullOutputIsRejected) {
  DecodeTopologySyncInput in;
  EXPECT_EQ(SynchronizeDecodeTopology(in, nullptr, nullptr).GetCode(), RET_INVALID_ARGUMENT);
}

TEST(SynchronizeDecodeTopology, ZeroAttentionTpDefaultsToOne) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 0;

  DecodeTopologyLite out;
  ASSERT_TRUE(SynchronizeDecodeTopology(in, nullptr, &out).OK());
  EXPECT_EQ(out.attn_tp_decode, 1u);
}

TEST(ParseAggregatedDecodeTopology, NullOutputIsRejected) {
  DecodeTopologySyncInput in;
  EXPECT_EQ(ParseAggregatedDecodeTopology({}, in, nullptr).GetCode(), RET_INVALID_ARGUMENT);
}

TEST(ParseAggregatedDecodeTopology, TruncatedSegmentIsIncomplete) {
  DecodeTopologySyncInput in;
  in.world_size = 2;

  std::string aggregated;
  const uint32_t claimed_size = 16;
  aggregated.append(reinterpret_cast<const char*>(&claimed_size), sizeof(claimed_size));
  aggregated.append("short");

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("incomplete stage count"), std::string::npos);
}

TEST(ParseAggregatedDecodeTopology, MalformedSerializedStageIsRejected) {
  DecodeTopologySyncInput in;

  std::string aggregated;
  const std::string malformed = "not-msgpack";
  const uint32_t size = static_cast<uint32_t>(malformed.size());
  aggregated.append(reinterpret_cast<const char*>(&size), sizeof(size));
  aggregated.append(malformed);

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("deserialize failed"), std::string::npos);
}

TEST(ParseAggregatedDecodeTopology, ElementSizeMismatchIsRejected) {
  DecodeTopologySyncInput in;
  in.element_size = 64;
  in.world_size = 1;

  std::string aggregated;
  AppendStage(&aggregated, ConsistentStage(0, 0, 26, "decode0", 128), 128);

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("element_size mismatch"), std::string::npos);
}

TEST(ParseAggregatedDecodeTopology, EmptySegmentIsHardError) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 2;
  in.element_size = 128;
  in.world_size = 3;

  std::string aggregated;
  AppendStageSegment(&aggregated, /*stage_idx=*/0, /*layer_lo=*/0, /*layer_hi=*/13, "decode0", 128);
  AppendEmptySegment(&aggregated);
  AppendStageSegment(&aggregated, /*stage_idx=*/2, /*layer_lo=*/14, /*layer_hi=*/26, "decode2", 128);

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
}

TEST(ParseAggregatedDecodeTopology, IncompleteStageCountIsHardError) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = 64;
  in.world_size = 3;

  std::string aggregated;
  AppendStageSegment(&aggregated, 0, 0, 13, "decode-lo", 64);
  AppendStageSegment(&aggregated, 1, 14, 26, "decode-hi", 64);

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
}

TEST(ParseAggregatedDecodeTopology, AllPresentSegmentsParsedInLayerOrder) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = 64;
  in.world_size = 2;

  std::string aggregated;
  // Out-of-order on the wire; consumer must sort by layer_lo.
  AppendStageSegment(&aggregated, 1, 14, 26, "decode-hi", 64);
  AppendStageSegment(&aggregated, 0, 0, 13, "decode-lo", 64);

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  ASSERT_TRUE(s.OK()) << s.GetMessage();
  ASSERT_EQ(out.stages.size(), 2u);
  EXPECT_EQ(out.stages[0].inference_addr, "decode-lo");
  EXPECT_EQ(out.stages[1].inference_addr, "decode-hi");
}

// Stages tile [0, 26] with no interior hole, but the model has 28 layers: layer 27
// is owned by nobody, so Prefill would never write it. Must fail closed.
TEST(ParseAggregatedDecodeTopology, TruncatedTailLayerRangeIsRejected) {
  DecodeTopologySyncInput in;
  in.element_size = 64;
  in.world_size = 2;
  in.num_layer = 28;

  std::string aggregated;
  AppendStageSegment(&aggregated, 0, 0, 13, "decode-lo", 64);
  AppendStageSegment(&aggregated, 1, 14, 26, "decode-hi", 64);

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("stop at layer 26"), std::string::npos) << s.GetMessage();
  EXPECT_TRUE(out.stages.empty());

  in.num_layer = 27;
  EXPECT_TRUE(ParseAggregatedDecodeTopology(aggregated, in, &out).OK());
}

// ---- L0: stage placement structural validation -----------------------------
// The addressing formula the Prefill dispatcher uses is
//   target = base_va[tp] + block_id * stage.block_size
//            + (global_layer - stage.layer_lo) * element_size
// Each case below breaks exactly ONE input of that formula and asserts the
// topology is rejected at parse time, because a served-but-inconsistent topology
// corrupts KV silently (no crash, no log, just a wrong output).

constexpr uint64_t kL0Elem = 64;

TEST(DecodeTopologyPlacement, ConsistentThreeStageSplitIsAccepted) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = kL0Elem;
  in.world_size = 3;

  std::string aggregated;
  AppendStage(&aggregated, ConsistentStage(0, 0, 8, "d0", kL0Elem), kL0Elem);
  AppendStage(&aggregated, ConsistentStage(1, 9, 17, "d1", kL0Elem), kL0Elem);
  AppendStage(&aggregated, ConsistentStage(2, 18, 26, "d2", kL0Elem), kL0Elem);

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  ASSERT_TRUE(s.OK()) << s.GetMessage();
  ASSERT_EQ(out.stages.size(), 3u);
  for (const auto& st : out.stages) {
    EXPECT_EQ(st.block_size, kL0Elem * st.node_layer_num);
  }
}

// Uneven splits are legal (27 layers over 4 stages); only holes/overlaps aren't.
TEST(DecodeTopologyPlacement, UnevenButGaplessSplitIsAccepted) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = kL0Elem;
  in.world_size = 4;

  std::string aggregated;
  AppendStage(&aggregated, ConsistentStage(0, 0, 6, "d0", kL0Elem), kL0Elem);
  AppendStage(&aggregated, ConsistentStage(1, 7, 13, "d1", kL0Elem), kL0Elem);
  AppendStage(&aggregated, ConsistentStage(2, 14, 20, "d2", kL0Elem), kL0Elem);
  AppendStage(&aggregated, ConsistentStage(3, 21, 26, "d3", kL0Elem), kL0Elem);

  DecodeTopologyLite out;
  EXPECT_TRUE(ParseAggregatedDecodeTopology(aggregated, in, &out).OK());
}

// block_size carries the per-block stride. If it is the WHOLE-model block size
// on a PP stage that only owns a slice, block 0 lands correctly and every later
// block is written far past its slot.
TEST(DecodeTopologyPlacement, WholeModelBlockSizeOnAPpStageIsHardError) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = kL0Elem;
  in.world_size = 2;

  std::string aggregated;
  DecodeStagePlacementLite bad = ConsistentStage(0, 0, 13, "d0", kL0Elem);
  bad.block_size = kL0Elem * 27;  // whole model, not this stage's 14 layers
  AppendStage(&aggregated, bad, kL0Elem);
  AppendStage(&aggregated, ConsistentStage(1, 14, 26, "d1", kL0Elem), kL0Elem);

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("block_size implies"), std::string::npos) << s.GetMessage();
}

TEST(DecodeTopologyPlacement, BlockSizeNotMultipleOfElementSizeIsHardError) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = kL0Elem;
  in.world_size = 1;

  std::string aggregated;
  DecodeStagePlacementLite bad = ConsistentStage(0, 0, 26, "d0", kL0Elem);
  bad.block_size = kL0Elem * 27 + 8;
  AppendStage(&aggregated, bad, kL0Elem);

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("not a multiple"), std::string::npos) << s.GetMessage();
}

TEST(DecodeTopologyPlacement, NodeLayerNumDisagreeingWithOwnRangeIsHardError) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = kL0Elem;
  in.world_size = 2;

  std::string aggregated;
  DecodeStagePlacementLite bad = ConsistentStage(0, 0, 13, "d0", kL0Elem);
  bad.node_layer_num = 27;  // pre-PP-sync whole-model value leaked through
  AppendStage(&aggregated, bad, kL0Elem);
  AppendStage(&aggregated, ConsistentStage(1, 14, 26, "d1", kL0Elem), kL0Elem);

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("node_layer_num disagrees"), std::string::npos) << s.GetMessage();
}

// The signature of "big output diff with no error anywhere": layer 13 belongs to
// nobody, so Prefill never writes it and Decode attends over stale KV.
TEST(DecodeTopologyPlacement, HoleBetweenStagesIsHardError) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = kL0Elem;
  in.world_size = 2;

  std::string aggregated;
  AppendStage(&aggregated, ConsistentStage(0, 0, 12, "d0", kL0Elem), kL0Elem);
  AppendStage(&aggregated, ConsistentStage(1, 14, 26, "d1", kL0Elem), kL0Elem);  // 13 missing

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("hole"), std::string::npos) << s.GetMessage();
}

TEST(DecodeTopologyPlacement, OverlappingStagesAreHardError) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = kL0Elem;
  in.world_size = 2;

  std::string aggregated;
  AppendStage(&aggregated, ConsistentStage(0, 0, 13, "d0", kL0Elem), kL0Elem);
  AppendStage(&aggregated, ConsistentStage(1, 13, 26, "d1", kL0Elem), kL0Elem);  // 13 twice

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("same layer"), std::string::npos) << s.GetMessage();
}

// Every stage shifted by one (an off-by-one in the PP split) leaves layer 0
// unowned even though the ranges themselves are gapless.
TEST(DecodeTopologyPlacement, LowestStageNotStartingAtLayerZeroIsHardError) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = kL0Elem;
  in.world_size = 2;

  std::string aggregated;
  AppendStage(&aggregated, ConsistentStage(0, 1, 13, "d0", kL0Elem), kL0Elem);
  AppendStage(&aggregated, ConsistentStage(1, 14, 26, "d1", kL0Elem), kL0Elem);

  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("layer 0"), std::string::npos) << s.GetMessage();
}

// MTP/nextn: the last stage owns main [14,26] plus global nextn layer 27, so its
// node_layer_num and block_size must both count 14 layers, not 13.
TEST(DecodeTopologyPlacement, NextnLayerCountsTowardStageStride) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = kL0Elem;
  in.world_size = 2;

  DecodeStagePlacementLite tail = ConsistentStage(1, 14, 26, "d1", kL0Elem);
  tail.nextn_lo = 27;
  tail.nextn_hi = 27;
  tail.node_layer_num = 14;
  tail.block_size = kL0Elem * 14;

  std::string ok_blob;
  AppendStage(&ok_blob, ConsistentStage(0, 0, 13, "d0", kL0Elem), kL0Elem);
  AppendStage(&ok_blob, tail, kL0Elem);
  DecodeTopologyLite out;
  EXPECT_TRUE(ParseAggregatedDecodeTopology(ok_blob, in, &out).OK());

  // Same stage, stride still sized for the main range only → rejected.
  DecodeStagePlacementLite bad = tail;
  bad.node_layer_num = 13;
  bad.block_size = kL0Elem * 13;
  std::string bad_blob;
  AppendStage(&bad_blob, ConsistentStage(0, 0, 13, "d0", kL0Elem), kL0Elem);
  AppendStage(&bad_blob, bad, kL0Elem);
  EXPECT_FALSE(ParseAggregatedDecodeTopology(bad_blob, in, &out).OK());
}

TEST(DecodeTopologyPlacement, StageClaimingALayerAsBothMainAndNextnIsHardError) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = kL0Elem;
  in.world_size = 1;

  DecodeStagePlacementLite bad = ConsistentStage(0, 0, 26, "d0", kL0Elem);
  bad.nextn_lo = 26;
  bad.nextn_hi = 26;
  bad.node_layer_num = 28;
  bad.block_size = kL0Elem * 28;

  std::string aggregated;
  AppendStage(&aggregated, bad, kL0Elem);
  DecodeTopologyLite out;
  Status s = ParseAggregatedDecodeTopology(aggregated, in, &out);
  EXPECT_FALSE(s.OK());
  EXPECT_NE(s.GetMessage().find("main and nextn"), std::string::npos) << s.GetMessage();
}

// A sender that omits block_size / node_layer_num (pre-PP build) must still be
// accepted: every check is gated on its inputs being set.
TEST(DecodeTopologyPlacement, LegacySenderWithoutStrideFieldsStillParses) {
  DecodeTopologySyncInput in;
  in.attn_tp_decode = 1;
  in.element_size = kL0Elem;
  in.world_size = 2;

  std::string aggregated;
  AppendStageSegment(&aggregated, 0, 0, 13, "d0", kL0Elem);
  AppendStageSegment(&aggregated, 1, 14, 26, "d1", kL0Elem);

  DecodeTopologyLite out;
  EXPECT_TRUE(ParseAggregatedDecodeTopology(aggregated, in, &out).OK());
}

}  // namespace pd_v2
}  // namespace ksana_llm
