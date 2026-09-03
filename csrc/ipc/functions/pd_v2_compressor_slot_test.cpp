/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/pd_v2_compressor_slot.h"

#include <gtest/gtest.h>

#include <vector>

namespace ksana_llm {

// Request round-trips op + req_id through the flat POD codec.
TEST(PdV2CompressorSlotTest, RequestRoundTrip) {
  PdV2CompressorSlotRequest req;
  req.op = 1;
  req.req_id = 0xDEADBEEF;

  std::vector<uint8_t> buf(256);
  size_t bytes = 0;
  ASSERT_TRUE(req.Serialize(buf.data(), &bytes).OK());

  PdV2CompressorSlotRequest out;
  ASSERT_TRUE(out.Deserialize(buf.data()).OK());
  EXPECT_EQ(out.op, 1u);
  EXPECT_EQ(out.req_id, 0xDEADBEEFull);
}

// Response round-trips finished + slot_id.
TEST(PdV2CompressorSlotTest, ResponseRoundTrip) {
  PdV2CompressorSlotResponse rsp;
  rsp.finished = true;
  rsp.slot_id = 42;

  std::vector<uint8_t> buf(256);
  size_t bytes = 0;
  ASSERT_TRUE(rsp.Serialize(buf.data(), &bytes).OK());

  PdV2CompressorSlotResponse out;
  ASSERT_TRUE(out.Deserialize(buf.data()).OK());
  EXPECT_TRUE(out.finished);
  EXPECT_EQ(out.slot_id, 42);
}

// Callable dispatches reserve (op=0) → bound fn returns a slot id; release
// (op=1) → bound fn returns ok with slot_id unchanged. Unbound fn → finished=false.
TEST(PdV2CompressorSlotTest, CallableDispatch) {
  PdV2CompressorSlotCallable callable;

  // Unbound: finished=false, slot=-1.
  {
    PdV2CompressorSlotRequest req;
    req.op = 0;
    req.req_id = 1;
    PdV2CompressorSlotResponse rsp;
    ASSERT_TRUE(callable.Call(&req, &rsp, nullptr).OK());
    EXPECT_FALSE(rsp.finished);
    EXPECT_EQ(rsp.slot_id, -1);
  }

  // Bound reserve returns slot 9; release returns ok with -1.
  callable.SetSlotFn([](uint32_t op, uint64_t /*req_id*/, int64_t* out_slot) -> bool {
    if (op == 0) {
      if (out_slot) *out_slot = 9;
    } else {
      if (out_slot) *out_slot = -1;
    }
    return true;
  });
  {
    PdV2CompressorSlotRequest req;
    req.op = 0;
    req.req_id = 1;
    PdV2CompressorSlotResponse rsp;
    ASSERT_TRUE(callable.Call(&req, &rsp, nullptr).OK());
    EXPECT_TRUE(rsp.finished);
    EXPECT_EQ(rsp.slot_id, 9);
  }
  {
    PdV2CompressorSlotRequest req;
    req.op = 1;
    req.req_id = 1;
    PdV2CompressorSlotResponse rsp;
    ASSERT_TRUE(callable.Call(&req, &rsp, nullptr).OK());
    EXPECT_TRUE(rsp.finished);
    EXPECT_EQ(rsp.slot_id, -1);
  }
}

}  // namespace ksana_llm
