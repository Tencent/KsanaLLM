/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Coverage test for DeepSeekV41AttentionMetaCreator::WireInflightResources
// (deepseek_v41_attention_meta_creator.cpp): the C2-state ring publication.
//
// The ring is host-backed here so no CUDA context is needed; what is checked is
// the registration contract pd_v2 depends on:
//   - an allocated ring is published through the c4 state pool slot, with
//     slot_stride_bytes == total_bytes / slot_pool_capacity (a whole slot);
//   - a node with no ratio-2 layer registers nothing and does not fail;
//   - a node WITH ratio-2 layers but no ring fails loudly instead of leaving
//     pd_v2 to ship no C2 state (the failure mode the KLLM_CHECK guards).
#include <gtest/gtest.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "executor/inflight_resource.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta_creator.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/deepseek_v41/deepseek_v41_config.h"
#include "utils/ret_code.h"
#include "pd_v2/public/pd_v2_connector.h"

namespace ksana_llm {
namespace {

// Records what WireInflightResources hands to the executor connector.
struct RecordingConnector : public pd_v2::PdV2ConnectorInterface {
  Status Initialize(const pd_v2::PdV2ConnectorConfig&) override { return Status(); }
  Status Shutdown() override { return Status(); }
  Status RegisterKvPool(void*, size_t, size_t, size_t, size_t) override { return Status(); }
  Status GetKvBufferVa(int, uint64_t*, uint64_t*) override { return Status(); }
  bool CanAccept(uint64_t, uint32_t) override { return true; }
  Status SubmitPrefillRequest(uint64_t, const std::vector<int>&, const std::vector<int>&,
                              const pd_v2::SamplingConfigWire&, const pd_v2::DecodeTopologyLite&,
                              pd_v2::PdRequestCompleteCb, void*) override {
    return Status();
  }
  Status Release(uint64_t) override { return Status(); }
  void RegisterIncomingHook(pd_v2::PdIncomingReqCb, void*) override {}
  Status SendPrefillComplete(const std::string&, uint64_t, pd_v2::PdCompleteStatus, const std::vector<int>&,
                             const pd_v2::PeerHealth&, const pd_v2::PdPrefillMetrics&) override {
    return Status();
  }
  Status RegisterC128StatePool(void*, size_t, size_t, size_t) override { return Status(); }
  Status RegisterC4IndexerStatePool(void*, size_t, size_t, size_t) override { return Status(); }

  Status RegisterC4StatePool(void* base, size_t total_bytes, size_t slot_stride_bytes, size_t slot_num) override {
    ++c4_registers;
    last_base = base;
    last_total_bytes = total_bytes;
    last_slot_stride_bytes = slot_stride_bytes;
    last_slot_num = slot_num;
    return Status();
  }

  int c4_registers = 0;
  void* last_base = nullptr;
  size_t last_total_bytes = 0;
  size_t last_slot_stride_bytes = 0;
  size_t last_slot_num = 0;
};

class DeepSeekV41AttentionMetaCreatorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    model_config_.num_layer = 1;
    model_config_.head_num = 16;
    model_config_.hidden_units = 128;
    model_config_.mla = &model_config_.mla_config;
    model_config_.dsv4_attn = &model_config_.dsv4_attn_config;
    model_config_.dsv41_attn = &model_config_.dsv41_attn_config;

    runtime_config_.max_batch_size = 8;
    runtime_config_.max_step_token_num = 256;
    runtime_config_.max_seq_len = 4096;

    config_ = std::make_unique<AttentionMetaCreator::Config>(AttentionMetaCreator::Config{
        .model_config = model_config_,
        .runtime_config = runtime_config_,
        .layer_num_on_node = 1,
        .max_table_block_num = 1024,
        .max_token_num = 1024,
        .decode_token_num_threshold = 64,
        .enable_blocked_multi_token_forwarding_kv = false,
        .rank = 0,
    });
    creator_ = std::make_unique<DeepSeekV41AttentionMetaCreator>(*config_);
  }

  void TearDown() override { pd_v2::SetLocalExecutorPdV2Connector(nullptr); }

  // A manager holding a compressor_slot resource sized for this runtime config.
  InflightResourceManager MakeManager(std::shared_ptr<CompressorSlotResource>* out = nullptr) {
    RuntimeConfig rc;
    rc.max_batch_size = runtime_config_.max_batch_size;
    rc.max_pp_batch_num = 1;
    auto slot_res = std::make_shared<CompressorSlotResource>();
    slot_res->Init(rc);
    if (out != nullptr) {
      *out = slot_res;
    }
    InflightResourceManager mgr;
    mgr.RegisterResource("compressor_slot", slot_res);
    return mgr;
  }

  DeepSeekV41Config model_config_;
  RuntimeConfig runtime_config_;
  std::unique_ptr<AttentionMetaCreator::Config> config_;
  std::unique_ptr<DeepSeekV41AttentionMetaCreator> creator_;
};

TEST_F(DeepSeekV41AttentionMetaCreatorTest, NullArgsNoOp) {
  creator_->WireInflightResources(nullptr, nullptr);
  InflightResourceManager mgr;
  creator_->WireInflightResources(&mgr, nullptr);
  DeepSeekV41SharedAttentionMeta meta;
  creator_->WireInflightResources(nullptr, &meta);
  EXPECT_EQ(meta.compressor_v41.slot_resource_, nullptr);
}

// No published connector: no registration, and the slot resource is still wired.
TEST_F(DeepSeekV41AttentionMetaCreatorTest, NoConnectorSkipsRegistration) {
  pd_v2::SetLocalExecutorPdV2Connector(nullptr);
  InflightResourceManager mgr = MakeManager();
  DeepSeekV41SharedAttentionMeta meta;
  creator_->WireInflightResources(&mgr, &meta);
  EXPECT_NE(meta.compressor_v41.slot_resource_, nullptr);
  EXPECT_TRUE(meta.compressor_v41.state_ring_buffer.shape.empty());
}

// An allocated ring is published as a whole-slot-addressed c4 state pool.
TEST_F(DeepSeekV41AttentionMetaCreatorTest, AllocatedRingIsRegisteredAsC4StatePool) {
  struct RecordingConnector conn_local;
  pd_v2::SetLocalExecutorPdV2Connector(&conn_local);

  InflightResourceManager mgr = MakeManager();
  DeepSeekV41SharedAttentionMeta meta;
  // [slot_pool_capacity=8, c2_slot_num=2, block_cache_size=16] bytes -> 256 B total,
  // 32 B per slot.
  meta.compressor_v41.c2_layer_num_on_node = 3;  // as Init sets it when ratio-2 layers exist
  meta.compressor_v41.state_ring_buffer = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT8, {8, 2, 16});

  creator_->WireInflightResources(&mgr, &meta);

  ASSERT_EQ(conn_local.c4_registers, 1);
  EXPECT_EQ(conn_local.last_total_bytes, 256u);
  EXPECT_EQ(conn_local.last_slot_num, 8u);
  EXPECT_EQ(conn_local.last_slot_stride_bytes, 32u) << "one slot = both pair rows x all layers";
  EXPECT_EQ(conn_local.last_base, meta.compressor_v41.state_ring_buffer.GetPtr<void>());
}

// The draft (MTP / DSpark) ModelInput slot allocates its own ring but must never publish it:
// the connector keeps a single c4-state base VA, so a second registration would replace the
// main model's ring (last writer wins) and Prefill would ship the draft's ring -- which the
// draft path never writes -- to Decode. The draft slot must therefore leave registration alone.
TEST_F(DeepSeekV41AttentionMetaCreatorTest, DraftSlotDoesNotRegisterC4StatePool) {
  struct RecordingConnector conn_local;
  pd_v2::SetLocalExecutorPdV2Connector(&conn_local);

  AttentionMetaCreator::Config draft_config = *config_;
  draft_config.is_speculative_draft = true;
  DeepSeekV41AttentionMetaCreator draft_creator(draft_config);

  InflightResourceManager mgr = MakeManager();
  DeepSeekV41SharedAttentionMeta meta;
  meta.compressor_v41.c2_layer_num_on_node = 3;
  meta.compressor_v41.state_ring_buffer = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT8, {8, 2, 16});

  draft_creator.WireInflightResources(&mgr, &meta);
  EXPECT_EQ(conn_local.c4_registers, 0) << "the draft slot must not take the c4-state slot";
  EXPECT_NE(meta.compressor_v41.slot_resource_, nullptr) << "slot resource wiring still happens";

  // The main slot on the same meta publishes as usual.
  creator_->WireInflightResources(&mgr, &meta);
  ASSERT_EQ(conn_local.c4_registers, 1);
  EXPECT_EQ(conn_local.last_base, meta.compressor_v41.state_ring_buffer.GetPtr<void>());
}

// A model without ratio-2 layers has no ring and nothing to publish; that is not an error.
TEST_F(DeepSeekV41AttentionMetaCreatorTest, NoRatio2LayerRegistersNothing) {
  struct RecordingConnector conn_local;
  pd_v2::SetLocalExecutorPdV2Connector(&conn_local);

  InflightResourceManager mgr = MakeManager();
  DeepSeekV41SharedAttentionMeta meta;
  meta.compressor_v41.c2_layer_num_on_node = 0;  // Init allocated nothing

  creator_->WireInflightResources(&mgr, &meta);
  EXPECT_EQ(conn_local.c4_registers, 0);
}

// The node holds ratio-2 layers but the ring was never allocated: Init has not run, so
// registering nothing would let pd_v2 ship no C2 state and Decode continue from an empty ring.
TEST_F(DeepSeekV41AttentionMetaCreatorTest, Ratio2LayersWithoutRingFails) {
  struct RecordingConnector conn_local;
  pd_v2::SetLocalExecutorPdV2Connector(&conn_local);

  InflightResourceManager mgr = MakeManager();
  DeepSeekV41SharedAttentionMeta meta;
  meta.compressor_v41.c2_layer_num_on_node = 3;  // ratio-2 layers present...
  // ...but state_ring_buffer is left unallocated.
  // KLLM_CHECK throws (CheckAssert -> ThrowRuntimeError) rather than aborting, so the failure
  // is observable as an exception escaping WireInflightResources.
  EXPECT_THROW(creator_->WireInflightResources(&mgr, &meta), std::exception);
}

// The connector may reject the pool; that must fail the process rather than leave pd_v2
// running with an unregistered ring.
TEST_F(DeepSeekV41AttentionMetaCreatorTest, ConnectorRejectionFails) {
  struct RejectingConnector : public RecordingConnector {
    Status RegisterC4StatePool(void*, size_t, size_t, size_t) override {
      return Status(RET_INVALID_ARGUMENT, "tent not initialized");
    }
  };
  struct RejectingConnector conn_local;
  pd_v2::SetLocalExecutorPdV2Connector(&conn_local);

  InflightResourceManager mgr = MakeManager();
  DeepSeekV41SharedAttentionMeta meta;
  meta.compressor_v41.c2_layer_num_on_node = 1;
  meta.compressor_v41.state_ring_buffer = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT8, {4, 2, 8});

  EXPECT_THROW(creator_->WireInflightResources(&mgr, &meta), std::exception);
}

}  // namespace
}  // namespace ksana_llm
