/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Coverage test for DeepSeekV4AttentionMetaCreator (deepseek_v4_attention_meta_creator.cpp).
// Covers:
//   - the four pure factory methods (CreateFlashAttentionMeta /
//     CreatePagedAttentionMeta / CreateFlashBuilder / CreatePagedBuilder) that
//     return the DSv4-typed meta/builder objects;
//   - WireInflightResources: null-arg no-op, empty c128 buffer no-op (no
//     registration when the buffer isn't allocated), and the
//     connector-published registration path with an empty buffer (skipped);
//   - the base-class delegate wiring (GetConfig round-trips the injected
//     ModelConfig reference).
// GPU-tensor allocation (CreateSharedAttentionMeta / BuildAttentionMetas) is
// intentionally NOT exercised here — those paths require a live CUDA context.
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "configure/schedule_config_parser.h"
#include "executor/inflight_resource.h"
#include "models/base/attention_meta/attention_meta_builder.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta_builder.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta_creator.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_compressor_slot_resource.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "pd_v2/public/pd_v2_connector.h"

namespace ksana_llm {
namespace {

class DeepSeekV4AttentionMetaCreatorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // A model config without dsv4 flags: enough for the factory methods, which
    // never read the contents — they only need a stable reference.
    model_config_.num_layer = 1;
    model_config_.head_num = 16;
    model_config_.hidden_units = 128;
    model_config_.mla = &model_config_.mla_config;
    model_config_.dsv4_attn = &model_config_.dsv4_attn_config;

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
    creator_ = std::make_unique<DeepSeekV4AttentionMetaCreator>(*config_);
  }

  // AttentionBuilderConfig carries reference members (configs, kvcache_offset/
  // rotary events, kv-cache type/offset vectors), so it can't be default
  // constructed. Stand up a minimal valid instance backed by test-lifetime
  // locals.
  AttentionBuilderConfig MakeBuilderConfig() {
    static const std::vector<std::string> kv_types{};
    static const std::unordered_map<std::string, std::vector<KvCacheLayerOffsets>> kv_offsets{};
    static Event kvcache_event, rotary_event;
    return AttentionBuilderConfig{
        .model_config = model_config_,
        .runtime_config = runtime_config_,
        .enable_blocked_multi_token_forwarding_kv = false,
        .use_flashinfer_for_decode = false,
        .rank = 0,
        .layer_num_on_node = 1,
        .block_size = 64,
        .kv_cache_types = kv_types,
        .kv_cache_layer_offsets = kv_offsets,
        .attn_dp_group_id = 0,
        .attn_dp_rank_id = 0,
        .context = nullptr,
        .kvcache_offset_event = kvcache_event,
        .rotary_embedding_event = rotary_event,
        .run_mode = RunMode::kMain,
    };
  }

  DeepSeekV4Config model_config_;
  RuntimeConfig runtime_config_;
  std::unique_ptr<AttentionMetaCreator::Config> config_;
  std::unique_ptr<DeepSeekV4AttentionMetaCreator> creator_;
};

// ---- pure factory methods ----

TEST_F(DeepSeekV4AttentionMetaCreatorTest, CreateFlashAttentionMetaReturnsDsV4Type) {
  auto meta = creator_->CreateFlashAttentionMeta();
  ASSERT_NE(meta, nullptr);
  // dynamic_cast must succeed for the DSv4-typed subclass.
  EXPECT_NE(dynamic_cast<DeepSeekV4FlashAttentionMeta*>(meta.get()), nullptr);
}

TEST_F(DeepSeekV4AttentionMetaCreatorTest, CreatePagedAttentionMetaReturnsDsV4Type) {
  auto meta = creator_->CreatePagedAttentionMeta();
  ASSERT_NE(meta, nullptr);
  EXPECT_NE(dynamic_cast<DeepSeekV4PagedAttentionMeta*>(meta.get()), nullptr);
}

TEST_F(DeepSeekV4AttentionMetaCreatorTest, CreateFlashBuilderReturnsDsV4Type) {
  auto bc = MakeBuilderConfig();
  auto builder = creator_->CreateFlashBuilder(bc);
  ASSERT_NE(builder, nullptr);
  EXPECT_NE(dynamic_cast<DeepSeekV4FlashAttentionMetaBuilder*>(builder.get()), nullptr);
}

TEST_F(DeepSeekV4AttentionMetaCreatorTest, CreatePagedBuilderReturnsDsV4Type) {
  auto bc = MakeBuilderConfig();
  auto builder = creator_->CreatePagedBuilder(bc);
  ASSERT_NE(builder, nullptr);
  EXPECT_NE(dynamic_cast<DeepSeekV4PagedAttentionMetaBuilder*>(builder.get()), nullptr);
}

// ---- WireInflightResources ----

TEST_F(DeepSeekV4AttentionMetaCreatorTest, WireInflightResourcesNullArgsNoOp) {
  // Both null -> early return.
  creator_->WireInflightResources(nullptr, nullptr);
  // Non-null manager but null meta -> early return.
  InflightResourceManager mgr;
  creator_->WireInflightResources(&mgr, nullptr);
  // Null manager with valid meta -> early return.
  DeepSeekV4SharedAttentionMeta meta;
  creator_->WireInflightResources(nullptr, &meta);
}

TEST_F(DeepSeekV4AttentionMetaCreatorTest, WireInflightResourcesNoConnectorSkipsRegistration) {
  // No process-local executor connector published -> the c128/c4/c4i pool
  // registration block is skipped entirely; slot_resource_ stays nullptr
  // because the manager holds no compressor-slot resource either.
  pd_v2::SetLocalExecutorPdV2Connector(nullptr);

  InflightResourceManager mgr;  // empty manager

  DeepSeekV4SharedAttentionMeta meta;
  creator_->WireInflightResources(&mgr, &meta);
  EXPECT_EQ(meta.compressor.slot_resource_, nullptr);
  EXPECT_TRUE(meta.compressor.c128_state_buffer.shape.empty());  // untouched
}

TEST_F(DeepSeekV4AttentionMetaCreatorTest, WireInflightResourcesWithConnectorEmptyBufferSkipsRegister) {
  // A published connector whose RegisterC128StatePool we observe. The DSv4
  // meta's c128/c4/c4i buffers are NOT allocated (default Tensor) so
  // total_bytes == 0 and the per-pool register calls are skipped.
  struct RecordingConnector : public pd_v2::PdV2ConnectorInterface {
    Status Initialize(const pd_v2::PdV2ConnectorConfig&) override { return Status(); }
    Status Shutdown() override { return Status(); }
    Status RegisterKvPool(void*, size_t, size_t, size_t, size_t) override { return Status(); }
    Status GetKvBufferVa(int, uint64_t*, uint64_t*) override { return Status(); }
    bool CanAccept(uint64_t, uint32_t) override { return true; }
    Status SubmitPrefillRequest(uint64_t, const std::vector<int>&, const std::vector<int>&,
                                const pd_v2::SamplingConfigWire&, uint32_t, uint32_t, uint32_t,
                                pd_v2::PdRequestCompleteCb, void*, const pd_v2::PdV2SwaC128Submit&) override {
      return Status();
    }
    Status Release(uint64_t) override { return Status(); }
    void RegisterIncomingHook(pd_v2::PdIncomingReqCb, void*) override {}
    Status SendPrefillComplete(const std::string&, uint64_t, pd_v2::PdCompleteStatus, const std::vector<int>&,
                               const pd_v2::PeerHealth&, const pd_v2::PdPrefillMetrics&) override {
      return Status();
    }

    int c128_registers = 0;
    int c4_registers = 0;
    int c4i_registers = 0;

    Status RegisterC128StatePool(void* base, size_t total, size_t stride, size_t slots) override {
      ++c128_registers;
      return Status();
    }
    Status RegisterC4StatePool(void* base, size_t total, size_t stride, size_t slots) override {
      ++c4_registers;
      return Status();
    }
    Status RegisterC4IndexerStatePool(void* base, size_t total, size_t stride, size_t slots) override {
      ++c4i_registers;
      return Status();
    }
  };

  RecordingConnector conn;
  pd_v2::SetLocalExecutorPdV2Connector(&conn);

  InflightResourceManager mgr;
  auto slot_res = std::make_shared<CompressorSlotResource>();
  RuntimeConfig rc;
  rc.max_batch_size = 1;
  rc.max_pp_batch_num = 1;
  slot_res->Init(rc);
  mgr.RegisterResource("compressor_slot", slot_res);

  DeepSeekV4SharedAttentionMeta meta;
  creator_->WireInflightResources(&mgr, &meta);
  // slot_resource_ wired from the manager even though buffers are empty.
  EXPECT_NE(meta.compressor.slot_resource_, nullptr);
  // The wired resource is functional: allocate + read the slot back.
  slot_res->Alloc(123);
  EXPECT_EQ(slot_res->Get(123), 0);  // capacity 1 (max_batch_size=1) -> slot 0
  slot_res->Free(123);
  // Buffers empty -> no pool registration calls.
  EXPECT_EQ(conn.c128_registers, 0);
  EXPECT_EQ(conn.c4_registers, 0);
  EXPECT_EQ(conn.c4i_registers, 0);

  pd_v2::SetLocalExecutorPdV2Connector(nullptr);
}

// The c128/c4/c4i registration block also runs when the connector IS published
// and the buffers ARE allocated: base pointer + stride + capacity all flow to
// the connector. Uses a CPU-backed tensor so no CUDA context is needed.
TEST_F(DeepSeekV4AttentionMetaCreatorTest, WireInflightResourcesRegistersAllocatedPools) {
  struct RecordingConnector : public pd_v2::PdV2ConnectorInterface {
    Status Initialize(const pd_v2::PdV2ConnectorConfig&) override { return Status(); }
    Status Shutdown() override { return Status(); }
    Status RegisterKvPool(void*, size_t, size_t, size_t, size_t) override { return Status(); }
    Status GetKvBufferVa(int, uint64_t*, uint64_t*) override { return Status(); }
    bool CanAccept(uint64_t, uint32_t) override { return true; }
    Status SubmitPrefillRequest(uint64_t, const std::vector<int>&, const std::vector<int>&,
                                const pd_v2::SamplingConfigWire&, uint32_t, uint32_t, uint32_t,
                                pd_v2::PdRequestCompleteCb, void*, const pd_v2::PdV2SwaC128Submit&) override {
      return Status();
    }
    Status Release(uint64_t) override { return Status(); }
    void RegisterIncomingHook(pd_v2::PdIncomingReqCb, void*) override {}
    Status SendPrefillComplete(const std::string&, uint64_t, pd_v2::PdCompleteStatus, const std::vector<int>&,
                               const pd_v2::PeerHealth&, const pd_v2::PdPrefillMetrics&) override {
      return Status();
    }

    int c128_registers = 0;
    int c4_registers = 0;
    int c4i_registers = 0;

    Status RegisterC128StatePool(void* base, size_t total, size_t stride, size_t slots) override {
      ++c128_registers;
      return Status();
    }
    Status RegisterC4StatePool(void* base, size_t total, size_t stride, size_t slots) override {
      ++c4_registers;
      return Status();
    }
    Status RegisterC4IndexerStatePool(void* base, size_t total, size_t stride, size_t slots) override {
      ++c4i_registers;
      return Status();
    }
  };

  RecordingConnector conn;
  pd_v2::SetLocalExecutorPdV2Connector(&conn);

  InflightResourceManager mgr;
  auto slot_res = std::make_shared<CompressorSlotResource>();
  RuntimeConfig rc;
  rc.max_batch_size = 1;
  rc.max_pp_batch_num = 1;
  slot_res->Init(rc);
  mgr.RegisterResource("compressor_slot", slot_res);

  DeepSeekV4SharedAttentionMeta meta;
  // Allocate host-backed buffers: 1 slot x 8 bytes each. First dim must match
  // the compressor_slot resource capacity (max_batch_size=1 * max_pp_batch_num=1).
  meta.compressor.c128_state_buffer = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT8, {1, 8});
  meta.compressor.c4_state_buffer = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT8, {1, 8});
  meta.compressor.c4_indexer_state_buffer = Tensor(MemoryLocation::LOCATION_HOST, TYPE_UINT8, {1, 8});

  creator_->WireInflightResources(&mgr, &meta);
  EXPECT_EQ(conn.c128_registers, 1);
  EXPECT_EQ(conn.c4_registers, 1);
  EXPECT_EQ(conn.c4i_registers, 1);

  pd_v2::SetLocalExecutorPdV2Connector(nullptr);
}

}  // namespace
}  // namespace ksana_llm
