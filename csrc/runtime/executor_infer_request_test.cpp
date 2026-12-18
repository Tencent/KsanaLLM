/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>
#include <memory>
#include <vector>

#include "cache_manager/block_allocator/block_allocator_manager.h"
#include "models/base/base_model_config.h"
#include "runtime/executor_infer_request.h"
#include "runtime/forward_request.h"
#include "runtime/sampling_request.h"

namespace ksana_llm {

class ExecutorInferRequestTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    env_ = Singleton<Environment>::GetInstance();
    env_->GetRuntimeConfig(previous_runtime_config_);
    env_->schedule_config_parser_.runtime_config_.attn_backend_config.layer_num_per_block = 0;
  }

  void TearDown() override { env_->schedule_config_parser_.runtime_config_ = previous_runtime_config_; }

  std::shared_ptr<Environment> env_;
  RuntimeConfig previous_runtime_config_{};
};

// Build an ExecutorInferRequest primed with the fields GetSamplingRequest reads.
// model_instance stays null; GetSamplingRequest is nullptr-safe and sets
// logits_buf to nullptr in that case.
std::shared_ptr<ExecutorInferRequest> CreateReq(int64_t req_id = 42) {
  auto req = std::make_shared<ExecutorInferRequest>();
  req->req_id = req_id;
  req->logits_custom_length = 7;
  req->input_tokens = {1, 2, 3};
  req->forwarding_tokens = {1, 2, 3, 4};
  req->sampling_token_num = 2;
  req->last_step_token_num = 3;
  req->logits_offset = 5;
  req->sampling_config.num_beams = 1;
  req->sampling_config.topk = 1;
  req->sampling_config.logprobs_num = 0;
  return req;
}

// First call populates static fields; static pointers point into the req.
TEST_F(ExecutorInferRequestTest, StaticFieldsInitializedOnFirstCall) {
  auto req = CreateReq(/*req_id=*/100);

  SamplingRequest* sr = req->GetSamplingRequest(/*enable_main_layers_sampler=*/true);
  ASSERT_NE(sr, nullptr);

  EXPECT_EQ(sr->req_id, 100);
  EXPECT_EQ(sr->logits_custom_length, req->logits_custom_length);
  EXPECT_EQ(sr->sampling_config, &req->sampling_config);
  EXPECT_EQ(sr->forwarding_tokens, &req->forwarding_tokens);
  EXPECT_EQ(sr->sampling_result_tokens, &req->sampling_result_tokens);
  // No request_target -> response stays nullptr.
  EXPECT_EQ(sr->response, nullptr);
  EXPECT_EQ(sr->ngram_dict, &req->ngram_dict);
  ASSERT_NE(sr->input_tokens, nullptr);
  EXPECT_EQ(sr->input_tokens.get(), &req->input_tokens);
}

// A req with request_target gets a response pointer into the req.
TEST_F(ExecutorInferRequestTest, TargetRequestGetsResponsePointer) {
  auto req = CreateReq();
  req->request_target["logits"] = TargetDescribe{};

  SamplingRequest* sr = req->GetSamplingRequest();
  EXPECT_EQ(sr->response, &req->response);

  // Refresh path keeps the pointer.
  SamplingRequest* sr2 = req->GetSamplingRequest();
  EXPECT_EQ(sr2->response, &req->response);
}

// Repeated calls return the same cached instance.
TEST_F(ExecutorInferRequestTest, CachedAcrossCalls) {
  auto req = CreateReq();
  SamplingRequest* first = req->GetSamplingRequest();
  SamplingRequest* second = req->GetSamplingRequest();
  EXPECT_EQ(first, second);
}

// Dynamic fields refresh every call; sampling_result_tokens is cleared.
TEST_F(ExecutorInferRequestTest, DynamicFieldsRefreshEveryCall) {
  auto req = CreateReq();
  SamplingRequest* sr = req->GetSamplingRequest();

  EXPECT_EQ(sr->logits_offset, 5u);
  EXPECT_EQ(sr->sampling_token_num, 2u);
  EXPECT_EQ(sr->last_step_token_num, 3u);

  // Mutate req, call again, expect updated values.
  req->logits_offset = 11;
  req->sampling_token_num = 4;
  req->last_step_token_num = 5;
  req->sampling_result_tokens = {88, 99};

  SamplingRequest* sr2 = req->GetSamplingRequest();
  EXPECT_EQ(sr, sr2);
  EXPECT_EQ(sr2->logits_offset, 11u);
  EXPECT_EQ(sr2->sampling_token_num, 4u);
  EXPECT_EQ(sr2->last_step_token_num, 5u);
  EXPECT_TRUE(sr2->sampling_result_tokens->empty());

  ForwardRequest frozen;
  frozen.logits_custom_length = 9;
  frozen.forwarding_tokens =
      std::make_shared<std::vector<int>>(std::initializer_list<int>{1, 2, kFastPathPlaceholderTokenId});
  frozen.response = &req->response;
  frozen.request_target = std::make_shared<const decltype(req->request_target)>(req->request_target);
  frozen.logits_offset = 23;
  frozen.sampling_token_num = 6;
  frozen.last_step_token_num = 7;
  req->generated_tokens = {77};

  SamplingRequest* sr3 = req->GetSamplingRequest(true, &frozen);
  EXPECT_EQ(sr3->logits_custom_length, 9u);
  EXPECT_EQ(sr3->forwarding_tokens, frozen.forwarding_tokens.get());
  EXPECT_EQ(sr3->logits_offset, 23u);
  EXPECT_EQ(sr3->sampling_token_num, 6u);
  EXPECT_EQ(sr3->last_step_token_num, 7u);
  EXPECT_EQ(frozen.forwarding_tokens->back(), 77);
}

// enable_main_layers_sampler=true -> disable mtp sampler.
TEST_F(ExecutorInferRequestTest, MainLayersSamplerDisablesMtp) {
  auto req = CreateReq();
  SamplingRequest* sr = req->GetSamplingRequest(/*enable_main_layers_sampler=*/true);
  EXPECT_FALSE(sr->enable_mtp_sampler);
}

// enable_main_layers_sampler=false -> mtp path; flag flipped on the SAME cached obj.
TEST_F(ExecutorInferRequestTest, MtpDraftSamplerFlipsFlag) {
  auto req = CreateReq();
  SamplingRequest* first = req->GetSamplingRequest(/*enable_main_layers_sampler=*/true);
  SamplingRequest* second = req->GetSamplingRequest(/*enable_main_layers_sampler=*/false);
  EXPECT_EQ(first, second);
  EXPECT_TRUE(second->enable_mtp_sampler);
}

// num_beams>1 lifts logprobs_num and topk to at least num_beams.
TEST_F(ExecutorInferRequestTest, BeamSearchLiftsLogprobsAndTopk) {
  auto req = CreateReq();
  req->sampling_config.num_beams = 4;
  req->sampling_config.logprobs_num = 1;
  req->sampling_config.topk = 2;

  SamplingRequest* sr = req->GetSamplingRequest();
  EXPECT_EQ(sr->sampling_config->logprobs_num, 4);
  EXPECT_EQ(sr->sampling_config->topk, 4);
}

// num_beams>1 does NOT lower already-larger logprobs_num / topk.
TEST_F(ExecutorInferRequestTest, BeamSearchKeepsLargerValues) {
  auto req = CreateReq();
  req->sampling_config.num_beams = 2;
  req->sampling_config.logprobs_num = 10;
  req->sampling_config.topk = 20;

  SamplingRequest* sr = req->GetSamplingRequest();
  EXPECT_EQ(sr->sampling_config->logprobs_num, 10);
  EXPECT_EQ(sr->sampling_config->topk, 20);
}

// Null model_instance -> logits_buf falls back to nullptr, no crash.
TEST_F(ExecutorInferRequestTest, NullModelInstanceYieldsNullLogitsBuf) {
  auto req = CreateReq();
  SamplingRequest* sr = req->GetSamplingRequest();
  EXPECT_EQ(sr->logits_buf, nullptr);
}

// input_tokens / logprobs are aliasing shared_ptrs with empty owner.
// They point into the req but hold no ownership (use_count() == 0).
TEST_F(ExecutorInferRequestTest, AliasingSharedPtrsAreNonOwning) {
  auto req = CreateReq();
  SamplingRequest* sr = req->GetSamplingRequest();

  // input_tokens: aliasing shared_ptr with empty owner
  EXPECT_EQ(sr->input_tokens.use_count(), 0);
  EXPECT_EQ(sr->input_tokens.get(), &req->input_tokens);
  EXPECT_EQ(sr->input_tokens->size(), req->input_tokens.size());

  // logprobs: same non-owning aliasing pattern
  EXPECT_EQ(sr->logprobs.use_count(), 0);
  EXPECT_EQ(sr->logprobs.get(), &req->logprobs);
}

// A dp group id that never matches the req's default attn_dp_group_id (0).
constexpr size_t kOtherDpGroup = 1;

TEST_F(ExecutorInferRequestTest, ForwardStaticFieldsInitializedOnFirstCall) {
  auto req = CreateReq(/*req_id=*/200);
  req->internal_warmup = InternalWarmupType::GRAPH_WARMUP;
  req->request_target["logits"] = TargetDescribe{};

  ForwardRequest* fr = req->GetForwardRequest(kOtherDpGroup, /*attn_dp_rank_id=*/0, /*layer_num=*/2);
  ASSERT_NE(fr, nullptr);

  EXPECT_EQ(fr->req_id, 200);
  EXPECT_EQ(fr->internal_warmup, InternalWarmupType::GRAPH_WARMUP);
  EXPECT_EQ(fr->logits_custom_length, req->logits_custom_length);
  EXPECT_EQ(fr->attn_dp_group_id, 0u);

  // Pointer-based fields point into the owning req.
  EXPECT_EQ(fr->response, &req->response);
  EXPECT_EQ(fr->flexible_cached_copy_tasks, &req->flexible_cached_copy_tasks);
  EXPECT_EQ(fr->input_refit_embedding, &req->input_refit_embedding);
  EXPECT_EQ(fr->mrotary_embedding_pos_offset, &req->mrotary_embedding_pos_offset);
  EXPECT_EQ(fr->xdrotary_embedding_pos_offset, &req->xdrotary_embedding_pos_offset);
  EXPECT_EQ(fr->sampling_config, &req->sampling_config);
  EXPECT_EQ(fr->shared_req_ids, &req->shared_req_ids);

  // request_target is a deep copy taken once at init.
  ASSERT_NE(fr->request_target, nullptr);
  EXPECT_EQ(fr->request_target->size(), 1u);
  EXPECT_NE(fr->request_target->find("logits"), fr->request_target->end());
}

// ForwardRequest::response is gated by request_target like SamplingRequest::response:
// nullptr without target, points into the req with one. Two reqs are used because
// the pointer is bound once at ForwardRequest creation.
TEST_F(ExecutorInferRequestTest, ForwardResponsePointerGatedByTarget) {
  auto plain = CreateReq();
  ForwardRequest* fr = plain->GetForwardRequest(kOtherDpGroup, 0, 2);
  EXPECT_EQ(fr->response, nullptr);

  auto targeted = CreateReq();
  targeted->request_target["logits"] = TargetDescribe{};
  ForwardRequest* fr2 = targeted->GetForwardRequest(kOtherDpGroup, 0, 2);
  EXPECT_EQ(fr2->response, &targeted->response);
}

TEST_F(ExecutorInferRequestTest, ForwardRequestCachedAcrossCalls) {
  auto req = CreateReq();
  ForwardRequest* first = req->GetForwardRequest(kOtherDpGroup, 0, 2);
  ForwardRequest* second = req->GetForwardRequest(kOtherDpGroup, 0, 2);
  EXPECT_EQ(first, second);
}

TEST_F(ExecutorInferRequestTest, ForwardDynamicFieldsRefreshEveryCall) {
  auto req = CreateReq();
  ForwardRequest* fr = req->GetForwardRequest(kOtherDpGroup, 0, 2);

  EXPECT_EQ(fr->infer_stage, InferStage::kContext);
  EXPECT_EQ(fr->kv_cached_token_num, 0);
  EXPECT_EQ(fr->fa_cached_token_num, 0);
  EXPECT_FALSE(fr->kv_from_remote);
  EXPECT_EQ(fr->sampling_token_num, 2u);
  EXPECT_EQ(fr->logits_offset, 5u);

  // Mutate the req like a scheduler patch would, then re-pull the cache.
  req->infer_stage = InferStage::kDecode;
  req->kv_cached_token_num = 5;
  req->fa_cached_token_num = 256;
  req->kv_from_remote = true;
  req->sampling_token_num = 4;
  req->logits_offset = 11;
  req->mamba_kv_cache_block_id = 3;

  ForwardRequest* fr2 = req->GetForwardRequest(kOtherDpGroup, 0, 2);
  EXPECT_EQ(fr, fr2);
  EXPECT_EQ(fr2->infer_stage, InferStage::kDecode);
  EXPECT_EQ(fr2->kv_cached_token_num, 5);
  EXPECT_EQ(fr2->fa_cached_token_num, 0);
  EXPECT_TRUE(fr2->kv_from_remote);
  EXPECT_EQ(fr2->sampling_token_num, 4u);
  EXPECT_EQ(fr2->logits_offset, 11u);
  EXPECT_EQ(fr2->mamba_kv_cache_block_id, 3);
}

// prefix_cache_len on the forward request = req prefix_cache_len + flexible_cache_len.
TEST_F(ExecutorInferRequestTest, ForwardPrefixLenIncludesFlexibleLen) {
  auto req = CreateReq();
  req->prefix_cache_len = 8;
  req->flexible_cached_copy_tasks.resize(2);

  ForwardRequest* fr = req->GetForwardRequest(kOtherDpGroup, 0, 2);
  EXPECT_EQ(fr->flexible_cache_len, 2);
  EXPECT_EQ(fr->prefix_cache_len, 10);
}

// slow path: forwarding_tokens is a non-owning alias of req->forwarding_tokens.
TEST_F(ExecutorInferRequestTest, ForwardTokensAliasIsNonOwning) {
  auto req = CreateReq();
  ForwardRequest* fr = req->GetForwardRequest(kOtherDpGroup, 0, 2);

  EXPECT_EQ(fr->forwarding_tokens.use_count(), 0);
  EXPECT_EQ(fr->forwarding_tokens.get(), &req->forwarding_tokens);
  EXPECT_EQ(fr->forwarding_tokens->size(), req->forwarding_tokens.size());
}

// The alias binding is done once; later live updates to req->forwarding_tokens flow
// through without rebinding (the vector's address never changes).
TEST_F(ExecutorInferRequestTest, ForwardTokensAliasSeesLiveUpdates) {
  auto req = CreateReq();
  ForwardRequest* fr = req->GetForwardRequest(kOtherDpGroup, 0, 2);
  const size_t size_after_first_call = fr->forwarding_tokens->size();

  req->forwarding_tokens.push_back(77);
  ForwardRequest* fr2 = req->GetForwardRequest(kOtherDpGroup, 0, 2);

  EXPECT_EQ(fr, fr2);
  EXPECT_EQ(fr->forwarding_tokens->size(), size_after_first_call + 1);
  EXPECT_EQ(fr->forwarding_tokens->back(), 77);
}

// Group mismatch skips the kv-pointer path entirely: no allocator dereference,
// kv_cache_ptrs / atb ids stay empty even with kv blocks present.
TEST_F(ExecutorInferRequestTest, ForwardKvPathSkippedForOtherDpGroup) {
  auto req = CreateReq();
  req->kv_cache_blocks = {10, 11, 12};

  ForwardRequest* fr = req->GetForwardRequest(kOtherDpGroup, 0, 2);
  EXPECT_TRUE(fr->kv_cache_ptrs.empty());
  EXPECT_TRUE(fr->atb_kv_cache_base_blk_ids.empty());

  // Same on refresh.
  fr = req->GetForwardRequest(kOtherDpGroup, 0, 2);
  EXPECT_TRUE(fr->kv_cache_ptrs.empty());
}

// kv_to_remote is derived from pd_v2_decode_topology on every call.
TEST_F(ExecutorInferRequestTest, ForwardKvToRemoteDerivedFromDecodeTopology) {
  auto req = CreateReq();

  ForwardRequest* fr = req->GetForwardRequest(kOtherDpGroup, 0, 2);
  EXPECT_FALSE(fr->kv_to_remote);

  req->pd_v2_decode_topology.stages.emplace_back();
  fr = req->GetForwardRequest(kOtherDpGroup, 0, 2);
  EXPECT_TRUE(fr->kv_to_remote);
}

// ---------------------------------------------------------------------------
// Incremental build path (GetForwardRequest with a matching dp group).
// These tests wire a fake BlockAllocatorManager + ModelInstance so that
// AppendBlockPtrs / AppendFlatKVCacheBlkIds / UpdateSwaFields actually run.
// ---------------------------------------------------------------------------

// Fake device allocator: serves deterministic pointers and counts how many
// block entries AppendBlockPtrs actually resolved (incremental = only new blocks).
class FakeDeviceBlockAllocator : public BlockAllocatorInterface {
 public:
  explicit FakeDeviceBlockAllocator(int base_id) : base_id_(base_id) {}

  static void* PtrFor(int block_id) { return reinterpret_cast<void*>(static_cast<uintptr_t>(block_id + 1) << 4); }

  void PreAllocateBlocks() override {}
  void Clear() override {}
  Status AllocateBlocks(size_t block_num, std::vector<int>& blocks) override { return Status(); }
  Status FreeBlocks(const std::vector<int>& blocks) override { return Status(); }

  Status GetBlockPtrs(const std::vector<int>& blocks, std::vector<void*>& addrs) override {
    ++get_block_ptrs_calls_;
    addrs.clear();
    for (int b : blocks) addrs.push_back(PtrFor(b));
    return Status();
  }

  Status AppendBlockPtrs(const std::vector<int>& blocks, std::vector<void*>& addrs) override {
    appended_entries_ += blocks.size() - addrs.size();
    for (size_t i = addrs.size(); i < blocks.size(); ++i) addrs.push_back(PtrFor(blocks[i]));
    return Status();
  }

  void* GetBlocksBasePtr() override { return PtrFor(base_id_); }
  int GetBlocksBaseId() override { return base_id_; }
  size_t GetFreeBlockNumber() override { return 0; }
  size_t GetUsedBlockNumber() override { return 0; }

  size_t appended_entries() const { return appended_entries_; }
  int get_block_ptrs_calls() const { return get_block_ptrs_calls_; }

 private:
  int base_id_;
  size_t appended_entries_ = 0;
  int get_block_ptrs_calls_ = 0;
};

class FakeBlockAllocatorGroup : public BlockAllocatorGroupInterface {
 public:
  explicit FakeBlockAllocatorGroup(std::shared_ptr<BlockAllocatorInterface> allocator, size_t device_block_num = 64)
      : allocator_(std::move(allocator)) {
    config_.devices = {0};
    config_.device_block_num = device_block_num;
  }

  std::vector<int> GetBlockAllocatorDevices() const override { return config_.devices; }
  std::shared_ptr<BlockAllocatorInterface> GetHostBlockAllocator() const override { return nullptr; }
  std::shared_ptr<BlockAllocatorInterface> GetDeviceBlockAllocator(int index = 0) const override { return allocator_; }
  const BlockAllocatorGroupConfig& GetBlockAllocatorGroupConfig() const override { return config_; }

 private:
  std::shared_ptr<BlockAllocatorInterface> allocator_;
  BlockAllocatorGroupConfig config_{};
};

// Overrides GetBlockAllocatorGroup; the base ctor only stores its (null) deps,
// the default creation lambdas are never invoked because Initialize() is not called.
class FakeBlockAllocatorManager : public BlockAllocatorManager {
 public:
  explicit FakeBlockAllocatorManager(std::shared_ptr<BlockAllocatorGroupInterface> group)
      : BlockAllocatorManager(/*is_engine=*/false, /*memory_allocator=*/nullptr, /*context=*/nullptr),
        group_(std::move(group)) {}

  std::shared_ptr<BlockAllocatorGroupInterface> GetBlockAllocatorGroup(int group_id) override { return group_; }

 private:
  std::shared_ptr<BlockAllocatorGroupInterface> group_;
};

struct IncrementalTestEnv {
  std::shared_ptr<ExecutorInferRequest> req;
  std::shared_ptr<FakeDeviceBlockAllocator> allocator;
  std::shared_ptr<FakeDeviceBlockAllocator> swa_allocator;
};

class FixedStrideBlockCacheLayout : public BaseBlockCacheLayout {
 public:
  explicit FixedStrideBlockCacheLayout(size_t stride) : stride_(stride) {}
  size_t GetKvCacheBlockStrideInPages() const override { return stride_; }

 private:
  size_t stride_;
};

class FixedStrideModelCacheLayout : public BaseModelCacheLayout {
 public:
  explicit FixedStrideModelCacheLayout(size_t stride) {
    RegisterBlockCacheLayout("kv-cache", std::make_shared<FixedStrideBlockCacheLayout>(stride));
  }
};

std::shared_ptr<ModelInstance> MakeModelInstance(bool use_mla, bool use_dsa, size_t kv_stride = 0) {
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(1, 1, 1, Singleton<Environment>::GetInstance());
  auto base_cfg = std::make_shared<BaseModelConfig>();
  static const MlaConfig mla_cfg;
  static const DsaConfig dsa_cfg;
  base_cfg->mla = use_mla ? &mla_cfg : nullptr;
  base_cfg->dsa = use_dsa ? &dsa_cfg : nullptr;
  RuntimeConfig runtime_config;
  auto instance = std::make_shared<ModelInstance>(runtime_config, context, base_cfg);
  if (kv_stride > 0) {
    instance->SetBlockCacheLayout(std::make_shared<FixedStrideModelCacheLayout>(kv_stride));
  }
  return instance;
}

IncrementalTestEnv CreateIncrementalReq(bool use_mla = false, bool use_dsa = false, int base_id = 100,
                                        size_t kv_stride = 0) {
  IncrementalTestEnv env;
  env.req = CreateReq();
  env.allocator = std::make_shared<FakeDeviceBlockAllocator>(base_id);
  env.req->block_allocator_manager =
      std::make_shared<FakeBlockAllocatorManager>(std::make_shared<FakeBlockAllocatorGroup>(env.allocator));
  env.swa_allocator = std::make_shared<FakeDeviceBlockAllocator>(base_id);
  env.req->swa_block_allocator_manager =
      std::make_shared<FakeBlockAllocatorManager>(std::make_shared<FakeBlockAllocatorGroup>(env.swa_allocator));
  env.req->model_instance = MakeModelInstance(use_mla, use_dsa, kv_stride);
  return env;
}

// kv_cache_ptrs grows incrementally: only newly appended blocks are resolved.
TEST_F(ExecutorInferRequestTest, ForwardKvPtrsAppendedIncrementally) {
  auto env = CreateIncrementalReq();
  auto* req = env.req.get();

  req->kv_cache_blocks = {100, 101};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, 2);
  ASSERT_EQ(fr->kv_cache_ptrs.size(), 2u);
  EXPECT_EQ(fr->kv_cache_ptrs[0], FakeDeviceBlockAllocator::PtrFor(100));
  EXPECT_EQ(fr->kv_cache_ptrs[1], FakeDeviceBlockAllocator::PtrFor(101));
  EXPECT_EQ(env.allocator->appended_entries(), 2u);

  // Next step appends one block: only that block is looked up (2+1, not 3+3).
  req->kv_cache_blocks.push_back(102);
  fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->kv_cache_ptrs.size(), 3u);
  EXPECT_EQ(fr->kv_cache_ptrs[0], FakeDeviceBlockAllocator::PtrFor(100));
  EXPECT_EQ(fr->kv_cache_ptrs[2], FakeDeviceBlockAllocator::PtrFor(102));
  EXPECT_EQ(env.allocator->appended_entries(), 3u);

  // No new blocks: short-circuit, zero additional lookups.
  fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->kv_cache_ptrs.size(), 3u);
  EXPECT_EQ(env.allocator->appended_entries(), 3u);
}

// atb_kv_cache_base_blk_ids: standard K+V mapping (id * layer_num * 2),
// and existing entries are preserved across steps (append-only).
TEST_F(ExecutorInferRequestTest, ForwardAtbBlkIdsStandardMapping) {
  auto env = CreateIncrementalReq();
  auto* req = env.req.get();

  req->kv_cache_blocks = {100, 101};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, /*layer_num=*/2);
  EXPECT_EQ(fr->atb_kv_cache_base_blk_ids, (std::vector<int32_t>{0, 4}));

  // Appending block 102 keeps [0, 4] and adds 2*2*2=8.
  req->kv_cache_blocks.push_back(102);
  fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->atb_kv_cache_base_blk_ids, (std::vector<int32_t>{0, 4, 8}));
}

TEST_F(ExecutorInferRequestTest, ForwardAtbBlkIdsUsePhysicalLayoutStride) {
  auto env = CreateIncrementalReq(/*use_mla=*/false, /*use_dsa=*/false,
                                  /*base_id=*/100, /*kv_stride=*/68);
  auto* req = env.req.get();

  req->kv_cache_blocks = {100, 101, 102};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, /*layer_num=*/10);
  EXPECT_EQ(fr->atb_kv_cache_base_blk_ids, (std::vector<int32_t>{0, 68, 136}));
}

// MLA mapping: id * layer_num (single latent cache, no K+V factor).
TEST_F(ExecutorInferRequestTest, ForwardAtbBlkIdsMlaMapping) {
  auto env = CreateIncrementalReq(/*use_mla=*/true);
  auto* req = env.req.get();

  req->kv_cache_blocks = {100, 101, 102};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->atb_kv_cache_base_blk_ids, (std::vector<int32_t>{0, 2, 4}));
}

// EAGLE3 executes a logical nextn layer that is not stored in the Target MLA block.
TEST_F(ExecutorInferRequestTest, ForwardAtbBlkIdsMlaUsesPhysicalLayerStride) {
  constexpr uint32_t kExecutionLayerNum = 62;
  constexpr size_t kLayerNumPerBlock = 61;
  env_->schedule_config_parser_.runtime_config_.attn_backend_config.layer_num_per_block = kLayerNumPerBlock;

  auto incremental_env = CreateIncrementalReq(/*use_mla=*/true);
  auto* req = incremental_env.req.get();
  req->kv_cache_blocks = {100, 101};

  ForwardRequest* fr = req->GetForwardRequest(0, 0, kExecutionLayerNum);
  EXPECT_EQ(fr->atb_kv_cache_base_blk_ids, (std::vector<int32_t>{0, 61}));

  req->kv_cache_blocks.push_back(102);
  fr = req->GetForwardRequest(0, 0, kExecutionLayerNum);
  EXPECT_EQ(fr->atb_kv_cache_base_blk_ids, (std::vector<int32_t>{0, 61, 122}));
}

// DSA mapping: raw block id (no layer factor).
TEST_F(ExecutorInferRequestTest, ForwardAtbBlkIdsDsaMapping) {
  auto env = CreateIncrementalReq(/*use_mla=*/false, /*use_dsa=*/true);
  auto* req = env.req.get();

  req->kv_cache_blocks = {100, 101, 102};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->atb_kv_cache_base_blk_ids, (std::vector<int32_t>{0, 1, 2}));
}

// SWA fields: static pool info fetched exactly once; dynamic block list synced
// when it actually changes (slide = same size, different front), stable otherwise.
TEST_F(ExecutorInferRequestTest, ForwardSwaStaticOnceDynamicSyncedOnChange) {
  auto env = CreateIncrementalReq();
  auto* req = env.req.get();

  req->swa_kv_cache_blocks = {5, 6};
  req->swa_kv_cache_block_idx_offsets = {10, 11};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->swa_block_base_addr, FakeDeviceBlockAllocator::PtrFor(0));
  EXPECT_EQ(fr->swa_pool_block_num, 64);
  EXPECT_EQ(fr->swa_kv_cache_blocks, (std::vector<int>{5, 6}));
  EXPECT_EQ(fr->swa_kv_cache_block_idx_offsets, (std::vector<size_t>{10, 11}));
  EXPECT_EQ(env.swa_allocator->get_block_ptrs_calls(), 1);

  // Slide: same size, different front — must sync both block list and offsets.
  req->swa_kv_cache_blocks = {6, 7};
  req->swa_kv_cache_block_idx_offsets = {11, 12};
  fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->swa_kv_cache_blocks, (std::vector<int>{6, 7}));
  EXPECT_EQ(fr->swa_kv_cache_block_idx_offsets, (std::vector<size_t>{11, 12}));

  // Unchanged window + refresh: values stay correct, static part not re-fetched.
  fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->swa_kv_cache_blocks, (std::vector<int>{6, 7}));
  EXPECT_EQ(fr->swa_kv_cache_block_idx_offsets, (std::vector<size_t>{11, 12}));
  EXPECT_EQ(env.swa_allocator->get_block_ptrs_calls(), 1);
}

// Regression: engine-side prefix-cache invalidation can SHRINK a running/waiting
// request's kv_cache_blocks (AllocateRequestBlocksInternal truncates req_block_ids
// to the surviving cached prefix via resize, after the eviction pass), after which
// the allocator hands out DIFFERENT block ids when the request re-grows. The cached
// ForwardRequest must not keep stale pointers/ids from the pre-shrink steps.
TEST_F(ExecutorInferRequestTest, ForwardKvPtrsSurviveShrinkAndRegrow) {
  auto env = CreateIncrementalReq();
  auto* req = env.req.get();

  // Step 1: three blocks cached into the forward request.
  req->kv_cache_blocks = {100, 101, 102};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, 2);
  ASSERT_EQ(fr->kv_cache_ptrs.size(), 3u);
  ASSERT_EQ(fr->atb_kv_cache_base_blk_ids, (std::vector<int32_t>{0, 4, 8}));

  // Step 2: prefix-cache invalidation truncates the tail (block 102 released).
  req->kv_cache_blocks = {100, 101};
  fr = req->GetForwardRequest(0, 0, 2);

  // Step 3: re-allocation grows back to 3 blocks, but the third slot now holds
  // a DIFFERENT block id (103 was reused by another request; this one got 999).
  req->kv_cache_blocks = {100, 101, 999};
  fr = req->GetForwardRequest(0, 0, 2);

  // kv_cache_ptrs must reflect the CURRENT block list, not the stale one.
  ASSERT_EQ(fr->kv_cache_ptrs.size(), 3u);
  EXPECT_EQ(fr->kv_cache_ptrs[0], FakeDeviceBlockAllocator::PtrFor(100));
  EXPECT_EQ(fr->kv_cache_ptrs[1], FakeDeviceBlockAllocator::PtrFor(101));
  EXPECT_EQ(fr->kv_cache_ptrs[2], FakeDeviceBlockAllocator::PtrFor(999))
      << "stale pointer from before the shrink leaked through";
  // atb ids likewise: (999 - base 100) * layer 2 * kv 2 = 3596.
  EXPECT_EQ(fr->atb_kv_cache_base_blk_ids, (std::vector<int32_t>{0, 4, 3596}))
      << "stale atb block id from before the shrink leaked through";
}

// Regression: same-size replacement. If the block list is rewritten in place
// with the same length but different ids (e.g. recompute-style re-allocation
// landing on an equal-length prefix), the append-only fast path must still
// detect the divergence instead of short-circuiting on equal sizes.
TEST_F(ExecutorInferRequestTest, ForwardKvPtrsDetectSameSizeReplacement) {
  auto env = CreateIncrementalReq();
  auto* req = env.req.get();

  req->kv_cache_blocks = {100, 101};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, 2);
  ASSERT_EQ(fr->kv_cache_ptrs.size(), 2u);
  ASSERT_EQ(fr->atb_kv_cache_base_blk_ids, (std::vector<int32_t>{0, 4}));

  // Same size, different ids: the engine rebuilt the list.
  req->kv_cache_blocks = {200, 201};
  fr = req->GetForwardRequest(0, 0, 2);

  EXPECT_EQ(fr->kv_cache_ptrs[0], FakeDeviceBlockAllocator::PtrFor(200));
  EXPECT_EQ(fr->kv_cache_ptrs[1], FakeDeviceBlockAllocator::PtrFor(201));
  // (200-100)*2*2=400, (201-100)*2*2=404.
  EXPECT_EQ(fr->atb_kv_cache_base_blk_ids, (std::vector<int32_t>{400, 404}));
}

// SWA window rewritten in place with identical size and front (e.g. engine-side
// prefix invalidation re-allocates the window) must not be missed by the
// size+front fast path.
TEST_F(ExecutorInferRequestTest, ForwardSwaDetectsSameSizeSameFrontRewrite) {
  auto env = CreateIncrementalReq();
  auto* req = env.req.get();

  req->swa_kv_cache_blocks = {5, 6};
  req->swa_kv_cache_block_idx_offsets = {10, 11};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, 2);
  ASSERT_EQ(fr->swa_kv_cache_blocks, (std::vector<int>{5, 6}));

  // Same size, same front offset, different block ids.
  req->swa_kv_cache_blocks = {9, 10};
  fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->swa_kv_cache_blocks, (std::vector<int>{9, 10}))
      << "same-size/same-front SWA rewrite leaked the stale block list";
}

// SWA empty <-> non-empty transitions must not leak stale cached state.
TEST_F(ExecutorInferRequestTest, ForwardSwaEmptyNonEmptyTransitions) {
  auto env = CreateIncrementalReq();
  auto* req = env.req.get();

  // SWA manager present but blocks empty: nothing fetched, fields stay empty.
  ForwardRequest* fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->swa_block_base_addr, nullptr);
  EXPECT_TRUE(fr->swa_kv_cache_blocks.empty());
  EXPECT_EQ(env.swa_allocator->get_block_ptrs_calls(), 0);

  // Empty -> non-empty: static part fetched once, dynamic part synced.
  req->swa_kv_cache_blocks = {8};
  req->swa_kv_cache_block_idx_offsets = {3};
  fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->swa_block_base_addr, FakeDeviceBlockAllocator::PtrFor(0));
  EXPECT_EQ(fr->swa_kv_cache_blocks, (std::vector<int>{8}));
  EXPECT_EQ(fr->swa_kv_cache_block_idx_offsets, (std::vector<size_t>{3}));
  EXPECT_EQ(env.swa_allocator->get_block_ptrs_calls(), 1);

  // Non-empty -> empty: cached list must be cleared, not leak the old block.
  req->swa_kv_cache_blocks.clear();
  req->swa_kv_cache_block_idx_offsets.clear();
  fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_TRUE(fr->swa_kv_cache_blocks.empty());
  EXPECT_TRUE(fr->swa_kv_cache_block_idx_offsets.empty());
  // Static part stays cached (fetched exactly once overall).
  EXPECT_EQ(env.swa_allocator->get_block_ptrs_calls(), 1);
  EXPECT_EQ(fr->swa_block_base_addr, FakeDeviceBlockAllocator::PtrFor(0));
}

TEST_F(ExecutorInferRequestTest, ForwardDraftFieldsSkippedWithoutDraftManager) {
  auto env = CreateIncrementalReq();
  auto* req = env.req.get();
  req->kv_cache_blocks = {100, 101};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->draft_block_base_addr, nullptr);
  EXPECT_EQ(fr->draft_pool_block_num, 0);
  EXPECT_TRUE(fr->eagle3_draft_kv_page_ids.empty());
}

TEST_F(ExecutorInferRequestTest, ForwardDraftFieldsStaticOnceAndPageIdsAppended) {
  auto env = CreateIncrementalReq();
  auto* req = env.req.get();
  auto draft_allocator = std::make_shared<FakeDeviceBlockAllocator>(/*base_id=*/200);
  req->draft_block_allocator_manager = std::make_shared<FakeBlockAllocatorManager>(
      std::make_shared<FakeBlockAllocatorGroup>(draft_allocator, /*device_block_num=*/32));
  req->kv_cache_blocks = {100, 101};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->draft_block_base_addr, FakeDeviceBlockAllocator::PtrFor(200));
  EXPECT_EQ(fr->draft_pool_block_num, 32);
  EXPECT_EQ(fr->eagle3_draft_kv_page_ids, (std::vector<int32_t>{0, 2}));
  req->kv_cache_blocks.push_back(102);
  fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->eagle3_draft_kv_page_ids, (std::vector<int32_t>{0, 2, 4}));
  EXPECT_EQ(fr->draft_block_base_addr, FakeDeviceBlockAllocator::PtrFor(200));
  EXPECT_EQ(fr->draft_pool_block_num, 32);
}

TEST_F(ExecutorInferRequestTest, ForwardDraftFieldsSurviveShrinkAndRegrow) {
  auto env = CreateIncrementalReq();
  auto* req = env.req.get();
  auto draft_allocator = std::make_shared<FakeDeviceBlockAllocator>(/*base_id=*/200);
  req->draft_block_allocator_manager = std::make_shared<FakeBlockAllocatorManager>(
      std::make_shared<FakeBlockAllocatorGroup>(draft_allocator, /*device_block_num=*/32));

  req->kv_cache_blocks = {100, 101, 102};
  ForwardRequest* fr = req->GetForwardRequest(0, 0, 2);
  ASSERT_EQ(fr->eagle3_draft_kv_page_ids, (std::vector<int32_t>{0, 2, 4}));

  // Prefix-cache invalidation shrinks kv_cache_blocks; eagle3_draft_kv_page_ids must also rebuild cleanly.
  req->kv_cache_blocks = {100};
  fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->eagle3_draft_kv_page_ids, (std::vector<int32_t>{0}));

  req->kv_cache_blocks = {100, 105};
  fr = req->GetForwardRequest(0, 0, 2);
  EXPECT_EQ(fr->eagle3_draft_kv_page_ids, (std::vector<int32_t>{0, 10}));
}

}  // namespace ksana_llm
