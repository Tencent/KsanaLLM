/* Copyright 2024 Tencent Inc.  All rights reserved.
 *
 * ==============================================================================*/

#include <gtest/gtest.h>

#include <memory>
#include <unordered_map>
#include <vector>

#include "batch_scheduler/batch_scheduler_interface.h"
#include "batch_scheduler/schedule_processor_interface.h"
#include "ipc/functions/dispatch_schdule_output.h"
#include "multimodal/embedding_store.h"
#include "runtime/executor_infer_request.h"
#include "runtime/infer_request.h"
#include "runtime/infer_stage.h"
#include "runtime/schedule_output.h"
#include "test.h"

#ifdef ENABLE_CUDA
#  include <cuda_runtime_api.h>
#endif

namespace ksana_llm {
namespace {

class DummyBatchScheduler : public BatchSchedulerInterface {
 public:
  std::shared_ptr<ScheduleOutputGroup> Schedule(size_t) override { return nullptr; }
  bool TryToLaunchPlannedScheduleOutput(size_t, ScheduleOutput&, std::vector<std::shared_ptr<InferRequest>>&) override {
    return false;
  }
  void UpdateWithGenerationResult(size_t, const GenerationOutputGroup&) override {}
  Status AddInferRequest(std::vector<std::shared_ptr<InferRequest>>&) override { return Status(); }
  void SetCacheManager(std::shared_ptr<CacheManagerInterface>, int) override {}
  std::shared_ptr<CacheManagerInterface>& GetCacheManager(int) override { return cache_manager_; }
  bool IsIdle(size_t) override { return true; }
  void WaitUntilHaveReqs(size_t) override {}
  void Stop() override {}

 private:
  std::shared_ptr<CacheManagerInterface> cache_manager_ = nullptr;
};

class DummyScheduleProcessor : public ScheduleProcessorInterface {
 public:
  void Initialize(std::shared_ptr<BatchSchedulerInterface> batch_scheduler) override {
    batch_scheduler_ = batch_scheduler;
  }
  Status AddInferRequest(std::vector<std::shared_ptr<InferRequest>>&) override { return Status(); }
  std::shared_ptr<ScheduleResult> GetNextScheduleResult() override { return nullptr; }
  void UpdateWithGenerationResult(const GenerationOutputGroup&) override {}
  void Lock() override {}
  void Unlock() override {}
  void Start() override {}
  void Stop() override {}
};

template <typename T>
bool CheckVectorsVector(const std::vector<std::vector<T>>& src, const std::vector<std::vector<T>>& dst) {
  return src == dst;
}

TargetDescribe BuildTargetDescribe() {
  TargetDescribe target;
  target.cutoff_layer = {1, 3};
  target.token_id = {42};
  target.slice_pos = {{0, 1}};
  target.token_reduce_mode = TokenReduceMode::GATHER_ALL;
  return target;
}

std::shared_ptr<Request> BuildRequest(std::shared_ptr<KsanaPythonInput>& input) {
  input->model_name = "schedule_output_test";
  input->input_tokens = {101, 103, 105};
  input->sampling_config.topk = 3;
  input->sampling_config.temperature = 0.7f;
  input->sampling_config.stop_token_ids = {7, 9};
  input->sampling_config.structural_tag = R"({"type":"structural_tag","format":{"type":"const_string","value":"ok"}})";
  input->sampling_config.enable_structured_output = true;
  input->request_target["logits"] = BuildTargetDescribe();

  auto ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  return std::make_shared<Request>(input, ctx);
}

std::shared_ptr<InferRequest> BuildInferRequest(std::shared_ptr<Request>& request, int64_t req_id,
                                                bool patch_transfer) {
  auto infer_req = std::make_shared<InferRequest>(request, 0);
  infer_req->req_id = req_id;
  infer_req->internal_warmup = InternalWarmupType::GRAPH_CAPTURE;
  infer_req->logits_custom_length = 12;
  infer_req->sampling_token_num = 2;
  infer_req->last_step_token_num = 1;
  infer_req->mrotary_embedding_pos_offset = 3;
  infer_req->xdrotary_embedding_pos_offset = 4;
  infer_req->output_tokens = {201, 203};
  infer_req->draft_tokens.mtp = {301};
  infer_req->accepted_tokens = {401};
  infer_req->forwarding_tokens_draft_num = 1;
  infer_req->generated_tokens = {501, 503};
  infer_req->attn_dp_group_id = 2;
  infer_req->kv_comm_group_key = "group_key";
  infer_req->forwarding_tokens = {601, 603, 605};
  infer_req->sampling_result_tokens = {701};
  infer_req->infer_stage = InferStage::kDecode;
  infer_req->step = 5;
  infer_req->kv_cached_token_num = 2;
  infer_req->kv_cache_blocks = {11, 13, 21};
  infer_req->mamba_kv_cache_block_id = 17;
  infer_req->block_token_num = 16;
  infer_req->logits_offset = 7;
  infer_req->prefix_cache_len = 9;
  infer_req->incremental_decoded_str = "partial";
  infer_req->need_recreate_generator = false;
  infer_req->patch_transfer = patch_transfer;
  return infer_req;
}

TEST(ScheduleOutputGroupTest, TakeRunningReqsCreatesStableSnapshot) {
  ScheduleOutput source;
  source.schedule_id = 42;
  source.running_reqs.push_back(nullptr);
  source.executor_running_reqs.push_back(nullptr);

  ScheduleOutputGroup group(1);
  group.schedule_id = 42;
  group.TakeRunningReqs(0, source);

  EXPECT_TRUE(source.running_reqs.empty());
  EXPECT_TRUE(source.executor_running_reqs.empty());
  ASSERT_NE(group.outputs[0], nullptr);
  EXPECT_EQ(group.outputs[0]->schedule_id, 42u);
  EXPECT_EQ(group.outputs[0]->running_reqs.size(), 1u);
  EXPECT_EQ(group.outputs[0]->executor_running_reqs.size(), 1u);

  source.running_reqs.push_back(nullptr);
  EXPECT_EQ(group.outputs[0]->running_reqs.size(), 1u);
}

bool CheckRequestTarget(const std::unordered_map<std::string, TargetDescribe>& src,
                        const std::unordered_map<std::string, TargetDescribe>& dst) {
  if (src.size() != dst.size()) {
    return false;
  }
  for (const auto& [key, value] : src) {
    auto it = dst.find(key);
    if (it == dst.end()) {
      return false;
    }
    const auto& other = it->second;
    if (value.cutoff_layer != other.cutoff_layer || value.token_id != other.token_id ||
        value.slice_pos != other.slice_pos || value.token_reduce_mode != other.token_reduce_mode) {
      return false;
    }
  }
  return true;
}

ScheduleOutput BuildScheduleOutput() {
  ScheduleOutput output;
  output.schedule_id = 42;
  output.finish_req_ids = {{1, 3, 5}, {7}};

  return output;
}

TEST(ScheduleOutputTest, SerializeAndDeserializeScheduleOutput) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  ScheduleOutput src = BuildScheduleOutput();
  src.enable_profile_metrics = true;
  src.schedule_dispatch_time_ns = 123456;
  src.model_perf_config.capture_start = true;
  src.model_perf_config.capture_stop = true;
  src.model_perf_config.sync_ops = false;
  src.model_perf_config.tensor_save.enabled = true;
  src.model_perf_config.tensor_save.batch_id = "batch0";
  src.model_perf_config.tensor_save.round = 2;
  src.model_perf_config.tensor_save.output_dir = "/tmp/tensors";
  src.model_perf_config.tensor_save.format = "safetensors";
  src.model_perf_config.tensor_save.txt_elemt_size = 3;
  // live_req_ids is part of the IPC ABI and must survive the round trip.
  src.live_req_ids = {7, 8, 9};
  size_t bytes = ScheduleOutputParser::GetSerializedSize(&src);
  std::vector<uint8_t> buffer(bytes);

  size_t serialized_bytes = 0;
  Status status = ScheduleOutputParser::SerializeScheduleOutput(&src, buffer.data(), &serialized_bytes);
  EXPECT_TRUE(status.OK());
  EXPECT_GT(serialized_bytes, 0u);

  ScheduleOutput dst;
  status = ScheduleOutputParser::DeserializeScheduleOutput(buffer.data(), &dst);
  EXPECT_TRUE(status.OK());

  EXPECT_EQ(src.schedule_id, dst.schedule_id);
  EXPECT_EQ(src.enable_profile_metrics, dst.enable_profile_metrics);
  EXPECT_EQ(src.schedule_dispatch_time_ns, dst.schedule_dispatch_time_ns);
  EXPECT_EQ(src.model_perf_config.capture_start, dst.model_perf_config.capture_start);
  EXPECT_EQ(src.model_perf_config.capture_stop, dst.model_perf_config.capture_stop);
  EXPECT_EQ(src.model_perf_config.sync_ops, dst.model_perf_config.sync_ops);
  EXPECT_EQ(src.model_perf_config.tensor_save.enabled, dst.model_perf_config.tensor_save.enabled);
  EXPECT_EQ(src.model_perf_config.tensor_save.batch_id, dst.model_perf_config.tensor_save.batch_id);
  EXPECT_EQ(src.model_perf_config.tensor_save.round, dst.model_perf_config.tensor_save.round);
  EXPECT_EQ(src.model_perf_config.tensor_save.output_dir, dst.model_perf_config.tensor_save.output_dir);
  EXPECT_EQ(src.model_perf_config.tensor_save.format, dst.model_perf_config.tensor_save.format);
  EXPECT_EQ(src.model_perf_config.tensor_save.txt_elemt_size, dst.model_perf_config.tensor_save.txt_elemt_size);
  EXPECT_TRUE(CheckVectorsVector(src.finish_req_ids, dst.finish_req_ids));
  EXPECT_EQ(src.live_req_ids, dst.live_req_ids);
  EXPECT_TRUE(dst.executor_running_reqs.empty());
  EXPECT_TRUE(dst.running_req_patches.empty());
}

TEST(ScheduleOutputTest, SharedEmbeddingIpcContainsOnlyDescriptorAndRemoteTransportContainsBytes) {
#ifdef ENABLE_CUDA
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP();
#endif
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto processor = std::make_shared<DummyScheduleProcessor>();
  processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(processor);
  auto input = std::make_shared<KsanaPythonInput>();
  auto request = BuildRequest(input);
  auto infer_req = BuildInferRequest(request, 1001, false);
  infer_req->infer_stage = InferStage::kContext;
  auto pool = std::make_shared<EmbeddingStore>(1 << 20);
  auto allocation = pool->WaitAllocate({1 << 20}).front();
  ASSERT_NE(allocation, nullptr);
  auto region = std::make_shared<EmbeddingReference>(allocation->Reference());
  auto tensor = Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {512, 1024},
                                           allocation->Data(), allocation, region);
  std::memset(tensor.GetPtr<void>(), 0x3f, tensor.GetTotalBytes());
  infer_req->input_refit_embedding.pos = {1};
  infer_req->input_refit_embedding.embedding_tensors = {tensor};
  ScheduleOutput src = BuildScheduleOutput();
  src.running_reqs = {infer_req};
  ASSERT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());
  std::vector<uint8_t> buffer(2 << 20);
  size_t local_bytes = 0;
  ASSERT_TRUE(ScheduleOutputParser::SerializeScheduleOutput(&src, buffer.data(), &local_bytes).OK());
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  EXPECT_LT(local_bytes, 4096);
  ScheduleOutput local;
  ASSERT_TRUE(ScheduleOutputParser::DeserializeScheduleOutput(buffer.data(), &local).OK());
  ASSERT_EQ(local.executor_running_reqs.size(), 1);
  const auto& shared = local.executor_running_reqs[0]->input_refit_embedding.embedding_tensors.at(0);
  ASSERT_NE(shared.GetEmbeddingReference(), nullptr);
  EXPECT_EQ(shared.GetEmbeddingReference()->generation, allocation->Reference().generation);
  EXPECT_EQ(local.executor_running_reqs[0]->input_refit_embedding.pos, (std::vector<int>{1}));
  tensor.GetPtr<uint8_t>()[500] = 0x42;
  EXPECT_EQ(shared.GetPtr<uint8_t>()[500], 0x42);
#else
  EXPECT_GT(local_bytes, size_t{1} << 20);
  ScheduleOutput local;
  ASSERT_TRUE(ScheduleOutputParser::DeserializeScheduleOutput(buffer.data(), &local).OK());
  ASSERT_EQ(local.executor_running_reqs.size(), 1);
  const auto& fallback = local.executor_running_reqs[0]->input_refit_embedding.embedding_tensors.at(0);
  EXPECT_EQ(fallback.GetEmbeddingReference(), nullptr);
  EXPECT_EQ(fallback.GetPtr<uint8_t>()[500], 0x3f);
  tensor.GetPtr<uint8_t>()[500] = 0x42;
  EXPECT_EQ(fallback.GetPtr<uint8_t>()[500], 0x3f);
#endif

  size_t remote_bytes = 0;
  ASSERT_TRUE(ScheduleOutputParser::SerializeScheduleOutput(&src, buffer.data(), &remote_bytes, false).OK());
  EXPECT_GT(remote_bytes, size_t{1} << 20);
  ScheduleOutput remote;
  ASSERT_TRUE(ScheduleOutputParser::DeserializeScheduleOutput(buffer.data(), &remote).OK());
  const auto& copied = remote.executor_running_reqs[0]->input_refit_embedding.embedding_tensors.at(0);
  EXPECT_EQ(copied.GetEmbeddingReference(), nullptr);
  EXPECT_EQ(copied.GetPtr<uint8_t>()[500], 0x42);
  tensor.GetPtr<uint8_t>()[500] = 0x43;
  EXPECT_EQ(copied.GetPtr<uint8_t>()[500], 0x42);
}

#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
TEST(ScheduleOutputTest, DeserializeScheduleOutputRejectsCorruptedSharedEmbeddingReference) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto processor = std::make_shared<DummyScheduleProcessor>();
  processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(processor);

  auto input = std::make_shared<KsanaPythonInput>();
  auto request = BuildRequest(input);
  auto infer_req = BuildInferRequest(request, 1009, false);
  infer_req->infer_stage = InferStage::kContext;

  auto pool = std::make_shared<EmbeddingStore>(4096);
  auto allocation = pool->WaitAllocate({1024}).front();
  ASSERT_NE(allocation, nullptr);
  auto corrupted_region = std::make_shared<EmbeddingReference>(allocation->Reference());
  corrupted_region->offset = pool->Reference().capacity;
  auto tensor = Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {16, 32},
                                           allocation->Data(), allocation, corrupted_region);
  infer_req->input_refit_embedding.pos = {1};
  infer_req->input_refit_embedding.embedding_tensors = {tensor};

  ScheduleOutput src = BuildScheduleOutput();
  src.running_reqs = {infer_req};
  ASSERT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());
  std::vector<uint8_t> buffer(ScheduleOutputParser::GetSerializedSize(&src));
  size_t serialized_bytes = 0;
  ASSERT_TRUE(ScheduleOutputParser::SerializeScheduleOutput(&src, buffer.data(), &serialized_bytes).OK());

  ScheduleOutput dst;
  EXPECT_THROW(ScheduleOutputParser::DeserializeScheduleOutput(buffer.data(), &dst), std::invalid_argument);
}
#endif

#ifdef ENABLE_CUDA
TEST(ScheduleOutputTest, RegistersNewSharedRequestBeforeQueueing) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP();
  EmbeddingStore store(4096, false);
  auto allocation = store.WaitAllocate({4096}).front();
  auto mapped = EmbeddingStore::Map(allocation->Reference());
  auto request = std::make_shared<ExecutorInferRequest>();
  request->req_id = 1;
  request->input_refit_embedding.embedding_tensors.push_back(
      Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {2048}, mapped.get(), mapped,
                                 std::make_shared<EmbeddingReference>(allocation->Reference())));
  DispatchScheduleOutputRequest dispatch;
  dispatch.schedule_output = std::make_shared<ScheduleOutput>();
  dispatch.schedule_output->executor_running_reqs = {request};
  auto queue = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();
  auto token_queue = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();
  DispatchScheduleOutputCallable callable;
  callable.SetRecvQueues(queue, token_queue);
  ASSERT_TRUE(callable.Call(&dispatch, nullptr, nullptr).OK());
  EXPECT_EQ(queue->Get(), dispatch.schedule_output);
  cudaPointerAttributes attributes{};
  ASSERT_EQ(cudaPointerGetAttributes(&attributes, mapped.get()), cudaSuccess);
  EXPECT_EQ(attributes.type, cudaMemoryTypeHost);
}
#endif

TEST(ScheduleOutputTest, SerializeInferRequestAndPatch) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto input = std::make_shared<KsanaPythonInput>();
  auto request = BuildRequest(input);
  auto full_req = BuildInferRequest(request, 1001, false);
  full_req->need_recreate_generator = true;
  auto patch_req = BuildInferRequest(request, 1002, true);
  // pd_v2 split-fuse: default is true; set false to prove the non-default
  // value survives both the full-req and patch serialize/deserialize paths.
  full_req->is_last_prefill_step = false;
  patch_req->is_last_prefill_step = false;
  full_req->pd_v2.decode_topology.attn_tp_decode = 2;
  full_req->pd_v2.decode_topology.attn_dp_group_id = 3;
  full_req->pd_v2.decode_topology.element_size = 128;
  full_req->pd_v2.decode_topology.cached_block_count = 1;
  full_req->pd_v2.decode_topology.decode_prefix_cache_offset = 4;
  full_req->pd_v2.decode_topology.kv_block_ids = {9, 10};
  pd_v2::DecodeStagePlacementLite topo_st;
  topo_st.stage_idx = 0;
  topo_st.layer_lo = 0;
  topo_st.layer_hi = 7;
  topo_st.nextn_lo = 8;
  topo_st.nextn_hi = 9;
  topo_st.node_layer_num = 10;
  topo_st.inference_addr = "decode-pp0";
  topo_st.block_size = 1280;
  topo_st.kv_pool_base_va = {0x1000, 0x2000};
  full_req->pd_v2.decode_topology.stages.push_back(topo_st);
  patch_req->forwarding_tokens = {901, 903};
  patch_req->kv_cache_blocks = {31, 33};
  patch_req->kv_cached_token_num = 3;
  patch_req->forwarding_tokens_draft_num = 2;
  patch_req->sampling_token_num = 4;
  patch_req->prefix_cache_len = 11;
  patch_req->infer_stage = InferStage::kContext;
  patch_req->step = 1;

  ScheduleOutput src = BuildScheduleOutput();
  src.running_reqs = {full_req, patch_req};

  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());

  size_t bytes = ScheduleOutputParser::GetSerializedSize(&src);
  std::vector<uint8_t> buffer(bytes);

  size_t serialized_bytes = 0;
  Status status = ScheduleOutputParser::SerializeScheduleOutput(&src, buffer.data(), &serialized_bytes);
  EXPECT_TRUE(status.OK());

  ScheduleOutput dst;
  status = ScheduleOutputParser::DeserializeScheduleOutput(buffer.data(), &dst);
  EXPECT_TRUE(status.OK());

  ASSERT_EQ(dst.executor_running_reqs.size(), 1u);
  ASSERT_EQ(dst.running_req_patches.size(), 1u);

  const auto& exec_req = dst.executor_running_reqs[0];
  EXPECT_EQ(exec_req->req_id, full_req->req_id);
  EXPECT_EQ(exec_req->internal_warmup, full_req->internal_warmup);
  EXPECT_EQ(exec_req->logits_custom_length, full_req->logits_custom_length);
  EXPECT_EQ(exec_req->last_step_token_num, full_req->last_step_token_num);
  EXPECT_EQ(exec_req->input_tokens, full_req->input_tokens);
  EXPECT_EQ(exec_req->mrotary_embedding_pos_offset, full_req->mrotary_embedding_pos_offset);
  EXPECT_EQ(exec_req->xdrotary_embedding_pos_offset, full_req->xdrotary_embedding_pos_offset);
  EXPECT_EQ(exec_req->output_tokens, full_req->output_tokens);
  EXPECT_EQ(exec_req->spec_state.draft_tokens.mtp, full_req->draft_tokens.mtp);
  EXPECT_EQ(exec_req->spec_state.accepted_tokens, full_req->accepted_tokens);
  EXPECT_EQ(exec_req->spec_state.forwarding_tokens_draft_num, full_req->forwarding_tokens_draft_num);
  EXPECT_EQ(exec_req->generated_tokens, full_req->generated_tokens);
  EXPECT_EQ(exec_req->forwarding_tokens, full_req->forwarding_tokens);
  EXPECT_EQ(exec_req->sampling_result_tokens, full_req->sampling_result_tokens);
  EXPECT_EQ(exec_req->kv_cache_blocks, full_req->kv_cache_blocks);
  EXPECT_EQ(exec_req->mamba_kv_cache_block_id, full_req->mamba_kv_cache_block_id);
  EXPECT_EQ(exec_req->block_token_num, full_req->block_token_num);
  EXPECT_EQ(exec_req->logits_offset, full_req->logits_offset);
  EXPECT_EQ(exec_req->prefix_cache_len, full_req->prefix_cache_len);
  EXPECT_EQ(exec_req->infer_stage, full_req->infer_stage);
  EXPECT_EQ(exec_req->step, full_req->step);
  EXPECT_EQ(exec_req->kv_cached_token_num, full_req->kv_cached_token_num);
  EXPECT_EQ(exec_req->is_last_prefill_step, full_req->is_last_prefill_step);  // pd_v2 split-fuse
  EXPECT_FALSE(exec_req->is_last_prefill_step);
  EXPECT_EQ(exec_req->kv_comm_group_key, full_req->kv_comm_group_key);
  EXPECT_EQ(exec_req->attn_dp_group_id, full_req->attn_dp_group_id);
  EXPECT_EQ(exec_req->sampling_token_num, full_req->sampling_token_num);
  EXPECT_EQ(exec_req->incremental_decoded_str, full_req->incremental_decoded_str);
  EXPECT_EQ(exec_req->need_create_generator, full_req->need_recreate_generator);
  EXPECT_EQ(exec_req->structured_generator_config.constraint_type,
            full_req->structured_generator_config.constraint_type);
  EXPECT_EQ(exec_req->structured_generator_config.constraint_spec,
            full_req->structured_generator_config.constraint_spec);
  EXPECT_TRUE(CheckRequestTarget(full_req->request_target, exec_req->request_target));
  EXPECT_EQ(exec_req->sampling_config.topk, full_req->sampling_config.topk);
  EXPECT_EQ(exec_req->sampling_config.temperature, full_req->sampling_config.temperature);
  EXPECT_EQ(exec_req->sampling_config.stop_token_ids, full_req->sampling_config.stop_token_ids);
  EXPECT_EQ(exec_req->sampling_config.structural_tag, full_req->sampling_config.structural_tag);
  EXPECT_EQ(exec_req->sampling_config.enable_structured_output, full_req->sampling_config.enable_structured_output);
  EXPECT_EQ(exec_req->pd_v2_decode_topology.attn_tp_decode, 2u);
  EXPECT_EQ(exec_req->pd_v2_decode_topology.attn_dp_group_id, 3u);
  EXPECT_EQ(exec_req->pd_v2_decode_topology.element_size, 128u);
  EXPECT_EQ(exec_req->pd_v2_decode_topology.cached_block_count, 1u);
  EXPECT_EQ(exec_req->pd_v2_decode_topology.decode_prefix_cache_offset, 4u);
  EXPECT_EQ(exec_req->pd_v2_decode_topology.kv_block_ids, (std::vector<int>{9, 10}));
  ASSERT_EQ(exec_req->pd_v2_decode_topology.stages.size(), 1u);
  EXPECT_EQ(exec_req->pd_v2_decode_topology.stages[0].inference_addr, "decode-pp0");
  EXPECT_EQ(exec_req->pd_v2_decode_topology.stages[0].block_size, 1280u);
  EXPECT_EQ(exec_req->pd_v2_decode_topology.stages[0].kv_pool_base_va, (std::vector<uint64_t>{0x1000, 0x2000}));

  const auto& patch = dst.running_req_patches[0];
  EXPECT_EQ(patch->req_id, patch_req->req_id);
  EXPECT_EQ(patch->delta_forwarding_tokens, patch_req->forwarding_tokens);
  EXPECT_EQ(patch->forwarding_tokens_offset, 0u);
  EXPECT_EQ(patch->forwarding_tokens_draft_num, patch_req->forwarding_tokens_draft_num);
  EXPECT_EQ(patch->kv_cached_token_num, patch_req->kv_cached_token_num);
  EXPECT_EQ(patch->prefix_cache_len, patch_req->prefix_cache_len);
  EXPECT_EQ(patch->delta_kv_cache_blocks, patch_req->kv_cache_blocks);
  EXPECT_EQ(patch->mamba_kv_cache_block_id, patch_req->mamba_kv_cache_block_id);
  EXPECT_EQ(patch->kv_cache_blocks_offset, 0u);
  EXPECT_EQ(patch->infer_stage, patch_req->infer_stage);
  EXPECT_EQ(patch->step, patch_req->step);
  EXPECT_EQ(patch->sampling_token_num, patch_req->sampling_token_num);
  EXPECT_EQ(patch->is_last_prefill_step, patch_req->is_last_prefill_step);  // pd_v2 split-fuse
  EXPECT_FALSE(patch->is_last_prefill_step);
}

// DeepSeek-V4 SWA + c128/c4/c4-indexer transfer targets, folded into the PP
// DecodeTopology/stages model, round-trip through the full InferRequest (engine)
// → ExecutorInferRequest (executor) serialization. Covers SerializeInferRequests
// (schedule_output.cpp topology block) and DeserializeInferRequests, including
// the per-rank state_targets loop and the disabled-compressor-slot (id=-1) case.
TEST(ScheduleOutputTest, SerializePdV2DecodeTopologyRoundTrip) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto input = std::make_shared<KsanaPythonInput>();
  auto request = BuildRequest(input);
  auto full_req = BuildInferRequest(request, 3001, /*patch_transfer=*/false);

  // Single-stage decode topology with two attn-TP ranks. Topology-level fields
  // carry the SWA block ids / cached counts; per-rank physical VAs + compressor
  // slot targets live in the stage's kv_pool_base_va[] / state_targets[].
  pd_v2::DecodeTopologyLite topo;
  topo.attn_tp_decode = 2;
  topo.attn_dp_group_id = 7;
  topo.element_size = 2;
  topo.cached_block_count = 4;
  topo.decode_prefix_cache_offset = 3;
  topo.kv_block_ids = {10, 11, 12};
  topo.swa_kv_block_ids = {20, 21};
  topo.swa_block_idx_offsets = {10, 11};
  topo.swa_cached_block_count = 1;
  // pd_v2 PP cross-stage: the chief-chosen compressor slot. This topology-level scalar is
  // the ONLY carrier of K to a remote PP worker (the per-stage state_targets slot is set
  // only in the Prefill-bound topology), so its round-trip must be asserted explicitly.
  topo.pd_v2_compressor_slot = 11;

  pd_v2::DecodeStagePlacementLite stage;
  stage.stage_idx = 0;
  stage.layer_lo = 0;
  stage.layer_hi = 3;
  stage.nextn_lo = 1;
  stage.nextn_hi = 0;
  stage.node_layer_num = 4;
  stage.inference_addr = "dec-engine:12345";
  stage.block_size = 512;
  stage.kv_pool_base_va = {0xABCD0000ull, 0xDCBA0000ull};
  // Non-uniform per-layer KV: prefix-sum byte offsets of this stage's 4 layers
  // inside one block (last entry == block_size). The Prefill dispatcher addresses
  // each layer through this table, so losing it in the engine→executor hop would
  // silently fall the request back to a stride that does not exist for this model.
  stage.layer_offsets = {0, 0, 128, 384, 512};

  // rank 0: full transfer (SWA + c128 + c4 + c4-indexer all enabled).
  pd_v2::DecodeRankStateTargetLite s0;
  s0.swa_kv_pool_base_va = 0x11110000ull;
  s0.c128_state_base_va = 0x22220000ull;
  s0.decode_compressor_slot_id = 5;
  s0.c128_slot_stride_bytes = 256;
  s0.c4_state_base_va = 0x33330000ull;
  s0.c4_slot_stride_bytes = 128;
  s0.c4_indexer_state_base_va = 0x44440000ull;
  s0.c4_indexer_slot_stride_bytes = 64;

  // rank 1: compressor-slot transfer disabled (id=-1).
  pd_v2::DecodeRankStateTargetLite s1;
  s1.swa_kv_pool_base_va = 0x55550000ull;
  s1.c128_state_base_va = 0x66660000ull;
  s1.decode_compressor_slot_id = -1;
  s1.c128_slot_stride_bytes = 0;
  s1.c4_state_base_va = 0x77770000ull;
  s1.c4_slot_stride_bytes = 32;
  s1.c4_indexer_state_base_va = 0x88880000ull;
  s1.c4_indexer_slot_stride_bytes = 16;

  stage.state_targets = {s0, s1};
  topo.stages = {stage};
  full_req->pd_v2.decode_topology = topo;

  ScheduleOutput src = BuildScheduleOutput();
  src.running_reqs = {full_req};

  // Serialize reads running_reqs_full, which SnapshotTransferState populates
  // from running_reqs (patch_transfer=false → full transfer here).
  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());

  size_t bytes = ScheduleOutputParser::GetSerializedSize(&src);
  std::vector<uint8_t> buffer(bytes);
  size_t serialized_bytes = 0;
  Status status = ScheduleOutputParser::SerializeScheduleOutput(&src, buffer.data(), &serialized_bytes);
  EXPECT_TRUE(status.OK());

  ScheduleOutput dst;
  status = ScheduleOutputParser::DeserializeScheduleOutput(buffer.data(), &dst);
  EXPECT_TRUE(status.OK());

  ASSERT_EQ(dst.executor_running_reqs.size(), 1u);
  const auto& exec_req = dst.executor_running_reqs[0];

  const auto& dtopo = exec_req->pd_v2_decode_topology;
  EXPECT_EQ(dtopo.attn_tp_decode, 2u);
  EXPECT_EQ(dtopo.attn_dp_group_id, 7u);
  EXPECT_EQ(dtopo.element_size, 2ull);
  EXPECT_EQ(dtopo.cached_block_count, 4u);
  EXPECT_EQ(dtopo.decode_prefix_cache_offset, 3u);
  EXPECT_EQ(dtopo.kv_block_ids, (std::vector<int>{10, 11, 12}));
  EXPECT_EQ(dtopo.swa_kv_block_ids, (std::vector<int>{20, 21}));
  EXPECT_EQ(dtopo.swa_block_idx_offsets, (std::vector<uint32_t>{10, 11}));
  EXPECT_EQ(dtopo.swa_cached_block_count, 1u);
  EXPECT_EQ(dtopo.pd_v2_compressor_slot, 11);

  ASSERT_EQ(dtopo.stages.size(), 1u);
  const auto& dstage = dtopo.stages[0];
  EXPECT_EQ(dstage.stage_idx, 0u);
  EXPECT_EQ(dstage.layer_hi, 3u);
  EXPECT_EQ(dstage.node_layer_num, 4u);
  EXPECT_EQ(dstage.inference_addr, "dec-engine:12345");
  EXPECT_EQ(dstage.block_size, 512ull);
  ASSERT_EQ(dstage.kv_pool_base_va.size(), 2u);
  EXPECT_EQ(dstage.kv_pool_base_va[0], 0xABCD0000ull);
  EXPECT_EQ(dstage.kv_pool_base_va[1], 0xDCBA0000ull);
  EXPECT_EQ(dstage.layer_offsets, (std::vector<uint64_t>{0, 0, 128, 384, 512}));

  ASSERT_EQ(dstage.state_targets.size(), 2u);
  const auto& dt0 = dstage.state_targets[0];
  EXPECT_EQ(dt0.swa_kv_pool_base_va, 0x11110000ull);
  EXPECT_EQ(dt0.c128_state_base_va, 0x22220000ull);
  EXPECT_EQ(dt0.decode_compressor_slot_id, 5);
  EXPECT_EQ(dt0.c128_slot_stride_bytes, 256ull);
  EXPECT_EQ(dt0.c4_state_base_va, 0x33330000ull);
  EXPECT_EQ(dt0.c4_slot_stride_bytes, 128ull);
  EXPECT_EQ(dt0.c4_indexer_state_base_va, 0x44440000ull);
  EXPECT_EQ(dt0.c4_indexer_slot_stride_bytes, 64ull);

  const auto& dt1 = dstage.state_targets[1];
  EXPECT_EQ(dt1.swa_kv_pool_base_va, 0x55550000ull);
  EXPECT_EQ(dt1.c128_state_base_va, 0x66660000ull);
  EXPECT_EQ(dt1.decode_compressor_slot_id, -1);
  EXPECT_EQ(dt1.c128_slot_stride_bytes, 0ull);
  EXPECT_EQ(dt1.c4_state_base_va, 0x77770000ull);
  EXPECT_EQ(dt1.c4_slot_stride_bytes, 32ull);
  EXPECT_EQ(dt1.c4_indexer_state_base_va, 0x88880000ull);
  EXPECT_EQ(dt1.c4_indexer_slot_stride_bytes, 16ull);
}

// =============================================================================
// build-ahead 相关：IsLaunchable(max_depth) / LaunchScheduleOutput placeholder / 序列化快照
// =============================================================================

// InferRequest 持有 Request 内部字段的引用；测试夹具须同时 pin 住 request 与 infer_req 生命周期。
struct DecodeReadyInferRequestFixture {
  std::shared_ptr<KsanaPythonInput> input;
  std::shared_ptr<Request> request;
  std::shared_ptr<InferRequest> infer_req;
};

// 构造已进入 decode 稳态的 InferRequest（prefill 已 retire，inflight_count_=0）。
DecodeReadyInferRequestFixture BuildDecodeReadyInferRequest(int64_t req_id, int first_decoded_token = 10) {
  auto input = std::make_shared<KsanaPythonInput>();
  input->input_tokens = {1, 2, 3};
  auto ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, ctx);
  auto req = std::make_shared<InferRequest>(request, 0);
  req->req_id = req_id;
  req->output_tokens = {1, 2, 3};
  req->ResetPrefillingTokens();

  ScheduleTaskWorkload prefill_wl;
  prefill_wl.prefill_token_num = 3;
  prefill_wl.prefill_start_offset = 0;
  prefill_wl.sampling_token_num = 1;
  req->SetPlanningWorkload(prefill_wl);
  req->SetPlanningTask();
  req->LaunchPlanningTask();
  req->generated_tokens = {first_decoded_token};
  req->UpdateAfterInflightTaskFinished();
  req->ResetInflightTask();
  EXPECT_EQ(req->infer_stage, InferStage::kDecode);
  EXPECT_EQ(req->GetInflightCount(), 0u);
  return {input, request, req};
}

void ArmDecodePlanningWorkload(const std::shared_ptr<InferRequest>& req) {
  ScheduleTaskWorkload wl;
  wl.generated_token_num = 1;
  wl.draft_token_num = 0;
  wl.sampling_token_num = 1;
  req->SetPlanningWorkload(wl);
}

TEST(ScheduleOutputTest, IsLaunchableRespectsMaxDepth) {
  auto fixture = BuildDecodeReadyInferRequest(/*req_id=*/2001);
  auto& req = fixture.infer_req;
  ScheduleOutput output;
  output.running_reqs = {req};

  // 无 inflight 时 slow / fast 均可 launch
  EXPECT_TRUE(output.IsLaunchable(/*max_depth=*/1));
  EXPECT_TRUE(output.IsLaunchable(/*max_depth=*/2));

  // 第一次 decode launch（无 placeholder）
  ArmDecodePlanningWorkload(req);
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);
  ASSERT_EQ(req->GetInflightCount(), 1u);

  // max_depth=1 已满；max_depth=2 仍可再 push 一步
  EXPECT_FALSE(output.IsLaunchable(/*max_depth=*/1));
  EXPECT_TRUE(output.IsLaunchable(/*max_depth=*/2));

  // 第二次 launch（build-ahead placeholder 步）
  req->generated_tokens.clear();
  ArmDecodePlanningWorkload(req);
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);
  ASSERT_EQ(req->GetInflightCount(), 2u);
  EXPECT_FALSE(output.IsLaunchable(/*max_depth=*/2));
}

TEST(ScheduleOutputTest, LaunchScheduleOutputUsesPlaceholderWhenInflight) {
  auto fixture = BuildDecodeReadyInferRequest(/*req_id=*/2002, /*first_decoded_token=*/42);
  auto& req = fixture.infer_req;
  ScheduleOutput output;
  output.running_reqs = {req};

  // 首步 decode：无在飞 step，末位应为真实 token
  output.schedule_id = 10;
  ArmDecodePlanningWorkload(req);
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);
  EXPECT_NE(req->forwarding_tokens.back(), InferRequest::kFastPathPlaceholderTokenId);
  EXPECT_EQ(output.req_serialization_snapshots[req->req_id].forwarding_tokens.back(), 42);

  // 二步 decode：已有 inflight，末位写 placeholder
  output.schedule_id = 12;
  req->generated_tokens.clear();
  ArmDecodePlanningWorkload(req);
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);
  EXPECT_EQ(req->forwarding_tokens.back(), InferRequest::kFastPathPlaceholderTokenId);
  EXPECT_EQ(output.req_serialization_snapshots[req->req_id].forwarding_tokens.back(),
            InferRequest::kFastPathPlaceholderTokenId);
  ASSERT_EQ(output.build_ahead_dependencies.size(), 1u);
  EXPECT_EQ(output.build_ahead_dependencies[0], std::make_pair(req->req_id, size_t{10}));
}

TEST(ScheduleOutputTest, SplitPrefillBuildAheadDoesNotCreatePlaceholder) {
  auto input = std::make_shared<KsanaPythonInput>();
  input->input_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  auto ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, ctx);
  auto req = std::make_shared<InferRequest>(request, 0);
  req->req_id = 2022;
  req->output_tokens = input->input_tokens;
  req->ResetPrefillingTokens();

  ScheduleOutput output;
  output.running_reqs = {req};
  for (size_t step = 0; step < 2; ++step) {
    ScheduleTaskWorkload workload;
    workload.prefill_start_offset = step * 4;
    workload.prefill_token_num = 4;
    workload.sampling_token_num = 0;
    req->SetPlanningWorkload(workload);
    output.schedule_id = 20 + step;
    output.SetPlanningTask();
    output.LaunchScheduleOutput(/*max_depth=*/2);
  }

  EXPECT_EQ(req->GetInflightCount(), 2u);
  EXPECT_EQ(req->forwarding_tokens.back(), 8);
  EXPECT_NE(req->forwarding_tokens.back(), InferRequest::kFastPathPlaceholderTokenId);
  EXPECT_TRUE(output.build_ahead_dependencies.empty());
}

TEST(ScheduleOutputTest, SerializesExactBuildAheadDependency) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto fixture = BuildDecodeReadyInferRequest(/*req_id=*/2021, /*first_decoded_token=*/31);
  auto& req = fixture.infer_req;
  ScheduleOutput output;
  output.running_reqs = {req};
  output.schedule_id = 4;
  ArmDecodePlanningWorkload(req);
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);

  output.schedule_id = 9;
  req->generated_tokens.clear();
  ArmDecodePlanningWorkload(req);
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);

  std::vector<uint8_t> buffer(ScheduleOutputParser::GetSerializedSize(&output));
  size_t bytes = 0;
  ASSERT_TRUE(ScheduleOutputParser::SerializeScheduleOutput(&output, buffer.data(), &bytes).OK());
  ScheduleOutput dst;
  ASSERT_TRUE(ScheduleOutputParser::DeserializeScheduleOutput(buffer.data(), &dst).OK());
  ASSERT_EQ(dst.build_ahead_dependencies.size(), 1u);
  EXPECT_EQ(dst.build_ahead_dependencies[0], std::make_pair(req->req_id, size_t{4}));
}

TEST(ScheduleOutputTest, CompactBuildAheadTokenSkipsFullPayload) {
  ScheduleOutput src;
  src.schedule_id = 17;
  src.build_ahead_tokens = {{101, 7}, {202, 9}};
  src.build_ahead_dependencies = {{303, 11}};

  const size_t capacity = ScheduleOutputParser::GetSerializedSize(&src);
  EXPECT_EQ(capacity, 2 * sizeof(uint32_t) + 2 * sizeof(size_t) + 2 * sizeof(std::pair<int64_t, int>));
  std::vector<uint8_t> buffer(capacity);
  size_t bytes = 0;
  ASSERT_TRUE(ScheduleOutputParser::SerializeScheduleOutput(&src, buffer.data(), &bytes).OK());
  EXPECT_EQ(bytes, capacity);

  ScheduleOutput dst;
  dst.running_reqs.push_back(nullptr);
  dst.executor_running_reqs.push_back(nullptr);
  dst.running_reqs_full.push_back(nullptr);
  dst.running_req_patches.push_back(nullptr);
  dst.build_ahead_dependencies.emplace_back(303, 11);
  ASSERT_TRUE(ScheduleOutputParser::DeserializeScheduleOutput(buffer.data(), &dst).OK());
  EXPECT_EQ(dst.schedule_id, src.schedule_id);
  EXPECT_EQ(dst.build_ahead_tokens, src.build_ahead_tokens);
  EXPECT_TRUE(dst.build_ahead_dependencies.empty());
  EXPECT_TRUE(dst.running_reqs.empty());
  EXPECT_TRUE(dst.executor_running_reqs.empty());
  EXPECT_TRUE(dst.running_reqs_full.empty());
  EXPECT_TRUE(dst.running_req_patches.empty());
}

TEST(ScheduleOutputTest, LaunchSnapshotsMambaKvCacheBlockId) {
  auto fixture = BuildDecodeReadyInferRequest(/*req_id=*/2012);
  auto& req = fixture.infer_req;
  req->mamba_kv_cache_block_id = 9;
  ScheduleOutput output;
  output.running_reqs = {req};

  ArmDecodePlanningWorkload(req);
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);

  const auto& snapshot = output.req_serialization_snapshots.at(req->req_id);
  EXPECT_EQ(snapshot.mamba_kv_cache_block_id, 9);
}

// 多 req 各自独立 snapshot：后续 launch 只覆盖对应 req_id 的条目。
TEST(ScheduleOutputTest, PerReqSnapshotsIndependentAcrossLaunches) {
  auto fixture_a = BuildDecodeReadyInferRequest(/*req_id=*/2004, /*first_decoded_token=*/11);
  auto fixture_b = BuildDecodeReadyInferRequest(/*req_id=*/2005, /*first_decoded_token=*/22);
  auto& req_a = fixture_a.infer_req;
  auto& req_b = fixture_b.infer_req;
  ScheduleOutput output;
  output.running_reqs = {req_a, req_b};

  ArmDecodePlanningWorkload(req_a);
  ArmDecodePlanningWorkload(req_b);
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);

  const auto snap_a_1 = output.req_serialization_snapshots[req_a->req_id].forwarding_tokens;
  const auto snap_b_1 = output.req_serialization_snapshots[req_b->req_id].forwarding_tokens;
  ASSERT_FALSE(snap_a_1.empty());
  ASSERT_FALSE(snap_b_1.empty());
  EXPECT_EQ(snap_a_1.back(), 11);
  EXPECT_EQ(snap_b_1.back(), 22);

  // 仅 req_a 进入第二步 placeholder launch（req_b 本步不 schedule，snapshot 应保持第一步）
  req_a->generated_tokens.clear();
  ArmDecodePlanningWorkload(req_a);
  output.running_reqs = {req_a};
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);

  EXPECT_EQ(output.req_serialization_snapshots[req_a->req_id].forwarding_tokens.back(),
            InferRequest::kFastPathPlaceholderTokenId);
  // req_b 未再 launch，snapshot 保持第一步
  EXPECT_EQ(output.req_serialization_snapshots[req_b->req_id].forwarding_tokens, snap_b_1);
}

TEST(ScheduleOutputTest, SerializePreferSnapshotOverLiveForwardingTokens) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto fixture = BuildDecodeReadyInferRequest(/*req_id=*/2003, /*first_decoded_token=*/77);
  auto& req = fixture.infer_req;
  ScheduleOutput output;
  output.running_reqs = {req};
  output.schedule_id = 99;

  ArmDecodePlanningWorkload(req);
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);

  const std::vector<int> snap_fwd = output.req_serialization_snapshots[req->req_id].forwarding_tokens;
  ASSERT_FALSE(snap_fwd.empty());
  EXPECT_EQ(snap_fwd.back(), 77);
  EXPECT_EQ(output.req_serialization_snapshots[req->req_id].infer_stage, InferStage::kDecode);

  // 模拟后续 schedule 步污染 live 字段；本 output 序列化应仍读 launch 时刻快照
  req->forwarding_tokens.push_back(InferRequest::kFastPathPlaceholderTokenId);
  req->forwarding_tokens.push_back(99999);
  req->infer_stage = InferStage::kContext;

  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(&output).OK());

  size_t bytes = ScheduleOutputParser::GetSerializedSize(&output);
  std::vector<uint8_t> buffer(bytes);
  size_t serialized_bytes = 0;
  Status status = ScheduleOutputParser::SerializeScheduleOutput(&output, buffer.data(), &serialized_bytes);
  EXPECT_TRUE(status.OK());

  ScheduleOutput dst;
  status = ScheduleOutputParser::DeserializeScheduleOutput(buffer.data(), &dst);
  EXPECT_TRUE(status.OK());
  ASSERT_EQ(dst.executor_running_reqs.size(), 1u);
  EXPECT_EQ(dst.executor_running_reqs[0]->forwarding_tokens, snap_fwd);
  EXPECT_NE(dst.executor_running_reqs[0]->forwarding_tokens.back(), InferRequest::kFastPathPlaceholderTokenId);
  EXPECT_EQ(dst.executor_running_reqs[0]->infer_stage, InferStage::kDecode);
}

TEST(ScheduleOutputTest, SplitFuseIsLastPrefillStepPrefersSnapshotOverLive) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto fixture = BuildDecodeReadyInferRequest(/*req_id=*/2020, /*first_decoded_token=*/55);
  auto& req = fixture.infer_req;
  ScheduleOutput output;
  output.running_reqs = {req};
  output.schedule_id = 123;

  // step N: 非末 prefill chunk。
  req->is_last_prefill_step = false;
  ArmDecodePlanningWorkload(req);
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);
  EXPECT_FALSE(output.req_serialization_snapshots[req->req_id].is_last_prefill_step);

  // step N+1 抢先覆写 live 字段为末 chunk。
  req->is_last_prefill_step = true;

  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(&output).OK());

  size_t bytes = ScheduleOutputParser::GetSerializedSize(&output);
  std::vector<uint8_t> buffer(bytes);
  size_t serialized_bytes = 0;
  Status status = ScheduleOutputParser::SerializeScheduleOutput(&output, buffer.data(), &serialized_bytes);
  EXPECT_TRUE(status.OK());

  ScheduleOutput dst;
  status = ScheduleOutputParser::DeserializeScheduleOutput(buffer.data(), &dst);
  EXPECT_TRUE(status.OK());
  ASSERT_EQ(dst.executor_running_reqs.size(), 1u);
  // Executor 端读到的是 step N 的快照值 (false)，不是被污染的 live (true)。
  EXPECT_FALSE(dst.executor_running_reqs[0]->is_last_prefill_step);
}

// stopped req 不参与 inflight capacity 检查，与 EventDrivenStateTest 语义对齐。
TEST(ScheduleOutputTest, IsLaunchableSkipsStoppedReqAtMaxDepth) {
  auto active_fixture = BuildDecodeReadyInferRequest(/*req_id=*/2010);
  auto stopped_fixture = BuildDecodeReadyInferRequest(/*req_id=*/2011);
  auto& active = active_fixture.infer_req;
  auto& stopped = stopped_fixture.infer_req;
  stopped->Stop();

  ScheduleOutput output;
  output.running_reqs = {active, stopped};

  ArmDecodePlanningWorkload(active);
  output.SetPlanningTask();
  output.LaunchScheduleOutput(/*max_depth=*/2);
  ASSERT_EQ(active->GetInflightCount(), 1u);

  // active 在 max_depth=2 下仍可再 launch；stopped 已满 inflight 也不应阻塞。
  EXPECT_TRUE(output.IsLaunchable(/*max_depth=*/2));
}

TEST(ScheduleOutputTest, SnapshotTransferStateIncremental) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto input = std::make_shared<KsanaPythonInput>();
  auto request = BuildRequest(input);
  auto patch_req = BuildInferRequest(request, 2001, true);
  patch_req->forwarding_tokens = {10, 11, 12, 13, 14, 15, 16, 17};
  patch_req->kv_cache_blocks = {101, 102, 103, 104};
  patch_req->kv_cached_token_num = 8;
  patch_req->forwarding_tokens_synced_num = 5;

  ScheduleOutput src;
  src.running_reqs = {patch_req};
  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());

  EXPECT_TRUE(src.running_reqs_full.empty());
  ASSERT_EQ(src.running_req_patches.size(), 1u);
  const auto& patch = src.running_req_patches[0];
  EXPECT_EQ(patch->forwarding_tokens_offset, 5u);
  EXPECT_EQ(patch->delta_forwarding_tokens, (std::vector<int>{15, 16, 17}));
  // kv_cache_blocks are always transferred in full.
  EXPECT_EQ(patch->kv_cache_blocks_offset, 0u);
  EXPECT_EQ(patch->delta_kv_cache_blocks, (std::vector<int>{101, 102, 103, 104}));

  // synced_num must advance to full size so next step snapshots only the new tail.
  EXPECT_EQ(patch_req->forwarding_tokens_synced_num, patch_req->forwarding_tokens.size());
}

// Draft-token rejection shrinks the confirmed prefix (kv_cached_token_num) below
// the number of tokens already synced: the offset must be clamped back to
// kv_cached_token_num and the tail re-sent from that safe prefix.
TEST(ScheduleOutputTest, SnapshotTransferStateClampsOffsetOnDraftRejection) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto input = std::make_shared<KsanaPythonInput>();
  auto request = BuildRequest(input);
  auto patch_req = BuildInferRequest(request, 2002, true);
  // Last step synced 8 tokens (5 confirmed + 3 drafts); this step the 3 drafts
  // were rejected, so only the 5-token prefix is still valid.
  patch_req->forwarding_tokens = {10, 11, 12, 13, 14, 15, 16, 17};
  patch_req->kv_cache_blocks = {101, 102, 103, 104};
  patch_req->kv_cached_token_num = 5;
  patch_req->forwarding_tokens_synced_num = 8;

  ScheduleOutput src;
  src.running_reqs = {patch_req};
  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());

  EXPECT_TRUE(src.running_reqs_full.empty());
  ASSERT_EQ(src.running_req_patches.size(), 1u);
  const auto& patch = src.running_req_patches[0];
  // Offset falls back from synced_num=8 to the safe prefix kv_cached_token_num=5.
  EXPECT_EQ(patch->forwarding_tokens_offset, 5u);
  // Tokens 15..17 are re-sent although already synced: the executor must drop
  // the stale tail beyond the new offset before applying the delta.
  EXPECT_EQ(patch->delta_forwarding_tokens, (std::vector<int>{15, 16, 17}));

  EXPECT_EQ(patch_req->forwarding_tokens_synced_num, patch_req->forwarding_tokens.size());
}

// Full transfer serializes the launch-time snapshot's forwarding_tokens (or the
// live vector when no snapshot exists). The synced num must advance to that
// serialized token count, otherwise the first patch after a full transfer
// resends the whole prompt: offset = min(0, kv_cached_token_num, size) = 0 hits
// the executor's full-replace branch.
TEST(ScheduleOutputTest, SnapshotTransferStateAdvancesSyncedNumAfterFullTransfer) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto input = std::make_shared<KsanaPythonInput>();
  auto request = BuildRequest(input);

  // req_a: full transfer with a snapshot; the live vector was already extended
  // by a later launch, the snapshot is what SerializeInferRequests sends.
  auto req_a = BuildInferRequest(request, 2201, /*patch_transfer=*/false);
  req_a->forwarding_tokens = {10, 11, 12, 13, 999};
  req_a->forwarding_tokens_synced_num = 0;  // reset by SetInferRequestTransferMode

  // req_b: full transfer without a snapshot → the live vector is serialized.
  auto req_b = BuildInferRequest(request, 2202, /*patch_transfer=*/false);
  req_b->forwarding_tokens = {20, 21, 22};
  req_b->forwarding_tokens_synced_num = 0;

  ScheduleOutput src;
  src.running_reqs = {req_a, req_b};

  auto& snap_a = src.req_serialization_snapshots[req_a->req_id];
  snap_a.forwarding_tokens = {10, 11, 12, 13};
  snap_a.patch_transfer = false;
  snap_a.patch_transfer_populated = true;

  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());

  ASSERT_EQ(src.running_reqs_full.size(), 2u);
  EXPECT_TRUE(src.running_req_patches.empty());

  // Snapshot token count (4), not the polluted live size (5), not 0.
  EXPECT_EQ(req_a->forwarding_tokens_synced_num, 4u);
  // No snapshot → live vector size.
  EXPECT_EQ(req_b->forwarding_tokens_synced_num, 3u);
}

// Fast-path safety: the previous schedule's full transfer advanced synced_num
// to the prompt length; this schedule launched before the prefill finished
// (kv_cached_token_num still 0), so the offset must clamp back to 0 and the
// whole vector is resent from the safe prefix instead of assuming the executor
// can merge starting from the prompt tail.
TEST(ScheduleOutputTest, SnapshotTransferStateClampsOffsetWhilePrefillInFlight) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto input = std::make_shared<KsanaPythonInput>();
  auto request = BuildRequest(input);
  auto patch_req = BuildInferRequest(request, 2203, true);
  // Prompt of 4 tokens was full-transferred by the previous schedule...
  patch_req->forwarding_tokens = {10, 11, 12, 13};
  patch_req->kv_cache_blocks = {101, 102};
  // ...but its prefill has not completed yet (fast path, max_depth=2).
  patch_req->kv_cached_token_num = 0;
  patch_req->forwarding_tokens_synced_num = 4;

  ScheduleOutput src;
  src.running_reqs = {patch_req};
  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());

  EXPECT_TRUE(src.running_reqs_full.empty());
  ASSERT_EQ(src.running_req_patches.size(), 1u);
  const auto& patch = src.running_req_patches[0];
  EXPECT_EQ(patch->forwarding_tokens_offset, 0u);
  EXPECT_EQ(patch->delta_forwarding_tokens, (std::vector<int>{10, 11, 12, 13}));
}

// The full/patch split must prefer the snapshot's patch_transfer decision
// (written by ModelDriver::SetInferRequestTransferMode into the per-schedule
// req_serialization_snapshots) over the live req field, which a later schedule
// step may clobber before this schedule's IPC serialization runs. Also proves
// the patch payload (delta tokens) is computed from the launch-time snapshot,
// not the clobbered live forwarding_tokens.
TEST(ScheduleOutputTest, SnapshotTransferStatePrefersSnapshotPatchTransferOverLive) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto input = std::make_shared<KsanaPythonInput>();
  auto request = BuildRequest(input);

  // req_a: snapshot decision = patch (true); live flag clobbered to false.
  auto req_a = BuildInferRequest(request, 2101, /*patch_transfer=*/false);
  req_a->forwarding_tokens = {10, 11, 12, 13, 999};  // live copy polluted by a later launch
  req_a->kv_cached_token_num = 4;
  req_a->forwarding_tokens_synced_num = 2;

  // req_b: snapshot decision = full (false); live flag clobbered to true.
  auto req_b = BuildInferRequest(request, 2102, /*patch_transfer=*/true);

  // req_c: snapshot exists but the decision was never populated → fall back
  // to the live flag.
  auto req_c = BuildInferRequest(request, 2103, /*patch_transfer=*/true);
  req_c->forwarding_tokens = {20, 21, 22};
  req_c->kv_cached_token_num = 3;
  req_c->forwarding_tokens_synced_num = 1;

  ScheduleOutput src;
  src.running_reqs = {req_a, req_b, req_c};

  auto& snap_a = src.req_serialization_snapshots[req_a->req_id];
  snap_a.forwarding_tokens = {10, 11, 12, 13};  // launch-time copy
  snap_a.kv_cached_token_num = 4;
  snap_a.patch_transfer = true;
  snap_a.patch_transfer_populated = true;

  auto& snap_b = src.req_serialization_snapshots[req_b->req_id];
  snap_b.patch_transfer = false;
  snap_b.patch_transfer_populated = true;

  auto& snap_c = src.req_serialization_snapshots[req_c->req_id];
  snap_c.forwarding_tokens = req_c->forwarding_tokens;
  snap_c.kv_cached_token_num = req_c->kv_cached_token_num;
  // snap_c.patch_transfer_populated stays false.

  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());

  // Populated snapshot decisions win over the live flags:
  // req_a → patch, req_b → full.
  ASSERT_EQ(src.running_reqs_full.size(), 1u);
  EXPECT_EQ(src.running_reqs_full[0]->req_id, req_b->req_id);
  ASSERT_EQ(src.running_req_patches.size(), 2u);

  const auto& patch_a = src.running_req_patches[0];
  EXPECT_EQ(patch_a->req_id, req_a->req_id);
  // Delta comes from the SNAPSHOT tokens (offset 2 → {12, 13}), not the
  // polluted live tail {12, 13, 999}.
  EXPECT_EQ(patch_a->forwarding_tokens_offset, 2u);
  EXPECT_EQ(patch_a->delta_forwarding_tokens, (std::vector<int>{12, 13}));

  // Unpopulated snapshot falls back to the live flag: req_c → patch.
  const auto& patch_c = src.running_req_patches[1];
  EXPECT_EQ(patch_c->req_id, req_c->req_id);
  EXPECT_EQ(patch_c->forwarding_tokens_offset, 1u);
  EXPECT_EQ(patch_c->delta_forwarding_tokens, (std::vector<int>{21, 22}));
}

TEST(ScheduleOutputTest, SerializeScheduleOutputIsIdempotent) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto input = std::make_shared<KsanaPythonInput>();
  auto request = BuildRequest(input);
  auto full_req = BuildInferRequest(request, 3001, false);
  auto patch_req = BuildInferRequest(request, 3002, true);
  patch_req->forwarding_tokens = {20, 21, 22, 23, 24};
  patch_req->kv_cache_blocks = {201, 202, 203};
  patch_req->kv_cached_token_num = 5;
  patch_req->forwarding_tokens_synced_num = 2;

  ScheduleOutput src;
  src.running_reqs = {full_req, patch_req};
  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());

  const size_t bytes = ScheduleOutputParser::GetSerializedSize(&src);
  std::vector<uint8_t> buffer_a(bytes);
  std::vector<uint8_t> buffer_b(bytes);
  size_t serialized_a = 0, serialized_b = 0;

  // Serialize twice
  EXPECT_TRUE(ScheduleOutputParser::SerializeScheduleOutput(&src, buffer_a.data(), &serialized_a).OK());
  EXPECT_TRUE(ScheduleOutputParser::SerializeScheduleOutput(&src, buffer_b.data(), &serialized_b).OK());

  ASSERT_EQ(serialized_a, serialized_b);
  EXPECT_EQ(std::memcmp(buffer_a.data(), buffer_b.data(), serialized_a), 0);

  ScheduleOutput dst;
  EXPECT_TRUE(ScheduleOutputParser::DeserializeScheduleOutput(buffer_a.data(), &dst).OK());
  ASSERT_EQ(dst.running_req_patches.size(), 1u);
  EXPECT_EQ(dst.running_req_patches[0]->delta_forwarding_tokens, (std::vector<int>{22, 23, 24}));
  EXPECT_EQ(dst.running_req_patches[0]->delta_kv_cache_blocks, (std::vector<int>{201, 202, 203}));
}

// SnapshotTransferState advances forwarding_tokens_synced_num, so it is NOT
// idempotent on the same ScheduleOutput: a second call re-slices the delta
// from the advanced offset (empty delta here). This pins the "must be called
// exactly once" contract from schedule_output.h; the only call site is
// ModelDriver::HandleSchedule.
TEST(ScheduleOutputTest, SnapshotTransferStateSecondCallReslicesFromAdvancedOffset) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  auto input = std::make_shared<KsanaPythonInput>();
  auto request = BuildRequest(input);
  auto patch_req = BuildInferRequest(request, 3003, true);
  patch_req->forwarding_tokens = {20, 21, 22, 23, 24};
  patch_req->kv_cache_blocks = {201, 202, 203};
  patch_req->kv_cached_token_num = 5;
  patch_req->forwarding_tokens_synced_num = 2;

  ScheduleOutput src;
  src.running_reqs = {patch_req};
  ASSERT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());
  ASSERT_EQ(src.running_req_patches.size(), 1u);
  EXPECT_EQ(src.running_req_patches[0]->forwarding_tokens_offset, 2u);
  EXPECT_EQ(src.running_req_patches[0]->delta_forwarding_tokens, (std::vector<int>{22, 23, 24}));
  EXPECT_EQ(patch_req->forwarding_tokens_synced_num, 5u);

  // The second call re-slices from the advanced synced_num: offset jumps to
  // the full size and the delta is empty. Duplicate calls are therefore
  // forbidden by contract.
  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(&src).OK());
  ASSERT_EQ(src.running_req_patches.size(), 1u);
  EXPECT_EQ(src.running_req_patches[0]->forwarding_tokens_offset, 5u);
  EXPECT_TRUE(src.running_req_patches[0]->delta_forwarding_tokens.empty());
  EXPECT_EQ(patch_req->forwarding_tokens_synced_num, 5u);
}

TEST(ScheduleOutputTest, ScheduleOutputPool) {
  auto scheduler = std::make_shared<DummyBatchScheduler>();
  auto schedule_processor = std::make_shared<DummyScheduleProcessor>();
  schedule_processor->Initialize(scheduler);
  ScheduleOutputParser::SetScheduleProcessor(schedule_processor);

  ScheduleOutputPool schedule_output_pool;
  ScheduleOutput* schedule_output = schedule_output_pool.GetFreeScheduleOutput();
  ASSERT_NE(schedule_output, nullptr);
  *schedule_output = BuildScheduleOutput();

  schedule_output_pool.PutSendScheduleOutput(schedule_output);
  Packet* send_schedule_output_packet = schedule_output_pool.GetSendSerializedPacket();
  ASSERT_NE(send_schedule_output_packet, nullptr);

  ScheduleOutput* new_schedule_output = new ScheduleOutput();
  Status status =
      ScheduleOutputParser::DeserializeScheduleOutput(send_schedule_output_packet->body, new_schedule_output);
  EXPECT_TRUE(status.OK());

  EXPECT_EQ(schedule_output->schedule_id, new_schedule_output->schedule_id);
  EXPECT_TRUE(CheckVectorsVector(schedule_output->finish_req_ids, new_schedule_output->finish_req_ids));

  schedule_output_pool.FreeScheduleOutput(new_schedule_output);
  ScheduleOutput* free_schedule_output = schedule_output_pool.GetFreeScheduleOutput();
  (void)free_schedule_output;
}

}  // namespace
}  // namespace ksana_llm
