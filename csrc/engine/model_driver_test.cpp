/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "engine/model_driver.h"

#include <pybind11/pybind11.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/torch.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "batch_scheduler/global_cache_fetcher.h"
#include "batch_scheduler/schedule_processor_interface.h"
#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "distributed/packet_type.h"
#include "distributed/packet_util.h"
#include "distributed/socket_util.h"
#include "ipc/functions/global_cache_query.h"
#include "ipc/ipc_func_wrapper.h"
#include "models/base/base_model_config.h"
#include "pd_v2/public/pd_v2_types.h"
#include "runtime/infer_request.h"
#include "runtime/profile_metrics.h"
#include "runtime/schedule_output.h"
#include "test.h"
#include "utils/request.h"
#include "utils/singleton.h"
#include "utils/tensor.h"

namespace py = pybind11;

namespace ksana_llm {
namespace {

class ScopedEnvironmentVariable {
 public:
  ScopedEnvironmentVariable(std::string name, std::string value) : name_(std::move(name)) {
    if (const char* old_value = std::getenv(name_.c_str())) {
      had_old_value_ = true;
      old_value_ = old_value;
    }
    setenv(name_.c_str(), value.c_str(), /*overwrite=*/1);
  }

  ~ScopedEnvironmentVariable() {
    if (had_old_value_) {
      setenv(name_.c_str(), old_value_.c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  // Name and original process-environment state restored when this guard leaves scope.
  std::string name_;
  std::string old_value_;
  bool had_old_value_ = false;
};

}  // namespace

// Test helper class to access private methods of ModelDriver
class ModelDriverTestHelper {
 public:
  // Expose ConvertMultimodalEmbedding for testing
  static void ConvertMultimodalEmbedding(ModelDriver& driver, std::shared_ptr<Request>& req) {
    driver.ConvertMultimodalEmbedding(req);
  }

  // Expose Enqueue for testing
  static Status Enqueue(ModelDriver& driver, std::shared_ptr<Request>& req) { return driver.Enqueue(req); }

  // Expose HandleSchedule to verify scheduler shutdown sentinel handling.
  static Status HandleSchedule(ModelDriver& driver) { return driver.HandleSchedule(); }
};

// Minimal stub: captures the infer_request_group handed to AddInferRequest so a
// test can inspect the InferRequest objects ModelDriver::Enqueue builds, without
// standing up a real scheduler.
class StubScheduleProcessor : public ScheduleProcessorInterface {
 public:
  void Initialize(std::shared_ptr<BatchSchedulerInterface> /*batch_scheduler*/) override {}
  Status AddInferRequest(std::vector<std::shared_ptr<InferRequest>>& infer_request_group) override {
    last_group_ = infer_request_group;
    return Status();
  }
  std::shared_ptr<ScheduleResult> GetNextScheduleResult() override {
    if (next_result_index_ == next_results_.size()) {
      return nullptr;
    }
    return next_results_[next_result_index_++];
  }
  void UpdateWithGenerationResult(const GenerationOutputGroup& generation_output) override {
    last_gen_ = generation_output;
  }
  void Lock() override { ++lock_count_; }
  void Unlock() override { ++unlock_count_; }
  void Start() override {}
  void Stop() override {}

  std::vector<std::shared_ptr<InferRequest>> last_group_;
  GenerationOutputGroup last_gen_;
  // Results returned by successive GetNextScheduleResult() calls and the next unread index.
  std::vector<std::shared_ptr<ScheduleResult>> next_results_;
  size_t next_result_index_ = 0;
  // Number of scheduler Lock()/Unlock() calls, used to verify exception-safe balancing.
  size_t lock_count_ = 0;
  size_t unlock_count_ = 0;
};

class ModelDriverTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Initialize Python interpreter if not already initialized
    if (!Py_IsInitialized()) {
      Py_Initialize();
    }
    // ModelDriver::Enqueue reads end_ids from the base model config; ensure one
    // is present so Enqueue doesn't dereference a null base_model_config.
    const auto& env = Singleton<Environment>::GetInstance();
    if (env->GetBaseModelConfig() == nullptr) {
      env->SetBaseModelConfig(std::make_shared<BaseModelConfig>());
    }
  }

  void TearDown() override {}

  ModelDriver MakeDriver() {
    return ModelDriver(request_queue_, schedule_output_pool_, sampling_output_pool_, context_);
  }

  void ConfigureContext(size_t world_size, size_t node_rank) {
    const auto& env = Singleton<Environment>::GetInstance();
    PipelineConfig pipeline_config;
    pipeline_config.world_size = world_size;
    pipeline_config.node_rank = node_rank;
    env->SetPipelineConfig(pipeline_config);
    context_->global = std::make_shared<GlobalContext>(1, 1, 1, env);
    context_->global->InitDistributedConfig();
  }

  // Import Python torch module and convert C++ tensor to Python object
  // This is only needed for tests that use py::object embeddings
  py::object tensor_to_pyobject(const torch::Tensor& tensor) {
    // Import torch module to ensure THPVariable_Wrap works correctly
    py::module::import("torch");
    PyObject* obj = THPVariable_Wrap(tensor);
    return py::reinterpret_steal<py::object>(obj);
  }

  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue_;
  std::shared_ptr<ScheduleOutputPool> schedule_output_pool_ = std::make_shared<ScheduleOutputPool>();
  std::shared_ptr<SamplingOutputPool> sampling_output_pool_ = std::make_shared<SamplingOutputPool>();
  std::shared_ptr<Context> context_ = std::make_shared<Context>();
};

TEST_F(ModelDriverTest, HandleScheduleAcceptsNullShutdownSentinel) {
  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue;
  auto schedule_output_pool = std::make_shared<ScheduleOutputPool>();
  auto sampling_output_pool = std::make_shared<SamplingOutputPool>();
  auto context = std::make_shared<Context>();

  ModelDriver driver(request_queue, schedule_output_pool, sampling_output_pool, context);
  driver.SetScheduleProcessor(std::make_shared<StubScheduleProcessor>());

  EXPECT_TRUE(ModelDriverTestHelper::HandleSchedule(driver).OK());
}

// Test case 1: embeddings, embedding_pyobjects, additional_pyobjects are all empty
TEST_F(ModelDriverTest, ConvertMultimodalEmbeddingAllEmpty) {
  auto driver = MakeDriver();

  // Create request without any embeddings
  auto ksana_input = std::make_shared<KsanaPythonInput>();
  ksana_input->input_tokens = {1, 2, 3, 4, 5};
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto req = std::make_shared<Request>(ksana_input, req_ctx);

  // Call ConvertMultimodalEmbedding
  ModelDriverTestHelper::ConvertMultimodalEmbedding(driver, req);

  // Verify that embedding_tensors and additional_tensors are empty
  EXPECT_TRUE(req->input_refit_embedding.embedding_tensors.empty());
  EXPECT_TRUE(req->input_refit_embedding.additional_tensors.empty());
}

// Test case 2: embeddings is not empty, embedding_pyobjects and additional_pyobjects are empty
TEST_F(ModelDriverTest, ConvertMultimodalEmbeddingWithVectorFloat) {
  auto driver = MakeDriver();

  // Create embeddings data
  std::vector<std::vector<float>> embeddings = {
      {1.0f, 2.0f, 3.0f, 4.0f}, {5.0f, 6.0f, 7.0f, 8.0f}, {9.0f, 10.0f, 11.0f, 12.0f}};

  // Create request with embeddings
  auto ksana_input = std::make_shared<KsanaPythonInput>();
  ksana_input->input_tokens = {1, 2, 3, 4, 5};
  ksana_input->input_refit_embedding.embeddings = embeddings;
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto req = std::make_shared<Request>(ksana_input, req_ctx);

  // Call ConvertMultimodalEmbedding
  ModelDriverTestHelper::ConvertMultimodalEmbedding(driver, req);

  // Verify that embedding_tensors has the correct size
  EXPECT_EQ(req->input_refit_embedding.embedding_tensors.size(), embeddings.size());
  EXPECT_TRUE(req->input_refit_embedding.additional_tensors.empty());

  // Verify each tensor
  for (size_t i = 0; i < embeddings.size(); i++) {
    const Tensor& tensor = req->input_refit_embedding.embedding_tensors[i];

    // Check tensor properties
    EXPECT_EQ(tensor.location, MemoryLocation::LOCATION_HOST);
    EXPECT_EQ(tensor.dtype, DataType::TYPE_FP32);
    EXPECT_EQ(tensor.shape.size(), 1);
    EXPECT_EQ(tensor.shape[0], embeddings[i].size());

    // Check tensor data
    const float* tensor_data = tensor.GetPtr<float>();
    for (size_t j = 0; j < embeddings[i].size(); j++) {
      EXPECT_FLOAT_EQ(tensor_data[j], embeddings[i][j]);
    }
  }
}

// Test case 3: embeddings is empty, embedding_pyobjects and additional_pyobjects are both not empty
TEST_F(ModelDriverTest, ConvertMultimodalEmbeddingWithPyObjects) {
  auto driver = MakeDriver();

  // Create torch::Tensor embeddings
  std::vector<torch::Tensor> torch_embeddings;
  torch_embeddings.push_back(torch::tensor({1.0f, 2.0f, 3.0f, 4.0f}, torch::kFloat32));
  torch_embeddings.push_back(torch::tensor({5.0f, 6.0f, 7.0f, 8.0f}, torch::kFloat32));

  // Create additional tensors
  std::vector<torch::Tensor> torch_additional;
  torch_additional.push_back(torch::tensor({0, 1, 2, 3}, torch::kInt64));
  torch_additional.push_back(torch::tensor({100}, torch::kInt64));

  // Create request with py::object embeddings and additional tensors
  auto ksana_input = std::make_shared<KsanaPythonInput>();
  ksana_input->input_tokens = {1, 2, 3, 4, 5};

  {
    py::gil_scoped_acquire acquire;
    for (const auto& tensor : torch_embeddings) {
      ksana_input->input_refit_embedding.embedding_pyobjects.push_back(tensor_to_pyobject(tensor));
    }
    for (const auto& tensor : torch_additional) {
      ksana_input->input_refit_embedding.additional_pyobjects.push_back(tensor_to_pyobject(tensor));
    }
  }

  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto req = std::make_shared<Request>(ksana_input, req_ctx);

  // Call ConvertMultimodalEmbedding
  ModelDriverTestHelper::ConvertMultimodalEmbedding(driver, req);

  // Verify that embedding_tensors has the correct size
  EXPECT_EQ(req->input_refit_embedding.embedding_tensors.size(), torch_embeddings.size());

  // Verify that additional_tensors has the correct size
  EXPECT_EQ(req->input_refit_embedding.additional_tensors.size(), torch_additional.size());

  // Verify embedding tensors
  for (size_t i = 0; i < torch_embeddings.size(); i++) {
    const Tensor& tensor = req->input_refit_embedding.embedding_tensors[i];
    EXPECT_EQ(tensor.location, MemoryLocation::LOCATION_HOST);
    EXPECT_EQ(tensor.dtype, DataType::TYPE_FP32);
    EXPECT_EQ(tensor.GetElementNumber(), static_cast<size_t>(torch_embeddings[i].numel()));

    // Check tensor data
    const float* tensor_data = tensor.GetPtr<float>();
    const float* expected_data = torch_embeddings[i].data_ptr<float>();
    for (size_t j = 0; j < tensor.GetElementNumber(); j++) {
      EXPECT_FLOAT_EQ(tensor_data[j], expected_data[j]);
    }
  }

  // Verify additional tensors
  for (size_t i = 0; i < torch_additional.size(); i++) {
    const Tensor& tensor = req->input_refit_embedding.additional_tensors[i];
    EXPECT_EQ(tensor.location, MemoryLocation::LOCATION_HOST);
    EXPECT_EQ(tensor.dtype, DataType::TYPE_INT64);
    EXPECT_EQ(tensor.GetElementNumber(), static_cast<size_t>(torch_additional[i].numel()));

    // Check tensor data
    const int64_t* tensor_data = tensor.GetPtr<int64_t>();
    const int64_t* expected_data = torch_additional[i].data_ptr<int64_t>();
    for (size_t j = 0; j < tensor.GetElementNumber(); j++) {
      EXPECT_EQ(tensor_data[j], expected_data[j]);
    }
  }
}

// Test case 4: embedding_bytes is not empty
TEST_F(ModelDriverTest, ConvertMultimodalEmbeddingWithBytes) {
  auto driver = MakeDriver();

  // Create embeddings data
  std::vector<std::vector<float>> embeddings = {
      {1.0f, 2.0f, 3.0f, 4.0f}, {5.0f, 6.0f, 7.0f, 8.0f}, {9.0f, 10.0f, 11.0f, 12.0f}};
  std::vector<std::vector<uint8_t>> embedding_bytes(embeddings.size());
  for (size_t i = 0; i < embeddings.size(); i++) {
    embedding_bytes[i].resize(embeddings[i].size() * sizeof(float) / sizeof(uint8_t));
    std::memcpy(embedding_bytes[i].data(), embeddings[i].data(), embedding_bytes[i].size());
  }

  // Create request with embedding_bytes
  auto ksana_input = std::make_shared<KsanaPythonInput>();
  ksana_input->input_tokens = {1, 2, 3, 4, 5};
  ksana_input->input_refit_embedding.embedding_bytes = embedding_bytes;
  ksana_input->input_refit_embedding.embedding_dtype = "fp32";
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto req = std::make_shared<Request>(ksana_input, req_ctx);

  // Call ConvertMultimodalEmbedding
  ModelDriverTestHelper::ConvertMultimodalEmbedding(driver, req);

  // Verify that embedding_tensors has the correct size
  EXPECT_EQ(req->input_refit_embedding.embedding_tensors.size(), embedding_bytes.size());
  EXPECT_TRUE(req->input_refit_embedding.additional_tensors.empty());

  // Verify each tensor
  for (size_t i = 0; i < embedding_bytes.size(); i++) {
    const Tensor& tensor = req->input_refit_embedding.embedding_tensors[i];

    // Check tensor properties
    EXPECT_EQ(tensor.location, MemoryLocation::LOCATION_HOST);
    EXPECT_EQ(tensor.dtype, DataType::TYPE_FP32);
    EXPECT_EQ(tensor.shape.size(), 1);
    EXPECT_EQ(tensor.shape[0], embeddings[i].size());

    // Check tensor data
    const float* tensor_data = tensor.GetPtr<float>();
    for (size_t j = 0; j < embeddings[i].size(); j++) {
      EXPECT_FLOAT_EQ(tensor_data[j], embeddings[i][j]);
    }
  }
}

// Enqueue on a pd_v2 prefill Request must copy the pd_v2 decode-target fields
// onto each built InferRequest and register the on_destroy callback.
TEST_F(ModelDriverTest, EnqueuePdV2PrefillCopiesFields) {
  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue;
  auto schedule_output_pool = std::make_shared<ScheduleOutputPool>();
  auto sampling_output_pool = std::make_shared<SamplingOutputPool>();
  auto context = std::make_shared<Context>();

  ModelDriver driver(request_queue, schedule_output_pool, sampling_output_pool, context);
  auto stub = std::make_shared<StubScheduleProcessor>();
  driver.SetScheduleProcessor(stub);

  auto ksana_input = std::make_shared<KsanaPythonInput>();
  ksana_input->input_tokens = {1, 2, 3};
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto req = std::make_shared<Request>(ksana_input, req_ctx);

  req->is_pd_v2_prefill = true;
  pd_v2::DecodeTopologyLite topo;
  topo.attn_tp_decode = 1;
  topo.attn_dp_group_id = 7;
  pd_v2::DecodeStagePlacementLite st;
  st.inference_addr = "1.2.3.4:5000";
  st.kv_pool_base_va = {0xdeadbeefULL};
  topo.stages.push_back(st);
  req->pd_v2_decode_topology = std::move(topo);
  auto destroyed = std::make_shared<bool>(false);
  req->pd_v2_on_destroy = [destroyed]() { *destroyed = true; };

  Status s = ModelDriverTestHelper::Enqueue(driver, req);
  EXPECT_TRUE(s.OK());

  ASSERT_EQ(stub->last_group_.size(), 1u);
  std::shared_ptr<InferRequest> ir = stub->last_group_[0];
  ASSERT_EQ(ir->pd_v2.decode_topology.stages.size(), 1u);
  EXPECT_EQ(ir->pd_v2.decode_topology.stages[0].kv_pool_base_va[0], 0xdeadbeefULL);
  EXPECT_EQ(ir->pd_v2.decode_topology.stages[0].inference_addr, "1.2.3.4:5000");
  EXPECT_EQ(ir->pd_v2.decode_topology.attn_dp_group_id, 7u);

  // on_destroy fires once the last reference drops. The InferRequest holds a
  // shared_ptr to itself via req_group (SetReqGroup), so break that cycle first.
  stub->last_group_.clear();
  ir->ClearReqGroup();
  ir.reset();
  EXPECT_TRUE(*destroyed);
}

// Non-pd_v2 Request leaves the pd_v2 fields at their defaults.
TEST_F(ModelDriverTest, EnqueueNonPdV2LeavesFieldsDefault) {
  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue;
  auto schedule_output_pool = std::make_shared<ScheduleOutputPool>();
  auto sampling_output_pool = std::make_shared<SamplingOutputPool>();
  auto context = std::make_shared<Context>();

  ModelDriver driver(request_queue, schedule_output_pool, sampling_output_pool, context);
  auto stub = std::make_shared<StubScheduleProcessor>();
  driver.SetScheduleProcessor(stub);

  auto ksana_input = std::make_shared<KsanaPythonInput>();
  ksana_input->input_tokens = {1, 2, 3};
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto req = std::make_shared<Request>(ksana_input, req_ctx);
  // is_pd_v2_prefill defaults to false.

  Status s = ModelDriverTestHelper::Enqueue(driver, req);
  EXPECT_TRUE(s.OK());

  ASSERT_EQ(stub->last_group_.size(), 1u);
  std::shared_ptr<InferRequest> ir = stub->last_group_[0];
  EXPECT_TRUE(ir->pd_v2.decode_topology.empty());

  stub->last_group_.clear();
  ir->ClearReqGroup();
  ir.reset();
}

TEST_F(ModelDriverTest, UpdateSamplingOutputForwardsProfileMetricsToScheduler) {
  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue;
  auto schedule_output_pool = std::make_shared<ScheduleOutputPool>();
  auto sampling_output_pool = std::make_shared<SamplingOutputPool>();
  auto context = std::make_shared<Context>();

  ModelDriver driver(request_queue, schedule_output_pool, sampling_output_pool, context);
  auto stub = std::make_shared<StubScheduleProcessor>();
  driver.SetScheduleProcessor(stub);

  auto schedule_result = std::make_shared<ScheduleResult>();
  schedule_result->generation_output_group.multi_batch_id = 0;
  driver.schedule_result_map_[42] = schedule_result;

  auto sampling_output = std::make_shared<SamplingOutput>();
  sampling_output->schedule_id = 42;
  sampling_output->has_profile_metrics = true;
  ForwardPerfMetrics& main = sampling_output->profile_metrics.GetOrCreate(ForwardMetricsKind::kMain);
  main.forward_time_ns = 1356000000;
  main.GetOrCreateOp(ForwardProfileOp::kAttn).count = 32;
  main.GetOrCreateOp(ForwardProfileOp::kAttn).cumulative_time_ns = 800;
  main.GetOrCreateOp(ForwardProfileOp::kFfn).count = 32;
  main.GetOrCreateOp(ForwardProfileOp::kFfn).cumulative_time_ns = 200;

  driver.UpdateSamplingOutput(sampling_output);

  EXPECT_TRUE(stub->last_gen_.has_profile_metrics);
  const ForwardPerfMetrics* got = stub->last_gen_.profile_metrics.Get(ForwardMetricsKind::kMain);
  ASSERT_NE(got, nullptr);
  EXPECT_EQ(got->forward_time_ns, 1356000000);
  const LayerPerfMetrics* attn = got->GetOp(ForwardProfileOp::kAttn);
  ASSERT_NE(attn, nullptr);
  EXPECT_EQ(attn->count, 32);
  EXPECT_EQ(stub->lock_count_, 1u);
  EXPECT_EQ(stub->unlock_count_, 1u);
  EXPECT_EQ(driver.schedule_result_map_.count(42), 0u);
}

TEST_F(ModelDriverTest, UpdateSamplingOutputDropsHandoffWithoutDependentStep) {
  auto driver = MakeDriver();
  auto stub = std::make_shared<StubScheduleProcessor>();
  driver.SetScheduleProcessor(stub);

  auto schedule_result = std::make_shared<ScheduleResult>();
  driver.schedule_result_map_[42] = schedule_result;
  driver.pending_build_ahead_tokens_[42][1001] = 7;

  auto sampling_output = std::make_shared<SamplingOutput>();
  sampling_output->schedule_id = 42;
  driver.UpdateSamplingOutput(sampling_output);

  EXPECT_EQ(driver.schedule_result_map_.count(42), 0u);
  EXPECT_EQ(driver.pending_build_ahead_tokens_.count(42), 0u);
  EXPECT_EQ(stub->lock_count_, 1u);
  EXPECT_EQ(stub->unlock_count_, 1u);
}

// ---------------------------------------------------------------------------
// SetInferRequestTransferMode tests
// ---------------------------------------------------------------------------

namespace {

// Sentinel value used to verify that synced nums get reset to 0 (or preserved)
// by SetInferRequestTransferMode.
constexpr size_t kSyncedNumSentinel = 99;

std::shared_ptr<InferRequest> MakeInferRequest(int64_t req_id) {
  auto input = std::make_shared<KsanaPythonInput>();
  input->model_name = "test_model";
  input->input_tokens = {1, 2, 3};
  auto ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, ctx);
  auto infer_req = std::make_shared<InferRequest>(request, 0);
  infer_req->req_id = req_id;
  infer_req->patch_transfer = false;
  infer_req->forwarding_tokens_synced_num = kSyncedNumSentinel;
  return infer_req;
}

std::shared_ptr<ScheduleOutput> MakeScheduleOutput() { return std::make_shared<ScheduleOutput>(); }

// Mimic what LaunchScheduleOutput does under schedule_mutex_: freeze the
// race-prone fields the async IPC serialization will read. The patch_transfer
// decision itself is written later by SetInferRequestTransferMode.
void SeedSerializationSnapshot(const std::shared_ptr<ScheduleOutput>& so, const std::shared_ptr<InferRequest>& req) {
  auto& snap = so->req_serialization_snapshots[req->req_id];
  snap.forwarding_tokens = req->forwarding_tokens;
  snap.kv_cached_token_num = req->kv_cached_token_num;
}

}  // namespace

// Test: First time a request appears, patch_transfer=false and synced num reset to 0.
TEST_F(ModelDriverTest, SetInferRequestTransferModeNewRequest) {
  auto driver = MakeDriver();

  auto so = MakeScheduleOutput();
  auto req = MakeInferRequest(/*req_id=*/1);
  so->running_reqs.push_back(req);

  driver.SetInferRequestTransferMode(so);

  EXPECT_FALSE(req->patch_transfer);
  EXPECT_EQ(req->forwarding_tokens_synced_num, 0u);
}

// Test: Second time the same request appears, patch_transfer=true and synced
// num is NOT touched (so the serializer can read the caller's prior values).
TEST_F(ModelDriverTest, SetInferRequestTransferModeExistingRequest) {
  auto driver = MakeDriver();

  auto req = MakeInferRequest(/*req_id=*/1);

  // First call: new request.
  auto so1 = MakeScheduleOutput();
  so1->running_reqs.push_back(req);
  driver.SetInferRequestTransferMode(so1);
  EXPECT_FALSE(req->patch_transfer);

  // Second call: same req_id, should be patch mode now.
  req->patch_transfer = false;  // reset
  req->forwarding_tokens_synced_num = kSyncedNumSentinel;
  auto so2 = MakeScheduleOutput();
  so2->running_reqs.push_back(req);
  driver.SetInferRequestTransferMode(so2);
  EXPECT_TRUE(req->patch_transfer);
  // Existing reqs must not be clobbered: the serializer relies on these values.
  EXPECT_EQ(req->forwarding_tokens_synced_num, kSyncedNumSentinel);
}

// Test: Recompute removes request from cache, next appearance is full transfer.
TEST_F(ModelDriverTest, SetInferRequestTransferModeRecomputeResetsCache) {
  auto driver = MakeDriver();

  auto req = MakeInferRequest(/*req_id=*/1);

  // First call: add to cache.
  auto so1 = MakeScheduleOutput();
  so1->running_reqs.push_back(req);
  driver.SetInferRequestTransferMode(so1);
  EXPECT_FALSE(req->patch_transfer);

  // Second call with recompute: should evict from cache, then re-add as new.
  req->forwarding_tokens_synced_num = kSyncedNumSentinel;
  auto so2 = MakeScheduleOutput();
  so2->recompute_req_ids = {{req->req_id}};
  so2->running_reqs.push_back(req);
  driver.SetInferRequestTransferMode(so2);

  EXPECT_FALSE(req->patch_transfer);
  EXPECT_EQ(req->forwarding_tokens_synced_num, 0u);
}

// Test: Finish removes request from cache, next appearance is full transfer.
TEST_F(ModelDriverTest, SetInferRequestTransferModeFinishResetsCache) {
  auto driver = MakeDriver();

  auto req = MakeInferRequest(/*req_id=*/1);

  // First call: add to cache.
  auto so1 = MakeScheduleOutput();
  so1->running_reqs.push_back(req);
  driver.SetInferRequestTransferMode(so1);

  // Second call with finish: evict from cache.
  auto so2 = MakeScheduleOutput();
  so2->finish_req_ids = {{req->req_id}};
  driver.SetInferRequestTransferMode(so2);

  // Third call: req re-appears, should be treated as new.
  req->forwarding_tokens_synced_num = kSyncedNumSentinel;
  auto so3 = MakeScheduleOutput();
  so3->running_reqs.push_back(req);
  driver.SetInferRequestTransferMode(so3);

  EXPECT_FALSE(req->patch_transfer);
  EXPECT_EQ(req->forwarding_tokens_synced_num, 0u);
}

// Test: Multiple requests in one ScheduleOutput, mix of new and existing.
TEST_F(ModelDriverTest, SetInferRequestTransferModeMixedNewAndExisting) {
  auto driver = MakeDriver();

  auto req_a = MakeInferRequest(/*req_id=*/1);
  auto req_b = MakeInferRequest(/*req_id=*/2);

  // First call: both are new.
  auto so1 = MakeScheduleOutput();
  so1->running_reqs.push_back(req_a);
  so1->running_reqs.push_back(req_b);
  driver.SetInferRequestTransferMode(so1);
  EXPECT_FALSE(req_a->patch_transfer);
  EXPECT_FALSE(req_b->patch_transfer);

  // Second call: req_a is existing, req_c is new.
  auto req_c = MakeInferRequest(/*req_id=*/3);
  // Re-seed req_a synced value; it should survive the second call since
  // req_a is already cached (patch mode).
  req_a->forwarding_tokens_synced_num = kSyncedNumSentinel;
  auto so2 = MakeScheduleOutput();
  so2->running_reqs.push_back(req_a);
  so2->running_reqs.push_back(req_c);
  driver.SetInferRequestTransferMode(so2);
  EXPECT_TRUE(req_a->patch_transfer);
  // Existing req must not be clobbered.
  EXPECT_EQ(req_a->forwarding_tokens_synced_num, kSyncedNumSentinel);
  EXPECT_FALSE(req_c->patch_transfer);
  EXPECT_EQ(req_c->forwarding_tokens_synced_num, 0u);
}

// Test: The patch_transfer decision must be synced into the per-schedule
// req_serialization_snapshots entry (created by LaunchScheduleOutput), because
// the async IPC serialization prefers the snapshot over the live req field.
TEST_F(ModelDriverTest, SetInferRequestTransferModeWritesDecisionToSnapshot) {
  auto driver = MakeDriver();

  auto req = MakeInferRequest(/*req_id=*/1);

  // First schedule: snapshot exists, decision not yet populated.
  auto so1 = MakeScheduleOutput();
  so1->running_reqs.push_back(req);
  SeedSerializationSnapshot(so1, req);

  driver.SetInferRequestTransferMode(so1);
  const auto& snap1 = so1->req_serialization_snapshots[req->req_id];
  EXPECT_TRUE(snap1.patch_transfer_populated);
  EXPECT_FALSE(snap1.patch_transfer);

  // Second schedule (its own ScheduleOutput + snapshot): req is now known.
  auto so2 = MakeScheduleOutput();
  so2->running_reqs.push_back(req);
  SeedSerializationSnapshot(so2, req);

  driver.SetInferRequestTransferMode(so2);
  const auto& snap2 = so2->req_serialization_snapshots[req->req_id];
  EXPECT_TRUE(snap2.patch_transfer_populated);
  EXPECT_TRUE(snap2.patch_transfer);
}

// Test: End-to-end fast-path sequence: LaunchScheduleOutput seeds the snapshot
// → SetInferRequestTransferMode writes the decision into it →
// SnapshotTransferState partitions running_reqs by the SNAPSHOT decision, even
// when the live req->patch_transfer was clobbered by a later schedule step
// (e.g. a recompute evicted the req) before this schedule's IPC went out.
TEST_F(ModelDriverTest, SetInferRequestTransferModeSnapshotDecisionDrivesTransferSplit) {
  auto driver = MakeDriver();
  auto stub = std::make_shared<StubScheduleProcessor>();
  ScheduleOutputParser::SetScheduleProcessor(stub);

  auto req = MakeInferRequest(/*req_id=*/1);
  req->forwarding_tokens = {10, 11, 12, 13};
  req->kv_cached_token_num = 4;

  // Schedule N: first appearance → full transfer.
  auto so1 = MakeScheduleOutput();
  so1->running_reqs.push_back(req);
  SeedSerializationSnapshot(so1, req);
  driver.SetInferRequestTransferMode(so1);

  // A later launch clobbered the live flag; the snapshot decision must win.
  req->patch_transfer = true;
  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(so1.get()).OK());
  ASSERT_EQ(so1->running_reqs_full.size(), 1u);
  EXPECT_TRUE(so1->running_req_patches.empty());

  // Schedule N+1: req already dispatched once → patch transfer.
  req->forwarding_tokens_synced_num = 2;
  auto so2 = MakeScheduleOutput();
  so2->running_reqs.push_back(req);
  SeedSerializationSnapshot(so2, req);
  driver.SetInferRequestTransferMode(so2);

  // Simulate a later recompute resetting the live flag before IPC serialization.
  req->patch_transfer = false;
  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(so2.get()).OK());
  EXPECT_TRUE(so2->running_reqs_full.empty());
  ASSERT_EQ(so2->running_req_patches.size(), 1u);
  const auto& patch = so2->running_req_patches[0];
  EXPECT_EQ(patch->req_id, req->req_id);
  // Delta computed from the launch-time snapshot tokens, offset by synced num.
  EXPECT_EQ(patch->forwarding_tokens_offset, 2u);
  EXPECT_EQ(patch->delta_forwarding_tokens, (std::vector<int>{12, 13}));
}

// Test (bug fix): the first patch after a full transfer must not resend the
// whole prompt. Schedule N full-transfers the prefill prompt; by schedule N+1
// (first decode, slow path with prefill complete) kv_cached_token_num covers
// the prompt, so the patch only carries the newly appended token instead of
// hitting the executor's offset==0 full-replace branch.
TEST_F(ModelDriverTest, FirstPatchAfterFullTransferSendsOnlyNewTokens) {
  auto driver = MakeDriver();
  auto stub = std::make_shared<StubScheduleProcessor>();
  ScheduleOutputParser::SetScheduleProcessor(stub);

  auto req = MakeInferRequest(/*req_id=*/1);
  const std::vector<int> prompt = {10, 11, 12, 13, 14};

  // Schedule N (prefill): first appearance → full transfer of the whole prompt.
  req->forwarding_tokens = prompt;
  req->kv_cached_token_num = 0;
  auto so1 = MakeScheduleOutput();
  so1->running_reqs.push_back(req);
  SeedSerializationSnapshot(so1, req);
  driver.SetInferRequestTransferMode(so1);

  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(so1.get()).OK());
  ASSERT_EQ(so1->running_reqs_full.size(), 1u);
  // The full transfer advanced the synced num to the serialized prompt length.
  EXPECT_EQ(req->forwarding_tokens_synced_num, prompt.size());

  // Schedule N+1 (first decode): prefill finished, one new token appended.
  req->forwarding_tokens = {10, 11, 12, 13, 14, 99};
  req->kv_cached_token_num = prompt.size();
  auto so2 = MakeScheduleOutput();
  so2->running_reqs.push_back(req);
  SeedSerializationSnapshot(so2, req);
  driver.SetInferRequestTransferMode(so2);

  EXPECT_TRUE(ScheduleOutputParser::SnapshotTransferState(so2.get()).OK());
  ASSERT_EQ(so2->running_req_patches.size(), 1u);
  const auto& patch = so2->running_req_patches[0];
  // Only the new tail token is transferred, not prompt + new token.
  EXPECT_EQ(patch->forwarding_tokens_offset, prompt.size());
  EXPECT_EQ(patch->delta_forwarding_tokens, (std::vector<int>{99}));
}

TEST_F(ModelDriverTest, SetGlobalCachePpQueryClampsTimeout) {
  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue;
  auto schedule_output_pool = std::make_shared<ScheduleOutputPool>();
  auto sampling_output_pool = std::make_shared<SamplingOutputPool>();
  auto context = std::make_shared<Context>();
  ModelDriver driver(request_queue, schedule_output_pool, sampling_output_pool, context);
  driver.SetGlobalCachePpQuery(nullptr, nullptr, 0);
  EXPECT_EQ(driver.gc_query_timeout_ms_, 1);
}

TEST_F(ModelDriverTest, HandleDistributedGlobalCacheQueryNoopsOnMaster) {
  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue;
  auto schedule_output_pool = std::make_shared<ScheduleOutputPool>();
  auto sampling_output_pool = std::make_shared<SamplingOutputPool>();
  auto env = std::make_shared<Environment>();
  PipelineConfig pipeline;
  pipeline.world_size = 1;
  pipeline.node_rank = 0;
  env->SetPipelineConfig(pipeline);
  auto global = std::make_shared<GlobalContext>(1, 1, 1, env);
  global->InitDistributedConfig();
  auto context = std::make_shared<Context>();
  context->global = global;
  ModelDriver driver(request_queue, schedule_output_pool, sampling_output_pool, context);
  EXPECT_TRUE(driver.HandleDistributedGlobalCacheQuery().OK());
}

TEST_F(ModelDriverTest, HandleDistributedGlobalCacheQueryRemapsAndStops) {
  // worker 收包后把本机卡号换成全局编号再回包；无 executor 时 IPC 失败也要走完换卡号。
  auto env = std::make_shared<Environment>();
  std::string interface;
  std::string host;
  uint16_t port = 0;
  ASSERT_TRUE(GetAvailableInterfaceAndIP(interface, host).OK());
  ASSERT_TRUE(GetAvailablePort(port).OK());
  PipelineConfig pipeline;
  pipeline.master_host = host;
  pipeline.master_port = port;
  pipeline.world_size = 2;
  pipeline.node_rank = 1;
  env->SetPipelineConfig(pipeline);
  auto global = std::make_shared<GlobalContext>(2, 1, 1, env);
  global->InitDistributedConfig();
  ASSERT_TRUE(global->IsDistributedWorker());
  auto context = std::make_shared<Context>();
  context->global = global;

  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue;
  auto schedule_output_pool = std::make_shared<ScheduleOutputPool>();
  auto sampling_output_pool = std::make_shared<SamplingOutputPool>();
  ModelDriver driver(request_queue, schedule_output_pool, sampling_output_pool, context);

  auto coordinator = std::make_shared<DistributedControlCoordinator>(GetPacketObject, schedule_output_pool,
                                                                     sampling_output_pool, context);
  auto collector = std::make_shared<GlobalCacheQueryCollector>();
  auto ipc = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/0,
                                              /*initialize_device=*/false);
  driver.SetIpcFuncWrapper(ipc);
  driver.SetGlobalCachePpQuery(coordinator, collector, /*fetch_timeout_ms=*/50);

  GlobalCacheQueryRequest query;
  query.req_id = 88;
  query.token_ids = {1, 2, 3};
  query.block_size = 16;
  query.kv_cache_block_ids = {4};
  std::vector<uint8_t> body;
  ASSERT_TRUE(SerializeGlobalCachePpQuery(/*pp_rank=*/0, /*tp_size=*/2, query, &body).OK());
  Packet* pkt = GetPacketObject(PacketType::CONTROL_REQ_GLOBAL_CACHE_QUERY, body.size());
  ASSERT_NE(pkt, nullptr);
  std::memcpy(pkt->body, body.data(), body.size());
  ASSERT_TRUE(coordinator->control_channel_->ProcessGlobalCacheQueryRequest(nullptr, pkt).OK());

  std::thread worker_thread([&driver]() { driver.HandleDistributedGlobalCacheQuery(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  coordinator->StopGlobalCacheQueryRecv();
  worker_thread.join();
  ipc->GetIpcFuncProxy()->UnlinkIpcResource();
}

TEST_F(ModelDriverTest, UpdateSamplingOutputUnlocksScheduleProcessorOnException) {
  Channel<std::pair<Status, std::shared_ptr<Request>>> request_queue;
  auto schedule_output_pool = std::make_shared<ScheduleOutputPool>();
  auto sampling_output_pool = std::make_shared<SamplingOutputPool>();
  auto context = std::make_shared<Context>();

  ModelDriver driver(request_queue, schedule_output_pool, sampling_output_pool, context);
  auto stub = std::make_shared<StubScheduleProcessor>();
  driver.SetScheduleProcessor(stub);

  auto request_input = std::make_shared<KsanaPythonInput>();
  request_input->input_tokens = {1, 2, 3};
  auto request_context = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(request_input, request_context);
  auto infer_request = std::make_shared<InferRequest>(request, 0);

  auto schedule_result = std::make_shared<ScheduleResult>();
  schedule_result->running_reqs[infer_request->req_id] = infer_request;
  driver.schedule_result_map_[42] = schedule_result;

  auto sampling_output = std::make_shared<SamplingOutput>();
  sampling_output->schedule_id = 42;
  sampling_output->sampling_result[infer_request->req_id].generated_tokens = {1};

  EXPECT_THROW(driver.UpdateSamplingOutput(sampling_output), std::runtime_error);
  EXPECT_EQ(stub->lock_count_, 1u);
  EXPECT_EQ(stub->unlock_count_, 1u);
}

TEST_F(ModelDriverTest, CompactSamplingOutputIsBufferedUntilDependencyAppears) {
  ConfigureContext(/*world_size=*/2, /*node_rank=*/0);
  auto driver = MakeDriver();
  auto stub = std::make_shared<StubScheduleProcessor>();
  driver.SetScheduleProcessor(stub);
  driver.schedule_result_map_[42] = std::make_shared<ScheduleResult>();

  auto sampling_output = std::make_shared<SamplingOutput>();
  sampling_output->schedule_id = 42;
  sampling_output->build_ahead_tokens = {{1001, 7}, {1002, 8}};
  driver.UpdateSamplingOutput(sampling_output);

  ASSERT_EQ(driver.pending_build_ahead_tokens_.size(), 1u);
  EXPECT_EQ(driver.pending_build_ahead_tokens_.at(42).at(1001), 7);
  EXPECT_EQ(driver.pending_build_ahead_tokens_.at(42).at(1002), 8);
  EXPECT_EQ(stub->lock_count_, 0u);
  EXPECT_EQ(stub->unlock_count_, 0u);
}

TEST_F(ModelDriverTest, StaleCompactSamplingOutputIsIgnored) {
  ConfigureContext(/*world_size=*/2, /*node_rank=*/0);
  auto driver = MakeDriver();
  auto sampling_output = std::make_shared<SamplingOutput>();
  sampling_output->schedule_id = 404;
  sampling_output->build_ahead_tokens = {{1001, 7}};

  driver.UpdateSamplingOutput(sampling_output);

  EXPECT_TRUE(driver.pending_build_ahead_tokens_.empty());
}

TEST_F(ModelDriverTest, DuplicateCompactTokenIsNotDispatchedAgain) {
  ConfigureContext(/*world_size=*/2, /*node_rank=*/0);
  auto driver = MakeDriver();
  driver.schedule_result_map_[42] = std::make_shared<ScheduleResult>();
  driver.build_ahead_dependencies_[42].insert(1001);
  driver.delivered_build_ahead_tokens_[42].insert(1001);

  auto sampling_output = std::make_shared<SamplingOutput>();
  sampling_output->schedule_id = 42;
  sampling_output->build_ahead_tokens = {{1001, 7}};
  driver.UpdateSamplingOutput(sampling_output);

  EXPECT_EQ(driver.pending_build_ahead_tokens_.at(42).at(1001), 7);
  EXPECT_EQ(driver.delivered_build_ahead_tokens_.at(42).size(), 1u);
}

TEST_F(ModelDriverTest, FullSamplingOutputUpdatesRequestAndSerializedSchedulerResult) {
  ConfigureContext(/*world_size=*/1, /*node_rank=*/0);
  auto driver = MakeDriver();
  auto stub = std::make_shared<StubScheduleProcessor>();
  driver.SetScheduleProcessor(stub);

  auto request = MakeInferRequest(1001);
  auto schedule_result = std::make_shared<ScheduleResult>();
  schedule_result->running_reqs[request->req_id] = request;
  driver.schedule_result_map_[42] = schedule_result;

  auto sampling_output = std::make_shared<SamplingOutput>();
  sampling_output->schedule_id = 42;
  sampling_output->target_responses[request->req_id]["logits"] = PythonTensor{{1, 2, 3, 4}, {1}, "float32"};
  sampling_output->target_logprobs[request->req_id] = {{{7, -0.5f}}};
  auto& sampling_result = sampling_output->sampling_result[request->req_id];
  sampling_result.generated_tokens = {7};
  sampling_result.accepted_tokens = {5, 6};
  sampling_result.draft_tokens.mtp = {8, 9};

  driver.UpdateSamplingOutput(sampling_output);

  EXPECT_EQ(request->generated_tokens, (std::vector<int>{7}));
  EXPECT_EQ(request->accepted_tokens, (std::vector<int>{5, 6}));
  EXPECT_EQ(request->draft_tokens.mtp, (std::vector<int>{8, 9}));
  EXPECT_EQ(request->response.at("logits").data, (std::vector<uint8_t>{1, 2, 3, 4}));
  EXPECT_EQ(request->logprobs, (std::vector<std::vector<std::pair<int, float>>>{{{7, -0.5f}}}));
  GenerationResult decoded_generation_result;
  decoded_generation_result.DeserializeFromVector(stub->last_gen_.serialized_results.at(request->req_id));
  EXPECT_EQ(decoded_generation_result.generated_tokens, (std::vector<int>{7}));
  EXPECT_EQ(decoded_generation_result.accepted_tokens, (std::vector<int>{5, 6}));
  EXPECT_EQ(decoded_generation_result.draft_tokens.mtp, (std::vector<int>{8, 9}));
  EXPECT_EQ(stub->lock_count_, 1u);
  EXPECT_EQ(stub->unlock_count_, 1u);
  EXPECT_EQ(driver.schedule_result_map_.count(42), 0u);
}

TEST_F(ModelDriverTest, FullResultDoesNotRedeliverRegisteredDependency) {
  ConfigureContext(/*world_size=*/2, /*node_rank=*/0);
  auto driver = MakeDriver();
  auto stub = std::make_shared<StubScheduleProcessor>();
  driver.SetScheduleProcessor(stub);

  auto request = MakeInferRequest(1001);
  auto schedule_result = std::make_shared<ScheduleResult>();
  schedule_result->running_reqs[request->req_id] = request;
  driver.schedule_result_map_[42] = schedule_result;
  driver.build_ahead_dependencies_[42].insert(request->req_id);
  driver.delivered_build_ahead_tokens_[42].insert(request->req_id);

  auto sampling_output = std::make_shared<SamplingOutput>();
  sampling_output->schedule_id = 42;
  sampling_output->sampling_result[request->req_id].generated_tokens = {7};
  driver.UpdateSamplingOutput(sampling_output);

  EXPECT_EQ(request->generated_tokens, (std::vector<int>{7}));
  EXPECT_EQ(stub->lock_count_, 1u);
  EXPECT_EQ(stub->unlock_count_, 1u);
  EXPECT_TRUE(driver.build_ahead_dependencies_.empty());
  EXPECT_TRUE(driver.delivered_build_ahead_tokens_.empty());
}

TEST_F(ModelDriverTest, FailedSamplingOutputPreservesErrorAndDiscardsInvalidResults) {
  ConfigureContext(/*world_size=*/1, /*node_rank=*/0);
  auto driver = MakeDriver();
  auto stub = std::make_shared<StubScheduleProcessor>();
  driver.SetScheduleProcessor(stub);

  auto failed = MakeInferRequest(4001);
  auto healthy = MakeInferRequest(4002);
  auto schedule_result = std::make_shared<ScheduleResult>();
  schedule_result->running_reqs[failed->req_id] = failed;
  schedule_result->running_reqs[healthy->req_id] = healthy;
  driver.schedule_result_map_[60] = schedule_result;

  auto sampling_output = std::make_shared<SamplingOutput>();
  sampling_output->schedule_id = 60;
  sampling_output->request_errors.emplace(failed->req_id, Status(RET_INFER_FAILED, "injected failure"));
  sampling_output->target_responses[failed->req_id]["logits"] = PythonTensor{{1, 2, 3, 4}, {1}, "float32"};
  sampling_output->target_logprobs[failed->req_id] = {{{99, -0.5f}}};
  sampling_output->sampling_result[failed->req_id].generated_tokens = {99};
  sampling_output->sampling_result[healthy->req_id].generated_tokens = {10};
  driver.UpdateSamplingOutput(sampling_output);

  EXPECT_EQ(failed->finish_status.GetCode(), RET_INFER_FAILED);
  EXPECT_EQ(failed->finish_status.GetMessage(), "injected failure");
  EXPECT_TRUE(failed->response.empty());
  EXPECT_TRUE(failed->logprobs.empty());
  EXPECT_TRUE(failed->generated_tokens.empty());
  EXPECT_EQ(healthy->generated_tokens, (std::vector<int>{10}));
  EXPECT_EQ(stub->last_gen_.serialized_results.count(failed->req_id), 0u);
  EXPECT_EQ(stub->last_gen_.serialized_results.count(healthy->req_id), 1u);
  EXPECT_TRUE(sampling_output->request_errors.empty());
  EXPECT_EQ(driver.schedule_result_map_.count(60), 0u);
  EXPECT_EQ(stub->lock_count_, 1u);
  EXPECT_EQ(stub->unlock_count_, 1u);
}

TEST_F(ModelDriverTest, DependenciesDispatchBufferedAndFallbackTokensOverIpc) {
  ScopedEnvironmentVariable ipc_name_scope("KSANA_IPC_NAME",
                                           "ksana_model_driver_handoff_" + std::to_string(getpid()));
  auto engine_ipc = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/true,
                                                     /*executor_id=*/-1, /*initialize_device=*/false,
                                                     /*long_task_thread_num=*/1);
  auto executor_ipc = std::make_shared<IpcFuncWrapper>(/*executor_num=*/1, /*is_engine=*/false,
                                                       /*executor_id=*/0, /*initialize_device=*/false,
                                                       /*long_task_thread_num=*/1);
  auto normal_schedule_queue = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();
  auto token_handoff_queue = std::make_shared<BlockingQueue<std::shared_ptr<ScheduleOutput>>>();
  ASSERT_TRUE(executor_ipc->SetScheduleOutputRecvQueue(normal_schedule_queue, token_handoff_queue).OK());

  ConfigureContext(/*world_size=*/1, /*node_rank=*/0);
  auto driver = MakeDriver();
  auto stub = std::make_shared<StubScheduleProcessor>();
  driver.SetScheduleProcessor(stub);
  driver.SetIpcFuncWrapper(engine_ipc);

  // The compact result for schedule 42 arrived before schedule 43 declared
  // its dependency. HandleSchedule must release it exactly once while still
  // dispatching schedule 43 through the normal queue.
  driver.schedule_result_map_[42] = std::make_shared<ScheduleResult>();
  driver.pending_build_ahead_tokens_[42][1001] = 7;
  auto dependent_output = std::make_shared<ScheduleOutput>();
  dependent_output->schedule_id = 43;
  dependent_output->build_ahead_dependencies = {
      {2001, 404},  // stale source: ignore
      {2002, 42},   // live source without a buffered token: register only
      {1001, 42},   // live source with a buffered token: dispatch now
  };
  auto dependent_result = std::make_shared<ScheduleResult>();
  dependent_result->schedule_output = dependent_output;
  stub->next_results_ = {dependent_result};

  ASSERT_TRUE(driver.HandleSchedule().OK());
  auto buffered_token_handoff = token_handoff_queue->Get(/*timeout_ms=*/2000);
  auto dispatched_schedule_output = normal_schedule_queue->Get(/*timeout_ms=*/2000);
  ASSERT_NE(buffered_token_handoff, nullptr);
  ASSERT_NE(dispatched_schedule_output, nullptr);
  EXPECT_EQ(buffered_token_handoff->schedule_id, 42u);
  EXPECT_EQ(buffered_token_handoff->build_ahead_tokens, (std::vector<std::pair<int64_t, int>>{{1001, 7}}));
  EXPECT_EQ(dispatched_schedule_output->schedule_id, 43u);
  EXPECT_EQ(driver.pending_build_ahead_tokens_.at(42).count(1001), 0u);
  EXPECT_EQ(driver.build_ahead_dependencies_.at(42).count(1001), 1u);
  EXPECT_EQ(driver.build_ahead_dependencies_.at(42).count(2002), 1u);
  EXPECT_EQ(driver.build_ahead_dependencies_.count(404), 0u);

  // If the compact result never arrives, the full sampling result is the
  // fallback producer for an already-registered dependent step.
  ConfigureContext(/*world_size=*/2, /*node_rank=*/0);
  auto request = MakeInferRequest(3001);
  auto source_result = std::make_shared<ScheduleResult>();
  source_result->running_reqs[request->req_id] = request;
  driver.schedule_result_map_[50] = source_result;
  driver.build_ahead_dependencies_[50].insert(request->req_id);

  auto sampling_output = std::make_shared<SamplingOutput>();
  sampling_output->schedule_id = 50;
  sampling_output->sampling_result[request->req_id].generated_tokens = {9};
  driver.UpdateSamplingOutput(sampling_output);

  auto fallback_token_handoff = token_handoff_queue->Get(/*timeout_ms=*/2000);
  ASSERT_NE(fallback_token_handoff, nullptr);
  EXPECT_EQ(fallback_token_handoff->schedule_id, 50u);
  EXPECT_EQ(fallback_token_handoff->build_ahead_tokens, (std::vector<std::pair<int64_t, int>>{{3001, 9}}));
  EXPECT_EQ(request->generated_tokens, (std::vector<int>{9}));
  EXPECT_EQ(stub->lock_count_, 1u);
  EXPECT_EQ(stub->unlock_count_, 1u);
}

}  // namespace ksana_llm
