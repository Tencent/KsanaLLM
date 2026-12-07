/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "device/hygon/graph/graph_executor.h"
#include "device/hygon/graph/graph_request_target.h"
#include "device/hygon/graph/graph_shape.h"

#include <hip/hip_runtime.h>

#include <future>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "utils/tensor.h"

namespace ksana_llm {
namespace {

struct CaptureState {
  int begins = 0;
  int ends = 0;
  int aborts = 0;
  int replays = 0;
  int pools = 0;
  int segments_destroyed = 0;
  bool pool_alive = false;
  bool fail_begin = false;
  bool fail_end = false;
  bool fail_abort = false;
  bool unusable = false;
  bool empty = false;
  std::vector<int> instructions;
  GraphCaptureMode mode = GraphCaptureMode::GLOBAL;
};

class TestPool : public DeviceGraphPool {
 public:
  explicit TestPool(CaptureState& state) : state_(state) {
    ++state_.pools;
    state_.pool_alive = true;
  }
  ~TestPool() override { state_.pool_alive = false; }

 private:
  CaptureState& state_;
};
class TestSegment : public DeviceGraphSegment {
 public:
  explicit TestSegment(CaptureState& state) : state_(state) {}
  ~TestSegment() override {
    EXPECT_TRUE(state_.pool_alive);
    ++state_.segments_destroyed;
  }
  Status Replay(const GraphReplayConfig&) override {
    ++state_.replays;
    state_.instructions.push_back(1);
    return Status();
  }

 private:
  CaptureState& state_;
};
class TestBackend : public DeviceGraphBackend {
 public:
  explicit TestBackend(CaptureState& state) : state_(state) {}
  const char* Name() const override { return "test"; }
  std::unique_ptr<DeviceGraphPool> CreatePool() override { return std::make_unique<TestPool>(state_); }
  Status BeginCapture(const GraphCaptureConfig& config) override {
    ++state_.begins;
    state_.mode = config.mode;
    EXPECT_NE(config.pool, nullptr);
    return state_.fail_begin ? Status(RET_GRAPH_CAPTURE_FAILED, "begin failed") : Status();
  }
  bool CaptureContextUsable() const override { return !state_.unusable; }
  Status EndCapture(std::unique_ptr<DeviceGraphSegment>* segment) override {
    ++state_.ends;
    if (state_.fail_end) return Status(RET_GRAPH_CAPTURE_FAILED, "end failed");
    if (!state_.empty) *segment = std::make_unique<TestSegment>(state_);
    return Status();
  }
  Status AbortCapture() override {
    ++state_.aborts;
    return state_.fail_abort ? Status(RET_GRAPH_CAPTURE_FAILED, "abort failed") : Status();
  }
  Status Synchronize(void*) override { return Status(); }

 private:
  CaptureState& state_;
};
class TestAttention : public GraphEagerRunner {
 public:
  TestAttention(CaptureState& state, std::vector<size_t>& tokens) : state_(state), tokens_(tokens) {}
  Status Run(const GraphRuntimeContext& context) override {
    state_.instructions.push_back(2);
    tokens_.push_back(context.actual_tokens);
    return Status();
  }

 private:
  CaptureState& state_;
  std::vector<size_t>& tokens_;
};

GraphExecutionConfig Config() {
  GraphExecutionConfig config;
  config.prefill_mode = GraphExecutionMode::PIECEWISE;
  config.warmup_steps = 0;
  return config;
}
GraphExecuteRequest Request(size_t actual = 63) {
  GraphExecuteRequest request;
  request.actual_tokens = actual;
  request.bucket_tokens = GraphPrefillTokenBucket(actual);
  request.startup_capture = true;
  return request;
}

TEST(GraphExecutorTest, PiecewiseDecodeSeparatesRequestCountsForStatefulRegions) {
  CaptureState state;
  auto config = Config();
  config.decode_mode = GraphExecutionMode::PIECEWISE;
  config.capture_policy = GraphCapturePolicy::LAZY;
  config.max_decode_batch_size = 8;
  GraphExecutor executor(config, std::make_unique<TestBackend>(state));
  auto request = Request(4);
  request.stage = GraphExecutionStage::DECODE;
  request.workload = GraphWorkload::MTP_TARGET_VERIFY;
  request.batch_size = 1;
  request.query_shape = {4, 1, 8};
  int workload_calls = 0;
  auto workload = [&]() {
    ++workload_calls;
    return Status();
  };
  ASSERT_TRUE(executor.Execute(request, workload, workload).OK());
  // Four token rows may represent one q=4 request or two q=2 requests.
  // Captured GDN kernels retain the request count in their launch grids.
  request.batch_size = 2;
  request.query_shape = {2, 2, 8};
  ASSERT_TRUE(executor.Execute(request, workload, workload).OK());
  EXPECT_EQ(state.begins, 2);
  EXPECT_EQ(workload_calls, 2);
  request.batch_size = 1;
  request.query_shape = {4, 1, 8};
  ASSERT_TRUE(executor.Execute(request, workload, workload).OK());
  EXPECT_EQ(state.begins, 2);
  EXPECT_EQ(workload_calls, 2);
  EXPECT_EQ(state.replays, 3);
}

TEST(GraphExecutorTest, CanonicalBucketsAndStartupInputsCoverPaddingBoundaries) {
  EXPECT_EQ(GraphPrefillTokenBucket(0), 0);
  EXPECT_EQ(GraphPrefillTokenBucket(1), 1);
  EXPECT_EQ(GraphPrefillTokenBucket(3), 4);
  EXPECT_EQ(GraphPrefillTokenBucket(5), 8);
  EXPECT_EQ(GraphPrefillTokenBucket(249), 256);
  EXPECT_EQ(GraphPrefillTokenBucket(257), 272);
  EXPECT_EQ(GraphPrefillTokenBucket(std::numeric_limits<size_t>::max()), std::numeric_limits<size_t>::max());
  EXPECT_FALSE(GraphDensePrefillCaptureSupported(1));
  EXPECT_FALSE(GraphDensePrefillCaptureSupported(8193));
  EXPECT_FALSE(GraphDensePrefillCaptureSupported(510, 510));
  for (size_t bucket : GraphPiecewiseDensePrefillCaptureSizes(8192)) {
    const auto batch = MakePiecewiseDensePrefillCaptureBatch(bucket, 64, 255);
    ASSERT_TRUE(batch.Valid()) << bucket;
    EXPECT_EQ(GraphPrefillTokenBucket(batch.actual_tokens), bucket);
    EXPECT_LE(batch.batch_size, 255);
    EXPECT_LE(batch.sequence_length, 64);
  }
  EXPECT_FALSE(MakePiecewiseDensePrefillCaptureBatch(64, 1, 255).Valid());
  EXPECT_FALSE(MakePiecewiseDensePrefillCaptureBatch(64, 64, 0).Valid());
}

TEST(GraphExecutorTest, OnlyFinalLogitsTargetsCanReuseTransformerPrograms) {
  auto targets = std::make_shared<std::unordered_map<std::string, TargetDescribe>>();
  (*targets)["logits"] = MakeGraphStartupCaptureRequestTarget();
  EXPECT_TRUE(IsGraphCompatibleRequestTarget(targets));
  (*targets)["logits"].cutoff_layer = {1};
  EXPECT_FALSE(IsGraphCompatibleRequestTarget(targets));
  (*targets)["logits"].cutoff_layer.clear();
  targets->emplace("layernorm", TargetDescribe{});
  EXPECT_FALSE(IsGraphCompatibleRequestTarget(targets));
}

TEST(GraphExecutorTest, WarmupCaptureAndReplayUseCurrentEagerAttentionContextInOrder) {
  CaptureState state;
  std::vector<size_t> attention_tokens;
  auto config = Config();
  config.warmup_steps = 1;
  config.capture_mode = GraphCaptureMode::THREAD_LOCAL;
  GraphExecutor executor(config, std::make_unique<TestBackend>(state));
  auto request = Request(63);
  int workload_calls = 0, fallback_calls = 0;
  auto workload = [&]() {
    ++workload_calls;
    EXPECT_TRUE(GraphCaptureContext::IsPiecewiseActive());
    EXPECT_EQ(GraphCaptureContext::BucketTokens(), 64);
    return GraphCaptureContext::RunEager(std::make_unique<TestAttention>(state, attention_tokens));
  };
  auto fallback = [&]() {
    ++fallback_calls;
    return Status();
  };
  ASSERT_TRUE(executor.Execute(request, workload, fallback).OK());
  EXPECT_FALSE(executor.HasProgram(request));
  EXPECT_EQ(state.begins, 0);
  ASSERT_TRUE(executor.Execute(request, workload, fallback).OK());
  EXPECT_TRUE(executor.HasProgram(request));
  EXPECT_EQ(state.instructions, (std::vector<int>{2, 1, 2, 1}));
  EXPECT_EQ(state.mode, GraphCaptureMode::THREAD_LOCAL);
  state.instructions.clear();
  request.startup_capture = false;
  request.actual_tokens = 57;
  ASSERT_TRUE(executor.Execute(request, workload, fallback).OK());
  EXPECT_EQ(workload_calls, 2);
  EXPECT_EQ(fallback_calls, 0);
  EXPECT_EQ(attention_tokens, (std::vector<size_t>{63, 63, 57}));
  EXPECT_EQ(state.instructions, (std::vector<int>{1, 2, 1}));
  EXPECT_FALSE(GraphCaptureContext::IsPiecewiseActive());
}

TEST(GraphExecutorTest, RuntimeMissUsesActualShapeCallbackWithoutOnlineCapture) {
  CaptureState state;
  GraphExecutor executor(Config(), std::make_unique<TestBackend>(state));
  auto request = Request();
  request.startup_capture = false;
  int workloads = 0, fallbacks = 0;
  ASSERT_TRUE(executor
                  .Execute(
                      request,
                      [&]() {
                        ++workloads;
                        return Status();
                      },
                      [&]() {
                        ++fallbacks;
                        return Status();
                      })
                  .OK());
  EXPECT_EQ(workloads, 0);
  EXPECT_EQ(fallbacks, 1);
  EXPECT_EQ(state.begins, 0);
}

TEST(GraphExecutorTest, ProgramCapacityKeepsExistingProgramsAndFallbacksForRuntimeMisses) {
  CaptureState state;
  auto config = Config();
  config.max_cached_programs = 1;
  GraphExecutor executor(config, std::make_unique<TestBackend>(state));
  auto work = []() { return Status(); };
  ASSERT_TRUE(executor.Execute(Request(64), work, work).OK());
  EXPECT_EQ(executor.Execute(Request(128), work, work).GetCode(), RET_GRAPH_CAPTURE_NOT_SUPPORTED);
  auto miss = Request(128);
  miss.startup_capture = false;
  int fallback = 0;
  EXPECT_TRUE(executor
                  .Execute(miss, work,
                           [&]() {
                             ++fallback;
                             return Status();
                           })
                  .OK());
  EXPECT_EQ(fallback, 1);
  EXPECT_EQ(state.begins, 1);
  EXPECT_TRUE(executor.HasProgram(Request(64)));
}

TEST(GraphExecutorTest, SharesPoolButSeparatesStableInputSlotsAndDestroysProgramsFirst) {
  CaptureState state;
  {
    GraphExecutor executor(Config(), std::make_unique<TestBackend>(state));
    auto work = []() { return Status(); };
    auto request = Request(64);
    ASSERT_TRUE(executor.Execute(request, work, work).OK());
    request.input_slot = 1;
    EXPECT_FALSE(executor.HasProgram(request));
    ASSERT_TRUE(executor.Execute(request, work, work).OK());
    EXPECT_EQ(state.pools, 1);
    EXPECT_EQ(state.begins, 2);
  }
  EXPECT_FALSE(state.pool_alive);
  EXPECT_EQ(state.segments_destroyed, 2);
}

TEST(GraphExecutorTest, InvalidOrDisabledShapesNeverEnterCapture) {
  CaptureState state;
  GraphExecutor executor(Config(), std::make_unique<TestBackend>(state));
  auto request = Request();
  request.bucket_tokens = 1;
  auto work = []() { return Status(); };
  EXPECT_EQ(executor.Execute(request, work, work).GetCode(), RET_INVALID_ARGUMENT);
  auto config = Config();
  config.prefill_mode = GraphExecutionMode::DISABLED;
  GraphExecutor disabled(config, std::make_unique<TestBackend>(state));
  int fallbacks = 0;
  EXPECT_TRUE(disabled
                  .Execute(Request(), work,
                           [&]() {
                             ++fallbacks;
                             return Status();
                           })
                  .OK());
  EXPECT_EQ(fallbacks, 1);
  EXPECT_EQ(state.begins, 0);
}

TEST(GraphExecutorTest, WorkloadFailureAndExceptionAbortOnceWithoutImmediateResubmission) {
  for (bool throws : {false, true}) {
    CaptureState state;
    GraphExecutor executor(Config(), std::make_unique<TestBackend>(state));
    int fallbacks = 0;
    auto work = [&]() -> Status {
      if (throws) throw std::runtime_error("model error");
      return Status(RET_GRAPH_CAPTURE_NOT_SUPPORTED, "unsupported captured operator");
    };
    auto fallback = [&]() {
      ++fallbacks;
      return Status();
    };
    if (throws)
      EXPECT_THROW(executor.Execute(Request(), work, fallback), std::runtime_error);
    else
      EXPECT_EQ(executor.Execute(Request(), work, fallback).GetCode(), RET_GRAPH_CAPTURE_NOT_SUPPORTED);
    EXPECT_EQ(state.aborts, 1);
    EXPECT_EQ(state.ends, 0);
    EXPECT_EQ(fallbacks, 0);
    EXPECT_FALSE(GraphCaptureContext::IsPiecewiseActive());
    EXPECT_TRUE(executor.CheckUsable().OK());
    auto runtime = Request();
    runtime.startup_capture = false;
    EXPECT_TRUE(executor.Execute(runtime, work, fallback).OK());
    EXPECT_EQ(fallbacks, 1);
  }
}

TEST(GraphExecutorTest, CleanupFailurePoisonsEverySubsequentShape) {
  for (int failure = 0; failure < 3; ++failure) {
    CaptureState state;
    state.fail_begin = failure == 0;
    state.fail_end = failure == 1;
    state.fail_abort = failure == 2;
    state.unusable = failure != 2;
    GraphExecutor executor(Config(), std::make_unique<TestBackend>(state));
    auto work = [&]() { return failure == 2 ? Status(RET_GRAPH_CAPTURE_NOT_SUPPORTED, "model") : Status(); };
    int fallbacks = 0;
    auto fallback = [&]() {
      ++fallbacks;
      return Status();
    };
    EXPECT_EQ(executor.Execute(Request(), work, fallback).GetCode(), RET_RUNTIME_FAILED);
    EXPECT_FALSE(executor.CheckUsable().OK());
    auto later = Request(4096);
    later.startup_capture = false;
    EXPECT_EQ(executor.Execute(later, work, fallback).GetCode(), RET_RUNTIME_FAILED);
    EXPECT_EQ(fallbacks, 0);
  }
}

TEST(GraphExecutorTest, CleanEndFailureReleasesAdmissionAndCanRetryAtStartup) {
  CaptureState state;
  state.fail_end = true;
  auto config = Config();
  config.max_cached_programs = 1;
  GraphExecutor executor(config, std::make_unique<TestBackend>(state));
  auto work = []() { return Status(); };
  EXPECT_EQ(executor.Execute(Request(), work, work).GetCode(), RET_GRAPH_CAPTURE_FAILED);
  EXPECT_TRUE(executor.CheckUsable().OK());
  state.fail_end = false;
  ASSERT_TRUE(executor.Execute(Request(128), work, work).OK());
  EXPECT_TRUE(executor.HasProgram(Request(128)));
}

TEST(GraphExecutorTest, AcceptedEmptySegmentsKeepTheEagerInstruction) {
  CaptureState state;
  state.empty = true;
  GraphExecutor executor(Config(), std::make_unique<TestBackend>(state));
  std::vector<size_t> tokens;
  auto work = [&]() { return GraphCaptureContext::RunEager(std::make_unique<TestAttention>(state, tokens)); };
  ASSERT_TRUE(executor.Execute(Request(), work, []() { return Status(); }).OK());
  EXPECT_EQ(state.replays, 0);
  EXPECT_EQ(tokens, (std::vector<size_t>{63}));
  EXPECT_EQ(GraphCaptureContext::RunEager(nullptr).GetCode(), RET_INVALID_ARGUMENT);
}

TEST(HygonGraphBackendTest, SegmentReplaysAfterCaptureThreadAndBackendAreReleased) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) GTEST_SKIP() << "No DCU device";
  Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {16});
  std::promise<std::unique_ptr<DeviceGraphSegment>> completed;
  auto ready = completed.get_future();
  std::thread worker([&]() {
    try {
      if (hipSetDevice(0) != hipSuccess) throw std::runtime_error("set capture device");
      hipStream_t stream = nullptr;
      if (hipStreamCreate(&stream) != hipSuccess) throw std::runtime_error("create capture stream");
      auto backend = CreateDeviceGraphBackend();
      auto pool = backend->CreatePool();
      Status status = backend->BeginCapture({stream, pool.get(), GraphCaptureMode::GLOBAL});
      if (!status.OK()) throw std::runtime_error(status.ToString());
      if (hipMemsetAsync(output.GetPtr<void>(), 7, 16, stream) != hipSuccess) {
        backend->AbortCapture();
        throw std::runtime_error("capture memset");
      }
      std::unique_ptr<DeviceGraphSegment> segment;
      status = backend->EndCapture(&segment);
      hipStreamDestroy(stream);
      if (!status.OK() || !segment) throw std::runtime_error("end capture");
      completed.set_value(std::move(segment));
    } catch (...) {
      completed.set_exception(std::current_exception());
    }
  });
  worker.join();
  auto segment = ready.get();
  hipStream_t stream = nullptr;
  ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
  ASSERT_TRUE(segment->Replay({stream}).OK());
  ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
  std::vector<uint8_t> values(16);
  ASSERT_EQ(hipMemcpy(values.data(), output.GetPtr<void>(), values.size(), hipMemcpyDeviceToHost), hipSuccess);
  EXPECT_EQ(values, std::vector<uint8_t>(16, 7));
  segment.reset();
  EXPECT_EQ(hipStreamDestroy(stream), hipSuccess);
}

TEST(DcuGraphExecutorTest, LazyFullSeparatesQueryPartitionsAndInputSlots) {
  CaptureState state;
  auto config = Config();
  config.prefill_mode = GraphExecutionMode::DISABLED;
  config.decode_mode = GraphExecutionMode::FULL;
  config.capture_policy = GraphCapturePolicy::LAZY;
  GraphExecutor executor(config, std::make_unique<TestBackend>(state));
  GraphExecuteRequest request = Request(4);
  request.bucket_tokens = 4;
  request.startup_capture = false;
  request.stage = GraphExecutionStage::DECODE;
  request.mode = GraphExecutionMode::FULL;
  request.workload = GraphWorkload::MTP_TARGET_VERIFY;
  request.batch_size = 2;
  request.sequence_bucket = 512;
  request.query_shape = {3, 1, 8, 1, 1, 4};
  size_t calls = 0;
  auto work = [&]() {
    EXPECT_TRUE(GraphCaptureContext::IsFullActive());
    EXPECT_FALSE(GraphCaptureContext::IsPiecewiseActive());
    ++calls;
    return Status();
  };
  auto unexpected_fallback = []() {
    ADD_FAILURE() << "unexpected eager fallback";
    return Status();
  };
  ASSERT_TRUE(executor.Execute(request, work, unexpected_fallback).OK());
  ASSERT_TRUE(executor.Execute(request, work, unexpected_fallback).OK());
  EXPECT_EQ(calls, 1u);
  EXPECT_EQ(state.replays, 2);
  request.query_shape = {2, 2, 8};
  ASSERT_FALSE(executor.HasProgram(request));
  ASSERT_TRUE(executor.Execute(request, work, unexpected_fallback).OK());
  request.input_slot += 1;
  ASSERT_FALSE(executor.HasProgram(request));
  ASSERT_TRUE(executor.Execute(request, work, unexpected_fallback).OK());
  EXPECT_EQ(calls, 3u);
  EXPECT_EQ(state.begins, 3);
  EXPECT_FALSE(GraphCaptureContext::IsFullActive());
}

TEST(DcuGraphExecutorTest, LazyWarmupThenSingleCaptureDoesNotReenterBodyOnCacheHit) {
  CaptureState state;
  auto config = Config();
  config.decode_mode = GraphExecutionMode::FULL;
  config.capture_policy = GraphCapturePolicy::LAZY;
  config.warmup_steps = 1;
  GraphExecutor executor(config, std::make_unique<TestBackend>(state));
  GraphExecuteRequest request = Request(4);
  request.bucket_tokens = 4;
  request.startup_capture = false;
  request.stage = GraphExecutionStage::DECODE;
  request.mode = GraphExecutionMode::FULL;
  request.batch_size = 4;
  size_t calls = 0;
  auto work = [&]() {
    ++calls;
    return Status();
  };
  ASSERT_TRUE(executor.Execute(request, work, work).OK());
  EXPECT_EQ(state.begins, 0);
  EXPECT_FALSE(executor.HasProgram(request));
  ASSERT_TRUE(executor.Execute(request, work, work).OK());
  EXPECT_EQ(state.begins, 1);
  EXPECT_TRUE(executor.HasProgram(request));
  ASSERT_TRUE(executor.Execute(request, work, work).OK());
  EXPECT_EQ(calls, 2u);
  EXPECT_EQ(state.replays, 2);
}

TEST(DcuGraphExecutorTest, DraftPiecewiseUsesCurrentAttentionAndNeverReusesTargetGraph) {
  CaptureState state;
  auto config = Config();
  config.decode_mode = GraphExecutionMode::FULL;
  config.capture_policy = GraphCapturePolicy::LAZY;
  GraphExecutor executor(config, std::make_unique<TestBackend>(state));
  GraphExecuteRequest request = Request(4);
  request.bucket_tokens = 4;
  request.startup_capture = false;
  request.stage = GraphExecutionStage::DECODE;
  request.mode = GraphExecutionMode::PIECEWISE;
  request.workload = GraphWorkload::MTP_DRAFT;
  request.batch_size = 2;
  request.query_shape = {2, 2, 8};
  size_t calls = 0;
  std::vector<size_t> eager_tokens;
  auto work = [&]() {
    ++calls;
    return GraphCaptureContext::RunEager(std::make_unique<TestAttention>(state, eager_tokens));
  };
  ASSERT_TRUE(executor.Execute(request, work, work).OK());
  request.query_shape = {2, 2, 16};
  ASSERT_TRUE(executor.Execute(request, work, work).OK());
  EXPECT_EQ(calls, 1u);
  EXPECT_EQ(eager_tokens, (std::vector<size_t>{4, 4}));
  request.workload = GraphWorkload::MTP_TARGET_VERIFY;
  request.mode = GraphExecutionMode::FULL;
  EXPECT_FALSE(executor.HasProgram(request));
  request.workload = GraphWorkload::DFLASH_TARGET_VERIFY;
  EXPECT_FALSE(executor.HasProgram(request));
}

}  // namespace
}  // namespace ksana_llm
