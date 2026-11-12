/* Copyright 2026 Tencent Inc. All rights reserved. */
#include "layers/nvidia/low_precision_all_reduce.h"

#include <cuda_fp8.h>
#include <dlfcn.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "configure/env_setup.h"
#include "configure/environment.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "layers/low_precision_all_reduce_sum_layer.h"

namespace ksana_llm {
// Selection tests use metadata only; no fake buffer is ever submitted to CUDA.
struct LparLayerTestPeer {
  static void Configure(LowPrecisionAllReduceSumLayer& layer, const char* threshold, bool required, int tp = 8) {
    layer.rank_ = 0;
    layer.tp_size_ = tp;
    layer.world_ = tp;
    layer.threshold_ = ParseLparThreshold(threshold);
    layer.fp8_required_ = required;
    layer.capacity_ = 8ul * 1024 * 1024;
    layer.collective_ = required ? std::make_unique<LowPrecisionAllReduce>() : nullptr;
  }
};
namespace {
void CheckCuda(cudaError_t e) {
  if (e != cudaSuccess) {
    std::cerr << cudaGetErrorString(e);
    std::abort();
  }
}
void CheckNccl(ncclResult_t e) {
  if (e != ncclSuccess) {
    std::cerr << ncclGetErrorString(e);
    std::abort();
  }
}
void CheckStatus(const Status& status) {
  if (!status.OK()) {
    std::cerr << status.ToString();
    std::abort();
  }
}

class Barrier {
 public:
  explicit Barrier(int n) : size_(n) {}
  void Wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    const size_t generation = generation_;
    if (++arrivals_ == size_) {
      arrivals_ = 0;
      ++generation_;
      condition_.notify_all();
    } else {
      condition_.wait(lock, [this, generation] { return generation_ != generation; });
    }
  }

 private:
  int size_, arrivals_{0};
  size_t generation_{0};
  std::mutex mutex_;
  std::condition_variable condition_;
};

class LparTest : public testing::Test {
 protected:
  const int kWorld = std::getenv("KSANA_LPAR_TEST_WORLD") ? std::stoi(std::getenv("KSANA_LPAR_TEST_WORLD")) : 8;
  std::array<ncclComm_t, 8> comms_{};
  Barrier barrier_{kWorld};

  void SetUp() override {
    int count = 0;
    CheckCuda(cudaGetDeviceCount(&count));
    ASSERT_TRUE(kWorld == 4 || kWorld == 8);
    if (count < kWorld) GTEST_SKIP() << "LPAR tests require the configured TP group's visible GPUs";
    std::array<int, 8> devices{0, 1, 2, 3, 4, 5, 6, 7};
    CheckNccl(ncclCommInitAll(comms_.data(), kWorld, devices.data()));
  }
  void TearDown() override {
    for (int r = 0; r < std::min(kWorld, 8); ++r)
      if (comms_[r]) {
        CheckCuda(cudaSetDevice(r));
        CheckNccl(ncclCommDestroy(comms_[r]));
      }
  }
  void Parallel(const std::function<void(int, cudaStream_t)>& fn) {
    std::vector<std::thread> threads;
    for (int r = 0; r < kWorld; ++r)
      threads.emplace_back([&, r] {
        CheckCuda(cudaSetDevice(r));
        cudaStream_t stream;
        CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        fn(r, stream);
        CheckCuda(cudaStreamSynchronize(stream));
        CheckCuda(cudaStreamDestroy(stream));
      });
    for (auto& thread : threads) thread.join();
  }

  static float Input(int pattern, size_t i, int rank) {
    switch (pattern) {
      case 0:
        return 0;
      case 1:
        return 1;
      case 2:
        return static_cast<float>(rank + 1);
      case 3:
        return static_cast<float>(std::sin(i * 0.17 + rank * 2.7));
      case 4:
        return i % 8191 == 0 ? 100.0f * (rank + 1) : static_cast<float>(std::sin(i + rank));
      case 5:
        return (rank % 2 ? -1.0f : 1.0f) * (1.0f + (i % 17) * 0.01f);
      case 6:
        return 1e-35f * (rank + 1);
      case 7:
        return 1e30f * (rank + 1);
      case 8:
        return 1e-40f * (rank + 1);
      case 9: {
        const double u = (1 + ((i * 48271 + rank * 69621) % 1000003)) / 1000004.0;
        const double v = ((i * 7919 + rank * 31) % 100003) / 100003.0;
        return static_cast<float>(std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v));
      }
      case 10:
        return std::numeric_limits<float>::max() / 16;
      default:
        return 0;
    }
  }
};

TEST(LparConfigTest, HardwareScopeAndNativeNcclFeatureMinima) {
  EXPECT_TRUE(LparHardwareMatch(120, false).matched);
  for (int sm : {80, 89, 90, 100, 121, 130}) {
    EXPECT_FALSE(LparHardwareMatch(sm, false).matched);
  }
  EXPECT_FALSE(LparHardwareMatch(120, true).matched);
  EXPECT_FALSE(CheckLparNcclSupport(22304, 23102, 120).OK());
  EXPECT_FALSE(CheckLparNcclSupport(23102, 22304, 120).OK());
  EXPECT_TRUE(CheckLparNcclSupport(22403, 22403, 90).OK());
  EXPECT_FALSE(CheckLparNcclSupport(22403, 22403, 120).OK());
  EXPECT_FALSE(CheckLparNcclSupport(23102, 22500, 120).OK());
  EXPECT_FALSE(CheckLparNcclSupport(22500, 23102, 120).OK());
  EXPECT_FALSE(CheckLparNcclSupport(23102, 23102, 89).OK());
  for (int version : {22501, 22907, 23102, 23200}) {
    EXPECT_TRUE(CheckLparNcclSupport(version, version, 120).OK()) << version;
  }
}

TEST(LparConfigTest, ThreeIndependentMatchesAndRequiredAuto) {
  for (int bits = 0; bits < 8; ++bits) {
    LparMatches matches;
    matches.hardware.Require(bits & 1, "SM/topology");
    matches.config.Require(bits & 2, "model/parallelism/dtype/graph");
    matches.software.Require(bits & 4, "NCCL/PHB/build");
    for (const char* value : {"auto", "0", "1024", "inf"}) {
      bool required = true;
      const auto threshold = ParseLparThreshold(value);
      const auto status = DecideLparStartup(threshold, 8, matches, &required);
      const bool disabled = threshold.kind == LparThresholdKind::kDisabled;
      const bool auto_other_hardware = threshold.kind == LparThresholdKind::kAuto && !(bits & 1);
      EXPECT_EQ(status.OK(), disabled || auto_other_hardware || bits == 7) << bits << ':' << value;
      EXPECT_EQ(required, !disabled && bits == 7) << bits << ':' << value;
      if (!status.OK()) {
        EXPECT_NE(
            status.GetMessage().find((bits & 1) ? ((bits & 2) ? "software_match" : "config_match") : "hardware_match"),
            std::string::npos);
      }
      required = true;
      EXPECT_TRUE(DecideLparStartup(threshold, 1, matches, &required).OK());
      EXPECT_FALSE(required);
    }
  }
  bool required = true;
  EXPECT_FALSE(DecideLparStartup(ParseLparThreshold("invalid"), 1, {}, &required).OK());
  EXPECT_FALSE(required);
}

TEST(LparConfigTest, ConfigurationAndSoftwareFailureReasons) {
  EXPECT_TRUE(LparConfigMatch(true, 8, 8, 1, false, false, true).matched);
  EXPECT_TRUE(LparConfigMatch(true, 4, 4, 1, false, false, true).matched);
  const std::array<LparMatch, 7> invalid{
      LparConfigMatch(false, 8, 8, 1, false, false, true), LparConfigMatch(true, 2, 2, 1, false, false, true),
      LparConfigMatch(true, 8, 4, 1, false, false, true),  LparConfigMatch(true, 8, 8, 2, false, false, true),
      LparConfigMatch(true, 8, 8, 1, true, false, true),   LparConfigMatch(true, 8, 8, 1, false, true, true),
      LparConfigMatch(true, 8, 8, 1, false, false, false)};
  const char* reasons[]{"DSv4", "TP4/TP8", "differs", "ADP1", "CUDA Graph", "full shared", "BF16"};
  for (size_t i = 0; i < invalid.size(); ++i) {
    EXPECT_FALSE(invalid[i].matched);
    EXPECT_NE(invalid[i].reason.find(reasons[i]), std::string::npos);
  }
  EXPECT_TRUE(LparSoftwareMatch(true, CheckLparNcclSupport(23102, 22907, 120), "PHB").matched);
  EXPECT_FALSE(LparSoftwareMatch(false, Status(), "PHB").matched);
  for (const char* p2p : std::array<const char*, 6>{nullptr, "", "phb", "PHB ", "SYS", "NVL"}) {
    const auto match = LparSoftwareMatch(true, Status(), p2p);
    EXPECT_FALSE(match.matched);
    EXPECT_NE(match.reason.find("NCCL_P2P_LEVEL"), std::string::npos);
  }
  const auto match = LparSoftwareMatch(true, CheckLparNcclSupport(23102, 22304, 120), nullptr);
  EXPECT_NE(match.reason.find("E4M3"), std::string::npos);
  EXPECT_NE(match.reason.find("NCCL_P2P_LEVEL"), std::string::npos);
}

TEST(LparConfigTest, SelectionRejectsUnsupportedBuffersAboveAutoAndNumericThresholds) {
  Tensor input;
  input.dtype = TYPE_BF16;
  input.location = MemoryLocation::LOCATION_DEVICE;
  input.shape = {4ul * 1024 * 1024};
  input.data_ptr = reinterpret_cast<void*>(4096);
  for (const char* threshold : {"auto", "0", "1024"}) {
    LowPrecisionAllReduceSumLayer layer;
    LparLayerTestPeer::Configure(layer, threshold, true);
    bool selected = false;
    ASSERT_TRUE(layer.Select(input, &selected).OK());
    EXPECT_TRUE(selected);
    for (int failure = 0; failure < 4; ++failure) {
      Tensor invalid = input;
      if (failure == 0) invalid.dtype = TYPE_FP32;
      if (failure == 1) invalid.location = MemoryLocation::LOCATION_HOST;
      if (failure == 2) invalid.shape = {16ul * 1024 * 1024};
      if (failure == 3) invalid.data_ptr = nullptr;
      EXPECT_FALSE(layer.Select(invalid, &selected).OK()) << threshold << ':' << failure;
      EXPECT_FALSE(selected);
    }
    Tensor empty = input;
    empty.shape = {0};
    ASSERT_TRUE(layer.Select(empty, &selected).OK());
    EXPECT_FALSE(selected);
  }
  for (const char* threshold : {"auto", "inf", "1024"}) {
    LowPrecisionAllReduceSumLayer layer;
    LparLayerTestPeer::Configure(layer, threshold, false);
    bool selected = true;
    EXPECT_TRUE(layer.Select(input, &selected).OK());
    EXPECT_FALSE(selected);
  }
  LowPrecisionAllReduceSumLayer layer;
  LparLayerTestPeer::Configure(layer, "auto", true);
  input.shape = {LparThresholdBytes(ParseLparThreshold("auto"), 8) / 2};
  bool selected = true;
  EXPECT_TRUE(layer.Select(input, &selected).OK());
  EXPECT_FALSE(selected);
  ++input.shape[0];
  EXPECT_TRUE(layer.Select(input, &selected).OK());
  EXPECT_TRUE(selected);
  LparLayerTestPeer::Configure(layer, "0", false, 1);
  EXPECT_TRUE(layer.Select(input, &selected).OK());
  EXPECT_FALSE(selected);
}

TEST_F(LparTest, InitializationFailureAgreementAndRecovery) {
  Parallel([&](int rank, cudaStream_t stream) {
    const Status failed(RetCode::RET_INFER_FAILED, "injected local AOT/workspace failure");
    EXPECT_FALSE(AgreeLparInitialization(comms_[rank], rank == 3 ? failed : Status(), stream).OK());
    EXPECT_FALSE(AgreeLparInitialization(comms_[rank], failed, stream).OK());
    EXPECT_TRUE(AgreeLparInitialization(comms_[rank], Status(), stream).OK());
    LowPrecisionAllReduce invalid;
    EXPECT_FALSE(invalid.Init(comms_[rank], rank == 3 ? 0 : 17, LparMode::kFp8, stream).OK());
    LowPrecisionAllReduce valid;
    EXPECT_TRUE(valid.Init(comms_[rank], 17, LparMode::kFp8, stream).OK());
  });
}

TEST_F(LparTest, ProductionPrepareUsesGlobalTpAndCreatesOnlyMatchedLayers) {
  SetupDefaultRuntimeEnv();
  auto env = Singleton<Environment>::GetInstance();
  const auto original_model = env->GetBaseModelConfig();
  const char* names[]{"KSANA_LPAR_THRESHOLD", "KSANA_LPAR_MODE", "NCCL_P2P_LEVEL"};
  std::array<bool, 3> present;
  std::array<std::string, 3> values;
  for (size_t i = 0; i < 3; ++i) {
    present[i] = std::getenv(names[i]) != nullptr;
    if (present[i]) values[i] = std::getenv(names[i]);
  }
  auto model = std::make_shared<BaseModelConfig>();
  model->model_arch = ModelArchitecture::ARCH_DEEPSEEK_V41;
  model->hidden_units = 5120;
  model->num_layer = 40;
  env->SetBaseModelConfig(model);
  unsetenv("KSANA_LPAR_MODE");
  setenv("NCCL_P2P_LEVEL", "PHB", 1);
  std::array<std::shared_ptr<Context>, 8> contexts;
  const auto uid = GenerateNCCLUniqueID();
  Parallel([&](int rank, cudaStream_t) {
    auto context = std::make_shared<Context>();
    context->global = std::make_shared<GlobalContext>(kWorld, 1, 1, env);
    context->device = std::make_shared<DeviceContext>(kWorld);
    context->device->ext->InitNcclParam(uid);
    contexts[rank] = std::move(context);
  });
  // Each call uses production contexts and communicators, not injected policy fields.
  for (int test_case = 0; test_case < 7; ++test_case) {
    setenv("KSANA_LPAR_THRESHOLD", test_case == 0 ? "inf" : "auto", 1);
    setenv("NCCL_P2P_LEVEL", test_case == 6 ? "SYS" : "PHB", 1);
    model->model_arch = test_case == 3 ? ModelArchitecture::ARCH_LLAMA : ModelArchitecture::ARCH_DEEPSEEK_V41;
    RuntimeConfig config;
    config.inter_data_type = test_case == 5 ? TYPE_FP16 : TYPE_BF16;
    config.enable_cuda_graph = test_case == 4;
    config.enable_full_shared_expert = false;
    config.parallel_basic_config.attn_data_parallel_size = 1;
    config.parallel_basic_config.tensor_parallel_size = kWorld;
    config.parallel_basic_config.moe_tensor_para_size = test_case == 2 ? 2 : 1;
    config.parallel_basic_config.expert_parallel_size = kWorld / config.parallel_basic_config.moe_tensor_para_size;
    Parallel([&](int rank, cudaStream_t) {
      LparStartup startup;
      const auto status = LowPrecisionAllReduceSumLayer::Prepare(4097, config, contexts[rank], rank, &startup);
      const bool hardware = LparHardwareMatch(contexts[rank]->device->ext->GetComputeCapacity(),
                                              contexts[rank]->device->ext->IsFullNvLink())
                                .matched;
      const bool matched = hardware && test_case > 0 && test_case < 3;
      EXPECT_EQ(status.OK(), test_case == 0 || !hardware || test_case < 3) << test_case;
      EXPECT_EQ(startup.Needed(), matched) << test_case;
      if (!matched) {
        EXPECT_FALSE(startup.fp8_required);
        return;
      }
      EXPECT_EQ(startup.world, kWorld);
      EXPECT_TRUE(startup.matches.config.matched);
      LowPrecisionAllReduceSumLayer layer;
      CheckStatus(layer.Init({size_t{4097}, startup}, config, contexts[rank], rank));
      EXPECT_EQ(layer.GetWorkspaceSize(), LowPrecisionAllReduce::GetWorkspaceSize(4097));
      auto scratch = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                              std::vector<size_t>{layer.GetWorkspaceSize()});
      CheckStatus(layer.SetWorkspaceBuffer(scratch));
    });
  }
  Parallel([&](int rank, cudaStream_t) { contexts[rank].reset(); });
  env->SetBaseModelConfig(original_model);
  for (size_t i = 0; i < 3; ++i) {
    if (present[i])
      setenv(names[i], values[i].c_str(), 1);
    else
      unsetenv(names[i]);
  }
}

// Missing artifacts must fail before any rank launches a native FP8 SUM.
TEST_F(LparTest, MissingAotFailsBeforeNativeSum) {
  auto wrapper = Singleton<TritonWrapper>::GetInstance();
  const auto original = wrapper->GetKernelsDir();
  wrapper->SetKernelsDir("/nonexistent-ksana-lpar-aot-test");
  Parallel([&](int rank, cudaStream_t stream) {
    LowPrecisionAllReduce collective;
    EXPECT_FALSE(collective.Init(comms_[rank], 17, LparMode::kFp8, stream).OK());
  });
  wrapper->SetKernelsDir(original);
}

// Run separately with the fault-injection interposer; it never sends model requests.
TEST_F(LparTest, NcclStartupFault) {
  if (!std::getenv("KSANA_TEST_NCCL_FAULT")) GTEST_SKIP() << "requires the NCCL fault interposer";
  Parallel([&](int rank, cudaStream_t stream) {
    LowPrecisionAllReduce collective;
    EXPECT_FALSE(collective.Init(comms_[rank], 256, LparMode::kFp8, stream).OK());
  });
}

TEST(LparConfigTest, ModeAndLimits) {
  int version = 0;
  CheckNccl(ncclGetVersion(&version));
  Dl_info library{};
  ASSERT_NE(dladdr(reinterpret_cast<void*>(ncclGetVersion), &library), 0);
  std::cout << "LPAR_NCCL_LIBRARY," << version << ',' << library.dli_fname << '\n';
  EXPECT_EQ(ParseLparMode(nullptr), LparMode::kBf16);
  EXPECT_EQ(ParseLparMode("bf16"), LparMode::kBf16);
  EXPECT_EQ(ParseLparMode("fp8"), LparMode::kFp8);
  EXPECT_EQ(ParseLparMode("int8"), LparMode::kInvalid);
  EXPECT_EQ(ParseLparMode(""), LparMode::kInvalid);
  EXPECT_EQ(ParseLparMode("e5m2"), LparMode::kInvalid);
  EXPECT_EQ(LparEncodingLimit(LparMode::kFp8, 4), 64);
  EXPECT_EQ(LparEncodingLimit(LparMode::kInvalid, 4), 0);
  EXPECT_EQ(LparEncodingLimit(LparMode::kFp8, 8), 32);
}

TEST_F(LparTest, ConfigurationAgreement) {
  Parallel([&](int rank, cudaStream_t stream) {
    EXPECT_TRUE(AgreeLparConfiguration(comms_[rank], 1234, stream).OK());
    EXPECT_FALSE(AgreeLparConfiguration(comms_[rank], rank == 3 ? 1235 : 1234, stream).OK());
    // Recover and perform a later collective on exactly the same communicator.
    EXPECT_TRUE(AgreeLparConfiguration(comms_[rank], 1234, stream).OK());
  });
}

TEST(LparConfigTest, ThresholdParsingAndStrictBoundary) {
  EXPECT_EQ(ParseLparThreshold(nullptr).kind, LparThresholdKind::kAuto);
  EXPECT_EQ(ParseLparThreshold("inf").kind, LparThresholdKind::kDisabled);
  EXPECT_EQ(ParseLparThreshold("auto").kind, LparThresholdKind::kAuto);
  EXPECT_EQ(ParseLparThreshold("0").bytes, 0);
  EXPECT_EQ(ParseLparThreshold("18446744073709551615").bytes, UINT64_MAX);
  for (const char* invalid : {"", "-1", "+1", "1.5", "nan", "fp8", " 0", "18446744073709551616"}) {
    EXPECT_EQ(ParseLparThreshold(invalid).kind, LparThresholdKind::kInvalid) << invalid;
  }
  for (int world : {4, 8}) {
    EXPECT_FALSE(LparThresholdMatches(ParseLparThreshold("inf"), UINT64_MAX, world));
    EXPECT_FALSE(LparThresholdMatches(ParseLparThreshold("0"), 0, world));
    EXPECT_TRUE(LparThresholdMatches(ParseLparThreshold("0"), 2, world));
    EXPECT_FALSE(LparThresholdMatches(ParseLparThreshold("1024"), 1024, world));
    EXPECT_TRUE(LparThresholdMatches(ParseLparThreshold("1024"), 1025, world));
    const auto automatic = ParseLparThreshold("auto");
    const uint64_t minimum = LparMinElements(LparMode::kFp8, world) * 2;
    EXPECT_FALSE(LparThresholdMatches(automatic, minimum - 1, world));
    EXPECT_TRUE(LparThresholdMatches(automatic, minimum, world));
    // Explicit thresholds have no calibrated minimum or sweep-size ceiling.
    EXPECT_TRUE(LparThresholdMatches(ParseLparThreshold("0"), (kLparMaxElements + 1) * 2, world));
  }
}

TEST(LparConfigTest, CalibratedGroupMinimum) {
  EXPECT_EQ(LparMinElements(LparMode::kFp8, 4), 432ul * 4096);
  EXPECT_EQ(LparMinElements(LparMode::kFp8, 8), 704ul * 5120);
  EXPECT_EQ(LparMinElements(LparMode::kFp8, 2), 0);
  EXPECT_EQ(LparMinElements(LparMode::kBf16, 8), 0);
  EXPECT_EQ(LparMinElements(LparMode::kInvalid, 8), 0);
}

TEST_F(LparTest, PrecisionTailsAliasesAndSharedFiniteCheck) {
  constexpr size_t capacity = 100003;
  Parallel([&](int rank, cudaStream_t stream) {
    __nv_bfloat16 *input, *output;
    CheckCuda(cudaMallocAsync(&input, (capacity + 2) * sizeof(__nv_bfloat16), stream));
    CheckCuda(cudaMallocAsync(&output, (capacity + 1) * sizeof(__nv_bfloat16), stream));
    std::vector<__nv_bfloat16> host(capacity + 1), result(capacity + 1);
    uint8_t *local_encoding, *reduced_encoding;
    float* shared_amax;
    CheckCuda(cudaMallocAsync(&local_encoding, capacity, stream));
    CheckCuda(cudaMallocAsync(&reduced_encoding, capacity, stream));
    CheckCuda(cudaMallocAsync(&shared_amax, sizeof(float), stream));
    const LparDiagnostics diagnostics{local_encoding, reduced_encoding, shared_amax};
    std::vector<uint8_t> local_bytes(capacity), reduced_bytes(capacity);
    cudaStream_t alternate;
    CheckCuda(cudaStreamCreateWithFlags(&alternate, cudaStreamNonBlocking));
    cudaEvent_t ready;
    CheckCuda(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    for (LparMode mode : {LparMode::kFp8}) {
      LowPrecisionAllReduce collective;
      CheckStatus(collective.Init(comms_[rank], capacity, mode, stream));
      for (size_t n : {1ul, 4096ul, 4097ul, 5120ul, 100003ul}) {
        for (int pattern = 0; pattern < 11; ++pattern) {
          for (size_t i = 0; i < n; ++i) host[i] = __float2bfloat16(Input(pattern, i, rank));
          host[n] = __float2bfloat16(123);
          // Unaligned offset view and guarded tail, plus a producer on a second stream.
          CheckCuda(
              cudaMemcpyAsync(input + 1, host.data(), (n + 1) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
          CheckCuda(cudaEventRecord(ready, stream));
          CheckCuda(cudaStreamWaitEvent(alternate, ready, 0));
          CheckStatus(collective.Forward(input + 1, output, n, alternate, diagnostics));
          CheckCuda(cudaStreamSynchronize(alternate));
          CheckCuda(cudaMemcpy(result.data(), output, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
          CheckCuda(cudaMemcpy(local_bytes.data(), local_encoding, n, cudaMemcpyDeviceToHost));
          CheckCuda(cudaMemcpy(reduced_bytes.data(), reduced_encoding, n, cudaMemcpyDeviceToHost));
          float actual_amax;
          CheckCuda(cudaMemcpy(&actual_amax, shared_amax, sizeof(float), cudaMemcpyDeviceToHost));
          float amax = 0;
          for (int r = 0; r < kWorld; ++r)
            for (size_t i = 0; i < n; ++i)
              amax = std::max(amax, std::abs(__bfloat162float(__float2bfloat16(Input(pattern, i, r)))));
          const float cap = collective.EncodingLimit();
          EXPECT_EQ(actual_amax, amax);
          double squared_error = 0, squared_reference = 0, max_error = 0, oracle_error = 0;
          double dot = 0, squared_result = 0;
          std::vector<double> errors;
          if (rank == 0) errors.reserve(n);
          for (size_t i = 0; i < n; ++i) {
            float reference = 0, encoded_sum = 0;
            for (int r = 0; r < kWorld; ++r) {
              const float x = __bfloat162float(__float2bfloat16(Input(pattern, i, r)));
              reference += x;
              const float value = std::clamp((x / (amax > 0 ? amax : 1)) * cap, -cap, cap);
              encoded_sum += static_cast<float>(__nv_fp8_e4m3(value));
              if (r == rank) {
                const uint8_t expected_byte = __nv_fp8_e4m3(value).__x;
                EXPECT_EQ(local_bytes[i], expected_byte) << "n=" << n << " pattern=" << pattern;
              }
            }
            const auto expected = __float2bfloat16((encoded_sum / cap) * amax);
            const float actual = __bfloat162float(result[i]);
            float native_encoding;
            {
              __nv_fp8_e4m3 native;
              native.__x = reduced_bytes[i];
              native_encoding = static_cast<float>(native);
              // Worst-case E4M3 accumulation error, including cancellation and subnormals.
              const float bound = (std::pow(1.0625f, kWorld - 1) - 1) * kWorld * cap + kWorld / 512.0f;
              EXPECT_LE(std::abs(native_encoding - encoded_sum), bound);
            }
            EXPECT_EQ(result[i].__x, __float2bfloat16((native_encoding / cap) * amax).__x)
                << "restoration n=" << n << " pattern=" << pattern;
            EXPECT_TRUE(std::isfinite(actual)) << "mode=" << LparModeName(mode) << " pattern=" << pattern;
            if (pattern == 0 || pattern == 1) {
              EXPECT_EQ(actual, pattern == 0 ? 0.0f : static_cast<float>(kWorld));
            }
            const double error = static_cast<double>(actual) - reference;
            squared_error += error * error;
            squared_reference += static_cast<double>(reference) * reference;
            dot += static_cast<double>(actual) * reference;
            squared_result += static_cast<double>(actual) * actual;
            max_error = std::max(max_error, std::abs(error));
            oracle_error += std::pow(static_cast<double>(actual) - __bfloat162float(expected), 2);
            if (rank == 0) errors.push_back(std::abs(error));
          }
          if (rank == 0) {
            std::sort(errors.begin(), errors.end());
            std::cout << "LPAR_PRECISION," << LparModeName(mode) << ',' << n << ',' << pattern << ','
                      << std::sqrt(squared_error / n) << ','
                      << std::sqrt(squared_error / std::max(squared_reference, 1e-300)) << ',' << max_error << ','
                      << errors[static_cast<size_t>((n - 1) * 0.99)] << ',' << std::sqrt(oracle_error / n) << ','
                      << (squared_result > 0 && squared_reference > 0
                              ? dot / std::sqrt(squared_result * squared_reference)
                              : 0)
                      << '\n';
          }
          uint64_t fingerprint = UINT64_C(14695981039346656037);
          for (size_t i = 0; i < n; ++i) fingerprint = (fingerprint ^ result[i].__x) * UINT64_C(1099511628211);
          EXPECT_TRUE(AgreeLparConfiguration(comms_[rank], fingerprint, alternate).OK())
              << "Output differs across TP ranks";
          // Restore the fixed source before an in-place call, never reuse a SUM result as input.
          CheckStatus(collective.Forward(input + 1, input + 1, n, stream));
          CheckCuda(cudaStreamSynchronize(stream));
          CheckCuda(cudaMemcpy(result.data(), input + 1, (n + 1) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
          EXPECT_EQ(__bfloat162float(result[n]), 123);
          barrier_.Wait();
        }
      }
      for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        host[0] = __float2bfloat16(rank == 3 ? bad : 1);
        CheckCuda(cudaMemcpyAsync(input, host.data(), sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        EXPECT_FALSE(collective.Forward(input, output, 1, stream).OK());
        barrier_.Wait();
      }
      host[0] = __float2bfloat16(1);
      CheckCuda(cudaMemcpyAsync(input, host.data(), sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      CheckStatus(collective.Forward(input, output, 1, stream));
      CheckCuda(cudaStreamSynchronize(stream));
      EXPECT_FALSE(collective.Forward(input, output, 0, stream).OK());
      EXPECT_FALSE(collective.Forward(input, output, capacity + 1, stream).OK());
      EXPECT_FALSE(collective.Forward(nullptr, output, 1, stream).OK());
      // The strict host finite check is deliberately excluded from CUDA Graphs.
      CheckCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      EXPECT_FALSE(collective.Forward(input, output, 1, stream).OK());
      cudaGraph_t graph;
      CheckCuda(cudaStreamEndCapture(stream, &graph));
      CheckCuda(cudaGraphDestroy(graph));
      barrier_.Wait();
    }
    CheckCuda(cudaFreeAsync(input, stream));
    CheckCuda(cudaFreeAsync(output, stream));
    CheckCuda(cudaFreeAsync(local_encoding, stream));
    CheckCuda(cudaFreeAsync(reduced_encoding, stream));
    CheckCuda(cudaFreeAsync(shared_amax, stream));
    CheckCuda(cudaEventDestroy(ready));
    CheckCuda(cudaStreamDestroy(alternate));
  });
}

TEST_F(LparTest, ExternalScratchReuseGrowthAndOwnership) {
  Parallel([&](int rank, cudaStream_t stream) {
    constexpr size_t n = 4097;  // Covers a partial reduction and a quantization tail.
    const size_t required = LowPrecisionAllReduce::GetWorkspaceSize(n);
    uint8_t* scratch = nullptr;
    __nv_bfloat16 *input = nullptr, *output = nullptr;
    CheckCuda(cudaMalloc(&scratch, required + 16));
    CheckCuda(cudaMalloc(&input, n * sizeof(*input)));
    CheckCuda(cudaMalloc(&output, n * sizeof(*output)));
    std::vector<__nv_bfloat16> host(n, __float2bfloat16(1.0f));
    cudaStream_t other;
    CheckCuda(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
    cudaEvent_t ready;
    CheckCuda(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    {
      LowPrecisionAllReduce invalid;
      EXPECT_FALSE(
          invalid.Init(comms_[rank], n, LparMode::kFp8, stream, scratch, rank == kWorld - 1 ? required - 1 : required)
              .OK());
    }
    {
      LowPrecisionAllReduce collective;
      CheckStatus(collective.Init(comms_[rank], n, LparMode::kFp8, stream, scratch, required));
      EXPECT_EQ(collective.WorkspaceBytes(), required);
      for (int iteration = 0; iteration < 8; ++iteration) {
        const auto lane = iteration % 2 ? other : stream;
        // Mimic a model workspace's previous user, including a different stream.
        CheckCuda(cudaStreamSynchronize(stream));
        CheckCuda(cudaStreamSynchronize(other));
        if (iteration == 4) {
          // The layer must refresh its pointer after the shared Tensor grows.
          CheckCuda(cudaFree(scratch));
          CheckCuda(cudaMalloc(&scratch, required + 1024));
        }
        CheckCuda(cudaMemsetAsync(scratch, 0xa5, required + 16, stream));
        CheckCuda(cudaEventRecord(ready, stream));
        CheckCuda(cudaStreamWaitEvent(lane, ready, 0));
        CheckCuda(cudaMemcpyAsync(input, host.data(), n * sizeof(*input), cudaMemcpyHostToDevice, lane));
        CheckStatus(collective.Forward(input, output, n, lane, {}, scratch, required));
        std::vector<__nv_bfloat16> result(n);
        std::array<uint8_t, 16> sentinel;
        CheckCuda(cudaMemcpyAsync(result.data(), output, n * sizeof(*output), cudaMemcpyDeviceToHost, lane));
        CheckCuda(cudaMemcpyAsync(sentinel.data(), scratch + required, 16, cudaMemcpyDeviceToHost, lane));
        CheckCuda(cudaStreamSynchronize(lane));
        for (auto value : result) EXPECT_EQ(__bfloat162float(value), kWorld);
        for (auto value : sentinel) EXPECT_EQ(value, 0xa5);
      }
      EXPECT_FALSE(collective.Forward(input, output, n, stream, {}, scratch, required - 1).OK());
      EXPECT_FALSE(
          collective.Forward(reinterpret_cast<__nv_bfloat16*>(scratch), output, n, stream, {}, scratch, required).OK());
    }
    // Destroying the collective must leave caller-owned memory alive.
    CheckCuda(cudaMemset(scratch, 0, required));
    CheckCuda(cudaFree(scratch));
    CheckCuda(cudaFree(input));
    CheckCuda(cudaFree(output));
    CheckCuda(cudaEventDestroy(ready));
    CheckCuda(cudaStreamDestroy(other));
  });
}

TEST_F(LparTest, ReusedScratchAtOneElementCapacity) {
  Parallel([&](int rank, cudaStream_t stream) {
    __nv_bfloat16 *input, *output;
    CheckCuda(cudaMallocAsync(&input, sizeof(__nv_bfloat16), stream));
    CheckCuda(cudaMallocAsync(&output, sizeof(__nv_bfloat16), stream));
    LowPrecisionAllReduce collective;
    CheckStatus(collective.Init(comms_[rank], 1, LparMode::kFp8, stream));
    // One float-sized partial/encoding region and one device amax; pinned host
    // amax is CPU memory and must not be counted as device workspace.
    EXPECT_EQ(collective.WorkspaceBytes(), 2 * sizeof(float));
    for (int i = 0; i < 32; ++i) {
      const float value = i % 4 == 0 ? 0.0f : std::ldexp(1.0f, i % 4 - 2);
      auto host = __float2bfloat16(value);
      CheckCuda(cudaMemcpyAsync(input, &host, sizeof(host), cudaMemcpyHostToDevice, stream));
      CheckStatus(collective.Forward(input, output, 1, stream));
      CheckCuda(cudaMemcpyAsync(&host, output, sizeof(host), cudaMemcpyDeviceToHost, stream));
      CheckCuda(cudaStreamSynchronize(stream));
      EXPECT_EQ(__bfloat162float(host), value * kWorld);
    }
    CheckCuda(cudaFreeAsync(input, stream));
    CheckCuda(cudaFreeAsync(output, stream));
  });
}

TEST_F(LparTest, DISABLED_StageTiming) {
  constexpr size_t capacity = 12296ul * 5120;
  std::vector<std::array<double, 7>> stages(kWorld);
  Parallel([&](int rank, cudaStream_t stream) {
    __nv_bfloat16 *input, *output;
    CheckCuda(cudaMallocAsync(&input, capacity * sizeof(__nv_bfloat16), stream));
    CheckCuda(cudaMallocAsync(&output, capacity * sizeof(__nv_bfloat16), stream));
    CheckCuda(cudaMemsetAsync(input, 0x3f, capacity * sizeof(__nv_bfloat16), stream));
    LowPrecisionAllReduce collective;
    CheckStatus(collective.Init(comms_[rank], capacity, LparMode::kFp8, stream));
    std::array<cudaEvent_t, 7> events;
    for (auto& event : events) CheckCuda(cudaEventCreate(&event));
    double finite_ms = 0;
    LparDiagnostics diagnostics;
    diagnostics.timing_events = events.data();
    diagnostics.finite_check_ms = &finite_ms;
    for (size_t n : {640ul * 5120, 8ul * 1024 * 1024, capacity}) {
      for (int i = 0; i < 10; ++i) CheckStatus(collective.Forward(input, output, n, stream));
      CheckCuda(cudaStreamSynchronize(stream));
      barrier_.Wait();
      stages[rank].fill(0);
      for (int i = 0; i < 20; ++i) {
        CheckStatus(collective.Forward(input, output, n, stream, diagnostics));
        CheckCuda(cudaEventSynchronize(events.back()));
        for (size_t j = 0; j < 6; ++j) {
          float elapsed;
          CheckCuda(cudaEventElapsedTime(&elapsed, events[j], events[j + 1]));
          stages[rank][j] += elapsed / 20;
        }
        stages[rank][6] += finite_ms / 20;
      }
      barrier_.Wait();
      if (rank == 0) {
        for (size_t j = 0; j < 7; ++j) {
          double slowest = 0;
          for (const auto& row : stages) slowest = std::max(slowest, row[j]);
          std::cout << "LPAR_STAGE," << kWorld << ',' << n * 2 << ',' << j << ',' << slowest << std::endl;
        }
        std::cout << "LPAR_WORKSPACE," << kWorld << ',' << collective.WorkspaceBytes() << std::endl;
      }
      barrier_.Wait();
    }
    for (auto event : events) CheckCuda(cudaEventDestroy(event));
    CheckCuda(cudaFreeAsync(input, stream));
    CheckCuda(cudaFreeAsync(output, stream));
  });
}

TEST_F(LparTest, IndependentSubgroupsAndTp1) {
  std::array<ncclComm_t, 8> subgroups;
  int first[]{0, 1, 2, 3}, second[]{4, 5, 6, 7};
  CheckNccl(ncclCommInitAll(subgroups.data(), 4, first));
  if (kWorld == 8) CheckNccl(ncclCommInitAll(subgroups.data() + 4, 4, second));
  Parallel([&](int rank, cudaStream_t stream) {
    __nv_bfloat16 *input, *output;
    CheckCuda(cudaMallocAsync(&input, 17 * sizeof(__nv_bfloat16), stream));
    CheckCuda(cudaMallocAsync(&output, 17 * sizeof(__nv_bfloat16), stream));
    std::array<__nv_bfloat16, 17> host;
    host.fill(__float2bfloat16(rank < 4 ? 1.0f : 2.0f));
    CheckCuda(cudaMemcpyAsync(input, host.data(), sizeof(host), cudaMemcpyHostToDevice, stream));
    for (LparMode mode : {LparMode::kFp8}) {
      LowPrecisionAllReduce collective;
      CheckStatus(collective.Init(subgroups[rank], 17, mode, stream));
      CheckStatus(collective.Forward(input, output, 17, stream));
      CheckCuda(cudaMemcpyAsync(host.data(), output, sizeof(host), cudaMemcpyDeviceToHost, stream));
      CheckCuda(cudaStreamSynchronize(stream));
      for (auto value : host) EXPECT_EQ(__bfloat162float(value), rank < 4 ? 4 : 8);
      LowPrecisionAllReduce single;
      CheckStatus(single.Init(nullptr, 17, mode, stream));
      CheckStatus(single.Forward(input, output, 17, stream));
      CheckCuda(cudaMemcpyAsync(host.data(), output, sizeof(host), cudaMemcpyDeviceToHost, stream));
      CheckCuda(cudaStreamSynchronize(stream));
      for (auto value : host) EXPECT_EQ(__bfloat162float(value), rank < 4 ? 1 : 2);
    }
    CheckCuda(cudaFreeAsync(input, stream));
    CheckCuda(cudaFreeAsync(output, stream));
  });
  for (int r = 0; r < kWorld; ++r) {
    CheckCuda(cudaSetDevice(r));
    CheckNccl(ncclCommDestroy(subgroups[r]));
  }
}

TEST_F(LparTest, DISABLED_FullCallTiming) {
  constexpr size_t capacity = 128ul * 1024 * 1024;
  const char* hidden_env = std::getenv("KSANA_LPAR_TEST_HIDDEN");
  const size_t hidden = hidden_env ? std::stoul(hidden_env) : 5120;
  ASSERT_TRUE(hidden == 4096 || hidden == 5120);
  std::vector<size_t> sizes;
  for (size_t bytes : {4096ul, 16384ul, 65536ul, 262144ul, 1ul << 20, 2ul << 20, 4ul << 20, 8ul << 20, 16ul << 20,
                       32ul << 20, 64ul << 20, 128ul << 20, 256ul << 20})
    sizes.push_back(bytes / 2);
  for (size_t tokens : {1ul,   8ul,   16ul,  32ul,   64ul,   128ul,  256ul,  384ul,  400ul,  416ul,
                        432ul, 448ul, 480ul, 512ul,  544ul,  560ul,  576ul,  640ul,  704ul,  768ul,
                        832ul, 896ul, 960ul, 1024ul, 1040ul, 1120ul, 2048ul, 4096ul, 8192ul, 12288ul})
    sizes.push_back(tokens * hidden);
  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  std::vector<double> wall(kWorld), gpu(kWorld);
  Parallel([&](int rank, cudaStream_t stream) {
    __nv_bfloat16 *input, *output;
    CheckCuda(cudaMallocAsync(&input, capacity * sizeof(__nv_bfloat16), stream));
    CheckCuda(cudaMallocAsync(&output, capacity * sizeof(__nv_bfloat16), stream));
    // BF16 0x3f3f is finite and exactly the same at all ranks. Inputs are never overwritten.
    CheckCuda(cudaMemsetAsync(input, 0x3f, capacity * sizeof(__nv_bfloat16), stream));
    CheckCuda(cudaStreamSynchronize(stream));
    std::array<std::unique_ptr<LowPrecisionAllReduce>, 2> collectives;
    for (int m = 0; m < 2; ++m) {
      collectives[m] = std::make_unique<LowPrecisionAllReduce>();
      CheckStatus(collectives[m]->Init(comms_[rank], capacity, static_cast<LparMode>(m), stream));
    }
    cudaEvent_t start, end;
    CheckCuda(cudaEventCreate(&start));
    CheckCuda(cudaEventCreate(&end));
    for (size_t n : sizes) {
      const int iterations = n >= 16ul * 1024 * 1024 ? 20 : 100;
      for (int m = 0; m < 2; ++m) {
        for (int i = 0; i < 10; ++i) CheckStatus(collectives[m]->Forward(input, output, n, stream));
        CheckCuda(cudaStreamSynchronize(stream));
        for (int group = 0; group < 5; ++group) {
          barrier_.Wait();
          auto began = std::chrono::steady_clock::now();
          CheckCuda(cudaEventRecord(start, stream));
          for (int i = 0; i < iterations; ++i) CheckStatus(collectives[m]->Forward(input, output, n, stream));
          CheckCuda(cudaEventRecord(end, stream));
          CheckCuda(cudaEventSynchronize(end));
          wall[rank] =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count() / iterations;
          float elapsed = 0;
          CheckCuda(cudaEventElapsedTime(&elapsed, start, end));
          gpu[rank] = elapsed / iterations;
          barrier_.Wait();
          if (rank == 0)
            std::cout << "LPAR_TIMING," << LparModeName(static_cast<LparMode>(m)) << ',' << n * 2 << ',' << group << ','
                      << iterations << ',' << *std::max_element(wall.begin(), wall.end()) << ','
                      << *std::max_element(gpu.begin(), gpu.end()) << std::endl;
          barrier_.Wait();
        }
      }
    }
    CheckCuda(cudaEventDestroy(start));
    CheckCuda(cudaEventDestroy(end));
    CheckCuda(cudaFreeAsync(input, stream));
    CheckCuda(cudaFreeAsync(output, stream));
  });
}

}  // namespace
}  // namespace ksana_llm
