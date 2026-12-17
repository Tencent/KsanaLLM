/* Copyright 2026 Tencent Inc. All rights reserved. */

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "csrc/kernels/nvidia/all_gather/custom_all_gather.h"
#include "csrc/kernels/nvidia/all_reduce/custom_all_reduce.h"
#include "ipc/functions/init_custom_communication.h"
#include "kernels/nvidia/basic_kernel_wrapper.h"
#include "layers/custom_all_reduce_sum_layer.h"
#include "models/base/base_model_config.h"
#include "models/base/model_communicator.h"

namespace ksana_llm {
using llm_kernels::nvidia::kCustomAllGatherMaxBytes;

struct ModelCommunicatorTestPeer {
  static auto Custom(ModelCommunicator& c) { return c.tp_custom_all_reduce_sum_layer_; }
  static auto Trt(ModelCommunicator& c) { return c.tp_trt_all_reduce_sum_layer_; }
  static bool UsesV2(const ModelCommunicator& c) { return c.use_custom_allreduce_v2_; }
  static void UseSignalCapacity(ModelCommunicator& c, const RuntimeConfig& config,
                                const std::shared_ptr<Context>& context, int rank, bool legacy, bool exact,
                                size_t guard) {
    const size_t message =
        legacy ? c.input_->GetTotalBytes()
               : std::min(c.input_->GetTotalBytes(), c.GetCustomAllReduceMessageLimit(c.select_all_reduce_by_size_));
    const size_t bytes = CustomAllReduceSumLayer::GetSignalBufferBytes(message, 4);
    // Compare oversized legacy and bounded workspaces under the same dispatch limit.
    // CanUse now owns admission, so enlarging the allocation must not raise that limit.
    const size_t dispatch_limit = std::min(message, c.GetCustomAllReduceMessageLimit(c.select_all_reduce_by_size_));
    c.tp_signal_tensor_ = Tensor(exact ? MemoryLocation::LOCATION_DEVICE : MemoryLocation::LOCATION_DEVICE_IPC,
                                 TYPE_UINT8, {bytes + guard});
    KLLM_CHECK(c.tp_custom_all_reduce_sum_layer_
                   ->Init({c.input_->GetPtr<void>(), c.tp_signal_tensor_.GetPtr<void>(), bytes,
                           c.tp_custom_all_reduce_rank_tensor_.GetPtr<void>(), size_t{8 * 1024 * 1024}, false,
                           dispatch_limit, size_t{0}},
                          config, context, rank)
                   .OK());
    if (guard > 0) CUDA_CHECK(cudaMemset(c.tp_signal_tensor_.GetPtr<uint8_t>() + bytes, 0x5a, guard));
  }
  static const Tensor& Signal(const ModelCommunicator& c) { return c.tp_signal_tensor_; }
};
struct CustomAllReduceTestPeer {
  static bool Initialized(const CustomAllReduceSumLayer& c) { return c.is_init_; }
  static auto& Operation(CustomAllReduceSumLayer& c) {
    return *static_cast<llm_kernels::nvidia::CustomAllreduce*>(c.reduce_op_);
  }
  static bool CanUseV2(const CustomAllReduceSumLayer& c, const Tensor& input) { return c.CanUseV2(input); }
  static void SetExportedInput(CustomAllReduceSumLayer& c, void* input) { c.exported_input_ = input; }
  static void SetMessageContract(CustomAllReduceSumLayer& c, DataType dtype, size_t capacity) {
    c.inter_data_type_ = dtype;
    c.max_message_bytes_ = capacity;
  }
  static void SetPushContract(CustomAllReduceSumLayer& c, uint32_t world_size, bool full_nvlink, size_t capacity) {
    c.world_size_ = world_size;
    c.is_full_nvlink_ = full_nvlink;
    c.max_push_message_bytes_ = capacity;
  }
  static void SetSignals(CustomAllReduceSumLayer& c, void** signals) { c.signals_ = signals; }
};
struct TrtAllReduceTestPeer {
  static bool Initialized(const TrtAllReduceSumLayer& c) { return c.is_init_; }
};
namespace {
constexpr size_t kMiB = 1024 * 1024;

TEST(CustomAllReduceCapacityTest, PolicyAndPackedDomain) {
  EXPECT_EQ(ModelCommunicator::GetCustomAllReduceMessageLimit(true), 8 * kMiB);
  EXPECT_EQ(ModelCommunicator::GetCustomAllReduceMessageLimit(false), std::numeric_limits<size_t>::max());
  for (uint32_t world : {2, 4, 6, 8}) {
    const size_t allocated = CustomAllReduceSumLayer::GetSignalBufferBytes(8 * kMiB, world);
    const size_t prefix = CustomAllReduceSumLayer::GetSignalBufferBytes(0, world) - 16 * world;
    for (size_t bytes = 16; bytes <= 8 * kMiB; bytes += 16) {
      const size_t packs = bytes / 16;
      ASSERT_LE(prefix + 16 * (packs / world + packs % world), allocated);
    }
  }
  EXPECT_THROW(CustomAllReduceSumLayer::GetSignalBufferBytes(1024, 0), std::runtime_error);
  EXPECT_THROW(CustomAllReduceSumLayer::GetSignalBufferBytes(std::numeric_limits<size_t>::max(), 1),
               std::runtime_error);
}

TEST(CustomAllReduceCapacityTest, IpcCapacitySerialization) {
  InitCustomCommunicationRequest request;
  request.signal_buffer_bytes = {2100672, 2100672, 2100672, 2100672};
  for (auto& handles : request.ipc_handles) handles.resize(4);
  request.ipc_handles[0][2].reserved[0] = 42;
  std::array<uint8_t, 8192> wire{};
  size_t bytes = 0;
  ASSERT_TRUE(request.Serialize(wire.data(), &bytes).OK());
  InitCustomCommunicationRequest decoded;
  ASSERT_TRUE(decoded.Deserialize(wire.data()).OK());
  EXPECT_EQ(decoded.signal_buffer_bytes, request.signal_buffer_bytes);
  EXPECT_EQ(decoded.ipc_handles[0][2].reserved[0], 42);
  InitCustomCommunicationResponse response;
  response.signal_buffer_bytes = 2100672;
  ASSERT_TRUE(response.Serialize(wire.data(), &bytes).OK());
  InitCustomCommunicationResponse decoded_response;
  ASSERT_TRUE(decoded_response.Deserialize(wire.data()).OK());
  EXPECT_EQ(decoded_response.signal_buffer_bytes, response.signal_buffer_bytes);
}

TEST(CustomAllReduceCapacityTest, AdmissionUsesInitializedCapacityAndPackContract) {
  CustomAllReduceSumLayer layer;
  void* const address = reinterpret_cast<void*>(uintptr_t{16});
  CustomAllReduceTestPeer::SetExportedInput(layer, address);
  for (const DataType dtype : {TYPE_FP16, TYPE_BF16, TYPE_FP32}) {
    CustomAllReduceTestPeer::SetMessageContract(layer, dtype, 2 * kMiB);
    EXPECT_EQ(layer.GetMaxMessageBytes(), 2 * kMiB);
    const size_t bytes = GetTypeSize(dtype);
    Tensor exact(MemoryLocation::LOCATION_DEVICE, dtype, {2 * kMiB / bytes}, address);
    Tensor oversized(MemoryLocation::LOCATION_DEVICE, dtype, {(2 * kMiB + 16) / bytes}, address);
    Tensor incomplete_pack(MemoryLocation::LOCATION_DEVICE, dtype, {1}, address);
    Tensor excessive_elements(MemoryLocation::LOCATION_DEVICE, dtype,
                              {static_cast<size_t>(std::numeric_limits<int>::max()) + 1}, address);
    Tensor empty(MemoryLocation::LOCATION_DEVICE, dtype, {0}, address);
    Tensor unaligned(MemoryLocation::LOCATION_DEVICE, dtype, {16 / bytes}, reinterpret_cast<void*>(uintptr_t{18}));
    Tensor private_input(MemoryLocation::LOCATION_DEVICE, dtype, {16 / bytes}, reinterpret_cast<void*>(uintptr_t{32}));
    EXPECT_TRUE(layer.CanUse(exact));
    EXPECT_FALSE(layer.CanUse(exact, &exact));
    EXPECT_FALSE(layer.CanUse(private_input));
    EXPECT_FALSE(layer.CanUse(oversized));
    EXPECT_FALSE(layer.CanUse(incomplete_pack));
    EXPECT_FALSE(layer.CanUse(excessive_elements));
    EXPECT_FALSE(layer.CanUse(empty));
    EXPECT_FALSE(layer.CanUse(unaligned));
    const DataType other_dtype = dtype == TYPE_FP32 ? TYPE_FP16 : TYPE_FP32;
    Tensor wrong_dtype(MemoryLocation::LOCATION_DEVICE, other_dtype, {16}, address);
    EXPECT_FALSE(layer.CanUse(wrong_dtype));
    CustomAllReduceTestPeer::SetMessageContract(layer, dtype, 0);
    EXPECT_FALSE(layer.CanUse(exact));
  }
}

TEST(CustomAllReduceCapacityTest, PushAdmissionMatchesKernelWorldSizesAndTopology) {
  using llm_kernels::nvidia::CustomAllreduce;
  using llm_kernels::nvidia::RankData;
  const std::array<bool, 10> supported_worlds{false, false, true, false, true, false, true, false, true, false};
  constexpr size_t push_limit = 2 * kMiB;
  void* const address = reinterpret_cast<void*>(uintptr_t{16});
  for (uint32_t world = 0; world < supported_worlds.size(); ++world) {
    for (bool full_nvlink : {false, true}) {
      // A zero push limit avoids device initialization; set availability explicitly below.
      RankData rank_data{};
      CustomAllreduce op(&rank_data, sizeof(rank_data), 0, world, full_nvlink);
      op.push_blocks_ = 1;
      op.max_push_message_bytes_ = push_limit;
      CustomAllReduceSumLayer layer;
      CustomAllReduceTestPeer::SetPushContract(layer, world, full_nvlink, push_limit);
      for (DataType dtype : {TYPE_FP16, TYPE_BF16, TYPE_FP32}) {
        CustomAllReduceTestPeer::SetMessageContract(layer, dtype, push_limit / 2);
        EXPECT_EQ(layer.SupportsPrivateBuffers(), supported_worlds[world] && full_nvlink);
        for (size_t bytes : {size_t{0}, size_t{16}, push_limit, push_limit + 16}) {
          SCOPED_TRACE(testing::Message() << "world=" << world << " full_nvlink=" << full_nvlink << " bytes=" << bytes
                                          << " dtype=" << dtype);
          Tensor input(MemoryLocation::LOCATION_DEVICE, dtype, {bytes / GetTypeSize(dtype)}, address);
          const bool expected = supported_worlds[world] && full_nvlink && (bytes == 16 || bytes == push_limit);
          EXPECT_EQ(op.UsesPush(bytes), expected);
          EXPECT_EQ(CustomAllReduceTestPeer::CanUseV2(layer, input), expected);
          EXPECT_EQ(layer.CanUse(input), expected);
          EXPECT_EQ(layer.CanUse(input, &input), expected);
        }
      }
      op.push_blocks_ = 0;
      EXPECT_FALSE(op.UsesPush(16));
      op.push_blocks_ = 1;
      op.max_push_message_bytes_ = 0;
      CustomAllReduceTestPeer::SetPushContract(layer, world, full_nvlink, 0);
      Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {4}, address);
      EXPECT_FALSE(op.UsesPush(16));
      EXPECT_FALSE(CustomAllReduceTestPeer::CanUseV2(layer, input));
      EXPECT_FALSE(layer.CanUse(input));
      EXPECT_FALSE(layer.SupportsPrivateBuffers());
    }
  }
}

TEST(CustomAllReduceCapacityTest, AllGatherSharesPushAvailabilityAndWorkspace) {
  using llm_kernels::nvidia::CustomAllreduce;
  using llm_kernels::nvidia::Signal;
  EXPECT_EQ(CustomAllreduce::GetPushWorkspaceBytes(4, 0), 0u);
  EXPECT_EQ(CustomAllreduce::GetPushSlotBytes(4, 16), kCustomAllGatherMaxBytes);
  EXPECT_EQ(CustomAllreduce::GetPushSlotBytes(4, 8 * kMiB), kCustomAllGatherMaxBytes);
  EXPECT_EQ(CustomAllreduce::GetPushSlotBytes(4, 40 * kMiB), 20 * kMiB);
  void* const address = reinterpret_cast<void*>(uintptr_t{16});
  std::array<void*, 4> signals{address, address, address, address};
  CustomAllReduceSumLayer layer;
  CustomAllReduceTestPeer::SetMessageContract(layer, TYPE_FP32, 2 * kMiB);
  CustomAllReduceTestPeer::SetSignals(layer, signals.data());
  Tensor input(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {8}, address);
  for (const size_t push_limit : {size_t{0}, size_t{16}, size_t{32}, 2 * kMiB}) {
    for (const bool full_nvlink : {false, true}) {
      CustomAllReduceTestPeer::SetPushContract(layer, 4, full_nvlink, push_limit);
      EXPECT_EQ(layer.CanAllGather(input), CustomAllReduceTestPeer::CanUseV2(layer, input));
      EXPECT_EQ(layer.CanAllGather(input), full_nvlink && push_limit >= 32);
    }
  }
  CustomAllReduceTestPeer::SetPushContract(layer, 4, true, 40 * kMiB);
  Tensor logits(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {90, 32320}, address);
  EXPECT_TRUE(layer.CanAllGather(logits));
  Tensor at_limit(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kCustomAllGatherMaxBytes / 2}, address);
  EXPECT_TRUE(layer.CanAllGather(at_limit));
  Tensor over_limit(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kCustomAllGatherMaxBytes / 2 + 8}, address);
  EXPECT_FALSE(layer.CanAllGather(over_limit));
  CustomAllReduceTestPeer::SetPushContract(layer, 4, true, 4 * kMiB);
  EXPECT_FALSE(layer.CanAllGather(at_limit));
  CustomAllReduceTestPeer::SetPushContract(layer, 4, true, 2 * kMiB);
  Tensor unaligned_half(MemoryLocation::LOCATION_DEVICE, TYPE_FP16, {16}, reinterpret_cast<void*>(uintptr_t{18}));
  // Alignment is checked at launch so every rank selects the same communication path.
  EXPECT_TRUE(layer.CanAllGather(unaligned_half));
  EXPECT_FALSE(layer.CanUse(unaligned_half));
  Tensor integers(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {8}, address);
  EXPECT_FALSE(layer.CanAllGather(integers));
  Tensor incomplete_pack(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {1}, address);
  EXPECT_FALSE(layer.CanAllGather(incomplete_pack));
  signals[1] = nullptr;
  EXPECT_FALSE(layer.CanAllGather(input));
  signals[1] = address;
  CustomAllReduceTestPeer::SetPushContract(layer, 2, true, 2 * kMiB);
  EXPECT_TRUE(CustomAllReduceTestPeer::CanUseV2(layer, input));
  EXPECT_FALSE(layer.CanAllGather(input));
  EXPECT_EQ(CustomAllReduceSumLayer::GetSignalBufferBytes(0, 4, 2 * kMiB),
            alignof(Signal) + 8 * kCustomAllGatherMaxBytes + sizeof(Signal) + 16 * 4);
  EXPECT_EQ(CustomAllReduceSumLayer::GetSignalBufferBytes(0, 4), sizeof(Signal) + 16 * 4);
}

#ifdef KSANA_ENABLE_FOUR_GPU_INTEGRATION_TESTS
// Four-device workers are excluded from the default unit-test binary used by two-GPU CI.
void Write(const std::filesystem::path& path, const void* data, size_t bytes) {
  const auto tmp = path.string() + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  out.write(static_cast<const char*>(data), bytes);
  if (!out.good()) throw std::runtime_error("Cannot write IPC test rendezvous record");
  out.close();
  std::filesystem::rename(tmp, path);
}

void CheckAbort(const std::filesystem::path& dir) {
  if (std::filesystem::exists(dir / "abort")) throw std::runtime_error("IPC test cancelled by coordinator");
  for (int rank = 0; rank < 4; ++rank) {
    if (std::filesystem::exists(dir / ("abort." + std::to_string(rank)))) {
      throw std::runtime_error("IPC test cancelled after peer failure");
    }
  }
}

class IpcFailureListener : public testing::EmptyTestEventListener {
 public:
  IpcFailureListener(std::filesystem::path dir, int rank) : dir_(std::move(dir)), rank_(rank) {}

  void OnTestPartResult(const testing::TestPartResult& result) override {
    if (!result.failed()) return;
    // Signal before fatal assertions unwind CUDA-owning locals, whose destruction may block.
    std::ofstream out(dir_ / ("abort." + std::to_string(rank_)));
    out << result.summary() << '\n';
  }

 private:
  std::filesystem::path dir_;
  int rank_;
};

void Read(const std::filesystem::path& path, void* data, size_t bytes) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
  CheckAbort(path.parent_path());
  while (!std::filesystem::exists(path)) {
    CheckAbort(path.parent_path());
    if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("IPC test rendezvous timed out");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  CheckAbort(path.parent_path());
  std::ifstream in(path, std::ios::binary);
  in.read(static_cast<char*>(data), bytes);
  if (in.gcount() != static_cast<std::streamsize>(bytes)) throw std::runtime_error("Incomplete IPC test record");
}
void Barrier(const std::filesystem::path& dir, const std::string& tag, int rank) {
  const uint8_t value = 1;
  Write(dir / (tag + "." + std::to_string(rank)), &value, 1);
  for (int peer = 0; peer < 4; ++peer) {
    uint8_t received;
    Read(dir / (tag + "." + std::to_string(peer)), &received, 1);
  }
}

void CheckAlternatingPush(ModelCommunicator& comm, const std::shared_ptr<Context>& context, Tensor& reduce_input,
                          Tensor& reduce_output, int rank) {
  constexpr size_t gather_bytes = 128 * 1024;
  Tensor gather_input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, gather_bytes / 2});
  Tensor gather_output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {4, gather_bytes / 2});
  std::vector<uint32_t> bits(gather_bytes / 4);
  for (size_t i = 0; i < bits.size(); ++i) {
    bits[i] = i % 3 == 0 ? 0u : i % 3 == 1 ? 0x80000000u : 0x7fc01234u + rank;
  }
  Memcpy(gather_input.GetPtr<void>(), bits.data(), gather_bytes, MEMCPY_HOST_TO_DEVICE);
  Tensor small_reduce = reduce_input.GetView({1, 16 * 1024 / 2});
  Tensor large_reduce = reduce_input.GetView({1, 8 * kMiB / 2});
  auto stream = context->device->GetPrimaryComputeStream().Get();
  auto enqueue = [&]() {
    std::vector<Tensor> gather_in{gather_input}, gather_out{gather_output};
    std::vector<Tensor> small_in{small_reduce}, large_in{large_reduce}, reduce_out{reduce_output};
    // Both reductions reuse the gather plane with different source-slot layouts and message sizes.
    STATUS_CHECK_FAILURE(comm.AllGather(gather_in, gather_out));
    STATUS_CHECK_FAILURE(comm.ReduceSum(small_in, reduce_out, false, true));
    STATUS_CHECK_FAILURE(comm.ReduceSum(large_in, reduce_out, false, true));
    STATUS_CHECK_FAILURE(comm.AllGather(gather_in, gather_out));
  };
  enqueue();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int round = 0; round < 8; ++round) enqueue();
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
  uint64_t before = 0;
  Memcpy(&before, context->device->ext->GetCustomAllReduceSignals()[rank], sizeof(before), MEMCPY_DEVICE_TO_HOST);
  for (int replay = 0; replay < 8; ++replay) CUDA_CHECK(cudaGraphLaunch(executable, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  uint64_t after = 0;
  Memcpy(&after, context->device->ext->GetCustomAllReduceSignals()[rank], sizeof(after), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(after - before, uint64_t{8 * 8 * 4} << 32);
  std::vector<uint32_t> gathered(4 * bits.size());
  Memcpy(gathered.data(), gather_output.GetPtr<void>(), 4 * gather_bytes, MEMCPY_DEVICE_TO_HOST);
  for (int peer = 0; peer < 4; ++peer) {
    for (size_t i = 0; i < bits.size(); ++i) {
      const uint32_t expected = i % 3 == 0 ? 0x8000u : i % 3 == 1 ? 0x80000000u : 0x7fc01234u + peer;
      ASSERT_EQ(gathered[peer * bits.size() + i], expected);
    }
  }
  std::vector<bfloat16> reduced(large_reduce.GetElementNumber());
  Memcpy(reduced.data(), reduce_output.GetPtr<void>(), large_reduce.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  for (size_t i = 0; i < reduced.size(); ++i) {
    ASSERT_EQ(static_cast<float>(reduced[i]), 10 + (i % 8) * 0.5f);
  }
  CUDA_CHECK(cudaGraphExecDestroy(executable));
  CUDA_CHECK(cudaGraphDestroy(graph));
}

template <typename T>
void CheckAllGather(ModelCommunicator& comm, const std::shared_ptr<Context>& context, DataType dtype, int rank);

void V2Worker(int rank, const std::filesystem::path& dir) {
  SetDevice(rank);
  for (const std::string type : {"deepseek_v4", "deepseek_v41"}) {
    if (type == "deepseek_v4") {
      setenv("SELECT_ALL_REDUCE_BY_SIZE", "1", 1);
    } else {
      unsetenv("SELECT_ALL_REDUCE_BY_SIZE");
    }
    auto env = Singleton<Environment>::GetInstance();
    auto base = std::make_shared<BaseModelConfig>();
    base->type = type;
    Dsv4AttnConfig dsv4_attn;
    base->dsv4_attn = &dsv4_attn;
    base->hidden_units = 5120;
    env->SetBaseModelConfig(base);
    auto context = std::make_shared<Context>();
    context->global = std::make_shared<GlobalContext>(4, 1, 1, env);
    context->global->InitDistributedConfig();
    context->device = std::make_shared<DeviceContext>(4);
    ncclUniqueId uid;
    if (rank == 0) {
      uid = GenerateNCCLUniqueID();
      Write(dir / (type + ".nccl"), &uid, sizeof(uid));
    } else {
      Read(dir / (type + ".nccl"), &uid, sizeof(uid));
    }
    context->device->ext->InitNcclParam(uid);
    RuntimeConfig config;
    config.inter_data_type = TYPE_BF16;
    Tensor input(MemoryLocation::LOCATION_DEVICE_IPC, TYPE_BF16, {64 * kMiB / 2});
    ModelCommunicator comm(&input, rank, config, context);
    auto custom = ModelCommunicatorTestPeer::Custom(comm);
    ASSERT_NE(custom, nullptr);
    ASSERT_TRUE(ModelCommunicatorTestPeer::UsesV2(comm));
    ASSERT_TRUE(comm.SupportsPrivateBufferReduce());
    ASSERT_EQ(ModelCommunicatorTestPeer::Trt(comm), nullptr);
    constexpr size_t threshold = 40 * kMiB;
    ASSERT_EQ(custom->GetMaxMessageBytes(), threshold);
    const auto& signal = ModelCommunicatorTestPeer::Signal(comm);
    ASSERT_EQ(signal.GetTotalBytes(), CustomAllReduceSumLayer::GetSignalBufferBytes(threshold, 4, threshold));
    auto push_counter = [&]() {
      uint64_t value;
      Memcpy(&value, signal.GetPtr<void>(), sizeof(value), MEMCPY_DEVICE_TO_HOST);
      return value;
    };

    InitCustomCommunicationCallable exchange;
    exchange.SetContext(context);
    InitCustomCommunicationRequest pull;
    InitCustomCommunicationResponse own;
    ASSERT_TRUE(exchange.Call(&pull, &own, nullptr).OK());
    std::array<uint8_t, 8192> wire{};
    size_t wire_bytes = 0;
    ASSERT_TRUE(own.Serialize(wire.data(), &wire_bytes).OK());
    Write(dir / (type + ".record." + std::to_string(rank)), wire.data(), wire.size());
    InitCustomCommunicationRequest push;
    for (auto& handles : push.ipc_handles) handles.resize(4);
    push.signal_buffer_bytes.resize(4);
    for (int peer = 0; peer < 4; ++peer) {
      Read(dir / (type + ".record." + std::to_string(peer)), wire.data(), wire.size());
      InitCustomCommunicationResponse record;
      ASSERT_TRUE(record.Deserialize(wire.data()).OK());
      push.signal_buffer_bytes[peer] = record.signal_buffer_bytes;
      for (size_t i = 0; i < kCustomIpcHandleCount; ++i) push.ipc_handles[i][peer] = record.ipc_handles[i];
    }
    InitCustomCommunicationResponse ignored;
    ASSERT_TRUE(exchange.Call(&push, &ignored, nullptr).OK());

    constexpr size_t max_bytes = 128 * kMiB + 16;
    Tensor private_input(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_bytes / 2});
    Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {max_bytes / 2});
    std::vector<bfloat16> host(max_bytes / 2);
    for (size_t i = 0; i < host.size(); ++i) {
      host[i] = static_cast<bfloat16>(rank + 1 + (i % 8) * 0.125f + (i / (64 * kMiB / 2)) * 0.25f);
    }
    Memcpy(private_input.GetPtr<void>(), host.data(), max_bytes, MEMCPY_HOST_TO_DEVICE);
    Memcpy(input.GetPtr<void>(), host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Barrier(dir, type + ".ready", rank);
    CheckAllGather<bfloat16>(comm, context, TYPE_BF16, rank);
    CheckAllGather<half>(comm, context, TYPE_FP16, rank);
    CheckAllGather<float>(comm, context, TYPE_FP32, rank);
    CheckAlternatingPush(comm, context, private_input, output, rank);
    Barrier(dir, type + ".shared_push_checked", rank);
    // CP == TP reuses V2 on the primary compute stream, including private in-place buffers.
    // A message above its workspace capacity must use NCCL and leave V2's counter unchanged.
    NCCLSubComm cp_comm;
    cp_comm.comm = context->device->ext->GetNCCLParam().nccl_comm;
    cp_comm.world_size = 4;
    cp_comm.rank = rank;
    Stream& cp_stream = context->device->GetPrimaryComputeStream();
    for (const size_t bytes : {size_t{10 * 1024}, threshold, threshold + 16}) {
      for (size_t i = 0; i < bytes / 2; ++i) host[i] = static_cast<bfloat16>(rank + 1 + (i % 8) * 0.125f);
      Memcpy(private_input.GetPtr<void>(), host.data(), bytes, MEMCPY_HOST_TO_DEVICE);
      Memcpy(output.GetPtr<void>(), host.data(), bytes, MEMCPY_HOST_TO_DEVICE);
      Tensor view(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, bytes / 2}, private_input.GetPtr<void>());
      EXPECT_EQ(comm.CanReuseCustomForCpSum(cp_comm, view), bytes <= threshold);
      const uint64_t before = push_counter();
      ASSERT_TRUE(comm.ReduceCpSum(view, cp_comm, cp_stream).OK());
      StreamSynchronize(cp_stream);
      EXPECT_EQ(push_counter() - before, bytes <= threshold ? uint64_t{1} << 32 : 0);
      NCCL_CHECK(ncclAllReduce(output.GetPtr<void>(), output.GetPtr<void>(), bytes / 2, ncclBfloat16, ncclSum,
                               cp_comm.comm, cp_stream.Get()));
      StreamSynchronize(cp_stream);
      std::vector<bfloat16> expected(bytes / 2);
      Memcpy(host.data(), view.GetPtr<void>(), bytes, MEMCPY_DEVICE_TO_HOST);
      Memcpy(expected.data(), output.GetPtr<void>(), bytes, MEMCPY_DEVICE_TO_HOST);
      EXPECT_EQ(std::memcmp(host.data(), expected.data(), bytes), 0) << "CP bytes=" << bytes;
    }
    // Restore the pattern used by the remaining TP and Engram integration cases.
    for (size_t i = 0; i < host.size(); ++i) {
      host[i] = static_cast<bfloat16>(rank + 1 + (i % 8) * 0.125f + (i / (64 * kMiB / 2)) * 0.25f);
    }
    Memcpy(private_input.GetPtr<void>(), host.data(), max_bytes, MEMCPY_HOST_TO_DEVICE);
    for (const size_t bytes : {threshold + 16, size_t{10 * 1024}, 160 * size_t{1024}, size_t{kMiB}, 8 * kMiB,
                               threshold - 16, threshold, 64 * kMiB, max_bytes}) {
      Tensor view(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, bytes / 2}, private_input.GetPtr<void>());
      ASSERT_EQ(CustomAllReduceTestPeer::CanUseV2(*custom, view), bytes <= threshold);
      const uint64_t before = push_counter();
      std::vector<Tensor> in{view}, out{output};
      ASSERT_TRUE(comm.ReduceSum(in, out, false, true).OK());
      StreamSynchronize(context->device->GetCommStream());
      StreamSynchronize(context->device->GetPrimaryComputeStream());
      EXPECT_EQ(push_counter() - before, bytes <= threshold ? uint64_t{1} << 32 : 0) << "bytes=" << bytes;
      if (bytes <= threshold) {
        ASSERT_TRUE(CustomAllReduceTestPeer::Initialized(*custom));
      }
      Memcpy(host.data(), output.GetPtr<void>(), bytes, MEMCPY_DEVICE_TO_HOST);
      for (size_t i = 0; i < bytes / 2; ++i) {
        const bfloat16 expected = static_cast<bfloat16>(10 + (i % 8) * 0.5f + i / (64 * kMiB / 2));
        ASSERT_EQ(std::memcmp(&host[i], &expected, sizeof(expected)), 0) << "bytes=" << bytes << " element=" << i;
      }
    }
    // Engram gathers row shards into a private buffer and reduces it in-place.
    for (const size_t bytes : {size_t{10 * 1024}, threshold, threshold + 16}) {
      for (size_t i = 0; i < bytes / 2; ++i) {
        host[i] = static_cast<bfloat16>(static_cast<size_t>(rank) == (i / 256) % 4 ? 1 + (i % 8) * 0.125f : 0);
      }
      // Preserve the same per-rank shards for an explicit NCCL baseline.
      Memcpy(output.GetPtr<void>(), host.data(), bytes, MEMCPY_HOST_TO_DEVICE);
      Memcpy(private_input.GetPtr<void>(), host.data(), bytes, MEMCPY_HOST_TO_DEVICE);
      Tensor view(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, bytes / 2}, private_input.GetPtr<void>());
      std::vector<Tensor> in_place{view};
      const uint64_t before = push_counter();
      ASSERT_TRUE(comm.ReduceSum(in_place, in_place, false, comm.SupportsPrivateBufferReduce()).OK());
      StreamSynchronize(context->device->GetCommStream());
      StreamSynchronize(context->device->GetPrimaryComputeStream());
      EXPECT_EQ(push_counter() - before, bytes <= threshold ? uint64_t{1} << 32 : 0);
      Memcpy(host.data(), view.GetPtr<void>(), bytes, MEMCPY_DEVICE_TO_HOST);
      for (size_t i = 0; i < bytes / 2; ++i) {
        EXPECT_EQ(static_cast<float>(host[i]), 1 + (i % 8) * 0.125f) << "bytes=" << bytes << " element=" << i;
      }
      Tensor nccl_view(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, bytes / 2}, output.GetPtr<void>());
      std::vector<Tensor> nccl_in_place{nccl_view};
      const uint64_t before_nccl = push_counter();
      ASSERT_TRUE(comm.ReduceSum(nccl_in_place, nccl_in_place, false, false).OK());
      StreamSynchronize(context->device->GetCommStream());
      StreamSynchronize(context->device->GetPrimaryComputeStream());
      EXPECT_EQ(push_counter(), before_nccl);
      std::vector<bfloat16> nccl_result(bytes / 2);
      Memcpy(nccl_result.data(), output.GetPtr<void>(), bytes, MEMCPY_DEVICE_TO_HOST);
      ASSERT_EQ(std::memcmp(host.data(), nccl_result.data(), bytes), 0)
          << "Engram row-shard reduction differs from NCCL: type=" << type << " bytes=" << bytes;
      if (rank == 0) {
        std::cout << "Engram NCCL consistency: type=" << type << " bytes=" << bytes << " elements=" << bytes / 2
                  << " max_abs_diff=0 mismatches=0\n";
      }
    }
    CUDA_CHECK(cudaMemset(private_input.GetPtr<void>(), 0, max_bytes));
    Tensor zero_view(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, max_bytes / 2}, private_input.GetPtr<void>());
    const uint64_t before_zero = push_counter();
    std::vector<Tensor> zero_in{zero_view}, zero_out{output};
    ASSERT_TRUE(comm.ReduceSum(zero_in, zero_out, false, true).OK());
    StreamSynchronize(context->device->GetCommStream());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    EXPECT_EQ(push_counter(), before_zero);
    std::array<bfloat16, 8> zeros;
    Memcpy(zeros.data(), output.GetPtr<bfloat16>() + max_bytes / 2 - zeros.size(), sizeof(zeros),
           MEMCPY_DEVICE_TO_HOST);
    for (const auto value : zeros) EXPECT_EQ(static_cast<float>(value), 0.0f);

    for (const size_t bytes : {size_t{10 * 1024}, threshold, threshold + 16, 64 * kMiB}) {
      Tensor base_view(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, bytes / 2}, input.GetPtr<void>());
      std::vector<Tensor> base_in{base_view}, base_out{output};
      const uint64_t before = push_counter();
      ASSERT_TRUE(comm.ReduceSum(base_in, base_out, false, true).OK());
      StreamSynchronize(context->device->GetCommStream());
      StreamSynchronize(context->device->GetPrimaryComputeStream());
      EXPECT_EQ(push_counter() - before, bytes <= threshold ? uint64_t{1} << 32 : 0);
      const uint64_t before_nccl = push_counter();
      ASSERT_TRUE(comm.ReduceSum(base_in, base_out, false, false).OK());
      StreamSynchronize(context->device->GetCommStream());
      StreamSynchronize(context->device->GetPrimaryComputeStream());
      EXPECT_EQ(push_counter(), before_nccl);
    }
    std::array<bfloat16, 8> actual;
    Memcpy(actual.data(), output.GetPtr<void>(), sizeof(actual), MEMCPY_DEVICE_TO_HOST);
    for (size_t i = 0; i < actual.size(); ++i) EXPECT_EQ(static_cast<float>(actual[i]), 10 + i * 0.5f);
    Barrier(dir, type + ".checked", rank);
    custom->Clear();
    Barrier(dir, type + ".unmapped", rank);
  }
}

template <typename T>
void CheckAllGather(ModelCommunicator& comm, const std::shared_ptr<Context>& context, DataType dtype, int rank) {
  const bool push_enabled = ModelCommunicatorTestPeer::UsesV2(comm);
  const size_t capacity = kCustomAllGatherMaxBytes + 16;
  Tensor input_storage(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {capacity + 16});
  Tensor output_storage(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {4 * capacity + 16});
  Tensor permute_storage(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {4 * capacity + 16});
  const std::array<uint8_t, 16> special{0, 0, 0, 0, 0, 0, 0, 128, 0x34, 0x12, 0xc1, 0x7f, 0x80, 0x7f, 0x80, 0xff};
  auto fill = [&](size_t bytes, int peer, int round) {
    std::vector<uint8_t> data(bytes);
    for (size_t i = 0; i < bytes; ++i) data[i] = static_cast<uint8_t>(i + 29 * peer + 11 * round);
    for (size_t i = 0; i + special.size() <= bytes; i += 32) {
      for (size_t j = 0; j < special.size(); ++j) data[i + j] = special[(j + 4 * (round + peer)) % special.size()];
    }
    return data;
  };
  auto expected_bits = [&](std::vector<uint8_t> data, bool use_push) {
    if (use_push) {
      for (size_t i = 0; i < data.size(); i += sizeof(uint32_t)) {
        uint32_t word;
        std::memcpy(&word, data.data() + i, sizeof(word));
        if (word == 0) {
          word = sizeof(T) == sizeof(float) ? 0x80000000u : 0x8000u;
          std::memcpy(data.data() + i, &word, sizeof(word));
        }
      }
    }
    return data;
  };
  RuntimeConfig config;
  config.inter_data_type = dtype == TYPE_FP32 ? TYPE_BF16 : TYPE_FP32;
  NcclAllGatherLayer layer;
  ASSERT_TRUE(layer.Init({}, config, context, rank).OK());
  layer.SetCustomAllReduce(ModelCommunicatorTestPeer::Custom(comm));
  auto stream = context->device->GetPrimaryComputeStream().Get();
  for (const size_t bytes : {size_t{16}, size_t{32}, size_t{96}, size_t{1024}, size_t{128 * 1024},
                             kCustomAllGatherMaxBytes, capacity, size_t{30 * sizeof(T)}}) {
    for (const size_t rows : {size_t{1}, size_t{2}, size_t{4}}) {
      if (bytes % (rows * sizeof(T)) != 0) continue;
      for (const bool dim1 : {false, true}) {
        const size_t row_bytes = bytes / rows;
        const bool fused_permute =
            push_enabled && dim1 && bytes <= kCustomAllGatherMaxBytes && bytes % 16 == 0 && row_bytes % 16 == 0;
        Tensor local(MemoryLocation::LOCATION_DEVICE, dtype, {rows, row_bytes / sizeof(T)},
                     input_storage.GetPtr<void>());
        Tensor output(MemoryLocation::LOCATION_DEVICE, dtype, {4 * rows, row_bytes / sizeof(T)},
                      output_storage.GetPtr<void>());
        Tensor permute(MemoryLocation::LOCATION_DEVICE, dtype, {4 * rows, row_bytes / sizeof(T)},
                       permute_storage.GetPtr<uint8_t>());
        auto host = fill(bytes, rank, 0);
        Memcpy(local.GetPtr<void>(), host.data(), bytes, MEMCPY_HOST_TO_DEVICE);
        CUDA_CHECK(cudaMemset(permute.GetPtr<void>(), 0xa5, 4 * bytes));
        std::vector<Tensor> in{local}, out{output};
        if (dim1) in.push_back(permute);
        ASSERT_TRUE(comm.AllGather(in, out).OK());
        StreamSynchronize(context->device->GetCommStream());
        StreamSynchronize(context->device->GetPrimaryComputeStream());
        output.dtype = config.inter_data_type;
        permute.dtype = config.inter_data_type;
        ASSERT_TRUE(layer.Forward(&local, &output, dim1 ? &permute : nullptr).OK());
        EXPECT_EQ(output.dtype, dtype);
        const std::vector<size_t> expected_shape = dim1 ? std::vector<size_t>{rows, 4 * row_bytes / sizeof(T)}
                                                        : std::vector<size_t>{4 * rows, row_bytes / sizeof(T)};
        EXPECT_EQ(output.shape, expected_shape);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        if (bytes == 128 * 1024 && rows == 4) {
          CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          for (int i = 0; i < 32; ++i) ASSERT_TRUE(layer.Forward(&local, &output, dim1 ? &permute : nullptr).OK());
          CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
          CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
        }
        for (int round = 0; round < (executable != nullptr ? 8 : 1); ++round) {
          if (executable != nullptr) {
            host = fill(bytes, rank, round + 1);
            Memcpy(local.GetPtr<void>(), host.data(), bytes, MEMCPY_HOST_TO_DEVICE);
            CUDA_CHECK(cudaGraphLaunch(executable, stream));
          }
          CUDA_CHECK(cudaStreamSynchronize(stream));
          std::vector<uint8_t> actual(4 * bytes), expected(4 * bytes);
          Memcpy(actual.data(), output.GetPtr<void>(), actual.size(), MEMCPY_DEVICE_TO_HOST);
          for (int peer = 0; peer < 4; ++peer) {
            auto data = expected_bits(fill(bytes, peer, executable != nullptr ? round + 1 : 0),
                                      push_enabled && bytes <= kCustomAllGatherMaxBytes && bytes % 16 == 0);
            for (size_t row = 0; row < rows; ++row) {
              const size_t offset = dim1 ? (row * 4 + peer) * row_bytes : peer * bytes + row * row_bytes;
              std::copy_n(data.data() + row * row_bytes, row_bytes, expected.data() + offset);
            }
          }
          ASSERT_EQ(actual, expected) << "bytes=" << bytes << " rows=" << rows << " dim1=" << dim1
                                      << " round=" << round;
          if (fused_permute) {
            // The fused path writes the final output without touching the permute buffer.
            Memcpy(actual.data(), permute.GetPtr<void>(), actual.size(), MEMCPY_DEVICE_TO_HOST);
            EXPECT_EQ(actual, std::vector<uint8_t>(actual.size(), 0xa5));
          }
        }
        if (executable != nullptr) {
          CUDA_CHECK(cudaGraphExecDestroy(executable));
          CUDA_CHECK(cudaGraphDestroy(graph));
        }
      }
    }
  }
  if (push_enabled) {
    auto custom = ModelCommunicatorTestPeer::Custom(comm);
    ASSERT_TRUE(CustomAllReduceTestPeer::Initialized(*custom));
    Tensor aligned_input(MemoryLocation::LOCATION_DEVICE, dtype, {32 / sizeof(T)}, input_storage.GetPtr<void>());
    Tensor aligned_output(MemoryLocation::LOCATION_DEVICE, dtype, {128 / sizeof(T)}, output_storage.GetPtr<void>());
    Tensor unaligned_input(MemoryLocation::LOCATION_DEVICE, dtype, aligned_input.shape,
                           input_storage.GetPtr<uint8_t>() + sizeof(T));
    Tensor unaligned_output(MemoryLocation::LOCATION_DEVICE, dtype, aligned_output.shape,
                            output_storage.GetPtr<uint8_t>() + sizeof(T));
    EXPECT_THROW(custom->AllGather(unaligned_input, aligned_output), std::runtime_error);
    EXPECT_THROW(custom->AllGather(aligned_input, unaligned_output), std::runtime_error);
    EXPECT_THROW(custom->AllGather(aligned_input, aligned_output, 24), std::runtime_error);
    EXPECT_THROW(custom->AllGather(aligned_input, aligned_output, 48), std::runtime_error);
    constexpr size_t residual_bytes = 64;
    constexpr size_t elements = residual_bytes / sizeof(T);
    Tensor residual_input(MemoryLocation::LOCATION_DEVICE, dtype, {elements});
    Tensor residual(MemoryLocation::LOCATION_DEVICE, dtype, {elements});
    Tensor residual_output(MemoryLocation::LOCATION_DEVICE, dtype, {4 * elements});
    std::vector<T> input_host(elements), residual_host(elements, static_cast<T>(0.5f));
    for (size_t i = 0; i < elements; ++i) input_host[i] = static_cast<T>(rank + 1 + (i % 4) * 0.25f);
    Memcpy(residual_input.GetPtr<void>(), input_host.data(), residual_bytes, MEMCPY_HOST_TO_DEVICE);
    Memcpy(residual.GetPtr<void>(), residual_host.data(), residual_bytes, MEMCPY_HOST_TO_DEVICE);
    for (bool dim1 : {false, true}) {
      CUDA_CHECK(llm_kernels::nvidia::InvokeCustomAllGather<T>(
          residual_input.GetPtr<void>(), residual_output.GetPtr<void>(), residual_bytes,
          CustomAllReduceTestPeer::Operation(*custom), context->device->ext->GetSmCount(), stream,
          dim1 ? residual_bytes / 2 : 0, residual.GetPtr<void>()));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<T> actual(4 * elements);
      Memcpy(actual.data(), residual_output.GetPtr<void>(), actual.size() * sizeof(T), MEMCPY_DEVICE_TO_HOST);
      for (size_t peer = 0; peer < 4; ++peer) {
        for (size_t i = 0; i < elements; ++i) {
          const size_t offset =
              dim1 ? ((i / (elements / 2)) * 4 + peer) * (elements / 2) + i % (elements / 2) : peer * elements + i;
          EXPECT_EQ(static_cast<float>(actual[offset]), peer + 1.5f + (i % 4) * 0.25f);
        }
      }
    }
  }
  // Logits gather can reuse the shard's buffer for the full dim1 output.
  // Exact and partial overlap must gather into the existing temporary buffer first.
  for (const size_t bytes : {size_t{2 * kMiB}, size_t{3 * kMiB}, kCustomAllGatherMaxBytes}) {
    if (bytes > kCustomAllGatherMaxBytes) continue;
    const size_t row_bytes = bytes / 2;
    for (const size_t offset : {size_t{0}, size_t{16}}) {
      Tensor local(MemoryLocation::LOCATION_DEVICE, dtype, {2, row_bytes / sizeof(T)},
                   output_storage.GetPtr<uint8_t>() + offset);
      Tensor gathered(MemoryLocation::LOCATION_DEVICE, dtype, {2, 4 * row_bytes / sizeof(T)},
                      output_storage.GetPtr<void>());
      Tensor temporary(MemoryLocation::LOCATION_DEVICE, dtype, {8, row_bytes / sizeof(T)},
                       permute_storage.GetPtr<void>());
      const auto data = fill(bytes, rank, 0);
      Memcpy(local.GetPtr<void>(), data.data(), bytes, MEMCPY_HOST_TO_DEVICE);
      CUDA_CHECK(cudaMemset(temporary.GetPtr<void>(), 0xa5, 4 * bytes));
      CUDA_CHECK(cudaDeviceSynchronize());
      ASSERT_TRUE(layer.Forward(&local, &gathered, &temporary).OK());
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<uint8_t> actual(4 * bytes), staged(4 * bytes);
      Memcpy(actual.data(), gathered.GetPtr<void>(), actual.size(), MEMCPY_DEVICE_TO_HOST);
      Memcpy(staged.data(), temporary.GetPtr<void>(), staged.size(), MEMCPY_DEVICE_TO_HOST);
      if (push_enabled) {
        EXPECT_EQ(staged, actual);  // Fused output uses the final dim1 layout before copying back.
      }
      for (int peer = 0; peer < 4; ++peer) {
        const auto expected = expected_bits(fill(bytes, peer, 0), push_enabled);
        if (!push_enabled) {
          EXPECT_EQ(std::memcmp(staged.data() + peer * bytes, expected.data(), bytes), 0);
        }
        for (size_t row = 0; row < 2; ++row) {
          EXPECT_EQ(
              std::memcmp(actual.data() + (row * 4 + peer) * row_bytes, expected.data() + row * row_bytes, row_bytes),
              0);
        }
      }
    }
  }
  // NCCL supports an in-place shard; push uses a separate input buffer.
  constexpr size_t inplace_bytes = 1024;
  Tensor inplace(MemoryLocation::LOCATION_DEVICE, dtype, {4, inplace_bytes / sizeof(T)}, output_storage.GetPtr<void>());
  Tensor shard(MemoryLocation::LOCATION_DEVICE, dtype, {1, inplace_bytes / sizeof(T)},
               push_enabled ? input_storage.GetPtr<void>() : output_storage.GetPtr<uint8_t>() + rank * inplace_bytes);
  auto local_data = fill(inplace_bytes, rank, 0);
  Memcpy(shard.GetPtr<void>(), local_data.data(), inplace_bytes, MEMCPY_HOST_TO_DEVICE);
  ASSERT_TRUE(layer.Forward(&shard, &inplace).OK());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<uint8_t> actual(4 * inplace_bytes);
  Memcpy(actual.data(), inplace.GetPtr<void>(), actual.size(), MEMCPY_DEVICE_TO_HOST);
  for (int peer = 0; peer < 4; ++peer) {
    auto expected = expected_bits(fill(inplace_bytes, peer, 0), push_enabled);
    EXPECT_EQ(std::memcmp(actual.data() + peer * inplace_bytes, expected.data(), inplace_bytes), 0);
  }
  // Dim1 fusion writes directly to the output without using the permute buffer.
  constexpr size_t inplace_row_bytes = inplace_bytes / 2;
  Tensor dim1_shard(MemoryLocation::LOCATION_DEVICE, dtype, {2, inplace_row_bytes / sizeof(T)}, shard.GetPtr<void>());
  Tensor dim1_permute(MemoryLocation::LOCATION_DEVICE, dtype, {8, inplace_row_bytes / sizeof(T)},
                      permute_storage.GetPtr<void>());
  Memcpy(dim1_shard.GetPtr<void>(), local_data.data(), inplace_bytes, MEMCPY_HOST_TO_DEVICE);
  CUDA_CHECK(cudaMemset(dim1_permute.GetPtr<void>(), 0xa5, 4 * inplace_bytes));
  ASSERT_TRUE(layer.Forward(&dim1_shard, &inplace, &dim1_permute).OK());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  Memcpy(actual.data(), inplace.GetPtr<void>(), actual.size(), MEMCPY_DEVICE_TO_HOST);
  for (int peer = 0; peer < 4; ++peer) {
    auto expected = expected_bits(fill(inplace_bytes, peer, 0), push_enabled);
    for (size_t row = 0; row < 2; ++row) {
      EXPECT_EQ(std::memcmp(actual.data() + (row * 4 + peer) * inplace_row_bytes,
                            expected.data() + row * inplace_row_bytes, inplace_row_bytes),
                0);
    }
  }
  Memcpy(actual.data(), dim1_permute.GetPtr<void>(), actual.size(), MEMCPY_DEVICE_TO_HOST);
  if (push_enabled) {
    EXPECT_EQ(actual, std::vector<uint8_t>(actual.size(), 0xa5));
  }
  Memcpy(shard.GetPtr<void>(), local_data.data(), inplace_bytes, MEMCPY_HOST_TO_DEVICE);
  uint64_t epoch = 0;
  Memcpy(&epoch, context->device->ext->GetCustomAllReduceSignals()[rank], sizeof(epoch), MEMCPY_DEVICE_TO_HOST);
  if (push_enabled) {
    EXPECT_GT(epoch, 0u);  // Verify the integration selected push, rather than only testing NCCL.
  } else {
    EXPECT_FALSE(CustomAllReduceTestPeer::Initialized(*ModelCommunicatorTestPeer::Custom(comm)));
  }
  NCCLSubComm sub_comm;
  sub_comm.comm = context->device->ext->GetNCCLParam().nccl_comm;
  sub_comm.world_size = 4;
  ASSERT_TRUE(layer.Forward(&shard, &inplace, nullptr, {}, &sub_comm).OK());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  uint64_t after = 0;
  Memcpy(&after, context->device->ext->GetCustomAllReduceSignals()[rank], sizeof(after), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(after, epoch);  // Explicit sub-communicators must stay on NCCL.
  Tensor integers = shard;
  integers.dtype = TYPE_INT32;
  integers.shape = {1, inplace_bytes / sizeof(int32_t)};
  Tensor integer_output = inplace;
  integer_output.dtype = TYPE_INT32;
  integer_output.shape = {4, inplace_bytes / sizeof(int32_t)};
  ASSERT_TRUE(layer.Forward(&integers, &integer_output).OK());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  Memcpy(actual.data(), integer_output.GetPtr<void>(), actual.size(), MEMCPY_DEVICE_TO_HOST);
  for (int peer = 0; peer < 4; ++peer) {
    auto expected = fill(inplace_bytes, peer, 0);
    EXPECT_EQ(std::memcmp(actual.data() + peer * inplace_bytes, expected.data(), inplace_bytes), 0);
  }
  EXPECT_EQ(integer_output.dtype, TYPE_INT32);
  Tensor integer_rows = integers;
  integer_rows.shape = {2, inplace_bytes / (2 * sizeof(int32_t))};
  Tensor integer_permute = dim1_permute;
  integer_permute.dtype = TYPE_INT32;
  integer_permute.shape = {8, integer_rows.shape[1]};
  Memcpy(integer_rows.GetPtr<void>(), local_data.data(), inplace_bytes, MEMCPY_HOST_TO_DEVICE);
  ASSERT_TRUE(layer.Forward(&integer_rows, &integer_output, &integer_permute).OK());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  Memcpy(actual.data(), integer_output.GetPtr<void>(), actual.size(), MEMCPY_DEVICE_TO_HOST);
  for (int peer = 0; peer < 4; ++peer) {
    auto expected = fill(inplace_bytes, peer, 0);
    for (size_t row = 0; row < 2; ++row) {
      EXPECT_EQ(std::memcmp(actual.data() + (row * 4 + peer) * inplace_row_bytes,
                            expected.data() + row * inplace_row_bytes, inplace_row_bytes),
                0);
    }
  }
  EXPECT_EQ(integer_output.dtype, TYPE_INT32);
  Memcpy(&after, context->device->ext->GetCustomAllReduceSignals()[rank], sizeof(after), MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(after, epoch);
}

template <typename T>
void Worker(DataType dtype, int rank, const std::filesystem::path& dir) {
  constexpr size_t slot_bytes = 16 * kMiB;
  std::vector<std::vector<uint8_t>> reference;
  for (int phase = 0; phase < 3; ++phase) {
    const bool bounded = phase == 2;
    const bool select_by_size = phase != 0;
    const std::string tag = std::to_string(static_cast<int>(dtype)) + "." + std::to_string(phase);
    if (select_by_size) {
      setenv("SELECT_ALL_REDUCE_BY_SIZE", std::getenv("KSANA_N22_TEST_ZERO") ? "0" : "1", 1);
    } else {
      unsetenv("SELECT_ALL_REDUCE_BY_SIZE");
    }
    SetDevice(rank);
    auto env = Singleton<Environment>::GetInstance();
    auto base = std::make_shared<BaseModelConfig>();
    base->hidden_units = 5120;
    env->SetBaseModelConfig(base);
    auto context = std::make_shared<Context>();
    context->global = std::make_shared<GlobalContext>(4, 1, 1, env);
    context->global->InitDistributedConfig();
    context->device = std::make_shared<DeviceContext>(4);
    ncclUniqueId uid;
    if (rank == 0) {
      uid = GenerateNCCLUniqueID();
      Write(dir / (tag + ".nccl"), &uid, sizeof(uid));
    } else {
      Read(dir / (tag + ".nccl"), &uid, sizeof(uid));
    }
    context->device->ext->InitNcclParam(uid);
    RuntimeConfig config;
    config.inter_data_type = dtype;
    Tensor input(MemoryLocation::LOCATION_DEVICE_IPC, dtype, {2 * slot_bytes / sizeof(T)});
    std::vector<T> host(input.GetElementNumber());
    for (size_t i = 0; i < host.size(); ++i) {
      const size_t slot = i / (slot_bytes / sizeof(T));
      host[i] = static_cast<T>(rank + 1 + (static_cast<int>(i % 8) - 4) * 0.125f + slot * 0.25f);
    }
    Memcpy(input.GetPtr<void>(), host.data(), input.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    ModelCommunicator comm(&input, rank, config, context);
    ASSERT_FALSE(comm.SupportsPrivateBufferReduce());
    const size_t guard = std::getenv("KSANA_N22_TEST_CANARY") ? 256 : 0;
    const bool exact = std::getenv("KSANA_N22_TEST_EXACT") != nullptr;
    if (phase == 1 || exact) {
      ModelCommunicatorTestPeer::UseSignalCapacity(comm, config, context, rank, phase == 1, exact, guard);
    }
    auto custom = ModelCommunicatorTestPeer::Custom(comm);
    auto trt = ModelCommunicatorTestPeer::Trt(comm);
    if (custom == nullptr || trt == nullptr) GTEST_SKIP() << "Four-rank P2P custom/TRT AllReduce is unavailable";
    // Engram's capability-gated call must keep a private buffer on NCCL even when
    // TRT would accept this small message. Neither custom backend may initialize.
    constexpr size_t private_bytes = 64 * 1024;
    Tensor private_input(MemoryLocation::LOCATION_DEVICE, dtype, {1, private_bytes / sizeof(T)});
    Tensor private_reference(MemoryLocation::LOCATION_DEVICE, dtype, {1, private_bytes / sizeof(T)});
    Memcpy(private_input.GetPtr<void>(), host.data(), private_bytes, MEMCPY_HOST_TO_DEVICE);
    Memcpy(private_reference.GetPtr<void>(), host.data(), private_bytes, MEMCPY_HOST_TO_DEVICE);
    std::vector<Tensor> private_in_place{private_input}, reference_in_place{private_reference};
    ASSERT_TRUE(comm.ReduceSum(private_in_place, private_in_place, false, comm.SupportsPrivateBufferReduce()).OK());
    ASSERT_TRUE(comm.ReduceSum(reference_in_place, reference_in_place, false, false).OK());
    StreamSynchronize(context->device->GetCommStream());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    EXPECT_FALSE(CustomAllReduceTestPeer::Initialized(*custom));
    EXPECT_FALSE(TrtAllReduceTestPeer::Initialized(*trt));
    std::vector<T> private_result(private_bytes / sizeof(T)), nccl_reference(private_bytes / sizeof(T));
    Memcpy(private_result.data(), private_input.GetPtr<void>(), private_bytes, MEMCPY_DEVICE_TO_HOST);
    Memcpy(nccl_reference.data(), private_reference.GetPtr<void>(), private_bytes, MEMCPY_DEVICE_TO_HOST);
    ASSERT_EQ(std::memcmp(private_result.data(), nccl_reference.data(), private_bytes), 0);
    InitCustomCommunicationCallable exchange;
    exchange.SetContext(context);
    InitCustomCommunicationRequest pull;
    InitCustomCommunicationResponse own;
    ASSERT_TRUE(exchange.Call(&pull, &own, nullptr).OK());
    // Serialize the response; the C++ response object itself contains virtual members.
    std::array<uint8_t, 8192> wire{};
    size_t wire_bytes = 0;
    ASSERT_TRUE(own.Serialize(wire.data(), &wire_bytes).OK());
    Write(dir / (tag + ".record." + std::to_string(rank)), wire.data(), wire.size());
    InitCustomCommunicationRequest push;
    for (auto& handles : push.ipc_handles) handles.resize(4);
    push.signal_buffer_bytes.resize(4);
    for (int peer = 0; peer < 4; ++peer) {
      Read(dir / (tag + ".record." + std::to_string(peer)), wire.data(), wire.size());
      InitCustomCommunicationResponse record;
      ASSERT_TRUE(record.Deserialize(wire.data()).OK());
      push.signal_buffer_bytes[peer] = record.signal_buffer_bytes;
      for (size_t i = 0; i < kCustomIpcHandleCount; ++i) push.ipc_handles[i][peer] = record.ipc_handles[i];
    }
    InitCustomCommunicationResponse ignored;
    ASSERT_TRUE(exchange.Call(&push, &ignored, nullptr).OK());
    std::array<void*, 4> input_bases;
    for (int peer = 0; peer < 4; ++peer) input_bases[peer] = context->device->ext->GetCustomAllReduceInputs()[peer];
    const std::vector<size_t> sizes = {8 * kMiB + 16, 8 * kMiB, kMiB,      8 * kMiB - 16, kMiB + 16,
                                       512 * 1024,    8 * kMiB, 64 * 1024, 8 * kMiB - 16, 12 * kMiB};
    std::vector<Tensor> outputs;
    for (const size_t bytes : sizes)
      outputs.emplace_back(MemoryLocation::LOCATION_DEVICE, dtype, std::vector<size_t>{1, bytes / sizeof(T)});
    Barrier(dir, tag + ".ready", rank);
    CheckAllGather<T>(comm, context, dtype, rank);
    Barrier(dir, tag + ".all_gather_checked", rank);
    for (size_t index = 0; index < sizes.size(); ++index) {
      const size_t slot = index % 2;
      for (int peer = 0; peer < 4; ++peer) {
        context->device->ext->GetCustomAllReduceInputs()[peer] =
            static_cast<uint8_t*>(input_bases[peer]) + slot * slot_bytes;
      }
      const size_t elements = sizes[index] / sizeof(T);
      const std::vector<size_t> shape =
          sizes[index] <= kMiB ? std::vector<size_t>{elements / 4096, 4096} : std::vector<size_t>{1, elements};
      Tensor view(MemoryLocation::LOCATION_DEVICE, dtype, shape,
                  static_cast<uint8_t*>(input.GetPtr<void>()) + slot * slot_bytes);
      std::vector<Tensor> in{view}, out{outputs[index]};
      ASSERT_TRUE(comm.ReduceSum(in, out, false, true).OK());
      if (select_by_size && index == 0) {
        EXPECT_FALSE(CustomAllReduceTestPeer::Initialized(*custom));  // V2 is disabled; AllGather stays on NCCL.
        EXPECT_FALSE(TrtAllReduceTestPeer::Initialized(*trt));
      }
      if (select_by_size && index == 1) {
        // The alternate slot is not the exported base, so the dispatcher must fall back to NCCL.
        EXPECT_FALSE(CustomAllReduceTestPeer::Initialized(*custom));
        EXPECT_FALSE(TrtAllReduceTestPeer::Initialized(*trt));
      }
      if (select_by_size && index == 6) {
        EXPECT_TRUE(CustomAllReduceTestPeer::Initialized(*custom));
      }
      if (index == 2) {
        EXPECT_TRUE(TrtAllReduceTestPeer::Initialized(*trt));
      }
    }
    StreamSynchronize(context->device->GetCommStream());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    for (size_t index = 0; index < sizes.size(); ++index) {
      std::vector<T> actual(sizes[index] / sizeof(T));
      Memcpy(actual.data(), outputs[index].GetPtr<void>(), sizes[index], MEMCPY_DEVICE_TO_HOST);
      for (size_t i = 0; i < actual.size(); ++i) {
        const T expected = static_cast<T>(10 + 4 * ((static_cast<int>(i % 8) - 4) * 0.125f + (index % 2) * 0.25f));
        ASSERT_EQ(std::memcmp(&actual[i], &expected, sizeof(T)), 0) << "bytes=" << sizes[index] << " element=" << i;
      }
      if (phase == 1) {
        reference.emplace_back(reinterpret_cast<uint8_t*>(actual.data()),
                               reinterpret_cast<uint8_t*>(actual.data()) + sizes[index]);
      } else if (bounded) {
        EXPECT_EQ(std::memcmp(reference[index].data(), actual.data(), sizes[index]), 0);
      }
    }
    Barrier(dir, tag + ".checked", rank);
    if (bounded) {
      const size_t saved_capacity = custom->GetMaxMessageBytes();
      const size_t valid_bytes = saved_capacity - saved_capacity % 16;
      ASSERT_LE(valid_bytes + 16, outputs[0].GetTotalBytes());
      Tensor valid(MemoryLocation::LOCATION_DEVICE, dtype, {1, valid_bytes / sizeof(T)}, input.GetPtr<void>());
      ASSERT_TRUE(custom->CanUse(valid));
      auto& signal_sizes = context->device->ext->GetCustomAllReduceSignalSizes();
      auto** signals = context->device->ext->GetCustomAllReduceSignals();
      const int peer = (rank + 1) % 4;
      const size_t saved_size = signal_sizes[peer];

      // A message below the global threshold can still exceed this layer's initialized capacity.
      CustomAllReduceTestPeer::SetMessageContract(*custom, dtype, 2 * kMiB);
      signal_sizes[peer] = 1;
      Tensor larger_view(MemoryLocation::LOCATION_DEVICE, dtype, {1, 6 * kMiB / sizeof(T)}, input.GetPtr<void>());
      std::vector<Tensor> larger_in{larger_view}, larger_out{outputs[0]};
      ASSERT_TRUE(comm.ReduceSum(larger_in, larger_out, false, true).OK());
      StreamSynchronize(context->device->GetPrimaryComputeStream());
      StreamSynchronize(context->device->GetCommStream());
      signal_sizes[peer] = saved_size;
      CustomAllReduceTestPeer::SetMessageContract(*custom, dtype, saved_capacity);
      std::array<T, 8> fallback_result;
      Memcpy(fallback_result.data(), outputs[0].GetPtr<void>(), sizeof(fallback_result), MEMCPY_DEVICE_TO_HOST);
      for (size_t i = 0; i < fallback_result.size(); ++i) {
        const T expected = static_cast<T>(10 + (static_cast<int>(i) - 4) * 0.5f);
        EXPECT_EQ(std::memcmp(&fallback_result[i], &expected, sizeof(T)), 0);
      }
      Barrier(dir, tag + ".capacity_fallback", rank);

      signal_sizes[peer] = 1;
      EXPECT_FALSE(custom->Forward(&valid, &outputs[0]).OK());
      signal_sizes[peer] = saved_size;
      void* saved_signal = signals[peer];
      signals[peer] = input.GetPtr<void>();
      EXPECT_FALSE(custom->Forward(&valid, &outputs[0]).OK());
      signals[peer] = saved_signal;
      void* self_signal = signals[rank];
      signals[rank] = saved_signal;
      EXPECT_FALSE(custom->Forward(&valid, &outputs[0]).OK());
      signals[rank] = self_signal;
      Tensor replacement_signal(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {signal_sizes[rank]});
      Tensor replacement_rank_data(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {8 * kMiB});
      CustomAllReduceSumLayer replacement;
      ASSERT_TRUE(replacement
                      .Init({input.GetPtr<void>(), replacement_signal.GetPtr<void>(), signal_sizes[rank],
                             replacement_rank_data.GetPtr<void>(), size_t{8 * kMiB}, false, saved_capacity, size_t{0}},
                            config, context, rank)
                      .OK());
      EXPECT_FALSE(custom->Forward(&valid, &outputs[0]).OK());
      signals[rank] = self_signal;
      signal_sizes[rank] = own.signal_buffer_bytes;
      Tensor oversized(MemoryLocation::LOCATION_DEVICE, dtype, {1, (valid_bytes + 16) / sizeof(T)},
                       input.GetPtr<void>());
      EXPECT_FALSE(custom->Forward(&oversized, &outputs[0]).OK());
      Tensor invalid_pack(MemoryLocation::LOCATION_DEVICE, dtype, {1, 1}, input.GetPtr<void>());
      EXPECT_FALSE(custom->Forward(&invalid_pack, &outputs[0]).OK());
      Tensor excessive_elements(MemoryLocation::LOCATION_DEVICE, dtype,
                                {static_cast<size_t>(std::numeric_limits<int>::max()) + 1}, input.GetPtr<void>());
      EXPECT_FALSE(custom->Forward(&excessive_elements, &outputs[0]).OK());
      Barrier(dir, tag + ".rejections", rank);
      for (int peer_rank = 0; peer_rank < 4; ++peer_rank) {
        context->device->ext->GetCustomAllReduceInputs()[peer_rank] =
            static_cast<uint8_t*>(input_bases[peer_rank]) + slot_bytes;
      }
      Tensor probe(MemoryLocation::LOCATION_DEVICE, dtype, {1, valid_bytes / sizeof(T)},
                   static_cast<uint8_t*>(input.GetPtr<void>()) + slot_bytes);
      std::vector<Tensor> probe_in{probe}, probe_out{outputs[0]};
      signal_sizes[peer] = 1;
      ASSERT_TRUE(comm.ReduceSum(probe_in, probe_out, false, false).OK());
      signal_sizes[peer] = saved_size;
      ASSERT_TRUE(custom->Forward(&probe, &outputs[0]).OK());
      NCCLSubComm single_rank;
      single_rank.world_size = 1;
      single_rank.comm = nullptr;
      std::vector<Tensor> single_out{outputs[1]};
      ASSERT_TRUE(comm.ReduceSum(probe_in, single_out, false, true, &single_rank).OK());
      StreamSynchronize(context->device->GetPrimaryComputeStream());
      StreamSynchronize(context->device->GetCommStream());
      std::array<T, 8> reduced, local;
      Memcpy(reduced.data(), outputs[0].GetPtr<void>(), sizeof(reduced), MEMCPY_DEVICE_TO_HOST);
      Memcpy(local.data(), outputs[1].GetPtr<void>(), sizeof(local), MEMCPY_DEVICE_TO_HOST);
      for (size_t i = 0; i < reduced.size(); ++i) {
        const T sum = static_cast<T>(11 + (static_cast<int>(i) - 4) * 0.5f);
        const T self = static_cast<T>(rank + 1 + (static_cast<int>(i) - 4) * 0.125f + 0.25f);
        EXPECT_EQ(std::memcmp(&reduced[i], &sum, sizeof(T)), 0);
        EXPECT_EQ(std::memcmp(&local[i], &self, sizeof(T)), 0);
      }
      Barrier(dir, tag + ".probe", rank);
    }
    if (guard > 0) {
      const size_t bytes = context->device->ext->GetCustomAllReduceSignalSizes()[rank];
      std::array<uint8_t, 256> canary;
      Memcpy(canary.data(), ModelCommunicatorTestPeer::Signal(comm).GetPtr<uint8_t>() + bytes, canary.size(),
             MEMCPY_DEVICE_TO_HOST);
      for (auto value : canary) EXPECT_EQ(value, 0x5a);
    }
    Barrier(dir, tag + ".finished", rank);
    // A later communicator can overwrite registries without changing our imports.
    for (int peer = 0; peer < 4; ++peer) {
      if (peer != rank) {
        context->device->ext->GetCustomAllReduceSignals()[peer] = input.GetPtr<void>();
        context->device->ext->GetCustomAllReduceInputsBackup()[peer] = input.GetPtr<void>();
      }
    }
    custom->Clear();
    Tensor after_clear(MemoryLocation::LOCATION_DEVICE, dtype, {16 / sizeof(T)}, input.GetPtr<void>());
    EXPECT_FALSE(custom->Forward(&after_clear, &outputs[0]).OK());
    trt->Clear();
    Barrier(dir, tag + ".unmapped", rank);
  }
}

TEST(CustomAllReduceIpcTest, RankWorker) {
  const char* rank_text = std::getenv("KSANA_CUSTOM_ALL_REDUCE_TEST_RANK");
  const char* dir_text = std::getenv("KSANA_CUSTOM_ALL_REDUCE_TEST_DIR");
  if (rank_text == nullptr) rank_text = std::getenv("KSANA_N22_TEST_RANK");
  if (dir_text == nullptr) dir_text = std::getenv("KSANA_N22_TEST_DIR");
  if (rank_text == nullptr || dir_text == nullptr) {
    GTEST_SKIP() << "Run with tests/custom_all_reduce_ipc_launcher.py";
  }
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 4) {
    GTEST_SKIP() << "Four visible CUDA devices are required";
  }
  const int rank = std::stoi(rank_text);
  ASSERT_GE(rank, 0);
  ASSERT_LT(rank, 4);
  auto& listeners = testing::UnitTest::GetInstance()->listeners();
  auto* listener = new IpcFailureListener(dir_text, rank);
  listeners.Append(listener);
  struct ScopedListener {
    testing::TestEventListeners& listeners;
    testing::TestEventListener* listener;
    ~ScopedListener() { delete listeners.Release(listener); }
  } scoped{listeners, listener};
  try {
    Worker<float>(TYPE_FP32, rank, dir_text);
    if (HasFatalFailure() || IsSkipped()) return;
    Worker<half>(TYPE_FP16, rank, dir_text);
    if (HasFatalFailure() || IsSkipped()) return;
    Worker<bfloat16>(TYPE_BF16, rank, dir_text);
    if (HasFatalFailure() || IsSkipped()) return;
    int major = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, rank), cudaSuccess);
    if (major == 9) {
      V2Worker(rank, dir_text);
    }
  } catch (const std::exception& error) {
    ADD_FAILURE() << "IPC rank " << rank << " failed: " << error.what();
  }
}
#endif  // KSANA_ENABLE_FOUR_GPU_INTEGRATION_TESTS
}  // namespace
}  // namespace ksana_llm
