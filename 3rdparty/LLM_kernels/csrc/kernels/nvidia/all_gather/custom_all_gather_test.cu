/*
 * Copyright 2026 Tencent Inc. All rights reserved.
 */

#include <array>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#include "csrc/kernels/nvidia/all_gather/custom_all_gather.h"
#include "csrc/kernels/nvidia/all_reduce/custom_all_reduce.h"
#include "tests/kernels/nvidia/utils/testsuit_base.h"

namespace llm_kernels {
namespace nvidia {
namespace test {

TEST(CustomAllGatherValidationTest, RejectsInvalidSizesBeforeLaunch) {
  RankData rank_data{};
  CustomAllreduce comm(&rank_data, sizeof(rank_data), 0, kCustomAllGatherRanks);
  alignas(16) uint8_t input[128]{}, output[512]{};
  // Host addresses are metadata placeholders; every invalid call must fail before a CUDA launch.
  comm.push_slot_bytes_ = 64;
  const auto invoke = [&](size_t bytes, size_t row_bytes = 0) {
    return InvokeCustomAllGather<float>(input, output, bytes, comm, 1, nullptr, row_bytes);
  };
  for (size_t bytes : {size_t{0}, size_t{1}, size_t{17}, size_t{80}}) {
    SCOPED_TRACE(bytes);
    EXPECT_THROW(invoke(bytes), std::runtime_error);
  }
  EXPECT_THROW(invoke(64, 1), std::runtime_error);
  EXPECT_THROW(invoke(64, 48), std::runtime_error);
}

template <typename T>
class LlamaNvidiaCustomAllGatherTestSuit : public NvidiaTestSuitBase {
 public:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < kCustomAllGatherRanks) {
      GTEST_SKIP() << "Custom AllGather requires four GPUs";
    }
    for (int rank = 0; rank < kCustomAllGatherRanks; ++rank) {
      cudaDeviceProp properties{};
      CHECK_NVIDIA_CUDA_ERROR(cudaGetDeviceProperties(&properties, rank));
      if (properties.major != 9) GTEST_SKIP() << "Push AllGather requires SM90";
      for (int peer = 0; peer < kCustomAllGatherRanks; ++peer) {
        if (rank == peer) continue;
        int accessible = 0;
        CHECK_NVIDIA_CUDA_ERROR(cudaDeviceCanAccessPeer(&accessible, rank, peer));
        if (!accessible) GTEST_SKIP() << "Custom AllGather requires peer access between all ranks";
      }
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaSetDevice(0));
    NvidiaTestSuitBase::SetUp();
    initialized_ = true;
    const size_t signal_bytes =
        sizeof(Signal) + CustomAllreduce::GetPushWorkspaceBytes(kCustomAllGatherRanks, kCustomAllGatherMaxBytes);
    for (int rank = 0; rank < kCustomAllGatherRanks; ++rank) {
      CHECK_NVIDIA_CUDA_ERROR(cudaSetDevice(rank));
      for (int peer = 0; peer < kCustomAllGatherRanks; ++peer) {
        if (rank == peer) continue;
        const auto error = cudaDeviceEnablePeerAccess(peer, 0);
        if (error == cudaErrorPeerAccessAlreadyEnabled) {
          cudaGetLastError();
        } else {
          CHECK_NVIDIA_CUDA_ERROR(error);
          enabled_peers_[rank][peer] = true;
        }
      }
      auto& state = ranks_[rank];
      CHECK_NVIDIA_CUDA_ERROR(cudaStreamCreateWithFlags(&state.stream, cudaStreamNonBlocking));
      CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&state.input, kCustomAllGatherMaxBytes));
      CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&state.output, kCustomAllGatherRanks * kCustomAllGatherMaxBytes));
      CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&state.residual, kCustomAllGatherMaxBytes));
      CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&state.rank_data, sizeof(RankData)));
      CHECK_NVIDIA_CUDA_ERROR(cudaMalloc(&signals_[rank], signal_bytes));
      CHECK_NVIDIA_CUDA_ERROR(cudaMemset(signals_[rank], 0, signal_bytes));
      state.comm = std::make_unique<CustomAllreduce>(state.rank_data, sizeof(RankData), rank, kCustomAllGatherRanks,
                                                     true, 0, kCustomAllGatherMaxBytes);
    }
    for (int rank = 0; rank < kCustomAllGatherRanks; ++rank) {
      ranks_[rank].comm->RegisterSignalBuffer(signals_.data());
    }
  }

  void TearDown() override {
    if (!initialized_) return;
    for (int rank = 0; rank < kCustomAllGatherRanks; ++rank) {
      CHECK_NVIDIA_CUDA_ERROR(cudaSetDevice(rank));
      auto& state = ranks_[rank];
      CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(state.stream));
      state.comm.reset();
      CHECK_NVIDIA_CUDA_ERROR(cudaFree(state.input));
      CHECK_NVIDIA_CUDA_ERROR(cudaFree(state.output));
      CHECK_NVIDIA_CUDA_ERROR(cudaFree(state.residual));
      CHECK_NVIDIA_CUDA_ERROR(cudaFree(state.rank_data));
      CHECK_NVIDIA_CUDA_ERROR(cudaFree(signals_[rank]));
      CHECK_NVIDIA_CUDA_ERROR(cudaStreamDestroy(state.stream));
      for (int peer = 0; peer < kCustomAllGatherRanks; ++peer) {
        if (enabled_peers_[rank][peer]) CHECK_NVIDIA_CUDA_ERROR(cudaDeviceDisablePeerAccess(peer));
      }
    }
    CHECK_NVIDIA_CUDA_ERROR(cudaSetDevice(0));
    NvidiaTestSuitBase::TearDown();
  }

 protected:
  struct RankState {
    void* input = nullptr;
    void* output = nullptr;
    void* residual = nullptr;
    void* rank_data = nullptr;
    cudaStream_t stream = nullptr;
    std::unique_ptr<CustomAllreduce> comm;
  };
  std::array<RankState, kCustomAllGatherRanks> ranks_;

  void Gather(int rank, size_t bytes, size_t row_bytes, bool residual) {
    auto& state = ranks_[rank];
    CHECK_NVIDIA_CUDA_ERROR(InvokeCustomAllGather<T>(state.input, state.output, bytes, *state.comm,
                                                     state.comm->push_blocks_, state.stream, row_bytes,
                                                     residual ? state.residual : nullptr));
  }

  void RunCase(size_t bytes, size_t row_bytes = 0, bool graph = false, bool residual = false) {
    SCOPED_TRACE(testing::Message() << "bytes=" << bytes << ", row_bytes=" << row_bytes << ", graph=" << graph
                                    << ", residual=" << residual);
    constexpr int kRepeats = 3;
    std::array<cudaGraphExec_t, kCustomAllGatherRanks> graphs{};
    std::array<uint64_t, kCustomAllGatherRanks> initial_epochs{};
    for (int rank = 0; rank < kCustomAllGatherRanks; ++rank) {
      CHECK_NVIDIA_CUDA_ERROR(cudaSetDevice(rank));
      CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(&initial_epochs[rank], ranks_[rank].comm->push_counter_, sizeof(uint64_t),
                                         cudaMemcpyDeviceToHost));
      if (graph) {
        cudaGraph_t captured;
        CHECK_NVIDIA_CUDA_ERROR(cudaStreamBeginCapture(ranks_[rank].stream, cudaStreamCaptureModeThreadLocal));
        for (int repeat = 0; repeat < kRepeats; ++repeat) Gather(rank, bytes, row_bytes, residual);
        CHECK_NVIDIA_CUDA_ERROR(cudaStreamEndCapture(ranks_[rank].stream, &captured));
        CHECK_NVIDIA_CUDA_ERROR(cudaGraphInstantiate(&graphs[rank], captured, nullptr, nullptr, 0));
        CHECK_NVIDIA_CUDA_ERROR(cudaGraphDestroy(captured));
      }
    }
    for (int iteration = 0; iteration < 3; ++iteration) {
      std::vector<uint8_t> expected(kCustomAllGatherRanks * bytes);
      for (int rank = 0; rank < kCustomAllGatherRanks; ++rank) {
        CHECK_NVIDIA_CUDA_ERROR(cudaSetDevice(rank));
        std::vector<T> input(bytes / sizeof(T));
        std::vector<T> addend(input.size(), static_cast<T>(1.0f));
        for (size_t i = 0; i < input.size(); ++i) {
          input[i] = static_cast<T>(iteration == 1 || (i / (16 / sizeof(T))) % 3 == 0
                                        ? 0.0f
                                        : static_cast<float>(rank * 8 + static_cast<int>(i % 7) - 12));
        }
        CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(ranks_[rank].input, input.data(), bytes, cudaMemcpyHostToDevice));
        CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(ranks_[rank].residual, addend.data(), bytes, cudaMemcpyHostToDevice));
        if (residual) {
          for (auto& value : input) value = static_cast<T>(static_cast<float>(value) + 1.0f);
        }
        // SGLang encodes each all-zero 32-bit word, preserving every other word.
        std::vector<uint32_t> words(bytes / sizeof(uint32_t));
        std::memcpy(words.data(), input.data(), bytes);
        for (auto& word : words) {
          if (word == 0) word = sizeof(T) == 4 ? 0x80000000u : 0x8000u;
        }
        const size_t width = row_bytes == 0 ? bytes : row_bytes;
        for (size_t row = 0; row < bytes / width; ++row) {
          std::memcpy(expected.data() + (row * kCustomAllGatherRanks + rank) * width,
                      reinterpret_cast<const uint8_t*>(words.data()) + row * width, width);
        }
      }
      // Enqueue every rank before synchronizing: the kernels poll their peers.
      for (int rank = 0; rank < kCustomAllGatherRanks; ++rank) {
        CHECK_NVIDIA_CUDA_ERROR(cudaSetDevice(rank));
        if (graph) {
          CHECK_NVIDIA_CUDA_ERROR(cudaGraphLaunch(graphs[rank], ranks_[rank].stream));
        } else {
          for (int repeat = 0; repeat < kRepeats; ++repeat) Gather(rank, bytes, row_bytes, residual);
        }
      }
      for (int rank = 0; rank < kCustomAllGatherRanks; ++rank) {
        CHECK_NVIDIA_CUDA_ERROR(cudaSetDevice(rank));
        CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(ranks_[rank].stream));
        std::vector<uint8_t> actual(expected.size());
        CHECK_NVIDIA_CUDA_ERROR(cudaMemcpy(actual.data(), ranks_[rank].output, actual.size(), cudaMemcpyDeviceToHost));
        EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size()), 0)
            << "rank=" << rank << ", iteration=" << iteration;
        uint64_t epoch = 0;
        CHECK_NVIDIA_CUDA_ERROR(
            cudaMemcpy(&epoch, ranks_[rank].comm->push_counter_, sizeof(epoch), cudaMemcpyDeviceToHost));
        EXPECT_EQ(epoch, initial_epochs[rank] + (static_cast<uint64_t>((iteration + 1) * kRepeats) << 32));
      }
    }
    if (graph) {
      for (int rank = 0; rank < kCustomAllGatherRanks; ++rank) {
        CHECK_NVIDIA_CUDA_ERROR(cudaSetDevice(rank));
        CHECK_NVIDIA_CUDA_ERROR(cudaGraphExecDestroy(graphs[rank]));
      }
    }
  }

 private:
  bool initialized_ = false;
  std::array<Signal*, kCustomAllGatherRanks> signals_{};
  std::array<std::array<bool, kCustomAllGatherRanks>, kCustomAllGatherRanks> enabled_peers_{};
};

using AllGatherTypes = testing::Types<float, half, __nv_bfloat16>;
TYPED_TEST_SUITE(LlamaNvidiaCustomAllGatherTestSuit, AllGatherTypes);

TYPED_TEST(LlamaNvidiaCustomAllGatherTestSuit, GatherMessages) {
  for (size_t bytes : {size_t{16}, size_t{96}, size_t{1024}, size_t{128 * 1024}, kCustomAllGatherMaxBytes}) {
    this->RunCase(bytes);
    this->RunCase(bytes, bytes == 16 ? 16 : 32);
  }
}

TYPED_TEST(LlamaNvidiaCustomAllGatherTestSuit, GraphReplayAndResidual) {
  for (size_t row_bytes : {size_t{0}, size_t{32}}) {
    this->RunCase(1024, row_bytes, true);
    this->RunCase(1024, row_bytes, false, true);
    this->RunCase(1024, row_bytes, true, true);
  }
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
