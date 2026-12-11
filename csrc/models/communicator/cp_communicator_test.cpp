/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/communicator/cp_communicator.h"

#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "device/device_context.h"
#include "device/device_utils.h"
#include "test.h"
#include "utils/singleton.h"

#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#endif

namespace ksana_llm {

class CpCommunicatorTest : public testing::Test {
 protected:
  void SetUp() override {
    // DeviceContext allocates its streams and queries this rank's device in its constructor, so on a
    // worker that was granted no GPU every case in this fixture would abort before its body could
    // decide to skip. Skip the fixture there instead of crashing the suite.
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count < 1) {
      GTEST_SKIP() << "CpCommunicatorTest needs a visible CUDA device, got " << device_count << " (CUDA status "
                   << cudaGetErrorString(device_status) << ")";
    }
    runtime_config_.inter_data_type = DataType::TYPE_FP16;

    context_ = std::make_shared<Context>();
    // CP sizes default to 1, so no sub-communicator is created.
    context_->global.reset(new GlobalContext(/*tensor_parallel_size=*/1, /*attn_data_parallel_size=*/1,
                                             /*max_multi_batch_size=*/1, Singleton<Environment>::GetInstance()));
    context_->device = std::make_shared<DeviceContext>(/*node_device_num=*/1);
#ifdef ENABLE_CUDA
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
#endif
    communicator_ = std::make_unique<CpCommunicator>(runtime_config_, context_);
  }

  RuntimeConfig runtime_config_;
  std::shared_ptr<Context> context_;
  std::unique_ptr<CpCommunicator> communicator_;
};

// With CP disabled the rank-local tensor is already the full one, so both gathers must be a
// no-op that leaves shape and buffer untouched rather than touching a communicator. The reverse
// index is left empty on purpose: the disabled path must return before ever reading it.
TEST_F(CpCommunicatorTest, AllGatherKvIsIdentityWhenCpDisabled) {
  Tensor local(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP16, {2, 4});
  Tensor full(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP16, {8, 4});
  Tensor token_reverse_index;

  EXPECT_TRUE(communicator_->AllGatherKv(local, full, token_reverse_index, local.shape[0]).OK());
  EXPECT_EQ(full.GetPtr<void>(), local.GetPtr<void>());
  EXPECT_EQ(full.shape, local.shape);
}

TEST_F(CpCommunicatorTest, AllGatherHiddenIsIdentityWhenCpDisabled) {
  Tensor local(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP16, {2, 4});
  Tensor full(MemoryLocation::LOCATION_HOST, DataType::TYPE_FP16, {8, 4});

  EXPECT_TRUE(communicator_->AllGatherHidden(local, full, local.shape[0]).OK());
  EXPECT_EQ(full.GetPtr<void>(), local.GetPtr<void>());
  EXPECT_EQ(full.shape, local.shape);
}


#ifdef ENABLE_CUDA
namespace {

// CP ranks that must join the same sub-communicator are separate processes (same reason as
// module_dsv41_mqa_test's harness: a CUDA/NCCL context can only serve one rank per process).
void RunCpTestRanks() {
  // The two CP ranks are separate processes that each call SetDevice(rank), so they need at least two
  // visible devices. On a CI worker that was granted a single GPU (or none) the child dies with
  // "invalid device ordinal" (SIGABRT 134) before any collective, which the parent can only report as
  // a failure. Skip the multi-process case there: with a full card set it still runs, and the
  // single-process cases above already cover the CP-disabled path.
  int device_count = 0;
  const cudaError_t device_status = cudaGetDeviceCount(&device_count);
  if (device_status != cudaSuccess || device_count < 2) {
    GTEST_SKIP() << "This CP case needs 2 visible CUDA devices, got " << device_count << " (CUDA status "
                 << cudaGetErrorString(device_status) << ")";
  }
  const std::array<ncclUniqueId, 1> ids = {GenerateNCCLUniqueID()};
  char uid_path[] = "/tmp/ksana-cp-communicator-XXXXXX";
  const int fd = mkstemp(uid_path);
  ASSERT_GE(fd, 0);
  close(fd);
  {
    std::ofstream file(uid_path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(ids.data()), sizeof(ids));
    ASSERT_TRUE(file.good());
  }
  std::vector<pid_t> children;
  for (int rank = 0; rank < 2; ++rank) {
    const std::string rank_text = std::to_string(rank);
    const pid_t pid = fork();
    if (pid == 0) {
      setenv("KLLM_CP_TEST_RANK", rank_text.c_str(), 1);
      setenv("KLLM_CP_TEST_UIDS", uid_path, 1);
      const std::string filter = std::string("--gtest_filter=CpCommunicatorTest.") +
                                 testing::UnitTest::GetInstance()->current_test_info()->name();
      execl("/proc/self/exe", "cp_communicator_test", filter.c_str(), static_cast<char*>(nullptr));
      _exit(127);
    }
    EXPECT_GT(pid, 0);
    if (pid < 0) break;
    children.push_back(pid);
  }
  // A missed collective must fail the test instead of hanging the suite.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  for (pid_t pid : children) {
    int status = 0;
    pid_t result = 0;
    while ((result = waitpid(pid, &status, WNOHANG)) == 0 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (result == 0) {
      kill(pid, SIGKILL);
      result = waitpid(pid, &status, 0);
      ADD_FAILURE() << "CP rank timed out";
    }
    EXPECT_EQ(result, pid);
    EXPECT_TRUE(WIFEXITED(status)) << "CP rank terminated with status " << status;
    if (WIFEXITED(status)) EXPECT_EQ(WEXITSTATUS(status), 0) << "CP rank failed its own assertions";
  }
  unlink(uid_path);
}

}  // namespace

// The CP gather must move the caller's own element width. PCP's tail boundary reorders the published
// TYPE_INT32 top-k rows (and the hierarchical candidate table) through NcclAllGatherLayer +
// GatherFirstDimLayer while inter_data_type_ is a 2-byte type: gathering with the communication dtype
// ships half of every row and stamps the gathered buffer's dtype, so the reorder then strides by half a
// row and packs the published rows together. Short prompts hid it (their top-k is not truncated yet);
// long ones answered the neighbouring list item. Rank-local INT32 rows must survive both steps exactly.
TEST_F(CpCommunicatorTest, AllGatherKvWithLocalTailKeepsInt32RowsIntact) {
  const char* rank_env = std::getenv("KLLM_CP_TEST_RANK");
  if (rank_env == nullptr) {
    RunCpTestRanks();
    return;
  }
  const int rank = std::stoi(rank_env);
  ASSERT_GE(rank, 0);
  ASSERT_LT(rank, 2);
  SetDevice(rank);
  const char* uid_path = std::getenv("KLLM_CP_TEST_UIDS");
  ASSERT_NE(uid_path, nullptr);
  std::array<ncclUniqueId, 1> ids;
  std::ifstream file(uid_path, std::ios::binary);
  ASSERT_TRUE(file.read(reinterpret_cast<char*>(ids.data()), sizeof(ids)));

  // A 2-byte communication type against 4-byte payloads is what makes the width bug visible.
  RuntimeConfig runtime;
  runtime.inter_data_type = DataType::TYPE_BF16;
  auto context = std::make_shared<Context>();
  context->global.reset(new GlobalContext(/*tensor_parallel_size=*/1, /*attn_data_parallel_size=*/1,
                                          /*max_multi_batch_size=*/1, Singleton<Environment>::GetInstance()));
  // CP sub-communicators are split out of the node communicator, so it has to span attn_tp * cp ranks.
  context->device = std::make_shared<DeviceContext>(/*node_device_num=*/2);
  context->device->ext->InitNcclParam(ids[0], /*attn_tp_size=*/1, /*cp_size=*/2);
  CpCommunicator communicator(runtime, context);

  constexpr size_t kWidth = 512;
  constexpr size_t kMaxRankTokens = 3;  // zigzag: rank0 owns 3 extend rows, rank1 owns 2 (+1 pad)
  constexpr size_t kDecodeRows = 2;
  constexpr size_t kFullPrefill = 5;
  // Reserve() counts inter_data_type_ elements, so an INT32 row of kWidth entries needs twice the width.
  communicator.Reserve(2, kMaxRankTokens, 2 * kWidth);
  ASSERT_FALSE(HasFatalFailure());

  const size_t local_prefill = rank == 0 ? 3 : 2;
  const size_t local_rows = local_prefill + kDecodeRows;
  auto value = [](int row_rank, size_t row, size_t col) {
    return static_cast<int32_t>(1000000 + row_rank * 100000 + row * 1000 + col);
  };
  std::vector<int32_t> local_host(local_rows * kWidth);
  for (size_t row = 0; row < local_rows; ++row) {
    for (size_t col = 0; col < kWidth; ++col) {
      local_host[row * kWidth + col] = value(rank, row, col);
    }
  }
  Tensor local(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {local_rows, kWidth});
  Memcpy(local.GetPtr<void>(), local_host.data(), local_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);

  // Zigzag ownership of the 5 extend rows: rank0 {0, 2, 4}, rank1 {1, 3}. Each global row addresses its
  // owner's block of kMaxRankTokens rows inside the gathered (rank-major) buffer.
  const std::array<std::pair<int, size_t>, kFullPrefill> owners = {{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0, 2}}};
  std::vector<int32_t> reverse_index_host(kFullPrefill);
  for (size_t full_row = 0; full_row < kFullPrefill; ++full_row) {
    reverse_index_host[full_row] =
        static_cast<int32_t>(owners[full_row].first * kMaxRankTokens + owners[full_row].second);
  }
  Tensor token_reverse_index(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {kFullPrefill});
  Memcpy(token_reverse_index.GetPtr<void>(), reverse_index_host.data(), reverse_index_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  Tensor full(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {kFullPrefill + kDecodeRows, kWidth});
  ASSERT_TRUE(
      communicator.AllGatherKvWithLocalTail(local, full, token_reverse_index, kMaxRankTokens, local_prefill).OK());
  // The collective runs on the compute or the communication stream depending on the runtime mode.
  StreamSynchronize(context->device->GetPrimaryComputeStream());
  StreamSynchronize(context->device->GetCommStream());

  EXPECT_EQ(full.dtype, DataType::TYPE_INT32);
  EXPECT_EQ(full.shape, (std::vector<size_t>{kFullPrefill + kDecodeRows, kWidth}));
  std::vector<int32_t> full_host(full.GetElementNumber());
  Memcpy(full_host.data(), full.GetPtr<void>(), full.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
  for (size_t full_row = 0; full_row < kFullPrefill; ++full_row) {
    const auto& owner = owners[full_row];
    for (size_t col = 0; col < kWidth; ++col) {
      ASSERT_EQ(full_host[full_row * kWidth + col], value(owner.first, owner.second, col))
          << "rank " << rank << " full row " << full_row << " col " << col;
    }
  }
  // Capacity boundaries on the same 2-rank communicator (Reserve(2, kMaxRankTokens, 2 * kWidth)):
  // 1) exact byte boundary: max_rank_tokens * width * sizeof(int32_t) == reserved_padded_local_bytes_
  {
    Tensor exact_local(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {kMaxRankTokens, kWidth});
    Tensor exact_out(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {2 * kMaxRankTokens, kWidth});
    EXPECT_TRUE(communicator.AllGatherHidden(exact_local, exact_out, kMaxRankTokens).OK());
  }
  // 2) padded byte overflow: one extra INT32 column exceeds reserved_padded_local_bytes_
  {
    Tensor over_width(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {kMaxRankTokens, kWidth + 1});
    Tensor over_out(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {2 * kMaxRankTokens, kWidth + 1});
    EXPECT_THROW(communicator.AllGatherHidden(over_width, over_out, kMaxRankTokens), std::runtime_error);
  }
  // 3) max_rank_tokens overflow: exceeding reserved_max_tokens_per_rank_ throws
  {
    Tensor ok_local(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {kMaxRankTokens, kWidth});
    Tensor ok_out(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32, {2 * kMaxRankTokens, kWidth});
    EXPECT_THROW(communicator.AllGatherHidden(ok_local, ok_out, kMaxRankTokens + 1), std::runtime_error);
  }

  // The decode rows are replicated: they are copied verbatim behind the full prefill rows.
  for (size_t decode_row = 0; decode_row < kDecodeRows; ++decode_row) {
    for (size_t col = 0; col < kWidth; ++col) {
      ASSERT_EQ(full_host[(kFullPrefill + decode_row) * kWidth + col], value(rank, local_prefill + decode_row, col))
          << "rank " << rank << " decode row " << decode_row << " col " << col;
    }
  }
}
#endif  // ENABLE_CUDA

}  // namespace ksana_llm
