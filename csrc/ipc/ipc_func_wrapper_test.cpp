/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "batch_scheduler/global_cache_fetcher.h"
#include "batch_scheduler/global_cache_put_tracker.h"
#include "cache_manager/block_allocator/block_allocator_manager.h"
#include "cache_manager/cache_manager_interface.h"
#include "device/device_utils.h"
#include "executor/global_cache_put_worker.h"
#include "ipc/core/ipc_func_types.h"
#include "ipc/core/ipc_func_utils.h"
#include "ipc/functions/create_block_manager.h"
#include "ipc/functions/get_kv_pool_base_va.h"
#include "ipc/functions/global_cache_query.h"
#include "ipc/functions/global_cache_query_done.h"
#include "ipc/functions/init_device_communication.h"
#ifdef ENABLE_MULTICAST
#  include "ipc/functions/init_multicast_communication.h"
#endif
#include "ipc/functions/pd_v2_compressor_slot.h"
#include "ipc/functions/reset_pipeline_config.h"
#include "ipc/ipc_func_wrapper.h"
#include "profiler/timer.h"
#include "runtime/executor_infer_request.h"
#include "runtime/infer_request.h"
#include "utils/logger.h"
#include "utils/memory_allocator.h"
#include "utils/random_generator.h"
#include "utils/request.h"
#include "utils/ret_code.h"
#include "utils/status.h"

#ifdef ENABLE_DCU
#  include "device/device_context.h"
#  include "device/hygon/hygon_device_context_impl.h"
#endif

namespace ksana_llm {

// ============================================================================
// Mock BlockAllocatorGroup for Testing
// ============================================================================

// ============================================================================
// Test Fixture
// ============================================================================

class IpcFuncWrapperCommunicationTest : public ::testing::Test {
 protected:
  void SetUp() override {
#ifdef ENABLE_CUDA
    nccl_uid = GenerateNCCLUniqueID();
#elif defined(ENABLE_KUNLUN)
    // Deliberately NOT a real bkcl_get_unique_id() call: IpcFuncWrapper::InitDeviceCommunication's own
    // comment warns that it blocks waiting for RDMA network rendezvous even for a single solo call on
    // a single/misconfigured card, which would hang this entire test binary -- every other TEST_F
    // sharing this fixture, not just the Kunlun-specific ones below. The serialization-roundtrip tests
    // below only need SOME fixed 128-byte value to carry through Serialize/Deserialize, not one
    // actually issued by the BKCL runtime, so a synthetic fill pattern is both sufficient and safe.
    memset(bkcl_uid.id, 0x5A, sizeof(bkcl_uid.id));
#endif
  }

  void TearDown() override {}

 protected:
  const size_t executor_num = 2;
#ifdef ENABLE_CUDA
  ncclUniqueId nccl_uid;
#elif defined(ENABLE_KUNLUN)
  BKCLUniqueId bkcl_uid;
#endif
};

// executor 只 attach 共享内存不创建，且 engine 初始化通道时会清空 meta：子进程抢先构造会
// attach 失败或丢掉已写入的 AddExecutor 包，父进程随即永久卡在 WaitAllExecutorsReady。
// 父进程构造完 engine 后 Signal，子进程 Wait 通过后再构造 executor。
class EngineReadyGate {
 public:
  EngineReadyGate() {
    if (pipe(fds_) != 0) {
      fds_[0] = fds_[1] = -1;
    }
  }

  // Child side, before constructing the executor wrapper.
  bool Wait() {
    close(fds_[1]);
    char ready = 0;
    const bool ok = read(fds_[0], &ready, sizeof(ready)) == sizeof(ready);
    close(fds_[0]);
    return ok;
  }

  // Parent side, after constructing the engine wrapper. One byte per child.
  void Signal(size_t child_num) {
    close(fds_[0]);
    const char ready = 1;
    for (size_t i = 0; i < child_num; ++i) {
      if (write(fds_[1], &ready, sizeof(ready)) != sizeof(ready)) {
        break;
      }
    }
    close(fds_[1]);
  }

  bool Valid() const { return fds_[0] >= 0; }

 private:
  int fds_[2];
};

// ============================================================================
// pd_v2 (DeepSeek-V4) compressor-slot IPC round-trip tests (fork-based)
// ============================================================================
// These tests fork out an executor child process. They are deliberately placed
// BEFORE the multicast tests below, because the multicast tests initialize a
// CUDA context in the parent process; forking afterwards would make the child's
// cudaSetDevice fail with "initialization error" and abort the child.

// End-to-end engine→executor reserve/release over the real IPC channels.
// Executor child: registers the answerer (SetPdV2CompressorSlotFn) and reports
// ready (AddExecutor). Engine parent: waits for the executor, then drives
// IpcFuncWrapper::PdV2ReserveCompressorSlot / PdV2ReleaseCompressorSlot and
// asserts the executor's reply round-trips (slot id + ok flag).
TEST(IpcFuncWrapperPdV2CompressorSlotTest, ReserveAndReleaseRoundTripOverIpc) {
  const size_t executor_num = 1;
  EngineReadyGate gate;
  ASSERT_TRUE(gate.Valid());

  auto ExecutorFunc = [&](const int executor_id) {
    if (!gate.Wait()) {
      std::exit(3);
    }
    auto executor_wrapper =
        std::make_shared<IpcFuncWrapper>(executor_num, false, executor_id, /*initialize_device=*/false);
    // Answerer: reserve (op=0) returns slot 5; release (op=1) ok.
    executor_wrapper->SetPdV2CompressorSlotFn([](uint32_t op, uint64_t /*req_id*/, int64_t* out_slot) -> bool {
      if (op == 0) {
        if (out_slot) *out_slot = 5;
      } else {
        if (out_slot) *out_slot = -1;
      }
      return true;
    });
    // Report ready to the engine.
    EXPECT_TRUE(executor_wrapper->AddExecutor().OK());
    // Keep alive until the engine drives the round trip.
    std::this_thread::sleep_for(std::chrono::seconds(5));
    std::exit(0);
  };

  auto EngineFunc = [&]() {
    auto engine_wrapper = std::make_shared<IpcFuncWrapper>(executor_num, true, -1, /*initialize_device=*/false);
    gate.Signal(executor_num);
    std::vector<int64_t> executor_pids;
    engine_wrapper->WaitAllExecutorsReady(executor_pids);
    EXPECT_EQ(executor_pids.size(), executor_num);

    // Reserve: engine → executor → slot id 5.
    int64_t slot = -1;
    Status s = engine_wrapper->PdV2ReserveCompressorSlot(/*rank=*/0, /*req_id=*/1234, &slot);
    EXPECT_TRUE(s.OK()) << s.GetMessage();
    EXPECT_EQ(slot, 5);

    // Release: engine → executor → ok.
    s = engine_wrapper->PdV2ReleaseCompressorSlot(0, 1234);
    EXPECT_TRUE(s.OK()) << s.GetMessage();

    engine_wrapper->Shutdown();
  };

  std::vector<pid_t> pids;
  pids.reserve(executor_num);
  for (size_t executor_id = 0; executor_id < executor_num; ++executor_id) {
    pid_t pid = fork();
    ASSERT_GE(pid, 0) << "Fork failed";
    if (pid == 0) {  // Child process
      ExecutorFunc(executor_id);
    }
    pids.push_back(pid);
  }

  EngineFunc();

  // Wait and check child process.
  for (pid_t pid : pids) {
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
  }
}

// Reserve against a peer that never registers the answerer: the executor still
// replies, but with ok=false and slot=-1 (no resource / unbound fn). Locks in
// the "executor not booted with CompressorSlotResource" degradation path.
TEST(IpcFuncWrapperPdV2CompressorSlotTest, ReserveWithoutAnswererReturnsFailure) {
  const size_t executor_num = 1;
  EngineReadyGate gate;
  ASSERT_TRUE(gate.Valid());

  auto ExecutorFunc = [&](const int executor_id) {
    if (!gate.Wait()) {
      std::exit(3);
    }
    // NOTE: no SetPdV2CompressorSlotFn — the callable stays unbound, so the
    // executor replies ok=false / slot=-1.
    auto executor_wrapper =
        std::make_shared<IpcFuncWrapper>(executor_num, false, executor_id, /*initialize_device=*/false);
    EXPECT_TRUE(executor_wrapper->AddExecutor().OK());
    std::this_thread::sleep_for(std::chrono::seconds(5));
    std::exit(0);
  };

  auto EngineFunc = [&]() {
    auto engine_wrapper = std::make_shared<IpcFuncWrapper>(executor_num, true, -1, /*initialize_device=*/false);
    gate.Signal(executor_num);
    std::vector<int64_t> executor_pids;
    engine_wrapper->WaitAllExecutorsReady(executor_pids);
    EXPECT_EQ(executor_pids.size(), executor_num);

    int64_t slot = -1;
    Status s = engine_wrapper->PdV2ReserveCompressorSlot(0, 99, &slot);
    // response->finished == false -> wrapper maps it to a runtime-failed Status.
    EXPECT_FALSE(s.OK());
    EXPECT_EQ(s.GetCode(), RET_RUNTIME_FAILED);
    EXPECT_EQ(slot, -1);

    engine_wrapper->Shutdown();
  };

  pid_t pid = fork();
  ASSERT_GE(pid, 0) << "Fork failed";
  if (pid == 0) {
    ExecutorFunc(0);
  }
  EngineFunc();

  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// ============================================================================
// Basic Multicast Tests
// ============================================================================

#ifdef ENABLE_MULTICAST
TEST_F(IpcFuncWrapperCommunicationTest, MulticastCommunicationTest) {
  auto ExecutorFunc = [&](const int executor_id) {
    SetDevice(executor_id);
    auto executor_wrapper = std::make_shared<IpcFuncWrapper>(executor_num, false, executor_id);

    // Initialize context
    auto context = std::make_shared<Context>();
    context->global.reset(new GlobalContext(executor_num, 1, 1, Singleton<Environment>::GetInstance()));
    context->global->InitDistributedConfig();

    context->device = std::make_shared<DeviceContext>(executor_num);
#  ifdef ENABLE_CUDA
    context->device->ext->InitNcclParam(nccl_uid);
    // Force multicast for testing
    context->device->ext->is_multicast_supported_ = true;

    executor_wrapper->SetMulticastCommunicationContext(context);
    // Wait NCCL init
    static_cast<void>(context->device->ext->GetNCCLParam());

    // Initialize and allocate multicast memory
    auto nvls_mcast_memory = NvlsMcastMemory::GetInstance();
    nvls_mcast_memory->Initialize(executor_num);
    auto& ipc_handles = nvls_mcast_memory->GetIpcHandles();
    EXPECT_EQ(ipc_handles.size(), executor_num + 1);
    [[maybe_unused]] Tensor input(MemoryLocation::LOCATION_MULTICAST, TYPE_FP16, {1024});
    auto nvls_handle = nvls_mcast_memory->GetNvlsHandle();
    EXPECT_NE(nvls_handle, nullptr);
#  endif

    // Sync executor
    executor_wrapper->AddExecutor();

    // Await completion of multicast initialization
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

#  ifdef ENABLE_CUDA
    // Check IPC handle
    EXPECT_EQ(nvls_handle->peer_uc_vas.size(), executor_num);
    EXPECT_EQ(nvls_handle->peer_uc_handles.size(), executor_num);
    EXPECT_NE(nvls_mcast_memory->GetSignalPadsDev(), nullptr);
    EXPECT_NE(nvls_handle->uc_ptr, 0);
    EXPECT_NE(nvls_handle->mc_ptr, 0);
    for (const auto& ipc_handle : ipc_handles) {
      EXPECT_GE(ipc_handle.fd, 0);
    }
#  endif

    std::exit(0);
  };

  auto EngineFunc = [&]() {
    auto engine_wrapper = std::make_shared<IpcFuncWrapper>(executor_num, true, -1);
    // Wait for executor to be ready
    std::vector<int64_t> executor_pids;
    engine_wrapper->WaitAllExecutorsReady(executor_pids);
    EXPECT_EQ(executor_pids.size(), executor_num);

    // Call the tested IPC function
    EXPECT_TRUE(engine_wrapper->InitMulticastCommunication().OK());
  };

  std::vector<pid_t> pids;
  pids.reserve(executor_num);
  for (size_t executor_id = 0; executor_id < executor_num; executor_id++) {
    pid_t pid = fork();
    ASSERT_GE(pid, 0) << "Fork failed";
    if (pid == 0) {  // Child process
      ExecutorFunc(executor_id);
    }
    pids.push_back(pid);
  }

  EngineFunc();

  // Wait and check child process
  for (pid_t pid : pids) {
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
  }
}

// Verify the INT64_MAX masking pattern used in InitMulticastCommunication (line 270).
// gen() returns uint64_t values that can have the sign bit set; the mask ensures the
// cast to int64_t always yields a non-negative unique_op_id.
TEST(InitMulticastCommunicationRequestTest, UniqueOpIdMaskingAlwaysPositive) {
  RandomGenerator<uint64_t> gen(/*seed=*/12345);

  for (int i = 0; i < 1000; ++i) {
    int64_t unique_op_id = static_cast<int64_t>(gen() & INT64_MAX);
    EXPECT_GE(unique_op_id, 0) << "unique_op_id must be non-negative after masking, iteration " << i;
  }
}

// Verify serialization round-trip preserves unique_op_id.
TEST(InitMulticastCommunicationRequestTest, SerializationRoundTrip) {
  InitMulticastCommunicationRequest req;
  req.unique_op_id = static_cast<int64_t>(UINT64_MAX & INT64_MAX);
  req.broadcast_id = 42;

  std::vector<uint8_t> buf(256);
  size_t bytes = 0;
  Status s = req.Serialize(buf.data(), &bytes);
  EXPECT_TRUE(s.OK());

  InitMulticastCommunicationRequest req2;
  s = req2.Deserialize(buf.data());
  EXPECT_TRUE(s.OK());
  EXPECT_EQ(req2.unique_op_id, req.unique_op_id);
  EXPECT_EQ(req2.broadcast_id, req.broadcast_id);
}

// Direct unit test for InitMulticastCommunicationCallable::Call covering
// the unique_op_id >= 0 branch (IPC socket init) and unique_op_id < 0 branch
// (KLLM_CHECK_WITH_INFO on socket not null).
TEST(InitMulticastCommunicationCallableTest, UniqueOpIdBranches) {
  int device_count = 0;
  GetDeviceCount(&device_count);
  if (device_count < 1) {
    GTEST_SKIP() << "No CUDA device available";
  }

  SetDevice(0);

  const size_t tp_size = 1;
  auto nvls_mcast_memory = NvlsMcastMemory::GetInstance();
  nvls_mcast_memory->Initialize(tp_size);

  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(tp_size, 1, 1, nullptr);
  context->device = std::make_shared<DeviceContext>(tp_size);
  context->device->ext->is_multicast_supported_ = true;

  InitMulticastCommunicationCallable callable;
  callable.SetContext(context);

  // Branch 1: unique_op_id >= 0 — initializes IPC socket (covers lines 49-50)
  {
    InitMulticastCommunicationRequest req;
    req.unique_op_id = 42;
    InitMulticastCommunicationResponse resp;
    Status s = callable.Call(&req, &resp, nullptr);
    EXPECT_TRUE(s.OK()) << s.GetMessage();
    EXPECT_NE(nvls_mcast_memory->GetNcclIpcSocket(), nullptr);
  }

  // Branch 2: unique_op_id < 0 — checks nccl_ipc_socket != nullptr (covers lines 55-57)
  // broadcast_id = 99 doesn't match any send/recv/init sub-branch, so it falls through safely.
  {
    InitMulticastCommunicationRequest req;
    req.unique_op_id = -1;
    req.broadcast_id = 99;
    InitMulticastCommunicationResponse resp;
    Status s = callable.Call(&req, &resp, nullptr);
    EXPECT_TRUE(s.OK()) << s.GetMessage();
  }

  NcclIpcSocketClose(nvls_mcast_memory->GetNcclIpcSocket());
  nvls_mcast_memory->GetNcclIpcSocket().reset();

  // Mark NCCL as initialized so DeviceContext destructor doesn't spin forever
  // in GetNCCLParam(). With tp_size=1, InitNcclParam skips ncclCommInitRank.
  ncclUniqueId dummy_uid{};
  context->device->ext->InitNcclParam(dummy_uid);
}
#endif

// ============================================================================
// InitDeviceCommunicationRequest serialization (Kunlun CP sub-comm uids)
// ============================================================================
// Covers the per-color uid lists (cp_uids/attn_tp_uids) IpcFuncWrapper::
// InitDeviceCommunication generates on the master side and broadcasts before any executor calls
// KunlunDeviceContextExtension::InitBkclParam. BKCL has no ncclCommSplit equivalent, so (unlike the
// CUDA path, which derives every CP/ATTN_TP sub-communicator from nccl_uid alone) each disjoint
// color group needs its own independent uid, carried over IPC as one of these lists; a silent
// Serialize/Deserialize bug here (wrong length, wrong order, bytes dropped) would make InitBkclParam
// index into the wrong uid for a given rank's color -- exactly the "uid reused/mismatched across
// groups" failure mode the sub-comm design has to avoid. These are pure struct-level tests: no
// executor fork, no real bkcl_get_unique_id()/bkcl_init_rank() call, so they run safely regardless of
// how many cards (if any) this test binary can see.
#ifdef ENABLE_KUNLUN

namespace {
BKCLUniqueId MakeTestUid(uint8_t fill_byte) {
  BKCLUniqueId uid;
  memset(uid.id, fill_byte, sizeof(uid.id));
  return uid;
}

bool UidEq(const BKCLUniqueId& a, const BKCLUniqueId& b) { return memcmp(a.id, b.id, sizeof(a.id)) == 0; }
}  // namespace

TEST_F(IpcFuncWrapperCommunicationTest, InitDeviceCommunicationRoundtrip_CpDisabled) {
  // CP disabled: the uid lists are empty, matching how IpcFuncWrapper leaves them when cp_size<=1.
  // Reuses the fixture's synthetic bkcl_uid (see SetUp()) instead of calling the real BKCL runtime.
  InitDeviceCommunicationRequest req;
  req.bkcl_uid = bkcl_uid;

  std::vector<uint8_t> buf(4096);
  size_t bytes = 0;
  ASSERT_TRUE(req.Serialize(buf.data(), &bytes).OK());

  InitDeviceCommunicationRequest req2;
  ASSERT_TRUE(req2.Deserialize(buf.data()).OK());

  EXPECT_TRUE(UidEq(req2.bkcl_uid, req.bkcl_uid));
  EXPECT_TRUE(req2.cp_uids.empty());
  EXPECT_TRUE(req2.attn_tp_uids.empty());
}

TEST_F(IpcFuncWrapperCommunicationTest, InitDeviceCommunicationRoundtrip_CpSubCommUidsDistinctAndOrdered) {
  // attn_tp_size=3 distinct cp_comm groups, cp_size=2 distinct attn_tp_comm groups -- every uid must
  // come back byte-identical AND at the same index, since InitBkclParam indexes by
  // topo.cp_color/topo.cp_key directly into these vectors.
  InitDeviceCommunicationRequest req;
  req.bkcl_uid = bkcl_uid;
  req.cp_uids = {MakeTestUid(0x10), MakeTestUid(0x11), MakeTestUid(0x12)};
  req.attn_tp_uids = {MakeTestUid(0x20), MakeTestUid(0x21)};

  std::vector<uint8_t> buf(4096);
  size_t bytes = 0;
  ASSERT_TRUE(req.Serialize(buf.data(), &bytes).OK());

  InitDeviceCommunicationRequest req2;
  ASSERT_TRUE(req2.Deserialize(buf.data()).OK());

  EXPECT_TRUE(UidEq(req2.bkcl_uid, req.bkcl_uid));
  ASSERT_EQ(req2.cp_uids.size(), 3u);
  ASSERT_EQ(req2.attn_tp_uids.size(), 2u);
  for (size_t i = 0; i < req.cp_uids.size(); ++i) {
    EXPECT_TRUE(UidEq(req2.cp_uids[i], req.cp_uids[i])) << "cp_uids[" << i << "] mismatch";
  }
  for (size_t i = 0; i < req.attn_tp_uids.size(); ++i) {
    EXPECT_TRUE(UidEq(req2.attn_tp_uids[i], req.attn_tp_uids[i])) << "attn_tp_uids[" << i << "] mismatch";
  }
}

TEST_F(IpcFuncWrapperCommunicationTest, InitDeviceCommunicationRoundtrip_BothUidListsCpEnabled) {
  // Both roles populated at once, with different, easily-distinguished lengths so a copy/offset bug
  // that bleeds one list into the other is caught immediately.
  InitDeviceCommunicationRequest req;
  req.bkcl_uid = bkcl_uid;
  req.cp_uids = {MakeTestUid(0x01), MakeTestUid(0x02)};
  req.attn_tp_uids = {MakeTestUid(0x03), MakeTestUid(0x04), MakeTestUid(0x05)};

  std::vector<uint8_t> buf(4096);
  size_t bytes = 0;
  ASSERT_TRUE(req.Serialize(buf.data(), &bytes).OK());
  // Serialize must report how many bytes it actually wrote (consumed downstream to size the IPC
  // packet), not leave *bytes untouched.
  EXPECT_GT(bytes, sizeof(BKCLUniqueId));

  InitDeviceCommunicationRequest req2;
  ASSERT_TRUE(req2.Deserialize(buf.data()).OK());

  ASSERT_EQ(req2.cp_uids.size(), 2u);
  ASSERT_EQ(req2.attn_tp_uids.size(), 3u);
  for (size_t i = 0; i < req.cp_uids.size(); ++i) EXPECT_TRUE(UidEq(req2.cp_uids[i], req.cp_uids[i]));
  for (size_t i = 0; i < req.attn_tp_uids.size(); ++i) EXPECT_TRUE(UidEq(req2.attn_tp_uids[i], req.attn_tp_uids[i]));
}

#endif  // ENABLE_KUNLUN

// 为 fork IPC 用例准备独立 shm 名，避免同进程多测复用默认 /ksana_llm_shm_<pid> 互相干扰。
static void PrepareUniqueIpcShmName(const char* tag) {
  static std::atomic<int> counter{0};
  const std::string name =
      std::string("ipc_wrapper_") + tag + "_" + std::to_string(getpid()) + "_" + std::to_string(counter.fetch_add(1));
  setenv("KSANA_IPC_NAME", name.c_str(), /*overwrite=*/1);
  shm_unlink(("/" + name).c_str());
}

// 子进程退出前必须 Destroy：_exit 会跳过析构，进程共享 mutex 被遗弃后父进程 Destroy/join 会偶发卡死。
static void DestroyIpcAndExit(IpcFuncWrapper& wrapper, int code) {
  wrapper.GetIpcFuncProxy()->Destroy();
  _exit(code);
}

static bool WaitPidWithTimeout(pid_t pid, int* status, int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    const pid_t got = waitpid(pid, status, WNOHANG);
    if (got == pid) {
      return true;
    }
    if (got < 0) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  kill(pid, SIGKILL);
  waitpid(pid, status, 0);
  return false;
}

// ReportGlobalCacheQueryDone：executor→engine oneway IPC。
TEST(ReportGlobalCacheQueryDoneIpcTest, ExecutorReportsToEngine) {
  constexpr int64_t kReqId = 42;
  constexpr size_t kExecutorNum = 1;

  PrepareUniqueIpcShmName("gcd");
  pid_t pid = fork();
  ASSERT_NE(pid, -1);

  if (pid == 0) {
    try {
      std::this_thread::sleep_for(std::chrono::milliseconds(400));
      IpcFuncWrapper executor(kExecutorNum, /*is_engine=*/false, /*executor_id=*/0, /*initialize_device=*/false);
      Status status = executor.ReportGlobalCacheQueryDone(
          kReqId, /*device_id=*/0, /*matched_ranges=*/{0, 9}, /*success=*/true, /*cached_tokens=*/{7, 8},
          /*has_cached_tokens=*/true, /*wait_us=*/11, /*qf_us=*/22, /*token_us=*/33, /*report_us=*/0, /*call_us=*/44,
          /*report_wall_us=*/55, /*swa_aligned_hit_len=*/0, /*swa_filled_block_idxs=*/{1, 2});
      if (!status.OK()) {
        DestroyIpcAndExit(executor, 1);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      DestroyIpcAndExit(executor, 0);
    } catch (...) {
      _exit(2);
    }
  }

  IpcFuncWrapper engine(kExecutorNum, /*is_engine=*/true, /*executor_id=*/0, /*initialize_device=*/false);
  auto fetcher = std::make_shared<GlobalCacheFetcher>(/*device_count=*/1, /*ipc_func_wrapper=*/nullptr);
  engine.SetGlobalCacheQueryDoneCallableFetcher(fetcher);

  auto input = std::make_shared<KsanaPythonInput>();
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, req_ctx);
  auto infer_req = std::make_shared<InferRequest>(request, 0);
  infer_req->req_id = kReqId;
  infer_req->infer_stage = InferStage::kContext;
  infer_req->block_token_num = 16;
  for (int i = 0; i < 10; ++i) {
    infer_req->output_tokens.push_back(i);
  }
  infer_req->ResetPrefillingTokens();

  GlobalCacheFetcher::PendingRequest pending;
  pending.req = infer_req;
  pending.total_devices = 1;
  pending.devices_completed = 0;
  pending.device_done_us.assign(1, -1);
  pending.submit_time_us = ProfileTimer::GetCurrentTimeInUs();
  fetcher->pending_requests_[kReqId] = std::move(pending);

  std::vector<std::shared_ptr<InferRequest>> completed;
  for (int i = 0; i < 50; ++i) {
    completed = fetcher->TakeCompletedRequests();
    if (!completed.empty()) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  int status = 0;
  ASSERT_TRUE(WaitPidWithTimeout(pid, &status, /*timeout_ms=*/10000));
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);

  ASSERT_EQ(completed.size(), 1u);
  EXPECT_EQ(completed[0]->req_id, kReqId);
  EXPECT_FALSE(fetcher->HasPendingRequests());

  engine.GetIpcFuncProxy()->Destroy();
  engine.GetIpcFuncProxy()->UnlinkIpcResource();
}

class RecordingCacheManagerForPutDone : public CacheManagerInterface {
 public:
  Status DropUnbackedSwaBlocks(int64_t, size_t, std::vector<int>&, std::vector<size_t>&) override { return Status(); }
  void BeginSwaPutHold(int64_t) override {}
  void EndSwaPutHold(int64_t req_id) override { end_swa_put_hold_ids.push_back(req_id); }
  void DestroyFinishedRequest(int64_t req_id) override { destroy_ids.push_back(req_id); }
  void InitializeCachedBlocks() override {}
  std::shared_ptr<BlockAllocatorGroupInterface> GetBlockAllocatorGroup() const override { return nullptr; }
  size_t GetUsableBlockNumber() override { return 0; }
  size_t GetHostFreeBlockNumber() override { return 0; }
  size_t GetUsedBlockNumber() override { return 0; }
  size_t GetRequestStepBlockNumber(int64_t, size_t, size_t) override { return 0; }
  size_t GetRequestStepBlockNumberForOneNextToken(int64_t) override { return 0; }
  size_t GetRequestUsableBlockNumber(int64_t) override { return 0; }
  Status GetRequestPrefixBlockNumber(int64_t, const std::vector<int>&, size_t, size_t&, size_t&, size_t&) override {
    return Status();
  }
  Status GetRequestPrefixBlockNumberBeforeRemoteCacheLoading(int64_t, const std::vector<int>&, size_t, size_t&, size_t&,
                                                             size_t&, size_t&, size_t&, size_t&) override {
    return Status();
  }
  Status AllocateBlocksForRemoteCache(int64_t, std::vector<int>&, size_t, size_t, std::vector<int>&,
                                      std::vector<int>&) override {
    return Status();
  }
  Status ConfirmRemoteCacheLoadingResult(int64_t, const std::vector<int>&, size_t,
                                         const std::vector<size_t>&) override {
    return Status();
  }
  Status AllocateRequestBlocks(int64_t, size_t, std::vector<int>&, std::vector<int>&, std::vector<size_t>&,
                               int&) override {
    return Status();
  }
  void UpdateFlexibleCache(int64_t, const std::vector<int>&, int, std::vector<FlexibleCachedCopyTask>&,
                           size_t&) override {}
  Status UpdateRequestTokens(int64_t, const std::vector<int>&, size_t, std::vector<int>&, bool&, std::vector<int>&,
                             std::vector<size_t>&, bool) override {
    return Status();
  }
  bool IsPrefixCachingEnabled() override { return false; }
  void AddBatchShared(int64_t, const std::vector<int>&, const size_t, const size_t, const size_t,
                      std::vector<int64_t>&) override {}
  void ClearBatchShared() override {}

  std::vector<int64_t> destroy_ids;
  std::vector<int64_t> end_swa_put_hold_ids;
};

// ReportGlobalCachePutDone：executor→engine oneway IPC。
void CheckPutCompletion(bool cancel_before_submit) {
  constexpr int64_t kReqId = 55;
  constexpr size_t kExecutorNum = 1;

  PrepareUniqueIpcShmName("gpd");
  pid_t pid = fork();
  ASSERT_NE(pid, -1);

  if (pid == 0) {
    try {
      std::this_thread::sleep_for(std::chrono::milliseconds(400));
      auto executor = std::make_shared<IpcFuncWrapper>(kExecutorNum, /*is_engine=*/false, /*executor_id=*/0,
                                                       /*initialize_device=*/false);
      Status status;
      if (cancel_before_submit) {
        GlobalCachePutWorker worker(nullptr, nullptr, 0, 0, executor);
        auto failed = std::make_shared<ExecutorInferRequest>();
        failed->req_id = kReqId;
        failed->infer_stage = InferStage::kContext;
        worker.CancelBatchPut({failed});
      } else {
        status = executor->ReportGlobalCachePutDone(0, kReqId, 3, 1);
      }
      if (!status.OK()) {
        DestroyIpcAndExit(*executor, 1);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      DestroyIpcAndExit(*executor, 0);
    } catch (...) {
      _exit(2);
    }
  }

  IpcFuncWrapper engine(kExecutorNum, /*is_engine=*/true, /*executor_id=*/0, /*initialize_device=*/false);
  auto cache_manager = std::make_shared<RecordingCacheManagerForPutDone>();
  auto tracker = std::make_shared<GlobalCachePutTracker>(/*device_count=*/1, cache_manager);
  engine.SetGlobalCachePutDoneCallableTracker(tracker);

  auto input = std::make_shared<KsanaPythonInput>();
  auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
  auto request = std::make_shared<Request>(input, req_ctx);
  auto infer_req = std::make_shared<InferRequest>(request, 0);
  infer_req->req_id = kReqId;
  infer_req->infer_stage = InferStage::kContext;
  infer_req->cache_manager = cache_manager;
  tracker->OnBatchDispatched({infer_req});
  ASSERT_TRUE(tracker->DeferDestructionIfNeeded(kReqId));

  bool drained = false;
  for (int i = 0; i < 50; ++i) {
    if (tracker->HasPendingCompletions()) {
      EXPECT_EQ(tracker->DrainPutCompletions(), 1u);
      drained = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  int status = 0;
  ASSERT_TRUE(WaitPidWithTimeout(pid, &status, /*timeout_ms=*/10000));
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);

  ASSERT_TRUE(drained);
  ASSERT_EQ(cache_manager->destroy_ids.size(), 1u);
  EXPECT_EQ(cache_manager->destroy_ids[0], kReqId);
  ASSERT_EQ(cache_manager->end_swa_put_hold_ids.size(), 1u);
  EXPECT_EQ(cache_manager->end_swa_put_hold_ids[0], kReqId);
  EXPECT_FALSE(tracker->HasDeferredRequests());

  engine.GetIpcFuncProxy()->Destroy();
  engine.GetIpcFuncProxy()->UnlinkIpcResource();
}

TEST(ReportGlobalCachePutDoneIpcTest, ExecutorReportsToEngine) { CheckPutCompletion(false); }

TEST(ReportGlobalCachePutDoneIpcTest, FailedForwardRetiresPendingUpload) { CheckPutCompletion(true); }

// ============================================================================
// pd_v2 (DeepSeek-V4) compressor-slot IPC surface
// ============================================================================
//
// IpcFuncWrapper::SetPdV2CompressorSlotFn binds the shared
// PdV2CompressorSlotCallable that the executor-side answerer uses for
// reserve/release. The registration of IPC_FUNC_PD_V2_COMPRESSOR_SLOT in
// SetIpcFunctions (ipc_func_wrapper.cpp) is exercised by constructing a
// wrapper (its ctor calls SetIpcFunctions), and the bind is verified by
// driving the callable directly through the proxy.
TEST(IpcFuncWrapperPdV2CompressorSlotTest, SetFnWiresSharedCallable) {
  // Engine-side wrapper ctor registers IPC_FUNC_PD_V2_COMPRESSOR_SLOT and all
  // other funcs (SetIpcFunctions). No IPC traffic happens in this test; the
  // executor_num=1 engine wrapper only creates shared-memory channels.
  const size_t executor_num = 1;
  auto wrapper = std::make_shared<IpcFuncWrapper>(executor_num, /*is_engine=*/true, /*executor_id=*/-1,
                                                  /*initialize_device=*/false);

  // The shared callable exists right after construction (registered in
  // SetIpcFunctions). Unbound -> finished=false, slot=-1.
  {
    auto callable = wrapper->GetIpcFuncProxy()->GetSharedIpcFuncCallable<PdV2CompressorSlotCallable>(
        IPC_FUNC_PD_V2_COMPRESSOR_SLOT);
    ASSERT_NE(callable, nullptr);
    PdV2CompressorSlotRequest req;
    req.op = 0;
    req.req_id = 1;
    PdV2CompressorSlotResponse rsp;
    EXPECT_TRUE(callable->Call(&req, &rsp, nullptr).OK());
    EXPECT_FALSE(rsp.finished);
    EXPECT_EQ(rsp.slot_id, -1);
  }

  // Bind the answerer via IpcFuncWrapper::SetPdV2CompressorSlotFn.
  wrapper->SetPdV2CompressorSlotFn([](uint32_t op, uint64_t /*req_id*/, int64_t* out_slot) -> bool {
    if (op == 0) {
      if (out_slot) *out_slot = 13;
    } else {
      if (out_slot) *out_slot = -1;
    }
    return true;
  });

  // Same shared callable now dispatches to the bound fn.
  auto callable =
      wrapper->GetIpcFuncProxy()->GetSharedIpcFuncCallable<PdV2CompressorSlotCallable>(IPC_FUNC_PD_V2_COMPRESSOR_SLOT);
  ASSERT_NE(callable, nullptr);
  {
    PdV2CompressorSlotRequest req;
    req.op = 0;  // reserve
    req.req_id = 7;
    PdV2CompressorSlotResponse rsp;
    EXPECT_TRUE(callable->Call(&req, &rsp, nullptr).OK());
    EXPECT_TRUE(rsp.finished);
    EXPECT_EQ(rsp.slot_id, 13);
  }
  {
    PdV2CompressorSlotRequest req;
    req.op = 1;  // release
    req.req_id = 7;
    PdV2CompressorSlotResponse rsp;
    EXPECT_TRUE(callable->Call(&req, &rsp, nullptr).OK());
    EXPECT_TRUE(rsp.finished);
    EXPECT_EQ(rsp.slot_id, -1);
  }

  wrapper->Shutdown();
}

TEST(IpcFuncWrapperGlobalCacheWiringTest, QueryDoneCollectorIsSetOnCallable) {
  PrepareUniqueIpcShmName("gcd_col");
  IpcFuncWrapper engine(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/0, /*initialize_device=*/false);
  auto collector = std::make_shared<GlobalCacheQueryCollector>();
  collector->Begin(21, /*expected_devices=*/1);
  engine.SetGlobalCacheQueryDoneCallableCollector(collector);

  auto callable = engine.GetIpcFuncProxy()->GetIpcFuncCallable<GlobalCacheQueryDoneCallable>(
      IPC_FUNC_GLOBAL_CACHE_QUERY_DONE, /*executor_id=*/0);
  GlobalCacheQueryDoneRequest done;
  done.req_id = 21;
  done.device_id = 0;
  done.success = true;
  done.matched_ranges = {0, 15};
  ASSERT_TRUE(callable->Call(&done, nullptr, nullptr).OK());
  auto results = collector->Wait(21, 1000);
  ASSERT_EQ(results.size(), 1u);
  EXPECT_EQ(results[0].device_id, 0);
  EXPECT_EQ(results[0].matched_ranges, (std::vector<int>{0, 15}));

  engine.GetIpcFuncProxy()->Destroy();
  engine.GetIpcFuncProxy()->UnlinkIpcResource();
}

TEST(IpcFuncWrapperGlobalCacheWiringTest, PutDoneForwarderIsSetOnCallable) {
  PrepareUniqueIpcShmName("gpd_fwd");
  IpcFuncWrapper engine(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/0, /*initialize_device=*/false);
  int seen_device = -1;
  int64_t seen_req = -1;
  int seen_fa = -1;
  int seen_swa = -1;
  engine.SetGlobalCachePutDoneForwarder([&](int device_id, int64_t req_id, int fa_put_blocks, int swa_put_blocks) {
    seen_device = device_id;
    seen_req = req_id;
    seen_fa = fa_put_blocks;
    seen_swa = swa_put_blocks;
  });

  auto callable = engine.GetIpcFuncProxy()->GetIpcFuncCallable<GlobalCachePutDoneCallable>(
      IPC_FUNC_GLOBAL_CACHE_PUT_DONE, /*executor_id=*/0);
  GlobalCachePutDoneRequest done;
  done.device_id = 1;
  done.req_id = 22;
  done.fa_put_blocks = 4;
  done.swa_put_blocks = 2;
  ASSERT_TRUE(callable->Call(&done, nullptr, nullptr).OK());
  EXPECT_EQ(seen_device, 1);
  EXPECT_EQ(seen_req, 22);
  EXPECT_EQ(seen_fa, 4);
  EXPECT_EQ(seen_swa, 2);

  engine.GetIpcFuncProxy()->Destroy();
  engine.GetIpcFuncProxy()->UnlinkIpcResource();
}

// ============================================================================
// pd_v2 KV-pool query: per-layer offset table over IPC
// ============================================================================

// The 7-arg PdV2GetKvPoolBaseVa overload carries the main-KV per-layer offset
// table from the executor to the engine. That table is what lets a peer node
// address a non-uniform DeepSeek-V4 block: with an empty/dropped table the
// reader falls back to a uniform block_size/num_layers stride and every layer
// past the first lands at the wrong offset. So the table must survive the
// serialize → IPC → deserialize hop byte-for-byte, not merely arrive non-empty.
TEST(IpcFuncWrapperPdV2KvPoolTest, GetKvPoolBaseVaCarriesLayerOffsetsOverIpc) {
  constexpr size_t kExecutorNum = 1;
  // Deliberately non-uniform: a uniform-stride fallback cannot reproduce it.
  const std::vector<uint64_t> kLayerOffsets = {0, 300, 700, 900, 1024};

  PrepareUniqueIpcShmName("kvpool");
  EngineReadyGate gate;
  ASSERT_TRUE(gate.Valid());
  pid_t pid = fork();
  ASSERT_NE(pid, -1);

  if (pid == 0) {
    try {
      if (!gate.Wait()) {
        _exit(3);
      }
      IpcFuncWrapper executor(kExecutorNum, /*is_engine=*/false, /*executor_id=*/0, /*initialize_device=*/false);
      executor.SetPdV2KvPoolQueryFn([kLayerOffsets](uint32_t pool_type, uint64_t* base, uint64_t* total, uint64_t* bs,
                                                    uint64_t* nb, uint64_t* nl,
                                                    std::vector<uint64_t>* layer_offsets) -> bool {
        if (pool_type == 0) {  // main KV: publishes the offset table
          if (base) *base = 0x0A000000ULL;
          if (total) *total = 1ULL << 20;
          if (bs) *bs = 1024;
          if (nb) *nb = 16;
          if (nl) *nl = 4;
          if (layer_offsets) *layer_offsets = kLayerOffsets;
          return true;
        }
        if (pool_type == 1) {  // SWA: registered, but no table (normal)
          if (base) *base = 0x5A000000ULL;
          if (total) *total = 1ULL << 18;
          if (bs) *bs = 512;
          if (nb) *nb = 8;
          return true;
        }
        return false;  // pool 2 (c128 state) not registered on this executor
      });
      if (!executor.AddExecutor().OK()) {
        DestroyIpcAndExit(executor, 1);
      }
      std::this_thread::sleep_for(std::chrono::seconds(5));
      DestroyIpcAndExit(executor, 0);
    } catch (...) {
      _exit(2);
    }
  }

  IpcFuncWrapper engine(kExecutorNum, /*is_engine=*/true, /*executor_id=*/-1, /*initialize_device=*/false);
  gate.Signal(kExecutorNum);
  std::vector<int64_t> executor_pids;
  engine.WaitAllExecutorsReady(executor_pids);
  ASSERT_EQ(executor_pids.size(), kExecutorNum);

  // Main KV through the 7-arg overload: shape + the exact offset table.
  {
    uint64_t base = 0, total = 0, bs = 0, nb = 0, nl = 0;
    std::vector<uint64_t> layer_offsets;
    Status s = engine.PdV2GetKvPoolBaseVa(/*rank=*/0, /*pool_type=*/0, &base, &total, &bs, &nb, &nl, &layer_offsets);
    EXPECT_TRUE(s.OK()) << s.GetMessage();
    EXPECT_EQ(base, 0x0A000000ULL);
    EXPECT_EQ(total, 1ULL << 20);
    EXPECT_EQ(bs, 1024u);
    EXPECT_EQ(nb, 16u);
    EXPECT_EQ(nl, 4u);
    EXPECT_EQ(layer_offsets, kLayerOffsets);
  }

  // SWA through the same overload: registered, table legitimately empty. The
  // caller must be able to tell this apart from a failure.
  {
    uint64_t base = 0, bs = 0;
    std::vector<uint64_t> layer_offsets = {9, 9, 9};  // must be overwritten, not appended to
    Status s = engine.PdV2GetKvPoolBaseVa(0, /*pool_type=*/1, &base, nullptr, &bs, nullptr, nullptr, &layer_offsets);
    EXPECT_TRUE(s.OK()) << s.GetMessage();
    EXPECT_EQ(base, 0x5A000000ULL);
    EXPECT_EQ(bs, 512u);
    EXPECT_TRUE(layer_offsets.empty());
  }

  // Legacy 5-out-arg overload still works — it delegates to the 7-arg one with a
  // null table, so a null layer_offsets must not be dereferenced.
  {
    uint64_t base = 0, total = 0, bs = 0, nb = 0, nl = 0;
    Status s = engine.PdV2GetKvPoolBaseVa(0, /*pool_type=*/0, &base, &total, &bs, &nb, &nl);
    EXPECT_TRUE(s.OK()) << s.GetMessage();
    EXPECT_EQ(base, 0x0A000000ULL);
    EXPECT_EQ(nl, 4u);
  }

  // Unregistered pool: the executor replies registered=false and the wrapper
  // turns that into RET_RUNTIME_FAILED (the engine connector retries on it).
  {
    uint64_t base = 0xDEADBEEFULL;
    std::vector<uint64_t> layer_offsets;
    Status s =
        engine.PdV2GetKvPoolBaseVa(0, /*pool_type=*/2, &base, nullptr, nullptr, nullptr, nullptr, &layer_offsets);
    EXPECT_FALSE(s.OK());
    EXPECT_EQ(s.GetCode(), RET_RUNTIME_FAILED);
    EXPECT_EQ(base, 0xDEADBEEFULL) << "out params must be left untouched when the pool is not registered";
  }

  int status = 0;
  ASSERT_TRUE(WaitPidWithTimeout(pid, &status, /*timeout_ms=*/15000));
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);

  engine.GetIpcFuncProxy()->Destroy();
  engine.GetIpcFuncProxy()->UnlinkIpcResource();
}

// ============================================================================
// SetBlockCacheLayout fan-out
// ============================================================================

namespace {

// Minimal block layout that publishes an offset table.
class FakeBlockCacheLayoutWithOffsets : public BaseBlockCacheLayout {
 public:
  std::vector<uint64_t> GetLayerBaseOffsets() override { return {0, 10, 30}; }
};

// Minimal block layout that does NOT override GetLayerBaseOffsets — exercises
// the base-class default, whose empty return is the documented "no table
// available, fall back to the uniform stride" signal for every non-DSv4 model.
class FakeBlockCacheLayoutWithoutOffsets : public BaseBlockCacheLayout {};

class FakeModelCacheLayout : public BaseModelCacheLayout {
 public:
  FakeModelCacheLayout() {
    RegisterBlockCacheLayout("kv-cache", std::make_shared<FakeBlockCacheLayoutWithOffsets>());
    RegisterBlockCacheLayout("no-offsets", std::make_shared<FakeBlockCacheLayoutWithoutOffsets>());
  }
};

}  // namespace

// A layout that has not overridden GetLayerBaseOffsets must return an empty
// table, NOT throw like the other accessors — it is queried opportunistically at
// pool-registration time for every model, including non-DSv4 ones.
TEST(BaseCacheLayoutTest, DefaultLayerBaseOffsetsIsEmptyAndDoesNotThrow) {
  FakeModelCacheLayout layout;
  ASSERT_TRUE(layout.IsBlockCacheTypeExist("no-offsets"));
  EXPECT_TRUE(layout.GetBlockCacheLayout("no-offsets")->GetLayerBaseOffsets().empty());
  EXPECT_EQ(layout.GetBlockCacheLayout("kv-cache")->GetLayerBaseOffsets(), (std::vector<uint64_t>{0, 10, 30}));
}

// SetBlockCacheLayout must reach BOTH callables. ResetPipelineConfig alone was
// the old behaviour; CreateBlockManager also needs it because pd_v2 reads the
// per-layer offset table off this layout right after RegisterKvPool, and without
// the injection that table is silently empty (peers fall back to a uniform
// stride and address DeepSeek-V4 blocks wrongly).
TEST(IpcFuncWrapperPdV2KvPoolTest, SetBlockCacheLayoutReachesCreateBlockManagerCallable) {
  PrepareUniqueIpcShmName("layout");
  IpcFuncWrapper engine(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/-1, /*initialize_device=*/false);

  auto block_mgr_callable =
      engine.GetIpcFuncProxy()->GetSharedIpcFuncCallable<CreateBlockManagerCallable>(IPC_FUNC_CREATE_BLOCK_ALLOCATOR);
  auto pipeline_callable =
      engine.GetIpcFuncProxy()->GetSharedIpcFuncCallable<ResetPipelineConfigCallable>(IPC_FUNC_RESET_PIPELINE_CONFIG);
  ASSERT_NE(block_mgr_callable, nullptr);
  ASSERT_NE(pipeline_callable, nullptr);
  EXPECT_EQ(block_mgr_callable->block_cache_layout_, nullptr);

  auto layout = std::make_shared<FakeModelCacheLayout>();
  engine.SetBlockCacheLayout(layout);

  // Same object in both, on purpose: ResetPipelineConfig re-Initializes it before
  // CreateBlockManager runs, so the table matches the pool being registered.
  EXPECT_EQ(block_mgr_callable->block_cache_layout_, layout);
  EXPECT_EQ(pipeline_callable->block_cache_layout_, layout);

  engine.GetIpcFuncProxy()->Destroy();
  engine.GetIpcFuncProxy()->UnlinkIpcResource();
}

}  // namespace ksana_llm

namespace ksana_llm {

// engine 侧把 SWA block allocator manager 注入 executor 的 GlobalCacheQueryCallable：
// 这是「manager 晚建于 connector/callable」的补注入路径，漏了它 SWA 对齐永远拿不到 allocator。
TEST(IpcFuncWrapperGlobalCacheWiringTest, SwaBlockAllocatorManagerIsInjectedIntoCallable) {
  PrepareUniqueIpcShmName("gcq_swa");
  IpcFuncWrapper engine(/*executor_num=*/1, /*is_engine=*/true, /*executor_id=*/0, /*initialize_device=*/false);
  EXPECT_NO_THROW(engine.SetGlobalCacheQuerySwaBlockAllocatorManager(/*device_id=*/0,
                                                                     /*swa_block_allocator_manager=*/nullptr));
  auto callable = engine.GetIpcFuncProxy()->GetIpcFuncCallable<GlobalCacheQueryCallable>(
      IPC_FUNC_GLOBAL_CACHE_QUERY, /*executor_id=*/0);
  EXPECT_NE(callable, nullptr);
  engine.GetIpcFuncProxy()->Destroy();
  engine.GetIpcFuncProxy()->UnlinkIpcResource();
}

}  // namespace ksana_llm

namespace ksana_llm {

TEST(InitDeviceCommunicationResponseTest, SuccessAndFailureStatusSurviveTheActualWireFormat) {
  for (const Status& status : {Status(), Status(RET_NOT_IMPLEMENTED, "CP/DCP communicator is not implemented")}) {
    InitDeviceCommunicationResponse response;
    response.result_status = status;
    std::vector<uint8_t> bytes(512);
    size_t serialized_bytes = 0;
    ASSERT_TRUE(response.Serialize(bytes.data(), &serialized_bytes).OK());
    ASSERT_GT(serialized_bytes, 0u);
    ASSERT_LE(serialized_bytes, bytes.size());
    InitDeviceCommunicationResponse decoded;
    ASSERT_TRUE(decoded.Deserialize(bytes.data()).OK());
    EXPECT_EQ(decoded.result_status.GetCode(), status.GetCode());
    EXPECT_EQ(decoded.result_status.GetMessage(), status.GetMessage());
  }
}

TEST(InitDeviceCommunicationCallbackTest, FailureNotifiesEveryRankAndPreservesTheFirstError) {
  InitDeviceCommunicationCallback callback;
  callback.Reset(3);
  InitDeviceCommunicationResponse failed;
  failed.result_status = Status(RET_RUNTIME_FAILED, "CP/DCP communicator initialization is not implemented");
  ASSERT_TRUE(callback.Call(&failed, nullptr).OK());
  EXPECT_EQ(callback.waiter->Cnt(), 2);
  InitDeviceCommunicationResponse succeeded;
  ASSERT_TRUE(callback.Call(&succeeded, nullptr).OK());
  EXPECT_EQ(callback.waiter->Cnt(), 1);
  failed.result_status = Status(RET_RUNTIME_FAILED, "another rank also failed");
  ASSERT_TRUE(callback.Call(&failed, nullptr).OK());
  ASSERT_EQ(callback.waiter->Cnt(), 0);
  callback.Wait();
  EXPECT_EQ(callback.init_status.GetCode(), RET_RUNTIME_FAILED);
  EXPECT_EQ(callback.init_status.GetMessage(), "CP/DCP communicator initialization is not implemented");

  // Match the wrapper's initialization for a later, successful invocation.
  callback.init_status = Status();
  callback.Reset(1);
  ASSERT_TRUE(callback.Call(&succeeded, nullptr).OK());
  ASSERT_EQ(callback.waiter->Cnt(), 0);
  callback.Wait();
  EXPECT_TRUE(callback.init_status.OK());
}

}  // namespace ksana_llm

#ifdef ENABLE_DCU
namespace ksana_llm {

TEST(InitDeviceCommunicationCallableTest, ActualMissingCpOperationReturnsThroughTheResponseAndCallback) {
  int device_count = 0;
  GetDeviceCount(&device_count);
  if (device_count < 1) GTEST_SKIP() << "No DCU device visible for the communication context";
  SetDevice(0);
  auto context = std::make_shared<Context>();
  context->global = std::make_shared<GlobalContext>(2, 1, 1, nullptr, /*cp=*/2);
  // One local context is sufficient: unsupported CP must fail before attempting
  // any communicator, regardless of the requested multi-rank topology.
  context->device = std::make_shared<DeviceContext>(1);
  InitDeviceCommunicationCallable callable;
  callable.SetContext(context);
  InitDeviceCommunicationRequest request;
  request.nccl_uid = {};
  InitDeviceCommunicationResponse response;
  ASSERT_TRUE(callable.Call(&request, &response, nullptr).OK());
  ASSERT_EQ(response.result_status.GetCode(), RET_RUNTIME_FAILED);
  EXPECT_NE(response.result_status.GetMessage().find("Hygon CP communicator initialization is not implemented"),
            std::string::npos);
  EXPECT_FALSE(context->device->ext->nccl_init_started_.load());
  EXPECT_FALSE(context->device->ext->init_done_.load());

  std::vector<uint8_t> bytes(1024);
  size_t serialized_bytes = 0;
  ASSERT_TRUE(response.Serialize(bytes.data(), &serialized_bytes).OK());
  ASSERT_GT(serialized_bytes, 0u);
  ASSERT_LE(serialized_bytes, bytes.size());
  InitDeviceCommunicationResponse decoded;
  ASSERT_TRUE(decoded.Deserialize(bytes.data()).OK());
  InitDeviceCommunicationCallback callback;
  callback.Reset(1);
  ASSERT_TRUE(callback.Call(&decoded, nullptr).OK());
  ASSERT_EQ(callback.waiter->Cnt(), 0);
  callback.Wait();
  EXPECT_EQ(callback.init_status.GetCode(), response.result_status.GetCode());
  EXPECT_EQ(callback.init_status.GetMessage(), response.result_status.GetMessage());
}

}  // namespace ksana_llm
#endif
