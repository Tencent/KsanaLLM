/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// TokenParallelAllGather 双进程真实 NCCL 对拍测试(Level-2)。
//
// Level-1 单进程伪 TP2 只能覆盖 comm=null 的错误分支(base_moe_layer.cpp
// 43-45)与 SplitMoEInputByToken 的切分语义;AllGather 成功路径(40-42 调用、
// 48-49 回拷、52 截断)需要双 rank 真实 NCCL 通信域,本测试用 fork + pipe
// 起两个子进程各占一张 GPU 完成对拍:
//
//   parent:只 fork + wait,不碰任何 CUDA API(参考 nccl_data_channel_test /
//           deepep_wrapper_test 的模式,避免 fork 继承无效 CUDA context)。
//   child rank r:继承可见 GPU 集,cudaSetDevice(可见序号=rank)(DeviceContext
//           构造的 P2P 遍历要求两张卡都可见,故不能 CUDA_VISIBLE_DEVICES 隔离),
//           建 GlobalContext(tp=2) + DeviceContext(node_device_num=2),
//           rank0 生成 ncclUniqueId 经 pipe 传给 rank1,各自 InitNcclParam
//           完成 ncclCommInitRank(world=2)。
//
// 校验设计:num_tokens 行输入,chunk=ceil(M/tp),行指纹 = 全局 token 序号 + 1。
// AllGather 后 inout 截断回 M 行 == 1..M(其中对端 rank 的行能回来即证明
// 跨卡数据真实到达),workspace 的 2*chunk 行 == 两 rank chunk 拼接(含 pad 0),
// 验证"拼接 + 截断丢弃"与 48-49/52 行语义一致。
//
// gcov 串行写:两个子进程会写同一批 .gcda(layers 静态库对象),并发 dump 会
// 写坏文件。libgcov 无进程间锁,且本环境 GCC 12 的 libgcc/libgcov 不提供
// 强符号 __gcov_dump(旧公开 API 已移除,弱引用解析为空,手动 dump 不可行),
// 只能依赖 exit() 的 atexit 自动 dump。串行化靠管道语义:
//   rank1 先 exit()(退出过程中完成 dump,随后其管道写端关闭);
//   rank0 从管道读到 EOF(说明 rank1 已完全退出、计数已落盘)后才 exit();
//   parent 在 waitpid 两个子进程之后才退出,dump 天然排在最后。
// 失败路径直接 _exit(1) 不 dump(测试失败必然重跑,避免污染既有计数)。

#include <gtest/gtest.h>

#include <cuda_runtime.h>
#include <dirent.h>
#include <nccl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

// GCC 12 的 libgcc/libgcov 已无 __gcov_dump 强符号,覆盖率数据只能在
// exit() 时由 atexit 自动 dump(见文件头注释),故这里不声明任何手动 dump 入口。

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "configure/context.h"
#include "configure/environment.h"
#include "configure/global_context.h"
#include "device/device_context.h"
#include "layers/base_moe_layer.h"
#include "utils/singleton.h"
#include "utils/tensor.h"

namespace ksana_llm {

// ============================================================
// Pipe 辅助(与 deepep_wrapper_test 相同)
// ============================================================
static bool PipeWrite(int fd, const void* data, size_t size) {
  const char* ptr = static_cast<const char*>(data);
  size_t remaining = size;
  while (remaining > 0) {
    ssize_t written = write(fd, ptr, remaining);
    if (written <= 0) return false;
    ptr += written;
    remaining -= written;
  }
  return true;
}

static bool PipeRead(int fd, void* data, size_t size) {
  char* ptr = static_cast<char*>(data);
  size_t remaining = size;
  while (remaining > 0) {
    ssize_t bytes_read = read(fd, ptr, remaining);
    if (bytes_read <= 0) return false;
    ptr += bytes_read;
    remaining -= bytes_read;
  }
  return true;
}

// ============================================================
// 单个 case:两 rank 各持 chunk,AllGather 后校验回拷与截断
// ============================================================
namespace {

constexpr size_t kHiddenUnits = 128;

// 跑一次完整 AllGather:num_tokens=M,每 rank chunk=ceil(M/tp)。
// 行指纹:全局 token gt 的值 = gt+1;M%tp!=0 时最后一个 chunk 的尾行由
// 调用方预置为 0(pad)。AllGather 后:
//   inout(M 行) == 1..M;workspace(2*chunk 行) == 两 rank chunk 拼接(尾 pad=0)。
// 返回 false 表示数值错误(调用方据此失败退出)。
bool RunAllGatherCase(const std::shared_ptr<Context>& ctx, int rank, size_t num_tokens) {
  constexpr int kTensorParallel = 2;
  const size_t chunk_size = TokenParallelChunkSize(num_tokens, kTensorParallel);
  const size_t padded_tokens = chunk_size * kTensorParallel;
  const size_t elem_size = sizeof(float);

  // 分配:inout 只需 chunk 行,但 AllGather 回拷 useful_elems=M 行,容量须够 M 行;
  // workspace 需容纳 padded_tokens 行。
  float* inout_buf = nullptr;
  float* workspace_buf = nullptr;
  cudaMalloc(&inout_buf, num_tokens * kHiddenUnits * elem_size);
  cudaMalloc(&workspace_buf, padded_tokens * kHiddenUnits * elem_size);
  if (inout_buf == nullptr || workspace_buf == nullptr) {
    fprintf(stderr, "[Rank %d] cudaMalloc failed\n", rank);
    return false;
  }

  Tensor inout(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {chunk_size, kHiddenUnits}, inout_buf);
  Tensor workspace(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {padded_tokens, kHiddenUnits}, workspace_buf);

  // 填充本地 chunk:行 i 的全局 token gt = rank*chunk + i;gt<M → 值 gt+1,否则 pad 0。
  std::vector<float> chunk_host(chunk_size * kHiddenUnits);
  for (size_t i = 0; i < chunk_size; ++i) {
    const size_t global_token = static_cast<size_t>(rank) * chunk_size + i;
    const float val = (global_token < num_tokens) ? static_cast<float>(global_token + 1) : 0.0f;
    for (size_t c = 0; c < kHiddenUnits; ++c) {
      chunk_host[i * kHiddenUnits + c] = val;
    }
  }
  cudaMemcpy(inout_buf, chunk_host.data(), chunk_host.size() * elem_size, cudaMemcpyHostToDevice);

  const Status st = TokenParallelAllGather(&inout, &workspace, num_tokens, ctx, rank);
  if (!st.OK()) {
    fprintf(stderr, "[Rank %d] TokenParallelAllGather failed: %s\n", rank, st.GetMessage().c_str());
    cudaFree(inout_buf);
    cudaFree(workspace_buf);
    return false;
  }
  cudaStreamSynchronize(ctx->device->GetPrimaryComputeStream().Get());

  // 期望值:inout 截断回 M 行 == 1..M;workspace 为拼接的两 chunk(行序 = rank0 在前)。
  std::vector<float> inout_host(num_tokens * kHiddenUnits);
  std::vector<float> workspace_host(padded_tokens * kHiddenUnits);
  cudaMemcpy(inout_host.data(), inout_buf, inout_host.size() * elem_size, cudaMemcpyDeviceToHost);
  cudaMemcpy(workspace_host.data(), workspace_buf, workspace_host.size() * elem_size, cudaMemcpyDeviceToHost);

  int num_errors = 0;
  constexpr int kMaxReportedErrors = 5;
  for (size_t t = 0; t < num_tokens && num_errors <= kMaxReportedErrors; ++t) {
    const float expect = static_cast<float>(t + 1);
    for (size_t c = 0; c < kHiddenUnits; ++c) {
      if (inout_host[t * kHiddenUnits + c] != expect) {
        if (num_errors < kMaxReportedErrors) {
          fprintf(stderr, "[Rank %d] inout MISMATCH token=%zu col=%zu: expect=%.0f actual=%.0f\n", rank, t, c, expect,
                  inout_host[t * kHiddenUnits + c]);
        }
        num_errors++;
      }
    }
  }
  for (size_t q = 0; q < padded_tokens && num_errors <= kMaxReportedErrors; ++q) {
    // AllGather 拼接结果行 q 即全局 token q(q >= M 时为 pad 0,会被截断丢弃)。
    const float expect = (q < num_tokens) ? static_cast<float>(q + 1) : 0.0f;
    for (size_t c = 0; c < kHiddenUnits; ++c) {
      if (workspace_host[q * kHiddenUnits + c] != expect) {
        if (num_errors < kMaxReportedErrors) {
          fprintf(stderr, "[Rank %d] workspace MISMATCH row=%zu col=%zu: expect=%.0f actual=%.0f\n", rank, q, c, expect,
                  workspace_host[q * kHiddenUnits + c]);
        }
        num_errors++;
      }
    }
  }

  cudaFree(inout_buf);
  cudaFree(workspace_buf);
  return num_errors == 0;
}

}  // namespace

// ============================================================
// 子进程主体
// ============================================================
static void RunAllGatherChild(int rank, int pipe_to_peer, int pipe_from_peer) {
  // 1. NCCL unique id:rank0 生成,经 pipe 发给 rank1。
  ncclUniqueId nccl_uid;
  if (rank == 0) {
    if (ncclGetUniqueId(&nccl_uid) != ncclSuccess) {
      fprintf(stderr, "[Rank 0] ncclGetUniqueId failed\n");
      fflush(stderr);
      _exit(1);
    }
    if (!PipeWrite(pipe_to_peer, &nccl_uid, sizeof(nccl_uid))) {
      fprintf(stderr, "[Rank 0] Failed to send nccl uid\n");
      fflush(stderr);
      _exit(1);
    }
  } else {
    if (!PipeRead(pipe_from_peer, &nccl_uid, sizeof(nccl_uid))) {
      fprintf(stderr, "[Rank 1] Failed to receive nccl uid\n");
      fflush(stderr);
      _exit(1);
    }
  }

  // 2. 两张 GPU 都必须对子进程可见:DeviceContext(node_device_num=2) 构造时会做
  //    P2P 遍历(cudaDeviceCanAccessPeer(src=0..1, dst=0..1)),若用
  //    CUDA_VISIBLE_DEVICES 隔离到单卡会得到 invalid device ordinal → CUDA_CHECK
  //    abort。因此子进程不重设 CUDA_VISIBLE_DEVICES,直接 cudaSetDevice(可见序号=rank)。
  //    CUDA context 由 cudaSetDevice 之后的首次 CUDA 调用在子进程内重新创建。
  cudaSetDevice(rank);

  const auto& env = Singleton<Environment>::GetInstance();
  auto global = std::make_shared<GlobalContext>(2, 1, 1, env);
  global->InitDistributedConfig();
  auto device = std::make_shared<DeviceContext>(2);
  device->ext->InitNcclParam(nccl_uid);
  auto ctx = std::make_shared<Context>();
  ctx->global = global;
  ctx->device = device;

  // 3. 两个 case:整除(M=8)与非整除(M=5,rank1 尾行是 pad)。
  bool ok = RunAllGatherCase(ctx, rank, 8);
  ok = RunAllGatherCase(ctx, rank, 5) && ok;

  fflush(stdout);
  fflush(stderr);
  if (!ok) {
    fprintf(stderr, "[Rank %d] FAILED (see mismatches above)\n", rank);
    fflush(stderr);
    // 失败直接 _exit(1) 不 dump:并发 __gcov_dump 会写坏共享 .gcda,失败用例必然重跑。
    _exit(1);
  }

  // 4. 成功路径:串行 dump(依赖 exit() 的 atexit 自动 dump,见文件头注释)。
  //    rank0 先发 'A' 通知 rank1 就绪;rank1 收 'A' → 回 'B' → exit(0),
  //    dump 在退出过程中完成,完成后其管道写端关闭;
  //    rank0 读到 'B'(正常)或 EOF(rank1 已退出,无论成败 fd 都已关闭——
  //    数值失败会在 rank1 侧先行打印,且 parent 会捕获其非 0 退出码)后
  //    exit(0),此时 rank1 的 dump 必已落盘,两 child 严格串行。
  //    对端异常(rank1 没等到 'A' / rank0 写失败)时本侧 _exit(1) 不 dump。
  if (rank == 0) {
    if (!PipeWrite(pipe_to_peer, "A", 1)) {
      fprintf(stderr, "[Rank 0] peer handshake failed\n");
      fflush(stderr);
      _exit(1);
    }
    char ack = 0;
    const ssize_t got = read(pipe_from_peer, &ack, 1);
    if (got < 0) {
      fprintf(stderr, "[Rank 0] peer handshake failed\n");
      fflush(stderr);
      _exit(1);
    }
    exit(0);
  }
  // rank 1
  char ack = 0;
  if (!PipeRead(pipe_from_peer, &ack, 1)) {
    fprintf(stderr, "[Rank 1] peer handshake failed\n");
    fflush(stderr);
    _exit(1);
  }
  if (!PipeWrite(pipe_to_peer, "B", 1)) {
    fprintf(stderr, "[Rank 1] ack write failed\n");
    fflush(stderr);
    _exit(1);
  }
  exit(0);
}

// ============================================================
// GTest fixture
// ============================================================
class TokenParallelAllGatherTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // fork 前不能调 CUDA API(会初始化父进程 CUDA context),用 nvidia-smi//proc 查卡数。
    // 子进程需要两张卡都可见(DeviceContext 构造会做 P2P 遍历),因此可见集大小
    // (而非机器总卡数)不足 2 时跳过。
    int visible_count = CountVisibleGPUs();
    if (visible_count < 2) {
      GTEST_SKIP() << "Need at least 2 visible GPUs, found " << visible_count;
    }
  }

  // 当前进程可见 GPU 数:CUDA_VISIBLE_DEVICES 存在时按其逗号个数(裁剪即不可见),
  // 否则按机器总卡数。
  static int CountVisibleGPUs() {
    const char* all_devices = getenv("CUDA_VISIBLE_DEVICES");
    if (all_devices != nullptr && all_devices[0] != '\0') {
      int count = 1;
      for (const char* p = all_devices; *p != '\0'; ++p) {
        if (*p == ',') count++;
      }
      return count;
    }
    FILE* pipe = popen("nvidia-smi --query-gpu=count --format=csv,noheader 2>/dev/null | head -1", "r");
    if (pipe) {
      char buffer[128];
      if (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        int count = atoi(buffer);
        pclose(pipe);
        if (count > 0) return count;
      } else {
        pclose(pipe);
      }
    }
    int count = 0;
    DIR* dir = opendir("/proc/driver/nvidia/gpus");
    if (dir) {
      struct dirent* entry;
      while ((entry = readdir(dir)) != nullptr) {
        if (entry->d_name[0] != '.') count++;
      }
      closedir(dir);
      if (count > 0) return count;
    }
    cudaGetDeviceCount(&count);
    return count;
  }
};

TEST_F(TokenParallelAllGatherTest, TwoRankSuccessPath) {
  int pipe_0to1[2];  // rank0 写 → rank1 读
  int pipe_1to0[2];  // rank1 写 → rank0 读
  ASSERT_EQ(pipe(pipe_0to1), 0);
  ASSERT_EQ(pipe(pipe_1to0), 0);

  pid_t pid_rank0 = fork();
  ASSERT_GE(pid_rank0, 0);
  if (pid_rank0 == 0) {
    close(pipe_0to1[0]);
    close(pipe_1to0[1]);
    RunAllGatherChild(0, pipe_0to1[1], pipe_1to0[0]);
    _exit(2);  // unreachable
  }

  pid_t pid_rank1 = fork();
  ASSERT_GE(pid_rank1, 0);
  if (pid_rank1 == 0) {
    close(pipe_0to1[1]);
    close(pipe_1to0[0]);
    RunAllGatherChild(1, pipe_1to0[1], pipe_0to1[0]);
    _exit(2);  // unreachable
  }

  close(pipe_0to1[0]);
  close(pipe_0to1[1]);
  close(pipe_1to0[0]);
  close(pipe_1to0[1]);

  int status0 = 0;
  int status1 = 0;
  waitpid(pid_rank0, &status0, 0);
  waitpid(pid_rank1, &status1, 0);

  const bool rank0_success = WIFEXITED(status0) && WEXITSTATUS(status0) == 0;
  const bool rank1_success = WIFEXITED(status1) && WEXITSTATUS(status1) == 0;
  if (!rank0_success && WIFSIGNALED(status0)) {
    fprintf(stderr, "[Rank 0] terminated by signal %d\n", WTERMSIG(status0));
  }
  if (!rank1_success && WIFSIGNALED(status1)) {
    fprintf(stderr, "[Rank 1] terminated by signal %d\n", WTERMSIG(status1));
  }
  EXPECT_TRUE(rank0_success) << "Rank 0 failed with status " << (WIFEXITED(status0) ? WEXITSTATUS(status0) : -1);
  EXPECT_TRUE(rank1_success) << "Rank 1 failed with status " << (WIFEXITED(status1) ? WEXITSTATUS(status1) : -1);
}

}  // namespace ksana_llm
