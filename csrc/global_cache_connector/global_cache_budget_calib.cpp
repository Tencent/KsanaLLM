/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

/*
 * 全局 cache 超时预算标定工具。
 *
 * 目的：给「budget = fixed + keys*per_key + bytes/bandwidth」这套模型提供**实测**参数，
 * 而不是拍脑袋的常数。它直接走 MooncakeConnector 的真实调用路径（含 hashing、staging
 * 池、CUDA H2D/D2H 拷贝），因此测出来的就是一次 get/put 的真实墙钟耗时。
 *
 * 三个模式：
 *   exist : 对不存在的 key 调 QueryAndFetch —— 只发生一次 BatchIsExist，没有数据传输。
 *           用它拟合 fixed + keys*per_key。
 *   put   : 对唯一 key 调 PutGlobalCacheBlocks —— BatchIsExist + BatchPut(N 块)。
 *   get   : 先 put 再 QueryAndFetch 命中 —— BatchIsExist + BatchGet(N 块) + H2D。
 *
 * 带宽推导：t_get(n) - t_exist(n) ≈ n*block_bytes / bw_get，
 *           t_put(n) - t_exist(n) ≈ n*block_bytes / bw_put。
 *
 * 用法示例：
 *   gc_budget_calib --master 127.0.0.1:50051 --block-tokens 16 --block-bytes 571392 \
 *                   --keys 1,8,64,256 --mb 1,16,64 --iters 20 --out /tmp/calib.csv
 *
 * 注意：为避免测量被本次改造引入的 deadline 截断，建议同时设置
 *   KLLM_GC_BUDGET_FIXED_MS=30000 （把预算放到远大于任何一次测量）。
 */

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "global_cache_connector/global_cache_budget_calib.h"

#include "global_cache_connector/global_cache_connector_factory.h"

using namespace ksana_llm;

namespace {

int64_t NowUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::vector<int64_t> ParseIntList(const std::string& s) {
  std::vector<int64_t> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      out.push_back(std::strtoll(item.c_str(), nullptr, 10));
    }
  }
  return out;
}

void Usage(const char* prog) {
  fprintf(stderr,
          "Usage: %s [options]\n"
          "  --master <ip:port>      mooncake master (default 127.0.0.1:50051)\n"
          "  --block-tokens <n>      tokens per block (default 16)\n"
          "  --block-bytes <n>       bytes per block (default 571392)\n"
          "  --device <id>           CUDA device (default 0)\n"
          "  --keys <list>           key counts for exist mode (default 1,8,64,256)\n"
          "  --mb <list>             payload sizes in MiB for put/get (default 1,16,64)\n"
          "  --blocks <list>         block counts for put/get (takes precedence over --mb)\n"
          "  --iters <n>             iterations per point (default 20)\n"
          "  --mode <exist|put|get|all>  (default all)\n"
          "  --protocol <tcp|rdma>   (default tcp)\n"
          "  --out <path>            append CSV rows to this file (default stdout)\n"
          "  --segment-mb <n>        local segment size (default 8192)\n"
          "  --backend <name>        connector backend: mooncake | mooncake-mock (default mooncake)\n"
          "  --endpoint <url|dir>    service_endpoint（mooncake 用 HTTP metadata URL；mock 用本地目录）\n",
          prog);
}

struct Args {
  std::string master = "127.0.0.1:50051";
  std::string backend = "mooncake";
  std::string endpoint = "http://127.0.0.1:8080/metadata";
  int block_tokens = 16;
  int64_t block_bytes = 571392;
  int device = 0;
  std::vector<int64_t> keys{1, 8, 64, 256};
  std::vector<int64_t> mb{1, 16, 64};
  std::vector<int64_t> blocks;  // 非空时直接按 block 数取点（优先于 --mb）
  int iters = 20;
  std::string mode = "all";
  std::string protocol = "tcp";
  std::string out;
  int64_t segment_mb = 8192;
};

// 每个测量点重复 iters 次，输出一行汇总（含中位数 / 均值 / min / max）。
struct Sample {
  std::vector<double> us;
  int ok = 0;
  int fail = 0;
  void Add(double v) { us.push_back(v); }
  double Median() {
    if (us.empty()) {
      return 0;
    }
    std::vector<double> tmp = us;
    std::sort(tmp.begin(), tmp.end());
    return tmp[tmp.size() / 2];
  }
  double Mean() {
    double s = 0;
    for (double v : us) s += v;
    return us.empty() ? 0 : s / us.size();
  }
  double Min() { return us.empty() ? 0 : *std::min_element(us.begin(), us.end()); }
  double Max() { return us.empty() ? 0 : *std::max_element(us.begin(), us.end()); }
};

class GpuPool {
 public:
  GpuPool(int blocks, size_t block_bytes) : bytes_(block_bytes) {
    ptrs_.resize(static_cast<size_t>(std::max(blocks, 1)));
    for (auto& p : ptrs_) {
      if (cudaMalloc(&p, block_bytes) != cudaSuccess) {
        fprintf(stderr, "cudaMalloc(%zu) failed: %s\n", block_bytes, cudaGetErrorString(cudaGetLastError()));
        std::abort();
      }
      cudaMemset(p, 0xA5, block_bytes);
    }
  }
  ~GpuPool() {
    for (auto p : ptrs_) cudaFree(p);
  }
  const std::vector<void*>& ptrs() const { return ptrs_; }
  size_t bytes() const { return bytes_; }

 private:
  std::vector<void*> ptrs_;
  size_t bytes_;
};

// 生成不与历史重复的 token 序列：前 4 个 token 放全局唯一的 nonce，保证 key 不命中。
std::vector<int> MakeTokens(int blocks, int block_tokens, int64_t nonce) {
  std::vector<int> tokens(static_cast<size_t>(blocks) * block_tokens);
  for (size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<int>((i * 2654435761u + static_cast<uint64_t>(nonce) * 40503u) & 0x3FFFFF) + 1;
  }
  tokens[0] = static_cast<int>((nonce >> 24) & 0x3FFFFFF) + 1;
  tokens[1] = static_cast<int>(nonce & 0xFFFFFF) + 1;
  return tokens;
}

}  // namespace

static int RunBudgetCalibImpl(int argc, char** argv) {
  Args args;
  bool arg_error = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        fprintf(stderr, "missing value for %s\n", name);
        arg_error = true;
        return std::string();
      }
      return argv[++i];
    };
    if (a == "--master") {
      args.master = next("--master");
    } else if (a == "--block-tokens") {
      args.block_tokens = std::atoi(next("--block-tokens").c_str());
    } else if (a == "--block-bytes") {
      args.block_bytes = std::strtoll(next("--block-bytes").c_str(), nullptr, 10);
    } else if (a == "--backend") {
      args.backend = next("--backend");
    } else if (a == "--endpoint") {
      args.endpoint = next("--endpoint");
    } else if (a == "--device") {
      args.device = std::atoi(next("--device").c_str());
    } else if (a == "--keys") {
      args.keys = ParseIntList(next("--keys"));
    } else if (a == "--mb") {
      args.mb = ParseIntList(next("--mb"));
    } else if (a == "--blocks") {
      args.blocks = ParseIntList(next("--blocks"));
    } else if (a == "--iters") {
      args.iters = std::atoi(next("--iters").c_str());
    } else if (a == "--mode") {
      args.mode = next("--mode");
    } else if (a == "--protocol") {
      args.protocol = next("--protocol");
    } else if (a == "--out") {
      args.out = next("--out");
    } else if (a == "--segment-mb") {
      args.segment_mb = std::strtoll(next("--segment-mb").c_str(), nullptr, 10);
    } else if (a == "-h" || a == "--help") {
      Usage(argv[0]);
      return 0;
    } else {
      fprintf(stderr, "unknown arg: %s\n", a.c_str());
      Usage(argv[0]);
      return 2;
    }
    if (arg_error) {
      return 2;
    }
  }

  cudaSetDevice(args.device);

  GlobalCacheConnectorConfig cfg;
  cfg.backend_type = args.backend;
  cfg.master_server_addr = args.master;
  cfg.service_endpoint = args.endpoint;
  cfg.protocol = args.protocol;
  cfg.device_id = args.device;
  cfg.device_count = 1;
  cfg.fetch_thread_num = 4;
  cfg.block_token_num = args.block_tokens;
  cfg.block_byte_size = static_cast<size_t>(args.block_bytes);
  cfg.max_step_tokens = 4096;
  cfg.max_token_len = 65536;
  // serving 不再持段（段由独立 mooncake_client 提供）；标定只测 put/get 预算，不需要本地段。
  cfg.local_buffer_size = 64 * 1024 * 1024;
  // 标定期间把预算放到足够大，避免测量被 deadline 截断。
  cfg.timeout_ms = 60000;
  cfg.put_timeout_ms = 60000;
  // 原始标定（测真实耗时）时用 KLLM_GC_BUDGET_FIXED_MS=30000 把预算放大，
  // 避免测量被 deadline 截断；验证预算是否够用时不要设该环境变量。

  auto connector = GlobalCacheConnectorFactory::CreateConnector(cfg);
  if (!connector) {
    fprintf(stderr, "connector init failed\n");
    return 1;
  }

  FILE* out = stdout;
  if (!args.out.empty()) {
    out = fopen(args.out.c_str(), "a");
    if (out == nullptr) {
      fprintf(stderr, "cannot open %s\n", args.out.c_str());
      return 1;
    }
  }
  fprintf(out, "mode,keys,bytes,iters,ok,fail,median_us,mean_us,min_us,max_us\n");
  fflush(out);

  const size_t block_bytes = static_cast<size_t>(args.block_bytes);
  const int block_tokens = args.block_tokens;
  int64_t nonce = static_cast<int64_t>(NowUs()) * 1000;

  // ---------------- exist：只测 BatchIsExist ----------------
  if (args.mode == "exist" || args.mode == "all") {
    for (int64_t n : args.keys) {
      const int blocks = static_cast<int>(n);
      GpuPool gpu(blocks, block_bytes);
      Sample s;
      for (int it = 0; it < args.iters; ++it) {
        std::vector<int> tokens = MakeTokens(blocks, block_tokens, nonce++);
        std::vector<int> matched;
        const int64_t t0 = NowUs();
        Status st = connector->QueryAndFetch(tokens, 0, 1, 0, 0, block_tokens, block_bytes, gpu.ptrs(), matched,
                                             /*retry_until_full_hit=*/false, /*timeout_ms=*/60000);
        const int64_t t1 = NowUs();
        if (st.OK()) {
          ++s.ok;
        } else {
          ++s.fail;
        }
        s.Add(static_cast<double>(t1 - t0));
      }
      fprintf(out, "exist,%" PRId64 ",%" PRId64 ",%d,%d,%d,%.1f,%.1f,%.1f,%.1f\n", static_cast<int64_t>(n),
              static_cast<int64_t>(n * static_cast<int64_t>(block_bytes)), args.iters, s.ok, s.fail,
              s.Median(), s.Mean(), s.Min(), s.Max());
      fflush(out);
      printf("exist n=%-5" PRId64 " median=%.1fus\n", static_cast<int64_t>(n), s.Median());
    }
  }

  // ---------------- put / get ----------------
  if (args.mode == "put" || args.mode == "get" || args.mode == "all") {
    std::vector<int64_t> points = args.blocks;
    if (points.empty()) {
      for (int64_t mb : args.mb) {
        points.push_back(std::max<int64_t>(1, (mb * 1024 * 1024) / static_cast<int64_t>(block_bytes)));
      }
    }
    for (int64_t point : points) {
      const int blocks = static_cast<int>(std::max<int64_t>(1, point));
      const int64_t real_bytes = static_cast<int64_t>(blocks) * static_cast<int64_t>(block_bytes);
      GpuPool gpu(blocks, block_bytes);
      const std::vector<int> block_ranges = {0, blocks * block_tokens - 1};

      Sample put_s;
      Sample get_s;
      for (int it = 0; it < args.iters; ++it) {
        std::vector<int> tokens = MakeTokens(blocks, block_tokens, nonce++);
        int put_ok = 0;
        const int64_t p0 = NowUs();
        Status ps = connector->PutGlobalCacheBlocks(tokens, 1, 0, 0, block_tokens, block_bytes, block_ranges,
                                                    gpu.ptrs(), &put_ok);
        const int64_t p1 = NowUs();
        if (ps.OK()) {
          ++put_s.ok;
        } else {
          ++put_s.fail;
        }
        put_s.Add(static_cast<double>(p1 - p0));

        if (args.mode == "get" || args.mode == "all") {
          std::vector<int> matched;
          const int64_t g0 = NowUs();
          Status gs = connector->QueryAndFetch(tokens, 0, 1, 0, 0, block_tokens, block_bytes, gpu.ptrs(), matched,
                                               /*retry_until_full_hit=*/true, /*timeout_ms=*/60000);
          const int64_t g1 = NowUs();
          if (gs.OK()) {
            ++get_s.ok;
          } else {
            ++get_s.fail;
          }
          get_s.Add(static_cast<double>(g1 - g0));
        }
      }
      if (args.mode == "put" || args.mode == "all") {
        fprintf(out, "put,%d,%" PRId64 ",%d,%d,%d,%.1f,%.1f,%.1f,%.1f\n", blocks,
                static_cast<int64_t>(real_bytes), args.iters, put_s.ok, put_s.fail, put_s.Median(),
                put_s.Mean(), put_s.Min(), put_s.Max());
        fflush(out);
        printf("put   blocks=%-5d bytes=%.1fMiB median=%.1fms\n", blocks, real_bytes / 1048576.0,
               put_s.Median() / 1000.0);
      }
      if (args.mode == "get" || args.mode == "all") {
        fprintf(out, "get,%d,%" PRId64 ",%d,%d,%d,%.1f,%.1f,%.1f,%.1f\n", blocks,
                static_cast<int64_t>(real_bytes), args.iters, get_s.ok, get_s.fail, get_s.Median(),
                get_s.Mean(), get_s.Min(), get_s.Max());
        fflush(out);
        printf("get   blocks=%-5d bytes=%.1fMiB median=%.1fms\n", blocks, real_bytes / 1048576.0,
               get_s.Median() / 1000.0);
      }
    }
  }

  if (out != stdout) {
    fclose(out);
  }
  connector->Shutdown();
  return 0;
}

int RunBudgetCalib(int argc, char** argv) { return RunBudgetCalibImpl(argc, argv); }

#ifndef KSANA_GC_BUDGET_CALIB_NO_MAIN
int main(int argc, char** argv) { return RunBudgetCalib(argc, argv); }
#endif
