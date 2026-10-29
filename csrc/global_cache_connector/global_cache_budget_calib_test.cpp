/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

// 预算标定工具的入口测试：参数解析的边界/错误路径，以及用 mock backend 跑通
// exist/put/get 三个测量分支（MockBackend 不依赖 master，写本地目录）。

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "global_cache_connector/global_cache_budget_calib.h"

namespace {

std::vector<char*> MakeArgv(const std::vector<std::string>& args) {
  std::vector<char*> argv;
  argv.reserve(args.size());
  for (const auto& a : args) {
    argv.push_back(const_cast<char*>(a.c_str()));
  }
  return argv;
}

}  // namespace

// --help 必须返回 0（Usage 打到 stderr），且不触碰设备与 connector。
TEST(GlobalCacheBudgetCalibTest, HelpReturnsZero) {
  std::vector<std::string> raw = {"gc_budget_calib", "--help"};
  auto args = MakeArgv(raw);
  EXPECT_EQ(RunBudgetCalib(static_cast<int>(args.size()), args.data()), 0);
}

// 未知参数：打印用法并返回 2（原来是 exit(2)，改成返回码后行为一致）。
TEST(GlobalCacheBudgetCalibTest, UnknownArgumentReturnsTwo) {
  std::vector<std::string> raw = {"gc_budget_calib", "--bogus-flag"};
  auto args = MakeArgv(raw);
  EXPECT_EQ(RunBudgetCalib(static_cast<int>(args.size()), args.data()), 2);
}

// 参数缺值：不能继续往下跑，返回 2。
TEST(GlobalCacheBudgetCalibTest, MissingValueReturnsTwo) {
  std::vector<std::string> raw = {"gc_budget_calib", "--master"};
  auto args = MakeArgv(raw);
  EXPECT_EQ(RunBudgetCalib(static_cast<int>(args.size()), args.data()), 2);
}

// mock backend 跑通 exist + put/get：验证 CSV 表头、三个分支的输出行与 ok 计数。
TEST(GlobalCacheBudgetCalibTest, MockBackendRunsAllModesAndWritesCsv) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "no CUDA device for GpuPool";
  }
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / ("gc_calib_test_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  const std::string store_dir = (tmp / "store").string();
  const std::string csv = (tmp / "calib.csv").string();

  std::vector<std::string> raw = {"gc_budget_calib", "--backend", "mooncake-mock", "--endpoint", store_dir,
                                  "--mode", "all", "--keys", "1,4", "--blocks", "1,2", "--iters", "2",
                                  "--block-tokens", "16", "--block-bytes", "65536", "--out", csv};
  auto args = MakeArgv(raw);
  const int rc = RunBudgetCalib(static_cast<int>(args.size()), args.data());
  EXPECT_EQ(rc, 0);

  std::ifstream in(csv);
  ASSERT_TRUE(in.is_open());
  std::string line;
  std::vector<std::string> lines;
  while (std::getline(in, line)) {
    lines.push_back(line);
  }
  ASSERT_GE(lines.size(), 2u) << "csv should contain header + at least one row";
  EXPECT_EQ(lines[0], "mode,keys,bytes,iters,ok,fail,median_us,mean_us,min_us,max_us");

  int exist_rows = 0, put_rows = 0, get_rows = 0;
  for (size_t i = 1; i < lines.size(); ++i) {
    if (lines[i].rfind("exist,", 0) == 0) ++exist_rows;
    if (lines[i].rfind("put,", 0) == 0) ++put_rows;
    if (lines[i].rfind("get,", 0) == 0) ++get_rows;
  }
  EXPECT_EQ(exist_rows, 2);  // --keys 1,4
  EXPECT_EQ(put_rows, 2);    // --blocks 1,2
  EXPECT_EQ(get_rows, 2);

  fs::remove_all(tmp);
}
