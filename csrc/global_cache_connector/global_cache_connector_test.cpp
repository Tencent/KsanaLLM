/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "configure/env_setup.h"
#include "device/device_utils.h"
#include "global_cache_connector/crc32c.h"
#include "global_cache_connector/global_cache_connector_factory.h"
#include "global_cache_connector/global_cache_key_utils.h"
#include "global_cache_connector/global_cache_value_header.h"
#include "global_cache_connector/mooncake_mock_connector.h"
#include "global_cache_connector/staging_buffer_pool.h"

namespace ksana_llm {

namespace {
// 本测试用 gtest_main(无自定义 main),且不链 torch_serving,故不走 tests/test.cpp
// 的平台 env 注入。这里注册一个全局 Environment,在任何用例分配/memset 设备内存前
// 经 env_setup 注入平台级环境变量 —— 昆仑上即 CUDART_DUMMY_REGISTER(让 compat
// Runtime-API memset 容忍 801),非昆仑为 no-op。详见 docs/kunlun/cuda_compat_memset.md。
class PlatformRuntimeEnv : public ::testing::Environment {
 public:
  void SetUp() override { SetupDefaultRuntimeEnv(); }
};
const bool kPlatformRuntimeEnvRegistered = [] {
  ::testing::AddGlobalTestEnvironment(new PlatformRuntimeEnv());
  return true;
}();
}  // namespace

// GPU 内存 RAII 管理，自动分配和释放。
// 走设备抽象 (device_utils.h)：昆仑上即原生 xpu_malloc / xpu_memcpy /
// cuMemsetD8，与被测 connector 的原生 xpu_memcpy 同一指针域；若此处用裸
// cudaMalloc，cu126 compat 下该指针喂给原生 xpu_memcpy 会报 -707。
// NVIDIA 上这些抽象即对应的 cuda* 调用，行为不变。
class GpuBuffer {
 public:
  explicit GpuBuffer(size_t byte_size) : byte_size_(byte_size) { Malloc(&ptr_, byte_size_); }
  ~GpuBuffer() {
    if (ptr_) Free(ptr_);
  }
  void* ptr() const { return ptr_; }
  size_t size() const { return byte_size_; }

  void Upload(const void* host_data) { Memcpy(ptr_, host_data, byte_size_, MEMCPY_HOST_TO_DEVICE); }
  void Download(void* host_data) const { Memcpy(host_data, ptr_, byte_size_, MEMCPY_DEVICE_TO_HOST); }
  void Clear() { Memset(ptr_, 0, byte_size_); }

 private:
  void* ptr_ = nullptr;
  size_t byte_size_;
};

// 创建临时目录用作 MockStore 的 metadata_server (endpoint)
class TempDir {
 public:
  TempDir() {
    char tmpl[] = "/tmp/gcc_test_XXXXXX";
    path_ = mkdtemp(tmpl);
  }
  ~TempDir() { std::filesystem::remove_all(path_); }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

// ==================== Config 测试 ====================

TEST(ConfigTest, RoleHelpers) {
  GlobalCacheConnectorConfig config;
  EXPECT_TRUE(config.IsStandalone());
  EXPECT_FALSE(config.IsDecodeRole());
  EXPECT_FALSE(config.IsPrefillRole());

  config.role = "decode";
  EXPECT_FALSE(config.IsStandalone());
  EXPECT_TRUE(config.IsDecodeRole());
  EXPECT_FALSE(config.IsPrefillRole());

  config.role = "prefill";
  EXPECT_FALSE(config.IsStandalone());
  EXPECT_FALSE(config.IsDecodeRole());
  EXPECT_TRUE(config.IsPrefillRole());
}

TEST(ConfigTest, ToStringContainsAllFields) {
  GlobalCacheConnectorConfig config;
  config.backend_type = "mooncake-mock";
  config.service_endpoint = "http://test:8080";
  config.device_id = 3;
  config.device_count = 8;
  config.timeout_ms = 3000;
  config.max_retry = 5;
  config.fetch_thread_num = 2;
  config.role = "decode";
  config.protocol = "rdma";
  config.rdma_devices = "mlx5_0,mlx5_1";
  config.master_server_addr = "10.0.0.1:50051";

  std::string s = config.ToString();
  EXPECT_NE(s.find("mooncake-mock"), std::string::npos);
  EXPECT_NE(s.find("http://test:8080"), std::string::npos);
  EXPECT_NE(s.find("3"), std::string::npos);
  EXPECT_NE(s.find("8"), std::string::npos);
  EXPECT_NE(s.find("3000"), std::string::npos);
  EXPECT_NE(s.find("5"), std::string::npos);
  EXPECT_NE(s.find("decode"), std::string::npos);
  EXPECT_NE(s.find("rdma"), std::string::npos);
  EXPECT_NE(s.find("mlx5_0,mlx5_1"), std::string::npos);
  EXPECT_NE(s.find("10.0.0.1:50051"), std::string::npos);
  config.pp_rank = 1;
  config.pp_size = 2;
  s = config.ToString();
  EXPECT_NE(s.find("pp_rank: 1"), std::string::npos);
  EXPECT_NE(s.find("pp_size: 2"), std::string::npos);
}

TEST(ConfigTest, ToStringStandaloneShowsPlaceholder) {
  GlobalCacheConnectorConfig config;
  config.role = "";
  std::string s = config.ToString();
  EXPECT_NE(s.find("(standalone)"), std::string::npos);
}

TEST(ConfigTest, DefaultValues) {
  GlobalCacheConnectorConfig config;
  EXPECT_EQ(config.backend_type, "mooncake-mock");
  EXPECT_EQ(config.device_id, 0);
  EXPECT_EQ(config.device_count, 1);
  EXPECT_EQ(config.pp_rank, 0);
  EXPECT_EQ(config.pp_size, 1);
  // 以下默认值统一取 global_cache_defaults（types.h），断言不再写死数字：
  //   - get/put 超时默认 5000 -> 2000ms、fetch_thread_num 4 -> 8：
  //     commit cd48444b8「get/put 超时预算改为按工作量推导，默认值大幅下调」，
  //     依据是标定后实际预算是按 key 数/字节算出来的，不需要固定大超时；
  //   - budget_min_ms 150 -> 200：commit 04dadd2ec，标定下限；
  //   - local_buffer_size 对齐 yaml 默认 64MB（此前 struct 默认 16MB 与解析器/示例不一致）；
  //   - swa_tail_block_num 对齐 yaml/解析器默认 2（此前 struct 默认 4）。
  EXPECT_EQ(config.timeout_ms, global_cache_defaults::kGetTimeoutMs);
  EXPECT_EQ(config.max_retry, 3);
  EXPECT_EQ(config.fetch_thread_num, global_cache_defaults::kFetchThreadNum);
  EXPECT_EQ(config.protocol, "tcp");
  EXPECT_TRUE(config.rdma_devices.empty());
  EXPECT_EQ(config.local_buffer_size, global_cache_defaults::kLocalBufferSize);
  EXPECT_EQ(config.put_timeout_ms, global_cache_defaults::kPutTimeoutMs);
  EXPECT_EQ(config.swa_tail_block_num, global_cache_defaults::kSwaTailBlockNum);
  EXPECT_EQ(config.budget_fixed_overhead_ms, global_cache_defaults::kBudgetFixedOverheadMs);
  EXPECT_EQ(config.budget_per_key_us, global_cache_defaults::kBudgetPerKeyUs);
  EXPECT_DOUBLE_EQ(config.budget_get_bandwidth_mb_per_ms, global_cache_defaults::kBudgetGetBandwidthMbPerMs);
  EXPECT_DOUBLE_EQ(config.budget_put_bandwidth_mb_per_ms, global_cache_defaults::kBudgetPutBandwidthMbPerMs);
  EXPECT_DOUBLE_EQ(config.budget_safety_factor, global_cache_defaults::kBudgetSafetyFactor);
  EXPECT_EQ(config.budget_min_ms, global_cache_defaults::kBudgetMinMs);
  EXPECT_TRUE(config.breaker_enabled);
  EXPECT_EQ(config.breaker_backoff_base_ms, global_cache_defaults::kBreakerBackoffBaseMs);
  EXPECT_EQ(config.breaker_backoff_max_ms, global_cache_defaults::kBreakerBackoffMaxMs);
  EXPECT_EQ(config.breaker_fast_fail_ms, global_cache_defaults::kBreakerFastFailMs);
  EXPECT_EQ(config.breaker_probe_lease_ms, global_cache_defaults::kBreakerProbeLeaseMs);
}

// ==================== Factory 测试 ====================

class FactoryTest : public ::testing::Test {
 protected:
  TempDir tmpdir_;
};

TEST_F(FactoryTest, CreateMockConnectorSucceeds) {
  GlobalCacheConnectorConfig config;
  config.backend_type = "mooncake-mock";
  config.service_endpoint = tmpdir_.path();
  auto connector = GlobalCacheConnectorFactory::CreateConnector(config);
  ASSERT_NE(connector, nullptr);
}

TEST_F(FactoryTest, CreateRealConnectorReturnsNull) {
  GlobalCacheConnectorConfig config;
  config.backend_type = "mooncake";
  config.service_endpoint = "http://127.0.0.1:8080";
  auto connector = GlobalCacheConnectorFactory::CreateConnector(config);
  EXPECT_EQ(connector, nullptr);
}

TEST_F(FactoryTest, UnknownBackendReturnsNull) {
  GlobalCacheConnectorConfig config;
  config.backend_type = "unknown-backend";
  auto connector = GlobalCacheConnectorFactory::CreateConnector(config);
  EXPECT_EQ(connector, nullptr);
}

// ==================== MooncakeMockConnector 测试 ====================

class MockConnectorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    connector_ = std::make_unique<MooncakeMockConnector>();
    GlobalCacheConnectorConfig config;
    config.backend_type = "mooncake-mock";
    config.service_endpoint = tmpdir_.path();
    ASSERT_TRUE(connector_->Initialize(config).OK());
  }

  void TearDown() override {
    if (connector_) connector_->Shutdown();
  }

  TempDir tmpdir_;
  std::unique_ptr<MooncakeMockConnector> connector_;

  static constexpr int kBlockSize = 4;
  static constexpr size_t kBlockByteSize = 1024;
  static constexpr int kTpSize = 1;
  static constexpr int kTpRank = 0;
  static constexpr int kLayerIndex = 0;
};

TEST_F(MockConnectorTest, PutAndQueryRoundTrip) {
  std::vector<int> token_ids = {10, 20, 30, 40, 50, 60, 70, 80};
  int num_blocks = static_cast<int>(token_ids.size()) / kBlockSize;

  // 分配 GPU 内存并填充测试数据
  std::vector<std::unique_ptr<GpuBuffer>> gpu_blocks;
  std::vector<void*> gpu_ptrs;
  std::vector<std::vector<uint8_t>> original_data(num_blocks, std::vector<uint8_t>(kBlockByteSize));

  for (int i = 0; i < num_blocks; ++i) {
    gpu_blocks.emplace_back(std::make_unique<GpuBuffer>(kBlockByteSize));
    gpu_ptrs.push_back(gpu_blocks.back()->ptr());
    std::fill(original_data[i].begin(), original_data[i].end(), static_cast<uint8_t>(0xA0 + i));
    gpu_blocks[i]->Upload(original_data[i].data());
  }

  // Put
  std::vector<int> block_ranges = {0, static_cast<int>(token_ids.size()) - 1};
  Status status = connector_->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                                   block_ranges, gpu_ptrs);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  // 清空 GPU 数据
  for (auto& buf : gpu_blocks) buf->Clear();

  // Query
  std::vector<int> matched_ranges;
  status = connector_->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, gpu_ptrs,
                                     matched_ranges);
  ASSERT_TRUE(status.OK()) << status.GetMessage();
  EXPECT_FALSE(matched_ranges.empty()) << "expected hits but got none";

  // 验证数据一致性
  for (int i = 0; i < num_blocks; ++i) {
    std::vector<uint8_t> readback(kBlockByteSize);
    gpu_blocks[i]->Download(readback.data());
    EXPECT_EQ(readback, original_data[i]) << "block " << i << " data mismatch";
  }
}

TEST_F(MockConnectorTest, QueryMissReturnsEmpty) {
  std::vector<int> token_ids = {1, 2, 3, 4};
  GpuBuffer buf(kBlockByteSize);
  std::vector<void*> ptrs = {buf.ptr()};
  std::vector<int> matched_ranges;

  Status status = connector_->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                            ptrs, matched_ranges);
  EXPECT_TRUE(status.OK());
  EXPECT_TRUE(matched_ranges.empty());
}

TEST_F(MockConnectorTest, PutFirstTokensAndQueryRoundTrip) {
  std::vector<int> token_ids = {100, 200, 300, 400};
  std::vector<int> tokens = {42, 99, 7, 13};

  Status status = connector_->PutFirstTokens(token_ids, tokens);
  ASSERT_TRUE(status.OK()) << status.GetMessage();

  std::vector<int> retrieved;
  bool found = false;
  status = connector_->QueryFirstTokens(token_ids, retrieved, found);
  ASSERT_TRUE(status.OK()) << status.GetMessage();
  EXPECT_TRUE(found);
  EXPECT_EQ(retrieved, tokens);
}

TEST_F(MockConnectorTest, QueryFirstTokensMissReturnsFalse) {
  std::vector<int> token_ids = {1, 2, 3};
  std::vector<int> tokens;
  bool found = true;

  Status status = connector_->QueryFirstTokens(token_ids, tokens, found);
  EXPECT_TRUE(status.OK());
  EXPECT_FALSE(found);
  EXPECT_TRUE(tokens.empty());
}

TEST_F(MockConnectorTest, PutSkipsDuplicateKeys) {
  std::vector<int> token_ids = {10, 20, 30, 40};
  GpuBuffer buf(kBlockByteSize);
  std::vector<uint8_t> data(kBlockByteSize, 0xBB);
  buf.Upload(data.data());
  std::vector<void*> ptrs = {buf.ptr()};
  std::vector<int> block_ranges = {0, static_cast<int>(token_ids.size()) - 1};

  // 第一次 Put
  ASSERT_TRUE(connector_
                  ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                         block_ranges, ptrs)
                  .OK());

  // 第二次 Put (相同 key) 应跳过但不报错
  ASSERT_TRUE(connector_
                  ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                         block_ranges, ptrs)
                  .OK());
}

TEST_F(MockConnectorTest, LocalCachedLenSkipsBlocks) {
  std::vector<int> token_ids = {10, 20, 30, 40, 50, 60, 70, 80};
  int num_blocks = 2;
  std::vector<std::unique_ptr<GpuBuffer>> gpu_blocks;
  std::vector<void*> gpu_ptrs;

  for (int i = 0; i < num_blocks; ++i) {
    gpu_blocks.emplace_back(std::make_unique<GpuBuffer>(kBlockByteSize));
    gpu_ptrs.push_back(gpu_blocks.back()->ptr());
    std::vector<uint8_t> data(kBlockByteSize, static_cast<uint8_t>(0xC0 + i));
    gpu_blocks[i]->Upload(data.data());
  }

  std::vector<int> block_ranges = {0, static_cast<int>(token_ids.size()) - 1};
  ASSERT_TRUE(connector_
                  ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                         block_ranges, gpu_ptrs)
                  .OK());

  for (auto& buf : gpu_blocks) buf->Clear();

  // local_cached_len = kBlockSize，跳过第 0 个 block，只拉取第 1 个
  std::vector<int> matched_ranges;
  Status status = connector_->QueryAndFetch(token_ids, kBlockSize, kTpSize, kTpRank, kLayerIndex, kBlockSize,
                                            kBlockByteSize, gpu_ptrs, matched_ranges);
  ASSERT_TRUE(status.OK());
  EXPECT_FALSE(matched_ranges.empty());

  // block 0 应该仍是清零状态（未拉取）
  std::vector<uint8_t> block0(kBlockByteSize, 0);
  std::vector<uint8_t> readback(kBlockByteSize);
  gpu_blocks[0]->Download(readback.data());
  EXPECT_EQ(readback, block0);

  // block 1 应该被拉取回来
  std::vector<uint8_t> expected(kBlockByteSize, 0xC1);
  gpu_blocks[1]->Download(readback.data());
  EXPECT_EQ(readback, expected);
}

TEST_F(MockConnectorTest, InvalidBlockSizeSkips) {
  std::vector<int> token_ids = {1, 2, 3, 4};
  GpuBuffer buf(kBlockByteSize);
  std::vector<void*> ptrs = {buf.ptr()};
  std::vector<int> matched_ranges;

  // block_size = 0 应直接跳过
  Status status = connector_->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, /*block_size=*/0,
                                            kBlockByteSize, ptrs, matched_ranges);
  EXPECT_TRUE(status.OK());
  EXPECT_TRUE(matched_ranges.empty());
}

// ==================== SWA 存取与命中边界对齐 ====================

// SWA 请求的命中边界必须落在「末 W 个位置既有全局 SWA 内容、又有本地 SWA 落点」的地方，
// 且主 KV 要完整覆盖到该边界。下面的 fixture 把这四个约束逐个打破来验证边界计算。
class MockConnectorSwaTest : public MockConnectorTest {
 protected:
  static constexpr size_t kSwaBlockByteSize = 2048;

  // 造 block_num 个满块的 token 序列。
  static std::vector<int> MakeTokens(int block_num) {
    std::vector<int> token_ids(static_cast<size_t>(block_num) * kBlockSize);
    for (size_t i = 0; i < token_ids.size(); ++i) {
      token_ids[i] = static_cast<int>(i + 1);
    }
    return token_ids;
  }

  // 分配 block_num 个 GPU buffer，第 i 块填 fill_base + i。
  void AllocBuffers(int block_num, size_t byte_size, uint8_t fill_base, std::vector<std::unique_ptr<GpuBuffer>>& bufs,
                    std::vector<void*>& ptrs) {
    for (int i = 0; i < block_num; ++i) {
      bufs.emplace_back(std::make_unique<GpuBuffer>(byte_size));
      ptrs.push_back(bufs.back()->ptr());
      std::vector<uint8_t> data(byte_size, static_cast<uint8_t>(fill_base + i));
      bufs.back()->Upload(data.data());
    }
  }
};

TEST_F(MockConnectorSwaTest, SwaAlignedHitFetchesBoundaryWindow) {
  constexpr int kBlockNum = 4;
  auto token_ids = MakeTokens(kBlockNum);

  // 写入端：主 KV 全部 4 块 + SWA 全部 4 块。
  std::vector<std::unique_ptr<GpuBuffer>> kv_bufs, swa_bufs;
  std::vector<void*> kv_ptrs, swa_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0xA0, kv_bufs, kv_ptrs);
  AllocBuffers(kBlockNum, kSwaBlockByteSize, 0x50, swa_bufs, swa_ptrs);

  std::vector<int> ranges = {0, static_cast<int>(token_ids.size()) - 1};
  ASSERT_TRUE(
      connector_
          ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ranges, kv_ptrs)
          .OK());
  ASSERT_TRUE(
      connector_->PutSwaBlocks(token_ids, kTpRank, kLayerIndex, kBlockSize, kSwaBlockByteSize, {0, 1, 2, 3}, swa_ptrs)
          .OK());

  // 读取端：全新的空 buffer。
  std::vector<std::unique_ptr<GpuBuffer>> dst_kv_bufs, dst_swa_bufs;
  std::vector<void*> dst_kv_ptrs, dst_swa_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0x00, dst_kv_bufs, dst_kv_ptrs);
  AllocBuffers(kBlockNum, kSwaBlockByteSize, 0x00, dst_swa_bufs, dst_swa_ptrs);
  for (auto& b : dst_kv_bufs) b->Clear();
  for (auto& b : dst_swa_bufs) b->Clear();

  GlobalCacheSwaContext swa_ctx;
  swa_ctx.swa_block_ptrs = dst_swa_ptrs;
  swa_ctx.local_swa_block_idxs = {0, 1, 2, 3};
  swa_ctx.swa_block_byte_size = kSwaBlockByteSize;
  swa_ctx.swa_window_block_num = 2;
  swa_ctx.max_hit_token_num = token_ids.size() - 1;  // engine 侧的 seq-1 上限

  GlobalCacheSwaResult swa_result;
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, dst_kv_ptrs,
                                  matched_ranges, false, 0, &swa_ctx, &swa_result)
                  .OK());

  // seq-1 上限把边界压到 3 个 block，窗口 W=2 → 拉 SWA 的是 block 1、2。
  EXPECT_EQ(swa_result.swa_aligned_hit_len, static_cast<size_t>(3 * kBlockSize));
  EXPECT_EQ(swa_result.filled_block_idxs, (std::vector<size_t>{1, 2}));
  ASSERT_EQ(matched_ranges.size(), 2u);
  EXPECT_EQ(matched_ranges[0], 0);
  EXPECT_EQ(matched_ranges[1], 3 * kBlockSize - 1);

  // 窗口内的 SWA 内容必须与写入端一致，窗口外的不能被动过。
  std::vector<uint8_t> readback(kSwaBlockByteSize);
  for (size_t idx : {1u, 2u}) {
    dst_swa_bufs[idx]->Download(readback.data());
    EXPECT_EQ(readback, std::vector<uint8_t>(kSwaBlockByteSize, static_cast<uint8_t>(0x50 + idx))) << "swa " << idx;
  }
  dst_swa_bufs[0]->Download(readback.data());
  EXPECT_EQ(readback, std::vector<uint8_t>(kSwaBlockByteSize, 0));
}

TEST_F(MockConnectorSwaTest, MissingSwaTruncatesBoundary) {
  constexpr int kBlockNum = 4;
  auto token_ids = MakeTokens(kBlockNum);

  std::vector<std::unique_ptr<GpuBuffer>> kv_bufs, swa_bufs;
  std::vector<void*> kv_ptrs, swa_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0xA0, kv_bufs, kv_ptrs);
  AllocBuffers(kBlockNum, kSwaBlockByteSize, 0x50, swa_bufs, swa_ptrs);

  std::vector<int> ranges = {0, static_cast<int>(token_ids.size()) - 1};
  ASSERT_TRUE(
      connector_
          ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ranges, kv_ptrs)
          .OK());
  // 只存 block 0、1 的 SWA：block 2 缺 SWA，边界只能退到 2。
  ASSERT_TRUE(connector_
                  ->PutSwaBlocks(token_ids, kTpRank, kLayerIndex, kBlockSize, kSwaBlockByteSize, {0, 1},
                                 {swa_ptrs[0], swa_ptrs[1]})
                  .OK());

  std::vector<std::unique_ptr<GpuBuffer>> dst_kv_bufs, dst_swa_bufs;
  std::vector<void*> dst_kv_ptrs, dst_swa_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0x00, dst_kv_bufs, dst_kv_ptrs);
  AllocBuffers(kBlockNum, kSwaBlockByteSize, 0x00, dst_swa_bufs, dst_swa_ptrs);

  GlobalCacheSwaContext swa_ctx;
  swa_ctx.swa_block_ptrs = dst_swa_ptrs;
  swa_ctx.local_swa_block_idxs = {0, 1, 2, 3};
  swa_ctx.swa_block_byte_size = kSwaBlockByteSize;
  swa_ctx.swa_window_block_num = 1;
  swa_ctx.max_hit_token_num = token_ids.size() - 1;

  GlobalCacheSwaResult swa_result;
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, dst_kv_ptrs,
                                  matched_ranges, false, 0, &swa_ctx, &swa_result)
                  .OK());

  EXPECT_EQ(swa_result.swa_aligned_hit_len, static_cast<size_t>(2 * kBlockSize));
  EXPECT_EQ(swa_result.filled_block_idxs, (std::vector<size_t>{1}));
  ASSERT_EQ(matched_ranges.size(), 2u);
  EXPECT_EQ(matched_ranges[1], 2 * kBlockSize - 1);
}

// 本地没给出边界位置的 SWA 落点时，拉下来的内容无处可写，边界必须继续往前退。
TEST_F(MockConnectorSwaTest, MissingLocalSwaSlotTruncatesBoundary) {
  constexpr int kBlockNum = 4;
  auto token_ids = MakeTokens(kBlockNum);

  std::vector<std::unique_ptr<GpuBuffer>> kv_bufs, swa_bufs;
  std::vector<void*> kv_ptrs, swa_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0xA0, kv_bufs, kv_ptrs);
  AllocBuffers(kBlockNum, kSwaBlockByteSize, 0x50, swa_bufs, swa_ptrs);

  std::vector<int> ranges = {0, static_cast<int>(token_ids.size()) - 1};
  ASSERT_TRUE(
      connector_
          ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ranges, kv_ptrs)
          .OK());
  ASSERT_TRUE(
      connector_->PutSwaBlocks(token_ids, kTpRank, kLayerIndex, kBlockSize, kSwaBlockByteSize, {0, 1, 2, 3}, swa_ptrs)
          .OK());

  std::vector<std::unique_ptr<GpuBuffer>> dst_kv_bufs, dst_swa_bufs;
  std::vector<void*> dst_kv_ptrs, dst_swa_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0x00, dst_kv_bufs, dst_kv_ptrs);
  AllocBuffers(2, kSwaBlockByteSize, 0x00, dst_swa_bufs, dst_swa_ptrs);

  GlobalCacheSwaContext swa_ctx;
  swa_ctx.swa_block_ptrs = dst_swa_ptrs;
  swa_ctx.local_swa_block_idxs = {0, 1};  // block 2、3 没有本地 SWA 落点
  swa_ctx.swa_block_byte_size = kSwaBlockByteSize;
  swa_ctx.swa_window_block_num = 1;
  swa_ctx.max_hit_token_num = token_ids.size() - 1;

  GlobalCacheSwaResult swa_result;
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, dst_kv_ptrs,
                                  matched_ranges, false, 0, &swa_ctx, &swa_result)
                  .OK());

  EXPECT_EQ(swa_result.swa_aligned_hit_len, static_cast<size_t>(2 * kBlockSize));
  EXPECT_EQ(swa_result.filled_block_idxs, (std::vector<size_t>{1}));
}

// 完全没有 SWA 内容：边界退回起点，等价于没有全局命中。
TEST_F(MockConnectorSwaTest, NoSwaContentYieldsNoHit) {
  constexpr int kBlockNum = 4;
  auto token_ids = MakeTokens(kBlockNum);

  std::vector<std::unique_ptr<GpuBuffer>> kv_bufs;
  std::vector<void*> kv_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0xA0, kv_bufs, kv_ptrs);
  std::vector<int> ranges = {0, static_cast<int>(token_ids.size()) - 1};
  ASSERT_TRUE(
      connector_
          ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ranges, kv_ptrs)
          .OK());

  std::vector<std::unique_ptr<GpuBuffer>> dst_kv_bufs, dst_swa_bufs;
  std::vector<void*> dst_kv_ptrs, dst_swa_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0x00, dst_kv_bufs, dst_kv_ptrs);
  AllocBuffers(kBlockNum, kSwaBlockByteSize, 0x00, dst_swa_bufs, dst_swa_ptrs);

  GlobalCacheSwaContext swa_ctx;
  swa_ctx.swa_block_ptrs = dst_swa_ptrs;
  swa_ctx.local_swa_block_idxs = {0, 1, 2, 3};
  swa_ctx.swa_block_byte_size = kSwaBlockByteSize;
  swa_ctx.swa_window_block_num = 1;
  swa_ctx.max_hit_token_num = token_ids.size() - 1;

  GlobalCacheSwaResult swa_result;
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, dst_kv_ptrs,
                                  matched_ranges, false, 0, &swa_ctx, &swa_result)
                  .OK());

  EXPECT_EQ(swa_result.swa_aligned_hit_len, 0u);
  EXPECT_TRUE(matched_ranges.empty());
}

TEST_F(MockConnectorSwaTest, SwaContextWithoutResultReturnsError) {
  auto token_ids = MakeTokens(2);
  std::vector<std::unique_ptr<GpuBuffer>> bufs;
  std::vector<void*> ptrs;
  AllocBuffers(2, kBlockByteSize, 0x00, bufs, ptrs);

  GlobalCacheSwaContext swa_ctx;
  std::vector<int> matched_ranges;
  Status s = connector_->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ptrs,
                                       matched_ranges, false, 0, &swa_ctx, nullptr);
  EXPECT_FALSE(s.OK());
}

TEST_F(MockConnectorSwaTest, PutSwaBlocksRejectsBadArguments) {
  auto token_ids = MakeTokens(2);
  std::vector<std::unique_ptr<GpuBuffer>> bufs;
  std::vector<void*> ptrs;
  AllocBuffers(2, kSwaBlockByteSize, 0x50, bufs, ptrs);

  EXPECT_FALSE(
      connector_->PutSwaBlocks(token_ids, kTpRank, kLayerIndex, kBlockSize, /*swa_block_byte_size=*/0, {0, 1}, ptrs)
          .OK());
  EXPECT_FALSE(
      connector_->PutSwaBlocks(token_ids, kTpRank, kLayerIndex, kBlockSize, kSwaBlockByteSize, {0}, ptrs).OK());
  EXPECT_FALSE(
      connector_->PutSwaBlocks(token_ids, kTpRank, kLayerIndex, /*block_size=*/0, kSwaBlockByteSize, {0, 1}, ptrs)
          .OK());
}

// ==================== value 头部(64B) + 尾部 CRC32C(64B) 校验 ====================

// 直接往 mock store 里写原始 value，用于伪造「别的前缀的 KV 占了我的 key」「内容篡改」「截断」等场景。
class MockConnectorValueHeaderTest : public MockConnectorTest {
 protected:
  // 主 KV 某个 block 的 key（与 connector 内部同一套拼法）。
  std::string KvKeyFor(const std::vector<int>& token_ids, int block_idx) const {
    const size_t prefix_len = std::min(static_cast<size_t>(block_idx + 1) * kBlockSize, token_ids.size());
    uint8_t digest[kGcValueDigestBytes] = {0};
    const std::string hex = HashTokenPrefixWithDigest(token_ids.data(), prefix_len, digest);
    return MakeBlockKey(hex, kTpRank, connector_->pp_rank_, kLayerIndex, block_idx);
  }

  // SWA 某个 block 的 key（与 connector 内部同一套拼法）。
  std::string SwaKeyFor(const std::vector<int>& token_ids, size_t block_idx) const {
    const size_t prefix_len = std::min((block_idx + 1) * static_cast<size_t>(kBlockSize), token_ids.size());
    uint8_t digest[kGcValueDigestBytes] = {0};
    const std::string hex = HashTokenPrefixWithDigest(token_ids.data(), prefix_len, digest);
    return MakeSwaBlockKey(hex, kTpRank, connector_->pp_rank_, kLayerIndex, static_cast<int>(block_idx));
  }

  // 某个 block 前缀的完整 32 字节摘要。
  GcDigest DigestFor(const std::vector<int>& token_ids, int block_idx) const {
    const size_t prefix_len = std::min(static_cast<size_t>(block_idx + 1) * kBlockSize, token_ids.size());
    GcDigest digest{};
    HashTokenPrefixWithDigest(token_ids.data(), prefix_len, digest.data());
    return digest;
  }

  // 组装一条 [64B 头部 + payload + 64B 尾部] 的 value 并直接写进 mock store。
  void PutRawValue(const std::string& key, const GcDigest& digest, size_t payload_bytes, uint8_t payload_fill,
                   const GcValueMeta& meta = {1700000000123ULL, ParseIpv4NetworkOrder("30.221.161.249"), 3, 128}) {
    std::vector<char> value(GcValueBytes(payload_bytes), static_cast<char>(payload_fill));
    FillGcValue(value.data(), payload_bytes, digest.data(), meta);
    ASSERT_EQ(connector_->store_->put(key.c_str(), value.data(), value.size()), 0);
  }

  bool StoreHas(const std::string& key) const { return connector_->store_->is_exist(key.c_str()) == 1; }

  int64_t StoreSize(const std::string& key) const { return connector_->store_->get_size(key.c_str()); }
};

// RFC 3720 标准测试向量与硬件/软件一致性校验。
TEST(Crc32cTest, KnownVectorsAndHardwareMatchesSoftware) {
  const char* digits = "123456789";
  EXPECT_EQ(Crc32cSoftware(digits, 9), 0xe3069283u);
  EXPECT_EQ(Crc32c(digits, 9), 0xe3069283u);

  uint8_t zeros[32] = {};
  EXPECT_EQ(Crc32cSoftware(zeros, 32), 0x8a9136aau);
  EXPECT_EQ(Crc32c(zeros, 32), 0x8a9136aau);

  uint8_t ones[32];
  std::memset(ones, 0xFF, sizeof(ones));
  EXPECT_EQ(Crc32cSoftware(ones, 32), 0x62a8ab43u);
  EXPECT_EQ(Crc32c(ones, 32), 0x62a8ab43u);

  uint8_t inc[32];
  uint8_t dec[32];
  for (int i = 0; i < 32; ++i) {
    inc[i] = static_cast<uint8_t>(i);
    dec[i] = static_cast<uint8_t>(31 - i);
  }
  EXPECT_EQ(Crc32c(inc, 32), 0x46dd794eu);
  EXPECT_EQ(Crc32c(dec, 32), 0x113fdb5cu);

  // 覆盖任意非对齐偏移与非 8 整除长度（含 64 + 412160 实测块大小）。
  std::vector<uint8_t> buf(64 + 412160 + 32);
  for (size_t i = 0; i < buf.size(); ++i) {
    buf[i] = static_cast<uint8_t>(i * 131u + 7u);
  }
  const size_t lengths[] = {0, 1, 2, 3, 7, 8, 9, 15, 16, 63, 64, 65, 127, 1027, 412160 + 64};
  for (size_t off = 0; off < 16; ++off) {
    for (size_t n : lengths) {
      EXPECT_EQ(Crc32c(buf.data() + off, n), Crc32cSoftware(buf.data() + off, n))
          << "off=" << off << " len=" << n;
    }
  }

  // 分段 init_crc 累加应与一次性全量计算一致（跨大块与 3 路分块边界）。
  const uint32_t part1 = Crc32c(buf.data(), 123);
  const uint32_t part2 = Crc32c(buf.data() + 123, 500, part1);
  EXPECT_EQ(part2, Crc32c(buf.data(), 623));
  const uint32_t big_p1 = Crc32c(buf.data(), 50000);
  const uint32_t big_p2 = Crc32c(buf.data() + 50000, 60000, big_p1);
  EXPECT_EQ(big_p2, Crc32c(buf.data(), 110000));
  EXPECT_EQ(Crc32c(nullptr, 100, 0x12345678u), 0x12345678u);
}

// 正确性红线：单线程 3 路 CRC32C 必须与单路硬件实现、slice-by-8 软件实现逐字节等价。
TEST(Crc32cTest, SingleWayEqualsThreeWayEqualsSoftware) {
  std::vector<uint8_t> buf(412160 + 128);
  for (size_t i = 0; i < buf.size(); ++i) {
    buf[i] = static_cast<uint8_t>((i * 223u + 19u) ^ (i >> 5));
  }
  const size_t lengths[] = {0,     1,     2,     3,     7,     8,      9,      15,     16,     63,     64,
                            65,    127,   1027,  8191,  8192,  8193,   24575,  24576,  24577,  49151,  49152,
                            49153, 412160, 412160 + 64};
  const uint32_t init_crcs[] = {0u, 0x12345678u};
  for (uint32_t init_crc : init_crcs) {
    for (size_t off = 0; off < 16; ++off) {
      for (size_t n : lengths) {
        const uint8_t* ptr = buf.data() + off;
        const uint32_t three_way = Crc32c(ptr, n, init_crc);
        const uint32_t single_way = Crc32cSingleWay(ptr, n, init_crc);
        const uint32_t software = Crc32cSoftware(ptr, n, init_crc);
        EXPECT_EQ(three_way, single_way) << "init=" << init_crc << " off=" << off << " len=" << n;
        EXPECT_EQ(three_way, software) << "init=" << init_crc << " off=" << off << " len=" << n;
      }
    }
  }
}

// value 布局为 64B 头 + payload + 64B 尾（总开销 128B），头部带摘要与写入元信息，尾部带 CRC32C。
TEST_F(MockConnectorValueHeaderTest, StoredValueCarriesRawDigestHeader) {
  std::vector<int> token_ids = {10, 20, 30, 40};
  GpuBuffer src(kBlockByteSize);
  std::vector<uint8_t> payload(kBlockByteSize, 0x5A);
  src.Upload(payload.data());
  std::vector<void*> ptrs = {src.ptr()};
  ASSERT_TRUE(connector_
                  ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                         {0, static_cast<int>(token_ids.size()) - 1}, ptrs)
                  .OK());

  const std::string key = KvKeyFor(token_ids, 0);
  ASSERT_TRUE(StoreHas(key));

  // 64B 头 + 64B 尾 = 128B 总开销（412,160B → 412,288B 与 64B 步长自然对齐）；摘要为 32 字节原始二进制。
  EXPECT_EQ(kGcValueDigestBytes, 32u);
  EXPECT_EQ(kGcValueHeaderBytes, 64u);
  EXPECT_EQ(kGcValueTrailerBytes, 64u);
  EXPECT_EQ(kGcValueOverheadBytes, 128u);
  EXPECT_EQ(GcValueBytes(412160), 412288u);
  EXPECT_EQ(GcStagingStrideBytes(GcValueBytes(412160)), 412288u);
  EXPECT_EQ(StoreSize(key), static_cast<int64_t>(kBlockByteSize + 128));

  std::vector<char> raw(GcValueBytes(kBlockByteSize));
  ASSERT_EQ(connector_->store_->get_into(key.c_str(), reinterpret_cast<uintptr_t>(raw.data()), raw.size()),
            static_cast<int64_t>(raw.size()));

  const GcDigest expected = DigestFor(token_ids, 0);
  GcValueCheckDetail detail{};
  EXPECT_EQ(CheckGcValue(raw.data(), raw.size(), kBlockByteSize, expected.data(), &detail),
            GcValueCheckResult::kOk);
  EXPECT_TRUE(detail.header_valid);
  EXPECT_TRUE(detail.digest_ok);
  EXPECT_TRUE(detail.trailer_valid);
  EXPECT_EQ(detail.expect_crc, detail.got_crc);

  // 头部字段：64B KGC2 + version=2 + 32B 原始摘要 + 写入元信息。
  GcValueHeader header{};
  std::memcpy(&header, raw.data(), sizeof(header));
  EXPECT_EQ(header.magic, kGcValueMagic);
  EXPECT_EQ(header.version, kGcValueVersion);
  EXPECT_EQ(header.reserved0, 0u);
  EXPECT_EQ(header.reserved1, 0u);
  EXPECT_EQ(std::memcmp(header.digest, expected.data(), kGcValueDigestBytes), 0);
  EXPECT_GT(header.ts_ms, 0u);
  EXPECT_NE(header.ip, 0u);
  EXPECT_EQ(header.req_len, token_ids.size());

  // 尾部字段：64B KGCT + CRC32C(head + payload) + 56B reserved(0)。
  GcValueTrailer trailer{};
  std::memcpy(&trailer, raw.data() + kGcValueHeaderBytes + kBlockByteSize, sizeof(trailer));
  EXPECT_EQ(trailer.magic, kGcTrailerMagic);
  EXPECT_EQ(trailer.crc32c, Crc32c(raw.data(), kGcValueHeaderBytes + kBlockByteSize));
  for (uint8_t b : trailer.reserved) {
    EXPECT_EQ(b, 0u);
  }

  // 数据体逐字节一致，且落在 64B 头部之后。
  EXPECT_EQ(std::memcmp(raw.data() + kGcValueHeaderBytes, payload.data(), kBlockByteSize), 0);
}

// 头部被篡改（摘要不对）→ 判 miss，且不下发设备。
TEST_F(MockConnectorValueHeaderTest, TamperedDigestTreatedAsMiss) {
  std::vector<int> token_ids = {7, 8, 9, 10};
  const std::string key = KvKeyFor(token_ids, 0);
  GcDigest wrong = DigestFor(token_ids, 0);
  wrong[0] ^= 0xFF;  // 篡改一个字节
  PutRawValue(key, wrong, kBlockByteSize, 0xEE);

  GpuBuffer dst(kBlockByteSize);
  std::vector<uint8_t> sentinel(kBlockByteSize, 0x11);
  dst.Upload(sentinel.data());
  std::vector<void*> ptrs = {dst.ptr()};
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ptrs,
                                  matched_ranges)
                  .OK());
  EXPECT_TRUE(matched_ranges.empty()) << "摘要不匹配必须按 miss 处理";

  std::vector<uint8_t> readback(kBlockByteSize);
  dst.Download(readback.data());
  EXPECT_EQ(readback, sentinel) << "校验失败时绝不能把 value 拷进显存";
}

// payload 内容篡改（头部与摘要均合法）→ CRC32C 检出 crc_mismatch，日志带全写入方字段，显存不写入。
TEST_F(MockConnectorValueHeaderTest, TamperedPayloadDetectedByCrcTreatedAsMiss) {
  std::vector<int> token_ids = {11, 22, 33, 44};
  const std::string key = KvKeyFor(token_ids, 0);
  const GcDigest expected = DigestFor(token_ids, 0);
  const GcValueMeta meta{1765064467312ULL, ParseIpv4NetworkOrder("30.221.161.249"), 3, 30144};

  std::vector<char> raw(GcValueBytes(kBlockByteSize), static_cast<char>(0x5A));
  FillGcValue(raw.data(), kBlockByteSize, expected.data(), meta);
  // 篡改 payload 中间 1 个字节（头部与摘要完全不动）。
  raw[kGcValueHeaderBytes + 128] ^= 0x01;
  ASSERT_EQ(connector_->store_->put(key.c_str(), raw.data(), raw.size()), 0);

  GcValueCheckDetail detail{};
  EXPECT_EQ(CheckGcValue(raw.data(), raw.size(), kBlockByteSize, expected.data(), &detail),
            GcValueCheckResult::kCrcMismatch);
  EXPECT_TRUE(detail.header_valid);
  EXPECT_TRUE(detail.digest_ok);
  EXPECT_TRUE(detail.trailer_valid);
  EXPECT_NE(detail.expect_crc, detail.got_crc);
  EXPECT_EQ(detail.executor_id, 3);
  EXPECT_EQ(detail.req_len, 30144u);
  EXPECT_EQ(FormatIpv4(detail.ip), "30.221.161.249");

  const std::string bad_log = FormatGcValueBadLog("kv", key, detail);
  EXPECT_NE(bad_log.find("reason=crc_mismatch"), std::string::npos);
  EXPECT_NE(bad_log.find("expect_crc=0x"), std::string::npos);
  EXPECT_NE(bad_log.find("got_crc=0x"), std::string::npos);
  EXPECT_NE(bad_log.find("digest_ok=1"), std::string::npos);
  EXPECT_NE(bad_log.find("ip=30.221.161.249"), std::string::npos);
  EXPECT_NE(bad_log.find("executor=3"), std::string::npos);
  EXPECT_NE(bad_log.find("req_len=30144"), std::string::npos);
  EXPECT_NE(bad_log.find("ts="), std::string::npos);

  GpuBuffer dst(kBlockByteSize);
  std::vector<uint8_t> sentinel(kBlockByteSize, 0x33);
  dst.Upload(sentinel.data());
  std::vector<void*> ptrs = {dst.ptr()};
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ptrs,
                                  matched_ranges)
                  .OK());
  EXPECT_TRUE(matched_ranges.empty()) << "CRC 不匹配必须按 miss 处理";

  std::vector<uint8_t> readback(kBlockByteSize);
  dst.Download(readback.data());
  EXPECT_EQ(readback, sentinel) << "CRC 校验失败时绝不能把 value 拷进显存";
}

// 头部写入信息（如 ts_ms）被篡改，同样触发 crc_mismatch，防止读出不可信写入方信息。
TEST_F(MockConnectorValueHeaderTest, TamperedHeaderMetaDetectedByCrc) {
  std::vector<int> token_ids = {21, 22, 23, 24};
  const GcDigest expected = DigestFor(token_ids, 0);
  const GcValueMeta meta{1765064467312ULL, ParseIpv4NetworkOrder("10.0.0.1"), 2, 4};

  std::vector<char> raw(GcValueBytes(kBlockByteSize), static_cast<char>(0x6B));
  FillGcValue(raw.data(), kBlockByteSize, expected.data(), meta);
  // 改写 ts_ms（offset 40）1 个字节。
  raw[40] ^= 0x01;

  GcValueCheckDetail detail{};
  EXPECT_EQ(CheckGcValue(raw.data(), raw.size(), kBlockByteSize, expected.data(), &detail),
            GcValueCheckResult::kCrcMismatch);
  EXPECT_TRUE(detail.digest_ok);
}

// 尾部 magic 损坏与 value 截断均能检出并判 miss。
TEST_F(MockConnectorValueHeaderTest, TamperedTrailerMagicAndTruncatedValueTreatedAsMiss) {
  std::vector<int> token_ids = {31, 32, 33, 34};
  const std::string key = KvKeyFor(token_ids, 0);
  const GcDigest expected = DigestFor(token_ids, 0);
  const GcValueMeta meta{1765064467312ULL, ParseIpv4NetworkOrder("10.0.0.2"), 1, 4};

  std::vector<char> raw(GcValueBytes(kBlockByteSize), static_cast<char>(0x7C));
  FillGcValue(raw.data(), kBlockByteSize, expected.data(), meta);
  // 破坏尾部 magic 后校验 kTrailerMagicMismatch。
  std::vector<char> bad_magic = raw;
  bad_magic[kGcValueHeaderBytes + kBlockByteSize] ^= 0xFF;
  GcValueCheckDetail detail{};
  EXPECT_EQ(CheckGcValue(bad_magic.data(), bad_magic.size(), kBlockByteSize, expected.data(), &detail),
            GcValueCheckResult::kTrailerMagicMismatch);

  // detail=nullptr 与超长/截断/不足头部均须正确处理。
  EXPECT_EQ(CheckGcValue(raw.data(), raw.size(), kBlockByteSize, expected.data(), nullptr), GcValueCheckResult::kOk);
  EXPECT_EQ(CheckGcValue(raw.data(), raw.size() + 1, kBlockByteSize, expected.data(), &detail),
            GcValueCheckResult::kSizeMismatch);
  EXPECT_EQ(CheckGcValue(raw.data(), 16, kBlockByteSize, expected.data(), &detail), GcValueCheckResult::kSizeMismatch);
  EXPECT_EQ(GcStagingStrideBytes(GcValueBytes(412160)) % 64u, 0u);
  EXPECT_EQ(GcStagingStrideBytes(GcValueBytes(1027)) % 64u, 0u);

  // 截断 1 字节仍应保留头部的写入方元信息供日志溯源。
  EXPECT_EQ(CheckGcValue(raw.data(), raw.size() - 1, kBlockByteSize, expected.data(), &detail),
            GcValueCheckResult::kSizeMismatch);
  EXPECT_TRUE(detail.header_valid);
  EXPECT_EQ(detail.executor_id, 1);

  ASSERT_EQ(connector_->store_->put(key.c_str(), raw.data(), raw.size() - 1), 0);
  GpuBuffer dst(kBlockByteSize);
  std::vector<uint8_t> sentinel(kBlockByteSize, 0x55);
  dst.Upload(sentinel.data());
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, {dst.ptr()},
                                  matched_ranges)
                  .OK());
  EXPECT_TRUE(matched_ranges.empty());
}

// 非 8 整除 payload 长度：全量覆盖尾部剩余字节，写入读回与篡改检出均正确。
TEST_F(MockConnectorValueHeaderTest, NonEightByteAlignedPayloadWorksEndToEnd) {
  constexpr size_t kOddBytes = 1027;
  std::vector<int> token_ids = {41, 42, 43, 44};
  GpuBuffer src(kOddBytes);
  std::vector<uint8_t> payload(kOddBytes);
  for (size_t i = 0; i < kOddBytes; ++i) {
    payload[i] = static_cast<uint8_t>((i * 37u + 3u) & 0xFFu);
  }
  src.Upload(payload.data());
  ASSERT_TRUE(connector_
                  ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kOddBytes,
                                         {0, static_cast<int>(token_ids.size()) - 1}, {src.ptr()})
                  .OK());

  const std::string key = KvKeyFor(token_ids, 0);
  EXPECT_EQ(StoreSize(key), static_cast<int64_t>(GcValueBytes(kOddBytes)));

  GpuBuffer dst(kOddBytes);
  dst.Clear();
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kOddBytes, {dst.ptr()},
                                  matched_ranges)
                  .OK());
  ASSERT_EQ(matched_ranges.size(), 2u);
  std::vector<uint8_t> readback(kOddBytes);
  dst.Download(readback.data());
  EXPECT_EQ(readback, payload);

  // 篡改最后 1 字节（落在非 8 对齐长尾内），必须触发 crc_mismatch。
  std::vector<char> raw(GcValueBytes(kOddBytes));
  ASSERT_EQ(connector_->store_->get_into(key.c_str(), reinterpret_cast<uintptr_t>(raw.data()), raw.size()),
            static_cast<int64_t>(raw.size()));
  raw[kGcValueHeaderBytes + kOddBytes - 1] ^= 0x80;
  ASSERT_EQ(connector_->store_->put(key.c_str(), raw.data(), raw.size()), 0);
  matched_ranges.clear();
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kOddBytes, {dst.ptr()},
                                  matched_ranges)
                  .OK());
  EXPECT_TRUE(matched_ranges.empty());
}

// KSANA_EXECUTOR_ID 与 MC_TCP_BIND_ADDRESS 写入头部，可被读回验证。
TEST_F(MockConnectorValueHeaderTest, WriterMetadataCapturedInHeader) {
  TempDir meta_dir;
  setenv("KSANA_EXECUTOR_ID", "7", 1);
  setenv("MC_TCP_BIND_ADDRESS", "10.20.30.40", 1);
  MooncakeMockConnector writer;
  GlobalCacheConnectorConfig cfg;
  cfg.backend_type = "mooncake-mock";
  cfg.service_endpoint = meta_dir.path();
  ASSERT_TRUE(writer.Initialize(cfg).OK());
  unsetenv("KSANA_EXECUTOR_ID");
  unsetenv("MC_TCP_BIND_ADDRESS");

  std::vector<int> token_ids = {61, 62, 63, 64};
  GpuBuffer src(kBlockByteSize);
  ASSERT_TRUE(writer
                  .PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, {0, 3},
                                        {src.ptr()})
                  .OK());

  const std::string key = KvKeyFor(token_ids, 0);
  std::vector<char> raw(GcValueBytes(kBlockByteSize));
  ASSERT_EQ(writer.store_->get_into(key.c_str(), reinterpret_cast<uintptr_t>(raw.data()), raw.size()),
            static_cast<int64_t>(raw.size()));

  GcValueHeader header{};
  std::memcpy(&header, raw.data(), sizeof(header));
  EXPECT_EQ(header.executor_id, 7);
  EXPECT_EQ(FormatIpv4(header.ip), "10.20.30.40");
  EXPECT_EQ(header.req_len, 4u);
  EXPECT_GT(header.ts_ms, 0u);
  writer.Shutdown();
}

// 截短 key 冲突：别的前缀的 KV 占着同一个 key，完整摘要对不上 → miss。
// 这正是把 KSANA_GLOBAL_CACHE_HASH_HEX_LEN 设短后要防的场景：冲突退化成 miss，而不是脏数据。
TEST_F(MockConnectorValueHeaderTest, TruncatedKeyCollisionTreatedAsMiss) {
  std::vector<int> mine = {10, 20, 30, 40};
  std::vector<int> other = {99, 98, 97, 96};  // 前缀不同 → 截短 hash 可能相同 → key 相同
  const std::string key = KvKeyFor(mine, 0);
  // 把「别的前缀的 KV」放在我的 key 下：key 一样，value 头部的完整摘要属于 other。
  PutRawValue(key, DigestFor(other, 0), kBlockByteSize, 0xEE);

  GpuBuffer dst(kBlockByteSize);
  std::vector<uint8_t> sentinel(kBlockByteSize, 0x22);
  dst.Upload(sentinel.data());
  std::vector<void*> ptrs = {dst.ptr()};
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(mine, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ptrs,
                                  matched_ranges)
                  .OK());
  EXPECT_TRUE(matched_ranges.empty()) << "key 撞了别的前缀时必须 miss";

  std::vector<uint8_t> readback(kBlockByteSize);
  dst.Download(readback.data());
  EXPECT_EQ(readback, sentinel) << "冲突时绝不能把别人的 KV 当自己的用";
}

// 旧格式条目（value 里没有头部，长度只有 block_byte_size）→ 长度不足 → miss，且不越界读。
TEST_F(MockConnectorValueHeaderTest, LegacyValueWithoutHeaderTreatedAsMiss) {
  std::vector<int> token_ids = {1, 2, 3, 4};
  const std::string key = KvKeyFor(token_ids, 0);
  std::vector<char> legacy(kBlockByteSize, static_cast<char>(0x33));
  ASSERT_EQ(connector_->store_->put(key.c_str(), legacy.data(), legacy.size()), 0);

  GpuBuffer dst(kBlockByteSize);
  std::vector<uint8_t> sentinel(kBlockByteSize, 0x44);
  dst.Upload(sentinel.data());
  std::vector<void*> ptrs = {dst.ptr()};
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ptrs,
                                  matched_ranges)
                  .OK());
  EXPECT_TRUE(matched_ranges.empty()) << "旧格式条目必须按 miss 处理";
}

// SWA 路径同样校验：摘要不匹配或 CRC 篡改 → 整体放弃扩展，SWA 落点不被写入。
TEST_F(MockConnectorValueHeaderTest, SwaDigestMismatchDropsExtension) {
  constexpr int kBlockNum = 4;
  constexpr size_t kSwaBytes = 2048;
  std::vector<int> token_ids(static_cast<size_t>(kBlockNum) * kBlockSize);
  for (size_t i = 0; i < token_ids.size(); ++i) {
    token_ids[i] = static_cast<int>(i + 1);
  }
  std::vector<int> other(token_ids.size());
  for (size_t i = 0; i < other.size(); ++i) {
    other[i] = 1000 + static_cast<int>(i);  // 另一个前缀，摘要必然不同
  }

  // 主 KV 正常写入 4 块。
  std::vector<std::unique_ptr<GpuBuffer>> kv_bufs;
  std::vector<void*> kv_ptrs;
  for (int i = 0; i < kBlockNum; ++i) {
    kv_bufs.emplace_back(std::make_unique<GpuBuffer>(kBlockByteSize));
    kv_ptrs.push_back(kv_bufs.back()->ptr());
    std::vector<uint8_t> data(kBlockByteSize, static_cast<uint8_t>(0xA0 + i));
    kv_bufs.back()->Upload(data.data());
  }
  ASSERT_TRUE(connector_
                  ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                         {0, static_cast<int>(token_ids.size()) - 1}, kv_ptrs)
                  .OK());

  // SWA block 1、2 用「别的前缀的完整摘要」伪造，模拟 key 冲突。
  PutRawValue(SwaKeyFor(token_ids, 1), DigestFor(other, 1), kSwaBytes, 0x77);
  PutRawValue(SwaKeyFor(token_ids, 2), DigestFor(other, 2), kSwaBytes, 0x77);

  std::vector<std::unique_ptr<GpuBuffer>> dst_kv_bufs, dst_swa_bufs;
  std::vector<void*> dst_kv_ptrs, dst_swa_ptrs;
  for (int i = 0; i < kBlockNum; ++i) {
    dst_kv_bufs.emplace_back(std::make_unique<GpuBuffer>(kBlockByteSize));
    dst_kv_ptrs.push_back(dst_kv_bufs.back()->ptr());
    dst_kv_bufs.back()->Clear();
    dst_swa_bufs.emplace_back(std::make_unique<GpuBuffer>(kSwaBytes));
    dst_swa_ptrs.push_back(dst_swa_bufs.back()->ptr());
    dst_swa_bufs.back()->Clear();
  }

  GlobalCacheSwaContext swa_ctx;
  swa_ctx.swa_block_ptrs = dst_swa_ptrs;
  swa_ctx.local_swa_block_idxs = {0, 1, 2, 3};
  swa_ctx.swa_block_byte_size = kSwaBytes;
  swa_ctx.swa_window_block_num = 2;
  swa_ctx.max_hit_token_num = token_ids.size() - 1;

  GlobalCacheSwaResult swa_result;
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, dst_kv_ptrs,
                                  matched_ranges, false, 0, &swa_ctx, &swa_result)
                  .OK());
  EXPECT_EQ(swa_result.swa_aligned_hit_len, 0u) << "SWA 摘要不匹配时必须放弃扩展";
  EXPECT_TRUE(swa_result.filled_block_idxs.empty());
  EXPECT_TRUE(matched_ranges.empty());

  std::vector<uint8_t> readback(kSwaBytes);
  for (size_t idx : {1u, 2u}) {
    dst_swa_bufs[idx]->Download(readback.data());
    EXPECT_EQ(readback, std::vector<uint8_t>(kSwaBytes, 0)) << "校验失败时不得写 SWA 落点, idx=" << idx;
  }

  // SWA 摘要合法但 payload 被篡改 → CRC32C 检出并放弃扩展。
  std::vector<char> swa_raw(GcValueBytes(kSwaBytes), static_cast<char>(0x66));
  FillGcValue(swa_raw.data(), kSwaBytes, DigestFor(token_ids, 1).data(),
              {1765064467312ULL, ParseIpv4NetworkOrder("30.221.161.249"), 1, 16});
  swa_raw[kGcValueHeaderBytes + 64] ^= 0x01;
  ASSERT_EQ(connector_->store_->put(SwaKeyFor(token_ids, 1).c_str(), swa_raw.data(), swa_raw.size()), 0);
  PutRawValue(SwaKeyFor(token_ids, 2), DigestFor(token_ids, 2), kSwaBytes, 0x66);
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, dst_kv_ptrs,
                                  matched_ranges, false, 0, &swa_ctx, &swa_result)
                  .OK());
  EXPECT_EQ(swa_result.swa_aligned_hit_len, 0u) << "SWA CRC 不匹配时必须放弃扩展";
  EXPECT_TRUE(swa_result.filled_block_idxs.empty());
  EXPECT_TRUE(matched_ranges.empty());
}

// BadValue 日志必须打齐 value_digest / expect_digest（64 位原文）、写方 req_len 与读侧 in_len。
TEST_F(MockConnectorValueHeaderTest, BadValueReadLogIncludesFullDigestAndLengths) {
  std::vector<int> mine = {10, 20, 30, 40, 50, 60, 70, 80};
  std::vector<int> other = {99, 98, 97, 96};
  const std::string key = KvKeyFor(mine, 0);
  const GcDigest expected = DigestFor(mine, 0);
  const GcDigest stored = DigestFor(other, 0);

  std::vector<char> raw(GcValueBytes(kBlockByteSize), static_cast<char>(0xEE));
  FillGcValue(raw.data(), kBlockByteSize, stored.data(),
              {1765064467312ULL, ParseIpv4NetworkOrder("30.221.161.249"), 5, 128});

  GcValueCheckDetail detail{};
  EXPECT_EQ(CheckGcValue(raw.data(), raw.size(), kBlockByteSize, expected.data(), &detail),
            GcValueCheckResult::kDigestMismatch);
  ASSERT_TRUE(detail.header_valid);
  EXPECT_FALSE(detail.digest_ok);

  char stored_hex[kGcValueDigestBytes * 2 + 1] = {0};
  char expect_hex[kGcValueDigestBytes * 2 + 1] = {0};
  GcDigestToHexString(stored.data(), stored_hex);
  GcDigestToHexString(expected.data(), expect_hex);

  const std::string kv_log = FormatGcValueBadReadLog("kv", key, detail, mine.size());
  EXPECT_NE(kv_log.find("[GC-VALUE-BAD] tag=kv reason=digest_mismatch"), std::string::npos);
  EXPECT_NE(kv_log.find(std::string("value_digest=") + stored_hex), std::string::npos);
  EXPECT_NE(kv_log.find(std::string("expect_digest=") + expect_hex), std::string::npos);
  EXPECT_NE(kv_log.find("req_len=128"), std::string::npos);
  EXPECT_NE(kv_log.find("in_len=8"), std::string::npos);
  EXPECT_EQ(kv_log.find("block_overflow="), std::string::npos);
  EXPECT_EQ(kv_log.find(" block="), std::string::npos);

  const std::string swa_log = FormatGcValueBadReadLog("swa", SwaKeyFor(mine, 1), detail, mine.size());
  EXPECT_NE(swa_log.find("tag=swa"), std::string::npos);
  EXPECT_NE(swa_log.find("in_len=8"), std::string::npos);
}

// 统计 StoreBatchIsExist：用于断言 Query 路径主 KV 不重复 Exist。
class CountingExistMockConnector : public MooncakeMockConnector {
 public:
  int kv_exist_calls = 0;
  int skv_exist_calls = 0;

  void ResetExistCounts() {
    kv_exist_calls = 0;
    skv_exist_calls = 0;
  }

 protected:
  std::vector<bool> StoreBatchIsExist(const std::vector<std::string>& keys) override {
    for (const auto& key : keys) {
      if (key.rfind("skv2_", 0) == 0) {
        ++skv_exist_calls;
      } else if (key.rfind("kv2_", 0) == 0) {
        ++kv_exist_calls;
      }
    }
    return MooncakeMockConnector::StoreBatchIsExist(keys);
  }
};

class CountingSwaConnectorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    connector_ = std::make_unique<CountingExistMockConnector>();
    GlobalCacheConnectorConfig config;
    config.backend_type = "mooncake-mock";
    config.service_endpoint = tmpdir_.path();
    ASSERT_TRUE(connector_->Initialize(config).OK());
  }

  void TearDown() override {
    if (connector_) {
      connector_->Shutdown();
    }
  }

  static std::vector<int> MakeTokens(int block_num) {
    std::vector<int> token_ids(static_cast<size_t>(block_num) * kBlockSize);
    for (size_t i = 0; i < token_ids.size(); ++i) {
      token_ids[i] = static_cast<int>(i + 1);
    }
    return token_ids;
  }

  void AllocBuffers(int block_num, size_t byte_size, uint8_t fill_base, std::vector<std::unique_ptr<GpuBuffer>>& bufs,
                    std::vector<void*>& ptrs) {
    for (int i = 0; i < block_num; ++i) {
      bufs.emplace_back(std::make_unique<GpuBuffer>(byte_size));
      ptrs.push_back(bufs.back()->ptr());
      std::vector<uint8_t> data(byte_size, static_cast<uint8_t>(fill_base + i));
      bufs.back()->Upload(data.data());
    }
  }

  TempDir tmpdir_;
  std::unique_ptr<CountingExistMockConnector> connector_;

  static constexpr int kBlockSize = 4;
  static constexpr size_t kBlockByteSize = 1024;
  static constexpr size_t kSwaBlockByteSize = 2048;
  static constexpr int kTpSize = 1;
  static constexpr int kTpRank = 0;
  static constexpr int kLayerIndex = 0;
};

// 测试子类：对奇数 block 注入「跨请求错位 digest」，用于端到端验证写前自检拒写与计数。
class MismatchedPutGuardMockConnector : public MooncakeMockConnector {
 public:
  int transformed_blocks = 0;

  std::vector<bool> CheckStoredKeys(const std::vector<std::string>& keys) { return StoreBatchIsExist(keys); }

 protected:
  void TransformPutBlockMetaForTest(int block_idx, std::string& key, GcDigest& digest) override {
    (void)key;
    ++transformed_blocks;
    if ((block_idx % 2) == 1) {
      digest[0] ^= 0xFF;  // 模拟 key 与 value digest 不同源的篡改/错位样本
    }
  }
};

// 写前语义自检端到端验证：key/digest 不同源的 block 必须被拒写、绝不落库，其余合法块正常写入。
TEST_F(CountingSwaConnectorTest, PutGuardRejectsMismatchedDigestWithoutWrite) {
  TempDir guard_tmp;
  MismatchedPutGuardMockConnector guard_conn;
  GlobalCacheConnectorConfig cfg;
  cfg.backend_type = "mooncake-mock";
  cfg.service_endpoint = guard_tmp.path();
  ASSERT_TRUE(guard_conn.Initialize(cfg).OK());

  constexpr int kBlockNum = 4;
  auto token_ids = MakeTokens(kBlockNum);
  std::vector<std::unique_ptr<GpuBuffer>> kv_bufs;
  std::vector<void*> kv_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0x30, kv_bufs, kv_ptrs);

  std::vector<int> ranges = {0, static_cast<int>(token_ids.size()) - 1};
  int put_ok = -1;
  ASSERT_TRUE(guard_conn
                  .PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ranges,
                                        kv_ptrs, &put_ok)
                  .OK());
  EXPECT_EQ(guard_conn.transformed_blocks, 4);
  EXPECT_EQ(put_ok, 2);  // 仅偶块（0, 2）入库，奇块（1, 3）被写前自检拦下

  std::vector<std::string> hashes;
  HashTokenPrefixesIncremental(token_ids.data(), static_cast<int>(token_ids.size()), kBlockSize, 0, kBlockNum, hashes);
  ASSERT_EQ(hashes.size(), 4u);
  std::vector<std::string> expected_keys;
  for (int i = 0; i < kBlockNum; ++i) {
    expected_keys.push_back(MakeBlockKey(hashes[i], kTpRank, 0, kLayerIndex, i));
  }
  const std::vector<bool> stored = guard_conn.CheckStoredKeys(expected_keys);
  ASSERT_EQ(stored.size(), 4u);
  EXPECT_TRUE(stored[0]);
  EXPECT_FALSE(stored[1]);
  EXPECT_TRUE(stored[2]);
  EXPECT_FALSE(stored[3]);

  EXPECT_TRUE(guard_conn.Shutdown().OK());
}

// 契约：SWA Query 时主 KV Exist 只扫候选块一次（不应在 Align 后再扫一遍）。
TEST_F(CountingSwaConnectorTest, SwaQueryMainKvExistOnce) {
  constexpr int kBlockNum = 4;
  auto token_ids = MakeTokens(kBlockNum);

  std::vector<std::unique_ptr<GpuBuffer>> kv_bufs, swa_bufs;
  std::vector<void*> kv_ptrs, swa_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0xA0, kv_bufs, kv_ptrs);
  AllocBuffers(kBlockNum, kSwaBlockByteSize, 0x50, swa_bufs, swa_ptrs);

  std::vector<int> ranges = {0, static_cast<int>(token_ids.size()) - 1};
  ASSERT_TRUE(
      connector_
          ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ranges, kv_ptrs)
          .OK());
  ASSERT_TRUE(
      connector_->PutSwaBlocks(token_ids, kTpRank, kLayerIndex, kBlockSize, kSwaBlockByteSize, {0, 1, 2, 3}, swa_ptrs)
          .OK());

  std::vector<std::unique_ptr<GpuBuffer>> dst_kv_bufs, dst_swa_bufs;
  std::vector<void*> dst_kv_ptrs, dst_swa_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0x00, dst_kv_bufs, dst_kv_ptrs);
  AllocBuffers(kBlockNum, kSwaBlockByteSize, 0x00, dst_swa_bufs, dst_swa_ptrs);

  GlobalCacheSwaContext swa_ctx;
  swa_ctx.swa_block_ptrs = dst_swa_ptrs;
  swa_ctx.local_swa_block_idxs = {0, 1, 2, 3};
  swa_ctx.swa_block_byte_size = kSwaBlockByteSize;
  swa_ctx.swa_window_block_num = 2;
  // seq-1 → exist_end=3；若重复查主 KV，kv_exist_calls 会变成 6。
  swa_ctx.max_hit_token_num = token_ids.size() - 1;

  connector_->ResetExistCounts();
  GlobalCacheSwaResult swa_result;
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, dst_kv_ptrs,
                                  matched_ranges, false, 0, &swa_ctx, &swa_result)
                  .OK());

  EXPECT_EQ(swa_result.swa_aligned_hit_len, static_cast<size_t>(3 * kBlockSize));
  EXPECT_EQ(connector_->kv_exist_calls, 3);
  EXPECT_EQ(connector_->skv_exist_calls, 3);
  ASSERT_EQ(matched_ranges.size(), 2u);
  EXPECT_EQ(matched_ranges[1], 3 * kBlockSize - 1);
}

// start_block>0：窗口内 idx<start_block 视为本地已保证，无需全局 SWA；主 KV 只查 [start, exist_end)。
TEST_F(CountingSwaConnectorTest, SwaWithLocalCachedLenSkipsLocalWindowSlots) {
  constexpr int kBlockNum = 4;
  auto token_ids = MakeTokens(kBlockNum);

  std::vector<std::unique_ptr<GpuBuffer>> kv_bufs, swa_bufs;
  std::vector<void*> kv_ptrs, swa_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0xA0, kv_bufs, kv_ptrs);
  AllocBuffers(kBlockNum, kSwaBlockByteSize, 0x50, swa_bufs, swa_ptrs);

  std::vector<int> ranges = {0, static_cast<int>(token_ids.size()) - 1};
  ASSERT_TRUE(
      connector_
          ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ranges, kv_ptrs)
          .OK());
  // 不存 block0 的 SWA：若错误地对 idx<start_block 也要求全局 SWA，边界会被错误截断。
  ASSERT_TRUE(connector_
                  ->PutSwaBlocks(token_ids, kTpRank, kLayerIndex, kBlockSize, kSwaBlockByteSize, {1, 2, 3},
                                 {swa_ptrs[1], swa_ptrs[2], swa_ptrs[3]})
                  .OK());

  std::vector<std::unique_ptr<GpuBuffer>> dst_kv_bufs, dst_swa_bufs;
  std::vector<void*> dst_kv_ptrs, dst_swa_ptrs;
  AllocBuffers(kBlockNum, kBlockByteSize, 0x00, dst_kv_bufs, dst_kv_ptrs);
  AllocBuffers(kBlockNum, kSwaBlockByteSize, 0x00, dst_swa_bufs, dst_swa_ptrs);
  for (auto& b : dst_kv_bufs) {
    b->Clear();
  }
  for (auto& b : dst_swa_bufs) {
    b->Clear();
  }

  GlobalCacheSwaContext swa_ctx;
  swa_ctx.swa_block_ptrs = dst_swa_ptrs;
  swa_ctx.local_swa_block_idxs = {0, 1, 2, 3};
  swa_ctx.swa_block_byte_size = kSwaBlockByteSize;
  swa_ctx.swa_window_block_num = 2;
  swa_ctx.max_hit_token_num = token_ids.size();

  connector_->ResetExistCounts();
  GlobalCacheSwaResult swa_result;
  std::vector<int> matched_ranges;
  const size_t local_cached_len = static_cast<size_t>(kBlockSize);
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, local_cached_len, kTpSize, kTpRank, kLayerIndex, kBlockSize,
                                  kBlockByteSize, dst_kv_ptrs, matched_ranges, false, 0, &swa_ctx, &swa_result)
                  .OK());

  // start=1, W=2 → 可对齐到 4；窗口拉取 [max(4-2,1), 4) = {2,3}
  EXPECT_EQ(swa_result.swa_aligned_hit_len, static_cast<size_t>(4 * kBlockSize));
  EXPECT_EQ(swa_result.filled_block_idxs, (std::vector<size_t>{2, 3}));
  ASSERT_EQ(matched_ranges.size(), 2u);
  EXPECT_EQ(matched_ranges[0], kBlockSize);
  EXPECT_EQ(matched_ranges[1], 4 * kBlockSize - 1);

  // 主 KV 只查 block 1/2/3；SWA Exist 也只扫 [1,4)
  EXPECT_EQ(connector_->kv_exist_calls, 3);
  EXPECT_EQ(connector_->skv_exist_calls, 3);

  std::vector<uint8_t> readback(kSwaBlockByteSize);
  for (size_t idx : {2u, 3u}) {
    dst_swa_bufs[idx]->Download(readback.data());
    EXPECT_EQ(readback, std::vector<uint8_t>(kSwaBlockByteSize, static_cast<uint8_t>(0x50 + idx))) << "swa " << idx;
  }
  // block0 未拉 SWA，应仍为清零
  dst_swa_bufs[0]->Download(readback.data());
  EXPECT_EQ(readback, std::vector<uint8_t>(kSwaBlockByteSize, 0));
}

TEST_F(MockConnectorTest, ShutdownAndReinitialize) {
  ASSERT_TRUE(connector_->Shutdown().OK());

  GlobalCacheConnectorConfig config;
  config.backend_type = "mooncake-mock";
  config.service_endpoint = tmpdir_.path();
  ASSERT_TRUE(connector_->Initialize(config).OK());
}

TEST_F(MockConnectorTest, UninitializedQuerySkips) {
  auto fresh = std::make_unique<MooncakeMockConnector>();
  std::vector<int> ids = {1, 2, 3, 4};
  GpuBuffer buf(kBlockByteSize);
  std::vector<void*> ptrs = {buf.ptr()};
  std::vector<int> matched;

  // 未初始化时 QueryAndFetch 应返回成功但 matched 为空
  Status s = fresh->QueryAndFetch(ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ptrs, matched);
  EXPECT_TRUE(s.OK());
  EXPECT_TRUE(matched.empty());
}

TEST_F(MockConnectorTest, UninitializedPutReturnsError) {
  auto fresh = std::make_unique<MooncakeMockConnector>();
  std::vector<int> ids = {1, 2, 3, 4};
  GpuBuffer buf(kBlockByteSize);
  std::vector<void*> ptrs = {buf.ptr()};
  std::vector<int> ranges = {0, 3};

  Status s = fresh->PutGlobalCacheBlocks(ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ranges, ptrs);
  EXPECT_FALSE(s.OK());
}

TEST_F(MockConnectorTest, DoubleInitializeReturnsError) {
  GlobalCacheConnectorConfig config;
  config.backend_type = "mooncake-mock";
  config.service_endpoint = tmpdir_.path();
  Status s = connector_->Initialize(config);
  EXPECT_FALSE(s.OK());
}

TEST_F(MockConnectorTest, PutOddBlockRangesReturnsError) {
  std::vector<int> ids = {1, 2, 3, 4};
  GpuBuffer buf(kBlockByteSize);
  std::vector<void*> ptrs = {buf.ptr()};
  // block_ranges 大小为奇数，应返回错误
  std::vector<int> odd_ranges = {0, 3, 5};

  Status s = connector_->PutGlobalCacheBlocks(ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                              odd_ranges, ptrs);
  EXPECT_FALSE(s.OK());
}

TEST_F(MockConnectorTest, PutZeroBlockByteSizeReturnsError) {
  std::vector<int> ids = {1, 2, 3, 4};
  GpuBuffer buf(kBlockByteSize);
  std::vector<void*> ptrs = {buf.ptr()};
  std::vector<int> ranges = {0, 3};

  Status s = connector_->PutGlobalCacheBlocks(ids, kTpSize, kTpRank, kLayerIndex, kBlockSize,
                                              /*block_byte_size=*/0, ranges, ptrs);
  EXPECT_FALSE(s.OK());
}

TEST_F(MockConnectorTest, PutFirstTokensEmptyInputNoOp) {
  std::vector<int> empty_ids;
  std::vector<int> tokens = {42};
  EXPECT_TRUE(connector_->PutFirstTokens(empty_ids, tokens).OK());

  std::vector<int> ids = {1, 2};
  std::vector<int> empty_tokens;
  EXPECT_TRUE(connector_->PutFirstTokens(ids, empty_tokens).OK());
}

TEST_F(MockConnectorTest, MultiLayerPutAndQuery) {
  std::vector<int> token_ids = {10, 20, 30, 40};
  const int kLayer0 = 0;
  const int kLayer1 = 1;

  // 在不同 layer 写入不同数据
  GpuBuffer buf0(kBlockByteSize);
  GpuBuffer buf1(kBlockByteSize);
  std::vector<uint8_t> data0(kBlockByteSize, 0xAA);
  std::vector<uint8_t> data1(kBlockByteSize, 0xBB);
  buf0.Upload(data0.data());
  buf1.Upload(data1.data());

  std::vector<int> ranges = {0, 3};
  ASSERT_TRUE(
      connector_
          ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayer0, kBlockSize, kBlockByteSize, ranges, {buf0.ptr()})
          .OK());
  ASSERT_TRUE(
      connector_
          ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayer1, kBlockSize, kBlockByteSize, ranges, {buf1.ptr()})
          .OK());

  // 清空并 Query layer0
  buf0.Clear();
  buf1.Clear();
  std::vector<int> matched;
  ASSERT_TRUE(
      connector_
          ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayer0, kBlockSize, kBlockByteSize, {buf0.ptr()}, matched)
          .OK());
  EXPECT_FALSE(matched.empty());
  std::vector<uint8_t> readback(kBlockByteSize);
  buf0.Download(readback.data());
  EXPECT_EQ(readback, data0);

  // Query layer1
  matched.clear();
  ASSERT_TRUE(
      connector_
          ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayer1, kBlockSize, kBlockByteSize, {buf1.ptr()}, matched)
          .OK());
  EXPECT_FALSE(matched.empty());
  buf1.Download(readback.data());
  EXPECT_EQ(readback, data1);
}

TEST_F(MockConnectorTest, PutFirstTokensDuplicateSkips) {
  std::vector<int> ids = {100, 200, 300};
  std::vector<int> tokens1 = {42, 99};
  std::vector<int> tokens2 = {77, 88};

  ASSERT_TRUE(connector_->PutFirstTokens(ids, tokens1).OK());
  // 重复写入不报错
  ASSERT_TRUE(connector_->PutFirstTokens(ids, tokens2).OK());

  // 查询应该返回第一次写入的值
  std::vector<int> retrieved;
  bool found = false;
  ASSERT_TRUE(connector_->QueryFirstTokens(ids, retrieved, found).OK());
  EXPECT_TRUE(found);
  EXPECT_EQ(retrieved, tokens1);
}

// ==================== MooncakeMockConnector 扩展覆盖率测试 ====================

TEST_F(MockConnectorTest, PartialBlockMissProducesNonContiguousRanges) {
  // 写入 3 个 block（token 0-11），但只写 block 0 和 block 2（跳过 block 1）
  std::vector<int> token_ids = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
  const int num_blocks = 3;

  std::vector<std::unique_ptr<GpuBuffer>> gpu_blocks;
  std::vector<void*> gpu_ptrs;
  for (int i = 0; i < num_blocks; ++i) {
    gpu_blocks.emplace_back(std::make_unique<GpuBuffer>(kBlockByteSize));
    gpu_ptrs.push_back(gpu_blocks.back()->ptr());
    std::vector<uint8_t> data(kBlockByteSize, static_cast<uint8_t>(0xD0 + i));
    gpu_blocks[i]->Upload(data.data());
  }

  // 只 Put block 0
  std::vector<int> range0 = {0, kBlockSize - 1};
  ASSERT_TRUE(connector_
                  ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, range0,
                                         {gpu_ptrs[0]})
                  .OK());

  // 只 Put block 2
  std::vector<int> range2 = {2 * kBlockSize, 3 * kBlockSize - 1};
  ASSERT_TRUE(connector_
                  ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, range2,
                                         {gpu_ptrs[2]})
                  .OK());

  // 清空 GPU 并 Query 全部
  for (auto& buf : gpu_blocks) buf->Clear();
  std::vector<int> matched_ranges;
  ASSERT_TRUE(connector_
                  ->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, gpu_ptrs,
                                  matched_ranges)
                  .OK());

  // 应该有 2 个不连续的区间（block 0 和 block 2）
  ASSERT_EQ(matched_ranges.size(), 4u) << "expected 2 ranges (4 ints)";
}

TEST_F(MockConnectorTest, QueryFirstTokensEmptyIds) {
  std::vector<int> empty_ids;
  std::vector<int> tokens;
  bool found = true;
  EXPECT_TRUE(connector_->QueryFirstTokens(empty_ids, tokens, found).OK());
  EXPECT_FALSE(found);
}

TEST_F(MockConnectorTest, UninitializedQueryFirstTokens) {
  auto fresh = std::make_unique<MooncakeMockConnector>();
  std::vector<int> ids = {1, 2, 3};
  std::vector<int> tokens;
  bool found = true;
  EXPECT_TRUE(fresh->QueryFirstTokens(ids, tokens, found).OK());
  EXPECT_FALSE(found);
}

TEST_F(MockConnectorTest, PutFirstTokensUninitialized) {
  auto fresh = std::make_unique<MooncakeMockConnector>();
  std::vector<int> ids = {1, 2, 3};
  std::vector<int> tokens = {42};
  EXPECT_FALSE(fresh->PutFirstTokens(ids, tokens).OK());
}

TEST_F(MockConnectorTest, RetryUntilFullHitWithImmediateHit) {
  std::vector<int> token_ids = {10, 20, 30, 40};
  GpuBuffer buf(kBlockByteSize);
  std::vector<uint8_t> data(kBlockByteSize, 0xEE);
  buf.Upload(data.data());
  std::vector<void*> ptrs = {buf.ptr()};
  std::vector<int> ranges = {0, 3};

  ASSERT_TRUE(
      connector_
          ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize, ranges, ptrs)
          .OK());

  buf.Clear();
  std::vector<int> matched_ranges;
  // retry_until_full_hit=true，但数据已存在，应立即成功
  Status status = connector_->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                            ptrs, matched_ranges, /*retry_until_full_hit=*/true, /*timeout_ms=*/100);
  EXPECT_TRUE(status.OK());
  EXPECT_FALSE(matched_ranges.empty());
}

TEST_F(MockConnectorTest, RetryUntilFullHitTimesOut) {
  std::vector<int> token_ids = {10, 20, 30, 40};
  GpuBuffer buf(kBlockByteSize);
  std::vector<void*> ptrs = {buf.ptr()};

  // 未写入数据，retry 应超时
  std::vector<int> matched_ranges;
  auto start = std::chrono::steady_clock::now();
  Status status = connector_->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                            ptrs, matched_ranges, /*retry_until_full_hit=*/true, /*timeout_ms=*/50);
  auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);

  EXPECT_TRUE(status.OK());
  EXPECT_TRUE(matched_ranges.empty());
  EXPECT_GE(elapsed.count(), 40) << "should have waited at least ~50ms";
}

// ==================== Memcpy 异常分支覆盖测试 ====================

// 测试用子类：DoMemcpy 总是抛异常，覆盖 catch 分支
class ThrowingMockConnector : public MooncakeMockConnector {
 protected:
  void DoMemcpy(void* /*dst*/, const void* /*src*/, size_t /*count*/, int /*kind*/) override {
    throw std::runtime_error("injected Memcpy failure for testing");
  }
};

class ThrowingConnectorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    connector_ = std::make_unique<ThrowingMockConnector>();
    GlobalCacheConnectorConfig config;
    config.backend_type = "mooncake-mock";
    config.service_endpoint = tmpdir_.path();
    ASSERT_TRUE(connector_->Initialize(config).OK());
  }

  void TearDown() override {
    if (connector_) connector_->Shutdown();
  }

  TempDir tmpdir_;
  std::unique_ptr<ThrowingMockConnector> connector_;

  static constexpr int kBlockSize = 4;
  static constexpr size_t kBlockByteSize = 1024;
  static constexpr int kTpSize = 1;
  static constexpr int kTpRank = 0;
  static constexpr int kLayerIndex = 0;
};

// DoMemcpy 抛异常 → PutGlobalCacheBlocks 的 D2H catch 分支（mooncake_mock_connector.cpp:228-234）
TEST_F(ThrowingConnectorTest, PutWithMemcpyFailureSkipsBlock) {
  std::vector<int> token_ids = {10, 20, 30, 40};
  // 指针值不重要，DoMemcpy 会在调用前抛异常
  void* dummy_ptr = reinterpret_cast<void*>(0x1000);
  std::vector<void*> ptrs = {dummy_ptr};
  std::vector<int> block_ranges = {0, static_cast<int>(token_ids.size()) - 1};

  // 不应崩溃，D2H 失败的 block 被跳过
  Status status = connector_->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                                   block_ranges, ptrs);
  EXPECT_TRUE(status.OK());
}

// DoMemcpy 抛异常 → QueryAndFetch 的 H2D catch 分支（mooncake_mock_connector.cpp:116-120）
// 需要先用正常 connector 写入数据，再用 ThrowingMockConnector 查询
TEST_F(ThrowingConnectorTest, QueryWithMemcpyFailureSkipsBlock) {
  // 使用正常的 MooncakeMockConnector 写入数据
  auto normal_connector = std::make_unique<MooncakeMockConnector>();
  GlobalCacheConnectorConfig config;
  config.backend_type = "mooncake-mock";
  config.service_endpoint = tmpdir_.path();
  ASSERT_TRUE(normal_connector->Initialize(config).OK());

  std::vector<int> token_ids = {10, 20, 30, 40};
  GpuBuffer buf(kBlockByteSize);
  std::vector<uint8_t> data(kBlockByteSize, 0xCC);
  buf.Upload(data.data());
  std::vector<void*> put_ptrs = {buf.ptr()};
  std::vector<int> block_ranges = {0, static_cast<int>(token_ids.size()) - 1};

  ASSERT_TRUE(normal_connector
                  ->PutGlobalCacheBlocks(token_ids, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                         block_ranges, put_ptrs)
                  .OK());
  normal_connector->Shutdown();

  // 用 ThrowingMockConnector 查询，H2D 会抛异常，不应崩溃
  void* dummy_ptr = reinterpret_cast<void*>(0x1000);
  std::vector<void*> query_ptrs = {dummy_ptr};
  std::vector<int> matched_ranges;
  Status status = connector_->QueryAndFetch(token_ids, 0, kTpSize, kTpRank, kLayerIndex, kBlockSize, kBlockByteSize,
                                            query_ptrs, matched_ranges);
  EXPECT_TRUE(status.OK());
  // H2D 失败，block 未被标记为 fetched
  EXPECT_TRUE(matched_ranges.empty()) << "block should not be marked as fetched after Memcpy H2D failure";
}

// ==================== KeyUtils 测试 ====================

// prefix_hash 长度由 KSANA_GLOBAL_CACHE_HASH_HEX_LEN 决定，未配置时必须是默认的 16 位十六进制。
TEST(KeyUtilsTest, HashTokenPrefixReturnsDefaultHexLen) {
  std::vector<int> tokens = {1, 2, 3, 4};
  std::string hash = HashTokenPrefix(tokens.data(), tokens.size());
  const int hex_len = GetGlobalCacheHashHexLen();
  EXPECT_EQ(hash.size(), static_cast<size_t>(hex_len));
  // 进程没有显式配置该环境变量时，生效长度必须是默认值 16
  if (std::getenv(kGlobalCacheHashHexLenEnv) == nullptr) {
    EXPECT_EQ(kGlobalCacheDefaultHashHexLen, 16);
    EXPECT_EQ(hex_len, kGlobalCacheDefaultHashHexLen);
    EXPECT_EQ(hash.size(), 16u);
  }
  for (char c : hash) {
    EXPECT_TRUE((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) << "non-hex char: " << c;
  }
}

// 环境变量解析：未设置/非法值一律回落默认 16，合法值必须是 [1, 64] 内的偶数。
TEST(KeyUtilsTest, ParseGlobalCacheHashHexLenFallsBackToDefault) {
  EXPECT_EQ(ParseGlobalCacheHashHexLen(nullptr), kGlobalCacheDefaultHashHexLen);
  EXPECT_EQ(ParseGlobalCacheHashHexLen(""), kGlobalCacheDefaultHashHexLen);
  const std::vector<const char*> invalid_values = {"0",   "1",   "3",   "17", "63",  "65",  "80",
                                                  "-16", "abc", "16x", " 16", "16 ", "1e1", "0x10"};
  for (const char* raw : invalid_values) {
    bool applied = true;
    EXPECT_EQ(ParseGlobalCacheHashHexLen(raw, &applied), kGlobalCacheDefaultHashHexLen) << "raw=" << raw;
    EXPECT_FALSE(applied) << "raw=" << raw;
  }
}

// 合法取值：1..64 且为偶数，解析结果原样采纳。
TEST(KeyUtilsTest, ParseGlobalCacheHashHexLenAcceptsValidEvenValues) {
  for (const int len : {2, 4, 6, 8, 16, 32, 62, 64}) {
    const std::string raw = std::to_string(len);
    bool applied = false;
    EXPECT_EQ(ParseGlobalCacheHashHexLen(raw.c_str(), &applied), len) << "raw=" << raw;
    EXPECT_TRUE(applied) << "raw=" << raw;
    EXPECT_TRUE(IsValidGlobalCacheHashHexLen(len)) << "len=" << len;
  }
  EXPECT_FALSE(IsValidGlobalCacheHashHexLen(0));
  EXPECT_FALSE(IsValidGlobalCacheHashHexLen(1));
  EXPECT_FALSE(IsValidGlobalCacheHashHexLen(63));
  EXPECT_FALSE(IsValidGlobalCacheHashHexLen(65));
  EXPECT_FALSE(IsValidGlobalCacheHashHexLen(-2));
}

// 自定义长度：按整字节截取，短长度的结果必须是长长度结果的前缀（同一个 digest）。
TEST(KeyUtilsTest, HashTokenPrefixHonorsExplicitHexLen) {
  std::vector<int> tokens = {1, 2, 3, 4};
  const std::string h16 = HashTokenPrefixWithLen(tokens.data(), tokens.size(), 16);
  ASSERT_EQ(h16.size(), 16u);
  for (const int hex_len : {2, 4, 16, 32, 64}) {
    const std::string h = HashTokenPrefixWithLen(tokens.data(), tokens.size(), hex_len);
    ASSERT_EQ(h.size(), static_cast<size_t>(hex_len)) << "hex_len=" << hex_len;
    for (char c : h) {
      EXPECT_TRUE((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) << "non-hex char: " << c;
    }
    const size_t common = std::min(h.size(), h16.size());
    EXPECT_EQ(h.substr(0, common), h16.substr(0, common)) << "hex_len=" << hex_len;
  }
}

// 同一 token 前缀，不同十六进制长度得到不同字符串（长度参与区分）。
TEST(KeyUtilsTest, HashTokenPrefixDifferentHexLenDiffer) {
  std::vector<int> tokens = {7, 8, 9};
  EXPECT_NE(HashTokenPrefixWithLen(tokens.data(), tokens.size(), 16),
            HashTokenPrefixWithLen(tokens.data(), tokens.size(), 32));
}

TEST(KeyUtilsTest, HashTokenPrefixDeterministic) {
  std::vector<int> tokens = {10, 20, 30};
  std::string h1 = HashTokenPrefix(tokens.data(), tokens.size());
  std::string h2 = HashTokenPrefix(tokens.data(), tokens.size());
  EXPECT_EQ(h1, h2);
}

TEST(KeyUtilsTest, HashTokenPrefixDifferentInputsDiffer) {
  std::vector<int> a = {1, 2, 3};
  std::vector<int> b = {1, 2, 4};
  EXPECT_NE(HashTokenPrefix(a.data(), a.size()), HashTokenPrefix(b.data(), b.size()));
}

TEST(KeyUtilsTest, HashTokenPrefixDifferentLengthsDiffer) {
  std::vector<int> short_v = {1, 2};
  std::vector<int> long_v = {1, 2, 3};
  EXPECT_NE(HashTokenPrefix(short_v.data(), short_v.size()), HashTokenPrefix(long_v.data(), long_v.size()));
}

TEST(KeyUtilsTest, HashTokenPrefixSingleElement) {
  int token = 42;
  std::string hash = HashTokenPrefix(&token, 1);
  EXPECT_EQ(hash.size(), static_cast<size_t>(GetGlobalCacheHashHexLen()));
}

// key 只做字符串拼接，没有按固定 16 字符反解的逻辑，换长度不影响格式。
TEST(KeyUtilsTest, MakeKeysAcceptConfiguredHashLen) {
  const std::string h32 = "0123456789abcdef0123456789abcdef";
  ASSERT_EQ(h32.size(), 32u);
  EXPECT_EQ(MakeBlockKey(h32, 2, 0, 5, 10), "kv2_" + h32 + "_tp2_pp0_l5_b10");
  EXPECT_EQ(MakeSwaBlockKey(h32, 1, 0, 0, 3), "skv2_" + h32 + "_tp1_pp0_l0_b3");
  EXPECT_EQ(MakeFirstTokenKey(h32), "ft_" + h32);
}

TEST(KeyUtilsTest, MakeBlockKeyFormat) {
  std::string key = MakeBlockKey("abcdef0123456789", 2, 0, 5, 10);
  EXPECT_EQ(key, "kv2_abcdef0123456789_tp2_pp0_l5_b10");
  EXPECT_NE(MakeBlockKey("abcdef0123456789", 2, 0, 5, 10), MakeBlockKey("abcdef0123456789", 2, 1, 5, 10));
}

TEST(KeyUtilsTest, MakeSwaBlockKeyFormatIncludesPp) {
  EXPECT_EQ(MakeSwaBlockKey("abcdef0123456789", 1, 0, 0, 3), "skv2_abcdef0123456789_tp1_pp0_l0_b3");
  EXPECT_NE(MakeSwaBlockKey("abcdef0123456789", 1, 0, 0, 3), MakeSwaBlockKey("abcdef0123456789", 1, 1, 0, 3));
}

TEST(KeyUtilsTest, MakeFirstTokenKeyFormat) {
  std::string key = MakeFirstTokenKey("abcdef0123456789");
  EXPECT_EQ(key, "ft_abcdef0123456789");
}

TEST(KeyUtilsTest, HashTokenPrefixesIncrementalMatchesOneShot) {
  constexpr int kBlockSize = 4;
  std::vector<int> tokens(20);
  std::iota(tokens.begin(), tokens.end(), 1);

  std::vector<std::string> incr;
  HashTokenPrefixesIncremental(tokens.data(), static_cast<int>(tokens.size()), kBlockSize, 0, 5, incr);
  ASSERT_EQ(incr.size(), 5u);
  for (int bi = 0; bi < 5; ++bi) {
    const size_t prefix_len = std::min(static_cast<size_t>(bi + 1) * kBlockSize, tokens.size());
    EXPECT_EQ(incr[bi], HashTokenPrefix(tokens.data(), prefix_len)) << "bi=" << bi;
  }
}

TEST(KeyUtilsTest, HashTokenPrefixesIncrementalPartialTailAndStartOffset) {
  constexpr int kBlockSize = 8;
  // 100 tokens → 13 有效 block，尾 block 非整除
  std::vector<int> tokens(100);
  std::iota(tokens.begin(), tokens.end(), 7);

  // start_block>0
  std::vector<std::string> incr;
  HashTokenPrefixesIncremental(tokens.data(), static_cast<int>(tokens.size()), kBlockSize, 3, 13, incr);
  ASSERT_EQ(incr.size(), 10u);
  for (int bi = 3; bi < 13; ++bi) {
    const size_t prefix_len = std::min(static_cast<size_t>(bi + 1) * kBlockSize, tokens.size());
    EXPECT_EQ(incr[static_cast<size_t>(bi - 3)], HashTokenPrefix(tokens.data(), prefix_len)) << "bi=" << bi;
  }

  // end_block 超过有效 token blocks：尾部应复用 total_tokens 的 digest
  std::vector<std::string> padded;
  HashTokenPrefixesIncremental(tokens.data(), static_cast<int>(tokens.size()), kBlockSize, 0, 16, padded);
  ASSERT_EQ(padded.size(), 16u);
  const std::string full = HashTokenPrefix(tokens.data(), tokens.size());
  for (int bi = 0; bi < 16; ++bi) {
    const size_t prefix_len = std::min(static_cast<size_t>(bi + 1) * kBlockSize, tokens.size());
    EXPECT_EQ(padded[bi], HashTokenPrefix(tokens.data(), prefix_len)) << "bi=" << bi;
  }
  EXPECT_EQ(padded[15], full);
}

TEST(KeyUtilsTest, HashTokenPrefixesIncrementalSingleBlock) {
  std::vector<int> tokens = {9, 8, 7};
  std::vector<std::string> incr;
  HashTokenPrefixesIncremental(tokens.data(), static_cast<int>(tokens.size()), 16, 0, 1, incr);
  ASSERT_EQ(incr.size(), 1u);
  EXPECT_EQ(incr[0], HashTokenPrefix(tokens.data(), tokens.size()));
}

// 自定义长度下，增量哈希仍与一次性哈希逐 block 一致。
TEST(KeyUtilsTest, HashTokenPrefixesIncrementalMatchesOneShotWithCustomLen) {
  constexpr int kBlockSize = 4;
  std::vector<int> tokens(20);
  std::iota(tokens.begin(), tokens.end(), 1);
  for (const int hex_len : {2, 16, 32, 64}) {
    std::vector<std::string> incr;
    HashTokenPrefixesIncrementalWithLen(tokens.data(), static_cast<int>(tokens.size()), kBlockSize, 0, 5, incr,
                                        hex_len);
    ASSERT_EQ(incr.size(), 5u) << "hex_len=" << hex_len;
    for (int bi = 0; bi < 5; ++bi) {
      const size_t prefix_len = std::min(static_cast<size_t>(bi + 1) * kBlockSize, tokens.size());
      const std::string one_shot = HashTokenPrefixWithLen(tokens.data(), prefix_len, hex_len);
      EXPECT_EQ(incr[bi], one_shot) << "bi=" << bi << " hex_len=" << hex_len;
      EXPECT_EQ(incr[bi].size(), static_cast<size_t>(hex_len)) << "bi=" << bi << " hex_len=" << hex_len;
    }
  }
}

// 默认入口（读环境变量配置）产出的长度与一次性哈希一致，且长度等于生效配置值。
TEST(KeyUtilsTest, HashTokenPrefixesIncrementalUsesConfiguredLen) {
  constexpr int kBlockSize = 8;
  std::vector<int> tokens(40);
  std::iota(tokens.begin(), tokens.end(), 3);
  std::vector<std::string> incr;
  HashTokenPrefixesIncremental(tokens.data(), static_cast<int>(tokens.size()), kBlockSize, 0, 5, incr);
  ASSERT_EQ(incr.size(), 5u);
  const int hex_len = GetGlobalCacheHashHexLen();
  for (int bi = 0; bi < 5; ++bi) {
    const size_t prefix_len = std::min(static_cast<size_t>(bi + 1) * kBlockSize, tokens.size());
    EXPECT_EQ(incr[bi], HashTokenPrefixWithLen(tokens.data(), prefix_len, hex_len)) << "bi=" << bi;
    EXPECT_EQ(incr[bi].size(), static_cast<size_t>(hex_len)) << "bi=" << bi;
  }
}

// 写前定长语义比较（kv2_ offset=4 / skv2_ offset=5）与单行无截断 [GC-PUT-INFO] 日志格式化。
TEST(KeyUtilsTest, DigestMatchesKeyAtOffsetAndPutInfoLogSingleLine) {
  EXPECT_EQ(kGcKeyHashOffsetKv2, 4u);
  EXPECT_EQ(kGcKeyHashOffsetSwa, 5u);

  std::vector<int> tokens = {10, 20, 30, 40, 50, 60, 70, 80};
  std::vector<int> other_tokens = {90, 91, 92, 93, 94, 95, 96, 97};
  for (int hex_len : {16, 32, 64}) {
    std::vector<std::string> hashes, other_hashes;
    std::vector<GcDigest> digests, other_digests;
    HashTokenPrefixesIncrementalWithLen(tokens.data(), static_cast<int>(tokens.size()), 4, 0, 2, hashes, hex_len,
                                        &digests);
    HashTokenPrefixesIncrementalWithLen(other_tokens.data(), static_cast<int>(other_tokens.size()), 4, 0, 2,
                                        other_hashes, hex_len, &other_digests);
    ASSERT_EQ(hashes.size(), 2u);
    ASSERT_EQ(digests.size(), 2u);

    const std::string kv_key = MakeBlockKey(hashes[1], 0, 0, 0, 1);
    const std::string swa_key = MakeSwaBlockKey(hashes[1], 0, 0, 0, 1);
    EXPECT_TRUE(
        GcDigestMatchesKeyAtOffset(kv_key, kGcKeyHashOffsetKv2, static_cast<uint32_t>(hex_len), digests[1].data()));
    EXPECT_TRUE(
        GcDigestMatchesKeyAtOffset(swa_key, kGcKeyHashOffsetSwa, static_cast<uint32_t>(hex_len), digests[1].data()));
    // 跨请求 digest / 错误偏移 / 截断 key / 非法长度一律拒写（false）。
    EXPECT_FALSE(GcDigestMatchesKeyAtOffset(kv_key, kGcKeyHashOffsetKv2, static_cast<uint32_t>(hex_len),
                                            other_digests[1].data()));
    EXPECT_FALSE(
        GcDigestMatchesKeyAtOffset(kv_key, kGcKeyHashOffsetSwa, static_cast<uint32_t>(hex_len), digests[1].data()));
    EXPECT_FALSE(GcDigestMatchesKeyAtOffset("kv2_abc", kGcKeyHashOffsetKv2, 16u, digests[1].data()));
    EXPECT_FALSE(GcDigestMatchesKeyAtOffset(kv_key, kGcKeyHashOffsetKv2, 0u, digests[1].data()));
    EXPECT_FALSE(GcDigestMatchesKeyAtOffset(kv_key, kGcKeyHashOffsetKv2, 15u, digests[1].data()));
    EXPECT_FALSE(GcDigestMatchesKeyAtOffset(kv_key, kGcKeyHashOffsetKv2, 66u, digests[1].data()));
    EXPECT_FALSE(GcDigestMatchesKeyAtOffset(kv_key, kGcKeyHashOffsetKv2, 16u, nullptr));
  }

  // [GC-PUT-INFO] 大批次下必须单行打完、逗号分隔、无 "..." 省略。
  std::vector<std::string> tags;
  for (int i = 0; i < 64; ++i) {
    uint8_t d[32];
    std::memset(d, static_cast<uint8_t>(i), sizeof(d));
    tags.push_back("b" + std::to_string(i) + ":" + GcDigestShortHex(d, 4));
  }
  const std::string log_line =
      FormatGcPutInfoLog("kv", 0, 2, 0, 0, 0, 17895, 64, 412160, tags.size(), 0, tags);
  EXPECT_EQ(log_line.find('\n'), std::string::npos);
  EXPECT_EQ(log_line.find("..."), std::string::npos);
  EXPECT_NE(log_line.find("[GC-PUT-INFO] tag=kv"), std::string::npos);
  EXPECT_NE(log_line.find("req_len=17895"), std::string::npos);
  EXPECT_NE(log_line.find("nb=64"), std::string::npos);
  EXPECT_NE(log_line.find("b0:0000,"), std::string::npos);
  EXPECT_NE(log_line.find(",b63:3f3f"), std::string::npos);
}

// ==================== StagingBufferPool 测试 ====================

TEST(StagingBufferPoolTest, ConstructorAllocatesBlocks) {
  StagingBufferPool pool(3, 1024);
  EXPECT_EQ(pool.BlockCount(), 3u);
  EXPECT_NE(pool.BasePtr(), nullptr);
  EXPECT_EQ(pool.TotalBytes(), 3u * 1024u);
}

TEST(StagingBufferPoolTest, GetAndPutRoundTrip) {
  StagingBufferPool pool(2, 512);
  auto* block = pool.Get();
  ASSERT_NE(block, nullptr);
  EXPECT_NE(block->ptr, nullptr);
  EXPECT_EQ(block->capacity, 512u);

  // 写入 pinned memory 并读回
  memset(block->ptr, 0xAB, 512);
  uint8_t readback = 0;
  memcpy(&readback, block->ptr, 1);
  EXPECT_EQ(readback, 0xAB);

  pool.Put(block);
}

TEST(StagingBufferPoolTest, GetPutGetReuse) {
  StagingBufferPool pool(1, 256);
  auto* b1 = pool.Get();
  ASSERT_NE(b1, nullptr);

  // Put 回去后应能再次 Get
  pool.Put(b1);
  auto* b2 = pool.Get();
  ASSERT_NE(b2, nullptr);
  pool.Put(b2);
}

TEST(StagingBufferPoolTest, ContiguousMemoryLayout) {
  StagingBufferPool pool(4, 128);
  // All blocks should be contiguous slices of the base allocation.
  auto* b0 = pool.TryGet();
  auto* b1 = pool.TryGet();
  auto* b2 = pool.TryGet();
  auto* b3 = pool.TryGet();
  ASSERT_NE(b0, nullptr);
  ASSERT_NE(b1, nullptr);
  ASSERT_NE(b2, nullptr);
  ASSERT_NE(b3, nullptr);

  // Each ptr should be within [BasePtr, BasePtr + TotalBytes)
  auto* base = static_cast<char*>(pool.BasePtr());
  for (auto* blk : {b0, b1, b2, b3}) {
    EXPECT_NE(blk->ptr, nullptr);
    EXPECT_EQ(blk->capacity, 128u);
    auto offset = static_cast<char*>(blk->ptr) - base;
    EXPECT_GE(offset, 0);
    EXPECT_LT(static_cast<size_t>(offset), pool.TotalBytes());
    EXPECT_EQ(offset % 128, 0);
  }

  pool.Put(b0);
  pool.Put(b1);
  pool.Put(b2);
  pool.Put(b3);
}

TEST(StagingBufferPoolTest, CudaMemcpyWithPinnedMemory) {
  StagingBufferPool pool(1, 1024);
  auto* block = pool.Get();
  ASSERT_NE(block, nullptr);

  // Host→Device→Host round-trip 验证 pinned memory 可用于设备传输。
  // 走设备抽象(昆仑=xpu，NVIDIA=cuda)，与 StagingBufferPool 的 HostAlloc 同域；
  // 不可用裸 cudaMalloc：昆仑上会失败返回 NULL。
  std::vector<uint8_t> src(1024, 0xCD);
  memcpy(block->ptr, src.data(), 1024);

  void* d_ptr = nullptr;
  Malloc(&d_ptr, 1024);
  ASSERT_NE(d_ptr, nullptr);
  Memcpy(d_ptr, block->ptr, 1024, MEMCPY_HOST_TO_DEVICE);

  std::vector<uint8_t> dst(1024, 0);
  Memcpy(dst.data(), d_ptr, 1024, MEMCPY_DEVICE_TO_HOST);
  Free(d_ptr);

  EXPECT_EQ(src, dst);
  pool.Put(block);
}

// 不同 pp_rank 写入不同 blob 大小，key 不撞；各自 QueryAndFetch 只命中本 stage。
TEST(MockConnectorPpRankTest, MockConnectorDifferentPpRankDifferentBlockByteSize) {
  TempDir tmpdir;
  MooncakeMockConnector pp0;
  MooncakeMockConnector pp1;
  GlobalCacheConnectorConfig cfg0;
  cfg0.backend_type = "mooncake-mock";
  cfg0.service_endpoint = tmpdir.path();
  cfg0.pp_rank = 0;
  cfg0.pp_size = 2;
  GlobalCacheConnectorConfig cfg1 = cfg0;
  cfg1.pp_rank = 1;
  ASSERT_TRUE(pp0.Initialize(cfg0).OK());
  ASSERT_TRUE(pp1.Initialize(cfg1).OK());

  constexpr int kBlockSize = 4;
  constexpr size_t kSizePp0 = 2048;  // 模拟 2 层打包
  constexpr size_t kSizePp1 = 1024;  // 模拟 1 层打包
  std::vector<int> token_ids = {10, 20, 30, 40};
  std::vector<int> ranges = {0, 3};

  GpuBuffer buf0(kSizePp0);
  GpuBuffer buf1(kSizePp1);
  std::vector<uint8_t> data0(kSizePp0, 0xA1);
  std::vector<uint8_t> data1(kSizePp1, 0xB2);
  buf0.Upload(data0.data());
  buf1.Upload(data1.data());

  ASSERT_TRUE(pp0.PutGlobalCacheBlocks(token_ids, /*tp_size=*/1, /*tp_rank=*/0, /*layer_index=*/0, kBlockSize, kSizePp0,
                                       ranges, {buf0.ptr()})
                  .OK());
  ASSERT_TRUE(pp1.PutGlobalCacheBlocks(token_ids, 1, 0, 0, kBlockSize, kSizePp1, ranges, {buf1.ptr()}).OK());

  buf0.Clear();
  buf1.Clear();
  std::vector<int> matched0;
  std::vector<int> matched1;
  ASSERT_TRUE(pp0.QueryAndFetch(token_ids, 0, 1, 0, 0, kBlockSize, kSizePp0, {buf0.ptr()}, matched0).OK());
  ASSERT_TRUE(pp1.QueryAndFetch(token_ids, 0, 1, 0, 0, kBlockSize, kSizePp1, {buf1.ptr()}, matched1).OK());
  EXPECT_FALSE(matched0.empty());
  EXPECT_FALSE(matched1.empty());

  std::vector<uint8_t> read0(kSizePp0);
  std::vector<uint8_t> read1(kSizePp1);
  buf0.Download(read0.data());
  buf1.Download(read1.data());
  EXPECT_EQ(read0, data0);
  EXPECT_EQ(read1, data1);

  pp0.Shutdown();
  pp1.Shutdown();
}

// 只 Put pp0：同 token 用 pp1 connector Get 必须 miss（key 含 pp_rank）。
TEST(MockConnectorPpRankTest, SameTokensMissOnOtherPpRank) {
  TempDir tmpdir;
  MooncakeMockConnector pp0;
  MooncakeMockConnector pp1;
  GlobalCacheConnectorConfig cfg0;
  cfg0.backend_type = "mooncake-mock";
  cfg0.service_endpoint = tmpdir.path();
  cfg0.pp_rank = 0;
  cfg0.pp_size = 2;
  GlobalCacheConnectorConfig cfg1 = cfg0;
  cfg1.pp_rank = 1;
  ASSERT_TRUE(pp0.Initialize(cfg0).OK());
  ASSERT_TRUE(pp1.Initialize(cfg1).OK());

  constexpr int kBlockSize = 4;
  constexpr size_t kBlockBytes = 1024;
  std::vector<int> token_ids = {1, 2, 3, 4};
  std::vector<int> ranges = {0, 3};
  GpuBuffer buf(kBlockBytes);
  std::vector<uint8_t> data(kBlockBytes, 0xC3);
  buf.Upload(data.data());
  ASSERT_TRUE(pp0.PutGlobalCacheBlocks(token_ids, 1, 0, 0, kBlockSize, kBlockBytes, ranges, {buf.ptr()}).OK());

  GpuBuffer read_buf(kBlockBytes);
  std::vector<int> matched;
  ASSERT_TRUE(pp1.QueryAndFetch(token_ids, 0, 1, 0, 0, kBlockSize, kBlockBytes, {read_buf.ptr()}, matched).OK());
  EXPECT_TRUE(matched.empty());

  pp0.Shutdown();
  pp1.Shutdown();
}

// 主 KV 两 stage 都有、SWA 只写 pp0：pp1 QueryAndFetch 不得按 pp0 的 skv_ 对齐。
TEST(MockConnectorPpRankTest, SwaMissOnOtherPpRank) {
  TempDir tmpdir;
  MooncakeMockConnector pp0;
  MooncakeMockConnector pp1;
  GlobalCacheConnectorConfig cfg0;
  cfg0.backend_type = "mooncake-mock";
  cfg0.service_endpoint = tmpdir.path();
  cfg0.pp_rank = 0;
  cfg0.pp_size = 2;
  GlobalCacheConnectorConfig cfg1 = cfg0;
  cfg1.pp_rank = 1;
  ASSERT_TRUE(pp0.Initialize(cfg0).OK());
  ASSERT_TRUE(pp1.Initialize(cfg1).OK());

  constexpr int kBlockSize = 4;
  constexpr int kBlockNum = 4;
  constexpr size_t kBlockBytes = 1024;
  constexpr size_t kSwaBytes = 2048;
  std::vector<int> token_ids(static_cast<size_t>(kBlockNum) * kBlockSize);
  for (size_t i = 0; i < token_ids.size(); ++i) {
    token_ids[i] = static_cast<int>(i + 1);
  }
  std::vector<int> ranges = {0, static_cast<int>(token_ids.size()) - 1};

  std::vector<std::unique_ptr<GpuBuffer>> kv0, kv1, swa0;
  std::vector<void*> kv0_ptrs, kv1_ptrs, swa0_ptrs;
  for (int i = 0; i < kBlockNum; ++i) {
    kv0.emplace_back(std::make_unique<GpuBuffer>(kBlockBytes));
    kv1.emplace_back(std::make_unique<GpuBuffer>(kBlockBytes));
    swa0.emplace_back(std::make_unique<GpuBuffer>(kSwaBytes));
    kv0_ptrs.push_back(kv0.back()->ptr());
    kv1_ptrs.push_back(kv1.back()->ptr());
    swa0_ptrs.push_back(swa0.back()->ptr());
  }
  ASSERT_TRUE(pp0.PutGlobalCacheBlocks(token_ids, 1, 0, 0, kBlockSize, kBlockBytes, ranges, kv0_ptrs).OK());
  ASSERT_TRUE(pp1.PutGlobalCacheBlocks(token_ids, 1, 0, 0, kBlockSize, kBlockBytes, ranges, kv1_ptrs).OK());
  ASSERT_TRUE(pp0.PutSwaBlocks(token_ids, 0, 0, kBlockSize, kSwaBytes, {0, 1, 2, 3}, swa0_ptrs).OK());

  std::vector<std::unique_ptr<GpuBuffer>> dst_kv, dst_swa;
  std::vector<void*> dst_kv_ptrs, dst_swa_ptrs;
  for (int i = 0; i < kBlockNum; ++i) {
    dst_kv.emplace_back(std::make_unique<GpuBuffer>(kBlockBytes));
    dst_swa.emplace_back(std::make_unique<GpuBuffer>(kSwaBytes));
    dst_kv_ptrs.push_back(dst_kv.back()->ptr());
    dst_swa_ptrs.push_back(dst_swa.back()->ptr());
    dst_kv.back()->Clear();
    dst_swa.back()->Clear();
  }

  std::vector<int> kv_only_matched;
  ASSERT_TRUE(pp1.QueryAndFetch(token_ids, 0, 1, 0, 0, kBlockSize, kBlockBytes, dst_kv_ptrs, kv_only_matched).OK());
  EXPECT_FALSE(kv_only_matched.empty());

  GlobalCacheSwaContext swa_ctx;
  swa_ctx.swa_block_ptrs = dst_swa_ptrs;
  swa_ctx.local_swa_block_idxs = {0, 1, 2, 3};
  swa_ctx.swa_block_byte_size = kSwaBytes;
  swa_ctx.swa_window_block_num = 2;
  swa_ctx.max_hit_token_num = token_ids.size() - 1;
  GlobalCacheSwaResult swa_result;
  std::vector<int> matched;
  ASSERT_TRUE(pp1.QueryAndFetch(token_ids, 0, 1, 0, 0, kBlockSize, kBlockBytes, dst_kv_ptrs, matched, false, 0,
                                &swa_ctx, &swa_result)
                  .OK());
  // 带 SWA 上下文但本 pp 没有 skv_：不得借用 pp0 的 SWA，对齐长度必须为 0。
  EXPECT_EQ(swa_result.swa_aligned_hit_len, 0u);
  EXPECT_TRUE(swa_result.filled_block_idxs.empty());
  EXPECT_TRUE(matched.empty());

  pp0.Shutdown();
  pp1.Shutdown();
}

}  // namespace ksana_llm
