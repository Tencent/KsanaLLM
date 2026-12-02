/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "modules/engram/engram_embedding_table.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "configure/environment.h"
#include "device/device_context.h"
#include "device/device_utils.h"
#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#endif
#include "tests/test.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

constexpr size_t kTestRows = 4096;
constexpr size_t kTestHeadDim = 256;
constexpr size_t kTestBlockSize = 32;
constexpr size_t kTestScaleDim = kTestHeadDim / kTestBlockSize;

std::string FindTestWeightScript() {
  const std::string relative = "csrc/modules/engram/engram_test_weight.py";
  for (const std::string prefix : {"", "../", "../../", "../../../"}) {
    const std::string candidate = prefix + relative;
    if (access(candidate.c_str(), F_OK) == 0) {
      return candidate;
    }
  }
  return "";
}

struct SyntheticTable {
  std::vector<uint8_t> weight;
  std::vector<uint8_t> scale;
};

bool ReadSyntheticTable(const std::string& path, SyntheticTable& out) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return false;
  }
  std::string blob((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (blob.size() < 24) {
    return false;
  }
  uint32_t version = 0, rows = 0, head_dim = 0, block_size = 0;
  std::memcpy(&version, blob.data() + 8, 4);
  std::memcpy(&rows, blob.data() + 12, 4);
  std::memcpy(&head_dim, blob.data() + 16, 4);
  std::memcpy(&block_size, blob.data() + 20, 4);
  if (std::memcmp(blob.data(), "ENGRAMWT", 8) != 0 || version != 1) {
    return false;
  }
  const size_t weight_bytes = static_cast<size_t>(rows) * head_dim;
  const size_t scale_bytes = static_cast<size_t>(rows) * (head_dim / block_size);
  if (blob.size() != 24 + weight_bytes + scale_bytes) {
    return false;
  }
  out.weight.assign(blob.begin() + 24, blob.begin() + 24 + weight_bytes);
  out.scale.assign(blob.begin() + 24 + weight_bytes, blob.end());
  return true;
}

TEST(EngramHostTableTest, ShardsReconstructFp8AndFp16Rows) {
  constexpr size_t rows = 17;
  constexpr size_t width = 8;
  const std::vector<int64_t> ids{0, 4, 5, 9, 10, 14, 16, -1, 17};
  for (DataType dtype : {TYPE_FP8_E4M3, TYPE_FP16}) {
    const size_t row_bytes = width * GetTypeSize(dtype);
    std::vector<uint8_t> weights(rows * row_bytes);
    std::vector<uint8_t> scales(rows);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = static_cast<uint8_t>(i % 251 + 1);
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<uint8_t>(i + 1);
    Tensor weight(MemoryLocation::LOCATION_HOST, dtype, {rows, width}, weights.data());
    Tensor scale(MemoryLocation::LOCATION_HOST, TYPE_FP8_E8M0, {rows, 1}, scales.data());
    std::vector<uint8_t> expected(ids.size() * row_bytes, 0);
    std::vector<uint8_t> expected_scale(ids.size(), 0);
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] >= 0 && ids[i] < static_cast<int64_t>(rows)) {
        std::memcpy(expected.data() + i * row_bytes, weights.data() + ids[i] * row_bytes, row_bytes);
        expected_scale[i] = scales[ids[i]];
      }
    }
    std::vector<uint8_t> reconstructed(expected.size(), 0);
    std::vector<uint8_t> reconstructed_scale(expected_scale.size(), 0);
    for (int rank = 0; rank < 4; ++rank) {
      EngramTableConfig config;
      config.rank = rank;
      config.tensor_parallel_size = 4;
      config.block_size = width;
      EngramEmbeddingTable table;
      ASSERT_TRUE(table.Init(weight, scale, config, nullptr).OK());
      std::vector<int32_t> local;
      table.BuildLocalIndices(ids.data(), ids.size(), local);
      std::vector<uint8_t> gathered(expected.size());
      ASSERT_TRUE(table.GatherWeight(local.data(), local.size(), gathered.data()).OK());
      for (size_t i = 0; i < gathered.size(); ++i) reconstructed[i] |= gathered[i];
      if (dtype == TYPE_FP8_E4M3) {
        std::vector<uint8_t> gathered_scale(ids.size());
        ASSERT_TRUE(table.GatherScale(local.data(), local.size(), gathered_scale.data()).OK());
        for (size_t i = 0; i < gathered_scale.size(); ++i) reconstructed_scale[i] |= gathered_scale[i];
      }
    }
    EXPECT_EQ(reconstructed, expected);
    if (dtype == TYPE_FP8_E4M3) EXPECT_EQ(reconstructed_scale, expected_scale);
  }
}

TEST(EngramHostTableTest, PopulateFaultsInUnalignedWeightAndScalePages) {
  const int64_t page_size = sysconf(_SC_PAGESIZE);
  ASSERT_GT(page_size, 0);
  const size_t page = static_cast<size_t>(page_size);
  const size_t bytes = page * 6;
  void* mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  {
    auto* base = static_cast<uint8_t*>(mapping);
    Tensor weight(MemoryLocation::LOCATION_HOST, TYPE_FP8_E4M3, {page, 2}, base + 13);
    Tensor scale(MemoryLocation::LOCATION_HOST, TYPE_FP8_E8M0, {page, 1}, base + 3 * page + 7);
    EngramTableConfig config;
    config.block_size = 2;
    EngramEmbeddingTable table;
    ASSERT_TRUE(table.Init(weight, scale, config, nullptr).OK());
    std::vector<unsigned char> resident(6);
    ASSERT_EQ(mincore(mapping, bytes, resident.data()), 0);
    for (size_t i = 0; i < 5; ++i) EXPECT_NE(resident[i] & 1, 0) << "page " << i;
    std::vector<int32_t> local{0, static_cast<int32_t>(page - 1)};
    std::vector<uint8_t> gathered(4, 0xff);
    ASSERT_TRUE(table.GatherWeight(local.data(), local.size(), gathered.data()).OK());
    EXPECT_EQ(gathered, std::vector<uint8_t>(4, 0));
  }
  EXPECT_EQ(munmap(mapping, bytes), 0);
}

class EngramEmbeddingTableTest : public ::testing::Test {
 protected:
  void SetUp() override {
#ifdef ENABLE_CUDA
    // Host tensors are allocated as pinned memory, so a CUDA context has to exist first.
    int device_count = 0;
    GetDeviceCount(&device_count);
    if (device_count > 0) {
      SetDevice(0);
    }
#endif
    const std::string script = FindTestWeightScript();
    if (script.empty()) {
      GTEST_SKIP() << "engram_test_weight.py not found";
    }
    root_ = std::filesystem::temp_directory_path() / ("engram_table_test_" + std::to_string(::getpid()));
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_);
    const std::string weight_path = (root_ / "weight.bin").string();
    const std::string command = "python3 '" + script + "' --out '" + weight_path + "' --rows " +
                                std::to_string(kTestRows) + " --head_dim " + std::to_string(kTestHeadDim) +
                                " --block_size " + std::to_string(kTestBlockSize);
    if (std::system(command.c_str()) != 0) {
      GTEST_SKIP() << "cannot generate the synthetic table: " << command;
    }
    ASSERT_TRUE(ReadSyntheticTable(weight_path, table_));

    weight_tensor_ = Tensor(MemoryLocation::LOCATION_HOST, TYPE_FP8_E4M3, {kTestRows, kTestHeadDim});
    scale_tensor_ = Tensor(MemoryLocation::LOCATION_HOST, TYPE_FP8_E8M0, {kTestRows, kTestScaleDim});
    std::memcpy(weight_tensor_.GetPtr<void>(), table_.weight.data(), table_.weight.size());
    std::memcpy(scale_tensor_.GetPtr<void>(), table_.scale.data(), table_.scale.size());
  }

  void TearDown() override {
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }

  EngramTableConfig MakeConfig(int rank, int tp, bool on_device) const {
    EngramTableConfig config;
    config.rank = rank;
    config.tensor_parallel_size = tp;
    config.embed_on_device = on_device;
    config.block_size = kTestBlockSize;
    return config;
  }

  std::filesystem::path root_;
  SyntheticTable table_;
  Tensor weight_tensor_;
  Tensor scale_tensor_;
};

TEST_F(EngramEmbeddingTableTest, ShardCoversEveryRowExactlyOnce) {
  const int tp = 4;
  size_t covered = 0;
  for (int rank = 0; rank < tp; ++rank) {
    EngramEmbeddingTable table;
    ASSERT_TRUE(table.Init(weight_tensor_, scale_tensor_, MakeConfig(rank, tp, false), nullptr).OK());
    EXPECT_EQ(table.rows_total(), kTestRows);
    covered += table.rows_local();
  }
  EXPECT_EQ(covered, kTestRows);
}

TEST_F(EngramEmbeddingTableTest, LocalIndicesMapOutOfShardToSentinel) {
  const int tp = 2;
  EngramEmbeddingTable table;
  ASSERT_TRUE(table.Init(weight_tensor_, scale_tensor_, MakeConfig(1, tp, false), nullptr).OK());

  const std::vector<int64_t> hash_ids = {0,
                                         1,
                                         static_cast<int64_t>(table.row_offset() - 1),
                                         static_cast<int64_t>(table.row_offset()),
                                         static_cast<int64_t>(table.row_offset() + table.rows_local() - 1),
                                         static_cast<int64_t>(table.row_offset() + table.rows_local()),
                                         static_cast<int64_t>(kTestRows - 1)};
  std::vector<int32_t> local;
  table.BuildLocalIndices(hash_ids.data(), hash_ids.size(), local);
  ASSERT_EQ(local.size(), hash_ids.size());

  const int32_t sentinel = static_cast<int32_t>(table.rows_local());
  EXPECT_EQ(local[0], sentinel);
  EXPECT_EQ(local[1], sentinel);
  EXPECT_EQ(local[2], sentinel);
  EXPECT_EQ(local[3], 0);
  EXPECT_EQ(local[4], static_cast<int32_t>(table.rows_local() - 1));
  EXPECT_EQ(local[5], sentinel);
  EXPECT_EQ(local[6], static_cast<int32_t>(kTestRows - 1 - table.row_offset()))
      << "4096 splits evenly over 2 ranks, so the last row belongs to the last shard";
}

TEST_F(EngramEmbeddingTableTest, LastShardClampsToTheRealTableSize) {
  const int tp = 3;  // 4096 % 3 != 0, so the tail shard is short.
  EngramEmbeddingTable table;
  ASSERT_TRUE(table.Init(weight_tensor_, scale_tensor_, MakeConfig(tp - 1, tp, false), nullptr).OK());

  const size_t part = (kTestRows + tp - 1) / tp;
  EXPECT_LT(table.rows_local(), part) << "the tail shard must not overrun the table";
  EXPECT_EQ(table.row_offset() + table.rows_local(), kTestRows);

  // The row just past the end is out of range even though it is inside the unclamped part.
  const std::vector<int64_t> hash_ids = {static_cast<int64_t>(kTestRows - 1), static_cast<int64_t>(kTestRows)};
  std::vector<int32_t> local;
  table.BuildLocalIndices(hash_ids.data(), hash_ids.size(), local);
  EXPECT_EQ(local[0], static_cast<int32_t>(table.rows_local() - 1));
  EXPECT_EQ(local[1], static_cast<int32_t>(table.rows_local()));
}

TEST_F(EngramEmbeddingTableTest, HostGatherMatchesDirectCopy) {
  EngramEmbeddingTable table;
  ASSERT_TRUE(table.Init(weight_tensor_, scale_tensor_, MakeConfig(0, 1, false), nullptr).OK());

  const size_t count = 64;
  std::vector<int64_t> hash_ids(count);
  for (size_t i = 0; i < count; ++i) {
    hash_ids[i] = static_cast<int64_t>((i * 37 + 5) % kTestRows);
  }
  std::vector<int32_t> local;
  table.BuildLocalIndices(hash_ids.data(), count, local);

  std::vector<uint8_t> gathered(count * kTestHeadDim);
  ASSERT_TRUE(table.GatherWeight(local.data(), count, gathered.data()).OK());

  for (size_t i = 0; i < count; ++i) {
    const uint8_t* expected = table_.weight.data() + hash_ids[i] * kTestHeadDim;
    EXPECT_EQ(std::memcmp(gathered.data() + i * kTestHeadDim, expected, kTestHeadDim), 0)
        << "row " << hash_ids[i] << " was gathered incorrectly";
  }

  std::vector<uint8_t> gathered_scale(count * kTestScaleDim);
  ASSERT_TRUE(table.GatherScale(local.data(), count, gathered_scale.data()).OK());
  for (size_t i = 0; i < count; ++i) {
    const uint8_t* expected = table_.scale.data() + hash_ids[i] * kTestScaleDim;
    EXPECT_EQ(std::memcmp(gathered_scale.data() + i * kTestScaleDim, expected, kTestScaleDim), 0);
  }
}

TEST_F(EngramEmbeddingTableTest, OutOfShardRowsGatherAsZeros) {
  EngramEmbeddingTable table;
  ASSERT_TRUE(table.Init(weight_tensor_, scale_tensor_, MakeConfig(1, 2, false), nullptr).OK());

  // Mix ids from both shards; the foreign ones must come back zeroed.
  std::vector<int64_t> hash_ids;
  for (int64_t id = 0; id < 16; ++id) {
    hash_ids.push_back(id);
    hash_ids.push_back(static_cast<int64_t>(table.row_offset()) + id);
  }
  std::vector<int32_t> local;
  table.BuildLocalIndices(hash_ids.data(), hash_ids.size(), local);

  std::vector<uint8_t> gathered(hash_ids.size() * kTestHeadDim, 0xAB);
  ASSERT_TRUE(table.GatherWeight(local.data(), hash_ids.size(), gathered.data()).OK());

  for (size_t i = 0; i < hash_ids.size(); ++i) {
    const bool in_shard = hash_ids[i] >= static_cast<int64_t>(table.row_offset()) &&
                          hash_ids[i] < static_cast<int64_t>(table.row_offset() + table.rows_local());
    std::vector<uint8_t> expected(kTestHeadDim, 0);
    if (in_shard) {
      const uint8_t* row = table_.weight.data() + hash_ids[i] * kTestHeadDim;
      expected.assign(row, row + kTestHeadDim);
    }
    EXPECT_EQ(std::memcmp(gathered.data() + i * kTestHeadDim, expected.data(), kTestHeadDim), 0)
        << "row " << hash_ids[i] << " in_shard=" << in_shard;
  }
}

TEST_F(EngramEmbeddingTableTest, ThreadedGatherMatchesSingleThreaded) {
  ThreadPool pool(4);
  pool.Start();

  EngramTableConfig multi = MakeConfig(0, 1, false);
  multi.gather_threads = &pool;
  EngramTableConfig single = MakeConfig(0, 1, false);

  EngramEmbeddingTable threaded;
  EngramEmbeddingTable serial;
  ASSERT_TRUE(threaded.Init(weight_tensor_, scale_tensor_, multi, nullptr).OK());
  ASSERT_TRUE(serial.Init(weight_tensor_, scale_tensor_, single, nullptr).OK());

  const size_t count = 1000;
  std::vector<int64_t> hash_ids(count);
  for (size_t i = 0; i < count; ++i) {
    hash_ids[i] = static_cast<int64_t>((i * 61 + 11) % kTestRows);
  }
  std::vector<int32_t> local;
  threaded.BuildLocalIndices(hash_ids.data(), count, local);

  std::vector<uint8_t> from_threads(count * kTestHeadDim);
  std::vector<uint8_t> from_single(count * kTestHeadDim);
  ASSERT_TRUE(threaded.GatherWeight(local.data(), count, from_threads.data()).OK());
  ASSERT_TRUE(serial.GatherWeight(local.data(), count, from_single.data()).OK());
  EXPECT_EQ(from_threads, from_single);

  // 覆盖线程数不能整除 count、以及跨越 kMinParallelRows 阈值边界时的并行与串行切分一致性。
  for (const size_t boundary_count : {static_cast<size_t>(127), static_cast<size_t>(128), static_cast<size_t>(259)}) {
    std::vector<int64_t> boundary_ids(boundary_count);
    for (size_t i = 0; i < boundary_count; ++i) {
      boundary_ids[i] = static_cast<int64_t>((i * 43 + 7) % kTestRows);
    }
    std::vector<int32_t> boundary_local;
    threaded.BuildLocalIndices(boundary_ids.data(), boundary_count, boundary_local);
    std::vector<uint8_t> boundary_threaded(boundary_count * kTestHeadDim);
    std::vector<uint8_t> boundary_serial(boundary_count * kTestHeadDim);
    ASSERT_TRUE(threaded.GatherWeight(boundary_local.data(), boundary_count, boundary_threaded.data()).OK());
    ASSERT_TRUE(serial.GatherWeight(boundary_local.data(), boundary_count, boundary_serial.data()).OK());
    EXPECT_EQ(boundary_threaded, boundary_serial) << "count=" << boundary_count;
  }

  pool.Stop();
}

#if defined(ENABLE_CUDA)
TEST_F(EngramEmbeddingTableTest, DeviceGatherAgreesWithHostGather) {
  int device_count = 0;
  GetDeviceCount(&device_count);
  if (device_count <= 0) {
    GTEST_SKIP() << "no CUDA device available";
  }

  std::shared_ptr<Context> context = std::make_shared<Context>();
  context->global.reset(new GlobalContext(1, 1, 1, Singleton<Environment>::GetInstance()));
  context->global->InitDistributedConfig();
  context->device = std::make_shared<DeviceContext>(1);
  // DeviceContext::Destroy waits for the async nccl init, so it has to be primed here even
  // though gathering needs no collective.
  context->device->ext->InitNcclParam(GenerateNCCLUniqueID());

  EngramEmbeddingTable host_table;
  EngramEmbeddingTable dev_table;
  ASSERT_TRUE(host_table.Init(weight_tensor_, scale_tensor_, MakeConfig(0, 1, false), nullptr).OK());
  ASSERT_TRUE(dev_table.Init(weight_tensor_, scale_tensor_, MakeConfig(0, 1, true), context).OK());
  EXPECT_TRUE(dev_table.on_device());

  const size_t count = 128;
  std::vector<int64_t> hash_ids(count);
  for (size_t i = 0; i < count; ++i) {
    hash_ids[i] = static_cast<int64_t>((i * 97 + 3) % kTestRows);
  }
  std::vector<int32_t> local;
  host_table.BuildLocalIndices(hash_ids.data(), count, local);

  std::vector<uint8_t> from_host(count * kTestHeadDim);
  ASSERT_TRUE(host_table.GatherWeight(local.data(), count, from_host.data()).OK());

  Tensor dev_out(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E4M3, {count * kTestHeadDim});
  auto& stream = context->device->GetPrimaryComputeStream();
  ASSERT_TRUE(dev_table.GatherWeight(local.data(), count, dev_out.GetPtr<void>(), &stream).OK());
  StreamSynchronize(stream);

  std::vector<uint8_t> from_device(count * kTestHeadDim);
  MemcpyAsync(from_device.data(), dev_out.GetPtr<void>(), from_device.size(), MEMCPY_DEVICE_TO_HOST, stream);
  StreamSynchronize(stream);
  EXPECT_EQ(from_host, from_device);
}
#endif

// An fp16 table carries no scale, so block_size describes nothing it uses. Requiring a positive value here
// rejected every fp16 checkpoint, which is the format the Engram tables are actually stored in.
TEST_F(EngramEmbeddingTableTest, Fp16TableAcceptsUnusedBlockSize) {
  Tensor fp16_weight(MemoryLocation::LOCATION_HOST, TYPE_FP16, {kTestRows, kTestHeadDim});

  EngramTableConfig config = MakeConfig(0, 1, false);
  config.block_size = 0;
  EngramEmbeddingTable table;
  ASSERT_TRUE(table.Init(fp16_weight, Tensor(), config, nullptr).OK()) << "block_size is fp8-only state";
  EXPECT_FALSE(table.has_scale());
  EXPECT_EQ(table.scale_dim(), 0u);
  EXPECT_EQ(table.head_dim(), kTestHeadDim);
  EXPECT_EQ(table.rows_total(), kTestRows);
}

// The same zero block_size is still invalid for an fp8 table, where it is what divides the scale width.
TEST_F(EngramEmbeddingTableTest, Fp8TableStillRequiresPositiveBlockSize) {
  EngramTableConfig config = MakeConfig(0, 1, false);
  config.block_size = 0;
  EngramEmbeddingTable table;
  EXPECT_FALSE(table.Init(weight_tensor_, scale_tensor_, config, nullptr).OK());
}

// GatherWeight must work on an fp16 table; GatherScale is never called for one (the module branches on
// has_scale() first), so scale_dim staying 0 keeps that branch honest.
TEST_F(EngramEmbeddingTableTest, Fp16TableGathersWeightRows) {
  std::vector<uint16_t> rows(kTestRows * kTestHeadDim);
  for (size_t i = 0; i < rows.size(); ++i) {
    rows[i] = static_cast<uint16_t>(i % 1024);
  }
  Tensor fp16_weight(MemoryLocation::LOCATION_HOST, TYPE_FP16, {kTestRows, kTestHeadDim});
  std::memcpy(fp16_weight.GetPtr<void>(), rows.data(), rows.size() * sizeof(uint16_t));

  EngramEmbeddingTable table;
  ASSERT_TRUE(table.Init(fp16_weight, Tensor(), MakeConfig(0, 1, false), nullptr).OK());
  EXPECT_EQ(table.row_bytes(), kTestHeadDim * sizeof(uint16_t)) << "fp16 rows are 2 bytes per value, not 1";

  const std::vector<int64_t> hash_ids = {0, 7, 11};
  std::vector<int32_t> local;
  table.BuildLocalIndices(hash_ids.data(), hash_ids.size(), local);

  std::vector<uint16_t> gathered(hash_ids.size() * kTestHeadDim);
  ASSERT_TRUE(table.GatherWeight(local.data(), local.size(), gathered.data()).OK());
  for (size_t i = 0; i < hash_ids.size(); ++i) {
    const size_t src_row = static_cast<size_t>(hash_ids[i]);
    EXPECT_EQ(0, std::memcmp(gathered.data() + i * kTestHeadDim, rows.data() + src_row * kTestHeadDim,
                             kTestHeadDim * sizeof(uint16_t)))
        << "row " << hash_ids[i] << " must gather verbatim";
  }
}

}  // namespace
}  // namespace ksana_llm
