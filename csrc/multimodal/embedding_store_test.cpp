/* Copyright 2026 Tencent Inc. All rights reserved.
==============================================================================*/
#include "multimodal/embedding_store.h"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <future>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <thread>
#ifdef ENABLE_CUDA
#  include <cuda_runtime_api.h>
#endif

namespace ksana_llm {
namespace {
std::shared_ptr<EmbeddingAllocation> Allocate(EmbeddingStore& store, uint64_t bytes) {
  auto batch = store.Acquire({""}, {bytes});
  return batch.second.empty() ? nullptr : std::move(batch.second.front());
}
EmbeddingStore::Value Value(const std::shared_ptr<EmbeddingAllocation>& allocation) {
  return {{"embeds",
           {allocation->Data(),
            "bf16",
            {allocation->Size() / 2},
            allocation,
            std::make_shared<EmbeddingReference>(allocation->Reference())}}};
}
TEST(EmbeddingStoreTest, CacheAndRequestShareStorage) {
  EmbeddingStore embedding_store(4096);
  EXPECT_FALSE(embedding_store.IsInitialized());
  auto allocation = Allocate(embedding_store, 4096);
  EXPECT_TRUE(embedding_store.IsInitialized());
  std::memset(allocation->Data(), 0x31, allocation->Size());
  embedding_store.Put("image", Value(allocation));
  auto hit = embedding_store.Get("image").tensors;
  EXPECT_EQ(hit.at("embeds").data, allocation->Data());
  EXPECT_EQ(embedding_store.UsedBytes(), 4096);
  EXPECT_EQ(Allocate(embedding_store, 64), nullptr);
  embedding_store.Clear();
  allocation.reset();
  EXPECT_EQ(static_cast<uint8_t*>(hit.at("embeds").data)[500], 0x31);
  EXPECT_EQ(embedding_store.UsedBytes(), 4096);
  hit.clear();
  EXPECT_EQ(embedding_store.UsedBytes(), 0);
}
TEST(EmbeddingStoreTest, EvictsUnusedCacheAndCoalescesIntervals) {
  EmbeddingStore embedding_store(4096);
  for (int i = 0; i < 4; ++i) {
    auto allocation = Allocate(embedding_store, 1024);
    embedding_store.Put(std::to_string(i), Value(allocation));
  }
  auto held = embedding_store.Get("0").tensors;
  auto large = Allocate(embedding_store, 3072);
  ASSERT_NE(large, nullptr);
  EXPECT_FALSE(embedding_store.Get("0").tensors.empty());
  EXPECT_TRUE(embedding_store.Get("1").tensors.empty());
  EXPECT_EQ(large->Reference().offset, 1024);
  EXPECT_EQ(embedding_store.UsedBytes(), 4096);
}
TEST(EmbeddingStoreTest, BatchReservationIsAtomicAndPerMedia) {
  EmbeddingStore embedding_store(4096);
  auto held = Allocate(embedding_store, 2048);
  EXPECT_TRUE(embedding_store.Acquire({"", ""}, {1024, 2048}).second.empty());
  EXPECT_EQ(embedding_store.UsedBytes(), 2048);
  auto outputs = embedding_store.Acquire({"", ""}, {1024, 1024}).second;
  ASSERT_EQ(outputs.size(), 2);
  outputs.front().reset();
  EXPECT_EQ(embedding_store.UsedBytes(), 3072);
  EXPECT_NE(Allocate(embedding_store, 1024), nullptr);
}
TEST(EmbeddingStoreTest, BatchPlansAcrossFragmentedIntervalsWithoutConsumingFailedReservations) {
  EmbeddingStore store(8192, false);
  auto held = store.WaitAllocate(std::vector<uint64_t>(8, 1024));
  for (size_t index : {0, 2, 4, 5, 7}) held[index].reset();
  EXPECT_TRUE(store.Acquire({"", "", ""}, {1536, 512, 2048}).second.empty());
  EXPECT_EQ(store.UsedBytes(), 3072);

  auto batch = store.WaitAllocate({1536, 512, 1024, 1024, 512});
  ASSERT_EQ(batch.size(), 5);
  const std::vector<uint64_t> offsets{4096, 0, 2048, 7168, 512};
  for (size_t i = 0; i < batch.size(); ++i) EXPECT_EQ(batch[i]->Reference().offset, offsets[i]);
  EXPECT_EQ(store.UsedBytes(), 7680);

  batch[0].reset();
  auto merged = Allocate(store, 2048);
  ASSERT_NE(merged, nullptr);
  EXPECT_EQ(merged->Reference().offset, 4096);
  EXPECT_EQ(Allocate(store, 64), nullptr);
  batch.clear();
  held.clear();
  merged.reset();
  EXPECT_EQ(store.UsedBytes(), 0);
  EXPECT_NE(Allocate(store, 8192), nullptr);
}
TEST(EmbeddingStoreTest, EvictedRequestedHitsBecomeOrderedMissesWhileBorrowedEntriesStayAlive) {
  EmbeddingStore store(8192);
  void* cached_data = nullptr;
  for (int i = 0; i < 8; ++i) {
    auto allocation = Allocate(store, 1024);
    if (i == 5) cached_data = allocation->Data();
    store.Put(std::to_string(i), Value(allocation));
  }
  auto held = store.Get("0");
  auto batch = store.Acquire({"5", "new-a", "1", "new-b", "new-a"}, {1024, 1024, 1024, 2048, 1024});
  ASSERT_EQ(batch.first.size(), 5);
  EXPECT_EQ(batch.first[0].tensors.at("embeds").data, cached_data);
  EXPECT_EQ(batch.second[0], nullptr);
  EXPECT_TRUE(batch.first[2].tensors.empty());
  EXPECT_EQ(batch.second[1], batch.second[4]);
  ASSERT_NE(batch.second[1], nullptr);
  ASSERT_NE(batch.second[2], nullptr);
  ASSERT_NE(batch.second[3], nullptr);
  EXPECT_EQ(batch.second[1]->Reference().offset, 1024);
  EXPECT_EQ(batch.second[2]->Reference().offset, 2048);
  EXPECT_EQ(batch.second[3]->Reference().offset, 3072);
  EXPECT_EQ(batch.second[3]->Size(), 2048);
  EXPECT_FALSE(store.Get("0").tensors.empty());
  EXPECT_TRUE(store.Get("1").tensors.empty());
  store.Clear();
  held = {};
  batch = {};
  EXPECT_EQ(store.UsedBytes(), 0);
}
TEST(EmbeddingStoreTest, CachedAliasesDoNotPreventEviction) {
  EmbeddingStore embedding_store(4096);
  {
    auto allocation = Allocate(embedding_store, 4096);
    embedding_store.Put("first", Value(allocation));
    auto alias = embedding_store.Get("first");
    embedding_store.Put("second", alias.tensors);
    EXPECT_EQ(embedding_store.UsedBytes(), 4096);
  }
  auto allocation = Allocate(embedding_store, 4096);
  ASSERT_NE(allocation, nullptr);
  EXPECT_EQ(embedding_store.UsedBytes(), 4096);
}
TEST(EmbeddingStoreTest, AllocationOutlivesEmbeddingStore) {
  std::shared_ptr<EmbeddingAllocation> allocation;
  {
    EmbeddingStore embedding_store(4096);
    allocation = Allocate(embedding_store, 64);
    std::memset(allocation->Data(), 0x73, 64);
  }
  auto mapped = EmbeddingStore::Map(allocation->Reference());
  EXPECT_EQ(static_cast<uint8_t*>(mapped.get())[63], 0x73);
}
TEST(EmbeddingStoreTest, DoesNotUnlinkSharedMemoryItDidNotCreate) {
  std::string name;
  {
    EmbeddingStore store(4096);
    name = "/" + store.Reference().name;
    const int descriptor = shm_open(name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    ASSERT_GE(descriptor, 0);
    close(descriptor);
    EXPECT_THROW(store.Data(), std::system_error);
  }
  const int descriptor = shm_open(name.c_str(), O_RDWR, 0600);
  EXPECT_GE(descriptor, 0);
  if (descriptor >= 0) close(descriptor);
  shm_unlink(name.c_str());
}
TEST(EmbeddingStoreTest, ReplacingCacheKeepsBorrowedStorageAlive) {
  EmbeddingStore store(4096);
  auto first = store.WaitAllocate({2048}).front();
  std::memset(first->Data(), 0x11, first->Size());
  store.Put("image", Value(first));
  auto borrowed = store.Get("image");
  auto replacement = store.WaitAllocate({2048}).front();
  std::memset(replacement->Data(), 0x22, replacement->Size());
  store.Put("image", Value(replacement));
  first.reset();
  EXPECT_EQ(*static_cast<uint8_t*>(borrowed.tensors.at("embeds").data), 0x11);
  EXPECT_EQ(*static_cast<uint8_t*>(store.Get("image").tensors.at("embeds").data), 0x22);
  EXPECT_EQ(store.UsedBytes(), 4096U);
  borrowed = {};
  EXPECT_EQ(store.UsedBytes(), 2048U);
}
TEST(EmbeddingStoreTest, ProcessIndependentReference) {
  EmbeddingStore embedding_store(4096);
  auto allocation = Allocate(embedding_store, 64);
  const auto reference = allocation->Reference();
  auto child = fork();
  ASSERT_GE(child, 0);
  if (!child) {
    auto mapped = EmbeddingStore::Map(reference);
    std::memset(mapped.get(), 0x29, 64);
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  ASSERT_EQ(WEXITSTATUS(status), 0);
  EXPECT_EQ(static_cast<uint8_t*>(allocation->Data())[63], 0x29);
}
TEST(EmbeddingStoreTest, WaitingProducerResumesAfterRequestReleasesMemory) {
  EmbeddingStore embedding_store(4096);
  auto request = Allocate(embedding_store, 4096);
  embedding_store.Put("image", Value(request));
  auto next = std::async(std::launch::async, [&] { return embedding_store.WaitAllocate({4096}); });
  EXPECT_EQ(next.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
  request.reset();
  ASSERT_EQ(next.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  auto result = next.get();
  ASSERT_EQ(result.size(), 1);
  EXPECT_EQ(embedding_store.UsedBytes(), 4096);
}
#ifdef ENABLE_CUDA
TEST(EmbeddingStoreTest, StartupRegistrationPersistsUntilFirstRequestWithCacheDisabled) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP();
  EmbeddingStore store(1 << 20, false);
  store.Data();
  EmbeddingStore::MappingCache executor_mappings;
  void* startup_pointer = nullptr;
  {
    auto startup_mapping = EmbeddingStore::Map(store.Reference(), true);
    startup_pointer = startup_mapping.get();
  }
  EXPECT_EQ(store.UsedBytes(), 0u);
  auto first_request = Allocate(store, 4096);
  auto mapped = EmbeddingStore::Map(first_request->Reference(), true);
  EXPECT_EQ(mapped.get(), startup_pointer);
  cudaPointerAttributes attributes{};
  ASSERT_EQ(cudaPointerGetAttributes(&attributes, mapped.get()), cudaSuccess);
  EXPECT_EQ(attributes.type, cudaMemoryTypeHost);
  first_request.reset();
  EXPECT_EQ(store.UsedBytes(), 0u);
  ASSERT_EQ(cudaPointerGetAttributes(&attributes, startup_pointer), cudaSuccess);
  EXPECT_EQ(attributes.type, cudaMemoryTypeHost);
}

TEST(EmbeddingStoreTest, ExecutorMappingSupportsAsyncHostToDeviceCopy) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP();
  EmbeddingStore embedding_store(1 << 20);
  auto request = Allocate(embedding_store, 4096);
  std::memset(request->Data(), 0x57, request->Size());
  auto mapped = EmbeddingStore::Map(request->Reference(), true);
  void* device = nullptr;
  cudaStream_t stream;
  ASSERT_EQ(cudaMalloc(&device, 4096), cudaSuccess);
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(device, mapped.get(), 4096, cudaMemcpyHostToDevice, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  std::vector<uint8_t> output(4096);
  ASSERT_EQ(cudaMemcpy(output.data(), device, output.size(), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(output, std::vector<uint8_t>(4096, 0x57));
  cudaStreamDestroy(stream);
  cudaFree(device);
}
#endif
TEST(EmbeddingStoreTest, InvalidSizesCannotConsumeOrLoseCapacity) {
  EmbeddingStore store(4096);
  EXPECT_THROW(Allocate(store, 0), std::invalid_argument);
  EXPECT_THROW(store.WaitAllocate({0}), std::invalid_argument);
  EXPECT_THROW(Allocate(store, std::numeric_limits<uint64_t>::max()), std::invalid_argument);
  EXPECT_THROW(store.WaitAllocate({uint64_t{1} << 63, uint64_t{1} << 63}), std::invalid_argument);
  EXPECT_THROW((EmbeddingStore(std::numeric_limits<uint64_t>::max())), std::invalid_argument);
  EXPECT_EQ(store.UsedBytes(), 0);
  auto allocation = Allocate(store, 4096);
  ASSERT_NE(allocation, nullptr);
  allocation.reset();
  EXPECT_NE(Allocate(store, 4096), nullptr);
}

TEST(EmbeddingStoreTest, SharedSegmentIsCreatedOnceOnFirstUse) {
  EmbeddingStore store(4096);
  const auto name = "/" + store.Reference().name;
  EXPECT_EQ(shm_open(name.c_str(), O_RDWR, 0600), -1);
  EXPECT_TRUE(store.Get("absent").tensors.empty());
  std::vector<std::future<void*>> first;
  for (int i = 0; i < 8; ++i) first.push_back(std::async(std::launch::async, [&] { return store.Data(); }));
  auto pointer = first.front().get();
  for (size_t i = 1; i < first.size(); ++i) EXPECT_EQ(first[i].get(), pointer);
  const int fd = shm_open(name.c_str(), O_RDWR, 0600);
  ASSERT_GE(fd, 0);
  close(fd);
}

TEST(EmbeddingStoreTest, BatchAcquiresHitsAndMissesWithoutCopying) {
  EmbeddingStore store(4096);
  void* data;
  {
    auto cached = Allocate(store, 2048);
    data = cached->Data();
    store.Put("a", Value(cached));
  }
  auto batch = store.Acquire({"a", "b", "b"}, {2048, 2048, 2048});
  ASSERT_EQ(batch.first.size(), 3);
  EXPECT_EQ(batch.first[0].tensors.at("embeds").data, data);
  EXPECT_EQ(batch.second[0], nullptr);
  EXPECT_EQ(batch.second[1], batch.second[2]);
  EXPECT_EQ(store.UsedBytes(), 4096);
}

TEST(EmbeddingStoreTest, FailedBatchDoesNotPinHitsOrKeepPartialReservations) {
  EmbeddingStore store(4096);
  for (const auto* key : {"a", "b"}) {
    auto allocation = Allocate(store, 2048);
    store.Put(key, Value(allocation));
  }
  auto other = store.Get("b");
  auto batch = store.Acquire({"a", "c"}, {2048, 2048});
  EXPECT_TRUE(batch.first.empty());
  EXPECT_TRUE(batch.second.empty());
  EXPECT_EQ(store.UsedBytes(), 2048);
  EXPECT_NE(Allocate(store, 2048), nullptr);
  other = {};
  batch = store.Acquire({"a", "c"}, {2048, 2048});
  ASSERT_EQ(batch.second.size(), 2);
  EXPECT_NE(batch.second[0], nullptr);
  EXPECT_NE(batch.second[1], nullptr);
}

TEST(EmbeddingStoreTest, ConcurrentMixedBatchesCanMakeProgressAtFullCapacity) {
  EmbeddingStore store(4096);
  for (const auto* key : {"a", "b"}) {
    auto allocation = Allocate(store, 2048);
    store.Put(key, Value(allocation));
  }
  std::promise<void> start;
  auto gate = start.get_future().share();
  const auto run = [&](std::string hit, std::string miss) {
    gate.wait();
    auto batch = store.Acquire({hit, miss}, {2048, 2048}, true);
    return batch.first.size();
  };
  auto first = std::async(std::launch::async, run, "a", "c");
  auto second = std::async(std::launch::async, run, "b", "d");
  start.set_value();
  ASSERT_EQ(first.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  ASSERT_EQ(second.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  EXPECT_EQ(first.get(), 2);
  EXPECT_EQ(second.get(), 2);
  EXPECT_THROW(store.Acquire({"large"}, {8192}, true), std::invalid_argument);
}

TEST(EmbeddingStoreTest, DisabledCacheStillSharesRequestStorage) {
  EmbeddingStore store(4096, false);
  auto batch = store.Acquire({"a"}, {4096});
  ASSERT_EQ(batch.second.size(), 1);
  auto allocation = batch.second[0];
  store.Put("a", Value(allocation));
  EXPECT_TRUE(store.Get("a").tensors.empty());
  auto mapping = EmbeddingStore::Map(allocation->Reference());
  std::memset(mapping.get(), 0x42, 4096);
  EXPECT_EQ(*static_cast<uint8_t*>(allocation->Data()), 0x42);
  batch = {};
  allocation.reset();
  EXPECT_EQ(store.UsedBytes(), 0);
}

TEST(EmbeddingStoreTest, TracksPinnedBytesAndCacheHitCounters) {
  EmbeddingStore store(4096);
  EXPECT_EQ(store.PinnedBytes(), 0u);
  EXPECT_EQ(store.CacheHits(), 0u);
  EXPECT_EQ(store.CacheMisses(), 0u);

  auto miss_batch = store.Acquire({"img-a"}, {2048});
  ASSERT_EQ(miss_batch.second.size(), 1u);
  ASSERT_NE(miss_batch.second[0], nullptr);
  EXPECT_FALSE(miss_batch.second[0]->IsCacheHit());
  EXPECT_EQ(store.PinnedBytes(), 2048u);
  EXPECT_EQ(store.CacheHits(), 0u);
  EXPECT_EQ(store.CacheMisses(), 1u);

  store.Put("img-a", Value(miss_batch.second[0]));
  miss_batch = {};
  EXPECT_EQ(store.UsedBytes(), 2048u);
  EXPECT_EQ(store.PinnedBytes(), 0u);

  auto hit = store.Get("img-a");
  ASSERT_FALSE(hit.tensors.empty());
  EXPECT_TRUE(hit.tensors.at("embeds").owner->IsCacheHit());
  EXPECT_EQ(store.PinnedBytes(), 2048u);
  EXPECT_EQ(store.CacheHits(), 1u);
  EXPECT_EQ(store.CacheMisses(), 1u);

  hit = {};
  EXPECT_EQ(store.PinnedBytes(), 0u);

  auto mixed = store.Acquire({"img-a", "img-b"}, {2048, 2048});
  ASSERT_EQ(mixed.first.size(), 2u);
  EXPECT_TRUE(mixed.first[0].tensors.at("embeds").owner->IsCacheHit());
  EXPECT_FALSE(mixed.second[1]->IsCacheHit());
  EXPECT_EQ(store.PinnedBytes(), 4096u);
  EXPECT_EQ(store.CacheHits(), 2u);
  EXPECT_EQ(store.CacheMisses(), 2u);
}

TEST(EmbeddingStoreTest, MapValidatesReferenceBoundsAndExistingMappingConsistency) {
  EmbeddingStore store(4096);
  store.Data();
  const auto whole_pool = store.Reference();
  EXPECT_EQ(whole_pool.offset, 0u);
  EXPECT_EQ(whole_pool.bytes, 0u);
  auto base_mapping = EmbeddingStore::Map(whole_pool);
  ASSERT_NE(base_mapping, nullptr);

  auto missing_id = whole_pool;
  missing_id.embedding_store_id.clear();
  EXPECT_THROW(EmbeddingStore::Map(missing_id), std::invalid_argument);

  auto missing_name = whole_pool;
  missing_name.name.clear();
  EXPECT_THROW(EmbeddingStore::Map(missing_name), std::invalid_argument);

  auto zero_capacity = whole_pool;
  zero_capacity.capacity = 0;
  EXPECT_THROW(EmbeddingStore::Map(zero_capacity), std::invalid_argument);

  auto offset_past_end = whole_pool;
  offset_past_end.offset = whole_pool.capacity + 1;
  EXPECT_THROW(EmbeddingStore::Map(offset_past_end), std::invalid_argument);

  auto span_past_end = whole_pool;
  span_past_end.offset = whole_pool.capacity - 64;
  span_past_end.bytes = 128;
  EXPECT_THROW(EmbeddingStore::Map(span_past_end), std::invalid_argument);

  auto mismatched_capacity = whole_pool;
  mismatched_capacity.capacity = whole_pool.capacity * 2;
  EXPECT_THROW(EmbeddingStore::Map(mismatched_capacity), std::invalid_argument);

  auto mismatched_name = whole_pool;
  mismatched_name.name += "-tampered";
  EXPECT_THROW(EmbeddingStore::Map(mismatched_name), std::invalid_argument);
}

TEST(EmbeddingStoreTest, PutWithEmptyKeyIsNoOpAndDoesNotRetainAllocation) {
  EmbeddingStore store(4096);
  auto allocation = Allocate(store, 1024);
  ASSERT_NE(allocation, nullptr);
  store.Put("", Value(allocation));
  allocation.reset();
  EXPECT_TRUE(store.Get("").tensors.empty());
  EXPECT_EQ(store.UsedBytes(), 0u);
  EXPECT_EQ(store.PinnedBytes(), 0u);
}

TEST(EmbeddingStoreTest, UnlinkRemovesDirectoryEntryWhilePreservingMappingsAndAllocations) {
  EmbeddingStore store(8192);
  EXPECT_FALSE(store.IsUnlinked());
  auto first = store.WaitAllocate({2048}).front();
  std::memset(first->Data(), 0x5a, first->Size());
  auto mapped = EmbeddingStore::Map(first->Reference());
  const std::string name = "/" + store.Reference().name;
  const int before_fd = shm_open(name.c_str(), O_RDWR, 0600);
  ASSERT_GE(before_fd, 0);
  close(before_fd);

  store.Unlink();
  store.Unlink();  // Idempotent.
  EXPECT_TRUE(store.IsUnlinked());
  EXPECT_EQ(shm_open(name.c_str(), O_RDWR, 0600), -1);
  EXPECT_EQ(errno, ENOENT);
  EXPECT_EQ(static_cast<uint8_t*>(mapped.get())[0], 0x5a);

  auto second = store.WaitAllocate({2048}).front();
  std::memset(second->Data(), 0x3c, second->Size());
  auto second_mapped = EmbeddingStore::Map(second->Reference());
  EXPECT_EQ(static_cast<uint8_t*>(second_mapped.get())[0], 0x3c);
}

TEST(EmbeddingStoreTest, UnlinkBeforeInitializePreventsLateSegmentCreation) {
  EmbeddingStore store(4096);
  const std::string name = "/" + store.Reference().name;
  store.Unlink();
  EXPECT_TRUE(store.IsUnlinked());
  EXPECT_THROW(store.Data(), std::runtime_error);
  EXPECT_THROW(store.WaitAllocate({64}), std::runtime_error);
  EXPECT_EQ(shm_open(name.c_str(), O_RDWR, 0600), -1);
}

TEST(EmbeddingStoreTest, CleanupOrphanedSegmentsReclaimsKilledOwnerWhileKeepingLiveSegment) {
  EmbeddingStore live_store(4096);
  live_store.Data();
  const std::string live_name = "/" + live_store.Reference().name;

  int pipe_fds[2]{-1, -1};
  ASSERT_EQ(pipe(pipe_fds), 0);
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    close(pipe_fds[0]);
    auto* leaked = new EmbeddingStore(4096);
    leaked->Data();
    const std::string orphan_name = "/" + leaked->Reference().name;
    const ssize_t written = write(pipe_fds[1], orphan_name.data(), orphan_name.size());
    close(pipe_fds[1]);
    if (written != static_cast<ssize_t>(orphan_name.size())) _exit(2);
    raise(SIGKILL);
    _exit(1);
  }
  close(pipe_fds[1]);
  std::string orphan_name;
  char buffer[128];
  for (;;) {
    const ssize_t count = read(pipe_fds[0], buffer, sizeof(buffer));
    if (count <= 0) break;
    orphan_name.append(buffer, static_cast<size_t>(count));
  }
  close(pipe_fds[0]);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFSIGNALED(status));
  ASSERT_EQ(WTERMSIG(status), SIGKILL);
  ASSERT_FALSE(orphan_name.empty());

  const int orphan_before = shm_open(orphan_name.c_str(), O_RDWR, 0600);
  ASSERT_GE(orphan_before, 0);
  close(orphan_before);

  EmbeddingStore::CleanupOrphanedSegments();

  EXPECT_EQ(shm_open(orphan_name.c_str(), O_RDWR, 0600), -1);
  EXPECT_EQ(errno, ENOENT);
  const int live_after = shm_open(live_name.c_str(), O_RDWR, 0600);
  ASSERT_GE(live_after, 0);
  close(live_after);
}
}  // namespace
}  // namespace ksana_llm
