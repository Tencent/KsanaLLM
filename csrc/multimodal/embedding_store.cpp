/* Copyright 2026 Tencent Inc. All rights reserved.
==============================================================================*/
#include "multimodal/embedding_store.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <utility>

#ifdef ENABLE_CUDA
#  include <cuda_runtime_api.h>
#endif

#include "profiler/reporter.h"
#include "utils/logger.h"

namespace ksana_llm {
namespace {
void CheckSystem(bool success, const char* operation) {
  if (!success) throw std::system_error(errno, std::generic_category(), operation);
}
class FileDescriptor {
 public:
  FileDescriptor(int descriptor, const char* operation) : descriptor_(descriptor) {
    CheckSystem(descriptor_ >= 0, operation);
  }
  ~FileDescriptor() {
    if (descriptor_ >= 0) close(descriptor_);
  }
  FileDescriptor(const FileDescriptor&) = delete;
  FileDescriptor& operator=(const FileDescriptor&) = delete;
  int Get() const { return descriptor_; }

 private:
  int descriptor_;
};
bool IsHexDigit(char ch) noexcept {
  return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
}
bool IsEmbeddingSegmentName(const char* name) noexcept {
  static constexpr char kPrefix[] = "ksana-embedding-";
  static constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
  static constexpr size_t kIdLen = 32;
  if (std::strncmp(name, kPrefix, kPrefixLen) != 0) return false;
  for (size_t i = 0; i < kIdLen; ++i) {
    if (!IsHexDigit(name[kPrefixLen + i])) return false;
  }
  return name[kPrefixLen + kIdLen] == '\0';
}
// Persistent per-UID lock file in /dev/shm serializing segment creation+lease acquisition
// against startup orphan scanning so a newly created segment cannot be probed before flock.
class CoordinationLock {
 public:
  CoordinationLock() {
    const uid_t uid = geteuid();
    const std::string path = "/dev/shm/.ksana-embedding-" + std::to_string(uid) + ".lock";
    fd_ = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    CheckSystem(fd_ >= 0, "open EmbeddingStore coordination lock");
    struct stat st{};
    if (fstat(fd_, &st) != 0) {
      const int error = errno;
      close(fd_);
      throw std::system_error(error, std::generic_category(), "stat EmbeddingStore coordination lock");
    }
    if (!S_ISREG(st.st_mode) || st.st_uid != uid) {
      close(fd_);
      throw std::runtime_error("Invalid EmbeddingStore coordination lock file ownership or mode");
    }
    while (flock(fd_, LOCK_EX) != 0) {
      if (errno != EINTR) {
        const int error = errno;
        close(fd_);
        throw std::system_error(error, std::generic_category(), "lock EmbeddingStore coordinator");
      }
    }
  }
  ~CoordinationLock() {
    if (fd_ >= 0) close(fd_);
  }
  CoordinationLock(const CoordinationLock&) = delete;
  CoordinationLock& operator=(const CoordinationLock&) = delete;

 private:
  int fd_ = -1;
};
uint64_t Align(uint64_t bytes, uint64_t alignment) {
  if (!bytes || bytes > std::numeric_limits<uint64_t>::max() - (alignment - 1)) {
    throw std::invalid_argument("Invalid EmbeddingStore allocation size");
  }
  return (bytes + alignment - 1) / alignment * alignment;
}
uint64_t TotalBytes(const std::vector<uint64_t>& sizes) {
  uint64_t total = 0;
  for (auto size : sizes) {
    const auto aligned = Align(size, 64);
    if (aligned > std::numeric_limits<uint64_t>::max() - total) {
      throw std::invalid_argument("EmbeddingStore allocation total overflows");
    }
    total += aligned;
  }
  return total;
}

struct Mapping {
  explicit Mapping(const EmbeddingReference& reference) : name(reference.name), capacity(reference.capacity) {
    FileDescriptor descriptor(shm_open(("/" + name).c_str(), O_RDWR | O_CLOEXEC, 0),
                              "open EmbeddingStore shared memory");
    data = mmap(nullptr, capacity, PROT_READ | PROT_WRITE, MAP_SHARED, descriptor.Get(), 0);
    CheckSystem(data != MAP_FAILED, "map EmbeddingStore");
  }
  Mapping(const Mapping&) = delete;
  Mapping& operator=(const Mapping&) = delete;
  ~Mapping() {
#ifdef ENABLE_CUDA
    if (!Unregister()) return;
#endif
    munmap(data, capacity);
  }
  void Register() {
#ifdef ENABLE_CUDA
    if (registered) return;
    if (!Unregister()) throw std::runtime_error("Cannot clear partial EmbeddingStore CUDA registration");

    const char* force = std::getenv("KSANA_EMBEDDING_STORE_FORCE_SEGMENTED_REGISTRATION");
    const bool force_segmented = force && std::strcmp(force, "1") == 0;
    auto status = force_segmented ? cudaErrorInvalidValue
                                 : cudaHostRegister(data, capacity, cudaHostRegisterPortable);
    if (status == cudaSuccess) {
      registered_chunks = 1;
      registered = true;
      return;
    }
    cudaGetLastError();
    if (status != cudaErrorInvalidValue && status != cudaErrorMemoryAllocation) {
      throw std::runtime_error(cudaGetErrorString(status));
    }

    KLLM_LOG_INFO << "EmbeddingStore using segmented CUDA registration, bytes=" << capacity
                  << ", chunk_bytes=" << kChunkBytes
                  << ", reason=" << (force_segmented ? "forced" : cudaGetErrorString(status));
    for (size_t offset = 0; offset < capacity;) {
      const size_t bytes = std::min(kChunkBytes, capacity - offset);
      status = cudaHostRegister(static_cast<uint8_t*>(data) + offset, bytes, cudaHostRegisterPortable);
      if (status != cudaSuccess) {
        cudaGetLastError();
        Unregister();
        throw std::runtime_error("Segmented EmbeddingStore CUDA registration failed at offset " +
                                 std::to_string(offset) + ": " + cudaGetErrorString(status));
      }
      ++registered_chunks;
      offset += bytes;
    }
    cuda_chunk_bytes.store(kChunkBytes, std::memory_order_relaxed);
    registered = true;
#endif
  }

#ifdef ENABLE_CUDA
  bool Unregister() {
    while (registered_chunks > 0) {
      auto* address = static_cast<uint8_t*>(data) + (registered_chunks - 1) * kChunkBytes;
      const auto status = cudaHostUnregister(address);
      if (status != cudaSuccess) {
        KLLM_LOG_ERROR << "EmbeddingStore CUDA unregister failed: " << cudaGetErrorString(status);
        cudaGetLastError();
        return false;
      }
      --registered_chunks;
    }
    return true;
  }
  static constexpr size_t kChunkBytes = 128 << 20;
  size_t registered_chunks = 0;
  bool registered = false;
#endif
  const std::string name;
  const size_t capacity;
  void* data = nullptr;
  std::atomic<size_t> cuda_chunk_bytes{0};
};
struct Mappings {
  std::mutex mutex;
  std::map<std::string, std::unique_ptr<Mapping>> values;
};
std::shared_ptr<Mappings> ProcessMappings() {
  static std::mutex mutex;
  static std::weak_ptr<Mappings> current;
  std::lock_guard<std::mutex> lock(mutex);
  auto mappings = current.lock();
  if (!mappings) current = mappings = std::make_shared<Mappings>();
  return mappings;
}
}  // namespace

std::string NewEmbeddingIdentity() {
  std::array<unsigned char, 16> bytes{};
  std::ifstream input("/dev/urandom", std::ios::binary);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
    throw std::runtime_error("Cannot read EmbeddingStore identity from /dev/urandom");
  }
  static constexpr char hex[] = "0123456789abcdef";
  std::string result;
  for (auto byte : bytes) {
    result += hex[byte >> 4];
    result += hex[byte & 15];
  }
  return result;
}

struct EmbeddingAllocation::Memory {
  EmbeddingReference reference;
  std::string name;
  std::atomic<void*> data{nullptr};
  mutable std::mutex init_mutex;
  bool unlinked = false;
  std::optional<FileDescriptor> lease;
  std::mutex mutex;
  std::map<uint64_t, uint64_t> free;
  uint64_t largest_free = 0;
  uint64_t used = 0;
  std::atomic<uint64_t> pinned{0};
  mutable std::atomic<bool> high_watermark_warned{false};
  uint64_t generation = 0;
  uint64_t changes = 0;
  std::condition_variable released;
  std::shared_ptr<const std::function<void()>> wakeup;
  void CheckHighPinnedWaterMark(uint64_t pinned_bytes) const {
    if (reference.capacity > 0 && pinned_bytes * 10 > reference.capacity * 9 &&
        !high_watermark_warned.exchange(true)) {
      const double ratio = static_cast<double>(pinned_bytes) * 100.0 / static_cast<double>(reference.capacity);
      KLLM_LOG_WARNING << "EmbeddingStore pinned in-flight memory exceeds 90% capacity: pinned_bytes=" << pinned_bytes
                       << ", capacity=" << reference.capacity << " (" << ratio << "%)";
    }
  }
  bool RemoveName() noexcept {
    if (!lease) return true;
    if (shm_unlink(name.c_str()) != 0 && errno != ENOENT) {
      const int error = errno;
      KLLM_LOG_WARNING << "Cannot unlink EmbeddingStore " << name << ": " << std::strerror(error);
      return false;
    }
    lease.reset();
    return true;
  }
  void Initialize() {
    if (data.load(std::memory_order_acquire) != nullptr) return;
    std::lock_guard<std::mutex> lock(init_mutex);
    if (data.load(std::memory_order_relaxed) != nullptr) return;
    if (unlinked) {
      throw std::runtime_error("Cannot initialize an unlinked EmbeddingStore");
    }
    CoordinationLock coord_lock;
    if (!RemoveName()) throw std::runtime_error("Cannot clear previous EmbeddingStore shared memory");
    lease.emplace(shm_open(name.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600),
                  "create EmbeddingStore shared memory");
    if (flock(lease->Get(), LOCK_EX | LOCK_NB) != 0) {
      const int error = errno;
      RemoveName();
      // Without a lock, retrying later could unlink a replacement at this name.
      lease.reset();
      throw std::system_error(error, std::generic_category(), "lock EmbeddingStore shared memory");
    }
    try {
      // Use a separate file description so mmap cannot keep the advisory lock alive.
      FileDescriptor map_fd(shm_open(name.c_str(), O_RDWR | O_CLOEXEC, 0), "open EmbeddingStore mapping descriptor");
      CheckSystem(ftruncate(map_fd.Get(), reference.capacity) == 0, "size EmbeddingStore");
      auto address = mmap(nullptr, reference.capacity, PROT_READ | PROT_WRITE, MAP_SHARED, map_fd.Get(), 0);
      CheckSystem(address != MAP_FAILED, "create EmbeddingStore mapping");
      data.store(address, std::memory_order_release);
    } catch (...) {
      RemoveName();
      throw;
    }
  }
  void Unlink() noexcept {
    std::lock_guard<std::mutex> lock(init_mutex);
    if (!unlinked && RemoveName()) unlinked = true;
  }
  bool IsUnlinked() const noexcept {
    std::lock_guard<std::mutex> lock(init_mutex);
    return unlinked;
  }
  ~Memory() {
    if (void* ptr = data.load(std::memory_order_acquire)) {
      munmap(ptr, reference.capacity);
    }
    RemoveName();
  }
  void Changed() {
    std::shared_ptr<const std::function<void()>> notify;
    {
      std::lock_guard<std::mutex> lock(mutex);
      ++changes;
      notify = wakeup;
    }
    released.notify_all();
    if (notify) (*notify)();
  }
  void Release(std::map<uint64_t, uint64_t>::node_type interval) {
    std::shared_ptr<const std::function<void()>> notify;
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto offset = interval.key();
      auto length = interval.mapped();
      used -= length;
      auto next = free.lower_bound(offset);
      if (next != free.begin()) {
        auto previous = std::prev(next);
        if (previous->first + previous->second == offset) {
          offset = previous->first;
          length += previous->second;
          free.erase(previous);
        }
      }
      next = free.lower_bound(offset);
      if (next != free.end() && offset + length == next->first) {
        length += next->second;
        free.erase(next);
      }
      interval.key() = offset;
      interval.mapped() = length;
      free.insert(std::move(interval));
      largest_free = std::max(largest_free, length);
      ++changes;
      notify = wakeup;
    }
    released.notify_all();
    if (notify) (*notify)();
  }
};

struct EmbeddingAllocation::Block {
  // Attached only when Reserve commits; staged handles own no pool interval yet.
  std::shared_ptr<Memory> memory;
  EmbeddingReference reference;
  std::map<uint64_t, uint64_t>::node_type interval;
  std::atomic<size_t> readers{0};
  ~Block() {
    if (memory) memory->Release(std::move(interval));
  }
};
EmbeddingAllocation::EmbeddingAllocation(std::shared_ptr<Block> block) : block_(std::move(block)) { ++block_->readers; }
EmbeddingAllocation::EmbeddingAllocation(const EmbeddingAllocation& other) : EmbeddingAllocation(other, false) {}
EmbeddingAllocation::EmbeddingAllocation(const EmbeddingAllocation& other, bool cached)
    : block_(other.block_), cached_(cached), cache_hit_(!cached && (other.cached_ || other.cache_hit_)) {
  if (!cached_) {
    if (block_->readers.fetch_add(1) == 0 && block_->memory) {
      const uint64_t mapped = block_->interval.mapped();
      const uint64_t pinned_now = block_->memory->pinned.fetch_add(mapped) + mapped;
      block_->memory->CheckHighPinnedWaterMark(pinned_now);
    }
  }
}
EmbeddingAllocation::~EmbeddingAllocation() {
  const uint64_t mapped = (!cached_ && block_->memory) ? block_->interval.mapped() : 0;
  const bool unused = !cached_ && --block_->readers == 0;
  const bool last = block_.use_count() == 1;
  auto memory = block_->memory;
  block_.reset();
  if (unused && memory) {
    const uint64_t pinned_after = memory->pinned.fetch_sub(mapped) - mapped;
    if (pinned_after * 10 <= memory->reference.capacity * 8) {
      memory->high_watermark_warned.store(false);
    }
    if (!last) memory->Changed();
  }
}
const EmbeddingReference& EmbeddingAllocation::Reference() const { return block_->reference; }
void* EmbeddingAllocation::Data(uint64_t offset) const {
  return static_cast<uint8_t*>(block_->memory->data.load(std::memory_order_acquire)) + block_->reference.offset +
         offset;
}

struct EmbeddingStore::Implementation {
  std::shared_ptr<EmbeddingAllocation::Memory> memory = std::make_shared<EmbeddingAllocation::Memory>();
  MappingCache mappings;
  bool enable_cache;
  std::atomic<uint64_t> cache_hits{0};
  std::atomic<uint64_t> cache_misses{0};
  std::mutex mutex;
  std::list<std::pair<std::string, Entry>> cache;
  std::map<std::string, decltype(cache)::iterator> index;

  Entry Borrow(decltype(cache)::iterator entry) {
    cache.splice(cache.begin(), cache, entry);
    auto result = entry->second;
    for (auto& [name, tensor] : result.tensors) {
      tensor.owner = std::make_shared<EmbeddingAllocation>(*tensor.owner);
    }
    return result;
  }

  bool Evict(decltype(cache)::iterator& cursor, std::string& key) {
    while (cursor != cache.begin()) {
      auto entry = --cursor;
      const bool unused = std::all_of(entry->second.tensors.begin(), entry->second.tensors.end(),
                                      [](const auto& item) { return item.second.owner->block_->readers.load() == 0; });
      if (!unused) continue;
      index.erase(entry->first);
      key = std::move(entry->first);
      cursor = cache.erase(entry);
      return true;
    }
    return false;
  }

  std::vector<std::shared_ptr<EmbeddingAllocation>> Reserve(const std::vector<uint64_t>& sizes) {
    if (sizes.empty()) return {};
    std::lock_guard<std::mutex> lock(memory->mutex);
    if (TotalBytes(sizes) > memory->reference.capacity - memory->used ||
        *std::max_element(sizes.begin(), sizes.end()) > memory->largest_free)
      return {};
    // Plan only the intervals this batch uses, without copying the whole free list.
    std::map<uint64_t, uint64_t> consumed;
    std::vector<uint64_t> offsets;
    offsets.reserve(sizes.size());
    for (auto size : sizes) {
      const auto bytes = Align(size, 64);
      auto found = std::find_if(memory->free.begin(), memory->free.end(), [&](const auto& interval) {
        if (interval.second < bytes) return false;
        auto used = consumed.find(interval.first);
        return interval.second - (used == consumed.end() ? 0 : used->second) >= bytes;
      });
      if (found == memory->free.end()) return {};
      auto& used = consumed[found->first];
      offsets.push_back(found->first + used);
      used += bytes;
    }
    std::vector<std::shared_ptr<EmbeddingAllocation>> allocations;
    allocations.reserve(sizes.size());
    std::map<uint64_t, uint64_t> release_nodes;
    for (size_t i = 0; i < sizes.size(); ++i) {
      auto block = std::make_shared<EmbeddingAllocation::Block>();
      block->reference = memory->reference;
      block->reference.offset = offsets[i];
      block->reference.bytes = sizes[i];
      block->reference.generation = memory->generation + i + 1;
      auto interval = release_nodes.emplace(offsets[i], Align(sizes[i], 64)).first;
      block->interval = release_nodes.extract(interval);
      allocations.emplace_back(new EmbeddingAllocation(std::move(block)));
    }
    memory->Initialize();
    // All throwing work precedes the commit. Keep each free-list node for allocation-free release.
    bool update_largest = false;
    for (auto [offset, bytes] : consumed) {
      auto interval = memory->free.extract(offset);
      update_largest |= interval.mapped() == memory->largest_free;
      if (interval.mapped() > bytes) {
        interval.key() += bytes;
        interval.mapped() -= bytes;
        memory->free.insert(std::move(interval));
      }
    }
    if (update_largest) {
      memory->largest_free = 0;
      for (const auto& [offset, bytes] : memory->free) memory->largest_free = std::max(memory->largest_free, bytes);
    }
    uint64_t batch_pinned = 0;
    for (const auto& allocation : allocations) {
      allocation->block_->memory = memory;
      const uint64_t mapped = allocation->block_->interval.mapped();
      memory->used += mapped;
      batch_pinned += mapped;
    }
    const uint64_t pinned_now = memory->pinned.fetch_add(batch_pinned) + batch_pinned;
    memory->generation += sizes.size();
    memory->CheckHighPinnedWaterMark(pinned_now);
    return allocations;
  }
};

EmbeddingStore::EmbeddingStore(uint64_t capacity, bool enable_cache) : impl_(std::make_unique<Implementation>()) {
  impl_->enable_cache = enable_cache;
  auto& memory = *impl_->memory;
  memory.reference.embedding_store_id = NewEmbeddingIdentity();
  memory.reference.name = "ksana-embedding-" + memory.reference.embedding_store_id;
  memory.name = "/" + memory.reference.name;
  memory.reference.capacity = Align(capacity, sysconf(_SC_PAGESIZE));
  memory.free.emplace(0, memory.reference.capacity);
  memory.largest_free = memory.reference.capacity;
}
EmbeddingStore::~EmbeddingStore() = default;
EmbeddingStore::Entry EmbeddingStore::Get(const std::string& key) {
  if (!impl_->enable_cache || key.empty()) return {};
  std::lock_guard<std::mutex> lock(impl_->mutex);
  auto found = impl_->index.find(key);
  if (found == impl_->index.end()) {
    impl_->cache_misses.fetch_add(1, std::memory_order_relaxed);
    REPORT_METRIC("embedding_cache_hit_ratio", 0.0);
    return {};
  }
  auto result = impl_->Borrow(found->second);
  impl_->cache_hits.fetch_add(1, std::memory_order_relaxed);
  uint64_t hit_bytes = 0;
  for (const auto& [name, tensor] : result.tensors) {
    if (tensor.owner) hit_bytes += tensor.owner->Size();
  }
  REPORT_COUNTER("embedding_cache_hit_req_num", static_cast<size_t>(1));
  REPORT_COUNTER("embedding_cache_hit_num", static_cast<size_t>(1));
  REPORT_COUNTER("embedding_cache_hit_bytes", static_cast<size_t>(hit_bytes));
  REPORT_METRIC("embedding_cache_hit_ratio", 1.0);
  return result;
}
void EmbeddingStore::Put(const std::string& key, Value value, std::string metadata) {
  if (!impl_->enable_cache || key.empty()) return;
  for (auto& [name, tensor] : value) {
    tensor.owner = std::shared_ptr<EmbeddingAllocation>(new EmbeddingAllocation(*tensor.owner, true));
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  auto [found, inserted] = impl_->index.try_emplace(key, impl_->cache.end());
  try {
    impl_->cache.emplace_front(key, Entry{std::move(value), std::move(metadata)});
  } catch (...) {
    if (inserted) impl_->index.erase(found);
    throw;
  }
  if (!inserted) impl_->cache.erase(found->second);
  found->second = impl_->cache.begin();
}
void EmbeddingStore::Clear() {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->index.clear();
  impl_->cache.clear();
}
std::vector<std::shared_ptr<EmbeddingAllocation>> EmbeddingStore::WaitAllocate(const std::vector<uint64_t>& bytes) {
  return Acquire(std::vector<std::string>(bytes.size()), bytes, true).second;
}
std::pair<std::vector<EmbeddingStore::Entry>, std::vector<std::shared_ptr<EmbeddingAllocation>>>
EmbeddingStore::Acquire(const std::vector<std::string>& keys, const std::vector<uint64_t>& bytes, bool wait) {
  if (keys.size() != bytes.size()) throw std::invalid_argument("Embedding keys and sizes differ");
  if (keys.empty()) return {};
  std::map<std::string, size_t> unique;
  std::vector<size_t> source;
  std::vector<uint64_t> sizes;
  for (size_t i = 0; i < keys.size(); ++i) {
    auto previous = keys[i].empty() ? unique.end() : unique.find(keys[i]);
    if (previous != unique.end()) {
      if (bytes[i] != bytes[previous->second]) throw std::invalid_argument("Repeated embedding has different sizes");
      source.push_back(previous->second);
    } else {
      if (!keys[i].empty()) unique.emplace(keys[i], i);
      source.push_back(i);
      sizes.push_back(bytes[i]);
    }
  }
  const uint64_t total_bytes = TotalBytes(sizes);
  if (total_bytes > Reference().capacity) {
    throw std::invalid_argument("Embedding exceeds EmbeddingStore capacity: requested_bytes=" +
                                std::to_string(total_bytes) + ", capacity=" + std::to_string(Reference().capacity));
  }
  auto& memory = *impl_->memory;
  for (;;) {
    uint64_t changes;
    {
      std::lock_guard<std::mutex> lock(memory.mutex);
      changes = memory.changes;
    }
    {
      std::lock_guard<std::mutex> lock(impl_->mutex);
      std::vector<uint64_t> missing;
      std::vector<size_t> indices;
      for (size_t i = 0; i < keys.size(); ++i) {
        if (source[i] == i && (!impl_->enable_cache || keys[i].empty() || !impl_->index.count(keys[i]))) {
          if (indices.empty()) {
            missing.reserve(keys.size());
            indices.reserve(keys.size());
          }
          indices.push_back(i);
          missing.push_back(bytes[i]);
        }
      }
      auto eviction_cursor = impl_->cache.end();
      std::string evicted;
      do {
        auto allocations = impl_->Reserve(missing);
        if (missing.empty() || !allocations.empty()) {
          std::pair<std::vector<Entry>, std::vector<std::shared_ptr<EmbeddingAllocation>>> result;
          result.first.resize(keys.size());
          result.second.resize(keys.size());
          for (size_t j = 0; j < indices.size(); ++j) result.second[indices[j]] = std::move(allocations[j]);
          for (size_t i = 0; i < keys.size(); ++i) {
            if (source[i] != i) {
              result.first[i] = result.first[source[i]];
              result.second[i] = result.second[source[i]];
            } else if (!result.second[i]) {
              result.first[i] = impl_->Borrow(impl_->index.at(keys[i]));
            }
          }
          if (impl_->enable_cache) {
            size_t hits = 0;
            size_t misses = 0;
            uint64_t hit_bytes = 0;
            for (size_t i = 0; i < keys.size(); ++i) {
              if (keys[i].empty()) continue;
              if (!result.second[i]) {
                ++hits;
                hit_bytes += bytes[i];
              } else {
                ++misses;
              }
            }
            if (hits > 0 || misses > 0) {
              if (hits > 0) {
                impl_->cache_hits.fetch_add(hits, std::memory_order_relaxed);
                REPORT_COUNTER("embedding_cache_hit_req_num", static_cast<size_t>(1));
                REPORT_COUNTER("embedding_cache_hit_num", hits);
                REPORT_COUNTER("embedding_cache_hit_bytes", static_cast<size_t>(hit_bytes));
              }
              if (misses > 0) {
                impl_->cache_misses.fetch_add(misses, std::memory_order_relaxed);
              }
              REPORT_METRIC("embedding_cache_hit_ratio",
                            static_cast<double>(hits) / static_cast<double>(hits + misses));
            }
          }
          return result;
        }
        if (!impl_->Evict(eviction_cursor, evicted)) break;
        // A requested cache hit may itself be evicted before the whole batch fits.
        if (auto found = unique.find(evicted); found != unique.end()) {
          const auto index = found->second;
          const auto slot = std::lower_bound(indices.begin(), indices.end(), index) - indices.begin();
          indices.insert(indices.begin() + slot, index);
          missing.insert(missing.begin() + slot, bytes[index]);
        }
      } while (true);
    }
    if (!wait) return {};
    std::unique_lock<std::mutex> lock(memory.mutex);
    if (memory.changes == changes) {
      KLLM_LOG_WARNING << "EmbeddingStore::Acquire is blocked waiting for memory release: requested_bytes="
                       << total_bytes << ", used_bytes=" << memory.used
                       << ", pinned_bytes=" << std::min(memory.pinned.load(), memory.used)
                       << ", capacity=" << memory.reference.capacity;
    }
    memory.released.wait(lock, [&] { return memory.changes != changes; });
  }
}
void EmbeddingStore::SetWakeup(std::function<void()> wakeup) {
  auto notify = wakeup ? std::make_shared<const std::function<void()>>(std::move(wakeup)) : nullptr;
  std::lock_guard<std::mutex> lock(impl_->memory->mutex);
  impl_->memory->wakeup = std::move(notify);
}
const EmbeddingReference& EmbeddingStore::Reference() const { return impl_->memory->reference; }
void* EmbeddingStore::Data() const {
  impl_->memory->Initialize();
  return impl_->memory->data.load(std::memory_order_acquire);
}
bool EmbeddingStore::IsInitialized() const {
  return impl_->memory->data.load(std::memory_order_acquire) != nullptr;
}
void EmbeddingStore::Unlink() noexcept { impl_->memory->Unlink(); }
bool EmbeddingStore::IsUnlinked() const noexcept { return impl_->memory->IsUnlinked(); }
void EmbeddingStore::CleanupOrphanedSegments() noexcept {
  try {
    CoordinationLock coord_lock;
    const int raw_dir_fd = open("/dev/shm", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (raw_dir_fd < 0) {
      if (errno != ENOENT) {
        KLLM_LOG_WARNING << "Cannot open /dev/shm to clean orphaned EmbeddingStore segments: " << std::strerror(errno);
      }
      return;
    }
    DIR* dir = fdopendir(raw_dir_fd);
    if (dir == nullptr) {
      const int error = errno;
      close(raw_dir_fd);
      KLLM_LOG_WARNING << "Cannot read /dev/shm directory: " << std::strerror(error);
      return;
    }
    const int dfd = dirfd(dir);
    const uid_t uid = geteuid();
    while (struct dirent* entry = readdir(dir)) {
      if (!IsEmbeddingSegmentName(entry->d_name)) continue;
      struct stat link_stat{};
      if (fstatat(dfd, entry->d_name, &link_stat, AT_SYMLINK_NOFOLLOW) != 0) continue;
      if (!S_ISREG(link_stat.st_mode) || link_stat.st_uid != uid) continue;
      const int seg_fd = openat(dfd, entry->d_name, O_RDWR | O_CLOEXEC | O_NOFOLLOW);
      if (seg_fd < 0) {
        if (errno != ENOENT && errno != ELOOP) {
          KLLM_LOG_WARNING << "Cannot open candidate EmbeddingStore segment /dev/shm/" << entry->d_name << ": "
                           << std::strerror(errno);
        }
        continue;
      }
      struct stat fd_stat{};
      if (fstat(seg_fd, &fd_stat) != 0 || !S_ISREG(fd_stat.st_mode) || fd_stat.st_uid != uid) {
        close(seg_fd);
        continue;
      }
      if (flock(seg_fd, LOCK_EX | LOCK_NB) != 0) {
        if (errno != EWOULDBLOCK && errno != EAGAIN && errno != EINTR) {
          KLLM_LOG_WARNING << "Cannot probe lock on /dev/shm/" << entry->d_name << ": " << std::strerror(errno);
        }
        close(seg_fd);
        continue;
      }
      struct stat current_stat{};
      if (fstatat(dfd, entry->d_name, &current_stat, AT_SYMLINK_NOFOLLOW) == 0 &&
          current_stat.st_dev == fd_stat.st_dev && current_stat.st_ino == fd_stat.st_ino) {
        if (unlinkat(dfd, entry->d_name, 0) == 0) {
          KLLM_LOG_INFO << "Reclaimed orphaned EmbeddingStore segment /dev/shm/" << entry->d_name << " ("
                        << fd_stat.st_size << " bytes)";
        } else if (errno != ENOENT) {
          KLLM_LOG_WARNING << "Failed to unlink orphaned EmbeddingStore segment /dev/shm/" << entry->d_name << ": "
                           << std::strerror(errno);
        }
      }
      close(seg_fd);
    }
    closedir(dir);
  } catch (const std::exception& error) {
    KLLM_LOG_WARNING << "EmbeddingStore orphan cleanup skipped: " << error.what();
  } catch (...) {
    KLLM_LOG_WARNING << "EmbeddingStore orphan cleanup skipped due to unknown error";
  }
}
uint64_t EmbeddingStore::UsedBytes() const {
  std::lock_guard<std::mutex> lock(impl_->memory->mutex);
  return impl_->memory->used;
}
uint64_t EmbeddingStore::PinnedBytes() const {
  std::lock_guard<std::mutex> lock(impl_->memory->mutex);
  return std::min(impl_->memory->pinned.load(), impl_->memory->used);
}
uint64_t EmbeddingStore::CacheHits() const { return impl_->cache_hits.load(std::memory_order_relaxed); }
uint64_t EmbeddingStore::CacheMisses() const { return impl_->cache_misses.load(std::memory_order_relaxed); }
EmbeddingStore::MappingCache::MappingCache() : state_(ProcessMappings()) {}
EmbeddingStore::MappingCache::~MappingCache() = default;
namespace {
std::shared_ptr<void> MapRegion(const EmbeddingReference& reference, bool register_cuda,
                                std::shared_ptr<const std::atomic<size_t>>* cuda_chunk_bytes) {
  if (reference.embedding_store_id.empty() || reference.name.empty() || reference.capacity == 0 ||
      reference.offset > reference.capacity || reference.bytes > reference.capacity - reference.offset) {
    throw std::invalid_argument("Invalid EmbeddingReference bounds");
  }
  auto mappings = ProcessMappings();
  std::lock_guard<std::mutex> lock(mappings->mutex);
  auto& mapping = mappings->values[reference.embedding_store_id];
  if (!mapping) mapping = std::make_unique<Mapping>(reference);
  if (mapping->capacity != reference.capacity || mapping->name != reference.name) {
    throw std::invalid_argument("EmbeddingReference mismatches existing EmbeddingStore mapping");
  }
  if (register_cuda) mapping->Register();
  if (cuda_chunk_bytes) {
    *cuda_chunk_bytes = std::shared_ptr<const std::atomic<size_t>>(mappings, &mapping->cuda_chunk_bytes);
  }
  return std::shared_ptr<void>(mappings, static_cast<uint8_t*>(mapping->data) + reference.offset);
}
}  // namespace

std::shared_ptr<void> EmbeddingStore::Map(const EmbeddingReference& reference, bool register_cuda) {
  return MapRegion(reference, register_cuda, nullptr);
}

std::shared_ptr<void> EmbeddingStore::MapForTensor(EmbeddingReference& reference) {
  return MapRegion(reference, false, &reference.cuda_chunk_bytes);
}

}  // namespace ksana_llm
