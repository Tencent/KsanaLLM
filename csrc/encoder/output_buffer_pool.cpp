/* Copyright 2026 Tencent Inc. All rights reserved.
==============================================================================*/
#include "encoder/output_buffer_pool.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace ksana_llm::encoder {
namespace {
void CheckSystem(bool ok, const char* operation) {
  if (!ok) {
    throw std::system_error(errno, std::generic_category(), operation);
  }
}
}  // namespace

std::string NewIdentity() {
  std::array<unsigned char, 16> random{};
  // 使用随机设备兼容未提供 getrandom 接口的旧版 libc。
  int fd;
  do {
    fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
  } while (fd < 0 && errno == EINTR);
  CheckSystem(fd >= 0, "open /dev/urandom");
  try {
    size_t filled = 0;
    while (filled < random.size()) {
      const auto count = read(fd, random.data() + filled, random.size() - filled);
      if (count < 0 && errno == EINTR) {
        continue;
      }
      CheckSystem(count >= 0, "read /dev/urandom");
      if (count == 0) {
        throw std::runtime_error("Unexpected EOF reading /dev/urandom");
      }
      filled += static_cast<size_t>(count);
    }
  } catch (...) {
    close(fd);
    throw;
  }
  close(fd);
  static constexpr char hex[] = "0123456789abcdef";
  std::string result;
  for (auto byte : random) {
    result.push_back(hex[byte >> 4]);
    result.push_back(hex[byte & 15]);
  }
  return result;
}

std::shared_ptr<OutputBufferPool> OutputBufferPool::Create(const std::string& client_id, uint64_t bytes,
                                                           std::function<void()> wake) {
  const uint64_t page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
  if (bytes == 0 || bytes > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - page) {
    throw std::invalid_argument("Encoder output arena size is invalid");
  }
  auto arena = std::shared_ptr<OutputBufferPool>(new OutputBufferPool);
  arena->bytes_ = (bytes + page - 1) / page * page;
  arena->id_ = NewIdentity();
  arena->name_ = "ksana-native-" + client_id + "-" + arena->id_;
  arena->wake_ = std::move(wake);
  const std::string path = "/" + arena->name_;
  int fd = shm_open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  CheckSystem(fd >= 0, "shm_open encoder output");
  arena->owns_name_ = true;
  try {
    CheckSystem(ftruncate(fd, static_cast<off_t>(arena->bytes_)) == 0, "ftruncate encoder output");
    void* mapping = mmap(nullptr, arena->bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CheckSystem(mapping != MAP_FAILED, "mmap encoder output");
    arena->address_ = mapping;
    close(fd);
    fd = -1;
    arena->free_.emplace(0, arena->bytes_);
    return arena;
  } catch (...) {
    if (fd >= 0) {
      close(fd);
    }
    throw;
  }
}

OutputBufferPool::~OutputBufferPool() {
  // 远端写入未确认结束时，客户端保留内存池及传输对象，直到进程退出。
  if (address_ != nullptr) {
    munmap(address_, bytes_);
  }
  if (owns_name_) {
    shm_unlink(("/" + name_).c_str());
  }
}

std::shared_ptr<OutputBuffer> OutputBufferPool::TryAllocate(uint64_t bytes) {
  if (bytes == 0 || bytes > std::numeric_limits<uint64_t>::max() - 63) {
    return {};
  }
  bytes = (bytes + 63) / 64 * 64;
  std::lock_guard<std::mutex> lock(mutex_);
  if (retired_) {
    return {};
  }
  for (auto it = free_.begin(); it != free_.end(); ++it) {
    if (it->second < bytes) {
      continue;
    }
    const auto offset = it->first;
    const auto remaining = it->second - bytes;
    free_.erase(it);
    if (remaining) {
      free_.emplace(offset + bytes, remaining);
    }
    return std::shared_ptr<OutputBuffer>(new OutputBuffer(shared_from_this(), offset, bytes));
  }
  return {};
}

void OutputBufferPool::Release(uint64_t offset, uint64_t length) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto next = free_.lower_bound(offset);
    if (next != free_.begin()) {
      auto previous = std::prev(next);
      if (previous->first + previous->second == offset) {
        offset = previous->first;
        length += previous->second;
        free_.erase(previous);
      }
    }
    next = free_.lower_bound(offset);
    if (next != free_.end() && offset + length == next->first) {
      length += next->second;
      free_.erase(next);
    }
    free_.emplace(offset, length);
  }
  if (wake_) {
    wake_();
  }
}

void OutputBufferPool::Retire() {
  if (retired_) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    retired_ = true;
  }
  if (owns_name_) {
    shm_unlink(("/" + name_).c_str());
    owns_name_ = false;
  }
}

OutputBuffer::~OutputBuffer() { pool_->Release(offset_, length_); }
void* OutputBuffer::Data(uint64_t relative_offset) const {
  if (relative_offset > length_) {
    throw std::out_of_range("Encoder allocation view");
  }
  return static_cast<uint8_t*>(pool_->address_) + offset_ + relative_offset;
}

}  // namespace ksana_llm::encoder
