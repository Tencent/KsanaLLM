/* Copyright 2026 Tencent Inc. All rights reserved.
==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace ksana_llm::encoder {

class OutputBufferPool;
// 持有已分配区间及其共享内存，最后一份引用释放时归还区间。
class OutputBuffer {
 public:
  ~OutputBuffer();
  void* Data(uint64_t relative_offset = 0) const;
  uint64_t Offset() const noexcept { return offset_; }
  uint64_t Length() const noexcept { return length_; }
  const std::shared_ptr<OutputBufferPool>& Pool() const noexcept { return pool_; }

 private:
  OutputBuffer(std::shared_ptr<OutputBufferPool> pool, uint64_t offset, uint64_t length)
      : pool_(std::move(pool)), offset_(offset), length_(length) {}
  std::shared_ptr<OutputBufferPool> pool_;
  uint64_t offset_;
  uint64_t length_;
  friend class OutputBufferPool;
};

// 编码输出的命名共享内存池；分配与回收在内部加锁，映射随最后一份引用释放。
class OutputBufferPool : public std::enable_shared_from_this<OutputBufferPool> {
 public:
  // bytes 必须非零，创建时按页向上对齐；wake 在区间归还后调用，用于唤醒等待分配的客户端。
  static std::shared_ptr<OutputBufferPool> Create(const std::string& client_id, uint64_t bytes,
                                                  std::function<void()> wake);
  ~OutputBufferPool();
  // 按 64 字节对齐分配；空间不足、大小无效或内存池已关闭时返回空指针。
  std::shared_ptr<OutputBuffer> TryAllocate(uint64_t bytes);
  // I/O 线程确认远端写入结束并注销传输后调用；解除共享内存名字，已有读者仍保留映射。
  void Retire();
  const std::string& Id() const noexcept { return id_; }
  const std::string& Name() const noexcept { return name_; }
  void* Data() const noexcept { return address_; }
  uint64_t Size() const noexcept { return bytes_; }

 private:
  OutputBufferPool() = default;
  void Release(uint64_t offset, uint64_t length);
  std::string id_;
  std::string name_;
  void* address_ = nullptr;
  uint64_t bytes_ = 0;
  std::map<uint64_t, uint64_t> free_;
  std::function<void()> wake_;
  mutable std::mutex mutex_;
  bool retired_ = false;
  bool owns_name_ = false;
  friend class OutputBuffer;
};

std::string NewIdentity();

}  // namespace ksana_llm::encoder
