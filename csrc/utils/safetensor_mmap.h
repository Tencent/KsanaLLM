/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <map>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "utils/logger.h"
#include "utils/tensor.h"

namespace ksana_llm {

// RAII mmap holder for a safetensors file.
//
// Usage:
//   SafetensorMmap m("path/to/model.safetensors");
//   if (!m.IsValid() || !m.ParseHeader()) { ... }
//   Tensor t = m.CreateTensorView("embed.weight");
//   // t points into the mmap; m must outlive t.
//
// Thread-safe to read via CreateTensorView from multiple threads while the
// mmap exists, but construction/destruction are not synchronized externally.
class SafetensorMmap {
 public:
  explicit SafetensorMmap(const std::string& filepath) : filepath_(filepath) {
    fd_ = open(filepath.c_str(), O_RDONLY);
    if (fd_ < 0) return;

    struct stat sb;
    if (fstat(fd_, &sb) == -1) {
      close(fd_);
      fd_ = -1;
      return;
    }
    file_size_ = static_cast<size_t>(sb.st_size);

    ptr_ = mmap(nullptr, file_size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (ptr_ == MAP_FAILED) {
      close(fd_);
      fd_ = -1;
      ptr_ = nullptr;
      return;
    }
    close(fd_);
    fd_ = -1;
  }

  ~SafetensorMmap() {
    if (ptr_ != nullptr && ptr_ != MAP_FAILED) {
      munmap(ptr_, file_size_);
    }
    if (fd_ >= 0) {
      close(fd_);
    }
  }

  SafetensorMmap(const SafetensorMmap&) = delete;
  SafetensorMmap& operator=(const SafetensorMmap&) = delete;

  bool IsValid() const { return ptr_ != nullptr && ptr_ != MAP_FAILED; }
  const std::string& filepath() const { return filepath_; }
  size_t file_size() const { return file_size_; }

  // Parse the safetensors header (must be called before CreateTensorView / HasTensor).
  bool ParseHeader() {
    if (!IsValid()) return false;

    char* data = static_cast<char*>(ptr_);
    const size_t header_size = *reinterpret_cast<const size_t*>(data);
    if (header_size == 0 || header_size + sizeof(size_t) > file_size_) {
      KLLM_LOG_ERROR << "Invalid safetensors header size: " << header_size << " for file size " << file_size_;
      return false;
    }

    const std::string header_str(reinterpret_cast<const char*>(data + sizeof(size_t)), header_size);
    try {
      header_ = nlohmann::json::parse(header_str);
    } catch (const std::exception& e) {
      KLLM_LOG_ERROR << "Failed to parse safetensors header: " << e.what();
      return false;
    }
    // data_offsets in the header are relative to the data section, which starts after
    // the 8-byte header-length prefix + the header JSON itself.
    data_base_ = sizeof(size_t) + header_size;
    return true;
  }

  // Check whether a tensor exists in the header (silent, for probe loops).
  bool HasTensor(const std::string& tensor_name) const {
    if (!IsValid() || header_.is_null()) return false;
    return header_.find(tensor_name) != header_.end();
  }

  // Find a tensor in the safetensors file and return a Tensor pointing into the mmap.
  // Returns an invalid Tensor (empty shape) when the name is not found. Logs an error on
  // failure; use HasTensor first for silent probing.
  Tensor CreateTensorView(const std::string& tensor_name) const {
    if (!IsValid() || header_.is_null()) {
      KLLM_LOG_ERROR << "Mmap not valid or header not parsed for file " << filepath_;
      return Tensor();
    }
    auto it = header_.find(tensor_name);
    if (it == header_.end()) {
      KLLM_LOG_ERROR << "Tensor " << tensor_name << " not found in " << filepath_;
      return Tensor();
    }
    return CreateTensorViewImpl(it);
  }

 private:
  // Look up a tensor by header iterator (no logging — caller handles diagnostics).
  Tensor CreateTensorViewImpl(nlohmann::json::const_iterator it) const {
    const auto& meta = it.value();
    const size_t beg = meta["data_offsets"][0];
    const std::vector<size_t> shape = meta["shape"].get<std::vector<size_t>>();

    static const std::map<std::string, DataType> kDtypeMap = {
        {"F16", TYPE_FP16},         {"F32", TYPE_FP32},         {"BF16", TYPE_BF16},
        {"F8_E4M3", TYPE_FP8_E4M3}, {"F8_E8M0", TYPE_FP8_E8M0},
    };
    const DataType dtype = kDtypeMap.at(meta["dtype"]);

    return Tensor(MemoryLocation::LOCATION_HOST, dtype, shape,
                  reinterpret_cast<void*>(static_cast<char*>(ptr_) + data_base_ + beg));
  }

  std::string filepath_;
  int fd_ = -1;
  void* ptr_ = nullptr;
  size_t file_size_ = 0;
  // Byte offset of the data section (= 8 + header JSON length), set by ParseHeader.
  // safetensors data_offsets are relative to this base, not to the file start.
  size_t data_base_ = 0;
  nlohmann::json header_;
};

}  // namespace ksana_llm