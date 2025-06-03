/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once
#include <chrono>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "ksana_llm/transfer/transfer_types.h"
#include "ksana_llm/utils/blocking_queue.h"
#include "ksana_llm/utils/waiter.h"

namespace ksana_llm {

#define TASK_MANAGER_DEFAULT_EXPIRE_MINUTES 15

struct TaskKey {
  int req_id;
  int block_idx;
  int layer_idx;
  int device_idx;
  int token;

  TaskKey() : req_id(0), block_idx(0), layer_idx(0), device_idx(0), token(0) {}
  TaskKey(int req, int block, int layer, int device, int tok)
      : req_id(req), block_idx(block), layer_idx(layer), device_idx(device), token(tok) {}
  TaskKey(const TaskKey& other) = default;
  TaskKey(TaskKey&& other) noexcept = default;
  TaskKey& operator=(const TaskKey& other) = default;
  TaskKey& operator=(TaskKey&& other) noexcept = default;
  bool operator==(const TaskKey& other) const {
    return req_id == other.req_id && block_idx == other.block_idx && layer_idx == other.layer_idx &&
           device_idx == other.device_idx && token == other.token;
  }
  std::string ToString() const {
    std::ostringstream oss;
    oss << "req_id=" << req_id << ", block_idx=" << block_idx << ", layer_idx=" << layer_idx
        << ", device_idx=" << device_idx << ", token=" << token;
    return oss.str();
  }
  struct Hash {
    size_t operator()(const TaskKey& key) const {
      return std::hash<int>()(key.req_id) ^ (std::hash<int>()(key.block_idx) << 1) ^
             (std::hash<int>()(key.layer_idx) << 2) ^ (std::hash<int>()(key.device_idx) << 3) ^
             (std::hash<int>()(key.token) << 4);
    }
  };

  // Serialize TaskKey to binary data
  std::vector<uint8_t> Serialize() const {
    std::vector<uint8_t> data(sizeof(TaskKey));
    uint8_t* ptr = data.data();

    // Copy all fields to binary buffer
    memcpy(ptr, &req_id, sizeof(int));
    ptr += sizeof(int);

    memcpy(ptr, &block_idx, sizeof(int));
    ptr += sizeof(int);

    memcpy(ptr, &layer_idx, sizeof(int));
    ptr += sizeof(int);

    memcpy(ptr, &device_idx, sizeof(int));
    ptr += sizeof(int);

    memcpy(ptr, &token, sizeof(int));

    return data;
  }

  // Deserialize binary data to TaskKey
  static TaskKey Deserialize(const std::vector<uint8_t>& data) {
    if (data.size() < sizeof(TaskKey)) {
      // Handle error: insufficient data
      return TaskKey();
    }

    TaskKey key;
    const uint8_t* ptr = data.data();

    // Extract all fields from binary buffer
    memcpy(&key.req_id, ptr, sizeof(int));
    ptr += sizeof(int);

    memcpy(&key.block_idx, ptr, sizeof(int));
    ptr += sizeof(int);

    memcpy(&key.layer_idx, ptr, sizeof(int));
    ptr += sizeof(int);

    memcpy(&key.device_idx, ptr, sizeof(int));
    ptr += sizeof(int);

    memcpy(&key.token, ptr, sizeof(int));

    return key;
  }

  // 批量反序列化：根据长度自动判断
  static std::vector<TaskKey> DeserializeBatch(const std::vector<uint8_t>& data) {
    std::vector<TaskKey> result;
    size_t n = data.size() / sizeof(TaskKey);
    if (n == 0 || data.size() % sizeof(TaskKey) != 0) return result;
    result.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const uint8_t* ptr = data.data() + i * sizeof(TaskKey);
      TaskKey key;
      memcpy(&key.req_id, ptr, sizeof(int));
      ptr += sizeof(int);
      memcpy(&key.block_idx, ptr, sizeof(int));
      ptr += sizeof(int);
      memcpy(&key.layer_idx, ptr, sizeof(int));
      ptr += sizeof(int);
      memcpy(&key.device_idx, ptr, sizeof(int));
      ptr += sizeof(int);
      memcpy(&key.token, ptr, sizeof(int));
      result.push_back(key);
    }
    return result;
  }

  // 批量反序列化：根据长度自动判断
  static std::vector<TaskKey> DeserializeTaskKeys(const char* data, size_t size) {
    std::vector<TaskKey> result;
    if (size == sizeof(TaskKey)) {
      std::vector<uint8_t> buf(data, data + size);
      result.push_back(TaskKey::Deserialize(buf));
    } else if (size % sizeof(TaskKey) == 0) {
      std::vector<uint8_t> buf(data, data + size);
      result = TaskKey::DeserializeBatch(buf);
    }
    return result;
  }

  // 批量序列化
  static std::vector<uint8_t> BatchSerialize(const std::vector<TaskKey>& keys) {
    std::vector<uint8_t> buf;
    buf.reserve(keys.size() * sizeof(TaskKey) + sizeof(uint64_t));
    for (const auto& k : keys) {
      auto single = k.Serialize();
      buf.insert(buf.end(), single.begin(), single.end());
    }
    return buf;
  }
};

class TaskManager {
 public:
  using TaskNotifyCallback = std::function<void()>;

  TaskManager() = default;
  ~TaskManager() = default;

  // 记录淘汰时间默认（15分钟）
  static constexpr std::chrono::minutes kDefaultExpire = std::chrono::minutes(TASK_MANAGER_DEFAULT_EXPIRE_MINUTES);

  TaskKey CreateTaskKey(std::shared_ptr<TransferTask> const& task) {
    return TaskKey(task->req_id, task->tensor.block_idx, task->tensor.layer_idx, task->tensor.device_idx, task->token);
  }

  using GroupDevKey = std::pair<std::string, int>;
  struct GroupDevKeyHash {
    std::size_t operator()(const GroupDevKey& k) const {
      return std::hash<std::string>()(k.first) ^ (std::hash<int>()(k.second) << 1);
    }
  };

  std::unordered_map<GroupDevKey, std::vector<TaskKey>, GroupDevKeyHash> GroupByGroupKeyAndDevice(
      const std::vector<TaskKey>& batch) {
    std::unordered_map<GroupDevKey, std::vector<TaskKey>, GroupDevKeyHash> grouped;
    for (const auto& tk : batch) {
      auto it = task_map_.find(tk);
      if (it == task_map_.end() || !it->second) continue;
      const std::string& group_key = it->second->addr;
      int device_idx = tk.device_idx;
      grouped[{group_key, device_idx}].push_back(tk);
    }
    return grouped;
  }

  void AddTask(const TaskKey& key, std::shared_ptr<TransferTask> task) {
    std::lock_guard<std::mutex> lock(buffer_mutex_);
    task_map_[key] = task;
  }

  std::shared_ptr<TransferTask> GetTask(const TaskKey& key) {
    std::lock_guard<std::mutex> lock(buffer_mutex_);
    auto it = task_map_.find(key);
    if (it != task_map_.end()) {
      return it->second;
    }
    return nullptr;
  }

  void CompleteTask(const TaskKey& key) {
    std::lock_guard<std::mutex> lock(buffer_mutex_);
    auto it = task_map_.find(key);
    if (it != task_map_.end() && it->second != nullptr) {
      it->second->is_completed = true;
      task_map_.erase(it);
    }
    // If task not found, silently ignore - it may have been already completed or never existed
  }

  void Shutdown() {
    std::lock_guard<std::mutex> lock(buffer_mutex_);
    task_map_.clear();
    processing_buffer_.Stop();
  }

  BlockingQueue<TaskKey> processing_buffer_;
  std::shared_ptr<Waiter> send_waiter_ = nullptr;
  std::unordered_map<TaskKey, std::shared_ptr<TransferTask>, TaskKey::Hash> task_map_;
  std::mutex buffer_mutex_;
};

}  // namespace ksana_llm