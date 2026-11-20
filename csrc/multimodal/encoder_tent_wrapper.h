/* Copyright 2026 Tencent Inc. All rights reserved.
==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ksana_llm::encoder {

// 远端写入完成的通知，peer 标识发送端，token 对应编码响应中的完成凭据。
struct OutputNotification {
  std::string peer;
  std::string token;
};

// 编码客户端在同一个 I/O 线程上读取通知和注销内存；接口不依赖 TENT SDK。
class OutputReceiverInterface {
 public:
  virtual ~OutputReceiverInterface() = default;
  virtual std::string GetSegmentName() const = 0;
  virtual std::vector<OutputNotification> ReceiveNotifications() = 0;
  // 调用方须先确认远端写入已结束；注销失败时须保留 receiver 和底层内存。
  virtual void Retire() = 0;
};

// 将非空共享内存注册给 TENT。length 以字节计，shm_name 不包含开头的 '/'。
// SDK 在独立的 C++20 编译单元中使用；未启用 TENT 或注册失败时抛出异常。
std::unique_ptr<OutputReceiverInterface> MakeEncoderTentWrapper(void* address, uint64_t length,
                                                                const std::string& shm_name);

}  // namespace ksana_llm::encoder
