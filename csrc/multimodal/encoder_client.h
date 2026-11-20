/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include "multimodal/embedding_store.h"
#include "utils/ret_code.h"

namespace ksana_llm::encoder {

struct ClientStatus {
  int code = RET_SUCCESS;
  std::string message;
  explicit operator bool() const noexcept { return code == RET_SUCCESS; }
};

struct ClientOptions {
  std::string endpoint;
  std::string model_id;
  std::string processor_digest;
  std::string output_transport = "shmem";
  uint64_t hidden_size = 0;
  std::shared_ptr<EmbeddingStore> embedding_store;
  uint64_t startup_timeout_ms = 600000;
  uint64_t close_timeout_ms = 60000;
};

// BF16 编码输出的 CPU 内存视图，owner 持有底层存储。
// 拷贝和析构仅管理原生内存引用，不调用 Python、GPU 回调或网络 RPC。
struct EncodedSpan {
  void* data = nullptr;
  uint64_t rows = 0;
  uint64_t columns = 0;
  std::shared_ptr<EmbeddingAllocation> owner;
  std::shared_ptr<const EmbeddingReference> shared_region;
};

struct ClientResult {
  ClientStatus status;
  std::vector<int> positions;
  std::vector<EncodedSpan> spans;
  int embedding_cache_hit_count = 0;
};

// 一次异步编码请求，保存完成状态、编码结果和取消操作。
class EncoderRequest {
 public:
  ~EncoderRequest();
  uint64_t Id() const noexcept;
  bool Completed() const;
  // 返回值仅在请求对象存活期间有效，需要独立保存时应显式复制。
  const ClientResult& Wait() const;
  // 取消当前逻辑请求；其他等待方仍可使用共享编码任务。
  // 没有其他等待方时，等待远端确认写入结束后再完成。
  // 传输失败返回不可用状态和空输出，并保留写入状态未知的目标内存。
  void Cancel(const std::string& reason = "consumer_closed");

 private:
  struct State;
  explicit EncoderRequest(std::shared_ptr<State> state);
  std::shared_ptr<State> state_;
  friend class EncoderClient;
};

// 异步编码客户端，由一个 I/O 线程管理控制连接、输出接收和图片结果共享。
class EncoderClient {
 public:
  // I/O 线程每接纳一批请求、每完成一个请求后各调用一次，用于观测和测试同步。
  // 回调在 I/O 线程执行，必须快速返回，不得阻塞或重入客户端。
  using IoObserver = std::function<void()>;

  explicit EncoderClient(ClientOptions options);
  ~EncoderClient();
  EncoderClient(const EncoderClient&) = delete;
  EncoderClient& operator=(const EncoderClient&) = delete;

  // 启动 I/O 线程并等待服务端 READY；所有 ZMQ/TENT 操作由该线程执行。
  // 启动期间会话被关闭时返回不可用状态，不会返回未就绪的成功结果。
  // 模型权重和处理器语义在会话内固定；变更时关闭并新建客户端，缓存及在途结果不跨会话共享。
  ClientStatus Open();
  // header.images[i] 包含 frame/start/count/content_hash/digest。digest 是该 frame 原始字节的
  // 32 字节 SHA-256，与 count 一起决定图片在缓存和在途共享中的身份。
  // I/O 线程只发布结果、不执行调用方代码；观测回调是唯一例外，它必须快速返回。
  // 结果的拷贝和使用都在 request->Wait() 的调用线程上进行。
  std::shared_ptr<EncoderRequest> Submit(nlohmann::json header, std::vector<std::vector<uint8_t>> frames);
  // 可在运行中替换观测回调；传入空函数清除。
  void SetIoObserver(IoObserver observer);
  // 请求关闭会话并等待 I/O 线程退出；服务端成功 BYE 确认该会话的远端写入已经结束。
  // 断连或超时后，保留写入状态未知的内存池。
  ClientStatus Close();

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace ksana_llm::encoder
