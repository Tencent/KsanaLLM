/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "multimodal/encoder_client.h"
#include "utils/status.h"

namespace pybind11 {
class module_;
}

namespace ksana_llm {
struct KsanaPythonInput;

class Tensor;
// Recover the C++ allocation behind a Torch view returned by EmbeddingStore.
bool ReadEmbeddingTensor(const at::Tensor& source, Tensor& target, bool* is_cache_hit = nullptr);

namespace encoder {

// 一次编码请求，持有独立的新输入；等待成功后可将该输入提交推理。
class NativeEncoderRequest {
 public:
  NativeEncoderRequest(std::shared_ptr<EncoderRequest> request, const KsanaPythonInput& source,
                       std::vector<int> tokens);

  // 等待和取消可并发调用；重复等待返回同一状态，结果只写入一次。
  Status Wait();
  void Cancel(const std::string& reason = "consumer_closed");
  uint64_t Id() const noexcept;
  // 返回请求持有的新输入；调用方应在 Wait 成功后使用，等待期间不修改。
  std::shared_ptr<KsanaPythonInput> Input() const;

 private:
  Status ApplyResult(const ClientResult& result);

  std::shared_ptr<EncoderRequest> request_;
  std::shared_ptr<KsanaPythonInput> target_;
  Status status_;
  uint64_t id_;
  std::mutex wait_mutex_;
};

// 将独立编码客户端的结果转换为 KsanaLLM 模型输入。
class NativeEncoderClient {
 public:
  // options 是客户端选项的 JSON 字符串；构造时等待连接，失败时抛出异常。
  NativeEncoderClient(const std::string& options, std::shared_ptr<EmbeddingStore> embedding_store);

  // metadata 是 MessagePack 请求头，frames 是图片字节，tokens 是展开后的 token。
  // 从 source 复制推理参数并创建新输入，原输入及其 embedding 保持不变。
  std::shared_ptr<NativeEncoderRequest> Submit(std::string_view metadata, std::vector<std::vector<uint8_t>> frames,
                                               const std::shared_ptr<KsanaPythonInput>& source,
                                               std::vector<int> tokens);
  Status Close();

 private:
  std::shared_ptr<EncoderClient> client_;
};

// 在 libtorch_serving 模块中注册编码客户端和请求对象。
void BindNativeEncoderClient(pybind11::module_& module);

}  // namespace encoder
}  // namespace ksana_llm
