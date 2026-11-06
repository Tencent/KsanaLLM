/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "torch_op/native_encoder_binding.h"

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "utils/request.h"
#include "utils/tensor.h"

namespace ksana_llm {
namespace encoder {
namespace {

Status AsStatus(const ClientStatus& value) { return Status(static_cast<RetCode>(value.code), value.message); }

ClientOptions ParseOptions(const std::string& text) {
  const auto value = nlohmann::json::parse(text);
  ClientOptions result;
  result.endpoint = value.at("endpoint");
  result.model_id = value.at("model_id");
  result.processor_digest = value.at("processor_digest");
  result.hidden_size = value.at("hidden_size");
  result.output_transport = value.value("output_transport", result.output_transport);
  result.arena_bytes = value.value("arena_bytes", result.arena_bytes);
  result.cache_bytes = value.value("cache_bytes", result.cache_bytes);
  result.startup_timeout_ms = value.value("startup_timeout_ms", result.startup_timeout_ms);
  result.close_timeout_ms = value.value("close_timeout_ms", result.close_timeout_ms);
  if (!result.hidden_size) {
    throw std::invalid_argument("Native encoder hidden_size is zero");
  }
  return result;
}

}  // namespace

NativeEncoderClient::NativeEncoderClient(const std::string& options)
    : client_(std::make_shared<EncoderClient>(ParseOptions(options))) {
  const auto status = client_->Open();
  if (!status) {
    throw std::runtime_error(status.message);
  }
}

std::shared_ptr<NativeEncoderRequest> NativeEncoderClient::Submit(std::string_view metadata,
                                                                  std::vector<std::vector<uint8_t>> frames,
                                                                  const std::shared_ptr<KsanaPythonInput>& source,
                                                                  std::vector<int> tokens) {
  if (!source) {
    throw std::invalid_argument("Native encoder requires a source input");
  }
  auto header = nlohmann::json::from_msgpack(metadata.begin(), metadata.end());
  auto request = client_->Submit(std::move(header), std::move(frames));
  return std::make_shared<NativeEncoderRequest>(std::move(request), *source, std::move(tokens));
}

Status NativeEncoderClient::Close() { return AsStatus(client_->Close()); }

NativeEncoderRequest::NativeEncoderRequest(std::shared_ptr<EncoderRequest> request, const KsanaPythonInput& source,
                                           std::vector<int> tokens)
    : request_(std::move(request)), target_(std::make_shared<KsanaPythonInput>()), id_(request_->Id()) {
  // 只继承推理参数，旧 embedding 不进入编码请求，也不复制长 token 序列。
  target_->model_name = source.model_name;
  target_->sampling_config = source.sampling_config;
  target_->return_cache_stat = source.return_cache_stat;
  target_->clear = source.clear;
  target_->request_target = source.request_target;
  target_->structured_output_regex = source.structured_output_regex;
  target_->draft_tokens = source.draft_tokens;
  target_->input_tokens = std::move(tokens);
}

Status NativeEncoderRequest::Wait() {
  std::lock_guard<std::mutex> lock(wait_mutex_);
  if (auto request = std::atomic_load(&request_)) {
    try {
      status_ = ApplyResult(request->Wait());
    } catch (const std::exception& error) {
      status_ = Status(RET_RUNTIME_FAILED, error.what());
    }
    std::atomic_store(&request_, std::shared_ptr<EncoderRequest>{});
  }
  return status_;
}

void NativeEncoderRequest::Cancel(const std::string& reason) {
  // Wait 阻塞时也必须能提交取消，不能取得 wait_mutex_。
  if (auto request = std::atomic_load(&request_)) {
    request->Cancel(reason);
  }
}

uint64_t NativeEncoderRequest::Id() const noexcept { return id_; }

std::shared_ptr<KsanaPythonInput> NativeEncoderRequest::Input() const { return target_; }

Status NativeEncoderRequest::ApplyResult(const ClientResult& result) {
  if (!result.status) {
    return AsStatus(result.status);
  }
  std::vector<Tensor> tensors;
  tensors.reserve(result.spans.size());
  for (const auto& span : result.spans) {
    Tensor tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {span.rows, span.columns});
    std::memcpy(tensor.GetPtr<void>(), span.data, tensor.GetTotalBytes());
    tensors.push_back(std::move(tensor));
  }
  // 先完成所有分配，再移动到输入，避免分配失败留下部分结果。
  auto positions = result.positions;
  std::string dtype = "bf16";
  auto& refit = target_->input_refit_embedding;
  refit.pos = std::move(positions);
  refit.embedding_tensors = std::move(tensors);
  refit.embedding_dtype = std::move(dtype);
  return Status();
}

void BindNativeEncoderClient(pybind11::module_& module) {
  // 导出 NativeEncoderRequest 到 Python。
  pybind11::class_<NativeEncoderRequest, std::shared_ptr<NativeEncoderRequest>>(module, "NativeEncoderRequest")
      .def("wait", &NativeEncoderRequest::Wait, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("cancel", &NativeEncoderRequest::Cancel, pybind11::arg("reason") = "consumer_closed")
      .def_property_readonly("id", &NativeEncoderRequest::Id)
      .def_property_readonly("input", &NativeEncoderRequest::Input);

  // 导出 NativeEncoderClient 到 Python。
  pybind11::class_<NativeEncoderClient, std::shared_ptr<NativeEncoderClient>>(module, "NativeEncoderClient")
      .def(pybind11::init([](const std::string& options) {
        pybind11::gil_scoped_release release;
        return std::make_shared<NativeEncoderClient>(options);
      }))
      .def(
          "submit",
          [](NativeEncoderClient& self, pybind11::bytes metadata, const pybind11::list& source,
             const std::shared_ptr<KsanaPythonInput>& input, std::vector<int> tokens) {
            std::vector<std::vector<uint8_t>> frames;
            frames.reserve(source.size());
            for (const auto& object : source) {
              if (!pybind11::isinstance<pybind11::bytes>(object)) {
                throw pybind11::type_error("Native encoder frames must contain bytes");
              }
              const auto bytes = pybind11::reinterpret_borrow<pybind11::bytes>(object);
              const std::string_view data = bytes;
              frames.emplace_back(data.begin(), data.end());
            }
            return self.Submit(static_cast<std::string_view>(metadata), std::move(frames), input, std::move(tokens));
          },
          pybind11::arg("header"), pybind11::arg("frames"), pybind11::arg("input"), pybind11::arg("tokens"))
      .def("close", &NativeEncoderClient::Close, pybind11::call_guard<pybind11::gil_scoped_release>());
}

}  // namespace encoder
}  // namespace ksana_llm
