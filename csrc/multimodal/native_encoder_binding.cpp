/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/
#include "multimodal/native_encoder_binding.h"

#include <atomic>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "torch/csrc/autograd/python_variable.h"
#include "torch/csrc/utils/pybind.h"
#include "utils/request.h"
#include "utils/tensor.h"

namespace ksana_llm {
namespace {
struct EmbeddingTensorOwner {
  std::shared_ptr<EmbeddingAllocation> allocation;
  std::shared_ptr<const EmbeddingReference> reference;
};
void DeleteEmbeddingTensor(void* context) { delete static_cast<EmbeddingTensorOwner*>(context); }

at::ScalarType ParseEmbeddingScalarTypeString(const std::string& dtype) {
  if (dtype == "bf16" || dtype == "bfloat16" || dtype == "torch.bfloat16") return at::kBFloat16;
  if (dtype == "fp16" || dtype == "float16" || dtype == "half" || dtype == "torch.float16") return at::kHalf;
  if (dtype == "fp32" || dtype == "float32" || dtype == "float" || dtype == "torch.float32") return at::kFloat;
  size_t parsed = 0;
  int code = 0;
  try {
    code = std::stoi(dtype, &parsed);
  } catch (const std::exception&) {
    throw std::invalid_argument("Unsupported EmbeddingStore dtype: " + dtype);
  }
  if (parsed != dtype.size() || code < 0 || code >= static_cast<int>(at::ScalarType::NumOptions)) {
    throw std::invalid_argument("Unsupported EmbeddingStore dtype: " + dtype);
  }
  const auto scalar = static_cast<at::ScalarType>(code);
  if (scalar == at::ScalarType::Undefined) {
    throw std::invalid_argument("Unsupported EmbeddingStore dtype: " + dtype);
  }
  return scalar;
}

at::ScalarType ParseEmbeddingScalarType(const pybind11::handle& dtype) {
  if (THPDtype_Check(dtype.ptr())) {
    return reinterpret_cast<THPDtype*>(dtype.ptr())->scalar_type;
  }
  if (pybind11::isinstance<pybind11::str>(dtype)) {
    return ParseEmbeddingScalarTypeString(pybind11::cast<std::string>(dtype));
  }
  throw pybind11::type_error("EmbeddingStore dtype must be a torch.dtype or dtype string");
}

at::Tensor TorchEmbedding(const EmbeddingTensor& value) {
  const auto scalar = ParseEmbeddingScalarTypeString(value.dtype);
  std::vector<int64_t> shape(value.shape.begin(), value.shape.end());
  return at::for_blob(value.data, shape)
      .context(new EmbeddingTensorOwner{value.owner, value.reference}, DeleteEmbeddingTensor)
      .options(at::TensorOptions().dtype(scalar).device(at::kCPU))
      .make_tensor();
}
using Json = nlohmann::json;
Json DescribeEmbeddings(const pybind11::dict& values, std::vector<at::Tensor>& tensors) {
  const auto append_tensor = [&tensors](const pybind11::handle& value) {
    tensors.push_back(pybind11::cast<at::Tensor>(value).cpu().contiguous());
    return tensors.size() - 1;
  };
  Json layout = Json::object();
  for (auto item : values) {
    const auto name = pybind11::cast<std::string>(item.first);
    const auto value = item.second;
    // Transport frames belong to the input dictionary, never to the embedding cache.
    if (name == "__zmq_frames__") continue;
    if (THPVariable_Check(value.ptr())) {
      layout[name] = append_tensor(value);
    } else if (pybind11::isinstance<pybind11::list>(value)) {
      auto& indices = layout[name];
      indices = Json::array();
      for (auto tensor : pybind11::reinterpret_borrow<pybind11::list>(value)) {
        indices.push_back(append_tensor(tensor));
      }
    } else {
      if (!value.is_none() && !pybind11::isinstance<pybind11::bool_>(value) &&
          !pybind11::isinstance<pybind11::int_>(value) && !pybind11::isinstance<pybind11::float_>(value) &&
          !pybind11::isinstance<pybind11::str>(value)) {
        throw pybind11::type_error("EmbeddingStore fields must be tensors, lists of tensors, or scalar metadata");
      }
      layout[name] = Json{
          {"value", Json::parse(pybind11::cast<std::string>(pybind11::module_::import("json").attr("dumps")(value)))}};
    }
  }
  return layout;
}
pybind11::dict RestoreEmbedding(const Json& layout, const EmbeddingStore::Value& tensors) {
  const auto tensor_at = [&tensors](const Json& index) {
    return pybind11::cast(TorchEmbedding(tensors.at(std::to_string(index.get<size_t>()))));
  };
  pybind11::dict value;
  for (auto item = layout.begin(); item != layout.end(); ++item) {
    const auto name = pybind11::str(item.key());
    const auto& field = item.value();
    if (field.is_number_unsigned()) {
      value[name] = tensor_at(field);
    } else if (field.is_array()) {
      pybind11::list list;
      for (const auto& index : field) list.append(tensor_at(index));
      value[name] = std::move(list);
    } else {
      value[name] = pybind11::module_::import("json").attr("loads")(field.at("value").dump());
    }
  }
  return value;
}
EmbeddingStore::Entry CopyEmbeddings(EmbeddingStore& embedding_store, const pybind11::dict& tensors) {
  std::vector<at::Tensor> sources;
  auto layout = DescribeEmbeddings(tensors, sources);
  EmbeddingStore::Entry entry;
  entry.metadata = layout.dump();
  pybind11::gil_scoped_release release;
  std::vector<uint64_t> sizes;
  std::vector<size_t> missing;
  for (size_t i = 0; i < sources.size(); ++i) {
    const auto& source = sources[i];
    EmbeddingTensorOwner* context = nullptr;
    if (source.storage().data_ptr().get_deleter() == DeleteEmbeddingTensor)
      context = static_cast<EmbeddingTensorOwner*>(source.storage().data_ptr().get_context());
    if (context != nullptr && context->allocation != nullptr && context->reference != nullptr &&
        context->reference->embedding_store_id == embedding_store.Reference().embedding_store_id) {
      auto reference = std::make_shared<EmbeddingReference>(*context->reference);
      reference->offset += static_cast<const uint8_t*>(source.data_ptr()) -
                           static_cast<const uint8_t*>(source.storage().data_ptr().get());
      reference->bytes = source.nbytes();
      entry.tensors.emplace(std::to_string(i),
                            EmbeddingTensor{source.data_ptr(), std::to_string(static_cast<int>(source.scalar_type())),
                                            std::vector<size_t>(source.sizes().begin(), source.sizes().end()),
                                            context->allocation, std::move(reference)});
    } else {
      missing.push_back(i);
      sizes.push_back(source.nbytes());
    }
  }
  auto allocations = embedding_store.WaitAllocate(sizes);
  for (size_t j = 0; j < missing.size(); ++j) {
    auto i = missing[j];
    auto& tensor = sources[i];
    auto& allocation = allocations[j];
    std::memcpy(allocation->Data(), tensor.data_ptr(), tensor.nbytes());
    entry.tensors.emplace(std::to_string(i),
                          EmbeddingTensor{allocation->Data(), std::to_string(static_cast<int>(tensor.scalar_type())),
                                          std::vector<size_t>(tensor.sizes().begin(), tensor.sizes().end()), allocation,
                                          std::make_shared<EmbeddingReference>(allocation->Reference())});
  }
  return entry;
}

}  // namespace

bool ReadEmbeddingTensor(const at::Tensor& source, Tensor& target, bool* is_cache_hit) {
  if (is_cache_hit != nullptr) *is_cache_hit = false;
  if (!source.is_contiguous() || source.storage().data_ptr().get_deleter() != DeleteEmbeddingTensor) return false;
  auto* context = static_cast<EmbeddingTensorOwner*>(source.storage().data_ptr().get_context());
  if (context == nullptr || context->allocation == nullptr || context->reference == nullptr) return false;
  if (is_cache_hit != nullptr) {
    *is_cache_hit = context->allocation->IsCacheHit();
  }
  auto reference = std::make_shared<EmbeddingReference>(*context->reference);
  reference->offset +=
      static_cast<const uint8_t*>(source.data_ptr()) - static_cast<const uint8_t*>(source.storage().data_ptr().get());
  reference->bytes = source.nbytes();
  target = Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, GetDataTypeFromTorchType(source.scalar_type()),
                                      std::vector<size_t>(source.sizes().begin(), source.sizes().end()),
                                      source.data_ptr(), context->allocation, reference);
  return true;
}

namespace encoder {
namespace {

Status AsStatus(const ClientStatus& value) { return Status(static_cast<RetCode>(value.code), value.message); }

ClientOptions ParseOptions(const std::string& text, std::shared_ptr<EmbeddingStore> embedding_store) {
  const auto value = nlohmann::json::parse(text);
  ClientOptions result;
  result.endpoint = value.at("endpoint");
  result.model_id = value.at("model_id");
  result.processor_digest = value.at("processor_digest");
  result.hidden_size = value.at("hidden_size");
  result.output_transport = value.value("output_transport", result.output_transport);
  result.embedding_store = std::move(embedding_store);
  result.startup_timeout_ms = value.value("startup_timeout_ms", result.startup_timeout_ms);
  result.close_timeout_ms = value.value("close_timeout_ms", result.close_timeout_ms);
  if (!result.hidden_size) {
    throw std::invalid_argument("Native encoder hidden_size is zero");
  }
  return result;
}

}  // namespace

NativeEncoderClient::NativeEncoderClient(const std::string& options, std::shared_ptr<EmbeddingStore> embedding_store)
    : client_(std::make_shared<EncoderClient>(ParseOptions(options, std::move(embedding_store)))) {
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
    const bool shared = span.shared_region != nullptr;
    // Cache hits and newly encoded results share EmbeddingStore allocations.
    // Requests retain them until their inflight schedules have completed.
    Tensor tensor =
        shared ? Tensor::FromExternalMemory(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16,
                                            {span.rows, span.columns}, span.data, span.owner, span.shared_region)
               : Tensor(MemoryLocation::LOCATION_HOST, DataType::TYPE_BF16, {span.rows, span.columns});
    if (!shared) std::memcpy(tensor.GetPtr<void>(), span.data, tensor.GetTotalBytes());
    tensors.push_back(std::move(tensor));
  }
  // 先完成所有分配，再移动到输入，避免分配失败留下部分结果。
  auto positions = result.positions;
  std::string dtype = "bf16";
  auto& refit = target_->input_refit_embedding;
  refit.pos = std::move(positions);
  refit.embedding_tensors = std::move(tensors);
  refit.embedding_dtype = std::move(dtype);
  target_->embedding_cache_hit_count = result.embedding_cache_hit_count;
  return Status();
}

namespace {
void BindEmbeddingStore(pybind11::module_& module) {
  pybind11::class_<EmbeddingStore, std::shared_ptr<EmbeddingStore>>(module, "EmbeddingStore")
      .def(pybind11::init<uint64_t, bool>(), pybind11::arg("capacity"), pybind11::arg("enable_cache") = true)
      .def(
          "acquire",
          [](EmbeddingStore& self, const pybind11::list& keys, const std::vector<std::vector<size_t>>& shapes,
             const pybind11::object& dtype) {
            const auto scalar = ParseEmbeddingScalarType(dtype);
            const std::string normalized_dtype = std::to_string(static_cast<int>(scalar));
            std::vector<std::string> names;
            std::vector<uint64_t> sizes;
            if (keys.size() != shapes.size()) throw std::invalid_argument("Embedding keys and shapes differ");
            for (size_t i = 0; i < shapes.size(); ++i) {
              names.push_back(keys[i].is_none() ? "" : "plugin:" + std::string(pybind11::str(keys[i])));
              uint64_t bytes = c10::elementSize(scalar);
              for (auto dimension : shapes[i]) {
                if (!dimension || dimension > std::numeric_limits<uint64_t>::max() / bytes)
                  throw std::invalid_argument("Invalid embedding dimensions");
                bytes *= dimension;
              }
              sizes.push_back(bytes);
            }
            std::pair<std::vector<EmbeddingStore::Entry>, std::vector<std::shared_ptr<EmbeddingAllocation>>> batch;
            {
              pybind11::gil_scoped_release release;
              batch = self.Acquire(names, sizes, true);
            }
            pybind11::list values;
            std::vector<size_t> missing;
            std::map<EmbeddingAllocation*, size_t> aliases;
            for (size_t i = 0; i < names.size(); ++i) {
              const auto& allocation = batch.second[i];
              if (!allocation) {
                values.append(RestoreEmbedding(Json::parse(batch.first[i].metadata), batch.first[i].tensors));
              } else {
                auto previous = aliases.find(allocation.get());
                if (previous != aliases.end()) {
                  values.append(values[previous->second]);
                  continue;
                }
                aliases.emplace(allocation.get(), i);
                missing.push_back(i);
                pybind11::dict value;
                value["embeds"] = TorchEmbedding({allocation->Data(), normalized_dtype, shapes[i], allocation,
                                                  std::make_shared<EmbeddingReference>(allocation->Reference())});
                values.append(value);
              }
            }
            return pybind11::make_tuple(values, missing);
          },
          pybind11::arg("keys"), pybind11::arg("shapes"), pybind11::arg("dtype") = pybind11::str("bf16"))
      .def("get",
           [](EmbeddingStore& self, const pybind11::object& key) -> pybind11::object {
             auto value = self.Get("plugin:" + std::string(pybind11::str(key)));
             if (value.tensors.empty()) return pybind11::none();
             return RestoreEmbedding(Json::parse(value.metadata), value.tensors);
           })
      .def("put",
           [](EmbeddingStore& self, const pybind11::object& key, const pybind11::dict& tensors) {
             auto value = CopyEmbeddings(self, tensors);
             auto result = RestoreEmbedding(Json::parse(value.metadata), value.tensors);
             self.Put("plugin:" + std::string(pybind11::str(key)), std::move(value.tensors), std::move(value.metadata));
             return result;
           })
      .def("clear", &EmbeddingStore::Clear)
      .def("unlink", &EmbeddingStore::Unlink)
      .def_property_readonly("is_unlinked", &EmbeddingStore::IsUnlinked)
      .def("size", &EmbeddingStore::UsedBytes)
      .def("pinned_size", &EmbeddingStore::PinnedBytes)
      .def_property_readonly("cache_hits", &EmbeddingStore::CacheHits)
      .def_property_readonly("cache_misses", &EmbeddingStore::CacheMisses)
      .def_property_readonly("capacity", [](const EmbeddingStore& self) { return self.Reference().capacity; });
}
}  // namespace

void BindNativeEncoderClient(pybind11::module_& module) {
  BindEmbeddingStore(module);

  // 导出 NativeEncoderRequest 到 Python。
  pybind11::class_<NativeEncoderRequest, std::shared_ptr<NativeEncoderRequest>>(module, "NativeEncoderRequest")
      .def("wait", &NativeEncoderRequest::Wait, pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("cancel", &NativeEncoderRequest::Cancel, pybind11::arg("reason") = "consumer_closed")
      .def_property_readonly("id", &NativeEncoderRequest::Id)
      .def_property_readonly("input", &NativeEncoderRequest::Input);

  // 导出 NativeEncoderClient 到 Python。
  pybind11::class_<NativeEncoderClient, std::shared_ptr<NativeEncoderClient>>(module, "NativeEncoderClient")
      .def(pybind11::init([](const std::string& options, std::shared_ptr<EmbeddingStore> embedding_store) {
        pybind11::gil_scoped_release release;
        return std::make_shared<NativeEncoderClient>(options, std::move(embedding_store));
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
