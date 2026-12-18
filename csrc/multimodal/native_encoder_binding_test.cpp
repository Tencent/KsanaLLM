/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "multimodal/native_encoder_binding.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <zmq.hpp>

#include "gtest/gtest.h"
#include "pybind11/embed.h"
#include "pybind11/stl.h"
#include "torch/csrc/utils/pybind.h"

#include "engine/model_driver.h"
#include "multimodal/embedding_store.h"
#include "utils/request.h"
#include "utils/tensor.h"

namespace ksana_llm {
namespace encoder {
namespace {

using Json = nlohmann::json;

class NativeEncoderBindingTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!Py_IsInitialized()) interpreter_ = std::make_unique<pybind11::scoped_interpreter>();
    auto path = pybind11::module_::import("sys").attr("path");
    path.attr("insert")(0, BINDING_TEST_PYTHON_PACKAGES);
    path.attr("insert")(0, BINDING_TEST_LIBRARY_DIR);
  }
  static void TearDownTestSuite() { interpreter_.reset(); }

  void SetUp() override {
    module_ = pybind11::module_::import("libtorch_serving");
    endpoint_ = "ipc://@ksana-native-binding-test-" + NewEmbeddingIdentity();
    std::promise<void> ready;
    auto started = ready.get_future();
    server_ = std::thread([this, signal = std::move(ready)]() mutable { Run(std::move(signal)); });
    started.get();
  }

  void TearDown() override {
    stopping_ = true;
    if (server_.joinable()) {
      server_.join();
    }
    module_ = pybind11::module_();
    if (server_error_) {
      try {
        std::rethrow_exception(server_error_);
      } catch (const std::exception& error) {
        ADD_FAILURE() << error.what();
      }
    }
  }

  pybind11::object Client() {
    Json options{{"endpoint", endpoint_},  {"model_id", "test"},          {"processor_digest", "digest"},
                 {"hidden_size", 4},       {"output_transport", "shmem"}, {"startup_timeout_ms", 1000},
                 {"close_timeout_ms", 300}};
    return module_.attr("NativeEncoderClient")(options.dump(), module_.attr("EmbeddingStore")(4096));
  }

  pybind11::object Submit(const pybind11::object& client, const std::shared_ptr<KsanaPythonInput>& source) {
    Json images = Json::array();
    for (int i = 0; i < 2; ++i) {
      images.push_back({{"frame", i},
                        {"start", 1 + i * 3},
                        {"count", 2},
                        {"content_hash", i + 1},
                        {"digest", Json::binary(std::vector<uint8_t>(32, static_cast<uint8_t>(i + 1)))}});
    }
    const auto bytes = Json::to_msgpack(Json{{"request_id", "binding-test"},
                                             {"attempt_id", 1},
                                             {"model_id", "test"},
                                             {"processor_digest", "digest"},
                                             {"deadline_unix_ms", 0},
                                             {"images", images}});
    pybind11::list frames;
    frames.append(pybind11::bytes("first"));
    frames.append(pybind11::bytes("second"));
    return client.attr("submit")(pybind11::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size()), frames,
                                 source, std::vector<int>{11, 9, 9, 12, 9, 9});
  }

  bool OK(const pybind11::object& status) { return status.attr("OK")().cast<bool>(); }

  pybind11::module_ module_;
  std::atomic<bool> hold_{false};
  std::atomic<int> failure_{0};

 private:
  void Run(std::promise<void> ready) {
    struct Mapping {
      void* data;
      size_t bytes;
    };
    std::map<std::string, Mapping> mappings;
    try {
      zmq::context_t context(1);
      zmq::socket_t router(context, zmq::socket_type::router);
      router.set(zmq::sockopt::linger, 0);
      router.bind(endpoint_);
      ready.set_value();
      std::map<uint64_t, std::pair<std::string, Json>> pending;
      auto send = [&](const std::string& identity, Json message) {
        message["v"] = 1;
        message["client_id"] = identity;
        const auto bytes = Json::to_msgpack(message);
        router.send(zmq::buffer(identity), zmq::send_flags::sndmore);
        router.send(zmq::buffer(bytes), zmq::send_flags::none);
      };
      auto complete = [&](uint64_t id, int status) {
        const auto& [identity, header] = pending.at(id);
        if (status == RET_SUCCESS) {
          for (const auto& target : header.at("targets")) {
            const auto& mapping = mappings.at(target.at("arena").get<std::string>());
            auto* output =
                reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(mapping.data) + target.at("offset").get<size_t>());
            const auto elements = target.at("length").get<size_t>() / sizeof(uint16_t);
            std::fill(output, output + elements, uint16_t{0x3f80});
          }
        }
        send(identity, {{"kind", "done"},
                        {"id", id},
                        {"status", status},
                        {"error", status ? "test failure" : ""},
                        {"physical_done", true}});
        pending.erase(id);
      };
      while (!stopping_) {
        zmq::pollitem_t item{router.handle(), 0, ZMQ_POLLIN, 0};
        zmq::poll(&item, 1, std::chrono::milliseconds(1));
        if (item.revents & ZMQ_POLLIN) {
          zmq::message_t identity, frame;
          if (!router.recv(identity) || !router.recv(frame)) throw std::runtime_error("Test ROUTER receive failed");
          const std::string peer(static_cast<const char*>(identity.data()), identity.size());
          const auto* data = static_cast<const uint8_t*>(frame.data());
          const auto header = Json::from_msgpack(data, data + frame.size());
          while (router.get(zmq::sockopt::rcvmore)) {
            zmq::message_t payload;
            if (!router.recv(payload)) throw std::runtime_error("Test ROUTER frame receive failed");
          }
          const auto kind = header.at("kind").get<std::string>();
          if (kind == "hello") {
            for (const auto& arena : header.at("arenas")) {
              const int fd = shm_open(("/" + arena.at("name").get<std::string>()).c_str(), O_RDWR, 0600);
              if (fd < 0) throw std::runtime_error("Test arena open failed");
              const auto bytes = arena.at("bytes").get<size_t>();
              void* ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
              close(fd);
              if (ptr == MAP_FAILED) throw std::runtime_error("Test arena mapping failed");
              mappings.emplace(arena.at("id").get<std::string>(), Mapping{ptr, bytes});
            }
            send(peer, {{"kind", "ready"}, {"status", 0}, {"hidden_size", 4}});
          } else if (kind == "encode") {
            pending.emplace(header.at("id").get<uint64_t>(), std::make_pair(peer, header));
          } else if (kind == "cancel") {
            const auto id = header.at("id").get<uint64_t>();
            if (pending.count(id)) complete(id, RET_REQUEST_TERMINATED);
          } else if (kind == "close_session") {
            while (!pending.empty()) complete(pending.begin()->first, RET_REQUEST_TERMINATED);
            send(peer, {{"kind", "bye"}, {"status", 0}, {"physical_done", true}});
          }
        }
        if (!hold_) {
          while (!pending.empty()) complete(pending.begin()->first, failure_.load());
        }
      }
    } catch (...) {
      server_error_ = std::current_exception();
      try {
        ready.set_exception(server_error_);
      } catch (const std::future_error&) {
      }
    }
    for (const auto& [id, mapping] : mappings) munmap(mapping.data, mapping.bytes);
  }

  static std::unique_ptr<pybind11::scoped_interpreter> interpreter_;
  std::string endpoint_;
  std::thread server_;
  std::atomic<bool> stopping_{false};
  std::exception_ptr server_error_;
};

std::unique_ptr<pybind11::scoped_interpreter> NativeEncoderBindingTest::interpreter_;

TEST_F(NativeEncoderBindingTest, LegacyPluginReservesTheWholeTensorBatch) {
  Channel<std::pair<Status, std::shared_ptr<Request>>> requests;
  ModelDriver driver(requests, nullptr, nullptr, nullptr);
  auto embedding_store = std::make_shared<EmbeddingStore>(4096);
  driver.SetEmbeddingStore(embedding_store);
  auto input = std::make_shared<KsanaPythonInput>();
  input->sampling_config.ignore_eos = true;
  input->input_refit_embedding.embedding_dtype = "bf16";
  input->input_refit_embedding.embedding_bytes = {std::vector<uint8_t>(4096, 0x11), std::vector<uint8_t>(4096, 0x22)};
  auto request = std::make_shared<Request>(input, std::make_shared<std::unordered_map<std::string, std::string>>());
  request->waiter = std::make_shared<Waiter>(1);
  request->step_waiter = std::make_shared<Waiter>(1);
  request->abort_waiter = std::make_shared<Waiter>(1);
  request->is_pd_v2_prefill = true;
  bool pd_destroyed = false;
  request->pd_v2_on_destroy = [&] { pd_destroyed = true; };

  Status oversize_status = driver.Enqueue(request);
  EXPECT_FALSE(oversize_status.OK());
  EXPECT_EQ(oversize_status.GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_NE(oversize_status.GetMessage().find("8192"), std::string::npos);
  EXPECT_EQ(request->finish_status.GetCode(), RET_INVALID_ARGUMENT);
  EXPECT_TRUE(request->finished);
  EXPECT_TRUE(pd_destroyed);
  request->waiter->Wait();
  request->step_waiter->Wait();
  request->abort_waiter->Wait();
  EXPECT_EQ(embedding_store->UsedBytes(), 0U);

  auto valid_input = std::make_shared<KsanaPythonInput>();
  valid_input->input_refit_embedding.embedding_dtype = "bf16";
  valid_input->input_refit_embedding.embedding_bytes = {std::vector<uint8_t>(1024, 0x33),
                                                        std::vector<uint8_t>(1024, 0x44)};
  auto valid_request =
      std::make_shared<Request>(valid_input, std::make_shared<std::unordered_map<std::string, std::string>>());
  ASSERT_TRUE(driver.ConvertMultimodalEmbedding(valid_request).OK());
  const auto& tensors = valid_request->input_refit_embedding.embedding_tensors;
  ASSERT_EQ(tensors.size(), 2U);
  EXPECT_EQ(tensors[0].GetPtr<uint8_t>()[100], 0x33);
  EXPECT_EQ(tensors[1].GetPtr<uint8_t>()[100], 0x44);
  EXPECT_NE(tensors[0].GetEmbeddingReference(), nullptr);
  EXPECT_EQ(embedding_store->UsedBytes(), 2048U);
  valid_request->input_refit_embedding.embedding_tensors.clear();
  EXPECT_EQ(embedding_store->UsedBytes(), 0U);
}

TEST_F(NativeEncoderBindingTest, AcquireNormalizesTorchAndStringDtypesAndReportsCacheHits) {
  auto torch = pybind11::module_::import("torch");
  auto embedding_store = module_.attr("EmbeddingStore")(4096);
  pybind11::list keys;
  keys.append("fp16-key");
  std::vector<std::vector<size_t>> shapes{{2, 4}};

  auto acquired = embedding_store.attr("acquire")(keys, shapes, pybind11::arg("dtype") = torch.attr("float16"));
  auto values = acquired.cast<pybind11::tuple>()[0].cast<pybind11::list>();
  auto missing = acquired.cast<pybind11::tuple>()[1].cast<std::vector<size_t>>();
  ASSERT_EQ(missing, (std::vector<size_t>{0}));
  auto miss_tensor = values[0]["embeds"].cast<at::Tensor>();
  EXPECT_EQ(miss_tensor.scalar_type(), at::kHalf);

  Tensor target;
  bool is_cache_hit = true;
  ASSERT_TRUE(ReadEmbeddingTensor(miss_tensor, target, &is_cache_hit));
  EXPECT_FALSE(is_cache_hit);

  values[0]["embeds"].attr("fill_")(3.5);
  embedding_store.attr("put")("fp16-key", values[0]);

  auto hit_acquired = embedding_store.attr("acquire")(keys, shapes, pybind11::arg("dtype") = "fp16");
  auto hit_values = hit_acquired.cast<pybind11::tuple>()[0].cast<pybind11::list>();
  auto hit_missing = hit_acquired.cast<pybind11::tuple>()[1].cast<std::vector<size_t>>();
  EXPECT_TRUE(hit_missing.empty());
  auto hit_tensor = hit_values[0]["embeds"].cast<at::Tensor>();
  EXPECT_EQ(hit_tensor.scalar_type(), at::kHalf);
  EXPECT_FLOAT_EQ(hit_tensor[0][0].item<float>(), 3.5f);
  ASSERT_TRUE(ReadEmbeddingTensor(hit_tensor, target, &is_cache_hit));
  EXPECT_TRUE(is_cache_hit);

  pybind11::list fp32_keys;
  fp32_keys.append("fp32-key");
  auto fp32_acquired = embedding_store.attr("acquire")(fp32_keys, shapes, pybind11::arg("dtype") = "fp32");
  auto fp32_tensor = fp32_acquired.cast<pybind11::tuple>()[0].cast<pybind11::list>()[0]["embeds"].cast<at::Tensor>();
  EXPECT_EQ(fp32_tensor.scalar_type(), at::kFloat);

  EXPECT_THROW(embedding_store.attr("acquire")(keys, shapes, pybind11::arg("dtype") = "invalid-dtype"),
               pybind11::error_already_set);
  EXPECT_THROW(embedding_store.attr("acquire")(keys, shapes, pybind11::arg("dtype") = 123),
               pybind11::error_already_set);
}

TEST_F(NativeEncoderBindingTest, CachedTorchViewsRetainCppOwnershipAndAuxiliaryTensors) {
  auto torch = pybind11::module_::import("torch");
  auto embedding_store = module_.attr("EmbeddingStore")(4096);
  pybind11::dict value;
  value["embeds"] = torch.attr("arange")(16).attr("reshape")(4, 4);
  pybind11::list additional;
  additional.append(torch.attr("ones")(2, 4));
  value["deepstack_features"] = additional;
  value["timing"] = 1.25;
  value["__zmq_frames__"] = pybind11::module_::import("builtins").attr("object")();
  auto inserted = embedding_store.attr("put")(7, value);
  auto cached = embedding_store.attr("get")(7);
  EXPECT_EQ(inserted["embeds"].attr("data_ptr")().cast<uintptr_t>(),
            cached["embeds"].attr("data_ptr")().cast<uintptr_t>());
  auto alias = embedding_store.attr("put")(8, cached);
  EXPECT_EQ(alias["embeds"].attr("data_ptr")().cast<uintptr_t>(),
            cached["embeds"].attr("data_ptr")().cast<uintptr_t>());
  EXPECT_EQ(cached["timing"].cast<double>(), 1.25);
  EXPECT_FALSE(cached.attr("__contains__")("__zmq_frames__").cast<bool>());
  EXPECT_EQ(pybind11::len(cached["deepstack_features"]), 1);
  auto view = cached["embeds"].attr("narrow")(0, 1, 2).cast<at::Tensor>();
  Tensor tensor;
  bool is_cache_hit = false;
  ASSERT_TRUE(ReadEmbeddingTensor(view, tensor, &is_cache_hit));
  EXPECT_TRUE(is_cache_hit);
  Tensor inserted_tensor;
  bool inserted_is_cache_hit = true;
  ASSERT_TRUE(ReadEmbeddingTensor(inserted["embeds"].cast<at::Tensor>(), inserted_tensor, &inserted_is_cache_hit));
  EXPECT_FALSE(inserted_is_cache_hit);
  EXPECT_EQ(tensor.GetPtr<void>(), view.data_ptr());
  auto slice = tensor.GetView({4}, 4);
  EXPECT_EQ(slice.GetEmbeddingReference()->offset, tensor.GetEmbeddingReference()->offset + 4 * sizeof(int64_t));
  embedding_store.attr("clear")();
  inserted = pybind11::none();
  cached = pybind11::none();
  alias = pybind11::none();
  view = at::Tensor();
  tensor = Tensor();
  EXPECT_EQ(slice.GetPtr<int64_t>()[3], 11);
}

TEST_F(NativeEncoderBindingTest, InvalidOptionsFailBeforeConnecting) {
  for (const auto* options : {"{", "{}", R"({"endpoint":"unused","model_id":"test","processor_digest":"test",
                                            "hidden_size":"invalid"})",
                              R"({"endpoint":"unused","model_id":"test","processor_digest":"test","hidden_size":0})"}) {
    EXPECT_THROW(module_.attr("NativeEncoderClient")(options, module_.attr("EmbeddingStore")(4096)),
                 pybind11::error_already_set);
  }
}

TEST_F(NativeEncoderBindingTest, SubmitRejectsInvalidPythonArguments) {
  auto client = Client();
  auto source = std::make_shared<KsanaPythonInput>();
  pybind11::list frames;
  frames.append(123);
  EXPECT_THROW(client.attr("submit")(pybind11::bytes(""), frames, source, std::vector<int>{}),
               pybind11::error_already_set);
  EXPECT_THROW(client.attr("submit")(pybind11::bytes("bad"), pybind11::list(), source, std::vector<int>{}),
               pybind11::error_already_set);
  EXPECT_THROW(client.attr("submit")(pybind11::bytes(""), pybind11::list(), pybind11::none(), std::vector<int>{}),
               pybind11::error_already_set);
  EXPECT_TRUE(OK(client.attr("close")()));
}

TEST_F(NativeEncoderBindingTest, SuccessBuildsIndependentInputAndRetainsBF16Output) {
  auto client = Client();
  auto source = std::make_shared<KsanaPythonInput>();
  source->model_name = "model";
  source->sampling_config.topk = 3;
  source->return_cache_stat = true;
  source->clear = true;
  source->request_target["logits"].input_top_logprobs_num = 2;
  source->structured_output_regex = "[0-9]+";
  source->draft_tokens = {7};
  source->input_tokens = {11};
  source->input_refit_embedding.pos = {1};
  source->input_refit_embedding.embeddings = {{2.0}};
  source->input_refit_embedding.embedding_bytes = {{3}};
  auto request = Submit(client, source);
  auto input = request.attr("input").cast<std::shared_ptr<KsanaPythonInput>>();
  ASSERT_NE(input, source);
  EXPECT_EQ(input->input_tokens, (std::vector<int>{11, 9, 9, 12, 9, 9}));
  EXPECT_EQ(input->sampling_config.topk, 3);
  EXPECT_EQ(input->model_name, "model");
  EXPECT_TRUE(input->return_cache_stat && input->clear);
  EXPECT_EQ(input->request_target.at("logits").input_top_logprobs_num, 2);
  EXPECT_EQ(input->structured_output_regex, "[0-9]+");
  EXPECT_EQ(input->draft_tokens, (std::vector<int>{7}));
  EXPECT_TRUE(input->input_refit_embedding.embedding_tensors.empty());
  ASSERT_TRUE(OK(request.attr("wait")()));
  auto& refit = input->input_refit_embedding;
  EXPECT_EQ(refit.pos, (std::vector<int>{1, 4}));
  EXPECT_EQ(refit.embedding_dtype, "bf16");
  EXPECT_TRUE(refit.embeddings.empty() && refit.embedding_bytes.empty());
  ASSERT_EQ(refit.embedding_tensors.size(), 2u);
  for (const auto& tensor : refit.embedding_tensors) {
    ASSERT_NE(tensor.GetEmbeddingReference(), nullptr);
    EXPECT_EQ(tensor.dtype, DataType::TYPE_BF16);
    EXPECT_EQ(tensor.shape, (std::vector<size_t>{2, 4}));
    const auto* data = tensor.GetPtr<uint16_t>();
    for (size_t i = 0; i < 8; ++i) EXPECT_EQ(data[i], 0x3f80);
  }
  const auto* output = refit.embedding_tensors[0].GetPtr<void>();
  EXPECT_EQ(input->embedding_cache_hit_count, 0);
  EXPECT_TRUE(OK(request.attr("wait")()));
  EXPECT_EQ(output, refit.embedding_tensors[0].GetPtr<void>());
  auto cached_request = Submit(client, source);
  ASSERT_TRUE(OK(cached_request.attr("wait")()));
  auto cached_input = cached_request.attr("input").cast<std::shared_ptr<KsanaPythonInput>>();
  EXPECT_EQ(cached_input->embedding_cache_hit_count, 2);
  EXPECT_GT(request.attr("id").cast<uint64_t>(), 0u);
  EXPECT_TRUE(OK(client.attr("close")()));
  request.attr("cancel")();
  EXPECT_EQ(refit.embedding_tensors[0].GetPtr<uint16_t>()[0], 0x3f80);
  EXPECT_EQ(source->input_tokens, (std::vector<int>{11}));
  EXPECT_EQ(source->input_refit_embedding.embeddings, (decltype(source->input_refit_embedding.embeddings){{2.0}}));
}

TEST_F(NativeEncoderBindingTest, ErrorKeepsOutputEmptyAndClosedSubmitFails) {
  failure_ = RET_RUNTIME_FAILED;
  auto client = Client();
  auto source = std::make_shared<KsanaPythonInput>();
  auto request = Submit(client, source);
  auto status = request.attr("wait")();
  EXPECT_FALSE(OK(status));
  EXPECT_EQ(status.attr("GetCode")().cast<int>(), RET_RUNTIME_FAILED);
  EXPECT_TRUE(request.attr("input").cast<std::shared_ptr<KsanaPythonInput>>()->input_refit_embedding.pos.empty());
  EXPECT_TRUE(OK(client.attr("close")()));
  EXPECT_FALSE(OK(Submit(client, source).attr("wait")()));
}

TEST_F(NativeEncoderBindingTest, WaitReleasesGILForCancelAndClose) {
  hold_ = true;
  for (bool close : {false, true}) {
    auto client = Client();
    auto request = Submit(client, std::make_shared<KsanaPythonInput>());
    pybind11::dict scope;
    scope["client"] = client;
    scope["request"] = request;
    scope["close"] = close;
    pybind11::exec(R"(
import threading
results = []
errors = []
started = threading.Event()
def wait():
    started.set()
    try:
        results.append(request.wait())
    except BaseException as error:
        errors.append(error)
thread = threading.Thread(target=wait)
thread.start()
assert started.wait(2)
if close:
    assert client.close().OK()
else:
    request.cancel("test cancellation")
thread.join(3)
assert not thread.is_alive()
assert not errors and len(results) == 1 and not results[0].OK()
assert client.close().OK()
)",
                   scope);
    EXPECT_TRUE(request.attr("input").cast<std::shared_ptr<KsanaPythonInput>>()->input_refit_embedding.pos.empty());
  }
}

}  // namespace
}  // namespace encoder
}  // namespace ksana_llm
