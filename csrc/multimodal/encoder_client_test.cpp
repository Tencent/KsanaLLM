/* Copyright 2026 Tencent Inc. All rights reserved.
==============================================================================*/
// 使用真实客户端、ZMQ 和共享内存验证协议及请求生命周期；TENT 接收器用测试替身提供通知。
#include "multimodal/encoder_client.h"

#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <zmq.hpp>

#include "gtest/gtest.h"

#include "multimodal/embedding_store.h"
#include "multimodal/encoder_tent_wrapper.h"

namespace ke = ksana_llm::encoder;
using Json = nlohmann::json;
using std::chrono_literals::operator""ms;
using std::chrono_literals::operator""s;
namespace {
void Check(bool condition, const char *detail) {
  if (!condition) throw std::runtime_error(detail);
}
template <class Predicate>
void Await(Predicate predicate, const char *detail) {
  const auto end = std::chrono::steady_clock::now() + 10s;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= end) throw std::runtime_error(detail);
    std::this_thread::sleep_for(1ms);
  }
}
struct NotifBus {
  std::mutex mutex;
  std::map<std::string, std::set<std::pair<std::string, std::string>>> pending;
};
NotifBus bus;
std::atomic<bool> fail_receiver{false};
std::atomic<pthread_t> receiver_thread{0};
std::atomic<size_t> retired_receivers{0};
std::atomic<size_t> destroyed_receivers{0};
std::atomic<bool> fail_retirement{false};
int retained_fd = -1;
class FakeReceiver : public ke::OutputReceiverInterface {
 public:
  explicit FakeReceiver(std::string name) : name_(std::move(name)) {}
  ~FakeReceiver() override { ++destroyed_receivers; }
  std::string GetSegmentName() const override { return name_; }
  std::vector<ke::OutputNotification> ReceiveNotifications() override {
    receiver_thread.store(pthread_self());
    std::lock_guard<std::mutex> lock(bus.mutex);
    std::vector<ke::OutputNotification> result;
    for (const auto &[peer, token] : bus.pending[name_]) {
      // 模拟重复通知，客户端仍应按同一个完成凭据处理。
      result.push_back({peer, token});
      result.push_back({peer, token});
    }
    bus.pending[name_].clear();
    return result;
  }
  void Retire() override {
    if (fail_retirement.exchange(false)) throw std::runtime_error("injected receiver retirement");
    ++retired_receivers;
    std::lock_guard<std::mutex> lock(bus.mutex);
    bus.pending.erase(name_);
  }

 private:
  std::string name_;
};

class Service {
 public:
  explicit Service(bool hold = false, bool grouped = false, bool startup_reconnect = false,
                   bool close_after_bye = false, bool tcp = false)
      : endpoint(tcp ? "tcp://127.0.0.1:*" : "ipc://@ksana-encoder-test-" + ksana_llm::NewEmbeddingIdentity()),
        released(!hold),
        group(grouped),
        reconnect(startup_reconnect),
        stop_after_bye(close_after_bye) {
    std::promise<void> ready;
    auto future = ready.get_future();
    thread = std::thread([this, signal = std::move(ready)]() mutable { Run(std::move(signal)); });
    future.get();
  }
  ~Service() { StopWithoutReply(); }
  void StopWithoutReply() {
    stopping.store(true);
    if (thread.joinable()) thread.join();
  }
  std::string endpoint;
  std::atomic<bool> released{true}, fatal{false}, malformed{false};
  std::atomic<bool> fatal_fenced{true};
  std::atomic<int> failure{0};
  std::atomic<int> embedding_error{0};
  std::atomic<size_t> encoded{0}, cancelled{0}, output_images{0}, wire_images{0};
  std::atomic<size_t> reconnected{0};
  std::atomic<size_t> last_encode_header_bytes{0};
  std::atomic<bool> wire_token_fields_seen{false};
  std::atomic<bool> caller_only_metadata_seen{false};
  std::atomic<bool> stopping{false};
  // 为 true 时只登记 hello 的 arena、不回 READY，用于构造 Open 等待期间的关闭。
  std::atomic<bool> hold_ready{false};
  std::atomic<bool> send_startup_status{false};
  std::atomic<bool> release_ready{false};
  std::atomic<size_t> greeted{0};
  std::vector<std::string> names;
  std::vector<std::vector<uint8_t>> LastPayloads() {
    std::lock_guard<std::mutex> lock(payload_mutex);
    return last_payloads;
  }

 private:
  struct Mapping {
    void *ptr = nullptr;
    uint64_t size = 0;
    Json descriptor;
    ~Mapping() {
      if (ptr) munmap(ptr, size);
    }
  };
  struct Request {
    std::string identity;
    Json message;
    bool cancel = false;
  };
  void Send(zmq::socket_t *socket, const std::string &identity, Json value) {
    value["v"] = 1;
    value["client_id"] = identity;
    auto bytes = Json::to_msgpack(value);
    Check(static_cast<bool>(socket->send(zmq::buffer(identity), zmq::send_flags::sndmore)), "test identity send");
    Check(static_cast<bool>(socket->send(zmq::buffer(bytes))), "test header send");
  }
  void Register(const Json &descriptor) {
    auto m = std::make_unique<Mapping>();
    m->descriptor = descriptor;
    m->size = descriptor.at("bytes");
    const auto name = descriptor.at("name").get<std::string>();
    if (descriptor.at("transport") == "tent") {
      Check(descriptor.at("agent") == name, "TENT segment name changed");
      Check(descriptor.at("address").get<uintptr_t>() != 0, "TENT address missing");
    } else {
      Check(!descriptor.contains("agent") && !descriptor.contains("address"), "SHM descriptor contains TENT fields");
    }
    names.push_back(name);
    if (descriptor.at("transport") == "zmq") {
      maps.emplace(descriptor.at("id"), std::move(m));
      return;
    }
    const int fd = shm_open(("/" + name).c_str(), O_RDWR, 0600);
    Check(fd >= 0, "test shm_open");
    m->ptr = mmap(nullptr, m->size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    Check(m->ptr != MAP_FAILED, "test mmap");
    maps.emplace(descriptor.at("id"), std::move(m));
  }
  void Finish(zmq::socket_t *socket, std::vector<Request> batch) {
    const int failure_code = failure.exchange(0);
    std::map<std::string, Json> notices;
    for (auto &request : batch) {
      for (const auto &target : request.message.at("targets")) {
        auto &mapping = *maps.at(target.at("arena"));
        if (!request.cancel) {
          const auto length = target.at("length").get<uint64_t>();
          const auto value = static_cast<int>(request.message.at("id").get<uint64_t>() % 251);
          if (mapping.descriptor.at("transport") == "zmq") {
            Json header{{"kind", "embedding"},           {"v", 1},
                        {"client_id", request.identity}, {"id", request.message.at("id")},
                        {"offset", target.at("offset")}, {"length", length}};
            switch (embedding_error.exchange(0)) {
              case 1:
                header["v"] = 0;
                break;
              case 2:
                header["client_id"] = "another-session";
                break;
              case 3:
                header["id"] = uint64_t{0};
                break;
              case 4:
                header["offset"] = std::numeric_limits<uint64_t>::max();
                break;
            }
            auto bytes = Json::to_msgpack(header);
            socket->send(zmq::buffer(request.identity), zmq::send_flags::sndmore);
            socket->send(zmq::buffer(bytes), zmq::send_flags::sndmore);
            std::vector<uint8_t> payload(length, value);
            socket->send(zmq::buffer(payload));
          } else {
            std::memset(static_cast<uint8_t *>(mapping.ptr) + target.at("offset").get<uint64_t>(), value, length);
          }
          ++output_images;
        }
        if (mapping.descriptor.at("transport") == "tent" && !request.cancel) {
          const auto arena = target.at("arena").get<std::string>();
          auto &note = notices[arena];
          if (note.is_null())
            note = {{"arena", arena},
                    {"peer", "fake-source"},
                    {"token", ksana_llm::NewEmbeddingIdentity()},
                    {"users", Json::array()}};
          auto &users = note["users"];
          const auto id = request.message.at("id");
          if (std::find(users.begin(), users.end(), id) == users.end()) users.push_back(id);
        }
      }
    }
    // DONEs may arrive before the receiver observes its single shared token.
    for (auto it = batch.rbegin(); it != batch.rend(); ++it) {
      Json notes = Json::array();
      if (!it->cancel) {
        for (const auto &[arena, note] : notices) {
          const auto &users = note.at("users");
          if (std::find(users.begin(), users.end(), it->message.at("id")) != users.end()) notes.push_back(note);
        }
      }
      Send(socket, it->identity,
           {{"kind", "done"},
            {"id", it->message.at("id")},
            {"status", it->cancel ? 2004 : failure_code},
            {"physical_done", true},
            {"error", it->cancel     ? "cancelled"
                      : failure_code ? "injected_failure"
                                     : ""},
            {"notifications", notes}});
    }
    for (const auto &[arena, note] : notices) {
      std::lock_guard<std::mutex> lock(bus.mutex);
      const auto agent = maps.at(arena)->descriptor.at("agent").get<std::string>();
      bus.pending[agent].emplace(note.at("peer"), note.at("token"));
    }
  }
  void Run(std::promise<void> signal) {
    try {
      zmq::context_t context(1);
      zmq::socket_t socket(context, zmq::socket_type::router);
      socket.set(zmq::sockopt::linger, 0);
      socket.bind(endpoint);
      endpoint = socket.get(zmq::sockopt::last_endpoint);
      signal.set_value();
      std::set<std::string> clients;
      while (!stopping.load()) {
        zmq::pollitem_t item{socket.handle(), 0, ZMQ_POLLIN, 0};
        zmq::poll(&item, 1, 1ms);
        if (item.revents & ZMQ_POLLIN) {
          zmq::message_t identity, frame;
          Check(static_cast<bool>(socket.recv(identity)), "test recv identity");
          Check(static_cast<bool>(socket.recv(frame)), "test recv header");
          const std::string id(static_cast<char *>(identity.data()), identity.size());
          clients.insert(id);
          auto msg = Json::from_msgpack(static_cast<uint8_t *>(frame.data()),
                                        static_cast<uint8_t *>(frame.data()) + frame.size());
          std::vector<std::vector<uint8_t>> payloads;
          while (socket.get(zmq::sockopt::rcvmore)) {
            zmq::message_t payload;
            Check(static_cast<bool>(socket.recv(payload)), "test payload");
            const auto *data = static_cast<const uint8_t *>(payload.data());
            payloads.emplace_back(data, data + payload.size());
          }
          const auto kind = msg.at("kind").get<std::string>();
          if (kind == "hello") {
            if (reconnect) {
              // Consume the first HELLO, then lose it along with that ROUTER.
              // A replacement ROUTER requires a genuine repeated handshake.
              reconnect = false;
              socket.close();
              socket = zmq::socket_t(context, zmq::socket_type::router);
              socket.set(zmq::sockopt::linger, 0);
              const auto deadline = std::chrono::steady_clock::now() + 2s;
              for (;;) {
                try {
                  socket.bind(endpoint);
                  ++reconnected;
                  break;
                } catch (const zmq::error_t &error) {
                  if (error.num() != EADDRINUSE || std::chrono::steady_clock::now() >= deadline) throw;
                  std::this_thread::sleep_for(1ms);
                }
              }
              continue;
            }
            for (const auto &arena : msg.at("arenas")) Register(arena);
            ++greeted;
            if (!hold_ready.load())
              Send(&socket, id, {{"kind", "ready"}, {"status", 0}, {"hidden_size", 4}, {"image_token_id", 9}});
          } else if (kind == "arena") {
            Register(msg.at("arena"));
            Send(&socket, id, {{"kind", "arena_ready"}, {"status", 0}, {"arena", msg.at("arena").at("id")}});
          } else if (kind == "encode") {
            last_encode_header_bytes = frame.size();
            if (msg.contains("caller_only")) caller_only_metadata_seen = true;
            if (msg.contains("input_tokens") || msg.contains("original_tokens")) wire_token_fields_seen = true;
            wire_images += msg.at("images").size();
            {
              std::lock_guard<std::mutex> lock(payload_mutex);
              last_payloads = std::move(payloads);
            }
            waiting.push_back({id, std::move(msg)});
            ++encoded;
          } else if (kind == "cancel") {
            for (auto &r : waiting)
              if (r.message.at("id") == msg.at("id")) r.cancel = true;
            ++cancelled;
          } else if (kind == "close_session") {
            if (malformed.load() || poisoned) continue;
            for (auto &r : waiting) r.cancel = true;
            if (!waiting.empty()) {
              Finish(&socket, std::move(waiting));
              waiting.clear();
            }
            if (stop_after_bye) socket.set(zmq::sockopt::linger, 1000);
            Send(&socket, id, {{"kind", "bye"}, {"status", 0}, {"physical_done", true}});
            maps.clear();
            if (stop_after_bye) break;
          }
        }
        if (fatal.exchange(false)) {
          for (const auto &id : clients)
            Send(&socket, id,
                 {{"kind", "fatal"},
                  {"status", ksana_llm::RET_ENCODER_UNAVAILABLE},
                  {"error", "fake actor reaped"},
                  {"physical_done", fatal_fenced.load()},
                  {"writer_fenced", fatal_fenced.load()}});
          waiting.clear();
          maps.clear();
        }
        if (malformed.exchange(false)) {
          poisoned = true;
          for (const auto &id : clients) Send(&socket, id, {{"kind", "bad-message"}});
        }
        if (send_startup_status.exchange(false)) {
          for (const auto &id : clients)
            Send(&socket, id, {{"kind", "startup_status"}, {"error", "Encoder ranks not ready after 120s"}});
        }
        if (release_ready.exchange(false)) {
          hold_ready = false;
          for (const auto &id : clients)
            Send(&socket, id, {{"kind", "ready"}, {"status", 0}, {"hidden_size", 4}, {"image_token_id", 9}});
        }
        if (released.load() && !waiting.empty() && (!group || waiting.size() >= 2)) {
          auto batch = std::move(waiting);
          waiting.clear();
          Finish(&socket, std::move(batch));
        }
      }
    } catch (...) {
      try {
        signal.set_exception(std::current_exception());
      } catch (...) {
      }
      error = std::current_exception();
    }
  }
  bool group;
  bool reconnect;
  bool stop_after_bye;
  bool poisoned = false;
  std::thread thread;
  std::map<std::string, std::unique_ptr<Mapping>> maps;
  std::vector<Request> waiting;
  std::exception_ptr error;
  std::mutex payload_mutex;
  std::vector<std::vector<uint8_t>> last_payloads;
};
ke::ClientOptions Options(const Service &service, const std::string &transport = "shmem") {
  ke::ClientOptions o;
  o.endpoint = service.endpoint;
  o.model_id = "test";
  o.processor_digest = "test-digest";
  o.hidden_size = 4;
  o.embedding_store = std::make_shared<ksana_llm::EmbeddingStore>(uint64_t{32} << 20);
  o.output_transport = transport;
  o.startup_timeout_ms = 2000;
  o.close_timeout_ms = 200;
  return o;
}
Json Header(std::vector<uint64_t> hashes = {1}, uint64_t count = 8) {
  Json images = Json::array();
  int start = 1;
  for (auto hash : hashes) {
    images.push_back({{"frame", images.size()}, {"content_hash", hash}, {"start", start}, {"count", count}});
    start += count;
  }
  return {{"request_id", ksana_llm::NewEmbeddingIdentity()},
          {"attempt_id", 1},
          {"model_id", "test"},
          {"processor_digest", "test-digest"},
          {"deadline_unix_ms", 0},
          {"images", images}};
}
// Stand-in for the caller's SHA-256: deterministic and distinct for distinct test frames.
Json Digest(const std::vector<uint8_t> &frame) {
  std::vector<uint8_t> digest(32);
  uint64_t hash = 1469598103934665603ULL;  // FNV-1a
  for (auto byte : frame) hash = (hash ^ byte) * 1099511628211ULL;
  const uint64_t size = frame.size();
  std::memcpy(digest.data(), &hash, sizeof(hash));
  std::memcpy(digest.data() + sizeof(hash), &size, sizeof(size));
  return Json::binary(std::move(digest));
}
// Like the caller, attach each image's digest from the frame it finally references.
std::shared_ptr<ke::EncoderRequest> SubmitFrames(ke::EncoderClient *client, Json header,
                                                 std::vector<std::vector<uint8_t>> frames) {
  for (auto &image : header.at("images")) {
    const auto frame = image.at("frame").get<size_t>();
    if (!image.contains("digest") && frame < frames.size()) image["digest"] = Digest(frames[frame]);
  }
  return client->Submit(std::move(header), std::move(frames));
}
std::vector<uint8_t> HashFrame(uint64_t hash) {
  std::vector<uint8_t> bytes(sizeof(hash));
  std::memcpy(bytes.data(), &hash, sizeof(hash));
  return bytes;
}
std::shared_ptr<ke::EncoderRequest> Submit(ke::EncoderClient &client, std::vector<uint64_t> hashes = {1},
                                           uint64_t count = 8) {
  std::vector<std::vector<uint8_t>> frames;
  for (auto hash : hashes) frames.push_back(HashFrame(hash));
  return SubmitFrames(&client, Header(hashes, count), std::move(frames));
}
ke::ClientResult Wait(const std::shared_ptr<ke::EncoderRequest> &ticket) {
  Await([&] { return ticket->Completed(); }, "native ticket did not physically complete");
  return ticket->Wait();
}
TEST(EncoderClientTest, ImagePositionsStayInOrder) {
  Service service;
  ke::EncoderClient client(Options(service));
  ASSERT_TRUE(client.Open()) << "long token open";
  auto short_header = Header({31, 32});
  short_header["caller_only"] = std::string(4096, 'x');
  auto short_ticket = SubmitFrames(&client, std::move(short_header), {{1, 2}, {3, 4}});
  ASSERT_TRUE(Wait(short_ticket).status) << "short control failed";
  const auto short_wire_bytes = service.last_encode_header_bytes.load();
  ASSERT_FALSE(service.caller_only_metadata_seen) << "caller-only metadata reached encoder service";

  const std::vector<int> positions{65537, 262144 - 32};
  auto header = Header({31, 32});
  for (size_t i = 0; i < positions.size(); ++i) header["images"][i]["start"] = positions[i];
  auto ticket = SubmitFrames(&client, std::move(header), {{1, 2}, {3, 4}});
  auto result = Wait(ticket);
  ASSERT_TRUE(result.status) << "long input was rejected";
  ASSERT_TRUE(result.positions == positions) << "long image positions changed";
  ASSERT_FALSE(service.wire_token_fields_seen.load()) << "text token arrays reached E";
  // Positions stay on the client; E sees only the image plan. This checks
  // payload growth, not a production header/input size limit.
  ASSERT_TRUE(service.last_encode_header_bytes <= short_wire_bytes + 16) << "wire metadata grew with text token count";
  // Frames are sent zero-copy; the bytes E receives must still be exactly the submitted ones.
  ASSERT_TRUE(service.LastPayloads() == std::vector<std::vector<uint8_t>>({{1, 2}, {3, 4}})) << "image payload changed";
  std::vector<uint8_t> large(1 << 20);
  for (size_t i = 0; i < large.size(); ++i) large[i] = static_cast<uint8_t>(i * 131 + i / 251);
  ASSERT_TRUE(Wait(SubmitFrames(&client, Header({33}), {large})).status) << "large payload request failed";
  ASSERT_TRUE(service.LastPayloads() == std::vector<std::vector<uint8_t>>({large})) << "large image payload changed";
  ASSERT_TRUE(client.Close()) << "long token close";
}
TEST(EncoderClientTest, InvalidInputDoesNotAbandonBatch) {
  Service service;
  ke::EncoderClient client(Options(service));
  ASSERT_TRUE(client.Open()) << "invalid batch open";
  std::promise<void> paused, resume;
  auto paused_future = paused.get_future();
  auto resume_future = resume.get_future().share();
  auto once = std::make_shared<std::atomic<bool>>(false);
  client.SetIoObserver([once, &paused, resume_future]() {
    if (!once->exchange(true)) {
      paused.set_value();
      resume_future.wait();
    }
  });
  const bool blocked = paused_future.wait_for(5s) == std::future_status::ready;
  if (!blocked) resume.set_value();
  ASSERT_TRUE(blocked) << "invalid batch pause";
  auto invalid_deadline = Header({41});
  invalid_deadline["deadline_unix_ms"] = "bad-deadline";
  auto bad_deadline = SubmitFrames(&client, std::move(invalid_deadline), {{1, 2}});
  auto invalid_request = Header({42});
  invalid_request["request_id"] = 42;
  auto bad_request = SubmitFrames(&client, std::move(invalid_request), {{3, 4}});
  auto missing_digest = client.Submit(Header({44}), {{7, 8}});
  auto short_digest = Header({45});
  short_digest["images"][0]["digest"] = Json::binary(std::vector<uint8_t>{1, 2, 3});
  auto bad_digest = client.Submit(std::move(short_digest), {{9, 10}});
  auto good = SubmitFrames(&client, Header({43}), {{5, 6}});
  resume.set_value();
  const auto deadline_result = Wait(bad_deadline);
  const auto request_result = Wait(bad_request);
  ASSERT_TRUE(deadline_result.status.code == ksana_llm::RET_INVALID_ARGUMENT) << "invalid deadline status";
  ASSERT_TRUE(request_result.status.code == ksana_llm::RET_INVALID_ARGUMENT) << "invalid request id status";
  ASSERT_TRUE(deadline_result.spans.empty() && request_result.spans.empty()) << "invalid input exposed output";
  for (const auto &ticket : {missing_digest, bad_digest}) {
    const auto result = Wait(ticket);
    ASSERT_TRUE(result.status.code == ksana_llm::RET_INVALID_ARGUMENT && result.spans.empty())
        << "invalid digest admitted";
  }
  ASSERT_TRUE(Wait(good).status) << "invalid input abandoned valid batch request";
  ASSERT_TRUE(service.encoded == 1) << "invalid input reached service";
  ASSERT_TRUE(client.Close()) << "invalid batch close";
}
TEST(EncoderClientTest, InternalFailureCompletesRemainingBatch) {
  Service service;
  ke::EncoderClient client(Options(service));
  ASSERT_TRUE(client.Open()) << "internal batch open";
  std::promise<void> paused, resume;
  auto paused_future = paused.get_future();
  auto resume_future = resume.get_future().share();
  auto passes = std::make_shared<std::atomic<int>>(0);
  client.SetIoObserver([passes, &paused, resume_future]() {
    const auto pass = passes->fetch_add(1);
    if (pass == 0) {
      paused.set_value();
      resume_future.wait();
    } else if (pass == 1) {
      throw std::runtime_error("injected internal acceptance failure");
    }
  });
  const bool blocked = paused_future.wait_for(5s) == std::future_status::ready;
  if (!blocked) resume.set_value();
  ASSERT_TRUE(blocked) << "internal batch pause";
  auto invalid = Header({61});
  invalid["images"][0]["count"] = 0;
  auto bad = SubmitFrames(&client, std::move(invalid), {{1, 2}});
  auto first = SubmitFrames(&client, Header({62}), {{3, 4}});
  auto second = SubmitFrames(&client, Header({63}), {{5, 6}});
  resume.set_value();
  ASSERT_TRUE(Wait(bad).status.code == ksana_llm::RET_INVALID_ARGUMENT) << "internal batch input status";
  for (const auto &ticket : {first, second}) {
    const auto result = Wait(ticket);
    ASSERT_TRUE(result.status.code == ksana_llm::RET_ENCODER_UNAVAILABLE)
        << "internal failure misreported as input error";
    ASSERT_TRUE(result.spans.empty() && result.positions.empty()) << "internal failure exposed output";
  }
  ASSERT_TRUE(client.Close().code == ksana_llm::RET_ENCODER_UNAVAILABLE) << "internal batch close status";
  ASSERT_TRUE(service.encoded == 0) << "unaccepted batch reached service";
}
TEST(EncoderClientTest, StableWaitAndClosedSubmit) {
  Service service(true);
  ke::EncoderClient client(Options(service));
  ASSERT_TRUE(client.Open()) << "stable wait open";
  auto ticket = SubmitFrames(&client, Header(), {{1, 2}});
  Await([&] { return service.encoded == 1; }, "stable wait encode");
  ASSERT_FALSE(ticket->Completed()) << "result published before its writer finished";
  service.released = true;
  ASSERT_TRUE(Wait(ticket).status) << "stable wait result failed";
  const auto &first = ticket->Wait();
  ASSERT_TRUE(&first == &ticket->Wait() && first.spans.size() == 1) << "Wait did not return stable ticket result";
  ASSERT_TRUE(client.Close()) << "stable wait close";
  auto rejected = SubmitFrames(&client, Header(), {{1, 2}});
  ASSERT_TRUE(rejected->Completed()) << "closed submit did not complete synchronously";
  ASSERT_TRUE(rejected->Wait().status.code == ksana_llm::RET_ENCODER_UNAVAILABLE && rejected->Wait().spans.empty())
      << "closed submit status";
}

TEST(EncoderClientTest, PendingAndOversize) {
  Service service(true);
  auto options = Options(service);
  ke::EncoderClient client(options);
  ASSERT_TRUE(client.Open()) << "open";
  std::vector<std::shared_ptr<ke::EncoderRequest>> tickets;
  for (int i = 0; i < 96; ++i) tickets.push_back(Submit(client, {static_cast<uint64_t>(i + 1)}));
  Await([&] { return service.encoded >= 64; }, "first arena did not fill");
  service.released = true;
  for (auto &ticket : tickets) {
    auto result = Wait(ticket);
    ASSERT_TRUE(result.status) << "queued request rejected";
    ticket.reset();
  }
  ASSERT_TRUE(service.encoded == 96) << "not all queued requests sent";
  auto big = Submit(client, {1000}, (uint64_t{17} << 20) / 8);
  auto result = Wait(big);
  ASSERT_TRUE(result.status) << "legal >16MiB rejected";
  ASSERT_TRUE(result.spans.at(0).rows * result.spans.at(0).columns * 2 == (uint64_t{17} << 20))
      << "large descriptor changed";
  ASSERT_TRUE(client.Close()) << "close";
  ASSERT_TRUE(static_cast<uint8_t *>(result.spans[0].data)[0] == big->Id() % 251)
      << "reader invalid after client close";
  std::weak_ptr<void> final_reader = result.spans[0].owner;
  result.spans.clear();
  big.reset();
  EXPECT_TRUE(final_reader.expired());
  EXPECT_GT(options.embedding_store->UsedBytes(), 0);
  options.embedding_store->Clear();
  EXPECT_EQ(options.embedding_store->UsedBytes(), 0);
}
TEST(EncoderClientTest, TcpPayloadUsesEmbeddingStoreAndCache) {
  Service service(false, false, false, false, true);
  auto options = Options(service, "zmq");
  ke::EncoderClient client(options);
  ASSERT_TRUE(client.Open());
  auto first = Wait(Submit(client, {31, 32}));
  ASSERT_TRUE(first.status);
  ASSERT_EQ(first.spans.size(), 2);
  auto cached = Wait(Submit(client, {32, 31}));
  ASSERT_TRUE(cached.status);
  EXPECT_EQ(service.output_images, 2);
  EXPECT_EQ(cached.spans[0].data, first.spans[1].data);
  EXPECT_NE(first.spans[0].shared_region, nullptr);
  EXPECT_EQ(static_cast<uint8_t *>(cached.spans[0].data)[0], 1);
  EXPECT_TRUE(client.Close());
}
TEST(EncoderClientTest, CachePartialAndLateOwner) {
  Service service;
  std::shared_ptr<void> late;
  void *ptr = nullptr;
  {
    auto options = Options(service, "shmem");
    ke::EncoderClient client(options);
    ASSERT_TRUE(client.Open()) << "cache open";
    auto first = Submit(client, {11, 12});
    auto r = Wait(first);
    ASSERT_TRUE(r.spans.size() == 2) << "first spans";
    auto mixed = Submit(client, {12, 13});
    auto m = Wait(mixed);
    ASSERT_TRUE(m.spans.size() == 2) << "partial spans";
    ASSERT_TRUE(service.output_images == 3) << "cache did not send only missing image";
    auto hit = Submit(client, {13, 11});
    auto h = Wait(hit);
    ASSERT_TRUE(static_cast<bool>(h.status) && h.spans.size() == 2) << "all cache hit";
    ASSERT_TRUE(service.output_images == 3 && service.encoded == 2) << "cache hit sent E";
    // A truncated-hash collision with different bytes must also miss the completed cache.
    auto original = Wait(SubmitFrames(&client, Header({77}), {{1, 2}}));
    auto collision = Wait(SubmitFrames(&client, Header({77}), {{1, 3}}));
    ASSERT_TRUE(static_cast<bool>(original.status) && static_cast<bool>(collision.status) && service.encoded == 4)
        << "cache trusted the truncated hash";
    late = m.spans[0].owner;
    ptr = m.spans[0].data;
    ASSERT_TRUE(client.Close()) << "cache close";
  }
  ASSERT_TRUE(late && static_cast<uint8_t *>(ptr)[0] != 255) << "cache reader survived client destruction";
  late.reset();
}
TEST(EncoderClientTest, ArenaWaitDeadlineAndCancel) {
  Service service;
  auto options = Options(service, "shmem");
  options.embedding_store = std::make_shared<ksana_llm::EmbeddingStore>(4096);
  ke::EncoderClient client(options);
  ASSERT_TRUE(client.Open()) << "deadline open";
  auto first = Submit(client, {1}, 512);
  auto held = Wait(first);  // Exactly fills the arena; native reader keeps it busy.
  ASSERT_TRUE(held.status) << "initial full-arena output";
  const auto now = [] {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
  };
  auto header = Header({2});
  header["deadline_unix_ms"] = now() + 50;
  auto expired = SubmitFrames(&client, std::move(header), {{1, 2}});
  ASSERT_TRUE(Wait(expired).status.code == 3004) << "arena wait ignored deadline";
  ASSERT_TRUE(service.encoded == 1) << "expired queued request reached Encoder";
  auto cancelled = Submit(client, {3});
  cancelled->Cancel();
  ASSERT_TRUE(Wait(cancelled).status.code == 2004) << "arena wait ignored cancellation";
  header = Header({1}, 512);  // This image is cached, but an expired request still fails.
  header["deadline_unix_ms"] = now() - 1;
  auto cached = SubmitFrames(&client, std::move(header), {HashFrame(1)});
  ASSERT_TRUE(Wait(cached).status.code == 3004) << "cache hit bypassed deadline";
  ASSERT_TRUE(service.encoded == 1) << "unsent cancellation/deadline issued Encoder work";
  first.reset();
  held.spans.clear();
  ASSERT_TRUE(Wait(Submit(client, {4})).status) << "deadline/cancel leaked the arena";
  ASSERT_TRUE(service.encoded == 2) << "unexpected Encode after arena recovery";
  ASSERT_TRUE(client.Close()) << "deadline close";
}
TEST(EncoderClientTest, SharedNotificationAndCancel) {
  {
    Service service(false, true);
    ke::EncoderClient client(Options(service, "tent"));
    ASSERT_TRUE(client.Open()) << "tent fake open";
    auto a = Submit(client, {1}), b = Submit(client, {2});
    ASSERT_TRUE(Wait(a).status && Wait(b).status) << "shared token consumed once";
    ASSERT_TRUE(client.Close()) << "tent fake close";
  }
  {
    Service service(true);
    ke::EncoderClient client(Options(service, "tent"));
    ASSERT_TRUE(client.Open()) << "cancel open";
    auto ticket = Submit(client);
    Await([&] { return service.encoded == 1; }, "cancel not sent");
    ticket->Cancel();
    Await([&] { return service.cancelled == 1; }, "cancel intent missing");
    ASSERT_FALSE(ticket->Completed()) << "cancel falsely fenced writer";
    service.released = true;
    ASSERT_TRUE(Wait(ticket).status.code == 2004) << "cancel result";
    ASSERT_TRUE(service.output_images == 0) << "empty valid WRITE";
    ASSERT_TRUE(client.Close()) << "cancel close";
  }
  {
    struct SignalGuard {
      struct sigaction previous {};
      SignalGuard() {
        struct sigaction action {};
        action.sa_handler = +[](int) {};
        sigemptyset(&action.sa_mask);
        Check(sigaction(SIGUSR1, &action, &previous) == 0, "install harmless test signal");
      }
      ~SignalGuard() { sigaction(SIGUSR1, &previous, nullptr); }
    } guard;
    receiver_thread.store(0);
    Service service(true);
    ke::EncoderClient client(Options(service, "tent"));
    ASSERT_TRUE(client.Open()) << "EINTR open";
    auto ticket = Submit(client);
    Await([&] { return service.encoded == 1 && receiver_thread.load() != 0; }, "EINTR request not dispatched");
    const auto io = receiver_thread.load();
    for (int i = 0; i < 16; ++i) {
      ASSERT_TRUE(pthread_kill(io, SIGUSR1) == 0) << "interrupt native I/O owner";
      std::this_thread::sleep_for(1ms);
    }
    if (ticket->Completed()) throw std::runtime_error("signal completed writer: " + ticket->Wait().status.message);
    service.released = true;
    ASSERT_TRUE(Wait(ticket).status) << "EINTR made native client fatal";
    ASSERT_TRUE(client.Close()) << "EINTR close";
  }
}
TEST(EncoderClientTest, FatalAndUnknown) {
  {
    Service service(true);
    ke::EncoderClient client(Options(service, "tent"));
    ASSERT_TRUE(client.Open()) << "fatal open";
    auto ticket = Submit(client);
    Await([&] { return service.encoded == 1; }, "fatal encode");
    service.fatal = true;
    ASSERT_TRUE(Wait(ticket).status.code == ksana_llm::RET_ENCODER_UNAVAILABLE)
        << "reaped fatal waiting missing notification";
    ASSERT_TRUE(client.Close().code == ksana_llm::RET_ENCODER_UNAVAILABLE) << "fatal status lost";
  }
  {
    Service service(true);
    service.fatal_fenced = false;
    const auto retired = retired_receivers.load();
    ke::EncoderClient client(Options(service, "tent"));
    ASSERT_TRUE(client.Open()) << "unfenced fatal open";
    auto ticket = Submit(client);
    Await([&] { return service.encoded == 1; }, "unfenced fatal encode");
    service.fatal = true;
    const auto failed = Wait(ticket);
    ASSERT_TRUE(failed.status.code == ksana_llm::RET_ENCODER_UNAVAILABLE && failed.spans.empty())
        << "unfenced fatal exposed output";
    ASSERT_TRUE(client.Close().code == ksana_llm::RET_ENCODER_UNAVAILABLE) << "unfenced fatal claimed success";
    ASSERT_TRUE(retired_receivers == retired) << "unfenced fatal retired an unknown RMA target";
    service.StopWithoutReply();
    for (const auto &name : service.names) shm_unlink(("/" + name).c_str());
  }
  {
    Service service(true);
    ke::EncoderClient client(Options(service));
    ASSERT_TRUE(client.Open()) << "unknown open";
    auto ticket = Submit(client);
    Await([&] { return service.encoded == 1; }, "unknown encode");
    service.malformed = true;
    Await([&] { return client.Close().code == ksana_llm::RET_ENCODER_UNAVAILABLE; }, "unknown close status");
    const auto failed = Wait(ticket);
    ASSERT_TRUE(failed.status.code == ksana_llm::RET_ENCODER_UNAVAILABLE && failed.spans.empty())
        << "unknown writer did not fail without usable spans";
    auto rejected = Submit(client);
    ASSERT_TRUE(Wait(rejected).status.code == ksana_llm::RET_ENCODER_UNAVAILABLE) << "submit after fatal hung";
    for (const auto &name : service.names)
      shm_unlink(("/" + name).c_str());  // Test's fake writer has no outstanding RMA.
  }
}
TEST(EncoderClientTest, DisconnectQuarantinesWriter) {
  {
    Service restarted(false, false, true, true);
    ke::EncoderClient client(Options(restarted));
    const auto opened = client.Open();
    if (!opened) throw std::runtime_error("startup reconnect open: " + opened.message);
    Await([&] { return restarted.reconnected == 1; }, "replacement READY not sent");
    ASSERT_TRUE(Wait(Submit(client)).status) << "startup reconnect encode failed";
    ASSERT_TRUE(client.Close()) << "normal BYE lost to disconnect";
    restarted.StopWithoutReply();
  }
  Service service(true);
  const auto retired_before = retired_receivers.load();
  const auto destroyed_before = destroyed_receivers.load();
  auto options = Options(service, "tent");
  {
    ke::EncoderClient client(options);
    ASSERT_TRUE(client.Open()) << "disconnect open";
    auto ticket = SubmitFrames(&client, Header(), {{1, 2, 3, 4}});
    Await([&] { return service.encoded == 1; }, "disconnect encode not received");
    ticket->Cancel("deadline");
    Await([&] { return service.cancelled == 1; }, "disconnect cancel not received");
    service.StopWithoutReply();  // Real ROUTER closes, with no DONE/fatal/BYE.
    const auto failed = Wait(ticket);
    ASSERT_TRUE(failed.status.code == ksana_llm::RET_ENCODER_UNAVAILABLE && failed.spans.empty() &&
                failed.positions.empty())
        << "disconnect exposed output or left Wait pending";
    ticket->Cancel();
    ASSERT_TRUE(client.Close().code == ksana_llm::RET_ENCODER_UNAVAILABLE)
        << "disconnect close falsely claimed a session fence";
    ASSERT_TRUE(retired_receivers == retired_before) << "disconnect unregistered an unknown writer target";
    ASSERT_TRUE(destroyed_receivers == destroyed_before) << "disconnect destroyed an unknown writer receiver";
    ASSERT_TRUE(Wait(Submit(client)).status.code == ksana_llm::RET_ENCODER_UNAVAILABLE)
        << "disconnect subsequent submit hung";
  }
  for (const auto &name : service.names) {
    const auto full_name = "/" + name;
    const int fd = shm_open(full_name.c_str(), O_RDWR, 0600);
    ASSERT_TRUE(fd >= 0) << "disconnect unlinked target before a writer fence";
    void *mapping =
        mmap(nullptr, options.embedding_store->Reference().capacity, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    ASSERT_TRUE(mapping != MAP_FAILED) << "disconnect target mapping lost";
    std::memset(mapping, 0x6d, 64);  // Simulate a writer that outlived its control socket.
    munmap(mapping, options.embedding_store->Reference().capacity);
    // The test stopped its simulated writer. Production has no such fence and
    // deliberately retains the native registration/mapping until process exit.
    shm_unlink(full_name.c_str());
  }
}
TEST(EncoderClientTest, OldestArenaWaitCannotBeOvertaken) {
  Service service;
  auto options = Options(service);
  options.embedding_store = std::make_shared<ksana_llm::EmbeddingStore>(uint64_t{32} << 20);
  ke::EncoderClient client(options);
  ASSERT_TRUE(client.Open()) << "FIFO arena open";
  const uint64_t rows8 = (uint64_t{8} << 20) / 8;
  std::vector<std::shared_ptr<ke::EncoderRequest>> earlier;
  std::vector<ke::ClientResult> readers;
  for (uint64_t i = 0; i < 4; ++i) {
    earlier.push_back(Submit(client, {i + 1}, rows8));
    readers.push_back(Wait(earlier.back()));
    ASSERT_TRUE(readers.back().status) << "fill initial arena";
  }
  auto header = Header({100}, rows8 * 4);
  header["deadline_unix_ms"] =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
          .count() +
      5000;
  auto oldest = SubmitFrames(&client, std::move(header), {{1}});
  std::vector<std::shared_ptr<ke::EncoderRequest>> later;
  for (uint64_t i = 0; i < 4; ++i) later.push_back(Submit(client, {200 + i}, rows8));
  auto cycles = std::make_shared<std::atomic<unsigned>>(0);
  client.SetIoObserver([cycles]() { ++*cycles; });
  Await([&] { return *cycles >= 3; }, "initial I/O barrier");
  for (size_t i = 0; i < 4; ++i) {
    earlier[i].reset();
    readers[i].spans.clear();
    auto before = cycles->load();
    // At least two I/O passes finish before the next fragment is returned.
    // Under the broken allocator, later ticket states retain those fragments.
    Await([&] { return *cycles >= before + 3; }, "fragment return I/O barrier");
  }
  const auto result = Wait(oldest);
  ASSERT_TRUE(result.status) << "oldest full-arena request starved behind later readers";
  ASSERT_TRUE(client.Close()) << "FIFO arena close";
}

void IoBarrier(ke::EncoderClient *client) {
  auto passes = std::make_shared<std::atomic<unsigned>>(0);
  client->SetIoObserver([passes]() { ++*passes; });
  Await([&] { return *passes >= 3; }, "I/O barrier");
}
TEST(EncoderClientTest, SingleflightOverlapAndOwners) {
  Service service(true);
  auto options = Options(service, "shmem");
  ke::EncoderClient client(options);
  ASSERT_TRUE(client.Open()) << "singleflight open";
  // Cache holes around a duplicate miss; own images retain their start order.
  auto cached = Submit(client, {10});
  Await([&] { return service.encoded == 1; }, "seed not dispatched");
  service.released = true;
  ASSERT_TRUE(Wait(cached).status) << "cache seed";
  service.released = false;
  auto producer = Submit(client, {11, 11, 12});
  Await([&] { return service.encoded == 2; }, "producer not dispatched");
  auto waiter = Submit(client, {10, 12, 13, 11, 10});
  auto only_waiter = Submit(client, {12, 11});
  IoBarrier(&client);
  ASSERT_TRUE(service.encoded == 3 && service.wire_images == 4) << "overlap sent duplicate producer/images";
  ASSERT_TRUE(!producer->Completed() && !waiter->Completed() && !only_waiter->Completed()) << "hold did not hold";
  service.released = true;
  auto p = Wait(producer), w = Wait(waiter), o = Wait(only_waiter);
  ASSERT_TRUE(p.status && w.status && o.status) << "overlap failed";
  ASSERT_TRUE(p.positions == std::vector<int>({1, 9, 17}) && w.positions == std::vector<int>({1, 9, 17, 25, 33}))
      << "original positions lost";
  ASSERT_TRUE(p.spans[0].data == p.spans[1].data && w.spans[1].data == p.spans[2].data &&
              w.spans[3].data == p.spans[0].data && o.spans[0].data == p.spans[2].data)
      << "shared spans not identical";
  // Both hash-10 images come from the completed cached allocation, not from a live producer.
  ASSERT_TRUE(w.spans[0].data == w.spans[4].data && w.spans[0].owner != p.spans[0].owner &&
              o.spans[1].data == p.spans[0].data)
      << "waiter mislabeled cache hit";
  EXPECT_EQ(p.embedding_cache_hit_count, 0);
  EXPECT_EQ(w.embedding_cache_hit_count, 2);
  EXPECT_EQ(o.embedding_cache_hit_count, 0);
  auto hit = Wait(Submit(client, {13, 11, 12}));
  ASSERT_TRUE(static_cast<bool>(hit.status) && service.encoded == 3 && service.wire_images == 4)
      << "completed holes not cached";
  EXPECT_EQ(hit.embedding_cache_hit_count, 3);
  std::weak_ptr<void> allocation = o.spans[0].owner;
  auto *data = static_cast<uint8_t *>(o.spans[0].data);
  const auto value = *data;
  p.spans.clear();
  w.spans.clear();
  producer.reset();
  waiter.reset();
  cached.reset();
  ASSERT_TRUE(!allocation.expired() && *data == value) << "one waiter released another owner";
  ASSERT_TRUE(client.Close() && *data == value) << "late shared reader after close";
  only_waiter.reset();
  o.spans.clear();
  hit.spans.clear();
  EXPECT_TRUE(allocation.expired());
  EXPECT_GT(options.embedding_store->UsedBytes(), 0);
  options.embedding_store->Clear();
  EXPECT_EQ(options.embedding_store->UsedBytes(), 0);
}
TEST(EncoderClientTest, SingleflightCancellationDeadlineRetry) {
  for (bool cancel_producer : {false, true}) {
    Service service(true);
    ke::EncoderClient client(Options(service, "shmem"));
    ASSERT_TRUE(client.Open()) << "shared cancel open";
    auto producer = Submit(client, {20});
    Await([&] { return service.encoded == 1; }, "shared cancel producer");
    auto waiter = Submit(client, {20});
    IoBarrier(&client);
    (cancel_producer ? producer : waiter)->Cancel();
    auto cancelled = Wait(cancel_producer ? producer : waiter);
    ASSERT_TRUE(cancelled.status.code == 2004 && cancelled.spans.empty() && service.cancelled == 0)
        << "single waiter cancelled physical producer";
    service.released = true;
    auto successful = Wait(cancel_producer ? waiter : producer);
    ASSERT_TRUE(static_cast<bool>(successful.status) && successful.spans.size() == 1 && service.encoded == 1)
        << "other waiter damaged";
    ASSERT_TRUE(client.Close()) << "shared cancel close";
  }
  {
    Service service(true);
    ke::EncoderClient client(Options(service, "shmem"));
    ASSERT_TRUE(client.Open()) << "deadline open";
    auto header = Header({1});
    header["deadline_unix_ms"] =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
            .count() +
        250;
    auto producer = SubmitFrames(&client, header, {{1, 2, 3, 4}});
    Await([&] { return service.encoded == 1; }, "deadline producer");
    auto waiter = SubmitFrames(&client, Header({1}), {{1, 2, 3, 4}});
    IoBarrier(&client);
    ASSERT_TRUE(Wait(producer).status.code == 3004 && service.cancelled == 0) << "producer deadline killed live waiter";
    service.released = true;
    ASSERT_TRUE(static_cast<bool>(Wait(waiter).status) && service.wire_images == 1) << "deadline survivor";
    ASSERT_TRUE(client.Close()) << "deadline close";
  }
  {
    Service service(true);
    ke::EncoderClient client(Options(service, "shmem"));
    ASSERT_TRUE(client.Open()) << "retry open";
    auto producer = Submit(client, {30}), waiter = Submit(client, {30});
    Await([&] { return service.encoded == 1; }, "retry hold");
    IoBarrier(&client);
    producer->Cancel();
    waiter->Cancel();
    Await([&] { return service.cancelled == 1; }, "all waiters cancel did not reach producer");
    ASSERT_FALSE(waiter->Completed()) << "last waiter completion before writer fence";
    service.released = true;
    ASSERT_TRUE(Wait(producer).status.code == 2004 && Wait(waiter).status.code == 2004) << "all cancelled outcome";
    auto retry = Wait(Submit(client, {30}));
    ASSERT_TRUE(static_cast<bool>(retry.status) && service.encoded == 2) << "failure cached or flight not cleared";
    ASSERT_TRUE(client.Close()) << "retry close";
  }
  {
    Service service(true);
    ke::EncoderClient client(Options(service));
    ASSERT_TRUE(client.Open()) << "cancel reason open";
    auto ticket = Submit(client, {31});
    Await([&] { return service.encoded == 1; }, "cancel reason producer");
    ticket->Cancel("first_cancel");
    IoBarrier(&client);
    ticket->Cancel("second_cancel");
    IoBarrier(&client);
    service.released = true;
    const auto result = Wait(ticket);
    ASSERT_TRUE(result.status.code == ksana_llm::RET_REQUEST_TERMINATED && result.status.message == "first_cancel")
        << "completion overwrote original cancellation reason";
    ASSERT_TRUE(result.spans.empty() && result.positions.empty()) << "cancelled result exposed output";
    ASSERT_TRUE(client.Close()) << "cancel reason close";
  }
}
TEST(EncoderClientTest, SingleflightIdentityNamespace) {
  Service service(true);
  ke::EncoderClient client(Options(service));
  ASSERT_TRUE(client.Open()) << "identity open";
  auto a = SubmitFrames(&client, Header({1}), {{1, 2}});
  Await([&] { return service.encoded == 1; }, "identity producer");
  auto b = SubmitFrames(&client, Header({1}), {{1, 3}});  // Deliberate truncated-hash collision.
  auto c = SubmitFrames(&client, Header({1}, 9), {{1, 2}});
  auto alias_header = Header({1, 1});
  alias_header["images"][1]["frame"] = 0;
  auto alias = SubmitFrames(&client, alias_header, {{1, 2}, {99}});
  auto invalid = Header({1});
  invalid["model_id"] = "other";
  ASSERT_TRUE(Wait(SubmitFrames(&client, invalid, {{1, 2}})).status.code == 2000) << "wrong model admitted";
  invalid = Header({1});
  invalid["processor_digest"] = "other";
  ASSERT_TRUE(Wait(SubmitFrames(&client, invalid, {{1, 2}})).status.code == 2000) << "wrong processor admitted";
  ke::EncoderClient other(Options(service));
  ASSERT_TRUE(other.Open()) << "second client open";
  auto d = SubmitFrames(&other, Header({1}), {{1, 2}});
  IoBarrier(&client);
  IoBarrier(&other);
  ASSERT_TRUE(service.encoded == 4 && service.wire_images == 4) << "digest/count/client namespaces merged";
  service.released = true;
  auto ar = Wait(a), br = Wait(b), cr = Wait(c), aliases = Wait(alias);
  ASSERT_TRUE(static_cast<bool>(ar.status) && static_cast<bool>(br.status) && static_cast<bool>(cr.status) &&
              static_cast<bool>(Wait(d).status))
      << "identity result";
  ASSERT_TRUE(aliases.spans[0].data == ar.spans[0].data && aliases.spans[1].data == ar.spans[0].data)
      << "aliased raw frame moved";
  ASSERT_TRUE(client.Close() && static_cast<bool>(other.Close())) << "namespace close";
}
TEST(EncoderClientTest, SingleflightUnsentArenaAndDeadline) {
  Service service;
  auto options = Options(service);
  options.embedding_store = std::make_shared<ksana_llm::EmbeddingStore>(4096);
  ke::EncoderClient client(options);
  ASSERT_TRUE(client.Open()) << "unsent arena open";
  auto first = Submit(client, {1}, 512);  // Arena allocations round up to a 4 KiB page.
  auto reader = Wait(first);
  auto producer = Submit(client, {2}), waiter = Submit(client, {2});
  IoBarrier(&client);
  producer->Cancel();
  auto cancelled = Wait(producer);
  if (cancelled.status.code != 2004)
    throw std::runtime_error("unsent producer cancellation: " + std::to_string(cancelled.status.code) + " " +
                             cancelled.status.message);
  ASSERT_TRUE(service.encoded == 1 && !waiter->Completed()) << "unsent waiter overtook held allocation";
  first.reset();
  reader.spans.clear();
  ASSERT_TRUE(static_cast<bool>(Wait(waiter).status) && service.encoded == 2)
      << "unsent shared writer lost after producer cancel";
  ASSERT_TRUE(client.Close()) << "unsent arena close";
}

TEST(EncoderClientTest, SingleflightFailureFenceAndClose) {
  {
    Service service(true);
    ke::EncoderClient client(Options(service, "shmem"));
    ASSERT_TRUE(client.Open()) << "failure open";
    service.released = true;
    auto seed = Wait(Submit(client, {39}));
    ASSERT_TRUE(seed.status) << "partial failure cache seed";
    service.released = false;
    auto a = Submit(client, {39, 40}), b = Submit(client, {40});
    Await([&] { return service.encoded == 2; }, "failure producer");
    IoBarrier(&client);
    service.failure = 3001;
    service.released = true;
    auto failed_a = Wait(a), failed_b = Wait(b);
    ASSERT_TRUE(failed_a.status.code == 3001 && failed_b.status.code == 3001) << "failure did not fan out";
    ASSERT_TRUE(failed_a.spans.empty() && failed_a.positions.empty() && failed_b.spans.empty())
        << "partial cached output escaped failed request";
    ASSERT_TRUE(service.wire_images == 2) << "partial failure re-sent its cached image";
    auto retry = Wait(Submit(client, {40}));
    ASSERT_TRUE(static_cast<bool>(retry.status) && service.encoded == 3) << "failed output cached";
    ASSERT_TRUE(client.Close()) << "failure close";
  }
  for (const std::string mode : {"fenced", "unfenced", "disconnect", "close"}) {
    Service service(true);
    const auto before = retired_receivers.load();
    ke::EncoderClient client(Options(service, "tent"));
    ASSERT_TRUE(client.Open()) << "shared fence open";
    auto producer = Submit(client, {50}), waiter = Submit(client, {50});
    Await([&] { return service.encoded == 1; }, "shared fence producer");
    IoBarrier(&client);
    producer->Cancel();
    ASSERT_TRUE(Wait(producer).status.code == 2004 && service.cancelled == 0) << "shared producer cancel";
    if (mode == "disconnect") {
      service.StopWithoutReply();
    } else if (mode == "close") {
      ASSERT_TRUE(client.Close()) << "shared close fence";
    } else {
      service.fatal_fenced = mode == "fenced";
      service.fatal = true;
    }
    auto result = Wait(waiter);
    ASSERT_TRUE(!result.status && result.spans.empty()) << "fence exposed unusable spans";
    if (mode != "close") {
      ASSERT_TRUE(client.Close().code == ksana_llm::RET_ENCODER_UNAVAILABLE) << "shared fatal status";
    }
    if (mode == "disconnect" || mode == "unfenced") {
      ASSERT_TRUE(retired_receivers == before) << "shared unknown writer retired";
      for (const auto &name : service.names) {
        const auto full = "/" + name;
        int fd = shm_open(full.c_str(), O_RDWR, 0600);
        ASSERT_TRUE(fd >= 0) << "cancelled producer lost unknown writer mapping";
        auto mapping = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ASSERT_TRUE(mapping != MAP_FAILED) << "unknown writer mapping inaccessible";
        std::memset(mapping, 0x42, 64);  // Late physical writer remains safe.
        munmap(mapping, 4096);
        close(fd);
        shm_unlink(full.c_str());
      }
    }
  }
}
TEST(EncoderClientTest, BootstrapFailureKeepsOtherFd) {
  Service service;
  ke::EncoderClient client(Options(service, "tent"));
  fail_receiver = true;
  const auto status = client.Open();
  fail_receiver = false;
  ASSERT_TRUE(!status && status.message == "injected receiver construction") << "unexpected failure";
  client.Close();
  ASSERT_TRUE(fcntl(retained_fd, F_GETFD) >= 0) << "arena cleanup closed reused SDK descriptor";
  close(retained_fd);
  retained_fd = -1;
}

TEST(EncoderClientTest, ReceiverRetirementPreservesStorage) {
  {
    Service service;
    ke::EncoderClient client(Options(service, "tent"));
    ASSERT_TRUE(client.Open()) << "receiver lifetime open";
    auto request = Submit(client);
    auto result = Wait(request);
    ASSERT_TRUE(result.status) << "receiver lifetime result";
    const auto before = destroyed_receivers.load();
    ASSERT_TRUE(client.Close()) << "receiver lifetime close";
    ASSERT_TRUE(destroyed_receivers == before + 1) << "closed receiver remained alive with reader";
    ASSERT_TRUE(*static_cast<const uint8_t *>(result.spans.at(0).data) == 1)
        << "receiver teardown invalidated native reader";
  }
  {
    Service service;
    ke::EncoderClient client(Options(service, "tent"));
    ASSERT_TRUE(client.Open()) << "receiver retirement failure open";
    const auto before = destroyed_receivers.load();
    fail_retirement = true;
    ASSERT_TRUE(!client.Close()) << "receiver retirement failure ignored";
    ASSERT_TRUE(destroyed_receivers == before) << "failed retirement destroyed registered receiver";
    const int fd = shm_open(("/" + service.names.at(0)).c_str(), O_RDWR, 0600);
    ASSERT_TRUE(fd >= 0) << "failed retirement unlinked registered memory";
    close(fd);
    shm_unlink(("/" + service.names.at(0)).c_str());
  }
}

TEST(EncoderClientTest, SubmitRequiresOpen) {
  ke::EncoderClient client(ke::ClientOptions{});
  auto request = client.Submit(Json{{"images", Json::array()}}, {});
  const auto &result = request->Wait();
  ASSERT_TRUE(result.status.code == ksana_llm::RET_ENCODER_UNAVAILABLE) << "submit before open status";
  ASSERT_TRUE(result.status.message == "Encoder client is not open") << "submit before open message";
  ASSERT_TRUE(result.spans.empty() && result.positions.empty()) << "submit before open exposed output";
  ASSERT_TRUE(client.Close()) << "unopened close";
}

TEST(EncoderClientTest, InvalidEmbeddingHeadersFailTheExistingSession) {
  for (int error = 1; error <= 4; ++error) {
    Service service;
    service.embedding_error = error;
    auto options = Options(service, "zmq");
    ke::EncoderClient client(options);
    ASSERT_TRUE(client.Open());
    auto ticket = Submit(client);
    const auto result = Wait(ticket);
    EXPECT_FALSE(result.status);
    EXPECT_TRUE(result.spans.empty());
    EXPECT_FALSE(client.Close());
    EXPECT_EQ(options.embedding_store->UsedBytes(), 0);
  }
}

TEST(EncoderClientTest, MixedCacheRequestsDoNotPinPartialResultsWhileWaiting) {
  Service service;
  auto options = Options(service);
  options.embedding_store = std::make_shared<ksana_llm::EmbeddingStore>(4096);
  ke::EncoderClient client(options);
  ASSERT_TRUE(client.Open());
  {
    auto prime = Submit(client, {1, 2}, 256);
    ASSERT_TRUE(Wait(prime).status);
  }
  std::promise<void> entered, resume;
  auto gate = resume.get_future().share();
  std::atomic<bool> paused{false};
  client.SetIoObserver([&] {
    if (!paused.exchange(true)) {
      entered.set_value();
      gate.wait_for(1s);
    }
  });
  ASSERT_EQ(entered.get_future().wait_for(2s), std::future_status::ready);
  auto first = Submit(client, {1, 3}, 256);
  auto second = Submit(client, {2, 4}, 256);
  resume.set_value();
  client.SetIoObserver({});
  ASSERT_TRUE(Wait(first).status);
  first.reset();  // An executing request may legitimately own the whole pool.
  ASSERT_TRUE(Wait(second).status);
  second.reset();
  EXPECT_TRUE(client.Close());
}

// Open 等待 READY 期间被 Close：服务端只回 BYE，Open 不能把默认成功状态返回给调用方。
TEST(EncoderClientTest, OpenReportsCloseBeforeReady) {
  Service service;
  service.hold_ready = true;
  ke::EncoderClient client(Options(service));
  std::thread closer([&] {
    const auto end = std::chrono::steady_clock::now() + 10s;
    while (!service.greeted.load() && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(1ms);
    client.Close();
  });
  const auto status = client.Open();
  closer.join();
  ASSERT_FALSE(status) << "open reported success after startup close";
  ASSERT_TRUE(status.code == ksana_llm::RET_ENCODER_UNAVAILABLE) << "open startup close code";
  ASSERT_TRUE(status.message == "Encoder session closed before open completed") << "open startup close message";
}

// 启动期间收到协调进程发来的 startup_status 线索不应破坏 READY 握手；超时错误应携带配置时限。
TEST(EncoderClientTest, StartupStatusPreservesHandshakeAndTimeoutIncludesLimit) {
  {
    Service service;
    service.hold_ready = true;
    auto options = Options(service);
    options.startup_timeout_ms = 5000;
    ke::EncoderClient client(options);
    auto opened = std::async(std::launch::async, [&] { return client.Open(); });
    Await([&] { return service.greeted == 1; }, "startup hello not received");
    service.send_startup_status = true;
    Await([&] { return !service.send_startup_status.load(); }, "startup status not sent");
    service.release_ready = true;
    ASSERT_EQ(opened.wait_for(10s), std::future_status::ready);
    ASSERT_TRUE(opened.get()) << "startup_status broke ready handshake";
    ASSERT_TRUE(Wait(Submit(client)).status);
    EXPECT_TRUE(client.Close());
  }
  {
    Service service;
    service.hold_ready = true;
    auto options = Options(service);
    options.startup_timeout_ms = 50;
    ke::EncoderClient client(options);
    const auto opened = client.Open();
    EXPECT_FALSE(opened);
    EXPECT_EQ(opened.code, ksana_llm::RET_ENCODER_UNAVAILABLE);
    EXPECT_EQ(opened.message, "Encoder service READY timed out after 50ms");
    EXPECT_EQ(client.Close().code, ksana_llm::RET_ENCODER_UNAVAILABLE);
  }
}

TEST(EncoderClientTest, MalformedCachedEntryFailsOnlyItsOwnRequest) {
  Service service;
  auto options = Options(service, "shmem");
  const auto bad_frame = HashFrame(901);
  const auto bad_digest = Digest(bad_frame).get_binary();
  const std::string raw_digest(bad_digest.begin(), bad_digest.end());
  const std::string cache_key = options.model_id + ':' + options.processor_digest + ":final:" + raw_digest + ":8";
  auto bad_allocation = options.embedding_store->WaitAllocate({64}).front();
  options.embedding_store->Put(
      cache_key,
      {{"embeds",
        {bad_allocation->Data(), "bf16", {32}, bad_allocation,
         std::make_shared<ksana_llm::EmbeddingReference>(bad_allocation->Reference())}}});
  bad_allocation.reset();

  ke::EncoderClient client(options);
  ASSERT_TRUE(client.Open());
  auto bad_ticket = Submit(client, {901}, 8);
  const auto bad_result = Wait(bad_ticket);
  EXPECT_EQ(bad_result.status.code, ksana_llm::RET_INVALID_ARGUMENT);
  EXPECT_TRUE(bad_result.spans.empty());
  EXPECT_EQ(options.embedding_store->PinnedBytes(), 0u);
  EXPECT_EQ(service.encoded.load(), 0u);

  auto good_ticket = Submit(client, {902}, 8);
  const auto good_result = Wait(good_ticket);
  ASSERT_TRUE(good_result.status);
  EXPECT_EQ(good_result.spans.size(), 1u);
  EXPECT_EQ(service.encoded.load(), 1u);
  EXPECT_TRUE(client.Close());
}
}  // namespace
namespace ksana_llm::encoder {
std::unique_ptr<OutputReceiverInterface> MakeEncoderTentWrapper(void *, uint64_t, const std::string &name) {
  if (fail_receiver.load()) {
    retained_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
    throw std::runtime_error("injected receiver construction");
  }
  return std::make_unique<FakeReceiver>(name);
}
}  // namespace ksana_llm::encoder
