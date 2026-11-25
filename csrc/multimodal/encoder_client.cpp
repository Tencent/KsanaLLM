/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "multimodal/encoder_client.h"

#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <zmq.hpp>

#include "multimodal/embedding_store.h"
#include "multimodal/encoder_tent_wrapper.h"
#include "utils/logger.h"

namespace ksana_llm::encoder {
namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
uint64_t UnixMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
      .count();
}
bool DeadlineExpired(uint64_t deadline, uint64_t now_unix_ms) { return deadline && now_unix_ms >= deadline; }
uint64_t Align64(uint64_t bytes) { return (bytes + 63) / 64 * 64; }
using Bytes = std::shared_ptr<const std::vector<uint8_t>>;
// 零拷贝发送：ZMQ 用完这段内存后，在它自己的线程上释放这份引用。
zmq::message_t ZeroCopyFrame(const Bytes& bytes) {
  const auto drop = [](void*, void* hint) { delete static_cast<Bytes*>(hint); };
  auto owner = std::make_unique<Bytes>(bytes);
  zmq::message_t frame(const_cast<uint8_t*>(bytes->data()), bytes->size(), drop, owner.get());
  owner.release();
  return frame;
}
struct Doorbell {
  Doorbell() : fd(eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)) {
    if (fd < 0) throw std::runtime_error("Encoder client eventfd");
  }
  ~Doorbell() { close(fd); }
  void Wake() noexcept {
    const uint64_t one = 1;
    const auto ignored = ::write(fd, &one, sizeof(one));
    (void)ignored;
  }
  void Drain() {
    uint64_t count;
    const auto ignored = ::read(fd, &count, sizeof(count));
    (void)ignored;
  }
  int fd = -1;
};
class ConnectionMonitor : public zmq::monitor_t {
 public:
  void Drain() {
    for (;;) {
      try {
        if (!check_event(0)) return;
      } catch (const zmq::error_t& error) {
        if (error.num() != EINTR) throw;
      }
    }
  }
  void Arm() {
    // 先消费启动期间的连接事件，避免迟到的 READY 将已断开的连接标记为可用。
    Drain();
    armed_ = true;
    disconnected_ = disconnected_ || !connected_;
  }
  bool Disconnected() const noexcept { return disconnected_; }
  uint64_t Connections() const noexcept { return connections_; }

 private:
  void on_event_connected(const zmq_event_t&, const char*) override {
    connected_ = true;
    ++connections_;
  }
  void on_event_disconnected(const zmq_event_t&, const char*) override {
    connected_ = false;
    if (armed_) disconnected_ = true;
  }
  bool connected_ = false;
  bool armed_ = false;
  bool disconnected_ = false;
  uint64_t connections_ = 0;
};
void KeepUnknownWriter(std::shared_ptr<void> owner) {
  // 无法确认远端写入结束时，持有目标直到进程退出，避免远端继续写入已释放的内存。
  // 容器本身也保留到进程退出，避免静态析构和 Python 退出顺序提前释放这些引用。
  static auto* mutex = new std::mutex;
  static auto* owners = new std::vector<std::shared_ptr<void>>;
  KLLM_LOG_ERROR << "Encoder output memory quarantined until process exit";
  std::lock_guard<std::mutex> lock(*mutex);
  owners->push_back(std::move(owner));
}
}  // namespace

struct InFlightImage;
struct EncoderRequest::State {
  uint64_t id = 0;
  Json header;
  std::vector<std::vector<uint8_t>> frames;
  uint64_t deadline_unix_ms = 0;
  std::function<void(std::string)> cancel;
  mutable std::mutex mutex;
  mutable std::condition_variable changed;
  // status 可先记录取消或失败；completed 仅在写入安全处理后发布，之后 result 不再变化。
  ClientResult result;
  bool completed = false;
  bool admitted = false;
  bool warned_memory_wait = false;
  size_t unresolved = 0;
  std::vector<std::shared_ptr<InFlightImage>> flights;
};
// 一个物理输出：创建它的 Writer 负责写入，所有等待方共享同一 span。
struct InFlightImage {
  std::string key;
  Bytes source;  // ZMQ 发送完成后释放
  uint64_t content_hash = 0;
  uint64_t rows = 0;
  std::shared_ptr<EmbeddingAllocation> allocation;
  std::vector<std::pair<uint64_t, size_t>> waiters;
  bool resolved = false;
};

// I/O 线程独占请求表、缓存和通信状态；调用线程通过 inbox 和 cancel_inbox 提交操作。
struct EncoderClient::Impl {
  using State = EncoderRequest::State;
  using Token = std::tuple<std::string, std::string, std::string>;
  // 物理写入者可在创建它的逻辑请求取消后继续服务其他等待者。
  struct Writer {
    uint64_t id = 0;
    Json header;  // encode 公共字段；images/targets 在 Dispatch 时生成
    std::vector<std::shared_ptr<InFlightImage>> flights;
    uint64_t bytes = 0;
    bool sent = false;
    bool cancel_sent = false;
    // DONE 在 RecordDone 中一次性校验；tokens 是完成前必须观察到的 TENT 通知。
    bool done = false;
    ClientStatus status;
    std::vector<Token> tokens;
  };
  struct Claim {
    bool seen = false;
    std::set<uint64_t> users;
    // 有效通知包含当前 writer；非空即已配置，之后保留原始成员用于核对。
    std::set<uint64_t> original_users;
  };
  struct OutputTarget {
    std::shared_ptr<EmbeddingStore> embedding_store;
    // 声明在 embedding_store 后面，析构时先销毁 receiver，再释放它注册的 EmbeddingStore 引用。
    std::unique_ptr<OutputReceiverInterface> receiver;
  };
  struct ImageRequest {
    uint64_t frame = 0;
    uint64_t count = 0;
    uint64_t content_hash = 0;
    uint64_t bytes = 0;
    int start = 0;
    std::string key;
  };

  // 生命周期与 I/O 线程。
  explicit Impl(ClientOptions value)
      : options(std::move(value)),
        tent(options.output_transport == "tent"),
        client_id(NewEmbeddingIdentity()),
        door(std::make_shared<Doorbell>()) {}
  ~Impl();
  void Run();
  void FinishSession();

  // 逻辑请求、共享编码任务和完成发布。
  void Accept();
  std::vector<ImageRequest> ParseImages(const State& state) const;
  bool ActiveWaiter(const std::shared_ptr<InFlightImage>& flight) const;
  void CancelLogical(const std::shared_ptr<State>& state, int code, const std::string& reason);
  void ExpireWaiters();
  void CancelUnusedWriters();
  void ResolveWriter(const std::shared_ptr<Writer>& writer, const ClientStatus& status);
  void CompleteReady();
  void Finish(std::shared_ptr<State> state);
  void Failure(std::shared_ptr<State> state, int code, std::string message);
  static void PublishResult(const std::shared_ptr<State>& state);
  void ReleaseClaims(uint64_t id);
  void NotifyIoObserver();

  // 控制消息、响应分派和输出通知。
  void Dispatch();
  void Send(Json message, const Writer* writer = nullptr);
  void Receive();
  void HandleResponse(const Json& message);
  void OnReady(const Json& message);
  void OnDone(const Json& message);
  void OnFatal(const Json& message);
  void OnBye(const Json& message);
  void RecordDone(Writer& writer, const Json& message);
  void ReceiveNotifications();

  Json OutputDescriptor() const;

  ClientOptions options;
  const bool tent;
  std::string client_id;
  std::shared_ptr<Doorbell> door;
  std::unique_ptr<zmq::context_t> context;
  std::unique_ptr<zmq::socket_t> socket;
  std::unique_ptr<ConnectionMonitor> monitor;
  std::thread thread;
  std::thread::id io_id;
  std::atomic<uint64_t> next_id{1};
  std::atomic<bool> closing{false};
  // Open() 成功创建 I/O 线程后置位，Submit 用它拒绝未启动的客户端。
  std::atomic<bool> started{false};
  // 调用线程和 I/O 线程通过此锁交接请求、取消操作及观测回调。
  std::mutex inbox_mutex;
  std::deque<std::shared_ptr<State>> inbox;
  std::deque<std::pair<uint64_t, std::string>> cancel_inbox;
  IoObserver observer;
  // 以下请求表和通知表仅由 I/O 线程读写。
  std::map<uint64_t, std::shared_ptr<State>> pending;
  std::map<uint64_t, std::shared_ptr<Writer>> writers;
  std::map<std::string, std::vector<std::shared_ptr<InFlightImage>>> inflight;
  OutputTarget output;
  std::map<Token, Claim> claims;
  std::mutex gate_mutex;
  std::condition_variable gate;
  std::mutex join_mutex;
  // setup_done/ready/exited 跨线程访问时持有 gate_mutex；closing 总是先于 exited 置位。
  bool setup_done = false;
  bool ready = false;
  bool exited = false;
  bool session_fenced = false;
  ClientStatus terminal;
};

// 异步请求与客户端公开接口。

EncoderRequest::EncoderRequest(std::shared_ptr<State> state) : state_(std::move(state)) {}
EncoderRequest::~EncoderRequest() = default;

uint64_t EncoderRequest::Id() const noexcept { return state_->id; }

bool EncoderRequest::Completed() const {
  std::lock_guard<std::mutex> lock(state_->mutex);
  return state_->completed;
}

const ClientResult& EncoderRequest::Wait() const {
  std::unique_lock<std::mutex> lock(state_->mutex);
  state_->changed.wait(lock, [&] { return state_->completed; });
  return state_->result;
}

void EncoderRequest::Cancel(const std::string& reason) {
  std::function<void(std::string)> callback;
  {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (!state_->completed) callback = state_->cancel;
  }
  if (callback) callback(reason);
}

EncoderClient::EncoderClient(ClientOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}

EncoderClient::~EncoderClient() { Close(); }

ClientStatus EncoderClient::Open() {
  std::lock_guard<std::mutex> joining(impl_->join_mutex);
  if (impl_->closing.load()) return {RET_ENCODER_UNAVAILABLE, "Encoder client is closing"};
  if (!impl_->thread.joinable()) {
    auto owner = impl_;
    impl_->thread = std::thread([owner] { owner->Run(); });
    impl_->started.store(true);
  }
  std::unique_lock<std::mutex> lock(impl_->gate_mutex);
  impl_->gate.wait(lock, [&] { return impl_->setup_done; });
  if (impl_->ready && !impl_->exited) return {};
  // ClientStatus 成功为真：启动期间正常 BYE 不写 terminal，此时不能返回默认成功。
  ClientStatus status = impl_->terminal;
  if (status) status = {RET_ENCODER_UNAVAILABLE, "Encoder session closed before open completed"};
  return status;
}

std::shared_ptr<EncoderRequest> EncoderClient::Submit(Json header, std::vector<std::vector<uint8_t>> frames) {
  auto state = std::make_shared<EncoderRequest::State>();
  state->id = impl_->next_id.fetch_add(1);
  state->header = std::move(header);
  state->frames = std::move(frames);
  std::weak_ptr<Impl> weak = impl_;
  const auto id = state->id;
  state->cancel = [weak, id](std::string reason) {
    if (auto impl = weak.lock()) {
      {
        std::lock_guard<std::mutex> lock(impl->inbox_mutex);
        impl->cancel_inbox.emplace_back(id, std::move(reason));
      }
      impl->door->Wake();
    }
  };
  bool rejected = false;
  const char* rejection = nullptr;
  {
    std::lock_guard<std::mutex> lock(impl_->inbox_mutex);
    if (impl_->closing.load())
      rejection = "Encoder client is closed";
    else if (!impl_->started.load())
      rejection = "Encoder client is not open";
    rejected = rejection != nullptr;
    if (!rejected) impl_->inbox.push_back(state);
  }
  if (rejected) {
    state->result.status = {RET_ENCODER_UNAVAILABLE, rejection};
    state->frames.clear();
    state->header = {};
    Impl::PublishResult(state);
  } else {
    impl_->door->Wake();
  }
  return std::shared_ptr<EncoderRequest>(new EncoderRequest(std::move(state)));
}

void EncoderClient::SetIoObserver(IoObserver observer) {
  {
    std::lock_guard<std::mutex> lock(impl_->inbox_mutex);
    impl_->observer = std::move(observer);
  }
  impl_->door->Wake();
}

ClientStatus EncoderClient::Close() {
  impl_->closing.store(true);
  impl_->door->Wake();
  {
    std::lock_guard<std::mutex> lock(impl_->gate_mutex);
    if (impl_->io_id == std::this_thread::get_id())
      return {RET_ENCODER_UNAVAILABLE, "Encoder close scheduled on its I/O owner"};
  }
  std::lock_guard<std::mutex> joining(impl_->join_mutex);
  if (impl_->thread.joinable()) impl_->thread.join();
  return impl_->terminal;
}

// 生命周期与 I/O 线程。

EncoderClient::Impl::~Impl() {
  if (thread.joinable()) {
    if (thread.get_id() == std::this_thread::get_id())
      thread.detach();
    else
      thread.join();
  }
}

void EncoderClient::Impl::Run() {
  {
    std::lock_guard<std::mutex> lock(gate_mutex);
    io_id = std::this_thread::get_id();
  }
  try {
    context = std::make_unique<zmq::context_t>(1);
    socket = std::make_unique<zmq::socket_t>(*context, zmq::socket_type::dealer);
    socket->set(zmq::sockopt::routing_id, client_id);
    socket->set(zmq::sockopt::linger, 0);
    socket->set(zmq::sockopt::sndhwm, 0);  // 传输层按无限队列接纳消息。
    socket->set(zmq::sockopt::rcvhwm, 0);
    socket->set(zmq::sockopt::sndtimeo, 5000);
    monitor = std::make_unique<ConnectionMonitor>();
    monitor->init(*socket, "inproc://encoder-monitor-" + client_id, ZMQ_EVENT_CONNECTED | ZMQ_EVENT_DISCONNECTED);
    socket->connect(options.endpoint);
    output.embedding_store = options.embedding_store;
    if (!output.embedding_store) throw std::invalid_argument("EncoderClient requires an EmbeddingStore");
    output.embedding_store->Data();  // The advertised segment must exist before HELLO.
    std::weak_ptr<Doorbell> weak = door;
    output.embedding_store->SetWakeup([weak]() noexcept {
      if (auto bell = weak.lock()) bell->Wake();
    });
    if (tent)
      output.receiver =
          MakeEncoderTentWrapper(output.embedding_store->Data(), output.embedding_store->Reference().capacity,
                                 output.embedding_store->Reference().name);
    const Json hello{{"kind", "hello"},
                     {"model_id", options.model_id},
                     {"processor_digest", options.processor_digest},
                     {"output_transport", options.output_transport},
                     {"arenas", Json::array({OutputDescriptor()})}};
    Send(hello);
    uint64_t hello_connection = 1;
    const auto setup_deadline = Clock::now() + std::chrono::milliseconds(options.startup_timeout_ms);
    bool close_sent = false;
    auto close_deadline = Clock::time_point::max();
    while (!session_fenced) {
      monitor->Drain();
      if (!ready && monitor->Connections() > hello_connection) {
        // 服务端可能在消费 HELLO 后断开；启动重连只重发握手，避免重复执行结果未知的编码请求。
        KLLM_LOG_WARNING << "Encoder service reconnected before READY, resending hello";
        hello_connection = monitor->Connections();
        Send(hello);
      }
      if (!monitor->Disconnected()) {
        Accept();
        Dispatch();
        if (closing.load() && !close_sent) {
          close_sent = true;
          close_deadline = Clock::now() + std::chrono::milliseconds(options.close_timeout_ms);
          Send({{"kind", "close_session"}});
        }
      }
      // TENT 通知不会唤醒 poll。DONE 到达前通知会在 SDK 中排队，只有已收到 DONE、
      // 仍在等通知的 writer 才需要密集轮询；CompleteReady 之后剩下的 done writer 都属于这种情况。
      const bool awaiting_tokens =
          tent && std::any_of(writers.begin(), writers.end(), [](const auto& entry) { return entry.second->done; });
      zmq::pollitem_t items[] = {{socket->handle(), 0, ZMQ_POLLIN, 0}, {nullptr, door->fd, ZMQ_POLLIN, 0}};
      try {
        zmq::poll(items, 2, std::chrono::milliseconds(monitor->Disconnected() ? 0 : awaiting_tokens ? 1 : 100));
      } catch (const zmq::error_t& error) {
        if (error.num() == EINTR) continue;
        throw;
      }
      if (items[1].revents & ZMQ_POLLIN) door->Drain();
      monitor->Drain();
      // 先读取已排队的 BYE/fatal，确认远端写入是否结束，再处理断连。
      while (socket->get(zmq::sockopt::events) & ZMQ_POLLIN) Receive();
      ReceiveNotifications();
      CompleteReady();
      if (monitor->Disconnected() && !session_fenced)
        throw std::runtime_error("Encoder service disconnected after READY; writer completion is unknown");
      if (!ready && Clock::now() >= setup_deadline) {
        throw std::runtime_error("Encoder service READY timed out after " +
                                 std::to_string(options.startup_timeout_ms) + "ms");
      }
      if (close_sent && Clock::now() >= close_deadline && !session_fenced)
        throw std::runtime_error("Encoder service did not fence session close");
    }
  } catch (const std::exception& error) {
    KLLM_LOG_ERROR << "Encoder session failed: " << error.what();
    terminal = {RET_ENCODER_UNAVAILABLE, error.what()};
  }
  FinishSession();
}

void EncoderClient::Impl::FinishSession() {
  closing.store(true);
  std::deque<std::shared_ptr<State>> fresh;
  {
    std::lock_guard<std::mutex> lock(inbox_mutex);
    fresh.swap(inbox);
    cancel_inbox.clear();
  }
  for (const auto& state : fresh) pending.emplace(state->id, state);
  // 会话未确认全部写入结束时，已发送任务可能仍在远端执行，需要保留整组内存池。
  // 先发布请求失败，再处理内存池；发布期间 writers 和 arenas 仍持有写入目标。
  const bool unknown_writer =
      options.output_transport != "zmq" && !session_fenced &&
      std::any_of(writers.begin(), writers.end(), [](const auto& entry) { return entry.second->sent; });
  if (unknown_writer) KLLM_LOG_WARNING << "Encoder session ended without a writer fence; output arenas retained";
  // ClientStatus 在成功时为真：会话正常结束时，遗留请求不能以空结果成功发布。
  ClientStatus failure = terminal;
  if (failure) failure = {RET_ENCODER_UNAVAILABLE, "Encoder session closed"};
  while (!pending.empty()) Failure(pending.begin()->second, failure.code, failure.message);
  if (unknown_writer) {
    KeepUnknownWriter(
        std::make_shared<std::pair<OutputTarget, decltype(writers)>>(std::move(output), std::move(writers)));
  } else if (output.receiver) {
    try {
      output.receiver->Retire();
      output.receiver.reset();
    } catch (...) {
      if (terminal) terminal = {RET_ENCODER_UNAVAILABLE, "Encoder TENT retirement failed"};
      KeepUnknownWriter(std::make_shared<OutputTarget>(std::move(output)));
    }
  }
  writers.clear();
  inflight.clear();
  output.embedding_store.reset();
  claims.clear();
  monitor.reset();
  socket.reset();
  context.reset();
  {
    std::lock_guard<std::mutex> lock(gate_mutex);
    setup_done = true;
    exited = true;
  }
  gate.notify_all();
}

// 逻辑请求、共享编码任务和完成发布。

void EncoderClient::Impl::Accept() {
  std::deque<std::shared_ptr<State>> fresh;
  std::deque<std::pair<uint64_t, std::string>> cancellations;
  {
    std::lock_guard<std::mutex> lock(inbox_mutex);
    fresh.swap(inbox);
    cancellations.swap(cancel_inbox);
  }
  // 整批先登记，处理异常时退出清理仍能找到尚未接纳的请求。
  for (const auto& state : fresh) pending.emplace(state->id, state);
  std::vector<std::shared_ptr<State>> admissions;
  for (const auto& [id, state] : pending)
    if (!state->admitted) admissions.push_back(state);
  const auto now = UnixMs();
  bool waiting_for_memory = false;
  for (auto& state : admissions) {
    if (closing.load()) {
      Failure(state, RET_ENCODER_UNAVAILABLE, "Encoder client is closing");
      continue;
    }
    Json header;
    std::vector<ImageRequest> images;
    try {
      state->deadline_unix_ms = state->header.value("deadline_unix_ms", uint64_t{0});
      if (state->header.value("processor_digest", "") != options.processor_digest ||
          state->header.value("model_id", "") != options.model_id)
        throw std::invalid_argument("Encoder model/processor namespace mismatch");
      // 截止时间属于逻辑请求；共享 Writer 不继承某一个等待方的截止时间。
      header = {{"kind", "encode"},
                {"id", state->id},
                {"request_id", state->header.value("request_id", std::string{})},
                {"attempt_id", state->header.value("attempt_id", Json())},
                {"model_id", options.model_id},
                {"processor_digest", options.processor_digest}};
      images = ParseImages(*state);
    } catch (const Json::exception& error) {
      Failure(state, RET_INVALID_ARGUMENT, error.what());
      continue;
    } catch (const std::invalid_argument& error) {
      Failure(state, RET_INVALID_ARGUMENT, error.what());
      continue;
    }
    if (DeadlineExpired(state->deadline_unix_ms, now)) {
      Failure(state, RET_REQUEST_TIMEOUT, "Encoder deadline expired before dispatch");
      continue;
    }
    // Keep validating deadlines, but do not let later requests consume fragments
    // needed by the oldest request waiting for its complete reservation.
    if (waiting_for_memory) continue;
    // Existing producers already reserved their entire outputs. Borrow them only
    // after this request can acquire all its other hits and misses together.
    std::vector<std::shared_ptr<InFlightImage>> shared(images.size());
    std::vector<std::string> keys;
    std::vector<uint64_t> sizes;
    std::vector<size_t> slots(images.size());
    for (size_t index = 0; index < images.size(); ++index) {
      auto bucket = inflight.find(images[index].key);
      if (bucket != inflight.end()) {
        auto found = std::find_if(bucket->second.begin(), bucket->second.end(),
                                  [&](const auto& candidate) { return ActiveWaiter(candidate); });
        if (found != bucket->second.end()) shared[index] = *found;
      }
      if (!shared[index]) {
        slots[index] = keys.size();
        keys.push_back(images[index].key);
        sizes.push_back(images[index].bytes);
      }
    }
    auto batch = options.embedding_store->Acquire(keys, sizes);
    if (!keys.empty() && batch.first.empty()) {
      if (!state->warned_memory_wait) {
        state->warned_memory_wait = true;
        KLLM_LOG_WARNING << "EncoderClient request id=" << state->id
                         << " is waiting for EmbeddingStore memory release: used_bytes="
                         << options.embedding_store->UsedBytes()
                         << ", pinned_bytes=" << options.embedding_store->PinnedBytes()
                         << ", capacity=" << options.embedding_store->Reference().capacity;
      }
      waiting_for_memory = true;
      continue;
    }
    bool invalid_cached = false;
    for (size_t index = 0; index < images.size(); ++index) {
      if (shared[index] || batch.first[slots[index]].tensors.empty()) continue;
      const auto& cached = batch.first[slots[index]].tensors;
      const auto found_embeds = cached.find("embeds");
      if (found_embeds == cached.end() || found_embeds->second.data == nullptr ||
          found_embeds->second.shape.size() != 2 || found_embeds->second.shape[0] != images[index].count ||
          found_embeds->second.shape[1] != options.hidden_size || !found_embeds->second.owner ||
          found_embeds->second.owner->Size() != images[index].bytes) {
        invalid_cached = true;
        break;
      }
    }
    if (invalid_cached) {
      Failure(state, RET_INVALID_ARGUMENT, "Invalid cached embedding shape");
      continue;
    }
    state->admitted = true;
    state->header = {};
    state->result.spans.resize(images.size());
    auto writer = std::make_shared<Writer>();
    writer->id = state->id;
    writer->header = std::move(header);
    std::vector<Bytes> sources(state->frames.size());
    for (size_t index = 0; index < images.size(); ++index) {
      const auto& image = images[index];
      state->result.positions.push_back(image.start);
      if (!shared[index] && !batch.first[slots[index]].tensors.empty()) {
        const auto& cached = batch.first[slots[index]].tensors;
        const auto& tensor = cached.at("embeds");
        state->result.spans[index] = {tensor.data, tensor.shape[0], tensor.shape[1], tensor.owner, tensor.reference};
        ++state->result.embedding_cache_hit_count;
        continue;
      }
      auto& bucket = inflight[image.key];
      const auto found =
          std::find_if(bucket.begin(), bucket.end(), [&](const auto& candidate) { return ActiveWaiter(candidate); });
      std::shared_ptr<InFlightImage> flight = shared[index];
      if (flight) {
        // Producer remains owned by its original Writer.
      } else if (found != bucket.end()) {
        flight = *found;
      } else {
        // 多张图片可以引用同一 frame；首次使用时移动字节，之后共享同一份数据。
        auto& source = sources[image.frame];
        if (!source) source = std::make_shared<const std::vector<uint8_t>>(std::move(state->frames[image.frame]));
        flight = std::make_shared<InFlightImage>();
        flight->key = image.key;
        flight->source = source;
        flight->content_hash = image.content_hash;
        flight->rows = image.count;
        flight->allocation = batch.second[slots[index]];
        bucket.push_back(flight);
        writer->flights.push_back(flight);
        writer->bytes = Align64(writer->bytes + image.bytes);
      }
      flight->waiters.emplace_back(state->id, index);
      state->flights.push_back(flight);
      ++state->unresolved;
    }
    if (writer->bytes) writers.emplace(writer->id, writer);
    state->frames.clear();
    if (!state->unresolved) Finish(state);
  }
  for (const auto& [id, reason] : cancellations) {
    auto it = pending.find(id);
    if (it != pending.end()) CancelLogical(it->second, RET_REQUEST_TERMINATED, reason);
  }
  ExpireWaiters();
  CancelUnusedWriters();
  NotifyIoObserver();
}

// 先校验整个请求，再登记图片等待关系；图片由完整 SHA-256 和输出行数共同标识。
// 模型、处理器、隐藏维度和传输方式在当前会话中固定，缓存及共享表只属于该会话。
std::vector<EncoderClient::Impl::ImageRequest> EncoderClient::Impl::ParseImages(const State& state) const {
  const auto& images = state.header.at("images");
  if (!images.is_array() || images.size() != state.frames.size())
    throw std::invalid_argument("Encoder image/frame count");
  std::vector<ImageRequest> parsed;
  parsed.reserve(images.size());
  uint64_t total = 0;
  std::set<std::string> unique;
  for (const auto& image : images) {
    ImageRequest item;
    item.frame = image.at("frame").get<uint64_t>();
    item.count = image.at("count").get<uint64_t>();
    item.content_hash = image.at("content_hash").get<uint64_t>();
    item.start = image.at("start").get<int>();
    const auto& digest = image.at("digest");
    if (!digest.is_binary() || digest.get_binary().size() != 32)
      throw std::invalid_argument("Encoder image digest must be a 32-byte SHA-256");
    if (item.frame >= state.frames.size()) throw std::invalid_argument("Encoder image frame index");
    if (item.start < 0) throw std::invalid_argument("Encoder image start position");
    if (!item.count || !options.hidden_size ||
        item.count > std::numeric_limits<uint64_t>::max() / options.hidden_size / 2)
      throw std::invalid_argument("Encoder image output dimensions overflow");
    item.bytes = item.count * options.hidden_size * 2;
    item.key.assign(digest.get_binary().begin(), digest.get_binary().end());
    item.key =
        options.model_id + ':' + options.processor_digest + ":final:" + item.key + ':' + std::to_string(item.count);
    if (unique.insert(item.key).second) {
      if (item.bytes > std::numeric_limits<uint64_t>::max() - 63 ||
          total > std::numeric_limits<uint64_t>::max() - item.bytes - 63)
        throw std::invalid_argument("Encoder output bytes overflow");
      total = Align64(total + item.bytes);
    }
    if (total > options.embedding_store->Reference().capacity)
      throw std::invalid_argument("Encoder output exceeds EmbeddingStore capacity");
    parsed.push_back(std::move(item));
  }
  return parsed;
}

bool EncoderClient::Impl::ActiveWaiter(const std::shared_ptr<InFlightImage>& flight) const {
  for (const auto& [id, index] : flight->waiters) {
    auto it = pending.find(id);
    if (it != pending.end() && it->second->result.status) return true;
  }
  return false;
}

void EncoderClient::Impl::CancelLogical(const std::shared_ptr<State>& state, int code, const std::string& reason) {
  if (state->result.status) state->result.status = {code, reason};
  // 仍有其他等待方时，取消的请求可以先完成，共享写入任务继续执行。
  // 没有其他等待方时，等待远端确认写入结束后再发布完成。
  bool shared = true;
  for (const auto& flight : state->flights)
    if (!flight->resolved) shared &= ActiveWaiter(flight);
  if (shared) Finish(state);
}

void EncoderClient::Impl::ExpireWaiters() {
  const auto now = UnixMs();
  std::vector<std::shared_ptr<State>> expired;
  for (const auto& [id, state] : pending)
    if (state->result.status && DeadlineExpired(state->deadline_unix_ms, now)) expired.push_back(state);
  for (const auto& state : expired) CancelLogical(state, RET_REQUEST_TIMEOUT, "Encoder logical deadline expired");
}

void EncoderClient::Impl::CancelUnusedWriters() {
  const auto needed = [&](const auto& flight) { return ActiveWaiter(flight); };
  std::vector<std::shared_ptr<Writer>> unused;
  for (const auto& [id, writer] : writers) {
    if (std::none_of(writer->flights.begin(), writer->flights.end(), needed)) unused.push_back(writer);
  }
  for (const auto& writer : unused) {
    if (!writer->sent) {
      ResolveWriter(writer, {RET_REQUEST_TERMINATED, "Encoder producer has no live waiters"});
    } else if (!writer->cancel_sent) {
      writer->cancel_sent = true;
      Send({{"kind", "cancel"}, {"id", writer->id}, {"reason", "no_live_waiters"}});
    }
  }
}

void EncoderClient::Impl::ResolveWriter(const std::shared_ptr<Writer>& writer, const ClientStatus& status) {
  std::set<uint64_t> affected;
  for (const auto& flight : writer->flights) {
    EncodedSpan span;
    if (status) {
      const auto& allocation = flight->allocation;
      span = {allocation->Data(), flight->rows, options.hidden_size, allocation,
              std::make_shared<EmbeddingReference>(allocation->Reference())};
      if (ActiveWaiter(flight))
        options.embedding_store->Put(
            flight->key, {{"embeds", {span.data, "bf16", {span.rows, span.columns}, span.owner, span.shared_region}}});
    }
    flight->resolved = true;
    flight->source.reset();
    auto bucket = inflight.find(flight->key);
    if (bucket != inflight.end()) {
      auto& entries = bucket->second;
      entries.erase(std::remove(entries.begin(), entries.end(), flight), entries.end());
      if (entries.empty()) inflight.erase(bucket);
    }
    for (const auto& [id, index] : flight->waiters) {
      auto it = pending.find(id);
      if (it == pending.end()) continue;
      auto& logical = *it->second;
      if (logical.result.status) {
        if (status)
          logical.result.spans.at(index) = span;
        else
          logical.result.status = status;
      }
      --logical.unresolved;
      affected.insert(id);
    }
    flight->waiters.clear();
  }
  writers.erase(writer->id);
  ReleaseClaims(writer->id);
  for (auto id : affected) {
    const auto& logical = pending.at(id);
    if (!logical->unresolved) Finish(logical);
  }
}

void EncoderClient::Impl::CompleteReady() {
  ExpireWaiters();
  const auto seen = [&](const Token& token) {
    const auto claim = claims.find(token);
    return claim != claims.end() && claim->second.seen;
  };
  std::vector<std::shared_ptr<Writer>> completed;
  for (const auto& [id, writer] : writers) {
    if (writer->done && std::all_of(writer->tokens.begin(), writer->tokens.end(), seen)) completed.push_back(writer);
  }
  for (const auto& writer : completed) ResolveWriter(writer, writer->status);
  CancelUnusedWriters();
}

// 按值持有 state，确保从 pending 移除后仍能清理等待关系。
void EncoderClient::Impl::Finish(std::shared_ptr<State> state) {
  auto& result = state->result;
  if (!result.status) {
    result.positions.clear();
    result.spans.clear();
    result.embedding_cache_hit_count = 0;
  }
  pending.erase(state->id);
  PublishResult(state);
  for (const auto& flight : state->flights) {
    auto& waiters = flight->waiters;
    waiters.erase(
        std::remove_if(waiters.begin(), waiters.end(), [&](const auto& waiter) { return waiter.first == state->id; }),
        waiters.end());
  }
  state->frames.clear();
  state->header = {};
  state->flights.clear();
  NotifyIoObserver();
}

void EncoderClient::Impl::Failure(std::shared_ptr<State> state, int code, std::string message) {
  state->result.status = {code, std::move(message)};
  Finish(state);
}

// 与 Wait 共用 state->mutex，保证等待方读到完整且不再变化的结果。
void EncoderClient::Impl::PublishResult(const std::shared_ptr<State>& state) {
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    state->cancel = {};
    state->completed = true;
  }
  state->changed.notify_all();
}

void EncoderClient::Impl::ReleaseClaims(uint64_t id) {
  for (auto it = claims.begin(); it != claims.end();) {
    // 未配置的 claim 仍在等待首个引用它的 DONE 说明 users。
    const bool configured = !it->second.original_users.empty();
    if (configured) it->second.users.erase(id);
    if (configured && it->second.users.empty())
      it = claims.erase(it);
    else
      ++it;
  }
}

void EncoderClient::Impl::NotifyIoObserver() {
  IoObserver callback;
  {
    std::lock_guard<std::mutex> lock(inbox_mutex);
    callback = observer;
  }
  if (callback) callback();
}

// 控制消息、响应分派和输出通知。

void EncoderClient::Impl::Dispatch() {
  if (!ready || closing.load()) return;
  for (auto& [id, writer] : writers) {
    if (writer->sent) continue;
    Json images = Json::array();
    Json targets = Json::array();
    for (size_t i = 0; i < writer->flights.size(); ++i) {
      const auto& flight = writer->flights[i];
      images.push_back({{"frame", i}, {"content_hash", flight->content_hash}, {"count", flight->rows}});
      targets.push_back({{"arena", options.embedding_store->Reference().embedding_store_id},
                         {"offset", flight->allocation->Reference().offset},
                         {"length", flight->rows * options.hidden_size * 2},
                         {"shape", {flight->rows, options.hidden_size}},
                         {"dtype", "bf16"}});
    }
    auto header = std::move(writer->header);
    header["images"] = std::move(images);
    header["targets"] = std::move(targets);
    // 发送前标记；multipart 发送中途失败仍视为可能在远端写入。
    writer->sent = true;
    Send(std::move(header), writer.get());
    for (const auto& flight : writer->flights) flight->source.reset();
  }
}

void EncoderClient::Impl::Send(Json message, const Writer* writer) {
  message["v"] = 1;
  message["client_id"] = client_id;
  auto bytes = Json::to_msgpack(message);
  const size_t frames = writer ? writer->flights.size() : 0;
  if (!socket->send(zmq::buffer(bytes), frames ? zmq::send_flags::sndmore : zmq::send_flags::none)) {
    throw std::runtime_error("Encoder control send timed out");
  }
  for (size_t i = 0; i < frames; ++i) {
    if (!socket->send(ZeroCopyFrame(writer->flights[i]->source),
                      i + 1 < frames ? zmq::send_flags::sndmore : zmq::send_flags::none)) {
      throw std::runtime_error("Encoder image send timed out");
    }
  }
}

void EncoderClient::Impl::Receive() {
  zmq::message_t frame;
  for (;;) {
    try {
      if (!socket->recv(frame)) return;
      break;
    } catch (const zmq::error_t& error) {
      // EINTR 没有消费控制帧，在同一 I/O 线程重试接收，保留确认写入结束的机会。
      if (error.num() != EINTR) throw;
    }
  }
  auto message = Json::from_msgpack(static_cast<const uint8_t*>(frame.data()),
                                    static_cast<const uint8_t*>(frame.data()) + frame.size());
  if (message.value("v", 0) != 1 || message.value("client_id", "") != client_id)
    throw std::runtime_error("Encoder session mismatch");
  if (message.value("kind", "") == "embedding") {
    if (!frame.more()) throw std::runtime_error("Missing embedding payload frame");
    const auto found = writers.find(message.at("id").get<uint64_t>());
    if (found == writers.end()) throw std::runtime_error("Unknown embedding writer");
    const auto& writer = found->second;
    const auto offset = message.at("offset").get<uint64_t>();
    const auto flight = std::find_if(writer->flights.begin(), writer->flights.end(), [offset](const auto& value) {
      return value->allocation->Reference().offset == offset;
    });
    if (flight == writer->flights.end()) throw std::runtime_error("Unknown embedding offset");
    const auto& allocation = (*flight)->allocation;
    auto received = socket->recv(zmq::mutable_buffer(allocation->Data(), allocation->Size()));
    if (!received || received->size != allocation->Size()) throw std::runtime_error("Incomplete embedding payload");
    if (socket->get(zmq::sockopt::rcvmore)) throw std::runtime_error("Unexpected trailing embedding frame");
    return;
  }
  if (frame.more()) throw std::runtime_error("Unexpected multipart encoder control message");
  HandleResponse(message);
}

void EncoderClient::Impl::HandleResponse(const Json& message) {
  const auto kind = message.at("kind").get<std::string>();
  if (kind == "ready") {
    OnReady(message);

  } else if (kind == "done") {
    OnDone(message);
  } else if (kind == "fatal") {
    OnFatal(message);
  } else if (kind == "bye") {
    OnBye(message);
  } else if (kind == "startup_status") {
    // 协调进程在 worker 仍未就绪时送来的一行线索，不改变会话状态。
    KLLM_LOG_WARNING << "Encoder startup: " << message.value("error", "");
  } else {
    throw std::runtime_error("Unknown encoder response kind");
  }
}

void EncoderClient::Impl::OnReady(const Json& message) {
  if (message.value("status", RET_ENCODER_UNAVAILABLE) != RET_SUCCESS)
    throw std::runtime_error(message.value("error", "Encoder hello failed"));
  if (message.at("hidden_size").get<uint64_t>() != options.hidden_size)
    throw std::runtime_error("Encoder hidden size mismatch");
  monitor->Arm();
  {
    std::lock_guard<std::mutex> lock(gate_mutex);
    ready = true;
    setup_done = true;
  }
  gate.notify_all();
}

void EncoderClient::Impl::OnDone(const Json& message) {
  const auto it = writers.find(message.at("id").get<uint64_t>());
  if (it == writers.end()) return;  // 忽略当前会话中已完成任务的重复响应。
  RecordDone(*it->second, message);
}

void EncoderClient::Impl::OnFatal(const Json& message) {
  if (!message.value("physical_done", false) || !message.value("writer_fenced", false)) {
    throw std::runtime_error("Encoder fatal did not establish a writer fence");
  }
  const int code = message.value("status", RET_ENCODER_UNAVAILABLE);
  terminal = {code ? code : RET_ENCODER_UNAVAILABLE, message.value("error", "Encoder service failed")};
  KLLM_LOG_ERROR << "Encoder service fatal: " << terminal.message;
  for (const auto& [id, writer] : writers) {
    writer->done = true;
    writer->status = terminal;
    writer->tokens.clear();
  }
  closing.store(true);
  session_fenced = true;
}

void EncoderClient::Impl::OnBye(const Json& message) {
  if (!closing.load() || !message.value("physical_done", false) ||
      message.value("status", RET_ENCODER_UNAVAILABLE) != RET_SUCCESS) {
    throw std::runtime_error("Encoder bye does not establish a session writer fence");
  }
  KLLM_LOG_INFO << "Encoder session closed by service";
  session_fenced = true;
}

// DONE 只解析一次，后续轮询仅检查要求的 TENT 通知是否全部到达。
void EncoderClient::Impl::RecordDone(Writer& writer, const Json& message) {
  if (!writer.sent) throw std::runtime_error("Encoder completed an unsent request");
  if (!message.value("physical_done", false)) throw std::runtime_error("Encoder done lacks a physical fence");
  writer.done = true;
  writer.status = {message.value("status", RET_ENCODER_UNAVAILABLE), message.value("error", "Encoder request failed")};
  writer.tokens.clear();
  // 写入已隔离的失败不需要等待输出通知。
  if (!writer.status && message.value("writer_fenced", false)) return;
  const auto notifications = message.value("notifications", Json::array());
  if (tent && writer.status && notifications.empty())
    throw std::runtime_error("Successful TENT output lacks a completion notification");
  if (!tent && !notifications.empty()) throw std::runtime_error("SHM result carries TENT notifications");
  for (const auto& item : notifications) {
    const auto arena = item.at("arena").get<std::string>();
    if (arena != options.embedding_store->Reference().embedding_store_id)
      throw std::runtime_error("Encoder notification arena mismatch");
    Token key{arena, item.at("peer"), item.at("token")};
    const auto users = item.at("users").get<std::set<uint64_t>>();
    if (!users.count(writer.id)) throw std::runtime_error("Encoder notification does not include its request");
    auto& claim = claims[key];
    if (claim.original_users.empty()) {
      claim.original_users = users;
      for (auto id : users)
        if (writers.count(id)) claim.users.insert(id);
    } else if (claim.original_users != users) {
      throw std::runtime_error("Encoder notification users changed");
    }
    writer.tokens.push_back(std::move(key));
  }
}

void EncoderClient::Impl::ReceiveNotifications() {
  if (!output.receiver) return;
  const auto& id = options.embedding_store->Reference().embedding_store_id;
  for (const auto& notification : output.receiver->ReceiveNotifications())
    claims[{id, notification.peer, notification.token}].seen = true;
}

Json EncoderClient::Impl::OutputDescriptor() const {
  const auto& reference = options.embedding_store->Reference();
  Json value{{"id", reference.embedding_store_id},
             {"transport", options.output_transport},
             {"bytes", reference.capacity},
             {"name", reference.name}};
  if (output.receiver) {
    value["agent"] = output.receiver->GetSegmentName();
    value["address"] = reinterpret_cast<uintptr_t>(options.embedding_store->Data());
  }
  return value;
}

}  // namespace ksana_llm::encoder
