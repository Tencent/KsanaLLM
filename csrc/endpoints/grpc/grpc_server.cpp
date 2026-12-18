/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "endpoints/grpc/grpc_server.h"

#include <grpcpp/grpcpp.h>
#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ksana_engine.grpc.pb.h"  // NOLINT(build/include_subdir): protoc output, generated dir on include path
#include "ksana_engine.pb.h"       // NOLINT(build/include_subdir)

namespace ksana_llm::grpc_endpoint {

namespace pb = ::ksana::engine;

namespace {

constexpr const char* kEpochMetadataKey = "x-ksana-instance-epoch";

// ---------------------------------------------------------------------------
// Fixed worker pool.
// ---------------------------------------------------------------------------
class WorkerPool {
 public:
  WorkerPool(size_t threads, const char* name) : name_(name) {
    for (size_t i = 0; i < std::max<size_t>(1, threads); ++i) {
      threads_.emplace_back([this] {
        pthread_setname_np(pthread_self(), name_);
        Loop();
      });
    }
  }
  ~WorkerPool() { Stop(); }

  // False once stopping: the caller runs the task itself.
  bool Post(std::function<void()> task) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_) return false;
      tasks_.push_back(std::move(task));
    }
    cv_.notify_one();
    return true;
  }

  void Stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_ && threads_.empty()) return;
      stopping_ = true;
    }
    cv_.notify_all();
    for (auto& thread : threads_) {
      if (thread.joinable()) thread.join();
    }
    threads_.clear();
  }

 private:
  void Loop() {
    while (true) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
        if (tasks_.empty()) return;
        task = std::move(tasks_.front());
        tasks_.pop_front();
      }
      task();
    }
  }

  const char* name_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> tasks_;
  bool stopping_ = false;
  std::vector<std::thread> threads_;
};

grpc::StatusCode ToGrpcCode(FailureKind kind) {
  switch (kind) {
    case FailureKind::kInvalidArgument:
      return grpc::StatusCode::INVALID_ARGUMENT;
    case FailureKind::kResourceExhausted:
      return grpc::StatusCode::RESOURCE_EXHAUSTED;
    case FailureKind::kUnavailable:
      return grpc::StatusCode::UNAVAILABLE;
    case FailureKind::kDeadlineExceeded:
      return grpc::StatusCode::DEADLINE_EXCEEDED;
    case FailureKind::kCancelled:
      return grpc::StatusCode::CANCELLED;
    case FailureKind::kInternal:
    default:
      return grpc::StatusCode::INTERNAL;
  }
}

SamplingParams ParseSampling(const pb::SamplingParams& in) {
  SamplingParams out;
  if (in.has_temperature()) out.temperature = in.temperature();
  out.top_p = in.top_p();
  out.top_k = in.top_k();
  out.repetition_penalty = in.repetition_penalty();
  if (in.has_max_tokens()) out.max_tokens = in.max_tokens();
  out.stop.assign(in.stop().begin(), in.stop().end());
  out.stop_token_ids.assign(in.stop_token_ids().begin(), in.stop_token_ids().end());
  out.ignore_eos = in.ignore_eos();
  out.n = in.n();
  if (in.has_logprobs()) out.logprobs = in.logprobs();
  switch (in.constraint_case()) {
    case pb::SamplingParams::kJsonSchema:
      out.json_schema = in.json_schema();
      break;
    case pb::SamplingParams::kRegex:
      out.regex = in.regex();
      break;
    case pb::SamplingParams::kGrammar:
      out.grammar = in.grammar();
      break;
    case pb::SamplingParams::kStructuralTag:
      out.structural_tag = in.structural_tag();
      break;
    default:
      break;
  }
  out.grammar_from_first_token = in.grammar_from_first_token();
  return out;
}

void FillLogprobs(const std::vector<TokenLogprobs>& rows,
                  google::protobuf::RepeatedPtrField<pb::TopLogProbs>* out) {
  for (const auto& row : rows) {
    auto* entry = out->Add();
    entry->mutable_token_ids()->Add(row.token_ids.begin(), row.token_ids.end());
    entry->mutable_values()->Add(row.values.begin(), row.values.end());
  }
}

}  // namespace

class GenerateCall;

struct GrpcServer::Impl : public std::enable_shared_from_this<GrpcServer::Impl> {
  Impl(GrpcServerOptions opts, std::shared_ptr<EnginePort> port)
      : options(std::move(opts)), engine(std::move(port)), output_pool(options.output_threads, "ksana-grpc-out") {}

  GrpcServerOptions options;
  std::shared_ptr<EnginePort> engine;
  WorkerPool output_pool;

  std::unique_ptr<grpc::Server> server;
  std::unique_ptr<pb::KsanaEngine::CallbackService> service;
  int bound_port = 0;
  std::atomic<bool> draining{false};

  std::atomic<uint64_t> open_requests{0};
  std::atomic<uint64_t> accepted{0};
  std::atomic<uint64_t> rejected{0};
  std::atomic<uint64_t> completed{0};
  std::atomic<uint64_t> failed{0};
  std::atomic<uint64_t> cancelled{0};
  std::atomic<uint64_t> messages{0};

  // request_id -> live call, for Abort.
  std::mutex calls_mutex;
  std::unordered_map<std::string, std::weak_ptr<GenerateCall>> calls;

  std::string RequestPlaneJson() const {
    return std::string("{\"protocol\":\"ksana.engine\",\"grpc_port\":") + std::to_string(bound_port) +
           ",\"max_message_bytes\":" + std::to_string(options.max_message_bytes) +
           ",\"max_open_requests\":" + std::to_string(options.max_open_requests) +
           ",\"http_port\":" + std::to_string(options.http_port) + "}";
  }

  void AddEpochMetadata(grpc::CallbackServerContext* context) const {
    context->AddInitialMetadata(kEpochMetadataKey, std::to_string(engine->InstanceEpoch()));
  }
};

// One Generate call. Lifetime: owned by the reactor (until OnDone) and by
// `self_` until the engine released the request (the engine Request references
// the submitted input, which the EngineStream keeps alive).
class GenerateCall : public std::enable_shared_from_this<GenerateCall> {
 public:
  class Reactor final : public grpc::ServerWriteReactor<pb::GenerateResponse> {
   public:
    explicit Reactor(std::shared_ptr<GenerateCall> call) : call_(std::move(call)) {}
    void OnWriteDone(bool ok) override { call_->OnWriteDone(ok); }
    void OnCancel() override { call_->OnCancel(); }
    void OnDone() override {
      call_->OnDone();
      delete this;
    }

   private:
    std::shared_ptr<GenerateCall> call_;
  };

  GenerateCall(std::shared_ptr<GrpcServer::Impl> impl, grpc::CallbackServerContext* context,
               const pb::GenerateRequest* request)
      : impl_(std::move(impl)), context_(context), request_(*request) {}

  // Runs Pump() on the output pool, or inline once the pool stopped (engine
  // callbacks may outlive the server).
  void SchedulePump() {
    auto self = shared_from_this();
    const bool posted = impl_->output_pool.Post([self]() { self->Pump(); });
    if (!posted) {
      self->Pump();
    }
  }

  grpc::ServerWriteReactor<pb::GenerateResponse>* Begin() {
    auto self = shared_from_this();
    reactor_ = new Reactor(self);
    impl_->AddEpochMetadata(context_);
    if (impl_->draining.load()) return Reject(grpc::StatusCode::UNAVAILABLE, "engine is draining");
    if (request_.request_id().empty()) return Reject(grpc::StatusCode::INVALID_ARGUMENT, "request_id is required");
    if (request_.tokenized().input_ids_size() == 0) {
      return Reject(grpc::StatusCode::INVALID_ARGUMENT, "tokenized.input_ids must not be empty");
    }
    if (impl_->open_requests.fetch_add(1) >= impl_->options.max_open_requests) {
      impl_->open_requests.fetch_sub(1);
      return Reject(grpc::StatusCode::RESOURCE_EXHAUSTED, "max_open_requests reached");
    }
    counted_ = true;

    GenerateSubmission submission;
    submission.request_id = request_.request_id();
    submission.input_ids.assign(request_.tokenized().input_ids().begin(), request_.tokenized().input_ids().end());
    submission.sampling = ParseSampling(request_.sampling_params());
    submission.return_cache_stat = request_.return_cache_stat();
    if (request_.has_data_parallel_rank()) submission.data_parallel_rank = request_.data_parallel_rank();
    for (const auto& [key, value] : context_->client_metadata()) {
      const std::string name(key.data(), key.size());
      if (name == "traceparent" || name == "tracestate" || name.rfind("x-", 0) == 0) {
        submission.context.emplace_back(name, std::string(value.data(), value.size()));
      }
    }
    stream_mode_ = request_.stream();

    // The engine Request keeps this callback; it must never own the call.
    std::weak_ptr<GenerateCall> weak = self;
    auto notify = [weak]() {
      if (auto call = weak.lock()) call->SchedulePump();
    };
    EngineFailureInfo failure;
    {
      // Publish the ID before Submit. Abort and shutdown take mutex_ before
      // touching the stream, so they see the result of admission.
      std::lock_guard<std::mutex> lock(mutex_);
      {
        std::lock_guard<std::mutex> calls_lock(impl_->calls_mutex);
        if (impl_->draining.load()) return Reject(grpc::StatusCode::UNAVAILABLE, "engine is draining");
        if (!impl_->calls.emplace(request_.request_id(), self).second) {
          return Reject(grpc::StatusCode::ALREADY_EXISTS, "request_id is already active");
        }
        registered_ = true;
      }
      if (!impl_->engine->Submit(std::move(submission), notify, &stream_, &failure)) {
        UnregisterLocked();
        return Reject(ToGrpcCode(failure.kind), failure.message);
      }
      self_ = self;
    }
    impl_->accepted.fetch_add(1);
    // Output may already be available.
    SchedulePump();
    return reactor_;
  }

  // Abort RPC / server shutdown.
  void Cancel(grpc::StatusCode code, const std::string& message) {
    const auto keep = shared_from_this();
    Actions actions;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      AbortEngineLocked();
      RequestFinishLocked(grpc::Status(code, message), &actions);
      MaybeReleaseLocked();
    }
    Execute(&actions);
  }

  void Pump() {
    const auto keep = shared_from_this();
    Actions actions;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!stream_) return;
      StreamPoll poll;
      stream_->Poll(&poll);
      released_ = released_ || poll.released;
      if (!finish_requested_) {
        if (poll.failure.has_value()) {
          impl_->failed.fetch_add(1);
          RequestFinishLocked(grpc::Status(ToGrpcCode(poll.failure->kind), poll.failure->message), &actions);
        } else if (!Collect(poll)) {
          impl_->failed.fetch_add(1);
          AbortEngineLocked();
          ClearPendingLocked();
          RequestFinishLocked(grpc::Status(grpc::StatusCode::RESOURCE_EXHAUSTED, "response buffer limit reached"),
                              &actions);
        } else {
          if (completed_) {
            impl_->completed.fetch_add(1);
            RequestFinishLocked(grpc::Status::OK, &actions);
          } else {
            KickWriteLocked(&actions);
          }
        }
      }
      MaybeReleaseLocked();
    }
    Execute(&actions);
  }

  void OnWriteDone(bool ok) {
    const auto keep = shared_from_this();
    Actions actions;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      writing_ = false;
      if (!ok) {
        AbortEngineLocked();
        ClearPendingLocked();
        RequestFinishLocked(grpc::Status(grpc::StatusCode::CANCELLED, "write failed"), &actions);
      } else {
        KickWriteLocked(&actions);
      }
      MaybeReleaseLocked();
    }
    Execute(&actions);
  }

  void OnCancel() {
    const auto keep = shared_from_this();
    impl_->cancelled.fetch_add(1);
    Actions actions;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      AbortEngineLocked();
      ClearPendingLocked();
      RequestFinishLocked(grpc::Status::CANCELLED, &actions);
    }
    Execute(&actions);
  }

  void OnDone() {
    const auto keep = shared_from_this();
    std::lock_guard<std::mutex> lock(mutex_);
    done_ = true;
    if (counted_) {
      impl_->open_requests.fetch_sub(1);
      counted_ = false;
    }
    // Never leave a request running without a consumer.
    AbortEngineLocked();
    MaybeReleaseLocked();
  }

 private:
  // Reactor operations decided under mutex_, issued after it is released:
  // reactions may run inline on the calling thread.
  struct Actions {
    bool start_write = false;
    bool finish = false;
    grpc::Status finish_status;
  };

  // Only valid inside Begin(), before the reactor is handed to gRPC: no reaction
  // can run concurrently yet, so it bypasses mutex_ / ops_mutex_.
  grpc::ServerWriteReactor<pb::GenerateResponse>* Reject(grpc::StatusCode code, const std::string& message) {
    impl_->rejected.fetch_add(1);
    finish_requested_ = finish_decided_ = true;
    reactor_->Finish(grpc::Status(code, message));
    return reactor_;
  }

  void Execute(Actions* actions) {
    // reactor_ stays valid until OnDone, which only follows our Finish; after
    // Finish was decided no further action is ever produced.
    std::lock_guard<std::recursive_mutex> ops(ops_mutex_);
    if (actions->start_write) reactor_->StartWrite(&current_);
    if (actions->finish) reactor_->Finish(actions->finish_status);
  }

  void AbortEngineLocked() {
    if (stream_ && !released_ && !abort_sent_) {
      abort_sent_ = true;
      stream_->Abort();
    }
  }

  void RequestFinishLocked(grpc::Status status, Actions* actions) {
    if (finish_requested_) return;
    finish_requested_ = true;
    finish_status_ = std::move(status);
    KickWriteLocked(actions);
  }

  void KickWriteLocked(Actions* actions) {
    if (writing_ || finish_decided_) return;
    if (!pending_.empty()) {
      current_ = std::move(pending_.front().first);
      pending_bytes_ -= pending_.front().second;
      pending_.pop_front();
      writing_ = true;
      actions->start_write = true;
      impl_->messages.fetch_add(1);
      return;
    }
    if (finish_requested_) {
      finish_decided_ = true;
      actions->finish = true;
      actions->finish_status = finish_status_;
    }
  }

  void ClearPendingLocked() {
    pending_.clear();
    pending_bytes_ = 0;
  }

  bool EnqueueResponse(pb::GenerateResponse response) {
    // Use the configured message limit as the per-call pending budget as well.
    // Charge each delta before coalescing so growing chunks also count toward it.
    const size_t bytes = response.ByteSizeLong() + sizeof(pb::GenerateResponse);
    if (bytes > impl_->options.max_message_bytes - pending_bytes_) return false;
    pending_bytes_ += bytes;
    if (!pending_.empty() && response.has_chunk() && pending_.back().first.has_chunk() &&
        pending_.back().first.chunk().index() == response.chunk().index()) {
      auto& [previous, charge] = pending_.back();
      auto* chunk = previous.mutable_chunk();
      chunk->mutable_token_ids()->MergeFrom(response.chunk().token_ids());
      chunk->set_completion_tokens(response.chunk().completion_tokens());
      chunk->mutable_output_logprobs()->MergeFrom(response.chunk().output_logprobs());
      charge += bytes;
    } else {
      pending_.emplace_back(std::move(response), bytes);
    }
    return true;
  }

  // Converts one poll into queued responses. False means the client fell
  // behind the pending budget or a single batch exceeded that budget.
  bool Collect(const StreamPoll& poll) {
    if (poll.prompt_tokens > 0) prompt_tokens_ = poll.prompt_tokens;
    for (const auto& delta : poll.deltas) {
      if (delta.index >= produced_.size()) {
        produced_.resize(delta.index + 1, 0);
        buffered_ids_.resize(delta.index + 1);
        buffered_logprobs_.resize(delta.index + 1);
      }
      produced_[delta.index] = delta.token_offset + delta.token_ids.size();
      if (stream_mode_) {
        pb::GenerateResponse response;
        auto* chunk = response.mutable_chunk();
        chunk->set_index(delta.index);
        chunk->set_token_offset(delta.token_offset);
        chunk->mutable_token_ids()->Add(delta.token_ids.begin(), delta.token_ids.end());
        chunk->set_prompt_tokens(prompt_tokens_);
        chunk->set_completion_tokens(static_cast<uint32_t>(produced_[delta.index]));
        FillLogprobs(delta.logprobs, chunk->mutable_output_logprobs());
        if (!EnqueueResponse(std::move(response))) return false;
      } else {
        auto& ids = buffered_ids_[delta.index];
        ids.insert(ids.end(), delta.token_ids.begin(), delta.token_ids.end());
        auto& rows = buffered_logprobs_[delta.index];
        rows.insert(rows.end(), delta.logprobs.begin(), delta.logprobs.end());
      }
    }
    if (!poll.finished || completed_) return true;
    completed_ = true;
    for (size_t index = 0; index < poll.finish_reasons.size(); ++index) {
      pb::GenerateResponse response;
      auto* complete = response.mutable_complete();
      complete->set_index(static_cast<uint32_t>(index));
      complete->set_finish_reason(poll.finish_reasons[index]);
      complete->set_prompt_tokens(poll.prompt_tokens);
      complete->set_completion_tokens(index < poll.output_tokens.size() ? poll.output_tokens[index] : 0);
      complete->set_cached_tokens(poll.cached_tokens);
      if (!stream_mode_ && index < buffered_ids_.size()) {
        complete->mutable_output_ids()->Add(buffered_ids_[index].begin(), buffered_ids_[index].end());
        FillLogprobs(buffered_logprobs_[index], complete->mutable_output_logprobs());
      }
      if (!EnqueueResponse(std::move(response))) return false;
    }
    return true;
  }

  void UnregisterLocked() {
    if (!registered_) return;
    std::lock_guard<std::mutex> calls_lock(impl_->calls_mutex);
    impl_->calls.erase(request_.request_id());
    registered_ = false;
  }

  // Callers hold a local shared_ptr to this call, so dropping self_ here never
  // destroys the object while mutex_ is locked.
  void MaybeReleaseLocked() {
    // Cancellation can finish the RPC before the engine releases the ID.
    if (released_ && finish_decided_) UnregisterLocked();
    if (done_ && (released_ || !stream_)) self_.reset();
  }

  std::shared_ptr<GrpcServer::Impl> impl_;
  grpc::CallbackServerContext* context_;
  const pb::GenerateRequest request_;
  Reactor* reactor_ = nullptr;

  std::recursive_mutex ops_mutex_;
  std::mutex mutex_;
  std::unique_ptr<EngineStream> stream_;
  std::shared_ptr<GenerateCall> self_;
  bool stream_mode_ = true;
  bool counted_ = false;
  bool registered_ = false;
  bool writing_ = false;
  bool finish_requested_ = false;
  bool finish_decided_ = false;
  grpc::Status finish_status_;
  bool completed_ = false;
  bool released_ = false;
  bool abort_sent_ = false;
  bool done_ = false;
  uint32_t prompt_tokens_ = 0;
  std::vector<uint64_t> produced_;
  std::vector<std::vector<uint32_t>> buffered_ids_;
  std::vector<std::vector<TokenLogprobs>> buffered_logprobs_;
  std::deque<std::pair<pb::GenerateResponse, size_t>> pending_;
  size_t pending_bytes_ = 0;
  pb::GenerateResponse current_;
};

namespace {

class KsanaEngineService final : public pb::KsanaEngine::CallbackService {
 public:
  explicit KsanaEngineService(GrpcServer::Impl* impl) : impl_(impl) {}

  grpc::ServerWriteReactor<pb::GenerateResponse>* Generate(grpc::CallbackServerContext* context,
                                                          const pb::GenerateRequest* request) override {
    auto call = std::make_shared<GenerateCall>(impl_->shared_from_this(), context, request);
    return call->Begin();
  }

  grpc::ServerUnaryReactor* Abort(grpc::CallbackServerContext* context, const pb::AbortRequest* request,
                                  pb::AbortResponse* response) override {
    for (const auto& id : request->request_ids()) {
      std::shared_ptr<GenerateCall> call;
      {
        std::lock_guard<std::mutex> lock(impl_->calls_mutex);
        auto found = impl_->calls.find(id);
        if (found != impl_->calls.end()) call = found->second.lock();
      }
      if (call) {
        call->Cancel(grpc::StatusCode::CANCELLED, "aborted by request");
        response->add_aborted(id);
      }
    }
    auto* reactor = context->DefaultReactor();
    reactor->Finish(grpc::Status::OK);
    return reactor;
  }

  grpc::ServerUnaryReactor* HealthCheck(grpc::CallbackServerContext* context, const pb::HealthCheckRequest*,
                                        pb::HealthCheckResponse* response) override {
    const std::string state = impl_->engine->ServingState();
    const bool healthy = !impl_->draining.load() && state == "ready";
    response->set_healthy(healthy);
    response->set_message(healthy ? "ok" : state);
    response->set_instance_epoch(impl_->engine->InstanceEpoch());
    impl_->AddEpochMetadata(context);
    auto* reactor = context->DefaultReactor();
    reactor->Finish(grpc::Status::OK);
    return reactor;
  }

  grpc::ServerUnaryReactor* GetServerInfo(grpc::CallbackServerContext* context, const pb::GetServerInfoRequest*,
                                          pb::GetServerInfoResponse* response) override {
    response->set_instance_epoch(impl_->engine->InstanceEpoch());
    response->set_descriptor_json(impl_->engine->DescriptorJson());
    response->set_active_requests(static_cast<uint32_t>(impl_->open_requests.load()));
    response->set_serving_state(impl_->draining.load() ? "draining" : impl_->engine->ServingState());
    impl_->AddEpochMetadata(context);
    auto* reactor = context->DefaultReactor();
    reactor->Finish(grpc::Status::OK);
    return reactor;
  }

 private:
  GrpcServer::Impl* impl_;
};

}  // namespace

GrpcServer::GrpcServer(GrpcServerOptions options, std::shared_ptr<EnginePort> engine)
    : impl_(std::make_shared<Impl>(std::move(options), std::move(engine))) {}

GrpcServer::~GrpcServer() { Stop(); }

bool GrpcServer::Start(std::string* error) {
  if (impl_->server) return true;
  impl_->service = std::make_unique<KsanaEngineService>(impl_.get());
  grpc::ServerBuilder builder;
  const std::string address = impl_->options.host + ":" + std::to_string(impl_->options.port);
  builder.AddListeningPort(address, grpc::InsecureServerCredentials(), &impl_->bound_port);
  builder.RegisterService(impl_->service.get());
  const int max_message = static_cast<int>(std::min<uint64_t>(impl_->options.max_message_bytes, INT32_MAX));
  builder.SetMaxReceiveMessageSize(max_message);
  builder.SetMaxSendMessageSize(max_message);
  builder.AddChannelArgument(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, 1);
  builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS, 5000);
  impl_->server = builder.BuildAndStart();
  if (!impl_->server || impl_->bound_port == 0) {
    *error = "failed to bind " + address;
    impl_->server.reset();
    return false;
  }
  std::string plane_error;
  if (!impl_->engine->SetRequestPlane(impl_->RequestPlaneJson(), &plane_error)) {
    *error = "failed to publish request_plane: " + plane_error;
    impl_->server->Shutdown();
    impl_->server->Wait();
    impl_->server.reset();
    return false;
  }
  impl_->engine->SetServingState("ready");
  return true;
}

void GrpcServer::Stop() {
  if (!impl_->server) return;
  impl_->draining.store(true);
  impl_->engine->SetServingState("draining");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(impl_->options.shutdown_grace_ms);
  while (impl_->open_requests.load() > 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  // Cancel what is left; the engine still runs, so aborts complete.
  std::vector<std::shared_ptr<GenerateCall>> left;
  {
    std::lock_guard<std::mutex> lock(impl_->calls_mutex);
    for (auto& [id, weak] : impl_->calls) {
      if (auto call = weak.lock()) left.push_back(std::move(call));
    }
  }
  for (auto& call : left) call->Cancel(grpc::StatusCode::UNAVAILABLE, "engine is shutting down");
  impl_->server->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(2));
  impl_->server->Wait();
  impl_->server.reset();
  impl_->bound_port = 0;
  std::string plane_error;
  if (!impl_->engine->SetRequestPlane("null", &plane_error)) {
    std::cerr << "gRPC endpoint: failed to clear request_plane: " << plane_error << '\n';
  }
  impl_->output_pool.Stop();
  // Calls still waiting for the engine: poll once more inline so a released
  // request frees its call now; later engine callbacks pump inline (the pool is
  // stopped) and keep Impl alive through the call's shared reference.
  for (auto& call : left) call->Pump();
}

uint16_t GrpcServer::port() const { return static_cast<uint16_t>(impl_->bound_port); }

std::string GrpcServer::RequestPlaneJson() const { return impl_->RequestPlaneJson(); }

GrpcServerCounters GrpcServer::Counters() const {
  GrpcServerCounters counters;
  counters.open_requests = impl_->open_requests.load();
  counters.accepted = impl_->accepted.load();
  counters.rejected = impl_->rejected.load();
  counters.completed = impl_->completed.load();
  counters.failed = impl_->failed.load();
  counters.cancelled = impl_->cancelled.load();
  counters.messages = impl_->messages.load();
  return counters;
}

}  // namespace ksana_llm::grpc_endpoint
