/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "endpoints/grpc/ksana_engine_port.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "endpoints/local/local_endpoint.h"
#include "endpoints/rpc/rpc_endpoint_host.h"
#include "utils/request.h"
#include "utils/request_check.h"
#include "utils/status.h"

namespace ksana_llm::grpc_endpoint {

namespace {

EngineFailureInfo Failure(FailureKind kind, std::string message) {
  EngineFailureInfo failure;
  failure.kind = kind;
  failure.message = std::move(message);
  return failure;
}

EngineFailureInfo FailureFromStatus(const Status& status) {
  FailureKind kind = FailureKind::kInternal;
  switch (status.GetCode()) {
    case RET_INVALID_ARGUMENT:
    case RET_NO_PREDICT_TARGET:
    case RET_INPUT_LENGTH_EXCEEDED:
    case RET_MODEL_NOT_FOUND:
      kind = FailureKind::kInvalidArgument;
      break;
    case RET_EXCEED_CAPACITY:
    case RET_PREDICTOR_DISCARD:
    case RET_OUT_OF_DEVICE_MEMORY:
    case RET_OUT_OF_HOST_MEMORY:
      kind = FailureKind::kResourceExhausted;
      break;
    case RET_SERVICE_TERMINATED:
      kind = FailureKind::kUnavailable;
      break;
    case RET_REQUEST_TIMEOUT:
      kind = FailureKind::kDeadlineExceeded;
      break;
    case RET_REQUEST_TERMINATED:
      kind = FailureKind::kCancelled;
      break;
    default:
      break;
  }
  return Failure(kind, "Engine error: ret: " + std::to_string(static_cast<int>(status.GetCode())) +
                           ", err: " + status.GetMessage());
}

// Raw engine finish reasons -> stop | length | eos.
std::string FinishReasonName(const std::string& reason) {
  std::string lower(reason);
  std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
  if (lower == "length" || lower == "eos") return lower;
  return "stop";
}

TokenLogprobs ConvertLogprobs(const std::vector<std::pair<int, float>>& row) {
  TokenLogprobs out;
  out.token_ids.reserve(row.size());
  out.values.reserve(row.size());
  for (const auto& [token, logprob] : row) {
    if (token < 0 || std::isnan(logprob) || logprob == std::numeric_limits<float>::infinity()) continue;
    out.token_ids.push_back(static_cast<uint32_t>(token));
    out.values.push_back(std::max(logprob, std::numeric_limits<float>::lowest()));
  }
  return out;
}

class KsanaEngineStream final : public EngineStream {
 public:
  KsanaEngineStream(std::shared_ptr<KsanaPythonInput> input, std::shared_ptr<Request> request,
                    std::shared_ptr<std::atomic<bool>> abort_released)
      : input_(std::move(input)), request_(std::move(request)), abort_released_(std::move(abort_released)) {
    return_logprobs_ = request_->sampling_config.logprobs_num > 0;
    emitted_.assign(request_->output_group.size(), 0);
  }

  void Poll(StreamPoll* poll) override {
    // Re-arm the step notification before reading so no step is lost.
    if (request_->step_waiter) request_->step_waiter->Reset(1);
    const bool abort_released = abort_released_->load();
    std::lock_guard<std::mutex> lock(request_->output_mutex);
    bool all_finished = !request_->finisheds.empty();
    for (bool finished : request_->finisheds) all_finished = all_finished && finished;
    poll->released = all_finished || abort_released;
    if (all_finished && !request_->finish_status.OK()) {
      poll->failure = FailureFromStatus(request_->finish_status);
      return;
    }
    if (failed_) return;
    const size_t prompt = request_->input_tokens.size();
    for (size_t choice = 0; choice < request_->output_group.size() && choice < emitted_.size(); ++choice) {
      const auto& tokens = std::get<0>(request_->output_group[choice]);
      const uint64_t total = tokens.size() > prompt ? tokens.size() - prompt : 0;
      uint64_t position = emitted_[choice];
      if (total < position) {
        failed_ = true;
        poll->failure = Failure(FailureKind::kInternal, "stream token cursor regressed");
        return;
      }
      if (total == position) continue;
      const auto& rows = std::get<1>(request_->output_group[choice]);
      ChoiceDelta delta;
      delta.index = static_cast<uint32_t>(choice);
      delta.token_offset = position;
      delta.token_ids.reserve(total - position);
      for (uint64_t i = position; i < total; ++i) {
        const int token = tokens[prompt + i];
        if (token < 0) {
          failed_ = true;
          poll->failure = Failure(FailureKind::kInternal, "engine returned a negative token id");
          return;
        }
        delta.token_ids.push_back(static_cast<uint32_t>(token));
        if (return_logprobs_) {
          delta.logprobs.push_back(i < rows.size() ? ConvertLogprobs(rows[i]) : TokenLogprobs{});
        }
      }
      poll->deltas.push_back(std::move(delta));
      emitted_[choice] = total;
    }
    poll->prompt_tokens = static_cast<uint32_t>(prompt);
    // cache_stat / prefix hits are written by the scheduler without a lock during
    // prefill planning; read them only once every choice has finished.
    if (!all_finished) return;
    poll->finished = true;
    poll->cached_tokens = static_cast<uint32_t>(std::max(0, request_->prefix_cache_hit_tokens));
    poll->output_tokens.assign(emitted_.begin(), emitted_.end());
    poll->finish_reasons.clear();
    for (size_t choice = 0; choice < emitted_.size(); ++choice) {
      poll->finish_reasons.push_back(choice < request_->finish_reasons.size()
                                         ? FinishReasonName(request_->finish_reasons[choice])
                                         : std::string("stop"));
    }
  }

  void Abort() override { request_->aborted = true; }

 private:
  // Request references fields of the input, so the input must outlive it.
  std::shared_ptr<KsanaPythonInput> input_;
  std::shared_ptr<Request> request_;
  std::shared_ptr<std::atomic<bool>> abort_released_;
  bool return_logprobs_ = false;
  bool failed_ = false;
  std::vector<uint32_t> emitted_;
};

class KsanaEnginePort final : public EnginePort {
 public:
  explicit KsanaEnginePort(std::shared_ptr<LocalEndpoint> local_endpoint) : local_(std::move(local_endpoint)) {}

  uint64_t InstanceEpoch() const override {
    const auto rpc_host = host();
    return rpc_host ? rpc_host->InstanceEpoch() : 0;
  }
  std::string DescriptorJson() const override {
    const auto rpc_host = host();
    return rpc_host ? rpc_host->DescriptorJson() : "{}";
  }
  std::string ServingState() const override {
    const auto rpc_host = host();
    return rpc_host ? rpc_host->ServingState() : "draining";
  }
  bool SetRequestPlane(const std::string& json, std::string* error) override {
    const auto rpc_host = host();
    if (!rpc_host) {
      if (error != nullptr) *error = "RPC endpoint host is not available";
      return false;
    }
    const Status status = rpc_host->SetRequestPlane(json);
    if (!status.OK() && error != nullptr) *error = status.GetMessage();
    return status.OK();
  }
  void SetServingState(const std::string& state) override {
    if (const auto rpc_host = host()) rpc_host->SetServingState(state);
  }

  bool Submit(GenerateSubmission&& submission, std::function<void()> notify, std::unique_ptr<EngineStream>* stream,
              EngineFailureInfo* failure) override {
    if (submission.input_ids.empty()) {
      *failure = Failure(FailureKind::kInvalidArgument, "tokenized.input_ids must not be empty");
      return false;
    }
    auto input = std::make_shared<KsanaPythonInput>();
    input->input_tokens.resize(submission.input_ids.size());
    for (size_t i = 0; i < submission.input_ids.size(); ++i) {
      if (submission.input_ids[i] > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        *failure = Failure(FailureKind::kInvalidArgument, "token id exceeds the engine integer range");
        return false;
      }
      input->input_tokens[i] = static_cast<int>(submission.input_ids[i]);
    }
    if (submission.sampling.n > 1) {
      // One choice per request (the Python OpenAI endpoint caps n at num_beams = 1 as well).
      *failure = Failure(FailureKind::kInvalidArgument, "sampling_params.n > 1 is not supported");
      return false;
    }
    MapSamplingParams(submission.sampling, &input->sampling_config);
    // Same validation the sampler applies (topk range, one structured constraint).
    const Status verify = input->sampling_config.VerifyArgs();
    if (!verify.OK()) {
      *failure = FailureFromStatus(verify);
      return false;
    }
    // cached_tokens is reported from Request::prefix_cache_hit_tokens, which the
    // engine always fills; the per-range cache_stat vector (return_cache_stat) is
    // not used by this endpoint, so keep it off exactly like the Python OpenAI path.
    input->return_cache_stat = false;

    auto req_ctx = std::make_shared<std::unordered_map<std::string, std::string>>();
    for (const auto& [key, value] : submission.context) (*req_ctx)[key] = value;
    (*req_ctx)["request-id"] = std::to_string(NextGrpcRequestId());
    (*req_ctx)["attempt-id"] = submission.request_id;
    (*req_ctx)[kRequestSourceKey] = "grpc";

    auto abort_released = std::make_shared<std::atomic<bool>>(false);
    auto on_abort_done = [abort_released, notify]() {
      abort_released->store(true);
      notify();
    };
    std::shared_ptr<Request> request;
    const Status status = local_->SubmitStreamingAsync(input, req_ctx, notify, std::move(on_abort_done), &request);
    if (!status.OK() || request == nullptr) {
      *failure = FailureFromStatus(status.OK() ? Status(RET_RUNTIME_FAILED, "no request") : status);
      return false;
    }
    *stream = std::make_unique<KsanaEngineStream>(std::move(input), std::move(request), std::move(abort_released));
    return true;
  }

 private:
  std::shared_ptr<RpcEndpointHost> host() const { return local_->GetRpcEndpointHost(); }

  std::shared_ptr<LocalEndpoint> local_;
};

}  // namespace

namespace {
// request_converter.RequestConverterConfig.default_temperature of the Python OpenAI endpoint.
constexpr float kDefaultTemperature = 0.7f;
}  // namespace

void MapSamplingParams(const SamplingParams& in, SamplingConfig* out) {
  // Python OpenAI endpoint (request_converter._build_sampling_config +
  // KsanaLLMEngine._build_python_input): `value or default` for top_k / top_p /
  // repetition_penalty, beam search off, n capped to num_beams (= 1).
  out->num_beams = 1;
  out->num_return_sequences = 1;
  out->topk = in.top_k == 0 ? 1 : static_cast<int>(std::min<uint32_t>(in.top_k, std::numeric_limits<int>::max()));
  out->topp = in.top_p == 0.0f ? 1.0f : in.top_p;
  out->temperature = in.temperature.value_or(kDefaultTemperature);
  out->repetition_penalty = in.repetition_penalty == 0.0f ? 1.0f : in.repetition_penalty;
  out->length_penalty = 1.0f;
  out->no_repeat_ngram_size = 0;
  out->encoder_no_repeat_ngram_size = 0;
  out->decoder_no_repeat_ngram_size = 0;
  out->ptp_token_num = -1;
  // Unset max_tokens: -1 = no per-request limit (RequestFinishChecker only applies
  // max_new_tokens > 0); generation is still bounded by the model's max sequence length.
  out->max_new_tokens = in.max_tokens.has_value()
                            ? static_cast<int>(std::min<uint32_t>(*in.max_tokens, std::numeric_limits<int>::max()))
                            : -1;
  out->logprobs_num = in.logprobs.has_value() ? std::max(0, *in.logprobs) : 0;
  out->stop_token_ids.assign(in.stop_token_ids.begin(), in.stop_token_ids.end());
  out->stop_strings = in.stop;
  out->ignore_eos = in.ignore_eos;
  out->json_schema = in.json_schema;
  out->regex = in.regex;
  out->grammar = in.grammar;
  out->structural_tag = in.structural_tag;
  out->enable_structured_output =
      !in.json_schema.empty() || !in.regex.empty() || !in.grammar.empty() || !in.structural_tag.empty();
  out->enable_thinking = !in.grammar_from_first_token;
  // Greedy (Python _check_do_sample_params: do_sample false or topk == 1); v2 has
  // no do_sample, temperature == 0 is the standard greedy spelling.
  if (out->topk == 1 || (in.temperature.has_value() && *in.temperature == 0.0f)) {
    out->topk = 1;
    out->topp = 1.0f;
    out->temperature = 1.0f;
  }
}

int64_t NextGrpcRequestId() {
  static_assert(kGrpcRequestIdBit + 1 < 64, "the sign bit must stay clear");
  static_assert(kGrpcRequestIdBit > IdGenerator::kSubIdBits, "the choice-index bits must stay clear");
  static std::atomic<uint64_t> counter{0};
  constexpr uint64_t kBase = 1ULL << kGrpcRequestIdBit;
  constexpr uint64_t kCounterMask = (1ULL << (kGrpcRequestIdBit - IdGenerator::kSubIdBits)) - 1;
  const uint64_t value = (counter.fetch_add(1, std::memory_order_relaxed) + 1) & kCounterMask;
  return static_cast<int64_t>(kBase | (value << IdGenerator::kSubIdBits));
}

std::shared_ptr<EnginePort> MakeKsanaEnginePort(std::shared_ptr<LocalEndpoint> local_endpoint) {
  return std::make_shared<KsanaEnginePort>(std::move(local_endpoint));
}

}  // namespace ksana_llm::grpc_endpoint
