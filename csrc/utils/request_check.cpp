/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "utils/request_check.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "utils/logger.h"
#include "utils/request.h"

namespace ksana_llm {

namespace {

const std::string& CheckFile() {
  static const std::string path = [] {
    const char* value = std::getenv(kRequestCheckFileEnv);
    return value != nullptr ? std::string(value) : std::string();
  }();
  return path;
}

std::FILE* OpenPrivateLog(const std::string& path) {
  const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
  if (fd < 0) return nullptr;
  struct stat st {};
  if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == geteuid() && (st.st_mode & 0077) == 0) {
    if (auto* file = fdopen(fd, "a")) return file;
  }
  close(fd);
  return nullptr;
}

std::string ContextField(const Request& request, const char* key, const char* fallback) {
  if (request.req_ctx) {
    const auto it = request.req_ctx->find(key);
    if (it != request.req_ctx->end()) return it->second;
  }
  return fallback;
}

// Standard FNV-1a 64 over raw bytes: a compact content fingerprint for large payloads.
constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;

uint64_t Fnv1a(const void* data, size_t size, uint64_t hash = kFnv1a64OffsetBasis) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < size; ++i) {
    hash ^= bytes[i];
    hash *= kFnv1a64Prime;
  }
  return hash;
}

std::string Hex(uint64_t value) {
  static const char kDigits[] = "0123456789abcdef";
  std::string out(16, '0');
  for (int i = 15; i >= 0; --i, value >>= 4) out[i] = kDigits[value & 0xf];
  return out;
}

nlohmann::json SamplingJson(const SamplingConfig& s) {
  return {{"topk", s.topk},
          {"num_beams", s.num_beams},
          {"num_return_sequences", s.num_return_sequences},
          {"topp", s.topp},
          {"temperature", s.temperature},
          {"repetition_penalty", s.repetition_penalty},
          {"length_penalty", s.length_penalty},
          {"stop_token_ids", s.stop_token_ids},
          {"ignore_eos", s.ignore_eos},
          {"max_new_tokens", s.max_new_tokens},
          {"logprobs_num", s.logprobs_num},
          {"no_repeat_ngram_size", s.no_repeat_ngram_size},
          {"encoder_no_repeat_ngram_size", s.encoder_no_repeat_ngram_size},
          {"decoder_no_repeat_ngram_size", s.decoder_no_repeat_ngram_size},
          {"stop_strings", s.stop_strings},
          {"json_schema", s.json_schema},
          {"regex", s.regex},
          {"grammar", s.grammar},
          {"structural_tag", s.structural_tag},
          {"enable_structured_output", s.enable_structured_output},
          {"enable_thinking", s.enable_thinking},
          {"ptp_token_num", s.ptp_token_num}};
}

nlohmann::json TensorJson(const Tensor& tensor) {
  nlohmann::json out = {{"shape", tensor.shape}, {"dtype", static_cast<int>(tensor.dtype)}};
  if (tensor.location == MemoryLocation::LOCATION_HOST && tensor.GetTotalBytes() > 0) {
    out["fnv1a"] = Hex(Fnv1a(tensor.GetPtr<void>(), tensor.GetTotalBytes()));
  }
  return out;
}

nlohmann::json RefitJson(const EmbeddingSlice& refit) {
  nlohmann::json embeddings = nlohmann::json::array();
  for (const auto& row : refit.embeddings) {
    embeddings.push_back({{"size", row.size()}, {"fnv1a", Hex(Fnv1a(row.data(), row.size() * sizeof(float)))}});
  }
  nlohmann::json tensors = nlohmann::json::array();
  for (const auto& tensor : refit.embedding_tensors) tensors.push_back(TensorJson(tensor));
  nlohmann::json additional = nlohmann::json::array();
  for (const auto& tensor : refit.additional_tensors) additional.push_back(TensorJson(tensor));
  return {{"pos", refit.pos},
          {"embedding_dtype", refit.embedding_dtype},
          {"embeddings", std::move(embeddings)},
          {"embedding_tensors", std::move(tensors)},
          {"additional_tensors", std::move(additional)},
          {"python_objects", refit.embedding_pyobjects.size() + refit.additional_pyobjects.size()}};
}

nlohmann::json TargetsJson(const std::unordered_map<std::string, TargetDescribe>& targets) {
  std::map<std::string, nlohmann::json> sorted;
  for (const auto& [name, target] : targets) {
    sorted[name] = {{"cutoff_layer", target.cutoff_layer},
                    {"token_id", target.token_id},
                    {"slice_pos", target.slice_pos},
                    {"token_reduce_mode", static_cast<int>(target.token_reduce_mode)},
                    {"input_top_logprobs_num", target.input_top_logprobs_num}};
  }
  return sorted;
}

}  // namespace

std::string RequestCheck::Serialize(const Request& request) {
  std::map<std::string, std::string> ctx;
  if (request.req_ctx) {
    ctx.insert(request.req_ctx->begin(), request.req_ctx->end());
  }
  const auto& tokens = request.input_tokens;
  nlohmann::json out = {
      {"source", ContextField(request, kRequestSourceKey, "python")},
      {"check_id", ContextField(request, kRequestCheckIdKey, "")},
      {"input_tokens_len", tokens.size()},
      {"input_tokens_fnv1a", Hex(Fnv1a(tokens.data(), tokens.size() * sizeof(tokens[0])))},
      {"request",
       {{"model_name", request.model_name},
        {"input_tokens", tokens},
        {"internal_warmup", static_cast<int>(request.internal_warmup)},
        {"logits_custom_length", request.logits_custom_length},
        {"input_top_logprobs_num", request.input_top_logprobs_num},
        {"return_cache_stat", request.return_cache_stat},
        {"clear_prefix_cache", request.clear_prefix_cache},
        {"sampling_config", SamplingJson(request.sampling_config)},
        {"has_stop_strings", request.has_stop_strings},
        {"structured_generator_config",
         {{"constraint_type", static_cast<int>(request.structured_generator_config.constraint_type)},
          {"constraint_spec", request.structured_generator_config.constraint_spec}}},
        {"draft_tokens", request.draft_tokens},
        {"kv_comm_group_key", request.kv_comm_group_key},
        {"is_pd_v2_prefill", request.is_pd_v2_prefill},
        {"output_group_size", request.output_group.size()},
        {"input_refit_embedding", RefitJson(request.input_refit_embedding)},
        {"request_target", TargetsJson(request.request_target)}}},
      {"req_ctx", ctx}};
  return out.dump();
}

void RequestCheck::Record(const Request& request) {
  const auto& path = CheckFile();
  if (path.empty()) return;
  std::string line;
  try {
    line = Serialize(request);
  } catch (const std::exception& error) {
    line = nlohmann::json({{"error", error.what()},
                           {"source", ContextField(request, kRequestSourceKey, "python")},
                           {"check_id", ContextField(request, kRequestCheckIdKey, "")}})
               .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  }
  line.push_back('\n');
  // One append stream for the process; a failed open is reported once and
  // retried on the next record.
  static std::mutex mutex;
  static std::unique_ptr<std::FILE, decltype(&std::fclose)> file(nullptr, &std::fclose);
  static bool open_failure_logged = false;
  std::lock_guard<std::mutex> lock(mutex);
  if (!file) {
    file.reset(OpenPrivateLog(path));
    if (!file) {
      if (!open_failure_logged) {
        KLLM_LOG_WARNING << "RequestCheck: cannot append to " << path << " as a private, owner-only regular file";
        open_failure_logged = true;
      }
      return;
    }
  }
  if (std::fwrite(line.data(), 1, line.size(), file.get()) != line.size() || std::fflush(file.get()) != 0) {
    KLLM_LOG_WARNING << "RequestCheck: write to " << path << " failed; reopening";
    file.reset();
  }
}

}  // namespace ksana_llm
