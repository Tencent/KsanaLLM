/* Copyright 2026 Tencent Inc.  All rights reserved.

RequestCheck: dumps every Request entering the engine as one canonical JSON line,
so requests that arrive through different front ends (the Python HTTP endpoint
building a KsanaPythonInput, the gRPC endpoint plugin) can be diffed field by
field (tools/request_check/diff_requests.py).

Disabled unless the environment variable kRequestCheckFileEnv
(KLLM_REQUEST_CHECK_FILE) names an output file (JSON Lines, appended). Meant for
offline consistency checks, not for always-on production use: every record holds
the full input token list. The record excludes per-request volatile
state (ids, timestamps, waiters, output buffers); req_ctx is dumped separately.
==============================================================================*/
#pragma once

#include <string>

namespace ksana_llm {

class Request;

// req_ctx key naming the front end that built the request ("grpc"); requests
// without it are recorded as "python".
inline constexpr const char* kRequestSourceKey = "x-ksana-request-source";

// req_ctx key pairing the same logical request sent through both front ends
// (HTTP header / gRPC metadata `x-request-check-id`); recorded as "check_id".
inline constexpr const char* kRequestCheckIdKey = "x-request-check-id";

// Environment variable naming the RequestCheck output file.
inline constexpr const char* kRequestCheckFileEnv = "KLLM_REQUEST_CHECK_FILE";

// Static utility; not instantiable.
class RequestCheck {
 public:
  RequestCheck() = delete;

  // Canonical JSON of the request (no trailing newline).
  static std::string Serialize(const Request& request);

  // Appends to a private, owner-only file. The path is copied at the first
  // Record() call; set it before the first request, including in tests.
  // Thread-safe; a no-op when no path was set.
  static void Record(const Request& request);
};

}  // namespace ksana_llm
