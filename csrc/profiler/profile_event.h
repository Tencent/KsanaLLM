/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>

namespace ksana_llm {

class ProfileEvent {
 public:
  explicit ProfileEvent(const std::string& profile_event_name, int rank = 0) { PushEvent(profile_event_name, rank); }
  ~ProfileEvent() { PopEvent(); }

  // Long-lived ModelPerf stat range used as the nsys CUDA capture boundary.
  // Start/Stop must be called on the same executor thread.
  static void StartModelPerfCapture(int rank = 0);
  static void StopModelPerfCapture();

  // Returns the cached runtime switch so callers can avoid building dynamic
  // event names on the hot path when profiling is disabled.
  static bool IsEnabled();

 private:
  static void PushEvent(const std::string& profile_event_name, int rank = 0);
  static void PopEvent();
};

#define PROFILE_EVENT_SCOPE(var_name, event_str, ...) \
  ksana_llm::ProfileEvent __profile_event__##var_name((event_str), ##__VA_ARGS__)

extern size_t g_profile_layer_forwarding_round;

}  // namespace ksana_llm
