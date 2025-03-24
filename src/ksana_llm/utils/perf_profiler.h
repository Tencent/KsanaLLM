/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once
#include <string>

namespace ksana_llm {

class PerfProfiler {
 public:
  // Disable a default constructor
  PerfProfiler();

  ~PerfProfiler() = default;

  void SetRank(int rank) { rank_ = rank; }

  void PushProfileEvent(const std::string& profile_event_name);

  void PopProfileEvent();

 protected:
  bool enable_profile_event = false;
  int rank_;
};

}  // namespace ksana_llm
