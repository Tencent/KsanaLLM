/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <vector>
#include "utils/status.h"

namespace ksana_llm {

// called by child process.
void MonitorParent();

// called by parent process.
void MonitorChildren();

// Restore the parent's SIGCHLD disposition after the service has drained,
// before intentionally terminating and joining executor children.
Status StopMonitoringChildren();

// only specific pids is monitored.
void SetMonitoredChildPids(const std::vector<int64_t>& pids);

// Keep the engine alive while expected profiler children flush and exit.
void IgnoreChildExitWatchdog();

}  // namespace ksana_llm
