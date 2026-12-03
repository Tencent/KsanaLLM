/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <vector>
#include "utils/status.h"

namespace ksana_llm {

// called by child process.
void MonitorParent();

// called by parent process; installs SIGCHLD and zombie/dead worker polling.
void MonitorChildren();

// Restore the parent's SIGCHLD disposition after the service has drained,
// before intentionally terminating and joining executor children.
Status StopMonitoringChildren();

// only specific pids is monitored.
void SetMonitoredChildPids(const std::vector<int64_t>& pids);

// Keep the engine alive while expected profiler children flush and exit.
void IgnoreChildExitWatchdog();

// Return true when parent child-monitoring is active and not ignored.
bool IsChildrenMonitoringActive();

// Return true if the given child pid has exited, disappeared, or entered zombie/dead state.
// 只做查询，不回收子进程（内部 waitpid 带 WNOWAIT），调用方仍可用 waitpid 取真实退出码。
bool IsChildProcessDeadOrZombie(int64_t pid, char* state_out = nullptr);

// 查询第 rank 个受控 worker（SetMonitoredChildPids 的下标）是否真的失联。
// rank < 0 表示广播：任一受控 worker 失联即返回 true。返回 false 表示未知或仍存活。
bool IsMonitoredWorkerLost(int rank, char* state_out = nullptr);

}  // namespace ksana_llm
