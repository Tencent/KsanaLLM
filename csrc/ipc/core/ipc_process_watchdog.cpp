/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/core/ipc_process_watchdog.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#include "utils/logger.h"

namespace ksana_llm {

constexpr int64_t kWatchdogPollIntervalMs = 1000;

// 信号处理器只读这份原子槽位（定长、无重分配），避免与写侧 vector 赋值竞争。
constexpr size_t kMaxMonitoredChildren = 64;
static std::atomic<int64_t> s_children_pids[kMaxMonitoredChildren];
static std::atomic<size_t> s_children_pid_count{0};
static volatile sig_atomic_t s_ignore_child_exit = 0;
static struct sigaction s_previous_sigchld_action;
static std::atomic<bool> s_monitoring_children{false};

static std::mutex s_watchdog_mutex;
static std::condition_variable s_watchdog_cv;
static std::vector<int64_t> s_monitored_pids_snapshot;
static std::thread s_watchdog_thread;
static bool s_watchdog_stop = false;

// 信号安全：仅读定长原子槽位。未注册任何 PID 时返回 true（保持原有"未注册前一律视为已注册"语义）。
static bool IsMonitoredChildPidSignalSafe(int64_t pid) {
  const size_t n = std::min(s_children_pid_count.load(std::memory_order_acquire), kMaxMonitoredChildren);
  if (n == 0) {
    return true;
  }
  for (size_t i = 0; i < n; ++i) {
    if (s_children_pids[i].load(std::memory_order_acquire) == pid) {
      return true;
    }
  }
  return false;
}

// 进程正常退出时回收巡检线程，避免静态 std::thread 析构时仍 joinable 触发 std::terminate。
static void JoinWatchdogThreadAtExit() {
  {
    std::lock_guard<std::mutex> lock(s_watchdog_mutex);
    s_watchdog_stop = true;
  }
  s_watchdog_cv.notify_all();
  if (s_watchdog_thread.joinable()) {
    s_watchdog_thread.join();
  }
}

// 轮询已注册子进程，捕获卡在内核退出路径（Z 态未发 SIGCHLD）或已消失的子进程并退出服务。
static void ChildWatchdogLoop() {
  while (true) {
    std::vector<int64_t> pids;
    {
      std::unique_lock<std::mutex> lock(s_watchdog_mutex);
      s_watchdog_cv.wait_for(lock, std::chrono::milliseconds(kWatchdogPollIntervalMs),
                             []() { return s_watchdog_stop || s_ignore_child_exit != 0; });
      if (s_watchdog_stop || s_ignore_child_exit != 0) {
        break;
      }
      pids = s_monitored_pids_snapshot;
    }

    for (int64_t pid : pids) {
      char state = '?';
      if (IsChildProcessDeadOrZombie(pid, &state)) {
        std::lock_guard<std::mutex> lock(s_watchdog_mutex);
        if (s_watchdog_stop || s_ignore_child_exit != 0) {
          return;
        }
        KLLM_LOG_ERROR << "Monitored worker child process " << pid << " is dead or zombie (state=" << state
                       << "), exiting service.";
        _exit(EXIT_FAILURE);
      }
    }
  }
}

// 调用方须持有 s_watchdog_mutex；仅在启用了子进程监控且有受控 PID 时启动后台线程。
static void EnsureWatchdogThreadStartedLocked() {
  if (!s_monitoring_children.load() || s_ignore_child_exit != 0 || s_monitored_pids_snapshot.empty() ||
      s_watchdog_thread.joinable()) {
    return;
  }
  static bool s_atexit_registered = false;
  if (!s_atexit_registered) {
    s_atexit_registered = true;
    std::atexit(JoinWatchdogThreadAtExit);
  }
  s_watchdog_stop = false;
  s_watchdog_thread = std::thread(ChildWatchdogLoop);
}

void SignalHandlerWhenParentExit(int signum, siginfo_t* info, void* context) {
  pid_t parent_pid = info->si_pid;
  KLLM_LOG_ERROR << fmt::format("Process {} terminated by parent process {} with sigal {} ({}).", getpid(), parent_pid,
                                signum, strsignal(signum));

  // Force exit now, change to graceful exiting in the future.
  _exit(128 + signum);
}

void SignalHandlerWhenChildExit(int signum, siginfo_t* info, void* context) {
  pid_t child_pid = info->si_pid;
  if (s_ignore_child_exit) {
    return;
  }
  // 未注册任何受控 PID 时视为已注册；否则只对受控 PID 退出做出响应。
  if (IsMonitoredChildPidSignalSafe(child_pid)) {
    KLLM_LOG_ERROR << fmt::format("Process {} terminated by child process {} with sigal {} ({}).", getpid(), child_pid,
                                  signum, strsignal(signum));

    // Force exit now, change to graceful exiting in the future.
    _exit(128 + signum);
  } else {
    int status;
    while (waitpid(-1, &status, WNOHANG) > 0) {
    }
  }
}

void SetupSignalHandler(int signum, void (*handler)(int, siginfo_t*, void*), struct sigaction* previous = nullptr) {
  struct sigaction sa;

  memset(&sa, 0, sizeof(sa));
  sa.sa_sigaction = handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = SA_RESTART | SA_SIGINFO;

  // Mask some signal.
  sigaddset(&sa.sa_mask, SIGQUIT);
  sigaddset(&sa.sa_mask, SIGHUP);

  if (sigaction(signum, &sa, previous) < 0) {
    KLLM_LOG_ERROR << "SetupSignalHandler error, sigaction failed.";
    _exit(EXIT_FAILURE);
  }
}

// 同步更新信号处理器与后台巡检线程的 PID 列表，并按需启动巡检线程。
void SetMonitoredChildPids(const std::vector<int64_t>& pids) {
  // 先清空计数再写槽位，最后 release 发布计数，保证信号处理器不会读到半个 vector。
  s_children_pid_count.store(0, std::memory_order_release);
  const size_t n = std::min(pids.size(), kMaxMonitoredChildren);
  for (size_t i = 0; i < n; ++i) {
    s_children_pids[i].store(pids[i], std::memory_order_relaxed);
  }
  s_children_pid_count.store(n, std::memory_order_release);

  std::lock_guard<std::mutex> lock(s_watchdog_mutex);
  s_monitored_pids_snapshot = pids;
  EnsureWatchdogThreadStartedLocked();
}

// 标记忽略子进程退出并唤醒后台巡检线程及时退出。
void IgnoreChildExitWatchdog() {
  {
    std::lock_guard<std::mutex> lock(s_watchdog_mutex);
    s_ignore_child_exit = 1;
  }
  s_watchdog_cv.notify_all();
}

// 仅在已开启子进程监控且未忽略退出时返回 true。
bool IsChildrenMonitoringActive() { return s_monitoring_children.load() && s_ignore_child_exit == 0; }

// 先读 /proc/<pid>/stat 以保留 Z 态信息，再回退 waitpid/kill 判定进程是否消失。
bool IsChildProcessDeadOrZombie(int64_t pid, char* state_out) {
  if (pid <= 0) {
    return false;
  }

  const std::string stat_path = "/proc/" + std::to_string(pid) + "/stat";
  const int fd = open(stat_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd >= 0) {
    char buf[512];
    const ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n > 0) {
      buf[n] = '\0';
      const char* rparen = strrchr(buf, ')');
      if (rparen != nullptr && rparen[1] == ' ' && rparen[2] != '\0') {
        const char state = rparen[2];
        if (state_out != nullptr) {
          *state_out = state;
        }
        if (state == 'Z' || state == 'X' || state == 'x') {
          return true;
        }
        return false;
      }
    }
  }

  int status = 0;
  // WNOWAIT：只查询不回收，避免调用方（supervisor / 测试 / SIGCHLD 处理器）失去真实退出码。
  if (waitpid(static_cast<pid_t>(pid), &status, WNOHANG | WNOWAIT) > 0) {
    if (state_out != nullptr) {
      *state_out = 'X';
    }
    return true;
  }

  if (kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH) {
    if (state_out != nullptr) {
      *state_out = 'X';
    }
    return true;
  }
  return false;
}

// 按 rank 查询受控 worker 是否真的失联（只查询，不回收）。
bool IsMonitoredWorkerLost(int rank, char* state_out) {
  std::vector<int64_t> pids;
  {
    std::lock_guard<std::mutex> lock(s_watchdog_mutex);
    pids = s_monitored_pids_snapshot;
  }
  if (pids.empty()) {
    return false;
  }

  if (rank < 0) {
    for (int64_t pid : pids) {
      char state = '?';
      if (IsChildProcessDeadOrZombie(pid, &state)) {
        if (state_out != nullptr) {
          *state_out = state;
        }
        return true;
      }
    }
    return false;
  }

  if (static_cast<size_t>(rank) >= pids.size()) {
    return false;
  }
  return IsChildProcessDeadOrZombie(pids[rank], state_out);
}

void MonitorParent() {
  // Receive SIGTERM if parent exited.
  if (prctl(PR_SET_PDEATHSIG, SIGTERM) == -1) {
    KLLM_LOG_ERROR << "MonitorParent error, prctl failed.";
    _exit(EXIT_FAILURE);
  }

  // If parent already exited.
  if (getppid() == 1) {
    _exit(EXIT_FAILURE);
  }

  SetupSignalHandler(SIGTERM, SignalHandlerWhenParentExit);
}

// 注册 SIGCHLD 处理并按需拉起僵尸/失联巡检线程。
void MonitorChildren() {
  if (s_monitoring_children.load()) {
    return;
  }
  // Receive SIGCHLD if any child process exited.
  SetupSignalHandler(SIGCHLD, SignalHandlerWhenChildExit, &s_previous_sigchld_action);
  s_monitoring_children.store(true);
  std::lock_guard<std::mutex> lock(s_watchdog_mutex);
  EnsureWatchdogThreadStartedLocked();
}

// 停止并回收后台巡检线程，恢复原 SIGCHLD 处理函数后再清空受控 PID 列表。
Status StopMonitoringChildren() {
  {
    std::lock_guard<std::mutex> lock(s_watchdog_mutex);
    s_watchdog_stop = true;
    s_monitored_pids_snapshot.clear();
  }
  s_watchdog_cv.notify_all();
  if (s_watchdog_thread.joinable()) {
    s_watchdog_thread.join();
  }

  if (!s_monitoring_children.load()) {
    s_children_pid_count.store(0, std::memory_order_release);
    return Status();
  }
  if (sigaction(SIGCHLD, &s_previous_sigchld_action, nullptr) < 0) {
    KLLM_LOG_ERROR << "StopMonitoringChildren error, sigaction failed.";
    return Status(RET_RUNTIME_FAILED, "Failed to restore SIGCHLD handler.");
  }
  s_monitoring_children.store(false);
  s_children_pid_count.store(0, std::memory_order_release);
  return Status();
}

}  // namespace ksana_llm
