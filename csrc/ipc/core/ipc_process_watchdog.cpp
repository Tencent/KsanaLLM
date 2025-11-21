/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/core/ipc_process_watchdog.h"

#include <signal.h>
#include <sys/prctl.h>
#include <unistd.h>

#include "utils/logger.h"

namespace ksana_llm {

void TerminationHandler(int signum) {
  KLLM_LOG_ERROR << fmt::format("Process {} terminated by sigal {} ({}).", getpid(), signum, strsignal(signum));

  // Force exit now, change to graceful exiting in the future.
  _exit(128 + signum);
}

void SetupSignalHandler(int signum, void (*handler)(int)) {
  struct sigaction sa, old_sa;

  memset(&sa, 0, sizeof(sa));
  sa.sa_handler = handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = SA_RESTART;

  // Mask some signal.
  sigaddset(&sa.sa_mask, SIGQUIT);
  sigaddset(&sa.sa_mask, SIGHUP);

  if (sigaction(signum, &sa, &old_sa) < 0) {
    KLLM_LOG_ERROR << "SetupSignalHandler error, sigaction failed.";
    _exit(EXIT_FAILURE);
  }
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

  SetupSignalHandler(SIGTERM, TerminationHandler);
}

void MonitorChildren() {
  // Receive SIGCHLD if any child process exited.
  SetupSignalHandler(SIGCHLD, TerminationHandler);
}

}  // namespace ksana_llm
