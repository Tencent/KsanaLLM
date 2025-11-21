/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <dirent.h>
#include <gtest/gtest.h>

#include <csignal>
#include <fstream>
#include <thread>

#include "fmt/format.h"
#include "ipc/core/ipc_process_watchdog.h"

using namespace ksana_llm;

class IpcProcessWatchdogTest : public testing::Test {
 protected:
  virtual void SetUp() override {}

  virtual void TearDown() override {}

  std::string GetProcessNameByPid(pid_t pid) {
    std::string cmdline_file = fmt::format("/proc/{}/cmdline", pid);
    std::ifstream cmdline_ifs(cmdline_file.c_str(), std::ios::binary);
    if (!cmdline_ifs) {
      throw std::runtime_error(fmt::format("Open {} error.", cmdline_file.c_str()));
    }

    std::vector<char> buffer((std::istreambuf_iterator<char>(cmdline_ifs)), std::istreambuf_iterator<char>());

    auto end = std::find(buffer.begin(), buffer.end(), '\0');
    if (end == buffer.end()) {
      cmdline_ifs.close();
      throw std::runtime_error("Invalid cmdline format");
    }

    cmdline_ifs.close();
    return std::string(buffer.begin(), end);
  }

  size_t GetProcessCountByName(const std::string &process_name) {
    DIR *dir;
    if (!(dir = opendir("/proc"))) {
      throw std::runtime_error("open /proc error.");
    }

    size_t count = 0;
    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
      if (entry->d_type == DT_DIR && isdigit(entry->d_name[0])) {
        pid_t pid = atoi(entry->d_name);
        if (GetProcessNameByPid(pid) == process_name) {
          ++count;
        }
      }
    }
    closedir(dir);
    return count;
  }
};

TEST_F(IpcProcessWatchdogTest, TestParentDead) {
  pid_t pid = fork();
  if (pid == 0) {
    for (size_t i = 0; i < 2; ++i) {
      pid = fork();
      if (pid == 0) {
        MonitorParent();
        std::this_thread::sleep_for(std::chrono::milliseconds(5000));
      }
    }

    MonitorChildren();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    _exit(0);
  }

  signal(SIGCHLD, SIG_IGN);
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  std::string process_name = GetProcessNameByPid(getpid());
  EXPECT_EQ(GetProcessCountByName(process_name), 1);
}

TEST_F(IpcProcessWatchdogTest, TestChildDead) {
  pid_t pid = fork();
  if (pid == 0) {
    for (size_t i = 0; i < 2; ++i) {
      pid = fork();
      if (pid == 0) {
        MonitorParent();
        if (i == 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(500));
          _exit(0);
        } else {
          std::this_thread::sleep_for(std::chrono::milliseconds(5000));
        }
      }
    }

    MonitorChildren();
    std::this_thread::sleep_for(std::chrono::milliseconds(5000));
  }

  signal(SIGCHLD, SIG_IGN);
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  std::string process_name = GetProcessNameByPid(getpid());
  EXPECT_EQ(GetProcessCountByName(process_name), 1);
}
