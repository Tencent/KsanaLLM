/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

namespace ksana_llm {

// called by child process.
void MonitorParent();

// called by parent process.
void MonitorChildren();

} // namespace ksana
