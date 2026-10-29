/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

// 预算标定工具的入口（原 main 的实体，便于单测直接驱动参数解析等纯逻辑）。
// 返回值即进程退出码：0 成功，1 运行失败，2 参数错误。
int RunBudgetCalib(int argc, char** argv);
