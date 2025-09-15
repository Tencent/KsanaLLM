/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/ipc_func_utils.h"

namespace ksana_llm {

void SetIpcContext(std::shared_ptr<IpcContext> context, int func_id, bool is_async, bool is_oneway) {
  context->func_id = func_id;

  // Force async if in oneway mode.
  context->is_async = is_oneway ? true : is_async;
  context->is_oneway = is_oneway;
}

std::shared_ptr<IpcContext> CreateBroadcastContext(int func_id, bool is_async, bool is_oneway) {
  std::shared_ptr<IpcContext> context = std::make_shared<IpcContext>();
  SetIpcContext(context, func_id, is_async, is_oneway);

  context->call_direct = IpcDirect::IPC_ENGINE_TO_EXECUTOR;
  context->from_rank = 0;
  context->to_rank = -1;

  return context;
}

std::shared_ptr<IpcContext> CreateEngine2ExecutorContext(int func_id, int executor_id, bool is_async, bool is_oneway) {
  std::shared_ptr<IpcContext> context = std::make_shared<IpcContext>();
  SetIpcContext(context, func_id, is_async, is_oneway);

  context->call_direct = IpcDirect::IPC_ENGINE_TO_EXECUTOR;
  context->from_rank = 0;
  context->to_rank = executor_id;

  return context;
}

std::shared_ptr<IpcContext> CreateExecutor2EngineContext(int func_id, int executor_id, bool is_async, bool is_oneway) {
  std::shared_ptr<IpcContext> context = std::make_shared<IpcContext>();
  SetIpcContext(context, func_id, is_async, is_oneway);

  context->call_direct = IpcDirect::IPC_EXECUTOR_TO_ENGINE;
  context->from_rank = executor_id;
  context->to_rank = 0;

  return context;
}

}  // namespace ksana_llm
