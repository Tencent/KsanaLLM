/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <unordered_map>

#include "runtime/model_instance.h"
#include "runtime/schedule_output.h"
#include "utils/status.h"
#include "utils/waiter.h"

namespace ksana_llm {

class NewModelInput {
 public:
  // Defaults to kMain. Eagle3DraftDecoder passes kNextN into BuildModelInput so
  // reorder is skipped; MtpDecoder still overrides this to kNextN after BuildModelInput.
  RunMode run_mode = RunMode::kMain;
  // Only decoder replay split-fuse needs a stable middle-chunk stage snapshot.
  bool needs_middle_prefill_snapshot = false;

  // The schedule output.
  std::shared_ptr<ScheduleOutput> schedule_output;

  Status preparation_status;

  std::vector<ForwardRequest> reqs;

  // ModelInput device buffer 槽位编号（慢路径恒为 0；build-ahead 从可用的 0/1 slot 中取得）。
  // ForwardingContext 按 slot_index 选用对应 ModelInput 实例，避免相邻 step 的 device tensor 竞争；
  // slot 之间物理隔离，不复用 device buffer。
  size_t slot_index = 0;

  // 上一步 sampling 写入的 (req_id, token) 配对 ring slot 起始指针（含 count 头部）。
  // 单 stage 流水线从上一 slot 注入；多 stage 流水线的 Host handoff 写入当前 slot。
  // CommonModel::Forward 见 prev_ring_dev != nullptr 即 launch ReplaceLastTokenKernel（按 req_id 命中回填
  // placeholder）。 新 req / 首步 ring count==0 时 kernel 自动 no-op。慢路径恒为 nullptr；生命周期由 Sampler 管理。
  const int64_t* prev_ring_dev = nullptr;

  // true 表示 ParseFromRequests 已在 Preprocess 线程完成 (双 H2D stream 流水线); Execute 仅做 metadata 更新。
  bool gpu_input_ready = false;

  // PP recv stays host-blocked until this ModelInput reaches Execute and the
  // preceding local step has published its ready state.
  std::shared_ptr<Waiter> hidden_recv_waiter = nullptr;
};

}  // namespace ksana_llm
