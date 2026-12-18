/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "models/base/base_model.h"
#include "runtime/forward_request.h"
#include "runtime/profile_metrics.h"
#include "runtime/schedule_output.h"
#include "utils/status.h"

namespace ksana_llm {

class SamplingOutput;

class NewModelOutput {
 public:
  // Whether this forward is an MTP (NextN) step. Propagated from NewModelInput by
  // ModelExecutor::Forward. Used by ModelSampler::Sampling to decide whether the sampling
  // request belongs to the main forward (RunMode::kMain) or a speculative/MTP forward.
  RunMode run_mode = RunMode::kMain;

  // Frozen with this forward result; the model may already be executing its next step.
  DataType logits_dtype = TYPE_FP32;

  // The schedule output.
  std::shared_ptr<ScheduleOutput> schedule_output;

  // Forward status consumed by postprocess before sampling the batch.
  Status execution_status;
  bool cache_put_submitted = false;

  // hidden buffer for MTP, only used in sampling node
  HiddenUnitDeviceBuffer* hidden_unit = nullptr;

  // 与对应 NewModelInput::slot_index 同义, 由 ModelExecutor::Forward 复制过来。
  // HandlePostprocess 调用 Sampler::Sampling(slot) 时透传, 保证 sampling 落到正确的 device buffer slot。
  // slow path 恒为 0。
  size_t slot_index = 0;

  bool prompt_score_pipeline_batch = false;
  bool prompt_score_output_ready = false;
  size_t prompt_score_host_slot = 0;
  std::function<void()> prompt_score_output_ready_callback;

  // 本步有采样输出的 (req_id, last_offset) 配对 tensor 的 device 指针 + 请求数。
  // ModelExecutor::Forward 完成后从 ModelInstance::GetCurBatchPairs(slot) 固化；sampling 后调 WriteRing 写入 ring，
  // 供下一步 ReplaceLastTokenKernel 按 req_id 命中。慢路径保持 nullptr/0，WriteRing 自检 no-op。
  const int64_t* cur_pairs_dev = nullptr;
  int B_cur = 0;

  // BuildModelInput 时 ReorderInferRequests 写入的 logits_offset 快照，与 model_input->reqs 顺序一一对应。
  // ExecutorInferRequest 在 req cache 中跨 schedule 共享，后续 schedule 会覆写 req->logits_offset；
  // build-ahead 下本步 Sampling 可能晚于下一步 Preprocess，若直接读 req 字段会错位。
  // Forward 时从 model_input->reqs 固化到此，Sampling 只读此快照。
  std::vector<size_t> frozen_logits_offsets;
  // Stage classification belongs to this forward, not the next update of the live request.
  std::vector<int64_t> frozen_middle_prefill_req_ids;

  // build-ahead 下 Preprocess(N+1) 会覆写共享 ExecutorInferRequest；Sampling(N)
  // 必须读取本步 ForwardRequest 快照。Forward 完成后直接从 NewModelInput 移入。
  std::vector<ForwardRequest> frozen_forward_reqs;

  // build-ahead 的 device sampling 已由 Execute 发起，postprocess 只等待并完成 host 写回。
  std::shared_ptr<SamplingOutput> sampling_output;
  // Per-request probability buffers sized during sampling launch and populated
  // from the shared host D2H buffer during sampling finalization.
  std::vector<std::vector<float>> sampling_probs_output;

  // 性能指标（仅 schedule_output->enable_profile_metrics=true 时填充）。
  // ModelExecutor::Forward 按 RunMode 写入 profile_metrics.forward_metrics 中对应子项。
  ProfileMetrics profile_metrics;

  // step 级 ProfileMetrics 聚合区指针；非空时 forward 写入该对象而非 profile_metrics。
  // 由 schedule_output->step_metrics 透传，或由调用方直接设置。
  ProfileMetrics* step_metrics = nullptr;
  // pd_v2 layer-event-tracker epoch id for this batch. Set by HandleExecute
  // via PdV2LayerEventTracker::BeginBatch before Forward; consumed by
  // HandlePostprocess to call ResetState(epoch_id) on the matching slot.
  // 0 = pd_v2 not active in this process (BeginBatch was a no-op).
  uint64_t pd_v2_epoch_id = 0;
};

}  // namespace ksana_llm
