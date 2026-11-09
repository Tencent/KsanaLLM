/* Copyright 2026 Tencent Inc. All rights reserved.

==============================================================================*/

#include "runtime/fast_path_controller.h"

#include "utils/logger.h"
#include "utils/string_utils.h"

namespace ksana_llm {

FastPathController& FastPathController::GetInstance() {
  static FastPathController instance;
  return instance;
}

namespace {

// Set disable_reason 并打日志。返回 false 便于 InitializeAtStartup 链式调用。
inline bool MarkDisabled(std::atomic<bool>& flag, std::string& slot, std::string reason, bool warn = true) {
  flag.store(false, std::memory_order_relaxed);
  slot = std::move(reason);
  if (warn) {
    KLLM_LOG_WARNING << "[FastPath] explicitly enabled but disabled at startup: " << slot;
  } else {
    KLLM_LOG_INFO << "[FastPath] disabled at startup: " << slot;
  }
  return false;
}

}  // namespace

void FastPathController::InitializeAtStartup(const BatchSchedulerConfig& sched_cfg, const RuntimeConfig& runtime_cfg,
                                             const std::string& model_type) {
  // 默认置为禁用，所有 check 通过后再置为启用。
  enabled_at_startup_.store(false, std::memory_order_relaxed);
  disable_reason_.clear();

  // 0. 总开关
  if (!sched_cfg.enable_executor_build_ahead) {
    MarkDisabled(enabled_at_startup_, disable_reason_, "enable_executor_build_ahead=false (default off)", false);
    return;
  }
  if (sched_cfg.pp_multibatch_wb_strategy.enable) {
    MarkDisabled(enabled_at_startup_, disable_reason_,
                 "pp_multibatch_wb_strategy.enable conflicts with executor build-ahead");
    return;
  }

  const bool is_event_driven = sched_cfg.scheduler_type == SchedulerType::EVENT_DRIVEN;

  // The default scheduler builds on its existing async planner. EDS owns an
  // event loop and does not require enable_async.
  if (!is_event_driven && !sched_cfg.enable_async) {
    MarkDisabled(enabled_at_startup_, disable_reason_, "enable_async must be true");
    return;
  }

  if (!is_event_driven && sched_cfg.scheduler_type != SchedulerType::DEFAULT) {
    MarkDisabled(enabled_at_startup_, disable_reason_, "scheduler_type must be DEFAULT or EVENT_DRIVEN");
    return;
  }

  // The event-driven scheduler supports any pipeline stage count. The default
  // scheduler supports executor build-ahead only in a standalone, single-stage pipeline.
  const auto& parallel = runtime_cfg.parallel_basic_config;
  if (is_event_driven && runtime_cfg.max_pp_batch_num < 2) {
    MarkDisabled(enabled_at_startup_, disable_reason_,
                 FormatStr("max_pp_batch_num must be at least 2 for EVENT_DRIVEN build-ahead, got %zu",
                           runtime_cfg.max_pp_batch_num));
    return;
  }
  if (!is_event_driven && runtime_cfg.max_pp_batch_num != 2) {
    MarkDisabled(
        enabled_at_startup_, disable_reason_,
        FormatStr("max_pp_batch_num must be 2 for DEFAULT single-stage build-ahead, got %zu",
                  runtime_cfg.max_pp_batch_num));
    return;
  }

  // 4. 逐项检查尚未支持与 build-ahead 叠加的功能。
  if (sched_cfg.enable_speculative_decoding) {
    MarkDisabled(enabled_at_startup_, disable_reason_, "enable_speculative_decoding must be false");
    return;
  }
  if (sched_cfg.mtp_step_num != 0) {
    MarkDisabled(enabled_at_startup_, disable_reason_,
                 FormatStr("mtp_step_num must be 0, got %zu", sched_cfg.mtp_step_num));
    return;
  }
  if (sched_cfg.ptp_step_num != 0) {
    MarkDisabled(enabled_at_startup_, disable_reason_,
                 FormatStr("ptp_step_num must be 0, got %zu", sched_cfg.ptp_step_num));
    return;
  }
  if (sched_cfg.eagle3_step_num != 0) {
    MarkDisabled(enabled_at_startup_, disable_reason_,
                 FormatStr("eagle3_step_num must be 0, got %zu", sched_cfg.eagle3_step_num));
    return;
  }
  if (sched_cfg.enable_xgrammar) {
    MarkDisabled(enabled_at_startup_, disable_reason_, "enable_xgrammar must be false");
    return;
  }
  // This startup gate excludes graph mode from executor build-ahead.
  if (runtime_cfg.enable_cuda_graph) {
    MarkDisabled(enabled_at_startup_, disable_reason_, "enable_cuda_graph must be false (not validated together)");
    return;
  }
  if (!is_event_driven && sched_cfg.split_fuse_token_num != 0) {
    MarkDisabled(enabled_at_startup_, disable_reason_,
                 FormatStr("split_fuse_token_num must be 0, got %zu", sched_cfg.split_fuse_token_num));
    return;
  }
  if (!is_event_driven && runtime_cfg.enable_prefix_caching) {
    MarkDisabled(enabled_at_startup_, disable_reason_, "enable_prefix_caching must be false");
    return;
  }
  if (runtime_cfg.enable_flexible_caching) {
    MarkDisabled(enabled_at_startup_, disable_reason_, "enable_flexible_caching must be false");
    return;
  }
  if (runtime_cfg.separate_prefill_decode) {
    MarkDisabled(enabled_at_startup_, disable_reason_, "PD separation (separate_prefill_decode) not supported");
    return;
  }

  // 全部 check 通过 → 启用 (模型类型 / MoE / MLA / 多模态 不做启动期限制)
  enabled_at_startup_.store(true, std::memory_order_relaxed);
  disable_reason_.clear();
  KLLM_LOG_INFO << "[FastPath] enabled at startup (model_type=" << model_type
                << ", tp=" << parallel.tensor_parallel_size << ", dp=" << parallel.attn_data_parallel_size
                << ", ep=" << parallel.expert_parallel_size << ", max_pp_batch_num=" << runtime_cfg.max_pp_batch_num
                << ")";
}

void FastPathController::ResetForTesting() {
  enabled_at_startup_.store(false, std::memory_order_relaxed);
  disable_reason_.clear();
}

}  // namespace ksana_llm
