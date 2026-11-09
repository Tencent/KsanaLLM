/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "models/common/common_model.h"

#ifdef ENABLE_KUNLUN

#include <cuda_runtime.h>

#include <algorithm>

#include "device/common_device.h"
#include "device/device_context.h"
#include "layers/input_refit_layer.h"
#include "runtime/fast_path_controller.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

struct XpuGraphCaptureScope {
  ForwardingContext& ctx;
  explicit XpuGraphCaptureScope(ForwardingContext& c) : ctx(c) { ctx.SetGraphCapturing(true); }
  ~XpuGraphCaptureScope() { ctx.SetGraphCapturing(false); }
  XpuGraphCaptureScope(const XpuGraphCaptureScope&) = delete;
  XpuGraphCaptureScope& operator=(const XpuGraphCaptureScope&) = delete;
};

// Re-arm, before every replay, the cross-stream waits eager records and capture cannot contain.
// KUNLUN DMA is not ordered against the kernel queue, so an un-waited H2D pack can land after the
// graph's embed/attention kernels already read the buffer.
void WaitGraphPrepareEvents(ForwardingContext& forwarding_context) {
  auto compute_stream = forwarding_context.GetContext()->device->GetPrimaryComputeStream();
  auto model_input = forwarding_context.GetModelInput();
  // ParseFromRequests records this event after the per-step paged attention/kpool H2D metadata.
  // Order consumers on compute without a per-layer wait or host synchronization.
  StreamWaitEvent(compute_stream, model_input->graph_meta_h2d_event);
  if (model_input->h2d_atb_wait_h2d_stream_) {
    StreamWaitEvent(compute_stream, model_input->h2d_atb_event);
  }
  if (model_input->input_ids_wait_h2d_stream_) {
    StreamWaitEvent(compute_stream, model_input->input_ids_event);
  }
  if (model_input->rotary_embedding_wait_h2d_stream_) {
    StreamWaitEvent(compute_stream, model_input->rotary_embedding_event);
  }
}

}  // namespace

Status CommonModel::DecodeForwardWithGraph(std::shared_ptr<ksana_llm::BaseWeight>& base_weight,
                                          std::vector<ForwardRequest>& forward_reqs, const RunMode run_mode) {
  // Capture after warmup. TP=1: embed+layers+lm_head. TP>1: layers only (AllGather not graph-safe).
  ForwardingContext& forwarding_context = *forwarding_context_;
  const int cur_bs = static_cast<int>(forwarding_context.GetModelInput()->batch_size);
  const bool full_forward = forwarding_context.GetModelCommunicator() == nullptr && run_mode == RunMode::kMain;
  // run_mode must be kMain and model_input_slot must be 0 here — see the XpuGraphExecKey comment in
  // common_model.h for why both are guaranteed by schedule_config_parser's graph x speculative/
  // build-ahead guards rather than re-checked per call.
  const XpuGraphExecKey graph_key = cur_bs;
  const bool bs_wanted = std::find(cuda_graph_bs_.begin(), cuda_graph_bs_.end(), cur_bs) != cuda_graph_bs_.end() &&
                         graph_disabled_keys_.count(graph_key) == 0;

  auto run_embed = [&]() -> Status {
    if (!context_->global->IsDistributedWorker() ||
        (run_mode != RunMode::kMain && context_->global->IsSamplingNode())) {
      STATUS_CHECK_RETURN(LookupEmbedding(forwarding_context, base_weight, forward_reqs, run_mode));
    }
    return Status();
  };
  auto run_layers = [&]() -> Status {
    forwarding_context.SetIsForwardingLayers(true);
    STATUS_CHECK_RETURN(LayerForward(forwarding_context, run_mode));
    forwarding_context.SetIsForwardingLayers(false);
    return Status();
  };
  auto run_lmhead = [&]() -> Status {
    if (context_->global->IsSamplingNode()) {
      STATUS_CHECK_RETURN(LmHead(forwarding_context, base_weight, forward_reqs, run_mode));
    }
    return Status();
  };
  auto run_eager = [&]() -> Status {
    // Warmup and unsupported graph buckets still consume the per-step H2D
    // metas; the ATB compute-stream shortcut alone does not order that copy.
    WaitGraphPrepareEvents(forwarding_context);
    STATUS_CHECK_RETURN(run_embed());
    STATUS_CHECK_RETURN(run_layers());
    STATUS_CHECK_RETURN(run_lmhead());
    return Status();
  };
  auto run_graph_body = [&]() -> Status {
    if (full_forward) {
      STATUS_CHECK_RETURN(run_embed());
    }
    STATUS_CHECK_RETURN(run_layers());
    if (full_forward) {
      STATUS_CHECK_RETURN(run_lmhead());
    }
    return Status();
  };
  auto run_after_failed_layers_capture = [&]() -> Status {
    // Embed already ran before BeginCapture on the layers-only path.
    STATUS_CHECK_RETURN(run_layers());
    STATUS_CHECK_RETURN(run_lmhead());
    return Status();
  };
  auto finish_full_graph = [&]() {
    // Sampler is on the same compute stream; do not host-sync here.
    // full_forward implies run_mode == kMain; the parameter is passed explicitly for clarity.
    forwarding_context.UpdateAfterForward(forward_reqs, run_mode);
    input_refit_layer_->Clear();
  };
  auto fallback_stream_failure = [&]() -> Status {
    graph_replay_disabled_ = true;
    return full_forward ? run_eager() : run_after_failed_layers_capture();
  };
  auto launch_replay = [&](cudaGraphExec_t exec, cudaStream_t xpu_stream) -> Status {
    forwarding_context.GetModelInput()->UploadDecodeRotaryPos(forward_reqs);
    WaitGraphPrepareEvents(forwarding_context);
    // The launcher returns a real status: a failed replay must reach the caller
    // instead of being reported as a successful graph step.
    const cudaError_t launch_err = cudaGraphLaunch(exec, xpu_stream);
    if (launch_err != cudaSuccess) {
      return Status(RET_RUNTIME_FAILED,
                    fmt::format("[XPU Graph] cudaGraphLaunch failed: {}", cudaGetErrorString(launch_err)));
    }
    return Status();
  };

  // XpuGraphExecKey is keyed on batch_size alone (see common_model.h), which is only sound while
  // run_mode is always kMain and ModelInput slot is always 0. Both are config-level invariants;
  // re-check them here so a regression degrades to eager instead of replaying a wrong-shaped graph.
  // IsEnabledAtStartup() is redundant belt-and-suspenders: FastPathController::Init already disables
  // build-ahead when graph is on, so it is always false here (kept for a future Init reordering).
  if (run_mode != RunMode::kMain || FastPathController::GetInstance().IsEnabledAtStartup()) {
    return run_eager();
  }

  if (!bs_wanted) {
    return run_eager();
  }

  cudaStream_t xpu_stream =
      static_cast<cudaStream_t>(forwarding_context.GetContext()->device->GetPrimaryComputeStream().Get());

  auto exec_it = decode_graph_execs_.find(graph_key);
  if (exec_it != decode_graph_execs_.end()) {
    if (!full_forward) {
      STATUS_CHECK_RETURN(run_embed());
    }
    STATUS_CHECK_RETURN(launch_replay(static_cast<cudaGraphExec_t>(exec_it->second), xpu_stream));
    if (!full_forward) {
      STATUS_CHECK_RETURN(run_lmhead());
    } else {
      finish_full_graph();
    }
    return Status();
  }

  int& warmup = warmup_counts_[graph_key];
  if (warmup < kXpuGraphWarmupSteps) {
    warmup++;
    KLLM_LOG_DEBUG << "[XPU Graph] bs=" << cur_bs << " full_forward=" << full_forward << " warmup " << warmup << "/"
                   << kXpuGraphWarmupSteps;
    return run_eager();
  }

  KLLM_LOG_INFO << "[XPU Graph] capturing decode graph for bs=" << cur_bs
                << (full_forward ? " body=embed+layers+lm_head (xsglang-aligned)"
                                 : " body=layers-only (TP comm outside graph)");

  if (!full_forward) {
    STATUS_CHECK_RETURN(run_embed());
  }

  forwarding_context.GetModelInput()->UploadDecodeRotaryPos(forward_reqs);
  // The first capture must read the same completed H2D metas as subsequent
  // replays; synchronizing compute alone does not drain the H2D stream.
  StreamWaitEvent(forwarding_context.GetContext()->device->GetPrimaryComputeStream(),
                  forwarding_context.GetModelInput()->graph_meta_h2d_event);
  StreamSynchronize(forwarding_context.GetContext()->device->GetPrimaryComputeStream());

  cudaGraph_t graph = nullptr;
  cudaError_t err = cudaSuccess;
  Status body_status;
  bool capture_begin_failed = false;
  {
    XpuGraphCaptureScope capture_scope(forwarding_context);
    err = cudaStreamBeginCapture(xpu_stream, cudaStreamCaptureModeRelaxed);
    if (err != cudaSuccess) {
      KLLM_LOG_WARNING << "[XPU Graph] cudaStreamBeginCapture failed for bs=" << cur_bs << " ("
                       << cudaGetErrorString(err) << "), disabling graph permanently.";
      capture_begin_failed = true;
    } else {
      body_status = run_graph_body();
      err = cudaStreamEndCapture(xpu_stream, &graph);
    }
  }
  if (capture_begin_failed) {
    return fallback_stream_failure();
  }

  if (!body_status.OK()) {
    KLLM_LOG_WARNING << "[XPU Graph] graph body failed during capture for bs=" << cur_bs << ": "
                     << body_status.GetMessage() << ", disabling graph permanently.";
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
    }
    return fallback_stream_failure();
  }

  if (err != cudaSuccess || graph == nullptr) {
    KLLM_LOG_WARNING << "[XPU Graph] cudaStreamEndCapture failed for bs=" << cur_bs << " ("
                     << cudaGetErrorString(err) << "), disabling graph permanently.";
    return fallback_stream_failure();
  }

  cudaGraphExec_t exec = nullptr;
  err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
  cudaGraphDestroy(graph);

  if (err != cudaSuccess || exec == nullptr) {
    KLLM_LOG_WARNING << "[XPU Graph] cudaGraphInstantiate failed for bs=" << cur_bs << " (" << cudaGetErrorString(err)
                     << "), disabling graph for this execution identity only.";
    graph_disabled_keys_.insert(graph_key);
    return full_forward ? run_eager() : run_after_failed_layers_capture();
  }

  decode_graph_execs_[graph_key] = static_cast<void*>(exec);
  KLLM_LOG_INFO << "[XPU Graph] captured bs=" << cur_bs << ", total_captured=" << decode_graph_execs_.size()
                << "/" << cuda_graph_bs_.size() << ", launching first replay";
  STATUS_CHECK_RETURN(launch_replay(exec, xpu_stream));
  if (!full_forward) {
    STATUS_CHECK_RETURN(run_lmhead());
  } else {
    finish_full_graph();
  }
  return Status();
}

}  // namespace ksana_llm

#endif  // ENABLE_KUNLUN
