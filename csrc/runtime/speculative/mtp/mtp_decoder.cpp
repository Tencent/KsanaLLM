/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/mtp/mtp_decoder.h"

#include <fmt/format.h>

#include "executor/model_builder.h"
#include "executor/model_executor.h"
#include "executor/model_sampler.h"
#include "models/base/draft_model_interface.h"
#include "models/base/forwarding_context.h"
#include "models/base/model_delegate.h"
#include "runtime/executor_infer_request.h"
#include "runtime/model_input.h"
#include "runtime/model_output.h"
#include "runtime/sampling_output.h"
#include "runtime/schedule_output.h"
#include "runtime/speculative/mtp/mtp_gather_index_builder.h"
#include "runtime/speculative/mtp/mtp_state_guard.h"
#include "utils/logger.h"
#include "utils/waiter.h"

namespace ksana_llm {

namespace {

// write_pos is the first new NextN token. A start past the ledger means the target cache advanced through a chunk
// that never ran NextN.
//
// Deliberately returns nothing: the ledger starts at zero while write_pos is measured against the target cache,
// which already holds the request's prefix tokens, so a "gap" here is a per-request bookkeeping condition and not
// an error. It is reported once per request and resynced; propagating it used to fail the step and, through the
// prefill-fill path, abort the whole serving process. Real gap detection needs the ledger to be seeded at the same
// place write_pos comes from - that is tracked as a follow-up.
void NoteNextnCacheWrite(ExecutorInferRequest& req, size_t write_pos, size_t count) {
  if (count == 0) {
    return;
  }
  size_t& cached = req.spec_state.nextn_cached_token_num;
  if (write_pos > cached) {
    if (!req.spec_state.nextn_ledger_resynced) {
      req.spec_state.nextn_ledger_resynced = true;
      KLLM_LOG_WARNING << fmt::format(
          "NextN ledger resynced: req {} write_pos={} nextn_cached_before={} "
          "(kv_cached={}, prefix_cache_len={}, forwarding_tokens_size={}, is_last_prefill_step={}, count={})",
          req.req_id, write_pos, cached, req.kv_cached_token_num, req.prefix_cache_len,
          req.forwarding_tokens.size(), req.is_last_prefill_step, count);
    }
    cached = write_pos;
  }
  const size_t end = write_pos + count;
  if (end > cached) {
    cached = end;
  }
}

}  // namespace

MtpDecoder::MtpDecoder(DraftModelInterface* draft_model, size_t mtp_step_num, bool serialize_main_mtp,
                       ModelDelegate* model_delegate, std::mutex* infer_req_mutex)
    : draft_model_(draft_model),
      model_delegate_(model_delegate),
      mtp_step_num_(mtp_step_num),
      serialize_main_mtp_(serialize_main_mtp),
      prev_mtp_done_(std::make_shared<Waiter>(0)),
      infer_req_mutex_(infer_req_mutex) {
  // No device call here: the decoder is also constructed on hosts without a device (the CPU-only unit test group),
  // where cudaEventCreateWithFlags aborts with "no CUDA-capable device is detected". The fence is created on first
  // use instead, in FenceH2DUploads, which only runs with a forward context and therefore a device.
  KLLM_LOG_INFO << "MtpDecoder created: mtp_step_num=" << mtp_step_num_
                << ", serialize_main_mtp=" << serialize_main_mtp_;
}

MtpDecoder::~MtpDecoder() {
  Shutdown();
  if (h2d_fence_created_) {
    EventDestroy(h2d_fence_);
    h2d_fence_created_ = false;
  }
}

void MtpDecoder::FenceH2DUploads() {
  auto* fwd_ctx = model_delegate_->GetForwardingContext();
  if (!h2d_fence_created_) {
    EventCreateWithFlags(&h2d_fence_, EVENT_DISABLE_TIMING);
    h2d_fence_created_ = true;
  }
  // The event completes once every kernel enqueued so far has finished, so waiting on it from the
  // H2D stream keeps this step's gather tensor and metadata uploads from landing while the previous
  // step's kernels still read the buffers they overwrite. Device-side only: the host never blocks
  // and the device is never drained.
  EventRecord(h2d_fence_, fwd_ctx->GetContext()->device->GetPrimaryComputeStream());
  StreamWaitEvent(fwd_ctx->GetContext()->device->GetH2DStream(), h2d_fence_);
}

SpecSchedulingInfo MtpDecoder::ComputeSchedulingInfo(size_t step_num) {
  SpecSchedulingInfo info;
  info.extra_kv_tokens = step_num;
  info.extra_token_capacity = step_num - std::min(step_num, static_cast<size_t>(1));
  info.workload_multiplier = step_num;
  return info;
}

SpecSchedulingInfo MtpDecoder::GetSchedulingInfo() const { return ComputeSchedulingInfo(mtp_step_num_); }

Status MtpDecoder::ExecuteForward(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                                  HiddenUnitDeviceBuffer* hidden_unit, std::shared_ptr<ScheduleOutput> schedule_output,
                                  ModelExecutor* model_executor, ModelSampler* model_sampler,
                                  ModelBuilder* model_builder) {
  if (mtp_step_num_ == 0 || reqs.empty()) {
    if (serialize_main_mtp_) prev_mtp_done_->Notify();
    return Status();
  }

  KLLM_LOG_DEBUG << "MTP forward start: " << reqs.size() << " requests, mtp_step_num=" << mtp_step_num_;

  // Lock the mutex shared with ExecutorRuntime::UpdateCachedRequests (Preprocess thread) so that
  // thread cannot mutate forwarding_tokens/kv_cached_token_num/prefix_cache_len/
  // forwarding_tokens_draft_num on these same requests while this function runs. Acquired before
  // MtpStateGuard's construction so that, per C++ reverse-destruction-order, the guard's
  // destructor (which restores those fields) still runs while the lock is held — the entire
  // save/mutate/loop/restore sequence below is one atomic critical section, mirroring upstream's
  // MtpForward which holds the same-purpose mutex across its equivalent sequence.
  std::lock_guard<std::mutex> lock(*infer_req_mutex_);

  // Save state for all requests via RAII guard.
  // The guard restores forwarding_tokens, kv_cached_token_num, prefix_cache_len,
  // and forwarding_tokens_draft_num on scope exit, even if an exception is thrown.
  MtpStateGuard state_guard(reqs);

  // Prepare forwarding_tokens for the MTP loop. MTP sampling mode is now derived per-call from
  // model_output->run_mode (see ModelSampler::BuildSamplingRequest) instead of being persisted
  // on the request, so it no longer needs to be set/reset here.
  for (auto& infer_req : reqs) {
    infer_req->spec_state.draft_tokens.clear();
    infer_req->forwarding_tokens.resize(infer_req->forwarding_tokens.size() -
                                        infer_req->spec_state.forwarding_tokens_draft_num +
                                        infer_req->spec_state.accepted_tokens.size());
    infer_req->forwarding_tokens.insert(infer_req->forwarding_tokens.end(), infer_req->generated_tokens.begin(),
                                        infer_req->generated_tokens.end());
    infer_req->forwarding_tokens.erase(infer_req->forwarding_tokens.begin());
    infer_req->sampling_token_num = kStepGenerateTokenNum;
  }

  Status result_status = Status();
  // MTP forward loop: one step per draft token.
  {
    // Get resources for MTP steps:
    // - CommonModel operations via ModelDelegate (injected at construction)
    // - model weights via ModelExecutor (for embedding/lm_head weights)
    auto base_weight = model_executor->GetModelWeight();
    auto* fwd_ctx = model_delegate_->GetForwardingContext();
    model_delegate_->SetHiddenUnitBufferTensors(hidden_unit);

    for (size_t mtp_step = 0; mtp_step < mtp_step_num_; ++mtp_step) {
      KLLM_LOG_DEBUG << "MTP forward step: " << mtp_step;
      FenceH2DUploads();

      // Build model input for this MTP step. run_mode is set to kNextN so that
      // ModelSampler::Sampling (via model_output->run_mode) applies MTP-specific sampling
      // behavior (skip logprobs/no-repeat-ngram) only for this forward, not for subsequent
      // main-forward sampling calls on the same request.
      std::shared_ptr<NewModelInput> model_input = std::make_shared<NewModelInput>();
      // A failure here used to return straight out of the step loop, skipping the epilogue below (the Notify that
      // releases the serialized main forward and the buffer cleanup). Record it and break instead.
      result_status = model_builder->BuildModelInput(schedule_output, model_input, RunMode::kNextN);
      if (!result_status.OK()) {
        // Keep the logging STATUS_CHECK_RETURN used to do: this Status is discarded by the void adapter, so
        // without this line a failed draft build would only show up as "fewer drafts", with nothing in the log.
        KLLM_LOG_ERROR << fmt::format("MTP step {} BuildModelInput failed: {}", mtp_step,
                                      result_status.GetMessage());
        break;
      }

      // Prepare buffers, build attention meta, and parse model input.
      //
      // 草稿 forward 使用独立的 ModelInput 槽位（kDraftModelInputSlot），与主 forward 各持一份
      // SharedAttentionMeta / AttentionForwardContext；gather builder 仍归主槽所有（主 forward 用它
      // 记录每个请求在本 batch 的起始位置），草稿步只借用。
      //
      // UpdateBeforeForward 内部按 run_mode 分派：kNextN -> ParseFromRequests ->
      // PrepareDraftGatherIndices (BuildGatherIndices)，其它 -> PrepareMainForwardGather。
      // 本循环里 builder 在第 0 步之后就一直挂在草稿槽上，所以必须先摘再调：
      // 否则 parse 内部先 BuildGatherIndices 一次，下面显式那次再算一次。BuildGatherIndices
      // 不幂等（它读记录的起点后立刻把起点覆写成本步末行），第二次会以本步输出行为起点，
      // gather 取错行，草稿接受率静默变差（不会崩）。
      auto* gather_idx_builder =
          fwd_ctx->GetModelInput(ForwardingContext::kMainModelInputSlot)->GetExternalGatherIdxBuilder();
      fwd_ctx->GetModelInput(ForwardingContext::kDraftModelInputSlot)->SetExternalGatherIdxBuilder(nullptr);
      fwd_ctx->UpdateBeforeForward(model_input->reqs, model_input->run_mode,
                                   /*model_input_slot=*/ForwardingContext::kDraftModelInputSlot,
                                   /*gpu_input_already_prepared=*/false);
      auto& draft_input = fwd_ctx->GetModelInput(ForwardingContext::kDraftModelInputSlot);
      draft_input->SetExternalGatherIdxBuilder(gather_idx_builder);
      // Build draft gather indices (replaces the removed is_mtp_step=true path).
      draft_input->PrepareDraftGatherIndices(model_input->reqs);
      // Step 0 computes the indexer seed. Later steps of this same draft loop reuse it.
      // Set after ParseFromRequests, which clears the field.
      draft_input->nextn_index_share_step = static_cast<int>(mtp_step);
      draft_input->nextn_index_share_req_ids.clear();
      draft_input->nextn_index_share_req_ids.reserve(model_input->reqs.size());
      for (const auto& fr : model_input->reqs) {
        draft_input->nextn_index_share_req_ids.push_back(fr.req_id);
      }

      std::vector<std::pair<size_t, size_t>> nextn_writes;
      nextn_writes.reserve(reqs.size());
      for (const auto& infer_req : reqs) {
        const size_t write_pos = infer_req->kv_cached_token_num;
        // Same family as the ledger gap: a per-request bookkeeping condition. Throwing here escaped the postprocess
        // thread (terminate) and also skipped the Notify/buffer cleanup below, so report and keep this request's
        // accounting out of this step instead.
        if (infer_req->forwarding_tokens.size() < write_pos) {
          KLLM_LOG_WARNING << fmt::format(
              "NextN write position is past forwarding_tokens: req {} write_pos={} forwarding_tokens_size={}; "
              "skipping its NextN accounting for this step",
              infer_req->req_id, write_pos, infer_req->forwarding_tokens.size());
          nextn_writes.emplace_back(write_pos, 0);
          continue;
        }
        nextn_writes.emplace_back(write_pos, infer_req->forwarding_tokens.size() - write_pos);
      }

      // Run forward pipeline: Embed → MTP Layer → hidden save → MHC/Norm → hidden save → LmHeadPost.
      // Step 1: Embed the draft token (skip input_refit and initial MHC).
      auto& residual_buffer = model_delegate_->GetHiddenUnitBufferTensors(*fwd_ctx);
      Tensor embedding_weight = base_weight->GetModelWeights("model.embed_tokens.weight");
      if (embedding_weight.location == MemoryLocation::LOCATION_DEVICE) {
        model_delegate_->EmbedTokensUseGpu(embedding_weight, *fwd_ctx, residual_buffer[0]);
      }

      // Step 2: MTP decoder layer via DraftModelInterface.
      fwd_ctx->SetIsForwardingLayers(true);
      draft_model_->ForwardLayer(residual_buffer, *fwd_ctx);
      fwd_ctx->SetIsForwardingLayers(false);
      for (size_t i = 0; i < reqs.size(); ++i) {
        NoteNextnCacheWrite(*reqs[i], nextn_writes[i].first, nextn_writes[i].second);
      }

      // Step 3: Save hidden states for speculative decoding (next MTP step input).
      // Must be called AFTER ForwardLayer (which produces the hidden state) and
      // BEFORE ForwardMhcNormLmHead (which squeezes the MHC dimension).
      STATUS_CHECK_RETURN(model_delegate_->SaveHiddenState(*fwd_ctx, HiddenStateSaveStage::kBeforeHeadFold));

      // Step 4: MTP-specific MHC squeeze + final norm via DraftModelInterface.
      draft_model_->ForwardMhcNormLmHead(residual_buffer, base_weight, *fwd_ctx);

      // Step 4b: Save normed hidden after MHC squeeze+norm for models that
      // save after normalization (return_hidden_states_before_norm=false).
      STATUS_CHECK_RETURN(model_delegate_->SaveHiddenState(*fwd_ctx, HiddenStateSaveStage::kAfterHeadNorm));

      // Step 5: Assemble → LmHead → Cast → logits via CommonModel.
      CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, fwd_ctx->GetForwardingBuffers()->hidden_buffer_0);
      model_delegate_->LmHeadPost(*fwd_ctx, base_weight, model_input->reqs,
                                  /*assemble_already_done=*/false, hidden_buffer_tensors_0);

      // Build model_output for sampling (same fields that ModelExecutor::Forward sets).
      std::shared_ptr<NewModelOutput> model_output = std::make_shared<NewModelOutput>();
      model_output->schedule_output = schedule_output;
      // Mirror ModelExecutor::Forward's run_mode propagation, since this model_output is built
      // manually here rather than going through ModelExecutor::Forward.
      model_output->run_mode = model_input->run_mode;
      model_output->frozen_logits_offsets.reserve(model_input->reqs.size());
      for (const auto& fr : model_input->reqs) {
        model_output->frozen_logits_offsets.push_back(fr.logits_offset);
      }
      model_output->slot_index = model_input->slot_index;

      // Sample the next token.
      std::shared_ptr<SamplingOutput> sampling_output = std::make_shared<SamplingOutput>();
      model_sampler->Sampling(model_output, sampling_output);

      // Collect the generated draft token and update state for the next step.
      for (auto& infer_req : reqs) {
        infer_req->spec_state.draft_tokens.mtp.emplace_back(infer_req->sampling_result_tokens.back());
        if (mtp_step != mtp_step_num_ - 1) {
          infer_req->kv_cached_token_num = infer_req->forwarding_tokens.size();
          infer_req->prefix_cache_len = infer_req->kv_cached_token_num;
          infer_req->forwarding_tokens.emplace_back(infer_req->spec_state.draft_tokens.mtp.back());
          infer_req->sampling_result_tokens.clear();
        }
      }
    }
  }

  // MtpStateGuard destructor restores forwarding_tokens, kv_cached_token_num,
  // prefix_cache_len, and forwarding_tokens_draft_num here.

  // Log MTP results.
  for (const auto& infer_req : reqs) {
    KLLM_LOG_DEBUG << "MTP forward done: req_id=" << infer_req->req_id
                   << ", draft_tokens=" << infer_req->spec_state.draft_tokens.mtp.size()
                   << ", accepted_tokens=" << infer_req->spec_state.accepted_tokens.size();
  }

  // Release the next main Forward() waiting on prev_mtp_done_, then drop the external buffer override. Both must run
  // even when the step loop above broke out on a forward failure: a missed Notify hangs the serialized main forward
  // forever (PP > 1).
  if (serialize_main_mtp_) {
    prev_mtp_done_->Notify();
  }
  CleanupAfterMtpForward(*model_delegate_->GetForwardingContext());

  return result_status;
}

Status MtpDecoder::FillPrefillCache(std::vector<std::shared_ptr<ExecutorInferRequest>>& reqs,
                                    HiddenUnitDeviceBuffer* hidden_unit,
                                    std::shared_ptr<ScheduleOutput> schedule_output, ModelExecutor* model_executor,
                                    ModelBuilder* model_builder) {
  if (reqs.empty()) {
    return Status();
  }
  // Every check below used to be KLLM_CHECK_WITH_INFO, which throws: on this path that escaped the postprocess
  // thread and terminated the process for a per-request data condition. Return a Status and let the orchestration
  // layer degrade it into "this step's prefetch is skipped".
  if (hidden_unit == nullptr || schedule_output == nullptr || model_executor == nullptr || model_builder == nullptr ||
      model_delegate_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "NextN prefill cache fill is missing its forward resources");
  }

  std::lock_guard<std::mutex> lock(*infer_req_mutex_);
  MtpStateGuard state_guard(reqs);

  std::vector<std::pair<size_t, size_t>> nextn_writes;
  nextn_writes.reserve(reqs.size());
  for (auto& infer_req : reqs) {
    if (infer_req->infer_stage != InferStage::kContext || infer_req->is_last_prefill_step) {
      return Status(RET_INVALID_ARGUMENT,
                    fmt::format("NextN prefill cache fill only accepts a split-fuse middle chunk (req {})",
                                infer_req->req_id));
    }
    const size_t write_pos = infer_req->kv_cached_token_num;
    const size_t chunk_end = infer_req->forwarding_tokens.size();
    if (chunk_end <= write_pos) {
      return Status(RET_INVALID_ARGUMENT, fmt::format("NextN prefill cache fill has an empty chunk (req {})",
                                                      infer_req->req_id));
    }
    if (infer_req->input_tokens.size() <= chunk_end) {
      return Status(RET_INVALID_ARGUMENT,
                    fmt::format("NextN prefill cache fill has no next prompt token (req {})", infer_req->req_id));
    }
    // Same rotation as the last-chunk draft: hidden[i] pairs with token[i + 1], and the
    // chunk's tail is the first token of the following chunk.
    infer_req->forwarding_tokens.push_back(infer_req->input_tokens[chunk_end]);
    infer_req->forwarding_tokens.erase(infer_req->forwarding_tokens.begin());
    if (infer_req->forwarding_tokens.size() < write_pos) {
      return Status(RET_INVALID_ARGUMENT,
                    fmt::format("NextN rotation dropped the chunk (req {})", infer_req->req_id));
    }
    nextn_writes.emplace_back(write_pos, infer_req->forwarding_tokens.size() - write_pos);
  }

  auto cache_schedule = std::make_shared<ScheduleOutput>(*schedule_output);
  cache_schedule->executor_running_reqs = reqs;
  FenceH2DUploads();
  std::shared_ptr<NewModelInput> model_input = std::make_shared<NewModelInput>();
  STATUS_CHECK_RETURN(model_builder->BuildModelInput(cache_schedule, model_input, RunMode::kNextN));

  auto* fwd_ctx = model_delegate_->GetForwardingContext();
  model_delegate_->SetHiddenUnitBufferTensors(hidden_unit);
  auto* gather_idx_builder =
      fwd_ctx->GetModelInput(ForwardingContext::kMainModelInputSlot)->GetExternalGatherIdxBuilder();
  if (gather_idx_builder == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "NextN prefill cache fill has no hidden-row builder");
  }
  fwd_ctx->GetModelInput(ForwardingContext::kDraftModelInputSlot)->SetExternalGatherIdxBuilder(nullptr);
  fwd_ctx->UpdateBeforeForward(model_input->reqs, model_input->run_mode,
                               /*model_input_slot=*/ForwardingContext::kDraftModelInputSlot,
                               /*gpu_input_already_prepared=*/false);
  auto& draft_input = fwd_ctx->GetModelInput(ForwardingContext::kDraftModelInputSlot);
  draft_input->SetExternalGatherIdxBuilder(gather_idx_builder);
  draft_input->PrepareDraftGatherIndices(model_input->reqs);

  auto base_weight = model_executor->GetModelWeight();
  auto& residual_buffer = model_delegate_->GetHiddenUnitBufferTensors(*fwd_ctx);
  Tensor embedding_weight = base_weight->GetModelWeights("model.embed_tokens.weight");
  if (embedding_weight.location == MemoryLocation::LOCATION_DEVICE) {
    model_delegate_->EmbedTokensUseGpu(embedding_weight, *fwd_ctx, residual_buffer[0]);
  }
  fwd_ctx->SetIsForwardingLayers(true);
  const Status layer_status = draft_model_->ForwardLayer(residual_buffer, *fwd_ctx);
  fwd_ctx->SetIsForwardingLayers(false);
  draft_input->SetExternalGatherIdxBuilder(nullptr);
  STATUS_CHECK_RETURN(layer_status);

  for (size_t i = 0; i < reqs.size(); ++i) {
    NoteNextnCacheWrite(*reqs[i], nextn_writes[i].first, nextn_writes[i].second);
    KLLM_LOG_INFO << "NextN prefill cache filled: req_id=" << reqs[i]->req_id << ", write_pos=" << nextn_writes[i].first
                  << ", count=" << nextn_writes[i].second
                  << ", nextn_cached=" << reqs[i]->spec_state.nextn_cached_token_num;
  }
  return Status();
}

void MtpDecoder::Shutdown() {
  if (prev_mtp_done_) {
    prev_mtp_done_->Stop();
  }
}

void MtpDecoder::PrepareForMainForward(ForwardingContext& fwd_ctx) {
  auto* fwd_buffers = fwd_ctx.GetForwardingBuffers();
  if (!fwd_buffers) return;

  // Lazy-init the gather index builder.
  if (!gather_idx_builder_) {
    const size_t max_token_num = fwd_buffers->runtime_config.max_step_token_num;
    gather_idx_builder_ =
        std::make_unique<MtpGatherIndexBuilder>(max_token_num, fwd_ctx.GetContext(), fwd_ctx.GetCurrentRank());
  }

  // Inject the gather index builder into ModelInput.
  //
  // 注意线程亲和：这里用 GetModelInput()（= 本线程的 active_slot_）拿实例，依赖
  // PrepareForMainForward 只在 execute 线程（ExecutorRuntime::Forward）调用，且该线程的
  // active_slot_ 停在主槽。草稿 forward 在 postprocess 线程跑、只改自己的 thread_local 槽位，
  // 所以不会串到这里。若将来把 MTP 挪到别的线程或复用同一线程跑草稿，必须改成显式
  // GetModelInput(ForwardingContext::kMainModelInputSlot)。
  if (gather_idx_builder_) {
    fwd_ctx.GetModelInput()->SetExternalGatherIdxBuilder(gather_idx_builder_.get());
    // Drop positions from the previous scheduling step. The builder now updates its map in place per stage
    // (no swap), so a fresh main forward must start from an empty map to avoid stale per-request positions.
    gather_idx_builder_->Clear();
  }
}

void MtpDecoder::CleanupAfterMtpForward(ForwardingContext& fwd_ctx) {
  fwd_ctx.GetModelInput()->SetExternalGatherIdxBuilder(nullptr);
}

}  // namespace ksana_llm
