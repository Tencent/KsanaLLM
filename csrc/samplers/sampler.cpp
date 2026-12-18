/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#ifdef ENABLE_CUDA
#  include <curand_kernel.h>
#  include <nccl.h>

#  include "3rdparty/LLM_kernels/csrc/kernels/nvidia/gather/gather.h"
#  include "3rdparty/LLM_kernels/csrc/kernels/nvidia/samplers/copy_elements.cuh"
#  include "3rdparty/LLM_kernels/csrc/kernels/nvidia/samplers/decoding_common.h"
#  include "3rdparty/LLM_kernels/csrc/kernels/nvidia/samplers/repetition_penalty.h"
#  include "device/nvidia/nccl_utils.h"
#  include "kernels/nvidia/kernel_wrapper.h"
#  include "layers/nvidia/replace_last_token.h"
#elif defined(ENABLE_KUNLUN)
#  include <xpu/refactor/xpukernel_aten.h>

#  include "device/kunlun/bkcl_utils.h"
#  include "device/kunlun/kunlun_device_context_impl.h"
#  include "kernels/index_select_1d.h"
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#elif defined(ENABLE_DCU)
#  include "device/hygon/rccl_utils.h"
#  include "kernels/hygon/kernel_wrapper.h"
#endif

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

#include "configure/environment.h"
#include "device/common_device.h"
#include "device/device_context.h"
#include "device/device_utils.h"
#include "profiler/profile_event.h"
#include "runtime/fast_path_controller.h"
#include "runtime/prompt_score.h"
#include "samplers/sampler.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {

static size_t kCudaMemAlignmentSize = alignof(std::max_align_t);
static constexpr float kBitsPerInt = 32.0f;  // Number of bits in an integer for bitmask calculations

#ifdef ENABLE_DCU
// DEBUG ONLY (spec-vs-nospec numerics). KLLM_DEBUG_LOGITS_DUMP=<file> appends one JSONL line per sampled
// logits row: the absolute position the row predicts, the token fed at the row, and the row's top-5 logits.
static void DebugDumpLogitsTopK(const std::vector<SamplingRequest>& sampling_reqs, bool bf16_logits, size_t row_stride,
                                Stream& stream) {
  static FILE* file = [] {
    const char* path = std::getenv("KLLM_DEBUG_LOGITS_DUMP");
    return path != nullptr ? std::fopen(path, "a") : nullptr;
  }();
  if (file == nullptr) return;
  constexpr size_t kTopK = 5;
  const size_t elem_bytes = bf16_logits ? sizeof(uint16_t) : sizeof(float);
  std::vector<char> host_row(row_stride * elem_bytes);
  std::vector<float> row(row_stride);
  std::vector<int> idx(row_stride);
  StreamSynchronize(stream);
  for (const auto& req : sampling_reqs) {
    const size_t fwd_size = req.forwarding_tokens != nullptr ? req.forwarding_tokens->size() : 0;
    for (size_t j = 0; j < req.sampling_token_num; ++j) {
      const char* src =
          reinterpret_cast<const char*>(req.logits_buf) + (req.logits_offset + j) * row_stride * elem_bytes;
      MemcpyAsync(host_row.data(), src, host_row.size(), MEMCPY_DEVICE_TO_HOST, stream);
      StreamSynchronize(stream);
      for (size_t v = 0; v < row_stride; ++v) {
        float x;
        if (bf16_logits) {
          const uint32_t bits = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(host_row.data())[v]) << 16;
          std::memcpy(&x, &bits, sizeof(float));
        } else {
          x = reinterpret_cast<const float*>(host_row.data())[v];
        }
        row[v] = std::isnan(x) ? -INFINITY : x;
      }
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + kTopK, idx.end(),
                        [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
      const size_t fed_pos = fwd_size + j - req.sampling_token_num;
      const int fed = fwd_size >= req.sampling_token_num ? (*req.forwarding_tokens)[fed_pos] : -1;
      std::fprintf(file, "{\"req\":%" PRId64 ",\"pos\":%zu,\"fed\":%d,\"rows\":%zu,\"j\":%zu,\"bf16\":%d,\"top\":[",
                   static_cast<int64_t>(req.req_id), fed_pos + 1, fed, req.sampling_token_num, j,
                   bf16_logits ? 1 : 0);
      for (size_t k = 0; k < kTopK; ++k) std::fprintf(file, "%s[%d,%.6f]", k ? "," : "", idx[k], row[idx[k]]);
      std::fprintf(file, "]}\n");
    }
  }
  std::fflush(file);
}
#endif

Sampler::Sampler(const BatchSchedulerConfig& batch_scheduler_config, const int rank, std::shared_ptr<Context> context)
    : batch_schedule_config_(batch_scheduler_config), rank_(rank), context_(context) {
  if (GetPromptScoreKernels() != nullptr) {
    RuntimeConfig runtime_config;
    Singleton<Environment>::GetInstance()->GetRuntimeConfig(runtime_config);
    token_id_compact_enabled_ = CanUseCompactTokenId(batch_scheduler_config, runtime_config);
    if (token_id_compact_enabled_) {
      max_prompt_scores_num_ =
          std::max(batch_scheduler_config.max_step_token_num, batch_scheduler_config.max_token_len);
    }
  }
  KLLM_CHECK_WITH_INFO(sizeof(uint32_t) == sizeof(int),
                       fmt::format("sizeof(uint32_t)({}) != sizeof(int)({})", sizeof(uint32_t), sizeof(int)));

  // need to allocate device buffer for sampling
  const size_t max_logits_num =
      batch_scheduler_config.max_batch_size * batch_schedule_config_.max_decode_tokens_per_req;
  AlignedMemoryQueue aligned_memory_queue(kCudaMemAlignmentSize, [this](const size_t size) {
    Malloc(&device_buffer_, size);
    return device_buffer_;
  });
  aligned_memory_queue.Add(device_output_tokens_, max_logits_num);
  aligned_memory_queue.Add(device_topKs_, max_logits_num);
  aligned_memory_queue.Add(device_topPs_, max_logits_num);
  aligned_memory_queue.Add(device_temperatures_, max_logits_num);
  aligned_memory_queue.Add(device_curandstates_, max_logits_num);
  aligned_memory_queue.Add(device_output_tokens_ptrs_, max_logits_num);
  aligned_memory_queue.Add(device_repetition_processor_, batch_schedule_config_.max_vocab_size);
  aligned_memory_queue.Add(device_prob_, max_logits_num);
  aligned_memory_queue.Add(device_prob_ptrs_, max_logits_num);
  // EAGLE3 pruned draft: staging buffer for the d2t mapping. One uint32 row, sized for any single sampling pass.
  if (batch_scheduler_config.max_draft_vocab_size != batch_scheduler_config.max_vocab_size) {
    aligned_memory_queue.Add(device_token_map_buffer_, max_logits_num);
  }
#ifdef ENABLE_KUNLUN
  aligned_memory_queue.Add(device_repetition_workspace_, batch_schedule_config_.max_vocab_size);
  aligned_memory_queue.Add(device_repetition_negative_mask_, batch_schedule_config_.max_vocab_size);
  aligned_memory_queue.Add(device_identity_slot_map_, max_logits_num);  // build-ahead identity slot_map (ring use)
  // Build-ahead (Phase 1) ring, [1 + 2*max_batch_size] int64. Allocated only when build-ahead
  // passed the startup gate; otherwise it stays nullptr and every ring path (WriteRing /
  // GetRingSlot) is a no-op. This is a SINGLE persistent buffer: both logical "slots" alias one
  // allocation (device_ring_slot1_ = device_ring_slot0_ below). The earlier dual-slot ping-pong was
  // meant to isolate the read (prev step) from the write (this step), but all ring ops
  // (ReplaceLastToken read, then WriteRing) run eagerly on the one primary compute stream in program
  // order, so there is no read/write hazard to isolate. Worse, ping-pong rebuilt the *other* slot
  // from a carry-forward copy each step, which dropped entries under async batch churn (a decode
  // req's -1 placeholder went un-backfilled -> embedding OOB -> XPU -714). A single in-place ring
  // removes the carry-forward entirely: a req added at prefill persists until it is evicted.
  const bool build_ahead_enabled = FastPathController::GetInstance().IsEnabledAtStartup();
  // The ring is a PERSISTENT per-req union (not a per-step snapshot): it holds every currently-active
  // req's latest sampled token so a decode step backfills reqs whose previous forward was several
  // steps back (continuous batching + build-ahead interleave batches of different composition). Size
  // the entry capacity at 2*max_batch_size so the union comfortably exceeds the active set even while
  // finished reqs await eviction (they are dropped the step they appear in finish_req_ids).
  const size_t ring_entry_capacity = 2 * batch_scheduler_config.max_batch_size;
  const size_t ring_elems = 1 + 2 * ring_entry_capacity;
  if (build_ahead_enabled) {
    device_ring_capacity_ = ring_elems;
    device_ring_entry_capacity_ = ring_entry_capacity;
    aligned_memory_queue.Add(device_ring_slot0_, ring_elems);
    aligned_memory_queue.Add(device_evict_ids_, ring_entry_capacity);
    aligned_memory_queue.Add(device_write_pairs_, 2 * ring_entry_capacity);
  }
#endif

  aligned_memory_queue.AllocateAndAlign();

#ifdef ENABLE_KUNLUN
  // Single persistent ring: alias the second logical slot onto the one allocation so every
  // GetRingSlot(slot) (both this step's write target and next step's read source) and WriteRing's
  // prev_ring == ring. The write_ring_kernel carry-forward is in-place safe (it only writes entry
  // dst <= j while reading entry j, so it never clobbers an unread source entry).
  if (device_ring_slot0_ != nullptr) {
    device_ring_slot1_ = device_ring_slot0_;
  }
#endif
  repetition_penalties_.resize(batch_schedule_config_.max_vocab_size);
  norepeat_ngrams_.resize(batch_schedule_config_.max_vocab_size);

  std::vector<uint32_t*> output_tokens_ptrs_host(max_logits_num);
  iota(output_tokens_ptrs_host.begin(), output_tokens_ptrs_host.end(), device_output_tokens_);
  MemcpyAsync(device_output_tokens_ptrs_, output_tokens_ptrs_host.data(),
              sizeof(decltype(output_tokens_ptrs_host)::value_type) * output_tokens_ptrs_host.size(),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetH2DStream());

#ifdef ENABLE_KUNLUN
  // fill the identity slot_map [0,1,...,max_logits_num) once for ring use
  std::vector<int64_t> identity_slot_map_host(max_logits_num);
  std::iota(identity_slot_map_host.begin(), identity_slot_map_host.end(), static_cast<int64_t>(0));
  MemcpyAsync(device_identity_slot_map_, identity_slot_map_host.data(), sizeof(int64_t) * max_logits_num,
              MEMCPY_HOST_TO_DEVICE, context_->device->GetH2DStream());

  // Build-ahead (Phase 1): zero both ring slots so the first step's XpuReplaceLastToken sees
  // count==0 (cold start, vacuous scan / natural no-op) before any WriteRing has run.
  // MemsetAsync throws on Kunlun, so zero via H2D like the identity slot_map above.
  if (device_ring_slot0_ != nullptr && device_ring_slot1_ != nullptr) {
    const std::vector<int64_t> ring_zero_host(ring_elems, static_cast<int64_t>(0));
    MemcpyAsync(device_ring_slot0_, ring_zero_host.data(), sizeof(int64_t) * ring_elems, MEMCPY_HOST_TO_DEVICE,
                context_->device->GetH2DStream());
    MemcpyAsync(device_ring_slot1_, ring_zero_host.data(), sizeof(int64_t) * ring_elems, MEMCPY_HOST_TO_DEVICE,
                context_->device->GetH2DStream());
  }
#endif

  host_topKs_.resize(max_logits_num);
  host_topPs_.resize(max_logits_num);
  host_temperatures_.resize(max_logits_num);
  HostAlloc(reinterpret_cast<void**>(&host_output_tokens_), sizeof(uint32_t) * max_logits_num);
  HostAlloc(reinterpret_cast<void**>(&host_probs_), sizeof(float) * max_logits_num);
  if (max_prompt_scores_num_ > 0) {
    HostAlloc(reinterpret_cast<void**>(&host_prompt_scores_), sizeof(float) * max_prompt_scores_num_);
    if (batch_scheduler_config.enable_async) {
      HostAlloc(reinterpret_cast<void**>(&host_prompt_scores_slot1_), sizeof(float) * max_prompt_scores_num_);
    }
  }

  topk_sampling_ = new TopkSampling(max_logits_num, batch_scheduler_config.max_vocab_size, device_curandstates_);

  EventCreateWithFlags(&sampling_tokens_ready_event_, EVENT_DISABLE_TIMING);
  EventCreateWithFlags(&sampling_d2h_done_event_, EVENT_DISABLE_TIMING);
  if (max_prompt_scores_num_ > 0) {
    EventCreateWithFlags(&prompt_score_ready_event_slot0_, EVENT_DISABLE_TIMING);
    EventCreateWithFlags(&prompt_score_ready_event_slot1_, EVENT_DISABLE_TIMING);
    EventCreateWithFlags(&prompt_score_d2h_done_event_slot0_, EVENT_DISABLE_TIMING);
    EventCreateWithFlags(&prompt_score_d2h_done_event_slot1_, EVENT_DISABLE_TIMING);
  }
#ifndef ENABLE_KUNLUN
  // build-ahead slot 1 buffer：仅 FastPathController 启动期 gate 通过时预分配。
  if (FastPathController::GetInstance().IsEnabledAtStartup()) {
    AlignedMemoryQueue slot1_queue(kCudaMemAlignmentSize, [this](const size_t size) {
      Malloc(&device_buffer_slot1_, size);
      return device_buffer_slot1_;
    });
    slot1_queue.Add(device_output_tokens_slot1_, max_logits_num);
    slot1_queue.Add(device_output_tokens_ptrs_slot1_, max_logits_num);
    slot1_queue.AllocateAndAlign();

    // Initialize slot1 device_output_tokens_ptrs (each ptr -> &device_output_tokens_slot1_[i]).
    std::vector<uint32_t*> slot1_ptrs_host(max_logits_num);
    iota(slot1_ptrs_host.begin(), slot1_ptrs_host.end(), device_output_tokens_slot1_);
    MemcpyAsync(device_output_tokens_ptrs_slot1_, slot1_ptrs_host.data(),
                sizeof(decltype(slot1_ptrs_host)::value_type) * slot1_ptrs_host.size(), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetH2DStream());

    KLLM_LOG_INFO << "Sampler rank=" << rank_ << " allocated slot1 buffer (fast path enabled).";

    // 分配双 slot 配对 ring buffer（int64）：[count, (req_id, token) * max_batch_size]。
    // 初始化 count=0；首步即使误触 ReplaceKernel 也循环零次，placeholder 不变。
    device_ring_capacity_ = 1 + 2 * batch_schedule_config_.max_batch_size;
    const size_t ring_bytes = device_ring_capacity_ * sizeof(int64_t);
    Malloc(reinterpret_cast<void**>(&device_ring_slot0_), ring_bytes);
    Malloc(reinterpret_cast<void**>(&device_ring_slot1_), ring_bytes);
    MemsetAsync(device_ring_slot0_, 0, ring_bytes, context_->device->GetH2DStream());
    MemsetAsync(device_ring_slot1_, 0, ring_bytes, context_->device->GetH2DStream());
    KLLM_LOG_INFO << "Sampler rank=" << rank_ << " allocated fast-path pair ring (cap=" << device_ring_capacity_
                  << " int64 each slot).";
  }
#endif
}

Sampler::~Sampler() {
  // free device buffer of output tokens
  SetDevice(rank_);
  if (topk_sampling_ != nullptr) {
    delete topk_sampling_;
  }
  if (device_buffer_ != nullptr) {
    Free(device_buffer_);
    device_buffer_ = nullptr;
  }
  if (host_output_tokens_ != nullptr) {
    HostFree(host_output_tokens_);
    host_output_tokens_ = nullptr;
  }
  if (host_probs_ != nullptr) {
    HostFree(host_probs_);
    host_probs_ = nullptr;
  }
  if (host_prompt_scores_ != nullptr) {
    HostFree(host_prompt_scores_);
    host_prompt_scores_ = nullptr;
  }
  if (host_prompt_scores_slot1_ != nullptr) {
    HostFree(host_prompt_scores_slot1_);
    host_prompt_scores_slot1_ = nullptr;
  }
  EventDestroy(sampling_tokens_ready_event_);
  EventDestroy(sampling_d2h_done_event_);
  if (max_prompt_scores_num_ > 0) {
    EventDestroy(prompt_score_ready_event_slot0_);
    EventDestroy(prompt_score_ready_event_slot1_);
    EventDestroy(prompt_score_d2h_done_event_slot0_);
    EventDestroy(prompt_score_d2h_done_event_slot1_);
  }
#ifndef ENABLE_KUNLUN
  // 释放 build-ahead slot 1 buffer（仅总开关打开时分配）。
  if (device_buffer_slot1_ != nullptr) {
    Free(device_buffer_slot1_);
    device_buffer_slot1_ = nullptr;
  }
  // 释放 build-ahead 配对 ring buffer。
  if (device_ring_slot0_ != nullptr) {
    Free(device_ring_slot0_);
    device_ring_slot0_ = nullptr;
  }
  if (device_ring_slot1_ != nullptr) {
    Free(device_ring_slot1_);
    device_ring_slot1_ = nullptr;
  }
#endif
}

void Sampler::ApplyRepetitionPenalty(float* logits, std::vector<int>* input_tokens,
                                     const std::vector<int>* forwarding_tokens, const int vocab_size,
                                     const float repetition_penalty, Stream& stream) {
  // repetition_penalties_ is filled with 1.0f
  std::fill(repetition_penalties_.begin(), repetition_penalties_.end(), 1.0f);
  // If a token has appeared before, repetition_penalty is applied.
  const int input_tokens_size = input_tokens->size();
  // pad id 在词表外，不能当 repetition 数组下标。
  auto penalize = [&](int token_id) {
    if (token_id >= 0 && token_id < vocab_size) {
      repetition_penalties_[token_id] = repetition_penalty;
    }
  };
  penalize(input_tokens->back());

  if (forwarding_tokens->size() > static_cast<size_t>(input_tokens_size)) {
    for (size_t i = static_cast<size_t>(input_tokens_size); i < forwarding_tokens->size(); ++i) {
      penalize(forwarding_tokens->at(i));
    }
  }

  // copy repetition_penalties_ to device
  MemcpyAsync(device_repetition_processor_, repetition_penalties_.data(), sizeof(float) * vocab_size,
              MEMCPY_HOST_TO_DEVICE, stream);
#ifdef ENABLE_CUDA
  llm_kernels::nvidia::InvokeRepetitionPenalty<float>(logits, device_repetition_processor_, logits, vocab_size,
                                                      stream.Get());
#elif defined(ENABLE_DCU)
  STATUS_CHECK_FAILURE(InvokeRepetitionPenalty(logits, device_repetition_processor_, vocab_size, stream.Get()));
#elif defined(ENABLE_KUNLUN)
  {
    auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(GetXpuKernelCtxPtr(context_->device.get(), stream));
    XPU_CHECK(XpuApplyRepetitionPenalty(xpuctx, logits, device_repetition_processor_, device_repetition_workspace_,
                                        device_repetition_negative_mask_, vocab_size));
  }
#endif
}

void Sampler::GetNgrams(const int ngram_size, const int cur_output_size, const std::vector<int>* output_tokens,
                        NgramDict* ngram_dict) {
  if (!ngram_dict->empty()) {
    return;
  }

  std::vector<std::vector<int>> ngrams;
  // for tokens recompute
  for (int i = 0; i <= cur_output_size - ngram_size; ++i) {
    std::vector<int> sub_ngram(output_tokens->begin() + i, output_tokens->begin() + i + ngram_size);
    ngrams.push_back(sub_ngram);
  }

  for (const auto& ngram : ngrams) {
    std::vector<int> ngram_excluding_last(ngram.begin(), ngram.end() - 1);
    int last_elem = ngram.back();
    (*ngram_dict)[ngram_excluding_last].push_back(last_elem);
  }
}

void Sampler::BanRepeatTokens(float* logits, const int ngram_size, const int cur_output_size,
                              const std::vector<int>* output_tokens, NgramDict* ngram_dict, const int vocab_size,
                              Stream& stream) {
  std::vector<int> repeat_ids;
  int start_idx = cur_output_size - ngram_size + 1;
  std::vector<int> ngram_idx(output_tokens->begin() + start_idx, output_tokens->begin() + cur_output_size);
  if (ngram_dict->find(ngram_idx) != ngram_dict->end()) {
    repeat_ids = (*ngram_dict)[ngram_idx];
  } else {
    repeat_ids = {};
  }

  if (repeat_ids.size() > 0) {
    std::fill(norepeat_ngrams_.begin(), norepeat_ngrams_.end(), 0.0f);
    bool has_valid_repeat_token = false;
    for (size_t i = 0; i < repeat_ids.size(); ++i) {
      if (repeat_ids[i] < 0 || repeat_ids[i] >= vocab_size) {
        continue;
      }
      norepeat_ngrams_[repeat_ids[i]] = -std::numeric_limits<float>::infinity();
      has_valid_repeat_token = true;
    }
    if (!has_valid_repeat_token) return;
    MemcpyAsync(device_repetition_processor_, norepeat_ngrams_.data(), sizeof(float) * vocab_size,
                MEMCPY_HOST_TO_DEVICE, stream);
#ifdef ENABLE_CUDA
    InvokeAddBiasResidual<float>(logits, device_repetition_processor_, nullptr, 1, vocab_size, logits, stream.Get());
#elif defined(ENABLE_DCU)
    STATUS_CHECK_FAILURE(AddNoRepeatBias(logits, device_repetition_processor_, vocab_size, stream.Get()));
#elif defined(ENABLE_KUNLUN)
    {
      auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(GetXpuKernelCtxPtr(context_->device.get(), stream));
      XpuAdd<float>(xpuctx, logits, device_repetition_processor_, logits, static_cast<int64_t>(vocab_size));
    }
#endif
  }
}

void Sampler::NoRepeatNgramProcessor(float* logits, const int ngram_size, const int input_tokens_size,
                                     const std::vector<int>* output_tokens, NgramDict* ngram_dict, const int vocab_size,
                                     size_t last_step_token_num, Stream& stream) {
  int cur_output_size = output_tokens->size();
  if (ngram_size > cur_output_size) {
    KLLM_LOG_WARNING << fmt::format(
        "The no_repeat_ngram_size must be less than the number of tokens output by the Forward. {} < {}", ngram_size,
        cur_output_size);
    return;
  }
  if (input_tokens_size == cur_output_size) {
    KLLM_LOG_DEBUG << "for input and output tokens no repeat ngram sample";
    // TODO(winminkong): consider the computational approach for ngrams with re-computation.
    GetNgrams(ngram_size, cur_output_size, output_tokens, ngram_dict);
  } else if (input_tokens_size < cur_output_size) {
    for (size_t i = 0; i < last_step_token_num; ++i) {  // For MTP
      std::vector<int> sub_ngram(output_tokens->end() - ngram_size - i, output_tokens->end() - i);
      std::vector<int> ngram_excluding_last(sub_ngram.begin(), sub_ngram.end() - 1);
      int last_elem = sub_ngram.back();
      (*ngram_dict)[ngram_excluding_last].push_back(last_elem);
    }
  }
  BanRepeatTokens(logits, ngram_size, cur_output_size, output_tokens, ngram_dict, vocab_size, stream);
}

void Sampler::EncoderNoRepeatNgramProcessor(float* logits, const int ngram_size, const int input_tokens_size,
                                            const std::vector<int>* output_tokens, NgramDict* ngram_dict,
                                            const int vocab_size, Stream& stream) {
  int cur_output_size = output_tokens->size();
  if (ngram_size > cur_output_size) {
    KLLM_LOG_WARNING << fmt::format(
        "The encoder_no_repeat_ngram_size must be less than the number of tokens output by the Forward. {} < {}",
        ngram_size, cur_output_size);
    return;
  }
  if (input_tokens_size == cur_output_size) {
    KLLM_LOG_DEBUG << "for input tokens no repeat ngram sample";
    GetNgrams(ngram_size, cur_output_size, output_tokens, ngram_dict);
  }
  BanRepeatTokens(logits, ngram_size, cur_output_size, output_tokens, ngram_dict, vocab_size, stream);
}

void Sampler::DecoderNoRepeatNgramProcessor(float* logits, const int ngram_size, const int input_tokens_size,
                                            const std::vector<int>* output_tokens, NgramDict* ngram_dict,
                                            const int vocab_size, size_t last_step_token_num, Stream& stream) {
  int cur_output_size = output_tokens->size();
  if (ngram_size > cur_output_size - input_tokens_size) {
    KLLM_LOG_WARNING << fmt::format(
        "The decoder_no_repeat_ngram_size must be less than the number of tokens output by the Forward. {} < {}",
        ngram_size, cur_output_size - input_tokens_size);
    return;
  } else {
    for (size_t i = 0; i < last_step_token_num; ++i) {  // For MTP
      std::vector<int> sub_ngram(output_tokens->end() - ngram_size - i, output_tokens->end() - i);
      std::vector<int> ngram_excluding_last(sub_ngram.begin(), sub_ngram.end() - 1);
      int last_elem = sub_ngram.back();
      (*ngram_dict)[ngram_excluding_last].push_back(last_elem);
    }
  }
  BanRepeatTokens(logits, ngram_size, cur_output_size, output_tokens, ngram_dict, vocab_size, stream);
}

#ifndef ENABLE_KUNLUN
// CUDA/ACL build-ahead WriteRing (cur_pairs device ptr signature). Kunlun uses the persistent-ring
// vector-signature overload defined below under #ifdef ENABLE_KUNLUN.
void Sampler::WriteRing(size_t slot, const int64_t* cur_pairs, int batch_size, Stream& stream) {
  // 调用方 (ModelRunner::WriteBuildAheadRingAfterSampling) 仅在 build-ahead 启用时进入此函数。
  // ring slot / device_output_tokens_slot1_ 必须已在构造函数按相同条件分配——任一缺失即配置不一致, hard fail.
  // batch_size==0 是合法情况 (kernel 内 count=0, 仅写头部置零), 不视作错误.
  int64_t* ring = GetRingSlot(slot);
  KLLM_CHECK_WITH_INFO(
      ring != nullptr,
      fmt::format("Sampler::WriteRing slot {} ring not allocated (build_ahead config mismatch).", slot));
  KLLM_CHECK_WITH_INFO(batch_size >= 0, fmt::format("Sampler::WriteRing got negative batch_size={}.", batch_size));
  KLLM_CHECK_WITH_INFO(static_cast<size_t>(1 + 2 * batch_size) <= device_ring_capacity_,
                       fmt::format("Sampler::WriteRing batch_size={} exceeds ring capacity={} (max_batch_size).",
                                   batch_size, device_ring_capacity_));
#  ifdef ENABLE_CUDA
  // sampling 输出在 device_output_tokens_<slot>; ring 与 sampling 用相同 slot, 写入即固化本步 (req_id, token).
  uint32_t* sampled_tokens = GetDeviceOutputTokens(slot);
  KLLM_CHECK_WITH_INFO(sampled_tokens != nullptr,
                       fmt::format("Sampler::WriteRing slot {} output buffer is null.", slot));
  LaunchWriteRingKernel(ring, cur_pairs, sampled_tokens, batch_size, stream.Get());
  // cur_pairs belongs to the current ModelInput slot. Host reporting must not
  // release that slot for N+2 until this read has completed.
  EventRecord(sampling_tokens_ready_event_, stream);
#  elif defined(ENABLE_DCU)
  STATUS_CHECK_FAILURE(WriteTokenRing(ring, cur_pairs, GetDeviceOutputTokens(slot), batch_size, stream.Get()));
#  endif
}
#endif

void Sampler::BroadcastRingSlot(size_t slot, Stream& stream) {
  if (device_ring_capacity_ == 0) {
    return;
  }
  const size_t tp_size = context_->global->GetTensorParallelSize();
  if (tp_size <= 1) {
    return;
  }
#ifdef ENABLE_CUDA
  int64_t* ring = GetRingSlot(slot);
  KLLM_CHECK_WITH_INFO(
      ring != nullptr,
      fmt::format("Sampler::BroadcastRingSlot slot {} ring not allocated (build_ahead config mismatch).", slot));
  // 固定广播整槽容量，避免随本步请求数变化；rank 0 为 root（与 SelectTopkTokens / NCCL comm 一致）。
  NCCL_CHECK(ncclBroadcast(ring, ring, device_ring_capacity_, ncclInt64, /*root=*/0,
                           context_->device->ext->GetNCCLParam().nccl_comm, stream.Get()));
#elif defined(ENABLE_DCU)
  STATUS_CHECK_FAILURE(BroadcastTokenRing(GetRingSlot(slot), device_ring_capacity_, stream.Get()));
#endif
}

void Sampler::CopyProbsOutputToRequests(std::vector<SamplingRequest>& sampling_reqs,
                                        std::vector<std::vector<float>>& probs_output,
                                        const std::function<void()>& output_ready_callback) {
  PROFILE_EVENT_SCOPE(sampler_copy_probs_total, "Exec.Sampler.CopyProbsOutputToRequests.Total");
  EventSynchronize(sampling_d2h_done_event_);
  if (output_ready_callback) {
    output_ready_callback();
  }
  if (FastPathController::GetInstance().IsEnabledAtStartup()) {
    EventSynchronize(sampling_tokens_ready_event_);
  }
  uint32_t* sampled_tokens_host = host_output_tokens_;

  // req_id_to_index_ 由本步 CopyProbsOutput（在此之前调用）负责 clear 并按需 build；直接复用。

  size_t host_probability_offset = 0;
  for (size_t i = 0; i < sampling_reqs.size(); i++) {
    auto& req = sampling_reqs[i];
    if (req.sampling_token_num == 0) continue;

    // ---- 采样结果 token（lifecycle / finish 用；打分请求客户端只读 logits，token 值不参与对比）----
    bool gathered = false;
    if (req.logits_custom_length > 0 && req.request_target != nullptr) {
      auto it = req.request_target->find("logits");
      if (it != req.request_target->end() && !it->second.slice_pos.empty()) {
        // 打分请求：逐逻辑位置登记结果 token，行号换算与 CopyProbsOutput 完全一致（自有位置读本请求连续
        // 行；共享位置从计算该前缀 token 的源请求行 gather）。产出恰好 logits_custom_length 个 token，与
        // Strategy-B 一致，全复用请求也非空。
        const std::vector<int64_t>* shared_req_ids = req.shared_req_ids;
        const size_t shared_size = shared_req_ids != nullptr ? shared_req_ids->size() : 0;
        size_t self_own_ordinal = 0;
        for (auto [l, r] : it->second.slice_pos) {
          for (auto index = l; index <= r; index++) {
            size_t row;
            if (static_cast<size_t>(index) >= shared_size) {
              row = req.logits_offset + self_own_ordinal;
              ++self_own_ordinal;
            } else {
              const int64_t src_req_id = (*shared_req_ids)[index];
              auto mit = req_id_to_index_.find(src_req_id);
              KLLM_CHECK_WITH_INFO(mit != req_id_to_index_.end(),
                                   fmt::format("BatchShared gather (result tokens): source req {} (prefix pos {} of "
                                               "req {}) not in this sampling batch",
                                               src_req_id, index, req.req_id));
              const SamplingRequest& src = sampling_reqs[mit->second];
              const size_t src_shared = src.shared_req_ids != nullptr ? src.shared_req_ids->size() : 0;
              row = src.logits_offset + (index - src_shared);
            }
            req.sampling_result_tokens->push_back(sampled_tokens_host[row]);
          }
        }
        gathered = true;
      }
    }
    if (!gathered) {
      // 常规路径（普通生成 / 无 slice 的请求）：连续读本请求自有物理行。
      req.sampling_result_tokens->insert(req.sampling_result_tokens->end(), sampled_tokens_host + req.logits_offset,
                                         sampled_tokens_host + req.logits_offset + req.own_logits_row_num);
    }

    if (req.request_target != nullptr) {
      auto it = req.request_target->find("logits");
      if (it != req.request_target->end()) {
        if (it->second.token_reduce_mode == TokenReduceMode::GATHER_ALL) {
          continue;
        }
      }
    }
    if (!probs_output[i].empty()) {
      std::copy(host_probs_ + host_probability_offset, host_probs_ + host_probability_offset + probs_output[i].size(),
                probs_output[i].begin());
      host_probability_offset += probs_output[i].size();
      PythonTensor& ret_tensor = (*req.response)["logits"];
      ret_tensor.shape = {probs_output[i].size()};
      ret_tensor.dtype = GetTypeString(TYPE_FP32);
      ret_tensor.data.resize(probs_output[i].size() * sizeof(float));
      memcpy(ret_tensor.data.data(), probs_output[i].data(), ret_tensor.data.size());
    }
  }
}

Status Sampler::SamplingAndCalcLogprobs(std::vector<SamplingRequest>& sampling_reqs, float* device_logits,
                                        SamplingDeviceParameter& sampling_device_parameter, Stream& stream,
                                        size_t /*slot*/, RunMode /*run_mode*/) {
  // 当前实现内部并未直接读写 device_output_tokens, 故 slot 仅用于接口对齐 (PrepareDeviceLogitsAndParameter
  // 已通过 sampling_device_parameter.device_output_tokens_ptrs 间接选定 slot 的 buffer).
  if (rank_ != 0) {
    return Status();
  }
  for (auto& sampling_req : sampling_reqs) {
    if (sampling_req.sampling_token_num == 0) continue;
    if (sampling_req.enable_mtp_sampler) {
      // Do not calculate output token logprobs when sample req is mtp req.
      continue;
    }

    auto& logprobs_num = sampling_req.sampling_config->logprobs_num;
    if (logprobs_num == 0) {
      continue;
    }

    logprobs_num =
        ClampLogprobsNumToVocabSize(logprobs_num, sampling_device_parameter.vocab_size_padded, sampling_req.req_id);
    int universal_logprobs_num = logprobs_num > kMinLogprobsNum ? logprobs_num : kMinLogprobsNum;
    std::vector<float> logprobs(universal_logprobs_num);
    std::vector<int64_t> token_ids(universal_logprobs_num);
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
    auto& offset = sampling_req.logits_offset;
    auto& vocab_size = sampling_device_parameter.vocab_size_padded;
    float* device_temperatures_ptr = sampling_device_parameter.device_temperatures == nullptr
                                         ? nullptr
                                         : sampling_device_parameter.device_temperatures + offset;
    // 逐物理行计算 logprobs（device_logits 只含去重后的自有行）。BatchShared 下若打分请求带
    // logprobs_num>0 且有共享前缀，共享位置的 logprobs 需另行 gather（当前 bench 未用，logprobs_num==0
    // 已在上方提前 continue）。这里用 own_logits_row_num 避免越界读到相邻请求的行。
    for (size_t sampling_index = 0; sampling_index < sampling_req.own_logits_row_num; sampling_index++) {
#  ifdef ENABLE_CUDA
      CalcLogprobs(device_logits + (offset + sampling_index) * vocab_size, device_temperatures_ptr, vocab_size, 1,
                   universal_logprobs_num, logprobs.data(), token_ids.data());
#  else
      auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(GetXpuKernelCtxPtr(context_->device.get(), stream));
      const int logprob_ret =
          XpuCalcLogprobs(xpuctx, device_logits + (offset + sampling_index) * vocab_size, device_temperatures_ptr,
                          vocab_size, 1, universal_logprobs_num, logprobs.data(), token_ids.data());
      if (logprob_ret != 0) {
        return Status(RET_RUNTIME_FAILED, fmt::format("XpuCalcLogprobs failed ret={}", logprob_ret));
      }
#  endif
      std::vector<std::pair<int, float>> logprobs_output;
      for (int logprobs_index = 0; logprobs_index < universal_logprobs_num; logprobs_index++) {
        logprobs_output.push_back({token_ids[logprobs_index], logprobs[logprobs_index]});
      }
      sampling_req.logprobs->emplace_back(logprobs_output);
    }
#elif defined(ENABLE_DCU)
    // Required logical outputs can include rows owned by a batch-shared
    // producer. The unimplemented operation must reject those too; this is
    // not a claim that they are contiguous in this request's local logits.
    STATUS_CHECK_RETURN(CalcLogprobs(
        device_logits + sampling_req.logits_offset * sampling_device_parameter.vocab_size_padded,
        sampling_device_parameter.device_temperatures, sampling_device_parameter.vocab_size_padded,
        sampling_req.logits_custom_length > 0 ? sampling_req.logits_custom_length : sampling_req.sampling_token_num,
        universal_logprobs_num, logprobs.data(), token_ids.data(), stream.Get()));
#else
    std::vector<std::pair<int, float>> logprobs_output;
    for (int logprobs_index = 0; logprobs_index < universal_logprobs_num; logprobs_index++) {
      logprobs_output.push_back({token_ids[logprobs_index], logprobs[logprobs_index]});
    }
    sampling_req.logprobs->emplace_back(logprobs_output);
#endif
  }
  return Status();
}

// Copies the probabilities from the logits buffer to the output vector for each sampling request.
size_t Sampler::CopyProbsOutput(std::vector<SamplingRequest>& sampling_reqs, Stream& stream,
                                std::vector<std::vector<float>>& probs_output) {
  // Vectors to hold source and destination pointers for copying.
  std::vector<float*> selected_probability_device_ptrs;

  // BatchShared 采样 gather：本批是否存在共享前缀（任一请求 shared_req_ids 非空）。仅在存在时才建
  // req_id → 下标 映射，非 batch-shared 的常规打分路径零额外哈希开销（只做一次 O(bs) 指针扫描）。
  // CopyProbsOutputToRequests（在本函数之后调用）复用此映射；always clear 保证非 batch-shared 步
  // 的 map 为空，让 CopyProbsOutputToRequests 可以用 empty() 判断 any_shared。
  req_id_to_index_.clear();
  bool any_shared = false;
  for (const auto& req : sampling_reqs) {
    if (req.shared_req_ids != nullptr && !req.shared_req_ids->empty()) {
      any_shared = true;
      break;
    }
  }
  if (any_shared) {
    // 源请求可能排在本请求之后，必须在 gather 前建好完整映射。
    req_id_to_index_.reserve(sampling_reqs.size());
    for (size_t i = 0; i < sampling_reqs.size(); i++) {
      req_id_to_index_[sampling_reqs[i].req_id] = i;
    }
  }

  for (size_t i = 0; i < sampling_reqs.size(); i++) {
    if (sampling_reqs[i].logits_custom_length > 0) {
      if (sampling_reqs[i].request_target != nullptr) {
        auto it = sampling_reqs[i].request_target->find("logits");
        if (it != sampling_reqs[i].request_target->end()) {
          if (it->second.token_reduce_mode == TokenReduceMode::GATHER_ALL) {
            continue;
          }
        }
      }
      probs_output[i].resize(sampling_reqs[i].logits_custom_length);
      auto& input_tokens = *sampling_reqs[i].input_tokens;
      auto& vocab_size = batch_schedule_config_.max_vocab_size;
      // BatchShared：本请求共享前缀长度（连续段 [0, shared_size)）。非 batch-shared 时为 0，下方逻辑
      // 退化为原「读本请求连续行」行为。
      const std::vector<int64_t>* shared_req_ids = sampling_reqs[i].shared_req_ids;
      const size_t shared_size = shared_req_ids != nullptr ? shared_req_ids->size() : 0;
      // 自有位置在本请求 logits buffer 中的序号（只对 index >= shared_size 递增）。shared_size==0 时
      // 等价于原 request_probability_index（对任意 slice 保持旧语义）。
      size_t self_own_ordinal = 0;
      for (auto [l, r] : sampling_reqs[i].request_target->at("logits").slice_pos) {
        for (auto index = l; index <= r; index++) {
          size_t row;
          if (static_cast<size_t>(index) >= shared_size) {
            // 自有位置：读本请求连续行。
            row = sampling_reqs[i].logits_offset + self_own_ordinal;
            ++self_own_ordinal;
          } else {
            // 共享位置：从计算该前缀 token 的源请求 gather 概率行（一次间接寻址，shared_req_ids 已拍平）。
            const int64_t src_req_id = (*shared_req_ids)[index];
            auto mit = req_id_to_index_.find(src_req_id);
            KLLM_CHECK_WITH_INFO(mit != req_id_to_index_.end(),
                                 fmt::format("BatchShared gather: source req {} (prefix pos {} of req {}) not in "
                                             "this sampling batch; batch-shared requires same-batch-same-step",
                                             src_req_id, index, sampling_reqs[i].req_id));
            const SamplingRequest& src = sampling_reqs[mit->second];
            const size_t src_shared = src.shared_req_ids != nullptr ? src.shared_req_ids->size() : 0;
            // R4 不变量：源请求必须把 index 当作自有位置计算（trie 节点创建者语义），否则源行不存在。
            KLLM_CHECK_WITH_INFO(static_cast<size_t>(index) >= src_shared,
                                 fmt::format("BatchShared gather: prefix pos {} < source req {} shared_size {}; "
                                             "shared_req_ids flatten semantics violated",
                                             index, src_req_id, src_shared));
            // 源请求 slice 连续自 0（P5 约束）：其位置 index 是第 (index - src_shared) 个自有行。
            row = src.logits_offset + (index - src_shared);
          }
          size_t request_logits_base_offset = row * vocab_size;
          // For any part that exceeds the input token size, directly take the value of the zeroth position.
          // 列（目标 token）恒用本请求 ground-truth：共享前缀在各请求间相同。
          const size_t selected_token_id = PromptScoreTargetToken(input_tokens, index, vocab_size);
          selected_probability_device_ptrs.push_back(sampling_reqs[i].logits_buf + request_logits_base_offset +
                                                     selected_token_id);
        }
      }
    }
  }

#ifdef ENABLE_CUDA
  if (!selected_probability_device_ptrs.empty()) {
    MemcpyAsync(device_prob_ptrs_, selected_probability_device_ptrs.data(),
                sizeof(float*) * selected_probability_device_ptrs.size(), MEMCPY_HOST_TO_DEVICE, stream);
    CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::InvokeCopyElements(
        device_prob_ptrs_, device_prob_, selected_probability_device_ptrs.size(), stream.Get()));
  }
#elif defined(ENABLE_DCU)
  if (!selected_probability_device_ptrs.empty()) {
    MemcpyAsync(device_prob_ptrs_, selected_probability_device_ptrs.data(),
                sizeof(float*) * selected_probability_device_ptrs.size(), MEMCPY_HOST_TO_DEVICE, stream);
    InvokeCopyElements(device_prob_ptrs_, device_prob_, static_cast<int32_t>(selected_probability_device_ptrs.size()),
                       stream.Get());
  }
#elif defined(ENABLE_KUNLUN)
  // NOTE(zhongzhicao): KUNLUN 没有 CUDA 的 device 端 pointer-gather kernel
  // (llm_kernels::nvidia::InvokeCopyElements 把散落在 logits_buf 各处的目标概率聚成连续 device buffer).
  // 这里用 XpuConcat 等价复刻: 每个 selected_probability_device_ptrs[i] 是 device 地址，指向 logits_buf
  // 里某个「已 softmax」的概率，把它们各视作 {1} 张量沿 axis=0 concat 进连续的 device_prob_
  // (与 CUDA 路径共用同一 buffer，KUNLUN 下也已分配)。
  // 适配 HEAD 的 Launch+Finalize 两段式: 这里只做 device 端 gather (不做 D2H、不做 sync)，
  // D2H 延迟到 LaunchSampling 统一走 d2h_stream (与 CUDA 路径对称)。
  if (!selected_probability_device_ptrs.empty()) {
    auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(GetXpuKernelCtxPtr(context_->device.get(), stream));
    std::vector<const float*> x_list(selected_probability_device_ptrs.begin(), selected_probability_device_ptrs.end());
    std::vector<std::vector<int64_t>> xshape_list(selected_probability_device_ptrs.size(), std::vector<int64_t>{1});
    int concat_ret = XpuConcat<float>(xpuctx, x_list, device_prob_, xshape_list, /*axis=*/0);
    if (concat_ret != 0) {
      KLLM_LOG_ERROR << "CopyProbsOutput: XpuConcat failed, ret=" << concat_ret;
    }
  }
#else
  std::fill(host_probs_, host_probs_ + selected_probability_device_ptrs.size(), 0.0f);
#endif
  return selected_probability_device_ptrs.size();
}

// Transfer sampling parameters to the device.
//
// Perf note: at concurrency=1 the caller refills host_topKs_ / host_topPs_ /
// host_temperatures_ from the same SamplingConfig every step, so most steps
// upload byte-identical values. Skipping the redundant uploads shaves 3 H2D
// calls / step off the sampler critical path (see optimization_roadmap.md
// P1 sampler param merge). Compare-and-skip is O(bs) on host and safe:
// sampling configs are set at request creation and rarely change mid-stream.
void Sampler::SamplingParameterToDevice(bool use_top_k, bool use_top_p, bool use_temperature,
                                        SamplingDeviceParameter& sampling_device_parameter, Stream& stream,
                                        size_t slot) {
  const size_t bs = sampling_device_parameter.bs;
  auto same = [](const auto& a, const auto& b, size_t n) {
    return a.size() >= n && b.size() >= n && std::equal(a.begin(), a.begin() + n, b.begin());
  };
  if (use_top_k) {
    if (topKs_dirty_ || !same(host_topKs_, last_uploaded_topKs_, bs)) {
      MemcpyAsync(device_topKs_, host_topKs_.data(), sizeof(int) * bs, MEMCPY_HOST_TO_DEVICE, stream);
      last_uploaded_topKs_.assign(host_topKs_.begin(), host_topKs_.begin() + bs);
      topKs_dirty_ = false;
    }
    sampling_device_parameter.device_topKs = device_topKs_;
    // 根据 slot 选用 device_output_tokens_ptrs (slot 1 未分配时回落 slot 0).
    sampling_device_parameter.device_output_tokens_ptrs = GetDeviceOutputTokensPtrs(slot);
    sampling_device_parameter.device_curandstates = device_curandstates_;
  }
  if (use_top_p) {
    if (topPs_dirty_ || !same(host_topPs_, last_uploaded_topPs_, bs)) {
      MemcpyAsync(device_topPs_, host_topPs_.data(), sizeof(float) * bs, MEMCPY_HOST_TO_DEVICE, stream);
      last_uploaded_topPs_.assign(host_topPs_.begin(), host_topPs_.begin() + bs);
      topPs_dirty_ = false;
    }
    sampling_device_parameter.device_topPs = device_topPs_;
  }
  if (use_temperature) {
    if (temperatures_dirty_ || !same(host_temperatures_, last_uploaded_temperatures_, bs)) {
      MemcpyAsync(device_temperatures_, host_temperatures_.data(), sizeof(float) * bs, MEMCPY_HOST_TO_DEVICE, stream);
      last_uploaded_temperatures_.assign(host_temperatures_.begin(), host_temperatures_.begin() + bs);
      temperatures_dirty_ = false;
    }
    sampling_device_parameter.device_temperatures = device_temperatures_;
  }
}

Status Sampler::PrepareDeviceLogitsAndParameter(std::vector<SamplingRequest>& sampling_reqs,
                                                SamplingDeviceParameter& sampling_device_parameter,
                                                float*& device_logits, Stream& stream, size_t slot, RunMode run_mode) {
  PROFILE_EVENT_SCOPE(PrepareDeviceLogitsAndParameter, "PrepareDeviceLogitsAndParameter", rank_);
  // Validate the whole batch before modifying logits or submitting device work.
  for (auto& req : sampling_reqs) {
    if (req.sampling_token_num == 0) continue;
    if (req.sampling_config == nullptr) return Status(RET_INVALID_ARGUMENT, "Missing sampling configuration.");
    STATUS_CHECK_RETURN(req.sampling_config->VerifyArgs());
  }
  bool use_top_k = false;
  bool use_top_p = false;
  bool use_temperature = false;
  sampling_device_parameter.logits_softmax = false;
  sampling_device_parameter.do_sampling = false;
  const size_t max_logits_num =
      batch_schedule_config_.max_batch_size * batch_schedule_config_.max_decode_tokens_per_req;

  // EAGLE3 pruned draft: sample over the compact [rows, draft_vocab] logits.
  const bool pruned_draft_vocab = run_mode != RunMode::kMain && draft_token_map_ != nullptr;
  sampling_device_parameter.vocab_size_padded =
      pruned_draft_vocab ? batch_schedule_config_.max_draft_vocab_size : batch_schedule_config_.max_vocab_size;

  for (auto& sampling_req : sampling_reqs) {
    if (sampling_req.sampling_token_num == 0) continue;
    SamplingConfig* const sampling_config = sampling_req.sampling_config;

    sampling_device_parameter.logits_softmax |= sampling_req.logits_custom_length > 0;
    sampling_device_parameter.do_sampling |= sampling_req.logits_custom_length == 0;
    // In cases of logits_custom_length and speculative decoding, a single request may correspond to multiple logits.
    // bs 是 device logits buffer 的物理行数，用去重后的自有行数（BatchShared 共享前缀不占本请求行）。
    sampling_device_parameter.bs += sampling_req.own_logits_row_num;
    float* const logits = sampling_req.logits_buf;
    if (device_logits != logits && device_logits != nullptr) {
      return Status(RET_SEGMENT_FAULT, "sampling for different logits not implemented");
    }
    device_logits = logits;
    const size_t offset = sampling_req.logits_offset;
    const size_t own_logits_row_num = sampling_req.own_logits_row_num;
    if (offset >= max_logits_num || own_logits_row_num > max_logits_num - offset) {
      return Status(RET_SEGMENT_FAULT,
                    fmt::format("sampling logits range exceeds capacity: offset={}, token_num={}, capacity={}", offset,
                                own_logits_row_num, max_logits_num));
    }
    for (size_t sampling_index = 0; sampling_index < own_logits_row_num; sampling_index++) {
      host_topKs_[offset + sampling_index] = sampling_config->topk;
      host_topPs_[offset + sampling_index] = sampling_config->topp;
      host_temperatures_[offset + sampling_index] = sampling_config->temperature;
    }
    if (sampling_device_parameter.max_topK < sampling_config->topk) {
      sampling_device_parameter.max_topK = sampling_config->topk;
    }
    use_top_k |= sampling_config->topk > 1;
    use_top_p |= sampling_config->topp != 1.0f;
    use_temperature |= sampling_config->temperature != 1.0f;

    auto it = sampling_req.request_target->find("logits");
    if (it != sampling_req.request_target->end()) {
      // 源头 clamp：per-request 值与 batch max 都不超过 vocab_size_padded，下游 Sampling() 的
      // 分配与切片天然安全。
      sampling_req.input_top_logprobs_num = ClampLogprobsNumToVocabSize(
          it->second.input_top_logprobs_num, sampling_device_parameter.vocab_size_padded, sampling_req.req_id);
      sampling_device_parameter.max_input_top_logprobs_num =
          std::max(sampling_device_parameter.max_input_top_logprobs_num, sampling_req.input_top_logprobs_num);
    }

    if (pruned_draft_vocab) {
      // NOTE(zhongzhicao): Pruned-draft not supported RepetitionPenalty and NoRepeatNgram.
      // Sampling params related with input or past-generated tokens requires t2d vocab map.
      continue;
    }

    const int vocab_size = batch_schedule_config_.max_vocab_size;
    if (sampling_config->repetition_penalty != 1.0f) {
      for (size_t sampling_index = 0; sampling_index < sampling_req.own_logits_row_num; sampling_index++) {
        ApplyRepetitionPenalty(logits + (offset + sampling_index) * vocab_size, sampling_req.input_tokens.get(),
                               sampling_req.forwarding_tokens, vocab_size, sampling_config->repetition_penalty, stream);
      }
    }

    const int input_tokens_size = sampling_req.input_tokens->size();
    // NOTE(winminkong): Do not apply NoRepeatNgram sampling when sample req is mtp req.
    if (sampling_req.enable_mtp_sampler) {
      continue;
    }
    // NOTE(winminkong): When mtp_step_num > 0, the NoRepeatNgram sampling is applied only to the first token generated.
    if (sampling_config->no_repeat_ngram_size > 0) {
      NoRepeatNgramProcessor(logits + offset * vocab_size, sampling_config->no_repeat_ngram_size, input_tokens_size,
                             sampling_req.forwarding_tokens, sampling_req.ngram_dict, vocab_size,
                             sampling_req.last_step_token_num, stream);
    } else if (sampling_config->encoder_no_repeat_ngram_size > 0) {
      EncoderNoRepeatNgramProcessor(logits + offset * vocab_size, sampling_config->encoder_no_repeat_ngram_size,
                                    input_tokens_size, sampling_req.forwarding_tokens, sampling_req.ngram_dict,
                                    vocab_size, stream);
    } else if (sampling_config->decoder_no_repeat_ngram_size > 0) {
      DecoderNoRepeatNgramProcessor(logits + offset * vocab_size, sampling_config->decoder_no_repeat_ngram_size,
                                    input_tokens_size, sampling_req.forwarding_tokens, sampling_req.ngram_dict,
                                    vocab_size, sampling_req.last_step_token_num, stream);
    }
  }

  // Temperature scales each row of logits before softmax; top_p is applied to the resulting probabilities.
  // When logits_softmax is true, topk_sampling reuses these normalized probabilities without another softmax.
  sampling_device_parameter.logits_softmax |= use_top_p | use_temperature;
  sampling_device_parameter.logits_softmax &= (sampling_device_parameter.max_input_top_logprobs_num == 0);
  SamplingParameterToDevice(use_top_k, use_top_p, use_temperature, sampling_device_parameter, stream, slot);
  return Status();
}
bool Sampler::RanksNeedIdenticalSampledTokens() const {
  return context_->global->GetDraftStepNum() > 0 || FastPathController::GetInstance().IsEnabledAtStartup() ||
         (batch_schedule_config_.enable_speculative_decoding && batch_schedule_config_.speculative_method == "dflash2");
}
void Sampler::SelectTopkTokens(const SamplingDeviceParameter& sampling_device_parameter, float* const device_logits,
                               Stream& stream, size_t slot, RunMode run_mode) {
  if (!sampling_device_parameter.do_sampling) {
    return;
  }

  const auto run_select = [&]() {
    uint32_t* dev_out_tokens = GetDeviceOutputTokens(slot);

    if (rank_ == 0) {
      STATUS_CHECK_FAILURE(
          topk_sampling_->Forward(device_logits, dev_out_tokens, nullptr, sampling_device_parameter, stream));

      // EAGLE3 pruned draft: translate draft-vocab ids to target-vocab ids right after topk.
      if (run_mode != RunMode::kMain && draft_token_map_ != nullptr) {
        [[maybe_unused]] const int64_t bs = sampling_device_parameter.bs;
#ifdef ENABLE_CUDA
        // out[i] = table[out[i]] is a one-entry first-dim gather; stage the mapped row and copy it back so
        // the TP broadcast and D2H copy below both see target-vocab ids (ordered behind the gather on `stream`).
        CUDA_CHECK_LAST_ERROR(llm_kernels::nvidia::GatherFirstDim(
            draft_token_map_, reinterpret_cast<const int*>(dev_out_tokens), bs, static_cast<int64_t>(sizeof(int32_t)),
            device_token_map_buffer_, stream.Get()));
        MemcpyAsync(dev_out_tokens, device_token_map_buffer_, bs * sizeof(uint32_t), MEMCPY_DEVICE_TO_DEVICE, stream);
#elif defined(ENABLE_KUNLUN)
        STATUS_CHECK_FAILURE((IndexSelect1D<int32_t, int32_t>(
            draft_token_map_, draft_token_map_len_, reinterpret_cast<const int32_t*>(dev_out_tokens),
            reinterpret_cast<int32_t*>(device_token_map_buffer_), bs, stream, sampling_device_parameter.device_ctx)));
        // MemcpyAsync wraps xpu_memcpy_async — a DMA submission NOT ordered against the kernel-launch queue — so a DMA
        // copy here could read the scratch before the kernel finishes. Copy back as a kernel (XpuCopy) so it lands in
        // the in-stream kernel FIFO after its producer.
        auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(GetXpuKernelCtxPtr(context_->device.get(), stream));
        if (XpuCopy<int32_t>(xpuctx, reinterpret_cast<const int32_t*>(device_token_map_buffer_),
                             reinterpret_cast<int32_t*>(dev_out_tokens), bs) != 0) {
          STATUS_CHECK_FAILURE(Status(RET_INFER_FAILED, "EAGLE3 d2t map-back XpuCopy failed"));
        }
#else
        // The d2t mapping kernels support CUDA and Kunlun. A pruned draft on another platform would
        // sample out-of-range ids silently, so fail loudly instead.
        KLLM_LOG_ERROR << "EAGLE3 draft vocabulary mapping is not implemented on this platform; refusing to "
                          "return unmapped draft-vocab token ids.";
        STATUS_CHECK_FAILURE(Status(RET_UNDEFINED_REFERENCE, "draft token map unsupported on this platform"));
#endif
      }
    }

    // Speculative decoding needs every TP rank to hold the sampled token: only rank 0 runs topk_sampling, but the
    // others must embed it in the next-token forward. Broadcast rank 0's result to all ranks via the platform
    // collective (NCCL on CUDA, BKCL on Kunlun).
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
    const bool has_multiple_tensor_parallel_ranks = context_->global->GetTensorParallelSize() > 1;
    if (has_multiple_tensor_parallel_ranks && RanksNeedIdenticalSampledTokens()) {
      NCCL_CHECK(ncclBroadcast(dev_out_tokens, dev_out_tokens, sampling_device_parameter.bs, ncclUint32, 0,
                               context_->device->ext->GetNCCLParam().nccl_comm, stream.Get()));
    }
#elif defined(ENABLE_KUNLUN)
    if (context_->global->GetTensorParallelSize() > 1 && context_->global->GetDraftStepNum() > 0) {
      BKCLContext_t bkcl_comm = context_->device->ext->GetBKCLParam().bkcl_comm;
      BKCL_CHECK(bkcl_broadcast(bkcl_comm, dev_out_tokens, dev_out_tokens, sampling_device_parameter.bs, BKCL_INT32, 0,
                                stream.Get()));
    }
#else
    // No collective is wired up on this platform. Rather than let worker ranks embed an unbroadcast (garbage)
    // token in the next-token forward, fail loud when a broadcast would be required.
    if (context_->global->GetTensorParallelSize() > 1 && context_->global->GetDraftStepNum() > 0) {
      KLLM_THROW(
          "Speculative decoding with TP>1 requires broadcasting the sampled token to all ranks, which is not "
          "implemented on this platform.");
    }
#endif
  };

  if (FastPathController::GetInstance().IsEnabledAtStartup()) {
    PROFILE_EVENT_SCOPE(SelectTopkTokens_, fmt::format("SelectTopkTokens_slot{}", slot), rank_);
    run_select();
  } else {
    run_select();
  }
}

#ifdef ENABLE_KUNLUN
void Sampler::WriteRing(size_t slot, const std::vector<int64_t>& cur_req_ids_host,
                        const std::vector<int64_t>& evict_ids_host, Stream& stream) {
  // Build-ahead (Phase 1): rebuild ring `slot` as the persistent per-req union — carry forward the
  // OTHER slot's union (dropping this step's finished reqs so it stays bounded), then upsert this
  // step's tokens — so the next step's XpuReplaceLastToken (reading `slot`) backfills the -1
  // placeholder for EVERY active req, not just those in the immediately-preceding batch. No-op
  // unless the rings were allocated at startup (build-ahead gate) and there is a batch.
  // device_output_tokens_ was written by SelectTopkTokens on this same `stream`; enqueuing
  // XpuWriteRing on it keeps the write ordered after the sampling write (compute-stream FIFO).
  int64_t* ring = GetRingSlot(slot);
  int64_t* prev_ring = GetRingSlot(slot ^ 1u);  // source union (the other ping-pong slot)
  const int64_t ring_capacity = static_cast<int64_t>(device_ring_entry_capacity_);
  const int64_t batch_size = std::min(static_cast<int64_t>(cur_req_ids_host.size()), ring_capacity);
  if (ring == nullptr || prev_ring == nullptr || batch_size <= 0 || device_write_pairs_ == nullptr) {
    return;
  }
  auto* ctx = static_cast<xpytorch::xpu::api::Context*>(GetXpuKernelCtxPtr(context_->device.get(), stream));

  // Stage this step's sampled req_ids as (req_id, 0) stride-2 pairs (the write kernel reads only the
  // req_id half). This is the sampled batch's own req_ids (device_output_tokens_ order), NOT the
  // shared ModelInput cur_batch_pairs which is unsafe under multi-forward-per-step. Synchronous H2D
  // of a handful of int64 — off the transformer-layer fast path.
  // write_pairs_host_ is a member; call WriteRing on the execute thread only.
  write_pairs_host_.assign(2 * batch_size, 0);
  for (int64_t i = 0; i < batch_size; ++i) write_pairs_host_[2 * i] = cur_req_ids_host[i];
  MemcpyAsync(device_write_pairs_, write_pairs_host_.data(), sizeof(int64_t) * 2 * batch_size, MEMCPY_HOST_TO_DEVICE,
              stream);

  int64_t evict_count = 0;
  const int64_t* evict_dev = nullptr;
  if (!evict_ids_host.empty() && device_evict_ids_ != nullptr) {
    evict_count = std::min(static_cast<int64_t>(evict_ids_host.size()), ring_capacity);
    evict_ids_staging_host_.assign(evict_ids_host.begin(), evict_ids_host.begin() + evict_count);
    MemcpyAsync(device_evict_ids_, evict_ids_staging_host_.data(), sizeof(int64_t) * evict_count, MEMCPY_HOST_TO_DEVICE,
                stream);
    evict_dev = device_evict_ids_;
  }

  XpuWriteRing(ctx, ring, prev_ring, device_write_pairs_, device_output_tokens_, evict_dev, evict_count, batch_size,
               ring_capacity);
  EventRecord(sampling_tokens_ready_event_, stream);
}
#endif

bool Sampler::IsCompactPromptScoreBatch(const std::vector<SamplingRequest>& sampling_reqs) const {
  if (!token_id_compact_enabled_ || sampling_reqs.empty()) {
    return false;
  }
  return std::all_of(sampling_reqs.begin(), sampling_reqs.end(), [this](const auto& req) {
    return req.request_target != nullptr &&
           CanUseCompactPromptScore(*req.request_target, req.sampling_config, token_id_compact_enabled_,
                                    req.input_refit_embedding);
  });
}

Status Sampler::LaunchPromptScores(std::vector<SamplingRequest>& sampling_reqs, Stream& stream,
                                   size_t prompt_score_host_slot) {
  if (!token_id_compact_enabled_) {
    return Status(RET_NOT_IMPLEMENTED, "Compact prompt scoring is unavailable for this backend/configuration.");
  }
  float* compact_scores = nullptr;
  size_t compact_capacity = 0;
  size_t required_rows = 0;
  for (auto& req : sampling_reqs) {
    if (req.response == nullptr || req.sampling_result_tokens == nullptr || req.prompt_scores_buf == nullptr ||
        req.logits_custom_length == 0) {
      return Status(RET_INVALID_ARGUMENT, "Compact prompt scoring requires output buffers and non-empty slices.");
    }
    if (compact_scores != nullptr && compact_scores != req.prompt_scores_buf) {
      return Status(RET_INVALID_ARGUMENT, "Prompt-score requests use different compact buffers.");
    }
    compact_scores = req.prompt_scores_buf;
    compact_capacity = req.prompt_scores_capacity;
    const size_t capacity = std::min(compact_capacity, max_prompt_scores_num_);
    if (required_rows > capacity || req.logits_custom_length > capacity - required_rows) {
      return Status(RET_INVALID_ARGUMENT, "Prompt-score rows exceed the compact output capacity.");
    }
    req.prompt_scores_offset = required_rows;
    required_rows += req.logits_custom_length;
  }
  if (required_rows == 0 || required_rows > compact_capacity || required_rows > max_prompt_scores_num_ ||
      host_prompt_scores_ == nullptr) {
    return Status(RET_INVALID_ARGUMENT, "Prompt-score rows exceed the compact output capacity.");
  }

  if (prompt_score_host_slot > 1 || (prompt_score_host_slot == 1 && host_prompt_scores_slot1_ == nullptr)) {
    return Status(RET_INVALID_ARGUMENT, "Prompt-score host slot is unavailable.");
  }
  float* const host_prompt_scores = prompt_score_host_slot == 1 ? host_prompt_scores_slot1_ : host_prompt_scores_;
  Event& ready_event = prompt_score_host_slot == 1 ? prompt_score_ready_event_slot1_ : prompt_score_ready_event_slot0_;
  Event& d2h_done_event =
      prompt_score_host_slot == 1 ? prompt_score_d2h_done_event_slot1_ : prompt_score_d2h_done_event_slot0_;

  EventRecord(ready_event, stream);
  Stream& d2h_stream = context_->device->GetD2HStream();
  StreamWaitEvent(d2h_stream, ready_event);
  MemcpyAsync(host_prompt_scores, compact_scores, required_rows * sizeof(float), MEMCPY_DEVICE_TO_HOST, d2h_stream);
  EventRecord(d2h_done_event, d2h_stream);
  return Status();
}

Status Sampler::FinalizePromptScores(std::vector<SamplingRequest>& sampling_reqs,
                                     const std::function<void()>& output_ready_callback,
                                     size_t prompt_score_host_slot) {
  if (!token_id_compact_enabled_) {
    return Status(RET_NOT_IMPLEMENTED, "Compact prompt scoring is unavailable for this backend/configuration.");
  }
  if (prompt_score_host_slot > 1 || (prompt_score_host_slot == 1 && host_prompt_scores_slot1_ == nullptr)) {
    return Status(RET_INVALID_ARGUMENT, "Prompt-score host slot is unavailable.");
  }
  float* const host_prompt_scores = prompt_score_host_slot == 1 ? host_prompt_scores_slot1_ : host_prompt_scores_;
  Event& d2h_done_event =
      prompt_score_host_slot == 1 ? prompt_score_d2h_done_event_slot1_ : prompt_score_d2h_done_event_slot0_;
  EventSynchronize(d2h_done_event);
  if (output_ready_callback) {
    output_ready_callback();
  }
  for (auto& req : sampling_reqs) {
    PythonTensor& tensor = (*req.response)["logits"];
    tensor.shape = {req.logits_custom_length};
    tensor.dtype = GetTypeString(TYPE_FP32);
    tensor.data.resize(req.logits_custom_length * sizeof(float));
    std::memcpy(tensor.data.data(), host_prompt_scores + req.prompt_scores_offset, tensor.data.size());
    req.sampling_result_tokens->assign(1, 0);
    if (req.logprobs != nullptr) {
      req.logprobs->clear();
    }
  }
  return Status();
}

Status Sampler::LaunchSampling(std::vector<SamplingRequest>& sampling_reqs, Stream& stream,
                               std::vector<std::vector<float>>& probs_output, size_t slot, RunMode run_mode,
                               size_t prompt_score_host_slot, size_t host_token_offset) {
  PROFILE_EVENT_SCOPE(launch_sampling, "Exec.Sampler.LaunchSampling", rank_);
  const size_t score_request_count =
      token_id_compact_enabled_
          ? std::count_if(sampling_reqs.begin(), sampling_reqs.end(),
                          [this](const auto& req) {
                            return req.request_target != nullptr &&
                                   CanUseCompactPromptScore(*req.request_target, req.sampling_config,
                                                            token_id_compact_enabled_, req.input_refit_embedding);
                          })
          : 0;
  if (score_request_count > 0) {
    if (score_request_count != sampling_reqs.size()) {
      return Status(RET_INVALID_ARGUMENT, "Prompt scoring cannot share a batch with ordinary generation.");
    }
    probs_output.clear();
    return LaunchPromptScores(sampling_reqs, stream, prompt_score_host_slot);
  }

  if (std::all_of(sampling_reqs.begin(), sampling_reqs.end(),
                  [](const SamplingRequest& req) { return req.sampling_token_num == 0; })) {
    probs_output.assign(sampling_reqs.size(), {});
    req_id_to_index_.clear();
    EventRecord(sampling_tokens_ready_event_, stream);
    Stream& d2h = context_->device->GetD2HStream();
    StreamWaitEvent(d2h, sampling_tokens_ready_event_);
    EventRecord(sampling_d2h_done_event_, d2h);
    return Status();
  }
  float* device_logits = nullptr;
  SamplingDeviceParameter sampling_device_parameter;
  sampling_device_parameter.device_ctx = GetXpuKernelCtxPtr(context_->device.get(), stream);
#ifdef ENABLE_KUNLUN
  sampling_device_parameter.device_xdnn_ctx = GetDeviceCtxPtr(context_->device.get(), stream);
#endif
  const bool use_bf16_greedy_logits =
      std::any_of(sampling_reqs.begin(), sampling_reqs.end(),
                  [](const SamplingRequest& req) { return req.logits_dtype == TYPE_BF16; });
  if (use_bf16_greedy_logits) {
    const auto rows = GetContiguousGreedyLogitsRows(sampling_reqs);
    device_logits = sampling_reqs.front().logits_buf;
    const bool consistent_storage =
        device_logits != nullptr &&
        std::all_of(sampling_reqs.begin(), sampling_reqs.end(), [device_logits](const SamplingRequest& req) {
          return req.logits_dtype == TYPE_BF16 && req.logits_buf == device_logits;
        });
    if (!rows || !consistent_storage) {
      return Status(RET_INFER_FAILED, "Inconsistent BF16 greedy logits metadata; cannot sample BF16 storage as FP32.");
    }
    const size_t capacity = batch_schedule_config_.max_batch_size * batch_schedule_config_.max_decode_tokens_per_req;
    if (*rows > capacity) return Status(RET_INVALID_ARGUMENT, "BF16 greedy sampling exceeds row capacity");
    sampling_device_parameter.bs = static_cast<int>(*rows);
    sampling_device_parameter.vocab_size_padded = batch_schedule_config_.max_vocab_size;
    sampling_device_parameter.do_sampling = true;
    sampling_device_parameter.logits_dtype = TYPE_BF16;
  } else {
    STATUS_CHECK_RETURN(PrepareDeviceLogitsAndParameter(sampling_reqs, sampling_device_parameter, device_logits, stream,
                                                        slot, run_mode));
  }
  if (host_token_offset > GetOutputTokensCapacity() ||
      sampling_device_parameter.bs > GetOutputTokensCapacity() - host_token_offset) {
    return Status(RET_INVALID_ARGUMENT, "Sampling host token range exceeds capacity.");
  }
  STATUS_CHECK_RETURN(
      SamplingAndCalcLogprobs(sampling_reqs, device_logits, sampling_device_parameter, stream, slot, run_mode));

  // Apply softmax on logits.
  if (sampling_device_parameter.logits_softmax) {
#ifdef ENABLE_CUDA
    CUDA_CHECK_LAST_ERROR(tensorrt_llm::kernels::InvokeAddBiasSoftMax<float>(
        device_logits, nullptr, sampling_device_parameter.device_temperatures, nullptr, nullptr, nullptr, nullptr,
        sampling_device_parameter.bs, 0, 1, sampling_device_parameter.vocab_size_padded,
        sampling_device_parameter.vocab_size_padded, false, true, stream.Get()));
#elif defined(ENABLE_DCU)
    STATUS_CHECK_RETURN(InvokeSamplingSoftmax(
        device_logits, sampling_device_parameter.bs, sampling_device_parameter.vocab_size_padded,
        sampling_device_parameter.device_topPs, sampling_device_parameter.device_temperatures, stream.Get()));
#elif defined(ENABLE_KUNLUN)
    {
      auto* xpuctx = static_cast<xpytorch::xpu::api::Context*>(GetXpuKernelCtxPtr(context_->device.get(), stream));
      const int64_t bs = sampling_device_parameter.bs;
      const int64_t vocab_size = sampling_device_parameter.vocab_size_padded;
      if (sampling_device_parameter.device_temperatures != nullptr) {
        const int ret =
            xpytorch::xpu::api::div_tensor<float>(xpuctx, device_logits, sampling_device_parameter.device_temperatures,
                                                  device_logits, {bs, vocab_size}, {bs, 1});
        if (ret != 0) return Status(RET_RUNTIME_FAILED, fmt::format("Temperature scaling failed ret={}", ret));
      }
      const int ret = XpuSoftmax<float>(xpuctx, device_logits, device_logits, {bs, vocab_size}, /*axis=*/1);
      if (ret != 0) return Status(RET_RUNTIME_FAILED, fmt::format("XpuSoftmax failed ret={}", ret));
    }
#else
    KLLM_THROW("Softmax is not supported on NPU.");
#endif
  }

  if (sampling_device_parameter.max_input_top_logprobs_num > 0 && rank_ == 0) {
    int max_top_num = sampling_device_parameter.max_input_top_logprobs_num;
    std::vector<std::vector<std::pair<int, float>>> input_top_logprobs_res(
        sampling_device_parameter.bs, std::vector<std::pair<int, float>>(max_top_num));
#ifdef ENABLE_CUDA
    CalcInputLogprobs(device_logits, sampling_device_parameter.device_temperatures,
                      sampling_device_parameter.vocab_size_padded, sampling_device_parameter.bs, input_top_logprobs_res,
                      max_top_num);
#elif defined(ENABLE_DCU)
    STATUS_CHECK_RETURN(CalcInputLogprobs(device_logits, sampling_device_parameter.device_temperatures,
                                          sampling_device_parameter.vocab_size_padded, sampling_device_parameter.bs,
                                          input_top_logprobs_res, max_top_num, stream.Get()));
#else
    KLLM_THROW("Input logprobs calculation is not supported on NPU.");
#endif
    for (size_t req_index = 0; req_index < sampling_reqs.size(); ++req_index) {
      auto& sampling_req = sampling_reqs[req_index];
      if (sampling_req.enable_mtp_sampler) {
        KLLM_LOG_WARNING << "MTP sampler not support input_top_logprobs, please set mtp_step_num = 0";
        continue;
      }
      if (sampling_req.input_top_logprobs_num <= 0) {
        continue;
      }
      sampling_req.logprobs->clear();
      if (sampling_req.logits_custom_length <= 0) {
        sampling_req.logprobs->emplace_back();
      } else {
        const size_t row_base = sampling_req.logits_offset;
        for (size_t i = 0; i < sampling_req.logits_custom_length; ++i) {
          sampling_req.logprobs->emplace_back(
              input_top_logprobs_res[row_base + i].begin(),
              input_top_logprobs_res[row_base + i].begin() + sampling_req.input_top_logprobs_num);
        }
      }
    }
  }

#ifdef ENABLE_DCU
  if (rank_ == 0) {
    DebugDumpLogitsTopK(sampling_reqs, use_bf16_greedy_logits, batch_schedule_config_.max_vocab_size, stream);
  }
  if (use_bf16_greedy_logits) {
    uint32_t* dev_out_tokens = GetDeviceOutputTokens(slot);
    if (rank_ == 0) {
      PROFILE_EVENT_SCOPE(SelectTopkTokensBf16_, "SelectTopkTokens.BF16", rank_);
      STATUS_CHECK_RETURN(
          topk_sampling_->RunGreedyBf16(device_logits, dev_out_tokens, sampling_device_parameter, stream));
    }
    if (context_->global->GetTensorParallelSize() > 1 && RanksNeedIdenticalSampledTokens()) {
      NCCL_CHECK(ncclBroadcast(dev_out_tokens, dev_out_tokens, sampling_device_parameter.bs, ncclUint32, 0,
                               context_->device->ext->GetNCCLParam().nccl_comm, stream.Get()));
    }
  } else {
#endif
    SelectTopkTokens(sampling_device_parameter, device_logits, stream, slot, run_mode);
#ifdef ENABLE_DCU
  }
#endif
  probs_output.resize(sampling_reqs.size());
  const size_t selected_probability_count =
      use_bf16_greedy_logits ? 0 : CopyProbsOutput(sampling_reqs, stream, probs_output);

  EventRecord(sampling_tokens_ready_event_, stream);
  Stream& d2h_stream = context_->device->GetD2HStream();
  StreamWaitEvent(d2h_stream, sampling_tokens_ready_event_);
  if (sampling_device_parameter.do_sampling) {
    MemcpyAsync(host_output_tokens_ + host_token_offset, GetDeviceOutputTokens(slot),
                sizeof(uint32_t) * sampling_device_parameter.bs, MEMCPY_DEVICE_TO_HOST, d2h_stream);
  } else {
    std::fill(host_output_tokens_ + host_token_offset,
              host_output_tokens_ + host_token_offset + sampling_device_parameter.bs, 0);
  }
#if defined(ENABLE_CUDA) || defined(ENABLE_DCU)
  if (selected_probability_count > 0) {
    MemcpyAsync(host_probs_, device_prob_, sizeof(float) * selected_probability_count, MEMCPY_DEVICE_TO_HOST,
                d2h_stream);
  }
#elif defined(ENABLE_KUNLUN)
  if (selected_probability_count > 0) {
    MemcpyAsync(host_probs_, device_prob_, sizeof(float) * selected_probability_count, MEMCPY_DEVICE_TO_HOST,
                d2h_stream);
  }
#endif
  EventRecord(sampling_d2h_done_event_, d2h_stream);
  if (host_token_offset != 0) {
    // Deferred DSpark steps reuse the same device output. Protect the in-flight D2H
    // before the next head/sampling launch, without blocking the host thread.
    StreamWaitEvent(stream, sampling_d2h_done_event_);
  }

  return Status();
}

Status Sampler::FinalizeSampling(std::vector<SamplingRequest>& sampling_reqs,
                                 std::vector<std::vector<float>>& probs_output,
                                 const std::function<void()>& output_ready_callback, size_t prompt_score_host_slot) {
  PROFILE_EVENT_SCOPE(finalize_sampling, "Exec.Sampler.FinalizeSampling", rank_);
  if (IsCompactPromptScoreBatch(sampling_reqs)) {
    return FinalizePromptScores(sampling_reqs, output_ready_callback, prompt_score_host_slot);
  }
  CopyProbsOutputToRequests(sampling_reqs, probs_output, output_ready_callback);

  return Status();
}

Status Sampler::Sampling(std::vector<SamplingRequest>& sampling_reqs, Stream& stream, size_t slot, RunMode run_mode) {
  PROFILE_EVENT_SCOPE(Sampling_, fmt::format("Sampling_{}", rank_), rank_);
  std::vector<std::vector<float>> probs_output;
  STATUS_CHECK_RETURN(LaunchSampling(sampling_reqs, stream, probs_output, slot, run_mode));
  return FinalizeSampling(sampling_reqs, probs_output);
}

void Sampler::ApplyTokenBitmaskSelective(float* logits, void* bitmask_data, int vocab_size,
                                         const std::vector<size_t>& logits_offsets, Stream& stream) {
  if (logits_offsets.empty()) return;
  // TODO(ethanyczeng): batch selective rows in one launch; preserve each backend's indices semantics.
  const int bitmask_stride = (vocab_size + kBitsPerInt - 1) / kBitsPerInt;
  KLLM_LOG_DEBUG << "BitmaskSelective parameters: vocab_size=" << vocab_size
                 << ", num_requests=" << logits_offsets.size() << ", bitmask_stride=" << bitmask_stride;

#ifdef ENABLE_CUDA
  // Apply bitmask to each grammar-enabled request individually
  for (size_t i = 0; i < logits_offsets.size(); ++i) {
    float* request_logits = logits + logits_offsets[i] * vocab_size;
    int32_t* request_bitmask = static_cast<int32_t*>(bitmask_data) + i * bitmask_stride;

    // Apply bitmask for single request
    InvokeApplyTokenBitmaskInplace<float>(request_logits, request_bitmask, nullptr, vocab_size, vocab_size,
                                          bitmask_stride, 1, stream.Get());
  }
#elif defined(ENABLE_KUNLUN)
  auto* ctx = static_cast<xdnn::Context*>(GetDeviceCtxPtr(context_->device.get(), stream));
  for (size_t i = 0; i < logits_offsets.size(); ++i) {
    float* request_logits = logits + logits_offsets[i] * vocab_size;
    const int32_t* request_bitmask = static_cast<const int32_t*>(bitmask_data) + i * bitmask_stride;
    XPU_CHECK(XpuApplyTokenBitmaskInplace<float>(ctx, request_logits, request_bitmask, 1, vocab_size, bitmask_stride));
  }
#elif defined(ENABLE_DCU)
  STATUS_CHECK_FAILURE(
      ApplyTokenBitmask(logits, static_cast<const int32_t*>(bitmask_data), vocab_size, logits_offsets, stream.Get()));
#else
  // Other NPU backends do not implement token masks yet.
  KLLM_THROW("ApplyTokenBitmask is not supported on NPU.");
#endif
}
}  // namespace ksana_llm
