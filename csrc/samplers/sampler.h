/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <functional>
#include <unordered_map>

#include "configure/environment.h"
#include "models/base/base_model.h"
#include "runtime/sampling_request.h"
#include "samplers/base/base_sampling.h"
#include "samplers/topk/topk_sampling.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// TODO(winminkong): To ensure that the sampling_result_tokens align with the indices of the top log probabilities of
// the output tokens, we will temporarily standardize by computing the top 5 log probabilities. It will be deleted
// later.
constexpr int kMinLogprobsNum = 5;

class Sampler {
 public:
  Sampler(const BatchSchedulerConfig& batch_scheduler_config, const int rank, std::shared_ptr<Context> context);
  ~Sampler();
  // slot: 与 ForwardingContext / NewModelInput 同名槽位编号。慢路径恒为 0。
  // build-ahead 在 0/1 间 ping-pong，使连续两步采样结果落到独立 device buffer。
  // 普通 sampled-token 的 host finalize 在下一步 sampling 前完成。
  // Prompt-score 输出使用下方独立的双 host staging，不复用此 slot 身份。
  // run_mode: 本步采样对应的 forward 模式（来自 NewModelOutput::run_mode）。非 kMain 且已注入
  // draft token map 时，按 draft 词表采样并把结果映射回 target 词表；默认 kMain 保持原行为。
  Status Sampling(std::vector<SamplingRequest>& sampling_reqs, Stream& stream, size_t slot = 0,
                  RunMode run_mode = RunMode::kMain);
  Status LaunchSampling(std::vector<SamplingRequest>& sampling_reqs, Stream& stream,
                        std::vector<std::vector<float>>& probs_output, size_t slot = 0,
                        RunMode run_mode = RunMode::kMain, size_t prompt_score_host_slot = 0,
                        size_t host_token_offset = 0);
  Status FinalizeSampling(std::vector<SamplingRequest>& sampling_reqs, std::vector<std::vector<float>>& probs_output,
                          const std::function<void()>& output_ready_callback = {}, size_t prompt_score_host_slot = 0);
  Status SamplingAndCalcLogprobs(std::vector<SamplingRequest>& sampling_reqs, float* device_logits,
                                 SamplingDeviceParameter& sampling_device_parameter, Stream& stream, size_t slot = 0,
                                 RunMode run_mode = RunMode::kMain);

  // DSpark can retain intermediate D2H results at nonzero offsets without host Finalize.
  // LaunchSampling protects device-buffer reuse with a stream wait; the final ordinary
  // Sampling/Finalize must complete before reading these retained host tokens.
  size_t GetOutputTokensCapacity() const {
    return batch_schedule_config_.max_batch_size * batch_schedule_config_.max_decode_tokens_per_req;
  }
  const uint32_t* GetHostOutputTokensPtr() const { return host_output_tokens_; }

  bool IsCompactPromptScoreBatch(const std::vector<SamplingRequest>& sampling_reqs) const;
  // Prompt-score host slots are independent of the ModelInput/build-ahead slot.
  // Launch records D2H completion; Finalize releases device output before copying
  // the retained host contents into each response.
  Status LaunchPromptScores(std::vector<SamplingRequest>& sampling_reqs, Stream& stream,
                            size_t prompt_score_host_slot = 0);
  Status FinalizePromptScores(std::vector<SamplingRequest>& sampling_reqs,
                              const std::function<void()>& output_ready_callback, size_t prompt_score_host_slot = 0);
  void SamplingParameterToDevice(bool use_top_k, bool use_top_p, bool use_temperature,
                                 SamplingDeviceParameter& sampling_device_parameter, Stream& stream, size_t slot = 0);

  Status PrepareDeviceLogitsAndParameter(std::vector<SamplingRequest>& sampling_reqs,
                                         SamplingDeviceParameter& sampling_device_parameter, float*& device_logits,
                                         Stream& stream, size_t slot = 0, RunMode run_mode = RunMode::kMain);

  // EAGLE3 pruned-draft vocab mapping. The device map (hot_token_id[i] = d2t[i] + i) is injected after weight load;
  // draft-vocab sampled ids are translated to target ids in SelectTopkTokens, before the TP broadcast and the D2H copy.
  void SetDraftTokenMap(const int32_t* dev_table, int64_t table_len) {
    draft_token_map_ = dev_table;
    draft_token_map_len_ = table_len;
  }

#ifndef ENABLE_KUNLUN
  // CUDA: dual-slot ping-pong ring.
  // 双 sampler buffer 是否已分配 slot 1（build-ahead 启用条件之一）。
  bool HasDoubleSlot() const { return device_output_tokens_slot1_ != nullptr; }

  // (req_id, token) 配对 ring：返回 slot 对应 device ring 起始指针。
  // 布局 [count, req_id_0, token_0, req_id_1, token_1, ...]；ReplaceLastTokenKernel 以 prev_slot=cur_slot^1 读取。
  // 仅 build-ahead 启用时分配；未启用返回 nullptr，调用方应跳过 launch。
  int64_t* GetRingSlot(size_t slot) {
    if (slot == 1) return device_ring_slot1_;
    return device_ring_slot0_;
  }

  // 把本步 sampling 输出与 cur_pairs 中的 req_id 配对写入 ring slot（含 count 头部）。
  // SelectTopkTokens 后立即调用，slot 与本步 sampling 一致。ring 未分配时静默 no-op。
  // TP 下仅 rank 0 写入有效采样结果，其余 rank 通过 BroadcastRingSlot 同步。
  void WriteRing(size_t slot, const int64_t* cur_pairs, int batch_size, Stream& stream);

  // TP>1 时把 rank 0 本步 WriteRing 的 slot 广播到组内所有卡，供下一步 ReplaceLastTokenKernel 读取。
  // 所有 TP rank 必须同一步 collective 调用；tp_size==1 或 ring 未分配时 no-op。
  void BroadcastRingSlot(size_t slot, Stream& stream);

  // 暴露 slot 对应 device_output_tokens 指针，供 WriteRingKernel 使用。
  // 慢路径不应调用 slot=1；slot 1 未分配时内部回落 slot 0。
  uint32_t* GetDeviceOutputTokensPtr(size_t slot) { return GetDeviceOutputTokens(slot); }
#else
  // Kunlun: single persistent ring (device_ring_slot1_ aliases device_ring_slot0_).
  // No dual-slot ping-pong: the earlier ping-pong dropped entries under async batch churn
  // (a decode req's -1 placeholder went un-backfilled -> embedding OOB -> XPU -714).
  bool HasDoubleSlot() const { return device_ring_slot1_ != nullptr; }
  int64_t* GetRingSlot(size_t slot) { return slot == 1 ? device_ring_slot1_ : device_ring_slot0_; }

  // Build the persistent per-req union of latest sampled tokens in ring `slot`: carry forward the
  // OTHER slot's (slot ^ 1) union — dropping req_ids in evict_ids_host (this step's finished reqs)
  // — then upsert this step's batch, consuming device_output_tokens_ directly (no D2H). No-op
  // if the ring was not allocated or the batch is empty.
  void WriteRing(size_t slot, const std::vector<int64_t>& cur_req_ids_host, const std::vector<int64_t>& evict_ids_host,
                 Stream& stream);
  void BroadcastRingSlot(size_t slot, Stream& stream);
  uint32_t* GetDeviceOutputTokensPtr(size_t slot) { return GetDeviceOutputTokens(slot); }
#endif

  // Copies the probabilities from the logits buffer to the output vector for each sampling request.
  size_t CopyProbsOutput(std::vector<SamplingRequest>& sampling_reqs, Stream& stream,
                         std::vector<std::vector<float>>& probs_output);

  void ApplyRepetitionPenalty(float* logits, std::vector<int>* input_tokens, const std::vector<int>* forwarding_tokens,
                              const int vocab_size, const float repetition_penalty, Stream& stream);

  void CopyProbsOutputToRequests(std::vector<SamplingRequest>& sampling_reqs,
                                 std::vector<std::vector<float>>& probs_output,
                                 const std::function<void()>& output_ready_callback);

  void GetNgrams(const int ngram_size, const int cur_output_size, const std::vector<int>* output_tokens,
                 NgramDict* ngram_dict);

  void BanRepeatTokens(float* logits, const int ngram_size, const int cur_output_size,
                       const std::vector<int>* output_tokens, NgramDict* ngram_dict, const int vocab_size,
                       Stream& stream);

  void NoRepeatNgramProcessor(float* logits, const int ngram_size, const int input_tokens_size,
                              const std::vector<int>* output_tokens, NgramDict* ngram_dict, const int vocab_size,
                              size_t last_step_token_num, Stream& stream);

  void EncoderNoRepeatNgramProcessor(float* logits, const int ngram_size, const int input_tokens_size,
                                     const std::vector<int>* output_tokens, NgramDict* ngram_dict, const int vocab_size,
                                     Stream& stream);

  void DecoderNoRepeatNgramProcessor(float* logits, const int ngram_size, const int input_tokens_size,
                                     const std::vector<int>* output_tokens, NgramDict* ngram_dict, const int vocab_size,
                                     size_t last_step_token_num, Stream& stream);

  // Apply token bitmask selectively to grammar-enabled requests only
  void ApplyTokenBitmaskSelective(float* logits, void* bitmask_data, int vocab_size,
                                  const std::vector<size_t>& logits_offsets, Stream& stream);

  // Get the next tokens based on logits and the sampling parameters.
  void SelectTopkTokens(const SamplingDeviceParameter& sampling_device_parameter, float* const device_logits,
                        Stream& stream, size_t slot = 0, RunMode run_mode = RunMode::kMain);

 private:
  // TP 下只有 rank 0 采样；其他 rank 也在本地使用采样结果时，需要广播 rank 0 的结果：
  // MTP draft、build-ahead fast path，以及 DFlash2（各 rank 本地 Verify 的结果会作为 draft anchor，
  // 并决定 target 上下文提交行数）。
  bool RanksNeedIdenticalSampledTokens() const;

  // 选取 slot 对应的 device output tokens 起始指针 (slot 1 未分配时回落 slot 0).
  uint32_t* GetDeviceOutputTokens(size_t slot) {
    return (slot == 1 && device_output_tokens_slot1_ != nullptr) ? device_output_tokens_slot1_ : device_output_tokens_;
  }

  // 选取 slot 对应的 device ptr 数组 (slot 1 未分配时回落 slot 0).
  int** GetDeviceOutputTokensPtrs(size_t slot) {
    return (slot == 1 && device_output_tokens_ptrs_slot1_ != nullptr) ? device_output_tokens_ptrs_slot1_
                                                                      : device_output_tokens_ptrs_;
  }

  const BatchSchedulerConfig batch_schedule_config_;
  const int rank_;
  TopkSampling* topk_sampling_{nullptr};
  void* device_buffer_{nullptr};
  uint32_t* device_output_tokens_;

  // EAGLE3 pruned-draft hot-token map draft_vocab id -> target_vocab id. A nullptr falls back to no-op.
  const int32_t* draft_token_map_ = nullptr;
  int64_t draft_token_map_len_ = 0;
  // Staging buffer for the d2t mapping.
  uint32_t* device_token_map_buffer_ = nullptr;

  uint32_t* device_offset_;
  int* device_topKs_;
  float* device_topPs_;
  float* device_temperatures_;
  int** device_output_tokens_ptrs_;
  float* device_repetition_processor_;
#ifdef ENABLE_KUNLUN
  float* device_repetition_workspace_ = nullptr;
  bool* device_repetition_negative_mask_ = nullptr;
#endif
  float* device_prob_;
  float** device_prob_ptrs_;
  // BatchShared 采样 gather：本批 req_id → sampling_reqs 下标。CopyProbsOutput 用它把共享位置的概率行定位到源请求。
  std::unordered_map<int64_t, size_t> req_id_to_index_;
  RandState* device_curandstates_{nullptr};
  // Pinned host destinations for the asynchronous sampled-token and selected-probability D2H copies.
  uint32_t* host_output_tokens_{nullptr};
  float* host_probs_{nullptr};
  float* host_prompt_scores_{nullptr};
  float* host_prompt_scores_slot1_{nullptr};
  Event prompt_score_ready_event_slot0_;
  Event prompt_score_ready_event_slot1_;
  Event prompt_score_d2h_done_event_slot0_;
  Event prompt_score_d2h_done_event_slot1_;
  size_t max_prompt_scores_num_{0};
  bool token_id_compact_enabled_{false};

  // LaunchSampling records device sampling and D2H completion. Build-ahead
  // WriteRing re-records the ready event before the ModelInput slot is released.
  // FinalizeSampling is the only host wait point.
  Event sampling_tokens_ready_event_;
  Event sampling_d2h_done_event_;

#ifdef ENABLE_KUNLUN
  // Identity int64 slot_map [0,1,...,max_logits_num), allocated once in the ctor.
  // Used by build-ahead WriteRing.
  int64_t* device_identity_slot_map_ = nullptr;

  // Build-ahead (Phase 1) single persistent ring buffer, [1 + 2*max_batch_size] int64, layout
  // [count, req_id_0, token_0, ...]. Allocated and zeroed only when IsEnabledAtStartup() —
  // nullptr otherwise. device_ring_slot1_ aliases device_ring_slot0_ (single in-place ring,
  // NOT dual-slot ping-pong: the earlier ping-pong dropped entries under async batch churn
  // -> -1 placeholder un-backfilled -> XPU -714).
  int64_t* device_ring_slot0_ = nullptr;
  int64_t* device_ring_slot1_ = nullptr;
  size_t device_ring_capacity_ = 0;        // per-slot length in int64 elements (1 + 2*ring_entry_capacity)
  size_t device_ring_entry_capacity_ = 0;  // max (req_id, token) entries per slot (= 2*max_batch_size)
  // Staging buffer for this step's finished req_ids, H2D'd into device_evict_ids_ inside WriteRing so
  // the union carry-forward can drop them. Sized ring_entry_capacity (>= any single step's finish set).
  int64_t* device_evict_ids_ = nullptr;
  // Staging buffer for THIS step's sampled req_ids, laid out as (req_id, 0) stride-2 pairs so the
  // write_ring kernel (which reads cur_pairs[2*i]) consumes them unchanged. H2D'd inside WriteRing
  // from cur_req_ids_host. Sized 2*ring_entry_capacity int64.
  int64_t* device_write_pairs_ = nullptr;
  // Host staging for WriteRing MemcpyAsync. Locals would be freed while the DMA
  // is still in flight on the compute stream.
  std::vector<int64_t> write_pairs_host_;
  std::vector<int64_t> evict_ids_staging_host_;
  // Build-ahead slot-1 mirrors. Kunlun uses a single persistent ring (slot1 aliases slot0), so these
  // stay null here and the device accessors fall back to slot0/base.
  void* device_buffer_slot1_{nullptr};
  uint32_t* device_output_tokens_slot1_{nullptr};
  int** device_output_tokens_ptrs_slot1_{nullptr};
#else
  // build-ahead 双实例：slot 1 独立 buffer；慢路径不分配，对原路径零影响。
  // 物理隔离 device 数据，避免相邻 step sampling 互相覆盖。
  void* device_buffer_slot1_{nullptr};
  uint32_t* device_output_tokens_slot1_{nullptr};
  int** device_output_tokens_ptrs_slot1_{nullptr};

  // (req_id, token) 配对 ring buffer，各 slot 独立。布局 int64[1 + 2 * max_batch_size]。
  // 仅 build-ahead 启用时分配；否则 nullptr。
  int64_t* device_ring_slot0_{nullptr};
  int64_t* device_ring_slot1_{nullptr};
  size_t device_ring_capacity_{0};  // 已分配槽长度 (int64 元素数), 即 1 + 2*max_batch_size
#endif
  std::vector<int> host_topKs_;
  std::vector<float> host_topPs_;
  std::vector<float> host_temperatures_;
  // Cache of the last H2D-uploaded slice [0..last_uploaded_bs_). When
  // SamplingParameterToDevice sees the same values as last step, we skip the
  // H2D — sampling configs almost never change mid-generation. The dirty
  // flags force at least one upload before use.
  std::vector<int> last_uploaded_topKs_;
  std::vector<float> last_uploaded_topPs_;
  std::vector<float> last_uploaded_temperatures_;
  bool topKs_dirty_ = true;
  bool topPs_dirty_ = true;
  bool temperatures_dirty_ = true;
  std::vector<const float*> host_logits_;

  // The context
  std::shared_ptr<Context> context_;
  std::vector<float> repetition_penalties_;
  std::vector<float> norepeat_ngrams_;
};

}  // namespace ksana_llm
