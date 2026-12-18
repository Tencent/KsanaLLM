/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "runtime/speculative/mtp/mtp_gather_index_builder.h"

#include <string>

#include "configure/context.h"
#include "profiler/profile_event.h"
#include "runtime/forward_request.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/tensor.h"

namespace ksana_llm {

MtpGatherIndexBuilder::MtpGatherIndexBuilder(const size_t max_token_num, std::shared_ptr<Context> context, int rank)
    : max_token_num_(max_token_num), context_(context), rank_(rank) {
  nextn_hidden_idx_uint64_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT64, {max_token_num_});
#ifdef ENABLE_KUNLUN
  // Disable timing: the event only orders the upload against the consumer kernel.
  EventCreateWithFlags(&upload_event_, EVENT_DISABLE_TIMING);
  upload_event_created_ = true;
#endif
}

MtpGatherIndexBuilder::~MtpGatherIndexBuilder() {
#ifdef ENABLE_KUNLUN
  if (upload_event_created_) {
    EventDestroy(upload_event_);
    upload_event_created_ = false;
  }
#endif
}

void MtpGatherIndexBuilder::UpdateMainForward(const std::vector<ForwardRequest>& forward_reqs) {
  PROFILE_EVENT_SCOPE(MtpGatherIndexBuilder_UpdateMainForward, "MtpGatherIndexBuilder_UpdateMainForward", rank_);
  // In-place, no swap. On KUNLUN the kMain forward is split into a kContext then a kDecode sub-forward, each
  // calling this once with disjoint req_ids; swapping in a fresh map would drop the earlier stage's positions.
  // GLM appends stage spans into one hidden buffer; Eagle3 keeps the default stage-local base.
  size_t total_len = main_row_offset_;
  for (const auto& req : forward_reqs) {
    const size_t input_ids_len = req.GetInputIdsLength();
    mtp_req_id_to_pos_[req.req_id] = total_len;
    total_len += input_ids_len;
  }
  // 取证用：主 forward 记录完之后 map 应非空（本轮就是靠它和 BuildGatherIndices 的 begin 判断
  // 「MTP 第二轮是否会从 begin=0 取错行」）。DEBUG 级别，默认 INFO 不输出。
  KLLM_LOG_DEBUG << "mtp pos after main forward: map_size=" << mtp_req_id_to_pos_.size()
                 << ", reqs=" << forward_reqs.size() << ", total_len=" << total_len;
}

void MtpGatherIndexBuilder::BuildGatherIndices(const std::vector<ForwardRequest>& forward_reqs) {
  PROFILE_EVENT_SCOPE(MtpGatherIndexBuilder_BuildGatherIndices, "MtpGatherIndexBuilder_BuildGatherIndices", rank_);
  std::vector<size_t>& mtp_hidden_gather_idx = host_gather_idx_;
  mtp_hidden_gather_idx.clear();
  mtp_hidden_gather_idx.reserve(forward_reqs.size());
  // In-place, per-stage 0-based (mirrors UpdateMainForward). Read each req's recorded begin BEFORE overwriting
  // it with the last-row position this step produces, so the next draft step chains from this step's output.
  size_t total_len = 0;
  std::string begin_idxs;  // 取证用：本步每个 req 采用的起点，step0 不应全为 0（batch>1 时）
  for (const auto& req : forward_reqs) {
    const size_t input_ids_len = req.GetInputIdsLength();
    const size_t begin_idx = mtp_req_id_to_pos_[req.req_id];
    begin_idxs += (begin_idxs.empty() ? "" : ",") + std::to_string(begin_idx);
    for (size_t idx = begin_idx; idx < begin_idx + input_ids_len; ++idx) {
      mtp_hidden_gather_idx.emplace_back(idx);
    }
    mtp_req_id_to_pos_[req.req_id] = total_len + input_ids_len - 1;
    total_len += input_ids_len;
  }
  KLLM_LOG_DEBUG << "mtp gather build: reqs=" << forward_reqs.size() << ", map_size=" << mtp_req_id_to_pos_.size()
                 << ", begin_idxs=[" << begin_idxs << "], gather_idx_size=" << mtp_hidden_gather_idx.size();

  nextn_hidden_idx_uint64_tensor_.shape = {mtp_hidden_gather_idx.size()};
  MemcpyAsync(nextn_hidden_idx_uint64_tensor_.GetPtr<void>(), mtp_hidden_gather_idx.data(),
              mtp_hidden_gather_idx.size() * sizeof(size_t), MEMCPY_HOST_TO_DEVICE,
              context_->device->GetSpeculativeMetadataStream());
#ifdef ENABLE_KUNLUN
  // Order the consumer instead of blocking the host: the staging vector is now a member, and the NextN gather
  // kernel runs on the primary stream, which waits on this upload.
  EventRecord(upload_event_, context_->device->GetSpeculativeMetadataStream());
  StreamWaitEvent(context_->device->GetPrimaryComputeStream(), upload_event_);
#endif
  KLLM_LOG_DEBUG << "mtp_hidden_gather_idx: " << mtp_hidden_gather_idx;
}

// LCOV_EXCL_START
// Sole caller is MtpDecoder::ReplayNextnBoundaries, which is itself excluded (see mtp_decoder.cpp).
void MtpGatherIndexBuilder::SetSingleGatherIndex(size_t index) {
  host_gather_idx_.assign(1, index);
  nextn_hidden_idx_uint64_tensor_.shape = {1};
  MemcpyAsync(nextn_hidden_idx_uint64_tensor_.GetPtr<void>(), host_gather_idx_.data(), sizeof(size_t),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetSpeculativeMetadataStream());
#ifdef ENABLE_KUNLUN
  if (upload_event_created_) {
    EventRecord(upload_event_, context_->device->GetSpeculativeMetadataStream());
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), upload_event_);
  }
#endif
}
// LCOV_EXCL_STOP

void MtpGatherIndexBuilder::Clear() {
  mtp_req_id_to_pos_.clear();
  main_row_offset_ = 0;
}

Tensor* MtpGatherIndexBuilder::GetGatherTensor() { return &nextn_hidden_idx_uint64_tensor_; }

}  // namespace ksana_llm
