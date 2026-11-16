/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <unordered_map>
#include <vector>

#include "device/device_utils.h"
#include "models/base/gather_index_builder_interface.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Forward declarations
class Context;
struct ForwardRequest;
class Tensor;

// Builds gather indices for MTP (Multi-Token Prediction) hidden state selection.
//
// Owned by MtpDecoder, which injects it into ModelInput via SetExternalGatherIdxBuilder()
// before the MTP forward step. This removes MTP-specific state (mtp_req_id_to_pos_,
// nextn_hidden_idx_uint64_tensor) from ModelInput.
//
// Usage:
//   1. Main forward:  UpdateMainForward(reqs)  — records each request's starting position
//   2. MTP forward:   BuildGatherIndices(reqs) — builds gather indices from stored positions
//
// The gather tensor (GetGatherTensor()) is then read by AssembleTokensHiddenLayer
// during DeepSeekV4MtpLayer::Forward.
class MtpGatherIndexBuilder : public GatherIndexBuilderInterface {
 public:
  MtpGatherIndexBuilder(const size_t max_token_num, std::shared_ptr<Context> context, int rank);
  ~MtpGatherIndexBuilder();
  MtpGatherIndexBuilder(const MtpGatherIndexBuilder&) = delete;
  MtpGatherIndexBuilder& operator=(const MtpGatherIndexBuilder&) = delete;

  void UpdateMainForward(const std::vector<ForwardRequest>& forward_reqs) override;

  void SetMainRowOffset(size_t row_offset) { main_row_offset_ = row_offset; }

  // LCOV_EXCL_START
  // The four members below are called only from MtpDecoder's boundary capture/replay, whose bodies are
  // excluded for the same reason (unreachable on the CUDA CI). Kept next to their state so the replay path
  // stays readable; see the marker in mtp_decoder.cpp.
  std::unordered_map<int64_t, size_t> CopyPositions() const { return mtp_req_id_to_pos_; }
  void RestorePositions(std::unordered_map<int64_t, size_t> saved) { mtp_req_id_to_pos_ = std::move(saved); }

  // Begin row recorded by the latest main forward, before BuildGatherIndices overwrites it.
  bool GetRecordedBegin(int64_t req_id, size_t* begin) const {
    const auto it = mtp_req_id_to_pos_.find(req_id);
    if (it == mtp_req_id_to_pos_.end() || begin == nullptr) {
      return false;
    }
    *begin = it->second;
    return true;
  }

  // Replace the gather list with one row. Used when that row lives in a 1-token buffer.
  void SetSingleGatherIndex(size_t index);
  // LCOV_EXCL_STOP

  // Build gather indices from the positions recorded in UpdateMainForward.
  // Called from the MTP forward's ParseFromRequests path.
  void BuildGatherIndices(const std::vector<ForwardRequest>& forward_reqs) override;

  // Return the gather index tensor for use by AssembleTokensHiddenLayer.
  // Valid only after BuildGatherIndices has been called.
  Tensor* GetGatherTensor() override;

  // Drop all recorded per-request positions (start of a fresh main forward / scheduling step).
  void Clear() override;

 private:
  size_t max_token_num_;
  size_t main_row_offset_ = 0;
  std::shared_ptr<Context> context_;
  int rank_;

  // Maps request IDs to their starting position in the main forward batch.
  std::unordered_map<int64_t, size_t> mtp_req_id_to_pos_;

  // Device tensor holding the gather indices (UINT64).
  // Shape: [num_gather_entries]. Populated in BuildGatherIndices.
  Tensor nextn_hidden_idx_uint64_tensor_;

  // The upload is asynchronous and the indices are consumed by a kernel on the primary stream, so the
  // host staging vector has to outlive this call: keep it as a grow-only member and let the consumer
  // wait on the upload event instead of blocking the host.
  std::vector<size_t> host_gather_idx_;
#ifdef ENABLE_KUNLUN
  // The H2D upload is not ordered against the consumer kernel by the runtime, so the staging vector above is a
  // member and the consumer waits on this event instead of the host blocking on the H2D stream.
  Event upload_event_{};
  bool upload_event_created_ = false;
#endif
};

}  // namespace ksana_llm
