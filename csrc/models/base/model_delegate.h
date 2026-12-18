/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "device/device_types.h"
#include "utils/status.h"

namespace ksana_llm {

// Forward declarations
class Tensor;
class ForwardingContext;
class BaseWeight;
struct ForwardRequest;
class HiddenUnitDeviceBuffer;

enum class HiddenStateSaveStage { kBeforeHeadFold, kBeforeHeadNorm, kAfterHeadNorm };

// Narrow delegation interface for speculative decoders (e.g., MtpDecoder)
// to invoke model operations without depending on the concrete CommonModel type.
//
// Implemented by CommonModel via multiple inheritance.
// MtpDecoder receives a ModelDelegate* at construction and delegates model-level
// operations (embed, forward, LmHead, hidden buffer save) through this interface,
// keeping the decoder independent of the specific model implementation.
class ModelDelegate {
 public:
  virtual ~ModelDelegate() = default;

  virtual DataType GetLogitsDtype() const { return TYPE_FP32; }

  // Additional backend serialization requirement; pipeline serialization is handled by the caller.
  virtual bool RequiresSerializedMtpForward() const { return false; }

  // Stop on failed MTP computation when its output is required by the backend.
  // Other models retain the upstream behavior for an unsuccessful draft step.
  virtual bool RequiresSuccessfulMtpForward() const { return false; }

  // Expose the forwarding context for MTP buffer and metadata access.
  virtual ForwardingContext* GetForwardingContext() { return nullptr; }

  // Set the hidden unit buffer (shared across main forward and MTP steps).
  virtual void SetHiddenUnitBufferTensors(HiddenUnitDeviceBuffer* hidden_unit) {}

  // Get the residual buffer tensors for the current forward step.
  virtual std::vector<Tensor>& GetHiddenUnitBufferTensors(ForwardingContext& forwarding_context) {
    static std::vector<Tensor> empty;
    return empty;
  }

  // GPU embedding lookup for draft tokens. emb_output is the embedding output tensor, owned by
  // the caller (residual_buffer or a staging scratch buffer).
  virtual Status EmbedTokensUseGpu(Tensor&, ForwardingContext&, Tensor& emb_output) { return Status(); }

  virtual Status ExecuteMtpDraftLayer(ForwardingContext&, const std::function<Status()>& execute_eager) {
    return execute_eager();
  }

  // Save hidden only when the model's configured save stage matches this point in the pipeline.
  virtual Status SaveHiddenState(ForwardingContext& forwarding_context, HiddenStateSaveStage stage) { return Status(); }

  // Post-LmHead: assemble -> lm_head -> reduce_sum -> all_gather -> cast -> logits.
  virtual Status LmHeadPost(ForwardingContext& forwarding_context, std::shared_ptr<BaseWeight>& base_weight,
                            std::vector<ForwardRequest>& forward_reqs, bool assemble_already_done,
                            std::vector<Tensor>& hidden_buffer_tensors_0) {
    return Status();
  }

  // EAGLE3: mark whether the next draft sub-forward consumes the target's freshly-captured aux hidden (the
  // first draft step of a scheduling step) versus chaining from the previous draft step's own output. Set
  // once per draft sequence by the decoder so both the kContext and kDecode sub-forwards of step 0 agree;
  // moving this out of the per-sub-forward runtime is what keeps the KUNLUN stage split from flipping it
  // mid-step. Default no-op; overridden by DeepSeekV3Model when an EAGLE3 draft runtime is present.
  virtual void SetDraftConsumesAux(bool /*consumes_aux*/) {}
};

}  // namespace ksana_llm
