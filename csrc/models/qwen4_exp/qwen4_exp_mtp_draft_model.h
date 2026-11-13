/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "device/device_utils.h"
#include "layers/hyper_connection_layer.h"
#include "models/base/buffer_manager.h"
#include "models/base/draft_model_interface.h"
#include "models/base/forwarding_context.h"
#include "models/qwen4_exp/qwen4_exp_mtp_layer.h"
#include "utils/logger.h"

namespace ksana_llm {

// Qwen4-Exp draft model: round-robin over the nextn MTP layers, plus the MTP
// tail squeeze.  After the decoder layer leaves the output bank [T, hc*hs] in
// the residual, ForwardMhcNormLmHead runs the mtp hyper_connection_mixer mix
// (no combine — `mtp.hyper_connection_mixer.*`, use_combine=False) into
// [T, hs]; the lm head itself runs in CommonModel::LmHeadPost (MtpDecoder
// Step 5) or CommonModel::LmHead (engine kNextN path, via the model's LmHead
// override).  There is no mtp.norm.weight in this checkpoint (POST_NORM).
class Qwen4ExpMtpDraftModel : public DraftModelInterface {
 public:
  Qwen4ExpMtpDraftModel(std::unordered_map<int, std::shared_ptr<class Qwen4ExpMtpLayer>>* nextn_layers,
                        int16_t lower_nextn_layer_idx, int16_t upper_nextn_layer_idx,
                        std::shared_ptr<HyperConnectionLayer> mtp_mixer, const Tensor* mtp_mixer_hc_norm_w,
                        const Tensor* mtp_mixer_w_down, const Tensor* mtp_mixer_w_up,
                        TensorBuffer* hc_normed_buffer)
      : nextn_layers_(nextn_layers),
        nextn_layer_idx_(lower_nextn_layer_idx),
        lower_nextn_layer_idx_(lower_nextn_layer_idx),
        upper_nextn_layer_idx_(upper_nextn_layer_idx),
        mtp_mixer_(std::move(mtp_mixer)),
        mtp_mixer_hc_norm_w_(mtp_mixer_hc_norm_w),
        mtp_mixer_w_down_(mtp_mixer_w_down),
        mtp_mixer_w_up_(mtp_mixer_w_up),
        hc_normed_buffer_(hc_normed_buffer) {
    KLLM_LOG_INFO << "Qwen4-Exp MTP draft model created with " << nextn_layers_->size()
                  << " MTP layers, layer range [" << lower_nextn_layer_idx_ << ", " << upper_nextn_layer_idx_ << "]";
  }

  ~Qwen4ExpMtpDraftModel() override = default;

  Status ForwardLayer(std::vector<Tensor>& residual_buffer, ForwardingContext& forwarding_context) override {
    if (nextn_layers_->empty()) {
      return Status(RET_INVALID_ARGUMENT, "No MTP layers available");
    }

    auto it = nextn_layers_->find(nextn_layer_idx_);
    if (it == nextn_layers_->end()) {
      return Status(RET_INVALID_ARGUMENT, "MTP layer not found");
    }

    STATUS_CHECK_RETURN(it->second->Forward(residual_buffer, forwarding_context));

    nextn_layer_idx_++;
    if (nextn_layer_idx_ > upper_nextn_layer_idx_) {
      nextn_layer_idx_ = lower_nextn_layer_idx_;
    }

    return Status();
  }

  // Squeeze the MTP output bank through the mtp mixer: [T, hc*hs] -> [T, hs]
  // written back into the residual (mixed staged via hidden_buffer_0).
  Status ForwardMhcNormLmHead(std::vector<Tensor>& residual_buffer, std::shared_ptr<BaseWeight>& base_weight,
                              ForwardingContext& forwarding_context) override {
    if (mtp_mixer_ == nullptr || residual_buffer.empty()) {
      return Status();
    }
    CREATE_BUFFER_SCOPE(hidden_buffer_tensors_0, forwarding_context.GetForwardingBuffers()->hidden_buffer_0);
    CREATE_BUFFER_SCOPE(hc_normed_tensors, hc_normed_buffer_);
    STATUS_CHECK_RETURN(mtp_mixer_->ForwardMix(&residual_buffer[0], mtp_mixer_hc_norm_w_, mtp_mixer_w_down_,
                                               mtp_mixer_w_up_, &hc_normed_tensors[0],
                                               &hidden_buffer_tensors_0[0]));
    // hidden_buffer_tensors_0[0] now holds the mixed [T, hs] logits input.
    const size_t bytes = hidden_buffer_tensors_0[0].GetTotalBytes();
    MemcpyAsync(residual_buffer[0].GetPtr<void>(), hidden_buffer_tensors_0[0].GetPtr<void>(), bytes,
                MEMCPY_DEVICE_TO_DEVICE, forwarding_context.GetContext()->device->GetPrimaryComputeStream());
    residual_buffer[0].shape = hidden_buffer_tensors_0[0].shape;
    residual_buffer[0].dtype = hidden_buffer_tensors_0[0].dtype;
    return Status();
  }

 private:
  std::unordered_map<int, std::shared_ptr<Qwen4ExpMtpLayer>>* nextn_layers_;  // non-owning reference
  int16_t nextn_layer_idx_;
  int16_t lower_nextn_layer_idx_;
  int16_t upper_nextn_layer_idx_;

  std::shared_ptr<HyperConnectionLayer> mtp_mixer_;
  const Tensor* mtp_mixer_hc_norm_w_;
  const Tensor* mtp_mixer_w_down_;
  const Tensor* mtp_mixer_w_up_;
  TensorBuffer* hc_normed_buffer_;
};

}  // namespace ksana_llm
