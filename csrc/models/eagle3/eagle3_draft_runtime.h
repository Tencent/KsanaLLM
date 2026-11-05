/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "layers/assemble_tokens_hidden_layer.h"
#include "layers/copy_layer.h"
#include "models/eagle3/eagle3_decoder_layer.h"
#include "models/llama/llama_model_config.h"
#include "modules/basic/layernorm.h"
#include "modules/basic/linear.h"
#include "utils/tensor.h"

namespace ksana_llm {

struct Eagle3DraftHead {
  std::unique_ptr<Layernorm> norm;
  std::shared_ptr<Linear> lm_head;
};

class Eagle3DraftRuntime {
 public:
  Status Init(LayerCreationContext& target_creation_context, ModelCreationConfig& target_creation_config,
              const Tensor& compress_cos_sin_cache, Eagle3DraftHead& draft_head);

  int GetAuxSlot(int target_layer_idx) const;
  Status CaptureAuxHidden(int slot, const std::vector<Tensor>& residual_buffer);

  // ModelExecutor stages the row base of the current KUNLUN sub-forward here (0 for kContext, the kContext
  // row count for kDecode). All same-step writes (capture, scratch, next chain) key off this so the two
  // sub-forwards do not collide at row 0. CUDA runs a single forward and leaves this 0.
  // UNVERIFIED contract: the kMain capture/chain wrote at this same base (both executor calls stage identical
  // kContext rows; kContext's base stays 0). A refactor breaking either fails no assertion here -- it only
  // shows up as silently degraded EAGLE3 acceptance.
  void SetRowOffset(size_t v) { row_offset_ = v; }

  // Set by the decoder around draft step 0 so both sub-forwards of that step run `fc` over the captured aux
  // hidden; later steps chain from the previous step's output. Resetting the carried kDecode chain base on
  // the true edge scopes it to one draft sequence.
  void SetConsumesAux(bool v) {
    has_unconsumed_aux_hidden_ = v;
    if (v) {
      carried_dec_base_ = 0;
    }
  }

  Status Forward(std::vector<Tensor>& residual_buffer, Tensor& nextn_hidden_idx, bool is_multi_token_forward,
                 ForwardingContext& forwarding_context);

 private:
  Eagle3DraftConfig eagle3_config_;
  std::unique_ptr<LlamaModelConfig> draft_cfg_;
  std::shared_ptr<Eagle3DecoderLayer> layer_;
  std::unique_ptr<AssembleTokensHiddenLayer> gather_layer_;
  // Kernel-based device copy on KUNLUN (DMA MemcpyAsync is unordered against kernels); plain MemcpyAsync elsewhere.
  std::unique_ptr<CopyLayer> copy_layer_;
  // Draft YaRN table: [head_dim, original_max_position_embeddings * factor], inter_data_type.
  Tensor cos_sin_cache_;
  // Prefix-summed M-RoPE section, staged exactly like CommonModel::mrotary_section_tensor_ because the
  // rotary kernel reads it during prefill. Empty unless the draft inherits a multimodal (Qwen3-VL) layout.
  Tensor mrotary_section_tensor_;
  // Holds three different things in sequence within one draft cycle: the target's [T, 3H] aux capture,
  // then the normed embedding buffer, then the chain hidden. After Forward it is the chain hidden.
  Tensor aux_storage_;
  // Widened to max(3H, 2H) because it takes the gather output first and the Llama-MHA 2H
  // attention concat after. Other draft architectures will size this from their own attention input.
  Tensor gathered_storage_;
  // Row base of the current sub-forward within aux_storage_ (see SetRowOffset).
  size_t row_offset_ = 0;
  // The row base the previous draft step wrote its kDecode chain output at. A kDecode chain read cannot use
  // its own row_offset_: the aux step processes full prompts (R_ctx_main rows) while chain steps process one
  // row per request (C rows), so the kDecode base shrinks after step 0. kContext always writes at base 0, so
  // only the kDecode lane needs carrying. Reset per draft sequence by SetConsumesAux(true).
  size_t carried_dec_base_ = 0;
  bool has_unconsumed_aux_hidden_ = false;
};

}  // namespace ksana_llm
