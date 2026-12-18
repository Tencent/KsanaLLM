/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "configure/dflash_config.h"
#include "models/base/forwarding_context.h"
#include "models/base/layer_creation_context.h"
#include "models/communicator/tp_communicator.h"
#include "modules/attention/multihead_attention.h"
#include "modules/basic/add_norm.h"
#include "modules/basic/fuse_pre_attention_add_norm.h"
#include "runtime/speculative/dflash/dflash_grouped_conv_module.h"
#include "runtime/speculative/dflash/dflash_mlp.h"

namespace ksana_llm {

// Scratch shared by every DFlash decoder layer.  Keeping it outside the layer
// is important: the intermediate width is large and allocating one copy per
// layer would multiply the draft model's memory footprint.
struct DFlashDecoderWorkspace {
  Tensor residual;
  Tensor hidden_a;
  Tensor hidden_b;
  Tensor reduce;
  Tensor reduced;
  Tensor conv_delta;
  Tensor mlp_gate_up;
  Tensor mlp_activated;
};

Status ValidateDFlashDecoderWorkspace(const DFlashConfig& config, size_t tensor_parallel_size, size_t token_num,
                                      const DFlashDecoderWorkspace& workspace);

// One DFlash2 decoder layer, matching the exported SGLang/PyTorch order:
//   add+input_norm -> attention_conv.prepare -> attention -> .finish
//   -> add+post_attention_norm -> mlp_conv.prepare -> MLP -> .finish.
// The MLP result is deliberately not added to residual here; the following
// layer consumes it in its fused input add+norm (or the model finalizes it).
class DFlashDecoderLayer {
 public:
  DFlashDecoderLayer(size_t layer_idx, const DFlashConfig& config, LayerCreationContext& creation_context,
                     ModelCreationConfig& model_creation_config);

  Status Forward(std::vector<Tensor>& hidden_states, std::vector<Tensor>& residual, DFlashDecoderWorkspace& workspace,
                 bool add_input_to_residual, bool is_multi_token_forward, ForwardingContext& forwarding_context);

 private:
  DFlashConfig config_;
  size_t layer_idx_ = 0;
  size_t hidden_size_ = 0;
  size_t local_intermediate_size_ = 0;
  size_t conv_delta_size_ = 0;
  size_t local_kv_heads_ = 0;
  size_t head_dim_ = 0;

  std::shared_ptr<FusePreAttentionAddNorm> input_add_norm_;
  std::shared_ptr<AddNorm> post_attention_add_norm_;
  std::shared_ptr<MultiHeadAttention> attention_;
  std::unique_ptr<DFlashGroupedConvModule> attention_conv_;
  std::unique_ptr<DFlashMlp> mlp_;
  std::unique_ptr<DFlashGroupedConvModule> mlp_conv_;
  std::shared_ptr<TpCommunicator> tp_comm_;
};

}  // namespace ksana_llm
