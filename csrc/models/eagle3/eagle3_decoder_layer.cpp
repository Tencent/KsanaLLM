/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/eagle3/eagle3_decoder_layer.h"

#include "fmt/core.h"
#include "models/eagle3/eagle3_draft_config.h"
#include "models/eagle3/eagle3_llama_decoder_layer.h"
#include "utils/logger.h"

namespace ksana_llm {

std::shared_ptr<Eagle3DecoderLayer> CreateEagle3DecoderLayer(const Eagle3DraftConfig& eagle3_config, int layer_idx,
                                                             LayerCreationContext& draft_creation_context,
                                                             ModelCreationConfig& draft_creation_config) {
  if (eagle3_config.architecture == Eagle3Architecture::kLlamaForCausalLMEagle3) {
    return std::make_shared<Eagle3LlamaDecoderLayer>(layer_idx, draft_creation_context, draft_creation_config);
  }
  KLLM_THROW(fmt::format("EAGLE3 draft architecture '{}' is not implemented.",
                         GetEagle3ArchitectureName(eagle3_config.architecture)));
}

}  // namespace ksana_llm
