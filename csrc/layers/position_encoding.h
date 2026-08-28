/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

namespace ksana_llm {

// The positional encoding. Split out of attention_layer.h so LayerCreationContext
// does not pull rotary_embedding / alibi CUDA headers.
enum PositionEncoding { LEARNED_ABSOLUTE = 0, ROPE = 1, ALIBI = 2, NO_ROPE = 3 };

}  // namespace ksana_llm
