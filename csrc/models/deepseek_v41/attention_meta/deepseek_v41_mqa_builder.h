/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include "models/base/attention_meta/attention_meta_builder.h"
#include "models/deepseek_v41/attention_meta/deepseek_v41_attention_meta.h"

namespace ksana_llm {

// Prepares per-batch V4.1 MQA metadata for the flash (prefill) path.
void PrepareMqaV41Flash(MqaV41AttentionMeta& mqa_meta, MqaV41SharedAttentionMeta& mqa_shared,
                        const FlashAttentionMeta& flash_meta, const AttentionBuilderConfig& config);

// Prepares per-batch V4.1 MQA metadata for the paged (decode) path.
void PrepareMqaV41Paged(MqaV41AttentionMeta& mqa_meta, MqaV41SharedAttentionMeta& mqa_shared,
                        const PagedAttentionMeta& paged_meta, const AttentionBuilderConfig& config);

}  // namespace ksana_llm
