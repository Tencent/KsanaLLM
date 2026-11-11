/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include <vector>

#include "configure/context.h"
#include "csrc/kernels/nvidia/others/sglang/main/deepseek_v4/plan.h"
#include "models/deepseek_v4/attention_meta/deepseek_v4_attention_meta.h"
#include "runtime/forward_request.h"

namespace ksana_llm {

// Host 生成 compress/write plan；write 丢掉 position < fa_cached。仅测试与 PreparePrefillPlan 共用。
void AppendPrefillPlans(const std::vector<const ForwardRequest*>& dp_reqs, int compress_ratio, bool is_overlap,
                        std::vector<llm_kernels::nvidia::PrefillPlan>* compress_plans,
                        std::vector<llm_kernels::nvidia::PrefillPlan>* write_plans);

// encoder-replay 首步 skip 前缀没有有效 SWA tail；pd_v2 远程 KV 也不能用 tail-READ 覆盖 slot。
bool ShouldSkipCompressorTailRead(const ForwardRequest& req);

// Prepares per-batch compressor metadata for a single forward step.
// dcp_size/dcp_rank: DCP round-robin ownership for c4/c128 compressed-chunk storage (see
// PrepareOutLoc in the .cpp); pass dcp_size=1 outside DCP.
void PrepareCompressor(const std::vector<ForwardRequest>& forward_reqs, uint32_t attn_dp_group_id,
                       CompressorSharedAttentionMeta& compressor_shared, CompressorAttentionMeta& flash_compressor,
                       CompressorAttentionMeta* paged_compressor, std::shared_ptr<Context> context,
                       bool is_speculative_draft = false, int dcp_size = 1, int dcp_rank = 0,
                       bool dp_grouping = false);

}  // namespace ksana_llm
