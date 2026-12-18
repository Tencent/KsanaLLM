/* Copyright 2026 Tencent Inc. All rights reserved. */
#include "layers/humming_fused_wfp4a4_moe_layer.h"

#include "csrc/kernels/nvidia/moe/humming_fp4_moe_ops/humming_fp4_moe_ops.h"
#include "csrc/kernels/nvidia/moe_utils/moe_utils.h"
#include "csrc/kernels/nvidia/others/humming/ops/wrapper.h"
#include "utils/utils.h"

namespace ksana_llm {
Status HummingFusedWfp4A4MoeLayer::Init(const std::vector<std::any>& parameters, const RuntimeConfig& config,
                                        std::shared_ptr<Context> context, int rank) {
  sparse_quant_ = GetEnvAsPositiveInt("HUMMING_W4A4_INDEXED_SPARSE_QUANT", 1) != 0;
  return HummingGroupedWfp4A4MoeLayer::Init(parameters, config, context, rank);
}

void HummingFusedWfp4A4MoeLayer::RunLocalTokens(void* input, void* output, size_t tokens, const Tensor* w1,
                                                const Tensor* w2, const Meta* first, const Meta* second, bool profile) {
  using namespace llm_kernels::nvidia;
  using namespace llm_kernels::nvidia::moe;
  if (!tokens) return;
  auto stream = context_->device->GetPrimaryComputeStream().Get();
  const int64_t pairs = tokens * params_.expert_topk;
  const int64_t hidden = params_.expert_hidden_size, inter = params_.expert_inter_size;
  const int experts = params_.expert_num_per_node;
  const bool ep = global_expert_para_size_ > 1;
  auto one = SelectGemmMeta(inter * 2, hidden, pairs);
  auto two = SelectGemmMeta(hidden, inter, pairs);
  if (first) one = {first, first->block_m, 0};
  if (second) two = {second, second->block_m, 0};
  KLLM_CHECK_WITH_INFO(
      !require_single_k_slice_ || (one.meta && two.meta && !one.meta->use_stream_k && !two.meta->use_stream_k),
      "Indexed W4A4 requires single-K kernels for both projections");
  auto* ids = static_cast<int32_t*>(ws_.gating.topk_ids);
  struct Alignment {
    int32_t *sorted, *experts, *total, *cumsum;
    int capacity;
  };
  auto carve = [&](int index, int bm) {
    int capacity = pairs + experts * (bm - 1);
    auto* p = static_cast<int32_t*>(ws_.indexed_align[index].base);
    int blocks = (capacity + bm - 1) / bm;
    return Alignment{p, p + capacity, p + capacity + blocks, p + capacity + blocks + 1, capacity};
  };
  auto a = carve(0, one.block_m), b = carve(1, two.block_m);
  if (profile) RecordEvent(Evt::Align1Start, stream);
  if (one.block_m == two.block_m) {
    b = a;
    if (ep)
      InvokeSglMoeAlignBlockSize<int32_t, true>(ids, a.sorted, a.experts, a.total, a.capacity, experts, one.block_m,
                                                pairs, a.cumsum, stream);
    else
      InvokeSglMoeAlignBlockSize<int32_t, false>(ids, a.sorted, a.experts, a.total, a.capacity, experts, one.block_m,
                                                 pairs, a.cumsum, stream);
  } else {
    if (ep)
      InvokeSglMoeAlignBlockSizeMerged<int32_t, true>(ids, a.sorted, a.experts, a.total, b.sorted, b.experts, b.total,
                                                      a.capacity, b.capacity, experts, one.block_m, two.block_m, pairs,
                                                      a.cumsum, b.cumsum, stream);
    else
      InvokeSglMoeAlignBlockSizeMerged<int32_t, false>(ids, a.sorted, a.experts, a.total, b.sorted, b.experts, b.total,
                                                       a.capacity, b.capacity, experts, one.block_m, two.block_m, pairs,
                                                       a.cumsum, b.cumsum, stream);
  }
  if (profile) RecordEvent(Evt::Align1End, stream);
  if (profile) RecordEvent(Evt::Quant1Start, stream);
  InvokeHummingMoeFp4QuantKMajor(static_cast<const __nv_bfloat16*>(input), ws_.fp4.packed_src, ws_.fp4.sf_src, hidden,
                                 tokens, false, 0.f, nullptr, stream);
  if (profile) RecordEvent(Evt::Quant1End, stream);
  cudaMemsetAsync(ws_.kernel.locks, 0, ws_.kernel.locks_size, stream);
  if (profile) {
    RecordEvent(Evt::Gemm1Start, stream);
    perf_stats_->last_gemm1_meta = one.meta;
    perf_stats_->last_moe_block_size_1 = one.block_m;
    perf_stats_->last_moe_block_size_2 = two.block_m;
  }
  humming::humming_moe_gemm(ws_.fp4.packed_src, w1->GetPtr<void>(), ws_.cache.gemm1_output, ws_.fp4.sf_src,
                            w1->weight_scales->GetPtr<void>(), nullptr, nullptr, nullptr, a.sorted, a.experts, a.total,
                            nullptr, nullptr, ws_.kernel.locks, ws_.kernel.tma_descriptors, humming::GemmType::INDEXED,
                            humming_compute_dtype_, tokens, inter * 2, hidden, experts, params_.expert_topk, 32, stream,
                            one.required_block_m, one.meta);
  if (profile) RecordEvent(Evt::Gemm1End, stream);
  if (profile) RecordEvent(Evt::SiluStart, stream);
  if (sparse_quant_) {
    InvokeHummingMoeFp4SiluQuantIndexed(static_cast<const __nv_bfloat16*>(ws_.cache.gemm1_output), ws_.fp4.packed2,
                                        ws_.fp4.sf2, inter, pairs, params_.swiglu_limit, b.sorted, b.total, b.capacity,
                                        stream);
  } else {
    InvokeHummingMoeFp4QuantKMajor(static_cast<const __nv_bfloat16*>(ws_.cache.gemm1_output), ws_.fp4.packed2,
                                   ws_.fp4.sf2, inter, pairs, true, params_.swiglu_limit, ids, stream);
  }
  if (profile) RecordEvent(Evt::SiluEnd, stream);
  cudaMemsetAsync(ws_.kernel.locks, 0, ws_.kernel.locks_size, stream);
  if (profile) {
    RecordEvent(Evt::Quant2Start, stream);
    RecordEvent(Evt::Quant2End, stream);
    RecordEvent(Evt::Gemm2Start, stream);
    perf_stats_->last_gemm2_meta = two.meta;
  }
  // GEMM2's A is already expanded to pair rows: top_k must be one.
  humming::humming_moe_gemm(ws_.fp4.packed2, w2->GetPtr<void>(), ws_.cache.gemm2_output, ws_.fp4.sf2,
                            w2->weight_scales->GetPtr<void>(), nullptr, nullptr, nullptr, b.sorted, b.experts, b.total,
                            nullptr, nullptr, ws_.kernel.locks, ws_.kernel.tma_descriptors, humming::GemmType::INDEXED,
                            humming_compute_dtype_, pairs, hidden, inter, experts, 1, 32, stream, two.required_block_m,
                            two.meta);
  if (profile) RecordEvent(Evt::Gemm2End, stream);
  if (profile) RecordEvent(Evt::MulSumStart, stream);
  InvokeHummingFp4IndexedMulSum(static_cast<const __nv_bfloat16*>(ws_.cache.gemm2_output),
                                static_cast<const float*>(ws_.gating.topk_weights), ids,
                                static_cast<__nv_bfloat16*>(output), tokens, params_.expert_topk, hidden, stream);
  if (profile) RecordEvent(Evt::MulSumEnd, stream);
  if (profile && !defer_perf_flush_) {
    cudaEventSynchronize(events_[static_cast<int>(Evt::MulSumEnd)]);
    perf_stats_->gating_time_ms += ElapsedMs(Evt::GateStart, Evt::GateEnd);
    perf_stats_->align_time_ms += ElapsedMs(Evt::Align1Start, Evt::Align1End);
    perf_stats_->quant_time_ms += ElapsedMs(Evt::Quant1Start, Evt::Quant1End);
    perf_stats_->gemm1_time_ms += ElapsedMs(Evt::Gemm1Start, Evt::Gemm1End);
    perf_stats_->silu_time_ms += ElapsedMs(Evt::SiluStart, Evt::SiluEnd);
    perf_stats_->gemm2_time_ms += ElapsedMs(Evt::Gemm2Start, Evt::Gemm2End);
    perf_stats_->mulsum_time_ms += ElapsedMs(Evt::MulSumStart, Evt::MulSumEnd);
  }
}
}  // namespace ksana_llm
