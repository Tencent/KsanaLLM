/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/communicator/dcp_communicator.h"

#include <fmt/format.h>

#include <vector>

#include "device/device_utils.h"
#include "utils/logger.h"

#ifdef ENABLE_CUDA
#  include <cuda_bf16.h>
#  include <cuda_fp16.h>

#  include "device/nvidia/nccl_utils.h"
#  include "kernels/nvidia/kernel_wrapper.h"
#  include "layers/nvidia/dcp_attention_combine.h"
#  include "layers/nvidia/dcp_topk_merge.h"
#endif

namespace ksana_llm {

DcpCommunicator::DcpCommunicator(const RuntimeConfig& runtime_config, std::shared_ptr<Context> context)
    : context_(context) {
#ifdef ENABLE_CUDA
  inter_data_type_ = runtime_config.inter_data_type;
  EventCreateWithFlags(&comm_finish_event_, EVENT_DISABLE_TIMING);
  nccl_all_gather_layer_ = std::make_shared<NcclAllGatherLayer>();
  nccl_all_gather_layer_->Init({}, runtime_config, context_, context_->device->GetDeviceId());
  nccl_reduce_scatter_layer_ = std::make_shared<NcclReduceScatterLayer>();
  nccl_reduce_scatter_layer_->Init({}, runtime_config, context_, context_->device->GetDeviceId());
#endif
}

DcpCommunicator::~DcpCommunicator() {
#ifdef ENABLE_CUDA
  EventDestroy(comm_finish_event_);
#endif
}

void DcpCommunicator::Reserve(int dcp_size, size_t max_tokens, size_t num_expanded_heads, size_t head_dim_qk,
                              size_t head_dim_v, size_t index_topk, size_t max_topk_tokens) {
#ifdef ENABLE_CUDA
  if (index_topk > 0) {
    const size_t topk_tokens = max_topk_tokens > 0 ? max_topk_tokens : max_tokens;
    gathered_topk_raw_indices_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT32,
                                        {static_cast<size_t>(dcp_size) * topk_tokens, index_topk});
    gathered_topk_scores_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
                                   {static_cast<size_t>(dcp_size) * topk_tokens, index_topk});
  }
  // Byte-capacity scratch, reused across decode steps: the row/head counts an actual step uses are
  // re-derived from the caller's tensor shapes on every call, so a narrower step never needs a
  // resize. Reserved unconditionally (even with dcp_size <= 1) so callers need no special-case
  // sizing; nothing is ever read when DCP is disabled.
  gathered_lse_ = Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_FP32,
                         {static_cast<size_t>(dcp_size) * max_tokens, num_expanded_heads});
  // Sized for the widest of the two head dims (q_nope's kv_lora_rank is the larger one in MLA); only
  // head_dim_v of each row is ever written before the ReduceScatter consumes it.
  const size_t widest_head_dim = std::max(head_dim_qk, head_dim_v);
  rescaled_output_head_major_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_, {max_tokens * num_expanded_heads, widest_head_dim});
  scattered_output_head_major_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
             {max_tokens * num_expanded_heads / static_cast<size_t>(dcp_size), widest_head_dim});
  // Staging for the along-dim1 Query AllGather: [dcp_size, max_tokens, heads_per_rank * widest_dim].
  const size_t heads_per_rank = num_expanded_heads / static_cast<size_t>(dcp_size);
  q_gather_permute_buf_ = Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
                                 {static_cast<size_t>(dcp_size) * max_tokens, heads_per_rank * widest_head_dim});
  reserved_ = true;
#endif
}

Status DcpCommunicator::GatherQueryForDcp(Tensor& local_q_nope, Tensor& local_q_pe, Tensor& gathered_q_nope,
                                          Tensor& gathered_q_pe, size_t num_tokens, size_t num_heads_per_rank,
                                          size_t head_dim_qk_nope, size_t head_dim_qk_rope) {
#ifdef ENABLE_CUDA
  const NCCLSubComm& dcp_comm = context_->device->ext->GetNCCLParam().dcp_comm;
  // DCP stays identity-sized (comm nullptr, world_size 1) while it is disabled: the local Query
  // already is the full head set, nothing to gather.
  if (dcp_comm.comm == nullptr || dcp_comm.world_size <= 1) {
    gathered_q_nope = local_q_nope;
    gathered_q_pe = local_q_pe;
    return Status();
  }

  // Along-dim1 AllGather: local [num_tokens, heads_per_rank * dim] flattens each rank's head block
  // into one contiguous column range, and the layer's built-in permute lands rank i's block at
  // columns [i * heads_per_rank * dim, (i+1) * ...) -- i.e. the exact [num_tokens,
  // num_expanded_heads, dim] head-major-by-rank layout the later ReduceScatter splits back out.
  // The layer writes the raw gather into permute_buf and then permutes it into `output`, so
  // permute_buf must be a separate buffer (see q_gather_permute_buf_'s comment).
  Tensor local_q_nope_2d = local_q_nope;
  Tensor local_q_pe_2d = local_q_pe;
  local_q_nope_2d.shape = {num_tokens, num_heads_per_rank * head_dim_qk_nope};
  local_q_pe_2d.shape = {num_tokens, num_heads_per_rank * head_dim_qk_rope};

  const size_t expanded_heads = num_heads_per_rank * static_cast<size_t>(dcp_comm.world_size);
  gathered_q_nope.shape = {num_tokens, expanded_heads, head_dim_qk_nope};
  gathered_q_pe.shape = {num_tokens, expanded_heads, head_dim_qk_rope};

  // Both gathers reuse the same staging buffer: they run back to back on the same stream, and each
  // one's permute reads the staging contents out before the next gather overwrites them.
  Tensor permute_buf = q_gather_permute_buf_;
  const size_t widest_dim = std::max(head_dim_qk_nope, head_dim_qk_rope);
  permute_buf.shape = {static_cast<size_t>(dcp_comm.world_size) * num_tokens, num_heads_per_rank * widest_dim};

  STATUS_CHECK_RETURN(nccl_all_gather_layer_->Forward(&local_q_nope_2d, &gathered_q_nope, &permute_buf, {}, &dcp_comm));
  // Skip PE gather when head_dim_qk_rope == 0 (V4 MQA pure-nope: no RoPE component).
  // Calling AllGather with w_per=0 would invoke InvokePermute on a zero-element tensor,
  // producing blocks_per_grid=0 which is an invalid CUDA kernel launch configuration.
  if (head_dim_qk_rope > 0) {
    STATUS_CHECK_RETURN(nccl_all_gather_layer_->Forward(&local_q_pe_2d, &gathered_q_pe, &permute_buf, {}, &dcp_comm));
  }
#endif
  return Status();
}

Status DcpCommunicator::CombineDcpAttention(Tensor& expanded_partial_output, Tensor& expanded_partial_lse,
                                            Tensor& final_output, size_t num_tokens, size_t num_expanded_heads,
                                            size_t head_dim, const float* attn_sink) {
#ifdef ENABLE_CUDA
  // DCP stays identity-sized (comm nullptr, world_size 1) while it is disabled: this rank's partial
  // output already is the full result, no collective or merge needed.
  const NCCLSubComm& dcp_comm = context_->device->ext->GetNCCLParam().dcp_comm;
  if (dcp_comm.comm == nullptr || dcp_comm.world_size <= 1) {
    final_output = expanded_partial_output;
    return Status();
  }

  KLLM_CHECK_WITH_INFO(reserved_, "DcpCommunicator::Reserve must be called before CombineDcpAttention");
  const int dcp_size = dcp_comm.world_size;
  KLLM_CHECK_WITH_INFO(head_dim <= rescaled_output_head_major_.shape[1],
                       fmt::format("CombineDcpAttention head_dim {} exceeds the reserved width {}", head_dim,
                                   rescaled_output_head_major_.shape[1]));

  // LSE is always float32, regardless of the model's compute dtype (inter_data_type_) --
  // NcclAllGatherLayer hardcodes inter_data_type_ as the NCCL element type (see its ForwardT), so
  // reusing it here would transfer local_lse_2d.GetElementNumber() elements of the WRONG (narrower)
  // width and silently truncate the data. Call ncclAllGather directly with ncclFloat32 instead; the
  // stream choice mirrors NcclAllGatherLayer::ForwardT's own IsRunContextDecodeAndDecodeSerially
  // branch so the two collectives stay consistently ordered with the rest of this function.
  Tensor local_lse_2d = expanded_partial_lse;
  local_lse_2d.shape = {num_tokens, num_expanded_heads};
  gathered_lse_.shape = {static_cast<size_t>(dcp_size) * num_tokens, num_expanded_heads};
  {
    cudaStream_t lse_stream = context_->global->IsRunContextDecodeAndDecodeSerially()
                                  ? context_->device->GetPrimaryComputeStream().Get()
                                  : context_->device->GetCommStream().Get();
    NCCL_CHECK(ncclGroupStart());
    ncclResult_t nccl_error =
        ncclAllGather(local_lse_2d.GetPtr<void>(), gathered_lse_.GetPtr<void>(), local_lse_2d.GetElementNumber(),
                      GetNcclDataType(DataType::TYPE_FP32), dcp_comm.comm, lse_stream);
    if (nccl_error != ncclSuccess) {
      return Status(RetCode::RET_INFER_FAILED,
                    fmt::format("DCP LSE AllGather NCCL error: {}", ncclGetErrorString(nccl_error)));
    }
    NCCL_CHECK(ncclGroupEnd());
  }

  if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(comm_finish_event_, context_->device->GetCommStream());
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
  }

  // Rescale each partial output by exp(local_lse - global_lse), writing head-major ([num_expanded_heads,
  // num_tokens, head_dim]) so that ncclReduceScatter -- which splits its input along its leading
  // contiguous axis -- hands rank r exactly heads [r * heads_per_rank, (r+1) * heads_per_rank).
  cudaStream_t stream = context_->device->GetPrimaryComputeStream().Get();
  Tensor rescaled_2d = rescaled_output_head_major_;
  rescaled_2d.shape = {num_tokens * num_expanded_heads, head_dim};
  const float* gathered_lse_ptr = gathered_lse_.GetPtr<float>();
  switch (expanded_partial_output.dtype) {
    case DataType::TYPE_BF16:
      InvokeDcpAttentionRescale<__nv_bfloat16>(
          expanded_partial_output.GetPtr<__nv_bfloat16>(), expanded_partial_lse.GetPtr<float>(), gathered_lse_ptr,
          rescaled_2d.GetPtr<__nv_bfloat16>(), dcp_size, static_cast<int>(num_tokens),
          static_cast<int>(num_expanded_heads), static_cast<int>(head_dim), stream, attn_sink);
      break;
    case DataType::TYPE_FP16:
      InvokeDcpAttentionRescale<__half>(expanded_partial_output.GetPtr<__half>(), expanded_partial_lse.GetPtr<float>(),
                                        gathered_lse_ptr, rescaled_2d.GetPtr<__half>(), dcp_size,
                                        static_cast<int>(num_tokens), static_cast<int>(num_expanded_heads),
                                        static_cast<int>(head_dim), stream, attn_sink);
      break;
    case DataType::TYPE_FP32:
      InvokeDcpAttentionRescale<float>(expanded_partial_output.GetPtr<float>(), expanded_partial_lse.GetPtr<float>(),
                                       gathered_lse_ptr, rescaled_2d.GetPtr<float>(), dcp_size,
                                       static_cast<int>(num_tokens), static_cast<int>(num_expanded_heads),
                                       static_cast<int>(head_dim), stream, attn_sink);
      break;
    default:
      return Status(RetCode::RET_INVALID_ARGUMENT,
                    fmt::format("DcpCommunicator::CombineDcpAttention: unsupported dtype {}",
                                static_cast<int>(expanded_partial_output.dtype)));
  }

  // ReduceScatter both sums the cross-rank partial outputs and slices the head axis back to this
  // rank: output is [heads_per_rank, num_tokens, head_dim] (head-major, matching the input's
  // leading-axis layout), permuted below into the layer's usual [num_tokens, heads_per_rank, ...].
  const size_t heads_per_rank = num_expanded_heads / static_cast<size_t>(dcp_size);
  Tensor scattered_head_major = scattered_output_head_major_;
  scattered_head_major.shape = {heads_per_rank * num_tokens, head_dim};
  STATUS_CHECK_RETURN(nccl_reduce_scatter_layer_->Forward(&rescaled_2d, &scattered_head_major, {}, &dcp_comm));

  // ReduceScatter runs on comm stream; Permute runs on primary stream -- sync before reading.
  if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(comm_finish_event_, context_->device->GetCommStream());
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
  }

  final_output.shape = {num_tokens, heads_per_rank, head_dim};
  const std::vector<size_t> head_major_shape = {heads_per_rank, num_tokens, head_dim};
  switch (final_output.dtype) {
    case DataType::TYPE_BF16:
      InvokePermute<__nv_bfloat16>(scattered_head_major.GetPtr<void>(), final_output.GetPtr<void>(), head_major_shape,
                                   {1, 0, 2}, stream);
      break;
    case DataType::TYPE_FP16:
      InvokePermute<__half>(scattered_head_major.GetPtr<void>(), final_output.GetPtr<void>(), head_major_shape,
                            {1, 0, 2}, stream);
      break;
    case DataType::TYPE_FP32:
      InvokePermute<float>(scattered_head_major.GetPtr<void>(), final_output.GetPtr<void>(), head_major_shape,
                           {1, 0, 2}, stream);
      break;
    default:
      return Status(RetCode::RET_INVALID_ARGUMENT,
                    fmt::format("DcpCommunicator::CombineDcpAttention: unsupported dtype {}",
                                static_cast<int>(final_output.dtype)));
  }
  return Status();
#else
  final_output = expanded_partial_output;
  return Status();
#endif
}

Status DcpCommunicator::MergeDcpTopK(Tensor& local_raw_indices, Tensor& local_scores, Tensor& global_positions,
                                     size_t num_rows, size_t topk) {
#ifdef ENABLE_CUDA
  const NCCLSubComm& dcp_comm = context_->device->ext->GetNCCLParam().dcp_comm;
  // DCP stays identity-sized (comm nullptr, world_size 1) while it is disabled: this rank's local
  // top-K already is the global top-K (only rank), just not yet in the GLOBAL LOGICAL position
  // domain -- callers only reach this path when dcp_size > 1, so this branch is defensive only.
  if (dcp_comm.comm == nullptr || dcp_comm.world_size <= 1) {
    global_positions = local_raw_indices;
    return Status();
  }

  KLLM_CHECK_WITH_INFO(reserved_, "DcpCommunicator::Reserve must be called (with index_topk > 0) before MergeDcpTopK");
  const int dcp_size = dcp_comm.world_size;
  KLLM_CHECK_WITH_INFO(
      topk <= gathered_topk_raw_indices_.shape[1],
      fmt::format("MergeDcpTopK topk {} exceeds the reserved width {}", topk, gathered_topk_raw_indices_.shape[1]));

  Tensor local_raw_indices_2d = local_raw_indices;
  local_raw_indices_2d.shape = {num_rows, topk};
  Tensor local_scores_2d = local_scores;
  local_scores_2d.shape = {num_rows, topk};
  gathered_topk_raw_indices_.shape = {static_cast<size_t>(dcp_size) * num_rows, topk};
  gathered_topk_scores_.shape = {static_cast<size_t>(dcp_size) * num_rows, topk};

  // Both AllGathers are plain INT32/FP32 collectives -- NcclAllGatherLayer hardcodes
  // inter_data_type_ (the model's bf16/fp16 compute dtype) as the NCCL element type, so it cannot
  // be reused here (see CombineDcpAttention's LSE AllGather for the same reasoning).
  cudaStream_t comm_stream = context_->global->IsRunContextDecodeAndDecodeSerially()
                                 ? context_->device->GetPrimaryComputeStream().Get()
                                 : context_->device->GetCommStream().Get();
  {
    NCCL_CHECK(ncclGroupStart());
    ncclResult_t nccl_error = ncclAllGather(
        local_raw_indices_2d.GetPtr<void>(), gathered_topk_raw_indices_.GetPtr<void>(),
        local_raw_indices_2d.GetElementNumber(), GetNcclDataType(DataType::TYPE_INT32), dcp_comm.comm, comm_stream);
    if (nccl_error != ncclSuccess) {
      return Status(RetCode::RET_INFER_FAILED, fmt::format("DCP indexer top-K raw_indices AllGather NCCL error: {}",
                                                           ncclGetErrorString(nccl_error)));
    }
    NCCL_CHECK(ncclGroupEnd());
  }
  {
    NCCL_CHECK(ncclGroupStart());
    ncclResult_t nccl_error = ncclAllGather(local_scores_2d.GetPtr<void>(), gathered_topk_scores_.GetPtr<void>(),
                                            local_scores_2d.GetElementNumber(), GetNcclDataType(DataType::TYPE_FP32),
                                            dcp_comm.comm, comm_stream);
    if (nccl_error != ncclSuccess) {
      return Status(RetCode::RET_INFER_FAILED,
                    fmt::format("DCP indexer top-K score AllGather NCCL error: {}", ncclGetErrorString(nccl_error)));
    }
    NCCL_CHECK(ncclGroupEnd());
  }

  if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(comm_finish_event_, context_->device->GetCommStream());
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
  }

  InvokeMergeDcpTopKCandidates(gathered_topk_scores_.GetPtr<float>(), gathered_topk_raw_indices_.GetPtr<int32_t>(),
                               global_positions.GetPtr<int32_t>(), static_cast<int>(num_rows), dcp_size,
                               static_cast<int>(topk), context_->device->GetPrimaryComputeStream().Get());
  global_positions.shape = {num_rows, topk};
  return Status();
#else
  global_positions = local_raw_indices;
  return Status();
#endif
}

}  // namespace ksana_llm
