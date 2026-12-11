/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/communicator/cp_communicator.h"

#include <algorithm>

#include "device/device_utils.h"
#include "utils/logger.h"

#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#elif defined(ENABLE_KUNLUN)
#  include "device/kunlun/bkcl_utils.h"
#endif

namespace ksana_llm {

CpCommunicator::CpCommunicator(const RuntimeConfig& runtime_config, std::shared_ptr<Context> context)
    : context_(context) {
#ifdef ENABLE_CUDA
  inter_data_type_ = runtime_config.inter_data_type;
  EventCreateWithFlags(&comm_finish_event_, EVENT_DISABLE_TIMING);
  nccl_all_gather_layer_ = std::make_shared<NcclAllGatherLayer>();
  nccl_all_gather_layer_->Init({}, runtime_config, context_, context_->device->GetDeviceId());
  gather_first_dim_layer_ = std::make_shared<GatherFirstDimLayer>();
  gather_first_dim_layer_->Init({}, runtime_config, context_, context_->device->GetDeviceId());
#elif defined(ENABLE_KUNLUN)
  inter_data_type_ = runtime_config.inter_data_type;
  EventCreateWithFlags(&input_ready_event_, EVENT_DISABLE_TIMING);
  EventCreateWithFlags(&comm_finish_event_, EVENT_DISABLE_TIMING);
  bkcl_all_gather_layer_ = std::make_shared<BkclAllGatherLayer>();
  bkcl_all_gather_layer_->Init({}, runtime_config, context_, context_->device->GetDeviceId());
  gather_first_dim_layer_ = std::make_shared<GatherFirstDimLayer>();
  gather_first_dim_layer_->Init({}, runtime_config, context_, context_->device->GetDeviceId());
  copy_layer_ = std::make_shared<CopyLayer>();
  copy_layer_->Init({}, runtime_config, context_, context_->device->GetDeviceId());
#endif
}

CpCommunicator::~CpCommunicator() {
#ifdef ENABLE_KUNLUN
  EventDestroy(input_ready_event_);
#endif
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  EventDestroy(comm_finish_event_);
#endif
}

void CpCommunicator::Reserve(int cp_size, size_t max_tokens_per_rank, size_t max_feature_dim) {
#if defined(ENABLE_CUDA) || defined(ENABLE_KUNLUN)
  // Byte-capacity scratch, reused across steps and across the kv_lora/k_rope AllGatherKv calls: the
  // buffer only needs to be big enough, its shape is re-derived from the caller's tensors on every
  // call (see AllGatherKv), so a narrower actual step never requires a resize.
  raw_gather_buffer_ = Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_,
                              {static_cast<size_t>(cp_size) * max_tokens_per_rank, max_feature_dim});
  // Same byte-capacity reasoning as raw_gather_buffer_, sized for one rank's block instead of the
  // whole group's: AllGatherImpl copies local into this when its row count is below the step's
  // max_rank_tokens, since local itself is not guaranteed to have that many spare rows to read.
  padded_local_buffer_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, inter_data_type_, {max_tokens_per_rank, max_feature_dim});
  reserved_max_tokens_per_rank_ = max_tokens_per_rank;
  reserved_padded_local_bytes_ = padded_local_buffer_.GetTotalBytes();
  reserved_gather_bytes_ = raw_gather_buffer_.GetTotalBytes();
  reserved_ = true;
#endif
}

Status CpCommunicator::AllGatherImpl(const Tensor& local, Tensor& output, size_t max_rank_tokens) {
#ifdef ENABLE_CUDA
  // CP stays identity-sized (comm nullptr, world_size 1) while it is disabled, so the rank-local
  // tensor already is the full one and no collective is needed.
  const NCCLSubComm& cp_comm = context_->device->ext->GetNCCLParam().cp_comm;
  if (cp_comm.comm == nullptr || cp_comm.world_size <= 1) {
    output = local;
    return Status();
  }

  // A batch mixing requests of different lengths makes local.shape[0] itself diverge across ranks
  // (zigzag splits per-request, not per-batch); ncclAllGather requires every rank to contribute the
  // same element count, so pad up to this step's max_rank_tokens (every rank computes the same value
  // from the same batch, see FlashAttentionMeta::cp_max_rank_tokens) before the collective. The
  // padding rows themselves are never read back: PartitionZigzag's cp_reverse_index only ever
  // addresses each rank's first per_rank_logical_token[r] rows of its max_rank_tokens-sized block.
  const Tensor* gather_input = &local;
  KLLM_CHECK_WITH_INFO(reserved_, "CpCommunicator::Reserve must be called before AllGatherKv/AllGatherHidden");
  KLLM_CHECK_WITH_INFO(
      max_rank_tokens <= reserved_max_tokens_per_rank_,
      fmt::format("CpCommunicator::AllGatherImpl: this step's max_rank_tokens={} exceeds the capacity Reserve() "
                  "allocated ({}) -- padded_local_buffer_/raw_gather_buffer_ are undersized for this workload",
                  max_rank_tokens, reserved_max_tokens_per_rank_));
  // Reserve() sizes both scratch buffers in inter_data_type_ elements, but the collective moves the
  // caller's own element width: an INT32 top-k/candidate row addresses twice the bytes of a BF16 row of
  // the same width. Refuse a step whose byte footprint does not fit instead of corrupting the gather.
  KLLM_CHECK_WITH_INFO(
      max_rank_tokens * local.shape[1] * local.GetDTypeSize() <= reserved_padded_local_bytes_,
      fmt::format("CP gather row width exceeds reserved scratch capacity: rows={}, width={}, element_bytes={}, "
                  "scratch_bytes={}",
                  max_rank_tokens, local.shape[1], local.GetDTypeSize(), reserved_padded_local_bytes_));
  KLLM_CHECK_WITH_INFO(
      static_cast<size_t>(cp_comm.world_size) * max_rank_tokens * local.shape[1] * local.GetDTypeSize() <=
          reserved_gather_bytes_,
      fmt::format("CP gather output buffer capacity exceeded: ranks={}, rows={}, width={}, element_bytes={}, "
                  "output_bytes={}",
                  cp_comm.world_size, max_rank_tokens, local.shape[1], local.GetDTypeSize(), reserved_gather_bytes_));
  if (local.shape[0] < max_rank_tokens) {
    padded_local_buffer_.shape = {max_rank_tokens, local.shape[1]};
    padded_local_buffer_.dtype = local.dtype;
    // Only the first local.shape[0] rows are written: the tail [local.shape[0], max_rank_tokens)
    // holds stale bytes broadcast as-is -- safe only because every consumer reorders via
    // GatherFirstDimLayer (cp_reverse_index/local_abs_positions), which never addresses padding rows.
    MemcpyAsync(padded_local_buffer_.GetPtr<void>(), local.GetPtr<void>(), local.GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
    gather_input = &padded_local_buffer_;
  } else {
    KLLM_CHECK_WITH_INFO(local.shape[0] == max_rank_tokens,
                         "CpCommunicator::AllGatherImpl: local row count exceeds this step's max_rank_tokens");
  }

  STATUS_CHECK_RETURN(nccl_all_gather_layer_->Forward(gather_input, &output, nullptr, {}, &cp_comm));

  // NOTE(karlluo): multiple event in nccl will cause preformance regression, so the comm stream is
  // only synchronized when context/decode do not already run serially.
  if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(comm_finish_event_, context_->device->GetCommStream());
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
  }
#elif defined(ENABLE_KUNLUN)
  // Mirrors the CUDA branch above exactly; see its comments for the rationale. The only mechanical
  // difference is BkclAllGatherLayer's vector-based interface: input_tensors.size() == 1 selects its
  // dim-0 gather mode (no permute buffer), equivalent to NcclAllGatherLayer::Forward's
  // permute_buf == nullptr.
  const BKCLSubComm& cp_comm = context_->device->ext->GetBKCLParam().cp_comm;
  if (cp_comm.comm == nullptr || cp_comm.world_size <= 1) {
    output = local;
    return Status();
  }

  const Tensor* gather_input = &local;
  KLLM_CHECK_WITH_INFO(reserved_, "CpCommunicator::Reserve must be called before AllGatherKv/AllGatherHidden");
  KLLM_CHECK_WITH_INFO(
      max_rank_tokens <= reserved_max_tokens_per_rank_,
      fmt::format("CpCommunicator::AllGatherImpl: this step's max_rank_tokens={} exceeds the capacity Reserve() "
                  "allocated ({}) -- padded_local_buffer_/raw_gather_buffer_ are undersized for this workload",
                  max_rank_tokens, reserved_max_tokens_per_rank_));
  KLLM_CHECK_WITH_INFO(max_rank_tokens * local.shape[1] * local.GetDTypeSize() <= padded_local_buffer_.GetTotalBytes(),
                       "CP gather row width exceeds reserved scratch capacity");
  Tensor padded = padded_local_buffer_;
  if (local.shape[0] < max_rank_tokens) {
    padded.shape = {max_rank_tokens, local.shape[1]};
    padded.dtype = local.dtype;
    // Only the first local.shape[0] rows are written: the tail [local.shape[0], max_rank_tokens)
    // holds stale bytes broadcast as-is -- safe only because every consumer reorders via
    // GatherFirstDimLayer (cp_reverse_index/local_abs_positions), which never addresses padding rows.
    Tensor padded_rows = padded.GetView({local.shape[0], local.shape[1]}, 0);
    if (local.shape[0] > 0) {
      STATUS_CHECK_RETURN(copy_layer_->Forward(&local, &padded_rows));
    }
    gather_input = &padded;
  } else {
    KLLM_CHECK_WITH_INFO(local.shape[0] == max_rank_tokens,
                         "CpCommunicator::AllGatherImpl: local row count exceeds this step's max_rank_tokens");
  }

  {
    if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
      EventRecord(input_ready_event_, context_->device->GetPrimaryComputeStream());
      StreamWaitEvent(context_->device->GetCommStream(), input_ready_event_);
    }
    std::vector<Tensor> inputs = {*gather_input};
    std::vector<Tensor> outputs = {output};
    STATUS_CHECK_RETURN(bkcl_all_gather_layer_->Forward(inputs, outputs, {}, &cp_comm));
    output = outputs[0];
  }

  if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(comm_finish_event_, context_->device->GetCommStream());
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
  }
#else
  output = local;
#endif
  return Status();
}

Status CpCommunicator::AllGatherKv(const Tensor& local_kv, Tensor& full_kv, const Tensor& token_reverse_index,
                                   size_t max_rank_tokens) {
#ifdef ENABLE_CUDA
  // Same identity path as AllGatherImpl: skip the reorder step too, since token_reverse_index is
  // meaningless (and may be unset) while CP is disabled.
  const NCCLSubComm& cp_comm = context_->device->ext->GetNCCLParam().cp_comm;
  if (cp_comm.comm == nullptr || cp_comm.world_size <= 1) {
    full_kv = local_kv;
    return Status();
  }

  KLLM_CHECK_WITH_INFO(reserved_, "CpCommunicator::Reserve must be called before AllGatherKv");
  // Shares raw_gather_buffer_'s storage; AllGatherImpl overwrites its shape to {world_size *
  // max_rank_tokens, local_kv.shape[1]} once the collective's actual sizes are known.
  Tensor gathered = raw_gather_buffer_;
  STATUS_CHECK_RETURN(AllGatherImpl(local_kv, gathered, max_rank_tokens));
  return gather_first_dim_layer_->Forward(&gathered, &token_reverse_index, &full_kv);
#elif defined(ENABLE_KUNLUN)
  const BKCLSubComm& cp_comm = context_->device->ext->GetBKCLParam().cp_comm;
  if (cp_comm.comm == nullptr || cp_comm.world_size <= 1) {
    full_kv = local_kv;
    return Status();
  }

  KLLM_CHECK_WITH_INFO(reserved_, "CpCommunicator::Reserve must be called before AllGatherKv");
  Tensor gathered = raw_gather_buffer_;
  STATUS_CHECK_RETURN(AllGatherImpl(local_kv, gathered, max_rank_tokens));
  return gather_first_dim_layer_->Forward(&gathered, &token_reverse_index, &full_kv);
#else
  full_kv = local_kv;
  return Status();
#endif
}

Status CpCommunicator::AllGatherHidden(const Tensor& local_hidden, Tensor& full_hidden, size_t max_rank_tokens) {
  return AllGatherImpl(local_hidden, full_hidden, max_rank_tokens);
}

Status CpCommunicator::AllGatherKvWithLocalTail(const Tensor& local, Tensor& full, const Tensor& token_reverse_index,
                                                size_t max_rank_tokens, size_t local_prefill) {
  const size_t width = local.shape[1];
  const size_t full_prefill = token_reverse_index.shape[0];
  KLLM_CHECK(local_prefill <= local.shape[0]);
  const size_t decode = local.shape[0] - local_prefill;
  // The prefill part is scattered straight into `full`, so gathering with `full` aliasing the local
  // buffer would overwrite the decode rows that still have to be copied verbatim from behind the local
  // prefill rows (they only survive because this rank's own bytes are read before the scatter).
  KLLM_CHECK_WITH_INFO(full.GetPtr<void>() != local.GetPtr<void>() || full_prefill == local_prefill,
                       "CP gather with local tail must not scatter over the local buffer's decode rows");
  KLLM_CHECK_WITH_INFO(full.shape.size() == 2 && full.shape[0] == full_prefill + decode && full.shape[1] == width &&
                           local.dtype == full.dtype,
                       fmt::format("CP gather with local tail: full=[{}, {}] does not match local=[{}, {}] with "
                                   "prefill={} and full_prefill={}",
                                   full.shape[0], full.shape[1], local.shape[0], width, local_prefill,
                                   full_prefill));
  const Tensor prefill_src = local.GetView({local_prefill, width});
  Tensor prefill_dst = full.GetView({full_prefill, width});
  STATUS_CHECK_RETURN(AllGatherKv(prefill_src, prefill_dst, token_reverse_index, max_rank_tokens));
  if (decode > 0) {
    const Tensor decode_src = local.GetView({decode, width}, local_prefill * width);
    Tensor decode_dst = full.GetView({decode, width}, full_prefill * width);
#ifdef ENABLE_KUNLUN
    STATUS_CHECK_RETURN(copy_layer_->Forward(&decode_src, &decode_dst));
#else
    // CUDA keeps no CopyLayer in this communicator: the decode rows are one contiguous block on both
    // sides (they are the step's last rows in the local layout and in the full one).
    MemcpyAsync(decode_dst.GetPtr<void>(), decode_src.GetPtr<void>(), decode_src.GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
#endif
  }
  return Status();
}
#ifdef ENABLE_KUNLUN
Status CpCommunicator::AllGatherKvToTokenShard(const Tensor& local, Tensor& shard, const Tensor& token_reverse_index,
                                               size_t max_rank_tokens, size_t local_prefill, size_t shard_offset,
                                               size_t valid_rows) {
  const auto& cp = context_->device->ext->GetBKCLParam().cp_comm;
  if (!cp.comm || cp.world_size <= 1)
    return Status(RET_INVALID_ARGUMENT, "Token-shard gather requires an active CP group");
  const size_t width = local.shape[1];
  const size_t prefill = token_reverse_index.shape[0];
  KLLM_CHECK(local_prefill <= local.shape[0] && shard.dtype == local.dtype && shard.shape[1] == width);
  const size_t decode = local.shape[0] - local_prefill;
  KLLM_CHECK(valid_rows <= shard.shape[0]);
  KLLM_CHECK(valid_rows == 0 || (shard_offset <= prefill + decode && valid_rows <= prefill + decode - shard_offset));
  const size_t pref_begin = std::min(shard_offset, prefill);
  const size_t pref_rows = std::min(valid_rows, prefill - pref_begin);
  // With global prefill, all CP ranks join the gather even when pref_rows is zero.
  // GatherFirstDimLayer accepts empty indices and returns without launching a reorder kernel.
  if (prefill) {
    Tensor source = local.GetView({local_prefill, width});
    Tensor target = shard.GetView({pref_rows, width});
    Tensor indices = token_reverse_index.GetView({pref_rows}, pref_begin);
    STATUS_CHECK_RETURN(AllGatherKv(source, target, indices, max_rank_tokens));
  }
  const size_t dec_rows = valid_rows - pref_rows;
  if (dec_rows) {
    const size_t dec_begin = std::max(shard_offset, prefill) - prefill;
    Tensor source = local.GetView({dec_rows, width}, (local_prefill + dec_begin) * width);
    Tensor target = shard.GetView({dec_rows, width}, pref_rows * width);
    STATUS_CHECK_RETURN(copy_layer_->Forward(&source, &target));
  }
  // Padding is not consumed by SP's valid-row compute or full-row unpack.
  return Status();
}
#endif

Status CpCommunicator::ScatterToLocal(Tensor& full, Tensor& local_out, const Tensor& local_abs_positions) {
#ifdef ENABLE_CUDA
  // Same identity path as AllGatherImpl/AllGatherKv: when CP is disabled, full already is the local
  // (and only) rank's data.
  const NCCLSubComm& cp_comm = context_->device->ext->GetNCCLParam().cp_comm;
  if (cp_comm.comm == nullptr || cp_comm.world_size <= 1) {
    local_out = full;
    return Status();
  }
  return gather_first_dim_layer_->Forward(&full, &local_abs_positions, &local_out);
#elif defined(ENABLE_KUNLUN)
  const BKCLSubComm& cp_comm = context_->device->ext->GetBKCLParam().cp_comm;
  if (cp_comm.comm == nullptr || cp_comm.world_size <= 1) {
    local_out = full;
    return Status();
  }
  return gather_first_dim_layer_->Forward(&full, &local_abs_positions, &local_out);
#else
  local_out = full;
  return Status();
#endif
}

}  // namespace ksana_llm
