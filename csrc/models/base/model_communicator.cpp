/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/base/model_communicator.h"

#include <algorithm>
#include <cstdlib>

#include "configure/environment.h"
#include "utils/singleton.h"

#ifdef ENABLE_CUDA
#  include "device/nvidia/nccl_utils.h"
#  if defined(HAS_SM120) || defined(HAS_SM120A)
#    include "layers/layer_workspace_manager.h"
#    include "models/deepseek_v41/deepseek_v41_config.h"
#  endif
#endif

namespace ksana_llm {

ModelCommunicator::ModelCommunicator(Tensor* input, int rank, const RuntimeConfig& runtime_config,
                                     std::shared_ptr<Context> context)
    : rank_(rank), context_(context), input_(input) {
  EventCreateWithFlags(&comm_finish_event_, EVENT_DISABLE_TIMING);

#ifdef ENABLE_CUDA
  // TODO(rockcao): set SELECT_ALL_REDUCE_BY_SIZE as true by default
  if (std::getenv("SELECT_ALL_REDUCE_BY_SIZE") != nullptr) {
    KLLM_LOG_INFO << "SELECT_ALL_REDUCE_BY_SIZE is enabled";
    select_all_reduce_by_size_ = true;
  }

  nccl_all_reduce_sum_layer_ = std::make_shared<NcclAllReduceSumLayer>();
  nccl_all_reduce_sum_layer_->Init({}, runtime_config, context_, rank_);

  nccl_all_gather_layer_ = std::make_shared<NcclAllGatherLayer>();
  nccl_all_gather_layer_->Init({}, runtime_config, context_, rank_);

  is_full_nvlink_ = context_->device->ext->IsFullNvLink();

  tp_size_ = context_->global->GetTensorParallelSize();

#  if defined(HAS_SM120) || defined(HAS_SM120A)
  // Explicit threshold=0 also covers Engram's BF16 dequantization SUM.
  // Bound its widest row independently of the much wider mHC scratch buffer.
  const auto base = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  size_t max_sum_width = base->hidden_units;
  if (const auto v41 = std::dynamic_pointer_cast<DeepSeekV41Config>(base); v41 && v41->engram_config.Enabled()) {
    max_sum_width = std::max(max_sum_width, v41->engram_config.NumHashCols() * v41->engram_config.engram_head_dim);
  }
  const size_t capacity = std::min(input->GetElementNumber(),
                                   (static_cast<size_t>(runtime_config.max_step_token_num) + tp_size_) * max_sum_width);
  LparStartup lpar_startup;
  const auto lpar_status =
      LowPrecisionAllReduceSumLayer::Prepare(capacity, runtime_config, context_, rank_, &lpar_startup);
  KLLM_CHECK_WITH_INFO(lpar_status.OK(), lpar_status.ToString());
  if (lpar_startup.Needed()) {
    low_precision_all_reduce_sum_layer_ = std::make_shared<LowPrecisionAllReduceSumLayer>();
    const auto initialized =
        low_precision_all_reduce_sum_layer_->Init({capacity, lpar_startup}, runtime_config, context_, rank_);
    KLLM_CHECK_WITH_INFO(initialized.OK(), initialized.ToString());
    nccl_all_reduce_sum_layer_->SetLparGuard(low_precision_all_reduce_sum_layer_->Fp8Required(),
                                             low_precision_all_reduce_sum_layer_->ThresholdBytes());
  }
#  endif

  if (context_->device->ext->IsP2PAccessSupported()) {
    // When NVLS multicast is enabled, the reduce-input IPC handle (index 1 in
    // init_custom_communication.cpp) is intentionally not exported, so the P2P
    // IPC custom all-reduce kernel cannot acquire valid peer device pointers and
    // would cause an IMA.  Skip the custom layer entirely; ReduceSum falls back
    // to TRT (for small messages) or NCCL (for large messages).
    if (!context_->device->ext->IsMulticastSupported() && (tp_size_ == 2 || context_->device->ext->IsFullNvLink())) {
      // CustomReduceSumLayer for tensor parallelism
      InitTensorParaCustomAllReduceSumLayer(input, runtime_config);
    }

    // TODO(yfnjin): Temporarily disable trt reduce for mla-based models due to precision issues
    auto base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
    bool use_dsv4_attn = (base_cfg->dsv4_attn != nullptr);
    bool use_mla = (base_cfg->mla != nullptr);
    if ((tp_size_ == 2 || tp_size_ == 4) && (use_dsv4_attn || !use_mla)) {
      // Set threshold based on GPU count
      kTrtReduceThreshold = (tp_size_ <= 2) ? kTrtReduceThreshold2GPU : kTrtReduceThreshold4GPU;
      // When nvlink is not available, lower the threshold for using trt allreduce
      if (!context_->device->ext->IsFullNvLink()) {
        if (tp_size_ == 2) {
          kTrtReduceThreshold >>= 1;
        } else {
          kTrtReduceThreshold = 0;
        }
      }
    }
    // TRT AllReduce relies on IPC buffers shared among TP ranks.
    if (kTrtReduceThreshold > 0) {
      // TrtReduceSumLayer for tensor parallelism
      tp_trt_all_reduce_sum_layer_ = std::make_shared<TrtAllReduceSumLayer>();
      tp_trt_all_reduce_sum_layer_->Init({kTrtReduceThreshold}, runtime_config, context_, rank_);
    }
  }
#  if defined(HAS_SM120) || defined(HAS_SM120A)
  if (low_precision_all_reduce_sum_layer_)
    KLLM_LOG_INFO << "LPAR_BF16_DISPATCH rank=" << rank_ << " tp=" << tp_size_ << " full_nvlink=" << is_full_nvlink_
                  << " trt_threshold=" << kTrtReduceThreshold
                  << " custom_enabled=" << (tp_custom_all_reduce_sum_layer_ != nullptr);
#  endif
#elif defined(ENABLE_ACL)
  hccl_all_reduce_sum_layer_ = std::make_shared<HcclAllReduceSumLayer>();
  hccl_all_reduce_sum_layer_->Init({}, runtime_config, context, rank);

  hccl_all_gather_layer_ = std::make_shared<HcclAllGatherLayer>();
  hccl_all_gather_layer_->Init({}, runtime_config, context, rank);
#elif defined(ENABLE_DCU)
  tp_size_ = context_->global->GetTensorParallelSize();
  size_t max_bytes = 0;
  const auto base_cfg = Singleton<Environment>::GetInstance()->GetBaseModelConfig();
  if (base_cfg != nullptr) {
    const size_t max_decode_hidden_bytes = static_cast<size_t>(runtime_config.max_batch_size) *
                                           static_cast<size_t>(base_cfg->hidden_units) * sizeof(uint16_t);
    const size_t local_vocab_size =
        (static_cast<size_t>(base_cfg->vocab_size) + static_cast<size_t>(tp_size_) - 1) / tp_size_;
    const size_t max_decode_logits_bytes =
        static_cast<size_t>(runtime_config.max_batch_size) * local_vocab_size * sizeof(uint16_t);
    max_bytes = std::max(max_decode_hidden_bytes, max_decode_logits_bytes);
    max_bytes = (max_bytes + 15) / 16 * 16;
  }
  rccl_all_reduce_sum_layer_ = std::make_shared<RcclAllReduceSumLayer>();
  rccl_all_reduce_sum_layer_->Init({max_bytes, static_cast<size_t>(runtime_config.max_batch_size)}, runtime_config,
                                   context_, rank_);
  rccl_all_gather_layer_ = std::make_shared<RcclAllGatherLayer>();
  rccl_all_gather_layer_->Init({rccl_all_reduce_sum_layer_->GetCustomCollectives()}, runtime_config, context_, rank_);
#elif defined(ENABLE_KUNLUN)
  bkcl_all_reduce_sum_layer_ = std::make_shared<BkclAllReduceSumLayer>();
  bkcl_all_reduce_sum_layer_->Init({}, runtime_config, context_, rank_);

  bkcl_all_gather_layer_ = std::make_shared<BkclAllGatherLayer>();
  bkcl_all_gather_layer_->Init({}, runtime_config, context_, rank_);
#endif
}

#ifdef ENABLE_CUDA

void ModelCommunicator::InitTensorParaCustomAllReduceSumLayer(Tensor* input, const RuntimeConfig& runtime_config) {
  const size_t max_size = std::min(input->GetTotalBytes(), GetCustomAllReduceMessageLimit(select_all_reduce_by_size_));
  const size_t signal_sz = CustomAllReduceSumLayer::GetSignalBufferBytes(max_size, tp_size_);
  KLLM_LOG_INFO << fmt::format("Custom AllReduce capacity: message_bytes={}, signal_bytes={}, tp={}",
                               max_size, signal_sz, tp_size_);
  Stream* stream = &(context_->device->GetMemoryManageStream());

  // Use fixed size now, change to dynamic size later.
  tp_signal_tensor_ = Tensor(MemoryLocation::LOCATION_DEVICE_IPC, TYPE_UINT8, {signal_sz}, nullptr, stream);

  // This is a buffer for storing the tuples of pointers pointing to
  // IPC buffers from all ranks. Each registered tuple has size of
  // 8*world_size bytes where world_size is at most 8. Allocating 8MB
  // is enough for 131072 such tuples. The largest model I've seen only
  // needs less than 10000 of registered tuples.
  constexpr size_t rank_data_sz = 8 * 1024 * 1024;
  tp_custom_all_reduce_sum_layer_ = std::make_shared<CustomAllReduceSumLayer>();
  tp_custom_all_reduce_rank_tensor_ =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {rank_data_sz}, nullptr, stream);
  StreamSynchronize(*stream);

  tp_custom_all_reduce_sum_layer_->Init(
      {input->GetPtr<void>(false), tp_signal_tensor_.GetPtr<void>(false), signal_sz,
       tp_custom_all_reduce_rank_tensor_.GetPtr<void>(), rank_data_sz, /*is_group_custom_all_reduce*/ false, max_size},
      runtime_config, context_, rank_);
  // Remember the pointer we just exported, so ReduceSum can tell whether a later forward still
  // passes that same buffer (see the field comment in the header).
  custom_reduce_base_ptr_ = input->GetPtr<void>(false);
}

#endif

ModelCommunicator::~ModelCommunicator() {
  EventDestroy(comm_finish_event_);
#ifdef ENABLE_CUDA
  if (tp_custom_all_reduce_sum_layer_) {
    tp_custom_all_reduce_sum_layer_->Clear();
  }
  if (tp_trt_all_reduce_sum_layer_) {
    tp_trt_all_reduce_sum_layer_->Clear();
  }
#endif
}

#if defined(ENABLE_CUDA) && (defined(HAS_SM120) || defined(HAS_SM120A))
Status ModelCommunicator::InitializeWorkspace(const std::shared_ptr<LayerWorkspaceManager>& manager) {
  if (low_precision_all_reduce_sum_layer_) {
    return low_precision_all_reduce_sum_layer_->SetWorkspaceBuffer(
        manager->GetWorkspace(low_precision_all_reduce_sum_layer_->GetWorkspaceSize()));
  }
  return Status();
}
#endif

#ifdef ENABLE_DCU
bool ModelCommunicator::PrepareDecodeGraphCollective() {
  return rccl_all_reduce_sum_layer_->PrepareDecodeGraphCollective();
}
#endif

Status ModelCommunicator::AllGather(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors) {
#ifdef ENABLE_CUDA
  const Tensor* permute_buf = input_tensors.size() > 1 ? &input_tensors[1] : nullptr;
  STATUS_CHECK_RETURN(nccl_all_gather_layer_->Forward(&input_tensors[0], &output_tensors[0], permute_buf));
  if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(comm_finish_event_, context_->device->GetCommStream());
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
  }
#elif defined(ENABLE_DCU)
  STATUS_CHECK_RETURN(rccl_all_gather_layer_->Forward(input_tensors, output_tensors));
  if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(comm_finish_event_, context_->device->GetCommStream());
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
  }
#endif

#ifdef ENABLE_ACL
  if (context_->global->GetTensorParallelSize() > 1) {
    STATUS_CHECK_RETURN(hccl_all_gather_layer_->Forward(&input_tensors[0], &input_tensors[1], &output_tensors[0]));
    if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
      EventRecord(comm_finish_event_, context_->device->GetCommStream());
      StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
    }
  } else {
    MemcpyAsync(output_tensors[0].GetPtr<void>(), input_tensors[0].GetPtr<void>(), input_tensors[0].GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
  }
#endif

#ifdef ENABLE_KUNLUN
  if (context_->global->GetTensorParallelSize() > 1) {
    STATUS_CHECK_RETURN(bkcl_all_gather_layer_->Forward(input_tensors, output_tensors));
    if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
      EventRecord(comm_finish_event_, context_->device->GetCommStream());
      StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
    }
  } else {
    MemcpyAsync(output_tensors[0].GetPtr<void>(), input_tensors[0].GetPtr<void>(), input_tensors[0].GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
  }
#endif
  return Status();
}

#ifdef ENABLE_CUDA
Status ModelCommunicator::ReduceSum(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                                    bool is_multi_token_forward, bool use_custom, const NCCLSubComm* sub_comm) {
#elif defined(ENABLE_KUNLUN)
Status ModelCommunicator::ReduceSum(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                                    bool is_multi_token_forward, bool use_custom, const BKCLSubComm* sub_comm) {
#else
Status ModelCommunicator::ReduceSum(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors,
                                    bool is_multi_token_forward, bool use_custom) {
#endif
#ifdef ENABLE_CUDA
  const size_t data_size = input_tensors[0].GetTotalBytes();
  // sub_comm (CP's ATTN_TP group) is a plain ncclComm_t the custom/TRT layers were never set up for
  // (they bind to this ModelCommunicator's own node-wide IPC/signal buffers at construction) --
  // route straight to plain NCCL allreduce whenever one is given, regardless of use_custom/size.
  //
  // custom_buffer_match: CustomAllReduceSumLayer only updates its OWN peer-entry on every forward,
  // so its kernel reads peers' startup-exported base pointer for every other rank. It is therefore
  // only correct when the current reduce input IS that base pointer on every rank. Attention-DP
  // (dp_reduce_buffer) and enable_full_shared_expert (hidden_buffer_1) both pass non-exported
  // buffers; the decision is identical on all ranks (all of them select the same buffer kind), so
  // falling back to NCCL here cannot desynchronize the collective.
  const bool custom_buffer_match =
      custom_reduce_base_ptr_ != nullptr && input_tensors[0].GetPtr<void>() == custom_reduce_base_ptr_;
  if (sub_comm == nullptr && use_custom && tp_custom_all_reduce_sum_layer_ != nullptr && !custom_buffer_match) {
    if (++custom_reduce_fallback_count_ == 1 || custom_reduce_fallback_count_ % 10000 == 0) {
      KLLM_LOG_INFO << fmt::format(
          "ReduceSum: custom all-reduce disabled (input {} != exported base {}, count={}); falling back to "
          "TRT/NCCL. Attention-DP and enable_full_shared_expert hand over per-rank buffers that were "
          "never IPC-exported, which the custom kernel cannot address.",
          input_tensors[0].GetPtr<void>(), custom_reduce_base_ptr_, custom_reduce_fallback_count_);
    }
  }
#  if defined(HAS_SM120) || defined(HAS_SM120A)
  bool low_precision = false;
  if (low_precision_all_reduce_sum_layer_ && sub_comm == nullptr) {
    STATUS_CHECK_RETURN(low_precision_all_reduce_sum_layer_->Select(input_tensors[0], &low_precision));
  }
  if (low_precision) {
    STATUS_CHECK_RETURN(low_precision_all_reduce_sum_layer_->Forward(&input_tensors[0], &output_tensors[0]));
  } else if (sub_comm == nullptr && use_custom && tp_trt_all_reduce_sum_layer_ != nullptr &&
             data_size <= kTrtReduceThreshold) {
#  else
  if (sub_comm == nullptr && use_custom && tp_trt_all_reduce_sum_layer_ != nullptr &&
      data_size <= kTrtReduceThreshold) {
#  endif
    // TRT all-reduce reads only this rank's own input pointer (tree reduce through its own
    // workspace/flags), so it does not care which buffer is handed in.
    STATUS_CHECK_RETURN(tp_trt_all_reduce_sum_layer_->Forward(&input_tensors[0], &output_tensors[0]));
  } else if (sub_comm == nullptr && use_custom && custom_buffer_match &&
             tp_custom_all_reduce_sum_layer_ != nullptr &&
             data_size <= GetCustomAllReduceMessageLimit(select_all_reduce_by_size_) &&
             tp_custom_all_reduce_sum_layer_->CanUse(input_tensors[0])) {
    // custom all reduce may hang in dynamic buffer mode, disable it temporarily. Reopen it after this bug fixed.
    STATUS_CHECK_RETURN(tp_custom_all_reduce_sum_layer_->Forward(&input_tensors[0], &output_tensors[0]));
  } else {
    STATUS_CHECK_RETURN(nccl_all_reduce_sum_layer_->Forward(&input_tensors[0], &output_tensors[0], {}, sub_comm));
  }

  if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(comm_finish_event_, context_->device->GetCommStream());
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
  }
#elif defined(ENABLE_DCU)
  STATUS_CHECK_RETURN(
      rccl_all_reduce_sum_layer_->Forward(input_tensors, output_tensors, is_multi_token_forward, use_custom));
  if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
    EventRecord(comm_finish_event_, context_->device->GetCommStream());
    StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
  }
#endif

#ifdef ENABLE_ACL
  if (context_->global->GetTensorParallelSize() > 1) {
    STATUS_CHECK_RETURN(hccl_all_reduce_sum_layer_->Forward(&input_tensors[0], &output_tensors[0]));
    if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
      EventRecord(comm_finish_event_, context_->device->GetCommStream());
      StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
    }
  } else {
    MemcpyAsync(output_tensors[0].GetPtr<void>(), input_tensors[0].GetPtr<void>(), input_tensors[0].GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
    output_tensors[0].shape = input_tensors[0].shape;
    output_tensors[0].dtype = input_tensors[0].dtype;
  }
#endif

#ifdef ENABLE_KUNLUN
  // sub_comm (CP's ATTN_TP group) mirrors the CUDA branch above: BkclAllReduceSumLayer already
  // routes to sub_comm's own communicator/world_size when non-null, and falls back to a plain
  // memcpy internally if that world_size turns out to be <=1 (see
  // csrc/layers/kunlun/bkcl_all_reduce_sum_layer.cpp) -- so whenever a sub_comm is given, just call
  // through and let the layer decide; BKCLSubComm is only forward-declared here (same as NCCLSubComm
  // in the CUDA branch above), so this file never dereferences it directly.
  if (sub_comm != nullptr || context_->global->GetTensorParallelSize() > 1) {
    STATUS_CHECK_RETURN(bkcl_all_reduce_sum_layer_->Forward(input_tensors, output_tensors, {}, sub_comm));
    if (!context_->global->IsRunContextDecodeAndDecodeSerially()) {
      EventRecord(comm_finish_event_, context_->device->GetCommStream());
      StreamWaitEvent(context_->device->GetPrimaryComputeStream(), comm_finish_event_);
    }
  } else {
    MemcpyAsync(output_tensors[0].GetPtr<void>(), input_tensors[0].GetPtr<void>(), input_tensors[0].GetTotalBytes(),
                MEMCPY_DEVICE_TO_DEVICE, context_->device->GetPrimaryComputeStream());
    output_tensors[0].shape = input_tensors[0].shape;
    output_tensors[0].dtype = input_tensors[0].dtype;
  }
#endif

  return Status();
}

#ifdef ENABLE_CUDA
bool ModelCommunicator::ShouldReuseTrtReduceForCpSum(bool has_trt_layer, bool trt_need_sync, bool trt_peers_ready,
                                                     bool trt_supports_tensor, int cp_world_size, int cp_rank,
                                                     size_t tp_size, int rank, size_t bytes,
                                                     size_t trt_threshold_bytes) {
  // 1) There must be a TRT reduction to borrow, and a real collective to run: a single-rank group
  //    already holds the full sum, so there is nothing to accelerate.
  if (!has_trt_layer || cp_world_size <= 1) return false;
  // 2) The TRT layer binds the node-wide TP topology (its workspaces are indexed by TP rank), while
  //    cp_comm is ncclCommSplit(cp_color, cp_key). The two coincide only when the attention weight
  //    shard is 1 (attn_tp == 1), where ComputeCpGroupTopology yields cp_rank == node rank for every
  //    member. Under add-card CP (8 devices, two CP groups of 4) cp_comm is narrower than the TP group
  //    and reusing the TP reduce would mix two unrelated request groups -- never take this route.
  if (cp_world_size != static_cast<int>(tp_size) || cp_rank != rank) return false;
  // 3) The TRT workspace is sized for the layer-wise TP reduce threshold.
  if (bytes == 0 || bytes > trt_threshold_bytes) return false;
  // 4) The layer must actually reach its peers (the engine's IPC bootstrap ran) and must not
  //    cudaStreamSynchronize after each call: this collective runs once per layer inside a step, so
  //    inheriting the cudaMallocAsync workaround's sync would serialize the whole step 40+ times.
  if (!trt_peers_ready || trt_need_sync) return false;
  // 5) Its own dtype/shape contract.
  return trt_supports_tensor;
}

bool ModelCommunicator::CanReuseTrtReduceForCpSum(const NCCLSubComm& cp_comm, const Tensor& tensor) const {
  const bool has_trt_layer = tp_trt_all_reduce_sum_layer_ != nullptr;
  const bool trt_need_sync = has_trt_layer && tp_trt_all_reduce_sum_layer_->NeedSync();
  const bool trt_peers_ready = has_trt_layer && tp_trt_all_reduce_sum_layer_->PeersReady();
  const bool trt_supports_tensor = has_trt_layer && tp_trt_all_reduce_sum_layer_->CanReduceOnStream(tensor);
  return ShouldReuseTrtReduceForCpSum(has_trt_layer, trt_need_sync, trt_peers_ready, trt_supports_tensor,
                                      cp_comm.world_size, cp_comm.rank, tp_size_, rank_, tensor.GetTotalBytes(),
                                      kTrtReduceThreshold);
}

Status ModelCommunicator::ReduceCpSum(Tensor& tensor, const NCCLSubComm& cp_comm, Stream& stream) {
  // A null or single-rank communicator already holds the full sum on every member, so an in-place
  // reduction is a no-op (the same thing ncclAllReduce with world_size 1 amounts to).
  if (cp_comm.comm == nullptr || cp_comm.world_size <= 1) {
    return Status();
  }
  if (CanReuseTrtReduceForCpSum(cp_comm, tensor)) {
    return tp_trt_all_reduce_sum_layer_->ForwardOnStream(&tensor, &tensor, stream.Get());
  }
  NCCL_CHECK(ncclAllReduce(tensor.GetPtr<void>(), tensor.GetPtr<void>(), tensor.GetElementNumber(),
                           GetNcclDataType(tensor.dtype), ncclSum, cp_comm.comm, stream.Get()));
  return Status();
}
#endif

}  // namespace ksana_llm
