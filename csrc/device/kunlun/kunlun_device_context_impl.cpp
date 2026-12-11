/* Copyright 2026 Tencent Inc.  All rights reserved.

   Kunlun XPU DeviceContext extension stub.
==============================================================================*/
#include "device/kunlun/kunlun_device_context_impl.h"

#include <xpu/xdnn.h>

#include <memory>

#include "runtime/xpu_context.h"          // xmlir_rt::getXpuKernelContext
#include "xpu/refactor/xpukernel_math.h"  // xpytorch::xpu::api::Context

#include "device/cp_comm_group.h"  // ComputeCpGroupTopology: pure int arithmetic, device-agnostic
#include "device/kunlun/xpu_utils.h"
#include "utils/utils.h"

namespace ksana_llm {

template <>
void DeviceContextT<DEVICE_TYPE_KUNLUN>::InitializeExtension() {
  auto extension = std::make_unique<KunlunDeviceContextExtension<DEVICE_TYPE_KUNLUN>>(this);
  extension->Initialize();
  ext = extension.release();
}

template <>
void DeviceContextT<DEVICE_TYPE_KUNLUN>::DestroyExtension() {
  ext->Destroy();
  delete ext;
}

template <int T>
void KunlunDeviceContextExtension<T>::Initialize() {
  using XdnnContextPtr = std::unique_ptr<xdnn::Context, decltype(&xdnn::destroy_context)>;
  XdnnContextPtr ctx(xdnn::create_context(), xdnn::destroy_context);
  if (ctx == nullptr) {
    KLLM_LOG_ERROR << "xdnn::create_context() returned nullptr";
    KLLM_THROW("Failed to create xdnn context");
  }
  XdnnContextPtr secondary_ctx(xdnn::create_context(), xdnn::destroy_context);
  KLLM_CHECK_WITH_INFO(secondary_ctx != nullptr, "Failed to create secondary xdnn context");
  // This context always belongs to the secondary compute stream. Bind it once
  // so concurrent getters do not allocate or mutate its stream state.
  secondary_ctx->set_stream(base_ptr_->GetSecondaryComputeStream().Get(), false);

  // Cache the xpukernel context (process-level singleton from xmlir_rt) —
  // required by all xpytorch::xpu::api kernels (argmax, scatter, gather, etc.).
  xpukernel_ctx_ = xmlir_rt::getXpuKernelContext(/*useCpu=*/false);

  xdnn_ctx_ = ctx.release();
  secondary_xdnn_ctx_ = secondary_ctx.release();
}

template <int T>
void* KunlunDeviceContextExtension<T>::GetXdnnContext(void* stream) {
  if (stream == base_ptr_->GetSecondaryComputeStream().Get()) {
    return secondary_xdnn_ctx_;
  }
  auto* ctx = static_cast<xdnn::Context*>(xdnn_ctx_);
  ctx->set_stream(static_cast<XPUStream>(stream), false);
  return xdnn_ctx_;
}

template <int T>
void* KunlunDeviceContextExtension<T>::GetHybridAttentionContext() {
  if (hybrid_attention_ctx_ == nullptr) {
    auto* ctx = xdnn::create_context();
    KLLM_CHECK_WITH_INFO(ctx != nullptr, "Failed to create hybrid attention xdnn context");
    try {
      // Preserve the existing single-stream arena when dual launch is disabled.
      // Dual launch owns its persistent L3 ring separately. Do not also reserve
      // this 90 MiB arena: both allocations would exceed P800's 96 MiB L3.
      if (IsEnvEnabled("KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH")) {
        constexpr size_t l3_bytes = 90 * 1024 * 1024;
        void* l3 = nullptr;
        XPU_CHECK(xpu_malloc(&l3, l3_bytes, XPU_MEM_L3));
        const int ret = ctx->_l3_mgr.set(l3, l3_bytes, true);
        if (ret != 0) xpu_free(l3);
        XPU_CHECK(ret);
      }
      ctx->set_stream(base_ptr_->GetPrimaryComputeStream().Get(), false);
      hybrid_attention_ctx_ = ctx;
    } catch (...) {
      xdnn::destroy_context(ctx);
      throw;
    }
  }
  return hybrid_attention_ctx_;
}

template <int T>
HybridAttentionWorkspace* KunlunDeviceContextExtension<T>::GetHybridAttentionWorkspace() {
  if (!hybrid_workspace_.gathered) {
    auto* ctx = static_cast<xdnn::Context*>(GetHybridAttentionContext());
    hybrid_workspace_.Allocate(ctx->nsdnn());
  }
  return &hybrid_workspace_;
}

template <int T>
void KunlunDeviceContextExtension<T>::Destroy() {
  xpu_wait(base_ptr_->GetPrimaryComputeStream().Get());
  xpu_wait(base_ptr_->GetSecondaryComputeStream().Get());
  hybrid_workspace_.Free();
  if (secondary_xdnn_ctx_) {
    xdnn::destroy_context(static_cast<xdnn::Context*>(secondary_xdnn_ctx_));
    secondary_xdnn_ctx_ = nullptr;
  }
  if (hybrid_attention_ctx_) {
    xdnn::destroy_context(static_cast<xdnn::Context*>(hybrid_attention_ctx_));
    hybrid_attention_ctx_ = nullptr;
  }
  if (xdnn_ctx_) {
    auto* ctx = static_cast<xdnn::Context*>(xdnn_ctx_);
    xdnn::destroy_context(ctx);
    xdnn_ctx_ = nullptr;
  }
  // DestroyBKCLParam tears down cp_comm/attn_tp_comm too (each no-op if never created), so a
  // single unconditional call covers every communicator this extension may have built.
  if (bkcl_param_.bkcl_comm != nullptr || bkcl_param_.cp_comm.comm != nullptr ||
      bkcl_param_.attn_tp_comm.comm != nullptr) {
    DestroyBKCLParam(bkcl_param_);
  }
}

template <int T>
void KunlunDeviceContextExtension<T>::InitBkclParam(const BKCLUniqueId& bkcl_uid,
                                                    const std::vector<BKCLUniqueId>& cp_uids,
                                                    const std::vector<BKCLUniqueId>& attn_tp_uids, int attn_tp_size,
                                                    int cp_size) {
  KLLM_LOG_DEBUG << "Init kunlun bkcl param.";
  const int node_device_num = base_ptr_->node_device_num_;
  const int device_rank = base_ptr_->device_id_;
  bkcl_param_.rank = device_rank;
  bkcl_param_.world_size = node_device_num;
  bkcl_param_.bkcl_uid = bkcl_uid;

  if (node_device_num <= 1) {
    return;
  }

  BKCL_CHECK(bkcl_init_rank(&bkcl_param_.bkcl_comm, device_rank, node_device_num, &bkcl_param_.bkcl_uid));
  KLLM_LOG_INFO << fmt::format("BKCL init rank {}/{} success", device_rank, node_device_num);

  // Derive CP/ATTN_TP sub-communicators. Unlike NCCL (ncclCommSplit is one collective call on the
  // already-built node communicator), BKCL has no split/color/key primitive -- confirmed by a full
  // read of <bkcl.h> -- so each disjoint color group is its own independent bkcl_init_rank() call. A
  // single uid reused across multiple disjoint groups of the same role would wrongly let BKCL's
  // rendezvous conflate them (e.g. two different 2-rank cp_comm groups would both see local ranks
  // {0,1}, and nothing but the uid tells BKCL they're not the same group) -- so the caller
  // (IpcFuncWrapper::InitDeviceCommunication) must hand in one independent uid per color, indexed by
  // that color, not one uid per role.
  if (cp_size > 1) {
    // The topology is derived from device_rank over `attn_tp_size * cp_size` ranks (== tp_size), so
    // the node communicator must span exactly that many ranks; otherwise ranks beyond tp_size would
    // land in degenerate size-1 groups instead of a correct CP topology. Mirrors
    // NvidiaDeviceContextExtension::InitNcclParam's identical check.
    const int cp_rank_span = attn_tp_size * cp_size;
    KLLM_CHECK_WITH_INFO(node_device_num == cp_rank_span,
                         fmt::format("CP requires the node communicator to span attn_tp_size*cp_size = {}*{} = {} "
                                     "ranks, but node_device_num is {}",
                                     attn_tp_size, cp_size, cp_rank_span, node_device_num));

    const CpGroupTopology topo = ComputeCpGroupTopology(device_rank, attn_tp_size, cp_size);
    KLLM_CHECK_WITH_INFO(static_cast<size_t>(topo.cp_color) < cp_uids.size(),
                         fmt::format("cp_uids has {} entries but this rank needs cp_color {}; the uid list "
                                     "IpcFuncWrapper generated doesn't match attn_tp_size={}",
                                     cp_uids.size(), topo.cp_color, attn_tp_size));
    BKCL_CHECK(bkcl_init_rank(&bkcl_param_.cp_comm.comm, topo.cp_rank, topo.cp_size, &cp_uids[topo.cp_color]));
    bkcl_param_.cp_comm.rank = topo.cp_rank;
    bkcl_param_.cp_comm.world_size = topo.cp_size;
    KLLM_LOG_INFO << fmt::format("Init CP sub-communicator: device_rank {}, cp_rank {}/{}", device_rank, topo.cp_rank,
                                 topo.cp_size);

    // ATTN_TP: the complement of cp_comm above -- group by cp_key (same cp_rank, i.e. same local
    // zigzag token subset), ordered within the group by cp_color. See BKCLParam::attn_tp_comm.
    KLLM_CHECK_WITH_INFO(static_cast<size_t>(topo.cp_key) < attn_tp_uids.size(),
                         fmt::format("attn_tp_uids has {} entries but this rank needs cp_key {}; the uid list "
                                     "IpcFuncWrapper generated doesn't match cp_size={}",
                                     attn_tp_uids.size(), topo.cp_key, cp_size));
    BKCL_CHECK(bkcl_init_rank(&bkcl_param_.attn_tp_comm.comm, topo.cp_color, attn_tp_size, &attn_tp_uids[topo.cp_key]));
    bkcl_param_.attn_tp_comm.rank = topo.cp_color;
    bkcl_param_.attn_tp_comm.world_size = attn_tp_size;
    KLLM_LOG_INFO << fmt::format("Init ATTN_TP sub-communicator: device_rank {}, attn_tp_rank {}/{}", device_rank,
                                 topo.cp_color, attn_tp_size);
  }
}

template void KunlunDeviceContextExtension<DEVICE_TYPE_KUNLUN>::InitBkclParam(const BKCLUniqueId&,
                                                                              const std::vector<BKCLUniqueId>&,
                                                                              const std::vector<BKCLUniqueId>&, int,
                                                                              int);

template void* KunlunDeviceContextExtension<DEVICE_TYPE_KUNLUN>::GetXdnnContext(void*);
template void* KunlunDeviceContextExtension<DEVICE_TYPE_KUNLUN>::GetHybridAttentionContext();
template HybridAttentionWorkspace* KunlunDeviceContextExtension<DEVICE_TYPE_KUNLUN>::GetHybridAttentionWorkspace();

template <int T>
void* KunlunDeviceContextExtension<T>::GetXpuKernelContext(void* stream) {
  auto* ctx = static_cast<xpytorch::xpu::api::Context*>(xpukernel_ctx_);
  ctx->set_stream(static_cast<XPUStream>(stream), false);
  return xpukernel_ctx_;
}

template void* KunlunDeviceContextExtension<DEVICE_TYPE_KUNLUN>::GetXpuKernelContext(void*);

}  // namespace ksana_llm
