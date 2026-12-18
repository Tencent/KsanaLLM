/* Copyright 2026 Tencent Inc.  All rights reserved.

   Kunlun XPU DeviceContext extension. Mirrors zixiao_device_context_impl.h.
==============================================================================*/
#pragma once

#include <vector>

#include "device/device_context_impl.h"
#include "device/kunlun/bkcl_utils.h"
#include "device/kunlun/hybrid_attention_workspace.h"

namespace ksana_llm {

template <int T>
struct KunlunDeviceContextExtension {
 public:
  explicit KunlunDeviceContextExtension(DeviceContextT<T>* base_ptr) { base_ptr_ = base_ptr; }

  void Initialize();
  void Destroy();

  // Persistent xdnn::Context for Kunlun kernel calls. Secondary compute uses
  // independent SDK scratch storage, created and bound to its stream during Initialize().
  // stream: selects the secondary context without mutation, or binds the shared
  // context for all other streams. Calls using that shared context must be serialized
  // through kernel submission; this getter does not make concurrent forwards safe.
  // Note(zhongzhicao): xdnn::Context依赖的xpu/xdnn.h头文件也包含json库，会导致与nlohmann::json冲突,
  // 所以这里用void*代替XPUStream和xdnn::Context*。
  void* GetXdnnContext(void* stream);

  // Dedicated primary-stream context for hybrid attention, created lazily
  // and bound to its stream during creation. Callers must serialize getter calls.
  // At creation, KSANA_DISABLE_HYBRID_ATTN_DUAL_LAUNCH=1 installs a 90 MiB SDK L3
  // arena; otherwise no arena is installed, leaving L3 for the workspace's ring.
  void* GetHybridAttentionContext();

  // Persistent dual-launch workspace, allocated lazily using
  // GetHybridAttentionContext()->nsdnn() for its cluster count. The same context's
  // SDK L3 arena policy depends on the disable switch documented above.
  // Callers must serialize getter calls and kernel submissions using this workspace.
  HybridAttentionWorkspace* GetHybridAttentionWorkspace();

  // Persistent xpukernel::Context for xpytorch/xpukernel API calls (argmax, scatter,
  // gather, sort, etc.). Like xdnn_ctx_, this is a process-level singleton obtained
  // from xmlir_rt, cached here for unified context management.
  void* GetXpuKernelContext(void* stream);

  // BKCL collective communication support
  BKCLParam& GetBKCLParam() { return bkcl_param_; }

  // Lightweight single-communicator init, kept for callers that only need the node-wide comm (no
  // CP sub-groups) -- mainly single-card (world_size=1) test fixtures, where it no-ops. Real
  // multi-card production init should go through InitBkclParam below instead, which folds this same
  // logic in alongside the sub-communicator derivation.
  void SetBKCLUniqueId(const BKCLUniqueId& uid) { bkcl_param_.bkcl_uid = uid; }
  void InitBkcl(int rank, int world_size) {
    bkcl_param_.rank = rank;
    bkcl_param_.world_size = world_size;
    if (world_size > 1) {
      BKCL_CHECK(bkcl_init_rank(&bkcl_param_.bkcl_comm, rank, world_size, &bkcl_param_.bkcl_uid));
      KLLM_LOG_INFO << fmt::format("BKCL init rank {}/{} success", rank, world_size);
    }
  }

  // Unified BKCL init entry point, mirroring NvidiaDeviceContextExtension::InitNcclParam: builds the
  // node-wide communicator from bkcl_uid (the same work SetBKCLUniqueId()+InitBkcl() above do), then
  // derives the CP/ATTN_TP sub-communicators when cp_size > 1. This is the entry point
  // InitDeviceCommunicationCallable::Call uses for real (multi-card) deployments; SetBKCLUniqueId/
  // InitBkcl stay around only for single-card test fixtures that never need sub-groups.
  //
  // Unlike NCCL's ncclCommSplit (one collective call on the existing node communicator), BKCL has no
  // split primitive, so each disjoint color group needs its own independent bkcl_init_rank() call with
  // a uid that is unique to that one group -- cp_uids[cp_color]/attn_tp_uids[cp_key] (see
  // ComputeCpGroupTopology, device/cp_comm_group.h, which is pure integer arithmetic and
  // device-agnostic). These lists are generated once by IpcFuncWrapper on the master side (one uid per
  // distinct color, not one per rank) and fanned out to every executor via the existing
  // InitDeviceCommunication broadcast; ranks outside a given group simply never index past the entries
  // they need. Empty when the corresponding parallelism is disabled.
  void InitBkclParam(const BKCLUniqueId& bkcl_uid, const std::vector<BKCLUniqueId>& cp_uids,
                     const std::vector<BKCLUniqueId>& attn_tp_uids, int attn_tp_size = 1, int cp_size = 1);

  // Kunlun does not support multicast/NVLink features
  const bool IsMulticastSupported() const { return false; }
  const bool IsP2PAccessSupported() const { return false; }
  const bool IsFullNvLink() const { return false; }

 private:
  DeviceContextT<T>* base_ptr_ = nullptr;
  void* xdnn_ctx_ = nullptr;
  void* secondary_xdnn_ctx_ = nullptr;
  void* hybrid_attention_ctx_ = nullptr;
  HybridAttentionWorkspace hybrid_workspace_;
  void* xpukernel_ctx_ = nullptr;  // cached xpytorch::xpu::api::Context*

  std::vector<int32_t> rank_ids_;
  BKCLParam bkcl_param_;
};

template <>
struct DeviceExtensionTypeTraits<DEVICE_TYPE_KUNLUN> {
  typedef KunlunDeviceContextExtension<DEVICE_TYPE_KUNLUN> value_type;
};

template <>
void DeviceContextT<DEVICE_TYPE_KUNLUN>::InitializeExtension();

template <>
void DeviceContextT<DEVICE_TYPE_KUNLUN>::DestroyExtension();

}  // namespace ksana_llm
