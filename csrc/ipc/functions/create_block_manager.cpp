/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ipc/functions/create_block_manager.h"

#include "cache_manager/block_allocator/block_allocator_interface.h"
#include "ipc/core/ipc_func_serialization.h"
#include "utils/logger.h"
#include "utils/memory_allocator.h"
#include "utils/ret_code.h"
#include "utils/status.h"

namespace ksana_llm {

// Helper: serialize a BlockAllocatorManagerConfig map into the buffer.
static void SerializeBlockAllocatorManagerConfig(const BlockAllocatorManagerConfig& cfg, void* ptr, size_t& bytes) {
  size_t group_size = cfg.size();
  SerializePod<size_t>(group_size, ptr, bytes);
  for (const auto& [dp_id, config] : cfg) {
    SerializePod<int>(dp_id, ptr, bytes);
    SerializeVector<int>(config.devices, ptr, bytes);
    SerializePod<size_t>(config.device_block_num, ptr, bytes);
    SerializePod<size_t>(config.host_block_num, ptr, bytes);
    SerializePod<size_t>(config.block_size, ptr, bytes);
  }
}

// Helper: deserialize a BlockAllocatorManagerConfig map from the buffer.
static void DeserializeBlockAllocatorManagerConfig(BlockAllocatorManagerConfig& cfg, const void* ptr, size_t& offset) {
  size_t group_size = DeserializePod<size_t>(ptr, offset);
  for (size_t i = 0; i < group_size; ++i) {
    int dp_id = DeserializePod<int>(ptr, offset);
    BlockAllocatorGroupConfig config;
    DeserializeVector<int>(config.devices, ptr, offset);
    config.device_block_num = DeserializePod<size_t>(ptr, offset);
    config.host_block_num = DeserializePod<size_t>(ptr, offset);
    config.block_size = DeserializePod<size_t>(ptr, offset);
    cfg[dp_id] = config;
  }
}

Status CreateBlockManagerRequest::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeBlockAllocatorManagerConfig(block_allocator_manager_config, ptr, *bytes);
  SerializeBlockAllocatorManagerConfig(draft_block_allocator_manager_config, ptr, *bytes);
  SerializeBlockAllocatorManagerConfig(swa_block_allocator_manager_config, ptr, *bytes);
  SerializeBlockAllocatorManagerConfig(mamba_block_allocator_manager_config, ptr, *bytes);
  return Status();
}

Status CreateBlockManagerRequest::Deserialize(const void* ptr) {
  size_t offset = 0;
  DeserializeBlockAllocatorManagerConfig(block_allocator_manager_config, ptr, offset);
  DeserializeBlockAllocatorManagerConfig(draft_block_allocator_manager_config, ptr, offset);
  DeserializeBlockAllocatorManagerConfig(swa_block_allocator_manager_config, ptr, offset);
  DeserializeBlockAllocatorManagerConfig(mamba_block_allocator_manager_config, ptr, offset);
  return Status();
}

Status CreateBlockManagerResponse::Serialize(void* ptr, size_t* bytes) const {
  SerializeInit(*bytes);
  SerializeStatus(result_status, ptr, *bytes);
  return Status();
}

Status CreateBlockManagerResponse::Deserialize(const void* ptr) {
  size_t offset = 0;
  result_status = DeserializeStatus(ptr, offset);
  return Status();
}

void CreateBlockManagerCallable::SetBlockAllocatorManager(
    std::shared_ptr<BlockAllocatorManagerInterface> block_allocator_manager) {
  block_allocator_manager_ = block_allocator_manager;
}

void CreateBlockManagerCallable::SetDraftBlockAllocatorManager(
    std::shared_ptr<BlockAllocatorManagerInterface> draft_block_allocator_manager) {
  draft_block_allocator_manager_ = draft_block_allocator_manager;
}

void CreateBlockManagerCallable::SetSwaBlockAllocatorManager(
    std::shared_ptr<BlockAllocatorManagerInterface> swa_block_allocator_manager) {
  swa_block_allocator_manager_ = swa_block_allocator_manager;
}

void CreateBlockManagerCallable::SetMambaBlockAllocatorManager(
    std::shared_ptr<BlockAllocatorManagerInterface> mamba_block_allocator_manager) {
  mamba_block_allocator_manager_ = mamba_block_allocator_manager;
}

void CreateBlockManagerCallable::SetPdV2Connector(std::shared_ptr<pd_v2::PdV2ConnectorInterface> connector,
                                                  std::shared_ptr<Environment> env, int dp_group_id,
                                                  int device_idx_in_dp_group) {
  pd_v2_connector_ = std::move(connector);
  env_for_pd_v2_ = std::move(env);
  dp_group_id_ = dp_group_id;
  device_idx_in_dp_group_ = device_idx_in_dp_group;
}

Status CreateBlockManagerCallable::Call(const IpcRequest* request, IpcResponse* response, IpcContext* context) {
  const CreateBlockManagerRequest* real_req = reinterpret_cast<const CreateBlockManagerRequest*>(request);
  block_allocator_manager_->Initialize(real_req->block_allocator_manager_config);
  if (draft_block_allocator_manager_ && !real_req->draft_block_allocator_manager_config.empty()) {
    draft_block_allocator_manager_->Initialize(real_req->draft_block_allocator_manager_config);
  }
  // Initialize SWA block allocator manager when SWA is enabled and the manager has been registered.
  if (swa_block_allocator_manager_ && !real_req->swa_block_allocator_manager_config.empty()) {
    swa_block_allocator_manager_->Initialize(real_req->swa_block_allocator_manager_config);
  } else if (!swa_block_allocator_manager_ && !real_req->swa_block_allocator_manager_config.empty()) {
    // Engine created a SWA group but this executor has no manager: SWA block ids will not
    // resolve to device pointers and the GDN/DSA snapshot path degrades to a no-op.
    KLLM_LOG_ERROR << "Executor has no SWA block allocator manager; the SWA pool sent by the engine is dropped. "
                      "SWA block ids will not resolve to device pointers.";
  }
  // Initialize the Mamba state pool allocator manager (after FA/SWA, aligned with their order).
  if (mamba_block_allocator_manager_ && !real_req->mamba_block_allocator_manager_config.empty()) {
    mamba_block_allocator_manager_->Initialize(real_req->mamba_block_allocator_manager_config);
  }

  // pd_v2 hook: after the contiguous KV pool is allocated, register it
  // with Mooncake so peer Prefill engines can RDMA-WRITE into it. Skipped
  // when pd_v2 is disabled (connector pointer left null at bootstrap).
  if (pd_v2_connector_ != nullptr && env_for_pd_v2_ != nullptr) {
    // Pick this executor's own attn_dp BlockAllocatorGroup, then the
    // matching DeviceBlockAllocator inside it. Coordinates were
    // computed at boot from the global TP/DP topology:
    //   dp_group_id            = executor_id / attn_TP
    //   device_idx_in_dp_group = executor_id % attn_TP
    // Hardcoding `(0, 0)` (or `(0, executor_id)`) only works for
    // attn_DP=1 — under attn_DP > 1 each executor process owns a
    // distinct group and the lookup must reflect that.
    auto group = block_allocator_manager_->GetBlockAllocatorGroup(dp_group_id_);
    if (group == nullptr) {
      KLLM_LOG_WARNING << "pd_v2 RegisterKvPool skipped: BlockAllocatorGroup(" << dp_group_id_ << ") is null";
      return Status();
    }
    auto dev_alloc = group->GetDeviceBlockAllocator(device_idx_in_dp_group_);
    if (dev_alloc == nullptr) {
      KLLM_LOG_WARNING << "pd_v2 RegisterKvPool skipped: DeviceBlockAllocator(dp_group_id=" << dp_group_id_
                       << " device_idx_in_dp_group=" << device_idx_in_dp_group_ << ") is null";
      return Status();
    }
    void* base = dev_alloc->GetBlocksBasePtr();
    if (base == nullptr) {
      KLLM_LOG_WARNING << "pd_v2 RegisterKvPool skipped: GetBlocksBasePtr() returned null. "
                       << "Ensure setting.connector.backend=v2 so the contiguous-KV gate fires.";
      return Status();
    }
    const auto& cfg = group->GetBlockAllocatorGroupConfig();
    const size_t num_blocks = cfg.device_block_num;
    const size_t block_size = cfg.block_size;
    // One extra slot is reserved by PreAllocateBlocks (block_num+1)*block_size,
    // include it in the registered region so peers can use any logical id.
    const size_t total_bytes = (num_blocks + 1) * block_size;
    auto model_config = env_for_pd_v2_->GetBaseModelConfig();
    if (!model_config) {
      KLLM_LOG_ERROR << "pd_v2 model config not initialized";
      return Status(RET_MODEL_INVALID, "pd_v2 model config not initialized");
    }
    // pd_v2 注册的 num_layers 必须与本地 KV cache block 布局的层数【严格一致】，因为
    // PdV2KvDispatcher 用 element_size = block_size / num_layers 反推每层字节数，再乘以
    // 传输层数得到整块字节。block 布局层数由 pipeline_config 决定（见
    // DeepSeekV4CacheLayout::Initialize 与 InferenceEngine 的 layer range 设置）：
    //   本节点主层数 = upper_layer_idx - lower_layer_idx + 1
    //   nextn/MTP 层数 = 仅当 predict_nextn(lower_nextn_layer_idx >= num_layer) 时才计入
    // 而 MTP 层只有在运行时 mtp_step_num>0 时才会被 pipeline_config 计入。
    //
    // 【修复】此前用 model_config.num_layer + num_nextn_predict_layers 是错的：
    // num_nextn_predict_layers 是模型“结构”参数（模型带 MTP 权重即 >0），与运行时是否启用
    // MTP 无关。当 mtp_step_num=0 时，本地布局只有 num_layer 层，却被注册成 num_layer+1，
    // 使 dispatcher 的 element_size 偏小；整块传输时 chunk_bytes = element_size * 主层数 <
    // block_size，导致每个 FA block 尾部约 1/N 的 KV 少传 → Decode 高层 KV 为脏值 →
    // decode 乱码/重复。改为按 pipeline_config 的实际层数计算（同时天然兼容 pipeline 并行
    // 下本节点只持有部分层、以及 mtp_step_num=0 关闭 MTP 的情形）。
    PipelineConfig pipeline_config;
    env_for_pd_v2_->GetPipelineConfig(pipeline_config);
    size_t num_layers = 0;
    if (pipeline_config.lower_layer_idx >= 0 && pipeline_config.upper_layer_idx >= 0) {
      const size_t main_layer_num =
          static_cast<size_t>(pipeline_config.upper_layer_idx - pipeline_config.lower_layer_idx + 1);
      const bool predict_nextn =
          static_cast<int>(pipeline_config.lower_nextn_layer_idx) >= static_cast<int>(model_config->num_layer);
      const size_t nextn_layer_num =
          predict_nextn
              ? static_cast<size_t>(pipeline_config.upper_nextn_layer_idx - pipeline_config.lower_nextn_layer_idx + 1)
              : 0;
      num_layers = main_layer_num + nextn_layer_num;
    } else {
      // pipeline range 未初始化（异常兜底）：退回全模型主层数。此路径下 MTP 层未知，
      // 不纳入（与 mtp 关闭时布局一致），至少保证不多算 MTP 层导致 element_size 偏小。
      num_layers = model_config->num_layer;
      KLLM_LOG_WARNING << "pd_v2 RegisterKvPool: pipeline_config layer range uninitialized "
                       << "(lower=" << pipeline_config.lower_layer_idx << " upper=" << pipeline_config.upper_layer_idx
                       << "), fallback num_layers=" << num_layers;
    }
    RuntimeConfig runtime_config;
    env_for_pd_v2_->GetRuntimeConfig(runtime_config);
    // The peer derives element_size = block_size / num_layers; EAGLE3's Draft pool is a different size.
    KLLM_CHECK_WITH_INFO(runtime_config.eagle3_step_num == 0,
                         "pd_v2 cannot register an EAGLE3 KV pool: the composite block has layers of "
                         "differing sizes, which RegisterKvPool's uniform num_layers cannot express.");
    Status s = pd_v2_connector_->RegisterKvPool(base, total_bytes, block_size, num_blocks, num_layers);
    if (!s.OK()) {
      KLLM_LOG_ERROR << "pd_v2 RegisterKvPool failed: " << s.GetMessage();
      // Don't propagate as a CreateBlockManager error — pd_v2 wiring is
      // orthogonal to local block management. Engine GetKvBufferVa will
      // surface the failure when it tries to read the (still unset) base_va.
    } else {
      KLLM_LOG_INFO << "pd_v2 RegisterKvPool: base=" << base << " total_bytes=" << total_bytes
                    << " block_size=" << block_size << " num_blocks=" << num_blocks << " num_layers=" << num_layers;
    }

    // pd_v2 SWA pool 注册 (DeepSeek-V4)：SWA pool 与主 KV pool 同构 —— 独立的连续显存池，
    // 按 block_id * swa_block_size 寻址。SWA block 整块传输 (含 tail_attn/tail_indexer，
    // 承载 c4/c4-indexer compressor 状态)，dispatcher 只需 base + swa_block_size 计算偏移。
    // 仅当模型启用 sliding window (executor 侧注入了 swa_block_allocator_manager_) 时才注册。
    if (swa_block_allocator_manager_ != nullptr) {
      auto swa_group = swa_block_allocator_manager_->GetBlockAllocatorGroup(dp_group_id_);
      if (swa_group == nullptr) {
        KLLM_LOG_WARNING << "pd_v2 RegisterSwaPool skipped: SWA BlockAllocatorGroup(" << dp_group_id_ << ") is null";
      } else {
        auto swa_dev_alloc = swa_group->GetDeviceBlockAllocator(device_idx_in_dp_group_);
        void* swa_base = (swa_dev_alloc == nullptr) ? nullptr : swa_dev_alloc->GetBlocksBasePtr();
        if (swa_base == nullptr) {
          KLLM_LOG_WARNING << "pd_v2 RegisterSwaPool skipped: SWA GetBlocksBasePtr() returned null "
                              "(dp_group_id="
                           << dp_group_id_ << " device_idx_in_dp_group=" << device_idx_in_dp_group_ << ")";
        } else {
          const auto& swa_cfg = swa_group->GetBlockAllocatorGroupConfig();
          const size_t swa_num_blocks = swa_cfg.device_block_num;
          const size_t swa_block_size = swa_cfg.block_size;
          // One extra slot reserved by PreAllocateBlocks ((num_blocks+1)*block_size), same as main KV.
          const size_t swa_total_bytes = (swa_num_blocks + 1) * swa_block_size;
          Status ss = pd_v2_connector_->RegisterSwaPool(swa_base, swa_total_bytes, swa_block_size, swa_num_blocks);
          if (!ss.OK()) {
            KLLM_LOG_ERROR << "pd_v2 RegisterSwaPool failed: " << ss.GetMessage();
          } else {
            KLLM_LOG_INFO << "pd_v2 RegisterSwaPool: base=" << swa_base << " total_bytes=" << swa_total_bytes
                          << " block_size=" << swa_block_size << " num_blocks=" << swa_num_blocks;
          }
        }
      }
    }
  }
  return Status();
}

Status CreateBlockManagerCallback::Call(const IpcResponse* response, IpcContext* context) {
  const CreateBlockManagerResponse* rsp = reinterpret_cast<const CreateBlockManagerResponse*>(response);
  if (!rsp->result_status.OK()) {
    KLLM_LOG_ERROR << "Create block manager failed, info: " << rsp->result_status.GetMessage();
    load_status = rsp->result_status;
  }
  Notify();
  return Status();
}

}  // namespace ksana_llm
