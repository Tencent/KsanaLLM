/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "distributed/distributed_control_coordinator.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "fmt/core.h"
#include "ipc/functions/global_cache_query.h"
#include "profiler/timer.h"
#include "utils/logger.h"
#include "utils/ret_code.h"

namespace ksana_llm {

DistributedControlCoordinator::DistributedControlCoordinator(PacketCreationFunc packet_creation_fn,
                                                             std::shared_ptr<ScheduleOutputPool> schedule_output_pool,
                                                             std::shared_ptr<SamplingOutputPool> sampling_output_pool,
                                                             std::shared_ptr<Context> context) {
  context_ = context;
  control_channel_ =
      std::make_shared<ControlChannel>(packet_creation_fn, schedule_output_pool, sampling_output_pool, context_);
}

DistributedControlCoordinator::~DistributedControlCoordinator() { control_channel_.reset(); }

// Extract function for pipeline parallel later.
Status DistributedControlCoordinator::InitializeCluster() {
  // Determine if current node is chief/master:
  // For PP mode (world_size > 1): use IsDistributedWorker()
  // For EP-only mode (world_size == 1, expert_world_size > 1): use IsExpertParallelChief()
  bool is_chief = context_->global->IsStandalone() ? context_->global->IsExpertParallelChief()
                                                   : !context_->global->IsDistributedWorker();

  if (is_chief) {
    // Port maybe not released yet by previous process, try listen at most 600 seconds.
    const int max_try_times = 600;
    int try_times = max_try_times;
    while (--try_times >= 0) {
      Status status = control_channel_->Listen();
      if (status.OK()) {
        break;
      }

      if (try_times == max_try_times - 1) {
        KLLM_LOG_WARNING << "Listen on " << context_->global->GetMasterHost() << ":"
                         << context_->global->GetMasterPort() << " failed: " << status.GetMessage()
                         << ", will retry in " << max_try_times << " seconds.";
      }

      if (try_times == 0) {
        KLLM_LOG_ERROR << "Listen on " << context_->global->GetMasterHost() << ":" << context_->global->GetMasterPort()
                       << " failed after " << max_try_times << " retries: " << status.GetMessage();
        throw std::runtime_error(fmt::format("Listen on {}:{} error: {}", context_->global->GetMasterHost(),
                                             context_->global->GetMasterPort(), status.GetMessage()));
      }
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  } else {
    // Server maybe not ready, try connection at most 600 seconds.
    const int max_try_times = 600;
    int try_times = max_try_times;
    while (--try_times >= 0) {
      Status status = control_channel_->Connect();
      if (status.OK()) {
        break;
      }

      if (try_times == max_try_times - 1) {
        KLLM_LOG_WARNING << "Connect to " << context_->global->GetMasterHost() << ":"
                         << context_->global->GetMasterPort() << " failed: " << status.GetMessage()
                         << ", will retry in " << max_try_times << " seconds.";
      }

      if (try_times == 0) {
        KLLM_LOG_ERROR << "Connect to " << context_->global->GetMasterHost() << ":" << context_->global->GetMasterPort()
                       << " failed after " << max_try_times << " retries: " << status.GetMessage();
        throw std::runtime_error(fmt::format("Connect to {}:{} error: {}", context_->global->GetMasterHost(),
                                             context_->global->GetMasterPort(), status.GetMessage()));
      }
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }

    Status status = control_channel_->AddNode();
    if (!status.OK()) {
      throw std::runtime_error(
          fmt::format("Register node rank {} error: {}", context_->global->GetNodeRank(), status.GetMessage()));
    }
  }

  // Wait until all nodes connected.
  control_channel_->Barrier();

  return Status();
}

Status DistributedControlCoordinator::SynchronizeTcpDataPort(const std::vector<HostPort>& executor_host_ports,
                                                             std::vector<HostPort>& executor_downstream_host_ports) {
  return control_channel_->SynchronizeTcpDataPort(executor_host_ports, executor_downstream_host_ports);
}

#ifdef ENABLE_CUDA
Status DistributedControlCoordinator::SynchronizeNcclUniqueId(ncclUniqueId& nccl_unique_id) {
  return control_channel_->SynchronizeNcclUniqueId(nccl_unique_id);
}
#endif

Status DistributedControlCoordinator::SynchronizeEPCommunicationConfig(
    const std::vector<EPCommunicationConfig>& executor_comm_configs,
    std::vector<EPCommunicationConfig>& aggregated_comm_configs) {
  return control_channel_->SynchronizeEPCommunicationConfig(executor_comm_configs, aggregated_comm_configs);
}

Status DistributedControlCoordinator::SynchronizeNodeLayers(const std::vector<int16_t>& layer_nums, size_t mtp_step_num,
                                                            size_t sampling_node_offload_layer_num,
                                                            std::vector<int16_t>& layer_indexes) {
  return control_channel_->SynchronizeNodeLayers(layer_nums, mtp_step_num, sampling_node_offload_layer_num,
                                                 layer_indexes);
}

Status DistributedControlCoordinator::SynchronizeCacheBlockNum(const std::vector<size_t>& block_nums,
                                                               std::vector<size_t>& node_block_nums) {
  return control_channel_->SynchronizeCacheBlockNum(block_nums, node_block_nums);
}

Status DistributedControlCoordinator::InitializeResultReporter() {
  return control_channel_->InitializeResultReporter();
}

void DistributedControlCoordinator::Frozen() {
  if (control_channel_) {
    control_channel_->Frozen();
  }
}

Status DistributedControlCoordinator::Barrier() { return control_channel_->Barrier(); }

Status DistributedControlCoordinator::ReportPdV2KvDone(uint64_t req_id, uint8_t status) {
  return control_channel_->ReportPdV2KvDone(req_id, status);
}

void DistributedControlCoordinator::SetPdV2KvDoneCallback(
    std::function<void(uint64_t req_id, uint32_t node_rank, uint8_t status)> cb) {
  control_channel_->SetPdV2KvDoneCallback(std::move(cb));
}

Status DistributedControlCoordinator::SynchronizeDecodeTopology(const char* local_payload, size_t local_size,
                                                                std::string* aggregated_payload) {
  return control_channel_->SynchronizeDecodeTopology(local_payload, local_size, aggregated_payload);
}

void DistributedControlCoordinator::DestroyCluster() {
  if (control_channel_) {
    // 关连接前先唤醒 Query 阻塞 Get。
    control_channel_->StopGlobalCacheQueryRecv();
  }
  if (!context_->global->IsDistributedWorker()) {
    control_channel_->Close();
  } else {
    control_channel_->Disconnect();
  }
}

// 转发给 ControlChannel；channel 为空时 no-op。
void DistributedControlCoordinator::SetGlobalCacheFetcher(std::shared_ptr<GlobalCacheFetcher> fetcher) {
  if (control_channel_) {
    control_channel_->SetGlobalCacheFetcher(std::move(fetcher));
  }
}

// 转发给 ControlChannel；channel 为空时 no-op。
void DistributedControlCoordinator::SetGlobalCachePutTracker(std::shared_ptr<GlobalCachePutTracker> tracker) {
  if (control_channel_) {
    control_channel_->SetGlobalCachePutTracker(std::move(tracker));
  }
}

// 序列化后广播。包内节点号只给日志，worker 以本机 GetNodeRank() 为准。block id 原样下发。
// sent_node_ranks 透传给 channel，记录已成功发出的 worker 节点。
Status DistributedControlCoordinator::BroadcastGlobalCacheQuery(int64_t req_id, const std::vector<int>& token_ids,
                                                                size_t local_cached_len, int block_size,
                                                                const std::vector<int>& kv_cache_block_ids,
                                                                const std::vector<int>& swa_kv_cache_block_ids,
                                                                const std::vector<size_t>& swa_block_idx_offsets,
                                                                size_t swa_window_block_num, size_t max_cached_len,
                                                                std::vector<int>* sent_node_ranks) {
  if (!control_channel_) {
    return Status(RET_RUNTIME_FAILED, "BroadcastGlobalCacheQuery control channel is null");
  }
  GlobalCacheQueryRequest query;
  query.req_id = req_id;
  query.token_ids = token_ids;
  query.local_cached_len = local_cached_len;
  query.block_size = block_size;
  query.kv_cache_block_ids = kv_cache_block_ids;
  query.enqueue_wall_us = ProfileTimer::GetCurrentTimeInUs();
  query.swa_kv_cache_block_ids = swa_kv_cache_block_ids;
  query.swa_block_idx_offsets = swa_block_idx_offsets;
  query.swa_window_block_num = swa_window_block_num;
  query.max_cached_len = max_cached_len;

  const int tp_size = static_cast<int>(std::max<size_t>(1, context_->global->GetAttentionTensorParallelSize()));
  // worker 以本机 GetNodeRank() 为准；包内节点号只给日志核对。
  const int pp_rank = static_cast<int>(context_->global->GetNodeRank());
  std::vector<uint8_t> body;
  Status st = SerializeGlobalCachePpQuery(pp_rank, tp_size, query, &body);
  if (!st.OK()) {
    return st;
  }
  return control_channel_->BroadcastGlobalCacheQuery(body, sent_node_ranks);
}

// worker → master：卡号已换成全局编号的各卡结果。
Status DistributedControlCoordinator::SendGlobalCacheQueryResponse(const std::vector<uint8_t>& body) {
  if (!control_channel_) {
    return Status(RET_RUNTIME_FAILED, "SendGlobalCacheQueryResponse control channel is null");
  }
  return control_channel_->SendGlobalCacheQueryResponse(body);
}

// 阻塞取 Query 请求；channel 为空返回 nullptr。
Packet* DistributedControlCoordinator::GetRecvGlobalCacheQueryPacket() {
  if (!control_channel_) {
    return nullptr;
  }
  return control_channel_->GetRecvGlobalCacheQueryPacket();
}

// 转给 channel 停队列；channel 为空则 no-op。
void DistributedControlCoordinator::StopGlobalCacheQueryRecv() {
  if (control_channel_) {
    control_channel_->StopGlobalCacheQueryRecv();
  }
}

// 转发本机卡号；master 收包后再换成全局卡号。
Status DistributedControlCoordinator::ReportGlobalCachePutDone(int node_rank, int local_device_id, int64_t req_id,
                                                               int fa_put_blocks, int swa_put_blocks) {
  if (!control_channel_) {
    return Status(RET_RUNTIME_FAILED, "ReportGlobalCachePutDone control channel is null");
  }
  return control_channel_->ReportGlobalCachePutDone(node_rank, local_device_id, req_id, fa_put_blocks, swa_put_blocks);
}

}  // namespace ksana_llm
