/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "distributed/control_channel.h"

#include "configure/context.h"
#include "utils/status.h"

namespace ksana_llm {

class GlobalCacheFetcher;
class GlobalCachePutTracker;

// manage all the distributed pipeline nodes.
class DistributedControlCoordinator {
 public:
  DistributedControlCoordinator(PacketCreationFunc packet_creation_fn,
                                std::shared_ptr<ScheduleOutputPool> schedule_output_pool,
                                std::shared_ptr<SamplingOutputPool> sampling_output_pool,
                                std::shared_ptr<Context> context);
  ~DistributedControlCoordinator();

  // Initialize and destroy the distributed cluster.
  Status InitializeCluster();
  void DestroyCluster();

  // Synchronize layers and block num.
  // If sampling_node_offload_layer_num > 0, offload that many layers from sampling node (node_rank == world_size - 1)
  // to other nodes evenly input:  [num_layer, num_nextn_predict_layers] output: [lower_layer_idx, upper_layer_idx,
  // lower_nextn_layer_idx, upper_nextn_layer_idx]
  Status SynchronizeNodeLayers(const std::vector<int16_t>& layer_nums, size_t mtp_step_num,
                               size_t sampling_node_offload_layer_num, std::vector<int16_t>& layer_indexes);

  // Synchronize block num.
  // input:  [device_block_num, host_block_num]
  // output: [device_block_num, host_block_num]
  Status SynchronizeCacheBlockNum(const std::vector<size_t>& block_nums, std::vector<size_t>& node_block_nums);

  // Synchronize data channel on tcp mode of all executors.
  Status SynchronizeTcpDataPort(const std::vector<HostPort>& executor_host_ports,
                                std::vector<HostPort>& executor_downstream_host_ports);

#ifdef ENABLE_CUDA
  // Synchronize nccl data channel on nccl mode of all executors.
  Status SynchronizeNcclUniqueId(ncclUniqueId& nccl_unique_id);
#endif

  // Synchronize EP communicator config across all nodes.
  // Engine gets EPCommunicationConfig from executors, sends to master.
  // Master aggregates config from all nodes and broadcasts back.
  // executor_comm_configs: input vector of EPCommunicationConfig from each executor
  // aggregated_comm_configs: output aggregated config from all nodes
  Status SynchronizeEPCommunicationConfig(const std::vector<EPCommunicationConfig>& executor_comm_configs,
                                          std::vector<EPCommunicationConfig>& aggregated_comm_configs);

  // Create control channel used for result report.
  Status InitializeResultReporter();

  // Stop to accept any new connection.
  void Frozen();

  // Stop to accept any new connection.
  Status Barrier();

  // 转发给 ControlChannel；channel 为空时 no-op。
  void SetGlobalCacheFetcher(std::shared_ptr<GlobalCacheFetcher> fetcher);
  // 转发给 ControlChannel；channel 为空时 no-op。
  void SetGlobalCachePutTracker(std::shared_ptr<GlobalCachePutTracker> tracker);
  // 包内节点号只给 worker 核对日志；执行时以本机 GetNodeRank() 为准。block id 原样下发。
  // sent_node_ranks 写入已成功发出的 worker 节点，供 Fetcher 只给没发到的节点记失败。
  Status BroadcastGlobalCacheQuery(int64_t req_id, const std::vector<int>& token_ids, size_t local_cached_len,
                                   int block_size, const std::vector<int>& kv_cache_block_ids,
                                   const std::vector<int>& swa_kv_cache_block_ids,
                                   const std::vector<size_t>& swa_block_idx_offsets, size_t swa_window_block_num,
                                   size_t max_cached_len, std::vector<int>* sent_node_ranks);
  // worker → master：卡号已换成全局编号的各卡结果。
  Status SendGlobalCacheQueryResponse(const std::vector<uint8_t>& body);
  // 阻塞取查询请求；channel 为空或队列已停返回 nullptr。
  Packet* GetRecvGlobalCacheQueryPacket();
  // DestroyCluster / ModelDriver::Stop 时停队列，叫醒阻塞的 Get。
  void StopGlobalCacheQueryRecv();
  // 这里报的是本机卡号，不是全局卡号；master 收包后再换成全局编号。
  Status ReportGlobalCachePutDone(int node_rank, int local_device_id, int64_t req_id, int fa_put_blocks,
                                  int swa_put_blocks);

  Status ReportPdV2KvDone(uint64_t req_id, uint8_t status);
  void SetPdV2KvDoneCallback(std::function<void(uint64_t req_id, uint32_t node_rank, uint8_t status)> cb);
  Status SynchronizeDecodeTopology(const char* local_payload, size_t local_size, std::string* aggregated_payload);

 private:
  // Global context.
  std::shared_ptr<Context> context_ = nullptr;

  // control communication, for engine process only.
  std::shared_ptr<ControlChannel> control_channel_ = nullptr;
};

}  // namespace ksana_llm
