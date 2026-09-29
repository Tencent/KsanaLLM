/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "configure/environment.h"
#include "distributed/control_message.h"
#include "distributed/node_info.h"
#include "distributed/raw_packet.h"
#include "distributed/raw_socket.h"
#include "runtime/sampling_output.h"
#include "runtime/schedule_output.h"
#include "utils/blocking_queue.h"
#include "utils/status.h"

#ifdef ENABLE_CUDA
#  include <nccl.h>
#endif

namespace ksana_llm {

class GlobalCacheFetcher;
class GlobalCachePutTracker;

// Master 监听、worker 连接的 TCP 控制面。
// 启动期同步节点、层划分、缓存块和数据通道；运行期转发 schedule / sampling，以及 global cache、pd_v2 控制包。
class ControlChannel {
 public:
  ControlChannel(PacketCreationFunc packet_creation_fn, std::shared_ptr<ScheduleOutputPool> schedule_output_pool,
                 std::shared_ptr<SamplingOutputPool> sampling_output_pool, std::shared_ptr<Context> context);
  ~ControlChannel();

  // For master node only.
  virtual Status Listen();

  // Close open port.
  virtual Status Close();

  // For slave node only.
  virtual Status Connect();

  // disconnect from master.
  virtual Status Disconnect();

  // Wait until all nodes arrive same location.
  virtual Status Barrier();

  // 只冻 socket，不再接受新连接。不停 global cache 查询队列：集群刚就绪就会 Frozen。
  virtual Status Frozen();

  // Add node to cluster.
  virtual Status AddNode();

  // Synchronize data channel on tcp mode of all executors.
  Status SynchronizeTcpDataPort(const std::vector<HostPort>& executor_host_ports,
                                std::vector<HostPort>& executor_downstream_host_ports);

#ifdef ENABLE_CUDA
  // Synchronize nccl data channel on nccl mode of all executors.
  Status SynchronizeNcclUniqueId(ncclUniqueId& nccl_unique_id);
#endif

  // Synchronize EP communicator config across all nodes.
  // Engine gets EPCommunicationConfig from executors, sends to master.
  // Master aggregates data from all nodes and broadcasts back.
  // executor_config: input vector of EPCommunicationConfig from each executor
  // aggregated_configs: output aggregated data from all nodes
  Status SynchronizeEPCommunicationConfig(const std::vector<EPCommunicationConfig>& executor_config,
                                          std::vector<EPCommunicationConfig>& aggregated_configs);

  // Synchronize model layers for every node.
  // If sampling_node_offload_layer_num > 0, offload that many layers from sampling node (node_rank == world_size - 1)
  // to other nodes evenly input:  [num_layer, num_nextn_predict_layers] output: [lower_layer_idx, upper_layer_idx,
  // lower_nextn_layer_idx, upper_nextn_layer_idx]
  Status SynchronizeNodeLayers(const std::vector<int16_t>& layer_nums, size_t mtp_step_num,
                               size_t sampling_node_offload_layer_num, std::vector<int16_t>& layer_indexes);

  // Synchronize block num.
  // input:  [device_block_num, host_block_num]
  // output: [device_block_num, host_block_num]
  Status SynchronizeCacheBlockNum(const std::vector<size_t>& block_nums, std::vector<size_t>& node_block_nums);

  // master 阻塞到 reporter 连上；reporter 进程自己连 master。其余节点直接返回。
  Status InitializeResultReporter();

  // 仅 master 向各 worker 发 shutdown，最多等 5 秒后关本机。
  virtual Status ShutdownCluster();

  // 注入 Fetcher，供 worker 查询回包走 OnDeviceComplete。
  void SetGlobalCacheFetcher(std::shared_ptr<GlobalCacheFetcher> fetcher);
  // 注入 PutTracker，供 worker Put 完成按全局卡号收齐。
  void SetGlobalCachePutTracker(std::shared_ptr<GlobalCachePutTracker> tracker);

  // master → 每个 worker：准入阶段查询，变长包。只入队，真正查询在 ModelDriver 线程。
  // 没有 worker 节点时失败。部分发送失败时，已成功的节点写入 sent_node_ranks，并继续发其余 worker。
  Status BroadcastGlobalCacheQuery(const std::vector<uint8_t>& body, std::vector<int>* sent_node_ranks);
  // worker → master：各卡结果。包里的卡号须已换成全局编号。
  Status SendGlobalCacheQueryResponse(const std::vector<uint8_t>& body);
  // 阻塞取查询请求；队列停后返回 nullptr。
  Packet* GetRecvGlobalCacheQueryPacket();
  // DestroyCluster / ModelDriver::Stop 时停队列并释放残留 Packet，叫醒阻塞的 Get。
  void StopGlobalCacheQueryRecv();

  // worker → master：IPC 报的是本机卡号；master 收包后再换成全局卡号。
  Status ReportGlobalCachePutDone(int node_rank, int local_device_id, int64_t req_id, int fa_put_blocks,
                                  int swa_put_blocks);

  // pd_v2: worker reports one request's KV-done to the entry/master.
  // The report carries this node's node_rank_ so the master can tell stages apart.
  Status ReportPdV2KvDone(uint64_t req_id, uint8_t status);
  void SetPdV2KvDoneCallback(std::function<void(uint64_t req_id, uint32_t node_rank, uint8_t status)> cb);

  // pd_v2: all-gather 各 decode stage 的 placement blob。world_size==1 时原样返回。
  // 超时失败返回，不降级成残缺拓扑。
  Status SynchronizeDecodeTopology(const char* local_payload, size_t local_size, std::string* aggregated_payload);

 protected:
  // master 收包线程：处理 worker 发来的请求。
  Status HandlePacketFromWorker(NodeInfo* node_info, Packet* packet);

  // worker 收包线程：处理 master 发来的请求。
  Status HandlePacketFromMaster(NodeInfo* node_info, Packet* packet);

 private:
  // Add node.
  virtual Status ProcessAddNodeRequest(NodeInfo* node_info, Packet* req_packet);
  virtual Status ProcessAddNodeResponse(NodeInfo* node_info, Packet* rsp_packet);

  // Add reporter.
  virtual Status ProcessAddReporterRequest(NodeInfo* node_info, Packet* req_packet);
  virtual Status ProcessAddReporterResponse(NodeInfo* node_info, Packet* rsp_packet);

  // tcp data
  virtual Status ProcessTcpDataRequest(NodeInfo* node_info, Packet* req_packet);
  virtual Status ProcessTcpDataResponse(NodeInfo* node_info, Packet* rsp_packet);

  // nccl data
#ifdef ENABLE_CUDA
  virtual Status ProcessNcclDataRequest(NodeInfo* node_info, Packet* req_packet);
  virtual Status ProcessNcclDataResponse(NodeInfo* node_info, Packet* rsp_packet);
#endif

  // EP communicator config
  virtual Status ProcessEPCommunicationConfigRequest(NodeInfo* node_info, Packet* req_packet);
  virtual Status ProcessEPCommunicationConfigResponse(NodeInfo* node_info, Packet* rsp_packet);

  // heartbeat
  virtual Status ProcessHeartbeatRequest(NodeInfo* node_info, Packet* req_packet);
  virtual Status ProcessHeartbeatResponse(NodeInfo* node_info, Packet* rsp_packet);

  // Barrier
  virtual Status ProcessBarrierRequest(NodeInfo* node_info, Packet* req_packet);
  virtual Status ProcessBarrierResponse(NodeInfo* node_info, Packet* rsp_packet);

  // Layers
  virtual Status ProcessLayerRequest(NodeInfo* node_info, Packet* req_packet);
  virtual Status ProcessLayerResponse(NodeInfo* node_info, Packet* rsp_packet);

  // cache block num
  Status ProcessBlockNumRequest(NodeInfo* node_info, Packet* req_packet);
  Status ProcessBlockNumResponse(NodeInfo* node_info, Packet* rsp_packet);

  // Schedule output, from master to worker.
  Status ProcessScheduleRequest(NodeInfo* node_info, Packet* req_packet);
  Status ProcessScheduleResponse(NodeInfo* node_info, Packet* rsp_packet);

  // Sampling output, from worker to master.
  Status ProcessSamplingOutputRequest(NodeInfo* node_info, Packet* req_packet);
  Status ProcessSamplingOutputResponse(NodeInfo* node_info, Packet* rsp_packet);

  // Process shutdown message.
  Status ProcessShutdownRequest(NodeInfo* node_info, Packet* req_packet);
  Status ProcessShutdownResponse(NodeInfo* node_info, Packet* rsp_packet);

  // 仅入队；所有权转给 GetRecv。入队失败须释放包。
  Status ProcessGlobalCacheQueryRequest(NodeInfo* node_info, Packet* req_packet);
  // 卡号已是全局编号。变长包，处理后必须释放。
  Status ProcessGlobalCacheQueryResponse(NodeInfo* node_info, Packet* rsp_packet);
  // 本机卡号换成全局卡号后再进 tracker；越界卡号丢弃但仍回 ack。
  Status ProcessGlobalCachePutDoneRequest(NodeInfo* node_info, Packet* req_packet);
  // ack 没有 body，丢掉即可。
  Status ProcessGlobalCachePutDoneResponse(NodeInfo* node_info, Packet* rsp_packet);

  // master 上直接调回调，不回包。
  Status ProcessPdV2KvDoneRequest(NodeInfo* node_info, Packet* req_packet);
  // 按 node_rank 暂存 placement blob，收齐后唤醒 master。
  Status ProcessPdV2DecodeTopologyRequest(NodeInfo* node_info, Packet* req_packet);
  // worker 收到聚合结果后唤醒 SynchronizeDecodeTopology。
  Status ProcessPdV2DecodeTopologyResponse(NodeInfo* node_info, Packet* rsp_packet);

  // heartbeat thread handle.
  virtual Status ProcessHeartbeatLoop();

  // send schedule output to workers.
  virtual Status ProcessSendScheduleOutputLoop();
  virtual Status ProcessSendSamplingOutputLoop();

  // 占位，当前没有 EP 控制包处理。
  virtual Status ProcessExpertParallelResponse(NodeInfo* node_info, Packet* req_packet) { return Status(); }
  virtual Status ProcessExpertParallelRequest(NodeInfo* node_info, Packet* req_packet) { return Status(); }

  // Generate layer distribution for all nodes
  // If sampling_node_offload_layer_num > 0, offload that many layers from sampling node (node_rank == world_size - 1)
  // to other nodes evenly
  std::vector<AllocateLayerRequest> GenerateLayerDistribution(const size_t num_layer,
                                                              const size_t num_nextn_predict_layers,
                                                              const size_t mtp_step_num,
                                                              const size_t sampling_node_offload_layer_num);

 private:
  std::shared_ptr<RawSocket> raw_socket_ = nullptr;

  // The context.
  std::shared_ptr<Context> context_ = nullptr;

  // The buffer pool.
  std::shared_ptr<ScheduleOutputPool> schedule_output_pool_ = nullptr;
  std::shared_ptr<SamplingOutputPool> sampling_output_pool_ = nullptr;

  std::string master_host_;
  uint16_t master_port_;

  size_t world_size_;
  // EP 节点数。world_size_==1 时 barrier / EP 同步按它计节点，不按 world_size_。
  size_t expert_world_size_;
  // PP 用 node_rank；仅 EP（world_size==1）时用 expert_node_rank。
  int node_rank_;

  // 每次 Barrier 递增。master 按 clock 收齐，避免旧回包唤醒新一次等待。
  int barrier_clock_idx_ = 0;

  // Whether the control channl is terminated..
  bool terminated_ = false;

  // The node ranks that has sent barrier message.
  std::unordered_map<int, std::unordered_set<int>> barrier_req_ranks_;

  // whether some operations have been finished.
  bool layer_allocated_ = false;
  bool tcp_data_allocated_ = false;
  bool nccl_data_allocated_ = false;
  bool ep_communication_config_synchronized_ = false;
  bool block_num_synchronized_ = false;
  bool reporter_initialized_ = false;
  bool pd_v2_decode_topology_synchronized_ = false;

  // The barrier clocks that has checked by master.
  std::unordered_set<int> barrier_rsp_clocks_;

  // The shutdown nodes.
  std::unordered_set<int> shutdown_nodes_;

  // Notify for barrier utility.
  std::condition_variable barrier_cv_;
  std::condition_variable shutdown_cv_;
  std::condition_variable tcp_data_cv_;
  std::condition_variable nccl_data_cv_;
  std::condition_variable ep_communication_config_cv_;
  std::condition_variable layer_allocation_cv_;
  std::condition_variable block_num_cv_;
  std::condition_variable reporter_cv_;
  std::condition_variable pd_v2_decode_topology_cv_;

  // rank to nodes and vice versa.
  std::unordered_map<int, NodeInfo> rank_nodes_;
  std::unordered_map<NodeInfo, int, NodeInfoHash, NodeInfoEqual> node_ranks_;

  // rank to tcp data node.
  std::unordered_map<int, std::vector<HostPort>> rank_tcp_data_nodes_;

  // The result state of current node.
  std::vector<HostPort> executor_downstream_host_ports_;

#ifdef ENABLE_CUDA
  ncclUniqueId nccl_unique_id_;
#endif

  // rank to EP communicator config from all executors
  std::unordered_map<int, std::vector<EPCommunicationConfig>> rank_ep_communication_configs_;

  // Aggregated EP communicator config result
  std::vector<EPCommunicationConfig> aggregated_ep_communication_configs_;

  // [lower_layer_idx, upper_layer_idx, lower_nextn_layer_idx, upper_nextn_layer_idx]
  std::vector<int16_t> node_layer_indexes_;

  // [device_block_num, host_block_num]
  std::vector<size_t> node_block_nums_;

  // rank to {device_block_num, host_block_num}
  std::unordered_map<int, std::pair<size_t, size_t>> rank_cache_block_num_;

  // The heartbeat thread & timeout.
  std::shared_ptr<std::thread> heartbeat_thread_ = nullptr;
  size_t heartbeat_timeout_secs_ = 120;
  size_t heartbeat_interval_secs_ = 30;

  // rank to timestamp.
  std::unordered_map<int, time_t> node_heartbeat_timestamp_;

  // Send packet threads.
  std::shared_ptr<std::thread> send_schedule_output_thread_ = nullptr;
  std::shared_ptr<std::thread> send_sampling_output_thread_ = nullptr;

  std::shared_ptr<GlobalCacheFetcher> global_cache_fetcher_;
  std::shared_ptr<GlobalCachePutTracker> global_cache_put_tracker_;
  // worker 收 Query 请求；与 CONTROL_REQ_SCHEDULE 分队列，Get 不挂 Schedule。
  BlockingQueue<Packet*> global_cache_query_recv_queue_;

  // master 收到 KV-done 时调用；未设置则丢掉。
  std::function<void(uint64_t req_id, uint32_t node_rank, uint8_t status)> pd_v2_kv_done_cb_;
  // master 按 rank 暂存各 stage blob。聚合串按 rank 顺序拼接，每段前带 uint32 长度。
  std::unordered_map<int, std::string> rank_pd_v2_decode_topology_;
  std::string aggregated_pd_v2_decode_topology_;

  // Protect multi-thread receive handles.
  std::mutex mutex_;
};

}  // namespace ksana_llm
