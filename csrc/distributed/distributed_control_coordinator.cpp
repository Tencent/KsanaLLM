/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "distributed/distributed_control_coordinator.h"

#include <stdexcept>

#include "fmt/core.h"
#include "utils/logger.h"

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
  if (!context_->global->IsDistributedWorker()) {
    Status status = control_channel_->Listen();
    if (!status.OK()) {
      throw std::runtime_error(fmt::format("Listen on {}:{} error: {}", context_->global->GetMasterHost(),
                                           context_->global->GetMasterPort(), status.GetMessage()));
    }
  } else {
    // Server maybe not ready, try connection at most 600 seconds.
    int try_times = 600;
    while (--try_times >= 0) {
      Status status = control_channel_->Connect();
      if (status.OK()) {
        break;
      }

      if (try_times == 0) {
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

Status DistributedControlCoordinator::SynchronizeNodeLayers(const std::vector<int16_t>& layer_nums,
                                                            bool enable_mtp_module, size_t master_offload_layer_num,
                                                            std::vector<int16_t>& layer_indexes) {
  return control_channel_->SynchronizeNodeLayers(layer_nums, enable_mtp_module, master_offload_layer_num,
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

void DistributedControlCoordinator::DestroyCluster() {
  if (!context_->global->IsDistributedWorker()) {
    control_channel_->Close();
  } else {
    control_channel_->Disconnect();
  }
}

}  // namespace ksana_llm
