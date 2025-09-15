/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "distributed/distributed_data_coordinator.h"

#include <stdexcept>

#include "fmt/core.h"
#include "utils/device_utils.h"
#include "utils/logger.h"
#include "utils/singleton.h"

namespace ksana_llm {

DistributedDataCoordinator::DistributedDataCoordinator(PacketCreationFunc packet_creation_fn,
                                                       HiddenUnitBufferPool* hidden_unit_buffer_pool,
                                                       std::shared_ptr<Context> context) {
  context_ = context;
  packet_creation_fn_ = packet_creation_fn;
  hidden_unit_buffer_pool_ = hidden_unit_buffer_pool;
}

DistributedDataCoordinator::~DistributedDataCoordinator() { tcp_data_channel_.reset(); }

Status DistributedDataCoordinator::InitializeTcpDataChannel() {
  tcp_data_channel_ = std::make_shared<TcpDataChannel>(packet_creation_fn_, hidden_unit_buffer_pool_);
  return Status();
}

#ifdef ENABLE_CUDA
Status DistributedDataCoordinator::InitializeNcclDataChannl() {
  nccl_data_channel_ = std::make_shared<NcclDataChannel>(hidden_unit_buffer_pool_, context_);
  return Status();
}
#endif

Status DistributedDataCoordinator::Listen(std::string& node_host, uint16_t& node_port) {
  return tcp_data_channel_->Listen(node_host, node_port);
}

Status DistributedDataCoordinator::Connect(const std::string& downstream_host, uint16_t downstream_port) {
  return tcp_data_channel_->Connect(downstream_host, downstream_port);
}

#ifdef ENABLE_CUDA
Status DistributedDataCoordinator::InitializeNcclCluster(ncclUniqueId nccl_unique_id) {
  return nccl_data_channel_->InitializeNcclCluster(nccl_unique_id);
}
#endif

void DistributedDataCoordinator::Frozen() {
  if (tcp_data_channel_) {
    tcp_data_channel_->Frozen();
  }
}

void DistributedDataCoordinator::DestroyCluster() {
  if (tcp_data_channel_) {
    tcp_data_channel_->Disconnect();
    tcp_data_channel_->Close();
  }

#ifdef ENABLE_CUDA
  if (nccl_data_channel_) {
    nccl_data_channel_->DestroyNcclCluster();
  }
#endif
}

}  // namespace ksana_llm
