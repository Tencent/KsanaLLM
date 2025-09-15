/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <thread>

#include "data_hub/hidden_unit_buffer.h"
#include "utils/blocking_queue.h"
#include "utils/context.h"
#include "utils/waiter.h"

namespace ksana_llm {

// A fast data channel implement using NCCL.
class NcclDataChannel {
 public:
  NcclDataChannel(HiddenUnitBufferPool* hidden_unit_buffer_pool, std::shared_ptr<Context> context);
  ~NcclDataChannel();

  Status InitializeNcclCluster(ncclUniqueId nccl_unique_id);
  Status DestroyNcclCluster();

 protected:
  // Convert data type to nccl data type.
#ifdef ENABLE_CUDA
  Status GetNcclDataType(DataType dtype, ncclDataType_t& nccl_dtype);
#endif

 private:
  // Send or receive hidden unit through nccl.
  Status ProcessDeviceBuffer(HiddenUnitDeviceBuffer* hidden_unit, bool is_send);

  // Thread loop.
  Status ProcessRecvLoop();
  Status ProcessSendLoop();

  // just mark as called ncclsend / ncclrecv functions.
  // donot actually send done or really recved the data.
  void NotifyRecvCommandLaunched(HiddenUnitDeviceBuffer* hidden_unit);
  void NotifySendCommandLaunched(HiddenUnitDeviceBuffer* hidden_unit);

  size_t GetRecordEventsBatchId(size_t multi_batch_id);
  void WaitUtilRecvFinished(HiddenUnitDeviceBuffer* hidden_unit);

  // keep send and recv in order to have better performance.
  void WaitLastRecvDone();

 private:
  int device_id_;

#ifdef ENABLE_CUDA
  ncclUniqueId nccl_unique_id_;

  // The communicator for current device.
  ncclComm_t communicator_;
#endif

  // [multi_batch_id, device_id]
  std::vector<std::vector<Event>> recved_events_;

  // The upstream and downstream device ranks.
  std::vector<int> upstream_dev_ranks_;
  std::vector<int> downstream_dev_ranks_;

  // The context.
  std::shared_ptr<Context> context_ = nullptr;

  // The buffer pool.
  HiddenUnitBufferPool* hidden_unit_buffer_pool_ = nullptr;

  // Receive data buffer from remote.
  std::unique_ptr<std::thread> recv_thread_ = nullptr;

  // Send data buffers to remote.
  std::unique_ptr<std::thread> send_thread_ = nullptr;

  // keep send recv in order
  std::unique_ptr<Waiter> last_recv_done_waiter_ = nullptr;

  // Whether channel is terminated.
  bool terminated_ = false;
};

}  // namespace ksana_llm
