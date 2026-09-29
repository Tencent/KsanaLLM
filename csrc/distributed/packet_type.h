/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

namespace ksana_llm {

enum PacketType {
  // Barrier
  CONTROL_REQ_BARRIER = 0,
  CONTROL_RSP_BARRIER = 1,

  // Layers
  CONTROL_REQ_LAYER = 2,
  CONTROL_RSP_LAYER = 3,

  // add node
  CONTROL_REQ_ADD_NODE = 4,
  CONTROL_RSP_ADD_NODE = 5,

  // cache block num
  CONTROL_REQ_BLOCKNUM = 6,
  CONTROL_RSP_BLOCKNUM = 7,

  // heartbeat.
  CONTROL_REQ_HEARTBEAT = 8,
  CONTROL_RSP_HEARTBEAT = 9,

  // schedule output.
  CONTROL_REQ_SCHEDULE = 10,
  CONTROL_RSP_SCHEDULE = 11,

  // hidden_units
  DATA_REQ_HIDDEN_UNIT = 12,
  DATA_RSP_HIDDEN_UNIT = 13,

  // shutdown
  CONTROL_REQ_SHUTDOWN = 14,
  CONTROL_RSP_SHUTDOWN = 15,

  // expert parallel.
  CONTROL_REQ_EXPERT_PARALLEL = 16,
  CONTROL_RSP_EXPERT_PARALLEL = 17,

  // EP communicator config
  CONTROL_REQ_EP_COMMUNICATION_CONFIG = 18,
  CONTROL_RSP_EP_COMMUNICATION_CONFIG = 19,

  // tcp data channel.
  CONTROL_REQ_TCP_DATA = 20,
  CONTROL_RSP_TCP_DATA = 21,

  // nccl data channel.
  CONTROL_REQ_NCCL_DATA = 22,
  CONTROL_RSP_NCCL_DATA = 23,

  // report sampling output.
  CONTROL_REQ_SAMPLING_OUTPUT = 24,
  CONTROL_RSP_SAMPLING_OUTPUT = 25,

  // add node
  CONTROL_REQ_ADD_REPORTER = 26,
  CONTROL_RSP_ADD_REPORTER = 27,

  // master↔worker 全局 cache 查询：变长包，不走 Schedule 通道。
  CONTROL_REQ_GLOBAL_CACHE_QUERY = 28,
  CONTROL_RSP_GLOBAL_CACHE_QUERY = 29,

  // worker 上报某张卡 Put 完成；回包只有 ack，没有 body。
  CONTROL_REQ_GLOBAL_CACHE_PUT_DONE = 30,
  CONTROL_RSP_GLOBAL_CACHE_PUT_DONE = 31,

  // pd_v2 prefill worker → entry KV-done (oneway, no response).
  CONTROL_REQ_PD_V2_KV_DONE = 32,

  // pd_v2 decode topology all-gather.
  CONTROL_REQ_PD_V2_DECODE_TOPOLOGY = 33,
  CONTROL_RSP_PD_V2_DECODE_TOPOLOGY = 34,

  // unknown type.
  PACKET_TYPE_UNKNOWN = 255
};

}  // namespace ksana_llm
