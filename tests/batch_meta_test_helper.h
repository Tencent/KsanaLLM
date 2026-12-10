/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/
#pragma once

#include <algorithm>
#include <vector>

#include "device/device_context.h"
#include "test.h"

namespace ksana_llm {
namespace testing_utils {

template <typename T>
std::vector<T> HostValues(const Tensor& tensor) {
  if (tensor.GetElementNumber() == 0) return {};
  const auto* data = tensor.GetPtr<T>();
  return {data, data + tensor.GetElementNumber()};
}

template <typename T>
std::vector<T> Download(const Tensor& tensor, Stream& stream) {
  StreamSynchronize(stream);
  if (tensor.location == LOCATION_HOST) return HostValues<T>(tensor);
  std::vector<T> values(tensor.GetElementNumber());
  if (!values.empty()) Memcpy(values.data(), tensor.GetPtr<void>(), values.size() * sizeof(T), MEMCPY_DEVICE_TO_HOST);
  return values;
}

#ifdef ENABLE_CUDA
// Capture repeated Prepare/Upload calls and verify that only one H2D copy is issued.
// Own the graph handles so failed assertions also release them.
template <typename Prepare>
void ExpectOneH2DCopy(Stream& stream, Prepare prepare) {
  struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Graph() {
      if (exec) cudaGraphExecDestroy(exec);
      if (graph) cudaGraphDestroy(graph);
    }
  } captured;
  StreamSynchronize(stream);
  ASSERT_EQ(cudaStreamBeginCapture(stream.Get(), cudaStreamCaptureModeThreadLocal), cudaSuccess);
  prepare();
  ASSERT_EQ(cudaStreamEndCapture(stream.Get(), &captured.graph), cudaSuccess);
  size_t count = 0;
  ASSERT_EQ(cudaGraphGetNodes(captured.graph, nullptr, &count), cudaSuccess);
  std::vector<cudaGraphNode_t> nodes(count);
  ASSERT_EQ(cudaGraphGetNodes(captured.graph, nodes.data(), &count), cudaSuccess);
  size_t h2d_copies = 0;
  for (auto node : nodes) {
    cudaGraphNodeType type;
    ASSERT_EQ(cudaGraphNodeGetType(node, &type), cudaSuccess);
    if (type != cudaGraphNodeTypeMemcpy) continue;
    cudaMemcpy3DParms params;
    ASSERT_EQ(cudaGraphMemcpyNodeGetParams(node, &params), cudaSuccess);
    h2d_copies += params.kind == cudaMemcpyHostToDevice;
  }
  EXPECT_EQ(h2d_copies, 1u);
  ASSERT_EQ(cudaGraphInstantiate(&captured.exec, captured.graph, nullptr, nullptr, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(captured.exec, stream.Get()), cudaSuccess);
  StreamSynchronize(stream);
}
#endif

}  // namespace testing_utils
}  // namespace ksana_llm
