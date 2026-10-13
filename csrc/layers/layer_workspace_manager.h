/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include "layers/base_layer.h"
#include "layers/batched_matmul_layer.h"
#include "layers/blockwise_matmul_layer.h"
#include "layers/cutlass_matmul_layer.h"
#include "layers/fp8_matmul_layer.h"
#include "layers/fp8_moe_layer.h"
#include "layers/machete_matmul_layer.h"
#include "layers/marlin_matmul_layer.h"
#include "layers/marlin_moe_layer.h"
#include "layers/matmul_layer.h"
#include "layers/moe_layer.h"
#include "models/base/base_weight.h"
#include "utils/tensor.h"

namespace ksana_llm {

// Assumption: workspaces of all layers can be reused.
// TODO(robertyuan): minimize workspace buffer

class LayerWorkspaceManager {
 public:
  explicit LayerWorkspaceManager(const int rank) : rank_(rank) {}

  ~LayerWorkspaceManager() {}

  std::shared_ptr<Tensor>& GetWorkspace(size_t workspace_size) {
    if (workspace_buffer_ == nullptr) {
      if (workspace_size > 0) {
        // INFO, not DEBUG: this shared buffer is one of the larger non-KV device allocations
        // (MoE dominates it), so its size is what an operator needs to see when KV-cache blocks
        // come out short. Bounded to one line per create plus one per growth.
        KLLM_LOG_INFO << fmt::format("Rank[{}] Create WorkSpace Buffer: {} bytes ({:.1f} MiB)", rank_, workspace_size,
                                     workspace_size / 1048576.0);
        workspace_buffer_ =
            std::shared_ptr<Tensor>(new Tensor(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT8, {workspace_size}));
      } else {
        KLLM_LOG_DEBUG << fmt::format("Rank[{}] No need any WorkSpace Buffer", rank_);
      }
    } else {
      if (workspace_buffer_->GetTotalBytes() < workspace_size) {
        KLLM_LOG_INFO << fmt::format("Rank[{}] Increase WorkSpace Buffer from: {} to: {} bytes ({:.1f} MiB)", rank_,
                                     workspace_buffer_->GetTotalBytes(), workspace_size, workspace_size / 1048576.0);
        workspace_buffer_->ReallocateMemory(MemoryLocation::LOCATION_DEVICE, DataType::TYPE_INT8, {workspace_size});
      } else {
        KLLM_LOG_DEBUG << fmt::format("Rank[{}] WorkSpace Buffer {} is big enough", rank_,
                                      workspace_buffer_->GetTotalBytes());
      }
    }
    return workspace_buffer_;
  }

 private:
  int rank_;
  std::shared_ptr<Tensor> workspace_buffer_ = nullptr;
};

}  // namespace ksana_llm
