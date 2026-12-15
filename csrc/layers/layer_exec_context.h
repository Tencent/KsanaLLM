/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "device/device_utils.h"

namespace ksana_llm {

// Forward declarations to avoid circular includes.
class LayerWorkspaceManager;
class Tensor;

// Layer execution context: optional overrides for stream and workspace.
// Passed as a default parameter to layer Forward() methods.
// When default-constructed (all nullptrs), the layer uses its default behavior.
struct LayerExecContext {
  Stream* stream = nullptr;                         // Override compute stream (null = use primary)
  LayerWorkspaceManager* workspace_mgr = nullptr;   // Override workspace (null = use default)
  const Tensor* vl_correction_bias = nullptr;        // Optional per-expert VL routing bias.
  int64_t image_token_id = -1;                      // Selects VL bias when input_ids match.
  bool skip_vl_correction_bias = false;             // True when batch has no image tokens; skips VL bias selection.
  const Tensor* shared_expert_output = nullptr;     // Added only by the final MoE reduction.
  bool absorb_shared_expert = false;                // When true, Decode MoE absorbs shared expert at slot E.
  // When true, SharedExpertLayer preserves hidden_buffer_0/1 without swap.
  bool preserve_shared_expert_input = false;

  // Default construction: all fields null, layer uses default behavior
  LayerExecContext() = default;

  // Convenience: specify stream only
  explicit LayerExecContext(Stream& s) : stream(&s) {}

  // Convenience: specify stream + workspace
  LayerExecContext(Stream& s, LayerWorkspaceManager& ws) : stream(&s), workspace_mgr(&ws) {}

  bool HasStreamOverride() const { return stream != nullptr; }
  bool HasWorkspaceOverride() const { return workspace_mgr != nullptr; }
};

}  // namespace ksana_llm
