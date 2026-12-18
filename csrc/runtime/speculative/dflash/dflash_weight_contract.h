/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "configure/dflash_config.h"
#include "device/device_types.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// DFlash weights follow PyTorch [out_features, in_features] layout.  The modes
// below describe the checkpoint axis retained by one tensor-parallel rank.
enum class DFlashTensorParallelMode { kReplicated, kSplitOutput, kSplitInput };

struct DFlashWeightSpec {
  std::string name;
  std::vector<size_t> shape;
  DFlashTensorParallelMode tp_mode = DFlashTensorParallelMode::kReplicated;
  DataType expected_dtype = TYPE_INVALID;

  std::vector<size_t> LocalShape(size_t tensor_parallel_size) const;
};

struct DFlashWeightMetadata {
  DataType dtype = TYPE_INVALID;
  std::vector<size_t> shape;
};

using DFlashWeightMetadataMap = std::unordered_map<std::string, DFlashWeightMetadata>;

// Build the complete, exact DFlash2 checkpoint contract from config.json.
std::vector<DFlashWeightSpec> BuildDFlashWeightSpecs(const DFlashConfig& config);

// Validate names, shapes, mixed-precision dtypes, and TP divisibility.
// Unknown checkpoint tensors are allowed for forward compatibility, but every
// tensor consumed by Ksana must exist and match exactly.
Status ValidateDFlashWeightMetadata(const DFlashConfig& config, const DFlashWeightMetadataMap& metadata,
                                    size_t tensor_parallel_size);

// Read safetensors headers only (the files are mmap'ed, tensor data is not
// copied) and validate the checkpoint before any device allocation.
Status InspectDFlashCheckpoint(const DFlashConfig& config, size_t tensor_parallel_size,
                               DFlashWeightMetadataMap* metadata = nullptr);

}  // namespace ksana_llm
