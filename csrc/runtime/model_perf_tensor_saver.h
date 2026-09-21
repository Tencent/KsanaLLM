/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "utils/tensor.h"

namespace ksana_llm {

struct ModelPerfTensorSaveContext {
  bool enabled = false;
  std::string batch_id;
  uint32_t round = 0;
  std::string output_dir;
  std::string format = "txt";
  uint32_t txt_elemt_size = 10;
  int rank = 0;
  size_t expected_hidden_size = 0;
};

class ModelPerfTensorSaver {
 public:
  explicit ModelPerfTensorSaver(ModelPerfTensorSaveContext context);

  void Save(const Tensor& tensor, const std::string& layer_name, const std::string& tensor_name);

 private:
  void SaveTxt(const Tensor& tensor, const std::string& path);
  void SaveSafeTensors(const Tensor& tensor, const std::string& path, const std::string& layer_name,
                       const std::string& tensor_name);
  void ValidateCanonicalTensor(const Tensor& tensor, const std::string& tensor_name) const;
  void SaveTopKComponent(const Tensor& tensor, const std::string& layer_name, const std::string& tensor_name);
  void FlushTopK(const std::string& layer_name);
  std::string BuildPath(const std::string& layer_name, const std::string& tensor_name,
                        const std::string& extension) const;

  ModelPerfTensorSaveContext context_;
  std::set<std::string> written_keys_;
  struct PendingTopK {
    bool has_ids = false;
    bool has_weights = false;
    DataType ids_dtype = TYPE_INVALID;
    DataType weights_dtype = TYPE_INVALID;
    std::vector<size_t> shape;
    std::vector<uint8_t> ids;
    std::vector<uint8_t> weights;
    std::string layer_name;
  } pending_topk_;
};

}  // namespace ksana_llm
