/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>
#include "ksana_llm/models/common_moe/common_moe_weight.h"

namespace ksana_llm {

template <typename T>
class HunyuanLargeWeight : public CommonMoeWeight<T> {
 public:
  HunyuanLargeWeight() {}
  explicit HunyuanLargeWeight(const ModelConfig& model_config, int rank, std::shared_ptr<Context> context);

  Status LoadWeightsFromFile(std::shared_ptr<BaseFileTensorLoader>& weights_loader,
                             std::vector<std::string>& weight_name_list,
                             std::vector<std::string>& custom_name_list) override;

  void ProcessWeights() override;

 protected:
  using CommonWeight<T>::context_;
  using CommonWeight<T>::rank_;
  using CommonWeight<T>::tensor_para_size_;

  using CommonWeight<T>::moe_weight_data_type_;
  using CommonWeight<T>::weights_map_;
  using CommonWeight<T>::weights_data_type_map_;

  using CommonWeight<T>::model_config_;

  using CommonWeight<T>::tensor_manager_;

 private:
  Status PermuteQueryWeight(Tensor& last_q_proj_tensor, const int num_layer);
};

}  // namespace ksana_llm