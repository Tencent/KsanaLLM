/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/models/deepseek_v3/deepseek_v3_weight.h"
#include <numeric>

namespace ksana_llm {

template <typename T>
DeepSeekV3Weight<T>::DeepSeekV3Weight(const ModelConfig& model_config, int rank, std::shared_ptr<Context> context)
    : CommonWeight<T>(model_config, rank, context),
      CommonMlaWeight<T>(model_config, rank, context),
      CommonMoeWeight<T>(model_config, rank, context) {}

template <typename T>
Status DeepSeekV3Weight<T>::LoadWeightsFromFile(std::shared_ptr<BaseFileTensorLoader>& weights_loader,
                                                std::vector<std::string>& weight_name_list,
                                                std::vector<std::string>& custom_name_list) {
  CommonMoeWeight<T>::LoadWeightsFromFile(weights_loader, weight_name_list, custom_name_list);
  CommonMlaWeight<T>::LoadWeightsFromFile(weights_loader, weight_name_list, custom_name_list);
  GetBlockManager()->SetDeviceId(rank_);
  return Status();
}

template <typename T>
void DeepSeekV3Weight<T>::ProcessWeights() {
  CommonMoeWeight<T>::ProcessWeights();
  CommonMlaWeight<T>::ProcessWeights();
  CommonWeight<T>::ProcessWeights();
}

template class DeepSeekV3Weight<float>;
template class DeepSeekV3Weight<float16>;
#ifdef ENABLE_BFLOAT16
template class DeepSeekV3Weight<bfloat16>;
#endif
}  // namespace ksana_llm
