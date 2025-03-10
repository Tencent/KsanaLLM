/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/mixtral/mixtral_model.h"

namespace ksana_llm {

template <typename T>
MixtralModel<T>::MixtralModel(const ModelConfig& model_config, const int rank, std::shared_ptr<Context> context,
                              std::shared_ptr<BaseWeight> base_weight)
    : CommonModel<T>(model_config, rank, context), CommonMoeModel<T>(model_config, rank, context) {
  ModelRunConfig model_run_config;
  model_run_config.position_encoding = PositionEncoding::ROPE;
  model_run_config.moe_scale_norm_mode = MoeScaleNormMode::RE_NORM;
  model_run_config.qkv_add_bias = false;
  InitRunConfig(model_run_config, base_weight);
}

template <typename T>
void MixtralModel<T>::InitRunConfig(const ModelRunConfig& model_run_config, std::shared_ptr<BaseWeight> base_weight) {
  GetBlockManager()->SetDeviceId(rank_);

  CommonMoeModel<T>::InitRunConfig(model_run_config, base_weight);
}


template class MixtralModel<float>;
template class MixtralModel<float16>;
#ifdef ENABLE_BFLOAT16
template class MixtralModel<bfloat16>;
#endif
}  // namespace ksana_llm
