/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <memory>

#include "csrc/utils/quant_type.h"
#include "layers/base_layer.h"

namespace ksana_llm {

// Not included from attention_layer.h (hot include path). Callers that need this
// factory should include this header explicitly. Template lives here because there
// is no generic layers/attention_layer.cpp instantiation list.
template <typename T, template <typename, typename, llm_kernels::utils::KVCacheType> class ATTENTION_LAYER>
std::shared_ptr<BaseLayer> CreateAttentionLayer(DataType kv_cache_dtype) {
  switch (kv_cache_dtype) {
#ifdef ENABLE_CUDA
    case TYPE_FP8_E5M2:
      return std::make_shared<ATTENTION_LAYER<T, uint8_t, llm_kernels::utils::KVCacheType::kFp8E5M2>>();
    case TYPE_FP8_E4M3:
      return std::make_shared<ATTENTION_LAYER<T, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3>>();
#endif
    default:
      return std::make_shared<ATTENTION_LAYER<T, T, llm_kernels::utils::KVCacheType::kAuto>>();
  }
}

}  // namespace ksana_llm
