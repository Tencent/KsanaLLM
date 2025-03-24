/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "ksana_llm/models/base/base_model.h"

#ifdef ENABLE_CUDA
#  include "nvToolsExt.h"
#endif

namespace ksana_llm {

BaseModel::BaseModel() {}

BaseModel::~BaseModel() { buffer_mgr_.ReleaseBufferTensors(); }

}  // namespace ksana_llm
