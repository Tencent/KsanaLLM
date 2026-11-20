/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

namespace pybind11 {
class module_;
}

namespace ksana_llm {

// 在 libtorch_serving 中导出视觉 Tensor 算子，供 Python 视觉编码后端调用。
// 当前仅导出 DeepSeek V4.1 视觉布局；完整的 Tensor 校验在实现入口统一完成。
void BindVisionKernels(pybind11::module_& module);

}  // namespace ksana_llm
