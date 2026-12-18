/*
 * 版权声明:
 *本文件是XFA项目的一部分，受版权保护。
 *未经昆仑芯公司明确许可，任何单位或个人不得以任何形式复制、修改、分发或出版本文件的任何内容。
 *版权所有者保留对本文件的所有权利。
 *
 *本软件可能包含第三方库或框架，其使用可能受各自的许可协议约束
 *请在使用前仔细阅读相关许可协议，确保您的使用符合规定。
 *
 *备注:
 *如有任何疑问或需要进一步的许可信息，请联系P-klx@kunlunxin.com。
 */

// Launcher-only: maps the XHPC-free dtype tags (klx/xfa_types.h) to the device
// types. Never include this from a g++ binding -- it pulls in the XHPC type
// headers, which the binding side must not depend on.
#pragma once

#if SGL_KLX_XHPC_710
#include <xdnn_infer/xpu/xdnn.h>
#else
#include <xpu/xdnn.h>
#endif

#include "klx/xfa_types.h"

namespace baidu {
namespace xpu {
namespace custom_op {

template <Dtype D>
struct CppType;
template <>
struct CppType<Dtype::kBf16> {
  using type = bfloat16;
};
template <>
struct CppType<Dtype::kFp16> {
  using type = float16;
};
template <>
struct CppType<Dtype::kXbf16> {
  using type = xbfloat16;
};
template <>
struct CppType<Dtype::kF32> {
  using type = float;
};
template <>
struct CppType<Dtype::kTf32> {
  using type = tfloat32;
};
template <>
struct CppType<Dtype::kI8> {
  using type = int8_t;
};
template <>
struct CppType<Dtype::kI32> {
  using type = int;
};

template <>
struct CppType<Dtype::kI64> {
  using type = int64_t;
};

}  // namespace custom_op
}  // namespace xpu
}  // namespace baidu
