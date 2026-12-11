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

// Type tags for the vendored XFA template entry points.
//
// The g++ side of sgl-kernel (the op headers and the bindings) must not include
// XHPC/XDNN headers (`xpu/xdnn_types.h`, `xpu/xdnn.h`, ...): only sgl-kernel's
// own headers and the XRE runtime are allowed. The launchers, compiled by XTDK,
// map these tags back to the real device types (xfa_dtype_map.h).
#pragma once

#if defined(_WIN32) || defined(WIN32)
#define CUSTOM_OP_EXPORT __declspec(dllexport)
#else
#define CUSTOM_OP_EXPORT __attribute__((visibility("default")))
#endif

namespace baidu {
namespace xpu {
namespace custom_op {

enum class Dtype : int {
  kBf16,
  kFp16,
  kXbf16,
  kF32,
  kTf32,
  kI8,
  kI32,
  kI64,
};

}  // namespace custom_op
}  // namespace xpu
}  // namespace baidu
