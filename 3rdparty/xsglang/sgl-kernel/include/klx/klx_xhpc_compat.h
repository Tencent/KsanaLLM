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

#pragma once

// Single place where xhpc generation differences are absorbed.
//
// Generation 710 is additive: the build defines SGL_KLX_XHPC_710=1 only when
// all four external xhpc components are present, and the default path below
// stays exactly as it was.
//
// Under 710 each component owns an independent Context (and its own
// VectorParam / activation), so the four call surfaces no longer share
// baidu::xpu::SGL_XHPC_API_NS. The aliases below are the only names the rest of sgl-kernel
// is allowed to use for them; see klx_xblas_compat.h for the xblas operator
// types (Task 5).

#ifndef SGL_KLX_XHPC_710
#define SGL_KLX_XHPC_710 0
#endif

// The one suffix source on the C++ side. build.sh derives it from
// XHPC_INFER_SUFFIX and passes it through the compile line; the default keeps
// direct compiles (and the 706 branch, where the suffix is unused) working.
#ifndef SGL_XHPC_INFER_SUFFIX
#define SGL_XHPC_INFER_SUFFIX _infer
#endif

#define SGL_XHPC_JOIN_IMPL(a, b) a##b
#define SGL_XHPC_JOIN(a, b) SGL_XHPC_JOIN_IMPL(a, b)

// Component namespaces. 706 keeps the standard names (and does not even define
// XBLAS_NAMESPACE / XFA_NAMESPACE), so the rest of sgl-kernel must never spell
// those macros directly; it uses these names.
#if SGL_KLX_XHPC_710
#define SGL_XBLAS_NS SGL_XHPC_JOIN(xblas, SGL_XHPC_INFER_SUFFIX)
#define SGL_XFA_NS SGL_XHPC_JOIN(xfa, SGL_XHPC_INFER_SUFFIX)
#define SGL_XPUDNN_NS SGL_XHPC_JOIN(xpudnn, SGL_XHPC_INFER_SUFFIX)
#define SGL_XPUDNN_INFRA_NS SGL_XHPC_JOIN(xpudnn_infra, SGL_XHPC_INFER_SUFFIX)
#define SGL_CUDNN_XBLAS_NS SGL_XHPC_JOIN(cudnn_xblas, SGL_XHPC_INFER_SUFFIX)
// xdnn has no upstream infer package: build.sh decorates the product library
// and its header tree locally, so the namespace comes from the same suffix.
#define SGL_XHPC_API_NS SGL_XHPC_JOIN(api, SGL_XHPC_INFER_SUFFIX)
#else
#define SGL_XBLAS_NS xblas
#define SGL_XFA_NS xfa
#define SGL_XPUDNN_NS xpudnn
#define SGL_XPUDNN_INFRA_NS xpudnn_infra
#define SGL_CUDNN_XBLAS_NS cudnn_xblas
// The bundled generation keeps the plain api namespace; the sgl-owned context
// and the xflashinfer `infer_ops` operators are the same type and instance.
#define SGL_XHPC_API_NS api
#endif

// The sgl-owned operator context lives in this namespace. The `sgl_xdnn` alias
// keeps the historical call sites spelling one name in both generations; the
// raw tree's global `xdnn` alias always means the plain api namespace (it is
// what xflashinfer headers define), so it must never be used for sgl's xdnn
// calls under 710.
#if SGL_KLX_XHPC_710
#include <xdnn_infer/xpu/xdnn.h>

namespace sgl_xdnn = ::baidu::xpu::SGL_XHPC_API_NS;
#else
#include <xpu/xdnn.h>

namespace sgl_xdnn = ::baidu::xpu::SGL_XHPC_API_NS;
#endif

#if SGL_KLX_XHPC_710
// Every per-lib generation ships its Context/VectorParam under its own
// namespace and include root. xblas_legacy/types.h defines VectorParam and
// (via activation_t.h) ActivationT; context.h defines Context itself.
#include <xblas_legacy/context.h>
#include <xblas_legacy/types.h>
#include <xfa/refactor/context/context.h>
#include <xfa/xdnn_types.h>
#include <xpu/refactor/context/xpudnn_context.h>
#include <xpu/xpudnn_types.h>
#endif

namespace sgl_klx {

#if SGL_KLX_XHPC_710
using SglCtx = ::baidu::xpu::SGL_XHPC_API_NS::Context;
using XblasCtx = ::baidu::xpu::SGL_XBLAS_NS::Context;
using XfaCtx = ::baidu::xpu::SGL_XFA_NS::Context;
using XpudnnCtx = ::baidu::xpu::SGL_XPUDNN_INFRA_NS::Context;
// 710 owns ctx_guard inside the xblas namespace; the 706 generation only has
// the ::baidu::xpu::SGL_XHPC_API_NS:: one. The migrated call sites use this alias instead of hardcoding
// either namespace.
using XblasCtxGuard = ::baidu::xpu::SGL_XBLAS_NS::ctx_guard;

template <class T>
using SglVectorParam = ::baidu::xpu::SGL_XHPC_API_NS::VectorParam<T>;
template <class T>
using XblasVectorParam = ::baidu::xpu::SGL_XBLAS_NS::VectorParam<T>;
template <class T>
using XfaVectorParam = ::baidu::xpu::SGL_XFA_NS::VectorParam<T>;
template <class T>
using XpudnnVectorParam = ::baidu::xpu::SGL_XPUDNN_INFRA_NS::VectorParam<T>;

using XblasActivation = ::baidu::xpu::SGL_XBLAS_NS::ActivationT;
using XfaActivation = ::baidu::xpu::SGL_XFA_NS::Activation_t;
using XpudnnActivation = ::baidu::xpu::SGL_XPUDNN_INFRA_NS::Activation_t;
#else
// Phase 1 (bundled xhpc): every component still shares baidu::xpu::SGL_XHPC_API_NS. The
// existing aliases keep their meaning; the per-lib names are defined here too
// so the migrated call sites can stay single-sourced across generations.
using SglCtx = ::baidu::xpu::SGL_XHPC_API_NS::Context;
using XblasCtx = ::baidu::xpu::SGL_XHPC_API_NS::Context;
using XfaCtx = ::baidu::xpu::SGL_XHPC_API_NS::Context;
using XpudnnCtx = ::baidu::xpu::SGL_XHPC_API_NS::Context;
// The unified generation only provides ::baidu::xpu::SGL_XHPC_API_NS::ctx_guard.
using XblasCtxGuard = ::baidu::xpu::SGL_XHPC_API_NS::ctx_guard;

template <class T>
using SglVectorParam = ::baidu::xpu::SGL_XHPC_API_NS::VectorParam<T>;
template <class T>
using XblasVectorParam = ::baidu::xpu::SGL_XHPC_API_NS::VectorParam<T>;
template <class T>
using XfaVectorParam = ::baidu::xpu::SGL_XHPC_API_NS::VectorParam<T>;
template <class T>
using XpudnnVectorParam = ::baidu::xpu::SGL_XHPC_API_NS::VectorParam<T>;

using XblasActivation = ::baidu::xpu::SGL_XHPC_API_NS::Activation_t;
using XfaActivation = ::baidu::xpu::SGL_XHPC_API_NS::Activation_t;
using XpudnnActivation = ::baidu::xpu::SGL_XHPC_API_NS::Activation_t;
#endif

}  // namespace sgl_klx
