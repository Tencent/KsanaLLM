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

// Shared debug helpers for vendored XFA kernels.
//
// Host-side only (compiled by the XTDK clang with `-x xpu --xpu-host-only`),
// used by every vendored launcher under csrc/custom_op/wrapper/.
//
// The switch semantics are the *same* as xfa's
// xfa/refactor/impl_public/xdnn_debug.h: XPUAPI_DEBUG (or
// ctx->set_option("XPUAPI_DEBUG", ...)) is read into ctx->debug_level(), and
// the nibbles mean
//   bits 0-3   trace   -> one JSON line per call, same schema as xfa's
//                         get_trace_json(), written to ctx->impl->logger()
//   bits 4-7   checksum-> per-tensor byte checksum line
//   bits 8-11  npy     -> flat .npy per tensor under ./npydump/<op_count>/
//   bits 12-15 profiling -> one [XDNN_PERF_ANALYSIS] line per call with the trace
//                         JSON, the tensor traffic as a share of the device's peak
//                         GM bandwidth, and the op duration (same line shape as
//                         xfa; MAC/MAC_POST need per-kernel counters we do not have)
// so `XPUAPI_DEBUG=0x1` / `0xa1` / `0xF000` behave the same whether the op comes
// from the artifact or from this tree.
//
// On top of that, XSGL_XFA_DUMP_JSON=<path> writes a *self-contained* case per
// line (tensor bytes inline as base64), which the python tests replay. That is
// an extension of this tree: the artifact cannot emit it because its replay
// data lives in the .npy side files.
#pragma once

#if SGL_KLX_XHPC_710
// Order-coupled api_header/impl_public headers are reached from here first on
// the launcher path; give them the core type declarations up front.
#include <xdnn_infer/xpu/refactor/attention.h>
#include <xdnn_infer/xpu/refactor/context/context.h>
#include <xdnn_infer/xpu/refactor/context/xpu_act_type.h>
#include <xdnn_infer/xpu/refactor/core/device.h>
#include <xdnn_infer/xpu/refactor/core/dtype.h>
#include <xdnn_infer/xpu/refactor/impl/context_impl.h>
#include <xdnn_infer/xpu/xdnn.h>
#include <xdnn_infer/xpu/xdnn_types.h>
#else
#include <xpu/refactor/impl/context_impl.h>
#include <xpu/xdnn.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "klx/klx_xhpc_compat.h"

// custom_op's launchers receive sgl-kernel's OWN operator context, not the
// per-lib xfa one: they launch their own kernels and never call libxfa's
// operators. Per docs/klx/klx_context.md the context type follows the library
// whose operators you call, so both generations use baidu::xpu::SGL_XHPC_API_NS::Context.
// Under 710 that is still the sgl context, even though xfa now has its own
// class (SGL_XFA_NS::Context); that one belongs to the operators that call
// libxfa.
//
// The `SglXfa*` names are historical -- this header started life serving the
// vendored XFA ops. Do not repoint them at the per-lib context.
using SglXfaContext = ::baidu::xpu::SGL_XHPC_API_NS::Context;
namespace sgl_xfa_api = ::baidu::xpu::SGL_XHPC_API_NS;
template <class T>
using SglXfaVectorParam = sgl_xfa_api::VectorParam<T>;
using SglXfaCtxGuard = sgl_xfa_api::ctx_guard;

namespace baidu {
namespace xpu {
namespace custom_op {

using namespace baidu::xpu::SGL_XHPC_API_NS;  // DeviceType / bfloat16 ...

// ---- debug switches: same nibbles as xfa's xdnn_debug.h --------------------
inline bool sgl_debug_any(const SglXfaContext* ctx) {
  if ((ctx->dev().type() == sgl_xfa_api::kCPU) && (ctx->max_debug_level() & 0xF0000) == 0) {
    return false;
  }
  return (ctx->max_debug_level() & 0xF0FFFF) != 0;
}
inline int sgl_debug_level(const SglXfaContext* ctx) {
  return sgl_debug_any(ctx) ? ctx->debug_level() : 0;
}
inline bool sgl_debug_trace_enable(const SglXfaContext* ctx) {
  return (sgl_debug_level(ctx) & 0xF) != 0;
}
inline bool sgl_debug_npy_enable(const SglXfaContext* ctx) {
  return (sgl_debug_level(ctx) & 0xF00) != 0;
}
inline int sgl_debug_checksum_level(const SglXfaContext* ctx) {
  return (sgl_debug_level(ctx) & 0xF0) >> 4;
}

// ---- pointer classification / validation ----------------------------------
// Port of xfa's pointer_type() and XFA_WRAPPER_CHECK_PTR (same address rules).
enum class PointerKind { kInvalid, kGM, kL3, kNil, kHost };

inline PointerKind pointer_kind(sgl_xfa_api::DeviceType dev, const void* ptr) {
  const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
  const uint32_t high = static_cast<uint32_t>(addr >> 32);
  const uint32_t low = static_cast<uint32_t>(addr);
  if (high == 0 && low == 0) {
    return PointerKind::kNil;
  }
  if (dev == sgl_xfa_api::kCPU) {
    return PointerKind::kHost;
  }
  if (dev == sgl_xfa_api::kXPU3) {
    if (high == 0 && low >= 0x90000000u && low <= 0x95FFFFFFu) {
      return PointerKind::kL3;
    }
    const uint32_t high_filtered = high & 0x7fu;
    if ((high_filtered >= 0x40u && high_filtered < 0x60u) || ((high >> 16) == 0x6da1u)) {
      return PointerKind::kGM;
    }
  }
  return PointerKind::kInvalid;
}

inline const char* pointer_kind_name(PointerKind kind) {
  switch (kind) {
    case PointerKind::kGM:
      return "GM";
    case PointerKind::kL3:
      return "L3";
    case PointerKind::kNil:
      return "NULL";
    case PointerKind::kHost:
      return "CPU";
    default:
      return "INVALID";
  }
}

// Same contract as XFA_WRAPPER_CHECK_PTR: non-null, positive length, no byte
// overflow, no 4 GiB crossing on XPU3, and both ends in the same memory space.
inline bool
check_ptr(SglXfaContext* ctx, const void* ptr, int64_t elem_cnt, int64_t elem_size, const char* name, bool allow_null) {
  if (ptr == nullptr) {
    if (allow_null) {
      return true;
    }
    std::fprintf(stderr, "[sgl_xfa] check_ptr %s: null pointer\n", name);
    return false;
  }
  if (elem_cnt <= 0 || elem_size <= 0) {
    std::fprintf(
        stderr,
        "[sgl_xfa] check_ptr %s: non-positive length (count=%lld, elem_size=%lld)\n",
        name,
        static_cast<long long>(elem_cnt),
        static_cast<long long>(elem_size));
    return false;
  }
  if (elem_cnt > std::numeric_limits<int64_t>::max() / elem_size) {
    std::fprintf(stderr, "[sgl_xfa] check_ptr %s: byte size overflows int64\n", name);
    return false;
  }
  const int64_t bytes = elem_cnt * elem_size;
  const uint64_t first = reinterpret_cast<uint64_t>(ptr);
  const uint64_t last = first + static_cast<uint64_t>(bytes) - 1;
  if (last < first) {
    std::fprintf(stderr, "[sgl_xfa] check_ptr %s: address range wraps\n", name);
    return false;
  }
  const sgl_xfa_api::DeviceType dev = ctx->dev().type();
  if (dev == sgl_xfa_api::kXPU3 && (first >> 32) > (last >> 32)) {
    std::fprintf(stderr, "[sgl_xfa] check_ptr %s: range crosses the 4 GiB boundary\n", name);
    return false;
  }
  const PointerKind head = pointer_kind(dev, reinterpret_cast<const void*>(first));
  const PointerKind tail = pointer_kind(dev, reinterpret_cast<const void*>(last));
  if (head != tail || head == PointerKind::kInvalid || head == PointerKind::kNil) {
    std::fprintf(
        stderr,
        "[sgl_xfa] check_ptr %s: %s..%s is not one usable region\n",
        name,
        pointer_kind_name(head),
        pointer_kind_name(tail));
    return false;
  }
  return true;
}

#define SGL_XFA_CHECK_PTR(ctx, ptr, cnt, elem_size)                                           \
  do {                                                                                        \
    if (!::baidu::xpu::custom_op::check_ptr((ctx), (ptr), (cnt), (elem_size), #ptr, false)) { \
      return kInvalidParam;                                                                   \
    }                                                                                         \
  } while (0)

#define SGL_XFA_CHECK_PTR_OR_NULL(ctx, ptr, cnt, elem_size)                                  \
  do {                                                                                       \
    if (!::baidu::xpu::custom_op::check_ptr((ctx), (ptr), (cnt), (elem_size), #ptr, true)) { \
      return kInvalidParam;                                                                  \
    }                                                                                        \
  } while (0)

// ---- dtype names ----------------------------------------------------------
template <typename T>
struct DtypeTag {
  static constexpr const char* name = "unknown";
};
template <>
struct DtypeTag<bfloat16> {
  static constexpr const char* name = "bfloat16";
};
template <>
struct DtypeTag<float16> {
  static constexpr const char* name = "float16";
};
template <>
struct DtypeTag<xbfloat16> {
  static constexpr const char* name = "xbfloat16";
};
template <>
struct DtypeTag<int8_t> {
  static constexpr const char* name = "int8";
};
template <>
struct DtypeTag<int32_t> {
  static constexpr const char* name = "int32";
};
template <>
struct DtypeTag<int64_t> {
  static constexpr const char* name = "int64";
};
template <>
struct DtypeTag<float> {
  static constexpr const char* name = "float32";
};
template <>
struct DtypeTag<tfloat32> {
  static constexpr const char* name = "tfloat32";
};

inline int dtype_size_of(const char* dtype) {
  if (std::strcmp(dtype, "int8") == 0) {
    return 1;
  }
  if (std::strcmp(dtype, "int64") == 0) {
    return 8;
  }
  if (std::strcmp(dtype, "float32") == 0 || std::strcmp(dtype, "int32") == 0) {
    return 4;
  }
  return 2;  // 16-bit storage (bfloat16 / float16 / xbfloat16 / tfloat32)
}

// ---- xfa-compatible trace -------------------------------------------------
// Mirrors function_info::get_trace_json(): {"op","types","params","dev",
// "l3_size","extra"} printed to ctx->impl->logger(). Tensor params appear as
// their position ("GM"/"L3"/"NULL"/"CPU"), like xfa's xdnn_param_to_str().
class Trace {
 public:
  Trace(SglXfaContext* ctx, const char* op) : ctx_(ctx), op_(op), start_(std::chrono::steady_clock::now()) {}

  void type(const char* name) {
    types_ += (types_.empty() ? "" : ",");
    types_ += "\"";
    types_ += name;
    types_ += "\"";
  }

  template <typename T, typename = typename std::enable_if<std::is_arithmetic<T>::value>::type>
  void param(const char* name, T value) {
    params_ += (params_.empty() ? "" : ",");
    params_ += "\"";
    params_ += name;
    params_ += "\":";
    if (std::is_integral<T>::value) {
      params_ += std::to_string(static_cast<long long>(value));
    } else {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(value));
      params_ += buf;
    }
  }
  void param(const char* name, void* ptr) {
    param(name, static_cast<const void*>(ptr));
  }
  void param(const char* name, const void* ptr) {
    params_ += (params_.empty() ? "" : ",");
    params_ += "\"";
    params_ += name;
    params_ += "\":\"";
    params_ += pointer_kind_name(pointer_kind(ctx_->dev().type(), ptr));
    params_ += "\"";
  }
  void param(const char* name, const char* value) {
    params_ += (params_.empty() ? "" : ",");
    params_ += "\"";
    params_ += name;
    params_ += "\":\"";
    params_ += value;
    params_ += "\"";
  }

  // Data for the npy path (bits 8-11): flat 1-D .npy per tensor, under
  // ./npydump/<op_count>/, same layout xfa uses.
  void tensor(const char* name, const void* ptr, const char* dtype, int64_t elems);

  // Emits the trace line / npy files. Call once, after all params and kernels.
  void finish();

 private:
  SglXfaContext* ctx_;
  const char* op_;
  std::chrono::steady_clock::time_point start_;
  std::string types_;
  std::string params_;
  struct Tensor {
    const char* name;
    const void* ptr;
    const char* dtype;
    int64_t elems;
  };
  std::vector<Tensor> tensors_;
};

inline std::string npy_header(const char* descr, int64_t n) {
  std::string dict =
      std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" + std::to_string(n) + ",), }";
  // magic(6) + version(2) + len(2) + header, padded so the data starts at a
  // multiple of 64 bytes
  size_t total = 10 + dict.size() + 1;
  size_t pad = (64 - (total % 64)) % 64;
  dict.append(pad, ' ');
  dict += "\n";
  const char magic[] = "\x93NUMPY\x01\x00";
  std::string out(magic, 8);
  const uint16_t len = static_cast<uint16_t>(dict.size());
  out.push_back(static_cast<char>(len & 0xff));
  out.push_back(static_cast<char>((len >> 8) & 0xff));
  out += dict;
  return out;
}

inline const char* npy_descr(const char* dtype) {
  if (std::strcmp(dtype, "float32") == 0) {
    return "<f4";
  }
  if (std::strcmp(dtype, "int64") == 0) {
    return "<i8";
  }
  if (std::strcmp(dtype, "int32") == 0) {
    return "<i4";
  }
  if (std::strcmp(dtype, "int8") == 0) {
    return "|i1";
  }
  if (std::strcmp(dtype, "float16") == 0) {
    return "<f2";
  }
  return "<V2";  // bfloat16 / xbfloat16: raw 16-bit, numpy has no native dtype
}

inline void Trace::tensor(const char* name, const void* ptr, const char* dtype, int64_t elems) {
  tensors_.push_back({name, ptr, dtype, elems});
}

inline void Trace::finish() {
  const int level = sgl_debug_level(ctx_);
  if ((level & 0xF0) != 0) {
    // Approximate byte checksum, the same shape of signal xfa's checksum path
    // reports (the artifact's exact aggregate is built on memory_region_detail).
    std::ostream& os = ctx_->impl->logger();
    for (const auto& t : tensors_) {
      const int64_t nbytes = t.elems * dtype_size_of(t.dtype);
      std::vector<uint8_t> host(static_cast<size_t>(nbytes));
      xpu_wait(ctx_->xpu_stream);
      if (xpu_memcpy(host.data(), t.ptr, static_cast<uint64_t>(nbytes), XPU_DEVICE_TO_HOST) != 0) {
        continue;
      }
      uint64_t sum = 0;
      for (int64_t i = 0; i < nbytes; ++i) {
        sum += host[static_cast<size_t>(i)];
      }
      os << "[SGL_XFA_CHECKSUM] " << op_ << " " << t.name << " bytes=" << nbytes << " sum=0x" << std::hex << sum
         << std::dec << std::endl;
    }
  }
  const bool want_trace = (level & 0xF) != 0;
  const bool want_profile = (level & 0xF000) != 0;
  if (!want_trace && !want_profile) {
    return;
  }
  const std::string json = std::string("{\"op\":\"") + op_ + "\",\"types\":[" + types_ + "],\"params\":{" + params_ +
                           "},\"dev\":\"" + (ctx_->dev().type() == sgl_xfa_api::kCPU ? "cpu" : "xpu") +
                           "\",\"l3_size\":" + std::to_string(ctx_->_l3_mgr.get_size()) + ",\"extra\":{}}";
  std::ostream& os = ctx_->impl->logger();
  if (want_trace) {
    os << json << std::endl;
  }
  if (want_profile) {
    // Same line shape as xfa's XDNN_PERF_ANALYSIS for a non-SDNN kernel. The
    // duration covers the whole op (all launches + the wait); the bandwidth is
    // the tensor traffic against the peak GM bandwidth of this device
    // generation. xfa's MAC/MAC_POST columns need per-kernel counters we do not
    // have, so the SDNN variant of the line is not reproduced.
    xpu_wait(ctx_->xpu_stream);
    const int64_t ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start_).count();
    int64_t bytes = 0;
    for (const auto& t : tensors_) {
      bytes += t.elems * dtype_size_of(t.dtype);
    }
    const int arch = std::min<int>(3, static_cast<int>(ctx_->dev().type()));
    const double peak_bps = ctx_->impl->_sdnn_gm_bw_gbps[arch] * 1e9;
    const double bw = (ns > 0 && peak_bps > 0)
                          ? static_cast<double>(bytes) / (static_cast<double>(ns) * 1e-9) / peak_bps * 100.0
                          : 0.0;
    os << "[XDNN_PERF_ANALYSIS] | json_trace: " << json << " | bandwidth: " << bw << "% | Duration(ns): " << ns
       << std::endl;
  }
  if ((level & 0xF00) != 0) {
    static std::mutex mtx;
    std::lock_guard<std::mutex> lock(mtx);
    static uint64_t call_idx = 0;
    const std::string dir = "./npydump/sgl_xfa_" + std::to_string(call_idx++) + "/";
    std::string cmd = "mkdir -p '" + dir + "'";
    if (std::system(cmd.c_str()) != 0) {
      return;
    }
    for (const auto& t : tensors_) {
      const int64_t nbytes = t.elems * dtype_size_of(t.dtype);
      std::vector<uint8_t> host(static_cast<size_t>(nbytes));
      xpu_wait(ctx_->xpu_stream);
      if (xpu_memcpy(host.data(), t.ptr, static_cast<uint64_t>(nbytes), XPU_DEVICE_TO_HOST) != 0) {
        continue;
      }
      const std::string path = dir + t.name + "-xpu.npy";
      std::ofstream f(path, std::ios::binary);
      if (!f.is_open()) {
        continue;
      }
      f << npy_header(npy_descr(t.dtype), t.elems);
      f.write(reinterpret_cast<const char*>(host.data()), nbytes);
    }
  }
}

// ---- self-contained JSON case (this tree only) ----------------------------
// One line per call with the raw tensor bytes (base64) so
// tests/klx/xfa_json_case.py can replay it without side files.
struct DumpTensor {
  const char* name;
  const void* ptr;
  const char* dtype;
  std::vector<int64_t> shape;
};

inline std::string base64_encode(const void* data, size_t len) {
  static const char* table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const auto* bytes = static_cast<const unsigned char*>(data);
  std::string out;
  out.reserve((len + 2) / 3 * 4);
  size_t i = 0;
  for (; i + 2 < len; i += 3) {
    const uint32_t v =
        (static_cast<uint32_t>(bytes[i]) << 16) | (static_cast<uint32_t>(bytes[i + 1]) << 8) | bytes[i + 2];
    out += table[(v >> 18) & 0x3f];
    out += table[(v >> 12) & 0x3f];
    out += table[(v >> 6) & 0x3f];
    out += table[v & 0x3f];
  }
  if (i + 1 == len) {
    const uint32_t v = static_cast<uint32_t>(bytes[i]) << 16;
    out += table[(v >> 18) & 0x3f];
    out += table[(v >> 12) & 0x3f];
    out += "==";
  } else if (i + 2 == len) {
    const uint32_t v = (static_cast<uint32_t>(bytes[i]) << 16) | (static_cast<uint32_t>(bytes[i + 1]) << 8);
    out += table[(v >> 18) & 0x3f];
    out += table[(v >> 12) & 0x3f];
    out += table[(v >> 6) & 0x3f];
    out += "=";
  }
  return out;
}

inline const char* case_dump_path() {
  const char* path = std::getenv("XSGL_XFA_DUMP_JSON");
  return (path != nullptr && path[0] != '\0') ? path : nullptr;
}

inline bool dump_case(SglXfaContext* ctx, const std::string& header_json, const std::vector<DumpTensor>& tensors) {
  const char* path = case_dump_path();
  if (path == nullptr) {
    return true;
  }
  static std::mutex mtx;
  std::lock_guard<std::mutex> lock(mtx);
  std::string json = header_json;
  json += ",\"tensors\":{";
  bool first = true;
  for (const auto& t : tensors) {
    int64_t elems = 1;
    for (int64_t d : t.shape) {
      elems *= d;
    }
    const int64_t nbytes = elems * dtype_size_of(t.dtype);
    std::vector<uint8_t> host(static_cast<size_t>(nbytes));
    xpu_wait(ctx->xpu_stream);
    if (xpu_memcpy(host.data(), t.ptr, static_cast<uint64_t>(nbytes), XPU_DEVICE_TO_HOST) != 0) {
      std::fprintf(stderr, "[sgl_xfa] dump %s: xpu_memcpy failed\n", t.name);
      return false;
    }
    if (!first) {
      json += ",";
    }
    first = false;
    json += "\"";
    json += t.name;
    json += "\":{\"dtype\":\"";
    json += t.dtype;
    json += "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
      json += (i == 0 ? "" : ",");
      json += std::to_string(t.shape[i]);
    }
    json += "],\"data\":\"";
    json += base64_encode(host.data(), static_cast<size_t>(nbytes));
    json += "\"}";
  }
  json += "}}\n";
  std::ofstream file(path, std::ios::app);
  if (!file.is_open()) {
    std::fprintf(stderr, "[sgl_xfa] dump: cannot open %s\n", path);
    return false;
  }
  file << json;
  return true;
}

}  // namespace custom_op
}  // namespace xpu
}  // namespace baidu
