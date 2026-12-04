/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
// Adapted from xsglang commit 0e7860b59833a074b2a6857a7a265b6d107d153b.
// Vector exp/log for the sqrtsoftplus routing kernel.
//
// Polynomial algorithms and constants derived through xsglang from
// xflashinfer's device helpers:
//   vexp_float32x16  <- csrc/infer_ops/src/kernel/kunlun3cpp/rejection_sample_common.h
//   vlog_float32x16  <- csrc/infer_ops/src/kernel/kunlun3cpp/vmath_log.h
// XPU3 has no vector transcendental; range reduction and polynomials use SIMD
// arithmetic. sqrt uses an inverse-square-root seed and two Newton iterations.
#pragma once

#include "xpu/kernel/cluster.h"
#include "xpu/kernel/cluster_primitive_template.h"
#include "xpu/kernel/cluster_simd.h"

namespace custom_op {

static __device__ inline float32x16_t vexp_f32x16(float32x16_t x) {
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kExpArgMin = -87.33654475f;  // -126 * ln2
  constexpr float kLn2Hi = 0.693145751953125f;
  constexpr float kLn2Lo = 1.4286067653e-6f;
  constexpr float kC0 = 1.0000000716142916f;
  constexpr float kC1 = 0.999999691941217f;
  constexpr float kC2 = 0.4999889520366314f;
  constexpr float kC3 = 0.1666757530585892f;
  constexpr float kC4 = 0.04191534731136233f;
  constexpr float kC5 = 0.008297594325184397f;
  x = svmax_float32x16(kExpArgMin, x);
  int32x16_t n = vfloat2fix(svmul_float32x16(kLog2E, x));
  float32x16_t nf = vfix2float(n);
  float32x16_t f = svmac_float32x16(0.0f - kLn2Hi, nf, x);
  f = svmac_float32x16(0.0f - kLn2Lo, nf, f);
  float32x16_t p = svadd_float32x16(kC4, svmul_float32x16(kC5, f));
  p = svadd_float32x16(kC3, vvmul_float32x16(p, f));
  p = svadd_float32x16(kC2, vvmul_float32x16(p, f));
  p = svadd_float32x16(kC1, vvmul_float32x16(p, f));
  p = svadd_float32x16(kC0, vvmul_float32x16(p, f));
  int32x16_t pow2n = svsll_int32x16(23, svadd_int32x16(127, n));
  return vvmul_float32x16(p, reinterpret_cast<float32x16_t>(pow2n));
}

static __device__ inline float32x16_t vlog_f32x16(float32x16_t x) {
  constexpr float kLn2 = 0.69314718055994531f;
  constexpr float kSqrt2 = 1.41421356237309515f;
  constexpr float kL0 = 1.000000000e+00f;
  constexpr float kL1 = -4.999998808e-01f;
  constexpr float kL2 = 3.333330154e-01f;
  constexpr float kL3 = -2.500157058e-01f;
  constexpr float kL4 = 2.000320107e-01f;
  constexpr float kL5 = -1.661036760e-01f;
  constexpr float kL6 = 1.416082829e-01f;
  constexpr float kL7 = -1.321213394e-01f;
  constexpr float kL8 = 1.301843524e-01f;
  constexpr float kL9 = -7.830300927e-02f;

  int32x16_t xi = reinterpret_cast<int32x16_t>(x);
  int32x16_t e = svadd_int32x16(-127, svsra_int32x16(23, xi));
  float32x16_t m = reinterpret_cast<float32x16_t>(svor_int32x16(0x3F800000, svand_int32x16(0x007FFFFF, xi)));
  int big = svlt_float32x16(kSqrt2, m);
  m = svmul_float32x16_mh(0.5f, m, m, big);
  e = svadd_int32x16_mh(1, e, e, big);

  float32x16_t f = svadd_float32x16(-1.0f, m);
  float32x16_t f2 = vvmul_float32x16(f, f);
  float32x16_t f4 = vvmul_float32x16(f2, f2);
  float32x16_t f8 = vvmul_float32x16(f4, f4);
  float32x16_t a0 = svadd_float32x16(kL0, svmul_float32x16(kL1, f));
  float32x16_t a1 = svadd_float32x16(kL2, svmul_float32x16(kL3, f));
  float32x16_t a2 = svadd_float32x16(kL4, svmul_float32x16(kL5, f));
  float32x16_t a3 = svadd_float32x16(kL6, svmul_float32x16(kL7, f));
  float32x16_t a4 = svadd_float32x16(kL8, svmul_float32x16(kL9, f));
  float32x16_t b0 = vvmac_float32x16(a1, f2, a0);
  float32x16_t b1 = vvmac_float32x16(a3, f2, a2);
  float32x16_t c0 = vvmac_float32x16(b1, f4, b0);
  float32x16_t p = vvmul_float32x16(vvmac_float32x16(a4, f8, c0), f);
  return svmac_float32x16(kLn2, vfix2float(e), p);
}

// sqrt(y) for y>0 via a magic-number rsqrt seed + two Newton steps (~1e-6 rel).
// Avoids the two extra transcendental polynomials of exp(0.5*log(y)); only add /
// mul / integer-shift intrinsics are used.
static __device__ inline float32x16_t vsqrt_f32x16(float32x16_t y) {
  int32x16_t yi = reinterpret_cast<int32x16_t>(y);
  int32x16_t t = svsra_int32x16(1, yi);
  int32x16_t r0 = svadd_int32x16(0x5F375A86, svmul_int32x16(-1, t));
  float32x16_t r = reinterpret_cast<float32x16_t>(r0);
  float32x16_t h = svmul_float32x16(0.5f, y);
  for (int it = 0; it < 2; ++it) {
    float32x16_t rr = vvmul_float32x16(r, r);
    float32x16_t hrr = vvmul_float32x16(h, rr);
    float32x16_t c = svadd_float32x16(1.5f, svmul_float32x16(-1.0f, hrr));
    r = vvmul_float32x16(r, c);
  }
  return vvmul_float32x16(y, r);
}

// softplus(x) = x>20 ? x : log1p(exp(x)); then sqrt(sp).
// Writes both sqrt(softplus) (for weights) and sqrt(softplus)+bias (for ranking).
static __device__ inline void vsoftplus_sqrt_16(const float* x, const float* bias, bool has_bias, float* r_out,
                                                float* b_out) {
  float32x16_t xv = vload_lm_float32x16(x);
  // The SDK maps a NaN logit to activation zero. Avoid feeding NaNs through
  // range reduction, and restore zero after the score is formed.
  int valid = vveq_float32x16(xv, xv);
  xv = vvand_float32x16_mz(xv, xv, valid);
  float32x16_t xc = svmin_float32x16(20.0f, xv);
  float32x16_t sp = vlog_f32x16(svadd_float32x16(1.0f, vexp_f32x16(xc)));
  int gt = svlt_float32x16(20.0f, xv);         // xv > 20
  sp = svmul_float32x16_mh(1.0f, xv, sp, gt);  // gt ? xv : sp
  int positive = svlt_float32x16(0.f, sp);
  sp = svmax_float32x16(1e-30f, sp);
  float32x16_t r = vsqrt_f32x16(sp);
  // The rsqrt seed needs a positive argument, but SDK softplus can round to
  // zero. Restore that zero before top-k normalization to avoid amplifying the
  // numerical floor into nonzero routing weights for an all-zero selection.
  r = vvand_float32x16_mz(r, r, positive);
  int positive_inf = svlt_float32x16(3.402823466e38f, xv);
  r = svmul_float32x16_mh(1.f, xv, r, positive_inf);
  r = vvand_float32x16_mz(r, r, valid);
  vstore_lm_float32x16(r_out, r);
  float32x16_t b = has_bias ? vvadd_float32x16(r, vload_lm_float32x16(bias)) : r;
  vstore_lm_float32x16(b_out, b);
}

}  // namespace custom_op
