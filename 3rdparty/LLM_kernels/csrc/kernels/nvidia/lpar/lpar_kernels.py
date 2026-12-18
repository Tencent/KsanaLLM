# Copyright 2026 Tencent Inc. All rights reserved.
"""Shared-scale AllReduce kernels. N and cap stay in the runtime AOT ABI."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N"])
def lpar_amax(X, Partials, N, BLOCK: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, other=0).to(tl.float32)
    # MAX must never hide a NaN: every rank sees +Inf after the scalar collective.
    a = tl.where((x == x) & (tl.abs(x) < float("inf")), tl.abs(x), float("inf"))
    tl.store(Partials + tl.program_id(0), tl.max(a, 0))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["N"])
def lpar_amax_finish(Partials, A, N, BLOCK: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    offsets = tl.arange(0, BLOCK)
    result = tl.full((), 0, tl.float32)
    for start in range(0, tl.cdiv(N, BLOCK)):
        i = start * BLOCK + offsets
        values = tl.load(Partials + i, i < N, other=0)
        result = tl.maximum(result, tl.max(values, 0))
    tl.store(A, result)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["N", "Cap"])
def lpar_quantize(X, Q, A, N, Cap, BLOCK: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, other=0).to(tl.float32)
    a = tl.load(A)
    safe_a = tl.where(a > 0, a, 1.0)
    value = tl.div_rn(x, safe_a) * Cap
    value = tl.minimum(tl.maximum(value, -Cap), Cap)
    encoded = value.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(Q + i, encoded, i < N)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["N", "Cap"])
def lpar_restore(Q, Y, A, N, Cap, BLOCK: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(Q + i, i < N, other=0.0).to(tl.float32)
    a = tl.load(A)
    # Divide first; q*a may overflow even when the restored result is finite.
    value = tl.div_rn(q, Cap) * a
    tl.store(Y + i, value.to(tl.bfloat16, fp_downcast_rounding="rtne"), i < N)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
