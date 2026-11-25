# Copyright 2026 Tencent Inc.  All rights reserved.
# pylint: disable=invalid-name
# Tensor symbols and constexpr dimensions follow Triton kernel notation.
#
# AOT kernels adapted from SGLang/FLA's gated-delta chunk implementation.
# They cover the Qwen3.6 BF16 prefill geometries used by TP1 and TP2.  All
# kernels use packed variable-length input and a fixed chunk size of 64.

import argparse
import json
import os

import torch
import triton
import triton.language as tl


DEFAULT_SPECS = ((8, 16), (16, 32))
K = 128
V = 128
BT = 64


def artifact_stem(operation: str, h: int, hv: int) -> str:
    return f"qwen_gdn_prefill_{operation}_bf16_H_{h}_HV_{hv}_K_128_V_128_BT_64"


@triton.jit
def qwen_gdn_prefill_prepare_kernel(
    x, ba, a_log, dt_bias, q, k, v, gate, beta, T: tl.constexpr,
    H: tl.constexpr, HV: tl.constexpr, D: tl.constexpr,
):
    i_t, i_hv = tl.program_id(0), tl.program_id(1)
    i_h = i_hv // (HV // H)
    o_d = tl.arange(0, D)
    stride_x = 2 * H * D + HV * D

    p_q = x + i_t * stride_x + i_h * D + o_d
    p_k = x + i_t * stride_x + H * D + i_h * D + o_d
    p_v = x + i_t * stride_x + 2 * H * D + i_hv * D + o_d
    b_q = tl.load(p_q).to(tl.float32)
    b_k = tl.load(p_k).to(tl.float32)
    b_q *= tl.rsqrt(tl.sum(b_q * b_q, axis=0) + 1.0e-6)
    b_k *= tl.rsqrt(tl.sum(b_k * b_k, axis=0) + 1.0e-6)

    packed = (i_t * HV + i_hv) * D + o_d
    tl.store(q + packed, b_q)
    tl.store(k + packed, b_k)
    tl.store(v + packed, tl.load(p_v))

    a = tl.load(ba + i_t * 2 * HV + HV + i_hv).to(tl.float32)
    b = tl.load(ba + i_t * 2 * HV + i_hv).to(tl.float32)
    z = a + tl.load(dt_bias + i_hv).to(tl.float32)
    softplus = tl.where(z <= 20.0, tl.log(1.0 + tl.exp(z)), z)
    tl.store(gate + i_t * HV + i_hv,
             -tl.exp(tl.load(a_log + i_hv).to(tl.float32)) * softplus)
    tl.store(beta + i_t * HV + i_hv, tl.sigmoid(b))


@triton.jit
def qwen_gdn_prefill_cumsum_kernel(
    gate, gate_cumsum, cu_seqlens, chunk_indices, T,
    H: tl.constexpr, CHUNK: tl.constexpr,
):
    i_chunk, i_h = tl.program_id(0), tl.program_id(1)
    i_n = tl.load(chunk_indices + i_chunk * 2).to(tl.int32)
    i_local = tl.load(chunk_indices + i_chunk * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    length = eos - bos
    offsets = i_local * CHUNK + tl.arange(0, CHUNK)
    mask = offsets < length
    values = tl.load(gate + (bos + offsets) * H + i_h, mask=mask, other=0.0)
    values = tl.cumsum(values, axis=0)
    tl.store(gate_cumsum + (bos + offsets) * H + i_h, values, mask=mask)


@triton.jit
def qwen_gdn_prefill_kkt_kernel(
    k, gate, beta, inverse, cu_seqlens, chunk_indices, T,
    H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
):
    # Solve four 16-token diagonal blocks and merge them with matrix products.
    # This avoids a serial 62-row solve over a live 64x64 tensor.
    BC: tl.constexpr = 16
    BK: tl.constexpr = 32
    i_chunk, i_h = tl.program_id(0), tl.program_id(1)
    i_n = tl.load(chunk_indices + i_chunk * 2).to(tl.int32)
    i_local = tl.load(chunk_indices + i_chunk * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    length = eos - bos
    start = i_local * CHUNK

    t0, t1, t2, t3 = start, start + BC, start + 2 * BC, start + 3 * BC
    oi = tl.arange(0, BC)
    mt0, mt1 = t0 + oi < length, t1 + oi < length
    mt2, mt3 = t2 + oi < length, t3 + oi < length

    k_base = k + (bos * H + i_h) * D
    a00 = tl.zeros((BC, BC), dtype=tl.float32)
    a11 = tl.zeros((BC, BC), dtype=tl.float32)
    a22 = tl.zeros((BC, BC), dtype=tl.float32)
    a33 = tl.zeros((BC, BC), dtype=tl.float32)
    a10 = tl.zeros((BC, BC), dtype=tl.float32)
    a20 = tl.zeros((BC, BC), dtype=tl.float32)
    a21 = tl.zeros((BC, BC), dtype=tl.float32)
    a30 = tl.zeros((BC, BC), dtype=tl.float32)
    a31 = tl.zeros((BC, BC), dtype=tl.float32)
    a32 = tl.zeros((BC, BC), dtype=tl.float32)
    for ik in range(0, D, BK):
        pk0 = tl.make_block_ptr(k_base, (length, D), (H * D, 1),
                                (t0, ik), (BC, BK), (1, 0))
        k0 = tl.load(pk0, boundary_check=(0, 1), padding_option="zero")
        a00 += tl.dot(k0, tl.trans(k0), input_precision="ieee")
        if t1 < length:
            pk1 = tl.make_block_ptr(k_base, (length, D), (H * D, 1),
                                    (t1, ik), (BC, BK), (1, 0))
            k1 = tl.load(pk1, boundary_check=(0, 1), padding_option="zero")
            a11 += tl.dot(k1, tl.trans(k1), input_precision="ieee")
            a10 += tl.dot(k1, tl.trans(k0), input_precision="ieee")
            if t2 < length:
                pk2 = tl.make_block_ptr(k_base, (length, D), (H * D, 1),
                                        (t2, ik), (BC, BK), (1, 0))
                k2 = tl.load(pk2, boundary_check=(0, 1), padding_option="zero")
                a22 += tl.dot(k2, tl.trans(k2), input_precision="ieee")
                a20 += tl.dot(k2, tl.trans(k0), input_precision="ieee")
                a21 += tl.dot(k2, tl.trans(k1), input_precision="ieee")
                if t3 < length:
                    pk3 = tl.make_block_ptr(k_base, (length, D), (H * D, 1),
                                            (t3, ik), (BC, BK), (1, 0))
                    k3 = tl.load(pk3, boundary_check=(0, 1), padding_option="zero")
                    a33 += tl.dot(k3, tl.trans(k3), input_precision="ieee")
                    a30 += tl.dot(k3, tl.trans(k0), input_precision="ieee")
                    a31 += tl.dot(k3, tl.trans(k1), input_precision="ieee")
                    a32 += tl.dot(k3, tl.trans(k2), input_precision="ieee")

    g_base, b_base = gate + bos * H + i_h, beta + bos * H + i_h
    pg0 = tl.make_block_ptr(g_base, (length,), (H,), (t0,), (BC,), (0,))
    pg1 = tl.make_block_ptr(g_base, (length,), (H,), (t1,), (BC,), (0,))
    pg2 = tl.make_block_ptr(g_base, (length,), (H,), (t2,), (BC,), (0,))
    pg3 = tl.make_block_ptr(g_base, (length,), (H,), (t3,), (BC,), (0,))
    pb0 = tl.make_block_ptr(b_base, (length,), (H,), (t0,), (BC,), (0,))
    pb1 = tl.make_block_ptr(b_base, (length,), (H,), (t1,), (BC,), (0,))
    pb2 = tl.make_block_ptr(b_base, (length,), (H,), (t2,), (BC,), (0,))
    pb3 = tl.make_block_ptr(b_base, (length,), (H,), (t3,), (BC,), (0,))
    g0 = tl.load(pg0, boundary_check=(0,), padding_option="zero").to(tl.float32)
    g1 = tl.load(pg1, boundary_check=(0,), padding_option="zero").to(tl.float32)
    g2 = tl.load(pg2, boundary_check=(0,), padding_option="zero").to(tl.float32)
    g3 = tl.load(pg3, boundary_check=(0,), padding_option="zero").to(tl.float32)
    b0 = tl.load(pb0, boundary_check=(0,), padding_option="zero").to(tl.float32)
    b1 = tl.load(pb1, boundary_check=(0,), padding_option="zero").to(tl.float32)
    b2 = tl.load(pb2, boundary_check=(0,), padding_option="zero").to(tl.float32)
    b3 = tl.load(pb3, boundary_check=(0,), padding_option="zero").to(tl.float32)

    # A valid causal pair always has g_row - g_col <= 0. Mask positive
    # differences so padded lanes cannot overflow the exponential.
    d00, d11 = g0[:, None] - g0[None, :], g1[:, None] - g1[None, :]
    d22, d33 = g2[:, None] - g2[None, :], g3[:, None] - g3[None, :]
    d10, d20 = g1[:, None] - g0[None, :], g2[:, None] - g0[None, :]
    d21, d30 = g2[:, None] - g1[None, :], g3[:, None] - g0[None, :]
    d31, d32 = g3[:, None] - g1[None, :], g3[:, None] - g2[None, :]
    a00 *= tl.exp(tl.where(d00 <= 0, d00, float("-inf")))
    a11 *= tl.exp(tl.where(d11 <= 0, d11, float("-inf")))
    a22 *= tl.exp(tl.where(d22 <= 0, d22, float("-inf")))
    a33 *= tl.exp(tl.where(d33 <= 0, d33, float("-inf")))
    a10 *= tl.exp(tl.where(d10 <= 0, d10, float("-inf")))
    a20 *= tl.exp(tl.where(d20 <= 0, d20, float("-inf")))
    a21 *= tl.exp(tl.where(d21 <= 0, d21, float("-inf")))
    a30 *= tl.exp(tl.where(d30 <= 0, d30, float("-inf")))
    a31 *= tl.exp(tl.where(d31 <= 0, d31, float("-inf")))
    a32 *= tl.exp(tl.where(d32 <= 0, d32, float("-inf")))

    lower = oi[:, None] > oi[None, :]
    eye = oi[:, None] == oi[None, :]
    a00 = tl.where(lower & (mt0[:, None] & mt0[None, :]), a00, 0.0) * b0[:, None]
    a11 = tl.where(lower & (mt1[:, None] & mt1[None, :]), a11, 0.0) * b1[:, None]
    a22 = tl.where(lower & (mt2[:, None] & mt2[None, :]), a22, 0.0) * b2[:, None]
    a33 = tl.where(lower & (mt3[:, None] & mt3[None, :]), a33, 0.0) * b3[:, None]
    a10 = tl.where(mt1[:, None] & mt0[None, :], a10, 0.0) * b1[:, None]
    a20 = tl.where(mt2[:, None] & mt0[None, :], a20, 0.0) * b2[:, None]
    a21 = tl.where(mt2[:, None] & mt1[None, :], a21, 0.0) * b2[:, None]
    a30 = tl.where(mt3[:, None] & mt0[None, :], a30, 0.0) * b3[:, None]
    a31 = tl.where(mt3[:, None] & mt1[None, :], a31, 0.0) * b3[:, None]
    a32 = tl.where(mt3[:, None] & mt2[None, :], a32, 0.0) * b3[:, None]

    ai00, ai11, ai22, ai33 = -a00, -a11, -a22, -a33
    for row in range(2, min(BC, length - t0)):
        cur = tl.sum(tl.where((oi == row)[:, None], -a00, 0.0), 0)
        cur = tl.where(oi < row, cur, 0.0)
        cur += tl.sum(cur[:, None] * ai00, 0)
        ai00 = tl.where((oi == row)[:, None], cur, ai00)
    for row in range(2, min(BC, length - t1)):
        cur = tl.sum(tl.where((oi == row)[:, None], -a11, 0.0), 0)
        cur = tl.where(oi < row, cur, 0.0)
        cur += tl.sum(cur[:, None] * ai11, 0)
        ai11 = tl.where((oi == row)[:, None], cur, ai11)
    for row in range(2, min(BC, length - t2)):
        cur = tl.sum(tl.where((oi == row)[:, None], -a22, 0.0), 0)
        cur = tl.where(oi < row, cur, 0.0)
        cur += tl.sum(cur[:, None] * ai22, 0)
        ai22 = tl.where((oi == row)[:, None], cur, ai22)
    for row in range(2, min(BC, length - t3)):
        cur = tl.sum(tl.where((oi == row)[:, None], -a33, 0.0), 0)
        cur = tl.where(oi < row, cur, 0.0)
        cur += tl.sum(cur[:, None] * ai33, 0)
        ai33 = tl.where((oi == row)[:, None], cur, ai33)
    ai00, ai11 = ai00 + eye, ai11 + eye
    ai22, ai33 = ai22 + eye, ai33 + eye

    ai10 = -tl.dot(tl.dot(ai11, a10, input_precision="ieee"), ai00,
                   input_precision="ieee")
    ai21 = -tl.dot(tl.dot(ai22, a21, input_precision="ieee"), ai11,
                   input_precision="ieee")
    ai32 = -tl.dot(tl.dot(ai33, a32, input_precision="ieee"), ai22,
                   input_precision="ieee")
    ai20 = -tl.dot(ai22, tl.dot(a20, ai00, input_precision="ieee") +
                   tl.dot(a21, ai10, input_precision="ieee"), input_precision="ieee")
    ai31 = -tl.dot(ai33, tl.dot(a31, ai11, input_precision="ieee") +
                   tl.dot(a32, ai21, input_precision="ieee"), input_precision="ieee")
    ai30 = -tl.dot(ai33, tl.dot(a30, ai00, input_precision="ieee") +
                   tl.dot(a31, ai10, input_precision="ieee") +
                   tl.dot(a32, ai20, input_precision="ieee"), input_precision="ieee")

    abase = inverse + (bos * H + i_h) * CHUNK
    pa00 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t0, 0), (BC, BC), (1, 0))
    pa01 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t0, BC), (BC, BC), (1, 0))
    pa02 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t0, 2 * BC), (BC, BC), (1, 0))
    pa03 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t0, 3 * BC), (BC, BC), (1, 0))
    pa10 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t1, 0), (BC, BC), (1, 0))
    pa11 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t1, BC), (BC, BC), (1, 0))
    pa12 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t1, 2 * BC), (BC, BC), (1, 0))
    pa13 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t1, 3 * BC), (BC, BC), (1, 0))
    pa20 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t2, 0), (BC, BC), (1, 0))
    pa21 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t2, BC), (BC, BC), (1, 0))
    pa22 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t2, 2 * BC), (BC, BC), (1, 0))
    pa23 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t2, 3 * BC), (BC, BC), (1, 0))
    pa30 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t3, 0), (BC, BC), (1, 0))
    pa31 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t3, BC), (BC, BC), (1, 0))
    pa32 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t3, 2 * BC), (BC, BC), (1, 0))
    pa33 = tl.make_block_ptr(abase, (length, CHUNK), (H * CHUNK, 1),
                             (t3, 3 * BC), (BC, BC), (1, 0))
    zero = tl.zeros((BC, BC), dtype=tl.float32)
    tl.store(pa00, ai00.to(pa00.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa01, zero.to(pa01.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa02, zero.to(pa02.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa03, zero.to(pa03.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa10, ai10.to(pa10.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa11, ai11.to(pa11.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa12, zero.to(pa12.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa13, zero.to(pa13.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa20, ai20.to(pa20.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa21, ai21.to(pa21.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa22, ai22.to(pa22.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa23, zero.to(pa23.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa30, ai30.to(pa30.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa31, ai31.to(pa31.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa32, ai32.to(pa32.dtype.element_ty), boundary_check=(0, 1))
    tl.store(pa33, ai33.to(pa33.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def qwen_gdn_prefill_wu_kernel(
    k, v, beta, inverse, gate, w, u, cu_seqlens, chunk_indices, T,
    H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
):
    i_chunk, i_h = tl.program_id(0), tl.program_id(1)
    i_n = tl.load(chunk_indices + i_chunk * 2).to(tl.int32)
    i_local = tl.load(chunk_indices + i_chunk * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    length = eos - bos
    start = i_local * CHUNK

    offsets = start + tl.arange(0, CHUNK)
    mask = offsets < length
    b = tl.load(beta + (bos + offsets) * H + i_h, mask=mask, other=0.0)
    g = tl.load(gate + (bos + offsets) * H + i_h, mask=mask, other=0.0)
    p_a = tl.make_block_ptr(
        inverse + (bos * H + i_h) * CHUNK,
        (length, CHUNK), (H * CHUNK, 1), (start, 0),
        (CHUNK, CHUNK), (1, 0))
    a = tl.load(p_a, boundary_check=(0, 1))
    p_k = tl.make_block_ptr(
        k + (bos * H + i_h) * D, (length, D), (H * D, 1),
        (start, 0), (CHUNK, D), (1, 0))
    p_v = tl.make_block_ptr(
        v + (bos * H + i_h) * D, (length, D), (H * D, 1),
        (start, 0), (CHUNK, D), (1, 0))
    keys = tl.load(p_k, boundary_check=(0, 1))
    values = tl.load(p_v, boundary_check=(0, 1))
    wb = (keys * b[:, None] * tl.exp(g)[:, None]).to(keys.dtype)
    ub = (values * b[:, None]).to(values.dtype)
    w_result = tl.dot(a, wb, input_precision="ieee")
    u_result = tl.dot(a, ub, input_precision="ieee")
    p_w = tl.make_block_ptr(
        w + (bos * H + i_h) * D, (length, D), (H * D, 1),
        (start, 0), (CHUNK, D), (1, 0))
    p_u = tl.make_block_ptr(
        u + (bos * H + i_h) * D, (length, D), (H * D, 1),
        (start, 0), (CHUNK, D), (1, 0))
    tl.store(p_w, w_result.to(p_w.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_u, u_result.to(p_u.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def qwen_gdn_prefill_output_kernel(
    q, k, v, state, gate, output, cu_seqlens, chunk_indices, scale, T,
    H: tl.constexpr, D: tl.constexpr, CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    i_v, i_chunk, i_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n = tl.load(chunk_indices + i_chunk * 2).to(tl.int32)
    i_local = tl.load(chunk_indices + i_chunk * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    length = eos - bos
    start = i_local * CHUNK

    result = tl.zeros((CHUNK, BLOCK_V), tl.float32)
    scores = tl.zeros((CHUNK, CHUNK), tl.float32)
    p_q = tl.make_block_ptr(
        q + (bos * H + i_h) * D, (length, D), (H * D, 1),
        (start, 0), (CHUNK, D), (1, 0))
    p_k = tl.make_block_ptr(
        k + (bos * H + i_h) * D, (D, length), (1, H * D),
        (0, start), (D, CHUNK), (0, 1))
    p_h = tl.make_block_ptr(
        state + (i_chunk * H + i_h) * D * D, (D, D), (D, 1),
        (i_v * BLOCK_V, 0), (BLOCK_V, D), (1, 0))
    query = tl.load(p_q, boundary_check=(0, 1))
    key = tl.load(p_k, boundary_check=(0, 1))
    initial = tl.load(p_h, boundary_check=(0, 1))
    result += tl.dot(query, tl.trans(initial), input_precision="ieee")
    scores += tl.dot(query, key, input_precision="ieee")

    offsets = start + tl.arange(0, CHUNK)
    mask = offsets < length
    g = tl.load(gate + (bos + offsets) * H + i_h, mask=mask, other=0.0)
    result *= tl.exp(g)[:, None]
    rows = tl.arange(0, CHUNK)[:, None]
    cols = tl.arange(0, CHUNK)[None, :]
    scores = tl.where((rows >= cols) & mask[:, None] & mask[None, :],
                      scores * tl.exp(g[:, None] - g[None, :]), 0.0)
    p_v = tl.make_block_ptr(
        v + (bos * H + i_h) * D, (length, D), (H * D, 1),
        (start, i_v * BLOCK_V), (CHUNK, BLOCK_V), (1, 0))
    values = tl.load(p_v, boundary_check=(0, 1))
    result = (result + tl.dot(scores.to(values.dtype), values,
                              input_precision="ieee")) * scale
    p_o = tl.make_block_ptr(
        output + (bos * H + i_h) * D, (length, D), (H * D, 1),
        (start, i_v * BLOCK_V), (CHUNK, BLOCK_V), (1, 0))
    tl.store(p_o, result.to(p_o.dtype.element_ty), boundary_check=(0, 1))


def _write_artifact(compiled, output_dir: str, stem: str, symbol: str,
                    expected_arch: str) -> None:
    target = triton.runtime.driver.active.get_current_target()
    actual_arch = str(target.arch)
    if expected_arch and actual_arch != expected_arch:
        raise RuntimeError(f"compiled for {actual_arch}, expected {expected_arch}")
    hsaco = compiled.asm.get("hsaco")
    if hsaco is None:
        raise RuntimeError("Triton HIP backend did not produce HSACO")
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, stem + ".hsaco"), "wb") as handle:
        handle.write(hsaco)
    metadata = {
        "abi_version": 1,
        "arch": actual_arch,
        "symbol": symbol,
        "shared_memory": int(compiled.metadata.shared),
        "num_warps": int(compiled.metadata.num_warps),
        "registers": int(compiled.n_regs),
        "spills": int(compiled.n_spills),
        "warp_size": int(target.warp_size),
        "triton_version": triton.__version__,
        "implicit_scratch_args": 2,
    }
    with open(os.path.join(output_dir, stem + ".json"), "w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)


def compile_spec(output_dir: str, arch: str, h: int, hv: int) -> None:
    if h <= 0 or hv <= 0 or hv % h:
        raise ValueError(f"invalid head geometry H={h}, HV={hv}")
    device = "cuda"
    tokens = 65
    chunks = 2
    x = torch.zeros(tokens, 2 * h * K + hv * V, dtype=torch.bfloat16, device=device)
    ba = torch.zeros(tokens, 2 * hv, dtype=torch.bfloat16, device=device)
    a_log = torch.zeros(hv, dtype=torch.float32, device=device)
    dt_bias = torch.zeros_like(a_log)
    q = torch.empty(tokens, hv, K, dtype=torch.bfloat16, device=device)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    gate = torch.empty(tokens, hv, dtype=torch.float32, device=device)
    beta = torch.empty_like(gate)
    gate_cumsum = torch.empty_like(gate)
    inverse = torch.empty(tokens, hv, BT, dtype=torch.bfloat16, device=device)
    w = torch.empty_like(q)
    u = torch.empty_like(v)
    # Per-chunk boundary states use the activation dtype; only the persistent
    # final recurrent state is FP32 inside AITER's state propagation kernel.
    state = torch.empty(chunks, hv, V, K, dtype=torch.bfloat16, device=device)
    output = torch.empty_like(v)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    chunk_indices = torch.tensor([[0, 0], [0, 1]], dtype=torch.int64, device=device)

    kernels = []
    kernels.append(("prepare", "qwen_gdn_prefill_prepare_kernel",
        qwen_gdn_prefill_prepare_kernel[(tokens, hv)](
            x, ba, a_log, dt_bias, q, k, v, gate, beta,
            T=tokens, H=h, HV=hv, D=K, num_warps=1, num_stages=1)))
    kernels.append(("cumsum", "qwen_gdn_prefill_cumsum_kernel",
        qwen_gdn_prefill_cumsum_kernel[(chunks, hv)](
            gate, gate_cumsum, cu, chunk_indices, tokens,
            H=hv, CHUNK=BT, num_warps=1, num_stages=1)))
    kernels.append(("kkt", "qwen_gdn_prefill_kkt_kernel",
        qwen_gdn_prefill_kkt_kernel[(chunks, hv)](
            k, gate_cumsum, beta, inverse, cu, chunk_indices, tokens,
            H=hv, D=K, CHUNK=BT, num_warps=1, num_stages=1)))
    kernels.append(("wu", "qwen_gdn_prefill_wu_kernel",
        qwen_gdn_prefill_wu_kernel[(chunks, hv)](
            k, v, beta, inverse, gate_cumsum, w, u, cu, chunk_indices, tokens,
            H=hv, D=K, CHUNK=BT, num_warps=4, num_stages=2)))
    kernels.append(("output", "qwen_gdn_prefill_output_kernel",
        qwen_gdn_prefill_output_kernel[(2, chunks, hv)](
            q, k, u, state, gate_cumsum, output, cu, chunk_indices,
            K ** -0.5, tokens, H=hv, D=K, CHUNK=BT, BLOCK_V=64,
            num_warps=4, num_stages=2)))
    torch.cuda.synchronize()
    for operation, symbol, compiled in kernels:
        _write_artifact(compiled, output_dir, artifact_stem(operation, h, hv),
                        symbol, arch)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--arch", default="gfx936")
    parser.add_argument("--h", type=int)
    parser.add_argument("--hv", type=int)
    args = parser.parse_args()
    if (args.h is None) != (args.hv is None):
        parser.error("--h and --hv must be provided together")
    specs = DEFAULT_SPECS if args.h is None else ((args.h, args.hv),)
    for h, hv in specs:
        compile_spec(args.output_dir, args.arch, h, hv)


if __name__ == "__main__":
    main()
