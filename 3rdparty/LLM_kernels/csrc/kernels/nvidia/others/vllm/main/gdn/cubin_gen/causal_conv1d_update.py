# Copyright 2026 Tencent Inc. All rights reserved.
#
# Wraps `gdn.ops.causal_conv1d.gdn_causal_conv1d_update_kernel` (vendored from
# vllm v0.21.0). Used during decode for state-cache update.
# ============================================================================
"""Offline cubin generator for `gdn_causal_conv1d_update_kernel` (decode)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_GDN_PARENT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _GDN_PARENT)

import torch  # noqa: E402

_MOE_DIR = os.path.normpath(os.path.join(_GDN_PARENT, "../../../moe"))
if _MOE_DIR not in sys.path:
    sys.path.insert(0, _MOE_DIR)
from common import dump_kernel, set_global_seed, str_to_bool  # noqa: E402

import triton  # noqa: E402

from gdn.ops.causal_conv1d import gdn_causal_conv1d_update_kernel  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--KERNEL_WIDTH", type=int, default=4)
    p.add_argument("--HAS_BIAS", type=str_to_bool, default=True)
    p.add_argument("--SILU_ACTIVATION", type=str_to_bool, default=True)
    p.add_argument("--IS_VARLEN", type=str_to_bool, default=True,
                   help="continuous batching uses varlen=True")
    p.add_argument("--IS_APC_ENABLED", type=str_to_bool, default=False)
    p.add_argument("--IS_SPEC_DECODING", type=str_to_bool, default=False,
                   help="spec decoding off in MVP — task #34 covers it")
    p.add_argument("--HAS_NULL_BLOCK", type=str_to_bool, default=True)
    p.add_argument("--NP2_STATELEN", type=int, default=4)
    p.add_argument("--STATE_LEN", type=int, default=0,
                   help="conv state_len; 0 = KW-1 (legacy), MTP = KW-1+mtp. Baked "
                        "into cubin name to disambiguate NP2 collisions.")
    p.add_argument("--BLOCK_N", type=int, default=256)
    p.add_argument("--num_warps", type=int, default=4)
    p.add_argument("--num_stages", type=int, default=2)
    p.add_argument("--compute_type", type=str, required=True,
                   choices=["BF16"])
    p.add_argument("--dim", type=int, required=True,
                   help="conv_dim: 6144 for 0.8B, 10240 for 27B")
    p.add_argument("--output_dir", type=str, required=True)
    return p.parse_args()


def torch_dtype_from_str(s: str) -> torch.dtype:
    return torch.bfloat16


def main() -> int:
    args = parse_args()
    set_global_seed(42)
    dtype = torch_dtype_from_str(args.compute_type)
    device = torch.device("cuda")

    batch = 4
    dim = args.dim
    # state_len: KW-1 (legacy) 或显式 SL4 (MTP=KW-1+mtp)；NP2 不区分故 SL 进文件名。
    state_len = args.STATE_LEN if args.STATE_LEN > 0 else args.KERNEL_WIDTH - 1
    assert args.NP2_STATELEN == triton.next_power_of_2(state_len), \
        f"NP2_STATELEN ({args.NP2_STATELEN}) != next_power_of_2(STATE_LEN={state_len})"
    # SPEC 变体 dummy seqlen = 1+mtp（代表 varlen 形状）。
    seqlen = (state_len - (args.KERNEL_WIDTH - 1)) + 1 if args.IS_SPEC_DECODING else 1
    # NCL 是 do_not_specialize 运行时参数，dummy 仅类型检查。
    num_cache_lines = 4

    w = torch.randn((dim, args.KERNEL_WIDTH), dtype=dtype, device=device)
    # bias/num_accepted/query_start_loc 恒传真 tensor：None 会被 triton 删槽，C++ 按槽位传参即错位。
    b = torch.zeros((dim,), dtype=dtype, device=device)
    # conv_state 必须 bf16（与 x/w 一致）：kernel 循环内重赋值，dtype 不一致会挂。
    conv_state = torch.zeros(
        (num_cache_lines, dim, state_len), dtype=dtype, device=device,
    )
    # (batch,) int32 烘 stride=1；(batch,2) 会烘 stride=2 致 batch>1 越界。
    conv_state_indices = torch.zeros((batch,), dtype=torch.int32, device=device)
    num_accepted_tokens = torch.ones((batch,), dtype=torch.int32, device=device)  # >=1: kernel does num_accepted-1
    if args.IS_SPEC_DECODING:
        # Token-major flat（生产布局）；seqlen=2（real+draft）。
        total_tokens = batch * seqlen
        x = torch.randn((total_tokens, dim), dtype=dtype, device=device)
        block_idx_last_scheduled_token = torch.zeros((batch,), dtype=torch.int32, device=device)
        initial_state_idx = torch.zeros((batch,), dtype=torch.int32, device=device)
        out = torch.empty_like(x)
        query_start_loc = (
            torch.tensor(list(range(0, (batch + 1) * seqlen, seqlen)), dtype=torch.int32, device=device)
            if args.IS_VARLEN else torch.zeros((batch + 1,), dtype=torch.int32, device=device)
        )
        # Flat 布局无 .stride(2)，显式传生产 stride。
        stride_x_seq = seqlen * dim
        stride_x_dim = 1
        stride_x_token = dim
        stride_o_seq = seqlen * dim
        stride_o_dim = 1
        stride_o_token = dim
    else:
        # 同 flat 布局；(batch, dim, 1) 会令 stride_x/o_token==1 被 equal_to_1 删槽。
        x = torch.randn((batch * seqlen, dim), dtype=dtype, device=device)
        block_idx_last_scheduled_token = torch.zeros((batch,), dtype=torch.int32, device=device)
        initial_state_idx = torch.zeros((batch,), dtype=torch.int32, device=device)
        out = torch.empty_like(x)
        query_start_loc = (
            torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=device)
            if args.IS_VARLEN else torch.zeros((batch + 1,), dtype=torch.int32, device=device)
        )
        stride_x_seq = seqlen * dim
        stride_x_dim = 1
        stride_x_token = dim
        stride_o_seq = seqlen * dim
        stride_o_dim = 1
        stride_o_token = dim

    grid = (batch, triton.cdiv(dim, args.BLOCK_N))

    kernel = gdn_causal_conv1d_update_kernel[grid](
        x_ptr=x,
        w_ptr=w,
        bias_ptr=b,
        conv_state_ptr=conv_state,
        conv_state_indices_ptr=conv_state_indices,
        num_accepted_tokens_ptr=num_accepted_tokens,
        query_start_loc_ptr=query_start_loc,
        block_idx_last_scheduled_token=block_idx_last_scheduled_token,
        initial_state_idx=initial_state_idx,
        o_ptr=out,
        # dims
        batch=batch,
        dim=dim,
        seqlen=seqlen,
        state_len=state_len,
        num_cache_lines=num_cache_lines,
        # strides
        stride_x_seq=stride_x_seq,
        stride_x_dim=stride_x_dim,
        stride_x_token=stride_x_token,
        stride_w_dim=w.stride(0),
        stride_w_width=w.stride(1),
        stride_conv_state_seq=conv_state.stride(0),
        stride_conv_state_dim=conv_state.stride(1),
        stride_conv_state_tok=conv_state.stride(2),
        stride_state_indices=conv_state_indices.stride(0),
        stride_o_seq=stride_o_seq,
        stride_o_dim=stride_o_dim,
        stride_o_token=stride_o_token,
        # others
        null_block_id=0,
        # constexpr
        HAS_BIAS=args.HAS_BIAS,
        KERNEL_WIDTH=args.KERNEL_WIDTH,
        SILU_ACTIVATION=args.SILU_ACTIVATION,
        IS_VARLEN=args.IS_VARLEN,
        IS_APC_ENABLED=args.IS_APC_ENABLED,
        IS_SPEC_DECODING=args.IS_SPEC_DECODING,
        NP2_STATELEN=args.NP2_STATELEN,
        HAS_NULL_BLOCK=args.HAS_NULL_BLOCK,
        BLOCK_N=args.BLOCK_N,
        num_warps=args.num_warps,
        num_stages=args.num_stages,
    )
    torch.cuda.synchronize()

    # 17 槽恒定（两变体通用）：实参全为真 tensor/非 1 值，无删槽。
    # C++ InvokeGdnConvUpdate 按此表 1:1 传参；constexpr 槽由变体名区分。
    expected_arg_names = [
        "x_ptr", "w_ptr", "bias_ptr", "conv_state_ptr", "conv_state_indices_ptr",
        "num_accepted_tokens_ptr", "query_start_loc_ptr",
        "block_idx_last_scheduled_token", "initial_state_idx", "o_ptr",
        "batch", "num_cache_lines",
        "stride_x_token",
        "stride_conv_state_seq", "stride_conv_state_dim", "stride_conv_state_tok",
        "stride_o_token",
    ]

    kernel_name = (
        f"gdn_causal_conv1d_update_kernel"
        f"_D_{args.dim}"
        f"_KW_{args.KERNEL_WIDTH}"
        f"_BN_{args.BLOCK_N}"
        f"_NP2_{args.NP2_STATELEN}"
        f"_SL_{state_len}"
        f"_HB_{int(args.HAS_BIAS)}"
        f"_SILU_{int(args.SILU_ACTIVATION)}"
        f"_VL_{int(args.IS_VARLEN)}"
        f"_APC_{int(args.IS_APC_ENABLED)}"
        f"_SPEC_{int(args.IS_SPEC_DECODING)}"
        f"_NULL_{int(args.HAS_NULL_BLOCK)}"
        f"_W_{args.num_warps}"
        f"_S_{args.num_stages}"
        f"_compute_type_{args.compute_type}"
    )
    # AOT ABI 自检（双 guard 跨版本）：triton 3.2 的 signature 只含非 constexpr
    # 声明参数（type 条件空转，constants 照旧滤 equal_to_1 特化）；[3.3,3.6) 的
    # signature 含全部声明参数、constexpr 标 "constexpr" 而 constants 不再收录
    # ——单用 constants 过滤在该形态下退化为全量参数表误报（CI 失败即此）。
    # 任一假设错误 → 列表不等 → loud fail，不存在误通过放走坏 cubin 的路径。
    consts = kernel.src.constants or {}
    actual_arg_names = [str(n) for n, t in kernel.src.signature.items()
                        if t != "constexpr" and n not in consts]
    if actual_arg_names != expected_arg_names:
        raise RuntimeError(f"AOT ABI mismatch for {kernel_name}: "
                           f"expected {expected_arg_names}, got {actual_arg_names}")
    ptx, entry = kernel.asm["ptx"], kernel.name
    param_types = ["ptr" if m.group(2).strip() else m.group(1) for m in re.finditer(
        r"\.param\s+\.(u32|u64|f32|f64)((?:\s+\.ptr)?)[^,\n]*%s_param_\d+" % re.escape(entry), ptx)]
    # 元校验：尾部多出槽只能是 scratch 指针（数量 per-kernel）。
    n_scratch = len(param_types) - len(actual_arg_names)
    if n_scratch < 0 or any(t != "ptr" for t in param_types[len(actual_arg_names):]):
        raise RuntimeError(f"AOT ABI derivation broken for {kernel_name}: "
                           f"{actual_arg_names} vs {param_types}")

    os.makedirs(args.output_dir, exist_ok=True)
    config = {
        "config": {
            "num_warps": args.num_warps,
            "num_stages": args.num_stages,
        }
    }
    dump_kernel(kernel, args.output_dir, kernel_name, config)
    # ABI 契约写进 json（nlohmann 忽略未知字段）。
    with open(f"{args.output_dir}/{kernel_name}.json") as _f:
        _meta = json.load(_f)
    _meta["arg_names"] = actual_arg_names
    _meta["param_types"] = param_types
    with open(f"{args.output_dir}/{kernel_name}.json", "w") as _f:
        json.dump(_meta, _f)
    print(f"[causal_conv1d_update] dumped {kernel_name}.cubin "
          f"-> {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
