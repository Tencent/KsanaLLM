# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
"""AOT-compile the Qwen4-Exp QSA TileLang MQA kernels (mhc pipeline).

Usage:
    python qsa_mqa_compile.py <output_dir>

Generates one cubin/cu/py/json per variant under <output_dir>:
    qsa_mqa_prefill_kernel_heads_{h}_head_dim_{d}_block_q_{bq}
    qsa_mqa_mask_kernel
    qsa_mqa_decode_kernel_heads_{h}_head_dim_{d}_page_size_{p}

The pass_configs reproduce the upstream @tilelang.jit decorators exactly
(sglang srt/layers/attention/qsa/mqa.py): prefill gets fast math + no TMA
lower + no warp specialization, decode gets fast math + no TMA lower, and
the mask kernel uses tilelang defaults (no pass_configs).

Qwen4-Exp indexer geometry: index_n_heads=4, head_dim=128 → prefill
block_q = max(1, 128 // 4) = 32; decode pads heads to a multiple of 8 → 8;
compressed page size = page_size // compress_ratio, enumerated over
{8, 16, 32, 64} so any Ksana page-size config is served (Qwen4-Exp's
page_size=64, ratio=4 → 16).
"""

import itertools
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# The autotuner must be first imported, otherwise the env will not take
# effect in matmul. It lives with the mhc tilelang pipeline.
_mhc_dir = os.path.normpath(os.path.join(script_dir, "..", "..", "..", "..", "mhc"))
if _mhc_dir not in sys.path:
    sys.path.insert(0, _mhc_dir)

from autotuner import autotune  # noqa: E402

from qsa_mqa_tilelang import (  # noqa: E402
    _tilelang_qsa_mqa_decode_kernel,
    _tilelang_qsa_mqa_mask_kernel,
    _tilelang_qsa_mqa_prefill_kernel,
)

import tilelang  # noqa: E402
import torch  # noqa: E402
from tvm.target import Target  # noqa: E402

# A Target object works with both the legacy TileLang API and the newer API
# that no longer accepts command-line-style target options.
QSA_TARGET = Target({"kind": "cuda", "arch": "sm_90"})


def build_qsa_mqa_prefill(output_dir):

    def get_kernel_func(input_config, autotune_config):
        heads = input_config["heads"]
        head_dim = input_config["head_dim"]
        # Upstream wrapper rule: block_q = max(1, 128 // heads).
        block_q = max(1, 128 // heads)
        return _tilelang_qsa_mqa_prefill_kernel(
            heads=heads, head_dim=head_dim, block_q=block_q
        )

    def get_kernel_input(input_config):
        heads = input_config["heads"]
        head_dim = input_config["head_dim"]
        block_q = max(1, 128 // heads)
        # rows must be a multiple of block_q: the kernel has no row bound
        # check, upstream pads rows in the wrapper.
        rows = 8 * block_q
        keys = 1024
        # Windows are multiples of block_n (64): the kernel streams
        # [start_min, start_min + n*64) blocks, so a misaligned window would
        # read K / write Logits up to 63 rows/columns past `keys` (verbatim
        # upstream property; the C++ caller passes 64-outward-rounded
        # windows — see the contract in qsa_mqa_tilelang.py).
        starts = torch.randint(
            0, keys // 2 // 64, (rows,), device="cuda", dtype=torch.int32
        ) * 64
        ends = (
            starts
            + torch.randint(
                1, keys // 2 // 64 + 1, (rows,), device="cuda", dtype=torch.int32
            )
            * 64
        ).clamp_(max=keys)
        q = torch.randn(rows * heads, head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(keys, head_dim, device="cuda", dtype=torch.bfloat16)
        logits = torch.zeros(rows, keys, device="cuda", dtype=torch.float32)
        return (q, k, logits, starts, ends)

    def get_kernel_name(kernel_name, input_config):
        heads = input_config["heads"]
        head_dim = input_config["head_dim"]
        block_q = max(1, 128 // heads)
        return f"{kernel_name}_heads_{heads}_head_dim_{head_dim}_block_q_{block_q}"

    def get_input_configs():
        iter_params = dict(
            heads=[4, 8],
            head_dim=[128],
        )
        return [dict(zip(iter_params, values)) for values in itertools.product(*iter_params.values())]

    def get_autotune_configs():
        return []

    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }

    autotune("qsa_mqa_prefill_kernel",
             get_input_configs,
             get_autotune_configs,
             get_kernel_func,
             get_kernel_input,
             get_kernel_name,
             output_dir,
             target=QSA_TARGET,
             verbose=True,
             pass_configs=pass_configs)


def build_qsa_mqa_mask(output_dir):

    def get_kernel_func(input_config, autotune_config):
        return _tilelang_qsa_mqa_mask_kernel()

    def get_kernel_input(input_config):
        # keys must be >= block_k (4096): the mask kernel writes -inf over
        # the whole [block*block_k, (block+1)*block_k) column range with no
        # column < keys bound, so narrower buffers would be overrun (the
        # upstream wrapper has the same property and relies on the caller
        # sizing the logits buffer; see the C++ contract in
        # qsa_mqa_tilelang.py).
        rows, keys = 256, 8192
        logits = torch.randn(rows, keys, device="cuda", dtype=torch.float32)
        starts = torch.randint(0, keys // 2, (rows,), device="cuda", dtype=torch.int32)
        ends = (
            starts
            + torch.randint(1, keys // 2, (rows,), device="cuda", dtype=torch.int32)
        ).clamp_(max=keys)
        return (logits, starts, ends)

    def get_kernel_name(kernel_name, input_config):
        return kernel_name

    def get_input_configs():
        return [{}]

    def get_autotune_configs():
        return []

    # No pass_configs: the upstream mask kernel is a plain @tilelang.jit.

    autotune("qsa_mqa_mask_kernel",
             get_input_configs,
             get_autotune_configs,
             get_kernel_func,
             get_kernel_input,
             get_kernel_name,
             output_dir,
             target=QSA_TARGET,
             verbose=True)


def build_qsa_mqa_decode(output_dir):

    def get_kernel_func(input_config, autotune_config):
        return _tilelang_qsa_mqa_decode_kernel(
            heads=input_config["heads"],
            head_dim=input_config["head_dim"],
            page_size=input_config["page_size"],
        )

    def get_kernel_input(input_config):
        heads = input_config["heads"]
        head_dim = input_config["head_dim"]
        page_size = input_config["page_size"]
        batch, pages, max_pages = 32, 512, 64
        max_model_len = 4096
        q = torch.randn(batch, 1, heads, head_dim, device="cuda", dtype=torch.bfloat16)
        k_cache = torch.randn(
            pages, page_size, 1, head_dim, device="cuda", dtype=torch.bfloat16
        )
        page_table = torch.randint(
            0, pages, (batch, max_pages), device="cuda", dtype=torch.int32
        )
        # context_len must stay <= max_model_len: the kernel guards Logits
        # writes only by context_len.
        context_lens = torch.randint(
            1, min(max_pages * page_size, max_model_len) + 1,
            (batch,), device="cuda", dtype=torch.int32,
        )
        logits = torch.full(
            (batch, max_model_len), -float("inf"), device="cuda", dtype=torch.float32
        )
        # No scale argument: the divisor is baked into the cubin (see
        # _tilelang_qsa_mqa_decode_kernel) so the AOT launcher stays
        # buffer-and-extent only.
        return (q, k_cache, page_table, context_lens, logits)

    def get_kernel_name(kernel_name, input_config):
        return (
            f"{kernel_name}"
            f"_heads_{input_config['heads']}"
            f"_head_dim_{input_config['head_dim']}"
            f"_page_size_{input_config['page_size']}"
        )

    def get_input_configs():
        iter_params = dict(
            heads=[8],
            head_dim=[128],
            page_size=[8, 16, 32, 64],
        )
        return [dict(zip(iter_params, values)) for values in itertools.product(*iter_params.values())]

    def get_autotune_configs():
        return []

    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    }

    autotune("qsa_mqa_decode_kernel",
             get_input_configs,
             get_autotune_configs,
             get_kernel_func,
             get_kernel_input,
             get_kernel_name,
             output_dir,
             target=QSA_TARGET,
             verbose=True,
             pass_configs=pass_configs)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <output_dir>")
        sys.exit(1)
    output_dir = sys.argv[1]

    build_qsa_mqa_prefill(output_dir)
    build_qsa_mqa_mask(output_dir)
    build_qsa_mqa_decode(output_dir)
