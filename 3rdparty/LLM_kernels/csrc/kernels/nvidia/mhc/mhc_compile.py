# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
import argparse
import math
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# The autotuner muse be first imported, otherwise the env will not take effect in matmul.
from autotuner import autotune

from mhc_kernel import (
    _mhc_apply_pre,
    _mhc_apply_pre_with_norm,
    _mhc_head_big_fuse,
    _mhc_pre_big_fuse,
    _mhc_pre_big_fuse_with_norm,
    _mhc_reduce_sinkhorn,
)

import tilelang
import torch
from typing import Dict
from tvm.target import Target

import itertools


# A Target object works with both the legacy TileLang API and the newer API that
# no longer accepts command-line-style target options.
#
# The arch is injected by cmake (MHC_ARCH) so the same generator serves both the
# SM90 (H20) and SM120 (PRO5000) builds. Default stays sm_90 to keep the SM90
# artifacts byte-identical when the variable is absent (e.g. manual invocation).
_MHC_ARCH = os.environ.get("MHC_ARCH", "").strip() or "sm_90"
MHC_TARGET = Target({"kind": "cuda", "arch": _MHC_ARCH})
# Keep the SM90 pass dictionary and its TileLang API requirements unchanged.
# Only SM120 needs the SIMT TMA-lowering workaround; avoid even resolving the
# new key on SM90, where the installed TileLang may not provide it.
MHC_ARCH_PASS_CONFIGS = {}
if _MHC_ARCH in ("sm_120", "sm_120a"):
    MHC_ARCH_PASS_CONFIGS[tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER] = True


def build_mhc_pre_big_fuse(output_dir):

    def get_kernel_func(input_config, autotune_config):
        hidden_size = input_config['hidden_size']
        rms_eps = input_config['rms_eps']
        mhc_pre_eps = input_config['mhc_pre_eps']
        mhc_sinkhorn_eps = input_config['mhc_sinkhorn_eps']
        mhc_post_mult_value = input_config['mhc_post_mult_value']
        sinkhorn_repeat = input_config['sinkhorn_repeat']
        n_splits = input_config['n_splits']
        mhc_mult = input_config['mhc_mult']

        return _mhc_pre_big_fuse(hidden_size, rms_eps, mhc_pre_eps, mhc_sinkhorn_eps, mhc_post_mult_value,
                                 sinkhorn_repeat, n_splits, mhc_mult)

    def get_kernel_input(input_config):
        hidden_size = input_config['hidden_size']
        rms_eps = input_config['rms_eps']
        mhc_pre_eps = input_config['mhc_pre_eps']
        mhc_sinkhorn_eps = input_config['mhc_sinkhorn_eps']
        mhc_post_mult_value = input_config['mhc_post_mult_value']
        sinkhorn_repeat = input_config['sinkhorn_repeat']
        n_splits = input_config['n_splits']
        mhc_mult = input_config['mhc_mult']

        n = 128
        mhc_mult3 = (2 + mhc_mult) * mhc_mult

        gemm_out_mul = torch.randn(n_splits, n, mhc_mult3, device="cuda", dtype=torch.float32)
        gemm_out_sqrsum = torch.randn(n_splits, n, device="cuda", dtype=torch.float32)
        mhc_scale = torch.randn(3, device="cuda", dtype=torch.float32)
        mhc_base = torch.randn(mhc_mult3, device="cuda", dtype=torch.float32)
        residual = torch.randn(n, mhc_mult, hidden_size, device="cuda", dtype=torch.bfloat16)
        post_mix = torch.randn(n, mhc_mult, device="cuda", dtype=torch.float32)
        comb_mix = torch.randn(n, mhc_mult * mhc_mult, device="cuda", dtype=torch.float32)
        layer_input = torch.randn(n, hidden_size, device="cuda", dtype=torch.bfloat16)

        return (gemm_out_mul, gemm_out_sqrsum, mhc_scale, mhc_base, residual, post_mix, comb_mix,
                layer_input)

    def get_kernel_name(kernel_name: str, input_config: Dict):
        return (
            f"{kernel_name}"
            f"_hidden_size_{input_config['hidden_size']}"
            f"_rms_eps_{input_config['rms_eps']:g}"
            f"_mhc_pre_eps_{input_config['mhc_pre_eps']:g}"
            f"_mhc_sinkhorn_eps_{input_config['mhc_sinkhorn_eps']:g}"
            f"_mhc_post_mult_value_{input_config['mhc_post_mult_value']:g}"
            f"_sinkhorn_repeat_{input_config['sinkhorn_repeat']}"
            f"_n_splits_{input_config['n_splits']}"
            f"_mhc_mult_{input_config['mhc_mult']}"
        )

    def get_input_configs():
        iter_params = dict(
            hidden_size=[4096, 5120, 7168],
            rms_eps=[1e-06, 1e-05],
            mhc_pre_eps=[1e-06],
            mhc_sinkhorn_eps=[1e-06],
            mhc_post_mult_value=[2.0],
            sinkhorn_repeat=[20],
            n_splits=[1,2,16,32,64],
            mhc_mult=[4],
        )
        return [dict(zip(iter_params, values)) for values in itertools.product(*iter_params.values())]

    def get_autotune_configs():
        return []

    pass_configs= {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
        tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
        **MHC_ARCH_PASS_CONFIGS,
    }

    autotune("mhc_pre_big_fuse_kernel",
             get_input_configs,
             get_autotune_configs,
             get_kernel_func,
             get_kernel_input,
             get_kernel_name,
             output_dir,
             target=MHC_TARGET,
             verbose=True,
             pass_configs=pass_configs)


def build_mhc_pre_big_fuse_with_norm(output_dir):

    def get_kernel_func(input_config, autotune_config):
        hidden_size = input_config['hidden_size']
        rms_eps = input_config['rms_eps']
        mhc_pre_eps = input_config['mhc_pre_eps']
        mhc_sinkhorn_eps = input_config['mhc_sinkhorn_eps']
        mhc_post_mult_value = input_config['mhc_post_mult_value']
        sinkhorn_repeat = input_config['sinkhorn_repeat']
        n_splits = input_config['n_splits']
        mhc_mult = input_config['mhc_mult']

        return _mhc_pre_big_fuse_with_norm(hidden_size, rms_eps, mhc_pre_eps, mhc_sinkhorn_eps,
                                           mhc_post_mult_value, sinkhorn_repeat,
                                           n_splits, mhc_mult)

    def get_kernel_input(input_config):
        hidden_size = input_config['hidden_size']
        rms_eps = input_config['rms_eps']
        mhc_pre_eps = input_config['mhc_pre_eps']
        mhc_sinkhorn_eps = input_config['mhc_sinkhorn_eps']
        mhc_post_mult_value = input_config['mhc_post_mult_value']
        sinkhorn_repeat = input_config['sinkhorn_repeat']
        n_splits = input_config['n_splits']
        mhc_mult = input_config['mhc_mult']

        n = 128
        mhc_mult3 = (2 + mhc_mult) * mhc_mult

        gemm_out_mul = torch.randn(n_splits, n, mhc_mult3, device="cuda", dtype=torch.float32)
        gemm_out_sqrsum = torch.randn(n_splits, n, device="cuda", dtype=torch.float32)
        mhc_scale = torch.randn(3, device="cuda", dtype=torch.float32)
        mhc_base = torch.randn(mhc_mult3, device="cuda", dtype=torch.float32)
        residual = torch.randn(n, mhc_mult, hidden_size, device="cuda", dtype=torch.bfloat16)
        norm_weight = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
        post_mix = torch.randn(n, mhc_mult, device="cuda", dtype=torch.float32)
        comb_mix = torch.randn(n, mhc_mult * mhc_mult, device="cuda", dtype=torch.float32)
        layer_input = torch.randn(n, hidden_size, device="cuda", dtype=torch.bfloat16)

        return (gemm_out_mul, gemm_out_sqrsum, mhc_scale, mhc_base, residual, norm_weight,
                post_mix, comb_mix, layer_input)

    def get_kernel_name(kernel_name: str, input_config: Dict):
        return (
            f"{kernel_name}"
            f"_hidden_size_{input_config['hidden_size']}"
            f"_rms_eps_{input_config['rms_eps']:g}"
            f"_mhc_pre_eps_{input_config['mhc_pre_eps']:g}"
            f"_mhc_sinkhorn_eps_{input_config['mhc_sinkhorn_eps']:g}"
            f"_mhc_post_mult_value_{input_config['mhc_post_mult_value']:g}"
            f"_sinkhorn_repeat_{input_config['sinkhorn_repeat']}"
            f"_n_splits_{input_config['n_splits']}"
            f"_mhc_mult_{input_config['mhc_mult']}"
        )

    def get_input_configs():
        iter_params = dict(
            hidden_size=[4096, 5120, 7168],
            rms_eps=[1e-06, 1e-05],
            mhc_pre_eps=[1e-06],
            mhc_sinkhorn_eps=[1e-06],
            mhc_post_mult_value=[2.0],
            sinkhorn_repeat=[20],
            n_splits=[1,2,16,32,64],
            mhc_mult=[4],
        )
        return [dict(zip(iter_params, values)) for values in itertools.product(*iter_params.values())]

    def get_autotune_configs():
        return []

    pass_configs= {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
        tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
        **MHC_ARCH_PASS_CONFIGS,
    }

    autotune("mhc_pre_big_fuse_with_norm_kernel",
             get_input_configs,
             get_autotune_configs,
             get_kernel_func,
             get_kernel_input,
             get_kernel_name,
             output_dir,
             target=MHC_TARGET,
             verbose=True,
             pass_configs=pass_configs)


def build_mhc_head_big_fuse(output_dir):

    def get_kernel_func(input_config, autotune_config):
        hidden_size = input_config['hidden_size']
        rms_eps = input_config['rms_eps']
        mhc_pre_eps = input_config['mhc_pre_eps']
        n_splits = input_config['n_splits']
        mhc_mult = input_config['mhc_mult']

        return _mhc_head_big_fuse(hidden_size, rms_eps, mhc_pre_eps,
                                           n_splits, mhc_mult)

    def get_kernel_input(input_config):
        hidden_size = input_config['hidden_size']
        rms_eps = input_config['rms_eps']
        mhc_pre_eps = input_config['mhc_pre_eps']
        n_splits = input_config['n_splits']
        mhc_mult = input_config['mhc_mult']

        n = 128

        gemm_out_mul = torch.randn(n_splits, n, 2 * mhc_mult, device="cuda", dtype=torch.float32)
        gemm_out_sqrsum = torch.randn(n_splits, n, device="cuda", dtype=torch.float32)
        mhc_scale = torch.randn(1, device="cuda", dtype=torch.float32)
        mhc_base = torch.randn(mhc_mult, device="cuda", dtype=torch.float32)
        residual = torch.randn(n, mhc_mult, hidden_size, device="cuda", dtype=torch.bfloat16)
        layer_input = torch.randn(n, hidden_size, device="cuda", dtype=torch.bfloat16)

        return (gemm_out_mul, gemm_out_sqrsum, mhc_scale, mhc_base, residual,
                layer_input)

    def get_kernel_name(kernel_name: str, input_config: Dict):
        return (
            f"{kernel_name}"
            f"_hidden_size_{input_config['hidden_size']}"
            f"_rms_eps_{input_config['rms_eps']:g}"
            f"_mhc_pre_eps_{input_config['mhc_pre_eps']:g}"
            f"_n_splits_{input_config['n_splits']}"
            f"_mhc_mult_{input_config['mhc_mult']}"
        )

    def get_input_configs():
        iter_params = dict(
            hidden_size=[4096, 5120, 7168],
            rms_eps=[1e-06, 1e-05],
            mhc_pre_eps=[1e-06],
            n_splits=[1,2,16,32,64],
            mhc_mult=[4],
        )
        return [dict(zip(iter_params, values)) for values in itertools.product(*iter_params.values())]

    def get_autotune_configs():
        return []

    pass_configs= {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
        tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
        **MHC_ARCH_PASS_CONFIGS,
    }

    autotune("mhc_head_big_fuse_kernel",
             get_input_configs,
             get_autotune_configs,
             get_kernel_func,
             get_kernel_input,
             get_kernel_name,
             output_dir,
             target=MHC_TARGET,
             verbose=True,
             pass_configs=pass_configs)


def build_mhc_reduce_sinkhorn(output_dir):

    def get_kernel_func(input_config, autotune_config):
        hidden_size = input_config['hidden_size']
        rms_eps = input_config['rms_eps']
        mhc_pre_eps = input_config['mhc_pre_eps']
        mhc_sinkhorn_eps = input_config['mhc_sinkhorn_eps']
        mhc_post_mult_value = input_config['mhc_post_mult_value']
        sinkhorn_repeat = input_config['sinkhorn_repeat']
        n_splits = input_config['n_splits']
        mhc_mult = input_config['mhc_mult']

        return _mhc_reduce_sinkhorn(hidden_size, rms_eps, mhc_pre_eps, mhc_sinkhorn_eps,
                                    mhc_post_mult_value, sinkhorn_repeat, n_splits, mhc_mult)

    def get_kernel_input(input_config):
        hidden_size = input_config['hidden_size']
        mhc_pre_eps = input_config['mhc_pre_eps']
        mhc_sinkhorn_eps = input_config['mhc_sinkhorn_eps']
        mhc_post_mult_value = input_config['mhc_post_mult_value']
        sinkhorn_repeat = input_config['sinkhorn_repeat']
        n_splits = input_config['n_splits']
        mhc_mult = input_config['mhc_mult']

        n = 128
        mhc_mult3 = (2 + mhc_mult) * mhc_mult

        gemm_out_mul = torch.randn(n_splits, n, mhc_mult3, device="cuda", dtype=torch.float32)
        gemm_out_sqrsum = torch.randn(n_splits, n, device="cuda", dtype=torch.float32)
        mhc_scale = torch.randn(3, device="cuda", dtype=torch.float32)
        mhc_base = torch.randn(mhc_mult3, device="cuda", dtype=torch.float32)
        pre_mix = torch.randn(n, mhc_mult, device="cuda", dtype=torch.float32)
        post_mix = torch.randn(n, mhc_mult, device="cuda", dtype=torch.float32)
        comb_mix = torch.randn(n, mhc_mult * mhc_mult, device="cuda", dtype=torch.float32)

        return (gemm_out_mul, gemm_out_sqrsum, mhc_scale, mhc_base, pre_mix, post_mix,
                comb_mix)

    def get_kernel_name(kernel_name: str, input_config: Dict):
        return (
            f"{kernel_name}"
            f"_hidden_size_{input_config['hidden_size']}"
            f"_rms_eps_{input_config['rms_eps']:g}"
            f"_mhc_pre_eps_{input_config['mhc_pre_eps']:g}"
            f"_mhc_sinkhorn_eps_{input_config['mhc_sinkhorn_eps']:g}"
            f"_mhc_post_mult_value_{input_config['mhc_post_mult_value']:g}"
            f"_sinkhorn_repeat_{input_config['sinkhorn_repeat']}"
            f"_n_splits_{input_config['n_splits']}"
            f"_mhc_mult_{input_config['mhc_mult']}"
        )

    def get_input_configs():
        iter_params = dict(
            hidden_size=[4096, 5120, 7168],
            rms_eps=[1e-06, 1e-20],
            mhc_pre_eps=[1e-06],
            mhc_sinkhorn_eps=[1e-06],
            mhc_post_mult_value=[2.0],
            sinkhorn_repeat=[20],
            n_splits=[1,2,16,32,64],
            mhc_mult=[4],
        )
        return [dict(zip(iter_params, values)) for values in itertools.product(*iter_params.values())]

    def get_autotune_configs():
        return []

    pass_configs= {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
        tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
        **MHC_ARCH_PASS_CONFIGS,
    }

    autotune("mhc_reduce_sinkhorn_kernel",
             get_input_configs,
             get_autotune_configs,
             get_kernel_func,
             get_kernel_input,
             get_kernel_name,
             output_dir,
             target=MHC_TARGET,
             verbose=True,
             pass_configs=pass_configs)


def build_mhc_apply_pre(output_dir):

    def get_kernel_func(input_config, autotune_config):
        hidden_size = input_config['hidden_size']
        mhc_mult = input_config['mhc_mult']

        return _mhc_apply_pre(hidden_size, mhc_mult)

    def get_kernel_input(input_config):
        hidden_size = input_config['hidden_size']
        mhc_mult = input_config['mhc_mult']

        n = 128

        pre_mix = torch.randn(n, mhc_mult, device="cuda", dtype=torch.float32)
        residual = torch.randn(n, mhc_mult, hidden_size, device="cuda", dtype=torch.bfloat16)
        layer_input = torch.randn(n, hidden_size, device="cuda", dtype=torch.bfloat16)

        return (pre_mix, residual, layer_input)

    def get_kernel_name(kernel_name: str, input_config: Dict):
        return (
            f"{kernel_name}"
            f"_hidden_size_{input_config['hidden_size']}"
            f"_mhc_mult_{input_config['mhc_mult']}"
        )

    def get_input_configs():
        iter_params = dict(
            hidden_size=[4096, 5120, 7168],
            mhc_mult=[4],
        )
        return [dict(zip(iter_params, values)) for values in itertools.product(*iter_params.values())]

    def get_autotune_configs():
        return []

    pass_configs= {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
        tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
        **MHC_ARCH_PASS_CONFIGS,
    }

    autotune("mhc_apply_pre_kernel",
             get_input_configs,
             get_autotune_configs,
             get_kernel_func,
             get_kernel_input,
             get_kernel_name,
             output_dir,
             target=MHC_TARGET,
             verbose=True,
             pass_configs=pass_configs)


def build_mhc_apply_pre_with_norm(output_dir):

    def get_kernel_func(input_config, autotune_config):
        hidden_size = input_config['hidden_size']
        norm_eps = input_config['norm_eps']
        mhc_mult = input_config['mhc_mult']

        return _mhc_apply_pre_with_norm(hidden_size, norm_eps, mhc_mult)

    def get_kernel_input(input_config):
        hidden_size = input_config['hidden_size']
        mhc_mult = input_config['mhc_mult']

        n = 128

        pre_mix = torch.randn(n, mhc_mult, device="cuda", dtype=torch.float32)
        residual = torch.randn(n, mhc_mult, hidden_size, device="cuda", dtype=torch.bfloat16)
        norm_weight = torch.randn(hidden_size, device="cuda", dtype=torch.bfloat16)
        layer_input = torch.randn(n, hidden_size, device="cuda", dtype=torch.bfloat16)

        return (pre_mix, residual, norm_weight, layer_input)

    def get_kernel_name(kernel_name: str, input_config: Dict):
        return (
            f"{kernel_name}"
            f"_hidden_size_{input_config['hidden_size']}"
            f"_norm_eps_{input_config['norm_eps']:g}"
            f"_mhc_mult_{input_config['mhc_mult']}"
        )

    def get_input_configs():
        iter_params = dict(
            hidden_size=[4096, 5120, 7168],
            norm_eps=[1e-06, 1e-20],
            mhc_mult=[4],
        )
        return [dict(zip(iter_params, values)) for values in itertools.product(*iter_params.values())]

    def get_autotune_configs():
        return []

    pass_configs= {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
        tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
        **MHC_ARCH_PASS_CONFIGS,
    }

    autotune("mhc_apply_pre_with_norm_kernel",
             get_input_configs,
             get_autotune_configs,
             get_kernel_func,
             get_kernel_input,
             get_kernel_name,
             output_dir,
             target=MHC_TARGET,
             verbose=True,
             pass_configs=pass_configs)


if __name__ == "__main__":
    builders = {
        "pre_big_fuse": build_mhc_pre_big_fuse,
        "pre_big_fuse_with_norm": build_mhc_pre_big_fuse_with_norm,
        "head_big_fuse": build_mhc_head_big_fuse,
        "reduce_sinkhorn": build_mhc_reduce_sinkhorn,
        "apply_pre": build_mhc_apply_pre,
        "apply_pre_with_norm": build_mhc_apply_pre_with_norm,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir")
    parser.add_argument("--operator", choices=builders)
    args = parser.parse_args()
    selected = [builders[args.operator]] if args.operator else builders.values()
    for build in selected:
        build(args.output_dir)
