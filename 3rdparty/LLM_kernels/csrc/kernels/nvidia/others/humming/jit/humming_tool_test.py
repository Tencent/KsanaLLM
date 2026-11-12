#!/usr/bin/env python3
# Copyright 2026 Tencent Inc. All rights reserved.
#
# Tests for humming_tool.py generate / generate-batch subcommands.
# Run: python3 humming_tool_test.py

import json
import os
import subprocess
import sys
import tempfile

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "humming_tool.py")

VALID = {
    "size_n": 1024, "size_k": 4096, "num_experts": 256,
    "compute_dtype": 1, "gemm_type": 1,
    # humming 0.1.13 check_shape: WGMMA requires block_n/warp_n (n_warps) to be
    # a multiple of 4; warp_shape_n=64 with block_n=128 gives n_warps=2 →
    # rejected.  warp_shape_n=32 (n_warps=4) is the 0.1.13-valid shape.
    # humming 0.1.13 check_config: indexed GEMM (gemm_type=1) forbids TMA input
    # loads and TMA output stores (use_tma_a/use_tma_c); TMA B/BS stay on.
    "block_shape": [64, 128, 64], "warp_shape": [64, 32, 64],
    "use_stream_k": True, "num_stages": 3, "num_ctas_per_sm": 1,
    "use_tma_a": False, "use_tma_b": True, "use_tma_c": False, "use_tma_bs": True,
    "use_mbarrier": True, "use_warp_spec": False, "use_f16_accum": False,
}


def test_generate_single_still_works():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "k.cu")
        proc = subprocess.run(
            ["python3", TOOL, "generate",
             "--size_n", "1024", "--size_k", "4096", "--num_experts", "256",
             "--compute_dtype", "1", "--gemm_type", "1",
             "--block_m", "64", "--block_n", "128", "--block_k", "64",
             "--warp_shape_m", "64", "--warp_shape_n", "32", "--warp_shape_k", "64",
             "--use_stream_k", "1", "--num_stages", "3", "--num_ctas_per_sm", "1",
             "--use_tma_a", "0", "--use_tma_b", "1", "--use_tma_c", "0", "--use_tma_bs", "1",
             "--use_mbarrier", "1", "--use_warp_spec", "0", "--use_f16_accum", "0",
             "--output", out],
            capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stderr
        src = open(out).read()
        assert "humming" in src and "__humming_kernel_ptr" in src
    print("generate (single) PASSED")


def test_generate_batch():
    with tempfile.TemporaryDirectory() as tmp:
        ok_out = os.path.join(tmp, "ok.cu")
        bad_out = os.path.join(tmp, "bad.cu")
        # 预置陈旧文件,验证原子替换语义(不出现半写状态)
        with open(ok_out, "w") as f:
            f.write("stale")
        manifest = os.path.join(tmp, "manifest.json")
        # 坏 config: 缺 num_stages 键 → 渲染抛 KeyError → 记入 failed,不影响其它 config
        bad_entry = {k: v for k, v in VALID.items() if k != "num_stages"}
        with open(manifest, "w") as f:
            json.dump({"kernels": [dict(VALID, output=ok_out),
                                   dict(bad_entry, output=bad_out)]}, f)

        proc = subprocess.run(["python3", TOOL, "generate-batch", "--manifest", manifest],
                              capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout)  # stdout 必须是纯 JSON
        assert ok_out in summary["generated"], summary
        assert any(e["output"] == bad_out for e in summary["failed"]), summary
        src = open(ok_out).read()
        assert "stale" not in src and "__humming_kernel_ptr" in src
        # tmp 文件带 pid 后缀(子进程 pid 与本进程不同),用前缀匹配断言无残留
        assert not [f for f in os.listdir(tmp) if f.startswith("ok.cu.tmp")]
    print("generate-batch PASSED")


def test_sm120_fp8_candidates():
    import importlib.util
    spec = importlib.util.spec_from_file_location("humming_tool", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    tool._SM_VERSION = 120
    tool._monkey_patch_kernel_runtime()
    for n, k in ((4608, 5120), (5120, 2304)):
        proc = subprocess.run([sys.executable, TOOL, "query-configs", "--size_n", str(n),
                               "--size_k", str(k), "--num_experts", "48", "--compute_dtype", "1",
                               "--sm_version", "120"], capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert 'extend_configs' in data, proc.stderr
        configs = data['heuristic_configs'] + data['extend_configs']
        assert any(c['block_m'] == 112 and c['warp_shape'] == [112, 32, 128]
                   and not c['use_stream_k'] for c in configs)
        assert any(c['block_n'] == 512 and c['warp_shape'] == [64, 64, 64]
                   and not c['use_stream_k'] for c in configs)
        assert any(c['use_stream_k'] for c in configs)
        assert not any(c['block_m'] == 16 and c['block_k'] == 256 for c in data['extend_configs'])
        assert all(tool._validate_config(c, n, k, 48, 1, 1) for c in data['extend_configs'])
    print("SM120 FP8 candidates PASSED")

def test_sm120_source_identity():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("humming_identity_test", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    version = tool._HUMMING_PIP_VERSION
    original = os.environ.get('HUMMING_INCLUDE_DIR')
    try:
        with tempfile.TemporaryDirectory() as tmp:
            include = Path(tmp)
            header = include / 'humming/kernel/humming.cuh'
            header.parent.mkdir(parents=True)
            header.write_text('first header')
            os.environ['HUMMING_INCLUDE_DIR'] = tmp
            tool._sm120_cache_identity.cache_clear()
            first = tool._sm120_cache_identity()
            header.write_text('changed header')
            tool._sm120_cache_identity.cache_clear()
            assert first != tool._sm120_cache_identity()
            tool._HUMMING_PIP_VERSION = 'unknown'
            tool._sm120_cache_identity.cache_clear()
            try:
                tool._sm120_cache_identity()
                raise AssertionError('Unknown package version must not reuse a persistent cache')
            except RuntimeError:
                pass
    finally:
        tool._HUMMING_PIP_VERSION = version
        tool._sm120_cache_identity.cache_clear()
        if original is None:
            os.environ.pop('HUMMING_INCLUDE_DIR', None)
        else:
            os.environ['HUMMING_INCLUDE_DIR'] = original
    print('SM120 source identity PASSED')


if __name__ == "__main__":
    test_generate_batch()
    test_generate_single_still_works()
    test_sm120_fp8_candidates()
    test_sm120_source_identity()
