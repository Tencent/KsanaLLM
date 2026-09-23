#!/usr/bin/env python3
# Copyright 2026 Tencent Inc. All rights reserved.
#
# Unified humming CLI tool for KsanaLLM JIT compilation.
#
# Subcommands:
#   generate       Generate a humming GEMM kernel .cu source file
#   generate-batch Render multiple kernel .cu files in ONE python process
#   query-configs  Query humming heuristic for recommended kernel configurations
#
# Usage:
#   python3 humming_tool.py generate --size_n 7168 --size_k 2048 ...
#   python3 humming_tool.py generate-batch --manifest manifest.json
#   python3 humming_tool.py query-configs --size_n 4096 --size_k 4096 ...

import argparse
import json
import os
import sys
import types
from typing import Any, Dict, Tuple

# ════════════════════════════════════════════════════════════════════════════════
# Pre-import: block humming.ops from loading.
#
# humming/__init__.py unconditionally does ``import humming.ops``, which:
#   1. Registers 9 torch custom ops (register_op x 9 ~ expensive)
#   2. Calls build_humming_launcher_in_bg() → spawns subprocess to JIT-compile
#      the torch C++ launcher extension (~6s even in background)
#
# We only need humming.tune / humming.layer / humming.kernel / humming.config.
# None of them require humming.ops.  Block it by pre-populating sys.modules
# with a stub so that ``import humming.ops`` inside humming/__init__.py becomes
# a no-op.
# ════════════════════════════════════════════════════════════════════════════════

os.environ.setdefault("HUMMING_DISABLE_PARALLEL_BUILD", "1")

_stub = types.ModuleType("humming.ops")
_stub.__path__ = []  # make it look like a package
_stub.__all__ = []
sys.modules["humming.ops"] = _stub
sys.modules["humming.ops.utils"] = types.ModuleType("humming.ops.utils")
sys.modules["humming.ops.input"] = types.ModuleType("humming.ops.input")
sys.modules["humming.ops.moe"] = types.ModuleType("humming.ops.moe")
sys.modules["humming.ops.weight"] = types.ModuleType("humming.ops.weight")
sys.modules["humming.ops.bench"] = types.ModuleType("humming.ops.bench")
sys.modules["humming.ops.hadamard"] = types.ModuleType("humming.ops.hadamard")

# ════════════════════════════════════════════════════════════════════════════════
# Shared humming imports and helpers
# ════════════════════════════════════════════════════════════════════════════════

# Lazy imports — only import when a subcommand actually needs them.
_humming_imports = None


def _import_humming():
    """Import humming package. Cached after first call."""
    global _humming_imports
    if _humming_imports is not None:
        return _humming_imports

    try:
        import humming
        from humming.kernel.humming import HummingKernel, KernelRuntime
        from humming.config.enum import GemmType, MmaType, WeightScaleType
        from humming import dtypes
        from humming.tune import get_heuristics_class
        from humming.layer import HummingLayerMeta
    except ImportError as e:
        print(f"ERROR: Failed to import humming package: {e}", file=sys.stderr)
        print("Please ensure the humming package is installed.", file=sys.stderr)
        sys.exit(1)

    _humming_imports = {
        "HummingKernel": HummingKernel,
        "KernelRuntime": KernelRuntime,
        "GemmType": GemmType,
        "MmaType": MmaType,
        "WeightScaleType": WeightScaleType,
        "dtypes": dtypes,
        "get_heuristics_class": get_heuristics_class,
        "HummingLayerMeta": HummingLayerMeta,
        # humming 0.1.13 __init__.py guarantees __version__ always exists
        # (_version.py → importlib.metadata → "0.0.0+unknown"); the "unknown"
        # default here is unreachable, but kept defensive.
        "humming_version": getattr(humming, "__version__", "unknown"),
    }
    return _humming_imports


def _get_dtype_config(compute_dtype: int) -> Tuple[Any, bool, Any]:
    """Map compute_dtype (0=BF16, 1=FP8) to (a_dtype, use_fused_e8m0_scale, weight_scale_type).

    FP8 uses WeightScaleType.GROUP + use_fused_e8m0_scale=True: humming 0.1.13
    auto-derives weight_scale_2_type=TENSOR from use_fused_e8m0_scale (the
    0.1.5 GROUP_TENSOR enum was removed), which is the exact same semantics —
    group E8M0 scale + per-expert (tensor) secondary FP32 scale.
    """
    m = _import_humming()
    if compute_dtype == 1:
        return (
            m["dtypes"].float8e4m3,
            True,
            m["WeightScaleType"].GROUP,
        )
    else:
        return (
            m["dtypes"].bfloat16,
            False,
            m["WeightScaleType"].GROUP,
        )


def _build_layer_meta(args, a_dtype, use_fused_e8m0_scale, weight_scale_type):
    """Build a HummingLayerMeta from CLI args."""
    m = _import_humming()
    return m["HummingLayerMeta"](
        shape_n=args.size_n,
        shape_k=args.size_k,
        num_experts=args.num_experts,
        b_dtype=m["dtypes"].float4e2m1,
        a_dtype=a_dtype,
        c_dtype=m["dtypes"].bfloat16,
        bs_dtype=m["dtypes"].float8e8m0,
        weight_scale_group_size=32,
        weight_scale_type=weight_scale_type,
        has_zero_point=False,
        has_bias=False,
        mma_type=m["MmaType"].WGMMA,
        use_fused_e8m0_scale=use_fused_e8m0_scale,
    )


def _monkey_patch_kernel_runtime():
    """Monkey-patch to avoid CUDA dependency during source generation.
    We only need the rendered source code; compilation happens later in C++.
    """
    m = _import_humming()
    m["KernelRuntime"].prepare = lambda self: None
    m["KernelRuntime"].init_sm_version = lambda self: (
        setattr(self, "sm_version", 90) or setattr(self, "sm_version_str", "90a")
    )
    # humming 0.1.13: KernelRuntime.__new__ calls cuCtxGetCurrent (via
    # current_context) for the instance-cache key, which asserts
    # CUDA_ERROR_NOT_INITIALIZED when the driver was never initialized in this
    # process.  The `generate` subcommand constructs HummingKernel without any
    # prior torch.cuda call, so patch it to return 0 — source rendering needs
    # no CUDA context.  (query-configs incidentally initializes CUDA earlier
    # via get_heuristics_class -> torch.cuda.get_device_capability.)
    m["KernelRuntime"].current_context = staticmethod(lambda: 0)


# ════════════════════════════════════════════════════════════════════════════════
# Subcommand: generate
# ════════════════════════════════════════════════════════════════════════════════

def _add_generate_args(subparsers):
    p = subparsers.add_parser("generate", help="Generate a humming GEMM kernel .cu source file")
    # Problem shape
    p.add_argument("--size_n", type=int, required=True, help="GEMM N dimension")
    p.add_argument("--size_k", type=int, required=True, help="GEMM K dimension")
    p.add_argument("--num_experts", type=int, required=True, help="Number of experts")
    p.add_argument("--compute_dtype", type=int, required=True, choices=[0, 1],
                   help="0=BF16, 1=FP8")
    p.add_argument("--gemm_type", type=int, required=True, choices=[1, 2],
                   help="1=INDEXED, 2=GROUPED_CONTIGUOUS")
    # Block shape
    p.add_argument("--block_m", type=int, required=True, help="Block M")
    p.add_argument("--block_n", type=int, required=True, help="Block N")
    p.add_argument("--block_k", type=int, required=True, help="Block K")
    # Warp shape
    p.add_argument("--warp_shape_m", type=int, required=True, help="Warp shape M")
    p.add_argument("--warp_shape_n", type=int, required=True, help="Warp shape N")
    p.add_argument("--warp_shape_k", type=int, required=True, help="Warp shape K")
    # Scheduling
    p.add_argument("--use_stream_k", type=int, required=True, choices=[0, 1], help="Use stream-K")
    p.add_argument("--num_stages", type=int, required=True, help="Number of pipeline stages")
    p.add_argument("--num_ctas_per_sm", type=int, required=True, help="CTAs per SM")
    # TMA
    p.add_argument("--use_tma_a", type=int, required=True, choices=[0, 1])
    p.add_argument("--use_tma_b", type=int, required=True, choices=[0, 1])
    p.add_argument("--use_tma_c", type=int, required=True, choices=[0, 1])
    p.add_argument("--use_tma_bs", type=int, required=True, choices=[0, 1])
    # Other flags
    p.add_argument("--use_mbarrier", type=int, required=True, choices=[0, 1])
    p.add_argument("--use_warp_spec", type=int, required=True, choices=[0, 1])
    p.add_argument("--use_f16_accum", type=int, required=True, choices=[0, 1])
    # Output
    p.add_argument("--output", type=str, required=True, help="Output .cu file path")
    p.add_argument("--meta_output", type=str, default=None, help="Output kernel metadata JSON path")
    return p


def _render_kernel(params: Dict) -> Tuple[str, str]:
    """Render the final .cu source for one kernel config dict (batch/shared path).

    Keys: size_n/size_k/num_experts/compute_dtype/gemm_type/block_shape(list of 3)/
    warp_shape(list of 3)/use_stream_k/num_stages/num_ctas_per_sm/use_tma_a/
    use_tma_b/use_tma_c/use_tma_bs/use_mbarrier/use_warp_spec/use_f16_accum.
    Returns (cuda_source, kernel_expr).
    """
    m = _import_humming()
    _monkey_patch_kernel_runtime()

    a_dtype, use_fused_e8m0_scale, weight_scale_type = _get_dtype_config(params["compute_dtype"])
    gemm_type = {1: m["GemmType"].INDEXED, 2: m["GemmType"].GROUPED_CONTIGUOUS}[params["gemm_type"]]
    use_tma = bool(params["use_tma_a"] or params["use_tma_b"] or params["use_tma_c"] or params["use_tma_bs"])

    kernel = m["HummingKernel"](
        shape_n=params["size_n"], shape_k=params["size_k"], num_experts=params["num_experts"],
        b_dtype=m["dtypes"].float4e2m1, a_dtype=a_dtype,
        c_dtype=m["dtypes"].bfloat16, bs_dtype=m["dtypes"].float8e8m0,
        weight_scale_group_size=32, weight_scale_type=weight_scale_type,
        has_zero_point=False, has_bias=False,
        mma_type=m["MmaType"].WGMMA, use_fused_e8m0_scale=use_fused_e8m0_scale,
        gemm_type=gemm_type,
        block_shape=tuple(params["block_shape"]), warp_shape=tuple(params["warp_shape"]),
        use_stream_k=params["use_stream_k"], num_stages=params["num_stages"],
        num_ctas_per_sm=params["num_ctas_per_sm"], use_f16_accum=params["use_f16_accum"],
        use_tma=use_tma, use_tma_a=params["use_tma_a"], use_tma_b=params["use_tma_b"],
        use_tma_c=params["use_tma_c"], use_tma_bs=params["use_tma_bs"],
        use_mbarrier=params["use_mbarrier"], use_warp_spec=params["use_warp_spec"],
    )

    source = kernel.code
    # Append template instantiation to force the kernel symbol into the .cubin
    # (cubin ELF symbol extraction depends on it).
    source += (
        "\n// Force template instantiation for symbol extraction\n"
        f"auto __humming_kernel_ptr = reinterpret_cast<void*>(&{kernel.kernel_expr});\n"
    )
    return source, kernel.kernel_expr


def _cmd_generate(args):
    params = {
        "size_n": args.size_n, "size_k": args.size_k, "num_experts": args.num_experts,
        "compute_dtype": args.compute_dtype, "gemm_type": args.gemm_type,
        "block_shape": [args.block_m, args.block_n, args.block_k],
        "warp_shape": [args.warp_shape_m, args.warp_shape_n, args.warp_shape_k],
        "use_stream_k": bool(args.use_stream_k), "num_stages": args.num_stages,
        "num_ctas_per_sm": args.num_ctas_per_sm,
        "use_tma_a": bool(args.use_tma_a), "use_tma_b": bool(args.use_tma_b),
        "use_tma_c": bool(args.use_tma_c), "use_tma_bs": bool(args.use_tma_bs),
        "use_mbarrier": bool(args.use_mbarrier), "use_warp_spec": bool(args.use_warp_spec),
        "use_f16_accum": bool(args.use_f16_accum),
    }
    cuda_source, kernel_expr = _render_kernel(params)

    with open(args.output, "w") as f:
        f.write(cuda_source)
    print(f"Generated kernel source: {args.output}", file=sys.stderr)

    if args.meta_output:
        metadata = {
            "size_n": args.size_n,
            "size_k": args.size_k,
            "num_experts": args.num_experts,
            "block_m": args.block_m,
            "gemm_type": args.gemm_type,
            "compute_dtype": args.compute_dtype,
            "block_shape": params["block_shape"],
            "warp_shape": params["warp_shape"],
            "num_stages": args.num_stages,
            "num_ctas_per_sm": args.num_ctas_per_sm,
            "use_stream_k": bool(args.use_stream_k),
            "use_f16_accum": bool(args.use_f16_accum),
            "kernel_expr": kernel_expr,
        }
        with open(args.meta_output, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"Generated kernel metadata: {args.meta_output}", file=sys.stderr)


# ════════════════════════════════════════════════════════════════════════════════
# Subcommand: query-configs
# ════════════════════════════════════════════════════════════════════════════════

def _add_query_configs_args(subparsers):
    p = subparsers.add_parser("query-configs",
                              help="Query humming heuristic for recommended kernel configs")
    p.add_argument("--size_n", type=int, required=True, help="GEMM N dimension")
    p.add_argument("--size_k", type=int, required=True, help="GEMM K dimension")
    p.add_argument("--num_experts", type=int, required=True, help="Number of experts")
    p.add_argument("--compute_dtype", type=int, default=0, choices=[0, 1],
                   help="0=BF16, 1=FP8")
    return p


def _make_cache_key(cfg: Dict, size_n: int, size_k: int, num_experts: int,
                    compute_dtype: int, gemm_type: int) -> str:
    """Generate a unique cache key string for a kernel config.

    Embeds the humming package version so that a version bump automatically
    invalidates stale cubins in $KSANA_HUMMING_KERNEL_PATH — the rendered
    kernel source (template + .cuh headers) changes across humming versions
    even when the config fields are identical.
    """
    m = _import_humming()
    parts = [
        f"hv{m['humming_version']}",
        f"n{size_n}", f"k{size_k}", f"e{num_experts}",
        f"dt{compute_dtype}", f"gt{gemm_type}",
        f"bm{cfg['block_m']}", f"bn{cfg['block_n']}", f"bk{cfg['block_k']}",
        f"wp{cfg['warp_shape'][0]}x{cfg['warp_shape'][1]}x{cfg['warp_shape'][2]}",
        f"sk{int(cfg['use_stream_k'])}",
        f"stages{cfg['num_stages']}",
        f"ctas{cfg['num_ctas_per_sm']}",
        f"tma{int(cfg['use_tma_a'])}{int(cfg['use_tma_b'])}{int(cfg['use_tma_c'])}{int(cfg['use_tma_bs'])}",
        f"mbar{int(cfg['use_mbarrier'])}",
        f"wspec{int(cfg['use_warp_spec'])}",
        f"f16acc{int(cfg['use_f16_accum'])}",
    ]
    return "_".join(parts)


def _config_identity(cfg: Dict) -> tuple:
    """Return a hashable identity tuple for dedup by final config values."""
    return (
        cfg["block_m"], cfg["block_n"], cfg["block_k"],
        tuple(cfg["warp_shape"]),
        cfg["use_stream_k"], cfg["num_stages"], cfg["num_ctas_per_sm"],
        cfg["use_tma_a"], cfg["use_tma_b"], cfg["use_tma_c"], cfg["use_tma_bs"],
        cfg["use_mbarrier"], cfg["use_warp_spec"], cfg["use_f16_accum"],
    )


def _normalize_config(cfg: Dict, min_m: int, max_m: int) -> Dict:
    """Extract a normalized config dict from a heuristic config entry."""
    return {
        "min_shape_m": min_m,
        "max_shape_m": max_m,
        "block_m": cfg["block_shape"][0],
        "block_n": cfg["block_shape"][1],
        "block_k": cfg["block_shape"][2],
        "warp_shape": list(cfg["warp_shape"]),
        "use_stream_k": cfg["use_stream_k"],
        "num_stages": cfg["num_stages"],
        "num_ctas_per_sm": cfg.get("num_ctas_per_sm", 1),
        "use_tma_a": cfg.get("use_tma_a", False),
        "use_tma_b": cfg.get("use_tma_b", False),
        "use_tma_c": cfg.get("use_tma_c", False),
        "use_tma_bs": cfg.get("use_tma_bs", False),
        "use_mbarrier": cfg.get("use_mbarrier", False),
        "use_warp_spec": cfg.get("use_warp_spec", False),
        "use_f16_accum": cfg.get("use_f16_accum", False),
    }


def _apply_override(base: Dict, stream_k_override=None, block_n_override=None,
                    stages_override=None, block_k_override=None,
                    num_ctas_per_sm_override=None) -> Dict:
    """Apply override fields to a base config, returning a new config dict."""
    result = dict(base)
    result["warp_shape"] = list(base["warp_shape"])  # defensive copy
    if stream_k_override is not None:
        result["use_stream_k"] = stream_k_override
    if block_n_override is not None:
        result["block_n"] = block_n_override
        # WGMMA requires complete four-warp groups along N (humming >= 0.1.13
        # asserts block_n // warp_n % 4 == 0).  Cap warp_shape[1] so the
        # quotient stays a multiple of 4: warp_n = min(base_warp_n, bn // 4).
        # humming 0.1.13 heuristics may produce warp_n=64 (wide indexed tiles),
        # where the old min(bn, base_warp_n) cap yielded n_warps=2 for bn=128.
        result["warp_shape"][1] = min(base["warp_shape"][1], block_n_override // 4)
    if stages_override is not None:
        result["num_stages"] = stages_override
    if block_k_override is not None:
        result["block_k"] = block_k_override
        # warp_shape[2] must divide block_shape[2]; set it to block_k_override
        result["warp_shape"] = [result["warp_shape"][0], result["warp_shape"][1], block_k_override]
    if num_ctas_per_sm_override is not None:
        result["num_ctas_per_sm"] = num_ctas_per_sm_override
    return result


def _validate_config(cfg: Dict, size_n: int, size_k: int, num_experts: int,
                     compute_dtype: int, gemm_type: int) -> bool:
    """Validate a config by constructing HummingKernel (monkey-patched, no CUDA)."""
    m = _import_humming()
    try:
        a_dtype, use_fused_e8m0_scale, weight_scale_type = _get_dtype_config(compute_dtype)
        gemm_type_map = {1: m["GemmType"].INDEXED, 2: m["GemmType"].GROUPED_CONTIGUOUS}

        kernel = m["HummingKernel"](
            shape_n=size_n, shape_k=size_k, num_experts=num_experts,
            b_dtype=m["dtypes"].float4e2m1, a_dtype=a_dtype,
            c_dtype=m["dtypes"].bfloat16, bs_dtype=m["dtypes"].float8e8m0,
            weight_scale_group_size=32, weight_scale_type=weight_scale_type,
            has_zero_point=False, has_bias=False,
            mma_type=m["MmaType"].WGMMA,
            use_fused_e8m0_scale=use_fused_e8m0_scale,
            gemm_type=gemm_type_map[gemm_type],
            block_shape=(cfg["block_m"], cfg["block_n"], cfg["block_k"]),
            warp_shape=tuple(cfg["warp_shape"]),
            use_stream_k=cfg["use_stream_k"],
            num_stages=cfg["num_stages"],
            num_ctas_per_sm=cfg["num_ctas_per_sm"],
            use_f16_accum=cfg["use_f16_accum"],
            use_tma=bool(cfg["use_tma_a"] or cfg["use_tma_b"] or cfg["use_tma_c"] or cfg["use_tma_bs"]),
            use_tma_a=cfg["use_tma_a"],
            use_tma_b=cfg["use_tma_b"],
            use_tma_c=cfg["use_tma_c"],
            use_tma_bs=cfg["use_tma_bs"],
            use_mbarrier=cfg["use_mbarrier"],
            use_warp_spec=cfg["use_warp_spec"],
        )
        return True
    except Exception:
        return False


def _inject_gemm2_configs(heuristic_configs: list, size_n: int, size_k: int,
                          compute_dtype: int, num_experts: int) -> list:
    """Inject optimized configs for GEMM2 small-K large-N shapes (W4A8 only).

    Migrated from C++ QueryKernelConfigs (humming_jit_compiler.cpp:850-873).
    The Python heuristic disables stream-K for K<=1024 and uses block_n=128 only
    in the shape_n<=4096 && block_m<=64 branch (bn=256 otherwise).  For GEMM2's
    (small K, large N) shape at small-medium M, the injection provides additional
    S3 + stream-K + K-divisible block_k combinations the heuristic may not.

    For each injected block_m, inherit the correct block_k, num_ctas_per_sm,
    warp_shape, and tma flags from the heuristic config with that block_m.
    Fall back to querying get_config for block_m values not in heuristic configs.

    W4A16 (compute_dtype == 0) skips injection: humming 0.1.13's
    select_indexed_a16 policy already covers this space natively (and better —
    wide bn=512/bk=64 tiles, CTA-residency-based num_ctas tuning, stream-K
    disabled when tiles >= num_sms).  Running the injection's filter (which
    drops heuristic configs with max_shape_m <= 3072) would only remove those
    upstream candidates.  W4A8 has no indexed-A16 policy upstream (8-bit
    activations take the plain seed path), so the injection still adds value.
    """
    if compute_dtype != 1:
        return heuristic_configs
    if not (size_k <= 512 and size_n >= 4096):
        return heuristic_configs

    # Remove heuristic configs for small-medium M (they use stream_k=false, block_n=128)
    filtered = [c for c in heuristic_configs if c["max_shape_m"] > 3072]

    # Build a map from block_m to a heuristic config with that block_m.
    # This lets us inherit the correct block_k, num_ctas_per_sm, warp_shape, and
    # tma flags for each block_m, rather than using a single base for all.
    bm_to_config = {}
    for c in heuristic_configs:
        bm = c["block_m"]
        if bm not in bm_to_config:
            bm_to_config[bm] = c

    # Set up for querying heuristic when a block_m is not in bm_to_config
    m = _import_humming()
    a_dtype, use_fused_e8m0_scale, weight_scale_type = _get_dtype_config(compute_dtype)

    class _Args:
        pass
    args = _Args()
    args.size_n = size_n
    args.size_k = size_k
    args.num_experts = num_experts
    args.compute_dtype = compute_dtype

    meta = _build_layer_meta(args, a_dtype, use_fused_e8m0_scale, weight_scale_type)
    gemm_type = m["GemmType"].INDEXED

    def _get_base_for_bm(bm):
        """Get a base config for the given block_m, querying heuristic if needed."""
        if bm in bm_to_config:
            return bm_to_config[bm]
        cfg = m["get_heuristics_class"]().get_config(meta, shape_m=bm, gemm_type=gemm_type)
        c = _normalize_config(cfg, 0, 0)
        # Heuristic may choose a different block_m for small shape_m; force it to bm
        c["block_m"] = bm
        c["warp_shape"][0] = bm
        return c

    # Choose block_k so the WGMMA pipeline has enough K-iterations to fill:
    # S3 needs (stages+1)=4 K-iterations.  The heuristic block_k=256 leaves only
    # 2 iterations for K=512 and 3 for K=384, starving the pipeline and making
    # small-block_m kernels artificially slow.
    # Pick the largest power-of-2 block_k in {256,128,64} with K/block_k >= 4
    # and K % block_k == 0.
    #
    # Dtype cap: _apply_override sets warp_shape[2] = block_k_override, and
    # wgmma.cuh:60 requires kSwizzleSizeK >= WarpShape::K.  For BF16 (kBits=16)
    # kSwizzleSizeK = 64 (block_k<1024) → warp_k must be <= 64, so block_k=128
    # produces an uncompilable kernel (silently dropped by the JIT, leaving no
    # small-block_m kernel at runtime → "No humming kernel with block_m=..."
    # assertion).  FP8 (kBits=8) has kSwizzleSizeK=128 and tolerates warp_k=128.
    max_bk_for_dtype = 64 if compute_dtype == 0 else 128
    optimal_bk = None
    for bk in [256, 128, 64]:
        if bk > max_bk_for_dtype:
            continue
        if size_k % bk == 0 and size_k // bk >= 4:
            optimal_bk = bk
            break

    injected = []
    # Small M (1-384): block_m=8 and 64
    for bm in [8, 64]:
        c = _apply_override(_get_base_for_bm(bm), stream_k_override=True,
                            block_n_override=256, stages_override=3,
                            block_k_override=optimal_bk)
        c["min_shape_m"] = 1
        c["max_shape_m"] = 384
        injected.append(c)
    # Medium M (385-1536): block_m=16, 32, and 64
    for bm in [16, 32, 64]:
        c = _apply_override(_get_base_for_bm(bm), stream_k_override=True,
                            block_n_override=256, stages_override=3,
                            block_k_override=optimal_bk)
        c["min_shape_m"] = 385
        c["max_shape_m"] = 1536
        injected.append(c)
    # Large-medium M (1537-3072): block_m=48 and 64
    for bm in [48, 64]:
        c = _apply_override(_get_base_for_bm(bm), stream_k_override=True,
                            block_n_override=256, stages_override=3,
                            block_k_override=optimal_bk)
        c["min_shape_m"] = 1537
        c["max_shape_m"] = 3072
        injected.append(c)

    return filtered + injected


def _generate_variants(heuristic_configs: list, size_n: int, size_k: int,
                       compute_dtype: int, hard_cap: int = 72) -> list:
    """Generate variant configs to expand the candidate space.

    Migrated from C++ QueryKernelConfigs (humming_jit_compiler.cpp:888-974).
    For each heuristic config, generate variants by overriding dimensions
    the heuristic may have chosen suboptimally for H20.
    """
    all_configs = list(heuristic_configs)
    seen_identities = {_config_identity(c) for c in all_configs}

    for base in heuristic_configs:
        variants = []
        # 1. stream_k variant (force stream_k ON; flip false→true only)
        if not base["use_stream_k"]:
            variants.append(_apply_override(base, stream_k_override=True))
        # 2. block_n variant (try 256 instead of heuristic 128)
        variants.append(_apply_override(base, block_n_override=256))
        # 2b. block_n=128 variant (try 128 instead of heuristic 256)
        # Generates a block_n=128 variant from EVERY base (incl. large block_m
        # bases with heuristic block_n=256).  Dedup skips duplicates; small
        # block_m bases already at block_n=128 dedup out.  Large block_m bases
        # get the new variant, doubling N-parallelism (e.g. N=768: 3→6 N-blocks).
        # The warp_shape[1] fix in _apply_override keeps these configs valid.
        variants.append(_apply_override(base, block_n_override=128))
        # 3. stages variants (try 3, 4, 5 as alternatives)
        # R4 note: humming 0.1.13 asserts num_stages >= 3 for WGMMA
        # ("WGMMA requires at least three pipeline stages"), so stage-2
        # variants were removed — they are rejected by _validate_config.
        for stages in [3, 4, 5]:
            variants.append(_apply_override(base, stages_override=stages))
        # 4. block_k variant (try 64 for FP8 with K divisible by 64)
        if compute_dtype == 1 and size_k > 64 and size_k % 64 == 0:
            variants.append(_apply_override(base, block_k_override=64))
        # 5. num_ctas_per_sm variants (try 1, 2, 3, 4)
        for ctas in [1, 2, 3, 4]:
            variants.append(_apply_override(base, num_ctas_per_sm_override=ctas))
        # 6a. stages=4 + block_n=256
        variants.append(_apply_override(base, stages_override=4, block_n_override=256))
        # 6b. stages=5 + num_ctas_per_sm=2
        variants.append(_apply_override(base, stages_override=5, num_ctas_per_sm_override=2))
        # 6c. stages=3 + block_k=64 (optimal pipeline for small-K GEMM2)
        if compute_dtype == 1 and size_k > 64 and size_k % 64 == 0:
            variants.append(_apply_override(base, stages_override=3, block_k_override=64))
        # R2: block_k=64 + S4/S5 explicit combos (6c only covers S3).
        # block_k=64 doubles K_BLOCKS (halving fill/drain) but also doubles TMA
        # load count. S4/S5 + block_k=64 may find a sweet spot: deeper pipeline
        # overlap with fewer fill/drain iterations than S3+block_k=128.
        if compute_dtype == 1 and size_k > 64 and size_k % 64 == 0:
            variants.append(_apply_override(base, stages_override=4, block_k_override=64))
            variants.append(_apply_override(base, stages_override=5, block_k_override=64))
        # 6d. block_n=256 + block_k=128 (small block_m, GEMM1+GEMM2)
        # opt14: dropped size_n>=4096 guard so GEMM1 (N=768/1024) also gets
        # the 64x256x128 tile from block_m=64 bases (heuristic block_n=128,
        # block_k=256). M-util analysis shows block_m=64 (100% M-util) should
        # outperform block_m=72/152 (56-79% M-util) at large tokens.
        # W4A8 only (compute_dtype==1): BF16 activation (kBits=16) gives
        # kSwizzleSizeK=64 < warp_k=128, tripping wgmma.cuh static_assert —
        # uncompilable, silently dropped by JIT. Mirrors 6e's guard.
        if compute_dtype == 1 and size_k >= 128 and size_k % 128 == 0:
            variants.append(_apply_override(base, block_n_override=256, block_k_override=128))
        # 6e. stages=3 + block_k=128 (pipeline fill for small-K GEMM2)
        if compute_dtype == 1 and size_k >= 128 and size_k % 128 == 0:
            variants.append(_apply_override(base, stages_override=3, block_k_override=128))
        # 6f. stages=3 + num_ctas_per_sm=2 (S3 pipeline + C2 occupancy for small-K GEMM2)
        variants.append(_apply_override(base, stages_override=3, num_ctas_per_sm_override=2))
        # 6g. stages=3 + num_ctas_per_sm=3 (S3 pipeline + C3 occupancy)
        variants.append(_apply_override(base, stages_override=3, num_ctas_per_sm_override=3))

        # Variants must NOT inherit the base heuristic's M-range.
        # The heuristic range reflects the base config's optimality window, which
        # does not apply once dimensions (stream_k/block_n/stages/ctas) are overridden.
        # Variants get full range so ProfileSingleGemm evaluates them at every bucket
        # and profiling determines the actual optimal selection.
        for v in variants:
            v["min_shape_m"] = 1
            v["max_shape_m"] = 2**63 - 1  # INT64_MAX

        # Dedup variants against existing configs (by final config values)
        for v in variants:
            identity = _config_identity(v)
            if identity not in seen_identities:
                seen_identities.add(identity)
                all_configs.append(v)

    # ── 4.4: Inject large block_m candidates (200/224/256) ───────────────
    # After 4.1 (EP -1 modeling), Flash_EP4 large-token (16384/32768) regressed
    # 8-11% because the heuristic caps block_m at 176 (get_config1), so the
    # profiler picked block_m=112 for those buckets—smaller tile_m saved padding
    # but lost WGMMA efficiency.  Injecting larger tile_m candidates lets
    # profiling pick the better tile for big M.  block_m must be a multiple of 8
    # (200/224/256 all are).  smem feasibility (H200 cap 227KB) is enforced
    # later by _validate_config + JIT compile; over-budget combos are dropped.
    # Only inject when the heuristic already reaches a large block_m (>=152),
    # i.e. the problem shape warrants big tiles; small-N/small-M shapes that
    # never produce large block_m are left untouched.
    large_base = max(heuristic_configs, key=lambda c: c["block_m"])
    if large_base["block_m"] >= 152:
        # (target_block_m, block_n, num_stages, num_ctas_per_sm)
        # block_n=256 only feasible for bm=200 S3 (~223KB); bm=224/256 need
        # block_n=128 for smem headroom.  S5 dropped where estimate exceeds cap.
        large_bm_combos = [
            (200, 256, 3, 1),
            (200, 128, 3, 1), (200, 128, 4, 1), (200, 128, 5, 1),
            (224, 128, 3, 1), (224, 128, 4, 1),
            (256, 128, 3, 1), (256, 128, 4, 1),
            # R5: C2 variants (bn=128 for smem headroom).  C2 doubles per-CTA
            # smem; only S3 with bn=128 fits under the 227KB cap:
            #   200x128xS3 C2 ≈ 198KB ✓; 224x128xS3 C2 ≈ 216KB ✓ (just under);
            #   200x128xS4 C2 ≈ 264KB ✗ (dropped by _validate_config, kept as
            #     explicit probe so the validator's verdict is recorded).
            (200, 128, 3, 2),  # R5: 200 S3 C2 (bn=128) for big-token occupancy
            (200, 128, 4, 2),  # R5: 200 S4 C2 probe (likely smem-infeasible)
            (224, 128, 3, 2),  # R5: 224 S3 C2 (bn=128, ~216KB just under cap)
        ]
        for target_bm, bn, stages, ctas in large_bm_combos:
            bm_base = dict(large_base)
            bm_base["warp_shape"] = list(large_base["warp_shape"])
            bm_base["block_m"] = target_bm
            bm_base["warp_shape"][0] = target_bm
            v = _apply_override(bm_base, block_n_override=bn,
                                stages_override=stages,
                                num_ctas_per_sm_override=ctas)
            v["min_shape_m"] = 1
            v["max_shape_m"] = 2**63 - 1  # INT64_MAX
            identity = _config_identity(v)
            if identity not in seen_identities:
                seen_identities.add(identity)
                all_configs.append(v)

    # ── R1: Inject missing intermediate block_m values ──────────────────
    # The heuristic only generates block_m values that are argmin of
    # calc_num_block_list for some shape_m. This leaves gaps (e.g. block_m=16
    # for Pro_EP8 GEMM2) that may be optimal at specific EP token ranges.
    # Inject from the largest heuristic base, overriding block_m only.
    missing_bm_values = [16, 24, 32, 48, 64, 96, 128]
    for target_bm in missing_bm_values:
        if target_bm >= large_base["block_m"]:
            continue  # already covered by heuristic or 4.4 injection
        bm_base = dict(large_base)
        bm_base["warp_shape"] = list(large_base["warp_shape"])
        bm_base["block_m"] = target_bm
        bm_base["warp_shape"][0] = target_bm
        # Try a few stage/cta combos for each block_m
        for stages, ctas in [(3, 1), (3, 2), (4, 1), (5, 1)]:
            v = _apply_override(bm_base, stages_override=stages,
                                num_ctas_per_sm_override=ctas)
            v["min_shape_m"] = 1
            v["max_shape_m"] = 2**63 - 1
            identity = _config_identity(v)
            if identity not in seen_identities:
                seen_identities.add(identity)
                all_configs.append(v)

    # Return only the variants (not the heuristic configs that are already in the input)
    return all_configs[len(heuristic_configs):]


def _cmd_query_configs(args):
    try:
        m = _import_humming()
        _monkey_patch_kernel_runtime()
        a_dtype, use_fused_e8m0_scale, _weight_scale_type_unused = _get_dtype_config(args.compute_dtype)
        weight_scale_type = m["WeightScaleType"].GROUP  # Always GROUP for heuristic query

        meta = _build_layer_meta(args, a_dtype, use_fused_e8m0_scale, weight_scale_type)
        configs = m["get_heuristics_class"]().get_configs(meta, gemm_type=m["GemmType"].INDEXED)

        # 1. Normalize heuristic configs
        heuristic_configs = []
        for entry in configs:
            min_m, max_m, cfg = entry[0], entry[1], entry[2]
            heuristic_configs.append(_normalize_config(cfg, min_m, max_m))

        # Deduplicate heuristic configs by final values
        seen = set()
        deduped_heuristic = []
        for c in heuristic_configs:
            identity = _config_identity(c)
            if identity not in seen:
                seen.add(identity)
                deduped_heuristic.append(c)
        heuristic_configs = deduped_heuristic

        # 2. GEMM2 injection (migrated from C++; W4A8 only — see below)
        heuristic_configs = _inject_gemm2_configs(
            heuristic_configs, args.size_n, args.size_k, args.compute_dtype, args.num_experts)

        # 2.5. block_k divisibility: no longer fixed here.  humming >= 0.1.13
        # guarantees size_k % block_k == 0 in every heuristic branch
        # (build_sm90_seed_config while-loop), and any variant override that
        # breaks divisibility is rejected by _validate_config (HummingKernel
        # check_shape asserts problem_shape_k % block_shape_k == 0), so simply
        # dropping it is safe — the base heuristic configs still cover all
        # M-ranges.

        # 3. Variant generation (migrated from C++)
        # Opt 10: hard_cap truncation removed entirely.  Previously the cap
        # (72 or 96) was filled by small-block_m bases' variants before large
        # block_m bases got their C2/C3 variants generated, silently dropping
        # smem-feasible C2 configs for block_m 72-96.  Dedup alone now controls
        # the candidate count.
        extend_configs = _generate_variants(
            heuristic_configs, args.size_n, args.size_k, args.compute_dtype)

        # 3.5. block_k divisibility for variants: see step 2.5 note — invalid
        # overrides are dropped by _validate_config below.

        # 4. Validate extend configs (construct HummingKernel under monkey-patch)
        valid_extend = []
        for cfg in extend_configs:
            if _validate_config(cfg, args.size_n, args.size_k, args.num_experts,
                                args.compute_dtype, 1):  # gemm_type=1 (INDEXED)
                valid_extend.append(cfg)
        extend_configs = valid_extend

        # 5. Generate cache_key for each config
        for cfg in heuristic_configs:
            cfg["cache_key"] = _make_cache_key(
                cfg, args.size_n, args.size_k, args.num_experts, args.compute_dtype, 1)
            cfg["is_heuristic"] = True
        for cfg in extend_configs:
            cfg["cache_key"] = _make_cache_key(
                cfg, args.size_n, args.size_k, args.num_experts, args.compute_dtype, 1)
            cfg["is_heuristic"] = False

        print(json.dumps({"heuristic_configs": heuristic_configs,
                          "extend_configs": extend_configs}))
    except Exception as e:
        # Fallback: return default configs
        sys.stderr.write(f"Warning: humming heuristic query failed: {e}\n")
        sys.stderr.write("Falling back to default configs\n")
        # Valid under humming 0.1.13 constraints for INDEXED kernels:
        #   - no TMA (indexed GEMM asserts use_tma_a/c/as are off; heuristic
        #     INDEXED configs are likewise all-cp.async)
        #   - warp_n=32 so block_n // warp_n == 4 (complete four-warp WGMMA
        #     group; the old warp [16,128,64] gave n_warps=1 and is rejected)
        #   - num_stages=3 (WGMMA asserts >= 3)
        #   - block_k=64 divides the typical model hidden/inter sizes
        fallback_cfgs = []
        for bm, min_m, max_m in [(64, 1, 64), (128, 65, 1073741824)]:
            cfg = {
                "cache_key": "",  # filled below
                "is_heuristic": True,
                "min_shape_m": min_m, "max_shape_m": max_m,
                "block_m": bm, "block_n": 128, "block_k": 64,
                "warp_shape": [16, 32, 64],
                "use_stream_k": True, "num_stages": 3, "num_ctas_per_sm": 1,
                "use_tma_a": False, "use_tma_b": False, "use_tma_c": False, "use_tma_bs": False,
                "use_mbarrier": False, "use_warp_spec": False, "use_f16_accum": False,
            }
            cfg["cache_key"] = _make_cache_key(
                cfg, args.size_n, args.size_k, args.num_experts, args.compute_dtype, 1)
            fallback_cfgs.append(cfg)
        print(json.dumps({"heuristic_configs": fallback_cfgs, "extend_configs": []}))


# ════════════════════════════════════════════════════════════════════════════════
# Subcommand: generate-batch
# ════════════════════════════════════════════════════════════════════════════════

def _add_generate_batch_args(subparsers):
    p = subparsers.add_parser("generate-batch",
                              help="Render multiple kernel .cu files in ONE python process")
    p.add_argument("--manifest", type=str, required=True,
                   help='JSON file: {"kernels": [{<kernel params>, "output": <path>}, ...]}')
    return p


def _cmd_generate_batch(args):
    """Batch-render all .cu sources in one process.

    Import of torch dominates per-process cost (~10 s, ~600 MB); rendering a
    kernel takes <1 ms after the first (template cold start ~4 s).  Batching N
    configs collapses N python processes into one.
    """
    try:
        with open(args.manifest) as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"ERROR: cannot read manifest {args.manifest}: {e}", file=sys.stderr)
        sys.exit(1)

    generated, failed = [], []
    for entry in manifest["kernels"]:
        out_path = entry.get("output")
        if not out_path:
            failed.append({"output": "", "error": "manifest entry missing 'output' key"})
            continue
        # pid suffix prevents interleaved writes when ranks on mixed humming
        # versions race on a shared cache; os.replace stays atomic.
        tmp_path = f"{out_path}.tmp.{os.getpid()}"
        try:
            source, _ = _render_kernel(entry)
            with open(tmp_path, "w") as f:
                f.write(source)
            os.replace(tmp_path, out_path)  # atomic on same filesystem
            generated.append(out_path)
        except Exception as e:  # per-config failure must not kill the batch
            failed.append({"output": out_path, "error": str(e)})
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    print(json.dumps({"generated": generated, "failed": failed}))


# ════════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Humming kernel tool for KsanaLLM JIT compilation"
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    _add_generate_args(subparsers)
    _add_generate_batch_args(subparsers)
    _add_query_configs_args(subparsers)

    args = parser.parse_args()

    if args.subcommand == "generate":
        _cmd_generate(args)
    elif args.subcommand == "generate-batch":
        _cmd_generate_batch(args)
    elif args.subcommand == "query-configs":
        _cmd_query_configs(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
