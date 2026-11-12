# Copyright 2026 Tencent Inc. All rights reserved.
# Shared Humming generator: preserve SM90 WGMMA policy, select SM120 MMA/MXMMA explicitly.
import argparse
import functools
import hashlib
import importlib.metadata
import json
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
_SM_VERSION = 90
try:
    _HUMMING_PIP_VERSION = importlib.metadata.version('humming-kernels')
except Exception:
    _HUMMING_PIP_VERSION = 'unknown'

@functools.lru_cache(maxsize=1)
def _sm120_cache_identity():
    """Fingerprint the actual local headers and generator, never an unknown version."""
    if not _HUMMING_PIP_VERSION or _HUMMING_PIP_VERSION == 'unknown':
        raise RuntimeError('Cannot determine humming-kernels version for SM120 JIT cache')
    include = Path(os.environ.get('HUMMING_INCLUDE_DIR') or Path(__file__).resolve().parents[1] / 'include')
    headers = sorted(p for p in include.rglob('*') if p.is_file() and p.suffix in ('.h', '.cuh'))
    if not headers or not (include / 'humming/kernel/humming.cuh').is_file():
        raise RuntimeError(f'Missing Humming JIT headers: {include}')
    digest = hashlib.sha256()
    for name, path in [('jit/humming_tool.py', Path(__file__))] + [
            ('include/' + p.relative_to(include).as_posix(), p) for p in headers]:
        data = path.read_bytes()
        digest.update(name.encode() + b'\0' + str(len(data)).encode() + b'\0' + data)
    return f'hv{_HUMMING_PIP_VERSION}_src{digest.hexdigest()}'

def _mma_type(m, compute_dtype=0):
    """MMA op class per SM: WGMMA is sm90a-only; SM120 has no wgmma.

    compute_dtype==2 (W4A4) always maps to MXMMA: the hardware block-scaled
    mma.sync (kind::mxf4nvf4.block_scale, ue8m0 sf) replaces software dequant.
    MXMMA exists on sm120a only; the FP4 path is a sm120a feature by design.
    """
    if compute_dtype == 2:
        return m['MmaType'].MXMMA
    return m['MmaType'].WGMMA if _SM_VERSION == 90 else m['MmaType'].MMA

def _query_gemm_type(compute_dtype, requested=None):
    # Preserve grouped W4A4 as the default; explicit INDEXED uses the fixed
    # MX scale gather loader and k-major activation scales.
    return requested if requested is not None else (2 if compute_dtype == 2 else 1)

def _fp4_kernel_kwargs(compute_dtype, gemm_type=2):
    """Extra HummingKernel kwargs for W4A4 (compute_dtype==2).

    input_scale_group_size=32: MXMMA scale factor granularity; must equal
    weight_scale_group_size (32) per LayerConfig.__post_init__
    (config.py:191-192). GROUPED keeps [K/128 words, align4(M)] uint32
    scales. INDEXED uses row-major scale words so its quantizer does not
    need a transpose.
    """
    if compute_dtype == 2:
        return {'input_scale_group_size': 32, 'use_m_major_input_scale': gemm_type != 1}
    return {'input_scale_group_size': 0}
os.environ.setdefault('HUMMING_DISABLE_PARALLEL_BUILD', '1')
_stub = types.ModuleType('humming.ops')
_stub.__path__ = []
_stub.__all__ = []
sys.modules['humming.ops'] = _stub
sys.modules['humming.ops.utils'] = types.ModuleType('humming.ops.utils')
sys.modules['humming.ops.input'] = types.ModuleType('humming.ops.input')
sys.modules['humming.ops.moe'] = types.ModuleType('humming.ops.moe')
sys.modules['humming.ops.weight'] = types.ModuleType('humming.ops.weight')
sys.modules['humming.ops.bench'] = types.ModuleType('humming.ops.bench')
sys.modules['humming.ops.hadamard'] = types.ModuleType('humming.ops.hadamard')
_humming_imports = None

def _import_humming():
    """Import humming package. Cached after first call."""
    global _humming_imports
    if _humming_imports is not None:
        return _humming_imports
    try:
        import humming
        from humming.kernel.humming import HummingKernel, KernelRuntime
        from humming.config.config import LayerConfig
        from humming.config.enum import GemmType, MmaType, WeightScaleType
        from humming import dtypes
        from humming.tune import get_heuristics_class
        from humming.layer import HummingLayerMeta
    except ImportError as e:
        print(f'ERROR: Failed to import humming package: {e}', file=sys.stderr)
        print('Please ensure the humming package is installed.', file=sys.stderr)
        sys.exit(1)
    _humming_imports = {
        'HummingKernel': HummingKernel,
        'KernelRuntime': KernelRuntime,
        'LayerConfig': LayerConfig,
        'GemmType': GemmType,
        'MmaType': MmaType,
        'WeightScaleType': WeightScaleType,
        'dtypes': dtypes,
        'get_heuristics_class': get_heuristics_class,
        'HummingLayerMeta': HummingLayerMeta,
        'humming_version': getattr(humming, '__version__', 'unknown')
    }
    return _humming_imports

def _get_dtype_config(compute_dtype: int) -> Tuple[Any, bool, Any]:
    if _SM_VERSION == 120:
        'Map compute_dtype (0=BF16, 1=FP8, 2=FP4) to (a_dtype, use_fused_e8m0_scale, weight_scale_type).\n\n    humming 0.1.13 removed WeightScaleType.GROUP_TENSOR ("group" + per-tensor\n    secondary scale).  The equivalent is weight_scale_type=GROUP with\n    use_fused_e8m0_scale=True: LayerConfig.__post_init__ (config.py:234-240)\n    then auto-promotes weight_scale_2_type to TENSOR, giving the same\n    is_group_weight_scale + is_tensor_weight_scale_2 kernel flags.\n\n    FP4 (W4A4): a_dtype=e2m1 with use_fused_e8m0_scale=False — the MXMMA\n    hardware block scale (ue8m0 per-32 on both operands) replaces the fused\n    e8m0 dequant; LayerConfig then derives as_dtype=bs_dtype=e8m0\n    (config.py:197-199).\n    '
    else:
        'Map compute_dtype (0=BF16, 1=FP8) to (a_dtype, use_fused_e8m0_scale, weight_scale_type).\n\n    FP8 uses WeightScaleType.GROUP + use_fused_e8m0_scale=True: humming 0.1.13\n    auto-derives weight_scale_2_type=TENSOR from use_fused_e8m0_scale (the\n    0.1.5 GROUP_TENSOR enum was removed), which is the exact same semantics —\n    group E8M0 scale + per-expert (tensor) secondary FP32 scale.\n    '
    m = _import_humming()
    if compute_dtype == 1:
        return (m['dtypes'].float8e4m3, True, m['WeightScaleType'].GROUP)
    elif _SM_VERSION == 120:
        if compute_dtype == 2:
            return (m['dtypes'].float4e2m1, False, m['WeightScaleType'].GROUP)
        else:
            return (m['dtypes'].bfloat16, False, m['WeightScaleType'].GROUP)
    else:
        return (m['dtypes'].bfloat16, False, m['WeightScaleType'].GROUP)

def _build_layer_meta(args, a_dtype, use_fused_e8m0_scale, weight_scale_type):
    """Build a HummingLayerMeta from CLI args."""
    m = _import_humming()
    return m['HummingLayerMeta'](shape_n=args.size_n, shape_k=args.size_k, num_experts=args.num_experts, b_dtype=m['dtypes'].float4e2m1, a_dtype=a_dtype, c_dtype=m['dtypes'].bfloat16, bs_dtype=m['dtypes'].float8e8m0, weight_scale_group_size=32, weight_scale_type=weight_scale_type, has_zero_point=False, has_bias=False, mma_type=_mma_type(m, args.compute_dtype) if _SM_VERSION == 120 else m['MmaType'].WGMMA, use_fused_e8m0_scale=use_fused_e8m0_scale, **{'input_scale_group_size': 32 if args.compute_dtype == 2 else 0} if _SM_VERSION == 120 else {})

def _monkey_patch_kernel_runtime():
    """Monkey-patch to avoid CUDA dependency during source generation.
    We only need the rendered source code; compilation happens later in C++.
    """
    m = _import_humming()
    m['KernelRuntime'].prepare = lambda self: None
    if _SM_VERSION == 120:
        m[
            'KernelRuntime'
            ].init_sm_version = lambda self: setattr(
            self,
            'sm_version',
            _SM_VERSION
            ) or setattr(
            self,
            'sm_version_str',
            f'{_SM_VERSION}a'
        )
        m['KernelRuntime'].current_context = staticmethod(lambda: None)
        m['LayerConfig'].use_native_dequant = property(lambda self: False)
    else:
        m[
            'KernelRuntime'
            ].init_sm_version = lambda self: setattr(
            self,
            'sm_version',
            90
            ) or setattr(
            self,
            'sm_version_str',
            '90a'
        )
        m['KernelRuntime'].current_context = staticmethod(lambda: 0)

def _add_generate_args(subparsers):
    p = subparsers.add_parser('generate', help='Generate a humming GEMM kernel .cu source file')
    p.add_argument('--size_n', type=int, required=True, help='GEMM N dimension')
    p.add_argument('--size_k', type=int, required=True, help='GEMM K dimension')
    p.add_argument('--num_experts', type=int, required=True, help='Number of experts')
    p.add_argument(
        '--compute_dtype',
        type=int,
        required=True,
        choices=[0, 1, 2],
        help='0=BF16, 1=FP8, 2=FP4 (MXMMA)'
    )
    p.add_argument('--gemm_type', type=int, required=True, choices=[1, 2], help='1=INDEXED, 2=GROUPED_CONTIGUOUS')
    p.add_argument('--block_m', type=int, required=True, help='Block M')
    p.add_argument('--block_n', type=int, required=True, help='Block N')
    p.add_argument('--block_k', type=int, required=True, help='Block K')
    p.add_argument('--warp_shape_m', type=int, required=True, help='Warp shape M')
    p.add_argument('--warp_shape_n', type=int, required=True, help='Warp shape N')
    p.add_argument('--warp_shape_k', type=int, required=True, help='Warp shape K')
    p.add_argument('--use_stream_k', type=int, required=True, choices=[0, 1], help='Use stream-K')
    p.add_argument('--num_stages', type=int, required=True, help='Number of pipeline stages')
    p.add_argument('--num_ctas_per_sm', type=int, required=True, help='CTAs per SM')
    p.add_argument('--use_tma_a', type=int, required=True, choices=[0, 1])
    p.add_argument('--use_tma_b', type=int, required=True, choices=[0, 1])
    p.add_argument('--use_tma_c', type=int, required=True, choices=[0, 1])
    p.add_argument('--use_tma_bs', type=int, required=True, choices=[0, 1])
    p.add_argument('--use_mbarrier', type=int, required=True, choices=[0, 1])
    p.add_argument('--use_warp_spec', type=int, required=True, choices=[0, 1])
    p.add_argument('--use_f16_accum', type=int, required=True, choices=[0, 1])
    p.add_argument(
        '--reduce_overlap_last_stage_only',
        type=int,
        default=0,
        choices=[0, 1],
        help='Epilogue reduce overlaps only the last pipeline stage (MXMMA heuristic flag; adds reduce_skip[S-1] to the smem union)'
    )
    p.add_argument('--output', type=str, required=True, help='Output .cu file path')
    p.add_argument('--meta_output', type=str, default=None, help='Output kernel metadata JSON path')
    p.add_argument(
        '--sm_version',
        type=int,
        default=90,
        choices=[90, 120],
        help='Target SM version (drives mma_type and cache key)'
    )
    return p

def _render_kernel(params: Dict) -> Tuple[str, str]:
    if _SM_VERSION == 120:
        'Render the final .cu source for one kernel config dict (batch/shared path).\n\n    Keys: size_n/size_k/num_experts/compute_dtype/gemm_type/block_shape(list of 3)/\n    warp_shape(list of 3)/use_stream_k/num_stages/num_ctas_per_sm/use_tma_a/\n    use_tma_b/use_tma_c/use_tma_bs/use_mbarrier/use_warp_spec/use_f16_accum/\n    reduce_overlap_last_stage_only (optional, default False).\n    Returns (cuda_source, kernel_expr).\n    '
    else:
        'Render the final .cu source for one kernel config dict (batch/shared path).\n\n    Keys: size_n/size_k/num_experts/compute_dtype/gemm_type/block_shape(list of 3)/\n    warp_shape(list of 3)/use_stream_k/num_stages/num_ctas_per_sm/use_tma_a/\n    use_tma_b/use_tma_c/use_tma_bs/use_mbarrier/use_warp_spec/use_f16_accum.\n    Returns (cuda_source, kernel_expr).\n    '
    m = _import_humming()
    _monkey_patch_kernel_runtime()
    if _SM_VERSION == 120:
        compute_dtype = params['compute_dtype']
        a_dtype, use_fused_e8m0_scale, weight_scale_type = _get_dtype_config(compute_dtype)
    else:
        a_dtype, use_fused_e8m0_scale, weight_scale_type = _get_dtype_config(params['compute_dtype'])
    gemm_type = {1: m['GemmType'].INDEXED, 2: m['GemmType'].GROUPED_CONTIGUOUS}[params['gemm_type']]
    use_tma = bool(params['use_tma_a'] or params['use_tma_b'] or params['use_tma_c'] or params['use_tma_bs'])
    kernel = m['HummingKernel'](shape_n=params['size_n'], shape_k=params['size_k'], num_experts=params['num_experts'], b_dtype=m['dtypes'].float4e2m1, a_dtype=a_dtype, c_dtype=m['dtypes'].bfloat16, bs_dtype=m['dtypes'].float8e8m0, weight_scale_group_size=32, weight_scale_type=weight_scale_type, has_zero_point=False, has_bias=False, mma_type=_mma_type(m, compute_dtype) if _SM_VERSION == 120 else m['MmaType'].WGMMA, use_fused_e8m0_scale=use_fused_e8m0_scale, gemm_type=gemm_type, block_shape=tuple(params['block_shape']), warp_shape=tuple(params['warp_shape']), use_stream_k=params['use_stream_k'], num_stages=params['num_stages'], num_ctas_per_sm=params['num_ctas_per_sm'], use_f16_accum=params['use_f16_accum'], use_tma=use_tma, use_tma_a=params['use_tma_a'], use_tma_b=params['use_tma_b'], use_tma_c=params['use_tma_c'], use_tma_bs=params['use_tma_bs'], use_mbarrier=params['use_mbarrier'], use_warp_spec=params['use_warp_spec'], **{**{'reduce_overlap_last_stage_only': params.get('reduce_overlap_last_stage_only', False)}, **_fp4_kernel_kwargs(compute_dtype, params['gemm_type'])} if _SM_VERSION == 120 else {})
    source = kernel.code
    source += f'\n// Force template instantiation for symbol extraction\nauto __humming_kernel_ptr = reinterpret_cast<void*>(&{kernel.kernel_expr});\n'
    return (source, kernel.kernel_expr)

def _cmd_generate(args):
    global _SM_VERSION
    _SM_VERSION = args.sm_version
    params = {
        'size_n': args.size_n,
        'size_k': args.size_k,
        'num_experts': args.num_experts,
        'compute_dtype': args.compute_dtype,
        'gemm_type': args.gemm_type,
        'block_shape': [args.block_m, args.block_n, args.block_k],
        'warp_shape': [args.warp_shape_m, args.warp_shape_n, args.warp_shape_k],
        'use_stream_k': bool(args.use_stream_k),
        'num_stages': args.num_stages,
        'num_ctas_per_sm': args.num_ctas_per_sm,
        'use_tma_a': bool(args.use_tma_a),
        'use_tma_b': bool(args.use_tma_b),
        'use_tma_c': bool(args.use_tma_c),
        'use_tma_bs': bool(args.use_tma_bs),
        'use_mbarrier': bool(args.use_mbarrier),
        'use_warp_spec': bool(args.use_warp_spec),
        'use_f16_accum': bool(args.use_f16_accum),
        'reduce_overlap_last_stage_only': bool(args.reduce_overlap_last_stage_only)
    }
    cuda_source, kernel_expr = _render_kernel(params)
    with open(args.output, 'w') as f:
        f.write(cuda_source)
    print(f'Generated kernel source: {args.output}', file=sys.stderr)
    if args.meta_output:
        metadata = {
            'size_n': args.size_n,
            'size_k': args.size_k,
            'num_experts': args.num_experts,
            'block_m': args.block_m,
            'gemm_type': args.gemm_type,
            'compute_dtype': args.compute_dtype,
            'block_shape': params['block_shape'],
            'warp_shape': params['warp_shape'],
            'num_stages': args.num_stages,
            'num_ctas_per_sm': args.num_ctas_per_sm,
            'use_stream_k': bool(args.use_stream_k),
            'use_f16_accum': bool(args.use_f16_accum),
            'reduce_overlap_last_stage_only': bool(args.reduce_overlap_last_stage_only),
            'kernel_expr': kernel_expr
        }
        with open(args.meta_output, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f'Generated kernel metadata: {args.meta_output}', file=sys.stderr)

def _add_query_configs_args(subparsers):
    p = subparsers.add_parser('query-configs', help='Query humming heuristic for recommended kernel configs')
    p.add_argument('--size_n', type=int, required=True, help='GEMM N dimension')
    p.add_argument('--size_k', type=int, required=True, help='GEMM K dimension')
    p.add_argument('--num_experts', type=int, required=True, help='Number of experts')
    p.add_argument(
        '--compute_dtype',
        type=int,
        default=0,
        choices=[0, 1, 2],
        help='0=BF16, 1=FP8, 2=FP4 (MXMMA)'
    )
    p.add_argument(
        '--sm_version',
        type=int,
        default=90,
        choices=[90, 120],
        help='Target SM version (drives mma_type and cache key)'
    )
    p.add_argument('--gemm_type', type=int, choices=[1, 2], default=None)
    return p

def _make_cache_key(cfg: Dict, size_n: int, size_k: int, num_experts: int, compute_dtype: int, gemm_type: int) -> str:
    """Generate a unique cache key string for a kernel config.

    Embeds the humming package version so that a version bump automatically
    invalidates stale cubins in $KSANA_HUMMING_KERNEL_PATH — the rendered
    kernel source (template + .cuh headers) changes across humming versions
    even when the config fields are identical.
    """
    m = _import_humming()
    parts = [
        f'sm{_SM_VERSION}',
        _sm120_cache_identity(),
        f'n{size_n}',
        f'k{size_k}',
        f'e{num_experts}',
        f'dt{compute_dtype}',
        f'gt{gemm_type}',
        f"bm{cfg['block_m']}",
        f"bn{cfg['block_n']}",
        f"bk{cfg['block_k']}",
        f"wp{cfg['warp_shape'][0]}x{cfg['warp_shape'][1]}x{cfg['warp_shape'][2]}",
        f"sk{int(cfg['use_stream_k'])}",
        f"stages{cfg['num_stages']}",
        f"ctas{cfg['num_ctas_per_sm']}",
        f"tma{int(cfg['use_tma_a'])}{int(cfg['use_tma_b'])}{int(cfg['use_tma_c'])}{int(cfg['use_tma_bs'])}",
        f"mbar{int(cfg['use_mbarrier'])}",
        f"wspec{int(cfg['use_warp_spec'])}",
        f"f16acc{int(cfg['use_f16_accum'])}",
        f"ro{int(cfg.get('reduce_overlap_last_stage_only', False))}"
        ] if _SM_VERSION == 120 else [
        f"hv{m['humming_version']}",
        f'n{size_n}',
        f'k{size_k}',
        f'e{num_experts}',
        f'dt{compute_dtype}',
        f'gt{gemm_type}',
        f"bm{cfg['block_m']}",
        f"bn{cfg['block_n']}",
        f"bk{cfg['block_k']}",
        f"wp{cfg['warp_shape'][0]}x{cfg['warp_shape'][1]}x{cfg['warp_shape'][2]}",
        f"sk{int(cfg['use_stream_k'])}",
        f"stages{cfg['num_stages']}",
        f"ctas{cfg['num_ctas_per_sm']}",
        f"tma{int(cfg['use_tma_a'])}{int(cfg['use_tma_b'])}{int(cfg['use_tma_c'])}{int(cfg['use_tma_bs'])}",
        f"mbar{int(cfg['use_mbarrier'])}",
        f"wspec{int(cfg['use_warp_spec'])}",
        f"f16acc{int(cfg['use_f16_accum'])}"
    ]
    return '_'.join(parts)

def _config_identity(cfg: Dict) -> tuple:
    """Return a hashable identity tuple for dedup by final config values."""
    return (
        cfg['block_m'],
        cfg['block_n'],
        cfg['block_k'],
        tuple(cfg['warp_shape']),
        cfg['use_stream_k'],
        cfg['num_stages'],
        cfg['num_ctas_per_sm'],
        cfg['use_tma_a'],
        cfg['use_tma_b'],
        cfg['use_tma_c'],
        cfg['use_tma_bs'],
        cfg['use_mbarrier'],
        cfg['use_warp_spec'],
        cfg['use_f16_accum'],
        cfg.get('reduce_overlap_last_stage_only', False)
        ) if _SM_VERSION == 120 else (
        cfg['block_m'],
        cfg['block_n'],
        cfg['block_k'],
        tuple(cfg['warp_shape']),
        cfg['use_stream_k'],
        cfg['num_stages'],
        cfg['num_ctas_per_sm'],
        cfg['use_tma_a'],
        cfg['use_tma_b'],
        cfg['use_tma_c'],
        cfg['use_tma_bs'],
        cfg['use_mbarrier'],
        cfg['use_warp_spec'],
        cfg['use_f16_accum']
    )

def _normalize_config(cfg: Dict, min_m: int, max_m: int, compute_dtype: int=0) -> Dict:
    """Extract a normalized config dict from a heuristic config entry."""
    if _SM_VERSION == 120:
        use_tma_agg = bool(cfg.get('use_tma', False))
        if compute_dtype == 2:
            use_tma_agg = False
        normalized = {
            'min_shape_m': min_m,
            'max_shape_m': max_m,
            'block_m': cfg['block_shape'][0],
            'block_n': cfg['block_shape'][1],
            'block_k': cfg['block_shape'][2],
            'warp_shape': list(cfg['warp_shape']),
            'use_stream_k': cfg['use_stream_k'],
            'num_stages': cfg['num_stages'],
            'num_ctas_per_sm': cfg.get('num_ctas_per_sm', 1),
            'use_tma_a': cfg.get('use_tma_a', use_tma_agg),
            'use_tma_b': cfg.get('use_tma_b', use_tma_agg),
            'use_tma_c': cfg.get('use_tma_c', use_tma_agg),
            'use_tma_bs': cfg.get('use_tma_bs', use_tma_agg),
            'use_mbarrier': cfg.get('use_mbarrier', False),
            'use_warp_spec': cfg.get('use_warp_spec', False),
            'use_f16_accum': cfg.get('use_f16_accum', False),
            'reduce_overlap_last_stage_only': cfg.get('reduce_overlap_last_stage_only', False)
        }
        if normalized[
            'use_warp_spec'
            ] or any(
            (normalized[k] for k in ('use_tma_a', 'use_tma_b', 'use_tma_c', 'use_tma_bs'))
        ):
            normalized['use_mbarrier'] = True
        return normalized
    else:
        return {
            'min_shape_m': min_m,
            'max_shape_m': max_m,
            'block_m': cfg['block_shape'][0],
            'block_n': cfg['block_shape'][1],
            'block_k': cfg['block_shape'][2],
            'warp_shape': list(cfg['warp_shape']),
            'use_stream_k': cfg['use_stream_k'],
            'num_stages': cfg['num_stages'],
            'num_ctas_per_sm': cfg.get('num_ctas_per_sm', 1),
            'use_tma_a': cfg.get('use_tma_a', False),
            'use_tma_b': cfg.get('use_tma_b', False),
            'use_tma_c': cfg.get('use_tma_c', False),
            'use_tma_bs': cfg.get('use_tma_bs', False),
            'use_mbarrier': cfg.get('use_mbarrier', False),
            'use_warp_spec': cfg.get('use_warp_spec', False),
            'use_f16_accum': cfg.get('use_f16_accum', False)
        }

def _fix_block_k_divisibility(cfg: Dict, size_k: int, compute_dtype: int) -> Optional[Dict]:
    """Ensure block_k divides size_k, fixing the config in-place if needed.

    This is a fallback (兜底) for heuristic configs whose block_k does not divide
    size_k.  The generic Sm90Heuristics.get_config1 (used on H200, where the
    "H20"-specific heuristic is not selected) lacks a K-divisibility while-loop
    in its N>4096 branch, so for FP8 small-K large-N shapes (e.g. K=384) it can
    produce block_k=256 even though 384 % 256 != 0.  Such kernels are unusable
    (the WGMMA loop iterates block_k/warp_k times assuming K is a multiple of
    block_k) and fail to compile, leaving no valid kernel for the affected
    M-range at runtime.

    Fix strategy (mirrors Sm90H20Heuristics' while-loop at sm90_h20.py:196-199):
      - Halve block_k until size_k % block_k == 0.
      - Set warp_shape[2] to 512 // a_num_bits if it no longer divides block_k.
      - If block_k cannot be made to divide size_k (would drop below min warp_k),
        return None to signal the caller to drop this config.
    """
    a_num_bits = 8 if compute_dtype == 1 else 4 if compute_dtype == 2 else 16
    min_warp_k = 512 // a_num_bits
    bk = cfg['block_k']
    if size_k % bk == 0:
        return cfg
    new_bk = bk
    while size_k % new_bk != 0:
        new_bk = new_bk // 2
        if new_bk < min_warp_k:
            return None
    cfg = dict(cfg)
    cfg['block_k'] = new_bk
    wk = cfg['warp_shape'][2]
    if new_bk % wk != 0:
        wk = min_warp_k
        cfg['warp_shape'] = [cfg['warp_shape'][0], cfg['warp_shape'][1], wk]
    return cfg

def _apply_override(
    base: Dict,
    stream_k_override=None,
    block_n_override=None,
    stages_override=None,
    block_k_override=None,
    num_ctas_per_sm_override=None
) -> Dict:
    """Apply override fields to a base config, returning a new config dict."""
    result = dict(base)
    result['warp_shape'] = list(base['warp_shape'])
    if stream_k_override is not None:
        result['use_stream_k'] = stream_k_override
    if block_n_override is not None:
        result['block_n'] = block_n_override
        result['warp_shape'][1] = min(base['warp_shape'][1], block_n_override // 4)
    if stages_override is not None:
        result['num_stages'] = stages_override
    if block_k_override is not None:
        result['block_k'] = block_k_override
        result['warp_shape'] = [result['warp_shape'][0], result['warp_shape'][1], block_k_override]
    if num_ctas_per_sm_override is not None:
        result['num_ctas_per_sm'] = num_ctas_per_sm_override
    return result

def _validate_config(
    cfg: Dict,
    size_n: int,
    size_k: int,
    num_experts: int,
    compute_dtype: int,
    gemm_type: int
) -> bool:
    """Validate a config by constructing HummingKernel (monkey-patched, no CUDA)."""
    m = _import_humming()
    if _SM_VERSION == 120:
        if compute_dtype == 2 and (cfg['use_tma_a'] or cfg['use_tma_b'] or cfg['use_tma_c'] or cfg['use_tma_bs']):
            return False
        try:
            a_dtype, use_fused_e8m0_scale, weight_scale_type = _get_dtype_config(compute_dtype)
            gemm_type_map = {1: m['GemmType'].INDEXED, 2: m['GemmType'].GROUPED_CONTIGUOUS}
            kernel = m[
                'HummingKernel'
                ](
                shape_n=size_n,
                shape_k=size_k,
                num_experts=num_experts,
                b_dtype=m['dtypes'].float4e2m1,
                a_dtype=a_dtype,
                c_dtype=m['dtypes'].bfloat16,
                bs_dtype=m['dtypes'].float8e8m0,
                weight_scale_group_size=32,
                weight_scale_type=weight_scale_type,
                has_zero_point=False,
                has_bias=False,
                mma_type=_mma_type(m, compute_dtype),
                use_fused_e8m0_scale=use_fused_e8m0_scale,
                gemm_type=gemm_type_map[gemm_type],
                block_shape=(cfg['block_m'], cfg['block_n'], cfg['block_k']),
                warp_shape=tuple(cfg['warp_shape']),
                use_stream_k=cfg['use_stream_k'],
                num_stages=cfg['num_stages'],
                num_ctas_per_sm=cfg['num_ctas_per_sm'],
                use_f16_accum=cfg['use_f16_accum'],
                use_tma=bool(cfg['use_tma_a'] or cfg['use_tma_b'] or cfg['use_tma_c'] or cfg['use_tma_bs']),
                use_tma_a=cfg['use_tma_a'],
                use_tma_b=cfg['use_tma_b'],
                use_tma_c=cfg['use_tma_c'],
                use_tma_bs=cfg['use_tma_bs'],
                use_mbarrier=cfg['use_mbarrier'],
                use_warp_spec=cfg['use_warp_spec'],
                reduce_overlap_last_stage_only=cfg.get('reduce_overlap_last_stage_only', False),
                **_fp4_kernel_kwargs(compute_dtype, gemm_type)
            )
            if compute_dtype in (1, 2):
                # Avoid compiling variants that cannot fit SM120's 99 KiB
                # opt-in shared-memory budget. ELF metadata is still validated
                # by the C++ loader after compilation.
                from humming.utils.smem import estimate_smem_size_layer
                smem = estimate_smem_size_layer(
                    kernel, tuple(kernel.block_shape), gemm_type_map[gemm_type],
                    kernel.num_stages, warp_shape=tuple(kernel.warp_shape),
                    use_mbarrier=kernel.use_mbarrier, use_warp_spec=kernel.use_warp_spec)
                if smem > 99 * 1024:
                    return False
            return True
        except Exception:
            return False
    else:
        try:
            a_dtype, use_fused_e8m0_scale, weight_scale_type = _get_dtype_config(compute_dtype)
            gemm_type_map = {1: m['GemmType'].INDEXED, 2: m['GemmType'].GROUPED_CONTIGUOUS}
            kernel = m[
                'HummingKernel'
                ](
                shape_n=size_n,
                shape_k=size_k,
                num_experts=num_experts,
                b_dtype=m['dtypes'].float4e2m1,
                a_dtype=a_dtype,
                c_dtype=m['dtypes'].bfloat16,
                bs_dtype=m['dtypes'].float8e8m0,
                weight_scale_group_size=32,
                weight_scale_type=weight_scale_type,
                has_zero_point=False,
                has_bias=False,
                mma_type=m['MmaType'].WGMMA,
                use_fused_e8m0_scale=use_fused_e8m0_scale,
                gemm_type=gemm_type_map[gemm_type],
                block_shape=(cfg['block_m'], cfg['block_n'], cfg['block_k']),
                warp_shape=tuple(cfg['warp_shape']),
                use_stream_k=cfg['use_stream_k'],
                num_stages=cfg['num_stages'],
                num_ctas_per_sm=cfg['num_ctas_per_sm'],
                use_f16_accum=cfg['use_f16_accum'],
                use_tma=bool(cfg['use_tma_a'] or cfg['use_tma_b'] or cfg['use_tma_c'] or cfg['use_tma_bs']),
                use_tma_a=cfg['use_tma_a'],
                use_tma_b=cfg['use_tma_b'],
                use_tma_c=cfg['use_tma_c'],
                use_tma_bs=cfg['use_tma_bs'],
                use_mbarrier=cfg['use_mbarrier'],
                use_warp_spec=cfg['use_warp_spec']
            )
            return True
        except Exception:
            return False

def _inject_gemm2_configs(
    heuristic_configs: list,
    size_n: int,
    size_k: int,
    compute_dtype: int,
    num_experts: int
) -> list:
    if _SM_VERSION == 120:
        "Inject stream-K/bn=256 GEMM2 candidates for small-K large-N shapes.\n\n    Historical note: this is a 0.1.5-era patch — back then the heuristic gave\n    small-K large-N GEMM2 only stream_k=false + block_n=128 configs, so hand\n    tuned S3+bn256+stream-K variants were injected (migrated from C++\n    QueryKernelConfigs, humming_jit_compiler.cpp:850-873).\n\n    On humming 0.1.13 the premise survives only for W4A8 (compute_dtype==1):\n    sm90 routes 8-bit activations through the plain seed path and sm120 uses\n    the base-class heuristic (base.py:238 turns stream-K off for K<=1024,\n    block_n stays 128), so the injected combos are still additive there.\n\n    W4A16 (compute_dtype==0) skips injection: 0.1.13 covers it natively and\n    better — sm90 select_indexed_a16 (sm90_policies.py: bn=512 wide tile for\n    K<=512/N>=2048, half-K / split-N-widen-K transforms, ctas_per_sm 2/3\n    residency tuning) and sm120 get_base_config's bn=256 wide tile plus\n    _use_m_tile.  Injecting bn∈{128,256} variants on top would only bloat the\n    candidate space.  W4A4 (compute_dtype==2, GROUPED_CONTIGUOUS) keeps the\n    injection: at these shapes its heuristic (post same-value dedup) leaves\n    M∈(2,3680] without range-covered candidates, which the injected\n    [1,3072] configs provide.\n\n    Heuristic candidates are never dropped (the 0.1.5-era pre-filter that\n    deleted configs with max_shape_m <= 3072 used to throw away 0.1.13's\n    improved small-M candidates, which the local bn∈{128,256} variant space\n    cannot reconstruct).  Injected configs are dedup-merged on top; the\n    profiler arbitrates at runtime — extra candidates cost one-time JIT\n    compile only, with the search cache as backstop.\n\n    For each injected block_m, inherit the correct block_k, num_ctas_per_sm,\n    warp_shape, and tma flags from the heuristic config with that block_m.\n    Fall back to querying get_config for block_m values not in heuristic configs.\n\n    W4A16 (compute_dtype == 0) skips injection: humming 0.1.13's\n    select_indexed_a16 policy already covers this space natively (and better —\n    wide bn=512/bk=64 tiles, CTA-residency-based num_ctas tuning, stream-K\n    disabled when tiles >= num_sms).  Running the injection's filter (which\n    drops heuristic configs with max_shape_m <= 3072) would only remove those\n    upstream candidates.  W4A8 has no indexed-A16 policy upstream (8-bit\n    activations take the plain seed path), so the injection still adds value.\n    "
    else:
        "Inject optimized configs for GEMM2 small-K large-N shapes (W4A8 only).\n\n    Migrated from C++ QueryKernelConfigs (humming_jit_compiler.cpp:850-873).\n    The Python heuristic disables stream-K for K<=1024 and uses block_n=128 only\n    in the shape_n<=4096 && block_m<=64 branch (bn=256 otherwise).  For GEMM2's\n    (small K, large N) shape at small-medium M, the injection provides additional\n    S3 + stream-K + K-divisible block_k combinations the heuristic may not.\n\n    For each injected block_m, inherit the correct block_k, num_ctas_per_sm,\n    warp_shape, and tma flags from the heuristic config with that block_m.\n    Fall back to querying get_config for block_m values not in heuristic configs.\n\n    W4A16 (compute_dtype == 0) skips injection: humming 0.1.13's\n    select_indexed_a16 policy already covers this space natively (and better —\n    wide bn=512/bk=64 tiles, CTA-residency-based num_ctas tuning, stream-K\n    disabled when tiles >= num_sms).  Running the injection's filter (which\n    drops heuristic configs with max_shape_m <= 3072) would only remove those\n    upstream candidates.  W4A8 has no indexed-A16 policy upstream (8-bit\n    activations take the plain seed path), so the injection still adds value.\n    "
    if _SM_VERSION == 120:
        if compute_dtype == 0:
            return heuristic_configs
    elif compute_dtype != 1:
        return heuristic_configs
    if not (size_k <= 512 and size_n >= 4096):
        return heuristic_configs
    if _SM_VERSION == 120:
        pass
    else:
        filtered = [c for c in heuristic_configs if c['max_shape_m'] > 3072]
    bm_to_config = {}
    for c in heuristic_configs:
        bm = c['block_m']
        if bm not in bm_to_config:
            bm_to_config[bm] = c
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
    gemm_type = (
        m['GemmType'].GROUPED_CONTIGUOUS if compute_dtype == 2 else m['GemmType'].INDEXED
        ) if _SM_VERSION == 120 else m[
        'GemmType'
    ].INDEXED

    def _get_base_for_bm(bm):
        """Get a base config for the given block_m, querying heuristic if needed."""
        if bm in bm_to_config:
            return bm_to_config[bm]
        cfg = m[
            'get_heuristics_class'
            ](
            sm_version=_SM_VERSION
            ).get_config(
            meta,
            shape_m=bm,
            gemm_type=gemm_type
            ) if _SM_VERSION == 120 else m[
            'get_heuristics_class'
            ](
            ).get_config(
            meta,
            shape_m=bm,
            gemm_type=gemm_type
        )
        c = _normalize_config(cfg, 0, 0, compute_dtype) if _SM_VERSION == 120 else _normalize_config(cfg, 0, 0)
        c['block_m'] = bm
        c['warp_shape'][0] = bm
        return c
    max_bk_for_dtype = 128 if _SM_VERSION == 120 else 64 if compute_dtype == 0 else 128
    optimal_bk = None
    for bk in [256, 128, 64]:
        if bk > max_bk_for_dtype:
            continue
        if size_k % bk == 0 and size_k // bk >= 4:
            optimal_bk = bk
            break
    injected = []
    for bm in [8, 64]:
        c = _apply_override(
            _get_base_for_bm(bm),
            stream_k_override=True,
            block_n_override=256,
            stages_override=3,
            block_k_override=optimal_bk
        )
        c['min_shape_m'] = 1
        c['max_shape_m'] = 384
        injected.append(c)
    for bm in [16, 32, 64]:
        c = _apply_override(
            _get_base_for_bm(bm),
            stream_k_override=True,
            block_n_override=256,
            stages_override=3,
            block_k_override=optimal_bk
        )
        c['min_shape_m'] = 385
        c['max_shape_m'] = 1536
        injected.append(c)
    for bm in [48, 64]:
        c = _apply_override(
            _get_base_for_bm(bm),
            stream_k_override=True,
            block_n_override=256,
            stages_override=3,
            block_k_override=optimal_bk
        )
        c['min_shape_m'] = 1537
        c['max_shape_m'] = 3072
        injected.append(c)
    if _SM_VERSION == 120:
        heuristic_identities = {_config_identity(c) for c in heuristic_configs}
        merged = list(heuristic_configs)
        for c in injected:
            if _config_identity(c) not in heuristic_identities:
                merged.append(c)
        return merged
    else:
        return filtered + injected

def _generate_variants(
    heuristic_configs: list,
    size_n: int,
    size_k: int,
    compute_dtype: int,
    hard_cap: int=72
) -> list:
    """Generate variant configs to expand the candidate space.

    Migrated from C++ QueryKernelConfigs (humming_jit_compiler.cpp:888-974).
    For each heuristic config, generate variants by overriding dimensions
    the heuristic may have chosen suboptimally for H20.
    """
    all_configs = list(heuristic_configs)
    seen_identities = {_config_identity(c) for c in all_configs}
    if _SM_VERSION == 120:
        for base in heuristic_configs:
            variants = []
            if not base['use_stream_k']:
                variants.append(_apply_override(base, stream_k_override=True))
            variants.append(_apply_override(base, block_n_override=256))
            variants.append(_apply_override(base, block_n_override=128))
            for stages in [2, 3, 4, 5]:
                variants.append(_apply_override(base, stages_override=stages))
            if compute_dtype == 1 and size_k > 64 and (size_k % 64 == 0):
                variants.append(_apply_override(base, block_k_override=64))
            for ctas in [1, 2, 3, 4]:
                variants.append(_apply_override(base, num_ctas_per_sm_override=ctas))
            variants.append(_apply_override(base, stages_override=4, block_n_override=256))
            variants.append(_apply_override(base, stages_override=5, num_ctas_per_sm_override=2))
            if compute_dtype == 1 and size_k > 64 and (size_k % 64 == 0):
                variants.append(_apply_override(base, stages_override=3, block_k_override=64))
            if compute_dtype == 1 and size_k > 64 and (size_k % 64 == 0):
                variants.append(_apply_override(base, stages_override=4, block_k_override=64))
                variants.append(_apply_override(base, stages_override=5, block_k_override=64))
            if compute_dtype == 1 and size_k >= 128 and (size_k % 128 == 0):
                variants.append(_apply_override(base, block_n_override=256, block_k_override=128))
            if compute_dtype == 1 and size_k >= 128 and (size_k % 128 == 0):
                variants.append(_apply_override(base, stages_override=3, block_k_override=128))
            variants.append(_apply_override(base, stages_override=3, num_ctas_per_sm_override=2))
            variants.append(_apply_override(base, stages_override=3, num_ctas_per_sm_override=3))
            for v in variants:
                v['min_shape_m'] = 1
                v['max_shape_m'] = 2 ** 63 - 1
            for v in variants:
                identity = _config_identity(v)
                if identity not in seen_identities:
                    seen_identities.add(identity)
                    all_configs.append(v)
    else:
        for base in heuristic_configs:
            variants = []
            if not base['use_stream_k']:
                variants.append(_apply_override(base, stream_k_override=True))
            variants.append(_apply_override(base, block_n_override=256))
            variants.append(_apply_override(base, block_n_override=128))
            for stages in [3, 4, 5]:
                variants.append(_apply_override(base, stages_override=stages))
            if compute_dtype == 1 and size_k > 64 and (size_k % 64 == 0):
                variants.append(_apply_override(base, block_k_override=64))
            for ctas in [1, 2, 3, 4]:
                variants.append(_apply_override(base, num_ctas_per_sm_override=ctas))
            variants.append(_apply_override(base, stages_override=4, block_n_override=256))
            variants.append(_apply_override(base, stages_override=5, num_ctas_per_sm_override=2))
            if compute_dtype == 1 and size_k > 64 and (size_k % 64 == 0):
                variants.append(_apply_override(base, stages_override=3, block_k_override=64))
            if compute_dtype == 1 and size_k > 64 and (size_k % 64 == 0):
                variants.append(_apply_override(base, stages_override=4, block_k_override=64))
                variants.append(_apply_override(base, stages_override=5, block_k_override=64))
            if compute_dtype == 1 and size_k >= 128 and (size_k % 128 == 0):
                variants.append(_apply_override(base, block_n_override=256, block_k_override=128))
            if compute_dtype == 1 and size_k >= 128 and (size_k % 128 == 0):
                variants.append(_apply_override(base, stages_override=3, block_k_override=128))
            variants.append(_apply_override(base, stages_override=3, num_ctas_per_sm_override=2))
            variants.append(_apply_override(base, stages_override=3, num_ctas_per_sm_override=3))
            for v in variants:
                v['min_shape_m'] = 1
                v['max_shape_m'] = 2 ** 63 - 1
            for v in variants:
                identity = _config_identity(v)
                if identity not in seen_identities:
                    seen_identities.add(identity)
                    all_configs.append(v)
    large_base = max(heuristic_configs, key=lambda c: c['block_m'])
    if large_base['block_m'] >= 152:
        large_bm_combos = [
            (200, 256, 3, 1),
            (200, 128, 3, 1),
            (200, 128, 4, 1),
            (200, 128, 5, 1),
            (224, 128, 3, 1),
            (224, 128, 4, 1),
            (256, 128, 3, 1),
            (256, 128, 4, 1),
            (200, 128, 3, 2),
            (200, 128, 4, 2),
            (224, 128, 3, 2)
        ]
        for target_bm, bn, stages, ctas in large_bm_combos:
            bm_base = dict(large_base)
            bm_base['warp_shape'] = list(large_base['warp_shape'])
            bm_base['block_m'] = target_bm
            bm_base['warp_shape'][0] = target_bm
            v = _apply_override(bm_base, block_n_override=bn, stages_override=stages, num_ctas_per_sm_override=ctas)
            v['min_shape_m'] = 1
            v['max_shape_m'] = 2 ** 63 - 1
            identity = _config_identity(v)
            if identity not in seen_identities:
                seen_identities.add(identity)
                all_configs.append(v)
    missing_bm_values = [16, 24, 32, 48, 64, 96, 128]
    for target_bm in missing_bm_values:
        if target_bm >= large_base['block_m']:
            continue
        bm_base = dict(large_base)
        bm_base['warp_shape'] = list(large_base['warp_shape'])
        bm_base['block_m'] = target_bm
        bm_base['warp_shape'][0] = target_bm
        for stages, ctas in [(3, 1), (3, 2), (4, 1), (5, 1)]:
            v = _apply_override(bm_base, stages_override=stages, num_ctas_per_sm_override=ctas)
            v['min_shape_m'] = 1
            v['max_shape_m'] = 2 ** 63 - 1
            identity = _config_identity(v)
            if identity not in seen_identities:
                seen_identities.add(identity)
                all_configs.append(v)
    if _SM_VERSION == 120 and compute_dtype == 1:
        # INDEXED FP8 inherits an SM89 seed. Explore both scheduling directions
        # and warp-K independently: BK128/WK64 splits K across warps, whereas
        # WK128 eliminates that reduction. Keep SM90 and the other dtypes' policy.
        fp8_variants = []
        for base in heuristic_configs:
            if base['block_k'] > 128:
                continue
            for sk in (False, True):
                for wk in (64, base['block_k']):
                    v = _apply_override(base, stream_k_override=sk)
                    v['warp_shape'][2] = wk
                    fp8_variants.append(v)
        # These wide-N / large-M shapes were validated on sm120a. They remain
        # candidates: the profiler decides separately for each GEMM and bucket.
        for bm, bn, bk, wn, stages in ((16, 256, 64, 32, 3),
                                       (64, 512, 64, 64, 3),
                                       (80, 256, 128, 32, 3),
                                       (96, 256, 128, 32, 3),
                                       (112, 256, 128, 32, 3),
                                       (128, 256, 128, 32, 2)):
            if size_n % bn or size_k % bk:
                continue
            for sk in (False, True):
                v = dict(heuristic_configs[0])
                v.update(block_m=bm, block_n=bn, block_k=bk,
                         warp_shape=[bm, wn, bk], use_stream_k=sk,
                         num_stages=stages, num_ctas_per_sm=1,
                         use_tma_a=False, use_tma_b=False, use_tma_c=False,
                         use_tma_bs=False, use_mbarrier=False, use_warp_spec=False)
                fp8_variants.append(v)
        for v in fp8_variants:
            v['min_shape_m'], v['max_shape_m'] = 1, 2 ** 63 - 1
            identity = _config_identity(v)
            if identity not in seen_identities:
                seen_identities.add(identity)
                all_configs.append(v)
        # BM16/BK256 is valid in the upstream small-M heuristic range, but
        # unbounded extensions can fault on a large real GEMM2 workload.
        all_configs = all_configs[:len(heuristic_configs)] + [
            c for c in all_configs[len(heuristic_configs):]
            if not (c['block_m'] == 16 and c['block_k'] == 256)]
    if _SM_VERSION == 120 and compute_dtype == 2:
        # MXFP4 GROUPED_CONTIGUOUS has per-32 scales on both operands and
        # physically grouped rows. Explore wider N, deeper K and grouped M tiles;
        # INDEXED FP8's small-M/BK64 recipes do not apply to this data plane.
        for bm in (16, 32, 64, 96, 112, 128):
            for bn in (128, 256, 512):
                for bk in (128, 256):
                    if size_n % bn or size_k % bk or (bm == 16 and bk == 256):
                        continue
                    for sk in (False, True):
                        for stages in (2, 3):
                            v = dict(heuristic_configs[0])
                            v.update(block_m=bm, block_n=bn, block_k=bk,
                                     warp_shape=[bm, 32 if bn < 512 else 64, 128],
                                     use_stream_k=sk, num_stages=stages, num_ctas_per_sm=1,
                                     use_tma_a=False, use_tma_b=False, use_tma_c=False,
                                     use_tma_bs=False, use_mbarrier=False, use_warp_spec=False,
                                     min_shape_m=1, max_shape_m=2 ** 63 - 1)
                            identity = _config_identity(v)
                            if identity not in seen_identities:
                                seen_identities.add(identity)
                                all_configs.append(v)
    return all_configs[len(heuristic_configs):]

def _cmd_query_configs(args):
    global _SM_VERSION
    _SM_VERSION = args.sm_version
    query_gemm_type = _query_gemm_type(args.compute_dtype, args.gemm_type)
    try:
        m = _import_humming()
        _monkey_patch_kernel_runtime()
        a_dtype, use_fused_e8m0_scale, _weight_scale_type_unused = _get_dtype_config(args.compute_dtype)
        weight_scale_type = m['WeightScaleType'].GROUP
        meta = _build_layer_meta(args, a_dtype, use_fused_e8m0_scale, weight_scale_type)
        configs = m[
            'get_heuristics_class'
            ](
            sm_version=_SM_VERSION
            ).get_configs(
            meta,
            gemm_type={1: m['GemmType'].INDEXED, 2: m['GemmType'].GROUPED_CONTIGUOUS}[query_gemm_type]
            ) if _SM_VERSION == 120 else m[
            'get_heuristics_class'
            ](
            ).get_configs(
            meta,
            gemm_type=m['GemmType'].INDEXED
        )
        heuristic_configs = []
        for entry in configs:
            min_m, max_m, cfg = (entry[0], entry[1], entry[2])
            if _SM_VERSION == 120:
                heuristic_configs.append(_normalize_config(cfg, min_m, max_m, args.compute_dtype))
            else:
                heuristic_configs.append(_normalize_config(cfg, min_m, max_m))
        seen = set()
        deduped_heuristic = []
        for c in heuristic_configs:
            identity = _config_identity(c)
            if identity not in seen:
                seen.add(identity)
                deduped_heuristic.append(c)
        heuristic_configs = deduped_heuristic
        heuristic_configs = heuristic_configs if args.compute_dtype == 2 and query_gemm_type == 1 else _inject_gemm2_configs(
            heuristic_configs,
            args.size_n,
            args.size_k,
            args.compute_dtype,
            args.num_experts
        )
        if _SM_VERSION == 120:
            twins = []
            for c in heuristic_configs:
                if not (c['use_tma_b'] or c['use_tma_bs']):
                    continue
                t = dict(c)
                t['use_tma_a'] = False
                t['use_tma_c'] = False
                t['use_tma_b'] = False
                t['use_tma_bs'] = False
                if not t['use_warp_spec']:
                    t['use_mbarrier'] = False
                twins.append(t)
            heuristic_configs.extend(twins)
            fixed_heuristic = []
            for c in heuristic_configs:
                fixed = _fix_block_k_divisibility(c, args.size_k, args.compute_dtype)
                if fixed is not None:
                    fixed_heuristic.append(fixed)
            heuristic_configs = fixed_heuristic
        extend_configs = _generate_variants(heuristic_configs, args.size_n, args.size_k, args.compute_dtype)
        if _SM_VERSION == 120 and args.compute_dtype == 2 and query_gemm_type == 1:
            # The upstream indexed FP4 table can have small-K gaps and a
            # bounded final range. Cover them even with extension disabled.
            ranges = sorted((c['min_shape_m'], c['max_shape_m']) for c in heuristic_configs)
            covered = 0
            for low, high in ranges + [(2 ** 63 - 1, 2 ** 63 - 1)]:
                if low > covered + 1:
                    fallback = dict(heuristic_configs[-1])
                    fallback.update(min_shape_m=covered + 1, max_shape_m=low - 1,
                                    block_m=64, block_n=128, block_k=128,
                                    warp_shape=[64, 32, 128], num_stages=2,
                                    use_stream_k=False)
                    heuristic_configs.append(fallback)
                covered = max(covered, high)
            # BF16 stream-K partial sums can cross FP4 rounding boundaries in
            # the subsequent SiLU quantizer. Use unsplit native defaults;
            # profiling can still explore stream-K extensions.
            for cfg in heuristic_configs:
                cfg['use_stream_k'] = False
            extend_configs = [c for c in extend_configs
                              if not (c['block_m'] == 16 and c['block_k'] == 256)]
        valid_extend = []
        for cfg in extend_configs:
            if _SM_VERSION == 120:
                if _validate_config(
                    cfg,
                    args.size_n,
                    args.size_k,
                    args.num_experts,
                    args.compute_dtype,
                    query_gemm_type
                ):
                    valid_extend.append(cfg)
            elif _validate_config(cfg, args.size_n, args.size_k, args.num_experts, args.compute_dtype, 1):
                valid_extend.append(cfg)
        extend_configs = valid_extend
        for cfg in heuristic_configs:
            cfg[
                'cache_key'
                ] = _make_cache_key(
                cfg,
                args.size_n,
                args.size_k,
                args.num_experts,
                args.compute_dtype,
                query_gemm_type
                ) if _SM_VERSION == 120 else _make_cache_key(
                cfg,
                args.size_n,
                args.size_k,
                args.num_experts,
                args.compute_dtype,
                1
            )
            cfg['is_heuristic'] = True
        for cfg in extend_configs:
            cfg[
                'cache_key'
                ] = _make_cache_key(
                cfg,
                args.size_n,
                args.size_k,
                args.num_experts,
                args.compute_dtype,
                query_gemm_type
                ) if _SM_VERSION == 120 else _make_cache_key(
                cfg,
                args.size_n,
                args.size_k,
                args.num_experts,
                args.compute_dtype,
                1
            )
            cfg['is_heuristic'] = False
        print(json.dumps({'heuristic_configs': heuristic_configs, 'extend_configs': extend_configs}))
    except Exception as e:
        sys.stderr.write(f'Warning: humming heuristic query failed: {e}\n')
        sys.stderr.write('Falling back to default configs\n')
        fallback_cfgs = []
        if _SM_VERSION == 120:
            if args.compute_dtype == 2:
                for bm, min_m, max_m in [(64, 1, 64), (128, 65, 1073741824)]:
                    cfg = {
                        'cache_key': '',
                        'is_heuristic': True,
                        'min_shape_m': min_m,
                        'max_shape_m': max_m,
                        'block_m': bm,
                        'block_n': 128,
                        'block_k': 128,
                        'warp_shape': [bm, 32, 128],
                        'use_stream_k': True,
                        'num_stages': 2,
                        'num_ctas_per_sm': 1,
                        'use_tma_a': False,
                        'use_tma_b': False,
                        'use_tma_c': False,
                        'use_tma_bs': False,
                        'use_mbarrier': False,
                        'use_warp_spec': False,
                        'use_f16_accum': False,
                        'reduce_overlap_last_stage_only': False
                    }
                    cfg[
                        'cache_key'
                        ] = _make_cache_key(
                        cfg,
                        args.size_n,
                        args.size_k,
                        args.num_experts,
                        args.compute_dtype,
                        query_gemm_type
                    )
                    fallback_cfgs.append(cfg)
            else:
                for bm, min_m, max_m in [(64, 1, 64), (128, 65, 1073741824)]:
                    cfg = {
                        'cache_key': '',
                        'is_heuristic': True,
                        'min_shape_m': min_m,
                        'max_shape_m': max_m,
                        'block_m': bm,
                        'block_n': 128,
                        'block_k': 64,
                        'warp_shape': [16, 32, 64],
                        'use_stream_k': True,
                        'num_stages': 3,
                        'num_ctas_per_sm': 1,
                        'use_tma_a': False,
                        'use_tma_b': True,
                        'use_tma_c': False,
                        'use_tma_bs': True,
                        'use_mbarrier': True,
                        'use_warp_spec': False,
                        'use_f16_accum': False,
                        'reduce_overlap_last_stage_only': False
                    }
                    cfg[
                        'cache_key'
                        ] = _make_cache_key(
                        cfg,
                        args.size_n,
                        args.size_k,
                        args.num_experts,
                        args.compute_dtype,
                        query_gemm_type
                    )
                    fallback_cfgs.append(cfg)
        else:
            for bm, min_m, max_m in [(64, 1, 64), (128, 65, 1073741824)]:
                cfg = {
                    'cache_key': '',
                    'is_heuristic': True,
                    'min_shape_m': min_m,
                    'max_shape_m': max_m,
                    'block_m': bm,
                    'block_n': 128,
                    'block_k': 64,
                    'warp_shape': [16, 32, 64],
                    'use_stream_k': True,
                    'num_stages': 3,
                    'num_ctas_per_sm': 1,
                    'use_tma_a': False,
                    'use_tma_b': False,
                    'use_tma_c': False,
                    'use_tma_bs': False,
                    'use_mbarrier': False,
                    'use_warp_spec': False,
                    'use_f16_accum': False
                }
                cfg[
                    'cache_key'
                    ] = _make_cache_key(
                    cfg,
                    args.size_n,
                    args.size_k,
                    args.num_experts,
                    args.compute_dtype,
                    1
                )
                fallback_cfgs.append(cfg)
        print(json.dumps({'heuristic_configs': fallback_cfgs, 'extend_configs': []}))

def _add_generate_batch_args(subparsers):
    p = subparsers.add_parser('generate-batch', help='Render multiple kernel .cu files in ONE python process')
    p.add_argument(
        '--manifest',
        type=str,
        required=True,
        help='JSON file: {"kernels": [{<kernel params>, "output": <path>}, ...]}'
    )
    p.add_argument(
        '--sm_version',
        type=int,
        default=90,
        choices=[90, 120],
        help='Target SM version (drives mma_type and cache key)'
    )
    return p

def _cmd_generate_batch(args):
    """Batch-render all .cu sources in one process.

    Import of torch dominates per-process cost (~10 s, ~600 MB); rendering a
    kernel takes <1 ms after the first (template cold start ~4 s).  Batching N
    configs collapses N python processes into one.
    """
    global _SM_VERSION
    _SM_VERSION = args.sm_version
    try:
        with open(args.manifest) as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f'ERROR: cannot read manifest {args.manifest}: {e}', file=sys.stderr)
        sys.exit(1)
    generated, failed = ([], [])
    for entry in manifest['kernels']:
        out_path = entry.get('output')
        if not out_path:
            failed.append({'output': '', 'error': "manifest entry missing 'output' key"})
            continue
        tmp_path = f'{out_path}.tmp.{os.getpid()}'
        try:
            _SM_VERSION = int(entry.get('sm_version', args.sm_version))
            source, _ = _render_kernel(entry)
            with open(tmp_path, 'w') as f:
                f.write(source)
            os.replace(tmp_path, out_path)
            generated.append(out_path)
        except Exception as e:
            failed.append({'output': out_path, 'error': str(e)})
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    print(json.dumps({'generated': generated, 'failed': failed}))

def main():
    parser = argparse.ArgumentParser(description='Humming kernel tool for KsanaLLM JIT compilation')
    subparsers = parser.add_subparsers(dest='subcommand', required=True)
    _add_generate_args(subparsers)
    _add_generate_batch_args(subparsers)
    _add_query_configs_args(subparsers)
    args = parser.parse_args()
    if args.subcommand == 'generate':
        _cmd_generate(args)
    elif args.subcommand == 'generate-batch':
        _cmd_generate_batch(args)
    elif args.subcommand == 'query-configs':
        _cmd_query_configs(args)
    else:
        parser.print_help()
        sys.exit(1)
if __name__ == '__main__':
    main()
