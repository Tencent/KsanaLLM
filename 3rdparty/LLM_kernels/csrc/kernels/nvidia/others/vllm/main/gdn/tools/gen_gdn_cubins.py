#!/usr/bin/env python3
# Copyright 2026 Tencent Inc. All rights reserved.
#
"""GDN cubin 生成（由 cmake 的 gdn/CMakeLists.txt 调用）。用法: python gen_gdn_cubins.py <output_dir>"""
import os
import subprocess as sp
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

GDN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # gdn/ dir
sys.path.insert(0, os.path.dirname(GDN))

from gdn.dtype_contract import STATE_DTYPE_TOKEN  # noqa: E402

OUT = None  # 由 __main__ 从命令行设定；产物平铺写入该目录
PY = sys.executable
# Qwen3.5/3.6 GDN 只跑 BF16；FP16 无调用方，不生成。
DTYPES = ("BF16",)
# spec 变体按 mtp=1..GEN_MTP_MAX 逐档生成（fused_recurrent 的 SISQ=1+mtp、conv 的
# SL=KW-1+mtp / NP2=next_pow2(SL)），产物是 mtp=0 基础集合的超集。Qwen3.5 当前
# mtp_num_hidden_layers=1；上限取 3 为后续多步 draft 预留（运行时 dims 的
# state_versions/conv_state_len 决定实际查找哪一档）。
GEN_MTP_MAX = 3
# rec state 池恒 bf16：产物名末尾的 _SSM_ 段，与 triton_wrapper.cpp 的 SSM 键一致。
SSM_TOKEN = STATE_DTYPE_TOKEN

# 几何组按 (H_key, HV, D) 去重，同一几何覆盖多个模型：
#   (16,16):  0.8B / 2B
#   (16,32):  4B / 9B / 35B-A3B
#   (16,48):  27B
#   (16,64):  122B-A10B / 307B-A17B（同几何）
# TP 切分：H_key/HV 按并行度均分；D = conv_dim = 2*H_key*128 + HV*128 为切分后本地值。
CONFIGS = {
    "0.8B_tp1": {"H_key": 16, "HV": 16, "D": 6144},
    "0.8B_tp2": {"H_key":  8, "HV":  8, "D": 3072},
    "0.8B_tp4": {"H_key":  4, "HV":  4, "D": 1536},
    "0.8B_tp8": {"H_key":  2, "HV":  2, "D":  768},
    "27B_tp1":  {"H_key": 16, "HV": 48, "D": 10240},
    "27B_tp2":  {"H_key":  8, "HV": 24, "D": 5120},
    "27B_tp4":  {"H_key":  4, "HV": 12, "D": 2560},
    "27B_tp8":  {"H_key":  2, "HV":  6, "D": 1280},
    "35B_A3B_tp1":  {"H_key": 16, "HV": 32, "D": 8192},
    "35B_A3B_tp2":  {"H_key":  8, "HV": 16, "D": 4096},
    "35B_A3B_tp4":  {"H_key":  4, "HV":  8, "D": 2048},
    "35B_A3B_tp8":  {"H_key":  2, "HV":  4, "D": 1024},
    "122B_A10B_tp1": {"H_key": 16, "HV": 64, "D": 12288},
    "122B_A10B_tp2": {"H_key":  8, "HV": 32, "D": 6144},
    "122B_A10B_tp4": {"H_key":  4, "HV": 16, "D": 3072},
    "122B_A10B_tp8": {"H_key":  2, "HV":  8, "D": 1536},
}

def _np2_statelen(sl):
    """next_power_of_2(sl); must match C++ NextPowerOfTwo."""
    return 1 << (sl - 1).bit_length()


def run(cmd, gpu_id, quiet=False):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if not quiet:
        print(f"[GPU {gpu_id}] {cmd}")
    r = sp.run(cmd, shell=True, capture_output=True, text=True, env=env)
    if r.returncode:
        print(f"FAIL [GPU {gpu_id}]: {r.stderr[-200:]}")  # errors always shown
    elif not quiet:
        out = r.stdout.strip().split("\n")
        print(out[-1] if out else "OK")
    return r.returncode == 0


# 命令 + 产物路径成对构建；cubin 文件名必须与 cubin_gen/*.py 的 kernel_name 一致。

def _path(*parts):
    return os.path.join(OUT, "".join(parts))


def _universal_cmds(dts=None):
    """与模型 config 无关的通用 cubin（rmsnorm_gated）。dts 过滤 dtype（默认全量）。"""
    cmds = []
    for dt in DTYPES:
        if dts and dt not in dts:
            continue
        # 仅 W4（launch test 与生产 prefill/decode 共用此配置；W1 无调用方）。
        for activation in ("swish", "sigmoid"):
            name = (f"rmsnorm_gated_kernel_N_128_BN_128_R_4_W_4_S_3_"
                    f"HB_0_HZ_1_NBG_1_RMS_1_ACT_{activation}_compute_type_{dt}.cubin")
            cmds.append((
                f"{PY} {GDN}/cubin_gen/rmsnorm_gated.py --output_dir {OUT} "
                f"--N 128 --BLOCK_N 128 --ROWS_PER_BLOCK 4 --num_warps 4 "
                f"--num_stages 3 --HAS_BIAS False --HAS_Z True --NORM_BEFORE_GATE True "
                f"--IS_RMS_NORM True --ACTIVATION {activation} --compute_type {dt}",
                _path(name)))
    return cmds


def _model_cmds(H_key, HV, D, mtp, dts=None):
    """模型相关 cubin（chunk 族 + GQA 族 + conv1d）。mtp>0 时含 spec 变体。dts 过滤 dtype。"""
    cmds = []
    for dt in DTYPES:
        if dts and dt not in dts:
            continue
        # chunk 族：H=HV, Hg=H_key 原生 GQA（kernel 用 i_h//(H//Hg) 索引 q/k，
        # 无需显式 repeat_interleave）。chunk_h 文件名带 gdn_ 前缀：与 KDA 集
        # 合同名 kernel 的 cubin 命名空间隔离。
        chunk_h = (
            f"gdn_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_H_{HV}_Hg_"
            f"{H_key}_K_128_V_128_BT_64_BV_64_G_1_GK_0_INIT_1_STORE_1_SAVE_"
            f"1_VL_1_W_4_S_3_H0OFF_1_compute_type_{dt}_SSM_{SSM_TOKEN}.cubin"
        )
        cmds.append((f"{PY} {GDN}/cubin_gen/chunk_h.py --output_dir {OUT} "
                     f"--H {HV} --Hg {H_key} --K 128 --V 128 --BT 64 --BV 64 --USE_G True "
                     f"--USE_GK False --USE_INITIAL_STATE True --STORE_FINAL_STATE True "
                     f"--SAVE_NEW_VALUE True --IS_VARLEN True --num_warps 4 --num_stages 3 "
                     f"--compute_type {dt}", _path(chunk_h)))
        chunk_o = (
            f"chunk_fwd_kernel_o_H_{HV}_Hg_{H_key}_K_128_V_128_BT_64_BK_64_"
            f"BV_64_G_1_VL_1_W_4_S_3_compute_type_{dt}.cubin"
        )
        cmds.append((f"{PY} {GDN}/cubin_gen/chunk_o.py --output_dir {OUT} "
                     f"--H {HV} --Hg {H_key} --K 128 --V 128 --BT 64 --BK 64 --BV 64 "
                     f"--USE_G True --IS_VARLEN True --num_warps 4 --num_stages 3 "
                     f"--compute_type {dt}", _path(chunk_o)))
        kkt = (f"chunk_scaled_dot_kkt_fwd_kernel_H_{HV}_Hg_{H_key}_K_128_BT_64_BK_64_"
               f"VL_1_G_1_W_4_S_3_compute_type_{dt}.cubin")
        cmds.append((f"{PY} {GDN}/cubin_gen/chunk_scaled_dot_kkt.py --output_dir {OUT} "
                     f"--H {HV} --Hg {H_key} --K 128 --BT 64 --BK 64 --USE_G True "
                     f"--IS_VARLEN True --num_warps 4 --num_stages 3 --compute_type {dt}",
                     _path(kkt)))
        recompute = (
            f"gdn_recompute_w_u_fwd_kernel_H_{HV}_Hg_{H_key}_K_128_V_128_"
            f"BT_64_BK_64_BV_64_VL_1_W_4_S_3_compute_type_{dt}.cubin"
        )
        cmds.append((f"{PY} {GDN}/cubin_gen/wy_fast_recompute.py --output_dir {OUT} "
                     f"--H {HV} --Hg {H_key} --K 128 --V 128 --BT 64 --BK 64 --BV 64 "
                     f"--IS_VARLEN True --num_warps 4 --num_stages 3 --compute_type {dt}",
                     _path(recompute)))
        cumsum = f"chunk_local_cumsum_scalar_kernel_B_1_H_{HV}_BT_64_REV_0_VL_1_HF_0_W_4_S_1_compute_type_{dt}.cubin"
        cmds.append((f"{PY} {GDN}/cubin_gen/chunk_local_cumsum_scalar.py --output_dir {OUT} "
                     f"--B 1 --H {HV} --BT 64 --HEAD_FIRST False --REVERSE False "
                     f"--IS_VARLEN True --num_warps 4 --num_stages 1 --compute_type {dt}",
                     _path(cumsum)))
        tril = f"merge_16x16_to_64x64_inverse_kernel_H_{HV}_BT_64_TMA_0_VL_1_DP_ieee_W_4_S_3_compute_type_{dt}.cubin"
        cmds.append((f"{PY} {GDN}/cubin_gen/solve_tril_64.py --output_dir {OUT} "
                     f"--H {HV} --BT 64 --USE_TMA False --IS_VARLEN True "
                     f"--DOT_PRECISION ieee --num_warps 4 --num_stages 3 --compute_type {dt}",
                     _path(tril)))

        # GQA 族（H=H_key, HV=HV）
        post_conv = (
            f"fused_post_conv_kernel_H_{H_key}_HV_{HV}_K_128_V_128_BK_128_"
            f"BV_128_BT_16_L2_1_GEXP_0_W_4_S_2_compute_type_{dt}.cubin"
        )
        cmds.append((f"{PY} {GDN}/cubin_gen/fused_post_conv.py --output_dir {OUT} "
                     f"--H {H_key} --HV {HV} --K 128 --V 128 --BK 128 --BV 128 "
                     f"--BLOCK_T 16 --APPLY_L2NORM True --L2NORM_EPS 1e-6 "
                     f"--OUTPUT_G_EXP False --SOFTPLUS_THRESHOLD 20.0 "
                     f"--num_warps 4 --num_stages 2 --compute_type {dt}", _path(post_conv)))
        # fused conv+post：主 kernel NSEQ=0（prior/pool 由 boundary 串行修正）
        # + boundary kernel。文件名模板与 triton_wrapper.cpp kernel_key_map_
        # 两新条目一致（键序勿动）。
        c1_main = (f"fused_conv_post_c1_kernel_H_{H_key}_HV_{HV}_K_128_V_128_BT_16_L2_1_"
                   f"GEXP_0_NSEQ_0_W_4_S_2_compute_type_{dt}.cubin")
        cmds.append((f"{PY} {GDN}/cubin_gen/fused_conv_post_c1.py --output_dir {OUT} "
                     f"--H {H_key} --HV {HV} --K 128 --V 128 --BLOCK_T 16 --NSEQ 0 "
                     f"--num_warps 4 --num_stages 2 --compute_type {dt}", _path(c1_main)))
        c1_bnd = (f"fused_conv_post_c1_boundary_kernel_H_{H_key}_HV_{HV}_K_128_V_128_BT_8_"
                  f"L2_1_W_4_S_1_compute_type_{dt}.cubin")
        cmds.append((f"{PY} {GDN}/cubin_gen/fused_conv_post_c1.py --output_dir {OUT} "
                     f"--H {H_key} --HV {HV} --K 128 --V 128 --BLOCK_T 8 --boundary "
                     f"--num_warps 4 --num_stages 1 --compute_type {dt}", _path(c1_bnd)))
        # packed_decode: SMQ = conv_dim = 2*H*K + HV*V（与生成器 dummy 的
        # mixed_qkv.stride(0) 一致）；SA/SB = 2*HV（in_proj ba 合并后 a/b 为
        # interleaved 布局，dummy 也按 --interleaved_ba 构造）。
        smq = 2 * H_key * 128 + HV * 128
        pd = (
            f"fused_recurrent_gated_delta_rule_packed_decode_kernel_SMQ_"
            f"{smq}_SA_{2 * HV}_SB_{2 * HV}_SISQ_1_H_{H_key}_HV_{HV}_K_128_"
            f"V_128_BK_128_BV_32_SPT_20_L2N_1_W_1_S_3_compute_type_"
            f"{dt}_SSM_{SSM_TOKEN}.cubin"
        )
        cmds.append((f"{PY} {GDN}/cubin_gen/packed_decode.py --output_dir {OUT} "
                     f"--B 1 --H {H_key} --HV {HV} --K 128 --V 128 --BK 128 --BV 32 "
                     f"--SOFTPLUS_THRESHOLD 20.0 --USE_QK_L2NORM_IN_KERNEL True "
                     f"--interleaved_ba True "
                     f"--num_warps 1 --num_stages 3 --compute_type {dt}", _path(pd)))
        # Generic recurrent fwd（spec-decode 路径，仅 mtp>0 时生成）。
        # SISQ = 1+mtp（烘焙 stride_indices_seq：dummy (2, SISQ) → strides (SISQ,1)）。
        if mtp > 0:
            rec = (f"fused_recurrent_gated_delta_rule_fwd_kernel_H_{H_key}_HV_{HV}_K_128_V_128_"
                   f"BK_128_BV_32_SISQ_{1 + mtp}_SIT_1_UIS_1_INP_1_IBH_0_L2N_0_VAR_1_CB_1_"
                   f"SPEC_1_KDA_0_W_1_S_3_compute_type_{dt}_SSM_{SSM_TOKEN}.cubin")
            cmds.append((f"{PY} {GDN}/cubin_gen/fused_recurrent_fwd.py --output_dir {OUT} "
                         f"--H {H_key} --HV {HV} --K 128 --V 128 --BK 128 --BV 32 "
                         f"--SISQ {1 + mtp} --num_warps 1 --num_stages 3 --compute_type {dt}",
                         _path(rec)))

        # conv1d（仅 D，decode update）。prefill conv 已由 fused_conv_post_c1 取代。
        conv_upd = (
            f"gdn_causal_conv1d_update_kernel_D_{D}_KW_4_BN_256_NP2_4_SL_3_"
            f"HB_0_SILU_1_VL_0_APC_0_SPEC_0_NULL_1_W_4_S_2_compute_type_"
            f"{dt}.cubin"
        )
        cmds.append((f"{PY} {GDN}/cubin_gen/causal_conv1d_update.py --output_dir {OUT} "
                     f"--dim {D} --KERNEL_WIDTH 4 --HAS_BIAS False --SILU_ACTIVATION True "
                     f"--IS_VARLEN False --IS_APC_ENABLED False --IS_SPEC_DECODING False "
                     f"--HAS_NULL_BLOCK True --NP2_STATELEN 4 --STATE_LEN 3 --BLOCK_N 256 "
                     f"--num_warps 4 --num_stages 2 --compute_type {dt}", _path(conv_upd)))
        if mtp > 0:
            spec_sl = 3 + mtp  # KW-1 + mtp（KW=4）
            np2 = _np2_statelen(spec_sl)
            conv_spec = (f"gdn_causal_conv1d_update_kernel_D_{D}_KW_4_BN_256_NP2_{np2}_SL_{spec_sl}_"
                         f"HB_0_SILU_1_VL_1_APC_0_SPEC_1_NULL_1_W_4_S_2_compute_type_{dt}.cubin")
            cmds.append((f"{PY} {GDN}/cubin_gen/causal_conv1d_update.py --output_dir {OUT} "
                         f"--dim {D} --KERNEL_WIDTH 4 --HAS_BIAS False --SILU_ACTIVATION True "
                         f"--IS_VARLEN True --IS_APC_ENABLED False --IS_SPEC_DECODING True "
                         f"--HAS_NULL_BLOCK True --NP2_STATELEN {np2} --STATE_LEN {spec_sl} "
                         f"--BLOCK_N 256 --num_warps 4 --num_stages 2 --compute_type {dt}",
                         _path(conv_spec)))
    return cmds


def run_cmds(cmds, name, quiet=False):
    """并行编译（round-robin GPU 分配），返回 (ok, fail) 计数。"""
    total = len(cmds)
    ngpu = len(gpu_list)
    if ngpu == 0:
        raise RuntimeError("no GPU visible (CUDA_VISIBLE_DEVICES empty)")
    workers = ngpu  # 并发限制到 GPU 数，避免 16 路同时编译
    if not quiet:
        print(f"[{name}] {total} kernels, {workers} workers, GPUs {gpu_list}")
    ok = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for i, (cmd, _) in enumerate(cmds):
            gpu = gpu_list[i % ngpu]
            futures[pool.submit(run, cmd, gpu, quiet)] = cmd
        for f in as_completed(futures):
            if f.result():
                ok += 1
    fail = total - ok
    if not quiet:
        print(f"[{name}] {ok}/{total} OK, {fail} failed")
    return ok, fail


def _kernel_complete(path):
    """cubin 与运行期必需的 json 必须都存在；json 缺失时服务在
    LoadTritonKernelJsonFile 直接 terminate。"""
    json_path = path[: -len(".cubin")] + ".json"
    return os.path.exists(path) and os.path.exists(json_path)


def _all_cmds():
    # 几何间可能共享 H/HV，chunk 族产物名相同，按路径去重防止并发写同一文件。
    cmds = _universal_cmds()
    for cfg in CONFIGS.values():
        # mtp=0 生成基础产物（与 MTP 无关的 chunk 族/GQA 族/conv 非 spec 变体）；
        # mtp=1..GEN_MTP_MAX 各档额外生成 spec 变体。基础产物在每档都会重复列出，
        # 由下方 unique 按路径去重，实际只编译一份。
        for mtp in range(0, GEN_MTP_MAX + 1):
            cmds += _model_cmds(cfg["H_key"], cfg["HV"], cfg["D"], mtp)
    unique = {}
    for cmd, path in cmds:
        unique.setdefault(path, cmd)
    return [(cmd, path) for path, cmd in unique.items()]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: gen_gdn_cubins.py <output_dir>", file=sys.stderr)
        sys.exit(2)
    OUT = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    gpu_list = [int(x.strip()) for x in cvd.split(",")]

    cmds = _all_cmds()
    _, fail = run_cmds(cmds, "gdn")
    if fail:
        print(f"[GDN] generation FAILED: {fail}/{len(cmds)} kernels did not compile")
        sys.exit(1)
    incomplete = [path for _, path in cmds if not _kernel_complete(path)]
    if incomplete:
        print(f"[GDN] generation INCOMPLETE: {len(incomplete)} expected cubins missing:")
        for path in incomplete:
            print(f"  {path}")
        sys.exit(1)
    print(f"[GDN] done: {len(cmds)} cubins in {OUT}")

