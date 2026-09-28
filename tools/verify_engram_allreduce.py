#!/usr/bin/env python3
"""Verify engram all-reduce correctness using real DeepSeek V4.1 weights.

Simulates the C++ engram module's row-sharded embedding table lookup with
NCCL all-reduce, and compares the result to a full-table reference (no TP).

Usage:
    CUDA_VISIBLE_DEVICES=6,7 python3 tools/verify_engram_allreduce.py
"""

import json
import mmap
import os
import struct
import sys

import torch
import torch.distributed as dist

MODEL_DIR = "/home/yancyliu/models/DeepSeek-V4.1-Flash"
SAFETENSOR_FILE = "model-00047-of-00048.safetensors"
LAYER_ID = 1
BLOCK_SIZE = 32


def read_safetensors_header(path):
    """Return (header_dict, data_byte_offset)."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return header, 8 + header_len


def fp8_e4m3_to_float(byte):
    """OCP FP8 E4M3 to float32 — mirrors engram_compute_test.cpp:63-70."""
    sign = -1.0 if (byte & 0x80) else 1.0
    exponent = (byte >> 3) & 0x0F
    mantissa = byte & 0x07
    if exponent == 0:
        return sign * (mantissa / 8.0) / 64.0
    return sign * (1.0 + mantissa / 8.0) * (2.0 ** (exponent - 7))


def dequantize_row(fp8_data, scale_data, head_dim):
    """Dequantize one row: e4m3 * 2^(e8m0 - 127), block_size=BLOCK_SIZE."""
    result = []
    for i in range(head_dim):
        factor = 2.0 ** (scale_data[i // BLOCK_SIZE] - 127)
        result.append(fp8_e4m3_to_float(fp8_data[i]) * factor)
    return torch.tensor(result, dtype=torch.bfloat16)


def run_rank(local_rank, world_size):
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://",
                            world_size=world_size, rank=local_rank)
    rank = dist.get_rank()
    gpu_id = torch.cuda.current_device()
    print(f"[Rank {rank}] GPU {gpu_id}", flush=True)

    safetensor_path = os.path.join(MODEL_DIR, SAFETENSOR_FILE)
    header, data_off = read_safetensors_header(safetensor_path)

    embed_key = f"layers.{LAYER_ID}.engram.embed.weight"
    scale_key = f"layers.{LAYER_ID}.engram.embed.scale"
    embed_rel = header[embed_key]["data_offsets"][0]
    scale_rel = header[scale_key]["data_offsets"][0]
    # safetensors data_offsets are relative to the data section, NOT the file start
    embed_abs = data_off + embed_rel
    scale_abs = data_off + scale_rel
    total_rows, head_dim = header[embed_key]["shape"]
    scale_dim = head_dim // BLOCK_SIZE
    row_bytes = head_dim
    scale_row_bytes = scale_dim

    print(f"[Rank {rank}] Table: {total_rows} rows x {head_dim} dim", flush=True)

    tp = world_size
    part = (total_rows + tp - 1) // tp
    row_offset = rank * part
    rows_local = min(part, total_rows - row_offset)
    print(
        f"[Rank {rank}] Shard: [{row_offset}, {row_offset + rows_local})", flush=True)

    torch.manual_seed(42)
    n_tokens = 16
    n_cols = 24
    hash_ids = torch.randint(
        0, total_rows, (n_tokens, n_cols), dtype=torch.int64)
    num_lookups = n_tokens * n_cols
    print(
        f"[Rank {rank}] hash_ids: {n_tokens}tok x {n_cols}col = {num_lookups} lookups", flush=True)

    with open(safetensor_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    # Step 1: gather + dequant (only own shard, zero-pad others)
    # The safetensors file holds the FULL table; use the global row id (hid) as
    # the offset so shard boundary calculation distributes rows between ranks
    # correctly (same as C++: weight_host_ = data + row_offset * row_bytes).
    deq_cpu = torch.zeros(num_lookups, head_dim, dtype=torch.bfloat16)
    flat = hash_ids.flatten()
    for i in range(num_lookups):
        hid = flat[i].item()
        if row_offset <= hid < row_offset + rows_local:
            fp8_raw = list(
                mm[embed_abs + hid * row_bytes: embed_abs + (hid + 1) * row_bytes])
            scale_raw = list(
                mm[scale_abs + hid * scale_row_bytes: scale_abs + (hid + 1) * scale_row_bytes])
            deq_cpu[i] = dequantize_row(fp8_raw, scale_raw, head_dim)

    # Step 2: all-reduce (ncclSum)
    gpu_data = deq_cpu.to(f"cuda:{local_rank}")
    print(
        f"[Rank {rank}] All-reduce {gpu_data.numel()} elements (bf16)...", flush=True)
    dist.all_reduce(gpu_data, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    print(f"[Rank {rank}] All-reduce done", flush=True)

    # Step 3: verify on rank 0
    if rank == 0:
        print("[Rank 0] Computing full-table reference...", flush=True)
        ref_cpu = torch.zeros(num_lookups, head_dim, dtype=torch.bfloat16)
        for i in range(num_lookups):
            hid = flat[i].item()
            fp8_raw = list(
                mm[embed_abs + hid * row_bytes: embed_abs + (hid + 1) * row_bytes])
            scale_raw = list(
                mm[scale_abs + hid * scale_row_bytes: scale_abs + (hid + 1) * scale_row_bytes])
            ref_cpu[i] = dequantize_row(fp8_raw, scale_raw, head_dim)

        gpu_cpu = gpu_data.cpu()
        diff = (gpu_cpu.float() - ref_cpu.float()).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        num_bad = (diff > 1e-3).sum().item()

        print(
            f"[Rank 0] Max diff: {max_diff:.6f}, Mean diff: {mean_diff:.6f}", flush=True)
        print(
            f"[Rank 0] Elements with diff > 1e-3: {num_bad} / {num_lookups * head_dim}", flush=True)

        if max_diff < 1e-2 and num_bad == 0:
            print("[Rank 0] PASS", flush=True)
        else:
            print("[Rank 0] FAIL", flush=True)
            bad = torch.where(diff > 1e-3)
            for j in range(min(5, len(bad[0]))):
                bi, bj = bad[0][j].item(), bad[1][j].item()
                print(f"  [{bi},{bj}] got={gpu_cpu[bi,bj].item():.6f} "
                      f"exp={ref_cpu[bi,bj].item():.6f}", flush=True)
            mm.close()
            dist.destroy_process_group()
            sys.exit(1)

    mm.close()
    dist.destroy_process_group()
    print(f"[Rank {rank}] Done", flush=True)


if __name__ == "__main__":
    WORLD_SIZE = 2
    import torch.multiprocessing as mp
    mp.spawn(run_rank, args=(WORLD_SIZE,), nprocs=WORLD_SIZE, join=True)
