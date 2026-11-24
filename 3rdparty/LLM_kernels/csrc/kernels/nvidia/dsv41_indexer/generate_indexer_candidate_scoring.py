#!/usr/bin/env python3
# Copyright 2026 Tencent Inc. All rights reserved.
"""Generate shape-independent candidate scoring artifacts for Hopper."""

import argparse
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).absolute().parent
sys.path.insert(0, str(HERE.parent))
from moe.common import dump_kernel  # noqa: E402
from indexer_candidate_scoring import (  # noqa: E402
    _indexer_candidate_clear,
    _indexer_candidate_mqa,
    _indexer_candidate_sort,
)


# Keep this AOT contract synchronized with the Indexer constants in
# csrc/kernels/nvidia/triton_wrapper.h and csrc/kernels/nvidia/triton_wrapper.cpp.
ABI_VERSION = 2  # Sort takes row lengths in blocks.
CANDIDATE_CAPACITY = 2048
CANDIDATE_GROUP = 8
CLEAR_TILE = 1024
SCORE_TILE = 128


def save(kernel, directory, stem, warps, tile, page_size=0):
    dump_kernel(kernel, str(directory), stem, {"config": {"num_warps": warps, "num_stages": 2}})
    path = directory / f"{stem}.json"
    metadata = json.loads(path.read_text())
    metadata["indexer_candidate"] = {
        "abi_version": ABI_VERSION,
        "capacity": CANDIDATE_CAPACITY,
        "group": CANDIDATE_GROUP,
        "tile": tile,
        "page_size": page_size,
    }
    path.write_text(json.dumps(metadata) + "\n")


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    rows, width = 6, 1024
    candidates = torch.full((rows, CANDIDATE_CAPACITY), -1, device="cuda", dtype=torch.int32)
    candidates[:, :128] = torch.arange(128, device="cuda")
    # Offsets avoid imposing alignment assumptions on row-sliced int32 metadata.
    lengths = torch.full((rows + 1,), width, device="cuda", dtype=torch.int32)[1:]
    row_lens = torch.full((rows + 1,), width // CANDIDATE_GROUP, device="cuda", dtype=torch.int32)[1:]
    sort = _indexer_candidate_sort[(rows,)](candidates, row_lens, CAP=CANDIDATE_CAPACITY, num_warps=8, num_stages=2)
    save(sort, directory, "_indexer_candidate_sort", 8, CANDIDATE_CAPACITY)
    logits = torch.empty((rows, width), device="cuda")
    elements = rows * width
    clear_grid = (elements + CLEAR_TILE - 1) // CLEAR_TILE
    clear = _indexer_candidate_clear[(clear_grid,)](logits, elements, TILE=CLEAR_TILE, num_warps=4, num_stages=2)
    save(clear, directory, "_indexer_candidate_clear", 4, CLEAR_TILE)
    q = torch.ones((rows, 32, 128), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    weights = torch.full((rows, 32), 1 / 32, device="cuda")
    table = torch.zeros(2 * 17 + 1, device="cuda", dtype=torch.int32)[1:].view(2, 17)
    batch_ids = torch.zeros(rows + 1, device="cuda", dtype=torch.int32)[1:]
    for page in [64, 128, 256]:
        # Only 4-byte alignment and runtime scalar strides may be assumed by AOT.
        stride = page * 132 + 4
        cache = torch.zeros((16, stride), device="cuda", dtype=torch.uint8)
        score_grid = CANDIDATE_CAPACITY * CANDIDATE_GROUP // SCORE_TILE
        # The strides and query width below are trace inputs. Keep them in the kernel's
        # do_not_specialize list so the artifact also accepts the serving values.
        score = _indexer_candidate_mqa[(score_grid, rows)](
            q, cache, cache.view(torch.float32), weights, table, lengths, candidates, batch_ids, logits,
            17, stride, width, 3, PAGE=page, H=32, D=128, CAP=CANDIDATE_CAPACITY, GROUP=CANDIDATE_GROUP,
            TILE=SCORE_TILE, num_warps=4, num_stages=2)
        save(score, directory, f"_indexer_candidate_mqa_H_32_D_128_PAGE_{page}", 4, SCORE_TILE, page)
    torch.cuda.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    generate(parser.parse_args().output_dir)
