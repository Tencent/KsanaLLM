#!/usr/bin/env python3
"""Oracle for the QSA native-CUDA glue kernels and QsaFastTopk.

Companion to csrc/kernels/nvidia/qsa_aux_kernels_test.cpp. The gtest binary is
the *producer*: it runs each kernel once and dumps its inputs, its output, and
a one-line shape header under $QSA_GOLDEN_DIR (default /tmp/qsa_golden). This
script is the *oracle*: it recomputes every case from its documented contract
and compares.

    QSA_GOLDEN_DIR=/tmp/qsa_golden python3 tools/qsa_golden_check.py

Every reference below is derived from the contract comments in
csrc/kernels/nvidia/qsa_aux_kernels.h / qsa_kernel_wrapper.h and from the
sglang semantics they port -- deliberately NOT from the .cu source, so a
mistake in the kernel cannot be mirrored by a matching mistake here.

All comparisons are exact. These kernels only move bytes and do integer
arithmetic, so there is no tolerance to give.
"""

import os
import sys

import numpy as np

DIR = os.environ.get("QSA_GOLDEN_DIR", "/tmp/qsa_golden")

FAILURES = []


def check(case, cond, detail=""):
    if not cond:
        FAILURES.append(f"{case}: {detail}")


def load(name, dtype):
    path = os.path.join(DIR, name)
    with open(path, "rb") as golden_handle:
        raw = golden_handle.read()
    return np.frombuffer(raw, dtype=dtype)


def meta(name):
    with open(os.path.join(DIR, name)) as meta_handle:
        return [int(v) for v in meta_handle.read().split()]


def cmp_exact(case, got, want, what):
    """Byte-level comparison with a locator for the first mismatch."""
    if got.shape != want.shape:
        check(case, False, f"{what}: shape {got.shape} != {want.shape}")
        return
    bad = np.flatnonzero(got != want)
    if bad.size == 0:
        return
    # Built only on mismatch: indexing bad[0] on a clean comparison would raise.
    check(
        case,
        False,
        f"{what}: {bad.size}/{got.size} mismatched, first at {np.unravel_index(bad[0], got.shape)} "
        f"got={got.ravel()[bad[0]]} want={want.ravel()[bad[0]]}",
    )


def scatter_into(dst, idx, rows, valid_mask):
    """dst[idx[i]] = rows[i] for the entries selected by valid_mask (numpy has
    no masked scatter, and duplicate destinations must stay 'last wins')."""
    for i in np.flatnonzero(valid_mask):
        dst[idx[i]] = rows[i]


# ---------------------------------------------------------------------------
# QsaStoreKvCache
# ---------------------------------------------------------------------------
def case_store_kv():
    rows, kv_heads, head_dim, cache_slots = meta("store_kv.meta.txt")
    k = load("store_kv.k.bin", "<u2").reshape(rows, kv_heads, head_dim)
    v_vals = load("store_kv.v.bin", "<u2").reshape(rows, kv_heads, head_dim)
    slots = load("store_kv.slots.bin", "<i4")
    got_k = load("store_kv.k_cache.bin", "<u2").reshape(cache_slots, kv_heads, head_dim)
    got_v = load("store_kv.v_cache.bin", "<u2").reshape(cache_slots, kv_heads, head_dim)

    want_k = np.zeros_like(got_k)
    want_v = np.zeros_like(got_v)
    valid_mask = slots >= 0
    scatter_into(want_k, slots, k, valid_mask)
    scatter_into(want_v, slots, v_vals, valid_mask)

    cmp_exact("store_kv", got_k, want_k, "k_cache")
    cmp_exact("store_kv", got_v, want_v, "v_cache")


def _case_store_bytes(tag):
    rows, row_bytes, cache_slots = meta(f"{tag}.meta.txt")
    k = load(f"{tag}.k.bin", "u1").reshape(rows, row_bytes)
    v_vals = load(f"{tag}.v.bin", "u1").reshape(rows, row_bytes)
    slots = load(f"{tag}.slots.bin", "<i4")
    got_k = load(f"{tag}.k_cache.bin", "u1").reshape(cache_slots, row_bytes)
    got_v = load(f"{tag}.v_cache.bin", "u1").reshape(cache_slots, row_bytes)

    want_k = np.zeros_like(got_k)
    want_v = np.zeros_like(got_v)
    scatter_into(want_k, slots, k, np.ones(rows, bool))
    scatter_into(want_v, slots, v_vals, np.ones(rows, bool))

    cmp_exact(tag, got_k, want_k, "k_cache")
    cmp_exact(tag, got_v, want_v, "v_cache")


def case_store_odd():
    """Aligned row_bytes (272) that is not a power of two: vector path."""
    _case_store_bytes("store_odd")


def case_store_unaligned():
    """row_bytes 258: rows past the first are 16-byte misaligned, so the kernel
    must take its byte-copy fallback (this faulted before the alignment guard)."""
    _case_store_bytes("store_unaligned")


# ---------------------------------------------------------------------------
# QsaExpandBlockTable
# ---------------------------------------------------------------------------
def case_expand():
    rows, max_blocks, block_token_num, block_stride_rows, cols_per_row, req_stride = meta("expand.meta.txt")
    blocks = load("expand.blocks.bin", "<i4").reshape(rows, max_blocks)
    got = load("expand.map.bin", "<i4").reshape(rows, req_stride)

    check("expand", cols_per_row <= max_blocks * block_token_num,
          "cols_per_row exceeds the block table's reach")
    check("expand", block_stride_rows % block_token_num == 0,
          "block stride is not a whole number of blocks")

    want = np.zeros_like(got)
    pos = np.arange(cols_per_row)
    bid = blocks[:, pos // block_token_num]
    want[:, :cols_per_row] = np.where(bid < 0, -1, bid * block_stride_rows + (pos % block_token_num))

    cmp_exact("expand", got, want, "req_to_token")


# ---------------------------------------------------------------------------
# QsaGatherBlockRows
# ---------------------------------------------------------------------------
def case_gbrows():
    num_reqs, max_blocks, rows, stride, page_offset = meta("gbrows.meta.txt")
    blocks = load("gbrows.blocks.bin", "<i4").reshape(num_reqs, max_blocks)
    req_of_row = load("gbrows.req_of_row.bin", "<i4")
    got = load("gbrows.out.bin", "<i4").reshape(rows, stride)

    want = np.zeros_like(got)
    for row in range(rows):
        req = req_of_row[row]
        if req < 0:
            continue
        bid = blocks[req]
        want[row, :max_blocks] = np.where(bid < 0, 0, bid + page_offset)

    cmp_exact("gbrows", got, want, "out")


# ---------------------------------------------------------------------------
# QsaGatherCompressedK
# ---------------------------------------------------------------------------
def case_gcompk():
    num_reqs, max_blocks, comp_page, head_dim, slots, page_offset = meta("gcompk.meta.txt")
    comp_k = load("gcompk.comp_k.bin", "<u2").reshape(slots, head_dim)
    blocks = load("gcompk.blocks.bin", "<i4").reshape(num_reqs, max_blocks)
    req_indices = load("gcompk.req_indices.bin", "<i4")
    cu_c = load("gcompk.cu_c.bin", "<i4")
    total = int(cu_c[-1])
    got = load("gcompk.out.bin", "<u2").reshape(total, head_dim)

    want = np.zeros_like(got)
    for req_idx in range(num_reqs):
        req = req_indices[req_idx]
        start, end = int(cu_c[req_idx]), int(cu_c[req_idx + 1])
        for j in range(end - start):
            blk = j // comp_page
            if blk >= max_blocks:
                continue  # beyond the table; the kernel must leave this row zero
            bid = blocks[req, blk]
            if bid < 0:
                continue  # absent block -> zero-filled
            want[start + j] = comp_k[(bid + page_offset) * comp_page + j % comp_page]

    cmp_exact("gcompk", got, want, "packed compressed K")


# ---------------------------------------------------------------------------
# QsaScatterRows
# ---------------------------------------------------------------------------
def case_scatter():
    pool_rows, num_rows, head_dim = meta("scatter.meta.txt")
    pool = load("scatter.pool.bin", "<u2").reshape(pool_rows, head_dim)
    src = load("scatter.src.bin", "<i4")
    dst = load("scatter.dst.bin", "<i4")
    got = load("scatter.out.bin", "<u2").reshape(pool_rows, head_dim)

    check("scatter", not (set(src.tolist()) & set(dst.tolist())),
          "source and destination rows overlap: the case is racy by construction")

    want = pool.copy()
    # Simultaneous copy: apply every move to the ORIGINAL pool.
    for i in range(num_rows):
        want[dst[i]] = pool[src[i]]

    cmp_exact("scatter", got, want, "pool")


def case_scatter_rope():
    """Production RoPE-ring shape: int64[3] per row (row_bytes 24), so only every
    other row is 16-byte aligned and the kernel must use its byte fallback."""
    pool_rows, num_rows, row_bytes = meta("scatter_rope.meta.txt")
    check("scatter_rope", row_bytes == 24, f"expected the int64[3] ring row, got {row_bytes}")
    pool = load("scatter_rope.pool.bin", "<i8").reshape(pool_rows, row_bytes // 8)
    src = load("scatter_rope.src.bin", "<i4")
    dst = load("scatter_rope.dst.bin", "<i4")
    got = load("scatter_rope.out.bin", "<i8").reshape(pool_rows, row_bytes // 8)

    check("scatter_rope", not (set(src.tolist()) & set(dst.tolist())),
          "source and destination rows overlap: the case is racy by construction")

    want = pool.copy()
    for i in range(num_rows):
        want[dst[i]] = pool[src[i]]

    cmp_exact("scatter_rope", got, want, "pool")


# ---------------------------------------------------------------------------
# QsaBuildRowMeta
# ---------------------------------------------------------------------------
def case_rowmeta():
    rows, num_reqs, ratio, ring_slots = meta("rowmeta.meta.txt")
    # The case dumps req_of_row but the recompute below does not need it; the
    # read is kept so a missing/corrupt dump still fails loudly.
    load("rowmeta.req_of_row.bin", "<i4")
    slot_indices = load("rowmeta.slot_indices.bin", "<i4")
    seq_len = load("rowmeta.seq_len.bin", "<i4")
    row_start = load("rowmeta.row_start.bin", "<i4")
    got_loc = load("rowmeta.cache_loc.bin", "<i8")
    got_src = load("rowmeta.tail_src.bin", "<i4")
    got_dst = load("rowmeta.tail_dst.bin", "<i4")
    got_cnt = load("rowmeta.tail_count.bin", "<i4")

    # Every row of this forward is staged in the chunk region.
    want_loc = np.arange(rows, dtype=np.int64) + ring_slots
    cmp_exact("rowmeta", got_loc, want_loc, "cache_loc")

    want_src = np.zeros(num_reqs * ratio, dtype=np.int32)
    want_dst = np.zeros(num_reqs * ratio, dtype=np.int32)
    want_cnt = np.zeros(num_reqs, dtype=np.int32)
    for req in range(num_reqs):
        start, req_rows = int(row_start[req]), int(row_start[req + 1] - row_start[req])
        tail_count = min(req_rows, ratio)
        if req_rows == 0:
            continue
        want_cnt[req] = tail_count
        for row_idx in range(start, start + req_rows):
            local = row_idx - start
            if local < req_rows - tail_count:
                continue
            k = local - (req_rows - tail_count)
            want_src[req * ratio + k] = ring_slots + row_idx
            want_dst[req * ratio + k] = slot_indices[req] * ratio + ((int(seq_len[req]) - tail_count + k) % ratio)

    cmp_exact("rowmeta", got_src, want_src, "tail_src")
    cmp_exact("rowmeta", got_dst, want_dst, "tail_dst")
    cmp_exact("rowmeta", got_cnt, want_cnt, "tail_count")


# ---------------------------------------------------------------------------
# QsaBuildGroupPlan
# ---------------------------------------------------------------------------
def case_gplan():
    (num_reqs, num_prefill, ratio, ring_slots, max_blocks, block_token_num, comp_page, page_offset,
     groups) = meta("gplan.meta.txt")
    prefix_len = load("gplan.prefix_len.bin", "<i4")
    seq_len = load("gplan.seq_len.bin", "<i4")
    row_start = load("gplan.row_start.bin", "<i4")
    slot_indices = load("gplan.slot_indices.bin", "<i4")
    blocks = load("gplan.blocks.bin", "<i4").reshape(num_reqs, max_blocks)
    group_start = load("gplan.group_start.bin", "<i4")
    got_locs = load("gplan.group_locs.bin", "<i4").reshape(groups, ratio)
    got_wl = load("gplan.write_locs.bin", "<i4")

    want_locs = np.zeros_like(got_locs)
    want_wl = np.zeros_like(got_wl)
    total = 0
    for req in range(num_reqs):
        length, pre = int(seq_len[req]), int(prefix_len[req])
        is_extend = req < num_prefill
        end = length // ratio
        # Group range: extends cover [prefix/ratio, len/ratio); a decode step's
        # prefix is len-1, so it completes exactly the group holding its token.
        start = pre // ratio if is_extend else end - (1 if length % ratio == 0 else 0)
        start = max(start, 0)
        count = max(end - start, 0)
        check("gplan", total == int(group_start[req]),
              f"request {req}: group_start {group_start[req]} != running total {total}")
        total += count
        if end <= 0:
            continue
        group_idx = total - count
        for group in range(start, end):
            for member in range(ratio):
                token_pos = group * ratio + member
                want_locs[group_idx, member] = (
                    slot_indices[req] * ratio + (token_pos % ratio) if token_pos < pre
                    else ring_slots + int(row_start[req]) + (token_pos - pre)
                )
            bid = blocks[req, (group * ratio) // block_token_num]
            want_wl[group_idx] = ((0 if bid < 0 else bid + page_offset) * comp_page +
                                  ((group * ratio) % block_token_num) // ratio)
            group_idx += 1

    check("gplan", total == groups, f"group count {groups} != recomputed {total}")
    check("gplan", total == int(group_start[num_reqs]),
          f"group_start tail {group_start[num_reqs]} != recomputed {total}")
    cmp_exact("gplan", got_locs, want_locs, "group_locs")
    cmp_exact("gplan", got_wl, want_wl, "write_locs")


# ---------------------------------------------------------------------------
# QsaGatherContextKv
# ---------------------------------------------------------------------------
def case_gctxk():
    num_reqs, req_stride, kv_heads, head_dim, cache_slots = meta("gctxk.meta.txt")
    k_cache = load("gctxk.k_cache.bin", "<u2").reshape(cache_slots, kv_heads * head_dim)
    v_cache = load("gctxk.v_cache.bin", "<u2").reshape(cache_slots, kv_heads * head_dim)
    req_to_token = load("gctxk.req_to_token.bin", "<i4").reshape(num_reqs, req_stride)
    req_indices = load("gctxk.req_indices.bin", "<i4")
    cu_k = load("gctxk.cu_k.bin", "<i4")
    total = int(cu_k[-1])
    got_k = load("gctxk.out_k.bin", "<u2").reshape(total, kv_heads * head_dim)
    got_v = load("gctxk.out_v.bin", "<u2").reshape(total, kv_heads * head_dim)

    want_k = np.zeros_like(got_k)
    want_v = np.zeros_like(got_v)
    for req_idx in range(num_reqs):
        req = req_indices[req_idx]
        start, end = int(cu_k[req_idx]), int(cu_k[req_idx + 1])
        for row in range(end - start):
            slot = req_to_token[req, row]
            if slot < 0:
                continue  # hole -> zero-filled
            want_k[start + row] = k_cache[slot]
            want_v[start + row] = v_cache[slot]

    cmp_exact("gctxk", got_k, want_k, "packed K")
    cmp_exact("gctxk", got_v, want_v, "packed V")


# ---------------------------------------------------------------------------
# QsaFillF32
# ---------------------------------------------------------------------------
def case_fill():
    (num_elems,) = meta("fill.meta.txt")
    got = load("fill.out.bin", "<f4")
    want = np.full(num_elems, -np.inf, dtype=np.float32)
    cmp_exact("fill", got.view(np.uint32), want.view(np.uint32), "fill bits")


# ---------------------------------------------------------------------------
# QsaFastTopk
# ---------------------------------------------------------------------------
def case_topk():
    rows, stride, topk = meta("topk.meta.txt")
    logits = load("topk.logits.bin", "<f4").reshape(rows, stride)
    starts = load("topk.starts.bin", "<i4")
    ends = load("topk.ends.bin", "<i4")
    got = load("topk.out.bin", "<i4").reshape(rows, topk)

    for row_idx in range(rows):
        start, end = int(starts[row_idx]), int(ends[row_idx])
        window_len = end - start
        valid = min(window_len, topk)
        # Valid entries first, -1 padding after (the expand kernel depends on
        # it). The valid prefix is canonical ASCENDING: topk_v2 assigns output
        # positions through an intra-CTA atomic counter, so without the sort
        # the same logits come back permuted from run to run and the sparse
        # attention's summation order (hence the logits) is not reproducible.
        check("topk", np.all(got[row_idx, valid:] == -1),
              f"row {row_idx}: padding slots are not all -1: {got[row_idx, valid:][:8]}")
        if valid <= 1:
            continue
        check("topk", np.all(np.diff(got[row_idx, :valid]) > 0),
              f"row {row_idx}: valid prefix is not strictly ascending (distinct already proven below)")
        window = logits[row_idx, start:end].astype(np.float64)
        want_idx = set(np.argpartition(-window, valid - 1)[:valid].tolist())
        got_idx = set(got[row_idx, :valid].tolist())
        check("topk", got_idx == want_idx,
              f"row {row_idx}: selected index set differs (|got\\want|={len(got_idx - want_idx)}, "
              f"|want\\got|={len(want_idx - got_idx)}), window len {window_len}")
        # A no-tie window makes the set comparison equivalent to the value
        # comparison, and proves no index outside the window was emitted.
        check("topk", len(want_idx) == valid, f"row {row_idx}: window has ties, case is not decisive")


def main():
    if not os.path.isdir(DIR):
        print(f"golden dir {DIR} does not exist; run qsa_aux_kernels_test first")
        return 1

    cases = [
        ("store_kv", case_store_kv),
        ("store_odd", case_store_odd),
        ("store_unaligned", case_store_unaligned),
        ("expand", case_expand),
        ("gbrows", case_gbrows),
        ("gcompk", case_gcompk),
        ("scatter", case_scatter),
        ("scatter_rope", case_scatter_rope),
        ("rowmeta", case_rowmeta),
        ("gplan", case_gplan),
        ("gctxk", case_gctxk),
        ("fill", case_fill),
        ("topk", case_topk),
    ]
    for name, case_fn in cases:
        before = len(FAILURES)
        try:
            case_fn()
        except Exception as exc:  # a missing/corrupt dump must fail loudly  # pylint: disable=broad-except
            FAILURES.append(f"{name}: raised {type(exc).__name__}: {exc}")
        status = "PASS" if len(FAILURES) == before else "FAIL"
        print(f"[{status}] {name}")

    if FAILURES:
        print()
        for failure in FAILURES:
            print("  " + failure)
        print(f"\n{len(FAILURES)} check(s) failed")
        return 1
    print("\nall QSA glue kernel goldens match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
