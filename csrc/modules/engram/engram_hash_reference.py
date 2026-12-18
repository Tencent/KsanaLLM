#!/usr/bin/env python3
"""Reference n-gram hash for cross-checking the C++ implementation.

Re-implements NgramHashState.forward from the model's inference/engram.py with numpy, reads the
hash parameters from a meta blob produced by tools/gen_engram_meta.py, and emits a deterministic
set of requests together with the expected hash ids. csrc/modules/engram/engram_hash_test.cpp
replays the same inputs through EngramHashMap and compares element by element.

Usage:
    python3 engram_hash_reference.py --meta /path/to/engram_meta.bin --out /path/to/hash_ref.bin
"""

import argparse
import struct
import sys
from typing import List, Sequence, Tuple

import numpy as np

MAGIC = b"ENGRAMREF"
HEADER = struct.Struct("<8sIQIIIIIIi")
DEAD = -1


def load_meta(path: str) -> dict:
    with open(path, "rb") as handle:
        blob = handle.read()
    magic, version, _fingerprint, n_vocab, compressed_size, n_layers, max_ngram, n_heads, _head_dim, pad_id = (
        HEADER.unpack(blob[: HEADER.size])
    )
    if magic != b"KSENGRAM" or version != 1:
        raise ValueError(
            f"unexpected meta header: magic={magic!r} version={version}")
    offset = HEADER.size
    num_embeddings = np.frombuffer(
        blob, dtype="<i8", count=n_layers, offset=offset)
    offset += 8 * n_layers
    token_map = np.frombuffer(blob, dtype="<i4", count=n_vocab, offset=offset)
    offset += 4 * n_vocab
    n_hash_cols = (max_ngram - 1) * n_heads
    multipliers = np.frombuffer(
        blob, dtype="<i8", count=n_layers * max_ngram, offset=offset)
    offset += 8 * n_layers * max_ngram
    primes = np.frombuffer(
        blob, dtype="<i8", count=n_layers * n_hash_cols, offset=offset)
    offset += 8 * n_layers * n_hash_cols
    offsets = np.frombuffer(
        blob, dtype="<i8", count=n_layers * n_hash_cols, offset=offset)
    return {
        "token_map": token_map,
        "num_embeddings": num_embeddings,
        "multipliers": multipliers.reshape(n_layers, max_ngram),
        "primes": primes.reshape(n_layers, n_hash_cols),
        "offsets": offsets.reshape(n_layers, n_hash_cols),
        "n_layers": n_layers,
        "max_ngram": max_ngram,
        "n_heads": n_heads,
        "n_hash_cols": n_hash_cols,
        "pad_id": pad_id,
        "compressed_size": compressed_size,
    }


def build_requests(meta: dict, seed: int) -> List[Tuple[np.ndarray, int]]:
    """Deterministic mix of prefill / chunked-prefill / decode shapes, with and without DEAD."""
    rng = np.random.default_rng(seed)
    n_vocab = meta["token_map"].size
    cases = []
    # Short sequences exercise the position < shift boundary; lengths around max_ngram exercise
    # the point where look-back becomes fully available.
    for length in (1, 2, 3, 4, 5, 8, 17, 40):
        cases.append((length, 0, False))
        if length > 1:
            # decode: only the last position is new
            cases.append((length, length - 1, False))
        if length > 3:
            cases.append((length, length // 2, False))  # chunked prefill
    for length in (4, 9, 20):
        # image spans (DEAD) inside the sequence
        cases.append((length, 0, True))

    requests = []
    for length, start, use_dead in cases:
        raw = rng.integers(0, n_vocab, size=length, dtype=np.int64)
        compressed = meta["token_map"][raw].astype(np.int32)
        if use_dead and length > 2:
            # A contiguous image span, the same shape the VL path produces.
            begin = int(rng.integers(0, length - 2))
            end = min(length, begin + 3)
            compressed[begin:end] = DEAD
        requests.append((compressed, start))
    return requests


def compute_hash_ids(meta: dict, requests: Sequence[Tuple[np.ndarray, int]]) -> np.ndarray:
    """Mirror of NgramHashState.forward: cumulative blocking, rolling XOR, per-head modulo."""
    max_ngram = meta["max_ngram"]
    n_heads = meta["n_heads"]
    n_layers = meta["n_layers"]
    pad = np.int64(meta["token_map"][meta["pad_id"]])
    out = []
    for seq, start in requests:
        for i in range(len(seq) - start):
            position = start + i
            blocked = False
            tokens = []
            for shift in range(max_ngram):
                if blocked:
                    tokens.append(pad)
                    continue
                source = position - shift
                if source < 0:
                    blocked = True
                    tokens.append(pad)
                    continue
                value = np.int64(seq[source])
                if value == DEAD:
                    blocked = True
                    tokens.append(pad)
                    continue
                tokens.append(value)
            for layer in range(n_layers):
                rolling = tokens[0] * meta["multipliers"][layer][0]
                for k in range(1, max_ngram):
                    rolling = np.bitwise_xor(
                        rolling, tokens[k] * meta["multipliers"][layer][k])
                    for head in range(n_heads):
                        col = (k - 1) * n_heads + head
                        out.append(
                            int(rolling % meta["primes"][layer][col] + meta["offsets"][layer][col]))
    return np.asarray(out, dtype="<i8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta", required=True,
                        help="engram meta blob produced by gen_engram_meta.py")
    parser.add_argument("--out", required=True,
                        help="output binary: requests followed by expected hash ids")
    parser.add_argument("--seed", type=int, default=20260914)
    args = parser.parse_args()

    meta = load_meta(args.meta)
    requests = build_requests(meta, args.seed)
    expected = compute_hash_ids(meta, requests)

    chunks = [MAGIC, struct.pack("<I", len(requests))]
    for seq, start in requests:
        history = seq[:start]
        tokens = seq[start:]
        chunks.append(struct.pack("<II", history.size, tokens.size))
        chunks.append(history.astype("<i4").tobytes())
        chunks.append(tokens.astype("<i4").tobytes())
    chunks.append(struct.pack("<Q", expected.size))
    chunks.append(expected.astype("<i8").tobytes())

    with open(args.out, "wb") as handle:
        handle.write(b"".join(chunks))
    total = sum(len(seq) - start for seq, start in requests)
    print(
        f"wrote {args.out}: {len(requests)} requests, {total} tokens, {expected.size} hash ids")
    return 0


if __name__ == "__main__":
    sys.exit(main())
