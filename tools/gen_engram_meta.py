#!/usr/bin/env python3
"""Generate the static hash parameters ("engram meta") consumed by the C++ Engram module.

The Engram n-gram hash table is addressed by a hash that depends on four kinds of
static data: a token-id compression map, per-layer hash multipliers, per-(n-gram,
head) prime moduli and the bucket offsets derived from them. Two of these cannot be
reproduced cheaply in C++ (the compression map needs the HuggingFace `tokenizers`
normalizers, the multipliers need numpy's PCG64 stream), so they are computed here
once and shipped as a small binary blob.

The `ensure` subcommand is idempotent: if the output file already exists and passes
validation it exits 0 without rewriting, which makes it safe to call from every
executor process at startup.

Usage:
    python3 gen_engram_meta.py --model_dir /path/to/model --out /path/to/meta.bin
    python3 gen_engram_meta.py --model_dir /path/to/model --out /path/to/meta.bin --force
"""

import argparse
import json
import os
import struct
import sys
from typing import Any, Dict, List, Sequence, Tuple

MAGIC = b"KSENGRAM"
FORMAT_VERSION = 1

FNV64_OFFSET = 0xCBF29CE484222325
FNV64_PRIME = 0x100000001B3
MASK64 = 0xFFFFFFFFFFFFFFFF

HEADER_STRUCT = struct.Struct("<8sIQIIIIIIi")


def fnv1a64(text: str) -> int:
    """FNV-1a 64-bit. Mirrored byte-for-byte by the C++ loader, do not change."""
    digest = FNV64_OFFSET
    for byte in text.encode("utf-8"):
        digest ^= byte
        digest = (digest * FNV64_PRIME) & MASK64
    return digest


def is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def find_next_prime(start: int, seen: set) -> int:
    candidate = start + 1
    while not is_prime(candidate) or candidate in seen:
        candidate += 1
    return candidate


def load_engram_config(model_dir: str) -> Dict[str, Any]:
    """Read the engram_* fields, tolerating a nested text_config section."""
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as handle:
        config = json.load(handle)
    text_config = config.get("text_config", config)

    def pick(key, default):
        return text_config.get(key, config.get(key, default))

    layer_ids = [int(v) for v in pick("engram_layer_ids", [])]
    num_embeddings = [int(v) for v in pick("engram_num_embeddings", [])]
    if not layer_ids:
        raise ValueError(
            "config has no engram_layer_ids; engram is not enabled for this model")
    if len(num_embeddings) != len(layer_ids):
        raise ValueError(
            f"engram_num_embeddings size {len(num_embeddings)} != engram_layer_ids size {len(layer_ids)}"
        )
    return {
        "vocab_size": int(pick("vocab_size", 0)),
        "layer_ids": layer_ids,
        "num_embeddings": num_embeddings,
        "max_ngram_size": int(pick("engram_max_ngram_size", 1)),
        "engram_vocab_size": int(pick("engram_vocab_size", 0)),
        "n_heads": int(pick("engram_n_heads", 0)),
        "head_dim": int(pick("engram_head_dim", 0)),
        "pad_token_id": int(pick("engram_pad_token_id", 2)),
        "compressed_vocab_size": int(pick("engram_compressed_vocab_size", 0)),
    }


def build_token_map(tokenizer_path: str) -> Tuple[List[int], int]:
    """Map every token id onto a smaller id space where tokens that normalize alike collapse.

    N-grams are hashed over these compressed ids, so " The", "the" and "THE" all hash
    the same way.
    """
    from tokenizers import Tokenizer, Regex, normalizers

    tokenizer = Tokenizer.from_file(tokenizer_path)
    vocab_size = max(tokenizer.get_vocab().values()) + 1

    # A private-use char, so a token that is exactly one space survives Strip() instead of
    # collapsing to the empty string and merging with unrelated tokens.
    sentinel = ""
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    key_to_new: Dict[str, int] = {}
    lookup = [0] * vocab_size
    for token_id in range(vocab_size):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            # A partial UTF-8 byte token: nothing to normalize, so key it by its raw form.
            key = tokenizer.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_multipliers(layer_ids: Sequence[int], max_ngram_size: int, tokenizer_vocab_size: int) -> List[List[int]]:
    """One multiplier per (layer, lookback), from a per-layer numpy RNG stream."""
    import numpy as np

    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append([int(v) * 2 + 1 for v in values])
    return rows


def build_layout(cfg: Dict[str, Any]) -> Tuple[List[List[List[int]]], List[List[int]]]:
    """Derive the per-(n-gram, head) primes and the bucket offsets from them."""
    seen: set = set()
    primes_per_layer = []
    for _ in cfg["layer_ids"]:
        per_ngram = []
        for _ in range(cfg["max_ngram_size"] - 1):
            sizes, current = [], cfg["engram_vocab_size"] - 1
            for _ in range(cfg["n_heads"]):
                current = find_next_prime(current, seen)
                seen.add(current)
                sizes.append(current)
            per_ngram.append(sizes)
        primes_per_layer.append(per_ngram)

    offsets_per_layer = []
    for per_ngram in primes_per_layer:
        flat = [p for ngram_sizes in per_ngram for p in ngram_sizes]
        running, offsets = 0, []
        for prime in flat:
            offsets.append(running)
            running += prime
        offsets_per_layer.append(offsets)
    return primes_per_layer, offsets_per_layer


def compute_fingerprint(model_dir: str, cfg: Dict[str, Any]) -> int:
    """Identity of the inputs this blob was derived from. Mirrored by the C++ loader."""
    stat = os.stat(os.path.join(model_dir, "tokenizer.json"))
    fields = [
        "v1",
        f"layer_ids={','.join(str(v) for v in cfg['layer_ids'])}",
        f"max_ngram_size={cfg['max_ngram_size']}",
        f"n_heads={cfg['n_heads']}",
        f"head_dim={cfg['head_dim']}",
        f"engram_vocab_size={cfg['engram_vocab_size']}",
        f"pad_token_id={cfg['pad_token_id']}",
        f"compressed_vocab_size={cfg['compressed_vocab_size']}",
        f"num_embeddings={','.join(str(v) for v in cfg['num_embeddings'])}",
        f"tokenizer={stat.st_size}:{stat.st_mtime_ns}",
    ]
    return fnv1a64("|".join(fields))


def serialize(
    cfg: Dict[str, Any], fingerprint: int, token_map: List[int], multipliers: List[List[int]],
    primes_per_layer: List[List[List[int]]], offsets_per_layer: List[List[int]],
) -> bytes:
    n_layers = len(cfg["layer_ids"])
    n_hash_cols = (cfg["max_ngram_size"] - 1) * cfg["n_heads"]
    chunks = [
        HEADER_STRUCT.pack(
            MAGIC, FORMAT_VERSION, fingerprint, len(
                token_map), cfg["compressed_vocab_size"], n_layers,
            cfg["max_ngram_size"], cfg["n_heads"], cfg["head_dim"], cfg["pad_token_id"],
        ),
        struct.pack(f"<{n_layers}Q", *cfg["num_embeddings"]),
        struct.pack(f"<{len(token_map)}i", *token_map),
        struct.pack(f"<{n_layers * cfg['max_ngram_size']}q",
                    *[v for row in multipliers for v in row]),
        struct.pack(f"<{n_layers * n_hash_cols}q", *
                    [p for layer in primes_per_layer for row in layer for p in row]),
        struct.pack(f"<{n_layers * n_hash_cols}q", *
                    [o for row in offsets_per_layer for o in row]),
    ]
    return b"".join(chunks)


def validate_blob(blob: bytes, cfg: Dict[str, Any]) -> None:
    """Raise if the blob does not match the model config it claims to describe."""
    if len(blob) < HEADER_STRUCT.size:
        raise ValueError("meta file is truncated")
    magic, version, fingerprint, n_vocab, compressed_size, n_layers, max_ngram, n_heads, _head_dim, _pad_id = (
        HEADER_STRUCT.unpack(blob[: HEADER_STRUCT.size])
    )
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported format version {version}")
    if fingerprint != compute_fingerprint(cfg["model_dir"], cfg):
        raise ValueError("fingerprint mismatch, meta is stale")
    if compressed_size != cfg["compressed_vocab_size"]:
        raise ValueError(
            f"compressed vocab size {compressed_size} != config {cfg['compressed_vocab_size']}")
    if n_layers != len(cfg["layer_ids"]) or max_ngram != cfg["max_ngram_size"] or n_heads != cfg["n_heads"]:
        raise ValueError("meta shape does not match config")
    if cfg["vocab_size"] and n_vocab != cfg["vocab_size"]:
        raise ValueError(
            f"token map size {n_vocab} != config vocab_size {cfg['vocab_size']}")

    n_hash_cols = (max_ngram - 1) * n_heads
    expected = (
        HEADER_STRUCT.size
        + 8 * n_layers
        + 4 * n_vocab
        + 8 * n_layers * max_ngram
        + 2 * 8 * n_layers * n_hash_cols
    )
    if len(blob) != expected:
        raise ValueError(f"meta size {len(blob)} != expected {expected}")

    offset = HEADER_STRUCT.size
    num_embeddings = struct.unpack_from(f"<{n_layers}Q", blob, offset)
    offset += 8 * n_layers
    token_map = list(struct.unpack_from(f"<{n_vocab}i", blob, offset))
    offset += 4 * n_vocab
    primes = list(struct.unpack_from(
        f"<{n_layers * n_hash_cols}q", blob, offset + 8 * n_layers * max_ngram))

    if max(token_map) + 1 != compressed_size:
        raise ValueError(
            f"max(token_map)+1={max(token_map) + 1} != compressed vocab size {compressed_size}")
    for layer_idx, expected_rows in enumerate(num_embeddings):
        rows = sum(
            primes[layer_idx * n_hash_cols: (layer_idx + 1) * n_hash_cols])
        if rows != expected_rows:
            raise ValueError(
                f"layer {layer_idx}: sum(primes)={rows} != engram_num_embeddings={expected_rows}")


def cmd_ensure(args: argparse.Namespace) -> int:
    cfg = load_engram_config(args.model_dir)
    cfg["model_dir"] = args.model_dir

    if not args.force and os.path.exists(args.out):
        try:
            with open(args.out, "rb") as handle:
                validate_blob(handle.read(), cfg)
            return 0
        except (OSError, ValueError) as error:
            print(
                f"existing meta rejected ({error}), regenerating", file=sys.stderr)

    token_map, compressed_size = build_token_map(
        os.path.join(args.model_dir, "tokenizer.json"))
    # The config value is the single source of truth for both the blob and its fingerprint;
    # the C++ loader reads the same field, so they can never disagree about staleness.
    if not cfg["compressed_vocab_size"]:
        raise ValueError(
            "config has no engram_compressed_vocab_size; cannot derive the hash parameters")
    if compressed_size != cfg["compressed_vocab_size"]:
        raise ValueError(
            f"compressed vocab size {compressed_size} != config engram_compressed_vocab_size "
            f"{cfg['compressed_vocab_size']}"
        )

    primes_per_layer, offsets_per_layer = build_layout(cfg)
    multipliers = compute_multipliers(
        cfg["layer_ids"], cfg["max_ngram_size"], cfg["compressed_vocab_size"])
    fingerprint = compute_fingerprint(args.model_dir, cfg)
    blob = serialize(cfg, fingerprint, token_map, multipliers,
                     primes_per_layer, offsets_per_layer)
    validate_blob(blob, cfg)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "wb") as handle:
        handle.write(blob)
    print(
        f"wrote {args.out} ({len(blob)} bytes, fingerprint 0x{fingerprint:016x})")
    return 0


def main() -> int:
    # Deliberately flat: add_subparsers(required=...) needs argparse from Python 3.7+, and this
    # script is spawned with whatever python3 the host puts on PATH.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_dir", required=True,
                        help="model directory holding config.json and tokenizer.json")
    parser.add_argument("--out", required=True, help="output binary path")
    parser.add_argument("--force", action="store_true",
                        help="regenerate even if the existing file is valid")
    args = parser.parse_args()
    try:
        return cmd_ensure(args)
    except ImportError as error:
        print(
            f"missing python dependency: {error}\ninstall with: pip install tokenizers numpy", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError) as error:
        print(f"engram meta generation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
