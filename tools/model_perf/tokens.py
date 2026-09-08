#!/usr/bin/env python3
"""Deterministic token generation from model-perf-spec.md §3.4."""

from __future__ import annotations


def request_seed(token_seed: int, batch_idx: int, dp_id: int, replica_n: int) -> int:
    """Per-request seed. replica_n is the copy index inside one requests[] item."""
    offset = (int(batch_idx) * 100000 + int(dp_id) * 10000 + int(replica_n)) & 0xFFFFFFFF
    return (int(token_seed) ^ offset) & 0xFFFFFFFF


def generate_tokens(token_num: int, seed: int, vocab: int) -> list:
    v = vocab if vocab > 0 else 1
    state = (seed & 0xFFFFFFFF) if seed != 0 else 0x6D2B79F5
    out = []
    for _ in range(token_num):
        state ^= (state << 13) & 0xFFFFFFFF
        state &= 0xFFFFFFFF
        state ^= (state >> 17)
        state &= 0xFFFFFFFF
        state ^= (state << 5) & 0xFFFFFFFF
        state &= 0xFFFFFFFF
        out.append(state % v)
    return out
