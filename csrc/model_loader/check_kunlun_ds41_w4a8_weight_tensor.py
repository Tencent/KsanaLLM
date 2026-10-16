# Copyright 2026 Tencent Inc.  All rights reserved.
#
# ==============================================================================
#
# Kunlun XPU DeepSeek-V4.1-Flash W4A8 (QUANT_W4A8_KLX) model weight correctness verification.
#
# Verifies that the weights dumped by the Ksana LLM engine (Kunlun XPU) match the original
# safetensors checkpoint after the loader's transforms (TP/EP split, wq_a+wkv fusion, gate/up
# merge, INT4 pack, scale*7 / scale*127, DSpark wo_a host-dequant, etc.).
#
# I/O contract mirrors check_kunlun_kimi_w4a8_weight_tensor.py exactly:
#   Usage:
#     python check_kunlun_ds41_w4a8_weight_tensor.py <model_dir> <tp_size> <ep_size> [dump_path]
#   On success: writes a `SUCCESS` marker file under <dump_path> and exits 0.
#   On any failure: prints the mismatches and exits 1.
#
# Checkpoint layout note (differs from the dumped names):
#   * Backbone layers are `layers.N.*` in the checkpoint, dumped as `model.layers.N.*`.
#   * The three DSpark (MTP) stages are `mtp.{0,1,2}.*` in the checkpoint; the Ksana loader renames
#     them to `model.layers.{num_layer+0,+1,+2}.*` (= 40/41/42 for this 40-layer model), so this
#     script maps a dumped layer id >= num_layer back to `mtp.<id - num_layer>`.
#   * attn_sink is the one weight not yet aligned with xsglang; it is checked for shape only
#     (semantic/value alignment is tracked separately, see ds41_attn_sink_open_question.md).
#
# Only the ranks that were actually dumped are checked (the C++ single-card test dumps one rank).
#
# Platform: Kunlun XPU. Host-only: never touches the device.

import os
import re
import sys
import json

import numpy as np
import torch
from safetensors import safe_open

# ---- scale folding factors (W4A8_KLX) ----
INT4_SCALE_FACTOR = 7.0     # routed-expert INT4 scale = ckpt scale * 7
INT8_SCALE_FACTOR = 127.0   # every other INT8 linear scale = ckpt scale * 127

RTOL_F32 = 1e-4
ATOL_F32 = 1e-4
RTOL_BF16 = 1e-2            # dequantized / bf16-derived references
ATOL_BF16 = 1e-2


def convert_uint16_bf16_to_fp32(u16_arr):
    uint32_view = u16_arr.astype(np.uint32)
    bf16_padded = uint32_view << 16
    return bf16_padded.view(np.float32).copy()


# ============ comparison core ============

def compare(tensor_name, expected, rank, dump_path, mode="f32"):
    """mode: 'int8' (exact bit match) | 'f32' (allclose) | 'bf16' (bf16 bit passthrough, allclose)
    | 'bf16_ref' (tolerant allclose for host-dequantized references).

    `expected` is a torch.Tensor or numpy array in its natural dtype; this function normalizes both
    sides the same way the dump does (bf16 -> fp32 via the uint16 bit pattern)."""
    tensor_file = os.path.join(dump_path, str(rank), tensor_name + ".npy")
    if not os.path.isfile(tensor_file):
        print("  [SKIP] {} not in dump (rank {})".format(tensor_name, rank))
        return True
    dump_arr = np.load(tensor_file)

    # Normalize the expected tensor to a numpy array matching the dump's on-disk encoding.
    if isinstance(expected, torch.Tensor):
        if expected.dtype == torch.bfloat16:
            expected_arr = convert_uint16_bf16_to_fp32(expected.view(torch.uint16).numpy().astype(np.uint16))
        elif mode == "int8":
            expected_arr = expected.numpy().astype(np.int8)
        else:
            expected_arr = expected.to(torch.float32).numpy()
    else:
        expected_arr = np.asarray(expected)

    if dump_arr.dtype == np.uint16:
        dump_arr = convert_uint16_bf16_to_fp32(dump_arr)

    if dump_arr.shape != expected_arr.shape:
        print("  [FAIL] {} rank {}: shape mismatch dump{} != expected{}".format(
            tensor_name, rank, tuple(dump_arr.shape), tuple(expected_arr.shape)))
        return False

    if mode == "int8":
        if not np.array_equal(dump_arr, expected_arr):
            bad = int(np.sum(dump_arr != expected_arr))
            print("  [FAIL] {} rank {}: INT8 mismatch {}/{} ({:.4f}%)".format(
                tensor_name, rank, bad, dump_arr.size, 100.0 * bad / dump_arr.size))
            return False
        print("  [OK] {} rank {}: exact INT8 {}".format(tensor_name, rank, tuple(expected_arr.shape)))
        return True

    rtol, atol = (RTOL_BF16, ATOL_BF16) if mode == "bf16_ref" else (RTOL_F32, ATOL_F32)
    if not np.allclose(dump_arr.astype(np.float32), expected_arr.astype(np.float32), rtol=rtol, atol=atol):
        diff = np.abs(dump_arr.astype(np.float32) - expected_arr.astype(np.float32))
        print("  [FAIL] {} rank {}: not close, max_diff={}".format(tensor_name, rank, float(diff.max())))
        return False
    print("  [OK] {} rank {}: matched {} {}".format(tensor_name, rank, tuple(expected_arr.shape), mode))
    return True


def compare_shape_only(tensor_name, expected_shape, rank, dump_path):
    """attn_sink: value alignment is an open question, so only assert the shape is present+correct."""
    tensor_file = os.path.join(dump_path, str(rank), tensor_name + ".npy")
    if not os.path.isfile(tensor_file):
        print("  [SKIP] {} not in dump (rank {})".format(tensor_name, rank))
        return True
    dump_arr = np.load(tensor_file)
    if tuple(dump_arr.shape) != tuple(expected_shape):
        print("  [FAIL] {} rank {}: shape {} != expected {}".format(
            tensor_name, rank, tuple(dump_arr.shape), tuple(expected_shape)))
        return False
    print("  [OK] {} rank {}: shape {} (value check deferred, see ds41_attn_sink_open_question.md)".format(
        tensor_name, rank, tuple(dump_arr.shape)))
    return True


# ============ slicing helpers (mirror SplitOptTrans / TransSplitOptTrans) ============

def row_slice(t, rank, parts):
    n = (t.shape[0] + parts - 1) // parts
    return t[rank * n:min((rank + 1) * n, t.shape[0]), ...]


def col_slice(t, rank, parts):
    n = (t.shape[1] + parts - 1) // parts
    return t[:, rank * n:min((rank + 1) * n, t.shape[1])]


def expert_window(rank, experts_per_rank):
    start = rank * experts_per_rank
    return list(range(start, start + experts_per_rank))


# ============ checkpoint context ============

class Ctx(object):
    """Lazy checkpoint accessor + dims derived from the checkpoint tensors."""

    def __init__(self, model_dir):
        self._handles = {}
        self._key2file = {}
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            weight_map = json.load(open(index_path))["weight_map"]
            for key, fname in weight_map.items():
                self._key2file[key] = os.path.join(model_dir, fname)
        else:
            # Single-file checkpoint: index every key.
            for f in sorted(os.listdir(model_dir)):
                if f.endswith(".safetensors"):
                    path = os.path.join(model_dir, f)
                    with safe_open(path, framework="pt", device="cpu") as fh:
                        for key in fh.keys():
                            self._key2file[key] = path
        if not self._key2file:
            raise RuntimeError("no .safetensors found in {}".format(model_dir))

        config_file = os.path.join(model_dir, "config.json")
        cfg = json.load(open(config_file))
        if "text_config" in cfg:
            cfg = cfg["text_config"]
        self.num_layer = int(cfg["num_hidden_layers"])
        self.n_experts = int(cfg["n_routed_experts"])
        self.stage_experts = int(cfg.get("dspark_n_routed_experts") or self.n_experts)

        self.o_groups = 8      # dsv4_attn_config.o_groups
        self.o_lora = 1024     # dsv4_attn_config.o_lora_rank

    def has(self, key):
        return key in self._key2file

    def get(self, key):
        path = self._key2file[key]
        if path not in self._handles:
            self._handles[path] = safe_open(path, framework="pt", device="cpu")
        return self._handles[path].get_tensor(key)


def int8_scale(scale_t, factor=INT8_SCALE_FACTOR):
    return (scale_t.float() * factor).reshape(-1, 1)


# ============ top-level (non per-layer) weights ============

def check_top(ctx, name, rank, dump_path, tp):
    if name == "expert_map":
        # Auxiliary EP routing table built by the loader (DeepSeekV4WeightLoader::InitExpertMap), not a
        # checkpoint weight: INT32, and empty when EP runs standalone (no EPLB map). Accept on dtype.
        tensor_file = os.path.join(dump_path, str(rank), name + ".npy")
        if not os.path.isfile(tensor_file):
            print("  [SKIP] {} not in dump (rank {})".format(name, rank))
            return True
        arr = np.load(tensor_file)
        if arr.dtype != np.int32:
            print("  [FAIL] {} rank {}: expert_map dtype {} != int32".format(name, rank, arr.dtype))
            return False
        print("  [OK] {} rank {}: EP routing table, dtype int32, shape {} (auxiliary, no value check)".format(
            name, rank, tuple(arr.shape)))
        return True
    if name == "model.embed_tokens.weight":
        # TransSplitOptTrans(transpose=true) == column split, no net transpose: [vocab, hidden/tp].
        return compare(name, col_slice(ctx.get("embed.weight"), rank, tp), rank, dump_path, "bf16")
    if name == "lm_head.weight":
        # KUNLUN trans_b: SplitOptTrans(transpose=false) == plain row split: [vocab/tp, hidden].
        return compare(name, row_slice(ctx.get("head.weight"), rank, tp), rank, dump_path, "bf16")
    if name == "model.norm.weight":
        return compare(name, ctx.get("norm.weight"), rank, dump_path, "bf16")
    return None


# ============ per-layer / per-stage suffix handler ============
#
# `raw` is the checkpoint prefix for this dumped layer: "layers.N" for the backbone, "mtp.S" for a
# DSpark stage. `is_stage` selects the stage-only behaviors. `experts` is this rank's expert window.

def check_suffix(ctx, suffix, raw, experts, is_stage, rank, dump_path, dump_prefix, tp):
    def dn(s):
        return dump_prefix + s

    # ---- norms ----
    if suffix == "input_layernorm.weight":
        return compare(dn(suffix), ctx.get(raw + ".attn_norm.weight"), rank, dump_path, "bf16")
    if suffix == "post_attention_layernorm.weight":
        return compare(dn(suffix), ctx.get(raw + ".ffn_norm.weight"), rank, dump_path, "bf16")
    if suffix == "self_attn.q_norm.weight":
        return compare(dn(suffix), ctx.get(raw + ".attn.q_norm.weight"), rank, dump_path, "bf16")
    if suffix == "self_attn.kv_norm.weight":
        return compare(dn(suffix), ctx.get(raw + ".attn.kv_norm.weight"), rank, dump_path, "bf16")

    # ---- attention q/kv down-projection ----
    if not is_stage and suffix == "self_attn.wqkv_a.weight":
        # Backbone: wq_a + wkv fused along rows, untransposed, replicated.
        fused = torch.cat([ctx.get(raw + ".attn.wq_a.weight"), ctx.get(raw + ".attn.wkv.weight")], dim=0)
        return compare(dn(suffix), fused, rank, dump_path, "int8")
    if not is_stage and suffix == "self_attn.wqkv_a.weight_scale_inv":
        s = torch.cat([ctx.get(raw + ".attn.wq_a.scale"), ctx.get(raw + ".attn.wkv.scale")], dim=0)
        return compare(dn(suffix), int8_scale(s), rank, dump_path, "f32")
    if is_stage and suffix in ("self_attn.wq_a.weight", "self_attn.wkv.weight"):
        # DSpark stages keep wq_a / wkv un-fused, replicated.
        proj = suffix.split(".")[1]
        return compare(dn(suffix), ctx.get(raw + ".attn." + proj + ".weight"), rank, dump_path, "int8")
    if is_stage and suffix in ("self_attn.wq_a.weight_scale_inv", "self_attn.wkv.weight_scale_inv"):
        proj = suffix.split(".")[1]
        return compare(dn(suffix), int8_scale(ctx.get(raw + ".attn." + proj + ".scale")), rank, dump_path, "f32")

    # ---- wq_b (row split) ----
    if suffix == "self_attn.wq_b.weight":
        return compare(dn(suffix), row_slice(ctx.get(raw + ".attn.wq_b.weight"), rank, tp), rank, dump_path, "int8")
    if suffix == "self_attn.wq_b.weight_scale_inv":
        return compare(dn(suffix), int8_scale(row_slice(ctx.get(raw + ".attn.wq_b.scale"), rank, tp)),
                       rank, dump_path, "f32")

    # ---- wo_a ----
    if suffix == "self_attn.wo_a.weight":
        w = row_slice(ctx.get(raw + ".attn.wo_a.weight"), rank, tp)
        if is_stage:
            # DSpark: host-dequantized to bf16 (int8 * ckpt row scale), stays 2-D (no scale dumped).
            s = row_slice(ctx.get(raw + ".attn.wo_a.scale"), rank, tp).float()
            return compare(dn(suffix), (w.float() * s).to(torch.bfloat16), rank, dump_path, "bf16_ref")
        # Backbone: INT8 reshaped to [o_local_groups, o_lora, K] (metadata only).
        o_local = ctx.o_groups // tp
        w3 = w.reshape(o_local, ctx.o_lora, w.shape[1])
        return compare(dn(suffix), w3, rank, dump_path, "int8")
    if suffix == "self_attn.wo_a.weight_scale_inv":
        if is_stage:
            # Folded into the dequantized weight; the dump must not contain it.
            tensor_file = os.path.join(dump_path, str(rank), dn(suffix) + ".npy")
            if os.path.isfile(tensor_file):
                print("  [FAIL] {} rank {}: stage wo_a scale should not be dumped (folded into dequant)".format(
                    dn(suffix), rank))
                return False
            print("  [OK] {} rank {}: absent as expected (folded into dequantized wo_a)".format(dn(suffix), rank))
            return True
        s = int8_scale(row_slice(ctx.get(raw + ".attn.wo_a.scale"), rank, tp))
        o_local = ctx.o_groups // tp
        return compare(dn(suffix), s.reshape(o_local, ctx.o_lora, 1), rank, dump_path, "f32")

    # ---- wo_b (column split along K; scale replicated) ----
    if suffix == "self_attn.wo_b.weight":
        return compare(dn(suffix), col_slice(ctx.get(raw + ".attn.wo_b.weight"), rank, tp), rank, dump_path, "int8")
    if suffix == "self_attn.wo_b.weight_scale_inv":
        return compare(dn(suffix), int8_scale(ctx.get(raw + ".attn.wo_b.scale")), rank, dump_path, "f32")

    # ---- attn_sink (open question: shape only) ----
    if suffix == "self_attn.attn_sink":
        return compare_shape_only(dn(suffix), tuple(ctx.get(raw + ".attn.attn_sink").shape), rank, dump_path)

    # ---- compressor (backbone only; standalone, replicated, bf16) ----
    if suffix in ("self_attn.compressor.norm.weight", "self_attn.compressor.wkv.weight",
                  "self_attn.compressor.wgate.weight"):
        key = raw + ".attn." + suffix[len("self_attn."):]
        if not ctx.has(key):
            print("  [SKIP] {} not in ckpt".format(key))
            return True
        return compare(dn(suffix), ctx.get(key), rank, dump_path, "bf16")

    # ---- indexer (backbone only) ----
    if suffix == "self_attn.indexer.wq_b.weight":
        return compare(dn(suffix), ctx.get(raw + ".attn.indexer.wq_b.weight"), rank, dump_path, "int8")
    if suffix == "self_attn.indexer.wq_b.weight_scale_inv":
        return compare(dn(suffix), int8_scale(ctx.get(raw + ".attn.indexer.wq_b.scale")), rank, dump_path, "f32")
    if suffix in ("self_attn.indexer.wk.weight", "self_attn.indexer.k_norm.weight",
                  "self_attn.indexer.weights_proj.weight"):
        key = raw + ".attn." + suffix[len("self_attn."):]
        return compare(dn(suffix), ctx.get(key), rank, dump_path, "bf16")

    # ---- engram (backbone only; replicated) ----
    if suffix == "engram.wkv.weight":
        return compare(dn(suffix), ctx.get(raw + ".engram.wkv.weight"), rank, dump_path, "int8")
    if suffix == "engram.wkv.weight_scale_inv":
        return compare(dn(suffix), int8_scale(ctx.get(raw + ".engram.wkv.scale")), rank, dump_path, "f32")
    if suffix in ("engram.q_weight", "engram.k_weight"):
        # suffix is e.g. "engram.q_weight" -> checkpoint key "layers.N.engram.q_weight".
        return compare(dn(suffix), ctx.get(raw + "." + suffix), rank, dump_path, "bf16")

    # ---- MoE routed experts (stacked per-expert, this rank's window) ----
    if suffix == "mlp.experts.up_gate_proj.weight":
        outs = [torch.cat([ctx.get("{}.ffn.experts.{}.w1.weight".format(raw, g)),
                           ctx.get("{}.ffn.experts.{}.w3.weight".format(raw, g))], dim=0) for g in experts]
        return compare(dn(suffix), torch.stack(outs, dim=0), rank, dump_path, "int8")
    if suffix == "mlp.experts.up_gate_proj.weight_scale_inv":
        outs = [torch.cat([ctx.get("{}.ffn.experts.{}.w1.scale".format(raw, g)).float() * INT4_SCALE_FACTOR,
                           ctx.get("{}.ffn.experts.{}.w3.scale".format(raw, g)).float() * INT4_SCALE_FACTOR],
                          dim=0).reshape(-1, 1) for g in experts]
        return compare(dn(suffix), torch.stack(outs, dim=0), rank, dump_path, "f32")
    if suffix == "mlp.experts.down_proj.weight":
        outs = [ctx.get("{}.ffn.experts.{}.w2.weight".format(raw, g)) for g in experts]
        return compare(dn(suffix), torch.stack(outs, dim=0), rank, dump_path, "int8")
    if suffix == "mlp.experts.down_proj.weight_scale_inv":
        outs = [(ctx.get("{}.ffn.experts.{}.w2.scale".format(raw, g)).float() * INT4_SCALE_FACTOR).reshape(-1, 1)
                for g in experts]
        return compare(dn(suffix), torch.stack(outs, dim=0), rank, dump_path, "f32")

    # ---- MoE router gate ----
    if suffix == "mlp.gate.weight":
        return compare(dn(suffix), ctx.get(raw + ".ffn.gate.weight"), rank, dump_path, "bf16")
    if suffix == "mlp.gate.e_score_correction_bias":
        return compare(dn(suffix), ctx.get(raw + ".ffn.gate.bias").float(), rank, dump_path, "f32")

    # ---- shared expert (gate_up row split, down column split) ----
    if suffix == "mlp.shared_expert.gate_up_proj.weight":
        g = row_slice(ctx.get(raw + ".ffn.shared_experts.w1.weight"), rank, tp)
        u = row_slice(ctx.get(raw + ".ffn.shared_experts.w3.weight"), rank, tp)
        return compare(dn(suffix), torch.cat([g, u], dim=0), rank, dump_path, "int8")
    if suffix == "mlp.shared_expert.gate_up_proj.weight_scale_inv":
        g = row_slice(ctx.get(raw + ".ffn.shared_experts.w1.scale"), rank, tp).float() * INT8_SCALE_FACTOR
        u = row_slice(ctx.get(raw + ".ffn.shared_experts.w3.scale"), rank, tp).float() * INT8_SCALE_FACTOR
        return compare(dn(suffix), torch.cat([g, u], dim=0).reshape(-1, 1), rank, dump_path, "f32")
    if suffix == "mlp.shared_expert.down_proj.weight":
        return compare(dn(suffix), col_slice(ctx.get(raw + ".ffn.shared_experts.w2.weight"), rank, tp),
                       rank, dump_path, "int8")
    if suffix == "mlp.shared_expert.down_proj.weight_scale_inv":
        return compare(dn(suffix), int8_scale(ctx.get(raw + ".ffn.shared_experts.w2.scale")), rank, dump_path, "f32")

    # ---- Hyper-Connection tables (f32, replicated) ----
    if suffix in ("hc_attn_base", "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"):
        return compare(dn(suffix), ctx.get(raw + "." + suffix).float(), rank, dump_path, "f32")

    # ---- DSpark stage-only ----
    if is_stage and suffix == "main_proj.weight":
        return compare(dn(suffix), ctx.get(raw + ".main_proj.weight"), rank, dump_path, "int8")
    if is_stage and suffix == "main_proj.weight_scale_inv":
        return compare(dn(suffix), int8_scale(ctx.get(raw + ".main_proj.scale")), rank, dump_path, "f32")
    if is_stage and suffix == "main_norm.weight":
        return compare(dn(suffix), ctx.get(raw + ".main_norm.weight"), rank, dump_path, "bf16")
    if is_stage and suffix == "shared_head.norm.weight":
        # DSpark final stage: shared_head.norm <- mtp.<S>.norm.weight.
        return compare(dn(suffix), ctx.get(raw + ".norm.weight"), rank, dump_path, "bf16")
    if is_stage and suffix == "markov_head.markov_w1.weight":
        return compare(dn(suffix), ctx.get(raw + ".markov_head.embed.weight"), rank, dump_path, "bf16")
    if is_stage and suffix == "markov_head.markov_w2.weight":
        return compare(dn(suffix), ctx.get(raw + ".markov_head.head.weight"), rank, dump_path, "bf16")

    return None  # unknown suffix


# ============ dispatch ============

def check_one(ctx, dump_name, rank, dump_path, tp, ep):
    m = re.match(r"^model\.layers\.(\d+)\.(.+)$", dump_name)
    if m:
        layer_idx = int(m.group(1))
        suffix = m.group(2)
        if layer_idx >= ctx.num_layer:
            # DSpark stage: model.layers.<num_layer + S> <- mtp.S
            stage = layer_idx - ctx.num_layer
            experts = expert_window(rank, ctx.stage_experts // ep)
            return check_suffix(ctx, suffix, "mtp.{}".format(stage), experts, True, rank, dump_path,
                                "model.layers.{}.".format(layer_idx), tp)
        experts = expert_window(rank, ctx.n_experts // ep)
        return check_suffix(ctx, suffix, "layers.{}".format(layer_idx), experts, False, rank, dump_path,
                            "model.layers.{}.".format(layer_idx), tp)
    return check_top(ctx, dump_name, rank, dump_path, tp)


def main():
    if len(sys.argv) < 4:
        print("Usage: python check_kunlun_ds41_w4a8_weight_tensor.py <model_dir> <tp_size> <ep_size> [dump_path]")
        sys.exit(1)

    model_dir = sys.argv[1]
    tp_size = int(sys.argv[2])
    ep_size = int(sys.argv[3])
    if not os.path.isdir(model_dir):
        print("Model dir {} does not exist.".format(model_dir))
        sys.exit(1)

    if len(sys.argv) >= 5:
        dump_path = sys.argv[4]
    else:
        dump_path = os.path.join(os.getcwd(), os.path.basename(model_dir.rstrip("/")))
    if not os.path.isdir(dump_path):
        print("Dump path {} does not exist.".format(dump_path))
        sys.exit(1)

    ctx = Ctx(model_dir)
    print("ckpt: num_layer={}, n_experts={}, stage_experts={}".format(
        ctx.num_layer, ctx.n_experts, ctx.stage_experts))
    print("dump: {}, TP={}, EP={} (attn_tp=tp)".format(dump_path, tp_size, ep_size))

    # Only check the ranks that were actually dumped (the single-card C++ test dumps one rank).
    available_ranks = [i for i in range(max(tp_size, ep_size))
                       if os.path.isdir(os.path.join(dump_path, str(i)))]
    if not available_ranks:
        print("No rank directories found under {}".format(dump_path))
        sys.exit(1)
    print("Detected rank directories: {}".format(available_ranks))

    all_passed = True
    total = passed = failed = unknown = 0
    for rank in available_ranks:
        print("\n===== Checking rank {} =====".format(rank))
        rank_dir = os.path.join(dump_path, str(rank))
        for f in sorted(os.listdir(rank_dir)):
            if not f.endswith(".npy"):
                continue  # engram.embed stays on host and is dumped as .meta.json only
            dump_name = f[:-len(".npy")]
            total += 1
            try:
                result = check_one(ctx, dump_name, rank, dump_path, tp_size, ep_size)
            except KeyError as e:
                print("  [FAIL] {} rank {}: missing ckpt tensor {}".format(dump_name, rank, e))
                result = False
            if result is None:
                print("  [UNKNOWN] {} rank {}: no handler for this dump name; extend the script".format(
                    dump_name, rank))
                unknown += 1
                all_passed = False
            elif result:
                passed += 1
            else:
                failed += 1
                all_passed = False

    print("\n===== summary: total={} pass={} fail={} unknown={} =====".format(total, passed, failed, unknown))

    if all_passed:
        print("All checks PASSED!")
        success_file = os.path.join(dump_path, "SUCCESS")
        open(success_file, "a").close()
        sys.exit(0)
    print("Some checks FAILED! See details above.")
    sys.exit(1)


if __name__ == "__main__":
    main()
