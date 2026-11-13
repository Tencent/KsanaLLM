# Qwen4-Exp ↔ sglang parity: operator pairs, plan, and progress

Companion to `README.md`. The README says *how* to run the harness and *what*
each checkpoint means; this file states the operator-pair sequence that was
chosen for the comparison, why the layer coverage set is what it is, and where
each pair currently stands.

Numbers below are the worst case over all layers that carry the given operator,
taken from `compare_layers.py --ksana-dump <dir>` on the 8-layer truncated
checkpoint at TP=1 with the fixed prompt (2026-09-17).

## 1. Coverage set

The truncated checkpoint keeps layers 0-7 (plus embedding, PLE table, final
norm, lm_head). The model's own structure decides the minimum:

| structure fact (from `config.json`) | what it forces |
| --- | --- |
| `layer_types` = `[linear, linear, linear, full_attention] * 12` | the set must contain both a GDN layer and a full-attention layer |
| `ple_layer_ids = [2]` (1-based, HF layer 1) | the set must contain layer 1 |
| every layer is MoE (no `first_k_dense_replace`, no `mlp_layer_types`) | any layer covers the MoE branch |
| mixed quantization: `modules_to_not_convert` keeps all but the routed experts in BF16 | any layer covers both quantization paths at once |
| `hyper_connection` on every block, plus one tail mixer | covered by any layer, tail covered by the last |
| `mtp_num_hidden_layers = 1` | the MTP layer must be checked **separately**; it is not part of the main-model prefix |

Four layers (0-3) would already satisfy every rule, which is what the reference
procedure recommends for this model. N=8 was used instead, and is a strict
superset: it covers **two** full-attention layers (3 and 7) rather than one, and
six GDN layers rather than three. The extra full-attention layer is what makes
the two attention-internal divergences distinguishable from noise — a single
observation cannot separate "consistently wrong" from "one unlucky layer" — and
the extra GDN layers show that the linear-attention error does not grow with
depth. The cost is one truncation and one capture, both already paid.

MTP is the one rule above that the current coverage set does **not** satisfy.
See §4.5.

## 2. Operator-pair sequence

Forward order. "sglang" is the dumped module name; "KsanaLLM" is the tensor the
harness writes for it. Pairs marked *(assembled)* or *(reshaped)* do not match
tensor-for-tensor and are described in the README.

| # | sglang name | KsanaLLM side | applies to |
| --- | --- | --- | --- |
| 1 | `model.embed_tokens` | dense embedding lookup, before hc bank expansion | once |
| 2 | `model.layers.N.ple.key_proj` | `PleScratch::key` | PLE layer (1) |
| 3 | `model.layers.N.ple.value_proj` | `PleScratch::value` | PLE layer |
| 4 | `model.layers.N.ple.norm_key` | `key_normed` | PLE layer |
| 5 | `model.layers.N.ple.norm_query` | `query_normed` | PLE layer |
| 6 | `model.layers.N.ple.norm_conv` | `gated_normed` | PLE layer |
| 7 | `model.layers.N.attn_hyper_connection.hc_norm` | normed bank after attention `ForwardMix` | every layer |
| 8 | `model.layers.N.qkv_proj` | four GEMMs `qsa.{q,gate,k,v}_raw` *(assembled)* | full-attn (3, 7) |
| 9 | `model.layers.N.indexer.index_qk_proj` | indexer projection before the fused prep | full-attn |
| 10 | `model.layers.N.attn` | attention output **before** the output gate | full-attn |
| 11 | `model.layers.N.o_proj` | QSA output projection | full-attn |
| 12 | `model.layers.N.linear_attn.attn` | GDN chunk-O output *(reshaped)* | GDN (0,1,2,4,5,6) |
| 13 | `model.layers.N.linear_attn.norm` | `RMSNorm(o_delta) * act(z)` *(reshaped)* | GDN |
| 14 | `model.layers.N.linear_attn.out_proj` | GDN output projection | GDN |
| 15 | `model.layers.N.mlp_hyper_connection.hc_norm` | normed bank after MLP `ForwardMix` | every layer |
| 16 | `model.layers.N.mlp.gate` | router logits | every layer |
| 17 | `model.layers.N.mlp.topk` | recomputed from each engine's own gate dump | every layer |
| 18 | `model.layers.N.mlp.shared_expert.down_proj` | shared-expert output after `TwoLayeredFFN` | every layer |
| 19 | `model.layers.N.mlp.experts` | routed-expert output | every layer |
| 20 | `model.hyper_connection_mixer.hc_norm` | tail mixer normed bank | once |
| 21 | `model` / `logits_processor` | `/forward` stages `transformer`, `layernorm`, `logits` | once |

Two sglang dumps have no KsanaLLM counterpart by design:
`mlp.shared_expert.gate_up_proj` and `mlp.shared_expert.act_fn` live inside
`TwoLayeredFFN`, which is shared with other models; pair 18 covers the branch.

## 3. Progress

Gate: `rel <= 0.05 or abs <= 0.02`, **and** `cos >= 0.999`. That is at least as
strict as the FP8-blockwise guidance (`atol=5e-2, rtol=5e-2`) on every axis, and
adds a direction check the threshold alone does not give.

**73/73 per-layer checkpoints pass.** Worst case per operator:

| # | operator | layers | worst max\|diff\| | worst rel | worst cos |
| --- | --- | --- | --- | --- | --- |
| 1 | `embed_tokens` | - | 0 | 0 | 0.99999994 |
| 2 | `ple.key_proj` | 1 | 0 | 0 | 1.00000000 |
| 3 | `ple.value_proj` | 1 | 0 | 0 | 1.00000000 |
| 4 | `ple.norm_key` | 1 | 0 | 0 | 1.00000000 |
| 5 | `ple.norm_query` | 1 | 0.0625 | 0.0060976 | 0.99998677 |
| 6 | `ple.norm_conv` | 1 | 0.0625 | 0.0037879 | 0.99999189 |
| 7 | `attn_hyper_connection.hc_norm` | 0-7 | 0.28125 | 0.0072917 | 0.99982226 |
| 8 | `qkv_proj` | 3, 7 | 0.0625 | 0.0059524 | 0.99998337 |
| 9 | `indexer.index_qk_proj` | 3, 7 | 0.0495605 | 0.0071656 | 0.99996126 |
| 10 | `attn` | 3, 7 | 0.15625 | 0.014881 | 0.99997514 |
| 11 | `o_proj` | 3, 7 | 0.0098877 | 0.0084388 | 0.99992824 |
| 12 | `linear_attn.attn` | 0,1,2,4,5,6 | 0.000976562 | 0.0147059 | 0.99996305 |
| 13 | `linear_attn.norm` | 0,1,2,4,5,6 | 0.03125 | 0.0107143 | 0.99989742 |
| 14 | `linear_attn.out_proj` | 0,1,2,4,5,6 | 0.0117188 | 0.012987 | 0.99987853 |
| 15 | `mlp_hyper_connection.hc_norm` | 0-7 | 0.264893 | 0.01098 | 0.99983001 |
| 16 | `mlp.gate` | 0-7 | 0.0625 | 0.0070922 | 0.99999702 |
| 17 | `mlp.topk` | 0-7 | ids and weights agree, weight tol 0.02 | | |
| 18 | `mlp.shared_expert.down_proj` | 0-7 | 0.0078125 | 0.0226244 | 0.99978518 |
| 19 | `mlp.experts` | 0-7 | 0.00846863 | 0.15625\* | 0.99630785\* |
| 20 | `hyper_connection_mixer.hc_norm` | - | 1 | 0.0173913 | 0.99979979 |

\* Layers 5 and 7 only. Both exceed the plain gate and pass under the router-tie
rule: the router keeps the 10 highest of 512 bf16 logits, whose spacing near -4
is 0.03125, so the 10th and 11th expert are frequently equal and the two engines
legitimately keep different experts. The affected rows are named in the output
(layer 5 rows 0-2, layer 7 rows 3-4) rather than hidden.
`compare_router_topk.py` independently finds the same two layers and only those.
Excluding those rows, the worst `mlp.experts` result is layer 3 at
`rel=0.0447761, cos=0.99916726`.

End to end (pair 21):

```
hidden(transformer): max|diff|=0.375     rel=0.0163043  cos=0.99978304
hidden(layernorm):   max|diff|=0.375     rel=0.0163043  cos=0.99978304
logits:              max|diff|=0.0820312 rel=0.0257353  cos=0.99973607
top1 match=True  top5 set match=True
```

### Bisections that this sequence actually resolved

* Pairs 8-11 were added after `o_proj` alone proved too coarse to locate the
  attention divergences. Two of them were not numeric bugs at all: the
  `qkv_proj` layout (per-head interleave of q and gate) and the `attn` dump
  point (sglang's hook captures the value **before** the in-place output gate).
  Both are recorded in the README because both look like precision failures and
  are not.
* Pairs 12-14 confirmed that the GDN error does not accumulate: the chunk-O
  output is the tightest checkpoint in the whole sequence
  (`max|diff| = 9.77e-4`), and the growth to `out_proj` is the projection's own
  bf16 rounding.

## 4. Test-checklist status

Against the reference checklists.

### 4.1 Basic

| case | status |
| --- | --- |
| `smoke_n_layer` | done — 8-layer TP=1 server serves the fixed prompt, finite output |
| `forward_full_layer` | done — full 48 layers at TP=8, 180.008B parameters, no OOM |
| `n_layer_allclose_sglang` | done — 73/73 checkpoints, logits `cos=0.99973607`, top-1/top-5 match |
| `batch_prefill` | partial — single-request prefill at several lengths during smoke; the `batch=[1,2,4] x seq=[8,32,128]` sweep has not been run |
| `decode_after_prefill` | done — prefill plus multi-step decode in both the TP=2 and TP=8 smokes, `finish_reason=stop` |

### 4.2 TP

| case | status |
| --- | --- |
| `tp_1_vs_sglang_tp_1` | done — this harness |
| `tp_2_vs_sglang_tp_2` | partial — TP=2 runs and was debugged layer by layer, but against the torch reference chain, not against sglang |
| `tp_4_vs_tp_1_consistency` | not run |
| `tp_8_vs_sglang_tp_8` | partial — TP=8 passes the 8-layer chain against the torch reference chain; the sglang-side comparison is TP=1 only, because the module-side dumps write from rank 0 and rank 0 holds only its shard of the attention heads |

### 4.3 Quantization

| case | status |
| --- | --- |
| `fp8_blockwise_allclose` | done — pair 19 is the FP8 path (`weight_block_size: [128,128]`, dynamic activation scale), checked on all 8 layers |
| `fp8_per_tensor_allclose` | not applicable — `weight_per_tensor: false`, `act_per_tensor: false` |
| `w4a8_moe_allclose` | not applicable |
| `mixed_quant_allclose` | done — this checkpoint is mixed by construction: `modules_to_not_convert` has 943 entries and keeps everything except the routed experts in BF16 (attention projections, indexer, the whole GDN block, router gate, shared expert, every hyper-connection weight, PLE, embedding, `lm_head`). Pairs 1 and 7-18 are therefore the BF16 side and pair 19 the FP8 side, on every layer of the coverage set |

### 4.4 MoE

| case | status |
| --- | --- |
| `router_topk_correct` | done — `compare_router_topk.py`, 8/8 layers |
| `shared_expert_correct` | done — pair 18, 8/8 layers |
| `ep_tp_hybrid` | done as a smoke — the TP=8 run uses `expert_para_size=8` (64 of 512 experts per card) and returns finite output; not compared against sglang |

### 4.5 MTP

| case | status |
| --- | --- |
| `mtp_layer_forward` | **not run** |
| `mtp_speculative_decode` | **not run** |

The MTP path (`mtp_num_hidden_layers = 1`) is written but has never been
executed. It is the one structural branch of this model with no verification
evidence, and the truncated checkpoint drops the MTP weights, so closing it
needs its own fixture rather than an extension of this harness.

## 5. Deliberate divergences from the reference procedure

* **The dump code is not removed after the comparison passes.** The reference
  procedure treats dumping as temporary instrumentation. Here it is committed
  and gated on `QWEN4_EXP_DUMP_DIR`: with the variable unset every call site is
  a no-op, so production pays nothing, and the comparison can be repeated after
  any change without re-patching the model. The `Arm`/`SaveArmed` mechanism
  exists for the same reason — it keeps a decode-only forward from overwriting
  the prefill dump.
* **The truncated checkpoint directory is kept.** Re-truncating costs 81.3 GB of
  copying, and the frozen sglang reference under `ref/` is only meaningful
  against that exact directory.
* **Weight truncation used the loader, not a rewritten safetensors set** — the
  recommended minimal-change option. `num_hidden_layers` decides the loop count
  and the extra tensors are ignored.
* **The pass gate adds a cosine term** on top of the recommended thresholds, and
  is not looser than them on any axis.

## 6. Run-to-run determinism of the KsanaLLM side

The gate above compares KsanaLLM against sglang; it is not a self-repeat test.
It is worth knowing whether the KsanaLLM dump is a fixed quantity at all,
because it is not, for one specific range of row counts.

`_hc_mix_persistent_kernel` accumulates `normed @ w_down^T` into the fp32
scratch `t_raw` with device-scope `tl.atomic_add`
(`3rdparty/LLM_kernels/.../qwen4_exp_hc_mix/hc_mix_triton.py`), so partial sums
from different k-chunks land in completion order and `t_raw` is never bitwise
reproducible. `tools/hc_mix_determinism_probe.py` measures how far that jitter
travels: it reaches the kernel's bf16 output at row counts of 8 and above. This
harness pins the input at 5 rows, which sits inside that band.

Measured here on the 8-layer checkpoint at TP=1, by repeating one identical
`/forward` and diffing all 79 dump files:

| rows | repeats | repeats differing from the first |
| --- | --- | --- |
| 5 | 6 | 2 (23 of 79 checkpoints each) |
| 16 | 2 | 1 (69 of 79 checkpoints) |

At 16 rows the first checkpoint to differ in forward order is
`model.layers.0.mlp.gate` (4 of 8192 elements, `max|diff| = 0.00195312`, exactly
one bf16 ulp), and the divergence then spreads through every later layer. At
5 rows the first checkpoint to differ is `model.layers.5.mlp.gate` (1 of 2560
elements, the same one ulp); layers 0-4 are bitwise identical in every repeat.
The jitter lands in the router logits, and the 10th and 11th of 512 of those sit
on a bf16 boundary (spacing 0.03125 near -4), so a single ulp changes which
expert is selected. **That is the same mechanism, on the same two layers, that
the router-tie rule already excuses** — not a new failure mode.

The gate is robust to it. Both 5-row draws were put through the full gate and
both pass:

```
ksana dump = repeat 1:  73/73 checkpoints, 8/8 routers
ksana dump = repeat 3:  73/73 checkpoints, 8/8 routers
```

Those two repeats differ from each other in 23 of 79 checkpoints, and each is
within tolerance of sglang. The 73/73 result therefore does not depend on which
draw happened to be captured.

Row counts above 16 take the unfused cuBLAS fallback
(`HyperConnectionLayer::ForwardMix`, `fused_path_ok_ && rows <= 16`), which has
no atomics. The non-reproducible band is therefore exactly 5 to 16 rows: short
prompts and small decode batches. This does not affect the parity conclusion,
but it does mean greedy generation is not bit-reproducible for those prompts:
`compare_generation.py` observed the same 16-token request produce two different
continuations, and one repeat stopped early on EOS. Making it reproducible is a
one-line change to that gate (`rows <= 4`) at the cost of the fused fast path,
or a change to the kernel; it is a performance trade rather than a correctness
fix, so it is recorded here rather than applied.

Decode dumps inherit the same draw, and add no jitter of their own. Five
generation runs of the same prompt (`QWEN4_EXP_DUMP_PER_FORWARD=1`, 73 decode
checkpoints each) produced two distinct prefill hashes; the two runs on the same
prefill hash produced byte-identical dumps at all seven decode steps, while the
other attractor differed in 19 of 73 decode checkpoints, first at
`model.layers.6.linear_attn.norm` (`max|diff|=0.001953125`). The one-row decode
forward is therefore bit-reproducible given identical history, and the
cross-engine decode comparison does not depend on which hc-mix draw was
captured: both attractors give the same `58/67` result and the same first
divergence.
