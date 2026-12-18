# Qwen4-Exp ↔ sglang parity harness

Runtime activation dumping and dispatch/call-count tracing have been removed.
The intermediate-activation capture instructions below describe the historical
implementation at commit `85d71bbfe`; the comparison scripts can still read
previously captured files. Current builds support the `request_target` and
generated-text comparisons without the removed `QWEN4_EXP_DUMP_*` switches.

Layer-by-layer correctness check for the Qwen4-Exp (Qwen3.8-Flash-Next-FP8)
KsanaLLM implementation. Both engines load the **same truncated 8-layer
checkpoint** and receive the **same fixed prompt**, so their intermediate
activations can be compared directly instead of only comparing generated text.

Reference engine: sglang from the branch that carries `qwen4_exp.py`
(PR #36497). The reference is captured once and frozen under `ref/`, so the
KsanaLLM side can be re-checked after any change without re-running sglang.

`PARITY_PLAN.md` carries the operator-pair sequence in forward order, why the
coverage set is 8 layers, the per-operator result table, and which items of the
verification checklist are still open.

## Fixed input

```
prompt      "The capital of France is"
token ids   [760, 6511, 314, 9338, 369]
```

The ids are pinned instead of the text so both engines see byte-identical
input regardless of `add_special_tokens`.

## What is compared

End-to-end (`compare_stages.py`), no code change needed on either side:

| stage | KsanaLLM `request_target` | sglang key |
| --- | --- | --- |
| hidden states | `transformer` | `model` |
| hidden states | `layernorm` | `model` |
| logits | `logits` | `logits_processor` |

`transformer` and `layernorm` are expected to be identical: Qwen4ExpModel has
no final norm (`qwen4_exp.py` deletes `self.norm`), so the tail is the
hyper-connection mixer on both sides.

Per layer (`compare_layers.py`), needs the server started with
`QWEN4_EXP_DUMP_DIR`:

| checkpoint | KsanaLLM tensor |
| --- | --- |
| `model.embed_tokens` | dense embedding lookup, before the hc bank expansion |
| `model.layers.N.ple.key_proj` | PLE key projection (`PleScratch::key`) |
| `model.layers.N.ple.value_proj` | PLE value projection (`PleScratch::value`) |
| `model.layers.N.ple.norm_key` | grouped RMSNorm on key (`key_normed`) |
| `model.layers.N.ple.norm_query` | grouped RMSNorm on the hc-concat hidden (`query_normed`) |
| `model.layers.N.ple.norm_conv` | norm before the short conv (`gated_normed`) |
| `model.layers.N.attn_hyper_connection.hc_norm` | normed bank after the attention `ForwardMix` |
| `model.layers.N.qkv_proj` | fused q/gate/k/v projection, reassembled from four GEMMs (full-attention layers) |
| `model.layers.N.indexer.index_qk_proj` | QSA indexer projection, before the fused prep (full-attention layers) |
| `model.layers.N.attn` | attention output **before** the output gate (full-attention layers) |
| `model.layers.N.linear_attn.attn` | GDN chunk-O output, before the gated norm (linear-attention layers) |
| `model.layers.N.linear_attn.norm` | `RMSNorm(o_delta) * act(z)` (linear-attention layers) |
| `model.layers.N.linear_attn.out_proj` | GDN output (linear-attention layers) |
| `model.layers.N.o_proj` | QSA/MHA output (full-attention layers) |
| `model.layers.N.mlp_hyper_connection.hc_norm` | normed bank after the MLP `ForwardMix` |
| `model.layers.N.mlp.gate` | router logits |
| `model.layers.N.mlp.shared_expert.down_proj` | shared-expert output after `TwoLayeredFFN` |
| `model.layers.N.mlp.experts` | routed-expert output |
| `model.hyper_connection_mixer.hc_norm` | tail mixer normed bank |

sglang never dumps the residual bank itself, but both `hc_norm` tensors are
RMSNorms of the bank entering each block, so the chain still localises the
first layer that diverges.

`model.embed_tokens` is the cheapest guard that both engines were fed
byte-identical input: a tokenizer or prompt mismatch invalidates every
downstream comparison while still looking plausible.

The PLE checkpoints land on layer 1 on both sides: sglang's `ple_layer_ids` is
1-based and KsanaLLM converts it to zero-based at parse time, so the
configured `[2]` is HF layer 1 in both engines.

### The five attention-internal checkpoints

These bisect the two attention blocks, which were previously covered only by
their outputs (`o_proj` / `linear_attn.out_proj`). Three of them need more than
a name-to-name file pair:

* **`qkv_proj`.** sglang runs one fused GEMM; KsanaLLM runs four. The four
  pieces are dumped as `qsa.{q,gate,k,v}_raw` and `compare_layers.py`
  reassembles them. sglang's layout **interleaves q and gate per head**
  (`[h0.q|h0.gate|h1.q|h1.gate|...]`, period 2*head_dim) and then appends k and
  v; see `qwen3_5.py`, which splits `[q_size*2, kv_size, kv_size]` and then
  `torch.chunk(q_gate.view(..., num_heads, -1), 2, dim=-1)`. The dense reading
  (all q, then all gate) is wrong and measurably so: it scores `cos=0.339` with
  `max|diff|=14.9`, against `cos=0.99999` for the interleaved one.
  `num_heads` is read from the gate dump, which is the only one of the four
  that keeps its 3D per-head shape (`Linear::Forward` flattens the others).

* **`attn`.** sglang's `attn` is the **pre-gate** attention output, not the
  gated one. `qwen4_exp.py` calls `self.attn(...)` and only then
  `fused_sigmoid_mul(attn_output, gate, inplace=True)`, while the dump hook
  copies the output with `.cpu()` the moment the submodule returns, so the
  in-place gate never reaches the saved tensor. KsanaLLM dumps the same point,
  above its own in-place `output_gate_`. Dumping after the gate instead gives
  `cos=0.86`/`0.80` on layers 3/7 while `o_proj` still passes — a
  self-inconsistent result that is a hook-timing artefact, not a bug.

* **`linear_attn.attn` / `linear_attn.norm`.** The two engines keep the same
  numbers at different ranks: sglang has `(1, rows, heads, dim)` and
  `(rows*heads, dim)`, KsanaLLM has `(rows, heads, dim)` and
  `(rows, heads*dim)`. The flat element order is identical, so the script
  reshapes the reference onto the KsanaLLM shape when the element counts agree.

Four of these five tensors are destroyed before control returns to the model:
the q/k Gemma norms and the attention output gate are in place, `gated_o` is a
`CREATE_BUFFER_SCOPE` pool buffer, and `o_delta` is a raw pointer into the GDN
layer's kernel workspace. They are therefore dumped from **inside** the
attention modules. Modules run on every forward and cannot see the batch
composition, so the model calls `ActivationDump::Arm()` once per forward and the
modules use `SaveArmed`/`SaveRaw`, which check `Armed()`. A decode-only forward
never overwrites the prefill files. Only rank 0 writes, matching the TP=1
reference.

Router top-k (`compare_router_topk.py`), same dump, no extra instrumentation:

sglang dumps `model.layers.N.mlp.topk` as `[weights, expert ids, router
logits]`, and its third element is the same tensor both engines already dump as
`mlp.gate`. KsanaLLM keeps the selected ids inside the fused MoE kernel, so
there is no tensor to pair directly; instead the script recomputes the
selection from each engine's own gate dump (top-10 of 512, then softmax over
just the selected logits) and compares ids and weights. That is exactly what
the `router_topk_correct` case asks for, without instrumenting the kernel.

## Running it

1. sglang side (container `sglang-lxj` or the CUDA-13 forward-compat setup in
   `ksana-rdma-lxj`), producing `PassNNNNN.pt` per forward pass:

   ```
   bash run_sglang/launch_qwen4exp_8l_tp1_dump.sh
   ```

   Pick the prefill pass by row count (`model.embed_tokens` has 5 rows) and
   copy it to `ref/sglang_prefill.pt`. The top-level hook flushes the file
   *before* it records the top-level output, so the prefill `model` output and
   the prefill `logits_processor` output land in the **next** pass file; copy
   that one to `ref/sglang_decode0.pt`.

2. KsanaLLM side:

   ```
   QWEN4_EXP_DUMP_DIR=<dir> PORT=7796 GPU=0 bash ksana/launch_ksana_8l_tp1.sh
   python ksana/query_ksana_stages.py --port 7796 --out ksana_out
   python compare_stages.py --ksana-out ksana_out
   python compare_layers.py --ksana-dump <dir>
   python compare_router_topk.py --ksana-dump <dir>
   ```

   With `QWEN4_EXP_DUMP_DECODE=1` the decode forwards are dumped as well.
   `QWEN4_EXP_DUMP_PER_FORWARD=1` gives every forward its own
   `fwd_<n>_{prefill,decode}` subdirectory under `<dir>` instead of
   overwriting one flat set, so a whole generation run can be captured in a
   single request. Compare a decode pass against the frozen decode reference
   with `--ref-file sglang_decode0.pt`; `--ksana-row N` picks one row from a
   batched capture.

3. Generation, with no dump directory needed — only both servers:

   ```
   python compare_generation.py --ksana-port 7796 --sglang-port 7797
   ```

If the shell has an HTTP proxy configured, `query_ksana_stages.py` must be run
with `no_proxy=127.0.0.1,localhost`, otherwise the proxy answers the loopback
request with HTTP 403.

## Result on the 8-layer checkpoint, TP=1 (2026-09-17)

```
73/73 checkpoints within (rel<=0.05 or abs<=0.02) and cos>=0.999

hidden(transformer): max|diff|=0.375     rel=0.0163043  cos=0.99978304
hidden(layernorm):   max|diff|=0.375     rel=0.0163043  cos=0.99978304
logits:              max|diff|=0.0820312 rel=0.0257353  cos=0.99973607
top5 sglang=[91292, 155560, 19608, 99113, 85523]
top5 ksana =[91292, 155560, 19608, 99113, 85523]
top1 match=True top5 set match=True

8/8 layers: router top-10 selection agrees with sglang (weight tol 0.02)
```

The five attention-internal checkpoints, which bisect the two attention blocks:

```
layers.3.qkv_proj              max|diff|=0.0625    cos=0.99999028
layers.7.qkv_proj              max|diff|=0.0625    cos=0.99998337
layers.3.indexer.index_qk_proj max|diff|=0.0351562 cos=0.99997491
layers.7.indexer.index_qk_proj max|diff|=0.0495605 cos=0.99996126
layers.3.attn                  max|diff|=0.03125   cos=0.99997514
layers.7.attn                  max|diff|=0.15625   cos=0.99998724
linear_attn.attn (6 GDN layers) worst max|diff|=0.000976562 cos=0.99997818
linear_attn.norm (6 GDN layers) worst max|diff|=0.03125     cos=0.99993730
```

`model.embed_tokens` and three of the five PLE checkpoints (`key_proj`,
`value_proj`, `norm_key`) are bit-identical (`max|diff|=0`).

Two `mlp.experts` checkpoints (layers 5 and 7) only pass because of the router
tie rule in `compare_layers.py`: the router keeps the 10 highest of 512 bf16
logits, whose spacing near -4 is 0.03125, so the 10th and 11th expert are
frequently equal and the two engines legitimately keep different experts. The
script names the affected rows rather than hiding the difference.
`compare_router_topk.py` reaches the same conclusion independently: the same
two layers, and only those, need the tie rule.

## Decode steps

The same checkpoint pairing also runs on decode forwards (`QWEN4_EXP_DUMP_DECODE=1`,
`--ref-file sglang_decode0.pt`). The frozen reference is sglang's first decode
pass: one row, token `91292`, context length 6.

```
58/67 checkpoints within (rel<=0.05 or abs<=0.02) and cos>=0.999
first divergence: model.layers.6.attn_hyper_connection.hc_norm  cos=0.99792683
```

The nine failures are layers 6-7 only: both `hc_norm`s, `mlp.shared_expert.down_proj`,
`mlp.experts`, `o_proj`, and the tail mixer. Every operator through layer 5,
including `qkv_proj`, `indexer.index_qk_proj`, `attn`, `linear_attn.*` and the
router, is inside the gate. The six GDN layers' `linear_attn.attn` checkpoint has
no decode counterpart because `ForwardTDecode` does not dump it, so the decode
coverage is 67 rather than 73 checkpoints.

At the step where the greedy output of the two engines splits, KsanaLLM's
`fwd_9_decode` (token `30311`, context 7) and sglang's `Pass00006` are the same
forward. There the gate reports `43/67`, and the first checkpoint below the gate
moves forward to `model.layers.4.attn_hyper_connection.hc_norm`
(`cos=0.99807966`). Layers 0-3 still pass, including every layer-3 operator.
Two independent KsanaLLM draws give the identical failure set and the same first
divergence, so the result does not depend on the hc-mix jitter draw.

This is cumulative residual drift, not a single wrong operator: in both decode
comparisons every op preceding the first failing `hc_norm` is within the gate,
and the prefill residue at the same layers stays at `cos>=0.9998`. The drift
grows monotonically with layer depth and with decode step.

## Generation (LM head and sampler)

`compare_generation.py` runs the same fixed prompt through both engines with
greedy sampling and compares the token ids. It is the only check here that
covers the LM head and the sampler; everything above stops at the logits.

Both engines are already complete on that path — no code or configuration
change was needed. `lm_head.weight` is present in the truncated checkpoint's
index (24895 keys), the native `/generate` endpoint returns `output_token_ids`,
and `tokenizer.decode(ids)` reproduces the returned text.

On the 5-token prompt the 2026-09-17 capture gave eight identical greedy tokens
on both sides:

```
[91292, 30311, 60751, 239217, 25820, 65138, 54000, 225110]
```

On the current tree (`0501ca409`, 2026-10-19) the live pair agrees on the first
two tokens and splits at generated position 2: KsanaLLM continues
`[91292, 30311, 1281, 179620, ...]` while sglang continues
`[91292, 30311, 60751, 239217, ...]`. The margin is not a tie — KsanaLLM's
`60751` logit is 0.265625 below its `1281` logit. Teacher-forcing the identical
7-token context back through each engine reproduces each engine's own choice,
so the disagreement is present in both the prefill and the decode forward at
that context, and the op-level `Pass00006` vs `fwd_9_decode` comparison above
localises it to residual drift starting at layer 4. Whether the Sep-17 record
was produced by a different build could not be reproduced: the Sep-17 worktree
and the `rdma_build` binaries it needs do not agree on the `init_serving`
signature, so that baseline cannot currently be re-run. The trend is not a
length effect: control contexts of 5, 7 and 9 tokens with random content all
agree on top-1.

Greedy decoding over FP8 weights is not expected to be bit-reproducible across
implementations, so an occasional fork is normal; what matters is the margin.
An earlier divergence beyond the eighth token was one bf16 ulp (`0.062500`
logprob), i.e. either answer was defensible.

KsanaLLM's own generation is also not run-to-run reproducible for prompts
between 5 and 16 tokens. That is the fused hc-mix kernel's fp32 `atomic_add`,
not the LM head and not the sampler; section 6 of `PARITY_PLAN.md` has the
measurement and the affected band. The decode dump inherits the same draw: when
the prefill dumps are bit-identical, the decode dumps are too; when the prefill
draw differs, the first differing decode checkpoint is
`model.layers.6.linear_attn.norm`.

## Caveats

* The reference is frozen per checkpoint and per prompt. Changing either means
  re-capturing `ref/`.
* The KsanaLLM side is bit-reproducible at 4 rows and below; between 5 and 16
  rows it is not, because of the fused hc-mix kernel. The pinned 5-token input
  is inside that band, so two dumps of the same request can differ in 23 of 79
  checkpoints. Both draws pass the gate, so the conclusion holds either way —
  but a rerun is not guaranteed to be byte-identical to the previous one.
* `compare_layers.py` pairs by name, so a KsanaLLM checkpoint with no sglang
  counterpart is printed as `NOT IN SGLANG DUMP` instead of silently passing.
* Prefill is dumped by default. Decode needs `QWEN4_EXP_DUMP_DECODE=1`, and a
  capture with more than one forward needs `QWEN4_EXP_DUMP_PER_FORWARD=1`,
  which writes `fwd_<n>_{prefill,decode}` subdirectories instead of overwriting
  one flat set. Without the per-forward flag, one request per dump directory.
* The module-side dumps write from rank 0 only, so they are meaningful at TP=1.
  At TP>1 rank 0 holds only its shard of the attention heads, which has no
  single-tensor counterpart in the TP=1 reference.
* `mlp.shared_expert.gate_up_proj` and `mlp.shared_expert.act_fn` are dumped by
  sglang but not by KsanaLLM: they live inside `TwoLayeredFFN`, which is shared
  with other models. `mlp.shared_expert.down_proj` covers the same branch.

## Files

```
README.md                     this file
PARITY_PLAN.md                operator-pair sequence, coverage rationale, progress
compare_stages.py             end-to-end comparison (hidden states, logits)
compare_layers.py             per-layer comparison
compare_router_topk.py        router top-k selection comparison
compare_generation.py         greedy generation comparison (LM head + sampler)
ksana/launch_ksana_8l_tp1.sh  KsanaLLM server, TP=1, 8-layer checkpoint
ksana/qwen4_exp_tp1_8l.yaml   its config
ksana/query_ksana_stages.py   /forward client that saves the three stages
```

The `ref/` dump and the truncated checkpoint are not in the repository; their
paths are given above.
