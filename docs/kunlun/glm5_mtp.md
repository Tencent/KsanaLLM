# GLM-5.3-Flash MTP on Kunlun

The Kunlun implementation adds KDA target verification, sparse MLA causal chains,
NextN scale preparation, and stage-aligned hidden/gather/logits coordinates.
**Compilation and host-only regression do not certify model accuracy or device execution.**
This port still requires the device tests and full-model validation below before acceptance.
Its scope is MTP with same-request split-fuse continuation. The numbers below were measured with
cross-request Prefix Cache disabled. The KDA snapshot restore/publish path now also has a Kunlun
implementation: state is published at prefill step ends (the prefill step is cut back to the 64-token
block boundary), reused by a later request through the prefix cache, and copied with one
device-to-device transfer per task (the whole local KDA state block, all layers at once) instead of
the CUDA snapshot kernel. Cross-request hot-cache acceptance is
tracked separately from the numbers in this document.

## Configuration scope

Start from the existing GLM Flash Kunlun example and a checkpoint containing its
single NextN layer. The initial validation scope is P800, TP4/PP1, W4A8 weights,
BF16 activations/KV/conv and FP32 recurrent state, with `block_token_num: 64`.
MTP1 and MTP2 use the same NextN layer repeatedly; set `mtp_step_num` to 1 or 2.

A configuration fragment, retaining the existing context and scheduling limits:

```yaml
setting:
  global:
    tensor_para_size: 4
    pipeline_para_size: 1
    enable_cuda_graph: false
    enable_kunlun_mixed_forward: false
  batch_scheduler:
    enable_speculative_decoding: true
    enable_auto_prefix_cache: false
    mtp_step_num: 2
    enable_executor_build_ahead: false
    max_step_tokens: 12288
    max_token_len: 147456
    max_batch_size: 32
    split_fuse_token_num: 8192
  block_manager:
    block_token_num: 64
```

### int8 mixed KV prerequisites

`quantization_config.kv_cache.dtype` selects the KV layout: `auto` and `int8` both resolve to
the int8 mixed row on GLM-5.3-Flash (int8 latent plus one fp32 scale per 128 dims, 528 bytes per
row instead of 1024), and an explicit `bf16` keeps the 16-bit latent path. `fp8_e4m3`/`fp8_e5m2`
fall back to the weight dtype with a warning because they under-allocate the latent. No
environment variable is involved: `KSANA_GLM5_INT8_KV` is gone.

The int8 path checks the following at layer init and refuses to start when one is violated
(`kv_cache.dtype=int8 ...` in the message):

- `block_token_num: 64` (the parser raises it to 64 for flash_mla; do not lower it)
- `kunlun_dummy_block_num >= 1` - block 0 is the reserved dummy page
- `enable_cuda_graph: false`
- no flexible cache, no global cache
- no PD disaggregation (neither PD v1 nor v2)
- `XMLIR_D_XPU_L3_SIZE=0` before the first device call; the DSA cache path sets it when it is
  unset and logs a one-time warning when it does
- `KSANA_GLM_BF16_AR_FP32` (0 or 1, default 0) forces FP32 BF16-allreduce and changes numerics;
  unrecognized values are warned about and treated as off

These are the accepted deployment shapes for this port. Enabling one of the unsupported cache
modes with int8 is an error rather than a silent downgrade to the 16-bit layout.

Cross-request prefix cache is supported for this INT8 path. `enable_auto_prefix_cache: true`
reuses filled INT8 DSA pages and the KDA snapshot at the same 64-token boundary. With MTP,
the NextN ledger stops one token short of that boundary: row `N - 1` is `hidden[N - 1]` plus
the embedding of token `N`, and token `N` is not part of the matched prefix. That row is
recomputed into a private copy of the last hit block. A `prefix` in the attention metadata can
also describe history computed by an earlier chunk of the same request. The runtime folds
`split_fuse_token_num > 0` into its prefix mode; that continuation is not a cross-request hit.
`split_fuse_token_num` must be a positive multiple of 64 when it is set, so each full chunk
ends on a KDA snapshot boundary. `0` is legal and is what the shipped example yaml uses: the
step is then bounded by `max_step_tokens`, and the snapshot points follow that stride.
The prefill step is additionally cut back to the 64-token block
boundary, so the last step also ends on a snapshot point; the remaining tokens run as one
short step. Blocks completed only inside that short step are not inserted into the radix
tree, so the shareable prefix is the last block boundary of the request.
Graph, flexible cache and PD stay off.
No context limit, logical slot count or reserve ratio is reduced by the port.
A configured context capacity is not a maximum-context validation result.
The baseline parser retains its existing behavior: without split-fuse it can expand
`max_step_tokens` to `max_token_len`; with the fragment above the step limit stays 12288.

GLM MTP runs in the single mixed forward too when `enable_kunlun_mixed_forward` is on: its
logits rows are booked once in request order (`ReorderInferRequests` yields `[prefill | decode]`)
and `SetDraftRowOffset(0)` follows. With the switch off it falls back to the context/decode
stage-split path, which books the same rows per stage.
Target multi-token verification remains paged; the existing kNextN draft routing is
separate. KDA MTP disables model graph capture before runtime environment setup,
because its version-row plans are rebuilt by the layer rather than graph replay.
Build-ahead retains its existing speculative-decoding restriction.

## State and numerical contracts

- Main, build-ahead and draft ModelInput slots remain 0, 1 and 2. NextN writes its
  own packed hidden batch from row 0; main stages append disjoint spans.
- KDA records every candidate's state version. The following target step selects
  the version corresponding to the accepted length. Context tails commit their
  final state to their own group head.
- Only Kunlun MTP reserves a physical state group for the recurrent kernel's
  row-zero sentinel. MTP0 keeps its original layout, and no logical slot is removed.
- Chain KV writes use the actual block stride. Indexer queries advance causally,
  and unaccepted candidates do not become the following step's logical history.
- Greedy acceptance requires exact equality with the corresponding target token.
  The target supplies a replacement/bonus within the user's output budget.
- GLM BF16 allreduce stays BF16 for both MTP and MTP0. `KSANA_GLM_BF16_AR_FP32=1`
  casts to FP32 before the reduction and casts back, as an explicit numerical control.
  This is not permission to accept unequal tokens or to explain every output difference
  as rounding.
- Stop-string checking decodes the complete generated sequence, including all
  tokens emitted by one speculative step and multibyte characters spanning steps.

## Ranked verify metadata

Above `index_topk + index_kpool - 1`, each verify query uses the same F1 update,
int64 pool gather and selector as single-token decode. The builder prepares one
address-stable input plan per causal query, with length `prefix + t + 1`, keyed by
`(batch, q_seq_len)`. Do not upload a later query's indices into dynamically laid-out
scratch while earlier logits writes are still queued. Host gather indices are checked
against the physical cache row extent before launching the step.

Tail positions remain absolute logical positions: the SDK wraps them into the ring.
KDA and sparse MLA flash LoD must cover only the flash requests, not the whole
ModelInput offset backing that also contains paged requests. The kpool flash gate
scores likewise use the same prefill-token view as Q and K.

## Regression entry points

Host-only checks do not load weights or start a serving process:

```bash
./build-decode-graph/bin/mtp_decoder_adapter_test
./build-decode-graph/bin/model_executor_mtp_layout_test
./build-decode-graph/bin/schedule_config_parser_test
./build-decode-graph/bin/utils_test --gtest_filter='StopCheckerStreamTest.*'
```

After device authorization and an occupancy check, use the existing test binaries:

```bash
./build-decode-graph/bin/kunlun_layer_test \
  --gtest_filter='KunlunKdaVerifyTest.*:KunlunParallelNormTest.*:KunlunSparseMlaAttentionLayerTest.*'
./build-decode-graph/bin/kunlun_kernel_test --gtest_filter='KunlunSparseMlaChainTest.*'
./build-decode-graph/bin/kunlun_layer_test --gtest_filter='PagedSparseMlaIndexerRankedChainTest.*'
./build-decode-graph/bin/glm5_next_attention_meta_builder_test
```

These device cases cover two/three-token KDA versions and commits, actual paged
MLA Layer forwarding, per-query causal windows, physical KV stride, page/layer gaps,
2052-column indices, and the existing strided parallel RMSNorm implementation.
KDA compares with sequential decode; MLA Layer and RMSNorm use CPU references.
They are not substitutes for full-model prefill/decode and split-fuse continuation,
MTP0/1/2 paired accuracy, budget/stop/cancel, and authorized bounded concurrency tests,
all with cross-request Prefix Cache disabled. Cross-request cache hot-path validation (a second
request hitting a prefix published by an earlier one) is a separate acceptance scope.
