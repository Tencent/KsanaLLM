# KsanaLLM Environment Variables

This document lists all environment variables consumed by the KsanaLLM project (runtime + build-time).

## Distributed / Cluster

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `WORLD_SIZE` | Total node count in distributed cluster | `1` |
| `NODE_RANK` | Rank of current node in distributed cluster | `0` |
| `MASTER_HOST` | Master node host for distributed mode | `""` (required if `WORLD_SIZE`>1) |
| `MASTER_PORT` | Master node port for distributed mode | None (required if `WORLD_SIZE`>1) |
| `EXPERT_MASTER_HOST` | Master host for expert-parallel distributed setup | None |
| `EXPERT_MASTER_PORT` | Master port for expert-parallel distributed setup | None |
| `EXPERT_NODE_RANK` | Node rank for expert-parallel distributed setup | `0` |
| `USE_TCP_DATA_CHANNEL` | Force TCP data channel instead of NCCL/RDMA | None |
| `IFA_NAME` | Network interface name used for socket binding | `bond1` |
| `SAMPLING_NODE_OFFLOAD_LAYER_NUM` | Layers to offload to sampling node in distributed mode | `0` |
| `PD_V2_WARMUP_PEER_WAIT_MS` | PD-v2 warmup peer wait timeout (ms) | None |
| `DECODE_NODE_BENCHMARK` | Force role to decode for benchmarking | `0` |

## Device / GPU

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | GPU visibility (set by launcher/tests) | None |
| `ASCEND_RT_VISIBLE_DEVICES` | Ascend NPU visibility (set by launcher/tests) | None |
| `PYTORCH_CUDA_ALLOC_CONF` | PyTorch CUDA allocator config, read by all-reduce layers | None (platform default injected by `utilize/env_setup/`) |
| `CUDA_MODULE_LOADING` | Force lazy CUDA module loading in VL plugins | `LAZY` (set by plugin) |
| `CUDA_DEVICE_ORDER` | Device ordering (Kunlun: OAM_ID) | Platform default (injected by `utilize/env_setup/`) |

> **Kunlun XPU 平台环境变量**：详见 [docs/kunlun/env_vars.md](kunlun/env_vars.md)，由 `csrc/configure/kunlun/env_setup.cpp` 和 `python/utilize/env_setup/kunlun.py` 统一注入。

## Ksana Core

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `KSANA_TRITON_KERNEL_PATH` | Parent of `triton_kernel_files`. If set, cmake writes and runtime loads `${KSANA_TRITON_KERNEL_PATH}/triton_kernel_files`. If unset, cmake writes `${CMAKE_BINARY_DIR}/../triton_kernel_files` and runtime uses that **absolute** path compiled into the binary (not cwd-relative `../triton_kernel_files`) | unset |
| `KSANA_IPC_NAME` | Shared-memory IPC channel name | Derives from engine PID |
| `KSANA_EXECUTOR_ID` | Executor rank id (set by serving_server) | rank_id |
| `KSANA_HTTP_PORT` | Marks that plugin runs under HTTP server; controls preprocess path | None |
| `KSANA_ENABLE_ENCODER_STREAMING` | Enable encoder streaming in VL plugins | `0` |
| `KSANA_DISABLE_DECOUPLED_PREPROCESS` | Force-disable decoupled multimodal preprocess | `0` |
| `KSANA_DISABLE_DEQUANT_FP4_SPARSE` | Disable FP4 sparse dequant path, fall back to full expert dequant | Unset (sparse enabled) |
| `KSANA_MOE_GATE_BACKEND` | MoE gate topk/softplus backend selector | None |
| `KSANA_TEST_WITH_SERVER` | Enable HTTP router client test with real server | None |

## Kunlun / P800

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `KSANA_XPU_NOC_IDLE_MONITOR` | Kunlun-only kernel-log watchdog (`utilize/xpu_noc_idle_monitor.py`), started after model init on Kunlun XPU. It tails the kernel log (`/dev/kmsg`, falling back to `dmesg -W`) every 100ms, maps the `KLRM: (PCI:...)` address in a `wait_for_noc_idle() timeout` line to an `xpu-smi` card number, and **exits the process with exit code `70`** when the faulting card belongs to this process (the card is filtered by `XPU_VISIBLE_DEVICES`, so another instance's card only produces an ERROR log). Exit code `70` follows the repo convention for unrecoverable worker exits (`python/ksana_encoder/worker.py`), so supervisors can tell a NOC hang from a normal crash (`1`). A single matching line is enough to exit (no confirmation window). Set `0`/`off`/`false` to disable the watchdog entirely (e.g. while debugging). See [docs/kunlun/noc_idle_monitor.md](kunlun/noc_idle_monitor.md) | `1` (enabled) |

## Qwen3-VL Plugin (ViT encoder)

Read once when `python/ksana_plugin/qwen3_vl/modeling.py` / `ksana_plugin.py` is imported. With every
ViT optimisation switch off, the data path is bit-for-bit identical to the baseline. Measured on
32 images, empty L20 (warmup + 3 rounds): all four on vs all off = GPU busy −8.5%, wall −14.5%,
kernels −135/image (Qwen3-VL-8B).

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `KSANA_VIT_OPT_PATCH_LINEAR` | Use `F.linear` for the patch embedding instead of `Conv3d`; the input is already a flat `[N, 1536]` tensor | `0` |
| `KSANA_VIT_OPT_QKV_SPLIT` | Attention QKV split: `0` = three per-slice `.contiguous()` (baseline), `1` = one `(3, seq, dim)` transpose-copy, `2` = zero-copy strided views. Invalid values warn and fall back to `0` | `0` |
| `KSANA_VIT_OPT_POS_EMBED_FUSED` | Fused Triton bilinear position-embedding kernel; automatically falls back to the torch loop when triton is unavailable | `0` |
| `KSANA_VIT_OPT_VARLEN_ONCE` | Build the FA3 varlen scheduler metadata once per image instead of once per layer (requires flash-attn FA3) | `0` |
| `KSANA_ENCODER_STREAM_PRIORITY` | Priority of the optional dedicated vision-encoder CUDA stream; `0` = use the caller's stream (default), negative = dedicated high-priority stream (lowers TTFT but raises TPOT) | `0` |

## KLLM (Logging / Scheduling / Kernel)

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `KLLM_LOG_LEVEL` | Log level (DEBUG/INFO/…) | `INFO` |
| `KLLM_LOG_FILE` | Log file basename/path | `ksana_llm` |
| `KLLM_STAT_FILE` | Path for scheduler statistics writer | None |
| `KLLM_USE_FP32_COMPRESSOR` | Force compressor state dtype to FP32 (else BF16) | Unset (BF16) |
| `KLLM_MAX_DEVICE_BLOCKS` | Cap on max device blocks in block manager | Computed from memory |
| `KLLM_INDEX_TOPK_PATTERN` | Comma-list of layer indices to skip DSA indexer topk | None |
| `KLLM_INDEX_SKIP_TOPK_OFFSET` | Override indexer skip topk offset | From DSA config |
| `KLLM_INDEX_TOPK_FREQ` | Override indexer skip topk frequency | From DSA config |
| `KLLM_INDEXER_MAX_CHUNKED_Q_SIZE` | Max chunked Q size for indexer memory alloc | `0` (disabled) |
| `KLLM_DISABLE_SGL_ATTN` | Disable SGL attention in Qwen VL plugins | `0` |
| `KLLM_DISABLE_PDL` | Disable PDL feature (SM90+) | Unset (enabled on SM>=90) |
| `KLLM_KERNEL_PERF` | Enable perf timing for kernel tests | Unset |
| `KLLM_JIT_KERNEL_PATH` | Shared base directory for all JIT kernel caches (humming / trt-llm deepgemm / official deepgemm append their own `<engine>_kernel_files` subdirectory; engine-specific full-path env vars take precedence) | `$HOME/.cache/KsanaLLM` |
| `KLLM_DG_JIT_DEBUG` | DeepGEMM JIT runtime debug | None |
| `KLLM_DG_JIT_DUMP_CUBIN` | Dump generated cubin from DeepGEMM JIT | None |
| `KLLM_DG_CACHE_DIR` | DeepGEMM JIT cache directory | `$HOME/.cache/KsanaLLM/trtllm_deepgemm_kernel_files` |
| `KLLM_DG_NVCC_COMPILER` | DeepGEMM nvcc compiler override | Derived from `CUDA_HOME` |

### `KLLM_MAX_DEVICE_BLOCKS` and the context length budget

`KLLM_MAX_DEVICE_BLOCKS` caps the number of KV cache blocks the block manager
may use. Setting it too low silently shortens the usable context, and if it is
low enough the server stops making progress during startup.

The parser applies two checks in `csrc/configure/schedule_config_parser.cpp`:

* the scheduler reserves `launch_block_threshold` blocks for in-flight work, so
  the tokens actually available are
  `(KLLM_MAX_DEVICE_BLOCKS - launch_block_threshold) * block_token_num`
  (`:1504`). When that is below `max_step_token_num`, the parser logs
  `Since available device blocks are insufficient, max_step_token_num is
  reduced from X to Y` and lowers it. This is the check that decides whether the
  configured context length is honoured at all;
* a request of `L` tokens must fit in the free blocks. Note that the block count
  is not `ceil(L / block_token_num)`:
  `PrefixCacheManager::GetRequestStepBlockNumber` uses
  `(L + block_token_num) / block_token_num` (`cache_manager/prefix_cache_manager.cpp:114`),
  i.e. one block more than a plain ceiling, and the scheduler reserves a further
  `ceil(running_reqs * launch_block_threshold)` blocks on top
  (`continuous_batching.cpp:885`, and the same check in the event-driven
  backend).

So a configuration supports `max_token_len` only when

```
KLLM_MAX_DEVICE_BLOCKS >= ceil(max_token_len / block_token_num) + launch_block_threshold
```

Note that `max_step_token_num` is reset to `max_token_len` whenever
`split_fuse_token_num` is 0, which is the default, so lowering
`max_step_token_num` alone does not avoid the requirement.

When the budget is short, the parser also logs
`Unable to support configured max_token_len (X), max available context length is
Y`. The startup warmup then issues `min(max_seq_len, 2048)` tokens in steps of
64 (`inference_engine.cpp:662`). If the largest of those requests cannot be
admitted, the warmup request waits on `req->waiter->Wait()`, which has no
timeout, and the service never becomes ready while the scheduler keeps logging
`waiting_req_num=1`.

Worked example: `max_token_len: 2048`, `block_token_num: 64`,
`launch_block_threshold: 2.0` needs `32 + 2 = 34` blocks. With
`KLLM_MAX_DEVICE_BLOCKS=32` the parser reduces `max_step_token_num` to
`(32 - 2) * 64 = 1920` and startup hangs; with `34` it starts normally.

The warmup climbs in steps of 64, so the failure is visible as the last step
that succeeded rather than as an immediate error: with 32 blocks the executor
prefills 64, 128, … 1920, 1984 and then stops, because 1984 tokens need
`(1984 + 64) / 64 = 32` blocks but 2048 tokens need 33. The startup then waits
forever on that one request.

## Humming JIT

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `KSANA_HUMMING_BASE_DIR` | Humming JIT base source directory override | Derived from `__FILE__` |
| `KSANA_HUMMING_KERNEL_PATH` | Humming JIT kernel cache directory | `$HOME/.cache/KsanaLLM/humming_kernel_files` |
| `HUMMING_INCLUDE_DIR` | Humming JIT include directory | Derived |
| `HUMMING_REGENERATE` | Force regeneration of Humming JIT kernels | Unset |
| `HUMMING_JIT_LOG` | Verbose Humming JIT compile logs | Unset |
| `HUMMING_DISABLE_PARALLEL_BUILD` | Disable parallel Humming build (Python autotool) | `1` |
| `HUMMING_SEARCH_CACHE` | Reuse validated Humming MoE search schedules; `0` disables load/save. Cache identity includes geometry, backend and source policy | `1` |
| `HUMMING_SEARCH_REGENERATE` | `1` bypasses saved schedules and reruns search; valid new results may replace the cache | Unset |
| `HUMMING_MULTIRANK_SEARCH_WAIT_SEC` | Positive seconds for the complete multirank search rendezvous budget; invalid values use the default | `600` |
| `HUMMING_W4A4_INDEXED_SPARSE_QUANT` | SM120 fused indexed W4A4 quantization: process only routed rows; `0` selects dense quantization while retaining full-K GEMM | `1` |

## SM120 Low-Precision All-Reduce / Cake MLA

These paths use the existing SM architecture selection. LPAR requires matching hardware, model/configuration and NCCL/software checks before creating a layer; SM90 bypasses these LPAR variables and allocations. Its temporary buffers reuse the shared layer workspace.

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `KSANA_LPAR_THRESHOLD` | `auto` uses calibrated BF16 input-byte thresholds (TP4: 3.375 MiB, TP8: 6.875 MiB inclusive); `inf` disables FP8 SUM; an unsigned integer selects FP8 only when input bytes are strictly greater. `0` forces eligible nonempty inputs. Invalid values fail initialization | `auto` |
| `KSANA_LPAR_MODE` | Deprecated `bf16`/`fp8` alias for threshold `inf`/`auto`; do not set together with `KSANA_LPAR_THRESHOLD` | Unset |
| `KSANA_CAKE_H8_POLICY` | SM120a H8 NVFP4 MLA dispatch: `decode`, `padding` or `auto`. Applies only to supported native H8 shapes | `auto` |
| `KSANA_CAKE_H8_STAGES` | Optional H8 pipeline stages override, accepted values `2`/`3`; unset leaves the selected kernel default | Unset |

## Model / Weight / Cache

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `ENABLE_MODEL_PERF` | ModelPerf 防误开开关；必须为 `1`，并同时给出 `--model-perf-config` 才进入测量模式 | Unset |
| `MODEL_PERF_CONFIG` | 忽略；不得单独激活 ModelPerf | None |
| `ENABLE_MODEL_CACHE` | Enable serialized weight cache load/store | Unset |
| `KLLM_FC_TRANS_B` | Keep the loaded `[n, k]` layout for the listed projection weights instead of `Permute2D` to `[k, n]`; the GEMM then reads them with `CUBLAS_OP_T` and `lda = k`. Comma list of `qkv`, `o`, `gate_up`, `down`, `lm_head`; `1`/`all` enables all, `0`/`off`/`none`/unset disables. CUDA only. Measured on L20 + Qwen3-VL-8B: p50 TPOT −9.1% together with `MATMUL_LAYER_USE_WORKSPACE`; not yet validated on other models or architectures | Unset (historical `[k, n]`) |
| `MODEL_CACHE_PATH` | Base path for cached model weights | `model_config_.path` |
| `ENABLE_OLD_LOADER` | Force old weight loader path | Unset |
| `ENABLE_NEW_ARGMAX` | Enable new argmax kernel path (sampler tests) | Unset |
| `USE_OLD_ARGMAX` | Force old argmax kernel implementation | Unset |
| `ENABLE_LAYER_TRACKER` | Enable per-layer progress tracker | `0` |
| `ENABLE_PROFILE_EVENT` | Enable internal profile event tracing | Unset |
| `KSANA_EXECUTOR_MAP` | Path to write executor_map.json after mp.spawn (rank/pid). Unset: no file (serving unchanged). If unset but `KSANA_PERF_RUN_DIR` is set, writes `$KSANA_PERF_RUN_DIR/executor_map.json` | Unset |
| `KSANA_PERF_RUN_DIR` | Perf-agent run directory; used as default parent for executor_map.json | Unset |
| `ENABLE_GLOBAL_CACHE_HOOK` | Enable global-cache query/put hook (non pd_v2). When `1`, serving also auto-starts local `mooncake_master` if RPC port is free | `0` |
| `KSANA_GLOBAL_CACHE_BREAKER_ENABLED` | Master switch for the engine-side global-cache circuit breaker. When `0`, query failures/timeouts never skip the global-cache query entry | `1` |
| `KSANA_GLOBAL_CACHE_BREAKER_COOLDOWN_MS` | Any single global-cache query failure or timeout trips the engine-side breaker immediately (no threshold, no half-open); the query entry stays cut off for this long before recovering as a whole. Must be `> 0`; `0`, negatives and invalid values fall back to the default | `30000` |
| `KSANA_GLOBAL_CACHE_GET_TIMEOUT_MS` | Upper bound (ms) for one global-cache **get/query** on the prefill path. Overrides `setting.global_cache_connector.timeout_ms`; final value is clamped to `1..60000` and invalid values keep the yaml/default (`5000`) | `5000` |
| `KSANA_GLOBAL_CACHE_HASH_HEX_LEN` | Length in hex chars of the global-cache `prefix_hash`: the first `len/2` bytes of the SHA-256 token-prefix digest are rendered as hex, so the value must be **even** and within `1..64` (odd, out-of-range or non-numeric values fall back to the default and log the effective length). Read once per process and cached. Changing it changes every global-cache key, so all pre-existing entries are missed (equivalent to a cold start). v2 values (`kv2_` / `skv2_`) use `[64B header (KGC2, version=2, 32B SHA-256, ts_ms, ip, executor_id, req_len)][payload][64B trailer (KGCT, CRC32C over header+payload, 56B reserved)]` (128B total overhead per block, always verified on read) | `16` |
| `KSANA_TOKENIZER_CACHE_ENABLED` | Enable bounded LRU plain-span token caching in `DeepSeekRecipe` (`DeepSeek-V4` / `DeepSeek-V4.1`) via `PlainSpanTokenCache` (recommended alongside `KSANA_TOKENIZER_BATCH_ENABLED=1`) (`1`/`true`/`yes`/`on` enables; empty/unset disables) | `0` (`false`) |
| `KSANA_TOKENIZER_BATCH_ENABLED` | Enable batch encoding (`encode_batch`) for uncached plain-text spans in `DeepSeekRecipe` via `PlainSpanTokenCache` (`1`/`true`/`yes`/`on` enables; empty/unset disables). Note: HuggingFace `tokenizers` enables Rayon parallelism by default unless `TOKENIZERS_PARALLELISM=false` is explicitly set | `0` (`false`) |
| `KSANA_TOKENIZER_CACHE_MIN_BYTES` | Minimum UTF-8 byte length for a plain-text span to be eligible for caching | `128` |
| `KSANA_TOKENIZER_CACHE_MAX_ENTRY_BYTES` | Maximum charged bytes per cached span entry (clamped to `>= 1`) | `4194304` (4 MiB) |
| `KSANA_TOKENIZER_CACHE_MAX_BYTES` | Maximum total charged bytes across all entries in a `PlainSpanTokenCache` instance (clamped to `>= 1`) | `33554432` (32 MiB) |
| `KSANA_TOKENIZER_CACHE_MAX_ENTRIES` | Maximum number of span entries in a `PlainSpanTokenCache` instance (clamped to `>= 1`) | `20000` |
| `DISABLE_WARMUP` | Skip warmup phase during engine init | Unset |
| `MAX_WARMUP_INPUT_LENGTH` | Override warmup input length upper bound | None |

## EPLB (Expert Parallel Load Balancing)

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `ENABLE_DUMP_EPLB` | Enable EPLB expert activation data dump | `false` |
| `DUMP_EPLB_PATH` | EPLB data dump output directory | `$HOME/.cache/KsanaLLM/EPLB/` |
| `EPLB_CONFIG_PATH` | Path to EPLB configuration YAML | None |

## MoE / Quantization / Attention

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `ENABLE_O_PROJ_OUT_OF_DP` | Move o_proj outside DP (requires `attn_tp==1`) | Unset |
| `FORCE_NON_CONTIGUOUS_SWA` | Force all flash batches to use SWA non-contiguous cache | Unset |
| `SHARED_EXPERT_PARALLEL` | Enable shared-expert parallel path (DeepSeek-V4) | `0` |
| `CONTEXT_DSA_THRESHOLD` | DSA vs MHA context-length threshold | `20*1024` or `256*1024` |
| `DISABLE_DEEPGEMM` | Disable DeepGEMM in blockwise matmul (BF16 path) | Unset (DeepGEMM enabled) |
| `DEEPGEMM_INCLUDE_DIR` | DeepGEMM header include directory | None |
| `DG_JIT_CACHE_DIR` | Official DeepGEMM JIT cache directory (auto-injected by KsanaLLM if unset) | `$HOME/.cache/KsanaLLM/official_deepgemm_kernel_files` |
| `MATMUL_LAYER_USE_WORKSPACE` | Force matmul layer to use the cuBLASLt workspace path: `1`/`true`/`on` forces on, `0`/`false`/`off` forces off. Enabling it can change the cuBLASLt algorithm and move GEMM results by ~1 ULP, so the implicit default is limited to sm_89 (L20), the only architecture validated so far; a deployment with tuned GEMM algorithms also keeps the workspace because tuning searches with one. Forcing it off on such a deployment makes the layer ignore the tuned algorithm | Enabled on sm_89 (L20) and when tuned GEMM algorithms are loaded; disabled on other architectures |
| `QUANT_PROFILE` | Quantization profiling iteration count | 5/10/15/20 (varies by layer) |
| `W4AFP8_MOE_BACKEND` | Backend selector for W4AFP8 MoE | None |
| `FP4_MOE_BACKEND` | FP4 MoE: marlin/humming_w4a16/humming_w4a8/humming_group_w4a4/humming_fused_w4a4/triton. Old humming_w4a4 is a compatibility alias. Explicit values override defaults. | SM120 CUDA build: humming_fused_w4a4; otherwise humming_w4a8 |
| `USE_ON_FLY_WFP4AFP8` | Enable on-fly WFP4AFP8 dequant path | Unset (offline path) |
| `ContextDecodeUseFP8Cache` | Enable FP8 KV cache in context decode attention | None |
| `SELECT_ALL_REDUCE_BY_SIZE` | Choose all-reduce impl by tensor size | Unset (also set in run.sh) |

## Mooncake / Router

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `MOONCAKE_MASTER_BIN` | Absolute path to `mooncake_master` (used when `ENABLE_GLOBAL_CACHE_HOOK=1` auto-starts master) | PATH lookup |
| `MC_TCP_BIND_ADDRESS` | Mooncake connector TCP bind address | None |
| `MC_DISABLE_HUGETLB` | Disable HugeTLB for Mooncake buffers | Unset |
| `MC_TENT_CONF` | Path to Mooncake tent config file | None (required if used) |
| `MC_REDIS_PASSWORD` | Redis password for Mooncake alive store | None |
| `ROUTER_CONFIG_PATH` | Simple router config INI path | None |

Serving CLI（与 yaml `master_server_addr` / `service_endpoint` 端口对齐）:

| Flag | Description | Default |
| --- | --- | --- |
| `--mooncake-http-port` | Mooncake HTTP metadata server port | `8080` |
| `--mooncake-rpc-port` | Mooncake master RPC port | `50051` |
| `--mooncake-metrics-port` | Mooncake master metrics port | `9003` |

Yaml 字段样例（含 `put_hotkey_window_sec` / `swa_tail_block_num` / `swa_front_equal_parts` 等）见
`examples/ksana_llm.yaml` 中注释块 `setting.global_cache_connector`。

## Version / Platform Reporter

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `POD_NAME` | K8s pod name for version reporter | `unknow` |
| `SUMERU_POD_NAME` | Sumeru platform pod name | `unknow` |
| `SUMERU_APP` | Sumeru app name for version reporter | `unknow` |
| `SUMERU_SERVER` | Sumeru server name for version reporter | `unknow` |

## Build / Package

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `CUSTOM_KSANA_VERSION` | Override built package version in setup.py | None |
| `CMAKE_ARGS` | Extra CMake args passed to build (setup.py) | `""` |

## Benchmark / Test Gate

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `BENCH_BLOCK_SIZE` | Global-cache benchmark block size | `128` |
| `BENCH_BLOCK_BYTE_SIZE` | Global-cache benchmark block byte size | `1048576` |
| `BENCH_NUM_BLOCKS` | Global-cache benchmark block count | `16` |
| `BENCH_NUM_LAYERS` | Global-cache benchmark layer count | `32` |
| `BENCH_ITERATIONS` | Global-cache benchmark iteration count | `10` |
| `SKIP_TEST_IF_MODEL_NOT_FOUND` | Skip model tests when model files missing | None |
| `SKIP_TEST_IF_INVALID_TRITON_VERSION` | Skip test when Triton version invalid | None |

## NCCL / UCX / SHARP

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `NCCL_IB_GID_INDEX` | NCCL InfiniBand GID index | `3` |
| `NCCL_IB_SL` | NCCL InfiniBand service level | `3` |
| `NCCL_CHECK_DISABLE` | Disable NCCL runtime checks | `1` |
| `NCCL_P2P_DISABLE` | Disable NCCL P2P | `0` |
| `NCCL_IB_DISABLE` | Disable NCCL IB transport | `0` |
| `NCCL_LL_THRESHOLD` | NCCL low-latency threshold | `16384` |
| `NCCL_IB_CUDA_SUPPORT` | Enable CUDA-aware NCCL IB | `1` |
| `NCCL_SOCKET_IFNAME` | NCCL socket interface | `bond1` |
| `NCCL_TOPO_AFFINITY` | NCCL topology affinity level | `0` |
| `NCCL_IB_HCA` | NCCL IB HCA device list | `mlx5_bond_*` list |
| `NCCL_COLLNET_ENABLE` | Enable NCCL CollNet | `0` |
| `NCCL_NET_GDR_LEVEL` | NCCL GDR network level | `2` |
| `NCCL_IB_QPS_PER_CONNECTION` | NCCL QPs per IB connection | `4` |
| `NCCL_IB_TC` | NCCL IB traffic class | `160` |
| `NCCL_PXN_DISABLE` | Disable NCCL PXN routing | `0` |
| `SHARP_COLL_ENABLE_SAT` | Disable SHARP SAT | `0` |
| `UCX_NET_DEVICES` | UCX net device | `bond1` |

## Third-party JIT

| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `TILELANG_CACHE_DIR` | Tilelang autotuner cache dir (mhc autotuner) | Project-configured |

## CMake-only (build-time, not runtime)

`CUDNN_ROOT_DIR`, `CUDNN_INCLUDE_DIR`, `CUDNN_LIBRARY`, `NCCL_ROOT_DIR`, `NCCL_INCLUDE_DIR`, `NCCL_LIB_DIR`, `NCCL_VERSION`, `ASCEND_HOME_PATH`, `ATB_HOME_PATH`, `ASCEND_MAIN_PATH` — consumed by `cmake/FindCUDNN.cmake`, `cmake/FindNCCL.cmake`, `cmake/ascend.cmake`.
