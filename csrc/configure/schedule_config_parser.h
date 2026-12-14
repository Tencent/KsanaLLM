/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once
#ifdef ENABLE_CUDA
#  include <nccl.h>
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "configure/yaml_reader.h"
#include "connector/config.h"
#include "device/device_types.h"
#include "global_cache_connector/global_cache_connector_types.h"
#include "models/base/base_model_config.h"
#include "pd_v2/configure/pd_v2_runtime_config.h"
#include "utils/logger.h"
#include "utils/search_path.h"
#include "utils/status.h"

namespace ksana_llm {

// Forward declare.
class BaseModelCacheLayout;
struct DFlashConfig;

enum ScheduleStrategy { CONTINUOUS_BATCHING = 0 };

enum class SchedulerType { DEFAULT = 0, EVENT_DRIVEN = 1 };

#ifdef ENABLE_DCU
// Execution modes used by the DCU graph executor.
enum class GraphExecutionMode {
  DISABLED = 0,
  PIECEWISE = 1,
  FULL = 2,
};

#endif

// Configuration for the legacy PP request-bucket scheduling strategy.
struct PPMultibatchWBStrategy {
  // Disabled by default. Executor build-ahead uses the global request queue
  // and is therefore mutually exclusive with this strategy.
  bool enable = false;
  // Max iters allowed to hold prefill reqs before
  // the starvation backstop fires and force-commits the assignment.
  int prefill_hold_iters = 30;
  // Tolerable balance threshold.
  float threshold_factor = 0.8f;
};

#ifdef ENABLE_DCU
// Prefill attention implementation is orthogonal to graph coverage. The
// prefix path keeps paged KV cache for subsequent decode; the dense path is a
// DCU-only specialization for requests that finish after prefill.
enum class PrefillAttentionMode {
  PREFIX_VARLEN = 0,
  DENSE_VARLEN = 1,
};

// Platform-neutral capture policy. STREAM is accepted as an environment alias for
// THREAD_LOCAL because capture is always initiated on the request stream.
enum class GraphCaptureMode {
  GLOBAL = 0,
  THREAD_LOCAL = 1,
  RELAXED = 2,
};

enum class GraphCapturePolicy { STARTUP = 0, LAZY = 1 };

// DCU graph policy. The master switch remains
// RuntimeConfig::enable_cuda_graph; no scheduler copy or derived enable flag.
struct GraphExecutionConfig {
  // Read after platform environment injection; an unset decode limit follows the scheduler.
  static GraphExecutionConfig FromEnv(size_t default_max_decode_batch_size);

  GraphExecutionMode decode_mode = GraphExecutionMode::DISABLED;
  size_t max_decode_batch_size = 256;
  GraphCapturePolicy capture_policy = GraphCapturePolicy::STARTUP;
  GraphExecutionMode prefill_mode = GraphExecutionMode::DISABLED;
  GraphCaptureMode capture_mode = GraphCaptureMode::GLOBAL;
  std::vector<size_t> startup_prefill_token_sizes;
  size_t max_prefill_tokens = 2048;
  size_t warmup_steps = 1;
  size_t max_cached_programs = 256;
};

#endif

// Configuration for Attention Data Parallel Group Balance strategy
struct AttentionDPGroupBalanceConfig {
  // Whether to enable ADP balance strategy
  bool enable_balance = false;
  // Maximum wait steps before timeout
  size_t max_waiting_steps = 50;
  // Maximum wait time in milliseconds before timeout
  size_t max_waiting_time_in_ms = 1000;
  // Minimum QPS threshold for waiting, when exceeded, set max_waiting_steps=0 and max_waiting_time_in_ms=0 (no
  // accumulation) Default -1 means all QPS will use accumulation
  double min_qps_for_waiting = -1.0;
};

struct BatchSchedulerConfig {
  // Scheduler type.
  SchedulerType scheduler_type = SchedulerType::DEFAULT;

  // The batch schedule strategy.
  ScheduleStrategy schedule_strategy = ScheduleStrategy::CONTINUOUS_BATCHING;

  // PP Multibatch workload balance strategy
  PPMultibatchWBStrategy pp_multibatch_wb_strategy;

  // Max waiting time in millisecond.
  size_t waiting_timeout_in_ms = 600000;

  // The max queue len of waiting request. Keep in sync with the yaml default in
  // ScheduleConfigParser::ParseBatchSchedulerConfig.
  size_t max_waiting_queue_len = 1200;

  // The max token number for one scheduler step.
  size_t max_step_token_num = 4096;  // to be removed

  // The max batch size.
  size_t max_batch_size = 8;  // to be removed

  // Maximum number of scheduler plans that may coexist in the execution pipeline;
  // this is not the number of GPU ModelInput buffers. When omitted from YAML, the
  // event-driven scheduler uses PipelineConfig::world_size and adds one more plan
  // if executor build-ahead is enabled. Other schedulers keep the default of 1.
  size_t max_pp_batch_num = 1;
  // True only when max_pp_batch_num was present as a scalar YAML value; an
  // automatically derived value must leave this false so pipeline setup may recompute it.
  bool max_pp_batch_num_explicitly_set = false;

  // The max vocab size, populated from BaseModelConfig::vocab_size during init.
  size_t max_vocab_size = 32000;

  // EAGLE3 pruned-draft vocabulary, falls back to max_vocab_size.
  size_t max_draft_vocab_size = 0;

  // The maximum total sequence length for a request.
  // Corresponds to prompt length + generated length (not generated-only length).
  size_t max_token_len = 2048;  // to be removed

  // The launch block threshold.
  float launch_block_threshold = 2.0;

  // This parameter controls the maximum number of tokens processed in a single
  // inference round. Setting it to 256 means that during inference, each
  // processing step (or "split") will handle up to 256 tokens. If set to 0, it
  // indicates that there is no limit on the number of tokens processed, and the
  // model will attempt to process the entire input at once. Adjusting this
  // parameter can help balance inference speed and resource consumption,
  // especially when dealing with long texts.
  size_t split_fuse_token_num = 0;

  // Decode-only interval (EVENT_DRIVEN scheduler only): after a schedule step admits prefill, the next
  // prefill_decode_interval steps schedule decode only before prefill is admitted again. 0 disables it.
  size_t prefill_decode_interval = 0;
  // The interval applies only while the decode batch holds at least this many requests. 0 applies it at any size.
  size_t prefill_decode_interval_min_bs = 0;

  // The number of tokens per request requiring decode computation defaults to 1. When MTP or speculative decoding is
  // enabled, a single request will compute multiple tokens.
  size_t max_decode_tokens_per_req = 1;

  // The max batch size for pre-transfer operations.
  size_t max_pretransfer_batch_size = 64;

  // The number of layers to pack together for each transfer operation (chunk transfer).
  size_t transfer_layer_chunk_size = 1;

  bool enable_speculative_decoding = false;
  std::string speculative_method;

  size_t mtp_step_num = 0;

  // DSpark block size, 0 when DSpark is NOT active.
  size_t dspark_block_size = 0;

  // Confidence-based pruning of the next target verification batch.
  bool enable_adaptive_mtp = false;

  size_t eagle3_step_num = 0;

  // The token length for Parallel Token Prediction
  size_t ptp_step_num = 0;

  // The token id for Parallel Token Prediction
  uint32_t ptp_token_id = 0;

  // Generic key-value extension point for speculative decoding method-specific configuration.
  // New speculative decoding methods read their parameters from here instead of adding
  // dedicated fields to BatchSchedulerConfig.
  std::unordered_map<std::string, std::string> speculative_config;

  // Parsed once during configuration and shared read-only with model/runtime
  // construction. Keeping this separate from mtp_step_num prevents DFlash
  // from accidentally assembling the checkpoint's built-in MTP layer.
  std::shared_ptr<const DFlashConfig> dflash_config;

  bool enable_async = false;

  // Adds one scheduler plan that the executor may prepare before the current plan finishes.
  bool enable_executor_build_ahead = false;

  // Maximum extra batching wait for an enabled prompt-score pipeline step, in microseconds; 0 adds no wait.
  int64_t prompt_score_late_freeze_wait_us = 0;
  bool enable_prompt_score_pipeline = false;

  // 是否启用 xgrammar 约束解码后端（默认开启）。
  // 开启约束解码后，会对结构化输出相关的请求在推理时进行语法约束，确保输出符合格式要求。
  // 注意：enable_xgrammar=true 时 FastPath（enable_executor_build_ahead）会在启动期被强制禁用。
  // 如需使用 FastPath，请在 YAML 中显式设置 enable_xgrammar: false。
  bool enable_xgrammar = true;

  // Max total kv tokens per chunk when chunked KV is enabled. Must be >= max_seq_len
  // so that any single request's tokens can always fit in one chunk
  size_t max_chunked_kv_tokens = 0;

  // ADP Balance Strategy configuration
  AttentionDPGroupBalanceConfig attention_dp_lb_config;

  // -1 启用本地窗口 KV 的自动预算，其它有效值按主 KV 页数的比例分配。
  // 默认值和 0 使用 0.1，负数只允许 -1；不支持自动预算的模式回退到 0.1。
  float swa_block_num_ratio = 0.1f;

  // Ratio of Mamba blocks relative to the total device block count.
  // mamba_block_num = device_block_num * mamba_block_num_ratio (same derivation as SWA).
  // 0.0 means Mamba block allocator is disabled.
  float mamba_block_num_ratio = 0.1f;
};

struct AllocatorConfig {
  // The preallocated blocks.
  size_t blocks_num = 0;

  // The block size, in bytes.
  size_t block_size = 0;

  // The max token number of one block.
  size_t block_token_num;

  MemoryDevice device;
};

struct BlockManagerConfig {
  // The config of allocator for cpu/gpu/npu.
  AllocatorConfig host_allocator_config;
  AllocatorConfig device_allocator_config;

  // EAGLE3 Draft KV is device-only and has exactly the same usable block
  // count as the Target allocator so one scheduler block ID addresses both.
  AllocatorConfig draft_device_allocator_config;

  // The config of SWA (Sliding Window Attention) device block allocator.
  // block_size is set from the "SWA-cache" layout; blocks_num is derived from
  // device_block_num * swa_block_num_ratio in CalculateBlockNumber.
  AllocatorConfig swa_device_allocator_config;

  // The config of the unified Mamba state block allocator. blocks_num counts
  // usable IDs 1..N; the executor allocation adds NULL slot 0 separately.
  // mamba_block_num_ratio lives in BatchSchedulerConfig next to swa_block_num_ratio.
  AllocatorConfig mamba_device_allocator_config;

  // Per-block byte cost of the Kunlun GLM-5.3-Flash INT8 flat attention sidecar pool (0 when unused).
  // Folded into effective_block_size in CalculateBlockNumber so the sidecar shares the block memory budget.
  size_t int8_sidecar_block_size = 0;

  // The ratio of reserved device memory.
  float reserved_device_memory_ratio = 0.05;

  // The ratio of block device memory. use all left memory if less than 0.0.
  float block_device_memory_ratio = -1.0;

  // The scale fator of block host memory.
  float block_host_memory_factor = 10.0;

  // The ratio of dynamic reusable memory.
  float dynamic_reusable_memory_ratio = 1.0;
};

// For cached manager, used for auto-prefix-caching.
struct CacheManagerConfig {
  // The token number of every block, not changed after created.
  size_t block_token_num = 16;

  // The tp num, cache manager use this to allocat blocks for every token.
  size_t tensor_para_size = 2;

  // The minimum consecutive length of flexible cache instances that can be
  // queried.
  size_t min_flexible_cache_num = 0;

  // Whether enable prefix caching.
  bool enable_prefix_caching = false;

  // Sliding window size for SWA (Sliding Window Attention) KV cache.
  // 0 means SWA is disabled (no sliding window, keep all KV blocks).
  size_t sliding_window_size = 0;

  // When true, SWACacheManager operates in non-contiguous mode: only the trailing
  // minimum_swa_block_num FA blocks in each allocation batch are bound to SWA cache
  // blocks.  When false (default), every new FA block gets an SWA cache block.
  bool enable_non_contiguous_swa_mode = false;

  // Keep sparse state checkpoints across speculative reservations and FA-page merges.
  // Selected by the backend; applies to both split and complete prefill.
  bool linear_attn_sparse_snapshot_enabled = false;

  // Reserve and publish intermediate states produced inside a complete prefill.
  bool linear_attn_prefill_snapshot_enabled = false;

  // SWA encoder replay：prefix 不对齐仍复用 FA，末窗本地重建 SWA。默认关；启动校验失败会强制 false。
  bool enable_swa_encoder_replay = false;
  bool enable_request_private_swa = false;

  // 第二种 SWA 近似算法占位，不上 yaml；与 encoder replay 同时为 true 时两者都强制关闭。
  bool enable_swa_approx_alt = false;

  // Whether enable intra batch prefix caching.
  bool enable_batch_shared = false;

  // 仅昆仑 xfa paged_attention：从物理 0 起预留的 dummy KV 块数，永不分配给请求。
  // 默认 1（物理 0）。空列保持 0（ATB page 0 = 物理 0、第 0 层）。
  // dummy 整页为零，后层读 L0 dummy 切片仍是零。
  // 必须 >= 1：pad 指向 page 0，物理 0 必须预留。
  // n>1 只多扣容量，pad 目标仍是 ATB page 0。
  // YAML: setting.cache_manager.kunlun_dummy_block_num
  size_t kunlun_dummy_block_num = 1;
};

// For multiple node pipeline.
struct PipelineConfig {
  std::string master_host;
  uint16_t master_port;

  // Default for standalone mode.
  size_t world_size = 1;
  size_t node_rank = 0;

  // layer id range.
  int16_t lower_layer_idx = -1;
  int16_t upper_layer_idx = -1;

  // netxn layer id range.
  int16_t lower_nextn_layer_idx = -1;
  int16_t upper_nextn_layer_idx = -1;

  // The cache block num.
  // All pipeline nodes must be same.
  size_t device_block_num;
  size_t host_block_num;

  // The current port for data transfer.
  std::string data_host;
  uint16_t data_port;

  // The downstream data port for data transfer.
  std::string downstream_host;
  uint16_t downstream_port;

  // The nccl unique_id.
  char nccl_unique_id[128];

  DistributedCommunicationType pipeline_para_comm_type = DistributedCommunicationType::DEFAULT;

  // Compute the local layer index for a given global layer index, taking pipeline
  // parallelism (lower/upper_layer_idx) and MTP layers into account.
  // MTP layers (global_layer_idx >= num_layer) are placed after the main layer range on this node.
  int ComputeLocalLayerIdx(int global_layer_idx, int num_layer) const {
    if (global_layer_idx >= num_layer) {
      return upper_layer_idx - lower_layer_idx + global_layer_idx - num_layer + 1;
    } else {
      return global_layer_idx - lower_layer_idx;
    }
  }

  void SetDistributeRelatedConfig() {
    const char *master_host_env = std::getenv("MASTER_HOST");
    const char *master_port_env = std::getenv("MASTER_PORT");
    const char *world_size_env = std::getenv("WORLD_SIZE");
    const char *node_rank_env = std::getenv("NODE_RANK");

    world_size = world_size_env ? std::stoi(world_size_env) : 1;
    node_rank = node_rank_env ? std::stoi(node_rank_env) : 0;
    if (world_size > 1) {
      if (!master_host_env || !master_port_env) {
        throw std::runtime_error(
            "The environment variable MASTER_HOST and MASTER_PORT must be set in distributed mode.");
      }
    }

    master_host = master_host_env ? master_host_env : "";
    master_port = master_port_env ? std::stoi(master_port_env) : 0;

    KLLM_LOG_INFO << "Initialize pipeline config, master_host:" << master_host << ", master_port:" << master_port
                  << ", world_size:" << world_size << ", node_rank:" << node_rank;
  }
};

struct ExpertParallelConfig {
  // Maser node info for expert parallelism.
  std::string expert_master_host;
  uint16_t expert_master_port;

  // Default for standalone mode.
  size_t expert_world_size = 1;
  size_t expert_para_size = 1;
  size_t expert_node_rank = 0;
  // expert_tensor_para_size = tensor_para_size / expert_para_size;
  size_t expert_tensor_para_size = 1;
  // expert_global_para_size = expert_para_size * expert_world_size;
  size_t global_expert_para_size = 1;

  size_t local_num_experts = 1;

  // I.E. expert_para_size = 4, the local_expert_rank = {0, 1, 2, 3}
  // tensor_para_size = 8, expert_para_size = 4, device_id = 0,1,2,3...,7
  // local_expert_rank = device_id % expert_para_size
  // When to init?
  size_t local_expert_rank = 0;

  // Node info of every node.
  std::string data_host;
  uint16_t data_port;

  // The downstream data port for data transfer.
  std::string downstream_host;
  uint16_t downstream_port;

  // The data port for data transfer of other expert nodes.
  std::vector<std::string> expert_node_host;
  std::vector<uint16_t> expert_node_port;

  // Store <expert_id, ep_node_rank>.
  std::map<uint32_t, uint32_t> expert_route_table;
  std::vector<uint32_t> local_expert_rank_route;
  // Expert_id on the current node.
  std::vector<uint32_t> local_experts;

  bool enable_expert_para;
  bool use_tcp = false;

  // The nccl unique_id.  [node_rank][nccl_id]
#ifdef ENABLE_CUDA
  std::vector<std::array<char, sizeof(ncclUniqueId)> > nccl_unique_ids;
  char nccl_unique_id[sizeof(ncclUniqueId)];
#endif

  // Fix later @xingjinglu
  DistributedCommunicationType expert_para_comm_type = DistributedCommunicationType::DEFAULT;
};

// The config of dsv4 compressor.
struct CompressorConfig {
  DataType state_dtype = TYPE_BF16;  // state storage type
};

// The config of attention backend.
struct AttnBackendConfig {
  bool enable_blocked_multi_token_forwarding_kv = false;
  bool use_flashinfer_for_decode = false;
#ifdef ENABLE_DCU
  // Selects the prefill attention ABI independently of graph execution.
  // DENSE_VARLEN is a DCU specialization for one-shot prefill-only requests.
  PrefillAttentionMode prefill_attention_mode = PrefillAttentionMode::PREFIX_VARLEN;
#endif

  DataType kv_cache_dtype;    // kv_cache storage type
  size_t block_token_num{0};  // The max token number of one block.
  size_t block_size{0};       // The block size, in bytes.
  // Layers packed into one "kv-cache" block. Includes MTP nextn; excludes EAGLE3 Draft.
  size_t layer_num_per_block{0};

  // Layers that occupy KV slots; linear-attn layers have no cache and are not counted.
  size_t full_attention_layer_num{0};

  // "kv_cache.dtype" specified in the yaml config
  std::string kv_cache_dtype_str = "auto";

  // User preference for FlashAttention implementation selection.
  enum class FlashAttnImplChoice {
    AUTO = 0,  // Auto-detect by hardware and availability (default)
    FA3,       // FlashAttention 3
    VLLM_V26,  // vLLM FlashAttention 2.6+
    FA2_V26,   // FlashAttention 2.6+
    FA2_V25,   // FlashAttention 2.5+
    HPC,       // hpc-ops attention (SM90+; enabled by this switch alone, validated on qwen3_moe)
    FA4,       // FlashAttention 4 (Python/JIT, flash_attn.cute; SM80+; use only when FA3/FA2 absent)
  };
  FlashAttnImplChoice flash_attn_impl_choice = FlashAttnImplChoice::AUTO;

  // Resolved by ScheduleConfigParser::UpdateModelConfig once the model config, kv-cache dtype and
  // block size are known. This — not flash_attn_impl_choice — is what IsUsingHpcAttention() reads,
  // so that `auto` can select hpc for a model that fits. choice==HPC forces it true.
  bool use_hpc_attention = false;
};

// The quant block size the hpc-ops MoE kernels are built around; it also bounds their group-GEMM
// tiles, so hidden_size / moe_inter_size_per_rank must be multiples of it.
constexpr size_t kHpcMoeBlockSize = 128;

// The config of MoE backend.
struct MoeBackendConfig {
  // User preference for the MoE compute implementation, as written in the yaml.
  enum class MoeImplChoice {
    AUTO = 0,  // Let the runtime pick (default); see ResolveUseHpcMoe.
    DEFAULT,   // Force the default KsanaLLM fused MoE path.
    HPC        // Force the hpc-ops fused MoE (SM90+, FP8 experts only).
  };
  MoeImplChoice moe_impl_choice = MoeImplChoice::AUTO;

  // Resolved by ScheduleConfigParser::UpdateModelConfig once the model + parallelism config is
  // known. This — not moe_impl_choice — is what MoeLayer and MoeLayerFactory read.
  bool use_hpc_moe = false;
};

struct ParallelismBasicConfig {
  size_t tensor_parallel_size{1};
  size_t attn_data_parallel_size{1};
  size_t attn_tensor_parallel_size{1};  // Determined by tp/dp
  size_t expert_parallel_size{1};
  size_t expert_world_size{1};
  size_t moe_tensor_para_size{1};
  // Context parallel size. Defaults to 1 (CP disabled), so existing configs
  // and the ~50 GlobalContext call sites keep their current behaviour.
  size_t attn_cp_size{1};  // PCP: shard prefill tokens across cp_size ranks.
  // CP deployment mode (yaml setting.context_parallel.deployment_mode): 0 = squeeze (single model,
  // MoE sharded node-wide), 1 = add_card (per-CP-group replica, MoE sharded per group). Replaces
  // the KLLM_PCP_OPT_8CARD env flag.
  int deployment_mode{0};
  // Decode DP grouping (yaml setting.context_parallel.decode_grouping): 0 = off, 1 = on. Replaces
  // the KLLM_PCP_OPT_8CARD_DP env flag.
  int decode_grouping{0};

  // add-card + decode DP grouping: the compact-layout / global-prefill semantics in dsv4_mqa /
  // executor_infer_request / attention_meta_creator / model_input / compressor_builder only hold
  // under this topology. Other configs must fall back to full-batch + zero-pad + group filtering.
  bool IsAddCardDpGrouping() const { return attn_cp_size > 1 && decode_grouping == 1; }

  // Kunlun PCP+SP and replicated-decode optimizations share this topology.
  bool IsPcpTp4Topology() const { return tensor_parallel_size == 4 && attn_cp_size == 4 && !IsAddCardDpGrouping(); }
};

enum W4AFP8_MOE_BACKEND { Default = 0, GroupTriton = 1, TensorTriton = 2 };

enum FP4_MOE_BACKEND_TYPE {
  FP4Triton = 0,
  FP4Marlin = 1,
  FP4HummingW4A16 = 2,
  FP4HummingW4A8 = 3,
  FP4HummingW4A4 = 4,
  FP4HummingFusedW4A4 = 5
};

// The communication mode for MoE all-to-all dispatch/combine.
enum class MoeAllToAllMode {
  DISABLED = 0,           // All-to-all disabled (default, use AllReduce-based communication)
  DEEPEP_NORMAL = 1,      // Use DeepEP normal-latency communication
  DEEPEP_LOW_LATENCY = 2  // Use DeepEP low-latency communication
};

// Decide whether the hpc-ops fused MoE runs, given the yaml request and the model.
// HPC/DEFAULT are obeyed as-is, except that HPC *requires* moe->use_vllm_moe: the hpc branch only
// exists inside MoeLayer's use_vllm_moe fused path, so without it hpc would be silently ignored in
// favour of the cutlass MoE. AUTO enables hpc only where it is known-good: Hopper (the kernels
// are sm90a-only), a MoE model with bf16 activations and FP8 experts (blockwise-128x128 or
// per-tensor with a static activation scale), hidden_size and moe_inter_size/moe_tensor_para_size
// both multiples of 128 (the group-GEMM tile — e.g. Qwen3-30B at TP=4 leaves 192 and must not),
// not deepseek/kimi/glm (they drive the MoE through their own paths), and DeepEP off (its dispatch
// hands the MoE a per-expert batched layout the hpc kernel does not consume).
bool ResolveUseHpcMoe(MoeBackendConfig::MoeImplChoice choice, const BaseModelConfig &model_config,
                      size_t moe_tensor_para_size, MoeAllToAllMode moe_all_to_all_mode, int device_sm_version);

// Same contract for attention, with one difference: some constraints are not negotiable by either
// path, because below them the hpc kernels do not run at all (and do not say so — they skip the
// launch and leave the output buffer untouched). Those bind an explicit HPC too, which fails
// loudly rather than being honoured into wrong output: the paged KV layout
// (enable_blocked_multi_token_forwarding_kv, since every hpc path reads K/V through the block
// table), block_token_num in {32, 64}, no fp8_e5m2 kv cache, and a decode q_seq_len
// (1 + mtp_step_num) within the kernel's depth — 4 for an fp8_e4m3 cache, 3 for bf16.
//
// The rest is AUTO-only, and an explicit HPC overrides it as the deployer's call: Hopper,
// head_dim==128, GQA group in {4,8}, non-MLA/DSA, a model type hpc has been validated against, and
// yielding to an explicit use_flashinfer_for_decode that the hpc decode path would displace.
// Any other explicit backend forces hpc off.
bool ResolveUseHpcAttention(AttnBackendConfig::FlashAttnImplChoice choice, const BaseModelConfig &model_config,
                            const std::string &kv_cache_dtype_str, size_t block_token_num, int device_sm_version,
                            bool enable_blocked_multi_token_forwarding_kv, bool use_flashinfer_for_decode,
                            size_t mtp_step_num);

// Config info used during runtime
// Some configs are determined by BaseModelConfig and BatchSchedulerConfig
struct RuntimeConfig {
  bool enable_adaptive_mtp = false;
  // Group 1: parallelism config
  ParallelismBasicConfig parallel_basic_config;

  // Group 2: execution graph config
  // For attention backend.
  AttnBackendConfig attn_backend_config;
  // For MoE backend.
  MoeBackendConfig moe_backend_config;
  bool enable_full_shared_expert = false;
  // Decode 阶段快速 Decode MoE 路径总开关与 token 阈值（对应 YAML setting.moe.decode_fast_moe，默认 "off"）。
  // 取值语义：0 = 关闭（默认，跳过自动标定并禁用快速 Decode MoE）；
  // -1 = 开启并使用自动标定阈值（上限 512）；1..512 = 开启并使用固定 token 阈值。
  // 环境变量 KSANA_HUMMING_DECODE_MAX_M（"off"/"auto"/0/-1/1..512）优先级高于 YAML。
  int32_t decode_fast_moe_max_tokens = 0;
  // Decode 阶段将 TP shared_expert 动态量化为 MXFP4 并吸收入 Humming W4A8 MoE 的控制开关。
  // 配置路径：setting.moe.enable_decode_shared_expert_absorption（默认 false），
  // 同时支持环境变量 KSANA_ENABLE_DECODE_SHARED_ABSORPTION（0/1/false/true/off/on，优先级高于 YAML）。
  // 同时控制权重加载期量化分配与 Decode 前向吸收（需开启 decode_fast_moe）；关闭后回退至未吸收 FP8 shared_expert 路径。
  bool enable_decode_shared_expert_absorption = false;
  // Decode MoE 残差累加融合开关（对应 YAML setting.moe.enable_decode_moe_residual_fusion，默认 false）。
  // 同时控制 DeepSeekV41DecoderLayer::CommonMlp 中 shared_expert 前置调度与 Decode MoE MulSum 残差融合，
  // 关闭时严格维持 routed -> shared -> add_ 原序，支持环境变量 KSANA_ENABLE_DECODE_MOE_RESIDUAL_FUSION 覆盖。
  bool enable_decode_moe_residual_fusion = false;
  // Derived execution requirement; keeps target hidden rows in one batch layout.
  bool requires_unified_forward = false;
  bool enable_cuda_graph = false;
  // CUDA BF16 small-N MMA GEMM fast path (and coupled SM90 cuBLASLt workspace):
  // yaml setting.global.enable_small_n_bf16_gemm (default false).
  bool enable_small_n_bf16_gemm = false;
  std::vector<int> cuda_graph_bs;
  // Kunlun yaml setting.global.use_fast_bfp16_fc (default on). False unsets XSGL_INTERTYPE_BFP16.
#ifdef ENABLE_KUNLUN
  bool use_fast_bfp16_fc = true;
#else
  bool use_fast_bfp16_fc = false;
#endif
  // Kunlun gpt_moe INT8 (W8A8) experts: yaml setting.global.enable_moe_int8 (default off).
  // Replaces the former KLLM_KUNLUN_MOE_INT8 environment variable and, like it, gates BOTH the
  // load-time expert-weight quantization (GptMoeWeightLoader) and the INT8 forward branch
  // (KunlunMoeLayer), so the two can never disagree.
  bool enable_moe_int8 = false;

  // KUNLUN forward layout: true (default) runs kMain/kNextN as ONE mixed forward (CUDA-aligned);
  // false falls back to the kContext -> kDecode split sub-forwards with staged draft row offsets
  // (the layout ACL keeps unconditionally). Configured via setting.global.enable_kunlun_mixed_forward.
  bool enable_kunlun_mixed_forward = true;
  // Kunlun Qwen3.5 GatedDeltaNet INT8 (W8A8) 投影：yaml setting.global.enable_gdn_int8（默认关）。
  // 只 gate **GDN 的四个投影** 的载入期量化（Qwen35WeightLoader → QuantizeWeightToInt8）；
  // forward 侧无需改动 —— MatMulLayerFactory 看到 (TYPE_INT8, weight_scales != nullptr) 就自动
  // 把该 Linear 路由到 KunlunInt8MatMulLayer（激活的 per-token 量化在 kernel 内做）。
  // GDN core（conv1d / gating / delta rule / rms_norm_gated）没有 INT8 算子，保持 bf16/fp16
  // 激活 + FP32 state。与 enable_moe_int8 同形：一个开关同时管载入期 W 转换与 forward。
  bool enable_gdn_int8 = false;
  // Kunlun 稠密 MLP 的 INT8 (W8A8)：yaml setting.global.enable_mlp_int8（默认关）。
  // 与 enable_gdn_int8 完全同形 —— 只 gate **载入期**把 `mlp.gate_up_proj` / `mlp.down_proj`
  // 量化成 (TYPE_INT8 + per-output-channel fp32 scale)，forward 侧不改代码：
  // MatMulLayerFactory 看到 (TYPE_INT8, weight_scales != nullptr) 就自动把这两个 Linear 路由到
  // KunlunInt8MatMulLayer（激活的 per-token 动态量化在 kernel 内做，即 W8A8）。
  //
  // MLP 的算子融合**不在这里做**，因为它已经是融合态：gate+up 在权重加载期就并成一个
  // `gate_up_proj`（1 次 GEMM 而不是 2 次），激活用 SiluMulLayer 的 `XpuRowBasedSiluMul`
  // 单 kernel 完成「按行切半 + silu + 乘」（不是 split / silu / mul 三次），而 INT8 路径又把
  // per-token 量化融进了 GEMM 的 epilogue。所以开这个开关后整条 MLP 是
  // 「INT8 GEMM(含量化) → 融合 silu_mul → INT8 GEMM(含量化)」。
  bool enable_mlp_int8 = false;
  // Kunlun lm_head 的 INT8 (W8A8)：yaml setting.global.enable_lm_head_int8（默认关）。
  // 与上面两个同形 —— 只 gate 载入期把 `lm_head.weight`（[vocab/tp, hidden]，昆仑不转置）
  // 量化成 (TYPE_INT8 + per-output-channel fp32 scale)。forward 侧不改代码：lm_head 就是一个
  // `Linear("lm_head.weight", ...)`（common_model.cpp:203），MatMulLayerFactory 看到
  // (TYPE_INT8, weight_scales != nullptr) 就自动路由到 KunlunInt8MatMulLayer。
  //
  // ⚠ 这是三个 INT8 开关里**精度风险最高**的一个：lm_head 的 GEMM 直接产出 logits、直接决定
  // argmax，而它的 k 只有 hidden(=1024)、n 是 vocab(=248320)，逐 token 激活量化的误差会直接
  // 落在 logits 上。所以单独一个开关，便于与 enable_mlp_int8 / enable_gdn_int8 分开 A/B。
  // 收益也很直接：tie_word_embeddings 时它和 embed_tokens 是同一份 248320×1024 的权重，
  // 是整模型最大的单个权重（bf16→int8 省一半）。
  bool enable_lm_head_int8 = false;
  bool separate_prefill_decode = false;
  CompressorConfig compressor_config;

  // True when this node is in PD-disagg DECODE role (no prefill computation on this node).
  // 用于 forwarding buffer 缩减：decode-only 节点的单 step token 数远小于 max_step_token_num，
  // 把多余的 buffer 让给 KV cache 块以提高并发。
  bool is_decode_only = false;

  // Related to prefix caching
  bool enable_prefix_caching = false;
  bool enable_flexible_caching = false;
  bool enable_batch_shared = false;
  // D2D 快照开关（linear-attn + prefix cache 开，UpdateModelConfig 派生）：截断与发布以此为准。
  bool linear_attn_snapshot_enabled = false;
  // The device can save intermediate prefill states without an extra model forward.
  bool linear_attn_prefill_snapshot_enabled = false;

  // EPLB related configurations
  bool enable_dump_eplb_data = false;  // Whether to dump EPLB topk_ids data
  std::string dump_eplb_path;          // Path to dump EPLB data, default: ~/.cache/KsanaLLM/EPLB/

  bool enable_load_eplb_config = false;  // Whether to load EPLB config
  std::string eplb_config_path;          // Path to EPLB json config file

  // EP expert load monitor (yaml setting.expert_load_monitor): per-rank balance
  // metrics through the profiler. Off by default.
  bool enable_expert_load_monitor = false;
  size_t expert_load_monitor_interval_ms = 1000;
  int expert_load_monitor_top_n = 32;
  bool expert_load_monitor_report_layer_details = false;

  // Backend type of w4afp8 moe
  W4AFP8_MOE_BACKEND w4afp8_moe_backend = W4AFP8_MOE_BACKEND::Default;

  // Backend type of FP4 MoE (for DeepSeek V4 FP4 models)
  FP4_MOE_BACKEND_TYPE fp4_moe_backend = FP4_MOE_BACKEND_TYPE::FP4HummingW4A8;

  // Shared expert async dispatch.
  bool enable_shared_expert_moe_dispatch_overlap = false;

  // Shared expert multi-stream parallel (FULL overlap) mode.
  bool enable_shared_expert_moe_overlap = false;

  // DeepSeek-V4.1 only: decoder SWA bounded replay for prefill.
  // When on, the layers after the last KV source layer only compute the last
  // sliding-window tokens of each request during prefill, reusing the compressed KV
  // and index state that the KV source layers produced over the whole prompt.
  // The skipped rows are never read afterwards, so prompt hidden states / logprobs
  // must not be requested while this is on.
  // Registered as setting.batch_scheduler.enable_decoder_swa_bounded_replay (default off).
  bool enable_decoder_swa_bounded_replay = false;

  // Effective value of setting.batch_scheduler.enable_swa_encoder_replay after FinalizeSwaEncoderReplayConfig
  // (which may force it off). Mirrored here because the cache manager reserves physical SWA block 0 as the
  // replay zero row whenever this is on, and the attention metadata must know whether that row is addressable.
  bool enable_swa_encoder_replay = false;

  // KV lookahead a speculative strategy reserves per request beyond the committed length, aggregated from the
  // decoder registry (MTP: mtp_step_num, EAGLE3: eagle3_step_num, PTP: 0). Block table sizing needs it.
  size_t spec_extra_kv_tokens = 0;

  // Whether to normalize q and k before rotary position embedding in attention.
  // bool enable_qk_pre_norm_before_rotary_pos = false;

  // Resolved maximum number of scheduler plans that may coexist in the execution pipeline.
  // When not explicitly configured, the event-driven scheduler uses the pipeline-parallel
  // world size and adds one more plan if executor build-ahead is enabled; other schedulers use 1.
  size_t max_pp_batch_num{1};
  int max_batch_size;
  size_t max_seq_len;            // The max token number of a sequence
  size_t max_step_token_num;     // The max token number of step
  size_t max_chunked_kv_tokens;  // The max total kv tokens per chunk when chunked KV is enabled

  size_t mtp_step_num = 0;

  size_t eagle3_step_num = 0;

  bool enable_speculative_decoding = false;
  std::string speculative_method;
  std::unordered_map<std::string, std::string> speculative_config;
  std::shared_ptr<const DFlashConfig> dflash_config;

  // Single source of truth for the per-request state slot pool capacity.
  size_t SlotPoolCapacity() const {
    return static_cast<size_t>(max_batch_size) * (max_pp_batch_num > 0 ? max_pp_batch_num : 1);
  }

  bool enable_async = false;
  // Executor 端 build-ahead + device 侧 token 替换总开关（配置意图）。
  // 运行时是否真正启用由 FastPathController 根据全部硬条件决定。
  bool enable_executor_build_ahead = false;

  // DCU graph policy consumed by the model executor.
#ifdef ENABLE_DCU
  GraphExecutionConfig graph_execution;
#endif

  // TODO(robertyuan): No body set it?
  bool embed_tokens_use_cpu{false};  // Embed_tokens gather operation is processed on the CPU.

  // data type of intermediate data: input data and output data type of kernels
  DataType inter_data_type;

  bool enable_o_proj_out_of_dp = false;  // Whether to enable out-of-data-parallelism for o_proj in attention.

  // Fast bf16 (xbfloat16 / "InITTE") MLA attention path switch. Configured via
  // setting.global.enable_fast_xbfp16_attn in the YAML config. Backend-neutral bool: only the
  // Kunlun MLA layers consume it (xbfloat16 is a Kunlun SDK type), so on other backends it is a
  // harmless no-op. Fixed at model init; the KV cache storage dtype (bf16 vs xbf16) depends on it,
  // so it must not change at runtime.
  bool enable_fast_xbfp16_attn = false;

  // MOE topk score threshold, tokens with score below this threshold will be filtered
  float moe_topk_score_threshold = 0.0f;

  // Communication mode for MoE all-to-all dispatch/combine
  MoeAllToAllMode moe_all_to_all_mode = MoeAllToAllMode::DISABLED;

  // Maximum token number used for DeepEP low-latency buffer sizing.
  // When > 0, this replaces max_step_token_num as the buffer coefficient in LowLatency mode.
  // Configured via setting.global.deepep_low_latency_max_tokens in YAML config file.
  // Default: 256. When set to 0, falls back to max_step_token_num.
  size_t deepep_low_latency_max_tokens = 256;

  bool is_profile_mode = false;  // Only used for profiling performance

  // Non-contiguous SWA cache mode controls for DSV4 flash attention.
  // enable_non_contiguous_swa_mode=false: force-disable buffer path (rollback).
  // force_non_contiguous_swa_mode=true:  force-enable buffer path for all flash batches (debug).
  bool enable_non_contiguous_swa_mode = false;
  bool force_non_contiguous_swa_mode = false;
};

inline constexpr int32_t kMaxDecodeFastMoeTokens = 512;

namespace detail {

inline std::string TrimAndLowerAscii(const std::string &input) {
  const size_t first = input.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const size_t last = input.find_last_not_of(" \t\r\n");
  std::string val = input.substr(first, last - first + 1);
  std::transform(val.begin(), val.end(), val.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return val;
}

inline bool ParseBoolSwitchString(const std::string &raw, bool &out_enabled) {
  const std::string val = TrimAndLowerAscii(raw);
  if (val == "1" || val == "true" || val == "on" || val == "yes") {
    out_enabled = true;
    return true;
  }
  if (val == "0" || val == "false" || val == "off" || val == "no") {
    out_enabled = false;
    return true;
  }
  return false;
}

inline bool ParseBoolEnvSwitch(const char *env_name, bool &out_enabled) {
  const char *raw = std::getenv(env_name);
  if (raw == nullptr || raw[0] == '\0') {
    return false;
  }
  return ParseBoolSwitchString(raw, out_enabled);
}

}  // namespace detail

// 解析 Decode fast MoE 开关与阈值字符串（支持 YAML 与环境变量）：
//   "off" / "false" / "no" / "0" -> 0（关闭）
//   "auto" / "true" / "on" / "yes" / "-1" -> -1（开启且自动标定）
//   正整数 N -> clamp(N, 1, kMaxDecodeFastMoeTokens)（开启且固定阈值）
inline bool ParseDecodeFastMoeValue(const std::string &raw, int32_t &out_max_tokens, bool *out_clamped = nullptr) {
  if (out_clamped != nullptr) {
    *out_clamped = false;
  }
  const std::string val = detail::TrimAndLowerAscii(raw);
  if (val.empty()) {
    return false;
  }
  if (val == "off" || val == "false" || val == "no" || val == "0") {
    out_max_tokens = 0;
    return true;
  }
  if (val == "auto" || val == "true" || val == "on" || val == "yes" || val == "-1") {
    out_max_tokens = -1;
    return true;
  }
  char *end_ptr = nullptr;
  errno = 0;
  const int64_t parsed = static_cast<int64_t>(std::strtoll(val.c_str(), &end_ptr, 10));
  if (errno == ERANGE || end_ptr == val.c_str() || *end_ptr != '\0') {
    return false;
  }
  if (parsed < -1) {
    return false;
  }
  if (parsed > static_cast<int64_t>(kMaxDecodeFastMoeTokens)) {
    if (out_clamped != nullptr) {
      *out_clamped = true;
    }
    out_max_tokens = kMaxDecodeFastMoeTokens;
    return true;
  }
  out_max_tokens = static_cast<int32_t>(parsed);
  return true;
}

inline bool ParseDecodeFastMoeEnv(int32_t &out_max_tokens, bool *out_clamped = nullptr) {
  const char *raw = std::getenv("KSANA_HUMMING_DECODE_MAX_M");
  if (raw == nullptr || raw[0] == '\0') {
    return false;
  }
  return ParseDecodeFastMoeValue(raw, out_max_tokens, out_clamped);
}

inline int32_t ResolveDecodeFastMoeMaxTokens(const RuntimeConfig &runtime_config) {
  int32_t env_max_tokens = runtime_config.decode_fast_moe_max_tokens;
  if (ParseDecodeFastMoeEnv(env_max_tokens)) {
    return env_max_tokens;
  }
  return runtime_config.decode_fast_moe_max_tokens;
}

// 解析 Decode 阶段 shared_expert 吸收入 MoE 的环境变量开关 KSANA_ENABLE_DECODE_SHARED_ABSORPTION。
// 返回 true 表示环境变量存在且为合法布尔值（结果写入 out_enabled）；未设置或非法时返回 false。
inline bool ParseDecodeSharedExpertAbsorptionEnv(bool &out_enabled) {
  return detail::ParseBoolEnvSwitch("KSANA_ENABLE_DECODE_SHARED_ABSORPTION", out_enabled);
}

// 统一解析 Decode shared_expert 吸收开关：收敛依赖 decode_fast_moe != off，确保加载期与运行期一致。
// 若开关本身为 true 但被 decode_fast_moe=off 屏蔽，out_blocked_by_fast_moe 置 true。
inline bool ResolveDecodeSharedExpertAbsorption(const RuntimeConfig &runtime_config,
                                                bool *out_blocked_by_fast_moe = nullptr) {
  if (out_blocked_by_fast_moe != nullptr) {
    *out_blocked_by_fast_moe = false;
  }
  bool enabled = runtime_config.enable_decode_shared_expert_absorption;
  if (ParseDecodeSharedExpertAbsorptionEnv(enabled)) {
    // env overrides YAML/RuntimeConfig
  }
  if (!enabled) {
    return false;
  }
  if (ResolveDecodeFastMoeMaxTokens(runtime_config) == 0) {
    if (out_blocked_by_fast_moe != nullptr) {
      *out_blocked_by_fast_moe = true;
    }
    return false;
  }
  return true;
}

// 解析 Decode MoE 残差累加融合环境变量开关 KSANA_ENABLE_DECODE_MOE_RESIDUAL_FUSION。
inline bool ParseDecodeMoeResidualFusionEnv(bool &out_enabled) {
  return detail::ParseBoolEnvSwitch("KSANA_ENABLE_DECODE_MOE_RESIDUAL_FUSION", out_enabled);
}

// 统一解析 Decode MoE 残差累加融合开关：收敛依赖 decode_fast_moe != off；环境变量优先级高于 YAML。
inline bool ResolveDecodeMoeResidualFusion(const RuntimeConfig &runtime_config,
                                           bool *out_blocked_by_fast_moe = nullptr) {
  if (out_blocked_by_fast_moe != nullptr) {
    *out_blocked_by_fast_moe = false;
  }
  bool enabled = runtime_config.enable_decode_moe_residual_fusion;
  if (ParseDecodeMoeResidualFusionEnv(enabled)) {
    // env overrides YAML/RuntimeConfig
  }
  if (!enabled) {
    return false;
  }
  if (ResolveDecodeFastMoeMaxTokens(runtime_config) == 0) {
    if (out_blocked_by_fast_moe != nullptr) {
      *out_blocked_by_fast_moe = true;
    }
    return false;
  }
  return true;
}

class ScheduleConfigParser {
 public:
  ScheduleConfigParser();

  // Parse environment from YAML reader.
  // model_config 非 const：视觉 checkpoint 走纯文本服务时按需回写 is_visual=false。
  Status ParseScheduleConfig(YamlReader &yaml_reader, BaseModelConfig &model_config);

  void Reset();

  Status UpdateModelConfig(BaseModelConfig &model_config);

  void UpdateMembers(const std::string &model_dir, BaseModelConfig &model_config);

  // Get the config of batch manager.
  Status GetBatchSchedulerConfig(BatchSchedulerConfig &batch_scheduler_config);
  void SetBatchSchedulerConfig(BatchSchedulerConfig &batch_scheduler_config);

  // Get the config of cached manager.
  Status GetCacheManagerConfig(CacheManagerConfig &cache_manager_config);

  void SetCacheManagerConfig(CacheManagerConfig &cache_manager_config);

  // 在 sliding_window_size 写回之后调用：缺 prefix / window / block，或两个近似开关同时开，则关掉 encoder replay。
  // V4.1 额外校验（非连续 SWA 模式、block_token_num 偶数），失败同样只关功能、不 abort。
  void FinalizeSwaEncoderReplayConfig(const BaseModelConfig &model_config);

  Status GetRuntimeConfig(RuntimeConfig &runtime_config);

  // Overwrite the parsed runtime config. Tests use it to drive yaml-derived switches
  // (setting.global.*) without going through a config file.
  void SetRuntimeConfig(const RuntimeConfig &runtime_config) { runtime_config_ = runtime_config; }

  // Whether the auto-prefix-caching is enabled.
  bool IsPrefixCachingEnabled();

  size_t GetTransferLayerChunkSize();

  // Get the config of block manager.
  Status GetBlockManagerConfig(BlockManagerConfig &block_manager_config);

  void SetBlockManagerConfig(const BlockManagerConfig &block_manager_config);
  Status CalculateBlockNumber(size_t device_free, size_t device_total);
  Status ResetPipelineBlockNumber();
  // SWA 池只做 KDA state 快照宿主：池量取「按 KV 块数 × ratio」与「并发 × 每请求快照点」的较小者。
  // 后者由 max_batch_size 和 split_fuse_token_num 推得，避免 ratio 在细粒度快照下远超实际需求。
  size_t GetSWADeviceBlockNum(size_t device_blocks_num, float swa_block_num_ratio) const;
  size_t GetTotalDeviceBlockNum();
  size_t GetTotalHostBlockNum();
  std::vector<int> GetDataParaGroupDevices(int dp_id);

  void SetTensorParallelSize(size_t tensor_parallel_size) {
    runtime_config_.parallel_basic_config.tensor_parallel_size = tensor_parallel_size;
  }

  void SetAttnDataParallelSize(size_t attn_data_parallel_size) {
    runtime_config_.parallel_basic_config.attn_data_parallel_size = attn_data_parallel_size;
  }

  void SetExpertParallelSize(size_t expert_parallel_size) {
    runtime_config_.parallel_basic_config.expert_parallel_size = expert_parallel_size;
  }

  size_t GetMaxBatchSize() const { return batch_scheduler_config_.max_batch_size; }

  // Modify reserved_device_memory_ratio
  void SetReservedDeviceRatio(float reserved_device_memory_ratio);

  // Set and get multiple node pipeline config.
  void SetPipelineConfig(const PipelineConfig &pipeline_config);

  Status GetPipelineConfig(PipelineConfig &pipeline_config) const {
    pipeline_config = pipeline_config_;
    return Status();
  }

  void GetAttnBackendConfig(AttnBackendConfig &attn_backend_config) {
    attn_backend_config = runtime_config_.attn_backend_config;
  }

  void SetAttnBackendConfig(const AttnBackendConfig &attn_backend_config) {
    runtime_config_.attn_backend_config = attn_backend_config;
  }

  Status GetExpertParallelConfig(ExpertParallelConfig &expert_parallel_config) const {
    expert_parallel_config = expert_parallel_config_;
    return Status();
  }

  void SetExpertParallelConfig(const ExpertParallelConfig &expert_parallel_config) {
    expert_parallel_config_ = expert_parallel_config;
  }

  Status GetConnectorConfigs(ConnectorConfig &connector_config) const {
    // 检查connector_config_是否已初始化 - group_role
    // pd_v2 (is_pd_v2 = true) 不依赖 simple_router; 走 Mooncake metadata
    // 自发现, 因此 router_addr 可以为空. 只要 group_role 设了就视为初始化.
    if (connector_config_.group_role == GroupRole::NONE) {
      return Status(RET_CONFIG_NOT_FOUND, "Connector config is not initialized.");
    }
    if (!pd_v2_runtime_config_.is_pd_v2 && connector_config_.router_addr.empty()) {
      return Status(RET_CONFIG_NOT_FOUND, "Connector config is not initialized (V1 needs router_addr).");
    }
    connector_config = connector_config_;
    return Status();
  }

  void SetConnectorConfigs(const ConnectorConfig &connector_config) {
    connector_config_ = connector_config;
    return;
  }

  // Init disaggregating prefill and decode connector config
  void InitConnectorConfig(YamlReader &yaml_reader);

  // pd_v2 runtime config accessors. Populated by InitConnectorConfig as a
  // twin write alongside connector_config_ when backend == "v2". Callers
  // on the pd_v2 path read this; callers on the V1 path keep reading
  // connector_config_. See pd_v2_runtime_config.h for rationale.
  Status GetPdV2RuntimeConfig(PdV2RuntimeConfig &config) const {
    if (!pd_v2_runtime_config_.is_pd_v2) {
      return Status(RET_CONFIG_NOT_FOUND, "pd_v2 runtime config is not initialized.");
    }
    config = pd_v2_runtime_config_;
    return Status();
  }

  void SetPdV2RuntimeConfig(const PdV2RuntimeConfig &config) { pd_v2_runtime_config_ = config; }

  Status GetGlobalCacheConnectorConfig(GlobalCacheConnectorConfig &config) const {
    if (global_cache_connector_config_.service_endpoint.empty()) {
      return Status(RET_CONFIG_NOT_FOUND, "Global cache connector config is not initialized.");
    }
    config = global_cache_connector_config_;
    return Status();
  }

  void SetGlobalCacheConnectorConfig(const GlobalCacheConnectorConfig &config) {
    global_cache_connector_config_ = config;
  }

  void InitGlobalCacheConnectorConfig(YamlReader &yaml_reader);

  // heavy IPC long-task 出队并行度（setting.ipc.long_task_thread_num），与 fetch_thread_num 启动时取 max 对齐。
  int GetLongTaskThreadNum() const { return long_task_thread_num_; }

  void SetLongTaskThreadNum(int long_task_thread_num) { long_task_thread_num_ = long_task_thread_num; }

  // IPC 写通道等待可写槽位的超时（ms，setting.ipc.write_timeout_ms），<= 0 表示保持无限等待语义。
  int64_t GetIpcWriteTimeoutMs() const { return ipc_write_timeout_ms_; }

  void SetIpcWriteTimeoutMs(int64_t ipc_write_timeout_ms) { ipc_write_timeout_ms_ = ipc_write_timeout_ms; }

  // Calculate block size via model configs.
  Status InitializeBlockManagerConfig(const BaseModelConfig &model_config,
                                      std::shared_ptr<BaseModelCacheLayout> block_cache_layout);

  // Init Expert-Parallel Config from env.
  void InitializeExpertParallelConfig();

  // Init KV cache configs for all attention modules
  void InitializeKVCacheConfigs(const BaseModelConfig &model_config, const PipelineConfig &pipeline_config,
                                std::shared_ptr<BaseModelCacheLayout> block_cache_layout);

 private:
  // 将自动 SWA 需求换算为页数比例；不支持自动预算的模式返回默认比例。
  float CalculateSwaBlockRatio(size_t device_memory_size, size_t kv_block_size) const;
  // 计算运行所需页数，可包含与 SGLang 对齐的 Prefix 保留量。
  size_t CalculateSwaBlockNumber(bool include_prefix) const;
  // 最终主 KV 页数确定后，确认 SWA 池仍能容纳运行所需数据。
  void CheckSwaBlockNumber() const;

  // The config of batch schedule.
  BatchSchedulerConfig batch_scheduler_config_;

  // The config used by cache manager.
  CacheManagerConfig cache_manager_config_;

  // The config of block manager.
  BlockManagerConfig block_manager_config_;

  // 模型是否为 linear-attn（GDN/KDA）：这类模型的 "SWA-cache" 池只做 state 快照宿主，
  // 不承载滑动窗口 KV，显存核算时要按快照开关决定是否预留（见 CalculateBlockNumber）。
  bool linear_attn_model_ = false;

  RuntimeConfig runtime_config_;

  // TODO(robertyuan): This two configs will be set by data channel, fix them later
  // For distributed multiple node pipeline.
  PipelineConfig pipeline_config_;
  // For expert parallel.
  ExpertParallelConfig expert_parallel_config_;

  // Store parsed connector configurations
  ConnectorConfig connector_config_;

  // pd_v2 runtime config — populated alongside connector_config_ when
  // setting.connector.backend == "v2". pd_v2 read-sites consult this
  // instead of connector_config_ to avoid V1 derivations leaking
  // (e.g. K7 — see pd_v2_runtime_config.h).
  PdV2RuntimeConfig pd_v2_runtime_config_;

  // Store global cache connector configuration
  GlobalCacheConnectorConfig global_cache_connector_config_;

  // IPC heavy long-task 线程数（与 global_cache_connector 解耦；启动时与 fetch_thread_num 对齐）。
  int long_task_thread_num_ = 4;

  // IPC 写通道等待超时（ms，setting.ipc.write_timeout_ms），<= 0 表示无限等待。
  int64_t ipc_write_timeout_ms_ = 30 * 60 * 1000;

  void ParseEplbEnvConfig();
  void ParseExpertLoadMonitorConfig(YamlReader &yaml_reader);
  void ParseKunlunFastBfp16Fc(YamlReader &yaml_reader);
  void InitIpcConfig(YamlReader &yaml_reader);
  void AlignLongTaskAndFetchThreadNum();

  // Parse runtime config (parallelism, cuda graph, EPLB, MoE backend prefs, env overrides)
  // from the global section of the YAML.
  void ParseRuntimeConfig(YamlReader &yaml_reader, const BaseModelConfig &model_config);

  // Parse batch scheduler config (scheduler type, strategy, speculative/MTP/PTP, ADP balance)
  // from the batch_scheduler section of the YAML.
  Status ParseBatchSchedulerConfig(YamlReader &yaml_reader, const BaseModelConfig &model_config);
};

}  // namespace ksana_llm
