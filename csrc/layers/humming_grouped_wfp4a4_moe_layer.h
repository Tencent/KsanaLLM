/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>

#ifdef ENABLE_CUDA
#  include <torch/torch.h>

#  include "csrc/kernels/nvidia/moe/expert_map/expert_map.h"
#  include "csrc/kernels/nvidia/others/humming/jit/humming_jit_compiler.h"
#  include "csrc/kernels/nvidia/others/humming/launcher/kernel_meta.h"
#  include "csrc/kernels/nvidia/others/humming/ops/ops.h"
#  include "csrc/kernels/nvidia/others/humming/ops/wrapper.h"
#  include "csrc/utils/nvidia/workspace.h"
#  include "csrc/utils/search_status.h"
#  include "layers/nvidia/humming_jit_cache.h"
#endif
#include "distributed/expert_parallel/expert_parallel_manager.h"
#include "layers/base_moe_layer.h"
#include "layers/moe_perf_stats.h"
#include "layers/topk_softplus_sqrt_layer.h"
#include "models/base/base_weight.h"

namespace ksana_llm {

#ifdef ENABLE_CUDA

// MXFP4 W4A4 MoE layer (humming MXMMA, sm120+).
//
// Both activations and weights are E2M1 with per-32 E8M0 scales (MX recipe,
// symmetric — no per-expert global scale). The GEMM runs humming's
// GROUPED_CONTIGUOUS mode: activations are physically permuted into an
// expert-contiguous layout described by expert_layout [E+1] (each expert's
// row count rounded up to 4 — the m_major scale-factor loader requires
// 4-aligned expert start offsets).
//
// Pipeline: TopK gating -> contiguous layout -> directly FP4-quantize selected
// source tokens into expert rows and m_major scales (dense TP quantizes each
// token once before gathering) ->
// GEMM1 (MXMMA) -> fused SiluAndMul+FP4-quant (already contiguous) -> GEMM2
// (same expert_layout) -> direct weighted reduction through the inverse row map.
class HummingGroupedWfp4A4MoeLayer : public BaseMoeLayer {
 public:
  virtual ~HummingGroupedWfp4A4MoeLayer() {
    for (auto& e : events_) {
      if (e) cudaEventDestroy(e);
    }
  }

  virtual Status Init(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
                      std::shared_ptr<Context> context, int rank) override;

  virtual void SetExpertParallelManager(std::shared_ptr<ExpertParallelManager> expert_parallel_manager) override;

  virtual size_t GetWorkspaceSize() override;

  virtual Status Preprocess(const LayerCreateInfo& layer_info, const RuntimeConfig& runtime_config) override;

  bool SupportsVlRouting() const override { return true; }

  // eplb_map/e_score_bias/input_ids are nullptr when unused.
  virtual Status Forward(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                         const Tensor* eplb_map, Tensor* output, Tensor* workspace,
                         const Tensor* e_score_bias = nullptr, const Tensor* input_ids = nullptr,
                         const LayerExecContext& exec_ctx = {}) override;

  // Attach a profiling stats output (nullptr = disabled, default).
  void SetPerfStats(MoePerfStats* stats) { perf_stats_ = stats; }

  // Test-only: defer per-Forward perf flush to a single FlushPerfStats call.
  void SetDeferPerfFlush(bool defer) { defer_perf_flush_ = defer; }

  // Read the last Forward's event markers and scale by `iterations`.
  void FlushPerfStats(size_t iterations);

 protected:
  using Meta = llm_kernels::nvidia::humming::KernelMeta;
  virtual llm_kernels::nvidia::humming::GemmType GetGemmType() const {
    return llm_kernels::nvidia::humming::GemmType::GROUPED_CONTIGUOUS;
  }
  virtual void RunLocalTokens(void* input, void* output, size_t tokens, const Tensor* w1, const Tensor* w2,
                              const Meta* first, const Meta* second, bool profile);

  template <typename T>
  Status InitT(const std::vector<std::any>& parameters, const RuntimeConfig& runtime_config,
               std::shared_ptr<Context> context, int rank);

  // Initialize TopKSoftplusSqrt gating sub-layer and query its workspace size.
  void InitTopkSoftplusSqrt(const RuntimeConfig& runtime_config, int rank);

  template <typename T>
  size_t GetWorkspaceSizeT();

  template <typename T>
  Status ForwardT(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* w1, const Tensor* w2,
                  const Tensor* eplb_map, Tensor* output, Tensor* workspace, const Tensor* e_score_bias,
                  const Tensor* input_ids, const LayerExecContext& exec_ctx);

  template <typename T>
  Status ExecuteTopkSoftplusSqrt(const Tensor* hidden_states, const Tensor* gating_output, const Tensor* eplb_map,
                                 Tensor* workspace, const Tensor* e_score_bias, const Tensor* input_ids,
                                 const LayerExecContext& exec_ctx);

  Status Dispatch(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors);
  Status Combine(const std::vector<Tensor>& input_tensors, std::vector<Tensor>& output_tensors);

  Status DumpEplbData(Tensor& topk_ids);

  // --- Deduplicated helpers used by both Forward and Profiling ---

  // Select GEMM kernel meta: profiled lookup with heuristic fallback.
  // size_m is the GROUPED_CONTIGUOUS shape (total contiguous rows).
  struct GemmMetaSelection {
    const llm_kernels::nvidia::humming::KernelMeta* meta = nullptr;
    int32_t block_m = 0;
    int32_t required_block_m = 0;  // >0 when meta is null → block_m-based fallback search
  };
  GemmMetaSelection SelectGemmMeta(int64_t size_n, int64_t size_k, int64_t size_m) const;
  std::vector<const Meta*> GetEligibleCandidates(int64_t size_n, int64_t size_k, int64_t num_experts) const;

  // --- Profiling event infrastructure (same marker set as the W4A8 layer;
  //     align = contiguous layout build, quant = quant+gather+sf-scatter) ---
  enum class Evt : int {
    GateStart,
    GateEnd,
    Align1Start,
    Align1End,
    Quant1Start,
    Quant1End,
    Gemm1Start,
    Gemm1End,
    SiluStart,
    SiluEnd,
    Align2Start,
    Align2End,
    Quant2Start,
    Quant2End,
    Gemm2Start,
    Gemm2End,
    MulSumStart,
    MulSumEnd,
    kCount
  };

  void EnsureProfilingEvents() {
    if (events_.empty()) {
      events_.resize(static_cast<size_t>(Evt::kCount));
      for (auto& e : events_) cudaEventCreate(&e);
    }
  }
  void RecordEvent(Evt e, cudaStream_t stream) { cudaEventRecord(events_[static_cast<int>(e)], stream); }
  float ElapsedMs(Evt a, Evt b) const {
    float ms = 0.f;
    cudaEventElapsedTime(&ms, events_[static_cast<int>(a)], events_[static_cast<int>(b)]);
    return ms;
  }

  // Prepared dummy weights for profiling (FP4 repack + MXMMA BS pack).
  struct ProfWeights {
    torch::Tensor b;        // MXMMA-repacked weight [E, K/64, N*8] int32
    torch::Tensor b_scale;  // MXMMA packed scales [E, K/128, N] int32
  };

  // Generate dummy FP4 weights + scales and process them through the same
  // pipeline as the test (repack_weight_wgmma(FP4) + process_scales(FP4)).
  ProfWeights PrepareDummyWeights(int64_t size_n, int64_t size_k, int64_t num_experts, cudaStream_t stream);

  // Generate uniform expert IDs with EP -1 modeling, matching W4A8 search.
  static torch::Tensor MakeDummyTopkIds(int64_t num_pairs, int64_t top_k, int64_t num_experts, int64_t ep_size);

  // Profile a single GEMM shape at a given pair count with pre-prepared dummy
  // weights. The dummy topk_ids are run through the real contiguous-layout
  // count/scan kernel so the profiled expert segmentation (and its align-4
  // padding) matches the real workload distribution.
  const llm_kernels::nvidia::humming::KernelMeta* ProfileSingleGemm(int64_t size_m, int64_t size_n, int64_t size_k,
                                                                    int64_t num_experts, int64_t top_k, size_t warmup,
                                                                    size_t profile_iters, cudaStream_t stream,
                                                                    const ProfWeights& weights);

  // Profile all pair-count buckets for one GEMM shape, returning size_m→KernelMeta*.
  HummingMoeSearchStatus::ProfiledSchedule ProfileAllBuckets(int64_t n, int64_t k, int64_t e, int64_t top_k,
                                                             size_t warmup, size_t profile_iters,
                                                             int64_t size_m_multiplier, int shard_rank,
                                                             int shard_world_size);

 protected:
  bool set_workspace_buffer_info_ = true;

  bool has_swiglu_limit_ = false;

  // Sparse EP avoids quantizing non-local tokens. Dense TP retains one quant
  // per token rather than repeating it for every selected expert.
  bool quantize_selected_rows_ = false;
  // Local outputs must be stable before the next FP4 quantization, including pure EP.
  bool require_single_k_slice_ = false;

  llm_kernels::nvidia::humming::ComputeDtype humming_compute_dtype_;

  // Profiling iteration count (read once from QUANT_PROFILE env in Init).
  HummingMoeSearchStatus::Schedule search_schedules_[2];
  size_t profile_iters_ = 15;
  size_t warmup_iters_ = 5;
  size_t profile_m_thresh1_ = 512;

#  if (defined(HAS_SM120) || defined(HAS_SM120A))
#  endif

  // --- Workspace layout (all carved from a single contiguous workspace_buffer_) ---
  // Layout order:
  //   [deepep.dispatch] (recv buffer, separate from gating and quantization)
  //   [gating.topk_weights] [gating.topk_ids]
  //   [contig.expert_layout(E+1)] [contig.rank_ctr(E)] [contig.src_pair(max_total_m)]
  //   [contig.pair_to_row(M*topk)] [cache.gemm1_output / gemm2_output (shared)]
  //   [fp4.packed_src/sf_src (dense routing only)] [fp4.packed1] [fp4.sf1] [fp4.packed2] [fp4.sf2]
  //   [kernel.locks] [kernel.tma_descriptors]
  //   ← softplus_sqrt slice from tail →

  struct DispatchWorkspace {
    void* base = nullptr;
    size_t size = 0;
  };

  struct GatingWorkspace {
    void* topk_weights = nullptr;  // [M*topk] float
    void* topk_ids = nullptr;      // [M*topk] int32
    size_t topk_weights_size = 0;
    size_t topk_ids_size = 0;
  };

  // Expert-contiguous layout state (GROUPED_CONTIGUOUS bookkeeping).
  struct ContiguousLayoutWorkspace {
    int32_t* expert_layout = nullptr;  // [E+1] cumulative align4(row-count) offsets
    int32_t* rank_ctr = nullptr;       // [E] per-expert running rank counters
    int32_t* src_pair = nullptr;       // [max_total_m] contiguous row -> flat pair index (-1 = pad)
    int32_t* pair_to_row = nullptr;    // [M*topk] inverse permutation (-1 = non-local EP pair)
    size_t expert_layout_size = 0;
    size_t rank_ctr_size = 0;
    size_t src_pair_size = 0;
    size_t pair_to_row_size = 0;
  };

  struct ActivationCache {
    void* gemm1_output = nullptr;  // [max_total_m, inter*2] bf16 — GEMM1 output (contiguous rows)
    void* gemm2_output = nullptr;  // [max_total_m, hidden] bf16 — GEMM2 output (reuses gemm1_output:
                                   // consumed by fused SiluAndMul+quant before GEMM2 writes it)
    size_t gemm1_size = 0;
    size_t gemm2_size = 0;
  };

  // FP4 (MXFP4) quantization buffers.
  // packed_src/sf_src: optional once-per-token quantization for dense routing.
  // packed1/sf1: expert-contiguous activations; m-major scale row stride is
  // align4(max_total_m) — total_m is always a multiple of 4. packed2/sf2:
  // fused SiluAndMul+quant output, already contiguous.
  struct Fp4QuantWorkspace {
    void* packed_src = nullptr;
    void* sf_src = nullptr;
    size_t packed_src_size = 0;
    size_t sf_src_size = 0;
    void* packed1 = nullptr;     // [max_total_m, K/2] uint8
    void* sf1 = nullptr;         // [ceil(K/128), max_total_m] uint32
    void* packed2 = nullptr;     // [max_total_m, inter/2] uint8
    void* sf2 = nullptr;         // [ceil(inter/128), max_total_m] uint32
    size_t packed1_size = 0;
    size_t sf1_size = 0;
    size_t packed2_size = 0;
    size_t sf2_size = 0;
  };

  struct HummingKernelWorkspace {
    int32_t* locks = nullptr;         // stream-K sync locks
    void* tma_descriptors = nullptr;  // TMA descriptor buffer
    size_t locks_size = 0;
    size_t tma_size = 0;
  };

  struct HummingWorkspace {
    DispatchWorkspace dispatch;
    GatingWorkspace gating;
    ContiguousLayoutWorkspace contig;
    struct IndexedAlignWorkspace {
      void* base = nullptr;
      size_t size = 0;
    } indexed_align[2];
    ActivationCache cache;
    Fp4QuantWorkspace fp4;
    HummingKernelWorkspace kernel;
    size_t softplus_sqrt_size = 0;  // aligned size for tail slice (set in GetWorkspaceSizeT)
    size_t total_size = 0;          // total workspace bytes
  };

  HummingWorkspace ws_;
  size_t softplus_sqrt_workspace_size_ = 0;  // raw size from topk layer (set in InitT)

  // EP / EPLB
  size_t global_expert_para_size_;

  std::shared_ptr<TopKSoftplusSqrtLayer> topk_softplus_sqrt_layer_;
  bool use_hash_ = false;

  bool enable_load_eplb_config_ = false;
  bool enable_dump_eplb_data_ = false;
  int eplb_dump_step_ = 0;
  std::string eplb_dump_path_;
  std::shared_ptr<llm_kernels::nvidia::moe::ExpertMap> expert_map_;

  std::shared_ptr<ExpertParallelManager> expert_parallel_manager_;

  // GPU events for per-phase timing (18 events, created lazily, reused across forwards).
  std::vector<cudaEvent_t> events_;

  // Profiling output (nullptr = disabled)
  MoePerfStats* perf_stats_ = nullptr;

  bool defer_perf_flush_ = false;
};
#endif

}  // namespace ksana_llm
