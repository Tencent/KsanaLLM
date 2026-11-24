/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/script.h>

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "device/common_device.h"
#include "utils/status.h"

namespace ksana_llm {

struct TritonKernel {
  int shm_size;
  int block_x;
  int block_y;
  int block_z;
  int num_warps;
  int num_stages;
  std::string kernel_name;
  CUmodule module;
  CUfunction kernel;
};

static thread_local std::unordered_map<std::string, std::shared_ptr<TritonKernel>> kernel_map_;

// Loaded once per layer; launches borrow these handles without cache lookup or ownership changes.
struct IndexerCandidateKernels {
  // Match the AOT metadata in dsv41_indexer/generate_indexer_candidate_scoring.py.
  static constexpr int kCapacity = 2048;
  static constexpr int kGroup = 8;
  static constexpr int kMinVisibleTokens = 131072;

  std::shared_ptr<TritonKernel> sort;
  std::shared_ptr<TritonKernel> clear;
  std::shared_ptr<TritonKernel> score;
};

class TritonWrapper {
 public:
  TritonWrapper();
  // Build a launcher with a dedicated set of kernel specialization keys.
  explicit TritonWrapper(std::unordered_map<std::string, std::vector<std::string>> kernel_key_map);
  ~TritonWrapper() = default;

  void InitKernelsDir();

  void SetKernelsDir(const std::string& kernels_dir);

  // Returns null when the optional artifact bundle is unavailable or incompatible.
  std::shared_ptr<const IndexerCandidateKernels> PrepareIndexerCandidateKernels(int page_size);
  // Presence only, including incomplete bundles, without initializing CUDA.
  bool HasAnyIndexerCandidateArtifacts() const;
  static void SortIndexerCandidates(const IndexerCandidateKernels& kernels, int32_t* candidates,
                                    const int32_t* row_lens, int rows, cudaStream_t stream);
  static void ScoreIndexerCandidates(const IndexerCandidateKernels& kernels, const uint8_t* query,
                                     const void* cache, const float* weights, const int32_t* block_table,
                                     const int32_t* lengths, const int32_t* candidates, const int32_t* batch_ids,
                                     float* logits, int rows, int width, int table_stride, int cache_stride,
                                     int queries_per_request, cudaStream_t stream);

  // Resolve {stem}{ext} under a job subdirectory of kernels_dir_ (not the root).
  // Throws if zero or more than one match is found.
  std::string ResolveKernelArtifact(const std::string& stem, const std::string& ext) const;

  // Default allow_pdl=true follows the global PDL switch. AOT artifacts without
  // the grid-dependency wait/trigger protocol must pass allow_pdl=false.
  // Callers that override block dims must also pass allow_pdl explicitly so the
  // ints are not bound to allow_pdl.
  void InvokeTritonKernel(const std::string& kernel_base_name, void* args[],
                          const std::unordered_map<std::string, std::string>& map, size_t grid_x, size_t grid_y,
                          size_t grid_z, cudaStream_t stream, bool allow_pdl = true, int block_x = -1, int block_y = -1,
                          int block_z = -1);

  // The directory chosen by InitKernelsDir() (or overridden by SetKernelsDir()).
  // Exposed primarily so the directory-resolution priority can be unit tested.
  const std::string& GetKernelsDir() const { return kernels_dir_; }

  // Init/启动期探测（不抛错）：按 base_name + key map 拼完整 kernel 名，并确认
  // .cubin 与 .json 在 kernels_dir_ 的唯一 job 子目录下成对存在。
  // 返回 nullopt 表示当前组合没有可用 AOT kernel（base 未注册 / key 缺失 /
  // 产物缺失 / 多目录歧义），调用方可据此 fail-fast。
  std::optional<std::string> FindTritonKernel(const std::string& kernel_base_name,
                                              const std::unordered_map<std::string, std::string>& map) const;

  template <typename T>
  void InvokeFusedMoeKernel(void* a, void* b, void* c, void* a_scale, void* b_scale, void* topk_weights,
                            void* sorted_token_ids, void* expert_ids, void* num_tokens_post_padded, int n, int k,
                            int max_num_tokens_padded, int numel, int a_stride0, int a_stride1, int b_stride0,
                            int b_stride2, int b_stride1, int c_stride1, int c_stride2, int a_scale_stride0,
                            int a_scale_stride1, int b_scale_stride0, int b_scale_stride2, int b_scale_stride1,
                            int block_shape0, int block_shape1, bool mul_routed_weight, int top_k, bool use_fp8_w8a8,
                            bool use_int8_w8a16, std::unordered_map<std::string, int> config, cudaStream_t stream);

  /**
   * @brief 执行融合的MoE GPTQ AWQ内核计算
   *
   * @tparam T 模板类型参数
   * @param a 输入激活值，类型为T
   * @param b 量化权重数据，类型为uint8_t
   * @param c 输出结果，类型为T
   * @param b_scale 权重缩放因子，类型为T
   * @param b_zp 权重零点值，类型为uint8_t
   * @param topk_weights 顶部k个专家的路由权重，类型为float32
   * @param sorted_token_ids 排序后的token ID，类型为int32_t
   * @param expert_ids 专家ID，类型为int32_t
   * @param num_tokens_post_padded 填充后的token数量，类型为int32_t
   */
  template <typename T>
  void InvokeFusedMoeGptqAwqKernel(void* a, void* b, void* c, void* b_scale, void* b_zp, void* topk_weights,
                                   void* sorted_token_ids, void* expert_ids, void* num_tokens_post_padded, int n, int k,
                                   int max_num_tokens_padded, int numel, int a_stride0, int a_stride1, int b_stride0,
                                   int b_stride2, int b_stride1, int c_stride1, int c_stride2, int b_scale_stride0,
                                   int b_scale_stride2, int b_scale_stride1, int b_zp_stride0, int b_zp_stride2,
                                   int b_zp_stride1, bool mul_routed_weight, int top_k, bool has_zp, int weight_bits,
                                   int group_size, std::unordered_map<std::string, int> config, cudaStream_t stream);

  // num_experts 仅用于 profile 日志（打印每专家权重大小 / 总权重大小），不影响 kernel 启动。
  template <typename T>
  void InvokeFusedMoeGptqInt4Fp8Kernel(void* a, void* b, void* c, void* a_scale, void* b_scale, void* topk_weights,
                                       void* sorted_token_ids, void* expert_ids, void* num_tokens_post_padded, int n,
                                       int k, int max_num_tokens_padded, int numel, bool mul_routed_weight, int top_k,
                                       int group_size, bool quant_a_per_tensor, int num_experts,
                                       std::unordered_map<std::string, int> config, cudaStream_t stream);

  // 执行 W=MXFP4 / A=FP8 的 fused MoE kernel：
  //   - b 为 MXFP4 packed uint8，shape [E, N, K/2]
  //   - b_scale 为 E8M0 uint8，shape [E, N, K/group_size] (group_size = 32, MXFP4 标准)
  //   - a 为 FP8 E4M3，a_scale 为 fp32 (per-tensor 标量 或 per-token-group [m, K/128])
  // kernel 内部把 MXFP4 on-the-fly 转 FP8 再做 GEMM。
  // num_experts 仅用于 profile 日志（打印每专家权重大小 / 总权重大小），不影响 kernel 启动。
  template <typename T>
  void InvokeFusedMoeWfp4Afp8Kernel(void* a, void* b, void* c, void* a_scale, void* b_scale, void* topk_weights,
                                    void* sorted_token_ids, void* expert_ids, void* num_tokens_post_padded, int n,
                                    int k, int max_num_tokens_padded, int numel, bool mul_routed_weight, int top_k,
                                    int group_size, bool quant_a_per_tensor, int num_experts,
                                    std::unordered_map<std::string, int> config, cudaStream_t stream);

  /**
   * @brief 执行融合的批量MoE内核计算
   *
   * @tparam T 模板类型参数
   * @param a 输入激活值 [E, max_num_tokens, K]
   * @param b 权重数据 [E, K, N]
   * @param c 输出结果 [E, max_num_tokens, N]
   * @param expert_num_tokens 每个专家的token数量 [E]
   * @param a_scale 激活值缩放因子
   * @param b_scale 权重缩放因子
   * @param max_num_tokens 最大token数量
   * @param n 输出维度
   * @param k 输入维度
   * @param num_experts 专家数量
   * @param top_k 顶部k个专家
   * @param use_fp8_w8a8 是否使用FP8 W8A8量化
   * @param use_int8_w8a16 是否使用INT8 W8A16量化
   * @param per_act_token_quant 是否使用per-token量化
   * @param config 内核配置参数
   * @param stream CUDA流
   */
  template <typename T>
  void InvokeFusedBatchedMoeKernel(void* a, void* b, void* c, void* expert_num_tokens, void* a_scale, void* b_scale,
                                   void* b_zp, int max_num_tokens, int n, int k, int num_experts, int a_stride0,
                                   int a_stride1, int a_stride2, int b_stride0, int b_stride1, int b_stride2,
                                   int c_stride0, int c_stride1, int c_stride2, int block_shape0, int block_shape1,
                                   int top_k, bool use_fp8_w8a8, bool use_int8_w8a16, bool per_act_token_quant,
                                   std::unordered_map<std::string, int> config, cudaStream_t stream);

  template <typename T>
  void InvokeHummingFp8Quant(const T* input, float* scale, void* output, int hidden_size, int num_tokens,
                             cudaStream_t stream);

  template <typename T>
  void InvokeHummingFusedSiluAndMulFp8Quant(const T* input, float* scale, void* output, int inter_size, int num_tokens,
                                            float swiglu_limit, cudaStream_t stream);

  // EP variant: passes topk_ids for -1 skip (invalid expert rows).
  template <typename T>
  void InvokeHummingFusedSiluAndMulFp8QuantEp(const T* input, float* scale, void* output, const int32_t* topk_ids,
                                              int inter_size, int num_tokens, float swiglu_limit, cudaStream_t stream);

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // FP4 (MXFP4) entry quantization (GEMM1 input): BF16 [num_tokens, K] ->
  // packed E2M1 [num_tokens, K/2] uint8 (even element in the low nibble) +
  // E8M0 per-32 scales in humming's m_major mx-pack layout (the SF layout
  // consumed by the MXMMA GEMM): sf is a (ceil(K/128), (M+3)/4*4) uint32
  // buffer where word [gw, r] holds the 4 consecutive K-group scales of row
  // r as exponent-only bytes.  The cubins are compiled from BF16 inputs, so
  // non-BF16 T throws at runtime.
  template <typename T>
  void InvokeHummingFp4Quant(const T* input, void* sf, void* output, int hidden_size, int num_tokens,
                             cudaStream_t stream);

  // FP4 (MXFP4) fused SiluAndMul + quantization (GEMM2 input): BF16
  // [num_tokens, inter*2] (gate||up) -> packed E2M1 [num_tokens, inter/2] +
  // m_major E8M0 sf (same layout as InvokeHummingFp4Quant, M = num_tokens).
  // moe_block_size: GEMM2 alignment block size; validated but currently
  // reserved (the sf stride is the 0.1.13 (M+3)/4*4 semantics).
  // use_ep: dispatch the EP kernel variant, which carries a dormant
  // topk_ids-based row skip (disabled under this signature: the frozen
  // interface has no topk_ids operand, and EP-skipped garbage rows are
  // satfinite-clamped with dead outputs downstream).  Both variants are
  // numerically identical today.  Non-BF16 T throws at runtime.
  template <typename T>
  void InvokeHummingFusedSiluAndMulFp4QuantEp(const T* input, void* sf, void* output, int inter_size, int num_tokens,
                                              int moe_block_size, bool use_ep, cudaStream_t stream);

#endif
  template <typename T>
  void InvokeAttnResKernel(void* prefix, void* delta, void* blocks, void* norm_weight, void* qk_weight,
                           void* output_norm_weight, void* output, int num_tokens, int hidden_size, int num_blocks,
                           bool write_block, cudaStream_t stream);

  void InvokeCandidateBlockScoresKernel(void* logits, const int32_t* seq_lens, int rows, int width, int logits_stride,
                                        int group, cudaStream_t stream);

  void InvokeCandidateFlagsKernel(const int32_t* candidates, uint8_t* flags, int rows, int topk_blocks, int num_blocks,
                                  int candidates_stride, int width, int group, cudaStream_t stream);

  void InvokeCandidateMaskKernel(void* logits, const int32_t* ends, const uint8_t* flags, int rows, int width,
                                 int logits_stride, int num_blocks, int group, cudaStream_t stream);

  template <typename T>
  void InvokeHummingMoeFusedMulSum(const void* input, const float* topk_weights, const void* topk_ids, void* output,
                                   int num_tokens, int topk, int hidden_size, bool is_ep, cudaStream_t stream);

  // Qwen4-Exp HyperConnection (Gated Residual) fused Mix — persistent
  // 1 CTA/SM triton kernel; see moe/qwen4_exp_hc_mix/hc_mix_triton.py.
  //   hyper_input_normed : [rows, hc * hs] contiguous (already hc_norm'd upstream)
  //   w_down             : [lowrank, hc * hs]
  //   w_up               : [hc * hs, lowrank]
  //   t_raw scratch      : [rows_pad=16, lowrank] fp32 (caller-owned; kernel zeroes)
  //   counters scratch   : [3] int32 (caller-owned; kernel self-resets)
  //   output             : [rows, hs] same dtype as hyper_input_normed
  // hc / hs / lowrank must match one of the AOT-compiled variants (see
  // hc_mix_creator.py::VARIANTS). rows must be <= 16 (kernel row cap).
  template <typename T>
  void InvokeHcMix(const T* hyper_input_normed, const T* w_down, const T* w_up, float* t_raw,
                   int32_t* counters, T* output, int rows, int hc, int hs, int lowrank,
                   cudaStream_t stream);

  // Qwen4-Exp PLE ngram hash (triton AOT, fixed geometry); see
  // others/sglang/main/qwen4_exp_ple_triton/ple_ngram_hash_triton.py.
  //   contexts     : [tokens, 3] int64 window rows [prev2, prev1, cur]
  //   multipliers  : [3] int64   vocab_sizes / offsets : [16] int64
  //   output       : [tokens * 16] int64 per-(token, head) table row ids
  //   eos_token_id : EOS id used for segment reset
  void InvokePleNgramHash(const int64_t* contexts, const int64_t* multipliers, const int64_t* vocab_sizes,
                          const int64_t* offsets, int64_t* output, int num_outputs, int32_t eos_token_id,
                          cudaStream_t stream);

 private:
  std::optional<std::string> ConstructKernelName(const std::string& kernel_base_name,
                                                 const std::unordered_map<std::string, std::string>& map) const;

  std::optional<std::shared_ptr<TritonKernel>> LoadTritonKernelJsonFile(const std::string& file_path,
                                                                        const std::string& kernel_name);

  CUresult LoadTritonKernelFromFile(const std::string& ptx_file_path, std::shared_ptr<TritonKernel>& triton_kernel);

  std::unordered_map<std::string, std::vector<std::string>> kernel_key_map_;

  // The single directory chosen once by InitKernelsDir() (by priority) from
  // which all triton kernel json/cubin files are loaded.
  std::string kernels_dir_;
};

}  // namespace ksana_llm
