// Copyright 2026 Tencent Inc. All rights reserved.
#include "llm_sm120_cake_mla.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <set>
#include "csrc/utils/nvidia/assert.h"
#if defined(LLM_KERNELS_HAS_SM120A)
#  include "../cake_dsv4/sm_120a/cake_sparse_mla_dsv4_nvfp4_h8_extensions.h"
#endif

namespace llm_kernels::nvidia {
namespace {
size_t Align(size_t bytes) { return (bytes + 255) & ~size_t(255); }
int Ceil(int n, int d) { return n / d + (n % d != 0); }
void Shape(int tokens, int heads, int a, int b, int sms) {
  KLLM_KERNEL_CHECK(tokens > 0 && (heads == 8 || heads == 16) && sms > 0);
  KLLM_KERNEL_CHECK(a > 0 && b >= 0 && a <= INT_MAX - b);
  KLLM_KERNEL_CHECK(static_cast<int64_t>(tokens) * heads * 512 <= INT_MAX);
  KLLM_KERNEL_CHECK(Ceil(a, 64) + Ceil(b, 64) <= 256);
}
void Cache(const CakeMlaCache& c, bool required) {
  if (!required) {
    KLLM_KERNEL_CHECK(c.width == 0 && c.data == nullptr && c.indices == nullptr && c.lengths == nullptr);
    return;
  }
  KLLM_KERNEL_CHECK(c.data && c.indices && c.width > 0 && c.num_blocks > 0 && c.page_size > 0);
  KLLM_KERNEL_CHECK((c.page_size & (c.page_size - 1)) == 0);
  KLLM_KERNEL_CHECK(c.block_stride >= static_cast<size_t>(c.page_size) * 384 && c.block_stride % 16 == 0);
  KLLM_KERNEL_CHECK(c.block_stride <= static_cast<size_t>(LLONG_MAX) / c.num_blocks);
  KLLM_KERNEL_CHECK(reinterpret_cast<uintptr_t>(c.data) % 16 == 0);
  KLLM_KERNEL_CHECK(reinterpret_cast<uintptr_t>(c.indices) % 4 == 0);
  KLLM_KERNEL_CHECK(!c.lengths || reinterpret_cast<uintptr_t>(c.lengths) % 4 == 0);
}
#if defined(LLM_KERNELS_HAS_SM120A)
namespace cake = cake_sm120_dsv4_nvfp4;
void Check(cudaError_t status) { KLLM_KERNEL_CHECK_WITH_INFO(status == cudaSuccess, "%s", cudaGetErrorString(status)); }
void Configure(int heads, const CakeMlaExecutionPlan& plan) {
  const bool prefill = plan.prefill;
  static std::mutex mutex;
  static std::set<std::pair<int, int>> configured;
  int device = 0;
  Check(cudaGetDevice(&device));
  const int key = heads + 100 * static_cast<int>(plan.path) + 1000 * plan.stages;
  std::lock_guard<std::mutex> lock(mutex);
  if (configured.count({device, key})) return;
  cudaDeviceProp prop{};
  Check(cudaGetDeviceProperties(&prop, device));
  KLLM_KERNEL_CHECK(prop.major == 12 && prop.minor == 0);
  const size_t needed = plan.path == CakeMlaPath::H8Padding ? cake::prefill_smem_bytes(1, plan.stages)
                        : prefill                           ? cake::kPrefillSmemBytesHt1S3
                                                            : cake::kDecodeSmemBytes;
  KLLM_KERNEL_CHECK(prop.sharedMemPerBlockOptin >= needed);
  Check(plan.path == CakeMlaPath::H8Padding ? cake::h8_prefill_padding::configure_prefill(plan.stages)
        : prefill                           ? cake::h16::configure_prefill()
        : heads == 8                        ? cake::h8::configure()
                                            : cake::h16::configure());
  configured.insert({device, key});
}
// The generated device code masks negative indices but has no pool bound.
// Keep caller metadata immutable, sanitize both pools in private workspace.
__global__ void MaskIndices(CakeMlaCache cache, int32_t* clean, size_t count) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int row = i / cache.width;
  const int col = i % cache.width;
  const int length = cache.lengths ? max(0, min(cache.width, cache.lengths[row])) : cache.width;
  const int index = cache.indices[i];
  clean[i] = col < length && index >= 0 &&
                     static_cast<int64_t>(index) < static_cast<int64_t>(cache.num_blocks) * cache.page_size
                 ? index
                 : -1;
}
#endif
}  // namespace

CakeMlaOptions Sm120CakeMlaOptions() {
  static const CakeMlaOptions options = [] {
    CakeMlaOptions o;
    const char* policy = std::getenv("KSANA_CAKE_H8_POLICY");
    if (!policy)
      o.policy = CakeMlaPolicy::Auto;
    else if (std::strcmp(policy, "decode") == 0)
      o.policy = CakeMlaPolicy::Decode;
    else if (std::strcmp(policy, "padding") == 0)
      o.policy = CakeMlaPolicy::Padding;
    else if (std::strcmp(policy, "auto") == 0)
      o.policy = CakeMlaPolicy::Auto;
    else
      KLLM_KERNEL_THROW("KSANA_CAKE_H8_POLICY must be decode/padding/auto");
    const char* stages = std::getenv("KSANA_CAKE_H8_STAGES");
    if (stages) {
      KLLM_KERNEL_CHECK(std::strcmp(stages, "2") == 0 || std::strcmp(stages, "3") == 0);
      o.stages = stages[0] - '0';
    }
    std::fprintf(stderr, "Cake H8 policy=%s stages=%d (fixed at initialization)\n", policy ? policy : "auto",
                 o.stages);
    return o;
  }();
  return options;
}

CakeMlaPlan Sm120CakeMlaPlan(int tokens, int heads, int primary_width, int extra_width, int num_sms) {
  return Sm120CakeMlaPlan(tokens, heads, primary_width, extra_width, num_sms, Sm120CakeMlaOptions());
}
size_t Sm120CakeMlaWorkspaceBytes(int tokens, int heads, int primary_width, int extra_width, int num_sms) {
  return Sm120CakeMlaWorkspaceBytes(tokens, heads, primary_width, extra_width, num_sms, Sm120CakeMlaOptions());
}
size_t Sm120CakeMlaMaxWorkspaceBytes(int tokens, int heads, int primary_width, int extra_width, int num_sms) {
  return Sm120CakeMlaMaxWorkspaceBytes(tokens, heads, primary_width, extra_width, num_sms, Sm120CakeMlaOptions());
}
void InvokeSm120CakeMla(const void* q, CakeMlaCache primary, CakeMlaCache extra, int tokens, int heads,
                        float attention_scale, const float* sink, void* workspace, size_t workspace_bytes, void* output,
                        float* output_lse_log2, cudaStream_t stream) {
  InvokeSm120CakeMla(q, primary, extra, tokens, heads, attention_scale, sink, workspace, workspace_bytes, output,
                     output_lse_log2, stream, Sm120CakeMlaOptions());
}

CakeMlaExecutionPlan Sm120CakeMlaPlan(int tokens, int heads, int primary_width, int extra_width, int num_sms,
                                      CakeMlaOptions options) {
  Shape(tokens, heads, primary_width, extra_width, num_sms);
  const int chunks = Ceil(primary_width, 64) + Ceil(extra_width, 64);
  KLLM_KERNEL_CHECK(options.stages == 0 || options.stages == 2 || options.stages == 3);
  KLLM_KERNEL_CHECK(options.policy == CakeMlaPolicy::Decode || options.policy == CakeMlaPolicy::Padding ||
                    options.policy == CakeMlaPolicy::Auto);
  CakeMlaExecutionPlan plan;
  if (heads == 8 && options.policy == CakeMlaPolicy::Padding) {
    KLLM_KERNEL_CHECK_WITH_INFO(chunks <= 16, "Forced H8 prefill supports at most 16 chunks");
    plan.prefill = true;
    plan.path = CakeMlaPath::H8Padding;
  }
  // Same-input hot/random measurements show a stable crossover at 64 queries
  // for the DSv4.1 128+512 candidate shape. Other shapes retain legacy splitting.
  if (heads == 8 && options.policy == CakeMlaPolicy::Auto && tokens >= 64 && primary_width == 128 &&
      extra_width == 512) {
    plan.prefill = true;
    plan.path = CakeMlaPath::H8Padding;
  }
  // Fixed upstream narrow-head crossover (H8 has no prefill instance).
  plan.prefill = plan.prefill || (heads == 16 && chunks <= 16 &&
                                  (primary_width + extra_width < 512 || tokens > (num_sms >= 180 ? 8 : 32)));
  if (plan.prefill) {
    if (heads == 16) plan.path = CakeMlaPath::H16Prefill;
    plan.chunks_per_block = chunks;
    plan.stages = chunks >= 8 && !(extra_width > 0 && chunks < 16 && tokens < 512) ? 3 : 2;
    if (heads == 8 && options.policy == CakeMlaPolicy::Auto) plan.stages = 2;
    if (heads == 8 && options.stages) plan.stages = options.stages;
    plan.q_evict_first = tokens >= 512;
    plan.grid_head_blocks_first = chunks <= 4 && tokens <= 65535;
    return plan;
  }
  const int min_splits = Ceil(chunks, 16);
  int splits = min_splits;
  if (chunks > 2) {
    const bool small = num_sms < 64;
    const int grid_cap = small ? num_sms / 3 : num_sms * 4 / 5;
    const int stream_cap = small ? num_sms / 6 : grid_cap;
    if (static_cast<int64_t>(tokens) * 2 <= grid_cap) {
      const int min_cpb = small || tokens > 1 ? 2 : 1;
      while (splits * 2 <= 16 && static_cast<int64_t>(tokens) * splits * 2 <= grid_cap &&
             static_cast<int64_t>(tokens) * splits * 2 <= stream_cap && Ceil(chunks, splits * 2) >= min_cpb) {
        splits *= 2;
      }
    } else if (!small && tokens >= num_sms && chunks >= 16) {
      const int tail = (static_cast<int64_t>(tokens) * 2) % num_sms;
      if (tail == 0 || tail * 2 >= num_sms) splits = std::max(splits, 2);
    }
  }
  plan.chunks_per_block = Ceil(chunks, splits);
  plan.splits = Ceil(chunks, plan.chunks_per_block);
  return plan;
}

size_t Sm120CakeMlaWorkspaceBytes(int tokens, int heads, int primary_width, int extra_width, int num_sms,
                                  CakeMlaOptions options) {
  const auto plan = Sm120CakeMlaPlan(tokens, heads, primary_width, extra_width, num_sms, options);
  const size_t rows = static_cast<size_t>(tokens) * heads;
  size_t bytes = Align(static_cast<size_t>(tokens) * primary_width * sizeof(int32_t)) +
                 Align(static_cast<size_t>(tokens) * extra_width * sizeof(int32_t)) + Align(rows * sizeof(float));
  if (plan.splits > 1) bytes += Align(rows * plan.splits * 512 * 2) + Align(rows * plan.splits * sizeof(float));
  return bytes;
}
size_t Sm120CakeMlaMaxWorkspaceBytes(int max_tokens, int heads, int primary_width, int extra_width, int num_sms,
                                     CakeMlaOptions options) {
  (void)Sm120CakeMlaPlan(max_tokens, heads, primary_width, extra_width, num_sms, options);
  Shape(max_tokens, heads, primary_width, extra_width, num_sms);
  size_t bytes = 0;
  const int max_chunks = Ceil(primary_width, 64) + Ceil(extra_width, 64);
  for (int t = 1; t <= max_tokens; ++t) {
    // Smaller runtime widths can produce more splits after ceiling division.
    // Scan reachable chunk counts and token counts together, rather than
    // multiplying max queries by a split count only used by small decodes.
    int max_splits = 1;
    for (int chunks = 1; chunks <= max_chunks; ++chunks) {
      max_splits = std::max(max_splits, Sm120CakeMlaPlan(t, heads, chunks * 64, 0, num_sms, CakeMlaOptions{}).splits);
    }
    const size_t rows = static_cast<size_t>(t) * heads;
    size_t current = Align(static_cast<size_t>(t) * primary_width * sizeof(int32_t)) +
                     Align(static_cast<size_t>(t) * extra_width * sizeof(int32_t)) + Align(rows * sizeof(float));
    if (max_splits > 1) current += Align(rows * max_splits * 512 * 2) + Align(rows * max_splits * sizeof(float));
    bytes = std::max(bytes, current);
  }
  return bytes;
}
bool IsSm120CakeMlaSupported() {
#if defined(LLM_KERNELS_HAS_SM120A)
  return true;
#else
  return false;
#endif
}
void InvokeSm120CakeMla(const void* q, CakeMlaCache primary, CakeMlaCache extra, int tokens, int heads,
                        float attention_scale, const float* sink, void* workspace, size_t workspace_bytes, void* output,
                        float* output_lse_log2, cudaStream_t stream, CakeMlaOptions options) {
#if defined(LLM_KERNELS_HAS_SM120A)
  int sms = 0, device = 0;
  Check(cudaGetDevice(&device));
  Check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  const auto plan = Sm120CakeMlaPlan(tokens, heads, primary.width, extra.width, sms, options);
  Cache(primary, true);
  Cache(extra, extra.width > 0);
  KLLM_KERNEL_CHECK(q && output && workspace && std::isfinite(attention_scale) && attention_scale > 0);
  KLLM_KERNEL_CHECK(reinterpret_cast<uintptr_t>(q) % 16 == 0 && reinterpret_cast<uintptr_t>(output) % 16 == 0);
  KLLM_KERNEL_CHECK(reinterpret_cast<uintptr_t>(workspace) % 256 == 0);
  KLLM_KERNEL_CHECK(!sink || reinterpret_cast<uintptr_t>(sink) % 4 == 0);
  KLLM_KERNEL_CHECK(!output_lse_log2 || reinterpret_cast<uintptr_t>(output_lse_log2) % 4 == 0);
  KLLM_KERNEL_CHECK(workspace_bytes >=
                    Sm120CakeMlaWorkspaceBytes(tokens, heads, primary.width, extra.width, sms, options));
  Configure(heads, plan);
  auto* scratch = static_cast<uint8_t*>(workspace);
  auto* indices = reinterpret_cast<int32_t*>(scratch);
  const size_t main_count = static_cast<size_t>(tokens) * primary.width;
  scratch += Align(main_count * sizeof(int32_t));
  MaskIndices<<<(main_count + 255) / 256, 256, 0, stream>>>(primary, indices, main_count);
  Check(cudaGetLastError());
  int32_t* extra_indices = nullptr;
  if (extra.width) {
    extra_indices = reinterpret_cast<int32_t*>(scratch);
    const size_t count = static_cast<size_t>(tokens) * extra.width;
    scratch += Align(count * sizeof(int32_t));
    MaskIndices<<<(count + 255) / 256, 256, 0, stream>>>(extra, extra_indices, count);
    Check(cudaGetLastError());
  }
  float* lse = output_lse_log2 ? output_lse_log2 : reinterpret_cast<float*>(scratch);
  const size_t rows = static_cast<size_t>(tokens) * heads;
  scratch += Align(rows * sizeof(float));
  auto* query = const_cast<__nv_bfloat16*>(static_cast<const __nv_bfloat16*>(q));
  auto* out = static_cast<__nv_bfloat16*>(output);
  if (plan.prefill) {
    cake::PrefillArgs args{query,
                           const_cast<uint8_t*>(primary.data),
                           indices,
                           const_cast<uint8_t*>(extra.data),
                           extra_indices,
                           nullptr,
                           nullptr,
                           const_cast<float*>(sink),
                           out,
                           lse,
                           tokens,
                           primary.width,
                           extra.width,
                           primary.page_size,
                           static_cast<long long>(primary.block_stride),
                           extra.page_size,
                           static_cast<long long>(extra.block_stride),
                           attention_scale,
                           1.f,
                           plan.q_evict_first,
                           plan.grid_head_blocks_first};
    const dim3 grid = plan.grid_head_blocks_first ? dim3(1, tokens) : dim3(tokens, 1);
    Check(plan.path == CakeMlaPath::H8Padding
              ? cake::h8_prefill_padding::launch_prefill(args, extra.width > 0, 1, plan.stages, grid, stream)
              : cake::h16::launch_prefill(args, extra.width > 0, 1, plan.stages, grid, stream));
    return;
  }
  __nv_bfloat16* mid = nullptr;
  float* mid_lse = nullptr;
  if (plan.splits > 1) {
    mid = reinterpret_cast<__nv_bfloat16*>(scratch);
    scratch += Align(rows * plan.splits * 512 * 2);
    mid_lse = reinterpret_cast<float*>(scratch);
  }
  cake::DecodeArgs args{query,
                        const_cast<uint8_t*>(primary.data),
                        indices,
                        const_cast<uint8_t*>(extra.data),
                        extra_indices,
                        nullptr,
                        nullptr,
                        const_cast<float*>(sink),
                        out,
                        lse,
                        mid,
                        mid_lse,
                        primary.width,
                        extra.width,
                        primary.page_size,
                        static_cast<long long>(primary.block_stride),
                        extra.page_size,
                        static_cast<long long>(extra.block_stride),
                        plan.splits,
                        plan.chunks_per_block,
                        attention_scale,
                        1.f,
                        plan.splits == 1};
  const dim3 grid(tokens, 1, plan.splits);
  Check(heads == 8 ? cake::h8::launch_decode(args, extra.width > 0, 1, grid, stream)
                   : cake::h16::launch_decode(args, extra.width > 0, 1, grid, stream));
  if (plan.splits > 1) {
    cake::MergeArgs merge{mid, mid_lse, const_cast<float*>(sink), out, lse, plan.splits, plan.splits, 1.f};
    const bool batched = plan.splits >= cake::kMergeBatchedMinSplits && plan.splits <= cake::kMergeMaxSplits;
    Check(heads == 8 ? cake::h8::launch_merge(merge, batched, dim3(tokens, 1), stream)
                     : cake::h16::launch_merge(merge, batched, dim3(tokens, 1), stream));
  }
#else
  KLLM_KERNEL_THROW("Cake DSv4 NVFP4 requires the SM120a AOT build");
#endif
}
}  // namespace llm_kernels::nvidia
