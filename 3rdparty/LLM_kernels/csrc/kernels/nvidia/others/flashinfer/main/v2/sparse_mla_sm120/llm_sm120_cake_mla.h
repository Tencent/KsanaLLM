// Copyright 2026 Tencent Inc. All rights reserved.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace llm_kernels::nvidia {

// DSv4 NVFP4 codec: each page has B*352 data bytes followed by B*32
// scale bytes. block_stride includes other layers and is independent per pool.
struct CakeMlaCache {
  const uint8_t* data = nullptr;
  const int32_t* indices = nullptr;
  const int32_t* lengths = nullptr;
  int width = 0;
  int num_blocks = 0;
  int page_size = 0;
  size_t block_stride = 0;
};

enum class CakeMlaPolicy { Decode = 0, Padding = 1, Auto = 3 };
enum class CakeMlaPath { Decode, H16Prefill, H8Padding };
struct CakeMlaOptions {
  CakeMlaPolicy policy = CakeMlaPolicy::Decode;
  int stages = 0;  // 0: original shape rule; 2/3: fixed experiment
};
// Read once before workspace allocation/capture. Never mutate process state in Forward.
CakeMlaOptions Sm120CakeMlaOptions();

struct CakeMlaPlan {
  bool prefill = false;
  int splits = 1;
  int chunks_per_block = 1;
  int stages = 2;
  bool q_evict_first = false;
  bool grid_head_blocks_first = false;
};

// New planner details use a separate return type so the legacy struct layout stays intact.
struct CakeMlaExecutionPlan : CakeMlaPlan {
  CakeMlaPath path = CakeMlaPath::Decode;
};

// Preserve the existing ABI for framework and diagnostic interposers.
CakeMlaPlan Sm120CakeMlaPlan(int tokens, int heads, int primary_width, int extra_width, int num_sms);
size_t Sm120CakeMlaWorkspaceBytes(int tokens, int heads, int primary_width, int extra_width, int num_sms);
size_t Sm120CakeMlaMaxWorkspaceBytes(int max_tokens, int heads, int primary_width, int extra_width, int num_sms);
void InvokeSm120CakeMla(const void* q, CakeMlaCache primary, CakeMlaCache extra, int tokens, int heads,
                        float attention_scale, const float* sink, void* workspace, size_t workspace_bytes, void* output,
                        float* output_lse_log2, cudaStream_t stream);
CakeMlaExecutionPlan Sm120CakeMlaPlan(int tokens, int heads, int primary_width, int extra_width, int num_sms,
                                      CakeMlaOptions options);
size_t Sm120CakeMlaWorkspaceBytes(int tokens, int heads, int primary_width, int extra_width, int num_sms,
                                  CakeMlaOptions options);
size_t Sm120CakeMlaMaxWorkspaceBytes(int max_tokens, int heads, int primary_width, int extra_width, int num_sms,
                                     CakeMlaOptions options);
bool IsSm120CakeMlaSupported();
// BF16 Q and output are contiguous [tokens,heads,512]. LSE is log2 and
// includes sink exactly once. All scratch is caller-owned; no allocation in Forward.
void InvokeSm120CakeMla(const void* q, CakeMlaCache primary, CakeMlaCache extra, int tokens, int heads,
                        float attention_scale, const float* sink, void* workspace, size_t workspace_bytes, void* output,
                        float* output_lse_log2, cudaStream_t stream, CakeMlaOptions options);

// Independent codec writer for validation and bounded staging. Duplicate slots
// use the first source row; invalid slots are skipped. RoPE bits are copied.

}  // namespace llm_kernels::nvidia
