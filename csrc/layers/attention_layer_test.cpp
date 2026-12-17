/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "layers/layer_test_base.h"

#include "layers/attention_layer.h"
#include "layers/flash_attention_layer.h"
#include "layers/flashinfer_resource_manager.h"
#include "layers/paged_attention_layer.h"

#ifdef ENABLE_CUDA
#  include <ATen/cuda/CUDAContext.h>
#  include <pybind11/embed.h>
#  include <torch/torch.h>

#  include <cmath>

#  include "csrc/kernels/nvidia/flash_sparse_mla/flash_sparse_mla.h"
#  include "kernels/nvidia/flash_attn_cpp_wrapper.h"
#  include "layers/dsv4_attention_types.h"
#  include "csrc/kernels/nvidia/others/sglang/main/deepseek_v4/rope.h"
#  include "csrc/kernels/nvidia/others/vllm/main/deepseek_v4/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.h"
#  include "layers/flash_dsv4_attention_layer.h"
#  include "layers/paged_dsv4_attention_layer.h"
#  include "layers/gather_first_dim_layer.h"
#  include "utils/attention_backend/flash_attention_backend.h"
#endif

namespace ksana_llm {

TEST_F(LayerTest, AttentionLayerTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#endif

#ifdef ENABLE_CUDA
  FlashAttentionLayer flash_attention_layer;
  QuantMode quant_mode = QUANT_NONE;
  int head_num = 32;
  int kv_head_num = 32;
  int size_per_head = 128;
  int rotary_embedding = 128;
  int max_position_embeddings = 2048;
  int max_batch_size = 1;
  size_t attn_temperature_tuning = 0;
  float attn_scale = 0;
  size_t floor_scale = 0;
  Tensor mrope_section_ptr;
  CreateHalfDataTypeTensor(mrope_section_ptr, {(size_t)rotary_embedding, (size_t)max_position_embeddings},
                           GetDataType<half>());
  bool enable_qk_pre_norm_before_rotary_pos = false;
  int stride_size = head_num * size_per_head;
  float k_scale = 1.0f;
  float v_scale = 1.0f;
  float rope_theta = 10000.0f;
  bool is_neox = true;
  uint32_t qk_nope_head_dim = 0;
  uint32_t v_head_dim = 0;
  uint32_t qk_rope_head_dim = 0;
  uint32_t q_lora_rank = 0;
  uint32_t kv_lora_rank = 0;
  Tensor cos_sin_cache_tensor;
  RoPEScalingFactor rope_scaling_factor;
  CreateHalfDataTypeTensor(cos_sin_cache_tensor, {(size_t)rotary_embedding, (size_t)max_position_embeddings},
                           GetDataType<half>());
  EXPECT_TRUE(flash_attention_layer
                  .Init({quant_mode,
                         static_cast<float>(0),
                         static_cast<bool>(false),
                         static_cast<int>(0),
                         static_cast<int>(1),
                         static_cast<int>(2048),
                         head_num,
                         kv_head_num,
                         static_cast<uint32_t>(size_per_head),
                         stride_size,
                         static_cast<size_t>(1),
                         TYPE_FP16,
                         k_scale,
                         v_scale,
                         static_cast<uint32_t>(rotary_embedding),
                         rope_theta,
                         v_head_dim,
                         qk_rope_head_dim,
                         qk_nope_head_dim,
                         q_lora_rank,
                         kv_lora_rank,
                         is_neox,
                         PositionEncoding::ROPE,
                         std::any(cos_sin_cache_tensor.GetPtr<void>()),
                         rope_scaling_factor,
                         max_batch_size,
                         attn_temperature_tuning,
                         attn_scale,
                         floor_scale,
                         true,
                         mrope_section_ptr,
                         enable_qk_pre_norm_before_rotary_pos},
                        runtime_config, context_, 0)
                  .OK());

  Tensor qkv, input_len, prefix_offsets, pos, mask, flag_tensor, flexible_rotary_embedding_pos,
      flexible_rotary_embedding_mask, dst_flexible_kv_cache_tensor, src_flexible_kv_cache_tensor,
      dst_flexible_token_idx_tensor, src_flexible_token_idx_tensor;
  std::vector<size_t> input_shape = {2, 12288};
  CreateHalfDataTypeTensor(qkv, input_shape, GetDataType<half>());
  CreateHalfDataTypeTensor(input_len, {2}, GetDataType<uint64_t>(), sizeof(uint64_t));
  CreateHalfDataTypeTensor(prefix_offsets, {2}, GetDataType<uint64_t>(), sizeof(uint64_t));
  CreateHalfDataTypeTensor(pos, {2}, GetDataType<uint64_t>(), /*dtype_size*/ sizeof(uint64_t));
  CreateHalfDataTypeTensor(mask, {2}, GetDataType<uint64_t>(), /*dtype_size*/ sizeof(uint64_t));

  flag_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_BOOL, {1});

  CreateHalfDataTypeTensor(flexible_rotary_embedding_pos, {0}, GetDataType<int>(), sizeof(int));
  CreateHalfDataTypeTensor(flexible_rotary_embedding_mask, {0}, GetDataType<int>(), sizeof(int));
  CreateHalfDataTypeTensor(dst_flexible_kv_cache_tensor, {0}, GetDataType<int>(), sizeof(int));
  CreateHalfDataTypeTensor(src_flexible_kv_cache_tensor, {0}, GetDataType<int>(), sizeof(int));
  CreateHalfDataTypeTensor(dst_flexible_token_idx_tensor, {0}, GetDataType<int>(), sizeof(int));
  CreateHalfDataTypeTensor(src_flexible_token_idx_tensor, {0}, GetDataType<int>(), sizeof(int));
  void* pos_ptr = pos.GetPtr<void>();
  std::vector<uint64_t> pos_cpu({0, 1});
  Memcpy(pos_ptr, pos_cpu.data(), pos_cpu.size() * sizeof(uint64_t), MEMCPY_HOST_TO_DEVICE);
  void* mask_ptr = mask.GetPtr<void>();
  std::vector<uint64_t> mask_cpu({1, 1});
  Memcpy(mask_ptr, mask_cpu.data(), mask_cpu.size() * sizeof(uint64_t), MEMCPY_HOST_TO_DEVICE);
  void* input_len_ptr = input_len.GetPtr<void>();
  std::vector<uint64_t> input_len_cpu({0, 2});
  Memcpy(input_len_ptr, input_len_cpu.data(), input_len_cpu.size() * sizeof(uint64_t), MEMCPY_HOST_TO_DEVICE);
  Memset(prefix_offsets.GetPtr<void>(), 0, 2 * sizeof(uint64_t));
  flag_tensor.GetPtr<bool>()[0] = true;  // use_cache
  Tensor output_tensor;
  CreateHalfDataTypeTensor(output_tensor, input_shape, GetDataType<half>());
  std::vector<Tensor> output_tensors = {output_tensor};

  int block_size = runtime_config.attn_backend_config.block_size;
  std::vector<int> h_block_offsets = {0, 1};
  Tensor block_offsets;
  CreateHalfDataTypeTensor(block_offsets, {h_block_offsets.size()}, GetDataType<int>(), sizeof(int));
  Memcpy(block_offsets.GetPtr<void>(), h_block_offsets.data(), h_block_offsets.size() * sizeof(int),
         MEMCPY_HOST_TO_DEVICE);
  // 为 kv_list 分配内存并初始化
  Tensor kv_list;
  CreateHalfDataTypeTensor(kv_list, {static_cast<uint64_t>(h_block_offsets.back() * 20)}, GetDataType<uint64_t>());
  std::vector<void*> h_kv_list_ptrs(h_block_offsets.back() * 2);
  for (size_t i = 0; i < h_kv_list_ptrs.size(); i++) {
    Malloc(&h_kv_list_ptrs[i], block_size);
  }
  Memcpy(kv_list.GetPtr<void>(), h_kv_list_ptrs.data(), h_kv_list_ptrs.size() * sizeof(void*), MEMCPY_HOST_TO_DEVICE);

  // For blocke_prefill.
  Tensor layer_kv_cache_ptr_tensor;
  layer_kv_cache_ptr_tensor = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<uint64_t>(1 + 2)});
  int64_t* kv_cache_block_num = layer_kv_cache_ptr_tensor.GetPtr<int64_t>();
  *kv_cache_block_num = static_cast<uint64_t>(1);
  void** layer_kv_cache_ptr = layer_kv_cache_ptr_tensor.GetPtr<void*>() + 1;
  layer_kv_cache_ptr[0] = h_kv_list_ptrs[0];
  layer_kv_cache_ptr[1] = h_kv_list_ptrs[1];

  std::vector<int32_t> multi_token_request_block_table_host = {0};
  Tensor multi_token_request_block_table;
  multi_token_request_block_table =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<uint64_t>(1), static_cast<uint64_t>(1)});
  Memcpy(multi_token_request_block_table.GetPtr<void>(), multi_token_request_block_table_host.data(),
         multi_token_request_block_table_host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);

  Tensor empty_q_norm_weight;
  Tensor empty_k_norm_weight;
  FlashAttentionLayer::CudaForwardParams flash_params;
  flash_params.qkv = &qkv;
  flash_params.token_offset = &input_len;
  flash_params.kv_list = &kv_list;
  flash_params.prefix_offset = &prefix_offsets;
  flash_params.kv_cache_offset = &block_offsets;
  flash_params.rotary_embedding_pos = &pos;
  flash_params.rotary_embedding_mask = &mask;
  flash_params.src_flexible_rotary_embedding_pos = &flexible_rotary_embedding_pos;
  flash_params.flexible_rotary_embedding_mask = &flexible_rotary_embedding_mask;
  flash_params.dst_flexible_kv_cache = &dst_flexible_kv_cache_tensor;
  flash_params.src_flexible_kv_cache = &src_flexible_kv_cache_tensor;
  flash_params.dst_flexible_token_idx = &dst_flexible_token_idx_tensor;
  flash_params.src_flexible_token_idx = &src_flexible_token_idx_tensor;
  flash_params.flexible_offset_uint64 = &prefix_offsets;
  // Scalars formerly encoded in forward_shape.shape[2/6/7/8/12]:
  flash_params.layer_block_num = 1;        // shape[2]
  flash_params.decode_token_num = 0;       // shape[12] (pure-prefill batch)
  flash_params.max_forwarding_tokens = 2;  // shape[6]
  flash_params.batch_size = 1;             // shape[7]
  flash_params.max_tokens = 2;             // shape[8]
  flash_params.query_layernorm_weight = &empty_q_norm_weight;
  flash_params.key_layernorm_weight = &empty_k_norm_weight;
  flash_params.use_cache = flag_tensor.GetPtr<bool>()[0];
  flash_params.kv_cache_base_ptr = &layer_kv_cache_ptr_tensor;
  flash_params.block_table = &multi_token_request_block_table;
  flash_params.input_without_prefix_offset = &input_len;
  EXPECT_TRUE(flash_attention_layer.Forward(flash_params, &output_tensors[0]).OK());
  PagedAttentionLayer attention_layer;
  EXPECT_TRUE(attention_layer
                  .Init({quant_mode,
                         static_cast<float>(0),
                         static_cast<bool>(false),
                         static_cast<int>(1),
                         static_cast<int>(2),
                         static_cast<int>(2048),
                         static_cast<int>(head_num),
                         kv_head_num,
                         static_cast<uint32_t>(size_per_head),
                         stride_size,
                         static_cast<size_t>(1),
                         TYPE_FP16,
                         k_scale,
                         v_scale,
                         static_cast<uint32_t>(rotary_embedding),
                         rope_theta,
                         static_cast<uint32_t>(0),
                         static_cast<uint32_t>(0),
                         static_cast<uint32_t>(0),
                         static_cast<uint32_t>(0),
                         static_cast<uint32_t>(0),
                         is_neox,
                         PositionEncoding::ROPE,
                         std::any(cos_sin_cache_tensor.GetPtr<void>()),
                         rope_scaling_factor,
                         max_batch_size,
                         attn_temperature_tuning,
                         attn_scale,
                         floor_scale,
                         false,
                         nullptr,
                         enable_qk_pre_norm_before_rotary_pos},
                        runtime_config, context_, 0)
                  .OK());
#endif
}

#ifdef ENABLE_CUDA
namespace {

// ---------------------------------------------------------------------------
// Shared fixture for the paged (blocked KV) branches of AttenVarlen() and
// InvokePagedAttention() in kernels/nvidia/attention_kernel_wrapper.cpp: the hpc-ops prefill /
// decode calls and, below them, the paged-FA3 fallback. All of them are reachable only with
// enable_blocked_multi_token_forwarding_kv, so the tests share one single-sequence paged cache and
// run a prefill followed by a decode over it. These are coverage + smoke tests: they assert the
// call completes and the output keeps its shape, they do NOT check numerical correctness.
// ---------------------------------------------------------------------------

// hpc-ops supported geometry: head_size 128, GQA group (head_num / kv_head_num) of 4.
constexpr int kPagedHeadNum = 32;
constexpr int kPagedKvHeadNum = 8;
constexpr int kPagedHeadSize = 128;
constexpr int kPagedRotaryDim = 128;
constexpr int kPagedMaxPositionEmbeddings = 2048;
constexpr int kPagedQkvCols = (kPagedHeadNum + kPagedKvHeadNum * 2) * kPagedHeadSize;  // fused QKV row stride
constexpr int kPagedOutCols = kPagedHeadNum * kPagedHeadSize;                          // attention output width
constexpr size_t kPagedKvBlockBytes = 1 << 20;    // 1 MiB per K/V block, >> what the kernels touch
constexpr size_t kPagedWorkspaceBytes = 1 << 20;  // covers the fp8 Q workspace the FA3 path quantizes into

// hpc-ops kernels are Hopper (sm90a) only; Blackwell (sm100/sm120) has no kernel image for them,
// the same arch boundary IsFa3ArchSupported() applies to the FA3 kernels.
bool IsHopper() {
  const int sm = GetCurrentDeviceSmVersion();
  return sm >= 90 && sm < 100;
}

Tensor ZeroDeviceTensor(const std::vector<size_t>& shape, DataType dtype) {
  Tensor tensor(MemoryLocation::LOCATION_DEVICE, dtype, shape);
  Memset(tensor.GetPtr<void>(), 0, tensor.GetTotalBytes());
  return tensor;
}

template <typename T>
Tensor UploadDeviceTensor(const std::vector<T>& host) {
  Tensor tensor(MemoryLocation::LOCATION_DEVICE, GetDataType<T>(), {host.size()});
  Memcpy(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(T), MEMCPY_HOST_TO_DEVICE);
  return tensor;
}

// Restores the global AttnBackendConfig on scope exit. IsUsingHpcAttention() and the FA dispatch
// read the Environment singleton rather than the RuntimeConfig handed to Init(), so a test that
// rewrites it must not leak the change into its siblings.
class ScopedAttnBackendConfig {
 public:
  explicit ScopedAttnBackendConfig(const AttnBackendConfig& config) {
    Singleton<Environment>::GetInstance()->GetAttnBackendConfig(original_);
    Singleton<Environment>::GetInstance()->SetAttnBackendConfig(config);
  }
  ~ScopedAttnBackendConfig() { Singleton<Environment>::GetInstance()->SetAttnBackendConfig(original_); }

  ScopedAttnBackendConfig(const ScopedAttnBackendConfig&) = delete;
  ScopedAttnBackendConfig& operator=(const ScopedAttnBackendConfig&) = delete;

 private:
  AttnBackendConfig original_;
};

// One K block + one V block, aliased by the cache-copy write path (kv_list) and the kernel read
// path (layer_kv_cache_ptr), plus a {batch=1, max_blocks_per_seq=1} block table pointing at them.
class PagedKvCache {
 public:
  PagedKvCache() {
    Malloc(&k_block_, kPagedKvBlockBytes);
    Malloc(&v_block_, kPagedKvBlockBytes);
    Memset(k_block_, 0, kPagedKvBlockBytes);
    Memset(v_block_, 0, kPagedKvBlockBytes);

    // kv_list: [k_block, v_block] (layer_index=0, layer_block_num=1 -> k_list=[0], v_list=[1]).
    const std::vector<void*> host_ptrs = {k_block_, v_block_};
    kv_list = ZeroDeviceTensor({2}, GetDataType<uint64_t>());
    Memcpy(kv_list.GetPtr<void>(), host_ptrs.data(), host_ptrs.size() * sizeof(void*), MEMCPY_HOST_TO_DEVICE);

    // layer_kv_cache_ptr: [0]=block_num, [1]=k_cache(layer0), [2]=v_cache(layer0).
    layer_kv_cache_ptr = Tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {3});
    *layer_kv_cache_ptr.GetPtr<int64_t>() = 1;  // kv_cache_block_num
    void** cache_ptrs = layer_kv_cache_ptr.GetPtr<void*>() + 1;
    cache_ptrs[0] = k_block_;
    cache_ptrs[1] = v_block_;

    block_table = ZeroDeviceTensor({1, 1}, TYPE_INT32);  // the only sequence maps to block 0
  }

  ~PagedKvCache() {
    Free(k_block_);
    Free(v_block_);
  }

  PagedKvCache(const PagedKvCache&) = delete;
  PagedKvCache& operator=(const PagedKvCache&) = delete;

  Tensor kv_list;
  Tensor layer_kv_cache_ptr;
  Tensor block_table;

 private:
  void* k_block_ = nullptr;
  void* v_block_ = nullptr;
};

// Init parameter list, mirroring the PagedAttention creation ordering in
// csrc/modules/basic/paged_attention.cpp. layer_index=0 / layer_num=1 keeps the k_list and
// layer_kv_cache_ptr indexing at offset 0, matching PagedKvCache above.
std::vector<std::any> MakePagedInitParams(DataType kv_cache_dtype, bool is_multi_token_forward,
                                          const Tensor& cos_sin_cache_tensor, const Tensor& mrope_section) {
  return std::vector<std::any>{QUANT_NONE,
                               static_cast<float>(0),     // layernorm_eps
                               static_cast<bool>(false),  // use_qk_norm
                               static_cast<int>(0),       // layer_index
                               static_cast<int>(1),       // layer_num
                               static_cast<int>(kPagedMaxPositionEmbeddings),
                               kPagedHeadNum,
                               kPagedKvHeadNum,
                               static_cast<uint32_t>(kPagedHeadSize),
                               kPagedQkvCols,           // stride_size
                               static_cast<size_t>(1),  // tensor_para_size
                               kv_cache_dtype,
                               1.0f,  // k_scale: the hpc fp8 kernels take a per-tensor dequant scale
                               1.0f,  // v_scale
                               static_cast<uint32_t>(kPagedRotaryDim),
                               10000.0f,                  // rope_theta
                               static_cast<uint32_t>(0),  // qk_rope_head_dim
                               static_cast<uint32_t>(0),  // qk_nope_head_dim
                               static_cast<uint32_t>(0),  // q_lora_rank
                               static_cast<uint32_t>(0),  // kv_lora_rank
                               static_cast<uint32_t>(0),  // v_head_dim
                               true,                      // is_neox
                               PositionEncoding::ROPE,
                               std::any(cos_sin_cache_tensor.GetPtr<void>()),
                               RoPEScalingFactor(),
                               1,                       // max_batch_size
                               static_cast<size_t>(0),  // attn_temperature_tuning
                               static_cast<float>(0),   // attn_scale
                               static_cast<size_t>(0),  // floor_scale
                               is_multi_token_forward,
                               mrope_section,
                               false};  // enable_qk_pre_norm_before_rotary_pos
}

// Prefill (FlashAttentionLayer) then decode (PagedAttentionLayer) over `cache`, on the config the
// caller has already installed in the Environment. `kv_cache_dtype` selects the AttenVarlen /
// InvokePagedAttention template instantiation and with it which paged branch runs; a throw from
// either kernel propagates to the caller. `allow_paged_fa3` is the per-call FA3 paged opt-in and
// only matters once hpc-ops is off, since the hpc branches return before the FA dispatch.
void RunPagedPrefillAndDecode(DataType kv_cache_dtype, const RuntimeConfig& runtime_config,
                              std::shared_ptr<Context> context, PagedKvCache& cache, bool allow_paged_fa3 = false) {
  Tensor cos_sin_cache_tensor(MemoryLocation::LOCATION_DEVICE, GetDataType<half>(),
                              {kPagedRotaryDim, kPagedMaxPositionEmbeddings});
  Tensor empty_mrope_section;
  Tensor empty_q_norm_weight;
  Tensor empty_k_norm_weight;
  // The FA3 paged fp8 path compacts Q into the layer workspace; the hpc paths ignore it.
  auto workspace =
      std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{kPagedWorkspaceBytes});

  // ============================ Prefill (AttenVarlen paged branches) ============================
  {
    const int batch = 1;
    const int total_tokens = 2;

    FlashAttentionLayer flash_attention_layer;
    ASSERT_TRUE(flash_attention_layer
                    .Init(MakePagedInitParams(kv_cache_dtype, /*is_multi_token_forward=*/true, cos_sin_cache_tensor,
                                              empty_mrope_section),
                          runtime_config, context, 0)
                    .OK());
    flash_attention_layer.SetWorkspaceBuffer(workspace);

    Tensor qkv = ZeroDeviceTensor({static_cast<size_t>(total_tokens), kPagedQkvCols}, TYPE_BF16);
    Tensor output_tensor = ZeroDeviceTensor({static_cast<size_t>(total_tokens), kPagedOutCols}, TYPE_BF16);

    // seqlen / cumulative offsets (uint64, read as int64): {0, total_tokens}.
    Tensor input_len = UploadDeviceTensor<uint64_t>({0, static_cast<uint64_t>(total_tokens)});
    // CacheCopyFlashAttnLayout reads prefix offsets as size_t, matching production's uint64 tensor.
    Tensor prefix_offsets = ZeroDeviceTensor({static_cast<size_t>(batch + 1)}, GetDataType<uint64_t>());
    Tensor pos = UploadDeviceTensor<uint64_t>({0, 1});
    Tensor mask = UploadDeviceTensor<uint64_t>({1, 1});
    Tensor kv_cache_offset = UploadDeviceTensor<int32_t>({0, 1});  // kv_cache_offset (int) per seq
    Tensor empty_flex = ZeroDeviceTensor({0}, TYPE_INT32);

    FlashAttentionLayer::CudaForwardParams flash_params;
    flash_params.qkv = &qkv;
    flash_params.token_offset = &input_len;
    flash_params.kv_list = &cache.kv_list;
    flash_params.prefix_offset = &prefix_offsets;
    flash_params.kv_cache_offset = &kv_cache_offset;
    flash_params.rotary_embedding_pos = &pos;
    flash_params.rotary_embedding_mask = &mask;
    flash_params.src_flexible_rotary_embedding_pos = &empty_flex;
    flash_params.flexible_rotary_embedding_mask = &empty_flex;
    flash_params.dst_flexible_kv_cache = &empty_flex;
    flash_params.src_flexible_kv_cache = &empty_flex;
    flash_params.dst_flexible_token_idx = &empty_flex;
    flash_params.src_flexible_token_idx = &empty_flex;
    flash_params.flexible_offset_uint64 = &prefix_offsets;
    flash_params.layer_block_num = 1;
    flash_params.decode_token_num = 0;
    flash_params.max_forwarding_tokens = total_tokens;
    flash_params.batch_size = batch;
    flash_params.max_tokens = total_tokens;
    flash_params.query_layernorm_weight = &empty_q_norm_weight;
    flash_params.key_layernorm_weight = &empty_k_norm_weight;
    flash_params.use_cache = true;
    flash_params.kv_cache_base_ptr = &cache.layer_kv_cache_ptr;
    flash_params.block_table = &cache.block_table;
    flash_params.input_without_prefix_offset = &input_len;
    flash_params.allow_paged_fa3 = allow_paged_fa3;

    EXPECT_TRUE(flash_attention_layer.Forward(flash_params, &output_tensor).OK());
    // Check the async prefill before its inputs are destroyed (cudaFree can report kernel errors).
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    CUDA_CHECK(cudaGetLastError());
    EXPECT_EQ(output_tensor.shape[0], static_cast<size_t>(total_tokens));
    EXPECT_EQ(output_tensor.shape[1], static_cast<size_t>(kPagedOutCols));
  }

  // ============================ Decode (InvokePagedAttention paged branches) ====================
  {
    const int batch = 1;
    const int q_seq_len = 1;  // hpc-ops decode requires q_seq_len <= 4
    const int total_tokens = batch * q_seq_len;
    const int context_len = 2;

    PagedAttentionLayer paged_attention_layer;
    ASSERT_TRUE(paged_attention_layer
                    .Init(MakePagedInitParams(kv_cache_dtype, /*is_multi_token_forward=*/false, cos_sin_cache_tensor,
                                              empty_mrope_section),
                          runtime_config, context, 0)
                    .OK());
    paged_attention_layer.SetWorkspaceBuffer(workspace);

    Tensor query = ZeroDeviceTensor({static_cast<size_t>(total_tokens), kPagedQkvCols}, TYPE_BF16);
    Tensor paged_output = ZeroDeviceTensor({static_cast<size_t>(total_tokens), kPagedOutCols}, TYPE_BF16);
    Tensor context_lens = UploadDeviceTensor<int32_t>({context_len});
    Tensor cache_offset = UploadDeviceTensor<int32_t>({0, 1});  // per seq (+1 slack)
    Tensor pos = UploadDeviceTensor<uint64_t>({static_cast<uint64_t>(context_len)});
    Tensor mask = UploadDeviceTensor<uint64_t>({1});
    // workspace / qkv_workspace: unused by the paged branches, but the wrapper still receives them.
    Tensor scratch = ZeroDeviceTensor({kPagedWorkspaceBytes}, TYPE_UINT8);
    Tensor qkv_workspace = ZeroDeviceTensor({kPagedWorkspaceBytes}, TYPE_UINT8);

    // forward_shape carries scalars in its .shape vector (see forwarding_context.cpp):
    // [3]=batch, [4]=max_tokens, [5]=layer_block_num, [12]=total_decode_tokens.
    Tensor forward_shape(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1});
    forward_shape.shape = {
        0, 0, 0, static_cast<size_t>(batch),       static_cast<size_t>(context_len), static_cast<size_t>(1), 0, 0, 0,
        0, 0, 0, static_cast<size_t>(total_tokens)};

    PagedAttentionInputs inputs;
    inputs.query = &query;
    inputs.context_lens = &context_lens;
    inputs.kv_list = &cache.kv_list;
    inputs.cache_offset = &cache_offset;
    inputs.rotary_embedding_pos = &pos;
    inputs.rotary_embedding_mask = &mask;
    inputs.workspace = &scratch;
    inputs.forward_shape = &forward_shape;
    inputs.qkv_workspace = &qkv_workspace;
    inputs.query_layernorm_weight = &empty_q_norm_weight;
    inputs.key_layernorm_weight = &empty_k_norm_weight;
    inputs.layer_kv_cache_ptr = &cache.layer_kv_cache_ptr;
    inputs.block_table = &cache.block_table;
    inputs.allow_paged_fa3 = allow_paged_fa3;

    std::vector<Tensor> paged_outputs = {paged_output};
    EXPECT_TRUE(paged_attention_layer.Forward(inputs, paged_outputs).OK());
    StreamSynchronize(context->device->GetPrimaryComputeStream());
    CUDA_CHECK(cudaGetLastError());
    EXPECT_EQ(paged_outputs[0].shape[0], static_cast<size_t>(total_tokens));
    EXPECT_EQ(paged_outputs[0].shape[1], static_cast<size_t>(kPagedOutCols));
  }
}

// Base config for the paged tests. `use_hpc_attention` is the RESOLVED flag — the one
// IsUsingHpcAttention() reads — not flash_attn_impl_choice, which on its own no longer selects
// hpc-ops since `auto` can resolve to it too (see ResolveUseHpcAttention).
AttnBackendConfig MakePagedAttnBackendConfig(DataType kv_cache_dtype, size_t block_token_num, bool use_hpc_attention) {
  AttnBackendConfig config;
  Singleton<Environment>::GetInstance()->GetAttnBackendConfig(config);
  config.flash_attn_impl_choice =
      use_hpc_attention ? AttnBackendConfig::FlashAttnImplChoice::HPC : AttnBackendConfig::FlashAttnImplChoice::AUTO;
  config.use_hpc_attention = use_hpc_attention;
  config.enable_blocked_multi_token_forwarding_kv = true;  // precondition for every paged branch
  config.use_flashinfer_for_decode = false;
  config.kv_cache_dtype = kv_cache_dtype;
  config.block_token_num = block_token_num;
  config.block_size = kPagedKvBlockBytes;
  return config;
}

}  // namespace
#endif  // ENABLE_CUDA

// hpc-ops paged prefill and decode on a bf16 KV cache: the HpcPagedPrefillAttention /
// HpcPagedDecodeAttention branches of AttenVarlen() and InvokePagedAttention().
TEST_F(LayerTest, HpcPagedAttentionLayerTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#else
  if (!IsHopper()) {
    GTEST_SKIP() << "hpc-ops attention is compiled for SM90 (Hopper) only.";
  }
  // block_size in {32, 64}; bf16 accepts either, so cover 32 here and 64 in the fp8 test below.
  const AttnBackendConfig hpc_cfg =
      MakePagedAttnBackendConfig(TYPE_BF16, /*block_token_num=*/32, /*use_hpc_attention=*/true);
  ScopedAttnBackendConfig scoped_cfg(hpc_cfg);

  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.attn_backend_config = hpc_cfg;

  PagedKvCache cache;
  RunPagedPrefillAndDecode(TYPE_BF16, runtime_config, context_, cache);
#endif
}

// Same two paths on an fp8_e4m3 KV cache. Q is not cached, so these branches first quantize it
// per token per head (QuantizeQToFp8PerTokenPerHead) and hand the kernels a separate fp32 scale —
// prefill scattered to [batch, num_heads, max_seq_q_pad], decode packed [total_tokens, num_heads].
// Both paged block sizes the kernels are instantiated for are exercised: the numbers are checked
// against a CPU reference in LLM_kernels' hpc_attention_test.cu, what is covered here is the
// wrapper's own per-block-size plumbing (cache strides, the scale scatter).
TEST_F(LayerTest, HpcPagedAttentionFp8KvCacheTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#else
  if (!IsHopper()) {
    GTEST_SKIP() << "hpc-ops attention is compiled for SM90 (Hopper) only.";
  }
  for (size_t block_token_num : {32, 64}) {
    SCOPED_TRACE(::testing::Message() << "block_token_num=" << block_token_num);
    const AttnBackendConfig hpc_cfg =
        MakePagedAttnBackendConfig(TYPE_FP8_E4M3, block_token_num, /*use_hpc_attention=*/true);
    ScopedAttnBackendConfig scoped_cfg(hpc_cfg);

    runtime_config.inter_data_type = TYPE_BF16;
    runtime_config.attn_backend_config = hpc_cfg;

    PagedKvCache cache;
    RunPagedPrefillAndDecode(TYPE_FP8_E4M3, runtime_config, context_, cache);
  }
#endif
}

// hpc-ops has fp8_e4m3 kernels only. An fp8_e5m2 KV cache must be rejected where the branch is
// taken rather than silently reinterpreting the cache bytes as e4m3.
TEST_F(LayerTest, HpcPagedAttentionRejectsFp8E5M2Test) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#else
  if (!IsHopper()) {
    GTEST_SKIP() << "hpc-ops attention is compiled for SM90 (Hopper) only.";
  }
  const AttnBackendConfig hpc_cfg =
      MakePagedAttnBackendConfig(TYPE_FP8_E5M2, /*block_token_num=*/64, /*use_hpc_attention=*/true);
  ScopedAttnBackendConfig scoped_cfg(hpc_cfg);

  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.attn_backend_config = hpc_cfg;

  PagedKvCache cache;
  try {
    RunPagedPrefillAndDecode(TYPE_FP8_E5M2, runtime_config, context_, cache);
    FAIL() << "hpc-ops attention must reject an fp8_e5m2 KV cache";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("fp8_e5m2"), std::string::npos) << e.what();
  }
  cudaGetLastError();  // drain any async error latched before the throw
#endif
}

// With hpc-ops off, an fp8_e4m3 KV cache and allow_paged_fa3 take the paged FlashAttention-3 route
// instead: PreparePagedFp8Q() compacts the strided Q view of the fused QKV buffer into the layer
// workspace as e4m3, and the dispatch then hands FA3 the block_table (CanAutoSelectFA3). Before
// this MR the same config threw "FlashAttention not support fp8 kv cache".
TEST_F(LayerTest, PagedFa3Fp8KvCacheTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#else
  if (!FlashAttentionBackend::IsFa3ArchSupported(GetCurrentDeviceSmVersion())) {
    GTEST_SKIP() << "paged FA3 needs an FA3-capable arch (Hopper).";
  }
  if (!IsUsingFA3()) {
    GTEST_SKIP() << "FA3 is not loaded in this environment.";
  }
  const AttnBackendConfig fa3_cfg =
      MakePagedAttnBackendConfig(TYPE_FP8_E4M3, /*block_token_num=*/64, /*use_hpc_attention=*/false);
  ScopedAttnBackendConfig scoped_cfg(fa3_cfg);

  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.attn_backend_config = fa3_cfg;

  PagedKvCache cache;
  RunPagedPrefillAndDecode(TYPE_FP8_E4M3, runtime_config, context_, cache, /*allow_paged_fa3=*/true);
#endif
}

TEST_F(LayerTest, FlashInferResourceManagerTest) {
#ifdef ENABLE_CUDA
  constexpr int kDeviceRank0 = 0;
  size_t num_heads = 32;
  size_t num_kv_heads = 4;
  size_t head_dim = 128;

  // Test 1: Get pinned host workspace for rank 0 (first time initialization)
  void* pinned_workspace_rank0 =
      FlashInferResourceManager::GetPinnedHostWorkspace(num_heads, num_kv_heads, head_dim, kDeviceRank0);
  EXPECT_NE(pinned_workspace_rank0, nullptr);
  KLLM_LOG_INFO << "Test 1 passed: Pinned host workspace initialized for rank 0";

  // Test 2: Get pinned host workspace again for rank 0 (should return same pointer)
  void* pinned_workspace_rank0_again =
      FlashInferResourceManager::GetPinnedHostWorkspace(num_heads, num_kv_heads, head_dim, kDeviceRank0);
  EXPECT_EQ(pinned_workspace_rank0, pinned_workspace_rank0_again);
  KLLM_LOG_INFO << "Test 2 passed: Pinned host workspace reused for rank 0";

  // Test 3: Get device workspace for rank 0
  std::shared_ptr<Tensor>& device_workspace_rank0 =
      FlashInferResourceManager::GetDeviceWorkspace(num_heads, num_kv_heads, head_dim, kDeviceRank0);
  EXPECT_NE(device_workspace_rank0, nullptr);
  EXPECT_GT(device_workspace_rank0->GetTotalBytes(), 0);
  EXPECT_EQ(device_workspace_rank0->location, MemoryLocation::LOCATION_DEVICE);
  EXPECT_EQ(device_workspace_rank0->dtype, DataType::TYPE_INT8);
  KLLM_LOG_INFO << "Test 3 passed: Device workspace initialized for rank 0, size: "
                << device_workspace_rank0->GetTotalBytes() << " bytes";

  // Test 4: Get device workspace again for rank 0 (should return same reference)
  std::shared_ptr<Tensor>& device_workspace_rank0_again =
      FlashInferResourceManager::GetDeviceWorkspace(num_heads, num_kv_heads, head_dim, kDeviceRank0);
  EXPECT_EQ(device_workspace_rank0.get(), device_workspace_rank0_again.get());
  KLLM_LOG_INFO << "Test 4 passed: Device workspace reused for rank 0";

  // Test 5: Get prefill helper before initialization (should return nullptr)
  std::shared_ptr<void> helper_before_init = FlashInferResourceManager::GetPrefillHelper(kDeviceRank0);
  EXPECT_EQ(helper_before_init, nullptr);
  KLLM_LOG_INFO << "Test 5 passed: GetPrefillHelper returns nullptr before initialization";

  // Test 6: Set prefill helper for rank 0
  auto mock_helper_rank0 = std::make_shared<int>(42);  // Mock helper object
  FlashInferResourceManager::SetPrefillHelper(kDeviceRank0, mock_helper_rank0);
  KLLM_LOG_INFO << "Test 6 passed: Prefill helper set for rank 0";

  // Test 7: Get prefill helper after initialization
  std::shared_ptr<void> helper_rank0_after = FlashInferResourceManager::GetPrefillHelper(kDeviceRank0);
  EXPECT_NE(helper_rank0_after, nullptr);
  EXPECT_EQ(helper_rank0_after, mock_helper_rank0);
  KLLM_LOG_INFO << "Test 7 passed: GetPrefillHelper returns correct helper after initialization";
  KLLM_LOG_INFO << "All FlashInferResourceManager tests passed successfully! ";
  FlashInferResourceManager::FreeAllResources();
#else
  GTEST_SKIP() << "FlashInferResourceManager requires CUDA support";
#endif
}

#ifdef ENABLE_CUDA
namespace py = pybind11;

// ---------------------------------------------------------------------------
// SM120 FA4 (flash-attn-4) fallback dispatch tests.
//
// These cover the FA4 path the MR added to flash_attn_cpp_wrapper.cpp: on
// cc>=120 the AUTO varlen dispatch falls through to CallFA4Varlen(), which
// imports flash_attn.cute through the embedded python interpreter. The binary
// links tests/test.cpp so the interpreter is up before gtest runs; the tests
// still skip when FA4 cannot be imported (no flash-attn-4 in this python env).
// ---------------------------------------------------------------------------

static bool RunningOnSm120OrNewer() { return GetCurrentDeviceSmVersion() >= 120; }

static bool PythonFa4Importable() {
  try {
    py::module::import("flash_attn.cute");
    return true;
  } catch (const py::error_already_set&) {
    return false;
  }
}

// Dense-tensor params, mirroring the non-blocked branch of AttenVarlen()
// (attention_kernel_wrapper.cpp) before its InvokeMhaVarlenFwd() call.
static MhaVarlenFwdParams MakeFa4VarlenParams(const std::vector<int32_t>& cu, bool preallocate_out) {
  const int64_t total_q = cu.back();
  auto opts = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kBFloat16);
  const int64_t num_heads = 32;
  const int64_t head_size = 128;
  MhaVarlenFwdParams params;
  params.q = torch::randn({total_q, num_heads, head_size}, opts);
  params.k = torch::randn({total_q, num_heads, head_size}, opts);
  params.v = torch::randn({total_q, num_heads, head_size}, opts);
  at::Tensor cu_tensor = torch::tensor(cu, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, 0));
  params.seqlen_q = cu_tensor;
  params.seqlen_k = cu_tensor;
  if (preallocate_out) {
    params.out = torch::empty_like(params.q);
  }
  int64_t longest_seq = 0;
  for (size_t i = 0; i + 1 < cu.size(); ++i) {
    longest_seq = std::max(longest_seq, static_cast<int64_t>(cu[i + 1] - cu[i]));
  }
  params.max_seqlen_q = longest_seq;
  params.max_seqlen_k = longest_seq;
  params.softmax_scale = 1.0 / std::sqrt(static_cast<double>(head_size));
  params.is_causal = true;
  params.window_size_left = -1;
  params.window_size_right = -1;
  params.softcap = 0.0f;
  return params;
}

// AUTO dispatch on a single sequence: exercises the non-split branch of CallFA4Varlen,
// with and without a caller pre-allocated output buffer.
TEST_F(LayerTest, Fa4VarlenSingleSeqDispatchTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!RunningOnSm120OrNewer()) {
    GTEST_SKIP() << "FA4 fallback is only reachable on cc>=120";
  }
  if (!PythonFa4Importable()) {
    GTEST_SKIP() << "flash-attn-4 not importable in this python env";
  }
  MhaVarlenFwdParams params = MakeFa4VarlenParams({0, 4}, /*preallocate_out=*/true);
  std::vector<at::Tensor> result = InvokeMhaVarlenFwd(params);
  ASSERT_EQ(result.size(), 4u);
  EXPECT_TRUE(result[0].is_cuda());
  EXPECT_EQ(result[0].size(0), 4);

  MhaVarlenFwdParams params2 = MakeFa4VarlenParams({0, 4}, /*preallocate_out=*/false);
  std::vector<at::Tensor> result2 = InvokeMhaVarlenFwd(params2);
  ASSERT_EQ(result2.size(), 4u);
  EXPECT_EQ(result2[0].size(0), 4);
#  endif
}

// AUTO dispatch on batch=3 with lens {2,0,3}: batch>1 enters the per-sequence split
// loop (host D2H of the offset tensors + per-seq rebase), and the empty middle
// sequence covers the q_len==0 skip. Both the torch::cat and pre-allocated-out
// write-back variants are exercised.
TEST_F(LayerTest, Fa4VarlenSplitBatchMultiSeqTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!RunningOnSm120OrNewer()) {
    GTEST_SKIP() << "FA4 fallback is only reachable on cc>=120";
  }
  if (!PythonFa4Importable()) {
    GTEST_SKIP() << "flash-attn-4 not importable in this python env";
  }
  for (bool preallocate_out : {false, true}) {
    MhaVarlenFwdParams params = MakeFa4VarlenParams({0, 2, 2, 5}, preallocate_out);
    std::vector<at::Tensor> result = InvokeMhaVarlenFwd(params);
    ASSERT_EQ(result.size(), 4u);
    EXPECT_EQ(result[0].size(0), 5);
  }
#  endif
}

// A batch whose sequences all have q_len == 0 carries no query tokens at all, so the split path
// has nothing to concatenate. It must say so rather than surfacing torch::cat's "expected a
// non-empty list of Tensors".
TEST_F(LayerTest, Fa4RejectsEmptyVarlenBatchTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!RunningOnSm120OrNewer()) {
    GTEST_SKIP() << "FA4 fallback is only reachable on cc>=120";
  }
  if (!PythonFa4Importable()) {
    GTEST_SKIP() << "flash-attn-4 not importable in this python env";
  }
  MhaVarlenFwdParams params = MakeFa4VarlenParams({0, 0, 0}, /*preallocate_out=*/false);
  try {
    InvokeMhaVarlenFwd(params);
    FAIL() << "an all-empty varlen batch must not reach torch::cat";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("no query tokens"), std::string::npos) << e.what();
  }
#  endif
}

// Blocked (paged-cache) prefill cannot be served by FA4 on SM120 — the params carry a
// block_table that nothing downstream consumes, so the call must be rejected loudly
// instead of returning a plausible-looking wrong result.
TEST_F(LayerTest, Fa4RejectsBlockedVarlenTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!RunningOnSm120OrNewer()) {
    GTEST_SKIP() << "FA4 fallback is only reachable on cc>=120";
  }
  if (!PythonFa4Importable()) {
    GTEST_SKIP() << "flash-attn-4 not importable in this python env";
  }
  MhaVarlenFwdParams params = MakeFa4VarlenParams({0, 3}, /*preallocate_out=*/false);
  params.block_table = torch::zeros({1, 1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, 0));
  try {
    InvokeMhaVarlenFwd(params);
    FAIL() << "blocked varlen FA4 call must throw";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("paged-KV"), std::string::npos) << e.what();
  }
  cudaGetLastError();  // drain any async error latched before the throw
#  endif
}

// Decode through the paged K/V cache (enable_blocked_multi_token_forwarding_kv) reaches
// InvokeMhaFwdKvcCache, which must reject the call on SM120 (FA4 has no paged-KV support
// for this arch) with a clear error instead of returning wrong results.
TEST_F(LayerTest, Fa4RejectsPagedDecodeKvcacheTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!RunningOnSm120OrNewer()) {
    GTEST_SKIP() << "FA4 paged-KV rejection is only reachable on cc>=120";
  }
  if (!PythonFa4Importable()) {
    GTEST_SKIP() << "flash-attn-4 not importable in this python env";
  }

  runtime_config.attn_backend_config.enable_blocked_multi_token_forwarding_kv = true;
  runtime_config.attn_backend_config.use_flashinfer_for_decode = false;
  runtime_config.attn_backend_config.block_token_num = 32;
  runtime_config.attn_backend_config.block_size = 1 << 20;  // 1 MiB per K/V block
  runtime_config.inter_data_type = TYPE_BF16;

  const int head_num = 32;
  const int kv_head_num = 8;
  const int size_per_head = 128;
  const int rotary_embedding = 128;
  const int max_position_embeddings = 2048;
  const int max_batch_size = 1;
  const int stride_size = (head_num + kv_head_num * 2) * size_per_head;
  const int out_cols = head_num * size_per_head;
  const int context_len = 2;
  QuantMode quant_mode = QUANT_NONE;
  RoPEScalingFactor rope_scaling_factor;
  const float k_scale = 1.0f;
  const float v_scale = 1.0f;
  const float rope_theta = 10000.0f;
  const bool is_neox = true;
  const bool enable_qk_pre_norm_before_rotary_pos = false;

  Tensor cos_sin_cache_tensor;
  CreateHalfDataTypeTensor(cos_sin_cache_tensor, {(size_t)rotary_embedding, (size_t)max_position_embeddings},
                           GetDataType<half>());
  Tensor empty_mrope_section;
  Tensor empty_q_norm_weight;
  Tensor empty_k_norm_weight;

  PagedAttentionLayer paged_attention_layer;
  std::vector<std::any> init_params = {quant_mode,
                                       static_cast<float>(0),
                                       static_cast<bool>(false),
                                       static_cast<int>(0),  // layer_index
                                       static_cast<int>(1),  // layer_num
                                       static_cast<int>(max_position_embeddings),
                                       head_num,
                                       kv_head_num,
                                       static_cast<uint32_t>(size_per_head),
                                       stride_size,
                                       static_cast<size_t>(1),
                                       TYPE_BF16,  // kv_cache_dtype
                                       k_scale,
                                       v_scale,
                                       static_cast<uint32_t>(rotary_embedding),
                                       rope_theta,
                                       static_cast<uint32_t>(0),
                                       static_cast<uint32_t>(0),
                                       static_cast<uint32_t>(0),
                                       static_cast<uint32_t>(0),
                                       static_cast<uint32_t>(0),
                                       is_neox,
                                       PositionEncoding::ROPE,
                                       std::any(cos_sin_cache_tensor.GetPtr<void>()),
                                       rope_scaling_factor,
                                       max_batch_size,
                                       static_cast<size_t>(0),  // attn_temperature_tuning
                                       static_cast<float>(0),   // attn_scale
                                       static_cast<size_t>(0),  // floor_scale
                                       false,                   // is_multi_token_forward
                                       empty_mrope_section,
                                       enable_qk_pre_norm_before_rotary_pos};
  EXPECT_TRUE(paged_attention_layer.Init(init_params, runtime_config, context_, 0).OK());

  // KV blocks aliased by both kv_list (cache-copy write side) and layer_kv_cache_ptr (read side).
  void* k_block_ptr = nullptr;
  void* v_block_ptr = nullptr;
  Malloc(&k_block_ptr, static_cast<size_t>(1) << 20);
  Malloc(&v_block_ptr, static_cast<size_t>(1) << 20);
  Memset(k_block_ptr, 0, static_cast<size_t>(1) << 20);
  Memset(v_block_ptr, 0, static_cast<size_t>(1) << 20);
  Tensor kv_list;
  CreateHalfDataTypeTensor(kv_list, {2}, GetDataType<uint64_t>());
  std::vector<void*> h_kv_list_ptrs = {k_block_ptr, v_block_ptr};
  Memcpy(kv_list.GetPtr<void>(), h_kv_list_ptrs.data(), h_kv_list_ptrs.size() * sizeof(void*), MEMCPY_HOST_TO_DEVICE);
  Tensor layer_kv_cache_ptr_tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<uint64_t>(1 + 2)});
  *layer_kv_cache_ptr_tensor.GetPtr<int64_t>() = static_cast<int64_t>(1);
  void** layer_kv_cache_ptr = layer_kv_cache_ptr_tensor.GetPtr<void*>() + 1;
  layer_kv_cache_ptr[0] = k_block_ptr;
  layer_kv_cache_ptr[1] = v_block_ptr;
  Tensor block_table(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1, 1});
  std::vector<int32_t> block_table_host = {0};
  Memcpy(block_table.GetPtr<void>(), block_table_host.data(), block_table_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  Tensor query, paged_output;
  CreateHalfDataTypeTensor(query, {1, static_cast<size_t>(stride_size)}, TYPE_BF16);
  CreateHalfDataTypeTensor(paged_output, {1, static_cast<size_t>(out_cols)}, TYPE_BF16);
  Memset(query.GetPtr<void>(), 0, query.GetTotalBytes());

  Tensor context_lens;
  std::vector<int32_t> context_lens_host = {context_len};
  CreateHalfDataTypeTensor(context_lens, {1}, GetDataType<int>(), sizeof(int));
  Memcpy(context_lens.GetPtr<void>(), context_lens_host.data(), context_lens_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);
  Tensor cache_offset;
  std::vector<int> cache_offset_host = {0, 1};
  CreateHalfDataTypeTensor(cache_offset, {2}, GetDataType<int>(), sizeof(int));
  Memcpy(cache_offset.GetPtr<void>(), cache_offset_host.data(), cache_offset_host.size() * sizeof(int),
         MEMCPY_HOST_TO_DEVICE);
  Tensor pos, mask;
  CreateHalfDataTypeTensor(pos, {1}, GetDataType<uint64_t>());
  CreateHalfDataTypeTensor(mask, {1}, GetDataType<uint64_t>());
  std::vector<uint64_t> pos_cpu = {static_cast<uint64_t>(context_len)};
  Memcpy(pos.GetPtr<void>(), pos_cpu.data(), pos_cpu.size() * sizeof(uint64_t), MEMCPY_HOST_TO_DEVICE);
  std::vector<uint64_t> mask_cpu = {1};
  Memcpy(mask.GetPtr<void>(), mask_cpu.data(), mask_cpu.size() * sizeof(uint64_t), MEMCPY_HOST_TO_DEVICE);
  Tensor workspace, qkv_workspace;
  CreateHalfDataTypeTensor(workspace, {static_cast<size_t>(1 << 20)}, TYPE_UINT8, sizeof(uint8_t));
  CreateHalfDataTypeTensor(qkv_workspace, {static_cast<size_t>(1 << 20)}, TYPE_UINT8, sizeof(uint8_t));

  Tensor forward_shape(MemoryLocation::LOCATION_HOST, TYPE_INT32, {1});
  forward_shape.shape = {0,
                         0,
                         0,
                         1,  // batch
                         static_cast<size_t>(context_len),
                         static_cast<size_t>(1),  // layer_block_num
                         0,
                         0,
                         0,
                         0,
                         0,
                         0,
                         static_cast<size_t>(1)};  // decode tokens

  PagedAttentionInputs inputs;
  inputs.query = &query;
  inputs.context_lens = &context_lens;
  inputs.kv_list = &kv_list;
  inputs.cache_offset = &cache_offset;
  inputs.rotary_embedding_pos = &pos;
  inputs.rotary_embedding_mask = &mask;
  inputs.workspace = &workspace;
  inputs.forward_shape = &forward_shape;
  inputs.qkv_workspace = &qkv_workspace;
  inputs.query_layernorm_weight = &empty_q_norm_weight;
  inputs.key_layernorm_weight = &empty_k_norm_weight;
  inputs.layer_kv_cache_ptr = &layer_kv_cache_ptr_tensor;
  inputs.block_table = &block_table;

  std::vector<Tensor> paged_outputs = {paged_output};
  try {
    paged_attention_layer.Forward(inputs, paged_outputs);
    FAIL() << "paged decode on SM120 must throw (FA4 has no paged-KV support)";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("paged-KV"), std::string::npos) << e.what();
  }
  cudaGetLastError();  // drain any async error latched before the throw

  Free(k_block_ptr);
  Free(v_block_ptr);
#  endif
}

// Gate semantics of the MR's backend-selection helpers: IsUsingFA3() must be false on
// architectures that cannot execute FA3 (the arch check comes first), and
// IsMlaAttentionAvailable() must agree with whether a backend would actually serve MLA.
TEST_F(LayerTest, FaBackendSelectionGateTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  const int cc = GetCurrentDeviceSmVersion();
  if (!FlashAttentionBackend::IsFa3ArchSupported(cc)) {
    EXPECT_FALSE(IsUsingFA3()) << "IsUsingFA3 must be false when the arch cannot run FA3";
  }
  // IsMlaAttentionAvailable() semantics (flash_attn_cpp_wrapper.cpp):
  //   [90,100)         FA3-executable: availability tracks FA3 dispatch (pre-MR gate was IsUsingFA3)
  //   [80,90) U [100,120)  FA2/vLLM serve varlen on these cc, neither serves MLA
  //   >=120            FA4 fallback
  if (cc >= 120) {
    EXPECT_EQ(IsMlaAttentionAvailable(), PythonFa4Importable())
        << "cc>=120 MLA availability must track FA4 importability";
  } else if (cc >= 100) {
    EXPECT_FALSE(IsMlaAttentionAvailable()) << "MLA cannot be served by FA2/vLLM on cc in [100,120)";
  } else if (cc >= 90) {
    EXPECT_EQ(IsMlaAttentionAvailable(), IsUsingFA3())
        << "MLA availability on cc in [90,100) must track whether FA3 is dispatched";
  } else if (cc >= 80) {
    EXPECT_FALSE(IsMlaAttentionAvailable()) << "MLA cannot be served by FA2/vLLM on cc in [80,90)";
  }
#  endif
}

// PCP debugging (2026-09-28): reproduces, without any multi-rank/CP machinery or a 156GB real
// model, the question the Part D real-model investigation could not answer -- does splitting
// FlashDsv4AttentionLayer::Forward's two back-to-back kernel calls (InvokeFusedQNormRopeKVInsert
// then InvokeFlashSparseMlaWithKVCache) into ForwardWriteOnly + ForwardAttendOnly change the
// result, given byte-identical inputs and a fresh KV pool for each side? If yes, the bug is in the
// split mechanism itself (workspace/parameter handling), independent of anything CP-specific; if
// the two match, the bug must be in the CP-specific gather/scatter path instead (already extensively
// hand-verified correct in Part D, but not exhaustively).
TEST_F(LayerTest, FlashDsv4AttentionLayerSplitEquivalenceTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  // Small synthetic dims. num_heads < kMaxNumHeads(64) so both paths exercise the Q/output
  // expand-to-64 branch, matching the production shape (head_num_per_tp is typically < 64 under TP).
  // 64 == kMaxNumHeads: exercises the NON-expansion path (num_heads_ == kMaxNumHeads), which is what
  // cp2's head_num_per_tp = head_num/attn_tp_size = 64/(tp/cp) = 64 hits -- distinct from cp1's 32
  // (which takes the expand-to-64 branch). The earlier kNumHeads=4 run only covered the expansion
  // path, so a bug specific to the non-expansion branch would have been missed.
  constexpr int kNumHeads = 64;
  // head_size_k is hard-asserted to be 512 or 576 by the sparse-decode kernel
  // (flash_sparse_mla.cu:104) -- use the real DeepSeek-V4 dimensions from the fused kernel's own
  // doc comment (fused_deepseek_v4_qnorm_rope_kv_insert_kernel.h) rather than an arbitrary small size.
  constexpr int kQkRopeHeadDim = 64;
  constexpr int kQkNopeHeadDim = 448;
  constexpr int kHeadDim = kQkRopeHeadDim + kQkNopeHeadDim;  // 512
  constexpr int kBlockTokenNum = 64;                         // ctz(64)=6, one of the allowed page_bits {1,6,8}
  constexpr int kMaxPositionEmbeddings = 2048;
  constexpr int kTokenNum = 10;  // mirrors Part D's real-model short-prompt repro case
  constexpr int kMaxNumHeads = 64;
  constexpr uint32_t kCompressRatio = 0;  // mirrors the real bug repro: layer 0, SWA-only

  runtime_config.inter_data_type = TYPE_BF16;  // FlashDsv4AttentionLayer only dispatches BF16
  runtime_config.attn_backend_config.block_token_num = kBlockTokenNum;
  runtime_config.max_step_token_num = 128;
  runtime_config.max_batch_size = 4;

  // bf16 is float32's top 16 bits; build a couple of small, distinct, non-degenerate patterns by
  // hand instead of pulling in a full RNG.
  auto ToBf16 = [](float f) -> uint16_t {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
  };

  // cos_sin_cache: RotaryEmbeddingCuda::SetConfig computes and fills this itself from rope_theta/
  // rotary_dim; the caller only needs to allocate a big-enough, empty buffer.
  Tensor cos_sin_cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(kQkRopeHeadDim)});

  std::vector<std::any> params = {
      QuantMode::QUANT_NONE,
      1e-6f,                                  // layernorm_eps
      false,                                  // use_qk_norm
      0,                                      // layer_index
      1,                                      // layer_num_on_node
      kMaxPositionEmbeddings,                 // max_position_embeddings
      kNumHeads,                              // num_heads (head_num_per_tp)
      1,                                      // num_kv_heads (MQA: must be 1)
      static_cast<uint32_t>(kHeadDim),        // size_per_head
      kNumHeads * kHeadDim,                   // stride_size
      static_cast<size_t>(1),                 // tensor_para_size
      TYPE_FP8_DS_MLA,                        // kv_cache_dtype -- matches Part D's real repro
      1.0f,                                   // k_scale
      1.0f,                                   // v_scale
      static_cast<uint32_t>(kQkRopeHeadDim),  // rotary_embedding dim (overridden by use_deepseek_rope below)
      10000.0f,                               // rope_theta
      static_cast<uint32_t>(kQkRopeHeadDim),  // qk_rope_head_dim
      static_cast<uint32_t>(kQkNopeHeadDim),  // qk_nope_head_dim
      static_cast<uint32_t>(0),               // q_lora_rank (unused by this layer)
      static_cast<uint32_t>(0),               // kv_lora_rank (N/A for MQA)
      static_cast<uint32_t>(kHeadDim),        // v_head_dim
      false,                                  // is_neox
      PositionEncoding::ROPE,
      std::any(cos_sin_cache.GetPtr<void>()),
      RoPEScalingFactor{.use_deepseek_rope = true},     // matches non-compressed layers' rope config
      static_cast<int>(runtime_config.max_batch_size),  // max_batch_size
      static_cast<size_t>(0),                           // attn_temperature_tuning
      0.0f,                                             // attn_scale (unused: ROPE branch doesn't read this)
      static_cast<size_t>(0),                           // floor_scale
      true,                                             // is_multi_token
      Tensor(),                                         // mrope_section_ptr (unused, type not exercised)
      false,                                            // enable_qk_pre_norm_before_rotary_pos
      kCompressRatio,                                   // dsv4-specific, appended last
  };

  FlashDsv4AttentionLayer layer;
  ASSERT_TRUE(layer.Init(params, runtime_config, context_, 0).OK());
  auto workspace = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                            std::vector<size_t>{layer.GetWorkspaceSize()});
  layer.SetWorkspaceBuffer(workspace);

  // Q / KV inputs: a few distinct, non-degenerate bf16 values (not all-equal, not all-zero) so a
  // row-order or head-order bug would actually show up as a numeric difference.
  std::vector<uint16_t> q_host(kTokenNum * kNumHeads * kHeadDim);
  for (size_t i = 0; i < q_host.size(); ++i) {
    q_host[i] = ToBf16(0.01f * static_cast<float>((i % 97) - 48));
  }
  std::vector<uint16_t> kv_host(kTokenNum * kHeadDim);
  for (size_t i = 0; i < kv_host.size(); ++i) {
    kv_host[i] = ToBf16(0.02f * static_cast<float>((i % 61) - 30));
  }
  Tensor q(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
           {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor kv(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
            {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
  Memcpy(q.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(kv.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);

  // rotary positions: a fresh sequence, positions 0..kTokenNum-1.
  std::vector<int64_t> rotary_pos_host(kTokenNum);
  for (int i = 0; i < kTokenNum; ++i) rotary_pos_host[i] = i;
  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTokenNum)});
  Memcpy(rotary_pos.GetPtr<void>(), rotary_pos_host.data(), rotary_pos_host.size() * sizeof(int64_t),
         MEMCPY_HOST_TO_DEVICE);

  // raw_out_loc: token i -> physical slot i (all 10 tokens fit in the pool's first block).
  std::vector<int32_t> raw_out_loc_host(kTokenNum);
  for (int i = 0; i < kTokenNum; ++i) raw_out_loc_host[i] = i;
  Tensor raw_out_loc(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kTokenNum)});
  Memcpy(raw_out_loc.GetPtr<void>(), raw_out_loc_host.data(), raw_out_loc_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  // swa_indices: causal sliding window, matching the real PrepareDsv4MqaMeta kernel's own
  // RunSwaPath formula (csrc/kernels/nvidia/attention_meta/prepare_dsv4_mqa_meta.cu) for a fresh
  // sequence with no cached prefix -- row i's window occupies columns [swa_size-1-i, swa_size-1],
  // holding raw_out_loc[0..i] in order; everything before that column range is -1.
  constexpr int kSwaSize = 128;
  std::vector<int32_t> swa_indices_host(kTokenNum * kSwaSize, -1);
  for (int i = 0; i < kTokenNum; ++i) {
    for (int j = 0; j <= i; ++j) {
      swa_indices_host[i * kSwaSize + (kSwaSize - 1 - i + j)] = raw_out_loc_host[j];
    }
  }
  Tensor swa_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {static_cast<size_t>(kTokenNum), static_cast<size_t>(kSwaSize)});
  Memcpy(swa_indices.GetPtr<void>(), swa_indices_host.data(), swa_indices_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  // attn_sink: zeroed (no sink bias) -- isolates the test to the write/attend split itself.
  Tensor attn_sink(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                   {static_cast<size_t>(kNumHeads), static_cast<size_t>(kHeadDim)});
  Memset(attn_sink.GetPtr<void>(), 0, attn_sink.GetTotalBytes());

  // tile_scheduler_metadata / num_splits: sized exactly like production
  // (deepseek_v4_attention_meta.cpp's MqaSharedAttentionMeta::Init, flash/q_len==1 entry).
  // shape[2] doubles as the kernel's "already initialized" flag -- must start at 0.
  Tensor tile_sched_meta(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                         {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, 1)),
                          static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta.shape[2] = 0;
  Tensor num_splits(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(2)});  // batch_size(1)+1

  // Two independent SWA pools (one per code path under test) so writes never cross-contaminate;
  // sized via the exact same per-token byte formula production uses for TYPE_FP8_DS_MLA
  // (csrc/cache_manager/cache_layout/deepseek_v4_cache_layout.h's ComputeKeyValueHeadBytes).
  constexpr size_t kQuantBlockSize = 64;
  const size_t per_token_bytes = kQkNopeHeadDim * 1 /*fp8_e4m3*/ +
                                 (kQkNopeHeadDim / kQuantBlockSize + 1) * 1 /*ue8m0 scale, padded*/ +
                                 kQkRopeHeadDim * 2 /*bf16 rope part*/;
  const size_t swa_block_size_bytes = per_token_bytes * kBlockTokenNum;
  constexpr int64_t kNumBlocks = 4;

  auto make_pool_and_ptr_tensor = [&]() {
    auto pool = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                         std::vector<size_t>{static_cast<size_t>(kNumBlocks) * swa_block_size_bytes});
    Memset(pool->GetPtr<void>(), 0, pool->GetTotalBytes());
    Tensor ptr_tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(3)});
    int64_t* i64 = ptr_tensor.GetPtr<int64_t>();
    i64[0] = kNumBlocks;
    i64[1] = static_cast<int64_t>(swa_block_size_bytes);
    reinterpret_cast<void**>(i64)[2] = pool->GetPtr<void>();
    return std::make_pair(pool, ptr_tensor);
  };
  auto [pool_fused, layer_swa_ptr_fused] = make_pool_and_ptr_tensor();
  auto [pool_split, layer_swa_ptr_split] = make_pool_and_ptr_tensor();

  Tensor output_fused(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor output_split(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});

  Dsv4AttentionInputs inputs;
  inputs.rotary_embedding_pos = &rotary_pos;
  inputs.q = &q;
  inputs.kv = &kv;
  inputs.tile_scheduler_metadata = &tile_sched_meta;
  inputs.num_splits = &num_splits;
  inputs.attn_sink = &attn_sink;
  inputs.raw_out_loc = &raw_out_loc;
  inputs.swa_indices = &swa_indices;

  // (a) Original, unsplit path.
  //
  // IMPORTANT: when num_heads_ == kMaxNumHeads the original ForwardT expands Q IN PLACE over its
  // `q_ptr` input (`expanded_q_ptr = q_ptr` in its else-branch) -- so running it consumes/destroys
  // the caller's Q buffer. The split path below therefore needs its OWN pristine copy of q/kv, or
  // it would re-normalize/re-RoPE already-processed data and produce NaN (a test artifact, not a
  // product bug). `kv` is never overwritten, but copying it too keeps the two runs symmetric.
  Tensor q_for_split(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                     {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor kv_for_split(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
  Memcpy(q_for_split.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(kv_for_split.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);

  inputs.layer_swa_kv_cache = &layer_swa_ptr_fused;
  ASSERT_TRUE(layer.Forward(inputs, &output_fused).OK());

  // (b) Split path: ForwardWriteOnly (full set) -> ForwardAttendOnly (identity "local" selection,
  // since this test has no CP sharding -- every row is its own "local" row).
  tile_sched_meta.shape[2] = 0;  // fresh scheduler state for the second run
  inputs.layer_swa_kv_cache = &layer_swa_ptr_split;
  Dsv4AttentionInputs split_inputs = inputs;
  split_inputs.q = &q_for_split;
  split_inputs.kv = &kv_for_split;
  Tensor expanded_q(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                    {static_cast<size_t>(kTokenNum), static_cast<size_t>(kMaxNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.ForwardWriteOnly(split_inputs, &expanded_q).OK());
  ASSERT_TRUE(layer.ForwardAttendOnly(split_inputs, expanded_q, &output_split).OK());

  // Compare bit-for-bit: both paths call the exact same underlying kernels on the same stream with
  // byte-identical inputs, so any difference is a genuine bug in the split, not floating-point
  // reordering noise.
  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  const size_t n = output_fused.GetElementNumber();
  std::vector<uint16_t> a_host(n), b_host(n);
  Memcpy(a_host.data(), output_fused.GetPtr<void>(), n * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(b_host.data(), output_split.GetPtr<void>(), n * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  int mismatch_count = 0;
  for (size_t i = 0; i < n; ++i) {
    if (a_host[i] != b_host[i]) {
      ++mismatch_count;
      if (mismatch_count <= 5) {
        auto ToFloat = [](uint16_t bits16) {
          uint32_t bits = static_cast<uint32_t>(bits16) << 16;
          float f;
          std::memcpy(&f, &bits, sizeof(f));
          return f;
        };
        KLLM_LOG_ERROR << fmt::format("Mismatch at flat index {} (row {}, col {}): fused={} split={}", i,
                                      i / (kNumHeads * kHeadDim), i % (kNumHeads * kHeadDim), ToFloat(a_host[i]),
                                      ToFloat(b_host[i]));
      }
    }
  }
  EXPECT_EQ(mismatch_count, 0) << "ForwardWriteOnly+ForwardAttendOnly diverges from the original Forward on "
                               << mismatch_count << "/" << n
                               << " elements (see PCP-DEBUG errors above for the first few)";

  // ── (b2) Three-launch PCP split: KV insert over the whole set, then QNorm+RoPE for the same rows
  // (no CP sharding in this test), then attend. This is the shape the CUDA PCP forward actually
  // runs: the KV insert still covers every gathered token (the pools are replicas), while only the
  // rank-local Q rows pay for Q normalization -- so the full-sequence Q and its expansion scratch
  // no longer exist. Must be bit-identical to (a), the KV pool must come out byte-identical to the
  // fused write's, and the Q-only launch must leave the pool completely untouched.
  {
    tile_sched_meta.shape[2] = 0;  // fresh scheduler state
    auto [pool_three, layer_swa_ptr_three] = make_pool_and_ptr_tensor();
    Tensor q_for_three(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
    Tensor kv_for_three(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                        {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
    Memcpy(q_for_three.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
    Memcpy(kv_for_three.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);

    Dsv4AttentionInputs three_inputs = inputs;
    three_inputs.q = &q_for_three;
    three_inputs.kv = &kv_for_three;
    three_inputs.layer_swa_kv_cache = &layer_swa_ptr_three;

    ASSERT_TRUE(layer.ForwardKVInsertOnly(three_inputs).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    const size_t pool_bytes = pool_three->GetTotalBytes();
    std::vector<uint8_t> pool_after_kv(pool_bytes), pool_fused_host(pool_bytes);
    Memcpy(pool_after_kv.data(), pool_three->GetPtr<void>(), pool_bytes, MEMCPY_DEVICE_TO_HOST);
    Memcpy(pool_fused_host.data(), pool_fused->GetPtr<void>(), pool_bytes, MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(std::memcmp(pool_after_kv.data(), pool_fused_host.data(), pool_bytes), 0)
        << "ForwardKVInsertOnly must write exactly the SWA pool bytes the fused forward writes";

    Tensor expanded_q_three(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                            {static_cast<size_t>(kTokenNum), static_cast<size_t>(kMaxNumHeads * kHeadDim)});
    ASSERT_TRUE(layer.ForwardQNormRopeOnly(three_inputs, &expanded_q_three).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<uint8_t> pool_after_q(pool_bytes);
    Memcpy(pool_after_q.data(), pool_three->GetPtr<void>(), pool_bytes, MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(std::memcmp(pool_after_q.data(), pool_after_kv.data(), pool_bytes), 0)
        << "ForwardQNormRopeOnly must not touch the KV pool (the KV phase already inserted it)";

    // The Q-only launch must reproduce the fused write's expanded Q exactly.
    const size_t n_expanded_q = static_cast<size_t>(kTokenNum) * kMaxNumHeads * kHeadDim;
    std::vector<uint16_t> expanded_fused(n_expanded_q), expanded_three(n_expanded_q);
    Memcpy(expanded_fused.data(), expanded_q.GetPtr<void>(), n_expanded_q * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
    Memcpy(expanded_three.data(), expanded_q_three.GetPtr<void>(), n_expanded_q * sizeof(uint16_t),
           MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(std::memcmp(expanded_fused.data(), expanded_three.data(), n_expanded_q * sizeof(uint16_t)), 0)
        << "ForwardQNormRopeOnly must produce the same normalized/RoPE'd Q the fused write does";

    Tensor output_three(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                        {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
    ASSERT_TRUE(layer.ForwardAttendOnly(three_inputs, expanded_q_three, &output_three).OK());

    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<uint16_t> three_host(n);
    Memcpy(three_host.data(), output_three.GetPtr<void>(), n * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
    int three_mismatch = 0;
    for (size_t i = 0; i < n; ++i) {
      if (a_host[i] != three_host[i]) {
        ++three_mismatch;
      }
    }
    EXPECT_EQ(three_mismatch, 0) << "ForwardKVInsertOnly+ForwardQNormRopeOnly+ForwardAttendOnly diverges from the "
                                 << "original Forward on " << three_mismatch << "/" << n << " elements";
  }

  // ── (c) THE decisive experiment: reproduce PCP's actual shape of the problem, in-process. ──
  // PCP writes the FULL gathered token set into the pool, then attends over only THIS rank's local
  // rows. Run exactly that here: write all kTokenNum rows into a fresh pool, then call
  // ForwardAttendOnly with a row SUBSET (rows 8 and 9, a trailing pair -- the shape of a zigzag
  // rank's local rows), feeding only those rows' Q and their window indices. Compare those two rows
  // against the SAME rows of the full-attend output above. If PCP's bug is "attending over a
  // subset of rows yields different results than attending over all of them for the same rows",
  // this reproduces it without any multi-rank machinery.
  {
    constexpr int kSubsetRows = 2;  // e.g. rank0's trailing local rows {8, 9}
    constexpr int kSubsetStart = kTokenNum - kSubsetRows;
    tile_sched_meta.shape[2] = 0;  // fresh scheduler state again
    auto [pool_subset, layer_swa_ptr_subset] = make_pool_and_ptr_tensor();

    // Write phase still covers ALL rows (the PCP contract: every rank's own pool gets every token).
    // Needs another pristine q/kv copy -- the (a)/(b) runs above consumed theirs in place.
    Tensor q_for_subset(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                        {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
    Tensor kv_for_subset(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                         {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
    Memcpy(q_for_subset.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
    Memcpy(kv_for_subset.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
    Dsv4AttentionInputs subset_write_inputs = inputs;
    subset_write_inputs.q = &q_for_subset;
    subset_write_inputs.kv = &kv_for_subset;
    subset_write_inputs.layer_swa_kv_cache = &layer_swa_ptr_subset;
    Tensor expanded_q_full(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                           {static_cast<size_t>(kTokenNum), static_cast<size_t>(kMaxNumHeads * kHeadDim)});
    ASSERT_TRUE(layer.ForwardWriteOnly(subset_write_inputs, &expanded_q_full).OK());

    // Attend phase: only the subset's rows, by pointing Q / swa_indices at row kSubsetStart.. and
    // shrinking token_num accordingly -- exactly what ScatterToLocal produces for a zigzag rank.
    const size_t row_elems_q = static_cast<size_t>(kMaxNumHeads) * kHeadDim;
    const size_t row_elems_idx = kSwaSize;
    Tensor subset_q = expanded_q_full.GetView({kSubsetRows, row_elems_q}, kSubsetStart * row_elems_q);
    Tensor subset_swa_indices = swa_indices.GetView({kSubsetRows, row_elems_idx}, kSubsetStart * row_elems_idx);
    std::vector<int64_t> subset_rotary_host(kSubsetRows);
    for (int i = 0; i < kSubsetRows; ++i) subset_rotary_host[i] = kSubsetStart + i;
    Tensor subset_rotary(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kSubsetRows)});
    Memcpy(subset_rotary.GetPtr<void>(), subset_rotary_host.data(), subset_rotary_host.size() * sizeof(int64_t),
           MEMCPY_HOST_TO_DEVICE);
    Tensor output_subset(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                         {static_cast<size_t>(kSubsetRows), static_cast<size_t>(kNumHeads * kHeadDim)});

    Dsv4AttentionInputs subset_inputs;
    subset_inputs.rotary_embedding_pos = &subset_rotary;
    subset_inputs.layer_swa_kv_cache = &layer_swa_ptr_subset;
    subset_inputs.tile_scheduler_metadata = &tile_sched_meta;
    subset_inputs.num_splits = &num_splits;  // batch_size(1)+1 entries: still valid for 2 rows/1 batch
    subset_inputs.attn_sink = &attn_sink;
    subset_inputs.swa_indices = &subset_swa_indices;
    ASSERT_TRUE(layer.ForwardAttendOnly(subset_inputs, subset_q, &output_subset).OK());

    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    const size_t row_elems_out = static_cast<size_t>(kNumHeads) * kHeadDim;
    std::vector<uint16_t> subset_host(kSubsetRows * row_elems_out);
    Memcpy(subset_host.data(), output_subset.GetPtr<void>(), subset_host.size() * sizeof(uint16_t),
           MEMCPY_DEVICE_TO_HOST);
    const size_t row_stride_out = static_cast<size_t>(kNumHeads * kHeadDim);
    const size_t fused_plane = static_cast<size_t>(kNumHeads * kHeadDim);
    int subset_mismatch = 0;
    for (int r = 0; r < kSubsetRows; ++r) {
      for (size_t c = 0; c < row_elems_out; ++c) {
        const uint16_t expect = a_host[(kSubsetStart + r) * fused_plane + c];
        const uint16_t got = subset_host[r * row_stride_out + c];
        if (expect != got) {
          ++subset_mismatch;
          if (subset_mismatch <= 5) {
            auto ToFloat = [](uint16_t bits16) {
              uint32_t bits = static_cast<uint32_t>(bits16) << 16;
              float f;
              std::memcpy(&f, &bits, sizeof(f));
              return f;
            };
            KLLM_LOG_ERROR << fmt::format(
                "SUBSET mismatch at row {} col {}: full-attend={} subset-attend={} (row {} of the full run)", r, c,
                ToFloat(expect), ToFloat(got), kSubsetStart + r);
          }
        }
      }
    }
    EXPECT_EQ(subset_mismatch, 0)
        << "attending over a row SUBSET diverges from the same rows of the full attend on " << subset_mismatch << "/"
        << (kSubsetRows * row_elems_out)
        << " elements -- this reproduces the PCP bug shape (see PCP-DEBUG SUBSET errors above)";
  }
#  endif
}

// Same three-launch PCP split as (b2) above, but on the kFp8E4M3 KV cache -- the format every
// production DeepSeek-V4.1 deployment actually serves. That branch of the fused kernel writes a
// DENSE fp8 Q row at the layer's true head count (rather than a bf16 row expanded to 64 heads), so
// a Q-only launch has a different output element size and cannot write in place: without its own
// coverage, a mistake here would only surface as NaN in a served model.
TEST_F(LayerTest, FlashDsv4AttentionLayerPcpThreePhaseFp8Test) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!IsHopper()) {
    GTEST_SKIP() << "The kFp8E4M3 dense-MLA prefill path needs the SM90/90a sparse-MLA kernels";
  }
  constexpr int kNumHeads = 64;
  constexpr int kQkRopeHeadDim = 64;
  constexpr int kQkNopeHeadDim = 448;
  constexpr int kHeadDim = kQkRopeHeadDim + kQkNopeHeadDim;  // 512
  constexpr int kBlockTokenNum = 64;
  constexpr int kMaxPositionEmbeddings = 2048;
  constexpr int kTokenNum = 6;
  constexpr int kMaxNumHeads = 64;
  constexpr int kSwaSize = 128;
  constexpr uint32_t kCompressRatio = 0;

  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.attn_backend_config.block_token_num = kBlockTokenNum;
  runtime_config.max_step_token_num = 128;
  runtime_config.max_batch_size = 4;

  auto ToBf16 = [](float f) -> uint16_t {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
  };

  Tensor cos_sin_cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(kQkRopeHeadDim)});
  std::vector<std::any> params = {
      QuantMode::QUANT_NONE,
      1e-6f,
      false,
      0,
      1,
      kMaxPositionEmbeddings,
      kNumHeads,
      1,
      static_cast<uint32_t>(kHeadDim),
      kNumHeads * kHeadDim,
      static_cast<size_t>(1),
      TYPE_FP8_E4M3,
      1.0f,
      1.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      10000.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      static_cast<uint32_t>(kQkNopeHeadDim),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(kHeadDim),
      false,
      PositionEncoding::ROPE,
      std::any(cos_sin_cache.GetPtr<void>()),
      RoPEScalingFactor{.use_deepseek_rope = true},
      static_cast<int>(runtime_config.max_batch_size),
      static_cast<size_t>(0),
      0.0f,
      static_cast<size_t>(0),
      true,
      Tensor(),
      false,
      kCompressRatio,
  };
  FlashDsv4AttentionLayer layer;
  ASSERT_TRUE(layer.Init(params, runtime_config, context_, 0).OK());
  auto workspace = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                            std::vector<size_t>{layer.GetWorkspaceSize()});
  layer.SetWorkspaceBuffer(workspace);

  std::vector<uint16_t> q_host(kTokenNum * kNumHeads * kHeadDim);
  for (size_t i = 0; i < q_host.size(); ++i) {
    q_host[i] = ToBf16(0.01f * static_cast<float>((i % 97) - 48));
  }
  std::vector<uint16_t> kv_host(kTokenNum * kHeadDim);
  for (size_t i = 0; i < kv_host.size(); ++i) {
    kv_host[i] = ToBf16(0.02f * static_cast<float>((i % 61) - 30));
  }
  Tensor q(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
           {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor kv(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
            {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
  Memcpy(q.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(kv.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);

  std::vector<int64_t> rotary_pos_host(kTokenNum);
  for (int i = 0; i < kTokenNum; ++i) rotary_pos_host[i] = i;
  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTokenNum)});
  Memcpy(rotary_pos.GetPtr<void>(), rotary_pos_host.data(), rotary_pos_host.size() * sizeof(int64_t),
         MEMCPY_HOST_TO_DEVICE);

  std::vector<int32_t> raw_out_loc_host(kTokenNum);
  for (int i = 0; i < kTokenNum; ++i) raw_out_loc_host[i] = i;
  Tensor raw_out_loc(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kTokenNum)});
  Memcpy(raw_out_loc.GetPtr<void>(), raw_out_loc_host.data(), raw_out_loc_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  std::vector<int32_t> swa_indices_host(kTokenNum * kSwaSize, -1);
  for (int i = 0; i < kTokenNum; ++i) {
    for (int j = 0; j <= i; ++j) {
      swa_indices_host[i * kSwaSize + (kSwaSize - 1 - i + j)] = raw_out_loc_host[j];
    }
  }
  Tensor swa_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {static_cast<size_t>(kTokenNum), static_cast<size_t>(kSwaSize)});
  Memcpy(swa_indices.GetPtr<void>(), swa_indices_host.data(), swa_indices_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  Tensor attn_sink(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                   {static_cast<size_t>(kNumHeads), static_cast<size_t>(kHeadDim)});
  Memset(attn_sink.GetPtr<void>(), 0, attn_sink.GetTotalBytes());

  Tensor tile_sched_meta(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                         {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, 1)),
                          static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta.shape[2] = 0;
  Tensor num_splits(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(2)});

  // kFp8E4M3 stores one dense fp8 byte per element: 512 bytes per token, no scale plane.
  const size_t swa_block_size_bytes = static_cast<size_t>(kHeadDim) * kBlockTokenNum;
  constexpr int64_t kNumBlocks = 4;
  auto make_pool_and_ptr_tensor = [&]() {
    auto pool = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                         std::vector<size_t>{static_cast<size_t>(kNumBlocks) * swa_block_size_bytes});
    Memset(pool->GetPtr<void>(), 0, pool->GetTotalBytes());
    Tensor ptr_tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(3)});
    int64_t* i64 = ptr_tensor.GetPtr<int64_t>();
    i64[0] = kNumBlocks;
    i64[1] = static_cast<int64_t>(swa_block_size_bytes);
    reinterpret_cast<void**>(i64)[2] = pool->GetPtr<void>();
    return std::make_pair(pool, ptr_tensor);
  };
  auto [pool_fused, layer_swa_ptr_fused] = make_pool_and_ptr_tensor();
  auto [pool_three, layer_swa_ptr_three] = make_pool_and_ptr_tensor();

  Dsv4AttentionInputs inputs;
  inputs.rotary_embedding_pos = &rotary_pos;
  inputs.q = &q;
  inputs.kv = &kv;
  inputs.tile_scheduler_metadata = &tile_sched_meta;
  inputs.num_splits = &num_splits;
  inputs.attn_sink = &attn_sink;
  inputs.raw_out_loc = &raw_out_loc;
  inputs.swa_indices = &swa_indices;
  inputs.layer_swa_kv_cache = &layer_swa_ptr_fused;

  Tensor output_fused(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.Forward(inputs, &output_fused).OK());

  // Forward must not consume the caller's Q/KV here (fp8 Q is written to the layer workspace), so
  // the same tensors can feed the split path directly.
  tile_sched_meta.shape[2] = 0;
  Dsv4AttentionInputs three_inputs = inputs;
  three_inputs.layer_swa_kv_cache = &layer_swa_ptr_three;
  ASSERT_TRUE(layer.ForwardKVInsertOnly(three_inputs).OK());
  Tensor expanded_q(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E4M3,
                    {static_cast<size_t>(kTokenNum), static_cast<size_t>(kMaxNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.ForwardQNormRopeOnly(three_inputs, &expanded_q).OK());
  Tensor output_three(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.ForwardAttendOnly(three_inputs, expanded_q, &output_three).OK());

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  const size_t n = output_fused.GetElementNumber();
  std::vector<uint16_t> a_host(n), b_host(n);
  Memcpy(a_host.data(), output_fused.GetPtr<void>(), n * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(b_host.data(), output_three.GetPtr<void>(), n * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  int mismatch_count = 0;
  for (size_t i = 0; i < n; ++i) {
    if (a_host[i] != b_host[i]) {
      ++mismatch_count;
    }
  }
  EXPECT_EQ(mismatch_count, 0) << "fp8_e4m3 three-phase split diverges from the fused Forward on " << mismatch_count
                               << "/" << n << " elements";

  const size_t pool_bytes = pool_fused->GetTotalBytes();
  std::vector<uint8_t> pool_fused_host(pool_bytes), pool_three_host(pool_bytes);
  Memcpy(pool_fused_host.data(), pool_fused->GetPtr<void>(), pool_bytes, MEMCPY_DEVICE_TO_HOST);
  Memcpy(pool_three_host.data(), pool_three->GetPtr<void>(), pool_bytes, MEMCPY_DEVICE_TO_HOST);
  EXPECT_EQ(std::memcmp(pool_fused_host.data(), pool_three_host.data(), pool_bytes), 0)
      << "fp8_e4m3: the split KV insert must write exactly the pool bytes the fused forward writes";
#  endif
}

// Stronger repro attempt than the trailing-subset experiment above: PCP's zigzag partition (see
// CpCoordinator::PartitionZigzag) gives a rank a NON-CONTIGUOUS set of local rows (e.g. rank0 of a
// 2-way split over 10 tokens owns global positions {0,1,2,8,9}), selected via
// CpCommunicator::ScatterToLocal -> GatherFirstDimLayer (an arbitrary-index gather), not a
// contiguous GetView slice. If attending over an out-of-order row subset (rather than a trailing
// contiguous one) breaks some ordering assumption inside the write/attend split or the underlying
// kernels, this is the test that would catch it.
TEST_F(LayerTest, FlashDsv4AttentionLayerCPZigzagScatterTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!IsHopper()) {
    GTEST_SKIP() << "FlashDsv4AttentionLayer's TYPE_FP8_DS_MLA path needs the FlashMLA/sparse-MLA kernels, which "
                 << "are only built for SM90/90a (see ENABLE_FLASH_MLA in LLM_kernels/cmake/nvidia.cmake); on other "
                 << "archs GetNumSmParts/GetDecodingSchedMetaSize are no-op stubs and the attend step silently "
                 << "leaves the output buffer unwritten.";
  }
  // NOTE: real DSv4 PCP does NOT change head-sharding -- n_local_heads_ is computed from
  // attn_tensor_parallel_size (tp/dp), not tp/cp (see Dsv4Mqa's ctor and
  // GlobalContext::GetAttentionWeightShardSize's doc comment: PCP only shards tokens, not heads).
  // For the real repro config (tp=2, dp=1, cp=2), n_local_heads_ == 32 (the EXPAND-to-64 branch),
  // confirmed from the real service log: attn_output size 507904 / 31 local rows == 16384 == 32*512.
  // kNumHeads=64 above tested the non-expand branch, which real CP traffic never exercises -- use 32
  // here to actually match production and cover expand-branch + out-of-order zigzag scatter together.
  constexpr int kNumHeads = 32;
  constexpr int kQkRopeHeadDim = 64;
  constexpr int kQkNopeHeadDim = 448;
  constexpr int kHeadDim = kQkRopeHeadDim + kQkNopeHeadDim;
  constexpr int kBlockTokenNum = 64;
  constexpr int kMaxPositionEmbeddings = 2048;
  constexpr int kTokenNum = 10;
  constexpr int kMaxNumHeads = 64;
  constexpr uint32_t kCompressRatio = 0;

  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.attn_backend_config.block_token_num = kBlockTokenNum;
  runtime_config.max_step_token_num = 128;
  runtime_config.max_batch_size = 4;

  auto ToBf16 = [](float f) -> uint16_t {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
  };
  auto ToFloat = [](uint16_t bits16) {
    uint32_t bits = static_cast<uint32_t>(bits16) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };

  Tensor cos_sin_cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(kQkRopeHeadDim)});

  std::vector<std::any> params = {
      QuantMode::QUANT_NONE,
      1e-6f,
      false,
      0,
      1,
      kMaxPositionEmbeddings,
      kNumHeads,
      1,
      static_cast<uint32_t>(kHeadDim),
      kNumHeads * kHeadDim,
      static_cast<size_t>(1),
      TYPE_FP8_DS_MLA,
      1.0f,
      1.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      10000.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      static_cast<uint32_t>(kQkNopeHeadDim),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(kHeadDim),
      false,
      PositionEncoding::ROPE,
      std::any(cos_sin_cache.GetPtr<void>()),
      RoPEScalingFactor{.use_deepseek_rope = true},
      static_cast<int>(runtime_config.max_batch_size),
      static_cast<size_t>(0),
      0.0f,
      static_cast<size_t>(0),
      true,
      Tensor(),
      false,
      kCompressRatio,
  };

  FlashDsv4AttentionLayer layer;
  ASSERT_TRUE(layer.Init(params, runtime_config, context_, 0).OK());
  auto workspace = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                            std::vector<size_t>{layer.GetWorkspaceSize()});
  layer.SetWorkspaceBuffer(workspace);

  GatherFirstDimLayer gather_layer;
  ASSERT_TRUE(gather_layer.Init({}, runtime_config, context_, 0).OK());

  std::vector<uint16_t> q_host(kTokenNum * kNumHeads * kHeadDim);
  for (size_t i = 0; i < q_host.size(); ++i) q_host[i] = ToBf16(0.01f * static_cast<float>((i % 97) - 48));
  std::vector<uint16_t> kv_host(kTokenNum * kHeadDim);
  for (size_t i = 0; i < kv_host.size(); ++i) kv_host[i] = ToBf16(0.02f * static_cast<float>((i % 61) - 30));

  std::vector<int32_t> raw_out_loc_host(kTokenNum);
  for (int i = 0; i < kTokenNum; ++i) raw_out_loc_host[i] = i;

  constexpr int kSwaSize = 128;
  std::vector<int32_t> swa_indices_host(kTokenNum * kSwaSize, -1);
  for (int i = 0; i < kTokenNum; ++i) {
    for (int j = 0; j <= i; ++j) {
      swa_indices_host[i * kSwaSize + (kSwaSize - 1 - i + j)] = raw_out_loc_host[j];
    }
  }
  Tensor swa_indices_full(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                          {static_cast<size_t>(kTokenNum), static_cast<size_t>(kSwaSize)});
  Memcpy(swa_indices_full.GetPtr<void>(), swa_indices_host.data(), swa_indices_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  Tensor attn_sink(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                   {static_cast<size_t>(kNumHeads), static_cast<size_t>(kHeadDim)});
  Memset(attn_sink.GetPtr<void>(), 0, attn_sink.GetTotalBytes());

  constexpr size_t kQuantBlockSize = 64;
  const size_t per_token_bytes = kQkNopeHeadDim * 1 + (kQkNopeHeadDim / kQuantBlockSize + 1) * 1 + kQkRopeHeadDim * 2;
  const size_t swa_block_size_bytes = per_token_bytes * kBlockTokenNum;
  constexpr int64_t kNumBlocks = 4;
  auto make_pool_and_ptr_tensor = [&]() {
    auto pool = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                         std::vector<size_t>{static_cast<size_t>(kNumBlocks) * swa_block_size_bytes});
    Memset(pool->GetPtr<void>(), 0, pool->GetTotalBytes());
    Tensor ptr_tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(3)});
    int64_t* i64 = ptr_tensor.GetPtr<int64_t>();
    i64[0] = kNumBlocks;
    i64[1] = static_cast<int64_t>(swa_block_size_bytes);
    reinterpret_cast<void**>(i64)[2] = pool->GetPtr<void>();
    return std::make_pair(pool, ptr_tensor);
  };

  // ── Reference: fused ForwardT over the full 10-row sequence. ──
  auto [pool_ref, layer_swa_ptr_ref] = make_pool_and_ptr_tensor();
  Tensor q_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor kv_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
  Memcpy(q_ref.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(kv_ref.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  std::vector<int64_t> rotary_pos_full_host(kTokenNum);
  for (int i = 0; i < kTokenNum; ++i) rotary_pos_full_host[i] = i;
  Tensor rotary_pos_full(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTokenNum)});
  Memcpy(rotary_pos_full.GetPtr<void>(), rotary_pos_full_host.data(), rotary_pos_full_host.size() * sizeof(int64_t),
         MEMCPY_HOST_TO_DEVICE);
  Tensor raw_out_loc(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kTokenNum)});
  Memcpy(raw_out_loc.GetPtr<void>(), raw_out_loc_host.data(), raw_out_loc_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);
  Tensor tile_sched_meta_ref(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, 1)),
       static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta_ref.shape[2] = 0;
  Tensor num_splits_ref(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(2)});

  Dsv4AttentionInputs ref_inputs;
  ref_inputs.rotary_embedding_pos = &rotary_pos_full;
  ref_inputs.q = &q_ref;
  ref_inputs.kv = &kv_ref;
  ref_inputs.layer_swa_kv_cache = &layer_swa_ptr_ref;
  ref_inputs.tile_scheduler_metadata = &tile_sched_meta_ref;
  ref_inputs.num_splits = &num_splits_ref;
  ref_inputs.attn_sink = &attn_sink;
  ref_inputs.raw_out_loc = &raw_out_loc;
  ref_inputs.swa_indices = &swa_indices_full;
  Tensor output_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                    {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.Forward(ref_inputs, &output_ref).OK());

  // ── CP-style path: write ALL rows, then ScatterToLocal (GatherFirstDimLayer) a NON-CONTIGUOUS,
  // out-of-order local row set {0,1,2,8,9} -- exactly rank0's zigzag share of a 2-way CP split over
  // 10 tokens (mirrors CpCoordinator::PartitionZigzag's actual output for this shape). ──
  auto [pool_cp, layer_swa_ptr_cp] = make_pool_and_ptr_tensor();
  Tensor q_cp(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
              {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor kv_cp(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
  Memcpy(q_cp.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(kv_cp.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);

  Dsv4AttentionInputs write_inputs;
  write_inputs.rotary_embedding_pos = &rotary_pos_full;
  write_inputs.q = &q_cp;
  write_inputs.kv = &kv_cp;
  write_inputs.layer_swa_kv_cache = &layer_swa_ptr_cp;
  write_inputs.raw_out_loc = &raw_out_loc;
  Tensor expanded_q_full(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                         {static_cast<size_t>(kTokenNum), static_cast<size_t>(kMaxNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.ForwardWriteOnly(write_inputs, &expanded_q_full).OK());

  constexpr int kLocalRows = 5;
  const std::vector<int32_t> local_abs_positions_host = {0, 1, 2, 8, 9};  // rank0's zigzag share
  Tensor local_abs_positions(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLocalRows)});
  Memcpy(local_abs_positions.GetPtr<void>(), local_abs_positions_host.data(), kLocalRows * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  Tensor local_expanded_q(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                          {static_cast<size_t>(kLocalRows), static_cast<size_t>(kMaxNumHeads * kHeadDim)});
  ASSERT_TRUE(gather_layer.Forward(&expanded_q_full, &local_abs_positions, &local_expanded_q).OK());

  Tensor local_swa_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                           {static_cast<size_t>(kLocalRows), static_cast<size_t>(kSwaSize)});
  ASSERT_TRUE(gather_layer.Forward(&swa_indices_full, &local_abs_positions, &local_swa_indices).OK());

  std::vector<int64_t> local_rotary_host(kLocalRows);
  for (int i = 0; i < kLocalRows; ++i) local_rotary_host[i] = local_abs_positions_host[i];
  Tensor local_rotary(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kLocalRows)});
  Memcpy(local_rotary.GetPtr<void>(), local_rotary_host.data(), kLocalRows * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE);

  Tensor tile_sched_meta_cp(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, 1)),
       static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta_cp.shape[2] = 0;
  Tensor num_splits_cp(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(2)});

  Dsv4AttentionInputs attend_inputs;
  attend_inputs.rotary_embedding_pos = &local_rotary;
  attend_inputs.layer_swa_kv_cache = &layer_swa_ptr_cp;
  attend_inputs.tile_scheduler_metadata = &tile_sched_meta_cp;
  attend_inputs.num_splits = &num_splits_cp;
  attend_inputs.attn_sink = &attn_sink;
  attend_inputs.swa_indices = &local_swa_indices;
  Tensor output_local(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(kLocalRows), static_cast<size_t>(kNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.ForwardAttendOnly(attend_inputs, local_expanded_q, &output_local).OK());

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  const size_t row_elems = static_cast<size_t>(kNumHeads) * kHeadDim;
  std::vector<uint16_t> ref_host(kTokenNum * row_elems), local_host(kLocalRows * row_elems);
  Memcpy(ref_host.data(), output_ref.GetPtr<void>(), ref_host.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(local_host.data(), output_local.GetPtr<void>(), local_host.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  int mismatch_count = 0;
  for (int r = 0; r < kLocalRows; ++r) {
    const int global_row = local_abs_positions_host[r];
    for (size_t c = 0; c < row_elems; ++c) {
      const uint16_t expect = ref_host[global_row * row_elems + c];
      const uint16_t got = local_host[r * row_elems + c];
      if (expect != got) {
        ++mismatch_count;
        if (mismatch_count <= 5) {
          KLLM_LOG_ERROR << fmt::format(
              "ZIGZAG mismatch at local_row={} (global_row={}) col={}: full-attend={} zigzag-attend={}", r, global_row,
              c, ToFloat(expect), ToFloat(got));
        }
      }
    }
  }
  EXPECT_EQ(mismatch_count, 0) << "attending over a non-contiguous zigzag row subset {0,1,2,8,9} diverges from "
                               << "the same rows of the full attend on " << mismatch_count << "/"
                               << (kLocalRows * row_elems) << " elements";
#  endif
}

// Same shape as FlashDsv4AttentionLayerCPZigzagScatterTest, but at the EXACT scale of the real
// bug repro: 62 total tokens, rank0 owning the non-contiguous 31-row zigzag share {0..15,47..61}
// (verbatim from the real service's PCP-DEBUG-IDX local_abs_positions_dev(ALL) log for the 62-token
// long prompt). The smaller-scale tests above all passed, so this checks whether the discrepancy is
// specific to this token count / kernel scheduling regime (num_sm_parts, tile scheduling, etc.) that
// only shows up at production scale.
TEST_F(LayerTest, FlashDsv4AttentionLayerCPZigzagScatterRealScaleTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!IsHopper()) {
    GTEST_SKIP() << "FlashDsv4AttentionLayer's TYPE_FP8_DS_MLA path needs the FlashMLA/sparse-MLA kernels, which "
                 << "are only built for SM90/90a; see FlashDsv4AttentionLayerCPZigzagScatterTest's skip comment.";
  }
  constexpr int kNumHeads = 32;  // matches real n_local_heads_ for tp=2/dp=1/cp=2
  constexpr int kQkRopeHeadDim = 64;
  constexpr int kQkNopeHeadDim = 448;
  constexpr int kHeadDim = kQkRopeHeadDim + kQkNopeHeadDim;
  constexpr int kBlockTokenNum = 64;
  constexpr int kMaxPositionEmbeddings = 2048;
  constexpr int kTokenNum = 62;
  constexpr int kMaxNumHeads = 64;
  constexpr uint32_t kCompressRatio = 0;

  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.attn_backend_config.block_token_num = kBlockTokenNum;
  runtime_config.max_step_token_num = 128;
  runtime_config.max_batch_size = 4;

  auto ToBf16 = [](float f) -> uint16_t {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
  };
  auto ToFloat = [](uint16_t bits16) {
    uint32_t bits = static_cast<uint32_t>(bits16) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };

  Tensor cos_sin_cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(kQkRopeHeadDim)});

  std::vector<std::any> params = {
      QuantMode::QUANT_NONE,
      1e-6f,
      false,
      0,
      1,
      kMaxPositionEmbeddings,
      kNumHeads,
      1,
      static_cast<uint32_t>(kHeadDim),
      kNumHeads * kHeadDim,
      static_cast<size_t>(1),
      TYPE_FP8_DS_MLA,
      1.0f,
      1.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      10000.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      static_cast<uint32_t>(kQkNopeHeadDim),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(kHeadDim),
      false,
      PositionEncoding::ROPE,
      std::any(cos_sin_cache.GetPtr<void>()),
      RoPEScalingFactor{.use_deepseek_rope = true},
      static_cast<int>(runtime_config.max_batch_size),
      static_cast<size_t>(0),
      0.0f,
      static_cast<size_t>(0),
      true,
      Tensor(),
      false,
      kCompressRatio,
  };

  FlashDsv4AttentionLayer layer;
  ASSERT_TRUE(layer.Init(params, runtime_config, context_, 0).OK());
  auto workspace = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                            std::vector<size_t>{layer.GetWorkspaceSize()});
  layer.SetWorkspaceBuffer(workspace);

  GatherFirstDimLayer gather_layer;
  ASSERT_TRUE(gather_layer.Init({}, runtime_config, context_, 0).OK());

  std::vector<uint16_t> q_host(kTokenNum * kNumHeads * kHeadDim);
  for (size_t i = 0; i < q_host.size(); ++i) q_host[i] = ToBf16(0.01f * static_cast<float>((i % 97) - 48));
  std::vector<uint16_t> kv_host(kTokenNum * kHeadDim);
  for (size_t i = 0; i < kv_host.size(); ++i) kv_host[i] = ToBf16(0.02f * static_cast<float>((i % 61) - 30));

  std::vector<int32_t> raw_out_loc_host(kTokenNum);
  for (int i = 0; i < kTokenNum; ++i) raw_out_loc_host[i] = i;

  constexpr int kSwaSize = 128;
  std::vector<int32_t> swa_indices_host(kTokenNum * kSwaSize, -1);
  for (int i = 0; i < kTokenNum; ++i) {
    for (int j = 0; j <= i; ++j) {
      swa_indices_host[i * kSwaSize + (kSwaSize - 1 - i + j)] = raw_out_loc_host[j];
    }
  }
  Tensor swa_indices_full(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                          {static_cast<size_t>(kTokenNum), static_cast<size_t>(kSwaSize)});
  Memcpy(swa_indices_full.GetPtr<void>(), swa_indices_host.data(), swa_indices_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  // attn_sink: NON-zero, per-head bias -- production always has real (non-zero) attn_sink
  // weights. The earlier zeroed-attn_sink variant of this test (and the smaller-scale tests
  // above) passed bit-exact, but the real service showed every row except row0 (trivial 1-token
  // causal window, where attn_sink's effect on softmax normalization is least entangled with
  // multi-key mixing) diverging from the cp1 baseline -- test whether a non-zero attn_sink
  // interacting with the split write/attend path is what the zeroed-sink tests missed.
  Tensor attn_sink(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                   {static_cast<size_t>(kNumHeads), static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> attn_sink_host(kNumHeads * kHeadDim, 0.0f);
    for (int h = 0; h < kNumHeads; ++h) attn_sink_host[h * kHeadDim] = 0.05f * static_cast<float>((h % 7) - 3);
    Memcpy(attn_sink.GetPtr<void>(), attn_sink_host.data(), attn_sink_host.size() * sizeof(float),
           MEMCPY_HOST_TO_DEVICE);
  }

  constexpr size_t kQuantBlockSize = 64;
  const size_t per_token_bytes = kQkNopeHeadDim * 1 + (kQkNopeHeadDim / kQuantBlockSize + 1) * 1 + kQkRopeHeadDim * 2;
  const size_t swa_block_size_bytes = per_token_bytes * kBlockTokenNum;
  constexpr int64_t kNumBlocks = 4;
  auto make_pool_and_ptr_tensor = [&]() {
    auto pool = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                         std::vector<size_t>{static_cast<size_t>(kNumBlocks) * swa_block_size_bytes});
    Memset(pool->GetPtr<void>(), 0, pool->GetTotalBytes());
    Tensor ptr_tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(3)});
    int64_t* i64 = ptr_tensor.GetPtr<int64_t>();
    i64[0] = kNumBlocks;
    i64[1] = static_cast<int64_t>(swa_block_size_bytes);
    reinterpret_cast<void**>(i64)[2] = pool->GetPtr<void>();
    return std::make_pair(pool, ptr_tensor);
  };

  // ── Reference: fused ForwardT over the full 62-row sequence. ──
  auto [pool_ref, layer_swa_ptr_ref] = make_pool_and_ptr_tensor();
  Tensor q_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor kv_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
  Memcpy(q_ref.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(kv_ref.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  std::vector<int64_t> rotary_pos_full_host(kTokenNum);
  for (int i = 0; i < kTokenNum; ++i) rotary_pos_full_host[i] = i;
  Tensor rotary_pos_full(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTokenNum)});
  Memcpy(rotary_pos_full.GetPtr<void>(), rotary_pos_full_host.data(), rotary_pos_full_host.size() * sizeof(int64_t),
         MEMCPY_HOST_TO_DEVICE);
  Tensor raw_out_loc(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kTokenNum)});
  Memcpy(raw_out_loc.GetPtr<void>(), raw_out_loc_host.data(), raw_out_loc_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);
  Tensor tile_sched_meta_ref(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, 1)),
       static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta_ref.shape[2] = 0;
  Tensor num_splits_ref(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(2)});

  Dsv4AttentionInputs ref_inputs;
  ref_inputs.rotary_embedding_pos = &rotary_pos_full;
  ref_inputs.q = &q_ref;
  ref_inputs.kv = &kv_ref;
  ref_inputs.layer_swa_kv_cache = &layer_swa_ptr_ref;
  ref_inputs.tile_scheduler_metadata = &tile_sched_meta_ref;
  ref_inputs.num_splits = &num_splits_ref;
  ref_inputs.attn_sink = &attn_sink;
  ref_inputs.raw_out_loc = &raw_out_loc;
  ref_inputs.swa_indices = &swa_indices_full;
  Tensor output_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                    {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.Forward(ref_inputs, &output_ref).OK());

  // ── CP-style path: write ALL 62 rows, then ScatterToLocal a NON-CONTIGUOUS 31-row zigzag share
  // {0..15,47..61} -- verbatim rank0 pattern from the real bug repro. ──
  auto [pool_cp, layer_swa_ptr_cp] = make_pool_and_ptr_tensor();
  Tensor q_cp(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
              {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor kv_cp(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
  Memcpy(q_cp.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(kv_cp.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);

  Dsv4AttentionInputs write_inputs;
  write_inputs.rotary_embedding_pos = &rotary_pos_full;
  write_inputs.q = &q_cp;
  write_inputs.kv = &kv_cp;
  write_inputs.layer_swa_kv_cache = &layer_swa_ptr_cp;
  write_inputs.raw_out_loc = &raw_out_loc;
  Tensor expanded_q_full(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                         {static_cast<size_t>(kTokenNum), static_cast<size_t>(kMaxNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.ForwardWriteOnly(write_inputs, &expanded_q_full).OK());

  constexpr int kLocalRows = 31;
  std::vector<int32_t> local_abs_positions_host;
  for (int i = 0; i <= 15; ++i) local_abs_positions_host.push_back(i);
  for (int i = 47; i <= 61; ++i) local_abs_positions_host.push_back(i);
  ASSERT_EQ(static_cast<int>(local_abs_positions_host.size()), kLocalRows);
  Tensor local_abs_positions(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLocalRows)});
  Memcpy(local_abs_positions.GetPtr<void>(), local_abs_positions_host.data(), kLocalRows * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  Tensor local_expanded_q(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                          {static_cast<size_t>(kLocalRows), static_cast<size_t>(kMaxNumHeads * kHeadDim)});
  ASSERT_TRUE(gather_layer.Forward(&expanded_q_full, &local_abs_positions, &local_expanded_q).OK());

  Tensor local_swa_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                           {static_cast<size_t>(kLocalRows), static_cast<size_t>(kSwaSize)});
  ASSERT_TRUE(gather_layer.Forward(&swa_indices_full, &local_abs_positions, &local_swa_indices).OK());

  std::vector<int64_t> local_rotary_host(kLocalRows);
  for (int i = 0; i < kLocalRows; ++i) local_rotary_host[i] = local_abs_positions_host[i];
  Tensor local_rotary(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kLocalRows)});
  Memcpy(local_rotary.GetPtr<void>(), local_rotary_host.data(), kLocalRows * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE);

  Tensor tile_sched_meta_cp(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, 1)),
       static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta_cp.shape[2] = 0;
  Tensor num_splits_cp(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(2)});

  Dsv4AttentionInputs attend_inputs;
  attend_inputs.rotary_embedding_pos = &local_rotary;
  attend_inputs.layer_swa_kv_cache = &layer_swa_ptr_cp;
  attend_inputs.tile_scheduler_metadata = &tile_sched_meta_cp;
  attend_inputs.num_splits = &num_splits_cp;
  attend_inputs.attn_sink = &attn_sink;
  attend_inputs.swa_indices = &local_swa_indices;
  Tensor output_local(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(kLocalRows), static_cast<size_t>(kNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.ForwardAttendOnly(attend_inputs, local_expanded_q, &output_local).OK());

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  const size_t row_elems = static_cast<size_t>(kNumHeads) * kHeadDim;
  std::vector<uint16_t> ref_host(kTokenNum * row_elems), local_host(kLocalRows * row_elems);
  Memcpy(ref_host.data(), output_ref.GetPtr<void>(), ref_host.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(local_host.data(), output_local.GetPtr<void>(), local_host.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  int mismatch_count = 0;
  for (int r = 0; r < kLocalRows; ++r) {
    const int global_row = local_abs_positions_host[r];
    for (size_t c = 0; c < row_elems; ++c) {
      const uint16_t expect = ref_host[global_row * row_elems + c];
      const uint16_t got = local_host[r * row_elems + c];
      if (expect != got) {
        ++mismatch_count;
        if (mismatch_count <= 5) {
          KLLM_LOG_ERROR << fmt::format(
              "REALSCALE ZIGZAG mismatch at local_row={} (global_row={}) col={}: full-attend={} zigzag-attend={}", r,
              global_row, c, ToFloat(expect), ToFloat(got));
        }
      }
    }
  }
  EXPECT_EQ(mismatch_count, 0) << "62-token/31-local-row zigzag {0..15,47..61} attend diverges from the same "
                               << "rows of the full attend on " << mismatch_count << "/" << (kLocalRows * row_elems)
                               << " elements";
#  endif
}

// Investigates the real-service PCP concurrency bug: 5 concurrently-batched requests under CP
// (tp2/cp2) produce correct output for a request scheduled alone, but 4/5 requests batched
// together in the same step degenerate into infinite token repetition from token 0 -- while every
// earlier single-request test (including FlashDsv4AttentionLayerCPZigzagScatterRealScaleTest above)
// passed bit-exact. The host-side CP position bookkeeping (CpCoordinator::PartitionZigzag's
// local_abs_positions) and the real GPU AllGatherKv gather+reverse_index were independently verified
// bit-exact by hand for the actual failing multi-request batch (see plan file's concurrency-bug
// section), so this test isolates the one remaining untested layer: do the write/attend KERNELS
// themselves (InvokeFusedQNormRopeKVInsert / InvokeFlashSparseMlaWithKVCache) correctly respect
// request boundaries when fed a CP-scattered row order that INTERLEAVES two different requests'
// zigzag chunks (unlike every prior test here, which only ever exercised a single request)?
//
// Two synthetic requests are concatenated into one global batch: req0 has 20 tokens (global
// positions 0-19), req1 has 15 tokens (global positions 20-34) -- each with its OWN causal window
// (via swa_indices, hand-built to only ever reference physical positions inside its own request)
// and its OWN rotary position sequence (reset to 0 at each request's first token, mirroring
// Dsv4Mqa::Forward's per-request rotary_pos_host loop). The reference path runs the fused Forward
// over all 35 rows with this multi-request-aware metadata. The CP-style path writes all 35 rows via
// ForwardWriteOnly, then scatters to cp_rank=0's actual PartitionZigzag(cp_size=2) local rows for
// this exact two-request batch -- {0..4,15..19} from req0's low/high chunk, {20..23,32..34} from
// req1's low/high chunk, i.e. 17 rows whose global order INTERLEAVES both requests' chunks -- before
// calling ForwardAttendOnly. If the kernels internally assume a single contiguous request (e.g. any
// masking/position logic beyond what swa_indices explicitly encodes), this scattered multi-request
// order should expose it as a mismatch against the reference; if the kernels are purely
// index-driven, the two paths must still agree exactly.
TEST_F(LayerTest, FlashDsv4AttentionLayerCPMultiRequestZigzagTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!IsHopper()) {
    GTEST_SKIP() << "FlashDsv4AttentionLayer's TYPE_FP8_DS_MLA path needs the FlashMLA/sparse-MLA kernels, which "
                 << "are only built for SM90/90a; see FlashDsv4AttentionLayerCPZigzagScatterTest's skip comment.";
  }
  constexpr int kNumHeads = 32;
  constexpr int kQkRopeHeadDim = 64;
  constexpr int kQkNopeHeadDim = 448;
  constexpr int kHeadDim = kQkRopeHeadDim + kQkNopeHeadDim;
  constexpr int kBlockTokenNum = 64;
  constexpr int kMaxPositionEmbeddings = 2048;
  constexpr int kMaxNumHeads = 64;
  constexpr uint32_t kCompressRatio = 0;
  constexpr int kSwaSize = 128;

  // Two concatenated requests: req0 = [0,20), req1 = [20,35).
  constexpr int kReq0Len = 20;
  constexpr int kReq1Len = 15;
  constexpr int kTokenNum = kReq0Len + kReq1Len;
  auto ReqStart = [&](int global_row) { return global_row < kReq0Len ? 0 : kReq0Len; };

  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.attn_backend_config.block_token_num = kBlockTokenNum;
  runtime_config.max_step_token_num = 128;
  runtime_config.max_batch_size = 4;

  auto ToBf16 = [](float f) -> uint16_t {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
  };
  auto ToFloat = [](uint16_t bits16) {
    uint32_t bits = static_cast<uint32_t>(bits16) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };

  Tensor cos_sin_cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(kQkRopeHeadDim)});

  std::vector<std::any> params = {
      QuantMode::QUANT_NONE,
      1e-6f,
      false,
      0,
      1,
      kMaxPositionEmbeddings,
      kNumHeads,
      1,
      static_cast<uint32_t>(kHeadDim),
      kNumHeads * kHeadDim,
      static_cast<size_t>(1),
      TYPE_FP8_DS_MLA,
      1.0f,
      1.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      10000.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      static_cast<uint32_t>(kQkNopeHeadDim),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(kHeadDim),
      false,
      PositionEncoding::ROPE,
      std::any(cos_sin_cache.GetPtr<void>()),
      RoPEScalingFactor{.use_deepseek_rope = true},
      static_cast<int>(runtime_config.max_batch_size),
      static_cast<size_t>(0),
      0.0f,
      static_cast<size_t>(0),
      true,
      Tensor(),
      false,
      kCompressRatio,
  };

  FlashDsv4AttentionLayer layer;
  ASSERT_TRUE(layer.Init(params, runtime_config, context_, 0).OK());
  auto workspace = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                            std::vector<size_t>{layer.GetWorkspaceSize()});
  layer.SetWorkspaceBuffer(workspace);

  GatherFirstDimLayer gather_layer;
  ASSERT_TRUE(gather_layer.Init({}, runtime_config, context_, 0).OK());

  std::vector<uint16_t> q_host(kTokenNum * kNumHeads * kHeadDim);
  for (size_t i = 0; i < q_host.size(); ++i) q_host[i] = ToBf16(0.01f * static_cast<float>((i % 97) - 48));
  std::vector<uint16_t> kv_host(kTokenNum * kHeadDim);
  for (size_t i = 0; i < kv_host.size(); ++i) kv_host[i] = ToBf16(0.02f * static_cast<float>((i % 61) - 30));

  std::vector<int32_t> raw_out_loc_host(kTokenNum);
  for (int i = 0; i < kTokenNum; ++i) raw_out_loc_host[i] = i;

  // Per-request causal window: row i's window only ever references physical positions j with
  // ReqStart(j) == ReqStart(i) -- i.e. never crosses into the other request's tokens -- matching
  // production's real per-request SWA scoping (kSwaSize=128 dwarfs both toy request lengths here,
  // so in production this same non-bleeding property holds purely because the window is wider than
  // either request; this test instead enforces it explicitly via the index construction itself, to
  // isolate whether the KERNEL respects request-scoped indices it's given -- not whether the window
  // math happens to be large enough).
  std::vector<int32_t> swa_indices_host(kTokenNum * kSwaSize, -1);
  for (int i = 0; i < kTokenNum; ++i) {
    const int req_start = ReqStart(i);
    const int local_i = i - req_start;
    for (int j = req_start; j <= i; ++j) {
      const int local_j = j - req_start;
      swa_indices_host[i * kSwaSize + (kSwaSize - 1 - local_i + local_j)] = raw_out_loc_host[j];
    }
  }
  Tensor swa_indices_full(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                          {static_cast<size_t>(kTokenNum), static_cast<size_t>(kSwaSize)});
  Memcpy(swa_indices_full.GetPtr<void>(), swa_indices_host.data(), swa_indices_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  Tensor attn_sink(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                   {static_cast<size_t>(kNumHeads), static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> attn_sink_host(kNumHeads * kHeadDim, 0.0f);
    for (int h = 0; h < kNumHeads; ++h) attn_sink_host[h * kHeadDim] = 0.05f * static_cast<float>((h % 7) - 3);
    Memcpy(attn_sink.GetPtr<void>(), attn_sink_host.data(), attn_sink_host.size() * sizeof(float),
           MEMCPY_HOST_TO_DEVICE);
  }

  constexpr size_t kQuantBlockSize = 64;
  const size_t per_token_bytes = kQkNopeHeadDim * 1 + (kQkNopeHeadDim / kQuantBlockSize + 1) * 1 + kQkRopeHeadDim * 2;
  const size_t swa_block_size_bytes = per_token_bytes * kBlockTokenNum;
  constexpr int64_t kNumBlocks = 4;
  auto make_pool_and_ptr_tensor = [&]() {
    auto pool = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                         std::vector<size_t>{static_cast<size_t>(kNumBlocks) * swa_block_size_bytes});
    Memset(pool->GetPtr<void>(), 0, pool->GetTotalBytes());
    Tensor ptr_tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(3)});
    int64_t* i64 = ptr_tensor.GetPtr<int64_t>();
    i64[0] = kNumBlocks;
    i64[1] = static_cast<int64_t>(swa_block_size_bytes);
    reinterpret_cast<void**>(i64)[2] = pool->GetPtr<void>();
    return std::make_pair(pool, ptr_tensor);
  };

  // Per-request rotary position: resets to 0 at each request's first token (mirrors
  // Dsv4Mqa::Forward's `for each req: for p in [prefix_len, seq_len): push p` loop -- CP never
  // splits the Request object, so each request's own RoPE angles are always request-relative).
  std::vector<int64_t> rotary_pos_full_host(kTokenNum);
  for (int i = 0; i < kTokenNum; ++i) rotary_pos_full_host[i] = i - ReqStart(i);

  // ── Reference: fused ForwardT over the full 35-row two-request batch. ──
  auto [pool_ref, layer_swa_ptr_ref] = make_pool_and_ptr_tensor();
  Tensor q_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor kv_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
  Memcpy(q_ref.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(kv_ref.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Tensor rotary_pos_full(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTokenNum)});
  Memcpy(rotary_pos_full.GetPtr<void>(), rotary_pos_full_host.data(), rotary_pos_full_host.size() * sizeof(int64_t),
         MEMCPY_HOST_TO_DEVICE);
  Tensor raw_out_loc(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kTokenNum)});
  Memcpy(raw_out_loc.GetPtr<void>(), raw_out_loc_host.data(), raw_out_loc_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);
  Tensor tile_sched_meta_ref(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, 1)),
       static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta_ref.shape[2] = 0;
  Tensor num_splits_ref(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(2)});

  Dsv4AttentionInputs ref_inputs;
  ref_inputs.rotary_embedding_pos = &rotary_pos_full;
  ref_inputs.q = &q_ref;
  ref_inputs.kv = &kv_ref;
  ref_inputs.layer_swa_kv_cache = &layer_swa_ptr_ref;
  ref_inputs.tile_scheduler_metadata = &tile_sched_meta_ref;
  ref_inputs.num_splits = &num_splits_ref;
  ref_inputs.attn_sink = &attn_sink;
  ref_inputs.raw_out_loc = &raw_out_loc;
  ref_inputs.swa_indices = &swa_indices_full;
  Tensor output_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                    {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.Forward(ref_inputs, &output_ref).OK());

  // ── CP-style path: write ALL 35 rows, then ScatterToLocal cp_rank=0's real PartitionZigzag(cp_size=2)
  // local rows for THIS two-request batch: req0's low chunk [0,5) + high chunk [15,20), then req1's
  // low chunk [20,24) + high chunk [32,35) -- hand-derived from CpCoordinator::PartitionZigzag's
  // formula (num_chunks=4, base=len/4, remainder to the lowest-indexed chunks), matching the exact
  // computation already verified bit-exact against production logs for the real failing batch. ──
  auto [pool_cp, layer_swa_ptr_cp] = make_pool_and_ptr_tensor();
  Tensor q_cp(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
              {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor kv_cp(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
  Memcpy(q_cp.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(kv_cp.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);

  Dsv4AttentionInputs write_inputs;
  write_inputs.rotary_embedding_pos = &rotary_pos_full;
  write_inputs.q = &q_cp;
  write_inputs.kv = &kv_cp;
  write_inputs.layer_swa_kv_cache = &layer_swa_ptr_cp;
  write_inputs.raw_out_loc = &raw_out_loc;
  Tensor expanded_q_full(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                         {static_cast<size_t>(kTokenNum), static_cast<size_t>(kMaxNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.ForwardWriteOnly(write_inputs, &expanded_q_full).OK());

  std::vector<int32_t> local_abs_positions_host;
  for (int i = 0; i < 5; ++i) local_abs_positions_host.push_back(i);    // req0 low chunk [0,5)
  for (int i = 15; i < 20; ++i) local_abs_positions_host.push_back(i);  // req0 high chunk [15,20)
  for (int i = 20; i < 24; ++i) local_abs_positions_host.push_back(i);  // req1 low chunk [20,24)
  for (int i = 32; i < 35; ++i) local_abs_positions_host.push_back(i);  // req1 high chunk [32,35)
  const int kLocalRows = static_cast<int>(local_abs_positions_host.size());
  ASSERT_EQ(kLocalRows, 17);
  Tensor local_abs_positions(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kLocalRows)});
  Memcpy(local_abs_positions.GetPtr<void>(), local_abs_positions_host.data(), kLocalRows * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  Tensor local_expanded_q(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                          {static_cast<size_t>(kLocalRows), static_cast<size_t>(kMaxNumHeads * kHeadDim)});
  ASSERT_TRUE(gather_layer.Forward(&expanded_q_full, &local_abs_positions, &local_expanded_q).OK());

  Tensor local_swa_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                           {static_cast<size_t>(kLocalRows), static_cast<size_t>(kSwaSize)});
  ASSERT_TRUE(gather_layer.Forward(&swa_indices_full, &local_abs_positions, &local_swa_indices).OK());

  std::vector<int64_t> local_rotary_host(kLocalRows);
  for (int i = 0; i < kLocalRows; ++i) local_rotary_host[i] = rotary_pos_full_host[local_abs_positions_host[i]];
  Tensor local_rotary(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kLocalRows)});
  Memcpy(local_rotary.GetPtr<void>(), local_rotary_host.data(), kLocalRows * sizeof(int64_t), MEMCPY_HOST_TO_DEVICE);

  Tensor tile_sched_meta_cp(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, 1)),
       static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta_cp.shape[2] = 0;
  Tensor num_splits_cp(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(2)});

  Dsv4AttentionInputs attend_inputs;
  attend_inputs.rotary_embedding_pos = &local_rotary;
  attend_inputs.layer_swa_kv_cache = &layer_swa_ptr_cp;
  attend_inputs.tile_scheduler_metadata = &tile_sched_meta_cp;
  attend_inputs.num_splits = &num_splits_cp;
  attend_inputs.attn_sink = &attn_sink;
  attend_inputs.swa_indices = &local_swa_indices;
  Tensor output_local(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                      {static_cast<size_t>(kLocalRows), static_cast<size_t>(kNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.ForwardAttendOnly(attend_inputs, local_expanded_q, &output_local).OK());

  StreamSynchronize(context_->device->GetPrimaryComputeStream());
  const size_t row_elems = static_cast<size_t>(kNumHeads) * kHeadDim;
  std::vector<uint16_t> ref_host(kTokenNum * row_elems), local_host(kLocalRows * row_elems);
  Memcpy(ref_host.data(), output_ref.GetPtr<void>(), ref_host.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(local_host.data(), output_local.GetPtr<void>(), local_host.size() * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  int mismatch_count = 0;
  for (int r = 0; r < kLocalRows; ++r) {
    const int global_row = local_abs_positions_host[r];
    for (size_t c = 0; c < row_elems; ++c) {
      const uint16_t expect = ref_host[global_row * row_elems + c];
      const uint16_t got = local_host[r * row_elems + c];
      if (expect != got) {
        ++mismatch_count;
        if (mismatch_count <= 5) {
          KLLM_LOG_ERROR << fmt::format(
              "MULTIREQ ZIGZAG mismatch at local_row={} (global_row={}, req_start={}) col={}: full-attend={} "
              "zigzag-attend={}",
              r, global_row, ReqStart(global_row), c, ToFloat(expect), ToFloat(got));
        }
      }
    }
  }
  EXPECT_EQ(mismatch_count, 0) << "two-request (20+15 tokens) CP-zigzag 17-local-row attend diverges from the "
                               << "same rows of the full multi-request attend on " << mismatch_count << "/"
                               << (kLocalRows * row_elems) << " elements";
#  endif
}

TEST_F(LayerTest, FlashDsv4AttentionLayerFp8SwapAbEquivalenceTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!IsHopper()) {
    GTEST_SKIP() << "SwapAB sparse MLA test requires SM90/90a.";
  }
  constexpr int kNumHeads = 16;
  constexpr int kQkRopeHeadDim = 64;
  constexpr int kQkNopeHeadDim = 448;
  constexpr int kHeadDim = kQkRopeHeadDim + kQkNopeHeadDim;
  constexpr int kBlockTokenNum = 64;
  constexpr uint32_t kCompressRatio = 2;
  constexpr int kCompressedBlockTokenNum = kBlockTokenNum / kCompressRatio;
  constexpr int kMaxPositionEmbeddings = 2048;
  constexpr int kTokenNum = 24;
  constexpr int kMinNumHeads = 64;
  constexpr int kSwaTopk = 128;
  constexpr int kExtraTopk = 64;

  const size_t swa_block_bytes = static_cast<size_t>(kBlockTokenNum) * kHeadDim;
  const size_t extra_block_bytes = static_cast<size_t>(kCompressedBlockTokenNum) * kHeadDim;

  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.attn_backend_config.block_token_num = kBlockTokenNum;
  runtime_config.attn_backend_config.block_size = extra_block_bytes;
  runtime_config.max_step_token_num = 128;
  runtime_config.max_batch_size = 4;

  auto ToBf16 = [](float f) -> uint16_t {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
  };
  auto ToFloat = [](uint16_t bits16) {
    uint32_t bits = static_cast<uint32_t>(bits16) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };

  Tensor cos_sin_cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(kQkRopeHeadDim)});
  std::vector<std::any> params = {
      QuantMode::QUANT_NONE,
      1e-6f,
      false,
      0,
      1,
      kMaxPositionEmbeddings,
      kNumHeads,
      1,
      static_cast<uint32_t>(kHeadDim),
      kNumHeads * kHeadDim,
      static_cast<size_t>(1),
      TYPE_FP8_E4M3,
      1.0f,
      1.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      10000.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      static_cast<uint32_t>(kQkNopeHeadDim),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(kHeadDim),
      false,
      PositionEncoding::ROPE,
      std::any(cos_sin_cache.GetPtr<void>()),
      RoPEScalingFactor{.use_deepseek_rope = true},
      static_cast<int>(runtime_config.max_batch_size),
      static_cast<size_t>(0),
      0.0f,
      static_cast<size_t>(0),
      true,
      Tensor(),
      false,
      kCompressRatio,
  };

  FlashDsv4AttentionLayer layer;
  ASSERT_TRUE(layer.Init(params, runtime_config, context_, 0).OK());
  const size_t ws_bytes = layer.GetWorkspaceSize();
  auto workspace = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{ws_bytes});
  layer.SetWorkspaceBuffer(workspace);

  std::vector<uint16_t> q_host(kTokenNum * kNumHeads * kHeadDim);
  for (size_t i = 0; i < q_host.size(); ++i) {
    q_host[i] = ToBf16(0.02f * static_cast<float>(static_cast<int>(i % 73) - 36));
  }
  std::vector<uint16_t> kv_host(kTokenNum * kHeadDim);
  for (size_t i = 0; i < kv_host.size(); ++i) {
    kv_host[i] = ToBf16(0.03f * static_cast<float>(static_cast<int>(i % 59) - 29));
  }

  Tensor q_dev(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor kv_dev(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
  Memcpy(q_dev.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(kv_dev.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);

  std::vector<int64_t> rotary_pos_host(kTokenNum);
  std::vector<int32_t> raw_out_loc_host(kTokenNum);
  for (int i = 0; i < kTokenNum; ++i) {
    rotary_pos_host[i] = i;
    raw_out_loc_host[i] = i;
  }
  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTokenNum)});
  Tensor raw_out_loc(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kTokenNum)});
  Memcpy(rotary_pos.GetPtr<void>(), rotary_pos_host.data(), rotary_pos_host.size() * sizeof(int64_t),
         MEMCPY_HOST_TO_DEVICE);
  Memcpy(raw_out_loc.GetPtr<void>(), raw_out_loc_host.data(), raw_out_loc_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  std::vector<int32_t> swa_indices_host(kTokenNum * kSwaTopk, -1);
  std::vector<int32_t> extra_indices_host(kTokenNum * kExtraTopk, -1);
  for (int i = 0; i < kTokenNum; ++i) {
    for (int j = 0; j <= i; ++j) {
      swa_indices_host[i * kSwaTopk + (kSwaTopk - 1 - i + j)] = j;
    }
    const int comp_len = i / static_cast<int>(kCompressRatio);
    for (int j = 0; j < comp_len; ++j) {
      extra_indices_host[i * kExtraTopk + j] = j;
    }
  }
  Tensor swa_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {static_cast<size_t>(kTokenNum), static_cast<size_t>(kSwaTopk)});
  Tensor extra_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                       {static_cast<size_t>(kTokenNum), static_cast<size_t>(kExtraTopk)});
  Memcpy(swa_indices.GetPtr<void>(), swa_indices_host.data(), swa_indices_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);
  Memcpy(extra_indices.GetPtr<void>(), extra_indices_host.data(), extra_indices_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  Tensor attn_sink(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                   {static_cast<size_t>(kNumHeads), static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> sink_host(kNumHeads * kHeadDim, 0.0f);
    for (int h = 0; h < kNumHeads; ++h) sink_host[h * kHeadDim] = 0.04f * static_cast<float>((h % 5) - 2);
    Memcpy(attn_sink.GetPtr<void>(), sink_host.data(), sink_host.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE);
  }

  constexpr int64_t kNumBlocks = 4;
  Tensor swa_pool(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                  {static_cast<size_t>(kNumBlocks) * swa_block_bytes});
  Memset(swa_pool.GetPtr<void>(), 0, swa_pool.GetTotalBytes());
  Tensor swa_ptr_tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(3)});
  swa_ptr_tensor.GetPtr<int64_t>()[0] = kNumBlocks;
  swa_ptr_tensor.GetPtr<int64_t>()[1] = static_cast<int64_t>(swa_block_bytes);
  reinterpret_cast<void**>(swa_ptr_tensor.GetPtr<int64_t>())[2] = swa_pool.GetPtr<void>();

  Tensor extra_pool(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                    {static_cast<size_t>(kNumBlocks) * extra_block_bytes});
  {
    std::vector<uint8_t> extra_host(extra_pool.GetTotalBytes());
    for (size_t i = 0; i < extra_host.size(); ++i) {
      // Deterministic valid small positive/negative fp8_e4m3 encodings (avoid NaN 0x7f/0xff)
      extra_host[i] = static_cast<uint8_t>((i % 32) + ((i % 3 == 0) ? 0x80 : 0x20));
    }
    Memcpy(extra_pool.GetPtr<void>(), extra_host.data(), extra_host.size(), MEMCPY_HOST_TO_DEVICE);
  }
  Tensor extra_ptr_tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(3)});
  extra_ptr_tensor.GetPtr<int64_t>()[0] = kNumBlocks;
  reinterpret_cast<void**>(extra_ptr_tensor.GetPtr<int64_t>())[1] = extra_pool.GetPtr<void>();
  reinterpret_cast<void**>(extra_ptr_tensor.GetPtr<int64_t>())[2] = nullptr;

  Tensor tile_sched_meta_swap(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, 1)),
       static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta_swap.shape[2] = 0;
  Tensor num_splits_swap(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(2)});

  Dsv4AttentionInputs inputs;
  inputs.rotary_embedding_pos = &rotary_pos;
  inputs.q = &q_dev;
  inputs.kv = &kv_dev;
  inputs.layer_swa_kv_cache = &swa_ptr_tensor;
  inputs.tile_scheduler_metadata = &tile_sched_meta_swap;
  inputs.num_splits = &num_splits_swap;
  inputs.attn_sink = &attn_sink;
  inputs.raw_out_loc = &raw_out_loc;
  inputs.swa_indices = &swa_indices;
  inputs.layer_extra_kv_cache = &extra_ptr_tensor;
  inputs.extra_indices = &extra_indices;

  Tensor out_swap(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.Forward(inputs, &out_swap).OK());

  // Also test split ForwardWriteOnly + ForwardAttendOnly under SwapAB
  Tensor expanded_q_fp8(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                        {static_cast<size_t>(kTokenNum), static_cast<size_t>(kMinNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.ForwardWriteOnly(inputs, &expanded_q_fp8).OK());
  Tensor tile_sched_meta_split(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, 1)),
       static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta_split.shape[2] = 0;
  Tensor num_splits_split(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(2)});
  inputs.tile_scheduler_metadata = &tile_sched_meta_split;
  inputs.num_splits = &num_splits_split;
  Tensor out_split(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                   {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.ForwardAttendOnly(inputs, expanded_q_fp8, &out_split).OK());

  // Non-SwapAB direct reference on identical quantized Q and KV pools
  Tensor tile_sched_meta_ref(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, 1)),
       static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta_ref.shape[2] = 0;
  Tensor num_splits_ref(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(2)});
  Tensor ref_ws(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {ws_bytes});
  Tensor out_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                 {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  auto stream = context_->device->GetPrimaryComputeStream().Get();
  const float kSoftmaxScale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3,
                                                       false>(
      expanded_q_fp8.GetPtr<void>(), swa_pool.GetPtr<uint8_t>(), swa_indices.GetPtr<int>(),
      tile_sched_meta_ref.GetPtr<int>(), num_splits_ref.GetPtr<int>(), false, /*batch_size*/ 1, kTokenNum,
      kNumHeads, kHeadDim, kNumBlocks, kBlockTokenNum, /*num_heads_k*/ 1, static_cast<int>(swa_block_bytes),
      kSwaTopk, kHeadDim, kSoftmaxScale, stream, ref_ws.GetPtr<float>(), out_ref.GetPtr<bfloat16>(), nullptr,
      attn_sink.GetPtr<float>(), extra_pool.GetPtr<uint8_t>(), extra_indices.GetPtr<int>(), nullptr, kNumBlocks,
      kCompressedBlockTokenNum, kExtraTopk, static_cast<int>(extra_block_bytes));
  llm_kernels::nvidia::fused_qk_rope(
      out_ref.GetPtr<bfloat16>() + kQkNopeHeadDim, nullptr, cos_sin_cache.GetPtr<bfloat16>(),
      rotary_pos.GetPtr<int64_t>(), static_cast<int64_t>(kNumHeads * kHeadDim) * sizeof(bfloat16), 0,
      static_cast<int64_t>(kHeadDim) * sizeof(bfloat16), 0, kNumHeads, 0u, kTokenNum, stream, /*inverse=*/true);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  const size_t total_elems = static_cast<size_t>(kTokenNum) * kNumHeads * kHeadDim;
  std::vector<uint16_t> swap_h(total_elems), split_h(total_elems), ref_h(total_elems);
  Memcpy(swap_h.data(), out_swap.GetPtr<void>(), total_elems * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(split_h.data(), out_split.GetPtr<void>(), total_elems * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(ref_h.data(), out_ref.GetPtr<void>(), total_elems * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  double dot = 0.0, n_swap = 0.0, n_ref = 0.0, max_diff = 0.0;
  int split_mismatch = 0;
  for (size_t i = 0; i < total_elems; ++i) {
    if (swap_h[i] != split_h[i]) ++split_mismatch;
    double a = ToFloat(swap_h[i]), b = ToFloat(ref_h[i]);
    ASSERT_TRUE(std::isfinite(a) && std::isfinite(b));
    max_diff = std::max(max_diff, std::abs(a - b));
    dot += a * b;
    n_swap += a * a;
    n_ref += b * b;
  }
  const double cos_sim = dot / (std::sqrt(n_swap) * std::sqrt(n_ref));
  EXPECT_EQ(split_mismatch, 0);
  EXPECT_LT(max_diff, 1e-2);
  EXPECT_GT(cos_sim, 0.9999);
#  endif
}

TEST_F(LayerTest, DirectSwapAbVsNonSwapAbKernelIsolationTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!IsHopper()) GTEST_SKIP();
  constexpr int kB = 4, kH = 16, kD = 512, kBlkTok = 64, kBlocks = 4, kTopk = 128, kExtraTopk = 64;
  auto stream = context_->device->GetPrimaryComputeStream().Get();
  auto ToFloat = [](uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  for (int use_extra : {0, 1}) {
    for (int sq : {1, 8}) {
      int b = (sq == 1) ? kB : 1;
      int ntok = b * sq;
      Tensor q(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {size_t(ntok * kH * kD)});
      Tensor kv(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {size_t(kBlocks * kBlkTok * kD)});
      Tensor ekv(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {size_t(kBlocks * 32 * kD)});
      std::vector<uint8_t> qh(ntok * kH * kD, 0x38);                  // 1.0 in fp8_e4m3
      std::vector<uint8_t> kvh(kBlocks * kBlkTok * kD, 0x30);       // 0.5 in fp8_e4m3
      std::vector<uint8_t> ekvh(kBlocks * 32 * kD, 0x34);           // 0.75 in fp8_e4m3
      Memcpy(q.GetPtr<void>(), qh.data(), qh.size(), MEMCPY_HOST_TO_DEVICE);
      Memcpy(kv.GetPtr<void>(), kvh.data(), kvh.size(), MEMCPY_HOST_TO_DEVICE);
      Memcpy(ekv.GetPtr<void>(), ekvh.data(), ekvh.size(), MEMCPY_HOST_TO_DEVICE);
      std::vector<int32_t> idxh(ntok * kTopk, -1), eidxh(ntok * kExtraTopk, -1);
      for (int t = 0; t < ntok; ++t) {
        for (int j = 0; j < 16; ++j) idxh[t * kTopk + j] = (t * 8 + j) % 128;
        for (int j = 0; j < 16; ++j) eidxh[t * kExtraTopk + j] = (t * 4 + j) % 64;
      }
      Tensor idx(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {size_t(ntok), size_t(kTopk)});
      Tensor eidx(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {size_t(ntok), size_t(kExtraTopk)});
      Memcpy(idx.GetPtr<void>(), idxh.data(), idxh.size() * 4, MEMCPY_HOST_TO_DEVICE);
      Memcpy(eidx.GetPtr<void>(), eidxh.data(), eidxh.size() * 4, MEMCPY_HOST_TO_DEVICE);
      Tensor sink(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {size_t(kH)});
      std::vector<float> sinkh(kH, 0.1f);
      Memcpy(sink.GetPtr<void>(), sinkh.data(), sinkh.size() * 4, MEMCPY_HOST_TO_DEVICE);
      size_t meta_w = llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t);
      size_t meta_h = llm_kernels::nvidia::GetNumSmParts(kH, sq);
      Tensor m1(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {meta_h, meta_w});
      Tensor m2(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {meta_h, meta_w});
      Tensor s1(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {size_t(b + 1)});
      Tensor s2(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {size_t(b + 1)});
      Tensor ws(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {size_t(64 * 1024 * 1024)});
      Tensor out1(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {size_t(ntok * kH * kD)});
      Tensor out2(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {size_t(ntok * kH * kD)});
      llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<bfloat16, uint8_t,
                                                           llm_kernels::utils::KVCacheType::kFp8E4M3, false>(
          q.GetPtr<void>(), kv.GetPtr<uint8_t>(), idx.GetPtr<int>(), m1.GetPtr<int>(), s1.GetPtr<int>(), false,
          b, sq, kH, kD, kBlocks, kBlkTok, 1, kBlkTok * kD, kTopk, kD, 0.044194f, stream, ws.GetPtr<float>(),
          out1.GetPtr<bfloat16>(), nullptr, sink.GetPtr<float>(),
          use_extra ? ekv.GetPtr<uint8_t>() : nullptr, use_extra ? eidx.GetPtr<int>() : nullptr, nullptr,
          use_extra ? kBlocks : 0, use_extra ? 32 : 0, use_extra ? kExtraTopk : 0, use_extra ? 32 * kD : -1);
      llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<bfloat16, uint8_t,
                                                           llm_kernels::utils::KVCacheType::kFp8E4M3, true>(
          q.GetPtr<void>(), kv.GetPtr<uint8_t>(), idx.GetPtr<int>(), m2.GetPtr<int>(), s2.GetPtr<int>(), false,
          b, sq, kH, kD, kBlocks, kBlkTok, 1, kBlkTok * kD, kTopk, kD, 0.044194f, stream, ws.GetPtr<float>(),
          out2.GetPtr<bfloat16>(), nullptr, sink.GetPtr<float>(),
          use_extra ? ekv.GetPtr<uint8_t>() : nullptr, use_extra ? eidx.GetPtr<int>() : nullptr, nullptr,
          use_extra ? kBlocks : 0, use_extra ? 32 : 0, use_extra ? kExtraTopk : 0, use_extra ? 32 * kD : -1);
      StreamSynchronize(context_->device->GetPrimaryComputeStream());
      std::vector<uint16_t> h1(ntok * kH * kD), h2(ntok * kH * kD);
      Memcpy(h1.data(), out1.GetPtr<void>(), h1.size() * 2, MEMCPY_DEVICE_TO_HOST);
      Memcpy(h2.data(), out2.GetPtr<void>(), h2.size() * 2, MEMCPY_DEVICE_TO_HOST);
      double md = 0;
      for (size_t i = 0; i < h1.size(); ++i) {
        md = std::max(md, std::abs(static_cast<double>(ToFloat(h1[i])) - ToFloat(h2[i])));
      }
      EXPECT_LT(md, 1e-2);
    }
  }
#  endif
}

TEST_F(LayerTest, PagedDsv4AttentionLayerFp8SwapAbEquivalenceTest) {
#  ifndef ENABLE_CUDA
  GTEST_SKIP();
#  else
  if (!IsHopper()) {
    GTEST_SKIP() << "SwapAB sparse MLA test requires SM90/90a.";
  }
  constexpr int kNumHeads = 16;
  constexpr int kQkRopeHeadDim = 64;
  constexpr int kQkNopeHeadDim = 448;
  constexpr int kHeadDim = kQkRopeHeadDim + kQkNopeHeadDim;
  constexpr int kBlockTokenNum = 64;
  constexpr uint32_t kCompressRatio = 2;
  constexpr int kCompressedBlockTokenNum = kBlockTokenNum / kCompressRatio;
  constexpr int kMaxPositionEmbeddings = 2048;
  constexpr int kBatchSize = 4;
  constexpr int kQSeqLen = 1;
  constexpr int kTokenNum = kBatchSize * kQSeqLen;
  constexpr int kSwaTopk = 128;
  constexpr int kExtraTopk = 64;

  const size_t swa_block_bytes = static_cast<size_t>(kBlockTokenNum) * kHeadDim;
  const size_t extra_block_bytes = static_cast<size_t>(kCompressedBlockTokenNum) * kHeadDim;

  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.attn_backend_config.block_token_num = kBlockTokenNum;
  runtime_config.attn_backend_config.block_size = extra_block_bytes;
  runtime_config.max_step_token_num = 128;
  runtime_config.max_batch_size = 8;

  auto ToBf16 = [](float f) -> uint16_t {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
  };
  auto ToFloat = [](uint16_t bits16) {
    uint32_t bits = static_cast<uint32_t>(bits16) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };

  Tensor cos_sin_cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(kMaxPositionEmbeddings), static_cast<size_t>(kQkRopeHeadDim)});
  std::vector<std::any> params = {
      QuantMode::QUANT_NONE,
      1e-6f,
      false,
      0,
      1,
      kMaxPositionEmbeddings,
      kNumHeads,
      1,
      static_cast<uint32_t>(kHeadDim),
      kNumHeads * kHeadDim,
      static_cast<size_t>(1),
      TYPE_FP8_E4M3,
      1.0f,
      1.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      10000.0f,
      static_cast<uint32_t>(kQkRopeHeadDim),
      static_cast<uint32_t>(kQkNopeHeadDim),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(0),
      static_cast<uint32_t>(kHeadDim),
      false,
      PositionEncoding::ROPE,
      std::any(cos_sin_cache.GetPtr<void>()),
      RoPEScalingFactor{.use_deepseek_rope = true},
      static_cast<int>(runtime_config.max_batch_size),
      static_cast<size_t>(0),
      0.0f,
      static_cast<size_t>(0),
      true,
      Tensor(),
      false,
      kCompressRatio,
  };

  PagedDsv4AttentionLayer layer;
  ASSERT_TRUE(layer.Init(params, runtime_config, context_, 0).OK());
  const size_t ws_bytes = std::max<size_t>(layer.GetWorkspaceSize(), 32u * 1024u * 1024u);
  auto workspace = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, std::vector<size_t>{ws_bytes});
  layer.SetWorkspaceBuffer(workspace);

  std::vector<uint16_t> q_host(kTokenNum * kNumHeads * kHeadDim);
  for (size_t i = 0; i < q_host.size(); ++i) {
    q_host[i] = ToBf16(0.02f * static_cast<float>(static_cast<int>(i % 73) - 36));
  }
  std::vector<uint16_t> kv_host(kTokenNum * kHeadDim);
  for (size_t i = 0; i < kv_host.size(); ++i) {
    kv_host[i] = ToBf16(0.03f * static_cast<float>(static_cast<int>(i % 59) - 29));
  }

  Tensor q_dev(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  Tensor kv_dev(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(kTokenNum), static_cast<size_t>(kHeadDim)});
  Memcpy(q_dev.GetPtr<void>(), q_host.data(), q_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  Memcpy(kv_dev.GetPtr<void>(), kv_host.data(), kv_host.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);

  std::vector<int64_t> rotary_pos_host = {10, 25, 42, 60};
  std::vector<int32_t> raw_out_loc_host = {10, 25, 42, 60};
  Tensor rotary_pos(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, {static_cast<size_t>(kTokenNum)});
  Tensor raw_out_loc(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kTokenNum)});
  Memcpy(rotary_pos.GetPtr<void>(), rotary_pos_host.data(), rotary_pos_host.size() * sizeof(int64_t),
         MEMCPY_HOST_TO_DEVICE);
  Memcpy(raw_out_loc.GetPtr<void>(), raw_out_loc_host.data(), raw_out_loc_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  std::vector<int32_t> swa_indices_host(kTokenNum * kSwaTopk, -1);
  std::vector<int32_t> extra_indices_host(kTokenNum * kExtraTopk, -1);
  for (int b = 0; b < kBatchSize; ++b) {
    for (int j = 0; j < 16; ++j) swa_indices_host[b * kSwaTopk + j] = (b * 16 + j) % 64;
    for (int j = 0; j < 16; ++j) extra_indices_host[b * kExtraTopk + j] = (b * 8 + j) % 64;
  }
  Tensor swa_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                     {static_cast<size_t>(kTokenNum), static_cast<size_t>(kSwaTopk)});
  Tensor extra_indices(MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
                       {static_cast<size_t>(kTokenNum), static_cast<size_t>(kExtraTopk)});
  Memcpy(swa_indices.GetPtr<void>(), swa_indices_host.data(), swa_indices_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);
  Memcpy(extra_indices.GetPtr<void>(), extra_indices_host.data(), extra_indices_host.size() * sizeof(int32_t),
         MEMCPY_HOST_TO_DEVICE);

  Tensor attn_sink(MemoryLocation::LOCATION_DEVICE, TYPE_FP32,
                   {static_cast<size_t>(kNumHeads), static_cast<size_t>(kHeadDim)});
  {
    std::vector<float> sink_host(kNumHeads * kHeadDim, 0.0f);
    for (int h = 0; h < kNumHeads; ++h) sink_host[h * kHeadDim] = 0.04f * static_cast<float>((h % 5) - 2);
    Memcpy(attn_sink.GetPtr<void>(), sink_host.data(), sink_host.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE);
  }

  constexpr int64_t kNumBlocks = 4;
  Tensor swa_pool(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                  {static_cast<size_t>(kNumBlocks) * swa_block_bytes});
  {
    std::vector<uint8_t> swa_host(swa_pool.GetTotalBytes());
    for (size_t i = 0; i < swa_host.size(); ++i) {
      swa_host[i] = static_cast<uint8_t>((i % 32) + ((i % 5 == 0) ? 0x80 : 0x20));
    }
    Memcpy(swa_pool.GetPtr<void>(), swa_host.data(), swa_host.size(), MEMCPY_HOST_TO_DEVICE);
  }
  Tensor swa_ptr_tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(3)});
  swa_ptr_tensor.GetPtr<int64_t>()[0] = kNumBlocks;
  swa_ptr_tensor.GetPtr<int64_t>()[1] = static_cast<int64_t>(swa_block_bytes);
  reinterpret_cast<void**>(swa_ptr_tensor.GetPtr<int64_t>())[2] = swa_pool.GetPtr<void>();

  Tensor extra_pool(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                    {static_cast<size_t>(kNumBlocks) * extra_block_bytes});
  {
    std::vector<uint8_t> extra_host(extra_pool.GetTotalBytes());
    for (size_t i = 0; i < extra_host.size(); ++i) {
      extra_host[i] = static_cast<uint8_t>((i % 32) + ((i % 3 == 0) ? 0x80 : 0x20));
    }
    Memcpy(extra_pool.GetPtr<void>(), extra_host.data(), extra_host.size(), MEMCPY_HOST_TO_DEVICE);
  }
  Tensor extra_ptr_tensor(MemoryLocation::LOCATION_HOST, TYPE_INT64, {static_cast<size_t>(3)});
  extra_ptr_tensor.GetPtr<int64_t>()[0] = kNumBlocks;
  reinterpret_cast<void**>(extra_ptr_tensor.GetPtr<int64_t>())[1] = extra_pool.GetPtr<void>();
  reinterpret_cast<void**>(extra_ptr_tensor.GetPtr<int64_t>())[2] = nullptr;

  Tensor tile_sched_meta_swap(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, kQSeqLen)),
       static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta_swap.shape[2] = 0;
  Tensor num_splits_swap(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});

  Dsv4AttentionInputs inputs;
  inputs.rotary_embedding_pos = &rotary_pos;
  inputs.q = &q_dev;
  inputs.kv = &kv_dev;
  inputs.layer_swa_kv_cache = &swa_ptr_tensor;
  inputs.tile_scheduler_metadata = &tile_sched_meta_swap;
  inputs.num_splits = &num_splits_swap;
  inputs.attn_sink = &attn_sink;
  inputs.raw_out_loc = &raw_out_loc;
  inputs.swa_indices = &swa_indices;
  inputs.layer_extra_kv_cache = &extra_ptr_tensor;
  inputs.extra_indices = &extra_indices;

  Tensor out_swap(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                  {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  ASSERT_TRUE(layer.Forward(inputs, &out_swap).OK());

  // Produce quantized Q matching PagedDsv4AttentionLayer's InvokeFusedQNormRopeKVInsert
  Tensor quant_q_ref(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                     {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  auto stream = context_->device->GetPrimaryComputeStream().Get();
  llm_kernels::nvidia::InvokeFusedQNormRopeKVInsert<llm_kernels::utils::KVCacheType::kFp8E4M3>(
      q_dev.GetPtr<bfloat16>(), kv_dev.GetPtr<bfloat16>(), quant_q_ref.GetPtr<void>(), swa_pool.GetPtr<uint8_t>(),
      rotary_pos.GetPtr<int64_t>(), cos_sin_cache.GetPtr<bfloat16>(), raw_out_loc.GetPtr<int>(), 1e-6f, kTokenNum,
      kNumHeads, swa_block_bytes, /*page_bits*/ 6, /*q_head_norm*/ false, stream);

  Tensor tile_sched_meta_ref(
      MemoryLocation::LOCATION_DEVICE, TYPE_INT32,
      {static_cast<size_t>(llm_kernels::nvidia::GetNumSmParts(kNumHeads, kQSeqLen)),
       static_cast<size_t>(llm_kernels::nvidia::GetDecodingSchedMetaSize() / sizeof(int32_t)), 1});
  tile_sched_meta_ref.shape[2] = 0;
  Tensor num_splits_ref(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(kBatchSize + 1)});
  Tensor ref_ws(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, {ws_bytes});
  Tensor out_ref(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                 {static_cast<size_t>(kTokenNum), static_cast<size_t>(kNumHeads * kHeadDim)});
  const float kSoftmaxScale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  llm_kernels::nvidia::InvokeFlashSparseMlaWithKVCache<bfloat16, uint8_t, llm_kernels::utils::KVCacheType::kFp8E4M3,
                                                       false>(
      quant_q_ref.GetPtr<void>(), swa_pool.GetPtr<uint8_t>(), swa_indices.GetPtr<int>(),
      tile_sched_meta_ref.GetPtr<int>(), num_splits_ref.GetPtr<int>(), false, kBatchSize, kQSeqLen, kNumHeads,
      kHeadDim, kNumBlocks, kBlockTokenNum, /*num_heads_k*/ 1, static_cast<int>(swa_block_bytes), kSwaTopk, kHeadDim,
      kSoftmaxScale, stream, ref_ws.GetPtr<float>(), out_ref.GetPtr<bfloat16>(), nullptr, attn_sink.GetPtr<float>(),
      extra_pool.GetPtr<uint8_t>(), extra_indices.GetPtr<int>(), nullptr, kNumBlocks, kCompressedBlockTokenNum,
      kExtraTopk, static_cast<int>(extra_block_bytes));
  llm_kernels::nvidia::fused_qk_rope(
      out_ref.GetPtr<bfloat16>() + kQkNopeHeadDim, nullptr, cos_sin_cache.GetPtr<bfloat16>(),
      rotary_pos.GetPtr<int64_t>(), static_cast<int64_t>(kNumHeads * kHeadDim) * sizeof(bfloat16), 0,
      static_cast<int64_t>(kHeadDim) * sizeof(bfloat16), 0, kNumHeads, 0u, kTokenNum, stream, /*inverse=*/true);
  StreamSynchronize(context_->device->GetPrimaryComputeStream());

  const size_t total_elems = static_cast<size_t>(kTokenNum) * kNumHeads * kHeadDim;
  std::vector<uint16_t> swap_h(total_elems), ref_h(total_elems);
  Memcpy(swap_h.data(), out_swap.GetPtr<void>(), total_elems * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
  Memcpy(ref_h.data(), out_ref.GetPtr<void>(), total_elems * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);

  double dot = 0.0, n_swap = 0.0, n_ref = 0.0, max_diff = 0.0;
  for (size_t i = 0; i < total_elems; ++i) {
    double a = ToFloat(swap_h[i]), b = ToFloat(ref_h[i]);
    ASSERT_TRUE(std::isfinite(a) && std::isfinite(b));
    max_diff = std::max(max_diff, std::abs(a - b));
    dot += a * b;
    n_swap += a * a;
    n_ref += b * b;
  }
  const double cos_sim = dot / (std::sqrt(n_swap) * std::sqrt(n_ref));
  EXPECT_LT(max_diff, 5e-2);
  EXPECT_GT(cos_sim, 0.9999);
#  endif
}

#endif  // ENABLE_CUDA

#ifdef ENABLE_CUDA
TEST_F(LayerTest, FlashDsv4ThreePhaseNegativeContracts) {
  constexpr int kMaxPositionEmbeddings = 2048;
  constexpr int kTokenNum = 2;
  constexpr int kHeadDim = 512;
  constexpr int kQkRopeHeadDim = 64;

  runtime_config.inter_data_type = TYPE_BF16;
  runtime_config.attn_backend_config.block_token_num = 64;
  runtime_config.max_step_token_num = 128;
  runtime_config.max_batch_size = 4;

  Tensor cos_sin_cache(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       std::vector<size_t>{static_cast<size_t>(kMaxPositionEmbeddings),
                                           static_cast<size_t>(kQkRopeHeadDim)});
  auto make_layer = [&](int num_heads) {
    FlashDsv4AttentionLayer layer;
    std::vector<std::any> params = {
        QuantMode::QUANT_NONE, 1e-6f, false, 0, 1, kMaxPositionEmbeddings, num_heads, 1,
        static_cast<uint32_t>(kHeadDim), num_heads * kHeadDim, static_cast<size_t>(1), TYPE_FP8_E4M3, 1.0f, 1.0f,
        static_cast<uint32_t>(kQkRopeHeadDim), 10000.0f, static_cast<uint32_t>(kQkRopeHeadDim),
        static_cast<uint32_t>(kHeadDim), static_cast<uint32_t>(0), static_cast<uint32_t>(0),
        static_cast<uint32_t>(kHeadDim), false, PositionEncoding::ROPE, std::any(cos_sin_cache.GetPtr<void>()),
        RoPEScalingFactor{.use_deepseek_rope = true}, static_cast<int>(runtime_config.max_batch_size),
        static_cast<size_t>(0), 0.0f, static_cast<size_t>(0), true, Tensor(), false, uint32_t{0}};
    EXPECT_TRUE(layer.Init(params, runtime_config, context_, 0).OK());
    return layer;
  };

  Tensor q(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
           std::vector<size_t>{static_cast<size_t>(kTokenNum), size_t{4 * kHeadDim}});
  Tensor positions(MemoryLocation::LOCATION_DEVICE, TYPE_INT64, std::vector<size_t>{static_cast<size_t>(kTokenNum)});
  Dsv4AttentionInputs inputs{};
  inputs.q = &q;
  inputs.rotary_embedding_pos = &positions;

  // 1) expanded_q_out 1 byte too small for TYPE_FP8_E4M3 (kTokenNum * 4 * kHeadDim)
  {
    auto layer = make_layer(4);
    Tensor undersized(MemoryLocation::LOCATION_DEVICE, TYPE_FP8_E4M3,
                      std::vector<size_t>{static_cast<size_t>(kTokenNum) * 4 * kHeadDim - 1});
    EXPECT_THROW(layer.ForwardQNormRopeOnly(inputs, &undersized), std::runtime_error);
  }
  // 2) num_heads_q = 65 exceeds (0, 64] (rejected at Init)
  {
    EXPECT_THROW(make_layer(65), std::runtime_error);
  }
  // 3) ForwardKVInsertOnly with missing KV pool pointer
  {
    auto layer = make_layer(4);
    Dsv4AttentionInputs kv_inputs{};
    kv_inputs.kv = &q;
    kv_inputs.rotary_embedding_pos = &positions;
    EXPECT_THROW(layer.ForwardKVInsertOnly(kv_inputs), std::runtime_error);
  }
}
#endif

}  // namespace ksana_llm
