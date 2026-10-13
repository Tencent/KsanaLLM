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

#  include "kernels/nvidia/flash_attn_cpp_wrapper.h"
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
  CreateHalfDataTypeTensor(prefix_offsets, {2}, GetDataType<int>(), sizeof(int));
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
  Memset(prefix_offsets.GetPtr<void>(), 0, 2 * sizeof(int));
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
constexpr size_t kPagedKvBlockBytes = 1 << 20;   // 1 MiB per K/V block, >> what the kernels touch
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
                               kPagedQkvCols,          // stride_size
                               static_cast<size_t>(1),  // tensor_para_size
                               kv_cache_dtype,
                               1.0f,  // k_scale: the hpc fp8 kernels take a per-tensor dequant scale
                               1.0f,  // v_scale
                               static_cast<uint32_t>(kPagedRotaryDim),
                               10000.0f,                // rope_theta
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
                              std::shared_ptr<Context> context, PagedKvCache& cache,
                              bool allow_paged_fa3 = false) {
  Tensor cos_sin_cache_tensor(MemoryLocation::LOCATION_DEVICE, GetDataType<half>(),
                              {kPagedRotaryDim, kPagedMaxPositionEmbeddings});
  Tensor empty_mrope_section;
  Tensor empty_q_norm_weight;
  Tensor empty_k_norm_weight;
  // The FA3 paged fp8 path compacts Q into the layer workspace; the hpc paths ignore it.
  auto workspace = std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8,
                                            std::vector<size_t>{kPagedWorkspaceBytes});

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
    Tensor prefix_offsets = ZeroDeviceTensor({static_cast<size_t>(batch + 1)}, TYPE_INT32);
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
    forward_shape.shape = {0, 0, 0, static_cast<size_t>(batch), static_cast<size_t>(context_len),
                           static_cast<size_t>(1), 0, 0, 0, 0, 0, 0, static_cast<size_t>(total_tokens)};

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
    EXPECT_EQ(paged_outputs[0].shape[0], static_cast<size_t>(total_tokens));
    EXPECT_EQ(paged_outputs[0].shape[1], static_cast<size_t>(kPagedOutCols));
  }

  // Both Forward calls above are async, so an illegal access inside a kernel would otherwise surface
  // as an unrelated later test failing. Drain and check here instead, while the cause is still on
  // screen — these paths compute their own scratch sizes, which is where such a bug would come from.
  StreamSynchronize(context->device->GetPrimaryComputeStream());
  CUDA_CHECK(cudaGetLastError());
}

// Base config for the paged tests. `use_hpc_attention` is the RESOLVED flag — the one
// IsUsingHpcAttention() reads — not flash_attn_impl_choice, which on its own no longer selects
// hpc-ops since `auto` can resolve to it too (see ResolveUseHpcAttention).
AttnBackendConfig MakePagedAttnBackendConfig(DataType kv_cache_dtype, size_t block_token_num,
                                             bool use_hpc_attention) {
  AttnBackendConfig config;
  Singleton<Environment>::GetInstance()->GetAttnBackendConfig(config);
  config.flash_attn_impl_choice = use_hpc_attention ? AttnBackendConfig::FlashAttnImplChoice::HPC
                                                    : AttnBackendConfig::FlashAttnImplChoice::AUTO;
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
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#else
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
#endif
}

// AUTO dispatch on batch=3 with lens {2,0,3}: batch>1 enters the per-sequence split
// loop (host D2H of the offset tensors + per-seq rebase), and the empty middle
// sequence covers the q_len==0 skip. Both the torch::cat and pre-allocated-out
// write-back variants are exercised.
TEST_F(LayerTest, Fa4VarlenSplitBatchMultiSeqTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#else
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
#endif
}

// A batch whose sequences all have q_len == 0 carries no query tokens at all, so the split path
// has nothing to concatenate. It must say so rather than surfacing torch::cat's "expected a
// non-empty list of Tensors".
TEST_F(LayerTest, Fa4RejectsEmptyVarlenBatchTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#else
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
#endif
}

// Blocked (paged-cache) prefill cannot be served by FA4 on SM120 — the params carry a
// block_table that nothing downstream consumes, so the call must be rejected loudly
// instead of returning a plausible-looking wrong result.
TEST_F(LayerTest, Fa4RejectsBlockedVarlenTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#else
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
#endif
}

// Decode through the paged K/V cache (enable_blocked_multi_token_forwarding_kv) reaches
// InvokeMhaFwdKvcCache, which must reject the call on SM120 (FA4 has no paged-KV support
// for this arch) with a clear error instead of returning wrong results.
TEST_F(LayerTest, Fa4RejectsPagedDecodeKvcacheTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#else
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
  Memcpy(kv_list.GetPtr<void>(), h_kv_list_ptrs.data(), h_kv_list_ptrs.size() * sizeof(void*),
         MEMCPY_HOST_TO_DEVICE);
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
#endif
}

// Gate semantics of the MR's backend-selection helpers: IsUsingFA3() must be false on
// architectures that cannot execute FA3 (the arch check comes first), and
// IsMlaAttentionAvailable() must agree with whether a backend would actually serve MLA.
TEST_F(LayerTest, FaBackendSelectionGateTest) {
#ifndef ENABLE_CUDA
  GTEST_SKIP();
#else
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
#endif
}

#endif  // ENABLE_CUDA

}  // namespace ksana_llm
