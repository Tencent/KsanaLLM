/*
 * 版权声明:
 *本文件是XFA项目的一部分，受版权保护。
 *未经昆仑芯公司明确许可，任何单位或个人不得以任何形式复制、修改、分发或出版本文件的任何内容。
 *版权所有者保留对本文件的所有权利。
 *
 *本软件可能包含第三方库或框架，其使用可能受各自的许可协议约束
 *请在使用前仔细阅读相关许可协议，确保您的使用符合规定。
 *
 *备注:
 *如有任何疑问或需要进一步的许可信息，请联系P-klx@kunlunxin.com。
 */

// Host launcher for the dual-stream (cluster gather + sdnn compute) hybrid
// attention kernels.
//
// Compiled by the XTDK clang with `-x xpu --xpu-host-only -fxpu-launch-return`
// (the `<<<>>>` syntax needs it); do not add it to klx_sources, which is
// compiled by g++.
//
// The two kernels and the argument blocks below are vendored from XFA master
// (klx/xhpc1/flash-attention, xsrc/flash_attn/src/kernel/kunlun3cpp/):
//   hybrid_attention_multistream_cluster_with_mixed_cache.xpu   -> gather half
//   hybrid_attention_multistream_sdnn.xpu                       -> compute half
// and from its host wrapper
//   xsrc/flash_attn/src/wrapper/internal_hybrid_attention_multistream_xpu3.cpp
//
// Difference from the upstream wrapper, and the reason this file exists at all:
// upstream overlaps the two kernels with a private side stream plus a pair of
// XRE events (fork/join around the launches). This launcher instead uses the
// dual-launch ABI introduced in XRE 5.49 (see <xpu_dual_launch.h> and
// "20261116 P800 双流算子下发要求"): xpu_dual_launch_async_begin(stream) hands
// the pair a cluster queue and an sdnn queue, the two `<<<>>>` land on them, and
// xpu_dual_launch_async_end(rc) joins both completions back onto the caller
// stream. No side stream, no events, no host-side wait.
//
// Consequences that must be preserved when editing this file:
//   * Between begin() and end() no other runtime call is allowed -- no alloc,
//     no copy, no sync, no event, no nested scope. Everything (argument blocks,
//     exp table, pointer checks) is prepared before begin().
//   * Every path that calls begin() must call end(), passing the first error.
//   * The process must export XPU_DUAL_LAUNCH_RESERVE_HWQ=1 (and keep
//     CUDA_DEVICE_MAX_CONNECTIONS=8) or begin() fails with
//     CUDA_ERROR_NOT_SUPPORTED. Only the main stream of one process per device
//     may launch these pairs.
//   * The scratch buffers (signal counters, gathered KV ring) are owned by the
//     caller and must be zero-filled / sized per the header contract.
#include <xpu/refactor/impl/context_impl.h>
#include <xpu/refactor/util/bfloat16.h>
#include <xpu/refactor/util/math_round.h>
#include <xpu/xdnn.h>
#include <xpu_dual_launch.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <type_traits>

#include "klx/hybrid_attention_multistream.h"
#include "klx/xfa_debug.h"
#include "klx/xfa_dtype_map.h"

namespace {

constexpr int kOk = 0;
constexpr int kInvalidParam = 1;
constexpr int kRuntimeError = 2;

// Geometry shared with the kernels; do not change one side only.
constexpr int64_t kMaxTokenNumABuffer = 1280;  // ring slot size, tokens
constexpr int64_t kBaseBufNum = 3;             // ring depth
constexpr int64_t kMaxBatchNum = 4096;
constexpr int kUnisramSize = 1568 * 1024;  // XPU3 L2/unisram bytes
constexpr int kUnisramAlign = 128;
constexpr int kL1dSize = 768 * 1024;
constexpr int kL1wSize = 1280 * 1024;
constexpr int kMaxUniQkvBufSize = 32 * 1024;
constexpr int kMaxUniOtmpBufSize = 32 * 1024;
constexpr int kMaxUniOfinalBufSize = 128 * 1024;

bool check(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "[sgl-kernel] hybrid_attention_multistream: %s\n", what);
  }
  return cond;
}

int env_int(const char* name, int def) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') {
    return def;
  }
  return std::atoi(v);
}

bool env_bool(const char* name, bool def) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') {
    return def;
  }
  if (std::strcmp(v, "true") == 0 || std::strcmp(v, "1") == 0) {
    return true;
  }
  if (std::strcmp(v, "false") == 0 || std::strcmp(v, "0") == 0) {
    return false;
  }
  return def;
}

// Same logic as xfa's get_env_bf16_sdnn_round_mode().
int bf16_sdnn_round_mode() {
  static const int cached = [] {
    const char* v = std::getenv("XPUAPI_SDNN_BF16_ROUND_MODE");
    if (v != nullptr) {
      const int mode = std::atoi(v);
      if (mode == static_cast<int>(ROUND_NEAREST_CARRY) || mode == static_cast<int>(ROUND_TOWARD_ZERO)) {
        return mode;
      }
    }
    return static_cast<int>(ROUND_NEAREST_CARRY);
  }();
  return cached;
}

// Everything the launch needs, filled by the dtype-tagged entry so the typed
// implementation stays readable.
struct DualArgs {
  const void* q;
  const void* win_kv_cache;
  const void* win_indices;
  const void* com_kv_cache;
  const void* com_indices;
  void* o;
  float* max_logits;
  float* lse;
  int64_t batch_num;
  int64_t max_seq_q;
  int64_t max_seq_kv;
  int64_t max_seq_com_kv;
  int64_t head_num;
  int64_t head_dim;
  float softmax_scale;
  bool is_causal;
  int64_t max_window_size;
  int64_t compress_ratio;
  int64_t com_topk;
  const int32_t* qlod;
  const int32_t* kvseqlen;
  const int32_t* win_kvseqlen;
  const float* attn_sink;
  int64_t win_token_stride_byte;
  int64_t com_token_stride_byte;
  bool packed_kv;
  int64_t q_tokens;
  int64_t win_cache_rows;
  int64_t com_cache_rows;
  int32_t* ws_signal_count;
  int64_t ws_signal_count_elems;
  void* ws_kv_gathered;
  int64_t ws_kv_gathered_elems;
};

}  // namespace

// ---------------------------------------------------------------------------
// Argument blocks. Member order/types must match the private `_name` members of
// the same classes in kernel/flash_mla_hybrid_attention_multistream_sdnn.xpu.
// ---------------------------------------------------------------------------
class HybridMLAv2BlockArgs {
 public:
  int h_block_size;
  int h_sub_block_size;
  int kv_block_size;
  // to avoid last block is too small
  int kv_tile_min_size;
  HybridMLAv2BlockArgs(int h_tile, int h_sub_tile, int Bc, int tile_min)
      : h_block_size(h_tile), h_sub_block_size(h_sub_tile), kv_block_size(Bc), kv_tile_min_size(tile_min) {}
};

class HybridMLAv2UnisramArgs {
 public:
  int uni_qkv_addr;
  int uni_qkv_buf_size;
  int uni_qkv_buf_num;

  int uni_s_addr;
  int uni_s_buf_size;
  int uni_s_buf_num;

  int uni_m_addr;
  int uni_m_buf_size;

  int uni_g_m_addr;
  int uni_g_m_buf_size;

  int uni_diff_exp_addr;
  int uni_diff_exp_buf_size;

  int uni_cur_diff_exp_addr;
  int uni_cur_diff_exp_buf_size;

  int uni_l_addr;
  int uni_l_buf_size;

  int uni_o_addr;
  int uni_o_buf_size;
  int uni_o_buf_num;

  int uni_o_final_addr;
  int uni_o_final_buf_size;
  int uni_o_final_buf_num;

  int l1e_buf_num;
  int l1e_signal_num;
  // for fp32 to bf16
  int uni_tmp_o_addr;
  int uni_tmp_o_buf_size;
  // for casual mask
  int uni_mask_addr;
  int uni_mask_buf_size;
  // block_table
  int table_on_unisram;
  int uni_block_table_addr;
  int uni_block_table_buf_size;
  // perChannel
  int uni_v_max_addr;
  int uni_v_max_buf_size;
  // for reduce_sum opt
  int uni_reduce_sum_tmp_addr;
  int uni_reduce_sum_tmp_buf_size;
  // for attn_sink
  int uni_attn_sink_addr;
  int uni_attn_sink_buf_size;
  // sink exp
  int uni_attn_sink_exp_addr;
  int uni_attn_sink_exp_buf_size;
  // for gather lse
  int uni_gathered_l_addr;
  int uni_gathered_l_buf_size;
};

class HybridMLAv2L1DWArgs {
 public:
  int l1_q_addr;
  int l1_q_buf_size;

  int l1_p_addr;
  int l1_p_buf_size;

  int l1_k_addr;
  int l1_k_buf_size;

  int l1_v_addr;
  int l1_v_buf_size;

  int l1_kv_buf_num;
  int l1_kv_signal_num;
  int l1_qp_buf_num;
  int l1_qp_signal_num;
};

namespace custom_op {

// Gather half: walks the q tokens of this cluster, dequantizes the packed INT8
// KV rows (window + compressed) into the ring buffer and publishes each slot
// through signal_count.
template <typename TNOPE, typename TROPE, typename TDST, typename TID>
__attribute__((global)) void hybrid_attention_multistream_cluster_with_mixed_cache(
    const void* win_kv_cache,
    const TID* win_indices,
    const void* com_kv_cache,
    const TID* com_indices,
    const TID* qlod,
    const TID* kvseqlen,
    const TID* win_kvseqlen,
    TDST* kv_cache_gathered,
    int* signal_count,
    int64_t batch_num,
    int64_t max_seq_q,
    int64_t max_seq_kv,
    int64_t max_seq_com_kv,
    int64_t head_dim,
    bool is_causal,
    int64_t max_window_size,
    int64_t compress_ratio,
    int64_t com_topk,
    int64_t win_token_stride_byte,
    int64_t com_token_stride_byte);

// Compute half: consumes the ring slots published above, in order.
template <
    typename TQ,
    typename TKVCACHE,
    typename TO,
    typename TGEMM0,
    typename TGEMM1,
    typename TEW,
    typename TID,
    int quant_mode>
__attribute__((global)) void hybrid_attention_multistream_sdnn(
    const TQ* q,
    const TKVCACHE* kv_cache,
    TO* out,
    float* max_logits,
    float* lse_or_exp_sums,
    int* signal_count,
    float scale,
    const float* attn_sink,
    const float* q_maxptr,
    const float* kv_cache_maxptr,
    float* o_maxptr,
    int64_t batch_num,
    int64_t max_qlen,
    int64_t max_seq_kv,
    int64_t max_seq_com_kv,
    int64_t head_num,
    int64_t head_dim,
    const TID* qlod,
    const TID* seq_lengths,
    const TID* win_seq_lengths,
    bool is_causal,
    int64_t max_window_size,
    int64_t compress_ratio,
    int64_t com_topk,
    bool reduce_sum_opt,
    bool swa_only,
    bool com_only,
    const float* table_exp,
    int packed_id,
    int round_mode,
    HybridMLAv2BlockArgs block_args,
    HybridMLAv2UnisramArgs unisram_args,
    HybridMLAv2L1DWArgs l1dw_args);

}  // namespace custom_op

namespace {

// Buffer layout of the attention scratch, copied from xfa's
// internal_hybrid_attention_multistream_xpu3.cpp (XPU3 branch only: the XPU2
// sizes were dropped together with the CPU reference path).
template <
    typename TQ,
    typename TKVCACHE,
    typename TO,
    typename TGEMM0,
    typename TGEMM1,
    typename TEW,
    typename TID,
    int quant_mode>
int init_unisram_args(
    HybridMLAv2BlockArgs& block_args,
    int batch_num,
    int max_qlen,
    int head_num,
    int head_dim,
    bool reduce_sum_opt,
    bool has_attn_sink,
    bool need_lse,
    int round_mode,
    HybridMLAv2UnisramArgs& unisram_args) {
  (void)batch_num;
  (void)max_qlen;
  const int total_unisram_size = kUnisramSize;
  const int unisram_align = kUnisramAlign;
  constexpr int max_signal_num = 255;
  constexpr int common_buffer_num = 4;
  const int h_block_size = block_args.h_block_size;
  const int kv_block_size = block_args.kv_block_size;
  const int h_sub_block_size = block_args.h_sub_block_size;
  const int q_block_size = roundup_div(block_args.h_block_size, head_num);
  const int uni_qkv_buf_num = 8;
  const int uni_o_buf_num = 2;
  const int uni_o_final_buf_num = 2;
  int q_buf_size = roundup(h_block_size * head_dim * sizeof(TGEMM0), unisram_align);
  if (std::is_same<TQ, bfloat16>::value) {
    q_buf_size = h_block_size * roundup(head_dim * sizeof(float), unisram_align);
  }
  int k_buf_size = roundup(kv_block_size * head_dim * sizeof(TGEMM0), unisram_align);
  int v_buf_size = roundup(kv_block_size * head_dim * sizeof(TGEMM1), unisram_align);
  if (std::is_same<TKVCACHE, bfloat16>::value) {
    k_buf_size = kv_block_size * roundup(head_dim * sizeof(float), unisram_align);
    v_buf_size = kv_block_size * roundup(head_dim * sizeof(float), unisram_align);
  }
  unisram_args.uni_qkv_buf_size = std::min(kMaxUniQkvBufSize, std::max(q_buf_size, std::max(k_buf_size, v_buf_size)));
  unisram_args.uni_s_buf_size = kv_block_size * roundup(h_sub_block_size * sizeof(TEW), unisram_align);
  unisram_args.uni_m_buf_size = roundup(h_block_size * sizeof(TEW), unisram_align);
  unisram_args.uni_g_m_buf_size = 0;
  unisram_args.uni_diff_exp_buf_size = roundup(h_block_size * sizeof(TEW), unisram_align);
  unisram_args.uni_cur_diff_exp_buf_size = 0;
  unisram_args.uni_l_buf_size = roundup(h_block_size * sizeof(TEW), unisram_align);
  unisram_args.uni_o_buf_size = head_dim * roundup(h_block_size * sizeof(TEW), unisram_align);
  unisram_args.uni_o_final_buf_size = h_block_size * roundup(head_dim * sizeof(TEW), unisram_align);
  unisram_args.uni_o_final_buf_size = std::min(unisram_args.uni_o_final_buf_size, kMaxUniOfinalBufSize);
  unisram_args.uni_tmp_o_buf_size = 0;
  if (std::is_same<TO, bfloat16>::value && (round_mode >= ROUND_NEAREST_CARRY && round_mode < ROUND_TOWARD_ZERO)) {
    unisram_args.uni_tmp_o_buf_size =
        std::min(kMaxUniOtmpBufSize, static_cast<int>(h_block_size * roundup(head_dim * sizeof(TEW), unisram_align)));
  }
  unisram_args.uni_mask_buf_size = q_block_size * roundup(h_block_size * sizeof(TEW), unisram_align);
  unisram_args.uni_v_max_buf_size = (quant_mode == 3) ? roundup(head_dim * sizeof(TEW), unisram_align) : 0;
  unisram_args.table_on_unisram = 0;
  unisram_args.uni_block_table_buf_size = 0;
  if (reduce_sum_opt) {
    unisram_args.uni_l_buf_size = 0;
    unisram_args.uni_o_buf_size += roundup(h_block_size * sizeof(TEW), unisram_align);
    unisram_args.uni_reduce_sum_tmp_buf_size = roundup(kv_block_size * sizeof(TGEMM1), unisram_align);
  } else {
    unisram_args.uni_reduce_sum_tmp_buf_size = 0;
  }
  unisram_args.uni_attn_sink_buf_size = has_attn_sink ? roundup(head_num * sizeof(TEW), unisram_align) : 0;
  unisram_args.uni_attn_sink_exp_buf_size = has_attn_sink ? roundup(head_num * sizeof(TEW), unisram_align) : 0;
  unisram_args.uni_gathered_l_buf_size = need_lse ? roundup(h_block_size * sizeof(TEW), 2 * unisram_align) : 0;

  int total_l2_buf_size = unisram_args.uni_qkv_buf_size * uni_qkv_buf_num +
                          unisram_args.uni_o_buf_size * uni_o_buf_num +
                          unisram_args.uni_o_final_buf_size * uni_o_final_buf_num;
  int total_one_buf_size = unisram_args.uni_block_table_buf_size + unisram_args.uni_mask_buf_size +
                           unisram_args.uni_v_max_buf_size + unisram_args.uni_tmp_o_buf_size +
                           unisram_args.uni_reduce_sum_tmp_buf_size + unisram_args.uni_attn_sink_buf_size +
                           unisram_args.uni_attn_sink_exp_buf_size + unisram_args.uni_gathered_l_buf_size;
  total_one_buf_size += unisram_args.uni_s_buf_size;
  int total_l1e_buf_size = unisram_args.uni_s_buf_size + unisram_args.uni_m_buf_size + unisram_args.uni_g_m_buf_size +
                           unisram_args.uni_diff_exp_buf_size + unisram_args.uni_cur_diff_exp_buf_size +
                           unisram_args.uni_l_buf_size;

  int max_l1e_buf_num = rounddown_div(total_unisram_size - total_l2_buf_size - total_one_buf_size, total_l1e_buf_size);

  if (max_l1e_buf_num < common_buffer_num) {
    return kInvalidParam;
  }

  unisram_args.l1e_buf_num = max_l1e_buf_num;
  unisram_args.l1e_signal_num = std::min(max_signal_num, max_l1e_buf_num);
  unisram_args.uni_qkv_addr = 0;
  unisram_args.uni_qkv_buf_num = uni_qkv_buf_num;
  unisram_args.uni_s_addr = unisram_args.uni_qkv_addr + unisram_args.uni_qkv_buf_size * unisram_args.uni_qkv_buf_num;
  unisram_args.uni_s_buf_num = unisram_args.l1e_buf_num + 1;

  unisram_args.uni_m_addr = unisram_args.uni_s_addr + unisram_args.uni_s_buf_num * unisram_args.uni_s_buf_size;
  unisram_args.uni_g_m_addr = unisram_args.uni_m_addr + unisram_args.uni_m_buf_size * unisram_args.l1e_buf_num;
  unisram_args.uni_diff_exp_addr = unisram_args.uni_g_m_addr + unisram_args.uni_g_m_buf_size * unisram_args.l1e_buf_num;
  unisram_args.uni_cur_diff_exp_addr =
      unisram_args.uni_diff_exp_addr + unisram_args.uni_diff_exp_buf_size * unisram_args.l1e_buf_num;
  unisram_args.uni_l_addr =
      unisram_args.uni_cur_diff_exp_addr + unisram_args.uni_cur_diff_exp_buf_size * unisram_args.l1e_buf_num;

  unisram_args.uni_o_addr = unisram_args.uni_l_addr + unisram_args.uni_l_buf_size * unisram_args.l1e_buf_num;
  unisram_args.uni_o_buf_num = uni_o_buf_num;
  unisram_args.uni_o_final_addr = unisram_args.uni_o_addr + unisram_args.uni_o_buf_size * unisram_args.uni_o_buf_num;
  unisram_args.uni_o_final_buf_num = uni_o_final_buf_num;

  unisram_args.uni_tmp_o_addr =
      unisram_args.uni_o_final_addr + unisram_args.uni_o_final_buf_size * unisram_args.uni_o_final_buf_num;
  unisram_args.uni_mask_addr = unisram_args.uni_tmp_o_addr + unisram_args.uni_tmp_o_buf_size;
  unisram_args.uni_block_table_addr = unisram_args.uni_mask_addr + unisram_args.uni_mask_buf_size;
  unisram_args.uni_v_max_addr = unisram_args.uni_block_table_addr + unisram_args.uni_block_table_buf_size;
  unisram_args.uni_reduce_sum_tmp_addr = unisram_args.uni_v_max_addr + unisram_args.uni_v_max_buf_size;
  unisram_args.uni_attn_sink_addr = unisram_args.uni_reduce_sum_tmp_addr + unisram_args.uni_reduce_sum_tmp_buf_size;
  unisram_args.uni_attn_sink_exp_addr = unisram_args.uni_attn_sink_addr + unisram_args.uni_attn_sink_buf_size;
  unisram_args.uni_gathered_l_addr = unisram_args.uni_attn_sink_exp_addr + unisram_args.uni_attn_sink_exp_buf_size;

  return kOk;
}

template <typename TQ, typename TGEMM0, typename TGEMM1>
int init_l1dw_args(
    HybridMLAv2BlockArgs& block_args, int head_dim, bool reduce_sum_opt, HybridMLAv2L1DWArgs& l1dw_args) {
  const int l1d_size = kL1dSize;
  const int l1w_size = kL1wSize;
  const int h_block_size = block_args.h_block_size;
  const int kv_block_size = block_args.kv_block_size;
  const int h_sub_block_size = block_args.h_sub_block_size;
  const int common_buffer_num = (h_block_size >= 192) ? 1 : 2;
  constexpr int max_signal_num = 255;
  l1dw_args.l1_q_buf_size = roundup(h_block_size, 16) * roundup(head_dim * sizeof(TGEMM0), 64);
  l1dw_args.l1_p_buf_size = roundup(h_sub_block_size, 16) * roundup(kv_block_size * sizeof(TGEMM1), 64);
  l1dw_args.l1_k_buf_size = roundup(kv_block_size, 16) * roundup(head_dim * sizeof(TGEMM0), 64);
  l1dw_args.l1_v_buf_size = roundup(head_dim, 16) * roundup(kv_block_size * sizeof(TGEMM1), 64);
  if (reduce_sum_opt) {
    l1dw_args.l1_v_buf_size = roundup(head_dim + 1, 16) * roundup(kv_block_size * sizeof(TGEMM1), 64);
  }

  int l1w_total_size = l1dw_args.l1_q_buf_size + l1dw_args.l1_p_buf_size;
  int l1d_total_size = l1dw_args.l1_k_buf_size + l1dw_args.l1_v_buf_size;
  int max_l1w_buf_num = rounddown_div(l1w_size, l1w_total_size);
  int max_l1d_buf_num = rounddown_div(l1d_size, l1d_total_size);
  if (max_l1w_buf_num < common_buffer_num || max_l1d_buf_num < common_buffer_num) {
    return kInvalidParam;
  }

  l1dw_args.l1_kv_buf_num = max_l1d_buf_num;
  l1dw_args.l1_kv_signal_num = std::min(l1dw_args.l1_kv_buf_num, max_signal_num);
  l1dw_args.l1_qp_buf_num = max_l1w_buf_num;
  l1dw_args.l1_qp_signal_num = std::min(l1dw_args.l1_qp_buf_num, max_signal_num);
  // l1d
  l1dw_args.l1_q_addr = 0;
  l1dw_args.l1_p_addr = l1dw_args.l1_q_addr + l1dw_args.l1_q_buf_size * l1dw_args.l1_qp_buf_num;
  // l1w
  l1dw_args.l1_k_addr = 0;
  l1dw_args.l1_v_addr = l1dw_args.l1_k_addr + l1dw_args.l1_k_buf_size * l1dw_args.l1_kv_buf_num;
  return kOk;
}

}  // namespace

namespace baidu {
namespace xpu {
namespace custom_op {
namespace sgl_dual_impl {

template <typename T, typename TKV, typename TO, typename TGEMM0, typename TEW>
int dual_run(DualArgs const& p, SglXfaContext* ctx) {
  using TID = int;
  // Packed INT8 MLA token: 448 int8 nope | 64 rope | 7 float32 scales.
  constexpr int64_t kCompactTokenByte = 448 * static_cast<int64_t>(sizeof(int8_t)) +
                                        64 * static_cast<int64_t>(sizeof(TKV)) +
                                        7 * static_cast<int64_t>(sizeof(float));
  const bool need_lse = (p.lse != nullptr);
  const bool has_attn_sink = (p.attn_sink != nullptr);
  const bool swa_only = (p.com_kv_cache == nullptr && p.com_indices == nullptr);
  const bool com_only = (p.win_kv_cache == nullptr && p.win_indices == nullptr);
  const int round_mode = std::is_same<TO, bfloat16>::value ? bf16_sdnn_round_mode() : 0;
  // `com_topk == 0` is a mode, not a missing argument: the kernels then derive the
  // compressed slot count from kvseqlen / compress_ratio and address the rows by
  // max_seq_com_kv (deepseek_v4_backend.py wires the c128 layers that way, and a
  // decode CUDA-graph capture passes kvseqlen = 0). Every host-side bound below --
  // pointer check, trace shape, dump view -- must follow the same value, else the
  // check rejects the capture with "check_ptr p.com_indices: non-positive length".
  const int64_t com_slots = p.com_topk > 0 ? p.com_topk : p.max_seq_com_kv;

  // ---- host-side hard checks -------------------------------------------------
  // The kernels derive every address from these shapes, and the gather half
  // tolerates a missing window or compressed cache (swa_only / com_only), so the
  // contract has to be stated here instead of being assumed.
  if (!check(ctx != nullptr, "null context") || !check(p.q != nullptr && p.o != nullptr, "q/o must not be null") ||
      !check(p.batch_num > 0 && p.batch_num <= kMaxBatchNum, "batch_num must be in (0, 4096]") ||
      !check(p.max_seq_q > 0, "max_seq_q must be > 0") || !check(p.head_num > 0, "head_num must be > 0") ||
      !check(p.head_dim == 512, "head_dim must be 512 (448 nope + 64 rope)") ||
      !check(p.max_window_size >= 0, "max_window_size must be >= 0 (0 = the whole kv length)") ||
      !check(p.max_seq_kv > 0, "max_seq_kv must be > 0") || !check(p.com_topk >= 0, "com_topk must be >= 0") ||
      !check(
          (p.win_kv_cache == nullptr) == (p.win_indices == nullptr),
          "win_kv_cache and win_indices must be given together") ||
      !check(
          (p.com_kv_cache == nullptr) == (p.com_indices == nullptr),
          "com_kv_cache and com_indices must be given together") ||
      !check(!(swa_only && com_only), "at least one of the window/compressed cache must be present") ||
      !check(
          p.ws_signal_count != nullptr && p.ws_kv_gathered != nullptr,
          "the signal/gathered scratch buffers must not be null") ||
      !check(p.ws_signal_count_elems >= 64 * ctx->nsdnn(), "ws_signal_count must hold 64 ints per cluster")) {
    return kInvalidParam;
  }
  if (!swa_only) {
    if (!check(p.max_seq_com_kv > 0, "max_seq_com_kv must be > 0 with a compressed cache") ||
        !check(
            p.compress_ratio == 1 || p.compress_ratio == 2 || p.compress_ratio == 4 || p.compress_ratio == 128,
            "compress_ratio must be one of 1/2/4/128")) {
      return kInvalidParam;
    }
  }

  // A negative stride means the compact packed layout; anything smaller than a
  // packed token would make the gather read two rows into one.
  const int64_t row_bytes = p.packed_kv ? kCompactTokenByte : p.head_dim * sizeof(TKV);
  const int64_t win_stride = p.win_token_stride_byte > 0 ? p.win_token_stride_byte : row_bytes;
  const int64_t com_stride = p.com_token_stride_byte > 0 ? p.com_token_stride_byte : row_bytes;
  if ((!com_only && !check(win_stride >= row_bytes, "win_token_stride_byte < a packed token")) ||
      (!swa_only && !check(com_stride >= row_bytes, "com_token_stride_byte < a packed token"))) {
    return kInvalidParam;
  }

  // Ring geometry, identical to what the gather kernel recomputes on device.
  int64_t max_kv_len = 0;
  if (swa_only) {
    max_kv_len = p.max_window_size;
  } else if (com_only) {
    max_kv_len = p.com_topk > 0 ? p.com_topk : p.max_seq_com_kv;
  } else {
    max_kv_len = p.com_topk > 0 ? p.max_window_size + p.com_topk : p.max_window_size + p.max_seq_com_kv;
  }
  max_kv_len = std::min((max_kv_len + 1) / 2 * 2, kMaxTokenNumABuffer);
  if (!check(max_kv_len > 0, "max_kv_len must be > 0")) {
    return kInvalidParam;
  }
  const int buf_init_num = static_cast<int>(std::min<int64_t>(64, kBaseBufNum * (kMaxTokenNumABuffer / max_kv_len)));
  const int64_t gathered_len = static_cast<int64_t>(buf_init_num) * ctx->nsdnn() * max_kv_len * p.head_dim;
  if (!check(
          p.ws_kv_gathered_elems >= gathered_len,
          "ws_kv_gathered is smaller than ring_depth * clusters * max_kv_len * head_dim")) {
    return kInvalidParam;
  }
  // nsdnn == ncluster: the gather half partitions q tokens by cluster id and the
  // compute half consumes the ring by cluster id.
  if (!check(ctx->nsdnn() == ctx->ncluster(), "nsdnn must equal ncluster for the dual-stream pair")) {
    return kInvalidParam;
  }

  // ---- argument blocks (pure host arithmetic) --------------------------------
  int h_tile = static_cast<int>(p.head_num);
  const int h_tile_env = env_int("XPU_FLASH_ATTENTION_DECODER_H_TILE", -1);
  const int kv_tile_env = env_int("XPU_FLASH_ATTENTION_DECODER_KV_TILE", -1);
  const bool reduce_sum_opt = env_bool("XPU_FLASH_ATTENTION_DECODER_REDUCE_SUM_OPT", true);
  if (h_tile_env > 0) {
    h_tile = h_tile_env;
  }
  if (!check(h_tile == static_cast<int>(p.head_num), "XPU_FLASH_ATTENTION_DECODER_H_TILE must equal head_num")) {
    return kInvalidParam;
  }
  int kv_tile = sizeof(TGEMM0) == 4 ? 80 : 160;
  const int kv_tile_min = 0;
  if (kv_tile_env > 0) {
    kv_tile = kv_tile_env + kv_tile_min;
  }
  if (!check(
          kv_tile > kv_tile_min && kMaxTokenNumABuffer % kv_tile == 0,
          "XPU_FLASH_ATTENTION_DECODER_KV_TILE must be positive and divide the 1280-token ring slot")) {
    return kInvalidParam;
  }

  HybridMLAv2BlockArgs block_args(h_tile, 64, kv_tile, kv_tile_min);
  HybridMLAv2UnisramArgs unisram_args;
  HybridMLAv2L1DWArgs l1dw_args;
  int ret = init_unisram_args<T, TKV, TO, TGEMM0, TGEMM0, TEW, TID, 0>(
      block_args,
      static_cast<int>(p.batch_num),
      static_cast<int>(p.max_seq_q),
      static_cast<int>(p.head_num),
      static_cast<int>(p.head_dim),
      reduce_sum_opt,
      has_attn_sink,
      need_lse,
      round_mode,
      unisram_args);
  if (ret != kOk) {
    check(false, "no room for the unisram buffers (check head_num/kv_tile)");
    return ret;
  }
  ret = init_l1dw_args<T, TGEMM0, TGEMM0>(block_args, static_cast<int>(p.head_dim), reduce_sum_opt, l1dw_args);
  if (ret != kOk) {
    check(false, "no room for the L1 buffers (check head_num/kv_tile)");
    return ret;
  }

  std::tuple<float*, uint32_t> act_info;
  if (ctx->impl->_xpu3_act_table.get_exp_table(&act_info) != 0) {
    check(false, "failed to get the XPU3 exp table");
    return kRuntimeError;
  }

  // Pointer census, same contract as the other vendored ops: reject null /
  // short / foreign pointers before they reach the device.
  const int64_t q_tokens = p.q_tokens;
  const int64_t q_len = q_tokens * p.head_num * p.head_dim;
  SGL_XFA_CHECK_PTR(ctx, p.q, q_len, static_cast<int64_t>(sizeof(T)));
  if (!com_only) {
    SGL_XFA_CHECK_PTR(ctx, p.win_kv_cache, p.win_cache_rows * win_stride, 1);
    const int64_t win_rows = p.max_window_size > 0 ? p.max_window_size : p.max_seq_kv;
    SGL_XFA_CHECK_PTR(ctx, p.win_indices, q_tokens * win_rows, static_cast<int64_t>(sizeof(int32_t)));
  }
  SGL_XFA_CHECK_PTR(ctx, p.o, q_len, static_cast<int64_t>(sizeof(TO)));
  SGL_XFA_CHECK_PTR_OR_NULL(ctx, p.max_logits, q_tokens * p.head_num, static_cast<int64_t>(sizeof(float)));
  SGL_XFA_CHECK_PTR_OR_NULL(ctx, p.lse, q_tokens * p.head_num, static_cast<int64_t>(sizeof(float)));
  SGL_XFA_CHECK_PTR_OR_NULL(ctx, p.attn_sink, p.head_num, static_cast<int64_t>(sizeof(float)));
  SGL_XFA_CHECK_PTR_OR_NULL(ctx, p.qlod, p.batch_num + 1, static_cast<int64_t>(sizeof(int32_t)));
  SGL_XFA_CHECK_PTR_OR_NULL(ctx, p.kvseqlen, p.batch_num, static_cast<int64_t>(sizeof(int32_t)));
  SGL_XFA_CHECK_PTR_OR_NULL(ctx, p.win_kvseqlen, p.batch_num, static_cast<int64_t>(sizeof(int32_t)));
  if (!swa_only) {
    SGL_XFA_CHECK_PTR(ctx, p.com_kv_cache, p.com_cache_rows * com_stride, 1);
    SGL_XFA_CHECK_PTR(ctx, p.com_indices, q_tokens * com_slots, static_cast<int64_t>(sizeof(int32_t)));
  }

  // ---- observability ---------------------------------------------------------
  // klx/xfa_debug.h is the single sink: XPUAPI_DEBUG=0x1 prints this line, 0x101
  // writes one .npy per tensor, 0x4..0xf print checksums, 0xF000 profiles.
  {
    custom_op::Trace trace(ctx, "hybrid_attention_multistream");
    trace.type(custom_op::DtypeTag<T>::name);
    trace.type(custom_op::DtypeTag<TKV>::name);
    trace.type(custom_op::DtypeTag<TO>::name);
    trace.type(custom_op::DtypeTag<TGEMM0>::name);
    trace.type(custom_op::DtypeTag<TEW>::name);
    trace.type("int32");
    trace.param("q", static_cast<const void*>(p.q));
    trace.param("win_kv_cache", p.win_kv_cache);
    trace.param("win_indices", static_cast<const void*>(p.win_indices));
    trace.param("com_kv_cache", p.com_kv_cache);
    trace.param("com_indices", static_cast<const void*>(p.com_indices));
    trace.param("o", p.o);
    trace.param("max_logits", static_cast<const void*>(p.max_logits));
    trace.param("lse", static_cast<const void*>(p.lse));
    trace.param("attn_sink", static_cast<const void*>(p.attn_sink));
    trace.param("qlod", static_cast<const void*>(p.qlod));
    trace.param("kvseqlen", static_cast<const void*>(p.kvseqlen));
    trace.param("win_kvseqlen", static_cast<const void*>(p.win_kvseqlen));
    trace.param("batch_num", p.batch_num);
    trace.param("max_seq_q", p.max_seq_q);
    trace.param("max_seq_kv", p.max_seq_kv);
    trace.param("max_seq_com_kv", p.max_seq_com_kv);
    trace.param("head_num", p.head_num);
    trace.param("head_dim", p.head_dim);
    trace.param("softmax_scale", p.softmax_scale);
    trace.param("is_causal", static_cast<int64_t>(p.is_causal));
    trace.param("max_window_size", p.max_window_size);
    trace.param("compress_ratio", p.compress_ratio);
    trace.param("com_topk", p.com_topk);
    trace.param("swa_only", static_cast<int64_t>(swa_only));
    trace.param("com_only", static_cast<int64_t>(com_only));
    const int64_t win_rows_dbg = p.max_window_size > 0 ? p.max_window_size : p.max_seq_kv;
    trace.tensor("q", p.q, custom_op::DtypeTag<T>::name, q_len);
    trace.tensor("o", p.o, custom_op::DtypeTag<TO>::name, q_len);
    trace.tensor("max_logits", p.max_logits, "float32", q_tokens * p.head_num);
    trace.tensor("lse", p.lse, "float32", q_tokens * p.head_num);
    if (!com_only) {
      trace.tensor("win_indices", p.win_indices, "int32", q_tokens * win_rows_dbg);
    }
    if (!swa_only) {
      trace.tensor("com_indices", p.com_indices, "int32", q_tokens * com_slots);
    }
    if (p.attn_sink != nullptr) {
      trace.tensor("attn_sink", p.attn_sink, "float32", p.head_num);
    }
    trace.finish();
  }

  // XSGL_XFA_DUMP_JSON=<path>: append this call as one self-contained case
  // (tensor bytes inline) for tests/klx/xfa_json_case.py. The writer lives in the
  // launcher so a unit test and a real serving call emit the same schema.
  if (custom_op::case_dump_path() != nullptr) {
    const std::string type_desc = std::string(custom_op::DtypeTag<T>::name) + "," + custom_op::DtypeTag<TKV>::name +
                                  "," + custom_op::DtypeTag<TO>::name + "," + custom_op::DtypeTag<TGEMM0>::name + "," +
                                  custom_op::DtypeTag<TEW>::name + ",int32";
    char params_buf[1024];
    std::snprintf(
        params_buf,
        sizeof(params_buf),
        "{\"batch_num\":%lld,\"max_seq_q\":%lld,\"max_seq_kv\":%lld,\"max_seq_com_kv\":%lld,"
        "\"head_num\":%lld,\"head_dim\":%lld,\"softmax_scale\":%.9g,\"is_causal\":%s,"
        "\"max_window_size\":%lld,\"compress_ratio\":%lld,\"com_topk\":%lld,"
        "\"win_token_stride_byte\":%lld,\"com_token_stride_byte\":%lld}",
        static_cast<long long>(p.batch_num),
        static_cast<long long>(p.max_seq_q),
        static_cast<long long>(p.max_seq_kv),
        static_cast<long long>(p.max_seq_com_kv),
        static_cast<long long>(p.head_num),
        static_cast<long long>(p.head_dim),
        static_cast<double>(p.softmax_scale),
        p.is_causal ? "true" : "false",
        static_cast<long long>(p.max_window_size),
        static_cast<long long>(p.compress_ratio),
        static_cast<long long>(p.com_topk),
        static_cast<long long>(p.win_token_stride_byte),
        static_cast<long long>(p.com_token_stride_byte));
    const std::string header_json = std::string("{\"op\":\"hybrid_attention_multistream\",\"types\":\"") + type_desc +
                                    "\",\"params\":" + params_buf;  // dump_case() closes the outer brace
    // Inputs only. The writer sits before the dual-launch scope, so `o`,
    // `max_logits` and `lse` would be captured before the kernels run; reading
    // them back after end() would need a device-wide sync that the async
    // contract does not provide. The replay test therefore compares against the
    // python reference, the same way test_matches_reference does.
    std::vector<custom_op::DumpTensor> views = {
        {"q", p.q, custom_op::DtypeTag<T>::name, {q_tokens, p.head_num, p.head_dim}},
    };
    if (!com_only) {
      const int64_t win_rows_dump = p.max_window_size > 0 ? p.max_window_size : p.max_seq_kv;
      views.push_back(
          {"win_kv_cache",
           p.win_kv_cache,
           p.packed_kv ? "int8" : custom_op::DtypeTag<TKV>::name,
           {p.win_cache_rows, win_stride / (p.packed_kv ? 1 : static_cast<int64_t>(sizeof(TKV)))}});
      views.push_back({"win_indices", p.win_indices, "int32", {q_tokens, win_rows_dump}});
    }
    if (!swa_only) {
      views.push_back(
          {"com_kv_cache",
           p.com_kv_cache,
           p.packed_kv ? "int8" : custom_op::DtypeTag<TKV>::name,
           {p.com_cache_rows, com_stride / (p.packed_kv ? 1 : static_cast<int64_t>(sizeof(TKV)))}});
      views.push_back({"com_indices", p.com_indices, "int32", {q_tokens, com_slots}});
    }
    if (p.attn_sink != nullptr) {
      views.push_back({"attn_sink", p.attn_sink, "float32", {p.head_num}});
    }
    if (p.qlod != nullptr) {
      views.push_back({"qlod", p.qlod, "int32", {p.batch_num + 1}});
    }
    if (p.kvseqlen != nullptr) {
      views.push_back({"kvseqlen", p.kvseqlen, "int32", {p.batch_num}});
    }
    if (p.win_kvseqlen != nullptr) {
      views.push_back({"win_kvseqlen", p.win_kvseqlen, "int32", {p.batch_num}});
    }
    if (!custom_op::dump_case(ctx, header_json, views)) {
      return kRuntimeError;
    }
  }

  // The packed cache stores its 64-value rope segment in the dtype the writer
  // used, which is bfloat16 for the bf16/xbf16 lanes and float16 for the fp16
  // ones (infer_quantize_mla_kv_cache_split_v2<..., bfloat16, int, bfloat16> on
  // the DSV4.1 w4a8 path). Only the *destination* of the gather follows the
  // compute dtype, so TROPE must stay the storage dtype: binding TKV into both
  // slots reinterpreted bf16 rope bytes as xbfloat16 on variant 5. Both
  // <int8_t, bfloat16, xbfloat16, int> and <int8_t, float16, float16, int> are
  // instantiated in the kernel for exactly this.
  using TRopeCpp = typename std::conditional<std::is_same<TKV, float16>::value, float16, bfloat16>::type;
  auto gather_kernel =
      p.packed_kv ? &::custom_op::hybrid_attention_multistream_cluster_with_mixed_cache<int8_t, TRopeCpp, TKV, TID>
                  : &::custom_op::hybrid_attention_multistream_cluster_with_mixed_cache<TKV, TRopeCpp, TKV, TID>;
  auto sdnn_kernel = &::custom_op::hybrid_attention_multistream_sdnn<T, TKV, TO, TGEMM0, TGEMM0, TEW, TID, 0>;

  // ---- the dual-launch scope -------------------------------------------------
  // Single producer / single consumer on the caller's main stream: exactly the
  // cluster gather and the sdnn compute are launched inside the scope, and no
  // other runtime call happens between begin() and end(). RAII closes the scope
  // on every return path once begin() succeeded, and hands end() the first error
  // that occurred (begin's own, or either launch's).
  struct DualLaunchScope {
    explicit DualLaunchScope(void* stream) : rc_(xpu_dual_launch_async_begin(stream)), open_(rc_ == 0) {}
    ~DualLaunchScope() {
      finish();
    }
    bool entered() const {
      return open_;
    }
    // First error seen so far (begin's, or a launch's once note() ran).
    int rc() const {
      return rc_;
    }
    // First error wins: a later launch error must not mask the earlier one.
    void note(int launch_rc) {
      if (launch_rc != 0 && rc_ == 0) {
        rc_ = launch_rc;
      }
    }
    int finish() {
      if (!open_) {
        return rc_;
      }
      open_ = false;
      const int end_rc = xpu_dual_launch_async_end(rc_);
      if (end_rc != 0 && rc_ == 0) {
        rc_ = end_rc;
      }
      return rc_;
    }

   private:
    int rc_;
    bool open_;
  };
  DualLaunchScope scope(ctx->xpu_stream);
  if (!scope.entered()) {
    std::fprintf(
        stderr,
        "[sgl-kernel] hybrid_attention_multistream: xpu_dual_launch_async_begin failed rc=%d; "
        "check XPU_DUAL_LAUNCH_RESERVE_HWQ=1 and CUDA_DEVICE_MAX_CONNECTIONS=8\n",
        scope.rc());
    return kRuntimeError;  // begin failed: there is no scope to close
  }
  int launch_rc = gather_kernel<<<ctx->ncluster(), 64, ctx->xpu_stream>>>(
      p.win_kv_cache,
      static_cast<const TID*>(p.win_indices),
      p.com_kv_cache,
      static_cast<const TID*>(p.com_indices),
      p.qlod,
      p.kvseqlen,
      p.win_kvseqlen,
      reinterpret_cast<TKV*>(p.ws_kv_gathered),
      p.ws_signal_count,
      p.batch_num,
      p.max_seq_q,
      p.max_seq_kv,
      p.max_seq_com_kv,
      p.head_dim,
      p.is_causal,
      p.max_window_size,
      p.compress_ratio,
      p.com_topk,
      win_stride,
      com_stride);
  scope.note(launch_rc);
  if (launch_rc == 0) {
    // Both launches' enqueue status is folded into end(), the way xfa's own
    // dual-launch wrappers do it (PR !334 threads `int& launch_ret` out of the
    // second launch): a gather that enqueued while sdnn did not must not look
    // like a successful scope.
    const int sdnn_rc = sdnn_kernel<<<ctx->nsdnn(), 8, ctx->xpu_stream>>>(
        reinterpret_cast<const T*>(p.q),
        reinterpret_cast<const TKV*>(p.ws_kv_gathered),
        reinterpret_cast<TO*>(p.o),
        p.max_logits,
        p.lse,
        p.ws_signal_count,
        p.softmax_scale,
        p.attn_sink,
        static_cast<const float*>(nullptr),  // q_maxptr
        static_cast<const float*>(nullptr),  // kv_cache_maxptr
        static_cast<float*>(nullptr),        // o_maxptr
        p.batch_num,
        p.max_seq_q,
        p.max_seq_kv,
        p.max_seq_com_kv,
        p.head_num,
        p.head_dim,
        p.qlod,
        p.kvseqlen,
        p.win_kvseqlen,
        p.is_causal,
        p.max_window_size,
        p.compress_ratio,
        p.com_topk,
        reduce_sum_opt,
        swa_only,
        com_only,
        std::get<0>(act_info),
        static_cast<int>(std::get<1>(act_info)),
        round_mode,
        block_args,
        unisram_args,
        l1dw_args);
    // Only a failed enqueue of the second launch (HWQ exhausted, context lost)
    // makes `sdnn_rc` non-zero; no user-space input can drive that, so removing
    // this line reddens no test. Recorded in the op doc's limits section.
    scope.note(sdnn_rc);
  }
  // Always called, even when a launch failed above: the guard owns the scope.
  const int end_rc = scope.finish();
  if (end_rc != 0) {
    std::fprintf(
        stderr,
        "[sgl-kernel] hybrid_attention_multistream: dual-launch scope failed rc=%d "
        "(gather launch rc=%d)\n",
        end_rc,
        launch_rc);
    return kRuntimeError;
  }
  return kOk;
}

}  // namespace sgl_dual_impl

// Type combination of <q, kv cache (== rope), out, gemm, epilogue>. Values are
// the `variant` argument of the python wrapper; every one of them must exist as
// an instantiation in BOTH kernel halves (see the .xpu files' tails).
template <Dtype T, Dtype TKV, Dtype TO, Dtype TGEMM0, Dtype TEW>
CUSTOM_OP_EXPORT int hybrid_attention_multistream(
    void* ctx,
    const void* q,
    const void* win_kv_cache,
    const void* win_indices,
    void* o,
    float softmax_scale,
    int64_t batch_num,
    int64_t max_seq_q,
    int64_t max_seq_kv,
    int64_t max_seq_com_kv,
    int64_t head_num,
    int64_t head_dim,
    bool is_causal,
    int64_t max_window_size,
    int64_t compress_ratio,
    int64_t com_topk,
    const void* com_kv_cache,
    const void* com_indices,
    const int32_t* qlod,
    const int32_t* kvseqlen,
    const int32_t* win_kvseqlen,
    const float* attn_sink,
    float* max_logits,
    float* lse,
    int64_t win_token_stride_byte,
    int64_t com_token_stride_byte,
    bool packed_kv,
    int64_t q_tokens,
    int64_t win_cache_rows,
    int64_t com_cache_rows,
    int32_t* ws_signal_count,
    int64_t ws_signal_count_elems,
    void* ws_kv_gathered,
    int64_t ws_kv_gathered_elems) {
  using TCpp = typename CppType<T>::type;
  using TKVCpp = typename CppType<TKV>::type;
  using TOCpp = typename CppType<TO>::type;
  using TGEMMCpp = typename CppType<TGEMM0>::type;
  using TEWCpp = typename CppType<TEW>::type;
  DualArgs p{};
  p.q = q;
  p.win_kv_cache = win_kv_cache;
  p.win_indices = win_indices;
  p.com_kv_cache = com_kv_cache;
  p.com_indices = com_indices;
  p.o = o;
  p.max_logits = max_logits;
  p.lse = lse;
  p.batch_num = batch_num;
  p.max_seq_q = max_seq_q;
  p.max_seq_kv = max_seq_kv;
  p.max_seq_com_kv = max_seq_com_kv;
  p.head_num = head_num;
  p.head_dim = head_dim;
  p.softmax_scale = softmax_scale;
  p.is_causal = is_causal;
  p.max_window_size = max_window_size;
  p.compress_ratio = compress_ratio;
  p.com_topk = com_topk;
  p.qlod = qlod;
  p.kvseqlen = kvseqlen;
  p.win_kvseqlen = win_kvseqlen;
  p.attn_sink = attn_sink;
  p.win_token_stride_byte = win_token_stride_byte;
  p.com_token_stride_byte = com_token_stride_byte;
  p.packed_kv = packed_kv;
  p.q_tokens = q_tokens;
  p.win_cache_rows = win_cache_rows;
  p.com_cache_rows = com_cache_rows;
  p.ws_signal_count = ws_signal_count;
  p.ws_signal_count_elems = ws_signal_count_elems;
  p.ws_kv_gathered = ws_kv_gathered;
  p.ws_kv_gathered_elems = ws_kv_gathered_elems;
  return sgl_dual_impl::dual_run<TCpp, TKVCpp, TOCpp, TGEMMCpp, TEWCpp>(p, static_cast<SglXfaContext*>(ctx));
}

#define INSTANTIATE_DUAL_API(T, TKV, TO, TGEMM0, TEW)                                                    \
  template int hybrid_attention_multistream<Dtype::T, Dtype::TKV, Dtype::TO, Dtype::TGEMM0, Dtype::TEW>( \
      void* ctx,                                                                                         \
      const void* q,                                                                                     \
      const void* win_kv_cache,                                                                          \
      const void* win_indices,                                                                           \
      void* o,                                                                                           \
      float softmax_scale,                                                                               \
      int64_t batch_num,                                                                                 \
      int64_t max_seq_q,                                                                                 \
      int64_t max_seq_kv,                                                                                \
      int64_t max_seq_com_kv,                                                                            \
      int64_t head_num,                                                                                  \
      int64_t head_dim,                                                                                  \
      bool is_causal,                                                                                    \
      int64_t max_window_size,                                                                           \
      int64_t compress_ratio,                                                                            \
      int64_t com_topk,                                                                                  \
      const void* com_kv_cache,                                                                          \
      const void* com_indices,                                                                           \
      const int32_t* qlod,                                                                               \
      const int32_t* kvseqlen,                                                                           \
      const int32_t* win_kvseqlen,                                                                       \
      const float* attn_sink,                                                                            \
      float* max_logits,                                                                                 \
      float* lse,                                                                                        \
      int64_t win_token_stride_byte,                                                                     \
      int64_t com_token_stride_byte,                                                                     \
      bool packed_kv,                                                                                    \
      int64_t q_tokens,                                                                                  \
      int64_t win_cache_rows,                                                                            \
      int64_t com_cache_rows,                                                                            \
      int32_t* ws_signal_count,                                                                          \
      int64_t ws_signal_count_elems,                                                                     \
      void* ws_kv_gathered,                                                                              \
      int64_t ws_kv_gathered_elems);

// clang-format off
INSTANTIATE_DUAL_API(kBf16,  kBf16,  kBf16,  kF32,  kF32);
INSTANTIATE_DUAL_API(kBf16,  kBf16,  kBf16,  kTf32, kF32);
INSTANTIATE_DUAL_API(kFp16,  kFp16,  kFp16,  kFp16, kF32);
INSTANTIATE_DUAL_API(kFp16,  kFp16,  kFp16,  kFp16, kFp16);
INSTANTIATE_DUAL_API(kXbf16, kXbf16, kXbf16, kXbf16, kF32);
INSTANTIATE_DUAL_API(kXbf16, kXbf16, kXbf16, kXbf16, kXbf16);
// The fp32-output and bf16-output instances upstream also ships: the compute
// lanes stay bf16/fp16/xbf16 and only the accumulator epilogue widens or narrows.
// The caller selects them by passing `out` with that dtype (see pick_variant).
INSTANTIATE_DUAL_API(kBf16,  kBf16,  kF32,  kF32,  kF32);
INSTANTIATE_DUAL_API(kBf16,  kBf16,  kF32,  kTf32, kF32);
INSTANTIATE_DUAL_API(kFp16,  kFp16,  kBf16, kFp16, kF32);
INSTANTIATE_DUAL_API(kXbf16, kXbf16, kBf16, kXbf16, kF32);
// clang-format on
#undef INSTANTIATE_DUAL_API

}  // namespace custom_op
}  // namespace xpu
}  // namespace baidu
