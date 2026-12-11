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

// Template boundary between the torch-facing binding (compiled by g++) and the
// XPU host launcher (compiled by the XTDK clang with `-x xpu --xpu-host-only`).
//
// Same rules as the other vendored ops: this header stays XHPC/XDNN-free (the
// context crosses as `void*`, the dtypes as `Dtype` tags), and the namespace is
// `custom_op` rather than upstream's `xfa`.
//
// This op is the dual-stream (cluster gather + sdnn compute) form of the DSV4
// hybrid attention. Unlike the single-stream `hybrid_attention_fwd` it takes no
// `side_stream`: the two launches go through the dual-launch ABI
// (`xpu_dual_launch_async_begin/end`, XRE >= 5.49), which owns both queues. The
// caller must export XPU_DUAL_LAUNCH_RESERVE_HWQ=1 in the process environment.
//
// Scratch ownership (allocated by the binding, passed through):
//   ws_signal_count   int32[64 * ncluster], zero-filled before every call
//   ws_kv_gathered    TKV[ring_depth * ncluster * max_kv_len * head_dim]
// where max_kv_len = min(round_up_2(max_window_size + com_topk or
// max_seq_com_kv), 1280) and ring_depth = min(64, 3 * (1280 / max_kv_len)).
#pragma once

#include <cstdint>

#include "klx/xfa_types.h"

// (q, kv cache == rope, out, gemm, epilogue) combinations; every value exists as
// an instantiation in both kernel halves.
enum SglHybridAttentionDualVariant : int {
  kHybridDualBf16F32 = 0,         // bfloat16, bfloat16, bfloat16, float,    float
  kHybridDualBf16Tf32 = 1,        // bfloat16, bfloat16, bfloat16, tfloat32, float
  kHybridDualFp16 = 2,            // float16,  float16,  float16,  float16,  float
  kHybridDualFp16EwFp16 = 3,      // float16,  float16,  float16,  float16,  float16
  kHybridDualXbFp16 = 4,          // xbfloat16, xbfloat16, xbfloat16, xbfloat16, float
  kHybridDualXbFp16EwXbFp16 = 5,  // xbfloat16, xbfloat16, xbfloat16, xbfloat16, xbfloat16
  // Widened / narrowed output epilogues (upstream instantiates these too): the
  // compute lanes are unchanged, only the type `out` is written as. The caller
  // MUST pass `out` with that dtype: the default `empty_like(q)` is narrower than
  // the fp32 accumulators of 6/7 and the kernel would overrun it.
  kHybridDualBf16F32Out = 6,     // bfloat16, bfloat16, float,    float,    float
  kHybridDualBf16Tf32Out = 7,    // bfloat16, bfloat16, float,    tfloat32, float
  kHybridDualFp16OutBf16 = 8,    // float16,  float16,  bfloat16, float16,  float
  kHybridDualXbFp16OutBf16 = 9,  // xbfloat16, xbfloat16, bfloat16, xbfloat16, float
};

namespace baidu {
namespace xpu {
namespace custom_op {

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
    int64_t ws_kv_gathered_elems);

}  // namespace custom_op
}  // namespace xpu
}  // namespace baidu
