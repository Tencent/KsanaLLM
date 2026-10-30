/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include <cstddef>
#include <cstdint>

#include "device/device_types.h"

// xdnn::Context == baidu::xpu::api::Context —— infer_ops / xfa / xpudnn 三套
// 算子的公共 context 类型。这里前置声明，避免把 xdnn 头文件扩散到所有 includer。
namespace baidu {
namespace xpu {
namespace api {
class Context;
}  // namespace api
}  // namespace xpu
}  // namespace baidu

// xpytorch::xpu::api::Context —— xpukernel（split / cast / layernorm 等）用的另一套
// context。**必须声明在全局作用域**：xpytorch 头文件把该类型定义在 ::xpytorch，若在
// ksana_llm 里前置声明会造出另一个类型（同 basic_kernel_wrapper.h 的说明）。
namespace xpytorch {
namespace xpu {
namespace api {
class Context;
}  // namespace api
}  // namespace xpu
}  // namespace xpytorch

namespace ksana_llm {

// GDN chunk-wise tile size（与 NVIDIA/vLLM/SGLang 对齐，固定 64）。
inline constexpr int kGdnChunkSize = 64;

// ── 融合开关 ─────────────────────────────────────────────────────────────────
//
// 1) 输入投影二合一（qkv + z），**默认开启，无 env**：loader 把 in_proj_qkv / in_proj_z
//    合并成 in_proj_qkvz.weight，forward 侧一次宽 N GEMM 出 [T, conv_dim + value_dim]，
//    再用 xpukernel::split 拆回两块稠密布局。判定收敛到权重是否真的合并成功（见
//    GatedDeltaNetAttention 的 ctor）：权重缺失时 module 回退到三次独立 GEMM。
//    **不含 in_proj_ba**：ba 只有 2*HV 列，且直接喂 sigmoid / softplus+exp 的衰减门。
//    与 enable_gdn_int8 可以共存：INT8 是 per-output-channel scale，合并后每个输出通道
//    仍有自己的 scale（量化名单随之切成 in_proj_qkvz）。
//    代价：hidden_buffer_1 多一块 [T, conv_dim + value_dim]（本模型约 +16KB/token）。
//    参考：xSGL 的 XSGL_GDN_FUSE_QKVZBA_PROJ（KLX_QWEN3_5_DEFAULT_ENVS 默认开）。
//
// 2) prefill 后处理融合，**默认开启，无 env**：优先用 infer_ops::fused_post_conv_prep，
//    一次完成 split（packed mixed_qkv → 连续 q/k/v）+ g/beta 折叠，替掉 gating 三连 + split。
//    ⚠ apply_l2norm 固定传 false（见 XpuGdnFusedPostConvPrep）：q/k 的 L2 norm 留在
//      delta-rule kernel 内部做，挪到 prep 会引入精度误差。
//    ⚠ 反交错（XpuGdnDeinterleaveBa）仍要保留：fused_post_conv_prep 吃的是**连续**
//      [BT, HV] 的 a / b，而 in_proj_ba 的输出是行内交织的 [T, 2*HV]。
//    几何不满足 SDK 约束时自动退回 fused_qkv_split_and_qk_norm（split-only），
//    见 GdnPostConvPrepSupported。

// fused_post_conv_prep 的几何门槛（SDK 契约，全部由 wrapper 侧 INVALID_PARAM 拒绝）：
//   BT ∈ (0, 65536]、H ∈ (0, 1024]、HV ∈ (0, 1024]、K ∈ (0, 128]、V ∈ (0, 128]、
//   HV % H == 0、K % 32 == 0（in-LM L2 norm 每次无尾掩码地读 32 lane）。
// V 无对齐要求。BT 用 max_step_token_num 判定即可（每次调用的 num_tokens ≤ 它）。
bool GdnPostConvPrepSupported(int64_t max_tokens, int64_t H, int64_t HV, int64_t K, int64_t V);

// GDN kernel 几何（昆仑后端单源）。字段语义与 nvidia/gdn_kernel_wrapper.h 的
// GdnKernelDims 一致；两后端互斥编译（CMake glob），同名结构不会在同一 TU 相遇。
// stride 均为元素单位（conv 为 uint16、rec 为 float）。
struct GdnKernelDims {
  int num_key_heads = 0;
  int num_value_heads = 0;
  int head_k = 0;
  int head_v = 0;
  int conv_kernel_size = 0;        // KW
  int chunk_size = 0;              // BT = 64
  int conv_state_len = 0;          // SL = KW-1+mtp（池实际 state 列数）
  int state_versions = 0;          // 1+mtp
  int num_cache_lines = 0;         // conv/rec 池 slot 数（含 slot 0 = NULL）
  int conv_slot_stride_elems = 0;  // conv 行距（uint16 元素）
  int rec_row_stride_elems = 0;    // rec 行距（float 元素）
};

using GdnContext = baidu::xpu::api::Context;

// ── dtype 契约（与 qwen3_5 weight loader 对齐）───────────────────────────────
//   dtype          = 激活 dtype（BF16/FP16，= model weight_data_type = inter_data_type）
//   A_log/dt_bias  = FP32（loader 强制）
//   conv1d/norm 权重 = dtype
//   **池内 rec state = FP32**（GdnBlockLayout::RecPoolDtype()）—— decode 的
//     packed_decode 要求 h0_source 为 float*（T4=float），池是 prefill/decode 共用的唯一
//     state 载体，所以它不随激活 dtype 变。
// 算子侧的 g/beta **与 h0/ht** 用同一个 T_AUX，随激活 dtype：
//   BF16 激活：T_QKV=bf16，T_AUX=**float**
//   FP16 激活：T_QKV=fp16，T_AUX=**float16**
// （xfa::gated_delta_net 的 H/G/BETA/GEMM/EW 共用一个 T_AUX，SDK 只注册这三种组合；
//  "fp16 qkv + fp32 state" 不存在。）
// 故辅助张量（g/beta、以及 rec gather/scatter 的算子侧暂存）元素大小 = GdnAuxElemSize(dtype)
// （4 / 2），而池与暂存之间的 cast 落在 XpuGdnRecGather/Scatter 里。

// in_proj_ba 输出 [T, 2*HV]（每行前 HV 列为 b、后 HV 列为 a）反交错为连续
// [2, T, HV]（行 0 = b、行 1 = a），供 gating / packed_decode 按连续 [T, HV] 消费。
// ab_out 元素 = dtype，需容纳 2*T*HV 个。
void XpuGdnDeinterleaveBa(GdnContext* ctx, const void* ba, void* ab_out, int64_t num_tokens, int64_t HV,
                          DataType dtype);

// g/beta 折叠（对齐 xSGL fused_gdn_gating + b.sigmoid()）：
//   g = -exp(A_log) * softplus(a + dt_bias),  beta = sigmoid(b)
// a/b 为反交错后的连续 [T, HV]（元素 = dtype）；A_log/dt_bias = FP32。
// g/beta 输出元素 = GdnAuxElemSize(dtype)（BF16 路径 FP32，FP16 路径 FP16）。
void XpuGdnGating(GdnContext* ctx, const void* a, const void* b, const void* A_log, const void* dt_bias, void* g,
                  void* beta, int64_t num_tokens, int64_t HV, DataType dtype);

// 深度可分离因果 conv1d（prefill，varlen）。x [T, conv_dim]（元素 = dtype）原地更新；
// conv_state 池为 dtype。cache_indices/has_initial_state 为 DEV int32；query_start_loc
// 需同时给 HOST 与 DEV 两份（xpudnn 契约：.cpu 做 host 侧 varlen 切分，.xpu 供 kernel）。
void XpuGdnConv1dFwd(GdnContext* ctx, void* x, const void* weight, void* conv_state, const int32_t* cache_indices,
                     const int32_t* has_initial_state, const int32_t* query_start_loc,
                     const int32_t* query_start_loc_host, int64_t dim, int64_t width, int64_t cu_seqlen,
                     int64_t batch_size, int64_t state_width, int64_t num_cache_lines, int64_t conv_state_stride0,
                     bool silu_activation, DataType dtype);

// 单步 conv1d update（decode，varlen，in-place）。x [batch, seqlen, dim]（元素 = dtype，
// is_ncw=false ⇒ 布局 NWC）；conv_state 池为 dtype，slot 内 [state_len, dim]。
// ⚠ seqlen 是**每序列**的 token 数（decode 恒为 1），batch_size = 序列数，两者不能混填
// （xpudnn 契约：batch_size = x.size(0)、seqlen = x.size(1)）。
void XpuGdnConv1dUpdate(GdnContext* ctx, void* x, const void* weight, void* conv_state, const int32_t* cache_indices,
                        int64_t dim, int64_t width, int64_t seqlen, int64_t num_cache_lines, int64_t state_len,
                        int64_t batch_size, int64_t conv_state_stride0, bool silu_activation, DataType dtype);

// packed mixed_qkv [T, conv_dim = 2*H*K + HV*V] → 连续 q [T, H, K] / k [T, H, K] / v [T, HV, V]（元素 = dtype）。
//
// 必须拆：xfa::gated_delta_net 的 q/k/v 形参没有任何 stride 参数，SDK 契约是 dense
// [B, T, H, D]（见 xfa/include/flash_api.h）。mixed_qkv 的行距是 conv_dim，而
// mixed_qkv[:, 0:H*K] 作为 [T,H,K] 需要行距 = H*K —— 两者只在 T == 1 时相等，
// T > 1 时直接传指针会让 q/k/v 互相错位。
//
// xpukernel_ctx = context_->device->ext->GetXpuKernelContext(stream)。
void XpuGdnSplitQKV(xpytorch::xpu::api::Context* xpukernel_ctx, const void* mixed_qkv, void* q_out, void* k_out,
                    void* v_out, int64_t num_tokens, int64_t num_key_heads, int64_t head_k, int64_t num_value_heads,
                    int64_t head_v, DataType dtype);

// XpuGdnSplitQKV 的融合替代（prefill 默认路径）：
// infer_ops::fused_qkv_split_and_qk_norm，**裸 device 指针**、无 VectorParam ⇒ 不产生
// 每层 H2D。这里只当 split 用（use_qk_l2norm=false）——qk l2norm 仍由 delta rule 的
// use_qk_l2norm_in_kernel 完成，与未融合路径的数值语义一致（避免 l2norm 做两次）。
// 形状/输出布局与 XpuGdnSplitQKV 完全相同（q/k [T,H,K]、v [T,HV,V]，元素 = dtype），
// 可直接对调调用点。
void XpuGdnSplitQKVFused(GdnContext* ctx, const void* mixed_qkv, void* q_out, void* k_out, void* v_out,
                         int64_t num_tokens, int64_t num_key_heads, int64_t head_k, int64_t num_value_heads,
                         int64_t head_v, DataType dtype);

// XpuGdnSplitQKV + XpuGdnGating 的合并替代（prefill 的首选路径）：
// infer_ops::fused_post_conv_prep —— 一次调用完成
//   1) split packed mixed_qkv [BT, 2*H*K + HV*V] → q [BT,H,K] / k [BT,H,K] / v [BT,HV,V]
//   2) （可选）q/k 的 in-LM L2 norm（eps = 1e-6）—— **本仓固定传 apply_l2norm=false**
//   3) g/beta 折叠（kernel 内 fp32 计算）：
//        g = -exp(A_log) * softplus(a + dt_bias)   （output_g_exp=false，与 fused_gdn_gating 同形）
//        beta = sigmoid(b)
//
// 入参契约：
//   mixed_qkv / q / k / v  元素 = 激活 dtype；**mixed_qkv 必须是 conv 之后的 packed 布局**。
//   a / b                  连续 [BT, HV]，元素 = 激活 dtype（T1）—— 所以调用方仍要先做
//                          XpuGdnDeinterleaveBa（in_proj_ba 的输出是行内交织的 [T, 2*HV]）。
//   A_log / dt_bias        [HV]，FP32（loader 强制）。
//   g / beta               [BT, HV]，元素 = **aux**（= GdnAuxDtype：bf16 → FP32、fp16 → FP16），
//                          正好等于 workspace 里 w.g / w.beta 的宽度。
//
// ⚠ apply_l2norm 固定传 false（精度原因）：传 true 时本算子会把归一化后的 q/k 写回
//   16-bit 全局内存、delta rule 再读回来，多一次 round-trip；而 delta rule 的
//   use_qk_l2norm_in_kernel 本来就会做同一件事，关掉没有代价。
void XpuGdnFusedPostConvPrep(GdnContext* ctx, const void* mixed_qkv, const void* a, const void* b, const void* A_log,
                             const void* dt_bias, void* q_out, void* k_out, void* v_out, void* g, void* beta,
                             int64_t BT, int64_t H, int64_t HV, int64_t K, int64_t V, bool apply_l2norm,
                             DataType dtype);

// chunk-wise gated delta rule（prefill，varlen）——**两种激活 dtype 都走这条**。
// q/k [T, H, K]、v [T, HV, V]、o [T, HV, V]（元素 = 激活 dtype）；g/beta [T, HV]（元素 = aux）；
// h0/ht 为连续 [num_seqs, HV, K, V]（元素 = **aux**，调用方从 state 池 gather/scatter 时做 cast）。
// cu_seqlens 需要 **host 与 device 两份**：host 版（[num_seqs+1] int32，入口校验用）走
// VectorParam.cpu；device 版走 VectorParam.xpu，**必须给**——为 nullptr 时 SDK 会自己
// 分配临时 workspace + 拷一份（每次调用多一次 H2D + 一个 xpu_wait）。
// ⚠ 维度实参顺序 = (H, K, HV, V)，与下面的 XpuGdnPackedDecode 的 (H, HV, K, V) **不同**。
// use_qk_l2norm：是否在 kernel 内做 q/k L2 norm，默认 true（融合路径也保持 true，
// 归一化留在这里，避免结果经过 16-bit 存储的额外 round-trip）。
void XpuGdnChunkDeltaRule(GdnContext* ctx, const void* q, const void* k, const void* v, void* h0, const void* g,
                          const void* beta, void* ht, void* o, int64_t num_seqs, int64_t max_seq_len, int64_t H,
                          int64_t K, int64_t HV, int64_t V, const int32_t* cu_seqlens_host,
                          const int32_t* cu_seqlens_dev, float scale, DataType dtype, bool use_qk_l2norm = true);

// decode：fused recurrent packed decode（kernel 内完成 q/k/v split + qk l2norm +
// g/beta 折叠 + recurrent state 更新）。mixed_qkv/o [T, 2*H*K + HV*V]（元素 = dtype）；
// a/b/dt_bias 必须同 dtype —— loader 把 dt_bias 强制 FP32，故 a/b 需调用方先 cast 成
// FP32（T3=float）。h0_source 池为 FP32（T4=float）；is_h0_transposed=true 时池内布局
// [num_states, HV, V, K]；stride_h0_token = 池 slot 行距（float 元素）。
// ⚠ 维度实参顺序 = (H, HV, K, V)，**沿用 infer_ops 原算子顺序**，与上面的
// XpuGdnChunkDeltaRule 的 (H, K, HV, V) 不同 —— 传错会把 HV/K 互换，kernel 按错误的
// qkv_dim 读 mixed_qkv 并越界写 o。
void XpuGdnPackedDecode(GdnContext* ctx, const void* A_log, const void* a, const void* dt_bias, const void* mixed_qkv,
                        const void* b, void* o, void* h0_source, const int32_t* h0_indices,
                        const int32_t* cu_seqlens, float softplus_beta, float softplus_threshold, float scale,
                        int64_t N, int64_t T, int64_t B, int64_t H, int64_t HV, int64_t K, int64_t V,
                        int64_t num_states, bool use_initial_state, bool use_qk_l2norm, bool is_varlen,
                        bool is_h0_transposed, int64_t stride_h0_token, DataType dtype);

// RMSNormGated：y = rmsnorm(x) * silu(z)（norm_before_gate=true, is_rms_norm=true）。
// x/y/z [m, n]（元素 = dtype），weight [n]（元素 = dtype，与 conv/norm 权重一致）。
void XpuGdnRmsNormGated(GdnContext* ctx, const void* x, void* y, const void* z, const void* weight, int64_t m,
                        int64_t n, float eps, DataType dtype);

// dtype → 本后端 GDN 算子的 **T_AUX**（= g/beta **和 h0/ht** 的元素类型）。
//   激活 BF16 → T_AUX = FP32；激活 FP16 → T_AUX = FP16。
// 依据：`xfa::gated_delta_net` 的 H/G/BETA/GEMM/EW 共用一个 T_AUX，SDK 只注册
// (bf16 qkv, fp32 aux) / (fp32, fp32) / (fp16 qkv, **fp16** aux) 三种组合，没有
// 「fp16 qkv + fp32 state」。
// ⚠ T_AUX ≠ **state 池**的 dtype：池恒 FP32（GdnBlockLayout::RecPoolDtype()，decode 的
// packed_decode 要求 T4=float）。所以 gather/scatter 是「池 FP32 ↔ 算子侧 aux」的 cast 边界。
DataType GdnAuxDtype(DataType act_dtype);

// GdnAuxDtype(dtype) 的字节数（BF16→4，FP16→2）。
size_t GdnAuxElemSize(DataType dtype);

// 元素级 dtype cast（{BF16, FP16, FP32} 互转）。
void XpuGdnCast(GdnContext* ctx, const void* src, void* dst, int64_t len, DataType src_dtype, DataType dst_dtype);

// ── rec state 池 gather/scatter（prefill）────────────────────────────────────
// 这是 **state dtype 的转换边界**：池内本层 rec 区是 [HV, V, K] **FP32**（slot 间步长 =
// rec_row_stride_elems，float 元素），而 xfa::gated_delta_net 要连续 [num_seqs, HV, K, V]，
// 元素类型 = **aux**（= GdnAuxDtype(dtype)：bf16 激活下 FP32、fp16 激活下 FP16）。
// 所以 gather = 逐 seq transpose + （FP16 时）fp32→fp16 cast，scatter = 反向 cast + transpose。
// 池恒 FP32 是为了与 decode 的 packed_decode（h0_source 恒 float*）共用同一份 state。
// tmp_f32：FP16 路径的 transpose 中转（fp32 [HV,K,V]，每次只用一个 seq 的量，可传 nullptr
// 之外的任何缓冲；BF16 路径不用）。**FP16 路径必须给非空 tmp_f32**。
// slots_host 必须是 **HOST** 指针：本函数在 host 上按 seq 取 slot 下标。
//
// 调用方**不需要**预零 out、也不需要传 fresh 标记：新 slot 分配时 builder 已把整块
// （conv + rec）一次清零（ResetFreshGdnSlot 的 slot-major 分支），fresh seq 的池行就是
// 合法的 0 初始 h0，整行照读即得 0。
// **全 fresh 批**整段不调用 —— builder 直接给一块常驻零缓冲当 h0
// （见 GdnPrefillInputs::zero_h0），本函数只服务"含续算 seq 的混合批"。
void XpuGdnRecGather(GdnContext* ctx, const float* rec_pool, const int32_t* slots_host, int64_t num_seqs, int64_t HV,
                     int64_t K, int64_t V, int64_t rec_row_stride_elems, void* out, void* tmp_f32, DataType dtype);
// terminal_host（HOST，长度 num_seqs，可为 nullptr = 全部回写）：seq s 为 1 时**跳过**该 seq
// 的回写。语义 = "本步之后该请求就结束"（判据见 Qwen35FlashAttentionMetaBuilder::
// PrepareGdnPrefillMeta 里的 prefill_terminal）：下一步不会排 decode，池里这一行不会再被读，
// 回写是纯浪费。全 terminal 时整个调用退化成 no-op。
void XpuGdnRecScatter(GdnContext* ctx, const float* rec_pool, const int32_t* slots_host, int64_t num_seqs, int64_t HV,
                      int64_t K, int64_t V, int64_t rec_row_stride_elems, const void* in, void* tmp_f32,
                      DataType dtype, const uint8_t* terminal_host);

}  // namespace ksana_llm
