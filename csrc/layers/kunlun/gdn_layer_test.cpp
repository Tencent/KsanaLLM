/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
//
// gdn_layer_test.cpp — GatedDeltaNetLayer 的框架级设备单测（昆仑）。
//
// kernel 级的六个算子已由 kunlun_gdn_kernel_test.cpp 单独验证；这个用例补的是**层**这一级：
// 几何/workspace/state 池的装配、prefill 六链的调度顺序、decode 的 packed_decode 路由，
// 以及 h0 的两条来源分支（池 gather / 全 fresh 的零缓冲）。
//
// 几何：H=HV=2、KW=4、2 层、head_dim=32，把 layer Init 里的 `GdnPostConvPrepSupported`
// 判定掰到两侧，`if (fused_post_conv_prep_)` 的两条分支都覆盖：
//   * 默认：K % 32 == 0 ⇒ fused_post_conv_prep 路径（生产默认）；
//   * max_step_token_num > 65536 ⇒ gating 三连 + split-only 的回退路径。
//   （回退分支只能用 max_tokens 门槛触发：head_dim 不整除 32 的几何会被
//     xfa::gated_delta_net 以 INVALID_PARAM 拒绝。）
// decode 用例另起一套几何（head_dim=128），因为 XPU 的 GDN decode 算子只支持 128 —— 见该用例。
//
// 数值判据只做"跑通 + 有限 + 非全零"：
//   * 输出经 rms_norm_gated，形状/量级依赖 conv/gating/delta-rule 三方；
//   * 具体数值已由 kernel 单测逐算子对拍，这里再拟合一份 host 参考只会重复维护。
//
// 运行：
//   ./bin/kunlun_layer_test --gtest_filter='GdnLayerTest.*'

#include <algorithm>
#include <any>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "cache_manager/cache_layout/gdn_block_layout.h"
#include "configure/global_context.h"
#include "device/common_device.h"
#include "device/device_types.h"
#include "device/kunlun/kunlun_device_context_impl.h"
#include "kernels/kunlun/gdn_kernel_wrapper.h"  // kGdnChunkSize（layer 侧不重定义）
#include "layers/gated_deltanet_layer.h"
#include "kernels/kunlun/rotary_embedding/host_fp_helpers.h"  // kunlun_host::Fp32ToHalf / HalfToFp32
#include "models/base/base_model_config.h"
#include "test.h"
#include "utils/logger.h"

namespace ksana_llm {

namespace {

using kunlun_host::Fp32ToHalf;
using kunlun_host::HalfToFp32;

// ── 几何（两层的 pipeline 窗口，全 GDN）──────────────────────────────────────
constexpr int kNumHeads = 2;
constexpr int kNumValueHeads = 2;
constexpr int kConvKernel = 4;  // KW；池里保留 KW-1 列历史
constexpr int kNumLayers = 2;
constexpr int kBaDim = 2 * kNumValueHeads;  // b | a
constexpr int kPrefillTokens = 4;
// 超过 GdnPostConvPrepSupported 的 max_tokens 上限（65536），用来把 prefill 后处理
// 判到 split-only 回退分支（唯一不改变几何的触发点）。
constexpr size_t kFallbackMaxTokens = 65537;
// decode 的输出张量尾部余量（packed_decode 会写超出 [B,T,HV,V]）。
constexpr size_t kOutputPadElems = 1024;
// decode 的 slot 索引缓冲长度：与生产 builder 的 slot_indices_buf（[max_batch_size]、
// 整块写满）同形，避免只给 1 个元素时后随字节落入"负 slot"。
constexpr int kSlotBufLen = 8;
constexpr int32_t kSlot = 1;  // slot 0 = NULL 哨兵，请求从 1 开始
// bf16 激活下 GDN 算子侧的 aux（g/beta/h0/ht）是 FP32，见 GdnAuxDtype。
constexpr size_t kAuxElemSize = sizeof(float);

class GdnLayerTest : public testing::Test {
 protected:
  void SetUp() override {
    context_ = std::make_shared<Context>();
    context_->device = std::make_shared<DeviceContext>(1);
    // BaseLayer::Init 无条件读 context_->global->GetTensorParallelSize()，global 为空会
    // 在 layer Init 的第一行直接段错误（无 gtest FAILED 行）。env 传 nullptr 即可：
    // GlobalContext 的 ctor 只保存它，只有 InitDistributedConfig 才会解引用。
    context_->global = std::make_shared<GlobalContext>(/*tp=*/1, /*attn_dp=*/1, /*max_batch=*/1, /*env=*/nullptr);
    stream_ = context_->device->GetPrimaryComputeStream();

    runtime_config_.max_step_token_num = 64;
    runtime_config_.max_batch_size = 4;
    runtime_config_.max_pp_batch_num = 1;
    runtime_config_.mtp_step_num = 0;  // 昆仑只支持非 MTP（layer Init 里 assert）
    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.parallel_basic_config.tensor_parallel_size = 1;
    runtime_config_.parallel_basic_config.attn_tensor_parallel_size = 1;

    gdn_config_.num_key_heads = kNumHeads;
    gdn_config_.num_value_heads = kNumValueHeads;
    gdn_config_.conv_kernel_dim = kConvKernel;
    model_config_.gdn = &gdn_config_;

    pipeline_config_.lower_layer_idx = 0;
    pipeline_config_.upper_layer_idx = kNumLayers - 1;

    // 默认走生产几何（head_dim=32 ⇒ fused_post_conv_prep）。
    ConfigureGeometry(/*head_dim=*/32);
    BuildLayer();
  }

  void TearDown() override {
    if (context_ && context_->device) {
      StreamSynchronize(stream_);
    }
  }

  // head_dim 决定 K/V、conv_dim/value_dim；几何与 state 池分配、meta builder 同源。
  void ConfigureGeometry(int head_dim) {
    head_dim_ = head_dim;
    gdn_config_.head_k_dim = head_dim;
    gdn_config_.head_v_dim = head_dim;
    key_dim_ = kNumHeads * head_dim;
    value_dim_ = kNumValueHeads * head_dim;
    conv_dim_ = 2 * key_dim_ + value_dim_;
    // 几何与 state 池分配、meta builder 同源；quiet 跳过几何日志。
    layout_ = std::make_unique<GdnBlockLayout>(model_config_, pipeline_config_, runtime_config_,
                                               /*is_snapshot=*/false, /*quiet=*/true);
  }

  // 非投影权重 + Init + workspace + state 池（池清零 = "新 slot" 的语义）。
  void BuildLayer() {
    ASSERT_GT(layout_->GetNumSlots(), static_cast<size_t>(kSlot))
        << "geometry assumption broken: slot " << kSlot << " must be addressable";
    ASSERT_EQ(layout_->NumLayers(), kNumLayers);
    ASSERT_EQ(layout_->ConvSlotBytes(), static_cast<size_t>(conv_dim_) * (kConvKernel - 1) * sizeof(uint16_t));
    ASSERT_EQ(layout_->RecSlotBytes(), static_cast<size_t>(value_dim_) * head_dim_ * sizeof(float));

    conv1d_weight_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                            {static_cast<size_t>(conv_dim_), 1, static_cast<size_t>(kConvKernel)});
    UploadBf16(conv1d_weight_, std::vector<float>(static_cast<size_t>(conv_dim_ * kConvKernel), 1.0f / kConvKernel));

    a_log_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kNumValueHeads)});
    dt_bias_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {static_cast<size_t>(kNumValueHeads)});
    UploadF32(a_log_, std::vector<float>(static_cast<size_t>(kNumValueHeads), 0.0f));
    UploadF32(dt_bias_, std::vector<float>(static_cast<size_t>(kNumValueHeads), 0.1f));

    norm_weight_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(head_dim_)});
    UploadBf16(norm_weight_, std::vector<float>(static_cast<size_t>(head_dim_), 1.0f));

    GdnAttentionLayerParameters params;
    params.layer_idx = 0;
    params.hidden_size = conv_dim_ + value_dim_;
    params.num_key_heads = kNumHeads;
    params.num_value_heads = kNumValueHeads;
    params.head_k = head_dim_;
    params.head_v = head_dim_;
    params.conv_kernel_size = kConvKernel;
    params.chunk_size = kGdnChunkSize;
    params.conv1d_weight = conv1d_weight_;
    params.A_log = a_log_;
    params.dt_bias = dt_bias_;
    params.norm_weight = norm_weight_;
    // 布局派生量与 GatedDeltaNetAttention 的 ctor 同源（都从 GdnBlockLayout 取）。
    params.gdn_layer_idx = layout_->GdnLayerIndexOf(0);
    params.conv_state_len = layout_->ConvStateLen();
    params.state_versions = layout_->StateVersionNum();
    params.num_cache_lines = static_cast<int>(layout_->GetNumSlots());
    params.num_slots = static_cast<int>(layout_->GetNumSlots());
    params.layer_stride = static_cast<int>(layout_->PerLayerStride());
    params.conv_slot_bytes = static_cast<int>(layout_->ConvSlotBytes());
    params.conv_slot_stride_elems = static_cast<int>(layout_->ConvSlotStrideElems());
    params.rec_row_stride_elems = static_cast<int>(layout_->RecRowStrideElems());

    std::vector<std::any> init_params;
    init_params.push_back(params);
    const Status init_status = layer_.Init(init_params, runtime_config_, context_, /*rank=*/0);
    ASSERT_TRUE(init_status.OK()) << init_status.GetMessage();

    const size_t ws_bytes = layer_.GetWorkspaceSize();
    ASSERT_GT(ws_bytes, 0u);
    workspace_ =
        std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_INT8, std::vector<size_t>{ws_bytes});
    ASSERT_TRUE(layer_.SetWorkspaceBuffer(workspace_).OK());

    state_pool_ = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {layout_->TotalBytes()});
    const std::vector<uint8_t> zeros(layout_->TotalBytes(), 0);
    Memcpy(state_pool_.GetPtr<void>(), zeros.data(), zeros.size(), MEMCPY_HOST_TO_DEVICE);
    StreamSynchronize(stream_);
  }

  void UploadBf16(const Tensor& tensor, const std::vector<float>& host) {
    std::vector<uint16_t> bits(host.size());
    for (size_t i = 0; i < host.size(); ++i) bits[i] = Fp32ToHalf<bfloat16>(host[i]);
    Memcpy(tensor.GetPtr<void>(), bits.data(), bits.size() * sizeof(uint16_t), MEMCPY_HOST_TO_DEVICE);
  }

  void UploadF32(const Tensor& tensor, const std::vector<float>& host) {
    Memcpy(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(float), MEMCPY_HOST_TO_DEVICE);
  }

  void UploadI32(const Tensor& tensor, const std::vector<int32_t>& host) {
    Memcpy(tensor.GetPtr<void>(), host.data(), host.size() * sizeof(int32_t), MEMCPY_HOST_TO_DEVICE);
  }

  // 读回 bf16 输出，返回 float 值。
  std::vector<float> DownloadBf16(const Tensor& tensor) {
    StreamSynchronize(stream_);
    const size_t n = tensor.GetElementNumber();
    std::vector<uint16_t> bits(n);
    Memcpy(bits.data(), tensor.GetPtr<void>(), n * sizeof(uint16_t), MEMCPY_DEVICE_TO_HOST);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = HalfToFp32<bfloat16>(bits[i]);
    return out;
  }

  // 输出必须有限且不是整片 0（否则说明某个权重/输入没接上，或 rmsnorm 把整行清零了）。
  void ExpectFiniteAndNonZero(const std::vector<float>& out, const char* tag) {
    bool any_nonzero = false;
    for (size_t i = 0; i < out.size(); ++i) {
      ASSERT_TRUE(std::isfinite(out[i])) << tag << ": non-finite output at " << i << " = " << out[i];
      any_nonzero |= (out[i] != 0.0f);
    }
    EXPECT_TRUE(any_nonzero) << tag << ": output is all zero";
  }

  // 构造一帧投影输出（mixed_qkv / z / ba），值取小幅确定性序列。
  void MakeProjections(int tokens, Tensor& mixed_qkv, Tensor& z, Tensor& ba) {
    std::vector<float> h_mixed(static_cast<size_t>(tokens) * conv_dim_);
    std::vector<float> h_z(static_cast<size_t>(tokens) * value_dim_);
    std::vector<float> h_ba(static_cast<size_t>(tokens) * kBaDim);
    for (size_t i = 0; i < h_mixed.size(); ++i) h_mixed[i] = 0.1f * static_cast<float>((i % 7) + 1) / 7.0f;
    for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = 0.2f * static_cast<float>((i % 5) + 1) / 5.0f;
    // ba：每行 b|a 两段，都取正的小值（a 会进 softplus）。
    for (size_t i = 0; i < h_ba.size(); ++i) h_ba[i] = 0.05f * static_cast<float>((i % 3) + 1);

    mixed_qkv = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                       {static_cast<size_t>(tokens), static_cast<size_t>(conv_dim_)});
    z = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
               {static_cast<size_t>(tokens), static_cast<size_t>(value_dim_)});
    ba = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                {static_cast<size_t>(tokens), static_cast<size_t>(kBaDim)});
    UploadBf16(mixed_qkv, h_mixed);
    UploadBf16(z, h_z);
    UploadBf16(ba, h_ba);
  }

  // 一帧 fresh prefill（h0 从池里 gather 得到全 0）。with_zero_h0=true 时改走"零缓冲"快路径。
  void RunPrefill(bool with_zero_h0) {
    Tensor mixed_qkv, z, ba;
    MakeProjections(kPrefillTokens, mixed_qkv, z, ba);

    const std::vector<int32_t> h_cu_seqlens = {0, kPrefillTokens};
    const std::vector<int32_t> h_slots = {kSlot};
    Tensor cu_seqlens = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {2});
    Tensor cache_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {8});
    Tensor has_initial = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {1});
    UploadI32(cu_seqlens, h_cu_seqlens);
    // conv helper 的 cache_indices 是 [N, 8] 行主序（stride BAKED = 8），[s,0] = slot。
    std::vector<int32_t> h_cache_indices(8, 0);
    h_cache_indices[0] = kSlot;
    UploadI32(cache_indices, h_cache_indices);
    UploadI32(has_initial, {0});

    // h0 = [S, HV, K, V]，元素 = aux（bf16 激活 → FP32），全 0。
    const size_t h0_elems = static_cast<size_t>(kNumValueHeads) * head_dim_ * head_dim_;
    Tensor zero_h0 = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BYTES, {h0_elems * kAuxElemSize});
    if (with_zero_h0) {
      const std::vector<uint8_t> zeros(h0_elems * kAuxElemSize, 0);
      Memcpy(zero_h0.GetPtr<void>(), zeros.data(), zeros.size(), MEMCPY_HOST_TO_DEVICE);
    }

    Tensor output =
        Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kPrefillTokens, static_cast<size_t>(value_dim_)});

    GdnPrefillInputs pre;
    pre.common.mixed_qkv = &mixed_qkv;
    pre.common.z = &z;
    pre.common.ba = &ba;
    pre.common.state_base = state_pool_.GetPtr<void>();
    pre.num_tokens = kPrefillTokens;
    pre.num_seqs = 1;
    pre.cu_seqlens = cu_seqlens.GetPtr<int32_t>();
    pre.cu_seqlens_host = h_cu_seqlens.data();
    pre.conv_cache_indices = cache_indices.GetPtr<int32_t>();
    pre.conv_has_initial_i32 = has_initial.GetPtr<int32_t>();
    pre.conv_cache_indices_host = h_slots.data();
    pre.prefill_terminal_host = nullptr;  // 非末步：状态要回写
    pre.zero_h0 = with_zero_h0 ? zero_h0.GetPtr<void>() : nullptr;

    const Status st = layer_.ForwardPrefill(pre, &output);
    ASSERT_TRUE(st.OK()) << st.GetMessage();
    ExpectFiniteAndNonZero(DownloadBf16(output), with_zero_h0 ? "prefill(zero-h0)" : "prefill(fresh)");

    // fresh 的一次 prefill 必须把 rec state 写进池（scatter 生效），否则后续 decode 读到的仍是 0。
    StreamSynchronize(stream_);
    const size_t rec_elems = static_cast<size_t>(value_dim_) * head_dim_;  // 单 seq 的 [HV,V,K]
    std::vector<float> h_rec(rec_elems);
    const size_t rec_offset = layout_->RecLayerOffset(0) + static_cast<size_t>(kSlot) * layout_->RecRowStride();
    Memcpy(h_rec.data(), static_cast<uint8_t*>(state_pool_.GetPtr<void>()) + rec_offset, rec_elems * sizeof(float),
           MEMCPY_DEVICE_TO_HOST);
    EXPECT_TRUE(std::any_of(h_rec.begin(), h_rec.end(), [](float v) { return v != 0.0f; }))
        << "prefill did not scatter the recurrent state back to the pool";
  }

 protected:
  std::shared_ptr<Context> context_{nullptr};
  Stream stream_;
  RuntimeConfig runtime_config_;
  BaseModelConfig model_config_;
  GdnConfig gdn_config_;
  PipelineConfig pipeline_config_;
  std::unique_ptr<GdnBlockLayout> layout_;
  GatedDeltaNetLayer layer_;
  Tensor state_pool_;
  std::shared_ptr<Tensor> workspace_;
  // 非投影权重（投影由 GatedDeltaNetAttention module 持有，层测试不涉及）。
  Tensor conv1d_weight_;
  Tensor a_log_;
  Tensor dt_bias_;
  Tensor norm_weight_;
  // 由 ConfigureGeometry 填充的当前几何。
  int head_dim_ = 0;
  int key_dim_ = 0;
  int value_dim_ = 0;
  int conv_dim_ = 0;
};

// ── prefill：生产几何（head_dim=32 ⇒ K % 32 == 0 ⇒ fused_post_conv_prep）──
TEST_F(GdnLayerTest, PrefillFreshSlot) { RunPrefill(/*with_zero_h0=*/false); }

// ── prefill：全 fresh 批的零 h0 快路径（builder 给的常驻零缓冲）──
TEST_F(GdnLayerTest, PrefillWithZeroH0FastPath) { RunPrefill(/*with_zero_h0=*/true); }

// ── prefill：回退路径（gating 三连 + split-only）──
// 触发点是 GdnPostConvPrepSupported 的 `max_tokens <= 65536` 这一条 —— 它只吃
// Init 期的 max_step_token_num，所以把申报值抬到上限之外即可，几何仍是 K=V=32。
TEST_F(GdnLayerTest, PrefillWithSplitOnlyFallbackPath) {
  runtime_config_.max_step_token_num = kFallbackMaxTokens;
  BuildLayer();
  RunPrefill(/*with_zero_h0=*/false);
}

// ── decode：packed_decode 直接按 slot + stride 寻址池（无 gather/scatter）──
TEST_F(GdnLayerTest, DecodeReadsPoolBySlot) {
  // ⚠ 必须用 head_dim=128 跑 decode：XPU 的 GDN decode 算子要求 **head_dim == 128、
  //   v_head_dim % 64 == 0**（见 xSGL klx_gated_delta_net_decoder.cc 的约束检查）。
  ConfigureGeometry(/*head_dim=*/128);
  BuildLayer();

  // 先在池的 rec 行里放一组非零状态：decode 必须从这一行读（读到 NULL 行/全 0 行会输出全 0）。
  const size_t rec_elems = static_cast<size_t>(value_dim_) * head_dim_;
  const size_t rec_offset = layout_->RecLayerOffset(0) + static_cast<size_t>(kSlot) * layout_->RecRowStride();
  std::vector<float> h_rec(rec_elems);
  for (size_t i = 0; i < rec_elems; ++i) h_rec[i] = 0.01f * static_cast<float>((i % 11) + 1);
  Memcpy(static_cast<uint8_t*>(state_pool_.GetPtr<void>()) + rec_offset, h_rec.data(), rec_elems * sizeof(float),
         MEMCPY_HOST_TO_DEVICE);
  StreamSynchronize(stream_);

  Tensor mixed_qkv, z, ba;
  MakeProjections(/*tokens=*/1, mixed_qkv, z, ba);
  // slot 索引缓冲按生产的形状给足：builder 的 slot_indices_buf 是 [max_batch_size] 且整块写满，
  // 单元素缓冲后面的字节是分配器旧数据。
  Tensor slot_indices = Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {kSlotBufLen});
  UploadI32(slot_indices, std::vector<int32_t>(kSlotBufLen, kSlot));

  // 输出按 [B,T,HV,V] 分配，尾部再留余量：packed_decode 会写超出 [B,T,HV,V]
  // （见 kunlun_gdn_kernel_test.cpp 的 PackedDecodeDimOrderContractTest）；生产里 o 是
  // hidden buffer 的一个 view，测试若只给 HV*V 会写坏相邻张量。
  Tensor output =
      Tensor(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, static_cast<size_t>(value_dim_) + kOutputPadElems});

  GdnDecodeInputs dec;
  dec.common.mixed_qkv = &mixed_qkv;
  dec.common.z = &z;
  dec.common.ba = &ba;
  dec.common.state_base = state_pool_.GetPtr<void>();
  dec.num_tokens = 1;
  dec.num_decode_reqs = 1;
  dec.slot_indices = &slot_indices;

  // conv1d_update 是 in-place 的，先留一份投影值，才能判断它到底改没改 mixed_qkv。
  const std::vector<float> qkv_before = DownloadBf16(mixed_qkv);
  const Status st = layer_.ForwardDecode(dec, &output);
  ASSERT_TRUE(st.OK()) << st.GetMessage();
  EXPECT_NE(DownloadBf16(mixed_qkv), qkv_before) << "causal_conv1d_update did not modify mixed_qkv in place";

  // 池里被寻址的那一行必须被原地更新 —— 这是"递推真的执行了"的唯一硬证据。
  std::vector<float> h_rec_after(rec_elems);
  Memcpy(h_rec_after.data(), static_cast<uint8_t*>(state_pool_.GetPtr<void>()) + rec_offset,
         rec_elems * sizeof(float), MEMCPY_DEVICE_TO_HOST);
  EXPECT_NE(h_rec_after, h_rec) << "packed_decode did not update the addressed state row";

  ExpectFiniteAndNonZero(DownloadBf16(output), "decode");
}

}  // namespace

}  // namespace ksana_llm
