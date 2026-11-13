/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "kernels/nvidia/gdn_kernel_keys.h"
#include "kernels/nvidia/gdn_kernel_wrapper.h"
#include "kernels/nvidia/triton_wrapper.h"
#include "utils/singleton.h"

namespace ksana_llm {

namespace {

namespace fs = std::filesystem;

// 27B TP2 profile（gen_gdn_cubins.py CONFIGS：H_key=8, HV=24, D=5120）。
// 单测几何与 gdn_kernel_launch_test.cpp 一致，产物名可与生成器文件名逐字对拍。
GdnKernelDims MakeDims() {
  GdnKernelDims dims;
  dims.num_key_heads = 8;
  dims.num_value_heads = 24;
  dims.head_k = 128;
  dims.head_v = 128;
  dims.conv_kernel_size = 4;
  dims.chunk_size = 64;
  dims.conv_state_len = 3;
  dims.state_versions = 1;
  dims.num_cache_lines = 5;
  dims.conv_slot_stride_elems = 5120 * 3;
  dims.rec_row_stride_elems = 24 * 128 * 128;
  return dims;
}

// key 顺序复制自 TritonWrapper::kernel_key_map_ 的注册表（顺序即 cubin 文件名
// 拼接序）。helper 值 × 键序 × gen_gdn_cubins.py 文件名模板三方契约由本文件守护。
std::string BuildName(const std::string& base, const std::vector<std::string>& order, const GdnKeyMap& keys) {
  std::string name = base;
  for (const auto& key : order) {
    name += "_" + key + "_" + keys.at(key);
  }
  return name;
}

// ── 13 个 key map helper 的文件名契约测试（逐字对拍 gen_gdn_cubins.py）──────

TEST(GdnKernelKeysTest, ConvC1KeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("fused_conv_post_c1_kernel",
                      {"H", "HV", "K", "V", "BT", "L2", "GEXP", "NSEQ", "W", "S", "compute_type"},
                      GdnConvC1Keys(MakeDims())),
            "fused_conv_post_c1_kernel_H_8_HV_24_K_128_V_128_BT_16_L2_1_GEXP_0_NSEQ_0_W_4_S_2_compute_type_BF16");
}

TEST(GdnKernelKeysTest, ConvC1BoundaryKeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("fused_conv_post_c1_boundary_kernel", {"H", "HV", "K", "V", "BT", "L2", "W", "S", "compute_type"},
                      GdnConvC1BoundaryKeys(MakeDims())),
            "fused_conv_post_c1_boundary_kernel_H_8_HV_24_K_128_V_128_BT_8_L2_1_W_4_S_1_compute_type_BF16");
}

TEST(GdnKernelKeysTest, ChunkCumsumKeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("chunk_local_cumsum_scalar_kernel",
                      {"B", "H", "BT", "REV", "VL", "HF", "W", "S", "compute_type"}, GdnChunkCumsumKeys(MakeDims())),
            "chunk_local_cumsum_scalar_kernel_B_1_H_24_BT_64_REV_0_VL_1_HF_0_W_4_S_1_compute_type_BF16");
}

TEST(GdnKernelKeysTest, ChunkKktKeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("chunk_scaled_dot_kkt_fwd_kernel",
                      {"H", "Hg", "K", "BT", "BK", "VL", "G", "W", "S", "compute_type"},
                      GdnChunkKktKeys(MakeDims())),
            "chunk_scaled_dot_kkt_fwd_kernel_H_24_Hg_8_K_128_BT_64_BK_64_VL_1_G_1_W_4_S_3_compute_type_BF16");
}

TEST(GdnKernelKeysTest, ChunkInverseKeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("merge_16x16_to_64x64_inverse_kernel", {"H", "BT", "TMA", "VL", "DP", "W", "S", "compute_type"},
                      GdnChunkInverseKeys(MakeDims())),
            "merge_16x16_to_64x64_inverse_kernel_H_24_BT_64_TMA_0_VL_1_DP_ieee_W_4_S_3_compute_type_BF16");
}

TEST(GdnKernelKeysTest, ChunkWyFastKeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("gdn_recompute_w_u_fwd_kernel",
                      {"H", "Hg", "K", "V", "BT", "BK", "BV", "VL", "W", "S", "compute_type"},
                      GdnChunkWyFastKeys(MakeDims())),
            "gdn_recompute_w_u_fwd_kernel_H_24_Hg_8_K_128_V_128_BT_64_BK_64_BV_64_VL_1_W_4_S_3_compute_type_BF16");
}

TEST(GdnKernelKeysTest, ChunkHKeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("gdn_chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
                      {"H",    "Hg", "K", "V", "BT",    "BV",           "G",  "GK", "INIT", "STORE",
                       "SAVE", "VL", "W", "S", "H0OFF", "compute_type", "SSM"},
                      GdnChunkHKeys(MakeDims())),
            "gdn_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_H_24_Hg_8_K_128_V_128_BT_64_BV_64_G_1_GK_0_INIT_1_"
            "STORE_1_SAVE_1_VL_1_W_4_S_3_H0OFF_1_compute_type_BF16_SSM_bf16");
}

TEST(GdnKernelKeysTest, ChunkOKeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("chunk_fwd_kernel_o",
                      {"H", "Hg", "K", "V", "BT", "BK", "BV", "G", "VL", "W", "S", "compute_type"},
                      GdnChunkOKeys(MakeDims())),
            "chunk_fwd_kernel_o_H_24_Hg_8_K_128_V_128_BT_64_BK_64_BV_64_G_1_VL_1_W_4_S_3_compute_type_BF16");
}

TEST(GdnKernelKeysTest, RmsNormGatedKeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("rmsnorm_gated_kernel",
                      {"N", "BN", "R", "W", "S", "HB", "HZ", "NBG", "RMS", "ACT", "compute_type"},
                      GdnRmsNormGatedKeys(128)),
            "rmsnorm_gated_kernel_N_128_BN_128_R_4_W_4_S_3_HB_0_HZ_1_NBG_1_RMS_1_ACT_swish_compute_type_BF16");
}

TEST(GdnKernelKeysTest, FusedPostConvKeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("fused_post_conv_kernel",
                      {"H", "HV", "K", "V", "BK", "BV", "BT", "L2", "GEXP", "W", "S", "compute_type"},
                      GdnFusedPostConvKeys(MakeDims())),
            "fused_post_conv_kernel_H_8_HV_24_K_128_V_128_BK_128_BV_128_BT_16_L2_1_GEXP_0_W_4_S_2_compute_type_BF16");
}

TEST(GdnKernelKeysTest, ConvUpdateKeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("gdn_causal_conv1d_update_kernel",
                      {"D", "KW", "BN", "NP2", "SL", "HB", "SILU", "VL", "APC", "SPEC", "NULL", "W", "S",
                       "compute_type"},
                      GdnConvUpdateKeys(MakeDims(), /*spec=*/false)),
            "gdn_causal_conv1d_update_kernel_D_5120_KW_4_BN_256_NP2_4_SL_3_HB_0_SILU_1_VL_0_APC_0_SPEC_0_NULL_1_W_4_"
            "S_2_compute_type_BF16");
}

TEST(GdnKernelKeysTest, FusedRecurrentFwdKeysMatchGeneratorFilename) {
  GdnKernelDims dims = MakeDims();
  dims.state_versions = 2;  // mtp=1: SISQ=1+mtp=2
  dims.conv_state_len = 4;
  EXPECT_EQ(BuildName("fused_recurrent_gated_delta_rule_fwd_kernel",
                      {"H",   "HV",  "K",   "V",  "BK",   "BV",  "SISQ", "SIT", "UIS",          "INP",
                       "IBH", "L2N", "VAR", "CB", "SPEC", "KDA", "W",    "S",   "compute_type", "SSM"},
                      GdnFusedRecurrentFwdKeys(dims)),
            "fused_recurrent_gated_delta_rule_fwd_kernel_H_8_HV_24_K_128_V_128_BK_128_BV_32_SISQ_2_SIT_1_UIS_1_INP_1_"
            "IBH_0_L2N_0_VAR_1_CB_1_SPEC_1_KDA_0_W_1_S_3_compute_type_BF16_SSM_bf16");
}

TEST(GdnKernelKeysTest, PackedDecodeKeysMatchGeneratorFilename) {
  EXPECT_EQ(BuildName("fused_recurrent_gated_delta_rule_packed_decode_kernel",
                      {"SMQ", "SA", "SB", "SISQ", "H", "HV", "K", "V", "BK", "BV", "SPT", "L2N", "W", "S",
                       "compute_type", "SSM"},
                      GdnPackedDecodeKeys(MakeDims())),
            "fused_recurrent_gated_delta_rule_packed_decode_kernel_SMQ_5120_SA_48_SB_48_SISQ_1_H_8_HV_24_K_128_V_128_"
            "BK_128_BV_32_SPT_20_L2N_1_W_1_S_3_compute_type_BF16_SSM_bf16");
}

// ── 派生参数专项（dims → key 的换算规则）──────────────────────────────────

TEST(GdnKernelKeysTest, ConvUpdateKeysDeriveNp2AndFlipSpecFlags) {
  const GdnKernelDims dims = MakeDims();
  const GdnKeyMap non_spec = GdnConvUpdateKeys(dims, /*spec=*/false);
  const GdnKeyMap spec = GdnConvUpdateKeys(dims, /*spec=*/true);
  EXPECT_EQ(non_spec.at("VL"), "0");
  EXPECT_EQ(non_spec.at("SPEC"), "0");
  EXPECT_EQ(spec.at("VL"), "1");
  EXPECT_EQ(spec.at("SPEC"), "1");

  // NP2 = next_power_of_2(SL)：SL=3→4，SL=6→8，SL=9→16（MTP 档位）。
  GdnKernelDims mtp = dims;
  for (const auto& [sl, np2] : std::vector<std::pair<int, int>>{{3, 4}, {6, 8}, {9, 16}}) {
    mtp.conv_state_len = sl;
    EXPECT_EQ(GdnConvUpdateKeys(mtp, true).at("NP2"), std::to_string(np2)) << "SL=" << sl;
    EXPECT_EQ(GdnConvUpdateKeys(mtp, true).at("SL"), std::to_string(sl));
  }
}

TEST(GdnKernelKeysTest, PackedDecodeKeysDeriveStridesFromHeads) {
  const GdnKeyMap keys = GdnPackedDecodeKeys(MakeDims());
  // SMQ = conv_dim = 2*H_key*K + HV*V = 2*8*128 + 24*128 = 5120。
  EXPECT_EQ(keys.at("SMQ"), "5120");
  // SA = SB = 2*HV（interleaved ba）。
  EXPECT_EQ(keys.at("SA"), "48");
  EXPECT_EQ(keys.at("SB"), "48");
}

TEST(GdnKernelKeysTest, FusedRecurrentFwdKeysTrackStateVersions) {
  for (int sv = 1; sv <= 4; ++sv) {
    GdnKernelDims dims = MakeDims();
    dims.state_versions = sv;
    EXPECT_EQ(GdnFusedRecurrentFwdKeys(dims).at("SISQ"), std::to_string(sv));
  }
}

// ── CheckGdnKernelsAvailable：临时 kernels dir 上的存在性判定 ────────────────

// 27B TP2 / state_versions=1（非 spec）分支的全部产物名（= gen_gdn_cubins.py 输出）。
std::vector<std::string> CommonArtifactNames() {
  return {
      "fused_conv_post_c1_kernel_H_8_HV_24_K_128_V_128_BT_16_L2_1_GEXP_0_NSEQ_0_W_4_S_2_compute_type_BF16",
      "fused_conv_post_c1_boundary_kernel_H_8_HV_24_K_128_V_128_BT_8_L2_1_W_4_S_1_compute_type_BF16",
      "chunk_local_cumsum_scalar_kernel_B_1_H_24_BT_64_REV_0_VL_1_HF_0_W_4_S_1_compute_type_BF16",
      "chunk_scaled_dot_kkt_fwd_kernel_H_24_Hg_8_K_128_BT_64_BK_64_VL_1_G_1_W_4_S_3_compute_type_BF16",
      "merge_16x16_to_64x64_inverse_kernel_H_24_BT_64_TMA_0_VL_1_DP_ieee_W_4_S_3_compute_type_BF16",
      "gdn_recompute_w_u_fwd_kernel_H_24_Hg_8_K_128_V_128_BT_64_BK_64_BV_64_VL_1_W_4_S_3_compute_type_BF16",
      "gdn_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_H_24_Hg_8_K_128_V_128_BT_64_BV_64_G_1_GK_0_INIT_1_STORE_1_"
      "SAVE_1_VL_1_W_4_S_3_H0OFF_1_compute_type_BF16_SSM_bf16",
      "chunk_fwd_kernel_o_H_24_Hg_8_K_128_V_128_BT_64_BK_64_BV_64_G_1_VL_1_W_4_S_3_compute_type_BF16",
      "rmsnorm_gated_kernel_N_128_BN_128_R_4_W_4_S_3_HB_0_HZ_1_NBG_1_RMS_1_ACT_swish_compute_type_BF16",
  };
}

std::vector<std::string> NonSpecDecodeArtifactNames() {
  return {
      "gdn_causal_conv1d_update_kernel_D_5120_KW_4_BN_256_NP2_4_SL_3_HB_0_SILU_1_VL_0_APC_0_SPEC_0_NULL_1_W_4_S_2_"
      "compute_type_BF16",
      "fused_recurrent_gated_delta_rule_packed_decode_kernel_SMQ_5120_SA_48_SB_48_SISQ_1_H_8_HV_24_K_128_V_128_BK_128_"
      "BV_32_SPT_20_L2N_1_W_1_S_3_compute_type_BF16_SSM_bf16",
  };
}

std::vector<std::string> SpecDecodeArtifactNames() {
  return {
      // SL=KW-1+mtp=4，VL/SPEC=1（varlen spec 变体）。
      "gdn_causal_conv1d_update_kernel_D_5120_KW_4_BN_256_NP2_4_SL_4_HB_0_SILU_1_VL_1_APC_0_SPEC_1_NULL_1_W_4_S_2_"
      "compute_type_BF16",
      "fused_post_conv_kernel_H_8_HV_24_K_128_V_128_BK_128_BV_128_BT_16_L2_1_GEXP_0_W_4_S_2_compute_type_BF16",
      "fused_recurrent_gated_delta_rule_fwd_kernel_H_8_HV_24_K_128_V_128_BK_128_BV_32_SISQ_2_SIT_1_UIS_1_INP_1_IBH_0_"
      "L2N_0_VAR_1_CB_1_SPEC_1_KDA_0_W_1_S_3_compute_type_BF16_SSM_bf16",
  };
}

class GdnKernelCheckTest : public testing::Test {
 protected:
  void SetUp() override {
    triton_wrapper_ = Singleton<TritonWrapper>::GetInstance().get();
    saved_dir_ = triton_wrapper_->GetKernelsDir();
    root_ = fs::path(testing::TempDir()) / "ksana_gdn_check" /
            ::testing::UnitTest::GetInstance()->current_test_info()->name();
    fs::remove_all(root_);
    fs::create_directories(root_ / "gdn");
    triton_wrapper_->SetKernelsDir(root_.string());
  }

  void TearDown() override {
    triton_wrapper_->SetKernelsDir(saved_dir_);
    std::error_code ec;
    fs::remove_all(root_, ec);
  }

  // cubin + json 成对写入唯一 job 子目录（gdn/）。
  void WriteArtifactPair(const std::string& kernel_full_name) {
    for (const char* ext : {".cubin", ".json"}) {
      std::ofstream out(root_ / "gdn" / (kernel_full_name + ext));
      out << "{}";
    }
  }

  void WriteAll(const std::vector<std::string>& names) {
    for (const auto& name : names) {
      WriteArtifactPair(name);
    }
  }

  TritonWrapper* triton_wrapper_ = nullptr;
  std::string saved_dir_;
  fs::path root_;
};

TEST_F(GdnKernelCheckTest, PassesWhenAllNonSpecArtifactsPresent) {
  WriteAll(CommonArtifactNames());
  WriteAll(NonSpecDecodeArtifactNames());
  EXPECT_TRUE(CheckGdnKernelsAvailable(MakeDims()).OK());
}

TEST_F(GdnKernelCheckTest, RequiresConfiguredActivationArtifact) {
  WriteAll(CommonArtifactNames());
  WriteAll(NonSpecDecodeArtifactNames());
  EXPECT_FALSE(CheckGdnKernelsAvailable(MakeDims(), "sigmoid").OK());

  const std::string swish =
      "rmsnorm_gated_kernel_N_128_BN_128_R_4_W_4_S_3_HB_0_HZ_1_NBG_1_RMS_1_ACT_swish_compute_type_BF16";
  const std::string sigmoid =
      "rmsnorm_gated_kernel_N_128_BN_128_R_4_W_4_S_3_HB_0_HZ_1_NBG_1_RMS_1_ACT_sigmoid_compute_type_BF16";
  for (const char* ext : {".cubin", ".json"}) {
    fs::rename(root_ / "gdn" / (swish + ext), root_ / "gdn" / (sigmoid + ext));
  }
  EXPECT_TRUE(CheckGdnKernelsAvailable(MakeDims(), "sigmoid").OK());
  EXPECT_FALSE(CheckGdnKernelsAvailable(MakeDims()).OK());
}

TEST_F(GdnKernelCheckTest, FailsWhenOneCubinMissing) {
  WriteAll(CommonArtifactNames());
  WriteAll(NonSpecDecodeArtifactNames());
  // 抽走 chunk_o 的 cubin（json 保留）：整组必须判不可用。
  fs::remove(root_ / "gdn" /
             "chunk_fwd_kernel_o_H_24_Hg_8_K_128_V_128_BT_64_BK_64_BV_64_G_1_VL_1_W_4_S_3_compute_type_BF16.cubin");
  const Status status = CheckGdnKernelsAvailable(MakeDims());
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.GetMessage().find("chunk_fwd_kernel_o"), std::string::npos) << status.GetMessage();
}

TEST_F(GdnKernelCheckTest, FailsWhenJsonMissing) {
  WriteAll(CommonArtifactNames());
  WriteAll(NonSpecDecodeArtifactNames());
  // cubin 在、json 缺：运行期 LoadTritonKernelJsonFile 会 terminate，必须拦截。
  fs::remove(root_ / "gdn" /
             "chunk_fwd_kernel_o_H_24_Hg_8_K_128_V_128_BT_64_BK_64_BV_64_G_1_VL_1_W_4_S_3_compute_type_BF16.json");
  const Status status = CheckGdnKernelsAvailable(MakeDims());
  EXPECT_FALSE(status.OK());
}

TEST_F(GdnKernelCheckTest, FailsWhenArtifactDuplicatedAcrossJobDirs) {
  WriteAll(CommonArtifactNames());
  WriteAll(NonSpecDecodeArtifactNames());
  // 同名产物出现在第二个 job 子目录 → 歧义，视为不可用。
  fs::create_directories(root_ / "gdn2");
  std::ofstream out(root_ / "gdn2" /
                         "chunk_fwd_kernel_o_H_24_Hg_8_K_128_V_128_BT_64_BK_64_BV_64_G_1_VL_1_W_4_S_3_compute_type_"
                         "BF16.cubin");
  out << "{}";
  const Status status = CheckGdnKernelsAvailable(MakeDims());
  EXPECT_FALSE(status.OK());
}

TEST_F(GdnKernelCheckTest, SpecBranchRequiresSpecArtifacts) {
  GdnKernelDims dims = MakeDims();
  dims.state_versions = 2;  // mtp=1
  dims.conv_state_len = 4;

  // 只有非 spec decode 产物：spec 分支（conv SL4 + post_conv + recurrent_fwd）
  // 必须在 Init 期被拦下。
  WriteAll(CommonArtifactNames());
  WriteAll(NonSpecDecodeArtifactNames());
  Status status = CheckGdnKernelsAvailable(dims);
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.GetMessage().find("gdn_causal_conv1d_update_kernel"), std::string::npos) << status.GetMessage();

  // 补齐 spec 三件后通过。
  WriteAll(SpecDecodeArtifactNames());
  EXPECT_TRUE(CheckGdnKernelsAvailable(dims).OK());
}

TEST_F(GdnKernelCheckTest, EmptyKernelsDirAlwaysFails) {
  const Status status = CheckGdnKernelsAvailable(MakeDims());
  EXPECT_FALSE(status.OK());
  EXPECT_NE(status.GetMessage().find("fused_conv_post_c1_kernel"), std::string::npos) << status.GetMessage();
  EXPECT_NE(status.GetMessage().find("H=8"), std::string::npos) << status.GetMessage();
}

}  // namespace

}  // namespace ksana_llm
