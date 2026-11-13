/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <memory>
#include <string>

#include "models/qwen4_exp/qwen4_exp_test_helper.h"

namespace ksana_llm {

TEST_F(Qwen4ExpTest, PrefillAndDecode) {
#ifndef ENABLE_CUDA
  GTEST_SKIP() << "CUDA is disabled.";
#else
  const Status gdn_status = CheckQwen4ExpGdnKernels();
  if (!gdn_status.OK()) {
    GTEST_SKIP() << gdn_status.GetMessage();
  }
  // hc_mix AOT cube canary：混用 ResolveKernelArtifact（产物在 job 子目录下，手拼
  // 路径会漏判），缺失时优雅 skip 而不是 forward 中途 throw。
  try {
    Singleton<TritonWrapper>::GetInstance()->ResolveKernelArtifact(kHcMixStem, ".cubin");
    Singleton<TritonWrapper>::GetInstance()->ResolveKernelArtifact(kHcMixStem, ".json");
  } catch (const std::exception&) {
    GTEST_SKIP() << "hc_mix AOT cubin not found under "
                 << Singleton<TritonWrapper>::GetInstance()->GetKernelsDir()
                 << "; re-run cmake without DISABLE_GENERATE_TRITON_KERNEL";
  }
  if (!HasFusedMoeCanary()) {
    GTEST_SKIP() << "fused_moe top_k_8 cubin not found under "
                 << Singleton<TritonWrapper>::GetInstance()->GetKernelsDir()
                 << " (build-time fused_moe creator did not run on this machine)";
  }

  // 虚拟模型几何：FakeWeight 供数，config.json 只需驱动 parser 建几何 + hc/ple/qsa
  // 超参。hc 几何必须与 AOT cube 一致（见 kHc/kHidden 注释）；不含 indexer_n_heads
  // （QSA 关）与 ple_layer_ids（PLE 关），也不含 mtp_num_hidden_layers（MTP 关）。
  const std::string model_dir = WriteVirtualModelConfig(R"JSON({
    "architectures": ["Qwen4ExpForConditionalGeneration"],
    "bos_token_id": 1,
    "eos_token_id": 2,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 2560,
    "intermediate_size": 512,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 16,
    "max_position_embeddings": 128,
    "model_type": "qwen4_exp",
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "num_experts": 64,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "num_hidden_layers": 4,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "vocab_size": 4096,
    "torch_dtype": "bfloat16",
    "hc_count": 4,
    "hc_lowrank": 320
  })JSON");
  const std::string config_path = WriteTestYaml(model_dir);
  InitializeTestEnvironment(model_dir, config_path);

  auto weight = std::make_shared<FakeQwen4ExpWeight>(*model_config, runtime_config, 0);

  RunForward<Qwen4ExpModel>(weight);
#endif
}

}  // namespace ksana_llm
