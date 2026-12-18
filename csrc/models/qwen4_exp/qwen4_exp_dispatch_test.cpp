/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <memory>
#include <string>

#include "models/qwen4_exp/qwen4_exp_test_helper.h"

namespace ksana_llm {

TEST_F(Qwen4ExpTest, PrefillAndDecodeWithPle) {
#ifndef ENABLE_CUDA
  GTEST_SKIP() << "CUDA is disabled.";
#else
  const Status gdn_status = CheckQwen4ExpGdnKernels();
  if (!gdn_status.OK()) {
    GTEST_SKIP() << gdn_status.GetMessage();
  }
  try {
    Singleton<TritonWrapper>::GetInstance()->ResolveKernelArtifact(kHcMixStem, ".cubin");
    Singleton<TritonWrapper>::GetInstance()->ResolveKernelArtifact(kHcMixStem, ".json");
    // PLE 的 ngram hash 是 triton AOT kernel（无 constexpr key，单个变体）。
    Singleton<TritonWrapper>::GetInstance()->ResolveKernelArtifact(kPleNgramHashStem, ".cubin");
    Singleton<TritonWrapper>::GetInstance()->ResolveKernelArtifact(kPleNgramHashStem, ".json");
  } catch (const std::exception& e) {
    GTEST_SKIP() << "AOT cubin missing under " << Singleton<TritonWrapper>::GetInstance()->GetKernelsDir() << ": "
                 << e.what();
  }
  if (!HasFusedMoeCanary()) {
    GTEST_SKIP() << "fused_moe top_k_8 cubin not found under "
                 << Singleton<TritonWrapper>::GetInstance()->GetKernelsDir()
                 << " (build-time fused_moe creator did not run on this machine)";
  }

  // ple_layer_ids：[2] 是 HF 1-based，即 HF 层 1。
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
    "hc_lowrank": 320,
    "ple_layer_ids": [2]
  })JSON");
  const std::string config_path = WriteTestYaml(model_dir);
  InitializeTestEnvironment(model_dir, config_path);

  auto weight = std::make_shared<FakeQwen4ExpWeight>(*model_config, runtime_config, 0);

  RunForward<Qwen4ExpModel>(weight);
#endif
}

}  // namespace ksana_llm
