/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "layers/moe_layer.h"
#include "test.h"

#include "configure/environment.h"
#include "configure/global_context.h"
#include "utils/singleton.h"

namespace ksana_llm {

// 最小 context:GetWorkspaceSizeT 的 DeepEP 分支只读 tensor-parallel size(纯配置计算,
// 不需要 device / nccl 初始化)。
static std::shared_ptr<Context> MakeWorkspaceContext(size_t tensor_parallel_size) {
  auto context = std::make_shared<Context>();
  const auto& env = Singleton<Environment>::GetInstance();
  context->global.reset(new GlobalContext(tensor_parallel_size, /*attn_data_parallel_size=*/1,
                                          /*pipeline_parallel_size=*/1, env));
  context->global->InitDistributedConfig();
  return context;
}

class MoeLayerWorkspaceTest : public testing::Test {
 protected:
  void SetupLayerMembers(MoeLayer& layer, bool low_latency_mode, DataType compute_dtype) {
    // inter_data_type_ 用于 DISPATCH_BY_3_DTYPE 选择模板参数 T，始终用 BF16
    layer.inter_data_type_ = DataType::TYPE_BF16;
    layer.params_.max_token_num = kMaxTokenNum;
    layer.params_.expert_topk = kExpertTopk;
    layer.params_.expert_num_per_node = kExpertNumPerNode;
    layer.params_.expert_hidden_size = kExpertHiddenSize;
    layer.params_.expert_inter_size = kExpertInterSize;
    layer.params_.use_vllm_moe = true;
    layer.low_latency_mode_ = low_latency_mode;
    layer.using_deepep_ = low_latency_mode;
    layer.low_latency_max_tokens_ = low_latency_mode ? kLowLatencyMaxTokens : 0;
    layer.rank_ = 0;
    layer.params_.tp_size = 1;
    layer.use_lora_ = false;
    layer.max_ws_bytes_ = 0;
    layer.compute_dtype_ = compute_dtype;
    layer.weight_dtype_ = compute_dtype;
    layer.block_shape_ = {128, 128};
    layer.global_expert_para_size_ = low_latency_mode ? kGlobalExpertParaSize : 1;
    layer.w4afp8_moe_backend_ = W4AFP8_MOE_BACKEND::Default;

    // 初始化所有 size 成员为 0
    layer.topk_weights_ptr_size = 0;
    layer.topk_ids_ptr_size = 0;
    layer.ll_output_size = 0;
    layer.expert_num_tokens_size = 0;
    layer.batched_intermediate_output_size = 0;
    layer.batched_silu_output_size = 0;
    layer.a1_q_size = 0;
    layer.a1_scale_size = 0;
    layer.a2_q_size = 0;
    layer.a2_scale_size = 0;
    layer.a1_and_a2_q_size = 0;
    layer.a1_and_a2_scale_size = 0;
    layer.dequant_workspace_size = 0;
    layer.max_fused_id_buffer_size = 0;
    layer.intermediate_cache1_size = 0;
    layer.intermediate_cache2_size = 0;
    layer.intermediate_cache3_size = 0;
    layer.intermediate_cache1_and_cache3_size = 0;
  }

  static constexpr size_t kMaxTokenNum = 256;
  static constexpr size_t kLowLatencyMaxTokens = 32;
  static constexpr size_t kExpertTopk = 4;
  static constexpr size_t kExpertNumPerNode = 8;
  static constexpr size_t kExpertHiddenSize = 256;
  static constexpr size_t kExpertInterSize = 512;
  static constexpr size_t kGlobalExpertParaSize = 2;
};

TEST_F(MoeLayerWorkspaceTest, LLModeWorkspaceSize_BF16) {
  MoeLayer layer;
  SetupLayerMembers(layer, /*low_latency_mode=*/true, DataType::TYPE_BF16);

  size_t ws = layer.GetWorkspaceSize();

  // LL 模式下基本 buffer 应该 > 0
  EXPECT_GT(layer.topk_weights_ptr_size, size_t(0));
  EXPECT_GT(layer.topk_ids_ptr_size, size_t(0));
  EXPECT_GT(layer.ll_output_size, size_t(0));
  EXPECT_GT(layer.expert_num_tokens_size, size_t(0));
  EXPECT_GT(layer.batched_intermediate_output_size, size_t(0));
  EXPECT_GT(layer.batched_silu_output_size, size_t(0));

  // BF16 不需要 FP8 量化 buffer
  EXPECT_EQ(layer.a1_q_size, size_t(0));
  EXPECT_EQ(layer.a1_scale_size, size_t(0));

  // low_latency_max_tokens_ 是单卡 token 上限。本卡 packed recv 槽位数是
  // local_experts * num_ranks * 该上限，ll_output_ 和专家计算 scratch 都按这个开。
  const size_t max_dispatch_token_num = kExpertNumPerNode * kGlobalExpertParaSize * kLowLatencyMaxTokens;
  EXPECT_EQ(layer.dispatch_recv_capacity_rows_, max_dispatch_token_num);
  EXPECT_GE(layer.ll_output_size, max_dispatch_token_num * kExpertHiddenSize * sizeof(uint16_t));
  EXPECT_GE(layer.batched_intermediate_output_size, max_dispatch_token_num * kExpertInterSize * 2 * sizeof(uint16_t));
  EXPECT_GE(layer.batched_silu_output_size, max_dispatch_token_num * kExpertInterSize * sizeof(uint16_t));

  // workspace 应该等于所有 buffer 之和
  size_t expected_total = layer.topk_weights_ptr_size + layer.topk_ids_ptr_size + layer.ll_output_size +
                          layer.expert_num_tokens_size + layer.batched_intermediate_output_size +
                          layer.batched_silu_output_size;
  EXPECT_EQ(ws, expected_total);
}

TEST_F(MoeLayerWorkspaceTest, LLModeWorkspaceSize_FP8) {
  MoeLayer layer;
  SetupLayerMembers(layer, /*low_latency_mode=*/true, DataType::TYPE_BLOCK_FP8_E4M3);

  size_t ws = layer.GetWorkspaceSize();

  // LL 模式下基本 buffer 应该 > 0
  EXPECT_GT(layer.topk_weights_ptr_size, size_t(0));
  EXPECT_GT(layer.topk_ids_ptr_size, size_t(0));
  EXPECT_GT(layer.ll_output_size, size_t(0));
  EXPECT_GT(layer.expert_num_tokens_size, size_t(0));
  EXPECT_GT(layer.batched_intermediate_output_size, size_t(0));
  EXPECT_GT(layer.batched_silu_output_size, size_t(0));

  // FP8 模式需要 a1_q 和 a1_scale
  EXPECT_GT(layer.a1_q_size, size_t(0));
  EXPECT_GT(layer.a1_scale_size, size_t(0));

  // workspace 应该等于所有 buffer 之和（包括 FP8 buffer）
  size_t expected_total = layer.topk_weights_ptr_size + layer.topk_ids_ptr_size + layer.ll_output_size +
                          layer.expert_num_tokens_size + layer.batched_intermediate_output_size +
                          layer.batched_silu_output_size + layer.a1_q_size + layer.a1_scale_size;
  EXPECT_EQ(ws, expected_total);
}

TEST_F(MoeLayerWorkspaceTest, NormalModeWorkspaceSize_BF16) {
  MoeLayer layer;
  SetupLayerMembers(layer, /*low_latency_mode=*/false, DataType::TYPE_BF16);

  size_t ws = layer.GetWorkspaceSize();

  // Normal 模式下基本 buffer 应该 > 0
  EXPECT_GT(layer.topk_weights_ptr_size, size_t(0));
  EXPECT_GT(layer.topk_ids_ptr_size, size_t(0));
  EXPECT_GT(layer.max_fused_id_buffer_size, size_t(0));
  EXPECT_GT(layer.intermediate_cache1_and_cache3_size, size_t(0));

  // BF16 不需要 FP8 量化 buffer
  EXPECT_EQ(layer.a1_and_a2_q_size, size_t(0));
  EXPECT_EQ(layer.a1_and_a2_scale_size, size_t(0));

  // LL 专用 buffer 应为 0
  EXPECT_EQ(layer.ll_output_size, size_t(0));
  EXPECT_EQ(layer.expert_num_tokens_size, size_t(0));
}

TEST_F(MoeLayerWorkspaceTest, NormalModeWorkspaceSize_FP8) {
  MoeLayer layer;
  SetupLayerMembers(layer, /*low_latency_mode=*/false, DataType::TYPE_BLOCK_FP8_E4M3);

  size_t ws = layer.GetWorkspaceSize();

  // Normal FP8 模式: 需要 a1/a2 量化 buffer
  EXPECT_GT(layer.topk_weights_ptr_size, size_t(0));
  EXPECT_GT(layer.topk_ids_ptr_size, size_t(0));
  EXPECT_GT(layer.a1_and_a2_q_size, size_t(0));
  EXPECT_GT(layer.a1_and_a2_scale_size, size_t(0));

  // LL 专用 buffer 应为 0
  EXPECT_EQ(layer.ll_output_size, size_t(0));
  EXPECT_EQ(layer.expert_num_tokens_size, size_t(0));
}

// per-tensor FP8（hpc-ops 路径）只需要 a1_q，不需要 per-token 的 a1_scale 平面：
// 激活的量化尺度是一个标量权重（w1->input_scales），中间量化在 fused kernel 自己的 scratch 里完成。
TEST_F(MoeLayerWorkspaceTest, NormalModeWorkspaceSize_PerTensorFP8) {
  MoeLayer layer;
  SetupLayerMembers(layer, /*low_latency_mode=*/false, DataType::TYPE_FP8_E4M3);

  size_t ws = layer.GetWorkspaceSize();

  EXPECT_GT(layer.topk_weights_ptr_size, size_t(0));
  EXPECT_GT(layer.topk_ids_ptr_size, size_t(0));
  // a1_q 覆盖 [max_token_num, hidden] 个 fp8 元素
  EXPECT_GE(layer.a1_q_size, kMaxTokenNum * kExpertHiddenSize * sizeof(char));
  EXPECT_EQ(layer.a1_and_a2_q_size, layer.a1_q_size);

  // 不分配 blockwise 才需要的 scale / a2 buffer
  EXPECT_EQ(layer.a1_scale_size, size_t(0));
  EXPECT_EQ(layer.a2_q_size, size_t(0));
  EXPECT_EQ(layer.a1_and_a2_scale_size, size_t(0));
  EXPECT_EQ(layer.dequant_workspace_size, size_t(0));

  // LL 专用 buffer 应为 0
  EXPECT_EQ(layer.ll_output_size, size_t(0));
  EXPECT_EQ(layer.expert_num_tokens_size, size_t(0));

  // workspace 应该等于所有 buffer 之和
  size_t expected_total = layer.topk_weights_ptr_size + layer.topk_ids_ptr_size + layer.max_fused_id_buffer_size +
                          layer.intermediate_cache1_and_cache3_size + layer.intermediate_cache2_size +
                          layer.a1_and_a2_q_size;
  EXPECT_EQ(ws, expected_total);
}

// 与 MoeLayer::GetWorkspaceSizeT 的 normal-DeepEP 布局一致：recv 区在 offset 0，
// 行数 = 对齐后的字节数 / hidden 行宽。不读 layer 上已经写好的 capacity。
static size_t Align256(size_t size) { return (size + 255) & ~size_t{255}; }

static size_t ExpectedDispatchM(size_t max_token_num, size_t tp, size_t global_ep) {
  const size_t send_tokens = tp > 1 ? (max_token_num + tp - 1) / tp : max_token_num;
  const size_t worst_recv_tokens = global_ep * send_tokens;
  return std::max(max_token_num, worst_recv_tokens);
}

static size_t ExpectedDispatchRecvBytes(size_t dispatch_m, size_t topk, size_t hidden) {
  return Align256(dispatch_m * topk * hidden * sizeof(uint16_t));
}

// DeepEP normal 模式把 recv 区开在 workspace offset 0。capacity 必须由这块区域的
// 字节数 / hidden 行宽得到，而不是 topk 权重区的字节数。
TEST_F(MoeLayerWorkspaceTest, DeepEPNormalModeWorkspaceSize_BF16) {
  MoeLayer layer;
  SetupLayerMembers(layer, /*low_latency_mode=*/false, DataType::TYPE_BF16);
  layer.using_deepep_ = true;
  layer.global_expert_para_size_ = kGlobalExpertParaSize;  // 2: worst_recv = 2 x max_token_num
  layer.dp_size_ = 1;
  layer.context_ = MakeWorkspaceContext(/*tensor_parallel_size=*/1);

  size_t ws = layer.GetWorkspaceSize();

  const size_t dispatch_m = ExpectedDispatchM(kMaxTokenNum, /*tp=*/1, kGlobalExpertParaSize);
  const size_t dispatch_bytes = ExpectedDispatchRecvBytes(dispatch_m, kExpertTopk, kExpertHiddenSize);
  const size_t row_bytes = kExpertHiddenSize * sizeof(uint16_t);
  EXPECT_EQ(layer.dispatch_recv_size, dispatch_bytes);
  EXPECT_EQ(layer.dispatch_recv_capacity_rows_, dispatch_bytes / row_bytes);
  // topk 元数据会被 DeepEP 按 recv 行数写回，必须按 dispatch_m 而不是 max_token_num 开。
  EXPECT_EQ(layer.topk_weights_ptr_size, Align256(dispatch_m * kExpertTopk * sizeof(float)));
  EXPECT_EQ(layer.topk_ids_ptr_size, Align256(dispatch_m * kExpertTopk * sizeof(int64_t)));
  EXPECT_GT(layer.max_fused_id_buffer_size, size_t(0));
  EXPECT_GT(layer.intermediate_cache1_and_cache3_size, size_t(0));
  EXPECT_EQ(layer.ll_output_size, size_t(0));
  EXPECT_EQ(layer.expert_num_tokens_size, size_t(0));

  const size_t expected_total = layer.dispatch_recv_size + layer.topk_weights_ptr_size + layer.topk_ids_ptr_size +
                                layer.max_fused_id_buffer_size + layer.intermediate_cache1_and_cache3_size +
                                layer.intermediate_cache2_size + layer.a1_and_a2_q_size + layer.a1_and_a2_scale_size +
                                layer.dequant_workspace_size;
  EXPECT_EQ(ws, expected_total);
  // recv 区是总 workspace 的前缀，capacity 反推的字节数不能超出这块前缀。
  EXPECT_EQ(layer.dispatch_recv_capacity_rows_ * row_bytes, layer.dispatch_recv_size);
}

// TP>1 + token-parallel MoE 时 send_tokens = ceil(max_token_num/tp)，recv 区随之变小。
TEST_F(MoeLayerWorkspaceTest, DeepEPNormalTokenParallelWorkspaceSize) {
  MoeLayer layer;
  SetupLayerMembers(layer, /*low_latency_mode=*/false, DataType::TYPE_BF16);
  layer.using_deepep_ = true;
  layer.global_expert_para_size_ = kGlobalExpertParaSize;
  layer.dp_size_ = 1;
  layer.context_ = MakeWorkspaceContext(/*tensor_parallel_size=*/2);

  size_t ws = layer.GetWorkspaceSize();

  EXPECT_TRUE(layer.IsTokenParallelMoeEnabled());
  const size_t dispatch_m = ExpectedDispatchM(kMaxTokenNum, /*tp=*/2, kGlobalExpertParaSize);
  const size_t dispatch_bytes = ExpectedDispatchRecvBytes(dispatch_m, kExpertTopk, kExpertHiddenSize);
  const size_t row_bytes = kExpertHiddenSize * sizeof(uint16_t);
  EXPECT_LT(dispatch_m, ExpectedDispatchM(kMaxTokenNum, /*tp=*/1, kGlobalExpertParaSize));
  EXPECT_EQ(layer.dispatch_recv_size, dispatch_bytes);
  EXPECT_EQ(layer.dispatch_recv_capacity_rows_, dispatch_bytes / row_bytes);
  EXPECT_EQ(ws, layer.dispatch_recv_size + layer.topk_weights_ptr_size + layer.topk_ids_ptr_size +
                    layer.max_fused_id_buffer_size + layer.intermediate_cache1_and_cache3_size +
                    layer.intermediate_cache2_size + layer.a1_and_a2_q_size + layer.a1_and_a2_scale_size +
                    layer.dequant_workspace_size);
}

}  // namespace ksana_llm
