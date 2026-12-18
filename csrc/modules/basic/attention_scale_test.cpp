/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <gtest/gtest.h>

#include <array>
#include <stdexcept>

#include "models/llama/llama_model_config.h"
#include "modules/basic/flash_attention.h"
#include "modules/basic/paged_attention.h"

namespace ksana_llm {

class AttentionScaleValidationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    creation_context_.rank = 0;
    creation_context_.pipeline_config.lower_layer_idx = 0;
    attention_config_.idx = 0;
    attention_config_.layer_info.base_cfg = &model_config_;
    attention_config_.layer_info.k_scales_ptr = k_scales_.data();
    attention_config_.layer_info.k_scales_size = k_scales_.size();
    attention_config_.layer_info.v_scales_ptr = v_scales_.data();
    attention_config_.layer_info.v_scales_size = v_scales_.size();
  }

  LlamaModelConfig model_config_;
  LayerCreationContext creation_context_;
  AttentionCreationConfig attention_config_;
  std::array<float, 2> k_scales_{1.0f, 1.0f};
  std::array<float, 2> v_scales_{1.0f, 1.0f};
};

TEST_F(AttentionScaleValidationTest, FlashAttentionRejectsMissingScaleStorage) {
  attention_config_.layer_info.k_scales_ptr = nullptr;
  EXPECT_THROW(FlashAttention(/*is_neox=*/true, creation_context_, attention_config_), std::runtime_error);
}

TEST_F(AttentionScaleValidationTest, PagedAttentionRejectsIndexOutsideEitherScaleArray) {
  creation_context_.pipeline_config.lower_layer_idx = 1;
  attention_config_.layer_info.v_scales_size = 1;
  EXPECT_THROW(PagedAttention(/*is_neox=*/true, creation_context_, attention_config_), std::runtime_error);
}

}  // namespace ksana_llm
