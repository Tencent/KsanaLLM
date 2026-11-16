/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "executor/model_executor.h"

#include <memory>
#include <vector>

#include "models/base/base_model.h"
#include "models/base/draft_model_interface.h"
#include "runtime/fast_path_controller.h"
#include "tests/test.h"

namespace ksana_llm {
namespace {

class RowTagDraftModel : public DraftModelInterface {
 public:
  Status ForwardLayer(std::vector<Tensor>&, ForwardingContext&) override { return Status(); }
};

// Exercise the executor's actual dispatch and frozen offsets without allocating device buffers.
class RowTagModel : public BaseModel {
 public:
  explicit RowTagModel(bool has_draft) : has_draft_(has_draft) {}

  Status Forward(std::shared_ptr<BaseWeight>&, std::vector<ForwardRequest>& reqs, HiddenUnitDeviceBuffer*, RunMode,
                 size_t, const int64_t*, bool) override {
    std::vector<uint64_t> batch;
    size_t hidden_row = hidden_row_offset_;
    size_t logits_row = reqs.front().logits_offset;
    for (const auto& req : reqs) {
      batch.push_back(req.req_id);
      for (size_t row = 0; row < req.GetInputIdsLength(); ++row) {
        if (hidden_row >= hidden.size()) {
          ADD_FAILURE() << "hidden overflow at req " << req.req_id << " row " << row;
          return Status(RET_RUNTIME_FAILED, "hidden buffer too small for the layout under test");
        }
        hidden[hidden_row++] = req.req_id * 100 + row;
      }
      for (size_t row = 0; row < req.own_logits_row_num; ++row) {
        if (logits_row >= logits.size()) {
          ADD_FAILURE() << "logits overflow at req " << req.req_id << " row " << row;
          return Status(RET_RUNTIME_FAILED, "logits buffer too small for the layout under test");
        }
        logits[logits_row++] = req.req_id * 100 + row;
      }
    }
    batches.push_back(std::move(batch));
    return Status();
  }

  float* GetLogitsPtr() override { return logits.data(); }
  DraftModelInterface* GetDraftModel() const override { return has_draft_ ? &draft_ : nullptr; }
  void SetDraftRowOffset(size_t row_offset) override { hidden_row_offset_ = row_offset; }

  std::vector<uint64_t> hidden = std::vector<uint64_t>(12, 0);
  std::vector<float> logits = std::vector<float>(5, -1);
  std::vector<std::vector<uint64_t>> batches;

 private:
  bool has_draft_;
  size_t hidden_row_offset_ = 0;
  mutable RowTagDraftModel draft_;
};

class ModelExecutorMtpLayoutTest : public testing::Test {
 protected:
  void SetUp() override {
    FastPathController::GetInstance().ResetForTesting();
    auto context = std::make_shared<Context>();
    context->global = std::make_shared<GlobalContext>(1, 1, 1, nullptr);
    config_ = std::make_shared<BaseModelConfig>();
    config_->type = "glm5_next";
    instance_ = std::make_shared<ModelInstance>(RuntimeConfig{}, context, config_);
    executor_.SetModelInstance(instance_);
  }

  void TearDown() override { FastPathController::GetInstance().ResetForTesting(); }

  std::shared_ptr<NewModelInput> MixedInput() {
    auto input = std::make_shared<NewModelInput>();
    input->run_mode = RunMode::kMain;
    // The input order interleaves fresh context, target verify, and a cached context tail.
    for (const auto& spec : std::vector<std::vector<size_t>>{{1, 8, 0, 1, 0}, {2, 3, 64, 3, 1}, {3, 1, 64, 1, 4}}) {
      ForwardRequest req;
      req.req_id = spec[0];
      req.infer_stage = spec[0] == 2 ? InferStage::kDecode : InferStage::kContext;
      req.kv_cached_token_num = spec[2];
      req.prefix_cache_len = spec[2];
      req.forwarding_tokens = std::make_shared<std::vector<int>>(spec[1] + spec[2], 1);
      req.own_logits_row_num = spec[3];
      req.logits_offset = spec[4];
      input->reqs.push_back(req);
    }
    return input;
  }

  std::shared_ptr<BaseModelConfig> config_;
  std::shared_ptr<ModelInstance> instance_;
  ModelExecutor executor_;
};

TEST_F(ModelExecutorMtpLayoutTest, GlmMtpStageRowsMatchPublishedSamplingOffsets) {
  // The stage split still has to keep its own logits rows when the runtime falls back to it.
  executor_.SetKunlunMixedForward(false);
  auto model = std::make_shared<RowTagModel>(true);
  instance_->model_instance_ = model;
  auto output = std::make_shared<NewModelOutput>();
  ASSERT_TRUE(executor_.Forward(MixedInput(), nullptr, output).OK());
  EXPECT_EQ(model->batches, (std::vector<std::vector<uint64_t>>{{1, 3}, {2}}));
  EXPECT_EQ(model->hidden, (std::vector<uint64_t>{100, 101, 102, 103, 104, 105, 106, 107, 300, 200, 201, 202}));
  EXPECT_EQ(model->logits, (std::vector<float>{100, 300, 200, 201, 202}));
  EXPECT_EQ(output->frozen_logits_offsets, (std::vector<size_t>{0, 2, 1}));
}

TEST_F(ModelExecutorMtpLayoutTest, GlmMtpRunsMixedAndPublishesRequestOrderOffsets) {
  // mixed path: GLM MTP now books dense logits rows in request order instead of per stage.
  auto model = std::make_shared<RowTagModel>(true);
  instance_->model_instance_ = model;
  auto output = std::make_shared<NewModelOutput>();
  ASSERT_TRUE(executor_.Forward(MixedInput(), nullptr, output).OK());
  EXPECT_EQ(model->batches, (std::vector<std::vector<uint64_t>>{{1, 2, 3}}));
  EXPECT_EQ(output->frozen_logits_offsets, (std::vector<size_t>{0, 1, 4}));
}

TEST_F(ModelExecutorMtpLayoutTest, GlmWithoutMtpKeepsMixedDispatch) {
  auto model = std::make_shared<RowTagModel>(false);
  instance_->model_instance_ = model;
  auto output = std::make_shared<NewModelOutput>();
  ASSERT_TRUE(executor_.Forward(MixedInput(), nullptr, output).OK());
  EXPECT_EQ(model->batches, (std::vector<std::vector<uint64_t>>{{1, 2, 3}}));
  EXPECT_EQ(output->frozen_logits_offsets, (std::vector<size_t>{0, 1, 4}));
}

TEST_F(ModelExecutorMtpLayoutTest, OtherDraftModelsKeepMixedDispatch) {
  config_->type = "deepseek_v3";
  auto model = std::make_shared<RowTagModel>(true);
  instance_->model_instance_ = model;
  ASSERT_TRUE(executor_.Forward(MixedInput(), nullptr, std::make_shared<NewModelOutput>()).OK());
  EXPECT_EQ(model->batches, (std::vector<std::vector<uint64_t>>{{1, 2, 3}}));
}

TEST_F(ModelExecutorMtpLayoutTest, MixedOffKeepsExistingStageDispatch) {
  executor_.SetKunlunMixedForward(false);
  auto model = std::make_shared<RowTagModel>(false);
  instance_->model_instance_ = model;
  ASSERT_TRUE(executor_.Forward(MixedInput(), nullptr, std::make_shared<NewModelOutput>()).OK());
  EXPECT_EQ(model->batches, (std::vector<std::vector<uint64_t>>{{1, 3}, {2}}));
}

TEST_F(ModelExecutorMtpLayoutTest, DsparkKeepsWholeBatchDispatch) {
  auto model = std::make_shared<RowTagModel>(true);
  instance_->model_instance_ = model;
  executor_.SetKunlunMixedForward(false);
  auto input = MixedInput();
  input->run_mode = RunMode::kDSpark;
  ASSERT_TRUE(executor_.Forward(input, nullptr, std::make_shared<NewModelOutput>()).OK());
  EXPECT_EQ(model->batches, (std::vector<std::vector<uint64_t>>{{1, 2, 3}}));
}

}  // namespace
}  // namespace ksana_llm
