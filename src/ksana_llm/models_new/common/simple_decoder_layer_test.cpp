/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include <stdlib.h>
#include <filesystem>

#include "ksana_llm/block_manager/block_manager.h"
#include "ksana_llm/models_new/baichuan/new_baichuan_model.h"
#include "ksana_llm/models_new/llama/new_llama_model.h"
#include "ksana_llm/models_new/qwen/new_qwen_model.h"
#include "ksana_llm/samplers/sampler.h"
#include "ksana_llm/utils/calc_intvec_hash.h"
#include "ksana_llm/utils/get_custom_weight_name.h"
#include "ksana_llm/utils/search_path.h"
#include "ksana_llm/utils/singleton.h"
#include "tests/test.h"

#include "ksana_llm/models/base/fake_weight_for_test.h"
#include "ksana_llm/models_new/common/model_test_helper.h"
#include "ksana_llm/utils/utils.h"

using namespace ksana_llm;

std::string vector_to_string(const std::vector<float> &vec) {
  std::ostringstream oss;
  oss << " {";

  for (size_t i = 0; i < vec.size(); ++i) {
    oss << std::fixed << std::setprecision(6) << vec[i] << "f";
    if (i != vec.size() - 1) {
      oss << ", ";
      if ((i + 1) % 10 == 0) {
        oss << "\n    ";
      }
    }
  }
  oss << "};";
  return oss.str();
}

std::map<std::string, std::vector<std::vector<float>>> model_hidden_stat_baselines;
const char LLAMA_MODEL_NAME[] = "llama";
const char BAICHUAN_MODEL_NAME[] = "baichuan";
const char QWEN_MODEL_NAME[] = "qwen";

class TestThresholds {
 public:
  TestThresholds(float prefill_dist_thresh, float decode_dist_thresh, float prefill_perf_thresh,
                 float decode_perf_thresh)
      : prefill_dist_thresh_(prefill_dist_thresh),
        decode_dist_thresh_(decode_dist_thresh),
        prefill_perf_thresh_(prefill_perf_thresh),
        decode_perf_thresh_(decode_perf_thresh) {}

  float GetPrefillDistThresh() const { return prefill_dist_thresh_; }
  float GetDecodeDistThresh() const { return decode_dist_thresh_; }
  float GetPrefillPerfThresh() const { return prefill_perf_thresh_; }
  float GetDecodePerfThresh() const { return decode_perf_thresh_; }

  void SetPrefillDistThresh(float value) { prefill_dist_thresh_ = value; }
  void SetDecodeDistThresh(float value) { decode_dist_thresh_ = value; }
  void SetPrefillPerfThresh(float value) { prefill_perf_thresh_ = value; }
  void SetDecodePerfThresh(float value) { decode_perf_thresh_ = value; }

 private:
  float prefill_dist_thresh_;  // Threshold for prefill distance comparison
  float decode_dist_thresh_;   // Threshold for decode distance comparison
  float prefill_perf_thresh_;  // Threshold for prefill performance (milliseconds)
  float decode_perf_thresh_;   // Threshold for decode performance (milliseconds)
};

void InitModelOutputBaseline();
class FakeLlamaWeightTest : public testing::Test {
 protected:
  void SetUp() override {
    InitLoguru();
    context_ = std::make_shared<Context>(1, 1);
    // 解析 config.json,初始化 ModelConfig 以及 BlockManager
    std::filesystem::path current_path = __FILE__;
    std::filesystem::path parent_path = current_path.parent_path();
    std::filesystem::path config_path_relate = parent_path / "../../../../examples/llama7b/ksana_llm.yaml";
    std::string config_path = std::filesystem::absolute(config_path_relate).string();

    std::filesystem::path model_config_path_relate = parent_path / "../../../../tests/tiny_model_configs";
    std::string model_config_path = std::filesystem::absolute(model_config_path_relate).string();

    const auto &env = Singleton<Environment>::GetInstance();
    env->ParseConfig(config_path, model_config_path);
    STATUS_CHECK_FAILURE(env->GetModelConfig("", model_config));

    BlockManagerConfig block_manager_config;
    env->InitializeBlockManagerConfig();
    env->GetBlockManagerConfig(block_manager_config);
    KLLM_LOG_INFO << fmt::format("block_size {}", block_manager_config.device_allocator_config.block_size);
    block_manager_config.device_allocator_config.blocks_num = 10;  // This test just need a few blocks;
    block_manager_config.host_allocator_config.blocks_num = block_manager_config.device_allocator_config.blocks_num;
    block_manager = new BlockManager(block_manager_config, context_);
    block_manager->PreAllocateBlocks();
    SetBlockManager(block_manager);
    KLLM_LOG_INFO << "BlockManager Init finished";

    // Pipeline config is set by InitializeBlockManagerConfig()
    env->GetPipelineConfig(pipeline_config_);
  }

  void TearDown() override { delete block_manager; }

  std::vector<float> GetLastHiddenState(const std::vector<float> &src, size_t len) {
    if (src.empty()) {
      throw std::invalid_argument("Source vector is empty");
    }
    if (len > src.size()) {
      throw std::out_of_range("Requested length exceeds vector size");
    }
    return {src.end() - len, src.end()};
  }

 protected:
  ModelConfig model_config;
  PipelineConfig pipeline_config_;
  BlockManager *block_manager = nullptr;

  std::shared_ptr<Context> context_{nullptr};
  int rank_ = 0;

  /*
   * This function tests forward funtion works with fake weight.
   * Other models can be tested by replace ModelType, weight_data_type and Weight
   */
  template <template <class> class ModelType, typename weight_data_type>
  void TestModelInferfaceForward(std::shared_ptr<BaseWeight> llama_weight,
                                 const std::vector<float> &prefill_hidden_state_baseline,
                                 const std::vector<float> &decode_hidden_state_baseline,
                                 const TestThresholds &thresholds) {
    SetDevice(rank_);
#ifdef ENABLE_FP8
    if (model_config.quant_config.method == QUANT_FP8_E4M3 && !context_->IsGemmFp8Supported()) {
      std::cout
          << "model_config.quant_config.method == QUANT_FP8_E4M3 but Cublas is insufficient to support FP8, skip test."
          << std::endl;
      return;
    }
#endif
    KLLM_LOG_DEBUG << "Start ModelType: " << typeid(ModelType<weight_data_type>).name()
                   << ", Type: " << GetTypeString(model_config.weight_data_type) << std::endl;
    std::string log_prefix = fmt::format("[Test: {} ] ", GetTypeString(model_config.weight_data_type));

    Event start;
    Event stop;
    float milliseconds = 0;
    int rounds = 1;
    EventCreate(&start);
    EventCreate(&stop);

    std::shared_ptr<ModelInterface<weight_data_type>> llama = std::make_shared<ModelType<weight_data_type>>();

    bool reuse_prefix_config = false;
    std::shared_ptr<FakeModel<weight_data_type>> fake_model = std::make_shared<FakeModel<weight_data_type>>(
        llama, context_, rank_, model_config, pipeline_config_, llama_weight, reuse_prefix_config);

    // ContextDecode
    int hidden_state_len = model_config.head_num * model_config.size_per_head;
    ForwardRequest forward;
    std::vector<int> input_ids = {233, 1681};
    ForwardRequestBuilderForTest request_builder(model_config);
    request_builder.CreateForwardRequest(1, forward, input_ids);

    std::vector<ForwardRequest> forward_reqs = {forward};
    EXPECT_TRUE(fake_model->Forward(forward_reqs).OK());
    std::vector<float> prefill_output_data;
    fake_model->GetOutputToCPU(prefill_output_data);
    EXPECT_EQ(prefill_output_data.size(), input_ids.size() * hidden_state_len);
    auto prefill_hidden_stat = GetLastHiddenState(prefill_output_data, hidden_state_len);
    float dist = CalculateCosineDist(prefill_hidden_stat, prefill_hidden_state_baseline);
    EXPECT_LT(std::abs(dist), thresholds.GetPrefillDistThresh());
    KLLM_LOG_DEBUG << log_prefix << "last_hidden_state.size=" << hidden_state_len << ", dist to baseline=" << dist
                   << ", data= \n"
                   << vector_to_string(prefill_hidden_stat);

    std::vector<ForwardRequest> multi_forward_reqs = {forward, forward};
    EventRecord(start, context_->GetComputeStreams()[rank_]);
    for (int i = 0; i < rounds; ++i) {
      fake_model->Forward(multi_forward_reqs);
    }

    EventRecord(stop, context_->GetComputeStreams()[rank_]);
    EventSynchronize(stop);
    EventElapsedTime(&milliseconds, start, stop);
    KLLM_LOG_DEBUG << log_prefix << "ContextDecode milliseconds / " << rounds << " is: " << milliseconds / rounds
                   << ", prefill_perf_thresh: " << thresholds.GetPrefillPerfThresh();
    EXPECT_LT((milliseconds / rounds), thresholds.GetPrefillPerfThresh());

    const float dist_thresh = 0.003;  // distance between single req and multi reqs
    std::vector<float> multi_req_output_data;
    fake_model->GetOutputToCPU(multi_req_output_data);
    auto multi_req_hidden_stat = GetLastHiddenState(prefill_output_data, hidden_state_len);
    dist = CalculateCosineDist(prefill_hidden_stat, multi_req_hidden_stat);
    EXPECT_LT(std::abs(dist), dist_thresh);
    KLLM_LOG_DEBUG << log_prefix << "multi prefill req dist=" << dist;

    // Only test result is in range [0, vocab_size)
    std::vector<int> sampling_result_tokens = {1};
    EXPECT_LE(0, sampling_result_tokens[0]);
    EXPECT_GT(model_config.vocab_size, sampling_result_tokens[0]);
    (*forward_reqs[0].forwarding_tokens).push_back(sampling_result_tokens[0]);
    sampling_result_tokens.clear();
    for (auto &forward_req : forward_reqs) {
      forward_req.infer_stage = InferStage::STATE_DECODE;
      forward_req.kv_cached_token_num = forward_req.forwarding_tokens->size() - 1;
    }
    size_t forwarding_token_num = forward_reqs.size();
    // Decode
    EXPECT_TRUE(fake_model->Forward(forward_reqs).OK());
    std::vector<float> decode_output_data;
    fake_model->GetOutputToCPU(decode_output_data);
    EXPECT_EQ(decode_output_data.size(), forwarding_token_num * hidden_state_len);
    auto decode_hidden_stat = GetLastHiddenState(decode_output_data, hidden_state_len);
    dist = CalculateCosineDist(decode_hidden_stat, decode_hidden_state_baseline);
    EXPECT_LT(std::abs(dist), thresholds.GetDecodeDistThresh());
    KLLM_LOG_DEBUG << log_prefix << "decode_hidden_stat.size=" << decode_hidden_stat.size()
                   << ", dist to baseline=" << dist << ", data= \n"
                   << vector_to_string(decode_hidden_stat);

    EventRecord(start, context_->GetComputeStreams()[rank_]);
    for (int i = 0; i < rounds; ++i) {
      fake_model->Forward(multi_forward_reqs);
    }
    EventRecord(stop, context_->GetComputeStreams()[rank_]);
    EventSynchronize(stop);
    EventElapsedTime(&milliseconds, start, stop);
    KLLM_LOG_DEBUG << log_prefix << "Decode milliseconds / " << rounds << " is: " << milliseconds / rounds
                   << ", decode_perf_thresh: " << thresholds.GetDecodePerfThresh();
    EXPECT_LT((milliseconds / rounds), thresholds.GetDecodePerfThresh());

    fake_model->GetOutputToCPU(multi_req_output_data);
    multi_req_hidden_stat = GetLastHiddenState(multi_req_output_data, hidden_state_len);
    dist = CalculateCosineDist(decode_hidden_stat, multi_req_hidden_stat);
    EXPECT_LT(std::abs(dist), dist_thresh);
    KLLM_LOG_DEBUG << log_prefix << "multi decode req dist=" << dist;

    llama.reset();
    llama_weight.reset();

    StreamSynchronize(context_->GetMemoryManageStreams()[rank_]);
    EventDestroy(stop);
    EventDestroy(start);
    DeviceSynchronize();
    KLLM_LOG_DEBUG << "Finish ModelType: " << typeid(ModelType<weight_data_type>).name()
                   << ", Type: " << GetTypeString(model_config.weight_data_type) << std::endl;
  }

  /**
   * Tests for different models and weights
   */
  template <template <class> class ModelType, typename weight_data_type>
  void DoSimpleDecoderLayerTest(bool add_qkv_bias, const std::vector<float> &prefill_hidden_state_baseline,
                                const std::vector<float> &decode_hidden_state_baseline,
                                const TestThresholds &thresholds) {
    DefaultWeightValueInitializer default_weight_initializer;
    std::shared_ptr<BaseWeight> llama_weight = std::make_shared<FakeSimpleDecoderWeight>(
        model_config, context_, rank_, add_qkv_bias, &default_weight_initializer);
    TestModelInferfaceForward<ModelType, weight_data_type>(llama_weight, prefill_hidden_state_baseline,
                                                           decode_hidden_state_baseline, thresholds);
  }

  template <template <class> class ModelType>
  void DoForwardTest(bool add_qkv_bias, const std::vector<float> &prefill_hidden_state_baseline,
                     const std::vector<float> &decode_hidden_state_baseline, const TestThresholds &thresholds) {
#ifdef ENABLE_TOPS
    GTEST_SKIP_("ZiXiao not support this test temporary.");
#endif
    // fp16 forward
    model_config.is_quant = false;
    model_config.weight_data_type = TYPE_FP16;
    model_config.quant_config.method = QUANT_NONE;
    KLLM_LOG_INFO << "Test TYPE_FP16 weight_data_type forward.";
    DoSimpleDecoderLayerTest<ModelType, float16>(add_qkv_bias, prefill_hidden_state_baseline,
                                                 decode_hidden_state_baseline, thresholds);
#ifdef ENABLE_FP8
    // fp8 forward
    model_config.is_quant = true;
    model_config.quant_config.method = QUANT_FP8_E4M3;
    model_config.quant_config.is_checkpoint_fp8_serialized = false;
    KLLM_LOG_INFO << "Test TYPE_FP16 weight_data_type with QUANT_FP8_E4M3 forward";
    DoSimpleDecoderLayerTest<ModelType, float16>(add_qkv_bias, prefill_hidden_state_baseline,
                                                 decode_hidden_state_baseline, thresholds);
#endif

#ifdef ENABLE_CUDA
#  ifdef ENABLE_BFLOAT16
    model_config.is_quant = false;
    model_config.weight_data_type = TYPE_BF16;
    model_config.quant_config.method = QUANT_NONE;
    KLLM_LOG_INFO << "Test TYPE_BF16 weight_data_type forward.";
    DoSimpleDecoderLayerTest<ModelType, bfloat16>(add_qkv_bias, prefill_hidden_state_baseline,
                                                  decode_hidden_state_baseline, thresholds);
#    ifdef ENABLE_FP8
    // fp8 forward
    model_config.is_quant = true;
    model_config.quant_config.method = QUANT_FP8_E4M3;
    model_config.quant_config.is_checkpoint_fp8_serialized = false;
    KLLM_LOG_INFO << "Test TYPE_BF16 weight_data_type with QUANT_FP8_E4M3 forward";
    DoSimpleDecoderLayerTest<ModelType, bfloat16>(add_qkv_bias, prefill_hidden_state_baseline,
                                                  decode_hidden_state_baseline, thresholds);
#    endif
#  endif
#endif
  }
};

TEST_F(FakeLlamaWeightTest, ForwardTest) {
  InitModelOutputBaseline();
  TestThresholds thresholds(1e-5, 0.003, 0.9, 0.9);
#ifdef ENABLE_ACL
  // NPU is slower
  thresholds.SetPrefillPerfThresh(1.9);
  thresholds.SetDecodePerfThresh(1.9);
#endif
  bool add_qkv_bias;

  // Test Llama
  add_qkv_bias = false;
  DoForwardTest<Llama>(add_qkv_bias, model_hidden_stat_baselines[LLAMA_MODEL_NAME][0],
                       model_hidden_stat_baselines[LLAMA_MODEL_NAME][1], thresholds);

  // Baichuan has little different with Llama, use same baseline
  DoForwardTest<Baichuan>(add_qkv_bias, model_hidden_stat_baselines[LLAMA_MODEL_NAME][0],
                          model_hidden_stat_baselines[LLAMA_MODEL_NAME][1], thresholds);

  // Test QWen
  add_qkv_bias = true;
  DoForwardTest<Qwen>(add_qkv_bias, model_hidden_stat_baselines[QWEN_MODEL_NAME][0],
                      model_hidden_stat_baselines[QWEN_MODEL_NAME][1], thresholds);
}

void InitModelOutputBaseline() {
  std::vector<std::vector<float>> dummy_baseline{2};
  model_hidden_stat_baselines[LLAMA_MODEL_NAME] = dummy_baseline;
  model_hidden_stat_baselines[LLAMA_MODEL_NAME][0] = {
      1.690430f, 1.706055f, 1.656250f, 1.735352f, 1.755859f, 1.726562f, 1.743164f, 1.750000f, 1.763672f, 1.848633f,
      1.765625f, 1.763672f, 1.772461f, 1.815430f, 1.809570f, 1.811523f, 1.840820f, 1.837891f, 1.873047f, 1.897461f,
      1.878906f, 1.882812f, 1.907227f, 1.919922f, 1.889648f, 1.932617f, 1.927734f, 1.909180f, 1.955078f, 1.921875f,
      1.945312f, 1.985352f, 2.001953f, 2.005859f, 2.046875f, 2.037109f, 2.021484f, 1.978516f, 2.070312f, 2.085938f,
      2.101562f, 2.033203f, 2.050781f, 2.144531f, 2.113281f, 2.119141f, 2.101562f, 2.144531f, 2.160156f, 2.169922f,
      2.191406f, 2.130859f, 2.226562f, 2.208984f, 2.230469f, 2.248047f, 2.257812f, 2.253906f, 2.259766f, 2.341797f,
      2.255859f, 2.294922f, 2.273438f, 2.296875f, 1.686523f, 1.732422f, 1.696289f, 1.740234f, 1.745117f, 1.700195f,
      1.782227f, 1.747070f, 1.755859f, 1.770508f, 1.818359f, 1.797852f, 1.849609f, 1.842773f, 1.769531f, 1.851562f,
      1.919922f, 1.861328f, 1.827148f, 1.883789f, 1.900391f, 1.876953f, 1.901367f, 1.925781f, 1.943359f, 1.926758f,
      1.926758f, 1.960938f, 1.916992f, 1.979492f, 1.909180f, 2.015625f, 1.980469f, 2.017578f, 1.974609f, 2.021484f,
      2.011719f, 1.994141f, 2.082031f, 2.070312f, 2.093750f, 2.082031f, 2.117188f, 2.099609f, 2.132812f, 2.150391f,
      2.126953f, 2.156250f, 2.160156f, 2.136719f, 2.150391f, 2.187500f, 2.195312f, 2.199219f, 2.210938f, 2.255859f,
      2.292969f, 2.242188f, 2.271484f, 2.277344f, 2.242188f, 2.279297f, 2.292969f, 2.261719f};
  model_hidden_stat_baselines[LLAMA_MODEL_NAME][1] = {
      0.046448f, -0.006790f, -0.030853f, 0.049469f, 0.077698f, 0.065613f, 0.049927f, 0.075134f, 0.099121f, 0.165283f,
      0.096008f, 0.101929f,  0.109253f,  0.164062f, 0.126343f, 0.120422f, 0.158936f, 0.139893f, 0.187988f, 0.184692f,
      0.181030f, 0.225220f,  0.213501f,  0.230225f, 0.259766f, 0.254395f, 0.256104f, 0.250000f, 0.292725f, 0.251221f,
      0.268799f, 0.300293f,  0.313232f,  0.328857f, 0.366455f, 0.360840f, 0.347900f, 0.343994f, 0.358398f, 0.400391f,
      0.401855f, 0.376709f,  0.394775f,  0.473633f, 0.473877f, 0.473633f, 0.425049f, 0.473877f, 0.480225f, 0.503418f,
      0.504883f, 0.473145f,  0.557129f,  0.525391f, 0.546387f, 0.574219f, 0.574219f, 0.572266f, 0.583496f, 0.654297f,
      0.583496f, 0.610840f,  0.601074f,  0.625977f, 0.000351f, 0.037537f, 0.036926f, 0.051239f, 0.051575f, 0.045410f,
      0.089355f, 0.084656f,  0.107910f,  0.123779f, 0.120117f, 0.124695f, 0.150513f, 0.172852f, 0.091248f, 0.168091f,
      0.202515f, 0.206421f,  0.177490f,  0.189575f, 0.200684f, 0.204834f, 0.244629f, 0.223022f, 0.258545f, 0.253906f,
      0.240967f, 0.283936f,  0.239380f,  0.333496f, 0.244995f, 0.346680f, 0.296875f, 0.328613f, 0.270264f, 0.340576f,
      0.336182f, 0.322510f,  0.378662f,  0.353760f, 0.389893f, 0.399658f, 0.413818f, 0.430664f, 0.491455f, 0.474609f,
      0.454590f, 0.466797f,  0.468018f,  0.488281f, 0.444580f, 0.508789f, 0.561035f, 0.507812f, 0.544922f, 0.596680f,
      0.605957f, 0.558105f,  0.571289f,  0.588379f, 0.591797f, 0.586426f, 0.605957f, 0.599609f};

  model_hidden_stat_baselines[QWEN_MODEL_NAME] = dummy_baseline;
  model_hidden_stat_baselines[QWEN_MODEL_NAME][0] = {
      1.648438f, 1.671875f, 1.695312f, 1.679688f, 1.703125f, 1.726562f, 1.742188f, 1.757812f, 1.789062f, 1.796875f,
      1.804688f, 1.765625f, 1.867188f, 1.859375f, 1.835938f, 1.820312f, 1.859375f, 1.882812f, 1.812500f, 1.882812f,
      1.882812f, 1.906250f, 1.859375f, 1.914062f, 1.929688f, 1.945312f, 1.937500f, 1.937500f, 1.937500f, 1.984375f,
      1.968750f, 1.953125f, 2.031250f, 1.976562f, 1.992188f, 2.046875f, 2.015625f, 2.015625f, 2.031250f, 2.078125f,
      2.046875f, 2.109375f, 2.109375f, 2.078125f, 2.125000f, 2.078125f, 2.125000f, 2.187500f, 2.171875f, 2.156250f,
      2.218750f, 2.187500f, 2.140625f, 2.218750f, 2.171875f, 2.250000f, 2.281250f, 2.250000f, 2.250000f, 2.218750f,
      2.296875f, 2.312500f, 2.296875f, 2.296875f, 1.679688f, 1.648438f, 1.648438f, 1.726562f, 1.726562f, 1.718750f,
      1.757812f, 1.656250f, 1.726562f, 1.796875f, 1.742188f, 1.789062f, 1.804688f, 1.835938f, 1.757812f, 1.820312f,
      1.882812f, 1.851562f, 1.835938f, 1.867188f, 1.828125f, 1.890625f, 1.937500f, 1.890625f, 1.875000f, 1.937500f,
      1.914062f, 1.921875f, 1.953125f, 1.968750f, 1.960938f, 2.015625f, 2.062500f, 2.015625f, 2.015625f, 2.000000f,
      2.062500f, 2.046875f, 2.078125f, 2.140625f, 2.078125f, 2.046875f, 2.109375f, 2.078125f, 2.078125f, 2.156250f,
      2.140625f, 2.171875f, 2.140625f, 2.203125f, 2.203125f, 2.203125f, 2.203125f, 2.218750f, 2.234375f, 2.312500f,
      2.203125f, 2.281250f, 2.234375f, 2.265625f, 2.296875f, 2.296875f, 2.328125f, 2.312500f};
  model_hidden_stat_baselines[QWEN_MODEL_NAME][1] = {
      -0.024658f, 0.003204f, 0.001587f, 0.009277f, 0.022583f, 0.044678f,  0.062988f,  0.049072f, 0.126953f, 0.102539f,
      0.135742f,  0.082031f, 0.165039f, 0.181641f, 0.155273f, 0.138672f,  0.169922f,  0.223633f, 0.116211f, 0.210938f,
      0.203125f,  0.231445f, 0.197266f, 0.216797f, 0.248047f, 0.263672f,  0.232422f,  0.267578f, 0.275391f, 0.302734f,
      0.263672f,  0.300781f, 0.337891f, 0.312500f, 0.322266f, 0.355469f,  0.349609f,  0.314453f, 0.335938f, 0.390625f,
      0.388672f,  0.402344f, 0.425781f, 0.386719f, 0.433594f, 0.417969f,  0.451172f,  0.511719f, 0.498047f, 0.492188f,
      0.539062f,  0.503906f, 0.470703f, 0.527344f, 0.511719f, 0.558594f,  0.585938f,  0.578125f, 0.554688f, 0.546875f,
      0.585938f,  0.601562f, 0.617188f, 0.617188f, 0.006958f, -0.027832f, -0.039551f, 0.051758f, 0.051758f, 0.023926f,
      0.082520f,  0.011230f, 0.066895f, 0.085938f, 0.076172f, 0.119141f,  0.127930f,  0.166016f, 0.069824f, 0.159180f,
      0.192383f,  0.175781f, 0.183594f, 0.215820f, 0.136719f, 0.227539f,  0.231445f,  0.208008f, 0.191406f, 0.247070f,
      0.273438f,  0.250000f, 0.240234f, 0.273438f, 0.269531f, 0.339844f,  0.341797f,  0.324219f, 0.363281f, 0.320312f,
      0.375000f,  0.398438f, 0.359375f, 0.429688f, 0.404297f, 0.367188f,  0.431641f,  0.417969f, 0.382812f, 0.466797f,
      0.492188f,  0.498047f, 0.476562f, 0.527344f, 0.488281f, 0.511719f,  0.515625f,  0.550781f, 0.535156f, 0.613281f,
      0.515625f,  0.589844f, 0.609375f, 0.566406f, 0.617188f, 0.617188f,  0.640625f,  0.628906f};
}
