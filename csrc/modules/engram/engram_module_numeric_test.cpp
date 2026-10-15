/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "modules/engram/engram_module.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <vector>

#include "configure/environment.h"
#include "device/device_context.h"
#include "device/device_utils.h"
#include "device/nvidia/nccl_utils.h"
#include "models/base/buffer_manager.h"
#include "models/base/fake_weight_for_test.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "modules/engram/engram_hash.h"
#include "modules/engram/engram_meta.h"
#include "tests/test.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/singleton.h"

namespace ksana_llm {
namespace {

constexpr int64_t kEngramVocab = 100000;
constexpr int kMaxNgram = 4;
constexpr int kHeads = 8;
constexpr size_t kHeadDim = 8;
constexpr int kHcMult = 2;
constexpr size_t kHidden = 96;  // != n_cols * head_dim, so a transposed wkv weight cannot pass
constexpr size_t kMaxTokens = 8192;
constexpr size_t kStepTokens = 64;
constexpr size_t kNCols = static_cast<size_t>((kMaxNgram - 1) * kHeads);
constexpr size_t kInDim = kNCols * kHeadDim;                             // wkv GEMM k
constexpr size_t kKvWidth = static_cast<size_t>(kHcMult + 1) * kHidden;  // wkv GEMM n
constexpr float kEps = 1e-6f;

bool IsPrime(int64_t value) {
  if (value < 2) return false;
  if (value % 2 == 0) return value == 2;
  for (int64_t d = 3; d * d <= value; d += 2)
    if (value % d == 0) return false;
  return true;
}

// Mirrors find_next_prime in tools/gen_engram_meta.py, so rows_ matches the generated meta.
int64_t SumOfPrimes(int64_t vocab_size, int max_ngram, int heads) {
  int64_t current = vocab_size - 1;
  int64_t total = 0;
  for (int i = 0; i < (max_ngram - 1) * heads; ++i) {
    do {
      ++current;
    } while (!IsPrime(current));
    total += current;
  }
  return total;
}

// fp8 e4m3 -> float per the OCP spec (same helper as engram_compute_test.cpp).
float Fp8E4m3ToFloat(uint8_t byte) {
  const float sign = (byte & 0x80) != 0 ? -1.0f : 1.0f;
  const int exponent = (byte >> 3) & 0x0F;
  const int mantissa = byte & 0x07;
  if (exponent == 0) {
    return sign * std::ldexp(static_cast<float>(mantissa) / 8.0f, -6);
  }
  return sign * std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
}

class EngramNumericTestWeight : public BaseWeight {
 public:
  using BaseWeight::weights_map_;
  EngramNumericTestWeight(const RuntimeConfig& runtime_config, int rank, std::shared_ptr<Context> context)
      : BaseWeight(runtime_config, rank, context) {}
  Tensor GetModelWeights(const std::string& weight_name) override {
    if (weights_map_.count(weight_name)) return weights_map_[weight_name];
    return Tensor();
  }
};

// Runs the real step pipeline (hash -> gather -> dequant -> wkv -> gate) without
// SetSkipComputeForTest and compares the residual against a CPU reference. The wkv projection
// is registered as a plain bf16 GEMM so the test needs no fp8 autotuning runtime; everything
// else (staging, history, tags, gather, dequant, gate) is the production path.
class EngramModuleNumericTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int device_count = 0;
    GetDeviceCount(&device_count);
    if (device_count <= 0) {
      GTEST_SKIP() << "no CUDA device available";
    }
    SetDevice(0);

    const char* source = std::getenv("KSANA_ENGRAM_TEST_MODEL_DIR");
    const std::string model_root = source != nullptr ? source : "/model/DeepSeek-V4.1-Flash";
    if (!std::filesystem::exists(model_root + "/tokenizer.json")) {
      GTEST_SKIP() << "no tokenizer at " << model_root;
    }

    root_ = std::filesystem::temp_directory_path() / ("engram_numeric_" + std::to_string(::getpid()));
    std::filesystem::remove_all(root_);
    std::filesystem::create_directories(root_ / "model");
    std::filesystem::copy(model_root + "/tokenizer.json", root_ / "model" / "tokenizer.json");
    rows_ = static_cast<size_t>(SumOfPrimes(kEngramVocab, kMaxNgram, kHeads));
    WriteModelConfig();

    config_ = std::make_shared<DeepSeekV4Config>();
    config_->hidden_units = kHidden;
    config_->layernorm_eps = kEps;
    config_->mhc = &config_->mhc_config;
    config_->mhc_config.hc_mult = kHcMult;
    // QUANT_NONE: the factory then builds the wkv projection as a plain bf16 MatMulLayer.
    config_->quant = &config_->quant_config;

    runtime_config_.inter_data_type = TYPE_BF16;
    runtime_config_.max_step_token_num = kMaxTokens;

    const auto& env = Singleton<Environment>::GetInstance();
    env->SetBaseModelConfig(config_);
    env->schedule_config_parser_.runtime_config_ = runtime_config_;

    context_ = std::make_shared<Context>();
    context_->global.reset(new GlobalContext(1, 1, 1, env));
    context_->global->InitDistributedConfig();
    context_->device = std::make_shared<DeviceContext>(1);
    context_->device->ext->InitNcclParam(GenerateNCCLUniqueID());
    buffer_manager_.SetRank(0);
    weight_ = std::make_shared<EngramNumericTestWeight>(runtime_config_, 0, context_);

    PipelineConfig pipe_cfg;
    creation_context_.Init(weight_, context_, 0, pipe_cfg, runtime_config_, &buffer_manager_);
    creation_context_.weight_type = TYPE_BF16;
    creation_context_.input_type = TYPE_BF16;
    creation_context_.output_type = TYPE_BF16;

    EngramModuleConfig module_config;
    module_config.meta_spec = MetaSpec();
    module_config.embed_on_device = false;
    module_config.gather_thread_num = 4;
    module_config.max_token_num = kMaxTokens;
    ASSERT_TRUE(module_.Init(module_config, creation_context_).OK());

    // Reference hash map over the same generated meta.
    ASSERT_TRUE(EngramMetaLoader::LoadOrGenerate(MetaSpec(), ref_meta_).OK());
    ref_hash_ = std::make_unique<EngramHashMap>(ref_meta_);

    CreateWeights();
    EngramLayerWeights weights;
    weights.embed_weight = embed_weight_;
    weights.embed_scale = embed_scale_;
    weights.q_weight = q_weight_;
    weights.k_weight = k_weight_;
    ASSERT_TRUE(module_.AddLayer(1, weights).OK());

    scratch_ =
        buffer_manager_.CreateBufferTensor("hidden_buffer_1_scratch", {kMaxTokens * kNCols * kHeadDim}, TYPE_BF16,
                                           MemoryLocation::LOCATION_DEVICE, &context_->device->GetMemoryManageStream());
    fwd_buffers_.hidden_buffer_1 = scratch_;
  }

  void TearDown() override {
    if (!context_ || !context_->device) {
      return;
    }
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }

  EngramMetaSpec MetaSpec() const {
    EngramMetaSpec spec;
    spec.model_dir = (root_ / "model").string();
    spec.vocab_size = 129280;
    spec.layer_ids = {1};
    spec.num_embeddings = {static_cast<int64_t>(rows_)};
    spec.max_ngram_size = kMaxNgram;
    spec.engram_vocab_size = kEngramVocab;
    spec.n_heads = kHeads;
    spec.head_dim = kHeadDim;
    spec.pad_token_id = 2;
    spec.compressed_vocab_size = 99092;
    return spec;
  }

  // Host fp8 table [rows, head_dim] with one e8m0 scale byte per row. Exponents are capped so
  // no NaN is generated and values stay O(1), keeping the reference comparison well-scaled.
  void CreateWeights() {
    std::mt19937 engine(7);
    std::uniform_int_distribution<int> exp_mant(0, (7 << 3) | 7);  // exponent <= 7, |v| <= 1.75
    std::uniform_int_distribution<int> scale_bits(120, 127);       // 2^-7 .. 2^0

    embed_weight_ = Tensor(MemoryLocation::LOCATION_HOST, TYPE_FP8_E4M3, {rows_, kHeadDim});
    embed_scale_ = Tensor(MemoryLocation::LOCATION_HOST, TYPE_FP8_E8M0, {rows_, 1});
    for (size_t r = 0; r < rows_; ++r) {
      embed_scale_.GetPtr<uint8_t>()[r] = static_cast<uint8_t>(scale_bits(engine));
      for (size_t d = 0; d < kHeadDim; ++d) {
        embed_weight_.GetPtr<uint8_t>()[r * kHeadDim + d] = static_cast<uint8_t>(exp_mant(engine));
      }
    }

    // wkv [k, n] bf16 on device (row-major, see MatMulLayer::ForwardT), registered by name.
    // Small values keep the reference comparison well-scaled.
    std::vector<float> wkv = RandomUniform(kInDim * kKvWidth, 7);
    for (auto& v : wkv) v *= 0.2f;
    wkv_weight_ = MakeDeviceBf16(wkv, {kInDim, kKvWidth});
    wkv_host_view_.resize(wkv.size());
    for (size_t i = 0; i < wkv.size(); ++i) wkv_host_view_[i] = __float2bfloat16(wkv[i]);
    weight_->weights_map_["model.layers.1.engram.wkv.weight"] = wkv_weight_;

    q_host_ = RandomUniform(kHcMult * kHidden, 8);
    q_weight_ = MakeDeviceBf16(q_host_, {static_cast<size_t>(kHcMult), kHidden});
    k_host_ = RandomUniform(kHcMult * kHidden, 9);
    k_weight_ = MakeDeviceBf16(k_host_, {static_cast<size_t>(kHcMult), kHidden});
  }

  static std::vector<float> RandomUniform(size_t count, unsigned seed) {
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> values(count);
    for (auto& v : values) v = dist(engine);
    return values;
  }

  // Device bf16 tensor from host floats; values are also kept bf16-rounded in `values` so the
  // reference sees exactly what the kernels read.
  Tensor MakeDeviceBf16(std::vector<float>& values, const std::vector<size_t>& shape) {
    Tensor host(MemoryLocation::LOCATION_HOST, TYPE_BF16, shape);
    for (size_t i = 0; i < values.size(); ++i) {
      host.GetPtr<__nv_bfloat16>()[i] = __float2bfloat16(values[i]);
      values[i] = __bfloat162float(host.GetPtr<__nv_bfloat16>()[i]);
    }
    Tensor dev(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, shape);
    MemcpyAsync(dev.GetPtr<void>(), host.GetPtr<void>(), values.size() * sizeof(__nv_bfloat16), MEMCPY_HOST_TO_DEVICE,
                context_->device->GetPrimaryComputeStream());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    return dev;
  }

  Tensor MakeResidual(const std::vector<float>& init) {
    std::vector<float> rounded = init;
    return MakeDeviceBf16(rounded, {init.size() / (kHcMult * kHidden), kHcMult * kHidden});
  }

  // Submit / apply / end one step, then copy the residual back as floats.
  std::vector<float> RunStep(const std::vector<EngramStepRequest>& requests, Tensor& residual) {
    ForwardingContext fwd_ctx;
    fwd_ctx.SetContext(context_);
    fwd_ctx.buffers_ = &fwd_buffers_;
    std::vector<Tensor> residual_vec{residual};
    EXPECT_TRUE(module_.SubmitStep(requests, fwd_ctx).OK());
    EXPECT_TRUE(module_.ApplyLayer(1, residual_vec, fwd_ctx).OK());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    EXPECT_TRUE(module_.EndStep().OK());

    std::vector<__nv_bfloat16> out(residual.GetElementNumber());
    MemcpyAsync(out.data(), residual.GetPtr<void>(), out.size() * sizeof(__nv_bfloat16), MEMCPY_DEVICE_TO_HOST,
                context_->device->GetPrimaryComputeStream());
    StreamSynchronize(context_->device->GetPrimaryComputeStream());
    std::vector<float> floats(out.size());
    for (size_t i = 0; i < out.size(); ++i) floats[i] = __bfloat162float(out[i]);
    return floats;
  }

  // CPU reference for the whole step: staging contract -> hash -> gather -> dequant -> wkv ->
  // gate, in fp32. Mirrors the module's documented behavior, not its implementation.
  std::vector<float> ReferenceStep(const std::vector<EngramStepRequest>& requests,
                                   const std::vector<float>& residual_init) {
    const size_t max_hist = static_cast<size_t>(ref_hash_->max_ngram_size() - 1);

    // Staging: compress history (trailing max_ngram-1) and tokens; tags force kDeadToken.
    std::vector<int32_t> compressed;
    std::vector<std::pair<size_t, size_t>> hist_spans;  // [offset, size)
    std::vector<std::pair<size_t, size_t>> tok_spans;
    size_t total_tokens = 0;
    for (const auto& req : requests) {
      if (req.token_num == 0) continue;
      const size_t hist_begin = compressed.size();
      if (req.history != nullptr && req.history_size > 0) {
        const size_t keep = std::min(req.history_size, max_hist);
        for (size_t j = req.history_size - keep; j < req.history_size; ++j) {
          int32_t c = ref_hash_->Compress(req.history[j]);
          if (req.history_tags != nullptr && req.history_tags[j] == EngramHashMap::kDeadToken) {
            c = EngramHashMap::kDeadToken;
          }
          compressed.push_back(c);
        }
        hist_spans.emplace_back(hist_begin, keep);
      } else {
        hist_spans.emplace_back(hist_begin, 0);
      }
      const size_t tok_begin = compressed.size();
      for (size_t j = 0; j < req.token_num; ++j) {
        int32_t c = ref_hash_->Compress(req.token_ids[j]);
        if (req.token_tags != nullptr && req.token_tags[j] == EngramHashMap::kDeadToken) {
          c = EngramHashMap::kDeadToken;
        }
        compressed.push_back(c);
      }
      tok_spans.emplace_back(tok_begin, req.token_num);
      total_tokens += req.token_num;
    }

    std::vector<EngramHashRequest> hash_reqs;
    for (size_t i = 0; i < tok_spans.size(); ++i) {
      EngramHashRequest hash_req;
      hash_req.history = hist_spans[i].second > 0 ? compressed.data() + hist_spans[i].first : nullptr;
      hash_req.history_size = hist_spans[i].second;
      hash_req.tokens = compressed.data() + tok_spans[i].first;
      hash_req.token_num = tok_spans[i].second;
      hash_reqs.push_back(hash_req);
    }

    // Hash ids, [tokens][num_layers][n_cols]; one layer here so row = hashes[t * n_cols + c].
    std::vector<int64_t> hashes;
    EXPECT_TRUE(ref_hash_->ComputeHashIds(hash_reqs, hashes).OK());

    // Gather + dequant: x[t][c * head_dim + d] = fp8(row, d) * 2^(scale(row) - 127).
    const uint8_t* table = embed_weight_.GetPtr<uint8_t>();
    const uint8_t* scales = embed_scale_.GetPtr<uint8_t>();
    std::vector<float> x(total_tokens * kInDim, 0.0f);
    for (size_t t = 0; t < total_tokens; ++t) {
      for (size_t c = 0; c < kNCols; ++c) {
        const int64_t row = hashes[t * kNCols + c];
        const float scale = std::ldexp(1.0f, scales[row] - 127);
        for (size_t d = 0; d < kHeadDim; ++d) {
          x[t * kInDim + c * kHeadDim + d] = Fp8E4m3ToFloat(table[row * kHeadDim + d]) * scale;
        }
      }
    }

    // wkv: kv[t][j] = sum_k x[t][k] * W[k][j], W row-major [in_dim, kv_width].
    const __nv_bfloat16* w_raw = wkv_host_view_.data();
    std::vector<float> kv(total_tokens * kKvWidth, 0.0f);
    for (size_t t = 0; t < total_tokens; ++t) {
      for (size_t k = 0; k < kInDim; ++k) {
        const float xv = x[t * kInDim + k];
        for (size_t j = 0; j < kKvWidth; ++j) {
          kv[t * kKvWidth + j] += xv * __bfloat162float(w_raw[k * kKvWidth + j]);
        }
      }
    }

    // Gate, same formula as LaunchEngramGate's doc.
    std::vector<float> out = residual_init;
    for (size_t t = 0; t < total_tokens; ++t) {
      for (int copy = 0; copy < kHcMult; ++copy) {
        const float* key = &kv[(t * (kHcMult + 1) + copy) * kHidden];
        const float* value = &kv[(t * (kHcMult + 1) + kHcMult) * kHidden];
        float* h = &out[(t * kHcMult + copy) * kHidden];
        const float* wq = &q_host_[copy * kHidden];
        const float* wk = &k_host_[copy * kHidden];

        float sum_h2 = 0.0f, sum_key2 = 0.0f, dot = 0.0f;
        for (size_t i = 0; i < kHidden; ++i) {
          sum_h2 += h[i] * h[i];
          sum_key2 += key[i] * key[i];
          dot += h[i] * wq[i] * wk[i] * key[i];
        }
        const float rstd = (1.0f / std::sqrt(sum_h2 / kHidden + kEps)) * (1.0f / std::sqrt(sum_key2 / kHidden + kEps));
        const float score = dot * rstd / std::sqrt(static_cast<float>(kHidden));
        const float magnitude = std::copysign(std::sqrt(std::max(std::fabs(score), 1e-6f)), score);
        const float gate = 1.0f / (1.0f + std::exp(-magnitude));
        for (size_t i = 0; i < kHidden; ++i) {
          h[i] = h[i] + gate * value[i];
        }
      }
    }
    return out;
  }

  // bf16 GEMM output and fp32 reference differ by rounding; allow ~2% + a small absolute floor.
  void ExpectMatchesReference(const std::vector<float>& got, const std::vector<float>& expected) {
    ASSERT_EQ(got.size(), expected.size());
    float worst = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
      const float err = std::fabs(got[i] - expected[i]);
      worst = std::max(worst, err / (0.02f * std::fabs(expected[i]) + 0.02f));
    }
    EXPECT_LT(worst, 1.0f) << "worst normalized error " << worst;
  }

  void WriteModelConfig() {
    nlohmann::json model;
    model["architectures"] = std::vector<std::string>{"DeepseekV41ForCausalLM"};
    model["model_type"] = "deepseek_v4";
    model["torch_dtype"] = "bfloat16";
    model["vocab_size"] = 129280;
    model["hidden_size"] = kHidden;
    model["num_hidden_layers"] = 4;
    model["num_attention_heads"] = 4;
    model["num_key_value_heads"] = 1;
    model["max_position_embeddings"] = 4096;
    model["rms_norm_eps"] = 1e-6;
    model["head_dim"] = 16;
    model["hc_mult"] = kHcMult;
    model["hc_sinkhorn_iters"] = 20;
    model["hc_eps"] = 1e-6;
    model["compress_ratios"] = std::vector<uint32_t>{8, 4, 2};
    model["quantization_config"] = {
        {"quant_method", "fp8"}, {"activation_scheme", "dynamic"}, {"weight_block_size", std::vector<int>{32, 32}}};
    model["engram_layer_ids"] = std::vector<int>{1};
    model["engram_num_embeddings"] = std::vector<int64_t>{static_cast<int64_t>(rows_)};
    model["engram_max_ngram_size"] = kMaxNgram;
    model["engram_vocab_size"] = kEngramVocab;
    model["engram_n_heads"] = kHeads;
    model["engram_head_dim"] = kHeadDim;
    model["engram_pad_token_id"] = 2;
    model["engram_compressed_vocab_size"] = 99092;
    std::ofstream out(root_ / "model" / "config.json");
    out << model.dump();
    out.close();
  }

  std::filesystem::path root_;
  size_t rows_ = 0;
  std::shared_ptr<DeepSeekV4Config> config_;
  std::shared_ptr<Context> context_;
  std::shared_ptr<EngramNumericTestWeight> weight_;
  BufferManager buffer_manager_;
  ForwardingBuffers fwd_buffers_;
  TensorBuffer* scratch_ = nullptr;
  RuntimeConfig runtime_config_;
  LayerCreationContext creation_context_;

  Tensor embed_weight_;
  Tensor embed_scale_;
  Tensor wkv_weight_;
  Tensor q_weight_;
  Tensor k_weight_;
  std::vector<__nv_bfloat16> wkv_host_view_;
  std::vector<float> q_host_;
  std::vector<float> k_host_;

  EngramMeta ref_meta_;
  std::unique_ptr<EngramHashMap> ref_hash_;
  EngramModule module_;
};

// Full pipeline over mixed requests (with and without history) matches the CPU reference.
TEST_F(EngramModuleNumericTest, FullStepMatchesCpuReference) {
  std::vector<int32_t> tokens(kStepTokens);
  std::mt19937 engine(11);
  std::uniform_int_distribution<int> ids(0, 129279);
  for (auto& t : tokens) t = ids(engine);
  std::vector<int32_t> history{12345, 678, 9012};

  std::vector<EngramStepRequest> requests = {
      {tokens.data(), kStepTokens / 2, history.data(), history.size(), nullptr, nullptr},
      {tokens.data() + kStepTokens / 2, kStepTokens / 2, nullptr, 0, nullptr, nullptr},
  };

  const std::vector<float> residual_init = RandomUniform(kStepTokens * kHcMult * kHidden, 12);
  Tensor residual = MakeResidual(residual_init);

  const std::vector<float> got = RunStep(requests, residual);
  const std::vector<float> expected = ReferenceStep(requests, residual_init);
  ExpectMatchesReference(got, expected);
}

// Dead-token tags (VL image spans) must reach the hash as n-gram boundaries.
TEST_F(EngramModuleNumericTest, DeadTokenTagsBreakNgrams) {
  std::vector<int32_t> tokens(kStepTokens);
  std::vector<int32_t> tags(kStepTokens, 0);
  std::mt19937 engine(13);
  std::uniform_int_distribution<int> ids(0, 129279);
  for (auto& t : tokens) t = ids(engine);
  for (size_t i = 16; i < kStepTokens; i += 16) tags[i] = EngramHashMap::kDeadToken;

  std::vector<int32_t> history{31337, 4242, 5353};
  std::vector<int32_t> history_tags{0, EngramHashMap::kDeadToken, 0};

  std::vector<EngramStepRequest> requests = {
      {tokens.data(), tokens.size(), history.data(), history.size(), history_tags.data(), tags.data()},
  };

  const std::vector<float> residual_init = RandomUniform(kStepTokens * kHcMult * kHidden, 14);
  Tensor residual = MakeResidual(residual_init);

  const std::vector<float> got = RunStep(requests, residual);
  const std::vector<float> expected = ReferenceStep(requests, residual_init);
  ExpectMatchesReference(got, expected);
}

// A decode step that passes its history must hash the same n-grams as a prefill step over the
// concatenated sequence, so the two residuals agree on the shared token positions.
TEST_F(EngramModuleNumericTest, DecodeStepWithHistoryMatchesFullPrefill) {
  const size_t hist_len = static_cast<size_t>(kMaxNgram - 1);
  std::vector<int32_t> all(kStepTokens + hist_len);
  std::mt19937 engine(15);
  std::uniform_int_distribution<int> ids(0, 129279);
  for (auto& t : all) t = ids(engine);
  const int32_t* history = all.data();
  const int32_t* tokens = all.data() + hist_len;

  const std::vector<float> residual_init = RandomUniform((kStepTokens + hist_len) * kHcMult * kHidden, 16);

  // Prefill over [history | tokens] as one step.
  std::vector<EngramStepRequest> prefill = {{all.data(), all.size(), nullptr, 0, nullptr, nullptr}};
  Tensor prefill_residual = MakeResidual(residual_init);
  const std::vector<float> prefill_out = RunStep(prefill, prefill_residual);

  // Decode: step 1 hashes the history, step 2 hashes the tokens with the history attached.
  std::vector<EngramStepRequest> step1 = {{history, hist_len, nullptr, 0, nullptr, nullptr}};
  Tensor hist_residual = MakeResidual({residual_init.begin(), residual_init.begin() + hist_len * kHcMult * kHidden});
  ASSERT_FALSE(RunStep(step1, hist_residual).empty());

  std::vector<EngramStepRequest> step2 = {{tokens, kStepTokens, history, hist_len, nullptr, nullptr}};
  Tensor decode_residual = MakeResidual({residual_init.begin() + hist_len * kHcMult * kHidden, residual_init.end()});
  const std::vector<float> decode_out = RunStep(step2, decode_residual);

  // The two GEMMs have different token counts, so expect agreement only to rounding.
  ExpectMatchesReference(decode_out, {prefill_out.begin() + hist_len * kHcMult * kHidden, prefill_out.end()});
}

}  // namespace
}  // namespace ksana_llm
