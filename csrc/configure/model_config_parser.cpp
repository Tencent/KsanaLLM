/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "configure/model_config_parser.h"

#include <filesystem>
#include <stdexcept>
#include <string>
#ifdef ENABLE_CUDA
#  include "device/nvidia/cuda_utils.h"
#endif

#include "fmt/core.h"

#include "configure/quant_config_parser.h"

#include "configure/json_config_utils.h"
#include "device/device_utils.h"
#include "models/arc_hunyuan_video/arc_hunyuan_video_config.h"
#include "models/bge_reranker_minicpm/bge_reranker_minicpm_config.h"
#include "models/chatglm/chatglm_config.h"
#include "models/common/common_config.h"
#include "models/common_moe/moe_config.h"
#include "models/qwen3_5/qwen3_5_config.h"
#include "models/deepseek_v3/deepseek_v3_config.h"
#include "models/deepseek_v4/deepseek_v4_config.h"
#include "models/gpt_moe/gpt_moe_config.h"
#include "models/kimi_k3/kimi_k3_config.h"
#include "models/kimi_linear/kimi_linear_config.h"
#include "utils/gguf_file_utils.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/ret_code.h"
#include "utils/status.h"
#include "utils/string_utils.h"

namespace ksana_llm {

DataType GetModelDataType(const nlohmann::json &config_json, ModelConfig &model_config) {
  std::string data_type_raw_str = config_json.value("torch_dtype", config_json.value("dtype", "float16"));
  std::string unified_data_type_raw_str = data_type_raw_str;
  // unify it to lower case
  std::transform(unified_data_type_raw_str.begin(), unified_data_type_raw_str.end(), unified_data_type_raw_str.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (unified_data_type_raw_str == "float16") {
    return DataType::TYPE_FP16;
  } else if (unified_data_type_raw_str == "bfloat16") {
    return DataType::TYPE_BF16;
  } else {
    KLLM_THROW(fmt::format("Not supported model data type: {}.", unified_data_type_raw_str));
  }
}

void EnvModelConfigParser::ParseModelQuantConfig(const nlohmann::json &config_json, ModelConfig &model_config,
                                                 std::string &yaml_weight_quant_method,
                                                 std::string &yaml_gptq_backend) {
  // 解析 quantize_config.json 和 hf_quant_config.json
  nlohmann::json quantize_config = ReadJsonFromFile(model_config.path + "/quantize_config.json");
  nlohmann::json hf_quant_config = ReadJsonFromFile(model_config.path + "/hf_quant_config.json");

  // 解析三种不同的情况
  nlohmann::json quantization_config;
  if (config_json.contains("quantization_config")) {
    // config.json 中有 quantization_config 字段（默认情况）
    model_config.is_quant = true;
    quantization_config = config_json["quantization_config"];
  } else if (!quantize_config.empty()) {
    // config.json 中没有 quantization_config 字段，但有额外文件 quantization_config
    KLLM_LOG_INFO << "No quantization_config in config.json, but find quantize_config.json";
    model_config.is_quant = true;
    quantization_config = quantize_config;
  } else if (!hf_quant_config.empty()) {
    // config.json 中没有 quantization_config 字段，没有文件 quantization_config.json，但有 hf_quant_config.json
    KLLM_LOG_INFO << "No quantization_config in config.json, no quantize_config.json, but find hf_quant_config.json";
    model_config.is_quant = true;
    quantization_config = ParseAndConvertQuantConfig(hf_quant_config);
  }

  if (model_config.is_quant) {
    std::string quant_method = quantization_config.at("quant_method");

    if (quant_method == "gptq" || quant_method == "rtn") {
      ParseGPTQQuantConfig(quantization_config, model_config.is_moe, model_config.quant_config);
    } else if (quant_method == "awq") {
      ParseAWQQuantConfig(quantization_config, model_config.is_moe, model_config.quant_config);
    } else if (quant_method == "fp8") {
      ParseFP8QuantConfig(quantization_config, model_config.is_moe, model_config.quant_config);
    } else if (quant_method == "modelopt") {
      ParseModelOptQuantConfig(quantization_config, model_config.is_moe, model_config.quant_config);
    } else if (quant_method == "mixed") {
      auto configs = quantization_config["configs"];
      for (auto it = configs.begin(); it != configs.end(); ++it) {
        QuantConfig quant_config;
        quant_method = quantization_config["configs"][it.key()]["method"];
        if (quant_method == "gptq" || quant_method == "rtn") {
          ParseGPTQQuantConfig(quantization_config["configs"][it.key()], model_config.is_moe, quant_config);
        } else if (quant_method == "awq") {
          ParseAWQQuantConfig(quantization_config["configs"][it.key()], model_config.is_moe, quant_config);
        } else if (quant_method == "fp8") {
          ParseFP8QuantConfig(quantization_config["configs"][it.key()], model_config.is_moe, quant_config);
        } else {
          KLLM_THROW(fmt::format("Not support quant_method {}.", quant_method));
        }
        auto layer_mapping = quantization_config["layer_mapping"][it.key()];
        quant_config.pattern_layers = layer_mapping["pattern_layers"].get<std::vector<std::string>>();
        quant_config.ignored_layers = layer_mapping["ignored_layers"].get<std::vector<std::string>>();
        if (layer_mapping["default_config"]) {
          model_config.quant_config = quant_config;
        } else {
          model_config.sub_quant_configs.push_back(quant_config);
        }
      }
      if (model_config.sub_quant_configs.size() == 1 &&
          (model_config.sub_quant_configs[0].method == QUANT_GPTQ ||
           model_config.sub_quant_configs[0].method == QUANT_W4A8_AWQ) &&
          model_config.sub_quant_configs[0].pattern_layers.size() == 1 &&
          model_config.sub_quant_configs[0].pattern_layers[0] == ".mlp.experts.") {
        model_config.quant_config.enable_moe_int4 = true;
      }
    } else if (quant_method == "compressed-tensors") {
      ParseCompressedTensorsQuantConfig(quantization_config, model_config.is_moe, model_config.quant_config,
                                        model_config.sub_quant_configs);
    } else {
      KLLM_THROW(fmt::format("Not support quant_method {}.", quant_method));
    }
  } else if (yaml_weight_quant_method != "auto") {
    if (model_config.is_moe) {
      KLLM_THROW(fmt::format("Not support quant_method {} for moe model.", yaml_weight_quant_method));
    }
    if (yaml_weight_quant_method == "fp8_e4m3") {
      // when quantization_config in config.json is null,
      // quant method is decided by quantization_config in yaml.
      model_config.is_quant = true;
      model_config.quant_config.method = QUANT_FP8_E4M3;
      model_config.quant_config.is_checkpoint_fp8_serialized = false;
      model_config.quant_config.is_activation_scheme_static = false;
      KLLM_LOG_INFO << fmt::format(
          "using quant model, quant method: {}, is_checkpoint_fp8_serialized: {}, "
          "is_activation_scheme_static: {}",
          yaml_weight_quant_method, model_config.quant_config.is_checkpoint_fp8_serialized,
          model_config.quant_config.is_activation_scheme_static);
    } else {
      KLLM_THROW(fmt::format("Not support quant_method {}.", yaml_weight_quant_method));
    }
  }
#ifdef ENABLE_KUNLUN
  // Kunlun W4A8 auto-detection: when no quantization_config is found anywhere, detect by checking
  // safetensors index for the ".weight_scale" pattern (Kimi-K2.6-klx-w4a8-gptq format).
  if (!model_config.is_quant) {
    nlohmann::json safetensors_index = ReadJsonFromFile(model_config.path + "/model.safetensors.index.json");
    if (!safetensors_index.empty() && safetensors_index.contains("weight_map")) {
      auto &weight_map = safetensors_index["weight_map"];
      bool has_int8_with_scale = false;
      for (auto it = weight_map.begin(); it != weight_map.end(); ++it) {
        const std::string &name = it.key();
        if (name.find(".weight_scale") != std::string::npos && name.find("norm") == std::string::npos) {
          has_int8_with_scale = true;
          break;
        }
      }
      if (has_int8_with_scale) {
        model_config.is_quant = true;
        ParseW4A8KlxQuantConfig(model_config.quant_config);
      }
    }
  }
#endif  // ENABLE_KUNLUN

  // Force ds v32/v4 to use ue8m0 scale for accuracy
  if (model_config.is_quant && (model_config.type == "deepseek_v32" || model_config.type == "deepseek_v4")) {
    model_config.quant_config.scale_fmt = "ue8m0";
  }
  model_config.quant_config.expert_dtype = config_json.value("expert_dtype", "none");

  if (model_config.quant_config.method == QUANT_GPTQ && model_config.quant_config.desc_act == true) {
    model_config.quant_config.backend = MARLIN_LINEAR_BACKEND;
    KLLM_LOG_INFO << "Using MARLIN Quant Backend, only support MARLIN backend in desc_act mode";
  } else if (model_config.quant_config.method == QUANT_GPTQ || model_config.quant_config.method == QUANT_AWQ) {
    if (yaml_gptq_backend == "cutlass") {
      model_config.quant_config.backend = CUTLASS_LINEAR_BACKEND;
      KLLM_LOG_INFO << "Using CUTLASS Quant Backend";
    } else if (yaml_gptq_backend == "marlin") {
      model_config.quant_config.backend = MARLIN_LINEAR_BACKEND;
      KLLM_LOG_INFO << "Using MARLIN Quant Backend";
    } else {
      KLLM_THROW(fmt::format("Not support quant backend {}.", yaml_gptq_backend));
    }
    if (model_config.use_mla) {
      // TODO(winminkong): MACHETE_LINEAR_BACKEND will be compatible with all models, int4 matmul layer will be able to
      // automatically select the optimal backend based on conditions such as sm and performance.
      model_config.quant_config.backend = MACHETE_LINEAR_BACKEND;
      KLLM_LOG_INFO << "Using MACHETE Quant Backend, DeepSeek only support MACHETE backend at present";
    }
  } else {
    KLLM_LOG_INFO << "Not using any Quant Backend";
  }

  if (model_config.type.find("hunyuan") != std::string::npos && config_json.value("use_mixed_mlp_moe", false)) {
    if (model_config.quant_config.method == QUANT_GPTQ && model_config.weight_data_type != TYPE_FP16) {
      KLLM_THROW("Only support QUANT_GPTQ with data_type fp16 for HunyuanLarge.");
    }
    if (model_config.quant_config.method == QUANT_AWQ) {
      KLLM_THROW("Not support QUANT_AWQ for HunyuanLarge.");
    }
  }
}

void ParseModelMaxLength(const nlohmann::json &config_json, ModelConfig &model_config) {
  // refer to
  // github vllm-project/vllm/blob vllm/config.py#L1116
  float derived_max_model_len = std::numeric_limits<float>::infinity();
  std::vector<std::string> possible_keys = {/* OPT */ "max_position_embeddings",
                                            /* GPT-2 */ "n_positions",
                                            /* MPT */ "max_seq_len",
                                            /* ChatGLM2 */ "seq_length",
                                            /* Command-R */ "model_max_length",
                                            /* Others */ "max_sequence_length",
                                            "max_seq_length",
                                            "seq_len"};
  for (std::string &key : possible_keys) {
    float max_len = config_json.value(key, std::numeric_limits<float>::infinity());
    derived_max_model_len = std::min(derived_max_model_len, max_len);
  }
  if (derived_max_model_len == std::numeric_limits<float>::infinity()) {
    std::string possible_keys_str = Vector2Str<std::string>(possible_keys);
    KLLM_THROW(
        fmt::format("The model's config.json does not contain any of the following keys to determine"
                    " the original maximum length of the model: {}",
                    possible_keys_str));
  }

  auto rope_scaling_setting = config_json.value("rope_scaling", nlohmann::json());
  if (!rope_scaling_setting.is_null()) {
    model_config.rope_scaling_factor_config.type = rope_scaling_setting.value("type", "default");
    // fit llama3.1 config
    model_config.rope_scaling_factor_config.type =
        rope_scaling_setting.value("rope_type", model_config.rope_scaling_factor_config.type);
    // adjust the rope_scaling type based on the position_embedding_xdrope
    if (config_json.value("position_embedding_xdrope", false)) {
      model_config.rope_scaling_factor_config.type = "xdrope";
    }
    // adjust the rope_scaling type based on the mrope_section
    if (rope_scaling_setting.contains("mrope_section") && model_config.rope_scaling_factor_config.type != "mrope") {
      KLLM_LOG_DEBUG << fmt::format("Replace rope_scaling type {} with mrope",
                                    model_config.rope_scaling_factor_config.type);
      model_config.rope_scaling_factor_config.type = "mrope";
    }
    model_config.rope_scaling_factor_config.factor = rope_scaling_setting.value("factor", 1.0f);
    KLLM_LOG_DEBUG << fmt::format("rope_scaling type: {} factor: {}", model_config.rope_scaling_factor_config.type,
                                  model_config.rope_scaling_factor_config.factor);

    std::unordered_set<std::string> possible_rope_types = {"su", "longrope", "llama3", "xdrope"};
    if (possible_rope_types.find(model_config.rope_scaling_factor_config.type) == possible_rope_types.end()) {
      if (model_config.rope_scaling_factor_config.type == "yarn") {
        derived_max_model_len = rope_scaling_setting.value("original_max_position_embeddings", derived_max_model_len);
        model_config.rope_scaling_factor_config.original_max_position_embeddings =
            rope_scaling_setting.value("original_max_position_embeddings", 32768);
        // for deepseek_yarn config
        model_config.rope_scaling_factor_config.beta_fast = rope_scaling_setting.value("beta_fast", 32.0f);
        model_config.rope_scaling_factor_config.beta_slow = rope_scaling_setting.value("beta_slow", 1.0f);
        model_config.rope_scaling_factor_config.mscale = rope_scaling_setting.value("mscale", 1.0f);
        model_config.rope_scaling_factor_config.mscale_all_dim = rope_scaling_setting.value("mscale_all_dim", 1.0f);
      }
      // for dynamic alpha
      if (model_config.rope_scaling_factor_config.type == "dynamic" && rope_scaling_setting.contains("alpha")) {
        model_config.rope_scaling_factor_config.has_alpha = true;
        model_config.rope_scaling_factor_config.scaling_alpha = rope_scaling_setting.value("alpha", 1.0f);
      }
      // All types should multiply the scaling
      derived_max_model_len *= model_config.rope_scaling_factor_config.factor;
    }

    // arc-hunyuan-video with xdrope
    if (model_config.rope_scaling_factor_config.type == "xdrope") {
      model_config.rope_scaling_factor_config.has_alpha = true;
      model_config.rope_scaling_factor_config.scaling_alpha = rope_scaling_setting.value("alpha", 1.0f);
      model_config.rope_scaling_factor_config.beta_fast = rope_scaling_setting.value("beta_fast", 32.0f);
      model_config.rope_scaling_factor_config.beta_slow = rope_scaling_setting.value("beta_slow", 1.0f);
      model_config.rope_scaling_factor_config.mscale = rope_scaling_setting.value("mscale", 1.0f);
      model_config.rope_scaling_factor_config.mscale_all_dim = rope_scaling_setting.value("mscale_all_dim", 1.0f);
      std::vector<float> float_xdrope_section = config_json["xdrope_section"].get<std::vector<float>>();
      // xdrope_section从float转换成int，并转换为cumsum方便算子使用
      std::vector<int> int_xdrope_section(float_xdrope_section.size());
      for (size_t i = 0; i < int_xdrope_section.size(); i++) {
        int_xdrope_section[i] = static_cast<int>(float_xdrope_section[i] * model_config.size_per_head / 2);
      }
      for (size_t i = 1; i < int_xdrope_section.size(); i++) {
        int_xdrope_section[i] += int_xdrope_section[i - 1];
      }
      model_config.rope_scaling_factor_config.xdrope_section = int_xdrope_section;
      derived_max_model_len =
          model_config.max_position_embeddings * model_config.rope_scaling_factor_config.scaling_alpha;
    }

    if (model_config.rope_scaling_factor_config.type == "llama3") {
      model_config.rope_scaling_factor_config.low_freq_factor = rope_scaling_setting.value("low_freq_factor", 1.0f);
      model_config.rope_scaling_factor_config.high_freq_factor = rope_scaling_setting.value("high_freq_factor", 4.0f);
      model_config.rope_scaling_factor_config.original_max_position_embeddings =
          rope_scaling_setting.value("original_max_position_embeddings", 8192);
    }

    if (model_config.rope_scaling_factor_config.type == "mrope") {
      auto &mrope_section = model_config.rope_scaling_factor_config.mrope_section;
      mrope_section = rope_scaling_setting["mrope_section"].get<std::vector<int>>();
      KLLM_CHECK_WITH_INFO(mrope_section.size() == 3,
                           "The length of mrope section used for multimodal rotary embedding must be 3.");
      // Perform a prefix sum to facilitate the MRotaryEmbedding kernel.
      for (int i = 1; i < 3; i++) {
        mrope_section[i] += mrope_section[i - 1];
      }
      model_config.rope_scaling_factor_config.mrope_interleaved =
          rope_scaling_setting.value("mrope_interleaved", false);
    }

    // InternLM2 use InternLM2RotaryEmbedding
    // It modifies the initialization method of "base" based on the "dynamic" approach.
    if (model_config.type == "internlm2" || model_config.type == "internlmxcomposer2" ||
        model_config.type == "internvl_chat") {
      KLLM_LOG_DEBUG << "InternLM2 Model use InternLM2RotaryEmbedding";
      model_config.rope_scaling_factor_config.type = "internlm2_dynamic";
    }
  }
  // NOTICE(winminkong): 先让deepseek_v4的rope计算也走deepseek_rope逻辑，后续有问题再修改
  if (model_config.use_mla) {
    // MLA model has special rotary dim
    model_config.rope_scaling_factor_config.use_deepseek_rope = true;
  }
  if (model_config.use_dsv4_attn) {
    model_config.rope_scaling_factor_config.use_deepseek_v4_rope = true;
  }

  model_config.max_training_seq_len = static_cast<int>(derived_max_model_len);
}

void UpdateEndIdFromGeneration(const std::string &model_dir, ModelConfig &model_config) {
  // Priority: `generation_config` argument > `config.json` argument
  // It is recommended to set all generation parameters in `generation_config`
  // Refer to
  // https://github.com/huggingface/transformers/blob/main/src/transformers/generation/utils.py#L1736
  std::filesystem::path abs_model_dir_path = std::filesystem::absolute(model_dir);
  std::string config_file = abs_model_dir_path.u8string() + "/generation_config.json";

  nlohmann::json config_json;
  std::ifstream file(config_file);
  if (!file.is_open()) {
    KLLM_LOG_DEBUG << fmt::format("Gneration config file: {} does not exist.", config_file);
    return;
  } else {
    file >> config_json;
    file.close();
  }

  if (!config_json.contains("eos_token_id")) {
    return;
  }

  std::vector<uint32_t> end_ids;
  if (config_json.at("eos_token_id").is_array()) {
    end_ids = config_json["eos_token_id"].get<std::vector<uint32_t>>();
  } else {
    end_ids = std::vector<uint32_t>{config_json.at("eos_token_id")};
  }
  if (end_ids != model_config.end_ids) {
    KLLM_LOG_WARNING << fmt::format("eos_token_id: [{}] in model config is overwritten by [{}] in generation config",
                                    fmt::join(model_config.end_ids, ", "), fmt::join(end_ids, ", "));
    model_config.end_ids = std::move(end_ids);
  }
}

// read GGUF CONFIG
Status EnvModelConfigParser::ParseModelConfigFromGGUF(const std::string &meta_file_path, ModelConfig &model_config) {
  // load meta data from GGUF file
  GGUFFileTensorLoader gguf_loader(meta_file_path, model_config.load_bias);
  auto context = gguf_loader.GetMetadata();
  auto &metadata_map = context->metadata_map;

  // Helper functions to retrieve metadata values
  auto get_required_value = [&](const std::string &key, const std::string &error_msg) -> std::any {
    auto it = metadata_map.find(key);
    if (it != metadata_map.end()) {
      return it->second.value;
    } else {
      throw std::runtime_error(error_msg);
    }
  };

  auto get_optional_value = [&](const std::string &key, const std::any &default_value) -> std::any {
    auto it = metadata_map.find(key);
    if (it != metadata_map.end()) {
      return it->second.value;
    } else {
      return default_value;
    }
  };

  try {
    model_config.type = std::any_cast<std::string>(
        get_required_value("general.architecture", "Model type is not supported in GGUF format."));
    if (model_config.type != "llama") {
      throw std::runtime_error("Model type is not supported in GGUF format.");
    }

    std::string model_type = model_config.type;
    uint32_t ftype =
        std::any_cast<uint32_t>(get_optional_value("general.file_type", GGUFModelFileType::LLAMA_FTYPE_MOSTLY_F16));
    model_config.weight_data_type = GGUFFileTensorLoader::ConverGGUFModelFileTypeToDataType(ftype);
    model_config.head_num = std::any_cast<uint32_t>(
        get_required_value(model_type + ".attention.head_count", "Model head_num is not supported in GGUF format."));
    model_config.num_key_value_heads = std::any_cast<uint32_t>(get_required_value(
        model_type + ".attention.head_count_kv", "Model num_key_value_heads is not supported in GGUF format."));
    model_config.inter_size = std::any_cast<uint32_t>(
        get_required_value(model_type + ".feed_forward_length", "Model inter_size is not supported in GGUF format."));
    model_config.vocab_size = std::any_cast<uint32_t>(
        get_required_value(model_type + ".vocab_size", "Model vocab_size is not supported in GGUF format."));
    model_config.num_layer = std::any_cast<uint32_t>(
        get_required_value(model_type + ".block_count", "Model num_layer is not supported in GGUF format."));
    model_config.hidden_units = std::any_cast<uint32_t>(
        get_required_value(model_type + ".embedding_length", "Model hidden_units is not supported in GGUF format."));
    model_config.rope_theta = std::any_cast<float>(get_optional_value(model_type + ".rope.freq_base", 10000.0f));
    model_config.layernorm_eps =
        std::any_cast<float>(get_optional_value(model_type + ".attention.layer_norm_rms_epsilon", 1e-6));
    model_config.start_id = std::any_cast<uint32_t>(get_optional_value("tokenizer.ggml.bos_token_id", 1));
    model_config.pad_id =
        std::any_cast<uint32_t>(get_optional_value("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(0)));
    model_config.max_position_embeddings =
        std::any_cast<uint32_t>(get_optional_value(model_type + ".context_length", 2048));
    model_config.tie_word_embeddings =
        std::any_cast<bool>(get_optional_value(model_type + ".tie_word_embeddings", false));
    model_config.is_visual = metadata_map.count("visual");

    // Handle 'end_ids' which might be a single value or an array
    if (metadata_map.count("tokenizer.ggml.eos_token_id")) {
      auto eos_token_meta = metadata_map["tokenizer.ggml.eos_token_id"];
      if (eos_token_meta.type == GGUFMetaValueType::GGUF_METADATA_VALUE_TYPE_ARRAY) {
        model_config.end_ids = std::any_cast<std::vector<uint32_t>>(eos_token_meta.value);
      } else {
        model_config.end_ids = {std::any_cast<uint32_t>(eos_token_meta.value)};
      }
    } else {
      model_config.end_ids = {2};
    }
    model_config.max_training_seq_len = model_config.max_position_embeddings;

    size_t size_per_head = model_config.hidden_units / model_config.head_num;
    model_config.size_per_head = size_per_head;
    model_config.rotary_embedding = size_per_head;
  } catch (const std::exception &e) {
    return Status(RET_MODEL_INVALID, e.what());
  }

  return Status();
}

Status EnvModelConfigParser::ParseModelConfig(const std::string &model_dir, const std::string &tokenizer_dir,
                                              const std::string &model_config_filename, ModelConfig &model_config) {
  std::filesystem::path abs_model_dir_path = std::filesystem::absolute(model_dir);
  std::filesystem::path abs_tokenizer_dir_path = std::filesystem::absolute(tokenizer_dir);
  std::string config_file = abs_model_dir_path.u8string() + "/" + model_config_filename;
  ModelFileFormat model_file_format;
  Status status;

  model_config.path = abs_model_dir_path.u8string();
  model_config.tokenizer_path = abs_tokenizer_dir_path.u8string();

  std::vector<std::string> weights_file_list = SearchLocalPath(model_dir, model_file_format);
  model_config.model_file_format = model_file_format;

  if (model_file_format == GGUF) {
    status = ParseModelConfigFromGGUF(weights_file_list[0], model_config);
    if (!status.OK()) {
      return status;
    }
  } else {
    nlohmann::json config_json = ReadJsonFromFile(config_file);
    if (config_json.empty()) {
      // TODO(jinxcwu) 需要检查是否修改为KLLM_THROW
      KLLM_LOG_ERROR << fmt::format("Load model config file: {} error.", config_file);
      return Status(RetCode::RET_MODEL_INVALID, fmt::format("Load model config file: {} error.", config_file));
    }

    model_config.weight_data_type = GetModelDataType(config_json, model_config);
    model_config.type = config_json.at("model_type");

    if (model_config.type == "kimi_k25") {
      // Kimi-K2.5: extract text_config and use inner model_type "kimi_k2"
      KLLM_LOG_INFO << "Kimi-K2.5 detected, extracting text_config";
      if (config_json.contains("text_config")) {
        config_json = config_json["text_config"];
      }
      model_config.type = config_json.value("model_type", "kimi_k2");
      model_config.weight_data_type = GetModelDataType(config_json, model_config);
    } else if (model_config.type == "kimi_k3") {
      // Kimi-K3: extract text_config
      KLLM_LOG_INFO << "Kimi-K3 detected, extracting text_config";
      if (config_json.contains("text_config")) {
        config_json = config_json["text_config"];
      }
    }

    // Qwen3.5/3.6 VL wrapper：主干字段嵌套在 text_config 下，先展平。
    if (model_config.type == "qwen3_5" || model_config.type == "qwen3_5_moe") {
      // is_visual 门控 prefix cache / split fuse 禁用，须在展平前从外层 vision_config 判定。
      model_config.is_visual = config_json.contains("vision_config");
      KLLM_LOG_INFO << fmt::format("{} detected, is_visual={}, flattening text_config",
                                     model_config.type, model_config.is_visual);
      if (config_json.contains("text_config")) {
        // 补外层独有 key：architectures 与 quantization_config（FP8 的量化配置在顶层）。
        nlohmann::json text_cfg = config_json["text_config"];
        if (!text_cfg.contains("architectures") && config_json.contains("architectures")) {
          text_cfg["architectures"] = config_json["architectures"];
        }
        if (!text_cfg.contains("quantization_config") && config_json.contains("quantization_config")) {
          text_cfg["quantization_config"] = config_json["quantization_config"];
        }
        config_json = std::move(text_cfg);
      }
      // model_type 保持不变，后续 dispatch 不受影响。
      model_config.weight_data_type = GetModelDataType(config_json, model_config);
    }

    auto architectures = config_json.at("architectures");

    if (model_config.type == "qwen2_5_vl") {
      model_config.type = "qwen2_vl";
      KLLM_LOG_INFO << "model type changed from qwen2_5_vl to qwen2_vl";
    }

    if (model_config.type == "internlm2") {
      if (std::find(architectures.begin(), architectures.end(), "InternLMXComposer2ForCausalLM") !=
          architectures.end()) {
        model_config.type = "internlmxcomposer2";
        KLLM_LOG_INFO << "model type changed from internlm2 to internlmxcomposer2";
      }
    }

    if (model_config.type == "internvl_chat") {
      if (std::find(architectures.begin(), architectures.end(), "InternVLChatModel") != architectures.end()) {
        auto llm_architectures = config_json.at("llm_config").at("architectures");
        if (std::find(llm_architectures.begin(), llm_architectures.end(), "Qwen2ForCausalLM") !=
            llm_architectures.end()) {
          // internvl_qwen2 shares the same model architecture as qwen2
          // but different weight name from model.safetensors
          model_config.type = "internvl_qwen2";
          KLLM_LOG_INFO << "model type changed from internlm2 to internvl_qwen2";
        }
      }
    }

    if (model_config.type == "chatglm") {
      PrepareChatglmAttributes(config_json, model_config);
    } else if (model_config.type == "openai-gpt") {
      // For gpt_moe, we use the same config as huggingface openai-gpt,
      model_config.type = "gpt_moe";
      PrepareGPTMoEAttributes(config_json, model_config);
    } else if (model_config.type == "qwen2_moe" || model_config.type == "qwen3_moe") {
      PrepareQwenMoeAttributes(config_json, model_config);
      if (model_config.type == "qwen3_moe") {
#ifdef ENABLE_CUDA
        if (GetCurrentDeviceSmVersion() >= kMinSmVersionForVllmMoe) {
          model_config.moe_config.use_vllm_moe = true;
        }
#endif
      }
    } else if (model_config.type == "moeconformerllm" || model_config.type == "qwen3_omni_moe") {
      if (config_json.contains("thinker_config")) {
        config_json = config_json["thinker_config"];
      }
      if (config_json.contains("text_config")) {
        config_json = config_json["text_config"];
      }
      // Text-only inference does not need mrope: with T=H=W the mrope kernel is mathematically
      // equivalent to plain 1-D rope. Drop mrope_section so ParseModelMaxLength() will not promote
      // the type to "mrope", keeping the fast default path. Restore this when adding vision/audio.
      if (config_json.contains("rope_scaling") && config_json["rope_scaling"].is_object()) {
        if (config_json["rope_scaling"].contains("mrope_section")) {
          config_json["rope_scaling"].erase("mrope_section");
        }
        if (config_json["rope_scaling"].contains("type")) {
          config_json["rope_scaling"]["type"] = "default";
        }
        if (config_json["rope_scaling"].contains("rope_type")) {
          config_json["rope_scaling"]["rope_type"] = "default";
        }
      }
      model_config.type = "qwen3_moe";
      PrepareQwenMoeAttributes(config_json, model_config);
#ifdef ENABLE_CUDA
      if (GetCurrentDeviceSmVersion() >= kMinSmVersionForVllmMoe) {
        model_config.moe_config.use_vllm_moe = true;
      }
#endif
    } else if (model_config.type == "mixtral") {
      PrepareMixtralAttributes(config_json, model_config);
    } else if (model_config.type.find("hunyuan") != std::string::npos) {
      if (model_config.type == "arc_hunyuan_video") {
        config_json = config_json["text_config"];
        PrepareArcHunyuanVideoAttributes(config_json, model_config);
      } else if (config_json.value("use_mixed_mlp_moe", false)) {
        PrepareHunyuanLargeAttributes(config_json, model_config);
      } else {
        PrepareHunyuanTurboAttributes(config_json, model_config);
      }
    } else if (model_config.type == "deepseek_v3" || model_config.type == "deepseek_v32" ||
               model_config.type == "deepseek_v2" || model_config.type == "kimi_k2" ||
               model_config.type == "glm_moe_dsa") {
      PrepareDeepSeekV3Attributes(config_json, model_config);
    } else if (model_config.type == "deepseek_v4") {
      PrepareDeepSeekV4Attributes(config_json, model_config);
    } else if (model_config.type == "kimi_k3") {
      // Kimi-K3: LLM backbone lives in text_config (model_type "kimi_linear").
      // Switch config_json to text_config so the generic ParseModelMaxLength /
      // ParseModelQuantConfig (called below) operate on the LLM sub-config.
      config_json = config_json["text_config"];
      model_config.weight_data_type = GetModelDataType(config_json, model_config);
      PrepareKimiK3Attributes(config_json, model_config);
    } else if (model_config.type == "kimi_linear") {
      PrepareKimiLinearAttributes(config_json, model_config);
    } else if (model_config.type == "glm4_moe") {
      PrepareGlm4MoeAttributes(config_json, model_config);
    } else if (model_config.type == "hy_v3") {
      PrepareHyV3Attributes(config_json, model_config);
    } else if (model_config.type == "minicpm") {
      PrepareBgeRerankerMinicpmAttributes(config_json, model_config);
    } else if (model_config.type == "qwen3_5") {
      PrepareQwen3_5Attributes(config_json, model_config);
    } else if (model_config.type == "qwen3_5_moe") {
      // 同一主干 + MoE FFN；MoE 覆盖项由 PrepareQwen3_5MoeAttributes 应用。
      PrepareQwen3_5MoeAttributes(config_json, model_config);
    } else if (model_config.type == "qwen3_vl") {
      // Qwen3-VL uses nested text_config/vision_config structure.
      // Extract text_config for LLM parameter parsing, similar to llama4/arc_hunyuan_video pattern.
      bool has_visual = config_json.contains("visual") || config_json.contains("vision_config");
      // Extract DeepStack layer count before switching to text_config.
      if (config_json.contains("vision_config")) {
        auto &vc = config_json["vision_config"];
        if (vc.contains("deepstack_visual_indexes")) {
          model_config.num_deepstack_layers = static_cast<int>(vc["deepstack_visual_indexes"].size());
          KLLM_LOG_INFO << fmt::format("Qwen3-VL DeepStack layers: {}", model_config.num_deepstack_layers);
        }
      }
      config_json = config_json["text_config"];
      model_config.weight_data_type = GetModelDataType(config_json, model_config);
      PrepareCommonModelAttributes(config_json, model_config);
      model_config.is_visual = has_visual;
      // Qwen3-VL architecture requires QK normalization (RMSNorm on Q and K per head before RoPE).
      model_config.enable_qk_pre_norm_before_rotary_pos = true;
    } else {
      if (config_json.at("model_type") == "internvl_chat") {
        config_json = config_json.at("llm_config");
      }
      KLLM_LOG_INFO << fmt::format("Model type: {} parser at PrepareCommonModelAttributes", model_config.type);
      PrepareCommonModelAttributes(config_json, model_config);
    }

    ParseModelMaxLength(config_json, model_config);
    ParseModelQuantConfig(config_json, model_config, weight_quant_method_, gptq_backend_);

    // 支持从 config.json 显式指定 use_qk_norm (e.g. InternLM2)
    if (config_json.contains("use_qk_norm")) {
      model_config.use_qk_norm = config_json.value("use_qk_norm", false);
    }

    UpdateEndIdFromGeneration(model_dir, model_config);

    // Detect embedding models by checking for Sentence Transformer pooling config.
    // Qwen3-Embedding and similar models include a 1_Pooling/ directory.
    const std::string pooling_config_path = abs_model_dir_path.string() + "/1_Pooling/config.json";
    if (!model_config.is_embedding_model) {
      if (std::filesystem::exists(pooling_config_path)) {
        model_config.is_embedding_model = true;
        KLLM_LOG_INFO << "Detected embedding model (found 1_Pooling/config.json)";
      }
    }

    // Parse pooling type and normalize config for embedding models.
    if (model_config.is_embedding_model) {
      nlohmann::json pooling_json = ReadJsonFromFile(pooling_config_path);
      if (!pooling_json.empty()) {
        // Check order: LAST → CLS → MEAN (consistent with Python arg_utils.py).
        if (pooling_json.value("pooling_mode_lasttoken", false)) {
          model_config.pooling_type = PoolingType::LAST;
          KLLM_LOG_INFO << "Embedding pooling type: LAST (from 1_Pooling/config.json)";
        } else if (pooling_json.value("pooling_mode_cls_token", false)) {
          model_config.pooling_type = PoolingType::CLS;
          KLLM_LOG_INFO << "Embedding pooling type: CLS (from 1_Pooling/config.json)";
        } else if (pooling_json.value("pooling_mode_mean_tokens", false)) {
          model_config.pooling_type = PoolingType::MEAN;
          KLLM_LOG_INFO << "Embedding pooling type: MEAN (from 1_Pooling/config.json)";
        } else {
          KLLM_LOG_WARNING << "No recognized pooling mode in 1_Pooling/config.json, defaulting to LAST";
          model_config.pooling_type = PoolingType::LAST;
        }
      }

      // Detect normalize config from modules.json (sentence-transformers standard).
      // If modules.json contains a "sentence_transformers.models.Normalize" entry, enable normalize.
      // If modules.json is missing, keep the default (normalize_embedding = true).
      std::string modules_json_path = abs_model_dir_path.string() + "/modules.json";
      nlohmann::json modules_json = ReadJsonFromFile(modules_json_path);
      if (!modules_json.empty() && modules_json.is_array()) {
        bool found_normalize = false;
        for (const auto &module : modules_json) {
          if (module.value("type", "") == "sentence_transformers.models.Normalize") {
            found_normalize = true;
            break;
          }
        }
        model_config.normalize_embedding = found_normalize;
      }
      KLLM_LOG_INFO << "Embedding normalize: " << (model_config.normalize_embedding ? "true" : "false");
    }
  }

  model_config.k_scales = std::vector<float>(model_config.num_layer + model_config.num_nextn_predict_layers,
                                             1.0f);  // default k scale value
  model_config.v_scales = std::vector<float>(model_config.num_layer + model_config.num_nextn_predict_layers,
                                             1.0f);  // default v scale value

  return Status();
}

// Helper macro: try to get a field from override_json and assign it to model_config.
// Emits a WARNING and skips the field if the JSON value cannot be converted to the target type.
#define APPLY_OVERRIDE_FIELD(json, cfg, field, T)                                                   \
  if ((json).contains(#field)) {                                                                    \
    try {                                                                                           \
      (cfg).field = (json).at(#field).get<T>();                                                     \
      KLLM_LOG_INFO << "json_model_override_args: override " #field " = " << (cfg).field;           \
    } catch (const std::exception &_e) {                                                            \
      KLLM_LOG_WARNING << "json_model_override_args: failed to override " #field ": " << _e.what(); \
    }                                                                                               \
  }

void ApplyJsonModelOverride(const nlohmann::json &override_json, ModelConfig &model_config) {
  // Unsigned integer fields
  APPLY_OVERRIDE_FIELD(override_json, model_config, num_layer, uint32_t)
  APPLY_OVERRIDE_FIELD(override_json, model_config, hidden_units, uint32_t)
  APPLY_OVERRIDE_FIELD(override_json, model_config, head_num, size_t)
  APPLY_OVERRIDE_FIELD(override_json, model_config, num_key_value_heads, size_t)
  APPLY_OVERRIDE_FIELD(override_json, model_config, inter_size, uint32_t)
  APPLY_OVERRIDE_FIELD(override_json, model_config, size_per_head, uint32_t)
  APPLY_OVERRIDE_FIELD(override_json, model_config, vocab_size, uint32_t)
  APPLY_OVERRIDE_FIELD(override_json, model_config, rotary_embedding, uint32_t)
  APPLY_OVERRIDE_FIELD(override_json, model_config, max_training_seq_len, size_t)
  APPLY_OVERRIDE_FIELD(override_json, model_config, max_position_embeddings, int)
  // Float fields
  APPLY_OVERRIDE_FIELD(override_json, model_config, rope_theta, float)
  APPLY_OVERRIDE_FIELD(override_json, model_config, layernorm_eps, float)
  // String fields
  APPLY_OVERRIDE_FIELD(override_json, model_config, name, std::string)
  APPLY_OVERRIDE_FIELD(override_json, model_config, type, std::string)
}

}  // namespace ksana_llm
