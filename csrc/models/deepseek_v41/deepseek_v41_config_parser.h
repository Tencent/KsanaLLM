/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "models/base/base_model_config_parser.h"
#include "models/deepseek_v4/deepseek_v4_config_parser.h"
#include "models/deepseek_v41/deepseek_v41_config.h"

namespace ksana_llm {

// Model config parser for deepseek_v4.1.
//
// The released checkpoint is a VL model: the text backbone parameters sit under the nested
// `text_config` object while the special-token ids and `quantization_config` stay at the top level.
// This parser flattens the two levels back into the layout the shared DeepSeek-V4 parser expects,
// reuses DeepSeekV4ConfigParser::ParseV4Config for everything V4 and V4.1 have in common, then
// parses the Engram section and the source-layer section that only V4.1 has.
//
// Only the hard-coded key list in `FlattenTextConfig` (see the .cpp) is lifted from the top level;
// any other top-level text key is ignored and falls back to the shared V4 parser's defaults, so a
// default value must never be read as the checkpoint's real value.
//
// Two V4 defaults are force-overridden here (not read from config.json) for this checkpoint:
// `num_hash_layers = 0` (V4.1 ships no `gate.tid2eid`) and
// `moe_config.use_e_score_correction_bias = true` (V4.1 ships `ffn.gate.bias` on every MoE layer and
// its reference gate adds it before top-k). See ParseModelConfig for the rationale.
class DeepSeekV41ConfigParser : public DeepSeekV4ConfigParser {
 public:
  // Parse config from config.json
  virtual Status ParseModelConfig(const nlohmann::json &config_json,
                                 const ParallelismBasicConfig &parallel_basic_config, const std::string &model_dir,
                                 std::shared_ptr<BaseModelConfig> &model_config) override;

 private:
  // Flatten the nested `text_config` into a single json object, lifting the top-level keys that sit
  // outside it (special-token ids, quantization_config, dtype). Returns `config_json` unchanged when
  // there is no nested text_config (already-flat configs).
  static nlohmann::json FlattenTextConfig(const nlohmann::json &config_json);

  // Parse the Engram (n-gram hash memory) section.
  static Status ParseEngramConfig(const nlohmann::json &config_json, std::shared_ptr<DeepSeekV41Config> config);

  // Parse the source-layer section (`kv_source_layer_ids` / `index_source_layer_ids` /
  // `candidate_source_layer_id`). DeepSeek-V4.1 only; the shared V4 parser does not know it,
  // and it cannot be derived from `compress_ratios` (see Dsv4AttnConfig).
  static Status ParseSourceLayerConfig(const nlohmann::json &config_json, std::shared_ptr<DeepSeekV41Config> config);
};

}  // namespace ksana_llm
