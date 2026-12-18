/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/kimi_linear/kimi_linear_weight_loader.h"

#include <string_view>

#include "model_loader/model_loader_utils.h"
#include "utils/logger.h"

namespace ksana_llm {

KimiLinearWeightLoader::KimiLinearWeightLoader(
    std::shared_ptr<BaseModelConfig> model_config,
    std::shared_ptr<Environment> env, std::shared_ptr<Context> context)
    : DeepSeekV3WeightLoader(model_config, env, context),
      config_(std::dynamic_pointer_cast<KimiLinearConfig>(model_config_)) {
  KLLM_CHECK_WITH_INFO(config_ != nullptr,
                       "KimiLinearWeightLoader requires KimiLinearConfig");
  const size_t attn_tp_size =
      context_->global->GetAttentionTensorParallelSize();
  // This loader computes physical shard offsets, so divisibility belongs at
  // this arithmetic boundary; compiled head-count support stays in KDA layer.
  KLLM_CHECK_WITH_INFO(attn_tp_size > 0 && config_->head_num % attn_tp_size == 0,
                       "KDA head count must divide attention tensor parallel size");
}

bool KimiLinearWeightLoader::TryProcessCustomWeight(
    const std::string& name, const Tensor& host_tensor, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_weights) {
  const int layer_idx = GetLayerIdxFromName(name);
  if (layer_idx < 0 ||
      !config_->kimi_linear_config.IsKdaLayer(layer_idx)) {
    return false;  // MLA weights continue through the DeepSeek loader.
  }

  const std::string prefix = fmt::format("model.layers.{}.self_attn", layer_idx);
  const std::string name_prefix = prefix + ".";
  if (name.compare(0, name_prefix.size(), name_prefix) != 0) {
    return false;
  }
  const std::string_view suffix(name.data() + name_prefix.size(),
                                name.size() - name_prefix.size());

  const size_t attn_tp_size =
      context_->global->GetAttentionTensorParallelSize();
  const size_t num_heads = config_->head_num;
  const size_t head_dim = config_->kimi_linear_config.head_dim;
  const size_t conv_width =
      config_->kimi_linear_config.short_conv_kernel_size;
  const size_t hidden_units = config_->hidden_units;
  const size_t channels = num_heads * head_dim;
  const size_t local_heads = num_heads / attn_tp_size;
  const size_t local_channels = local_heads * head_dim;
  Stream& stream = context_->device->GetMemoryManageStream();

  if (suffix == "q_proj.weight" || suffix == "k_proj.weight" || suffix == "v_proj.weight") {
    const int qkv_component = suffix == "q_proj.weight" ? 0 : (suffix == "k_proj.weight" ? 1 : 2);
    KLLM_CHECK_WITH_INFO(host_tensor.dtype == DataType::TYPE_BF16 &&
                         host_tensor.shape == std::vector<size_t>({channels, hidden_units}),
                         fmt::format("Kimi-Linear weight '{}' dtype/shape mismatch", name));
    Tensor transposed;
    STATUS_CHECK_FAILURE(weight_impl_->SplitOptTrans(
        host_tensor, transposed, dev_rank, attn_tp_size, true));
    KLLM_CHECK_WITH_INFO(transposed.shape == std::vector<size_t>({hidden_units, local_channels}),
                         fmt::format("Kimi-Linear weight '{}' shard layout mismatch", name));

    const std::string fused_name = prefix + ".fused_qkv_proj.weight";
    const size_t fused_cols = 3 * local_channels;
    if (device_weights.find(fused_name) == device_weights.end()) {
      device_weights[fused_name] = Tensor(
          MemoryLocation::LOCATION_DEVICE, DataType::TYPE_BF16,
          {hidden_units, fused_cols}, nullptr, &stream);
    }
    const size_t column_offset = static_cast<size_t>(qkv_component) * local_channels;
    const size_t type_size = GetTypeSize(transposed.dtype);
    Memcpy2DAsync(
        static_cast<char*>(device_weights.at(fused_name).GetPtr<void>()) +
            column_offset * type_size,
        fused_cols * type_size, transposed.GetPtr<void>(),
        local_channels * type_size, local_channels * type_size, hidden_units,
        MEMCPY_DEVICE_TO_DEVICE, stream);
    return true;
  }

  if (suffix == "b_proj.weight") {
    KLLM_CHECK_WITH_INFO(host_tensor.dtype == DataType::TYPE_BF16 &&
                         host_tensor.shape == std::vector<size_t>({num_heads, hidden_units}),
                         fmt::format("Kimi-Linear weight '{}' dtype/shape mismatch", name));
    Tensor transposed;
    STATUS_CHECK_FAILURE(weight_impl_->SplitOptTrans(host_tensor, transposed, dev_rank, attn_tp_size, true));
    KLLM_CHECK_WITH_INFO(transposed.shape == std::vector<size_t>({hidden_units, local_heads}),
                         fmt::format("Kimi-Linear weight '{}' shard layout mismatch", name));
    device_weights[name] = transposed;
    return true;
  }

  if (suffix == "f_a_proj.weight" || suffix == "g_a_proj.weight") {
    KLLM_CHECK_WITH_INFO(host_tensor.dtype == DataType::TYPE_BF16 &&
                         host_tensor.shape == std::vector<size_t>({head_dim, hidden_units}),
                         fmt::format("Kimi-Linear weight '{}' dtype/shape mismatch", name));
    Tensor transposed;
    STATUS_CHECK_FAILURE(CopyHostTensorToDevice(host_tensor, dev_rank, transposed));
    STATUS_CHECK_FAILURE(weight_impl_->PermuteWeight(transposed, {1, 0}, dev_rank));
    KLLM_CHECK_WITH_INFO(transposed.shape == std::vector<size_t>({hidden_units, head_dim}),
                         fmt::format("Kimi-Linear weight '{}' replicated layout mismatch", name));
    device_weights[name] = transposed;
    return true;
  }

  if (suffix == "f_b_proj.weight" || suffix == "g_b_proj.weight") {
    KLLM_CHECK_WITH_INFO(host_tensor.dtype == DataType::TYPE_BF16 &&
                         host_tensor.shape == std::vector<size_t>({channels, head_dim}),
                         fmt::format("Kimi-Linear weight '{}' dtype/shape mismatch", name));
    Tensor transposed;
    STATUS_CHECK_FAILURE(weight_impl_->SplitOptTrans(host_tensor, transposed, dev_rank, attn_tp_size, true));
    KLLM_CHECK_WITH_INFO(transposed.shape == std::vector<size_t>({head_dim, local_channels}),
                         fmt::format("Kimi-Linear weight '{}' shard layout mismatch", name));
    device_weights[name] = transposed;
    return true;
  }

  if (suffix == "q_conv1d.weight" || suffix == "k_conv1d.weight" ||
      suffix == "v_conv1d.weight") {
    const int conv_component = suffix == "q_conv1d.weight" ? 0
                             : suffix == "k_conv1d.weight" ? 1 : 2;
    KLLM_CHECK_WITH_INFO(host_tensor.dtype == DataType::TYPE_BF16 &&
                         host_tensor.shape == std::vector<size_t>({channels, 1, conv_width}),
                         fmt::format("Kimi-Linear weight '{}' dtype/shape mismatch", name));
    Tensor source_matrix = host_tensor;
    source_matrix.shape = {channels, conv_width};
    Tensor shard;
    STATUS_CHECK_FAILURE(weight_impl_->SplitOptTrans(
        source_matrix, shard, dev_rank, attn_tp_size, false));
    KLLM_CHECK_WITH_INFO(shard.shape == std::vector<size_t>({local_channels, conv_width}),
                         fmt::format("Kimi-Linear weight '{}' shard layout mismatch", name));

    const std::string fused_name = prefix + ".qkv_conv1d.weight";
    if (device_weights.find(fused_name) == device_weights.end()) {
      device_weights[fused_name] = Tensor(
          MemoryLocation::LOCATION_DEVICE, DataType::TYPE_BF16,
          {3 * local_channels, conv_width}, nullptr, &stream);
    }
    const size_t row_offset = static_cast<size_t>(conv_component) * local_channels;
    MemcpyAsync(
        static_cast<char*>(device_weights.at(fused_name).GetPtr<void>()) +
            row_offset * conv_width * GetTypeSize(shard.dtype),
        shard.GetPtr<void>(), shard.GetTotalBytes(), MEMCPY_DEVICE_TO_DEVICE,
        stream);
    return true;
  }

  if (suffix == "A_log") {
    KLLM_CHECK_WITH_INFO(host_tensor.dtype == DataType::TYPE_FP32 &&
                         host_tensor.shape == std::vector<size_t>({1, 1, num_heads, 1}),
                         fmt::format("Kimi-Linear weight '{}' dtype/shape mismatch", name));
    Tensor source_matrix = host_tensor;
    source_matrix.shape = {num_heads, 1};
    Tensor shard;
    STATUS_CHECK_FAILURE(weight_impl_->SplitOptTrans(
        source_matrix, shard, dev_rank, attn_tp_size, false));
    shard.shape = {local_heads};
    device_weights[prefix + ".A_log"] = shard;
  } else if (suffix == "dt_bias") {
    KLLM_CHECK_WITH_INFO(host_tensor.dtype == DataType::TYPE_FP32 &&
                         host_tensor.shape == std::vector<size_t>({channels}),
                         fmt::format("Kimi-Linear weight '{}' dtype/shape mismatch", name));
    Tensor source_matrix = host_tensor;
    source_matrix.shape = {num_heads, head_dim};
    Tensor shard;
    STATUS_CHECK_FAILURE(weight_impl_->SplitOptTrans(
        source_matrix, shard, dev_rank, attn_tp_size, false));
    device_weights[prefix + ".dt_bias"] = shard;
  } else if (suffix == "o_norm.weight") {
    KLLM_CHECK_WITH_INFO(host_tensor.dtype == DataType::TYPE_BF16 &&
                         host_tensor.shape == std::vector<size_t>({head_dim}),
                         fmt::format("Kimi-Linear weight '{}' dtype/shape mismatch", name));
    Tensor device_tensor;
    STATUS_CHECK_FAILURE(CopyHostTensorToDevice(host_tensor, dev_rank, device_tensor));
    device_weights[prefix + ".o_norm.weight"] = device_tensor;
  } else if (suffix == "o_proj.weight") {
    KLLM_CHECK_WITH_INFO(host_tensor.dtype == DataType::TYPE_BF16 &&
                         host_tensor.shape == std::vector<size_t>({hidden_units, channels}),
                         fmt::format("Kimi-Linear weight '{}' dtype/shape mismatch", name));
    Tensor transposed_shard;
    STATUS_CHECK_FAILURE(weight_impl_->TransSplitOptTrans(
        host_tensor, transposed_shard, dev_rank, attn_tp_size, false));
    device_weights[prefix + ".o_proj.weight"] = transposed_shard;
  } else {
    KLLM_THROW(fmt::format(
        "Unsupported Kimi-Linear KDA self_attn suffix '{}'; refusing MLA fallback", suffix));
  }
  return true;
}

}  // namespace ksana_llm
