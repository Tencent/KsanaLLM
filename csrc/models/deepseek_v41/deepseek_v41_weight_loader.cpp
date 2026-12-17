/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/

#include "models/deepseek_v41/deepseek_v41_weight_loader.h"

#include <algorithm>

#include "device/device_utils.h"
#include "models/base/host_weight_utils.h"
#include "models/base/utils.h"
#include "models/deepseek_v4/deepseek_v4_weight_utils.h"
#include "models/quant/kunlun_int8_weight_quant.h"
#include "utils/logger.h"
#include "utils/memory_utils.h"
#include "utils/string_utils.h"
#include "utils/weight_layout.h"

#ifdef ENABLE_KUNLUN
#  include "device/kunlun/kunlun_device_context_impl.h"
#  include "kernels/kunlun/basic_kernel_wrapper.h"
#endif

namespace ksana_llm {

DeepSeekV41WeightLoader::DeepSeekV41WeightLoader(std::shared_ptr<BaseModelConfig> model_config,
                                                 std::shared_ptr<Environment> env, std::shared_ptr<Context> context)
    : DeepSeekV4WeightLoader(model_config, env, context) {
  deepseek_v41_config_ = std::dynamic_pointer_cast<DeepSeekV41Config>(model_config_);

  // DSpark stages run a smaller MoE than the backbone (128 vs 384 experts), so the count and the
  // per-rank expert window are resolved per layer from BaseModelConfig::NumRoutedExpertsForLayer.
  if (deepseek_v41_config_ != nullptr) {
    if (runtime_config_.mtp_step_num == 0) {
      KLLM_LOG_DEBUG << "deepseek_v41: mtp_step_num=0, DSpark stages are not built; no per-layer expert counts "
                        "to report";
    } else {
      const size_t backbone_experts = deepseek_v41_config_->NumRoutedExpertsForLayer(0);
      const size_t stage_experts =
          deepseek_v41_config_->NumRoutedExpertsForLayer(static_cast<int>(deepseek_v41_config_->num_layer));
      KLLM_CHECK_WITH_INFO(
          stage_experts > 0 && stage_experts <= backbone_experts,
          fmt::format("deepseek_v41: DSpark stages must route over a non-zero number of experts no larger than the "
                      "backbone's, but the config implies {} stage experts against {} backbone experts",
                      stage_experts, backbone_experts));
      const ExpertParallelConfig& expert_parallel_config = deepseek_v41_config_->expert_parallel_config;
      const size_t global_expert_para_size =
          expert_parallel_config.expert_world_size * expert_parallel_config.expert_para_size;
      KLLM_LOG_INFO << fmt::format(
          "deepseek_v41: {} backbone experts, {} experts per DSpark stage, global expert parallel size {}; per-rank "
          "expert windows and the runtime expert count are resolved per layer",
          backbone_experts, stage_experts, global_expert_para_size);
    }
  }
}

DeepSeekV41WeightLoader::~DeepSeekV41WeightLoader() {}

size_t DeepSeekV41WeightLoader::GetSharedExpertTensorParallelSize() const {
  // V4.1 combines shared and routed experts before the node-wide FFN reduction.
  return runtime_config_.enable_full_shared_expert ? 1 : context_->global->GetTensorParallelSize();
}

bool DeepSeekV41WeightLoader::IsV41OwnedWeight(const std::string& weight_name) const {
  static const std::vector<uint32_t> kEmptyCompressRatios;
  const std::vector<uint32_t>& compress_ratios =
      deepseek_v41_config_ != nullptr ? deepseek_v41_config_->dsv4_attn_config.compress_ratios : kEmptyCompressRatios;
  return IsV41OwnedWeightName(weight_name, compress_ratios);
}

bool DeepSeekV41WeightLoader::ShouldQuantizeLmHeadFromHost(const std::string& weight_name, DataType dtype) const {
#ifdef ENABLE_KUNLUN
  return weight_name == "lm_head.weight" && runtime_config_.enable_lm_head_int8 &&
         (dtype == TYPE_BF16 || dtype == TYPE_FP16);
#else
  return false;
#endif
}

Status DeepSeekV41WeightLoader::ProcessLmHeadWeightFromHost(
    const Tensor& host_weight, int dev_rank, std::unordered_map<std::string, Tensor>& device_model_weights) {
  const std::string weight_name = "lm_head.weight";
  STATUS_CHECK_RETURN(common_weight_loader_.SplitOptTrans(host_weight, device_model_weights[weight_name], dev_rank,
                                                          context_->global->GetTensorParallelSize(), false,
                                                          GetWeightStagingLocation()));
#ifdef ENABLE_KUNLUN
  return QuantizeWeightToInt8(context_, device_model_weights, weight_name);
#else
  return Status();
#endif
}

Status DeepSeekV41WeightLoader::FilterWeightNames(std::vector<std::string>& weight_names) {
  // The Python plugin owns the vision tower, aligner and image delimiter embeddings, so keep them
  // out of the C++ text backbone. CUDA also keeps the per-layer gate.bias_vl because it participates
  // in C++ MoE expert selection for image-span tokens there.
  weight_names.erase(std::remove_if(weight_names.begin(), weight_names.end(), IsV41VlmWeightName), weight_names.end());

  // The Engram hash table (`engram.embed.*`, ~98 GB per layer) always lives on host: the Engram
  // module mmaps the safetensors files itself (CreateEngram -> LoadEngramLayerWeights) and gathers
  // from there, so nothing downstream needs these tensors. Dropping the names before staging also
  // keeps the shared V4 pre-process from dequantizing the ~3 GB E8M0 table scale into a 12+ GB
  // FP32 host tensor that nobody consumes.
  weight_names.erase(std::remove_if(weight_names.begin(), weight_names.end(), IsV41EngramEmbedWeightName),
                     weight_names.end());

  return DeepSeekV4WeightLoader::FilterWeightNames(weight_names);
}

void DeepSeekV41WeightLoader::CopyReplicatedWeightToDevice(
    const std::string& weight_name, const Tensor& host_weight_tensor,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  Tensor dev_tensor(MemoryLocation::LOCATION_DEVICE, host_weight_tensor.dtype, host_weight_tensor.shape, nullptr,
                    &(context_->device->GetMemoryManageStream()));
  MemcpyAsync(dev_tensor.GetPtr<void>(), host_weight_tensor.GetPtr<void>(), host_weight_tensor.GetTotalBytes(),
              MEMCPY_HOST_TO_DEVICE, context_->device->GetMemoryManageStream());
  device_model_weights[weight_name] = dev_tensor;
  KLLM_LOG_DEBUG << fmt::format("V4.1: [replicated] stored: {}, shape: {}, dtype: {}", weight_name,
                                Vector2Str(std::vector<size_t>(dev_tensor.shape)), dev_tensor.dtype);
}

Status DeepSeekV41WeightLoader::ProcessV41OwnedWeights(
    const std::unordered_map<std::string, Tensor>& host_model_weights, int dev_rank,
    std::unordered_map<std::string, Tensor>& device_model_weights) {
  if (host_model_weights.empty()) {
    return Status();
  }
  KLLM_CHECK_WITH_INFO(deepseek_v41_config_ != nullptr, "deepseek v41 weight loader requires a DeepSeekV41Config");

  for (const auto& [weight_name, host_weight_tensor] : host_model_weights) {
    if (ShouldQuantizeLmHeadFromHost(weight_name, host_weight_tensor.dtype)) {
      STATUS_CHECK_RETURN(ProcessLmHeadWeightFromHost(host_weight_tensor, dev_rank, device_model_weights));
      continue;
    }
    // `engram.embed.*` is the hashed n-gram table and always stays on host: the Engram module
    // mmaps the safetensors files itself (CreateEngram -> LoadEngramLayerWeights) and gathers from
    // host, so it is never copied to device. These names are normally already dropped by
    // FilterWeightNames; skipping here is a guard so a name that reaches this point through some
    // other path can never fall through to the replicated copy below (a ~98 GB device allocation).
    if (IsV41EngramEmbedWeightName(weight_name)) {
      KLLM_LOG_INFO << fmt::format(
          "V4.1: skipping Engram hash table {} (it stays on host; the Engram module reads it via "
          "mmap); the replicated Engram weights are still loaded",
          weight_name);
      continue;
    }

    // Column-parallel Engram wkv: the projection's output dim (rows of the [N, K] weight) is
    // split across the TP ranks.
    const bool is_engram_wkv_scale = weight_name.find(".engram.wkv.weight_scale_inv") != std::string::npos;
    const bool is_engram_wkv_value =
        !is_engram_wkv_scale && weight_name.find(".engram.wkv.weight") != std::string::npos;
    if (is_engram_wkv_scale || is_engram_wkv_value) {
      KLLM_CHECK_WITH_INFO(deepseek_v41_config_ != nullptr && deepseek_v41_config_->mhc != nullptr,
                           "Engram wkv sharding needs the V4.1 mhc config");
      if (is_engram_wkv_value) {
        const DataType expected_dtype = IsKunlunModel() ? DataType::TYPE_INT8 : DataType::TYPE_FP8_E4M3;
        KLLM_CHECK_WITH_INFO(host_weight_tensor.dtype == expected_dtype,
                             "Engram wkv sharding requires int8 weights on Kunlun or fp8 weights on CUDA");
      } else if (is_engram_wkv_scale) {
        // PreProcessModelWeights has already converted E8M0 scales to fp32; anything else
        // reaching the sharding path would be reinterpreted by the blockwise-fp8 kernels.
        KLLM_CHECK_WITH_INFO(host_weight_tensor.dtype == DataType::TYPE_FP32,
                             "Engram wkv sharding requires fp32 blockwise scales, got a different dtype");
      }
      const size_t tp = context_->global->GetTensorParallelSize();
      const size_t kv_width =
          (static_cast<size_t>(deepseek_v41_config_->mhc->hc_mult) + 1) * deepseek_v41_config_->hidden_units;
      KLLM_CHECK_WITH_INFO(kv_width % tp == 0 && (kv_width / tp) % 64 == 0,
                           fmt::format("Engram wkv cannot be column-sharded at TP{}: kv_width {} must split into "
                                       "64-aligned slices",
                                       tp, kv_width));
      Tensor dev_tensor;
      STATUS_CHECK_RETURN(
          common_weight_loader_.SplitOptTrans(host_weight_tensor, dev_tensor, dev_rank, tp, /*transpose=*/false));
      device_model_weights[weight_name] = dev_tensor;
      KLLM_LOG_INFO << fmt::format("V4.1: [TP{}] column-sharded Engram wkv tensor: {}, shape: {}", tp, weight_name,
                                   Vector2Str(std::vector<size_t>(dev_tensor.shape)));
      continue;
    }

    // Everything else claimed here is replicated on every rank: the engram projections (the Engram
    // module all-reduces fetched rows instead of sharding) and the standalone compressor
    // projections (the ratio<=1 `wkv`).
    CopyReplicatedWeightToDevice(weight_name, host_weight_tensor, device_model_weights);
    // The bf16 compressor wkv feeds the plain cublas gemm, do transpose here.
    // The KUNLUN trans_b layout keeps [N, K] untransposed, so the permute is CUDA-only.
    if (weight_name.find("compressor.wkv.weight") != std::string::npos &&
        host_weight_tensor.dtype == DataType::TYPE_BF16 && !fc_use_transb_layout_) {
      common_weight_loader_.PermuteWeight(device_model_weights[weight_name], {1, 0}, dev_rank);
    }
  }
  return Status();
}

Status DeepSeekV41WeightLoader::ProcessModelWeights(const std::unordered_map<std::string, Tensor>& host_model_weights,
                                                    int dev_rank,
                                                    std::unordered_map<std::string, Tensor>& device_model_weights,
                                                    std::unordered_map<std::string, Tensor>& left_host_weights) {
  // The V4 loader already knows how to load (or fall back to a direct copy for) every other tensor
  // of this checkpoint, including the renamed DSpark MTP weights and the compressor fusion for the
  // ratio>1 layers. Peel the V4.1-owned tensors out first and hand it the rest: none of them are MoE
  // experts, so this cannot break the per-layer expert grouping the V4 loader relies on.
  std::unordered_map<std::string, Tensor> v4_weights;
  std::unordered_map<std::string, Tensor> v41_weights;
  for (const auto& [weight_name, weight_tensor] : host_model_weights) {
    if (IsV41OwnedWeight(weight_name) || ShouldQuantizeLmHeadFromHost(weight_name, weight_tensor.dtype)) {
      v41_weights.emplace(weight_name, weight_tensor);
      continue;
    }

    // Each DSpark stage routes with its own gate, so its row count must match what NumRoutedExpertsForLayer
    // resolves for a draft stage (all stages share the count, hence the first one).
    if (deepseek_v41_config_ != nullptr && weight_name.find(".mtp.") != std::string::npos &&
        weight_name.find(".mlp.gate.weight") != std::string::npos) {
      const size_t expected_rows =
          deepseek_v41_config_->NumRoutedExpertsForLayer(static_cast<int>(deepseek_v41_config_->num_layer));
      KLLM_CHECK_WITH_INFO(
          weight_tensor.shape[0] == expected_rows,
          fmt::format("deepseek_v41: DSpark gate {} has {} rows but the stage is expected to route over {} experts "
                      "(dspark_n_routed_experts={}); top-k could select expert slots the stage does not own",
                      weight_name, weight_tensor.shape[0], expected_rows,
                      deepseek_v41_config_->dspark_config.dspark_n_routed_experts));
    }

#ifdef ENABLE_CUDA
    if (weight_tensor.dtype == TYPE_BF16 && IsV41TinyGemmWeight(weight_name, weight_tensor.shape)) {
      // Keep the measured [N,K] layout, using the V4 loader's shared MTP stage-name rewrite.
      const auto model_weight_name = RewriteV4MtpWeightName(
          weight_name, deepseek_v41_config_->num_layer,
          pipeline_config_.lower_nextn_layer_idx >= static_cast<int>(deepseek_v41_config_->num_layer));
      if (!model_weight_name) continue;
      CopyReplicatedWeightToDevice(*model_weight_name, weight_tensor, device_model_weights);
      MarkUntransposedWeight(*model_weight_name);
      continue;
    }
#endif
    v4_weights.emplace(weight_name, weight_tensor);
  }

  STATUS_CHECK_RETURN(
      DeepSeekV4WeightLoader::ProcessModelWeights(v4_weights, dev_rank, device_model_weights, left_host_weights));
  return ProcessV41OwnedWeights(v41_weights, dev_rank, device_model_weights);
}

#ifdef ENABLE_KUNLUN
Status CreateDsv41DecodeTpWeights(std::unordered_map<std::string, Tensor>& weights, int cp_rank, int cp_size,
                                  Context& context) {
  KLLM_CHECK(cp_size > 1 && cp_rank >= 0 && cp_rank < cp_size);
  std::vector<std::string> names;
  for (const auto& [name, weight] : weights) {
    // Suffix matching keeps the `*_scale_inv` entries out naturally (they do not end in `.weight`);
    // scales are handled together with their weight below.
    if (CheckWeightNameEndMatched(
            name, {".self_attn.wq_b.weight", ".self_attn.wo_a.weight", ".self_attn.wo_b.weight", ".attn_sink"})) {
      names.push_back(name);
    }
  }
  auto& stream = context.device->GetMemoryManageStream();
  for (const auto& name : names) {
    const Tensor full = weights.at(name);
    const bool wo_b = CheckWeightNameEndMatched(name, {".wo_b.weight"});
    const bool sink = CheckWeightNameEndMatched(name, {".attn_sink"});
    KLLM_CHECK_WITH_INFO(full.dtype == TYPE_BF16 || full.dtype == TYPE_FP16 || full.dtype == TYPE_INT8 ||
                             (sink && full.dtype == TYPE_FP32),
                         "Kunlun decode TP requires dense BF16/FP16 or per-row INT8 weights: " + name);
    std::string decode_name = name;
    // Every non-sink name selected above ends in ".weight"; insert the marker before that suffix.
    static const std::string kWeightSuffix = ".weight";
    decode_name.insert(sink ? name.size() : name.size() - kWeightSuffix.size(), ".decode_tp");
    auto shape = full.shape;
    if (sink) {
      // The loader rotates but does not shrink the full sink vector. Only its
      // leading ATTN_TP-local heads belong to this rank's full PCP Q weight.
      const size_t attn_tp = context.global->GetAttentionWeightShardSize();
      KLLM_CHECK(shape[0] % attn_tp == 0);
      shape[0] /= attn_tp;
    }
    const size_t dim = wo_b ? 1 : 0;
    KLLM_CHECK_WITH_INFO(shape.at(dim) % cp_size == 0, "Decode TP dimension must divide CP size: " + name);
    shape[dim] /= cp_size;
    Tensor shard;
    if (wo_b) {
      shard = Tensor(LOCATION_DEVICE, full.dtype, shape, nullptr, &stream);
      const size_t row_bytes = shape[1] * full.GetDTypeSize();
      const size_t full_row_bytes = full.shape[1] * full.GetDTypeSize();
      // Slice the CP shard's columns out of the full weight with one strided 2D copy kernel.
      auto* xpu_ctx = static_cast<xpytorch::xpu::api::Context*>(context.device->ext->GetXpuKernelContext(stream.Get()));
      KLLM_CHECK_WITH_INFO(
          XpuCopy2d<uint8_t>(xpu_ctx, full.GetPtr<uint8_t>() + cp_rank * row_bytes, shard.GetPtr<uint8_t>(),
                             static_cast<int64_t>(shape[0]), static_cast<int64_t>(full_row_bytes),
                             static_cast<int64_t>(row_bytes), static_cast<int64_t>(row_bytes)) == 0,
          "deepseek_v41: XpuCopy2d failed to slice decode TP wo_b shard: " + name);
    } else {
      size_t elements = 1;
      for (size_t dimension : shape) elements *= dimension;
      shard = full.GetView(shape, cp_rank * elements);
    }
    // The load-time INT8 quantizer always binds per-channel scales, so a scale-less INT8 tensor
    // means upstream corruption; catch it here before forward dereferences the null pointer.
    if (full.dtype == TYPE_INT8) {
      KLLM_CHECK_WITH_INFO(full.weight_scales != nullptr,
                           "Decode TP requires bound per-output-channel scales for INT8 weights: " + name);
    }
    if (full.weight_scales) {
      KLLM_CHECK_WITH_INFO(
          full.weight_scales->dtype == TYPE_FP32 &&
              full.weight_scales->GetElementNumber() == (wo_b                     ? full.shape[0]
                                                         : full.shape.size() == 3 ? full.shape[0] * full.shape[1]
                                                                                  : full.shape[0]),
          "Decode TP requires per-output-channel scales: " + name);
      Tensor scale = *full.weight_scales;
      if (!wo_b) {
        auto scale_shape = scale.shape;
        KLLM_CHECK(scale_shape[0] % cp_size == 0);
        scale_shape[0] /= cp_size;
        scale = scale.GetView(scale_shape, cp_rank * scale.GetElementNumber() / cp_size);
      }
      auto [it, inserted] = weights.insert_or_assign(decode_name + "_scale_inv", scale);
      shard.weight_scales = &it->second;
    }
    weights[decode_name] = shard;
    if (!sink) {
      auto status = context.device->GetWeightStatus(name);
      status.layout["n"] = shape.size() == 3 ? shape[1] : shape[0];
      status.layout["k"] = shape.back();
      context.device->SetWeightStatus(decode_name, status);
    }
  }
  // Views retain the original storage; wo_b copies must complete before model creation/forward.
  StreamSynchronize(stream);
  return Status();
}
#else   // ENABLE_KUNLUN

namespace {

// Linear weights reach the model in one of two layouts: a blockwise-FP8 projection keeps the
// checkpoint's [n, k] (the blockwise GEMM reads its output width from shape[0]), while a dense
// bf16/fp16 projection is transposed to [k, n] by the loader. Return the dim holding the output
// channels.
size_t OutputChannelDim(const std::string& name, const Tensor& weight) {
  const bool output_first = weight.dtype == DataType::TYPE_FP8_E4M3 || weight.dtype == DataType::TYPE_BLOCK_FP8_E4M3 ||
                            IsUntransposedWeight(name);
  return output_first ? size_t{0} : size_t{1};
}

// Split `full` into `cp_size` equal parts along `dim` for `cp_rank`. A leading-dim split is a
// contiguous block of rows and stays a zero-copy view; an inner-dim split interleaves inside every
// row, so the shard is a zero-copy view that keeps the checkpoint row pitch and only narrows each
// row - `outer_stride` carries that pitch to the GEMM.
Tensor ShardTensorDim(const Tensor& full, size_t dim, int cp_rank, int cp_size) {
  KLLM_CHECK_WITH_INFO(
      !full.shape.empty() && dim < full.shape.size() && full.shape[dim] % cp_size == 0,
      fmt::format("decode TP cannot split a {}-D tensor along dim {} into {} parts", full.shape.size(), dim, cp_size));
  std::vector<size_t> shape = full.shape;
  shape[dim] /= cp_size;
  if (dim == 0) {
    KLLM_CHECK_WITH_INFO(full.outer_stride == 0, "decode TP cannot re-shard a strided tensor along dim 0");
    return full.GetView(shape, static_cast<size_t>(cp_rank) * (full.GetElementNumber() / cp_size));
  }

  // wo_b's input channels are the innermost dim of a 2-D [n, k] weight, so each checkpoint row still
  // starts at `full.shape[1]` while this shard only owns `shape[1]` of its elements.
  KLLM_CHECK_WITH_INFO(full.shape.size() == 2 && dim == 1,
                       fmt::format("decode TP can only split the innermost dim of a 2-D tensor, got dim {} of {}-D",
                                   dim, full.shape.size()));
  KLLM_CHECK_WITH_INFO(full.GetElementNumber() > 0 && shape.back() > 0, "decode TP cannot split an empty tensor");
  Tensor shard = full.GetView(shape, static_cast<size_t>(cp_rank) * shape[dim]);
  shard.outer_stride = full.shape[1];
  return shard;
}

}  // namespace

Status CreateDsv41DecodeTpWeights(std::unordered_map<std::string, Tensor>& weights, int cp_rank, int cp_size,
                                  Context& context) {
  KLLM_CHECK_WITH_INFO(cp_size > 1 && cp_rank >= 0 && cp_rank < cp_size,
                       fmt::format("decode TP needs 0 <= cp_rank < cp_size, got rank {} of {}", cp_rank, cp_size));
  auto& stream = context.device->GetMemoryManageStream();

  // Collect the full weights first: the loop inserts `*.decode_tp.*` entries, and the `*_scale_inv`
  // entries never match these suffixes anyway (they are published together with their weight).
  std::vector<std::string> names;
  for (const auto& [name, weight] : weights) {
    if (CheckWeightNameEndMatched(
            name, {".self_attn.wq_b.weight", ".self_attn.wo_a.weight", ".self_attn.wo_b.weight", ".attn_sink"})) {
      names.push_back(name);
    }
  }

  for (const auto& name : names) {
    const Tensor full = weights.at(name);
    const bool sink = name.size() > 10 && name.compare(name.size() - 10, 10, ".attn_sink") == 0;
    std::string decode_name = name;
    decode_name.insert(sink ? name.size() : name.size() - 7, ".decode_tp");

    if (sink) {
      // The V4 loader already rotated the sink vector so this rank's local heads come first: only
      // that prefix belongs to this rank's full PCP Q weight, and only its share of those heads
      // belongs to this decode rank.
      KLLM_CHECK_WITH_INFO(
          full.dtype == DataType::TYPE_FP32 && (full.shape.size() == 1 || full.shape.size() == 2) && full.shape[0] > 0,
          fmt::format("decode TP needs a non-empty 1-D/2-D fp32 attention sink: {}", name));
      const size_t attn_tp = context.global->GetAttentionWeightShardSize();
      KLLM_CHECK_WITH_INFO(attn_tp > 0 && full.shape[0] % (attn_tp * static_cast<size_t>(cp_size)) == 0,
                           fmt::format("decode TP cannot split the {} sink heads of {} over attn_tp {} x cp {}",
                                       full.shape[0], name, attn_tp, cp_size));
      const size_t row_elements = full.GetElementNumber() / full.shape[0];
      std::vector<size_t> shape = full.shape;
      shape[0] = full.shape[0] / attn_tp / static_cast<size_t>(cp_size);
      weights[decode_name] = full.GetView(shape, static_cast<size_t>(cp_rank) * shape[0] * row_elements);
      continue;
    }

    KLLM_CHECK_WITH_INFO(full.dtype == DataType::TYPE_BF16 || full.dtype == DataType::TYPE_FP16 ||
                             full.dtype == DataType::TYPE_FP8_E4M3 || full.dtype == DataType::TYPE_BLOCK_FP8_E4M3,
                         fmt::format("decode TP does not support {} weights: {}", GetTypeString(full.dtype), name));
    if (full.weight_scales != nullptr) {
      // Blockwise scales follow the weight's own dim order with one entry per block (2-D for a linear
      // projection, 3-D for the grouped wo_a), so the split can reuse the weight's dim index.
      KLLM_CHECK_WITH_INFO(
          full.weight_scales->dtype == DataType::TYPE_FP32 && full.weight_scales->shape.size() == full.shape.size(),
          fmt::format("decode TP needs fp32 blockwise scales of the same rank as the weight: {}", name));
    }

    size_t shard_dim = 0;
    if (name.find(".wo_a.weight") != std::string::npos) {
      // Grouped wo_a: [G, N, K] blockwise or [G, K, N] dense, one output group per leading row
      // block, so the CP peers own disjoint groups.
      KLLM_CHECK_WITH_INFO(
          full.shape.size() >= 2 && full.shape[0] % cp_size == 0,
          fmt::format("decode TP cannot split the {} output groups of {} over cp {}", full.shape[0], name, cp_size));
    } else {
      KLLM_CHECK_WITH_INFO(full.shape.size() == 2, fmt::format("decode TP needs a 2-D projection weight: {}", name));
      // wq_b splits its output channels (the decode heads); wo_b splits the matching input
      // channels, because the CP peers' partial products are summed after the GEMM.
      const size_t output_dim = OutputChannelDim(name, full);
      shard_dim = name.find(".wo_b.weight") != std::string::npos ? size_t{1} - output_dim : output_dim;
    }

    Tensor shard = ShardTensorDim(full, shard_dim, cp_rank, cp_size);
    if (full.weight_scales != nullptr) {
      const Tensor& full_scale = *full.weight_scales;
      // Blockwise scales are [n / block, k / block], i.e. the weight's own dim order with one entry
      // per block, so the shard dim maps across unchanged. The split must also land on a block
      // boundary, otherwise every rank would read a scale that describes other channels' blocks.
      const size_t scale_dim = shard_dim;
      KLLM_CHECK_WITH_INFO(scale_dim < full_scale.shape.size() && full_scale.shape[scale_dim] > 0,
                           fmt::format("decode TP scale of {} has no dim {}", name, scale_dim));
      const size_t block = full.shape[shard_dim] / full_scale.shape[scale_dim];
      KLLM_CHECK_WITH_INFO(block > 0 && full.shape[shard_dim] == block * full_scale.shape[scale_dim] &&
                               (full.shape[shard_dim] / cp_size) % block == 0,
                           fmt::format("decode TP split of {} (dim {} of {}) is not aligned to its quant block {}",
                                       name, shard_dim, full.shape[shard_dim], block));
      Tensor scale = ShardTensorDim(full_scale, scale_dim, cp_rank, cp_size);
      auto [it, inserted] = weights.insert_or_assign(decode_name + "_scale_inv", scale);
      shard.weight_scales = &it->second;
    }
    weights[decode_name] = shard;
    KLLM_LOG_DEBUG << fmt::format("V4.1: [decode-tp] {} -> {} rank[{}] shape: {} dtype: {}", name, decode_name, cp_rank,
                                  Vector2Str(std::vector<size_t>(shard.shape)), shard.dtype);
  }

  // Every shard above is a view of the original storage, which the weight map keeps alive; the pad
  // stays for the loader's own asynchronous copies of the pre-processed weights.
  StreamSynchronize(stream);
  return Status();
}
#endif  // ENABLE_KUNLUN

Status DeepSeekV41WeightLoader::PostProcessModelWeights(std::unordered_map<std::string, Tensor>& weights,
                                                        int dev_rank) {
#ifdef ENABLE_KUNLUN
  // PCP + decode TP currently supports the released W4A8_KLX checkpoint only.
  // Native BF16 Q weights would alias their decode views, but the fast xbf16
  // FC path rewrites weights in place with independent layer-local scales.
  if (runtime_config_.parallel_basic_config.attn_cp_size > 1 &&
      (deepseek_v41_config_ == nullptr || deepseek_v41_config_->quant_config.method != QUANT_W4A8_KLX)) {
    return Status(RET_INVALID_ARGUMENT, "Kunlun DeepSeek-V4.1 PCP requires QUANT_W4A8_KLX quantization");
  }
#endif
  STATUS_CHECK_RETURN(DeepSeekV4WeightLoader::PostProcessModelWeights(weights, dev_rank));
  const auto& parallel = runtime_config_.parallel_basic_config;
#ifdef ENABLE_KUNLUN
  if (parallel.attn_cp_size > 1 && !parallel.IsAddCardDpGrouping()) {
    const size_t attn_tp = context_->global->GetAttentionWeightShardSize();
    const int cp_rank = (dev_rank / attn_tp) % parallel.attn_cp_size;
    return CreateDsv41DecodeTpWeights(weights, cp_rank, parallel.attn_cp_size, *context_);
  }
#else
  // PCP decodes on head/group shards of the same attention weights: publish those views once the V4
  // post-process has finalized the layouts, the grouped wo_a reshape and every scale binding above.
  // Add-card decode DP grouping deliberately routes different requests to the CP peers, so their
  // decode rows are not the same requests and must keep the full-weight path.
  if (parallel.attn_cp_size > 1 && !parallel.IsAddCardDpGrouping()) {
    const size_t attn_tp = context_->global->GetAttentionWeightShardSize();
    KLLM_CHECK_WITH_INFO(attn_tp > 0,
                         fmt::format("decode TP needs a positive attention weight shard size, got {}", attn_tp));
    const int cp_rank = static_cast<int>((static_cast<size_t>(dev_rank) / attn_tp) % parallel.attn_cp_size);
    return CreateDsv41DecodeTpWeights(weights, cp_rank, static_cast<int>(parallel.attn_cp_size), *context_);
  }
#endif
  return Status();
}

}  // namespace ksana_llm
