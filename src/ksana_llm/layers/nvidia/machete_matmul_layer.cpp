/* Copyright 2024 Tencent Inc.  All rights reserved.

==============================================================================*/
#include "ksana_llm/layers/machete_matmul_layer.h"

#include <unordered_map>

#include "ksana_llm/kernels/nvidia/kernel_wrapper.h"
#include "ksana_llm/utils/utils.h"

using namespace llm_kernels::nvidia;

namespace ksana_llm {

// machete::ScalarType::Id到DataType的映射
static const std::unordered_map<machete::ScalarType::Id, DataType> MacheteTypeIdToDataType = {
    {machete::kHalf.id(), DataType::TYPE_FP16}, {machete::kBFloat16.id(), DataType::TYPE_BF16}};

template <typename T, DataType WT>
Status MacheteMatMulLayer<T, WT>::Init(const std::vector<std::any>& parameters, std::shared_ptr<Context> context,
                                       int rank) {
  context_ = context;
  rank_ = rank;

  int parameter_index = 0;
  max_m_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  max_n_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  max_k_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  groupsize_ = std::any_cast<const size_t>(parameters[parameter_index++]);
  is_awq_ = std::any_cast<const bool>(parameters[parameter_index++]);
  bool is_gptq_desc_ = std::any_cast<const bool>(parameters[parameter_index++]);
  bool is_k_full_ = std::any_cast<const bool>(parameters[parameter_index++]);
  bool cutlass_use_gemv_cuda_core_ = std::any_cast<const bool>(parameters[parameter_index++]);  // unused

  return Status();
}

template <typename T, DataType WT>
size_t MacheteMatMulLayer<T, WT>::GetWorkSpaceSize() {
  if constexpr (WT == TYPE_I4_GROUP) {
    // 根据模板类型确定各类型
    machete::ScalarType::Id activation_type_id;
    if constexpr (std::is_same_v<T, half>) {
      activation_type_id = machete::kHalf.id();
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      activation_type_id = machete::kBFloat16.id();
    } else {
      KLLM_THROW("MacheteMatMul only supports half and bfloat16 activation types");
    }
    machete::ScalarType::Id weight_type_id = is_awq_ ? machete::kU4.id() : machete::kU4B8.id();
    machete::ScalarType::Id scale_type_id = activation_type_id;
    machete::ScalarType::Id zero_type_id = activation_type_id;

    // TODO(jinxcwu): 做缓存记录，避免多次获取
    size_t max_ws_bytes = 0;

    // schedule与shape无关，只与类型有关
    std::vector<std::string> schedules = GetMacheteSupportedSchedules(
        machete::ScalarType::from_id(activation_type_id), machete::ScalarType::from_id(weight_type_id),
        machete::ScalarType::from_id(scale_type_id),
        is_awq_ ? std::optional<machete::ScalarType>(machete::ScalarType::from_id(zero_type_id)) : std::nullopt);

    const size_t bits = 4;
    const size_t pack_factor = 32 / bits;

    const size_t posible_n = max_n_;
    const size_t posible_k = max_k_;

    Tensor buffer_input_activation;
    Tensor buffer_input_weight;
    Tensor buffer_input_scales;
    Tensor buffer_input_zeros;
    Tensor buffer_output;
    // 使用find方法安全地访问映射表，并添加错误处理
    auto activation_type_it = MacheteTypeIdToDataType.find(activation_type_id);
    if (activation_type_it == MacheteTypeIdToDataType.end()) {
      KLLM_THROW(fmt::format("Unsupported activation type ID: {}", activation_type_id));
    }
    DataType buffer_input_activation_type = activation_type_it->second;

    auto scale_type_it = MacheteTypeIdToDataType.find(scale_type_id);
    if (scale_type_it == MacheteTypeIdToDataType.end()) {
      KLLM_THROW(fmt::format("Unsupported scale type ID: {}", scale_type_id));
    }
    DataType buffer_input_scales_type = scale_type_it->second;

    auto zero_type_it = MacheteTypeIdToDataType.find(zero_type_id);
    if (zero_type_it == MacheteTypeIdToDataType.end()) {
      KLLM_THROW(fmt::format("Unsupported zero type ID: {}", zero_type_id));
    }
    DataType buffer_input_zeros_type = zero_type_it->second;

    // 复用已经查找到的activation_type结果
    DataType buffer_output_type = buffer_input_activation_type;
    CreateTensor(buffer_input_activation, {max_m_, posible_k}, buffer_input_activation_type, rank_,
                 MemoryDevice::MEMORY_DEVICE);
    CreateTensor(buffer_input_weight, {posible_k / pack_factor, posible_n}, DataType::TYPE_INT32, rank_,
                 MemoryDevice::MEMORY_DEVICE);
    CreateTensor(buffer_input_scales, {posible_k / groupsize_, posible_n}, buffer_input_scales_type, rank_,
                 MemoryDevice::MEMORY_DEVICE);
    CreateTensor(buffer_input_zeros, {posible_k / groupsize_, posible_n}, buffer_input_zeros_type, rank_,
                 MemoryDevice::MEMORY_DEVICE);
    CreateTensor(buffer_output, {max_m_, posible_n}, buffer_output_type, rank_, MemoryDevice::MEMORY_DEVICE);

    for (std::string curr_schedule : schedules) {                        // 遍历所有schedule
      for (size_t posible_m = 1; posible_m < max_m_ + 1; posible_m++) {  // 遍历所有m
        int64_t current_workspace_size = -1;
        // 实际只获取workspace，不会消耗时间
        InvokeMacheteGemm(
            current_workspace_size, nullptr, context_->GetComputeStreams()[rank_].Get(), posible_m, posible_n,
            posible_k, buffer_input_activation.GetPtr<void>(), buffer_input_weight.GetPtr<void>(),
            buffer_output.GetPtr<void>(), machete::ScalarType::from_id(activation_type_id),
            machete::ScalarType::from_id(weight_type_id), buffer_input_scales.GetPtr<void>(), buffer_input_scales.shape,
            machete::ScalarType::from_id(scale_type_id),
            is_awq_ ? std::optional<void*>(buffer_input_zeros.GetPtr<void>()) : std::nullopt,
            is_awq_ ? std::optional<std::vector<size_t>>(buffer_input_zeros.shape) : std::nullopt,
            is_awq_ ? std::optional<machete::ScalarType>(machete::ScalarType::from_id(zero_type_id)) : std::nullopt,
            groupsize_, curr_schedule);

        // 检查current_workspace_size是否成功有效
        KLLM_CHECK_WITH_INFO(current_workspace_size != -1,
                             fmt::format("Machete get workspace size faild with ({},{},{}) and [{}].", posible_m,
                                         posible_n, posible_k, curr_schedule));
        max_ws_bytes = std::max(max_ws_bytes, static_cast<size_t>(current_workspace_size));
      }
    }

    DestroyTensor(buffer_input_activation, rank_);
    DestroyTensor(buffer_input_weight, rank_);
    DestroyTensor(buffer_input_scales, rank_);
    DestroyTensor(buffer_input_zeros, rank_);
    DestroyTensor(buffer_output, rank_);

    KLLM_LOG_INFO << fmt::format("Machete workspace size: {}", max_ws_bytes);

    return max_ws_bytes;
  } else {
    KLLM_THROW(fmt::format("Not supported weight data type: {}. MacheteMatMul only supports TYPE_I4_GROUP.", WT));
  }
}

template <typename T, DataType WT>
Status MacheteMatMulLayer<T, WT>::Preprocess(const ModelConfig& model_config_) {
  if constexpr (WT == TYPE_I4_GROUP) {
    // 根据模板类型确定各类型
    machete::ScalarType::Id activation_type_id;
    if constexpr (std::is_same_v<T, half>) {
      activation_type_id = machete::kHalf.id();
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      activation_type_id = machete::kBFloat16.id();
    } else {
      KLLM_THROW("MacheteMatMul only supports half and bfloat16 activation types");
    }
    machete::ScalarType::Id weight_type_id = is_awq_ ? machete::kU4.id() : machete::kU4B8.id();
    machete::ScalarType::Id scale_type_id = activation_type_id;
    machete::ScalarType::Id zero_type_id = activation_type_id;

    const size_t bits = 4;
    const size_t pack_factor = 32 / bits;

    const size_t posible_n = max_n_;
    const size_t posible_k = max_k_;

    // 开辟空间
    Tensor buffer_input_activation;
    Tensor buffer_input_weight;
    Tensor buffer_input_scales;
    Tensor buffer_input_zeros;
    Tensor buffer_output;

    auto activation_type_it = MacheteTypeIdToDataType.find(activation_type_id);
    if (activation_type_it == MacheteTypeIdToDataType.end()) {
      KLLM_THROW(fmt::format("Unsupported activation type ID: {}", activation_type_id));
    }
    DataType buffer_input_activation_type = activation_type_it->second;

    auto scale_type_it = MacheteTypeIdToDataType.find(scale_type_id);
    if (scale_type_it == MacheteTypeIdToDataType.end()) {
      KLLM_THROW(fmt::format("Unsupported scale type ID: {}", scale_type_id));
    }
    DataType buffer_input_scales_type = scale_type_it->second;

    auto zero_type_it = MacheteTypeIdToDataType.find(zero_type_id);
    if (zero_type_it == MacheteTypeIdToDataType.end()) {
      KLLM_THROW(fmt::format("Unsupported zero type ID: {}", zero_type_id));
    }
    DataType buffer_input_zeros_type = zero_type_it->second;

    DataType buffer_output_type = buffer_input_activation_type;

    CreateTensor(buffer_input_activation, {max_m_, posible_k}, buffer_input_activation_type, rank_,
                 MemoryDevice::MEMORY_DEVICE);
    CreateTensor(buffer_input_weight, {posible_k / pack_factor, posible_n}, DataType::TYPE_INT32, rank_,
                 MemoryDevice::MEMORY_DEVICE);
    CreateTensor(buffer_input_scales, {posible_k / groupsize_, posible_n}, buffer_input_scales_type, rank_,
                 MemoryDevice::MEMORY_DEVICE);
    CreateTensor(buffer_input_zeros, {posible_k / groupsize_, posible_n}, buffer_input_zeros_type, rank_,
                 MemoryDevice::MEMORY_DEVICE);
    CreateTensor(buffer_output, {max_m_, posible_n}, buffer_output_type, rank_, MemoryDevice::MEMORY_DEVICE);

    // 获取所有的可能schedule
    std::vector<std::string> schedules = GetMacheteSupportedSchedules(
        machete::ScalarType::from_id(activation_type_id), machete::ScalarType::from_id(weight_type_id),
        machete::ScalarType::from_id(scale_type_id),
        is_awq_ ? std::optional<machete::ScalarType>(machete::ScalarType::from_id(zero_type_id)) : std::nullopt);

    auto start_profile_time = std::chrono::high_resolution_clock::now();

    machete_schedule_map_.resize(model_config_.max_batch_size + 1);  // start from 1 but not 0

    const size_t warmup_iters = GetEnvAsPositiveInt("QUANT_WARMUP", 2);
    const size_t record_iters = GetEnvAsPositiveInt("QUANT_PROFILE", 5);
    static std::mutex g_mtx;
    static std::unordered_map<std::string, std::string> g_best_schedule_string_map;
    for (size_t posible_m = 1; posible_m <= static_cast<size_t>(model_config_.max_batch_size); posible_m++) {
      std::lock_guard<std::mutex> guard(g_mtx);
      std::string posible_str = fmt::format("({},{},{})", posible_m, posible_n,
                                            posible_k);  // Assumption: same (m,n,k) has same best config index
      std::string best_schedule_string;
      int64_t best_schedule_time = 1e10;
      // TODO(robertyuan): Put search logic into a class of config searcher
      if (g_best_schedule_string_map.find(posible_str) == g_best_schedule_string_map.end()) {
        // TODO(jinxcwu): Move to 3rdparty
        for (size_t schedule_idx = 0; schedule_idx < schedules.size(); schedule_idx++) {
          std::string curr_schedule = schedules[schedule_idx];

          for (size_t warmup = 0; warmup < warmup_iters; warmup++) {
            int64_t current_workspace_size = 0;
            InvokeMacheteGemm(
                current_workspace_size, workspace_buffer_->GetPtr<void>(), context_->GetComputeStreams()[rank_].Get(),
                posible_m, posible_n, posible_k, buffer_input_activation.GetPtr<void>(),
                buffer_input_weight.GetPtr<void>(), buffer_output.GetPtr<void>(),
                machete::ScalarType::from_id(activation_type_id), machete::ScalarType::from_id(weight_type_id),
                buffer_input_scales.GetPtr<void>(), buffer_input_scales.shape,
                machete::ScalarType::from_id(scale_type_id),
                is_awq_ ? std::optional<void*>(buffer_input_zeros.GetPtr<void>()) : std::nullopt,
                is_awq_ ? std::optional<std::vector<size_t>>(buffer_input_zeros.shape) : std::nullopt,
                is_awq_ ? std::optional<machete::ScalarType>(machete::ScalarType::from_id(zero_type_id)) : std::nullopt,
                groupsize_, curr_schedule);
          }
          StreamSynchronize(context_->GetComputeStreams()[rank_]);
          auto begin_time = std::chrono::high_resolution_clock::now();
          for (size_t iter = 0; iter < record_iters; iter++) {
            int64_t current_workspace_size = 0;
            InvokeMacheteGemm(
                current_workspace_size, workspace_buffer_->GetPtr<void>(), context_->GetComputeStreams()[rank_].Get(),
                posible_m, posible_n, posible_k, buffer_input_activation.GetPtr<void>(),
                buffer_input_weight.GetPtr<void>(), buffer_output.GetPtr<void>(),
                machete::ScalarType::from_id(activation_type_id), machete::ScalarType::from_id(weight_type_id),
                buffer_input_scales.GetPtr<void>(), buffer_input_scales.shape,
                machete::ScalarType::from_id(scale_type_id),
                is_awq_ ? std::optional<void*>(buffer_input_zeros.GetPtr<void>()) : std::nullopt,
                is_awq_ ? std::optional<std::vector<size_t>>(buffer_input_zeros.shape) : std::nullopt,
                is_awq_ ? std::optional<machete::ScalarType>(machete::ScalarType::from_id(zero_type_id)) : std::nullopt,
                groupsize_, curr_schedule);
          }
          StreamSynchronize(context_->GetComputeStreams()[rank_]);
          auto end_time = std::chrono::high_resolution_clock::now();
          auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - begin_time);
          if (duration.count() < best_schedule_time) {
            best_schedule_time = duration.count();
            best_schedule_string = curr_schedule;
          }
        }

        g_best_schedule_string_map[posible_str] = best_schedule_string;
        KLLM_LOG_DEBUG << fmt::format("Generate best schedule for mnk=({},{},{}) is {}", posible_m, posible_n,
                                      posible_k, best_schedule_string);
      } else {
        best_schedule_string = g_best_schedule_string_map[posible_str];
        KLLM_LOG_DEBUG << fmt::format("Reuse best schedule for mnk=({},{},{}) is {}", posible_m, posible_n, posible_k,
                                      best_schedule_string);
      }
      machete_schedule_map_[posible_m] = best_schedule_string;
    }

    DestroyTensor(buffer_input_activation, rank_);
    DestroyTensor(buffer_input_weight, rank_);
    DestroyTensor(buffer_input_scales, rank_);
    DestroyTensor(buffer_input_zeros, rank_);
    DestroyTensor(buffer_output, rank_);

    auto end_profile_time = std::chrono::high_resolution_clock::now();
    auto duration_profile_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(end_profile_time - start_profile_time);
    KLLM_LOG_INFO << fmt::format(
        "Profile MacheteMatMul Layer in rank:{}, mnk=({}~{},{},{}), warmup:{}, record:{}, cost:{}ms", rank_, 1,
        model_config_.max_batch_size, posible_n, posible_k, warmup_iters, record_iters, duration_profile_ms.count());

    return Status();
  } else {
    KLLM_THROW(fmt::format("Not supported weight data type: {}. MacheteMatMul only supports TYPE_I4_GROUP.", WT));
  }
}

template <typename T, DataType WT>
Status MacheteMatMulLayer<T, WT>::Forward(const std::vector<Tensor>& input_tensors,
                                          std::vector<Tensor>& output_tensors) {
  if constexpr (WT == TYPE_I4_GROUP) {
    // 根据模板类型确定各类型
    machete::ScalarType::Id activation_type_id;
    if constexpr (std::is_same_v<T, half>) {
      activation_type_id = machete::kHalf.id();
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      activation_type_id = machete::kBFloat16.id();
    } else {
      KLLM_THROW("MacheteMatMul only supports half and bfloat16 activation types");
    }
    machete::ScalarType::Id weight_type_id = is_awq_ ? machete::kU4.id() : machete::kU4B8.id();
    machete::ScalarType::Id scale_type_id = activation_type_id;
    machete::ScalarType::Id zero_type_id = activation_type_id;

    const Tensor& weight_tensor = input_tensors[1];
    void* p_qweight_tensor = weight_tensor.GetPtr<void>();
    void* p_scales_tensor = weight_tensor.scales->GetPtr<void>();
    void* p_zeros_tensor = is_awq_ ? weight_tensor.zeros->GetPtr<void>() : nullptr;

    const size_t m = input_tensors[0].shape[0];
    const size_t n = max_n_;
    const size_t k = max_k_;

    std::optional<std::string> best_schedule = std::nullopt;
    if (m < machete_schedule_map_.size()) {
      best_schedule = std::optional<std::string>(machete_schedule_map_[m]);
    }

    int64_t workspace_size = 0;  // 不等于-1即可
    InvokeMacheteGemm(
        workspace_size, workspace_buffer_->GetPtr<void>(), context_->GetComputeStreams()[rank_].Get(), m, n, k,
        input_tensors[0].GetPtr<void>(), p_qweight_tensor, output_tensors[0].GetPtr<void>(),
        machete::ScalarType::from_id(activation_type_id), machete::ScalarType::from_id(weight_type_id), p_scales_tensor,
        weight_tensor.scales->shape, machete::ScalarType::from_id(scale_type_id),
        is_awq_ ? std::optional<void*>(p_zeros_tensor) : std::nullopt,
        is_awq_ ? std::optional<std::vector<size_t>>(weight_tensor.zeros->shape) : std::nullopt,
        is_awq_ ? std::optional<machete::ScalarType>(machete::ScalarType::from_id(zero_type_id)) : std::nullopt,
        groupsize_, best_schedule);

    output_tensors[0].shape = {m, n};
    output_tensors[0].dtype = input_tensors[0].dtype;
    return Status();
  } else {
    KLLM_THROW(fmt::format("Not supported weight data type: {}. MacheteMatMul only supports TYPE_I4_GROUP.", WT));
  }
}

template class MacheteMatMulLayer<float, TYPE_I4_GROUP>;
template class MacheteMatMulLayer<half, TYPE_I4_GROUP>;
#ifdef ENABLE_BFLOAT16
template class MacheteMatMulLayer<__nv_bfloat16, TYPE_I4_GROUP>;
#endif

}  // namespace ksana_llm
