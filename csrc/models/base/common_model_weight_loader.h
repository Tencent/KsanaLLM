/* Copyright 2025 Tencent Inc.  All rights reserved.

==============================================================================*/

#pragma once

#include <torch/torch.h>

#include <string>
#include <unordered_map>

#include "configure/context.h"
#include "configure/environment.h"
#include "models/base/base_model_config.h"
#include "utils/status.h"
#include "utils/tensor.h"

namespace ksana_llm {

// 张量并行切分模式
enum TensorParallelMode {
  RowPara,  // 按行切分（沿第0维切分）
  ColPara,  // 按列切分（沿第1维切分）
};

class CommonModelWeightLoader {
 public:
  CommonModelWeightLoader(std::shared_ptr<BaseModelConfig> model_config, std::shared_ptr<Environment> env,
                          std::shared_ptr<Context> context, bool host_weight_processing = false);

  ~CommonModelWeightLoader() = default;

  Status LoadMhaWeights(const std::string& host_weight_name, const Tensor& host_weight_tensor,
                        std::unordered_map<std::string, Tensor>& device_model_weights, int dev_rank, size_t num_heads,
                        size_t num_kv_heads, size_t size_per_head);

  // Reuse temporary created tensor while processing weights
  // these tensors should not be inserted into device_model_weights
  // Careful with this function because it may cause memory issue
  Tensor& GetTempTensor(const std::vector<size_t>& shape, DataType data_type, int dev_rank);

  // Permute into a separate buffer and swap; host processing stages the layout change on CPU.
  Status PermuteWeight(Tensor& input_tensor, const std::vector<size_t>& permutation, int dev_rank);

  // Permutation with buffer (auto permutation for 2D tensors)
  Status Permute2D(Tensor& input_tensor, int dev_rank);

  // Split along axis 0, optionally transpose, and place the result on host or device.
  Status SplitOptTrans(const Tensor& host_weight_tensor, Tensor& output_tensor, int dev_rank, size_t para_size,
                       bool transpose, MemoryLocation output_location = MemoryLocation::LOCATION_DEVICE);

  // Copy one 2D slice into its row/column slot in the final concatenated device weight.
  Status ConcatWeightSlice(const Tensor& slice, Tensor& output, size_t axis, size_t index, size_t parts = 2);

  // Transpose and split weight along axis = 0, then with param `transpose` to decide whether to transpose back
  // Host processing requires a host input.
  Status TransSplitOptTrans(const Tensor& host_weight_tensor, Tensor& output_tensor, int dev_rank, size_t para_size,
                            bool transpose);

  // 张量并行切分：支持1D/2D张量按指定模式（行/列）切分到多个设备
  Tensor TensorParallelSplit(const Tensor& input_tensor, int dev_rank, size_t para_size, TensorParallelMode tp_mode);

  // LmHead张量并行切分：按行切分到多个设备，适配行数不整除张量并行大小的情况。仅用于vocab_size不整除张量并行大小的LmHead权重切分
  Tensor LmHeadTensorParallelSplit(const Tensor& input_tensor, int dev_rank, size_t para_size,
                                   TensorParallelMode tp_mode);

  // 将主机张量拷贝到指定设备（GPU）
  Tensor MoveToDevice(const Tensor& host_tensor, int dev_rank);

  // 自动合并多个权重张量为一个，并从权重映射中删除原权重，支持dim=0或dim=1两种拼接维度
  Status AutoMergeWeight(const std::vector<std::string>& inputs_weight_name, const std::string& merge_weight_name,
                         std::unordered_map<std::string, Tensor>& dev_weights_map, int dev_rank, int dim = 0);

  // 转换设备张量的数据类型（支持FP32/FP16/BF16之间的转换）
  Status CastDeviceTensorType(Tensor& input_tensor, DataType new_dtype, int dev_rank);

  // 将Tensor转换为torch::Tensor（零拷贝，共享底层内存）
  torch::Tensor GetTorchTensorFromTensor(const Tensor& tensor);

  // 将torch::Tensor转换为Tensor（拷贝数据到新Tensor）
  Tensor GetTensorFromTorchTensor(const torch::Tensor& torch_tensor);

  // 获取context指针
  std::shared_ptr<Context> GetContext() const { return context_; }

  // Get model_config pointer
  std::shared_ptr<BaseModelConfig> GetModelConfig() const { return model_config_; }

  // 张量拼接方法，支持两种拼接维度：
  // - 沿第0维拼接多个张量（要求第1维大小相同）
  // - 沿第1维拼接多个张量（要求第0维大小相同）
  Status Concat(const std::vector<Tensor>& inputs_tensor, Tensor& output, int dev_rank, int dim = 0);

 private:
  // 根据源张量和目标张量的内存位置自动判断内存拷贝类型（Host/Device）
  MemcpyKind GetMemcpyKind(const Tensor& from_tensor, const Tensor& to_tensor);

  // 1D张量并行切分：沿第0维将1D张量均匀切分为para_size份，返回第dev_rank份的设备张量
  // 由TensorParallelSplit自动调用
  Tensor TensorParallelSplit1D(const Tensor& input_tensor, int dev_rank, size_t para_size);

  // 2D张量并行切分：根据tp_mode沿指定维度将2D张量均匀切分为para_size份，返回第dev_rank份的设备张量
  // - RowPara模式：沿第0维切分
  // - ColPara模式：沿第1维切分
  // 当源tensor在HOST上且编译为KUNLUN后端时，使用Host侧预切分+整块H2D优化路径
  // 由TensorParallelSplit自动调用
  Tensor TensorParallelSplit2D(const Tensor& input_tensor, int dev_rank, size_t para_size, TensorParallelMode tp_mode);

#ifdef ENABLE_KUNLUN
  // Host侧张量并行切分（仅Kunlun后端）：在CPU上完成切分，返回连续内存的host tensor
  // RowPara: 零拷贝（返回指向原始内存的shared buffer tensor）
  // ColPara: 分配新host buffer + 逐行gather到连续内存
  // 目的：规避昆仑XPU Runtime无原生2D memcpy导致的逐行API调用开销
  Tensor HostTensorParallelSlice2D(const Tensor& input_tensor, int dev_rank, size_t para_size,
                                   TensorParallelMode tp_mode);
#endif

  std::shared_ptr<BaseModelConfig> model_config_;
  std::shared_ptr<Environment> env_;
  std::shared_ptr<Context> context_;
  bool host_weight_processing_ = false;

  std::vector<std::unordered_map<size_t, Tensor>> permute_buffers_;
  std::vector<std::unordered_map<size_t, Tensor>> tensor_buffers_;
};

}  // namespace ksana_llm
