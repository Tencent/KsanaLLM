/* Copyright 2026 Tencent Inc. All rights reserved. */
#pragma once

// Included by wfp4_moe_layer_test.cpp after the independent Torch reference helpers.
#if (defined(HAS_SM120) || defined(HAS_SM120A))
namespace ksana_llm {
namespace moe_tp_ep_test {
inline Tensor CopyMoeBytes(const torch::Tensor& source, cudaStream_t stream) {
  auto contiguous = source.contiguous();
  std::vector<size_t> shape(contiguous.sizes().begin(), contiguous.sizes().end());
  Tensor result(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8, shape);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpyAsync(result.GetPtr<void>(), contiguous.data_ptr(), contiguous.numel(), cudaMemcpyDeviceToDevice,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return result;
}

// Slice the unprocessed packed bytes, preserving gate/up halves and complete
// E8M0 groups. The Torch FP4 decoder supplies a separate mathematical reference.
inline ProcessedWeights SliceMoeWeights(const ProcessedWeights& raw, size_t experts, size_t inter, size_t hidden,
                                      size_t begin, size_t count, size_t tp_rank, size_t moe_tp, cudaStream_t stream) {
  auto options = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kUInt8);
  const size_t width = inter / moe_tp, offset = tp_rank * width;
  auto view = [&](const Tensor& tensor, size_t rows, size_t columns) {
    return torch::from_blob(tensor.GetPtr<void>(),
                            {static_cast<int64_t>(experts), static_cast<int64_t>(rows), static_cast<int64_t>(columns)},
                            options)
        .slice(0, begin, begin + count);
  };
  ProcessedWeights slice;
  auto up_gate = [&](const Tensor& tensor, size_t columns) {
    auto full = view(tensor, inter * 2, columns);
    return CopyMoeBytes(
        torch::cat({full.slice(1, offset, offset + width), full.slice(1, inter + offset, inter + offset + width)}, 1),
        stream);
  };
  slice.w1 = up_gate(raw.w1, hidden / 2);
  slice.w1_scales = up_gate(raw.w1_scales, hidden / 32);
  slice.w2 = CopyMoeBytes(view(raw.w2, hidden, inter / 2).slice(2, offset / 2, (offset + width) / 2), stream);
  slice.w2_scales =
      CopyMoeBytes(view(raw.w2_scales, hidden, inter / 32).slice(2, offset / 32, (offset + width) / 32), stream);
  return slice;
}
}  // namespace moe_tp_ep_test

TEST_F(LayerTest, HummingFusedW4A4TensorExpertPartitionReference) {
  if (context_->device->ext->GetComputeCapacity() != 120) GTEST_SKIP() << "Requires SM120";
  struct RestoreEnv {
    const char* name;
    bool present;
    std::string value;
    explicit RestoreEnv(const char* key)
        : name(key), present(std::getenv(key) != nullptr), value(present ? std::getenv(key) : "") {}
    ~RestoreEnv() {
      if (present)
        setenv(name, value.c_str(), 1);
      else
        unsetenv(name);
    }
  } profile("QUANT_PROFILE"), extend("FP4_COMPILE_EXTEND");
  setenv("QUANT_PROFILE", "0", 1);
  setenv("FP4_COMPILE_EXTEND", "0", 1);
  const auto stream = GetStream(context_);
  const auto f32 = torch::TensorOptions().device(torch::kCUDA, 0).dtype(torch::kFloat32);
  const auto bf16 = f32.dtype(torch::kBFloat16);
  // Frozen diagnostic bounds, independent from overlap-task tolerances. FP4
  // activation quantization is included in the reference; BF16 stores and sums
  // retain their ordinary rounding error. Record both RMS and maximum error.
  constexpr double kRelativeRms = 0.025, kMaxScaledError = 0.05;
  for (auto model : {ModelType::kV41, ModelType::kV41Dspark}) {
    const Fp4MoeTestConfig reference_cfg{"reference", model, 1, 1};
    const size_t e = ComputeExpertsPerRank(reference_cfg), inter = reference_cfg.inter_size();
    const size_t hidden = reference_cfg.hidden_size(), topk = reference_cfg.topk();
    torch::manual_seed(556);
    auto raw = GenerateBaseWeights(reference_cfg, 119, 123);
    // Route tokens through all eight global EP windows. Each window has distinct
    // random weights; gather only routed weights for the independent FP32 oracle.
    std::vector<size_t> oracle_experts;
    for (size_t window = 0; window < 8; ++window) {
      for (size_t k = 0; k < (topk + 1) / 2; ++k) oracle_experts.push_back(window * (e / 8) + k);
      oracle_experts.push_back((window + 1) * (e / 8) - 1);
      oracle_experts.push_back((window + 1) * (e / 8) - 2);
    }
    std::sort(oracle_experts.begin(), oracle_experts.end());
    auto expert_ids =
        torch::tensor(std::vector<int64_t>(oracle_experts.begin(), oracle_experts.end()), f32.dtype(torch::kInt64));
    auto gather = [&](const Tensor& tensor) {
      std::vector<int64_t> shape(tensor.shape.begin(), tensor.shape.end());
      return moe_tp_ep_test::CopyMoeBytes(
          torch::from_blob(tensor.GetPtr<void>(), shape, f32.dtype(torch::kUInt8)).index_select(0, expert_ids), stream);
    };
    auto oracle_w1 = gather(raw.w1), oracle_s1 = gather(raw.w1_scales);
    auto oracle_w2 = gather(raw.w2), oracle_s2 = gather(raw.w2_scales);
    auto w1 = DequantFp4WeightGpu(oracle_w1, oracle_s1, oracle_experts.size(), inter * 2, hidden);
    auto w2 = DequantFp4WeightGpu(oracle_w2, oracle_s2, oracle_experts.size(), hidden, inter);
    auto input = torch::randn({129, static_cast<int64_t>(hidden)}, bf16);
    auto gate = torch::full({129, static_cast<int64_t>(e)}, -100.0, bf16);
    auto bias = torch::zeros({static_cast<int64_t>(e)}, f32);
    auto image_bias = bias.clone();
    for (size_t window = 0; window < 8; ++window) {
      bias.select(0, (window + 1) * (e / 8) - 1).fill_(0.8);
      image_bias.select(0, (window + 1) * (e / 8) - 2).fill_(0.9);
    }
    for (int row = 0; row < 129; ++row) {
      const size_t window = row % 8;
      for (size_t k = 0; k < topk; ++k) {
        const size_t expert = ((window + k % 2) % 8) * (e / 8) + k / 2;
        gate[row].select(0, expert).fill_(2.0 + k * 0.125);
      }
      gate[row].select(0, (window + 1) * (e / 8) - 1).fill_(1.9);
      gate[row].select(0, (window + 1) * (e / 8) - 2).fill_(1.85);
    }
    auto token_ids = torch::arange(129, f32.dtype(torch::kInt32));
    token_ids = torch::where(token_ids % 2 == 0, 129264, 0).to(torch::kInt32);
    ASSERT_EQ(token_ids.scalar_type(), torch::kInt32);
    auto reference_bias = torch::where((token_ids == 129264).unsqueeze(1), image_bias.unsqueeze(0), bias.unsqueeze(0));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<torch::Tensor> topology_outputs;
    for (size_t ep : {8UL, 4UL}) {
      const Fp4MoeTestConfig cfg{"partition", model, 8, ep};
      RuntimeConfig rc = runtime_config;
      rc.inter_data_type = TYPE_BF16;
      rc.parallel_basic_config.tensor_parallel_size = 8;
      rc.parallel_basic_config.expert_parallel_size = ep;
      rc.parallel_basic_config.moe_tensor_para_size = 8 / ep;
      rc.parallel_basic_config.attn_data_parallel_size = 1;
      rc.parallel_basic_config.expert_world_size = 1;
      rc.moe_all_to_all_mode = MoeAllToAllMode::DISABLED;
      auto params = BuildMoeParams(cfg, 129);
      std::vector<std::unique_ptr<BaseMoeLayer>> layers;
      std::vector<ProcessedWeights> processed;
      processed.reserve(8);
      for (size_t rank = 0; rank < 8; ++rank) {
        size_t begin = (rank % ep) * (e / ep);
        auto slice = moe_tp_ep_test::SliceMoeWeights(raw, e, inter, hidden, begin, ComputeExpertsPerRank(cfg),
                                                   rank / ep, 8 / ep, stream);
        processed.push_back(ProcessWeightsHummingW4A4(slice, cfg, stream));
        auto layer = std::make_unique<HummingFusedWfp4A4MoeLayer>();
        ASSERT_TRUE(layer->Init(params, rc, context_, rank).OK());
        // Simulate each logical rank on one GPU: native routing/repack/GEMMs
        // execute, while the final SUM is independently performed by Torch.
        layer->SetWorkspaceBuffer(std::make_shared<Tensor>(MemoryLocation::LOCATION_DEVICE, TYPE_UINT8,
                                                           std::vector<size_t>{layer->GetWorkspaceSize()}));
        BaseModelConfig mc;
        mc.weight_data_type = TYPE_BF16;
        ASSERT_TRUE(layer->Preprocess(ConvertModelConfigToLayerCreateInfo(mc), rc).OK());
        layers.push_back(std::move(layer));
      }
      for (size_t rank = 0; rank < 8; ++rank) {
        Tensor x(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {0, hidden}, input.data_ptr());
        Tensor logits(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {0, reference_cfg.num_experts()}, gate.data_ptr());
        Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {1, hidden});
        Tensor scratch, map;
        ASSERT_TRUE(layers[rank]
                        ->Forward(&x, &logits, &processed[rank].w1, &processed[rank].w2, &map, &output, &scratch,
                                  nullptr, nullptr, LayerExecContext{})
                        .OK());
        EXPECT_EQ(output.shape[0], 0);
      }
      for (int64_t rows : {1, 4, 17, 127, 128, 129, 1}) {
        auto sum = torch::zeros({rows, static_cast<int64_t>(hidden)}, f32);
        for (size_t rank = 0; rank < 8; ++rank) {
          auto& p = processed[rank];
          p.w1.weight_scales = &p.w1_scales;
          p.w2.weight_scales = &p.w2_scales;
          Tensor x(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(rows), hidden}, input.data_ptr());
          Tensor logits(MemoryLocation::LOCATION_DEVICE, TYPE_BF16,
                        {static_cast<size_t>(rows), reference_cfg.num_experts()}, gate.data_ptr());
          Tensor correction(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {reference_cfg.num_experts()}, bias.data_ptr());
          Tensor vl_correction(MemoryLocation::LOCATION_DEVICE, TYPE_FP32, {reference_cfg.num_experts()},
                               image_bias.data_ptr());
          Tensor ids(MemoryLocation::LOCATION_DEVICE, TYPE_INT32, {static_cast<size_t>(rows)}, token_ids.data_ptr());
          LayerExecContext execution;
          execution.vl_correction_bias = &vl_correction;
          execution.image_token_id = 129264;
          Tensor output(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {static_cast<size_t>(rows), hidden});
          Tensor scratch, map;
          ASSERT_TRUE(layers[rank]
                          ->Forward(&x, &logits, &p.w1, &p.w2, &map, &output, &scratch, &correction, &ids, execution)
                          .OK());
          CUDA_CHECK(cudaStreamSynchronize(stream));
          auto values =
              torch::from_blob(output.GetPtr<void>(), {rows, static_cast<int64_t>(hidden)}, bf16).to(torch::kFloat32);
          ASSERT_TRUE(torch::isfinite(values).all().item<bool>());
          const size_t begin = (rank % ep) * (e / ep), end = begin + e / ep;
          auto partial = GpuRefFp4MoeForward(w1, w2, reference_cfg, input.slice(0, 0, rows), gate.slice(0, 0, rows),
                                             Fp4Backend::kHummingFusedW4A4, reference_bias.slice(0, 0, rows), begin,
                                             end, rank / ep, 8 / ep, oracle_experts);
          auto difference = values - partial;
          const double rms = difference.square().mean().sqrt().item<double>() /
                             std::max(partial.square().mean().sqrt().item<double>(), 1e-12);
          const double scaled =
              difference.abs().max().item<double>() / std::max(partial.abs().max().item<double>(), 1e-12);
          if (rows >= 17) EXPECT_GT(partial.abs().max().item<float>(), 0.0f) << "rank=" << rank;
          std::cout << "TP_EP_PARTIAL model=" << reference_cfg.spec().name << " ep=" << ep << " rank=" << rank
                    << " M=" << rows << " relative_rms=" << rms << " scaled_max=" << scaled << std::endl;
          EXPECT_LE(rms, kRelativeRms);
          EXPECT_LE(scaled, kMaxScaledError);
          sum += values;
          CUDA_CHECK(cudaDeviceSynchronize());
        }
        auto reference = GpuRefFp4MoeForward(w1, w2, reference_cfg, input.slice(0, 0, rows), gate.slice(0, 0, rows),
                                             Fp4Backend::kHummingFusedW4A4, reference_bias.slice(0, 0, rows), 0, e, 0,
                                             1, oracle_experts);
        auto delta = sum - reference;
        double rms = delta.square().mean().sqrt().item<double>() /
                     std::max(reference.square().mean().sqrt().item<double>(), 1e-12);
        double scaled = delta.abs().max().item<double>() / std::max(reference.abs().max().item<double>(), 1e-12);
        std::cout << "TP_EP_REFERENCE model=" << reference_cfg.spec().name << " ep=" << ep << " M=" << rows
                  << " max_abs=" << delta.abs().max().item<double>() << " relative_rms=" << rms
                  << " scaled_max=" << scaled << std::endl;
        EXPECT_LE(rms, kRelativeRms);
        EXPECT_LE(scaled, kMaxScaledError);
        if (rows == 129) topology_outputs.push_back(sum.clone());
      }
    }
    ASSERT_EQ(topology_outputs.size(), 2);
    auto difference = topology_outputs[0] - topology_outputs[1];
    EXPECT_LE(
        difference.square().mean().sqrt().item<double>() / topology_outputs[0].square().mean().sqrt().item<double>(),
        kRelativeRms);
  }
}
}  // namespace ksana_llm
#endif
