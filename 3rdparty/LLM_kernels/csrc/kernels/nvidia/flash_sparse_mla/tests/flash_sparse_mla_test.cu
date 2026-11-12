/*
 * Copyright 2026 Tencent Inc.  All rights reserved.
 */

#include <gtest/gtest.h>

#include <c10/cuda/CUDACachingAllocator.h>

#include "flash_sparse_mla_test_common.h"

#include "csrc/kernels/nvidia/others/flashinfer/main/v2/sparse_mla_sm120/llm_flashinfer_sparse_mla_sm120_v2.h"
#include "flash_sparse_mla_test_config.h"
#include "flash_sparse_mla_test_perf.h"
#include "flash_sparse_mla_test_ref.h"

#if (defined(HAS_SM120) || defined(HAS_SM120A))
#include <flashinfer/attention/sparse_mla_sm120/execution/attention_params.cuh>
#include <flashinfer/attention/sparse_mla_sm120/execution/attention_plan.h>
namespace flashinfer::sparse_mla_sm120 {
cudaError_t dispatch_decode(const execution::AttentionParams&, const execution::ExecutionPlan&, cudaStream_t);
}
namespace flashinfer::sparse_mla_sm120::execution {
ExecutionPlan resolve_attention(const AttentionMetadata&, NumericRoute, int, DeviceCaps);
}
#endif

namespace llm_kernels {
namespace nvidia {
namespace test {

void RunMlaBenchmark(LlamaNvidiaFlashSparseMlaTestSuit& fx, ModelType type, const MlaTestRange& range) {
  std::vector<std::vector<MlaPerfRow>> all_results(fx.selected_backends.size());

#if (defined(HAS_SM120) || defined(HAS_SM120A))
  // On sm120 builds the MODEL1 fixture uses the semantic footer packer whose
  // fp32 intermediates scale with num_blocks; the 128k-context shapes exceed
  // device memory. The sm120 accuracy matrix (FlashSparseMlaSm120Footer-
  // AccuracyTest) covers those shapes' correctness, so cap the sweep here.
  const bool sm120_build = IsFlashinferSparseMlaSm120V2Supported();
  if (sm120_build && type == ModelType::kV32) {
    GTEST_SKIP() << "576-dimensional V3.2 is not supported on SM120; no-op timing is invalid";
  }
  const size_t sm120_max_seqlen_k = 8192;

#endif
  for (const auto& cfg : kModelConfigs) {
    if (cfg.type != type) continue;
    for (size_t num_heads_q : range.h_q_cases) {
      for (auto& v : all_results) v.clear();

      for (size_t batch_size : range.batch_sizes) {
        for (size_t seqlen_k : range.seqlen_ks) {
          for (size_t seqlen_q : range.seqlen_q_cases) {
#if (defined(HAS_SM120) || defined(HAS_SM120A))
            if (sm120_build && seqlen_k > sm120_max_seqlen_k) {
              // Both model families' 128k-context fixtures exceed device
              // memory on sm120 builds; correctness is covered elsewhere
              // (Model1: Sm120Footer matrix; V32: not an sm120 target).
              continue;
            }
#endif
            for (IndicesStrategy idx_strategy : range.idx_strategies) {
              SCOPED_TRACE(std::string(cfg.name) + " h_q=" + std::to_string(num_heads_q) +
                           " s_q=" + std::to_string(seqlen_q) + " s_k=" + std::to_string(seqlen_k) +
                           " idx=" + std::to_string((int)idx_strategy));
              fx.d_kcache.reset();
              fx.d_kcache_fp8.reset();
              if (cfg.IsModel1()) {
                fx.d_extra_kcache.reset();
                fx.d_extra_kcache_fp8.reset();
              }
              c10::cuda::CUDACachingAllocator::emptyCache();
              fx.PrepareData(cfg, batch_size, seqlen_q, seqlen_k, num_heads_q, idx_strategy);

              for (size_t b = 0; b < fx.selected_backends.size(); ++b) {
                const auto& spec = fx.selected_backends[b];
                if (spec.backend == MlaBackend::kFp8DsMla && num_heads_q == 128) {
                  continue;
                }
                if (range.run_perf) {
                  MeasureAndSave(fx, cfg, batch_size, seqlen_q, seqlen_k, num_heads_q, idx_strategy, range, b,
                                 all_results);
                }
#if (defined(HAS_SM120) || defined(HAS_SM120A))
                const bool sm120_path = IsFlashinferSparseMlaSm120V2Supported();
                if (range.run_accuracy && !sm120_path &&
#else
                if (range.run_accuracy &&
#endif
                    (spec.backend == MlaBackend::kFp8E4M3 ||
                     (spec.backend == MlaBackend::kFp8E4M3SwapAB && num_heads_q == 16)) &&
                    seqlen_k >= cfg.topk * kBlockSize) {
                  CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(fx.stream));
                  auto acc =
                      VerifyAccuracy(fx, cfg, batch_size, seqlen_q, num_heads_q, seqlen_k, idx_strategy, fx.d_out);
#if (defined(HAS_SM120) || defined(HAS_SM120A))
                  EXPECT_TRUE(acc.passed)
                      << cfg.name << " h_q=" << num_heads_q << " s_q=" << seqlen_q << " s_k=" << seqlen_k
                      << " idx=" << (int)idx_strategy << " max_abs_err=" << acc.max_abs_err
                      << " ref_abs=" << acc.ref_abs << " has_nan=" << acc.has_nan;
                }
                // sm120 build: the kFp8DsMla backend runs the vendored
                // flashinfer footer kernel; verify against the footer-layout
                // reference. Dense E4M3's FP8 P semantics are validated by
                // tests/sm120_dense_mla_test.py against its own oracle.
                // Footer golden gathers [b, s, topk, 512] fp32 — the CICI
                // 128k-context shapes overflow device memory. Large shapes
                // are covered by the dedicated Sm120Footer matrix instead.
                if (range.run_accuracy && sm120_path && spec.backend == MlaBackend::kFp8DsMla &&
                    cfg.IsModel1() && seqlen_k >= cfg.topk * kBlockSize &&
                    batch_size * seqlen_q * cfg.topk <= (1u << 24)) {
                  CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(fx.stream));
                  auto acc = VerifyAccuracyFooter(fx, cfg, batch_size, seqlen_q, num_heads_q, seqlen_k, fx.d_out);
#endif
                  EXPECT_TRUE(acc.passed)
                      << cfg.name << " h_q=" << num_heads_q << " s_q=" << seqlen_q << " s_k=" << seqlen_k
                      << " idx=" << (int)idx_strategy << " max_abs_err=" << acc.max_abs_err
                      << " ref_abs=" << acc.ref_abs << " has_nan=" << acc.has_nan;
                }
              }
            }
          }
        }
      }

      if (range.run_perf) {
        PrintMlaLatencyTable(cfg, num_heads_q, all_results, fx.selected_backends, range.idx_strategies);
      }
    }
  }
}

TEST_F(LlamaNvidiaFlashSparseMlaTestSuit, FlashSparseMlaKernelV32CICITest) {
  RunMlaBenchmark(*this, ModelType::kV32, kCICIRange);
}

#if (defined(HAS_SM120) || defined(HAS_SM120A))

// sm120 (vendored flashinfer) accuracy over compact-footer DSV4 shapes.
// Runs only the kFp8DsMla backend; decode (s_q=1) and prefill (s_q>1) both
// covered, dual-pool (extra) always on.
TEST_F(LlamaNvidiaFlashSparseMlaTestSuit, FlashSparseMlaSm120FooterAccuracyTest) {
  if (!IsFlashinferSparseMlaSm120V2Supported()) {
    GTEST_SKIP() << "sm120 sparse MLA not compiled for this arch";
  }
  std::vector<std::vector<MlaPerfRow>> unused(1);
  for (const auto& cfg : kModelConfigsSm120) {
    for (size_t num_heads_q : {8ul, 16ul, 64ul}) {
      for (size_t batch_size : {1ul, 8ul}) {
        const std::vector<size_t> query_sizes =
            num_heads_q == 8 ? std::vector<size_t>{1, 64, 65} : std::vector<size_t>{1, 128};
        for (size_t seqlen_q : query_sizes) {
          for (size_t seqlen_k : {4096ul, 32768ul}) {
            SCOPED_TRACE(std::string(cfg.name) + " h_q=" + std::to_string(num_heads_q) + " s_q=" +
                         std::to_string(seqlen_q) + " s_k=" + std::to_string(seqlen_k));
            d_kcache.reset();
            d_extra_kcache.reset();
            PrepareData(cfg, batch_size, seqlen_q, seqlen_k, num_heads_q, IndicesStrategy::kSequential);
            // Only the ds_mla backend is exercised on sm120.
            selected_backends = ParseMlaBackends();
            for (auto& spec : selected_backends) {
              if (spec.backend != MlaBackend::kFp8DsMla) continue;
              MeasureAndSave(*this, cfg, batch_size, seqlen_q, seqlen_k, num_heads_q,
                             IndicesStrategy::kSequential,
                             MlaTestRange{{batch_size}, {num_heads_q}, {seqlen_q}, {seqlen_k},
                                          {IndicesStrategy::kSequential}, 0, 0,
                                          /*run_accuracy=*/false, /*run_perf=*/false},
                             0, unused);
              CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
              auto acc = VerifyAccuracyFooter(*this, cfg, batch_size, seqlen_q, num_heads_q, seqlen_k, d_out);
              EXPECT_TRUE(acc.passed)
                  << cfg.name << " h_q=" << num_heads_q << " s_q=" << seqlen_q << " s_k=" << seqlen_k
                  << " max_abs_err=" << acc.max_abs_err << " ref_abs=" << acc.ref_abs << " has_nan=" << acc.has_nan;
            }
          }
        }
      }
    }
  }

}

// Exercise the production total-token routing boundary and the 8/16 local
// heads used by V4.1/V4, including MTP-sized queries, empty rows, sinks, and a
// C128 candidate width beyond the former 1024-column workspace assumption.
TEST_F(LlamaNvidiaFlashSparseMlaTestSuit, FlashSparseMlaSm120BoundaryAndLongWidthTest) {
  if (!IsFlashinferSparseMlaSm120V2Supported()) GTEST_SKIP() << "requires sm120";
  selected_backends = {{MlaBackend::kFp8DsMla, "fp8_ds_mla", true}};
  std::vector<std::vector<MlaPerfRow>> unused(1);
  float max_error = 0.0f, max_relative_rms = 0.0f;
  int cases = 0;
  for (size_t heads : {8ul, 16ul}) {
    for (size_t width : {128ul, 192ul, 512ul, 2048ul}) {
      const ModelConfig cfg{ModelType::kMODEL1, "sm120_boundary", 512, 512, kCompactFooterStride, width};
      const size_t context = width == 2048 ? 131072 : 4096;
      for (size_t tokens : {5ul, 7ul, 64ul, 65ul}) {
        SCOPED_TRACE("heads=" + std::to_string(heads) + " width=" + std::to_string(width) +
                     " tokens=" + std::to_string(tokens));
        const auto strategy = tokens == 5 ? IndicesStrategy::kRandom : IndicesStrategy::kSequential;
        PrepareData(cfg, 1, tokens, context, heads, strategy);
        // The first row has no valid candidates. The remaining rows include
        // unequal, non-tile-aligned main/extra lengths and nonzero sinks.
        auto lengths = torch::arange(static_cast<int64_t>(tokens), d_topk_length.options())
                           .mul(37).remainder(static_cast<int64_t>(width));
        d_topk_length.copy_(lengths);
        d_extra_topk_length.copy_(lengths.flip({0}));
        d_extra_topk_length.narrow(0, 0, 1).zero_();
        MeasureAndSave(*this, cfg, 1, tokens, context, heads, strategy,
                       MlaTestRange{{1}, {heads}, {tokens}, {context}, {strategy}, 0, 0, false, false}, 0, unused);
        CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
        const auto accuracy = VerifyAccuracyFooter(*this, cfg, 1, tokens, heads, context, d_out);
        EXPECT_FALSE(accuracy.has_nan);
        EXPECT_LE(accuracy.max_abs_err, 0.005f);
        EXPECT_LE(accuracy.relative_rms, 0.01f);
        EXPECT_EQ(d_out.select(1, 0).abs().max().item<float>(), 0.0f);
        max_error = std::max(max_error, accuracy.max_abs_err);
        max_relative_rms = std::max(max_relative_rms, accuracy.relative_rms);
        ++cases;
      }
    }
  }
  RecordProperty("packed_kv_reference_cases", cases);
  RecordProperty("max_absolute_error", std::to_string(max_error));
  RecordProperty("max_relative_rms", std::to_string(max_relative_rms));
}

// Compare capacity-strided decode with a compact active-split layout. Both
// kernel writes and merge reads must use the same stride; shrinking only the
// launch grid would leave the merge reading stale capacity-tail LSE values.
TEST_F(LlamaNvidiaFlashSparseMlaTestSuit, FlashSparseMlaSm120ActiveSplitsTest) {
  if (!IsFlashinferSparseMlaSm120V2Supported()) GTEST_SKIP() << "requires sm120";
  using namespace flashinfer::sparse_mla_sm120::execution;
  int sm_count = 0, shared_bytes = 0;
  CHECK_NVIDIA_CUDA_ERROR(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
  CHECK_NVIDIA_CUDA_ERROR(cudaDeviceGetAttribute(&shared_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  int cases = 0;
  for (int heads : {8, 16}) {
    for (int tokens : {16, 64}) {
      for (int extra_width : {512, 2048, 8192}) {
        constexpr int main_width = 128;
        SCOPED_TRACE("heads=" + std::to_string(heads) + " tokens=" + std::to_string(tokens) +
                     " extra_width=" + std::to_string(extra_width));
        const ModelConfig cfg{ModelType::kMODEL1, "active_splits", 512, 512, kCompactFooterStride,
                              static_cast<size_t>(extra_width)};
        const size_t context = std::max(size_t{4096}, static_cast<size_t>(extra_width));
        PrepareData(cfg, 1, tokens, context, heads, IndicesStrategy::kSequential);
        auto main_indices = d_indices.narrow(1, 0, main_width).contiguous();
        auto main_lengths = d_topk_length.clamp_max(main_width);
        const AttentionMetadata metadata{
            static_cast<int>(::ModelType::DSV4), tokens, heads, main_width, extra_width,
            64, 64, kCompactFooterStride, kCompactFooterStride, 584, main_width, static_cast<size_t>(extra_width),
            static_cast<size_t>(heads), true, true, true, false, 0};
        const auto plan = resolve_attention(metadata, NumericRoute::FP8, 0,
                                           {sm_count, static_cast<size_t>(shared_bytes)});
        const int capacity = FlashinferSparseMlaSm120V2DecodeNumSplits(main_width, extra_width);
        ASSERT_GT(plan.active_splits, 0);
        ASSERT_LE(plan.active_splits, capacity);
        auto baseline = torch::empty_like(d_out), compact = torch::empty_like(d_out);
        auto lse = torch::empty({tokens, heads}, d_out.options().dtype(torch::kFloat32));
        const auto mid_out_elems =
            static_cast<int64_t>(FlashinferSparseMlaSm120V2DecodeMidOutElems(tokens, heads, capacity));
        const auto mid_lse_elems =
            static_cast<int64_t>(FlashinferSparseMlaSm120V2DecodeMidLseElems(tokens, heads, capacity));
        auto mid_out = torch::empty({mid_out_elems}, d_out.options());
        auto mid_lse = torch::empty({mid_lse_elems}, lse.options());
        AttentionParams params{};
        params.num_heads = heads;
        params.topk = main_width;
        params.num_tokens = tokens;
        params.q = reinterpret_cast<const __nv_bfloat16*>(d_q.data_ptr());
        params.kv = d_kcache.data_ptr<uint8_t>();
        params.indices = main_indices.data_ptr<int32_t>();
        params.topk_length = main_lengths.data_ptr<int>();
        params.mid_out = reinterpret_cast<__nv_bfloat16*>(mid_out.data_ptr());
        params.mid_lse = mid_lse.data_ptr<float>();
        params.out_lse = lse.data_ptr<float>();
        params.attn_sink = d_attn_sink.data_ptr<float>();
        params.extra_kv = d_extra_kcache.data_ptr<uint8_t>();
        params.extra_indices = d_extra_indices.data_ptr<int32_t>();
        params.extra_topk_length = d_extra_topk_length.data_ptr<int>();
        params.extra_topk = extra_width;
        params.page_size = 64;
        params.extra_page_size = 64;
        params.page_stride_bytes = kCompactFooterStride;
        params.extra_page_stride_bytes = kCompactFooterStride;
        params.indices_stride_elems = main_width;
        params.extra_indices_stride_elems = extra_width;
        params.out_lse_stride_elems = heads;
        params.chunks_per_block = plan.cpb;
        params.sm_scale = softmax_scale;
        auto invoke = [&](int splits, torch::Tensor& output) {
          params.allocated_splits = splits;
          params.output = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
          CHECK_NVIDIA_CUDA_ERROR(flashinfer::sparse_mla_sm120::dispatch_decode(params, plan, stream));
        };
        mid_lse.fill_(NAN);
        invoke(capacity, baseline);
        invoke(plan.active_splits, compact);
        CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
        EXPECT_TRUE(torch::equal(baseline, compact));
        ASSERT_TRUE(InvokeFlashinferSparseMlaSm120V2DecodeDsv4(
            params.q, params.kv, params.indices, params.topk_length, tokens, heads, main_width, 64,
            params.extra_kv, params.extra_indices, params.extra_topk_length, extra_width, 64,
            kCompactFooterStride, params.mid_out, params.mid_lse, d_out.data_ptr(), params.out_lse,
            params.attn_sink, softmax_scale, kCompactFooterStride, stream));
        CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
        EXPECT_TRUE(torch::equal(baseline, d_out));
        // Alternate layouts with poisoned scratch to expose stale-tail reads.
        mid_lse.fill_(NAN);
        invoke(plan.active_splits, compact);
        invoke(capacity, d_out);
        CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
        EXPECT_TRUE(torch::equal(baseline, d_out));
        auto latency = [&](int splits, torch::Tensor& output) {
          for (int i = 0; i < 20; ++i) invoke(splits, output);
          // Queue a whole batch in one graph. Timing ordinary host launches at
          // this scale measures CPU submission gaps rather than empty-tail CTAs.
          cudaGraph_t graph = nullptr;
          CHECK_NVIDIA_CUDA_ERROR(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          for (int i = 0; i < 200; ++i) invoke(splits, output);
          CHECK_NVIDIA_CUDA_ERROR(cudaStreamEndCapture(stream, &graph));
          cudaGraphExec_t executable = nullptr;
          CHECK_NVIDIA_CUDA_ERROR(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
          for (int i = 0; i < 5; ++i) CHECK_NVIDIA_CUDA_ERROR(cudaGraphLaunch(executable, stream));
          cudaEvent_t start, end;
          CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&start));
          CHECK_NVIDIA_CUDA_ERROR(cudaEventCreate(&end));
          CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(start, stream));
          for (int i = 0; i < 10; ++i) CHECK_NVIDIA_CUDA_ERROR(cudaGraphLaunch(executable, stream));
          CHECK_NVIDIA_CUDA_ERROR(cudaEventRecord(end, stream));
          CHECK_NVIDIA_CUDA_ERROR(cudaEventSynchronize(end));
          float elapsed = 0;
          CHECK_NVIDIA_CUDA_ERROR(cudaEventElapsedTime(&elapsed, start, end));
          CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(start));
          CHECK_NVIDIA_CUDA_ERROR(cudaEventDestroy(end));
          CHECK_NVIDIA_CUDA_ERROR(cudaGraphExecDestroy(executable));
          CHECK_NVIDIA_CUDA_ERROR(cudaGraphDestroy(graph));
          return elapsed / 2000.0f;
        };
        std::vector<float> capacity_trials;
        std::vector<float> active_trials;
        for (int trial = 0; trial < 3; ++trial) {
          // Alternate order both within and across cases to reduce clock/cache
          // bias from always measuring the capacity-strided implementation first.
          if ((trial + cases) % 2 == 0) {
            capacity_trials.push_back(latency(capacity, baseline));
            active_trials.push_back(latency(plan.active_splits, compact));
          } else {
            active_trials.push_back(latency(plan.active_splits, compact));
            capacity_trials.push_back(latency(capacity, baseline));
          }
        }
        std::sort(capacity_trials.begin(), capacity_trials.end());
        std::sort(active_trials.begin(), active_trials.end());
        const std::string key = "h" + std::to_string(heads) + "_t" + std::to_string(tokens) +
                                "_w" + std::to_string(extra_width);
        RecordProperty(key + "_capacity", capacity);
        RecordProperty(key + "_active", plan.active_splits);
        RecordProperty(key + "_cpb", plan.cpb);
        RecordProperty(key + "_trials", 3);
        RecordProperty(key + "_capacity_ms", std::to_string(capacity_trials[1]));
        RecordProperty(key + "_capacity_ms_min", std::to_string(capacity_trials.front()));
        RecordProperty(key + "_capacity_ms_max", std::to_string(capacity_trials.back()));
        RecordProperty(key + "_active_ms", std::to_string(active_trials[1]));
        RecordProperty(key + "_active_ms_min", std::to_string(active_trials.front()));
        RecordProperty(key + "_active_ms_max", std::to_string(active_trials.back()));
        ++cases;
      }
    }
  }
  RecordProperty("active_split_cases", cases);
}

TEST_F(LlamaNvidiaFlashSparseMlaTestSuit, FlashSparseMlaSm120PageLayoutsMatchPackedReference) {
  if (!IsFlashinferSparseMlaSm120V2Supported()) GTEST_SKIP() << "requires sm120";
  const ModelConfig cfg{ModelType::kMODEL1, "page_layouts", 512, 512, kCompactFooterStride, 512};
  int cases = 0;
  float max_error = 0.0f, max_relative_rms = 0.0f;
  for (int heads : {8, 16}) {
    for (int extra_page : {2, 128, 256}) {
      for (int tokens : {7, 64, 65}) {
        SCOPED_TRACE("heads=" + std::to_string(heads) + " extra_page=" + std::to_string(extra_page) +
                     " tokens=" + std::to_string(tokens));
        PrepareData(cfg, 1, tokens, 4096, heads, IndicesStrategy::kRandom);
        // Repage the exact same quantized payload and scale footer, rather
        // than re-quantizing. This isolates C128/C2/C1 page addressing from
        // the numerical route, using the production 256-token SWA page.
        const auto repage = [](const torch::Tensor& pool, int page_size) {
          auto pages = pool.view({-1, static_cast<int64_t>(kCompactFooterStride)});
          auto data = pages.narrow(1, 0, 64 * 576).reshape({-1, page_size * 576});
          auto scales = pages.narrow(1, 64 * 576, 64 * 8).reshape({-1, page_size * 8});
          return torch::cat({data, scales}, 1).contiguous();
        };
        auto main_pool = repage(d_kcache, 256), extra_pool = repage(d_extra_kcache, extra_page);
        auto lse = torch::empty({tokens, heads}, d_out.options().dtype(torch::kFloat32));
        bool launched = false;
        if (tokens <= 64) {
          const int splits = FlashinferSparseMlaSm120V2DecodeNumSplits(512, 512);
          auto mid_out = torch::empty({static_cast<int64_t>(FlashinferSparseMlaSm120V2DecodeMidOutElems(tokens, heads, splits))}, d_out.options());
          auto mid_lse = torch::empty({static_cast<int64_t>(FlashinferSparseMlaSm120V2DecodeMidLseElems(tokens, heads, splits))}, lse.options());
          launched = InvokeFlashinferSparseMlaSm120V2DecodeDsv4(
              d_q.data_ptr(), main_pool.data_ptr(), d_indices.data_ptr<int32_t>(), d_topk_length.data_ptr<int>(),
              tokens, heads, 512, 256, extra_pool.data_ptr(), d_extra_indices.data_ptr<int32_t>(),
              d_extra_topk_length.data_ptr<int>(), 512, extra_page, extra_page * 584,
              mid_out.data_ptr(), mid_lse.data_ptr(), d_out.data_ptr(), lse.data_ptr<float>(),
              d_attn_sink.data_ptr<float>(), softmax_scale, 256 * 584, stream);
        } else {
          launched = InvokeFlashinferSparseMlaSm120V2PrefillDsv4(
              d_q.data_ptr(), main_pool.data_ptr(), d_indices.data_ptr<int32_t>(), d_topk_length.data_ptr<int>(),
              tokens, heads, 512, 256, extra_pool.data_ptr(), d_extra_indices.data_ptr<int32_t>(),
              d_extra_topk_length.data_ptr<int>(), 512, extra_page, extra_page * 584,
              d_out.data_ptr(), lse.data_ptr<float>(), d_attn_sink.data_ptr<float>(), softmax_scale, 256 * 584, stream);
        }
        ASSERT_TRUE(launched);
        CHECK_NVIDIA_CUDA_ERROR(cudaStreamSynchronize(stream));
        const auto accuracy = VerifyAccuracyFooter(*this, cfg, 1, tokens, heads, 4096, d_out);
        EXPECT_FALSE(accuracy.has_nan);
        EXPECT_LE(accuracy.max_abs_err, 0.005f);
        EXPECT_LE(accuracy.relative_rms, 0.01f);
        max_error = std::max(max_error, accuracy.max_abs_err);
        max_relative_rms = std::max(max_relative_rms, accuracy.relative_rms);
        ++cases;
      }
    }
  }
  RecordProperty("packed_kv_page_layout_cases", cases);
  RecordProperty("max_absolute_error", std::to_string(max_error));
  RecordProperty("max_relative_rms", std::to_string(max_relative_rms));
}
#endif

TEST_F(LlamaNvidiaFlashSparseMlaTestSuit, FlashSparseMlaKernelModel1CICITest) {
  RunMlaBenchmark(*this, ModelType::kMODEL1, kCICIRange);
}

TEST_F(LlamaNvidiaFlashSparseMlaTestSuit, DISABLED_FlashSparseMlaKernelV32FullTest) {
  RunMlaBenchmark(*this, ModelType::kV32, kFullRange);
}

TEST_F(LlamaNvidiaFlashSparseMlaTestSuit, DISABLED_FlashSparseMlaKernelModel1FullTest) {
  RunMlaBenchmark(*this, ModelType::kMODEL1, kFullRange);
}

TEST_F(LlamaNvidiaFlashSparseMlaTestSuit, DISABLED_FlashSparseMlaKernelV32FastTest) {
  RunMlaBenchmark(*this, ModelType::kV32, kFastRange);
}

TEST_F(LlamaNvidiaFlashSparseMlaTestSuit, DISABLED_FlashSparseMlaKernelModel1FastTest) {
  RunMlaBenchmark(*this, ModelType::kMODEL1, kFastRange);
}

}  // namespace test
}  // namespace nvidia
}  // namespace llm_kernels
