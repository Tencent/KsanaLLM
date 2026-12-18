/* Copyright 2026 Tencent Inc.  All rights reserved.

===============================================================================*/

#include "modules/attention/dsv41_mqa_test_helper.h"

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <fstream>
#include <thread>

namespace ksana_llm {
namespace {

using namespace dsv41_test;

constexpr int kCpSize = 2;
constexpr int kCpSpSize = 4;

#ifdef ENABLE_KUNLUN
using CommunicationIds = std::array<BKCLUniqueId, 2 + kCpSpSize>;
#else
using CommunicationIds = std::array<ncclUniqueId, 1>;
#endif

// Start fresh processes so neither backend inherits an initialized device runtime.
// Keep the parent alive: BKCL's UID bootstrap server lives here.
void RunParallelTestRanks(int world_size) {
  CommunicationIds ids;
  for (auto& id : ids) {
#ifdef ENABLE_KUNLUN
    id = GenerateBKCLUniqueID();
#else
    id = GenerateNCCLUniqueID();
#endif
  }
  char uid_path[] = "/tmp/ksana-dsv41-mqa-parallel-XXXXXX";
  const int fd = mkstemp(uid_path);
  ASSERT_GE(fd, 0);
  close(fd);
  struct BootstrapFile {
    std::string path;
    ~BootstrapFile() {
      std::error_code error;
      std::filesystem::remove(path, error);
    }
  } bootstrap{uid_path};
  {
    std::ofstream file(uid_path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(ids.data()), sizeof(ids));
    ASSERT_TRUE(file.good());
  }
  const auto* test = testing::UnitTest::GetInstance()->current_test_info();
  std::string filter = std::string("--gtest_filter=") + test->test_suite_name() + "." + test->name();
  std::array<char*, 3> args = {const_cast<char*>("module_dsv41_mqa_parallel_test"), filter.data(), nullptr};
  std::vector<std::string> base_env;
  for (char** entry = environ; *entry; ++entry) {
    const std::string value(*entry);
    const std::string key = value.substr(0, value.find('='));
    if (key != "KLLM_DSV41_TEST_CP_RANK" && key != "KLLM_DSV41_TEST_CP_UIDS" && key != "GTEST_TOTAL_SHARDS" &&
        key != "GTEST_SHARD_INDEX" && key != "GTEST_SHARD_STATUS_FILE" && key != "GTEST_OUTPUT") {
      base_env.push_back(value);
    }
  }
  std::vector<pid_t> children;
  for (int rank = 0; rank < world_size; ++rank) {
    auto child_env = base_env;
    child_env.push_back("KLLM_DSV41_TEST_CP_RANK=" + std::to_string(rank));
    child_env.push_back(std::string("KLLM_DSV41_TEST_CP_UIDS=") + uid_path);
    std::vector<char*> env;
    for (auto& value : child_env) env.push_back(value.data());
    env.push_back(nullptr);
    pid_t pid;
    const int result = posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, args.data(), env.data());
    EXPECT_EQ(result, 0) << "Unable to launch CP/SP rank " << rank;
    if (result != 0) break;
    children.push_back(pid);
  }
  // A missed collective must fail the test instead of hanging the suite.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  for (pid_t pid : children) {
    int status = 0;
    pid_t result;
    do {
      result = waitpid(pid, &status, WNOHANG);
      if (result == pid || (result < 0 && errno != EINTR)) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    } while (std::chrono::steady_clock::now() < deadline);
    if (result != pid && (result >= 0 || errno == EINTR)) {
      kill(pid, SIGKILL);
      do {
        result = waitpid(pid, &status, 0);
      } while (result < 0 && errno == EINTR);
      ADD_FAILURE() << "CP/SP rank timed out";
    }
    EXPECT_EQ(result, pid);
    if (result == pid) {
      EXPECT_TRUE(WIFEXITED(status)) << "CP/SP rank terminated with status " << status;
      if (WIFEXITED(status)) EXPECT_EQ(WEXITSTATUS(status), 0);
    }
  }
}

class Dsv41MqaParallelTest : public Dsv41MqaTestBase {
 protected:
  void SetUp() override {
    const char* rank_env = std::getenv("KLLM_DSV41_TEST_CP_RANK");
    if (!rank_env) {
      int devices = 0;
      GetDeviceCount(&devices);
      if (devices < WorldSize()) GTEST_SKIP() << "CP/SP test requires " << WorldSize() << " visible devices";
      RunParallelTestRanks(WorldSize());
      return;
    }
    const std::string rank_text(rank_env);
    ASSERT_EQ(rank_text.size(), 1u);
    ASSERT_GE(rank_text[0], '0');
    ASSERT_LT(rank_text[0], '0' + WorldSize());
    rank = rank_text[0] - '0';
    SetDevice(rank);
    const char* uid_path = std::getenv("KLLM_DSV41_TEST_CP_UIDS");
    ASSERT_NE(uid_path, nullptr);
    std::ifstream file(uid_path, std::ios::binary);
    ASSERT_TRUE(file.read(reinterpret_cast<char*>(ids.data()), sizeof(ids)));
  }

  virtual int WorldSize() const { return kCpSize; }

  bool IsWorker() const { return rank >= 0; }

  void InitParallelWithRatio(uint32_t ratio, size_t max_tokens = 32, bool context_parallel = true) {
    const size_t cp_size = context_parallel ? WorldSize() : 1;
    InitWithRatio(ratio, kCompressorStateType, cp_size, false, max_tokens, WorldSize());
    ASSERT_FALSE(HasFatalFailure());
#ifdef ENABLE_KUNLUN
    context->device->ext->InitBkclParam(
        ids[0], context_parallel ? std::vector<BKCLUniqueId>{ids[1]} : std::vector<BKCLUniqueId>{},
        context_parallel ? std::vector<BKCLUniqueId>(ids.begin() + 2, ids.begin() + 2 + cp_size)
                         : std::vector<BKCLUniqueId>{},
        context_parallel ? 1 : WorldSize(), cp_size);
#else
    context->device->ext->InitNcclParam(ids[0], /*attn_tp_size=*/1, cp_size);
#endif
    if (context_parallel) {
      cp = std::make_shared<CpCommunicator>(runtime_config, context);
      cp->Reserve(WorldSize(), max_tokens, model_config->head_num * model_config->size_per_head);
    }
  }

#ifdef ENABLE_KUNLUN
  void InitCpSpModel(uint32_t ratio) {
    ASSERT_EQ(WorldSize(), kCpSpSize);
    InitParallelWithRatio(ratio, 512);
    ASSERT_FALSE(HasFatalFailure());
    // Four decode heads per rank satisfy the fused SWA kernel's minimum head geometry.
    model_config->head_num = 4 * kCpSpSize;
    model_config->dsv4_attn_config.o_groups = kCpSpSize;
    cp->Reserve(kCpSpSize, runtime_config.max_step_token_num, model_config->head_num * model_config->size_per_head);
    model_config->mhc_config.hc_use_shift = true;
    runtime_config.enable_full_shared_expert = false;
    InitTestModel(ratio, false, true, 1, kCpSpSize, model_config->head_num, model_config->dsv4_attn_config.o_groups);
    ASSERT_FALSE(HasFatalFailure());
    // Packed projection fields exceed this synthetic model's 512-wide hidden rows.
    model->attn_buffers_.cp_full_workspace_buffer = model->GetBufferManager()->CreateBufferTensor(
        "cp_sp_test.projection", {runtime_config.max_step_token_num * 2048}, TYPE_BF16);
  }
#endif

#ifdef ENABLE_CUDA
  void CheckCpPrefillDecode(uint32_t ratio);
#endif
#ifdef ENABLE_KUNLUN
  void CheckCpQueryQuantization(uint32_t ratio);
  void CheckSpQueryQuantization(uint32_t ratio);
  void CheckCpSpDecode(uint32_t ratio);
  void CheckCpSpMixed(uint32_t ratio);
#endif
  std::shared_ptr<CpCommunicator> cp;
  int rank = -1;
  CommunicationIds ids;
};

#ifdef ENABLE_KUNLUN
class Dsv41MqaCpSpTest : public Dsv41MqaParallelTest {
 protected:
  int WorldSize() const override { return kCpSpSize; }
};

// Projection ownership is checked directly with synthetic four-rank metadata.
class Dsv41MqaProjectionTest : public Dsv41MqaTestBase {};
#endif

TEST(Dsv41IndexerScratchTest, AllocatesDedicatedQForLocalAndCpProfiles) {
  int device_count = 0;
  GetDeviceCount(&device_count);
  if (device_count <= 0) GTEST_SKIP() << "Dedicated Q allocation needs a visible device";
  SetDevice(0);
  DeepSeekV41Config base;
  base.hidden_units = 5120;
  base.size_per_head = 128;
  base.weight_data_type = TYPE_BF16;
  base.dsv4_attn = &base.dsv4_attn_config;
  base.dsv4_attn_config.q_lora_rank = 128;
  base.dsa_config.index_n_heads = 32;
  base.dsa_config.index_head_dim = 128;
  base.dsa_config.index_topk = 512;
  AttentionCreationConfig attention{};
  attention.layer_info.base_cfg = &base;
  attention.layer_info.dsa = &base.dsa_config;
  attention.layer_info.tensor_para_size = kCpSpSize;
  attention.layer_info.head_num_per_tp = 8;
  RuntimeConfig runtime{};
  runtime.max_step_token_num = 17;
  runtime.max_batch_size = 2;
  runtime.inter_data_type = TYPE_BF16;
  for (size_t cp_size : {size_t{1}, size_t{kCpSize}}) {
    SCOPED_TRACE(cp_size);
    attention.layer_info.cp_size = cp_size;
    BufferManager manager;
    manager.SetRank(0);
    Dsv41AttnBuffer buffers{};
    ASSERT_TRUE(Dsv41Mqa::CreateBuffers(&manager, attention, runtime, buffers).OK());
    ASSERT_NE(buffers.q_indexer_buffer, nullptr);
    const Tensor& q = buffers.q_indexer_buffer->PeekTensor();
    const size_t rows = cp_size == 1 ? runtime.max_step_token_num : buffers.topk_indices_buffer->PeekTensor().shape[0];
    ASSERT_GE(rows, runtime.max_step_token_num);
    // The indexer's Q scratch is sized by the step budget on every backend: under PCP the indexer runs on
    // this rank's own rows (cp_local_tokens), but the late-layer tail replay runs it without CP over up to
    // total_tail_tokens rows, and max_step_token_num bounds both.
    const size_t q_rows = runtime.max_step_token_num;
    EXPECT_EQ(q.dtype, TYPE_BF16);
    EXPECT_EQ(q.GetElementNumber(), q_rows * base.dsa_config.index_n_heads * base.dsa_config.index_head_dim);
    ASSERT_NE(q.GetPtr<void>(false), nullptr);
    EXPECT_NE(q.GetPtr<void>(false), buffers.kv_compressed_output_buffer->PeekTensor().GetPtr<void>(false));
    if (cp_size > 1) {
      EXPECT_NE(q.GetPtr<void>(false), buffers.cp_full_x_buffer->PeekTensor().GetPtr<void>(false));
    }
  }
#ifdef ENABLE_KUNLUN
  attention.layer_info.cp_size = 1;
  runtime.max_step_token_num = 512;
  runtime.max_seq_len = 8192;
  for (size_t world : {size_t{4}, size_t{8}}) {
    SCOPED_TRACE(world);
    runtime.parallel_basic_config.tensor_parallel_size = world;
    runtime.max_batch_size = world;
    BufferManager manager;
    manager.SetRank(0);
    Dsv41AttnBuffer buffers{};
    ASSERT_TRUE(Dsv41Mqa::CreateBuffers(&manager, attention, runtime, buffers).OK());
    // One prefill row precedes a decode bucket that fills the remaining step budget.
    const size_t first = 1;
    const size_t decode_rows = runtime.max_step_token_num - first;
    const size_t gather_rows = (decode_rows + world - 1) / world * world;
    const Tensor& topk = buffers.topk_indices_buffer->PeekTensor();
    EXPECT_LE(first + gather_rows, topk.shape[0]);
  }
#endif
}

#ifdef ENABLE_CUDA
TEST(Dsv41MqaSwaCapacityTest, PcpScratchReservesAlignedDraftWidth) {
  int device_count = 0;
  GetDeviceCount(&device_count);
  if (device_count <= 0) GTEST_SKIP() << "PCP scratch allocation needs a visible device";
  SetDevice(0);

  DeepSeekV41Config base;
  base.hidden_units = 512;
  base.size_per_head = 512;
  base.weight_data_type = TYPE_BF16;
  base.dsv4_attn = &base.dsv4_attn_config;
  base.dsv4_attn_config.q_lora_rank = 128;
  base.dsa_config.index_n_heads = 32;
  base.dsa_config.index_head_dim = 128;
  base.dsa_config.index_topk = 512;
  AttentionCreationConfig attention{};
  attention.layer_info.base_cfg = &base;
  attention.layer_info.dsa = &base.dsa_config;
  attention.layer_info.cp_size = kCpSize;
  attention.layer_info.head_num_per_tp = 8;
  RuntimeConfig runtime{};
  runtime.max_step_token_num = 16;
  runtime.max_batch_size = 1;
  runtime.inter_data_type = TYPE_BF16;

  for (const auto [draft, width] :
       {std::array<size_t, 2>{0, 128}, {1, 192}, {5, 192}, {63, 192}, {64, 192}, {65, 256}, {129, 320}}) {
    SCOPED_TRACE(draft);
    base.dspark = draft == 0 ? nullptr : &base.dspark_config;
    base.dspark_config.dspark_block_size = draft;
    BufferManager manager;
    manager.SetRank(0);
    Dsv41AttnBuffer buffers{};
    ASSERT_TRUE(Dsv41Mqa::CreateBuffers(&manager, attention, runtime, buffers).OK());
    const size_t rows = buffers.cp_local_rotary_pos_buffer->PeekTensor().GetElementNumber();
    ASSERT_GT(rows, 0u);
    const Tensor& indices = buffers.cp_local_swa_block_indices_buffer->PeekTensor();
    EXPECT_EQ(indices.dtype, TYPE_INT32);
    EXPECT_EQ(indices.GetElementNumber(), rows * width);
  }
}
#endif

#ifdef ENABLE_KUNLUN
TEST_F(Dsv41MqaParallelTest, ForwardCpC1WithSharedQueryQuantization) { CheckCpQueryQuantization(1); }
TEST_F(Dsv41MqaParallelTest, ForwardCpC2WithSharedQueryQuantization) { CheckCpQueryQuantization(2); }

TEST_F(Dsv41MqaParallelTest, ForwardSpTp2C1WithSharedQueryQuantization) { CheckSpQueryQuantization(1); }
TEST_F(Dsv41MqaParallelTest, ForwardSpTp2C2WithSharedQueryQuantization) { CheckSpQueryQuantization(2); }
TEST_F(Dsv41MqaCpSpTest, ForwardSpTp4C1WithSharedQueryQuantization) { CheckSpQueryQuantization(1); }
TEST_F(Dsv41MqaCpSpTest, ForwardSpTp4C2WithSharedQueryQuantization) { CheckSpQueryQuantization(2); }

TEST_F(Dsv41MqaProjectionTest, Cp4IndexerQueryProjectionUsesScoringOwnership) {
  for (uint32_t ratio : {1u, 2u}) {
    for (bool quantized : {false, true}) {
      InitWithRatio(ratio);
      auto weight = std::make_shared<Dsv41MqaTestWeight>(runtime_config, context);
      weight->Init(ratio, false, quantized);
      auto model = std::make_shared<Dsv41MqaTestModel>(runtime_config, context, weight, block_cache_layout_);
      auto& indexer = *model->mqa_->sparse_mla_indexer_;
      auto& ctx = *model->forwarding_context_;
      constexpr size_t q_width = 128;
      constexpr size_t out_width = 32 * 128;
      auto& stream = context->device->GetPrimaryComputeStream();
      for (size_t prefill : {0u, 3u}) {
        for (size_t decode : {1u, 2u, 5u, 6u, 9u}) {
          const size_t rows = prefill + decode;
          Tensor raw(LOCATION_DEVICE, TYPE_BF16, {rows, q_width});
          std::vector<c10::BFloat16> values(rows * q_width);
          for (size_t t = 0; t < rows; ++t)
            for (size_t d = 0; d < q_width; ++d)
              values[t * q_width + d] =
                  c10::BFloat16(static_cast<float>(1u << t) * (static_cast<int>((t * 7 + d) % 19) - 9) / 64.f);
          Memcpy(raw.GetPtr<void>(), values.data(), raw.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
          Tensor qr = raw, scales;
          if (quantized) {
            ASSERT_TRUE(model->mqa_->wq_b_proj_->QuantizeInput(raw, qr, scales).OK());
          }
          Tensor expected(LOCATION_DEVICE, TYPE_BF16, {rows, out_width});
          ASSERT_TRUE(indexer.wq_b_->Forward(qr, expected).OK());
          StreamSynchronize(stream);
          std::vector<c10::BFloat16> reference(rows * out_width);
          Memcpy(reference.data(), expected.GetPtr<void>(), expected.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
          for (int scoring_rank = 0; scoring_rank < kCpSpSize; ++scoring_rank) {
            for (bool shard_enabled : {false, true}) {
              for (bool context_dsa : {false, true}) {
                SCOPED_TRACE(testing::Message()
                             << ratio << ":quant=" << quantized << ":pref=" << prefill << ":decode=" << decode
                             << ":rank=" << scoring_rank << ":shard=" << shard_enabled << ":dsa=" << context_dsa);
                auto& meta = static_cast<DeepSeekV41SharedAttentionMeta&>(ctx.GetModelInput()->GetSharedAttentionMeta())
                                 .shared_indexer.decode;
                meta = Dsv4IndexerBatchMeta{};
                meta.type = Dsv4IndexerBatchMeta::Type::kDecode;
                meta.token_num = decode;
                auto& shard = meta.ratio_metas[ratio - 1].shard;
                shard.enabled = shard_enabled;
                shard.padded_rows = DivRoundUp(decode, size_t{kCpSpSize});
                shard.token_begin = std::min(decode, scoring_rank * shard.padded_rows);
                shard.token_num = std::min(shard.padded_rows, decode - shard.token_begin);
                const size_t begin = shard_enabled ? shard.token_begin : 0;
                const size_t count = shard_enabled ? shard.token_num : decode;
                Tensor actual(LOCATION_DEVICE, TYPE_BF16, {rows, out_width});
                std::vector<c10::BFloat16> sentinel(rows * out_width, c10::BFloat16(-123.f));
                Memcpy(actual.GetPtr<void>(), sentinel.data(), actual.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
                ASSERT_TRUE(indexer.ProjectScoringQueries(qr, actual, prefill, decode, context_dsa, ctx).OK());
                StreamSynchronize(stream);
                std::vector<c10::BFloat16> result(rows * out_width);
                Memcpy(result.data(), actual.GetPtr<void>(), actual.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
                for (size_t t = 0; t < rows; ++t) {
                  const bool written =
                      (context_dsa && t < prefill) || (t >= prefill + begin && t < prefill + begin + count);
                  for (size_t d = 0; d < out_width; ++d) {
                    const size_t i = t * out_width + d;
                    ASSERT_EQ(result[i], written ? reference[i] : sentinel[i]) << "token=" << t;
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

TEST_F(Dsv41MqaCpSpTest, PcpSpMixedRowDomainRoundTrip) {
  if (!IsWorker()) return;
  InitParallelWithRatio(1);
  ASSERT_FALSE(HasFatalFailure());
  model_config->mhc_config.hc_use_shift = true;
  runtime_config.enable_full_shared_expert = false;
  SpCommunicator sp(runtime_config, model_config->mhc_config, context, 1, true, true);
  ASSERT_TRUE(sp.Reserve(32, 32, 32).OK());
  CpCommunicator cp(runtime_config, context);
  cp.Reserve(kCpSpSize, 32, 32);
  auto& stream = context->device->GetPrimaryComputeStream();
  CopyLayer copy;
  ASSERT_TRUE(copy.Init({}, runtime_config, context, rank).OK());
  for (size_t rows : {1u, 3u, 5u, 17u, 32u, 3u}) {
    SCOPED_TRACE(testing::Message() << "rows=" << rows << " rank=" << rank);
    SpCommunicator::StepScope step(&sp);
    ASSERT_TRUE(sp.Active(rows));
    constexpr size_t width = 16;
    Tensor full(LOCATION_DEVICE, TYPE_BF16, {32, width});
    Tensor restored(LOCATION_DEVICE, TYPE_BF16, {32, width});
    std::vector<c10::BFloat16> values(32 * width);
    for (size_t i = 0; i < values.size(); ++i) values[i] = c10::BFloat16((i % 128) * 0.125f);
    MemcpyAsync(full.GetPtr<void>(), values.data(), full.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
    // XRE DMA and kernels do not share a FIFO. Complete host staging before
    // launching kernels; the production model receives kernel-produced hidden.
    StreamSynchronize(stream);
    full.shape[0] = restored.shape[0] = rows;
    Tensor local = sp.OutputBuffer(width);
    ASSERT_TRUE(sp.ScatterToLocal(full, local).OK());
    ASSERT_TRUE(sp.AllGather(local, restored).OK());
    const size_t prefill = rows > 2 ? rows - 2 : rows;
    const size_t decode = rows - prefill;
    const size_t chunk = DivRoundUp(prefill, size_t{2 * kCpSpSize});
    std::array<std::vector<int32_t>, kCpSpSize> positions;
    size_t max_local = 0;
    for (size_t r = 0; r < kCpSpSize; ++r) {
      for (size_t c : {r, 2 * kCpSpSize - 1 - r}) {
        for (size_t t = c * chunk; t < std::min((c + 1) * chunk, prefill); ++t) positions[r].push_back(t);
      }
      max_local = std::max(max_local, positions[r].size());
    }
    std::vector<int32_t> reverse(prefill);
    for (size_t r = 0; r < kCpSpSize; ++r) {
      for (size_t i = 0; i < positions[r].size(); ++i) reverse[positions[r][i]] = r * max_local + i;
    }
    Tensor indices(LOCATION_DEVICE, TYPE_INT32, {positions[rank].size()});
    Tensor reverse_dev(LOCATION_DEVICE, TYPE_INT32, {prefill});
    if (!positions[rank].empty()) {
      MemcpyAsync(indices.GetPtr<void>(), positions[rank].data(), indices.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE,
                  stream);
    }
    MemcpyAsync(reverse_dev.GetPtr<void>(), reverse.data(), reverse_dev.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE, stream);
    StreamSynchronize(stream);
    Tensor cp_local(LOCATION_DEVICE, TYPE_BF16, {positions[rank].size(), width});
    ASSERT_TRUE(cp.ScatterToLocal(restored, cp_local, indices).OK());
    Tensor cp_full(LOCATION_DEVICE, TYPE_BF16, {32, width});
    ASSERT_TRUE(cp.AllGatherKv(cp_local, cp_full, reverse_dev, max_local).OK());
    if (decode) {
      // Match the decoder's kernel copy, not XRE DMA: ScatterToLocal must not
      // overtake the decode-tail write on a separate DMA queue.
      Tensor src = restored.GetView({decode, width}, prefill * width);
      Tensor dst = cp_full.GetView({decode, width}, prefill * width);
      ASSERT_TRUE(copy.Forward(&src, &dst).OK());
    }
    cp_full.shape[0] = rows;
    // Attention output was already reduced. Do not use ReduceScatter here.
    ASSERT_TRUE(sp.ScatterToLocal(cp_full, local).OK());
    ASSERT_TRUE(sp.AllGather(local, restored).OK());
    std::vector<c10::BFloat16> actual(rows * width);
    MemcpyAsync(actual.data(), restored.GetPtr<void>(), actual.size() * sizeof(c10::BFloat16), MEMCPY_DEVICE_TO_HOST,
                stream);
    StreamSynchronize(stream);
    EXPECT_TRUE(std::equal(actual.begin(), actual.end(), values.begin()));

    // Only the FFN partial sums enter SP's reduction, exactly once.
    for (size_t i = 0; i < values.size(); ++i) values[i] = c10::BFloat16((rank + 1) * 0.125f);
    MemcpyAsync(full.GetPtr<void>(), values.data(), values.size() * sizeof(c10::BFloat16), MEMCPY_HOST_TO_DEVICE,
                stream);
    StreamSynchronize(stream);
    ASSERT_TRUE(sp.ReduceScatter(full, local).OK());
    ASSERT_TRUE(sp.AllGather(local, restored).OK());
    MemcpyAsync(actual.data(), restored.GetPtr<void>(), actual.size() * sizeof(c10::BFloat16), MEMCPY_DEVICE_TO_HOST,
                stream);
    StreamSynchronize(stream);
    constexpr float expected_sum = 0.125f * kCpSpSize * (kCpSpSize + 1) / 2;
    for (auto value : actual) EXPECT_EQ(static_cast<float>(value), expected_sum);
  }
}

TEST_F(Dsv41MqaCpSpTest, Cp4SpMixedC1MatchesOriginalPcp) { CheckCpSpMixed(1); }
TEST_F(Dsv41MqaCpSpTest, Cp4SpMixedC2MatchesOriginalPcp) { CheckCpSpMixed(2); }

void Dsv41MqaParallelTest::CheckCpSpMixed(uint32_t ratio) {
  if (!IsWorker()) return;
  InitCpSpModel(ratio);
  ASSERT_FALSE(HasFatalFailure());
  SpCommunicator sp(runtime_config, model_config->mhc_config, context, 1, true, true);
  ASSERT_TRUE(sp.Reserve(512, 4096, 4096).OK());
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  std::array<std::vector<int>, 3> prefixes{std::vector<int>(64, 42), std::vector<int>(128, 43),
                                           std::vector<int>(192, 44)};
  std::vector<ForwardRequest> requests;
  for (auto& prefix : prefixes) {
    requests.push_back(MakeRequest(prefix, tasks, slice));
    slots->Alloc(requests.back().req_id);
  }
  auto compare = [&](const std::vector<ForwardRequest>& batch) {
    std::vector<float> expected, actual;
    std::vector<uint8_t> state;
    void* state_ptr = nullptr;
    if (ratio == 2) {
      // Multi-token C2 updates its ring. Replaying the same cached request
      // without restoring it is not an equivalent input for the candidate.
      auto& input = *model->forwarding_context_->GetModelInput();
      input.ParseFromRequests(batch);
      StreamSynchronize(context->device->GetH2DStream());
      const auto& shared = static_cast<const DeepSeekV41SharedAttentionMeta&>(input.GetSharedAttentionMeta());
      const auto& meta = shared.shared_compressor_v41.batch;
      state_ptr = meta.layer_state_ptr_tensor.GetPtr<void*>()[0];
      state.resize(meta.state_blocks * meta.ring_size * 2 * 512 * GetTypeSize(kCompressorStateType));
      Memcpy(state.data(), state_ptr, state.size(), MEMCPY_DEVICE_TO_HOST);
    }
    ASSERT_TRUE(model->Run(batch, expected, cp, true).OK());
    if (ratio == 2) Memcpy(state_ptr, state.data(), state.size(), MEMCPY_HOST_TO_DEVICE);
    ASSERT_TRUE(model->Run(batch, actual, cp, true, nullptr, &sp, Dsv41MqaTestModel::ParallelMode::kCpSp).OK());
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_NEAR(actual[i], expected[i], std::max(0.015625f, std::abs(expected[i]) * 0.015625f)) << i;
    }
  };
  // Fresh prefill spans followed by cached mixed q1/q2/q5/q6 and shrinking
  // batches. Retain global host input for SP; only the reference scatters it.
  compare(requests);
  for (const auto& widths : std::vector<std::vector<size_t>>{{1, 1, 2}, {2, 5, 6}, {5, 2, 1}, {6, 1, 5}, {1, 0, 0}}) {
    SCOPED_TRACE(testing::Message() << "ratio=" << ratio << " rank=" << rank << "pref_q=" << widths[0]);
    std::vector<ForwardRequest> batch;
    for (size_t i = 0; i < widths.size(); ++i) {
      if (!widths[i]) continue;
      requests[i].kv_cached_token_num = requests[i].forwarding_tokens->size();
      requests[i].forwarding_tokens->insert(requests[i].forwarding_tokens->end(), widths[i], 99 + i);
      requests[i].force_flash_attention = i == 0;
      requests[i].force_paged_attention = i != 0;
      batch.push_back(requests[i]);
    }
    compare(batch);
  }
  for (const auto& request : requests) slots->Free(request.req_id);
}

TEST_F(Dsv41MqaCpSpTest, Cp4SpDecodeC1MatchesHeadAllReduce) { CheckCpSpDecode(1); }
TEST_F(Dsv41MqaCpSpTest, Cp4SpDecodeC2MatchesHeadAllReduce) { CheckCpSpDecode(2); }

void Dsv41MqaParallelTest::CheckCpSpDecode(uint32_t ratio) {
  if (!IsWorker()) return;
  InitCpSpModel(ratio);
  ASSERT_FALSE(HasFatalFailure());
  SpCommunicator sp(runtime_config, model_config->mhc_config, context, 1, true, true);
  ASSERT_TRUE(sp.Reserve(512, 2048, 2048).OK());
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  std::array<std::vector<int>, 3> prefixes{std::vector<int>(64, 42), std::vector<int>(128, 43),
                                           std::vector<int>(192, 44)};
  std::vector<ForwardRequest> requests;
  for (auto& prefix : prefixes) {
    requests.push_back(MakeRequest(prefix, tasks, slice));
    slots->Alloc(requests.back().req_id);
  }
  std::vector<float> warm;
  ASSERT_TRUE(model->Run(requests, warm, cp, true).OK());
  // Cached prefixes use real compressor/SWA state. Include q1, q2, q5, q6,
  // uneven token fragments, empty SP ranks and shrinking batches.
  for (const auto& widths : std::vector<std::vector<size_t>>{{1}, {1, 2, 6}, {6, 5, 2}, {1}}) {
    SCOPED_TRACE(testing::Message() << "ratio=" << ratio << " rank=" << rank << "requests=" << widths.size());
    std::vector<ForwardRequest> decode;
    size_t rows = 0;
    for (size_t i = 0; i < widths.size(); ++i) {
      requests[i].kv_cached_token_num = requests[i].forwarding_tokens->size();
      requests[i].forwarding_tokens->insert(requests[i].forwarding_tokens->end(), widths[i], 99 + i);
      requests[i].force_paged_attention = true;
      decode.push_back(requests[i]);
      rows += widths[i];
    }
    auto verify_paged = [&](ModelInput& input) {
      EXPECT_EQ(input.dp_context_tokens, 0u);
      EXPECT_EQ(input.dp_decode_tokens, rows);
      EXPECT_TRUE(input.GetFlashMeta().dp_reqs.empty());
    };
    std::vector<float> expected, actual;
    ASSERT_TRUE(model->Run(decode, expected, cp, false, verify_paged).OK());
    // The reference is already CP-head reduced; the SP candidate must reduce
    // head partials once, not compare the raw per-head projection directly.
    ASSERT_TRUE(
        model->Run(decode, actual, cp, false, verify_paged, &sp, Dsv41MqaTestModel::ParallelMode::kSpReduce).OK());
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
      EXPECT_NEAR(actual[i], expected[i], std::max(0.015625f, std::abs(expected[i]) * 0.015625f))
          << "element " << i << " (at most two BF16 ULPs; reject double reduction)";
    }
  }
  for (const auto& request : requests) slots->Free(request.req_id);
}

void Dsv41MqaParallelTest::CheckSpQueryQuantization(uint32_t ratio) {
  if (!IsWorker()) return;
  InitParallelWithRatio(ratio, 32, /*context_parallel=*/false);
  ASSERT_FALSE(HasFatalFailure());
  // Keep four local heads per TP rank for the fused SWA RoPE kernel.
  model_config->head_num = static_cast<size_t>(4 * WorldSize());
  model_config->dsv4_attn_config.o_groups = static_cast<size_t>(WorldSize());
  model_config->mhc_config.hc_use_shift = true;
  runtime_config.enable_full_shared_expert = false;
  SpCommunicator sp(runtime_config, model_config->mhc_config, context, /*min_tokens=*/1);
  // The tiny fixture's packed projections are wider than its 512-wide hidden state.
  ASSERT_TRUE(sp.Reserve(runtime_config.max_step_token_num, 2048, 2048).OK());
  InitTestModel(ratio, /*zero_query=*/false, /*int8_queries=*/true, WorldSize());
  ASSERT_FALSE(HasFatalFailure());
  auto independent_main_query =
      std::make_unique<Linear>("model.layers.0.self_attn.wq_b.weight", model->query_creation_, DEFAULT_LINEAR_BACKEND);
  auto independent_index_query = std::make_shared<Linear>("model.layers.0.self_attn.indexer.wq_b.weight",
                                                          model->query_creation_, DEFAULT_LINEAR_BACKEND);
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  std::vector<int> tokens{233, 1681, 321, 42, 17};
  auto request = MakeRequest(tokens, tasks, slice);
  slots->Alloc(request.req_id);
  auto compare = [&] {
    std::vector<float> expected, actual;
    // Replay the same rows in one model: BF16 gather followed by independent quantization,
    // then local quantization followed by INT8/scale gather and both pre-quantized GEMMs.
    model->mqa_->reuse_q_quant_ = false;
    std::swap(model->mqa_->wq_b_proj_, independent_main_query);
    std::swap(model->mqa_->sparse_mla_indexer_->wq_b_, independent_index_query);
    const Status reference_status = model->Run({request}, expected, nullptr, false, nullptr, &sp);
    std::swap(model->mqa_->sparse_mla_indexer_->wq_b_, independent_index_query);
    std::swap(model->mqa_->wq_b_proj_, independent_main_query);
    model->mqa_->reuse_q_quant_ = true;
    ASSERT_TRUE(reference_status.OK());
    ASSERT_TRUE(model->Run({request}, actual, nullptr, false, nullptr, &sp).OK());
    EXPECT_EQ(actual, expected) << "rank " << rank;
  };
  for (size_t rows : {size_t{1}, size_t{3}, size_t{5}, size_t{32}, size_t{3}}) {
    SCOPED_TRACE(rows);
    request.forwarding_tokens->resize(rows, 42);
    compare();
  }
  request.kv_cached_token_num = request.forwarding_tokens->size();
  request.forwarding_tokens->push_back(99);
  compare();
  slots->Free(request.req_id);
}

void Dsv41MqaParallelTest::CheckCpQueryQuantization(uint32_t ratio) {
  if (!IsWorker()) return;
  SCOPED_TRACE(ratio);
  InitParallelWithRatio(ratio);
  ASSERT_FALSE(HasFatalFailure());
  InitTestModel(ratio, /*zero_query=*/false, /*int8_queries=*/true);
  ASSERT_FALSE(HasFatalFailure());
  auto independent_main_query =
      std::make_unique<Linear>("model.layers.0.self_attn.wq_b.weight", model->query_creation_, DEFAULT_LINEAR_BACKEND);
  auto independent_index_query = std::make_shared<Linear>("model.layers.0.self_attn.indexer.wq_b.weight",
                                                          model->query_creation_, DEFAULT_LINEAR_BACKEND);
  auto independent_decode_query = std::make_unique<Linear>("model.layers.0.self_attn.wq_b.decode_tp.weight",
                                                           model->query_creation_, DEFAULT_LINEAR_BACKEND);
  ASSERT_EQ(weight->GetModelWeights("model.layers.0.self_attn.wq_b.decode_tp.weight").dtype, TYPE_INT8);
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  std::vector<int> tokens{233, 1681, 321, 42, 17};
  auto request = MakeRequest(tokens, tasks, slice);
  std::vector<int> fresh_tokens{233, 1681, 321};
  auto fresh = MakeRequest(fresh_tokens, tasks, slice);
  for (const auto* req : {&request, &fresh}) {
    slots->Alloc(req->req_id);
  }
  auto compare = [&](const std::vector<ForwardRequest>& requests, bool cp_active) {
    std::vector<float> expected, actual;
    // Compare both projection modes in the same model and replay the same input positions.
    model->mqa_->reuse_q_quant_ = false;
    std::swap(model->mqa_->wq_b_proj_, independent_main_query);
    std::swap(model->mqa_->decode_wq_b_proj_, independent_decode_query);
    std::swap(model->mqa_->sparse_mla_indexer_->wq_b_, independent_index_query);
    const Status reference_status = model->Run(requests, expected, cp, cp_active);
    std::swap(model->mqa_->sparse_mla_indexer_->wq_b_, independent_index_query);
    std::swap(model->mqa_->decode_wq_b_proj_, independent_decode_query);
    std::swap(model->mqa_->wq_b_proj_, independent_main_query);
    model->mqa_->reuse_q_quant_ = true;
    ASSERT_TRUE(reference_status.OK());
    ASSERT_TRUE(model->Run(requests, actual, cp, cp_active).OK());
    EXPECT_EQ(actual, expected) << "rank " << rank;
    if (cp_active) {
      std::vector<float> scratch_output;
      ASSERT_TRUE(
          model->Run(requests, scratch_output, cp, true, nullptr, nullptr, Dsv41MqaTestModel::ParallelMode::kCpScratch)
              .OK());
      EXPECT_EQ(scratch_output, actual) << "independent CP input/wide output scratch on rank " << rank;
    }
  };
  // Uneven CP prefill, then decode with CP configured but inactive.
  compare({request}, true);
  request.kv_cached_token_num = tokens.size();
  request.forwarding_tokens->push_back(99);
  compare({request}, false);
  // Full gathered prefill plus this rank's local decode rows must share matching scales.
  request.kv_cached_token_num = request.forwarding_tokens->size();
  request.forwarding_tokens->push_back(100);
  compare({fresh, request}, true);
  for (const auto* req : {&request, &fresh}) {
    slots->Free(req->req_id);
  }
}

#endif
#ifdef ENABLE_CUDA
TEST_F(Dsv41MqaParallelTest, ForwardCpC1MatchesNonCpPrefill) { CheckCpPrefillDecode(1); }
TEST_F(Dsv41MqaParallelTest, ForwardCpC2MatchesNonCpPrefill) { CheckCpPrefillDecode(2); }

void Dsv41MqaParallelTest::CheckCpPrefillDecode(uint32_t ratio) {
  if (!IsWorker()) return;
  SCOPED_TRACE("rank " + std::to_string(rank) + " ratio " + std::to_string(ratio));
  InitParallelWithRatio(ratio);
  ASSERT_FALSE(HasFatalFailure());
  InitTestModel(ratio, /*zero_query=*/false, /*int8_queries=*/false, /*tp_size=*/1, /*decode_tp=*/kCpSize);
  ASSERT_FALSE(HasFatalFailure());

  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  std::vector<int> tokens{233, 1681, 321, 42, 17, 99, 100, 101, 102};
  std::vector<int> short_tokens{233, 1681};
  auto reference = MakeRequest(tokens, tasks, slice);
  auto request = MakeRequest(tokens, tasks, slice);
  auto short_reference = MakeRequest(short_tokens, tasks, slice);
  auto short_request = MakeRequest(short_tokens, tasks, slice);
  for (auto id : {reference.req_id, request.req_id, short_reference.req_id, short_request.req_id}) slots->Alloc(id);

  // Full-head non-CP prefill uses separate KV/SWA blocks and compressor slots, so CP cache writes
  // cannot repair the reference. Nonzero Q exercises local Q normalization, RoPE and indexer scoring.
  std::vector<float> expected, short_expected, actual;
  ASSERT_TRUE(model->Run({reference}, expected, cp, /*cp_collective_active=*/false).OK());
  ASSERT_EQ(expected.size(), tokens.size() * 512);
  ASSERT_TRUE(model->Run({short_reference}, short_expected, cp, /*cp_collective_active=*/false).OK());
  ASSERT_EQ(short_expected.size(), short_tokens.size() * 512);
  auto check_output = [&](const std::vector<float>& output, const std::vector<int>& positions,
                          const std::vector<float>& full_output) {
    ASSERT_EQ(output.size(), positions.size() * 512);
    for (size_t row = 0; row < positions.size(); ++row) {
      ASSERT_GE(positions[row], 0);
      ASSERT_LT(static_cast<size_t>(positions[row]), full_output.size() / 512);
      for (size_t d = 0; d < 512; ++d) {
        const float ref = full_output[positions[row] * 512 + d];
        EXPECT_NEAR(output[row * 512 + d], ref, 0.03f + 0.03f * std::fabs(ref))
            << "position " << positions[row] << " channel " << d;
      }
    }
  };

  // Seven tokens produce uneven zigzag shards; C2 also leaves position 6 unpaired for decode.
  request.forwarding_tokens->resize(7);
  ASSERT_TRUE(model->Run({request}, actual, cp, /*cp_collective_active=*/true).OK());
  const auto& flash = model->forwarding_context_->GetModelInput()->GetFlashMeta();
  EXPECT_EQ(testing_utils::HostValues<int>(flash.local_abs_positions_host),
            rank == 0 ? std::vector<int>({0, 1, 6}) : std::vector<int>({2, 3, 4, 5}));
  check_output(actual, testing_utils::HostValues<int>(flash.local_abs_positions_host), expected);

  request.kv_cached_token_num = request.forwarding_tokens->size();
  request.forwarding_tokens->push_back(tokens[7]);
  ASSERT_TRUE(model->Run({request}, actual, cp, /*cp_collective_active=*/false).OK());
  check_output(actual, {7}, expected);

  // Re-enter CP after decode: rank 1 has no prefill rows, but still gathers replicated KV and
  // compressor state and contributes its decode-head shard after the local prefill rows.
  short_request.forwarding_tokens->resize(1);
  request.kv_cached_token_num = request.forwarding_tokens->size();
  request.forwarding_tokens->push_back(tokens[8]);
  ASSERT_TRUE(model->Run({short_request, request}, actual, cp, /*cp_collective_active=*/true).OK());
  const auto& mixed_input = *model->forwarding_context_->GetModelInput();
  const size_t local_prefill = mixed_input.GetFlashMeta().local_abs_positions.shape[0];
  EXPECT_EQ(local_prefill, rank == 0 ? 1u : 0u);
  EXPECT_EQ(mixed_input.dp_decode_tokens, 1u);
  ASSERT_EQ(actual.size(), (local_prefill + 1) * 512);
  check_output(std::vector<float>(actual.begin(), actual.begin() + local_prefill * 512),
               testing_utils::HostValues<int>(mixed_input.GetFlashMeta().local_abs_positions_host), short_expected);
  check_output(std::vector<float>(actual.begin() + local_prefill * 512, actual.end()), {8}, expected);

  // The previously empty prefill rank must have written position 0 and, for C2, its unpaired state.
  short_request.kv_cached_token_num = 1;
  short_request.forwarding_tokens->push_back(short_tokens[1]);
  ASSERT_TRUE(model->Run({short_request}, actual, cp, /*cp_collective_active=*/false).OK());
  check_output(actual, {1}, short_expected);
  for (auto id : {reference.req_id, request.req_id, short_reference.req_id, short_request.req_id}) slots->Free(id);
}
#endif

TEST_F(Dsv41MqaParallelTest, ForwardCpSwaMatchesCpuReference) {
  if (!IsWorker()) return;
  InitParallelWithRatio(0);
  ASSERT_FALSE(HasFatalFailure());
  InitTestModel(0, /*zero_query=*/true, /*int8_queries=*/false, /*tp_size=*/1, /*decode_tp=*/kCpSize);
  ASSERT_FALSE(HasFatalFailure());
  // Q=0 and sink=0: each causal value and the sink have equal probability.
  // wo_a only selects non-RoPE channels, so their CPU reference is the normalized
  // KV sum divided by (position + 2), including the sink's zero value.
  auto check_output = [&](const std::vector<float>& output, const std::vector<int>& positions) {
    ASSERT_EQ(output.size(), positions.size() * 512);
    for (size_t row = 0; row < positions.size(); ++row) {
      const int position = positions[row];
      std::vector<float> expected(64, 0.0f);
      for (int p = 0; p <= position; ++p) {
        float squares = 0.0f;
        for (size_t d = 0; d < 512; ++d) {
          const float x = static_cast<float>(HiddenValue(p, d));
          squares += x * x;
        }
        const float inv_rms = 1.0f / std::sqrt(squares / 512 + model_config->layernorm_eps);
        for (size_t d = 0; d < expected.size(); ++d)
          expected[d] += static_cast<float>(HiddenValue(p, d)) * inv_rms / (position + 2);
      }
      for (size_t d = 0; d < 512; ++d)
        EXPECT_NEAR(output[row * 512 + d], expected[d % 64], 0.03f + 0.05f * std::fabs(expected[d % 64]))
            << "rank " << rank << " position " << position << " channel " << d;
    }
  };
  std::vector<int> tokens = {233, 1681, 321, 42, 17};
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  auto request = MakeRequest(tokens, tasks, slice);
  slots->Alloc(request.req_id);
  std::vector<float> output;
  // Five tokens give unequal zigzag shard sizes and exercise gather padding.
  ASSERT_TRUE(model->Run({request}, output, cp, /*cp_collective_active=*/true).OK());
  // tp == cp == 2 with attn_tp == 1 and a single attention-DP group: on CUDA the step above ran the
  // P0-1a in-place bypass instead of the reduce-buffer + D2D round trip. Checked after the first Run
  // because the decision also requires a non-empty step, and every step below keeps that shape.
  // Kunlun deliberately keeps its BKCL reduce (BkclAllReduceSumLayer already turns it into a memcpy)
  // and ForwardKunlunPcp publishes its own output layout, so the bypass must stay off there.
#ifdef ENABLE_KUNLUN
  EXPECT_FALSE(model->CanBypassAttnTpAllReduce());
#else
  EXPECT_TRUE(model->CanBypassAttnTpAllReduce());
#endif
  const auto& flash = model->forwarding_context_->GetModelInput()->GetFlashMeta();
  ASSERT_GT(flash.local_abs_positions.shape[0], 0u);
  ASSERT_LT(flash.local_abs_positions.shape[0], tokens.size());
  check_output(output, testing_utils::HostValues<int>(flash.local_abs_positions_host));

  // The same communicator remains present during decode, while cp_active is false.
  request.kv_cached_token_num = tokens.size();
  request.forwarding_tokens->push_back(99);
  ASSERT_TRUE(model->Run({request}, output, cp, /*cp_collective_active=*/false).OK());
  check_output(output, {5});

  // Rank 1 has no local rows but must still join the gathers and write its cache.
  std::vector<int> one_token = {233};
  auto short_request = MakeRequest(one_token, tasks, slice);
  slots->Alloc(short_request.req_id);
#ifndef ENABLE_KUNLUN
  // An empty rank must still participate when there is no decode tail either.
  ASSERT_TRUE(model->Run({short_request}, output, cp, /*cp_collective_active=*/true).OK());
  check_output(output, testing_utils::HostValues<int>(
                           model->forwarding_context_->GetModelInput()->GetFlashMeta().local_abs_positions_host));
#endif
  // Mixed batch: rank 1 owns no prefill rows, but both ranks still process their decode head shards.
  request.kv_cached_token_num = request.forwarding_tokens->size();
  request.forwarding_tokens->push_back(17);
  ASSERT_TRUE(model->Run({short_request, request}, output, cp, /*cp_collective_active=*/true).OK());
  check_output(output, rank == 0 ? std::vector<int>{0, 6} : std::vector<int>{6});
  const auto& short_flash = model->forwarding_context_->GetModelInput()->GetFlashMeta();
  EXPECT_EQ(short_flash.local_abs_positions.shape[0], rank == 0 ? 1u : 0u);
  short_request.kv_cached_token_num = 1;
  short_request.forwarding_tokens->push_back(1681);
  ASSERT_TRUE(model->Run({short_request}, output, cp, /*cp_collective_active=*/false).OK());
  check_output(output, {1});  // Also verifies the empty rank populated its replicated cache.
  slots->Free(short_request.req_id);
  slots->Free(request.req_id);
}

#ifdef ENABLE_KUNLUN
TEST_F(Dsv41MqaParallelTest, ForwardCpC2RetainsCapacityAfterDecode) {
  if (!IsWorker()) return;
  // Keep the synthetic 512-wide model's CP scratch generously provisioned;
  // production V4.1 has wider hidden rows than this tiny fixture.
  InitParallelWithRatio(2, 128);
  ASSERT_FALSE(HasFatalFailure());
  InitTestModel(2);
  ASSERT_FALSE(HasFatalFailure());
  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  std::vector<int> short_tokens(6, 233), long_tokens(16, 321);
  auto short_request = MakeRequest(short_tokens, tasks, slice);
  auto long_request = MakeRequest(long_tokens, tasks, slice);
  auto reference_request = MakeRequest(long_tokens, tasks, slice);
  for (auto id : {short_request.req_id, long_request.req_id, reference_request.req_id}) slots->Alloc(id);
  std::vector<float> expected, actual;
  // Fresh PCP prefill is the reference, using the same rank-local indexer plan.
  ASSERT_TRUE(model->Run({reference_request}, expected, cp, true).OK());
  ASSERT_TRUE(model->Run({short_request}, actual, cp, true).OK());
  short_request.kv_cached_token_num = 6;
  short_request.forwarding_tokens->push_back(42);
  ASSERT_TRUE(model->Run({short_request}, actual, cp, false).OK());
  const size_t capacity = model->attn_buffers_.kv_compressed_capacity_rows;
  ASSERT_GE(capacity, 128u);
  {
    CREATE_BUFFER_SCOPE(compressed, model->attn_buffers_.kv_compressed_output_buffer);
    EXPECT_EQ(compressed[0].shape, (std::vector<size_t>{1, 512}));
  }
  // Before the fix this C2 AllGather interpreted the preceding one-row decode
  // shape as capacity and rejected the 16-row PCP write.
  ASSERT_TRUE(model->Run({long_request}, actual, cp, true).OK());
  const auto positions = testing_utils::HostValues<int>(
      model->forwarding_context_->GetModelInput()->GetFlashMeta().local_abs_positions_host);
  ASSERT_EQ(actual.size(), positions.size() * 512);
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t t = 0; t < positions.size(); ++t) {
    for (size_t d = 0; d < 512; ++d) {
      const float ref = expected[t * 512 + d];
      EXPECT_NEAR(actual[t * 512 + d], ref, 0.03f + 0.05f * std::fabs(ref));
    }
  }
  EXPECT_EQ(model->attn_buffers_.kv_compressed_capacity_rows, capacity);
  for (auto id : {short_request.req_id, long_request.req_id, reference_request.req_id}) slots->Free(id);
}
#endif

#ifdef ENABLE_CUDA
// With CP enabled but no context rows for this step (the decoder's late-layer tail), Forward takes the
// non-CP branch while decode TP is still on: the context rows run at the full head width and the decode
// rows at 1/decode_tp of it, in one batch. Both CP peers hold the same batch here, so each one computes
// its own head/group shard and the wo_b partial products are summed across the peers.
TEST_F(Dsv41MqaParallelTest, ForwardDecodeTpMixedStepMatchesCpuReference) {
  if (!IsWorker()) return;
  // Serving's allocator configuration (see run_pcp4_qps.sh): without it both all-reduce layers
  // synchronize their stream after every call, which would also disable the TRT route checked below.
  setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync", 1);
  InitParallelWithRatio(0);
  ASSERT_FALSE(HasFatalFailure());
  InitTestModel(0, /*zero_query=*/true, /*int8_queries=*/false, /*tp_size=*/1, /*decode_tp=*/kCpSize);
  ASSERT_FALSE(HasFatalFailure());
  // P0-1b: tp == cp == 2 with attn_tp == 1, so cp_comm and the TP group are the same two ranks in the
  // same order -- the topology the Custom reduction may serve. This fixture configures legacy Custom
  // without push support, so the private input below must use NCCL and remain numerically exact.
  {
    auto communicator = model->forwarding_context_->GetModelCommunicator();
    ASSERT_NE(communicator, nullptr);
    const auto& decode_cp_comm = context->device->ext->GetNCCLParam().cp_comm;
    constexpr size_t kRows = 3;
    constexpr size_t kWidth = 512;
    Tensor values(MemoryLocation::LOCATION_DEVICE, TYPE_BF16, {kRows, kWidth});
    std::vector<c10::BFloat16> per_rank(kRows * kWidth);
    for (size_t i = 0; i < per_rank.size(); ++i) {
      // Exactly representable in bf16, so the sum must be bit-exact.
      per_rank[i] = static_cast<c10::BFloat16>((rank + 1) * 0.5f + 0.25f * (i % 4));
    }
    Memcpy(values.GetPtr<void>(), per_rank.data(), values.GetTotalBytes(), MEMCPY_HOST_TO_DEVICE);
    Stream& stream = context->device->GetPrimaryComputeStream();
    StreamSynchronize(stream);
    EXPECT_FALSE(communicator->CanReuseCustomForCpSum(decode_cp_comm, values))
        << "rank " << rank << ": legacy Custom cannot reduce this private buffer";
    ASSERT_TRUE(communicator->ReduceCpSum(values, decode_cp_comm, stream).OK());
    StreamSynchronize(stream);
    std::vector<c10::BFloat16> summed(kRows * kWidth);
    Memcpy(summed.data(), values.GetPtr<void>(), values.GetTotalBytes(), MEMCPY_DEVICE_TO_HOST);
    for (size_t i = 0; i < summed.size(); ++i) {
      // Rank 0 contributes 0.5 + 0.25 * (i % 4), rank 1 contributes 1.0 + 0.25 * (i % 4).
      ASSERT_FLOAT_EQ(static_cast<float>(summed[i]), 1.5f + 0.5f * static_cast<float>(i % 4))
          << "rank " << rank << " element " << i;
    }
  }
  // Uniform attention over the cached KV (Q=0, sink=0), so the expected value of a row at position p is
  // the sum of the normalized KV values of positions [0, p] divided by (p + 2).
  auto check_output = [&](const std::vector<float>& output, const std::vector<int>& positions) {
    ASSERT_EQ(output.size(), positions.size() * 512);
    double dot = 0.0;
    double lhs_norm = 0.0;
    double rhs_norm = 0.0;
    for (size_t row = 0; row < positions.size(); ++row) {
      const int position = positions[row];
      std::vector<float> expected(64, 0.0f);
      for (int p = 0; p <= position; ++p) {
        float squares = 0.0f;
        for (size_t d = 0; d < 512; ++d) {
          const float x = static_cast<float>(HiddenValue(p, d));
          squares += x * x;
        }
        const float inv_rms = 1.0f / std::sqrt(squares / 512 + model_config->layernorm_eps);
        for (size_t d = 0; d < expected.size(); ++d)
          expected[d] += static_cast<float>(HiddenValue(p, d)) * inv_rms / (position + 2);
      }
      for (size_t d = 0; d < 512; ++d) {
        const float actual = output[row * 512 + d];
        EXPECT_NEAR(actual, expected[d % 64], 0.03f + 0.05f * std::fabs(expected[d % 64]))
            << "rank " << rank << " position " << position << " channel " << d;
        dot += static_cast<double>(actual) * expected[d % 64];
        lhs_norm += static_cast<double>(actual) * actual;
        rhs_norm += static_cast<double>(expected[d % 64]) * expected[d % 64];
      }
    }
    ASSERT_GT(lhs_norm, 0.0);
    ASSERT_GT(rhs_norm, 0.0);
    // The test cache stores fp8_e4m3/DS-MLA, so the reference can only match to the quantization
    // error of the cached KV; a wrong head/group shard is off by orders of magnitude more.
    const double cos = dot / std::sqrt(lhs_norm * rhs_norm);
    EXPECT_GE(cos, 0.999) << "rank " << rank << " cos " << cos;
  };

  std::vector<FlexibleCachedCopyTask> tasks;
  EmbeddingSlice slice;
  // The decode request builds its own cache first, so its later single-token step is a real decode.
  std::vector<int> decode_tokens = {233, 1681};
  auto decode_request = MakeRequest(decode_tokens, tasks, slice);
  slots->Alloc(decode_request.req_id);
  std::vector<float> output;
  ASSERT_TRUE(model->Run({decode_request}, output, cp, /*cp_collective_active=*/false).OK());
  // The steps below -- a pure decode step and then a mixed prefill+decode step -- all run the P0-1a
  // in-place bypass (tp == cp == 2, attn_tp == 1, single attention-DP group).
  EXPECT_TRUE(model->CanBypassAttnTpAllReduce());
  check_output(output, {0, 1});

  // One three-token context request plus one single-token decode request: dp_context_tokens = 3 and
  // dp_decode_tokens = 1 in the same batch, which is the only shape that reaches Forward's mixed
  // decode-TP output path.
  std::vector<int> context_tokens = {42, 17, 99};
  auto context_request = MakeRequest(context_tokens, tasks, slice);
  slots->Alloc(context_request.req_id);
  decode_request.kv_cached_token_num = decode_tokens.size();
  decode_request.forwarding_tokens->push_back(321);
  ASSERT_TRUE(model->Run({context_request, decode_request}, output, cp, /*cp_collective_active=*/false).OK());
  const auto& input = *model->forwarding_context_->GetModelInput();
  EXPECT_EQ(input.dp_context_tokens, 3u);
  EXPECT_EQ(input.dp_decode_tokens, 1u);
  check_output(output, {0, 1, 2, 2});
  slots->Free(context_request.req_id);
  slots->Free(decode_request.req_id);
}
#endif  // ENABLE_CUDA

// Boundary cases of the pure decision core. The runtime wrapper only adds the context lookups; the CP
// fixtures above cover it end to end through Dsv41MqaTestModel::CanBypassAttnTpAllReduce.
TEST(Dsv41MqaAttnTpBypassTest, RejectsEveryNonMatchingTopology) {
  constexpr size_t kHidden = 5120;
  constexpr size_t kQStride = 8192;
  // CP4 with one attention-TP rank and a single attention-DP group can bypass the all-reduce.
  EXPECT_TRUE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(kCpSpSize, 1, 1, 32, kHidden, kQStride));
  // cp_size == 1: no CP staging of the attention output, nothing to bypass.
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(1, 1, 1, 32, kHidden, kQStride));
  // attn_tp > 1: the ATTN_TP collective really sums other ranks' head/output shards.
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(kCpSpSize, 2, 1, 32, kHidden, kQStride));
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(kCpSpSize, kCpSpSize, 1, 32, kHidden, kQStride));
  // Attention-DP routing groups (add-card CP): a group owns only a sub-range of the batch, so the
  // outer all-reduce still has to scatter and the other groups' rows still have to be zeroed.
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(kCpSpSize, 1, 2, 32, kHidden, kQStride));
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(kCpSpSize, 1, kCpSpSize, 32, kHidden, kQStride));
  // An empty group has no rows to place; keep the historical shape bookkeeping on that edge.
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(kCpSpSize, 1, 1, 0, kHidden, kQStride));
}

TEST(Dsv41MqaAttnTpBypassTest, RequiresTrunkToFitInsideOneAttentionRow) {
  // In-place safety: the trunk row must fit inside one q_stride-wide attention row. The boundary is
  // inclusive -- at hidden == q_stride a mixed step's prefill output ends exactly where attn_output's
  // decode region starts, so it still cannot clobber it.
  EXPECT_TRUE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(kCpSpSize, 1, 1, 8, 5120, 8192));
  EXPECT_TRUE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(kCpSpSize, 1, 1, 8, 8192, 8192));
  EXPECT_FALSE(Dsv41Mqa::CanBypassSingleRankAttnTpAllReduceFor(kCpSpSize, 1, 1, 8, 8193, 8192));
}

}  // namespace
}  // namespace ksana_llm
