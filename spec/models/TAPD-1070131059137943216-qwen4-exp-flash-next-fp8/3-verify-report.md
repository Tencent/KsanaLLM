## 0. Summary Card【必读】

- compile: result=pass
- unit: pass=27 / fail=0 / result=pass（13 config-parser + 7 kernel 单测 + 7 golden 对拍）
  - **未计入上述 27 统计口径的新增**（2026-09-17）：`PleLayerGeometryTest` 5 case（CPU-only PLE 几何契约，编在 `bin/moe_layers_test` 内）`[ PASSED ] 5 tests.`；`bin/moe_layers_test` **全量 50/50**（新增前 45/45，无回归）。同时 T07 `bin/qwen4_exp_dispatch_test` `[ PASSED ] 1 test.`（48.9 s）、T08 `bin/qwen4_exp_test` `[ PASSED ] 1 test.`（7.2 s / EXIT=0）复跑通过，确认 `PleLayer::Init` 的 6→9 参数契约变更与新增几何 fail-loud 校验未打破 PLE 启用态。详见 §B「PLE 几何硬编码隐患已修」。
  - **看板复跑 18/18 全绿（2026-10-16）**：`rdma_build2/run_tests_ksan72_fresh.sh` 的 18 个 target 全部 `rc=0`。此前两处红灯（`qwen4_exp_dispatch_test rc=134`、`model_input_test rc=1`）已定位并修复，均为测试侧缺陷（fake 权重布局、yaml 指向 CI 专用 `model_dir`），模型与 kernel 代码零改动，提交 `5a4268fb6`。详见 §B 末条。
- integration: **通过**——单卡 TP=1 与 8 卡 TP=8 两个方向各跑前 8 层逐层 golden 对拍，均 `CHAIN OK`（worst |diff| 0.01206 ≪ 阈值 0.35），满足验收口径「TP=1 与 TP=8 两个方向前 N=8 层逐层 allclose 对拍 SGLang 通过」；另，**sglang 口径逐层对拍已于 2026-09-17 完成并通过**（harness 在 `tools/qwen4_exp_sglang_parity/`，8 层截断 checkpoint TP=1，固定输入 `[760, 6511, 314, 9338, 369]`；**73/73 checkpoints 通过**，端到端 top-1/top-5 next token 与 sglang 完全匹配；两个 `mlp.experts` 例外为 bf16 router top-k 边界平局，属两侧均正确；首轮 41/41 见 commit `b201c1350`，后续扩至 73 个 checkpoint，含 5 个 attention 内部 bisection；详见 §B 末条与 `1-change-plan.md §H.5-1`）；TP=8 另完成 KV 头复制对拍（8 rank 全部 bitwise 相等）与全量 180.008B 参数聚合核对，8 卡各驻留 29,349 MiB 无 OOM。过程修复 4 个 TP≥8 / TP=1 路径专属 bug（QSA packed-KV 越界、PLE all-reduce 未注册缓冲、GDN cubin 目录、PLE 合并 2× 峰值）。
  - 历史：TP=2 真实 checkpoint 冒烟（2026-09-11，commit `1e79842dd`）已跑通；**乱码已定位**（2026-09-12 逐层 golden 对拍）：4 个前向数值 bug 已修复（GDN gating 激活 / PLE 容量判断 / PLE scale dtype / QSA o_proj 3D GEMM 输入），修复后 prefill 全 48 层与 decode L0–L3 逐层逐 stage 与纯 torch 参考一致，torch 全链 top-1 语义正确（' Paris'）。
- 归因（若 fail）：无 fail。历史遗留：原记"greedy 输出 run 间不唯一由 `_hc_mix_persistent_kernel` 原子累加 1-ulp 噪声经近贴边 router 级联所致"**已于 2026-09-17 实测更正**——该 kernel 的可见输出在 rows≤4（= bs≤4 decode 使用的形状）逐位相同，输出逐位相同的 kernel 不可能扰动 router，故该因果链在本任务形状上不成立（实测数据见 §B「hc-mix 非确定性」）；该机制在 **rows≥8 的 decode**（如 bs≥8）上实测存在（整 1 个 bf16 ulp）。不影响逐层数值对拍结论。
- 建议下一步：hc-mix 确定化经实测评估后**决定不做**（收益只覆盖 rows≥8 的逐位可复现；代价是确定性 split-K 必落 partial 缓冲、phase A 流量约 +10%，且改 kernel 会使既有 TP=1/TP=8 golden 对拍证据失效）——量化依据见 §B 与 `1-change-plan.md §H.5-5`；其余无阻塞项。之后执行 `ai-review --mode=verify_informed`。

## A. Compile 结果【必填，前置于 Unit】

- 是否通过：是
- 执行命令：`cd /data1/xingjinglu/rdma_build && make -j32`（构建目录 `/data1/xingjinglu/rdma_build`，源码 `/data1/xingjinglu/KsanaLLM-lxj`，分支 `adapt-Qwen3.8-Flash-Next-FP8`）。
- 结果：全量编译通过，产出 `bin/qwen4_exp_config_parser_test`、`bin/qsa_triton_test`、`bin/qsa_indexer_test`、`bin/qsa_aux_kernels_test` 等。
- 工具链：CUDA + Unix Makefiles（既有 build cache）。

## B. Unit 测试结果【必填】

- 前置条件：Compile=pass，已满足。
- 执行 commit：`29ff5b7c9`（当时 HEAD，含 `ce5b87ca6` QSA 模型接线 + weight loader、`cf0ca29eb` wrapper 验证与 indexer score scale）。
- 覆盖目标与结果（2026-09-11 10:30 CST 复跑，全部通过）：
  1. `bin/qwen4_exp_config_parser_test`：13/13 pass。覆盖 Qwen4-Exp config 解析（hc_count/hc_lowrank/ngram/ple/qsa enable 信号 `indexer_n_heads`）。
  2. `bin/qsa_triton_test`（gtest，7 case）：7/7 pass。每个 case 在固定 seed 下生成输入并 dump `.bin`，供 python 侧对拍。
  3. `tools/qsa_triton_golden_check.py`（oracle env env-3.10，JIT 运行上游 sglang triton/tilelang 源码）：7/7 PASS——`mqa_prefill`、`mqa_mask`、`mqa_decode`、`expand`、`fa2`、`sgqa_prefill`、`sgqac_prefill`。即 7 个 `InvokeQsa*` AOT wrapper 与上游参考实现数值一致（对拍非空洞：曾以单字节污染精确检出）。
- 关键修正记录（验证过程中发现并修复）：
  - 稀疏 GQA kernel 的 indices 为 request-local 语义（prefill 按 `cu_seqlens[r]` 偏移 K，chunk 按 `cu_k[batch]`）；测试输入必须生成局部索引，全局索引会越界读 packed K/V 产生 NaN。
  - indexer MQA prefill cubin 输出 raw sum，模块侧乘 `QsaScaleF32`（1/n_heads），已随 `cf0ca29eb` 落地。
- **补充：`hyper_connection_layer_test`（T08）此前零覆盖，2026-09-14 修复后可执行**——
  - 该文件无独立 target，经 `csrc/layers/CMakeLists.txt:73` 的 nvidia `*test.cpp` glob 编入 `bin/moe_layers_test`；
  - 修复前 3 个 fixture case 无条件 `SKIPPED`（cubin canary 查 `kernels_dir_` **根目录**，而 `TritonWrapper::ResolveKernelArtifact` 按 **job 子目录**解析，真实产物在 `.../triton_kernel_files/qwen4_exp_hc_mix/`），第 4 个 case `MtpShapeIsNotFusedEligible` coredump（裸 `RuntimeConfig` 的 `max_step_token_num` 未初始化 = 1708733760 → `cudaMalloc` OOM），修好后又在 teardown 无限自旋（建了 `DeviceContext` 但从未 `InitNcclParam`，`Destroy()` → `GetNCCLParam()` 的 `yield()` 等待永不满足）。三处均为测试自身缺陷；
  - 修复后：`--gtest_filter='HyperConnection*'` → `[ PASSED ] 4 tests`（EXIT=0）；`bin/moe_layers_test` 全量 **45/45 pass**；
  - **T08 已于 2026-09-16 结案（⚠️ → ✅）**。计数器本身实装于 `HyperConnectionLayer`（`GetCallCounts` / `GetGlobalCallCounts` / `ResetGlobalCallCounts`，fused/unfused 分别计），`layers`/`models`/`moe_layers_test` 干净重建 + `HyperConnection*` 4/4 PASSED（EXIT=0，无回归）。消费它的断言落在**模型级新增测试** `csrc/models/qwen4_exp/qwen4_exp_test.cpp::ForwardHyperConnectionCallCounts`（`bin/qwen4_exp_test`，由 `csrc/models/CMakeLists.txt` 的 `cpp_test(qwen4_exp_test ...)` 进 CI）：fake-weight 虚拟模型（4 层，无 PLE/QSA/MTP）经 `RunForward<Qwen4ExpModel>` 跑 prefill+decode 两次 `kMain` forward，断言 `mix == 2*(2L+1) == 18`、`combine == 2*2L == 16`，并附 `fused_mix_calls == mix_calls` / `fused_combine_calls == combine_calls`——后者证明 4 条 fused 快路确实被命中、`hc_mix` cubin 经**模型**（非仅经层）解析成功。实测 `[ OK ] Qwen4ExpTest.ForwardHyperConnectionCallCounts`（~7 s，两次独立运行 6.6 / 7.3 s） / `[ PASSED ] 1 test.` / EXIT=0；断言非空洞（曾注入 `EXPECT_EQ(mix_calls, 0u)` 反证，失败信息 `Which is: 18`，与口径吻合后回滚）。原文断言的数值 `hc_mix==192 && hc_combine==192` 经核查与代码不符（正确口径 mix `2L+1` / combine `2L`，48 层即 97 / 96）。落点由层级的 `hyper_connection_layer_test` 改为模型级：层级单测看不到模型尾部 `mixer_` 那一次 mix，也没有层数基数，`2L+1` 在层级不可观测。详见 `1-change-plan.md §E T08`、`§H.2`、`§H.5-8`。

- **T09 Vision 权重加载兼容已于 2026-09-16 结案（⚠️ → ✅）**。新增 `csrc/models/qwen4_exp/qwen4_exp_weight_loader_test.cpp`（`cpp_test(qwen4_exp_weight_loader_test ...)`，`csrc/models/CMakeLists.txt`，进 CI）。**纯 CPU、不需要 GPU / device / checkpoint**：`cpp_test()` 带 `-fno-access-control`（`cmake/base.cmake:12`），被测的五个 private static 谓词可直接调用；fixture 只建 `Environment` + `GlobalContext`（与 `qwen3_5_weight_loader_test.cpp:878` 的 `Qwen3_5LoaderCpuBase` 同构）。断言全部贴真实命名——21 种 vision 模式（333 个 vision key 去重）与 language 侧正反例都取自 `/data1/models/Qwen3.8-Flash-Next-FP8/model.safetensors.index.json`：vision 21 种全命中 `IsVisionWeight` 且被 `FilterWeightNames` 删除、真实 language 名一条不误删；另锁 hyper_connection / PLE / QSA indexer / MTP fusion 四类分派谓词的正反例（含 `mtp.fc.weight` 不命中、`.ple.`/`.visual.` 段边界）。实测 `[ PASSED ] 12 tests.` / 9 ms / EXIT=0；**断言非空洞**（变异测试：删掉 `IsVisionWeight` 的 `.visual.` 防御子句 → `T09_CheckpointVisionNamesAreAllPrefixFormSoOverrideIsDefensive` 精确失败；把 `IsPleWeight` 的 `.ple.` 放宽成 `ple` → `PleNamesAreDispatched` 精确失败，两处均回滚后复现 12/12）。附带结论：本 checkpoint 的 333 个 vision key **全部**是 `model.visual.` 前缀，基类 `qwen3_5_moe_weight_loader.cpp:34-37` 的前缀规则已能全覆盖，覆写里 `find(".visual.")` 那半句属防御性（已用独立 case 钉住）。另记录一处既有行为（非本次改动引入、PP>1 才可能触及）：filter 阶段名字仍带 `model.language_model.` 前缀，而 `GetLayerIdxFromName` 是 `regex_match` 全匹配 → `layer_idx=-1` → 层区间裁剪不生效；剥离在 `model_weight_loader.cpp:79`，明确晚于 `FilterWeightNames`。详见 `1-change-plan.md §E T09`、`§H.2`、`§H.5-6`。

- **T07 layer_types 循环 & PLE 触发位置已于 2026-09-17 结案（⚠️ → ✅）**。新增 `csrc/models/qwen4_exp/qwen4_exp_dispatch_test.cpp::LayerDispatchAndPleTriggerPosition`（`cpp_test(qwen4_exp_dispatch_test ...)`，`csrc/models/CMakeLists.txt`，进 CI），与 T08 的 `qwen4_exp_test.cpp` **分属两个二进制**，公共 fixture 抽到同目录 `qwen4_exp_test_helper.h`（`FakeQwen4ExpWeight` 新增 `CreatePleWeights`）。机制按原计划（forward 入口记录 + 序列断言）：`Qwen4ExpDecoderLayer::Forward` 入口追加一条 `RunRecord{layer_idx, is_full_attn, is_ple_layer, ple_ran, ple_ctx_missing, ple_skipped_invalid}`（`RunRecordGuard` 作用域退出时落账），由 `SetRunTraceEnabled` 开关，默认关闭、生产路径零开销。虚拟 config `layer_types = [linear_attention ×3, full_attention]` + `ple_layer_ids: [2]`（HF 1-based，模型内 `one_based - 1u` 转 0-based），fake-weight 真模型经 `RunForward<Qwen4ExpModel>` 跑 prefill+decode 两次 `kMain` forward → 8 条记录，逐条断言 `layer_idx` 序列 `0,1,2,3,0,1,2,3`、`is_full_attn == (layer == 3)`、`is_ple_layer == ple_ran == (layer == 1)`、`ple_ctx_missing`/`ple_skipped_invalid` 恒 false。实测 `[ OK ] Qwen4ExpTest.LayerDispatchAndPleTriggerPosition`（6.6–7.8 s，多次运行）/ `[ PASSED ] 1 test.` / EXIT=0。**断言非空洞**（两次变异，均在最终二进制上复跑，各自从 `/tmp/q4m.bak` 回滚后复现全绿）：① `qwen4_exp_model.cpp:545` 的 `is_ple` 查找改为常量 `false` → `dispatch_test.cpp:99/100`（`is_ple_layer`/`ple_ran`）精确失败 4 次（2 条 PLE 记录 × 2 断言）；② `BuildPleContext` 行布局守卫 `rows != ptok + nd` 改成 `rows != ptok + nd + 1` → `:100`（`ple_ran`）与 `:105`（`ple_skipped_invalid`）失败——即把 PLE 的两个**静默分支**变成了硬断言（`ple_ctx == nullptr` 分支此前连日志都没有，`!ple_ctx->valid` 只打 `kPleChunkWarn`）。附带更正：`qwen4_exp_model.h:86-87` 旧注释"ple_ctx 在 PLE 层是必需且已检查的"与实测不符，已随本次改动改掉。注：§B 写 "PLE 只在 layer_ids=[2]"，与实测 checkpoint key `layers.1.ple.*` 同指一层（1-based vs 0-based 口径差）。详见 `1-change-plan.md §E T07`、`§H.2`、`§H.5-7`。
- **T07 落地过程中发现一条测试框架限制（非本次改动引入）**：**一个二进制只能放一个"建 env + 跑真模型 forward"的用例**。同进程第二次 `InitializeTestEnvironment` 之后再 forward 必 `EXIT=134` / core dumped，stderr 为 `triton_wrapper.cpp:311 ERR| CUDA Error: an illegal memory access was encountered ... cuModuleLoad failed. filename: /data1/xingjinglu/triton_kernel_files/qwen4_exp_ple_triton/_qwen4_ngram_hash_kernel.cubin`；`CUDA_LAUNCH_BLOCKING=1` 下定位到 `basic_kernel_wrapper.cpp:517@InvokeGenericActivation`。**判定依据（非猜测）**：T07 单独 `--gtest_repeat=2` 第 2 轮崩；**完全不碰 PLE 的 T08** 跑 `--gtest_repeat=2` 第 2 轮同样崩 → 与 PLE 改动无关，是既有限制（`bin/qwen4_exp_test` 此前只有 1 个用例，从未暴露）。仓库既有代码本就是这个约定（`qwen3_5_test.cpp` 5 个 TEST_F 但仅 1 个走 `InitializeTestEnvironment`+forward；`qwen3_5_moe_test.cpp` 仅 1 个 TEST_F）。处置见上（拆二进制 + CMake 注释）。**根因未查**，超出本任务范围。
- **T04 复查后维持 ⚠️，并明确为"无代码载体"而非"没来得及做"**：KsanaLLM 侧不存在按权重名判定是否 FP8 的生产谓词——`is_fp8_blockwise` 是单一全局开关（`configure/model_structures.h:139`，`quant_config_parser.cpp:41` 置位，`weight_method/fp8_e4m3_method.h` 消费），per-tensor dtype 直接来自 checkpoint；上游 `modules_to_not_convert` 在 `csrc/` **零命中**（`grep -rn modules_to_not_convert csrc/` 无结果）。原计划的落点 `qwen4_exp_test.cpp::VerifyDtypePolicyAfterLoad` 只可能写成"断言测试自己手写的名字表"（同义反复，永久绿的空洞断言）或载入 180 GB 真权重（sandbox 级，已被 T01/T05 全量加载实质覆盖），故**不写**。原脚本核对结论（174.51 B FP8_E4M3 + 5.49 B BF16 + 35 I64 = 180.008 B，与 index `total_size` 逐字节一致）仍然有效。详见 `1-change-plan.md §H.2 T04`。
- **`kimi_k3_model.cpp:173` 同源隐患已于 2026-09-17 修复（记录，非验收项）**。`csrc/models/kimi_k3/kimi_k3_model.cpp:171-181` 的 `tp_comm_->AllReduce(moe_buffer_tensors, latent_buffer, ...)` 与 §C.3 bug 2 同源，加 `/*use_custom_allreduce*/ false`（与 `qwen4_exp_model.cpp:227` 同一处置）。**静态闭环**：custom all-reduce 全进程只注册一个地址——`forwarding_context.cpp:360-366` 把 `&reduce_buffer_tensors[0]`（即 `buffers_->shared_buffer`，`forwarding_context.cpp:358-364`）交给 `ModelCommunicator`，`CustomAllReduceSumLayer::Init` 记下 `input_handles_[rank_]`，首次 forward 在 `custom_all_reduce.cu:288` 落 `buffers_[ptrs[rank_]] = d_data`；`AllReduce` 以 `buffers_.find(input)` 判定，未命中即在 `custom_all_reduce.cu:320` 抛 `"... is not registered!"`。而 `moe_buffer_` 是 `CommonModel::GetBufferManager()->CreateBufferTensor("moe_buffer_", ...)` 出来的模型私有 scratch（`kimi_k3_model.cpp:232`），必然不在表内。**触发 TP 更正是本次新得**：原记录写"TP≥8 才触发"，实际 `ModelCommunicator` 只在 `(tp_size_==2||tp_size_==4) && (use_dsv4_attn||!use_mla)` 时建 TRT reduce 层（`base/model_communicator.cpp:44-64`），而 `dsv4_attn` 仅 deepseek_v4 设（`deepseek_v4_config_parser.cpp:140`）、Kimi-K3 是 MLA（`kimi_linear_config.cpp:136-139`）→ **TP=2 时 TRT 层同样不建**，dispatch（`base/model_communicator.cpp:161-212`）直接落到 custom 路径。该隐患在 TP=2 即成立；同文件仅此一处（`:105` / `:194` 走 `reduce_buffer_tensors`）。`make -j8 models` + `make -j8 torch_serving` 均通过（仅 `model_instance.h:104/110` 既有 `-Wreorder` 警告）。
  **端到端复现未达成（明确记录，不做"跑通"表述）**：按 qwen4_exp TP=2 smoke 配方新写 `integration-smoke/kimi_k3_tp2.yaml` + `launch_kimi_k3_tp2.sh`（GPU 1/2，`expert_para_size=2` 以逼出 routed-expert 跨 rank reduce、不带 `SELECT_ALL_REDUCE_BY_SIZE` 以免 custom 路径被 size 掩掉），实机推进到权重加载完成 + `KimiK3SharedAttentionMeta` 初始化（`layer_num_on_node=93 slot_pool_capacity=4 state_block_size=224686080`），随后被两处**与本次改动无关**的既有限制挡住：① `AttnResLayer` eps 断言（见下条）；② 过掉①后模型构造期 `libtorch_serving.so` 内 segfault（`ipc_process_watchdog` 报 `Child exited`，dmesg `segfault at 0 ip ... in libtorch_serving.so`），**发生在任何 forward 之前**，故 `kimi_k3_model.cpp:173` 的那个 throw 未被观察到。附带解锁项：Kimi-K3 tokenizer 是 tiktoken blobfile 格式，tiktoken 0.9.0 本地读要 `blobfile`（env-3.10 未装），改为预置 `$TIKTOKEN_CACHE_DIR/<sha1(blobpath)>` 缓存绕过，未污染 conda 环境。详见 `1-change-plan.md §H.5-4` / `§H.5-9`。
- **新记录一处限制（Kimi-K3 专属，第三例"编译期常量写死、无运行时兜底"）**：`layers/nvidia/attn_res_layer.cpp:19-21` 硬断言 `rms_norm_eps == output_rms_norm_eps == 1e-6`（值来自 `base_cfg->layernorm_eps`，`modules/basic/attn_res.cpp:14-16`），依据是 triton kernel 把 `eps` 声明为 `tl.constexpr`（`3rdparty/LLM_kernels/csrc/kernels/nvidia/attn_res/attn_res_kernel.py:36-37`）且 `generate_attn_res.py:19` 固化为 `FIXED_EPS = 1e-6`，AOT cubin 里只有这一个取值。`attn_res_block_size` 仅由 `kimi_k3_config_parser.cpp:66` 设置（AttnRes 为 Kimi-K3 专属），而**本机两个 Kimi-K3 checkpoint（`Kimi-k3-lattle-test-winmin`、`Kimi-k3-30137-v1`）的 `text_config.rms_norm_eps` 均为 1e-5** → 在没有第二个 eps 的 cubin 变体之前，本 build 上**任何 Kimi-K3 都无法初始化**。断言本身是正确 fail-loud，缺口在 cubin 变体缺失。归类上属"编译期常量写死"第三例（PLE 几何 = 下条，**2026-09-17 已补运行时校验收口**；hc fused cubin 在模型侧**已有** `KLLM_CHECK`），**但本项缺口与它们不同**：本项**已有**正确的 fail-loud 断言，缺的不是校验，而是断言挡下之后的出路。复现用的影子目录（符号链接权重 + 改写 config 的 eps）仅为绕过，**不属修复、未入库**。
- **PLE 几何硬编码隐患已于 2026-09-17 修复并加运行时校验（⚠️ → ✅，原记"未修的潜在隐患"）**。隐患原文：`3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/qwen4_exp_ple/ple_kernels.h:42-52` 把 PLE 全部几何参数写死为编译期常量（`kPleHeadsPerNgram=8` / `kPleNgramHeads=16` / `kPleNgramSize=3` / `kPleEmbedDim=2560` / `kPleEmbedCols=160` / `kPleHiddenSize=2560` / `kPleHcCount=4` / `kPleConvChannels=10240` / `kPleConvKernel=4` / `kPleConvDilation=3` / `kPleConvStateLen=9`），kernel 入口**不接几何参数**（`ple_short_conv` 包装 `ple_kernels.cu:407-418` 直接透传），而 `PleLayer` 每个张量都按 config 尺寸分配 → PLE 几何**不随 config 走**：本 checkpoint（hidden=2560、hc=4、16 heads × 160 cols）恰好吻合所以能跑，换一个 PLE 几何不同的 checkpoint 会在**零报错**下算出错误结果（conv state 甚至会越界）。
  **修复（两处校验，非一处）**：① **配置侧** —— `PleLayer::Init` 参数契约 6 → 9（新增 `ngram_size` / `heads_per_ngram` / `conv_kernel_size`，调用方 `csrc/models/qwen4_exp/qwen4_exp_model.cpp:161-172` 从 `ple_config` 传入），新增 `CheckKernelGeometry()` 逐项比对 10 个量（`hc_count` / `hidden_size` / `ple_embed_dim` / `ngram_heads` / `ple_embed_dim÷ngram_heads` / `ngram_size` / `heads_per_ngram` / `ple_conv_kernel_size` / `hc×hidden` / `(conv_kernel-1)×ngram_size`），任一不符即 `KLLM_CHECK_WITH_INFO` 抛出，消息含配置侧字段名、实际值、kernel 常量名、常量值，并说明"kernels 不接几何参数 → 此 config 会静默算错，换几何须重编 kernel"。② **张量侧** —— `ForwardProjectionT` 新增 `conv_state` 形状守卫，断言张量为 `[slots, kPleConvStateLen, row_size]`，把模型侧那份重复常量（`qwen4_exp_model.cpp:33` 的 `kPleStateLen = 9`）用**真实数据**钉到 kernel 常量上。后 3 个配置侧量是**派生量**（常量互推），钉的是 baked 常量的自洽性，不能由单个 config 字段独立触发——代码注释与测试头注释均已写明。
  **验证证据**：新增 `csrc/layers/nvidia/ple_layer_test.cpp`（CPU-only，与 `hyper_connection_layer_test.cpp` 同目录 → 被 `csrc/layers/CMakeLists.txt:73` 的 GLOB 编进 `bin/moe_layers_test`，未改 CMake），5 case（生产几何通过 / 7 条可独立触发的几何不匹配逐条被拒且消息含配置字段名与 kernel 常量名 / 参数个数≠9 被拒 / 派生常量自洽 / 真 checkpoint `config.json` 的 `text_config` == baked 常量并用之跑 `Init`），`PleLayerGeometryTest.*` → `[ PASSED ] 5 tests.` / 4 ms / EXIT=0。**断言非空洞**：②要求报错消息里出现 `kPle*` 常量名，该 token 只可能由 `CheckKernelGeometry()` 的失败分支产生（`Init` 其余失败路径——参数个数、`any_cast`——都不带它）⇒ 该 case 通过即等价于"该条校验真的触发了"。**无回归**：`bin/moe_layers_test` 全量 **50/50**（改动前 45/45）；T07 `bin/qwen4_exp_dispatch_test`（**PLE 启用态**，虚拟 config 带 `ple_layer_ids: [2]`，默认 3/8/4/2560 应通过）`[ PASSED ] 1 test.` 48.9 s；T08 `bin/qwen4_exp_test`（PLE 关闭态）`[ PASSED ] 1 test.` 7.2 s / EXIT=0。**加校验前先核对过真 checkpoint 的几何与全部常量一致**（`/data1/models/Qwen3.8-Flash-Next-FP8/config.json` 的 `text_config`：hidden 2560 / ngram_size 3 / heads_per_ngram 8 / ple_conv_kernel_size 4 / ple_embed_dim 2560 / hc_count 4），故不会误伤当前唯一在跑的 checkpoint。**口径**：修的是"**静默算错**"，不是"支持新几何"。同类约束里的 hc 几何原本就有模型侧 `KLLM_CHECK`（`CreateHyperConnectionWeights`）、`AttnResLayer` eps 是**正确的 fail-loud 但缺 cubin 变体**（上条），二者与本条不同，勿混同。对拍方法学（参照物 = sglang、前几层、固定文本输入）见 `1-change-plan.md §H.5-1`。

- **hc-mix 非确定性：已实测量化，并更正原因果链（2026-09-17，非验收项）**。新增 `tools/hc_mix_determinism_probe.py`（report-only；`--strict` 才非零退出，**未接 CI**）在 H20/78 SM/triton 3.3.1 上测得：① `_hc_mix_persistent_kernel` phase A 的 fp32 `atomic_add` 确实使 `t_raw` run 间不同（每个 rows 均 49/49，spread 9.155e-05~1.221e-04，而 `|t_raw|max≈347`，即数个 fp32 ulp）——原记录这一半正确；② kernel 的**可见 bf16 输出**只在 rows≥8 才不同：rows=1/4 各 49/49 次启动逐位相同（rows=1 累计 99 次启动 0 差异），rows=8 为 1/49 且是 |out|~1e-34 的近零元素（数值无关），rows=16 为 32/49 且差异达**整 1 个 bf16 ulp**（7.812e-03，输出量级 O(1)）。**因果链的适用形状于 2026-09-17 晚进一步实测更正（见下方新增条目）**：原记录把不稳定带写成"rows≥8"，实际上融合路的准入是 `rows <= 16`（`hyper_connection_layer.cpp:139`），因此**不稳定带是 rows 5–16**，即短 prompt 的 prefill 也在其中，不只是 bs≥8 的 decode；rows≥17 才走 `hc_mix_unfused.cu` 的 `ple_hc_silu_scale` / `ple_hc_sigmoid_reshape_mean` / `ple_hc_combine_broadcast`（三者无 atomic、按固定循环序归约，代码阅读结论）。原记录"bs≤4 的 decode 逐位相同"这一半仍然成立。**决定不改**：确定性 split-K 必须落 partial 再定序归约，代价可算（40 分片 → partial 缓冲 800 KB、每次调用 +1.6 MB 流量、phase A ≈+10%；8×1280 分片 → 160 KB、~+5%，但要重调 BLOCK_K 并做性能验证；每轮 k 段加 barrier 可零缓冲，但每轮仅 10 个 CTA 有活）；且改动偏离上游（该文件头声明 kernel logic 未改）、cubin 按**名字**加载（.py 改动要靠构建期生成链重跑才生效：`CMakeLists.txt` 以 .py 的 MD5 门控 `ksana_enqueue_triton_gen`，`DISABLE_GENERATE_TRITON_KERNEL` 下静默沿用旧 cubin）、**TP=1/TP=8 逐层 golden 对拍结论建立在当前 cubin 上，改 kernel 会使其失效**。详见 `1-change-plan.md §H.5-5`、delta `G-3`。

- **sglang 逐层对拍 checkpoint 从 41 扩到 73，全部通过（2026-09-17）**。harness `tools/qwen4_exp_sglang_parity/`，8 层截断 checkpoint、TP=1、固定输入 `[760, 6511, 314, 9338, 369]`，判定 `rel≤0.05 or abs≤0.02` **且** `cos≥0.999`。三批扩容：① `model.embed_tokens`（输入同一性守卫，`max|diff|=0`）、5 个 `ple.*`、`mlp.shared_expert.down_proj`、`mlp.gate` + 独立的 router top-k 脚本（41→55）；② 5 个 attention 内部 checkpoint，把此前只由 `o_proj` / `linear_attn.out_proj` 覆盖的两个 attention 块拆开（55→73）。第②批的落点与数值：`qkv_proj` L3 `cos=0.99999028` / L7 `cos=0.99998337`，`indexer.index_qk_proj` L3 `cos=0.99997491` / L7 `cos=0.99996126`，`attn` L3 `cos=0.99997514` / L7 `cos=0.99998724`，`linear_attn.attn` 6 个 GDN 层最差 `max|diff|=0.000976562 cos=0.99997818`，`linear_attn.norm` 6 层最差 `max|diff|=0.03125 cos=0.99993730`。端到端与 router 结论不变（logits `cos=0.99973607`、top-1/top-5 完全匹配、router 8/8 层一致）。
  **实现上两处非平凡点，均已在 harness README 写明**：① sglang 的 `qkv_proj` 是**每 head 交错** q 与 gate（`[h0.q|h0.gate|h1.q|h1.gate|…]`，依据 `qwen3_5.py` 的 `split([q_size*2, kv_size, kv_size])` + `chunk(view(..., num_heads, -1), 2, -1)`），KsanaLLM 拆成四个 GEMM 分别 dump 后在脚本里重组；按"先全部 q 再全部 gate"的稠密读法会得到 `cos=0.339`/`max|diff|=14.9`，交错读法 `cos=0.99999`——**该分歧是可判别的，不是容差问题**。② sglang 的 `attn` 是**门控前**的注意力输出：`qwen4_exp.py` 先 `self.attn(...)` 再 `fused_sigmoid_mul(..., inplace=True)`，而 dump hook 在子模块返回瞬间就 `.cpu()` 拷走，原地门控进不了存下来的张量。**首次实现按门控后 dump，得到 L3 `cos=0.85858393` / L7 `cos=0.79651809` 而 `o_proj` 仍通过**——这种自相矛盾（真实的 attention 输出错误必然传到 `o_proj`）是 hook 时序假象，已改为门控前 dump 修正。
  **机制变更**：五个张量里有四个在控制权回到 model 之前就被销毁（q/k 的 Gemma norm 与 attention output gate 都是原地写，`gated_o` 是 `CREATE_BUFFER_SCOPE` 池缓冲，`o_delta` 是 GDN layer kernel workspace 里的裸指针），故必须**从 attention module 内部** dump。module 每次 forward 都跑、看不到 batch 组成，所以 `ActivationDump` 增加 `Arm(bool)`/`Armed()`：model 每次 forward 调一次 `Arm(dump.Enabled() && is_multi_token_forward)`，module 侧用 `SaveArmed`/`SaveRaw` 查 `Armed()` —— **decode-only forward 不会覆盖 prefill 文件**。只 rank 0 写，与 TP=1 参照面一致（TP>1 时 rank 0 只有分片，无对应参照）。
  **未覆盖项（设计决定，非遗漏）**：`mlp.shared_expert.gate_up_proj`（5,1280）与 `mlp.shared_expert.act_fn`（5,640）sglang 有 dump、KsanaLLM 没有——它们在 `TwoLayeredFFN` 内部，该模块与其它模型共用，插桩代价外溢；同一分支由 `down_proj` 覆盖。唯二的豁免仍是 layers 5/7 的 `mlp.experts` bf16 router 边界平局，脚本按行点名、不隐藏差异。

- **对拍算子序列 / 覆盖集依据 / 测试清单进展已成文（2026-09-17，新增 `tools/qwen4_exp_sglang_parity/PARITY_PLAN.md`）**。按 `ksanallm-model-adaptation` skill 的 `references/verification.md` §3.4-3.5 补齐此前只有结果、没有「算子对序列 + 计划 + 进展」的缺口。内容三块：① **21 对算子按前向序**列出 sglang dump 名 ↔ KsanaLLM 张量，标出两对不是张量对张量（`qkv_proj` 由四个 GEMM 重组、`linear_attn.{attn,norm}` 秩不同需 reshape）；② **每个算子取跨层最差值**的进展表（73/73 通过，数据由 `compare_layers.py` 对既有 dump 离线复算，未重跑引擎），并显式写出 `mlp.experts` 的 `rel=0.15625 / cos=0.99630785` 只出现在 layers 5/7 的平局行、剔除平局行后最差为 layer 3 的 `rel=0.0447761 / cos=0.99916726`；③ **§4.1-4.5 测试清单逐条 done/partial/not-run**。
  **覆盖集口径**：文档对本模型的推荐 N=4，实测用 N=8，是严格超集——多覆盖 1 个 full-attention 层（3 与 7 两个）与 3 个 GDN 层。取 8 的理由写在文中：单个 full-attention 层无法区分「系统性错」与「个别层不巧」，而 `qkv_proj` 交错与 `attn` 门控前后这两个坑正是靠两层同时复现才判定为口径问题、不是精度问题。
  **清单缺口（照实记录）**：`batch_prefill` 的 `batch=[1,2,4] × seq=[8,32,128]` 组合扫未跑（只跑过单请求多长度）；`tp_4_vs_tp_1_consistency` 未跑；`tp_2 / tp_8 vs sglang` 仅为 torch 参考链口径，sglang 口径只有 TP=1（module 侧 dump 只写 rank 0，TP>1 时 rank 0 只有注意力头分片，无单张量参照）；**MTP 两项全未跑**（config 有 `mtp_num_hidden_layers = 1`，是本模型唯一无验证证据的结构分支，且截断 checkpoint 已去掉 MTP 权重，需独立 fixture，非本 harness 可扩展）。
  **量化口径更正（本次核对新得）**：`modules_to_not_convert` 有 **943 条**，把除 routed experts 之外的一切都留在 BF16（注意力投影、indexer、整个 GDN 块、router gate、shared expert、全部 hyper-connection 权重、PLE、embedding、`lm_head`）。故本 checkpoint 天然是混合量化：21 对算子里 pair 19（`mlp.experts`）是 FP8 blockwise 路径，pair 1 与 7-18 是 BF16 路径，每层同时覆盖两侧 ⇒ §4.3 的 `fp8_blockwise_allclose` 与 `mixed_quant_allclose` 均已覆盖，`fp8_per_tensor` / `w4a8` 不适用（`weight_per_tensor: false`）。
  **与文档流程的三处有意偏离（写在 PARITY_PLAN.md §5）**：① dump 代码**不删**——文档把插桩当临时代码，这里是提交进仓库、由 `QWEN4_EXP_DUMP_DIR` 环境变量 opt-in，不设变量时每个调用点都是 no-op，生产零代价、改动后可随时复跑；② 截断 checkpoint 目录**保留**——重做要拷 81.3 GB，且 `ref/` 冻结的 sglang 参照只对这个目录有意义；③ 判定门在文档阈值之外**多加 cos ≥ 0.999**，任一轴都不比文档松（文档 FP8 blockwise 为 `atol=rtol=5e-2`，本门 `rel≤0.05 or abs≤0.02`）。权重截断用的是文档推荐的「方案 B」（改 `num_hidden_layers`、多余张量由 loader 忽略）。

- **LM head 与采样路径已覆盖，且验证中量出 hc-mix 非确定性的实际带宽（2026-09-17 晚，非验收项）**。新增 `tools/qwen4_exp_sglang_parity/compare_generation.py`：同一固定 prompt 走两边 greedy，逐位比对 token id；这是本 harness 里**唯一覆盖 LM head 与采样器**的检查（其余全部止于 logits）。
  **结论：模型侧无需任何改动，该路径本已完整可用**。证据：① `lm_head.weight` 在截断 checkpoint 的 index 里（24895 个 key）；② 原生 `/generate` 返回 `output_token_ids`，`tokenizer.decode(ids)` 与返回的 `texts` 自洽，`input_token_ids == [760, 6511, 314, 9338, 369]`；③ 5-token prompt 上两引擎前 8 个 greedy token 完全相同 `[91292, 30311, 60751, 239217, 25820, 65138, 54000, 225110]`，首个不同位置由脚本在**两边上下文逐字节相同**处重查：sglang 给自身选择 `-9.012657`、给 KsanaLLM 的选择 `-9.075157`，差 `0.062500` logprob = 一个 bf16 ulp ⇒ 该位置两种答案都对，不是分歧。
  **实测出的一处真实限制**：KsanaLLM 自身对 **5–16 行的 prompt 生成的 greedy 输出 run 间不唯一**。同一 16-token 请求两次调用得到不同续写，其中一次提前 EOS；同一 5-token 请求 4/4 稳定。根因不是 LM head 也不是采样器，而是 **fused hc-mix kernel 的 fp32 `atomic_add`**（`hc_mix_triton.py` 的 phase A 把 k 分片部分和按 CTA 完成序累加进 `t_raw`）。用同一 `/forward` 重复并按 79 个 dump 文件逐个 diff 定位（8 层 / TP=1）：rows=5 六次重复中 2 次与首轮不同（各差 23/79 个 checkpoint），rows=16 两次重复中 1 次不同（差 69/79）。**前向序上第一个开始不同的 checkpoint**：rows=16 是 `model.layers.0.mlp.gate`（8192 个元素中 4 个，`max|diff|=0.00195312`，恰好一个 bf16 ulp）；rows=5 是 `model.layers.5.mlp.gate`（2560 中 1 个，同一个 ulp），layers 0–4 在所有重复里逐位相同。抖动落在 router logits 上，而 512 个里第 10/11 名在 bf16 下贴边（-4 附近间距 0.03125），一个 ulp 即翻专家 —— **即 layers 5/7 早就被 router-tie 规则豁免的同一个机制**，不是新的失效模式。
  **对 73/73 结论的影响：无**。两个不同的 5 行抽样都跑了全量判定门，**双双 73/73 + router 8/8**；两者互相差 23/79 个 checkpoint，但各自都在 sglang 容差内 ⇒ 73/73 不依赖抓到哪一次抽样。（此前"79/79 逐位相同"的那次复跑是抓到了同一侧抽样，不能当作确定性证据。）**决定不改**（与上一条同）：改 `rows <= 4` 是放弃融合快路换确定性、改 kernel 会使既有对拍失效，属性能取舍而非正确性修复，故只记录不落地。已写进 `PARITY_PLAN.md §6` 与 harness README 的 Caveats。

- **单测看板两处红灯已修复（2026-10-16，测试侧改动，非模型改动）**。18 个 target 的看板（`rdma_build2/run_tests_ksan72_fresh.sh`，`KSANA_TRITON_KERNEL_PATH=/tmp/ksan72_kern`）此前有两个 target 为红：`qwen4_exp_dispatch_test` `rc=134`（CUDA illegal memory access）、`model_input_test` `rc=1`（9 个用例全部 `thrown in SetUp()`）。修复提交 `5a4268fb6`，只动两个测试文件，模型与 kernel 代码零改动；修复后看板 **18/18 全绿**。
  **① `qwen4_exp_dispatch_test rc=134` 的根因在 fake 权重布局，不在 hc-mix，也不在 GDN**。日志最初指向 `_hc_mix_persistent_kernel`（已证伪：cubin 在位、`ROWS=16` 与 `kRowsPad=16` 相符、workspace 20492 字节与日志一致、`LayerWorkspaceManager` 原地复用）；加 `CUDA_LAUNCH_BLOCKING=1` 后改指 GDN `chunk_h`；最终由 `compute-sanitizer --tool memcheck` 定名真凶：`InvokeOptiSigmoidKernel<__nv_bfloat162>`，434 个 error，host frame 为 `activation_layer.cpp:72`（`SigmoidLayer::Forward`）经 `qwen4_exp_model.cpp:371`。根因是 `csrc/models/base/fake_weight_for_test.h` 的 `FakeMoeLayersWeight` 按 HF 原始形状建了 `.mlp.shared_expert_gate.weight` = `{1, hidden_size}`，而 `MatMulLayer` 走 `CUBLAS_OP_N`、输出形状取自 `weight.shape[1]`（`matmul_layer.cpp:67,75`），于是 gate GEMM 产出 `{num_tokens, hidden_size}` 而非 `{num_tokens, 1}`，GEMM 与其后的原地 sigmoid 双双越过 `share_gating_buffer_`（`qwen4_exp_model.cpp:465-466`，只有 `{max_token_num, 1}`）。生产侧 weight loader 本就把该张量 `Permute2D` 成 `[hidden, 1]`（`qwen3_5_moe_weight_loader.cpp:448-460` 的 `need_permute` 名单），故 fake 权重改为 `{hidden_size, 1}` 对齐生产布局。
  **为什么只有 dispatch 这一个 target 崩**：两个虚拟 config 的唯一差异是 `"ple_layer_ids": [2]`。PLE 多申请缓冲、改变分配布局，同一处越界在该布局下落到未映射地址（致命），在 `qwen4_exp_test` 的布局下落到已映射地址（静默）。sigmoid 是**写**操作（`data[index] = ...`），所以它还会踩坏 `share_gating_buffer_` 之后的邻居显存——这正是异步报错最终落在 GDN `chunk_h` 上的原因。`InvokeSigmoid` 的 grid 计算本身无误（`grid = ceil(size/256)`、block 128 线程、守卫 `index < size/2`），无需改 kernel。
  **定位方法沉淀**：`compute-sanitizer` 的 `by thread (64,0,0) in block (17,0,0)` 可直接换算出越界下标 `17*128 + 64 = 2240`，守卫 `index < size/2` 既然放行，则 `size ≥ 4482`，与期望的 `{num_tokens, 1}` 矛盾——这个不等式就是定位 `weight.shape[1]` 错的决定性证据。memcheck 是「报告并继续」语义，进程仍以 0 退出，所以必须读 `ERROR SUMMARY` 而不能只看退出码。
  **② `model_input_test rc=1` 的根因是 yaml 指向 CI 专用路径**。`examples/llama7b/ksana_llm.yaml` 的 `model_dir: /model/llama-hf/7B/` 在开发机不存在（`ls -ld /model` 返回 `No such file or directory`），链路为 `model_loader_utils.cpp:23` 的 `"The directory %s is not exists."` → `environment.cpp:362` 的 `KLLM_CHECK_WITH_INFO(base_model_config_ != nullptr, "Failed to create BaseModelConfig.")`，在 `SetUp()` 内抛出，9 个用例全部未进入 body。修法照搬同目录既有先例 `model_input_cur_pairs_test.cpp:31-74`：fixture 往每测试独立的临时目录写一份最小 llama `config.json`，作为 `ParseConfig` 的 `model_dir_override` 传入（`environment.h:100-102`），`TearDown` 删除该目录。**刻意不做**的两件事：不创建 `/model/llama-hf/7B/`（开发机不该依赖 CI 路径），不改共享 yaml（20 多个测试文件共用）。
  **回归面已验证**：fake 权重的消费者中，`qwen3_5_moe_test` 跑真实 shared-MoE 前向，看板上 `rc=0 [ PASSED ] 1 test.`——这是新布局正确的正面证据；`glm5_next_model_test`（不在看板清单内）另跑 `[ PASSED ] 6 tests.`（EXIT=0）；`simple_decoder_layer_test` 在本 build 配置下未生成二进制，未跑。

## C. Integration 测试结果【通过】

### C.1 TP=2 smoke（2026-09-11，commit `1e79842dd`）

- 配置：`spec/models/TAPD-1070131059137943216-qwen4-exp-flash-next-fp8/integration-smoke/qwen4_exp_tp2.yaml`（tensor_para_size=2，block_token_num=64，KLLM_MAX_DEVICE_BLOCKS=512），服务端口 7795。
- 结果：warmup（64-token prefill → 多轮 decode → 128-token prefill → decode）全链路通过；`/v1/chat/completions` 请求端到端返回（finish_reason=stop，无崩溃）。
- **遗留：输出乱码**（greedy 下亦然），说明机制层（调度/KV/decode 循环/采样）OK，前向数值有 bug；怀疑面：FP8 线性/MoE、GDN、hyper-connection、QSA 注意力。待 B3 golden 对拍定位。
- smoke 期间定位并修复的 bug（均已入 commit `1e79842dd`）：
  1. PLE grouped rmsnorm 权重索引越界（QSA q/k norm 为 [head_dim] 共享权重，需 broadcast）。
  2. MixAndRunBaseLmHead 与 CommonModel::LmHead 的 hidden_buffer_0 嵌套获取（TensorBufferScope 拒绝重入）。
  3. `_hc_mix_persistent_kernel` grid barrier 计数器未清零导致 decode 死锁（workspace 非零初始化）。
  4. QSA 使用 `atb_kv_cache_base_blk_ids` 时未除回 flat ATB id（= raw × layer_num × 2），compressed-K 写址越界非法访问。
  5. QSA decode FA3 varlen 内核非法访问（packed K 行跨 tile 后触发），改走 FA2 (vllm v2.6)。
- 备注：调试期间曾误判 fault 位于 layer 43 的 index_k_compress（根因即 #4）；`cuda-gdb` 在本容器不可用，定位靠 per-launch sync 门（临时代码，已清理）。

- 目标：TP=1 加载真实 checkpoint `/data1/models/Qwen3.8-Flash-Next-FP8`（HF `Qwen4ExpForConditionalGeneration`，48 层 GDN:FA=3:1，FA 层 3,7,…,47 共 12 层走 QSA 稀疏路径）。
- 已就绪物料：
  - smoke yaml：初版 TP=1（block_token_num=16）已被 TP=2 版取代，最终版见 `integration-smoke/qwen4_exp_tp2.yaml`（同目录含启动脚本 `launch_plain.sh`）。
  - `python/ksana_llm/arg_utils.py` 已加 `qwen4_exp` fallback（transformers 无该 config class，与 hy_v3 同法，commit `29ff5b7c9`）。
- 已验证的前 9 秒（首次运行 2026-09-11 10:26）：
  - python 侧 config 解析通过：`Qwen4-Exp config parsed: hc_count=4, hc_lowrank=320, …, qsa_enable=true, indexer_budget=2048`。
  - weight loader 链启动，`attn_hyper_connection.*` 等 replicated key 的 Qwen3.5-MoE loader 告警属链式流转预期（Qwen4Exp loader 承接）。
  - 9.019s 时 `cudaMalloc` OOM——GPU 被外部容器占满，非代码失败。
- 待 GPU 空闲后观察点：`Qwen4ExpModel QSA enabled: fa_layers=… num_blocks=… max_blocks_per_req=…`、`Qwen4-Exp QSA postprocess: unpacked 12 FA layers`（fused q_proj 拆门控 + Permute2D）、无 weight binding miss、服务端口可受理请求。

### C.2 逐层 golden 对拍（2026-09-12，服务端 dump vs 纯 PyTorch 参考）

方法：`QWEN4_REF_DUMP` 环境变量开启服务端逐 stage dump（5-token probe prefill："The capital of France is" → ids [760, 6511, 314, 9338, 369]），与 sglang PR#36497 数学推导的纯 PyTorch 参考（`/data1/xingjinglu/rdma_build/generated/qwen4_exp_ref/qwen4_exp_ref.py`）逐层逐 stage 对拍。对拍脚本在 `~/.claude/jobs/81fb04aa/tmp/`（check_tail.py / check_qsa3.py / check_full_model.py）。

**本轮定位并修复的 bug（4 个）：**
1. **GDN gating 激活错误**：`output_gate_type` 配置为 sigmoid，实现硬编码 swish/silu。按配置打通（GdnConfig→GdnAttentionLayerParameters→RMSNormGated kernel `ACT` key），并生成缺失的 sigmoid cubin。sigmoid 残差 0.11（bf16 噪声），确认修复。
2. **PLE 容量判断读被污染的 view shape**：`BuildPleContext` 用 `batch.token_ids_i64.shape[0]` 判容量，但该 shape 每 forward 被改写为实际行数 → 1-token warmup 后所有更大 prefill 静默跳过 PLE。改为显式分配容量字段 `ctx.rows_cap / ctx.req_cap`。
3. **PLE fp8 gather 的 scale dtype**：kernel 按 bf16 读 weight_scale，实际 loader 物化为 FP32 → scale=0 → PLE 输出全零。kernel/decl/launcher/实例化/call-site 全链改为 dtype 感知读取。
4. **QSA o_proj 以 3D 输入进 GEMM**（乱码的最后根因）：`gated` 以 `[rows, heads, head_dim]` 3D 视图传给 `MatMulLayer`，其 `k = input.shape[1]` 取到 heads(12) 而非 3072 → o_proj 输出完全错误。改为 2D 视图 `[rows, heads*head_dim]` 后 o_proj 对拍 0.0018（bf16 噪声）。

**已验证为正确（vs 纯 torch 参考，bf16 噪声量级）：**
- L0 GDN 全链（权重/conv/l2norm/g/beta/chunk 链/RMSNormGated(sigmoid)/out_proj）；
- hyper-connection ForwardMix + ForwardCombine（hc_combine CUDA kernel）全层 ✓；
- PLE 全链（hash ids 位级一致、fp8 表 gather、scale、key/value proj、grouped norm、gate 链、dilated conv）；
- MoE（router/512 experts/shared expert/sigmoid gate）L0–L36 全层 ✓；
- QSA L3 全链：attn-hc mix、q/k/v proj + Gemma q/k norm + partial NeoX rope (rotary 64, theta 1e7)、sigmoid output gate、indexer topk（5-token 下覆盖全部 causal 位置）、sparse GQA、o_proj（修复后）；
- 最终 hyper_connection_mixer + lm_head：server 首 token 与 `lm_head(mixer.mix_forward(lm_hcin))` top-1 一致；
- **48 层全链 torch 对拍（check_full_model.py）**：embedding→48 层（GDN/PLE/QSA/MoE）→mixer→lm_head 全 stage 对拍。L0–L36 全部 stage 差异落在服务端自身 run 间噪声带内（runA vs runB 同构建两次启动的 mix 差异 0.25–0.68，torch vs server 为 0.27–0.60，同量级）；L37 MoE router 三条轨迹（serverA/serverB/torch）全部各自翻转到不同专家集合，属近贴边混沌，非实现偏差。**torch 48 层全链 top-1 = ' Paris'**（logit 16.5，对次名余量 2.2）——模型语义正确；server 轨迹因 L37 翻转进入另一分支（top1 logit 从 16.5 掉到 7.7，混沌级联的特征）。
- **decode 路径逐 stage 对拍（check_decode.py，2026-09-12）**：以 runB 首 decode 步（seq len 6，valid_counts=6，喂入 token 116925 '要先'，embedding 位级命中）做逐层 pinned 输入对拍，**全部通过**：
  - GDN decode 递推（conv 尾窗 + 单步 state 更新）：L0 0.0024 / L1 0.0069 / L2 0.0011；
  - PLE decode（n-gram hash 窗口跨 prefill/decode 边界、fp8 gather、gate、dilation-3 conv 跨步 taps）：并入 L1 全层 0.0069 ✓（注：`l{L}_hcin` dump 点在 PLE 注入**之前**，PLE 输出加在 L1 层输入上）；
  - QSA decode：q（norm+rope pos5）0.027/0.039（双 rank）、6 位置全量 GQA attention 0.003、topk 展开恰为 [0..5]（短序列下 indexer 覆盖全部位置）、o_proj+MoE+combine 全层 0.0015 ✓；
  - L4+ decode 层复用同一组 kernel（GDN/QSA/MoE decode 路径），无新增代码路径，且状态受 L37 级联噪声支配，不具可对拍性。

**遗留（非 bug，记录在案）：**
- **现象**（保留原始观测）：greedy 输出 run 间不唯一——"The capital of France is" 首 token 在 should/_compress/要 之间波动，均为近贴边 top-1；当时测得 L37 MoE router top-10/11 边界 margin 仅 0.0005–0.008。
- **原归因已于 2026-09-17 实测更正**：原文记该波动由 `_hc_mix_persistent_kernel` phase A 的 fp32 `atomic_add` 到达顺序（run 间 1-ulp）经上述近贴边 router 级联所致。实测（`tools/hc_mix_determinism_probe.py`）表明：累加器确实 run 间必差（数个 fp32 ulp），但**该 kernel 的可见 bf16 输出在 rows≤4 逐位相同**（rows=1 累计 99 次启动 0 差异），而 bs≤4 decode 正是 rows≤4（`hyper_connection_layer.cpp:139`）；prefill rows>16 则完全不在此路径上（走 `hc_mix_unfused.cu` 三个无 atomic、定序归约的 kernel）。**输出逐位相同的 kernel 无法扰动 router**，故原因果链在本任务形状上不成立。该机制在 **rows≥8 的 decode**（如 bs≥8）上实测存在（rows=16：32/49 次启动有差异，差整 1 个 bf16 ulp）。**历史那次波动的替代归因本轮未重建**（原对拍的临时插桩已在提交前清除，重建需整轮端到端复跑）。**决定不做确定化改造**，理由与量化代价见 §B「hc-mix 非确定性」与 `1-change-plan.md §H.5-5`。
- decode 步 token 间同样存在波动；decode 路径已做逐 stage 对拍（见上，L0–L3 pinned 全通过），L4+ 与 prefill 同理受 L37 级联支配。
- decode 步 token 间同样存在该噪声引起的波动；decode 路径已做逐 stage 对拍（见上，L0–L3 pinned 全通过），L4+ 与 prefill 同理受 L37 级联支配。
- TEMP(golden-compare) / TEMP(tp8-debug) 插桩**已全部清除**并重建验证（`qwen4_exp_model.cpp` 的 `Qwen4RefDumpRaw` 与两处调用、`qwen4_exp_weight_loader.cpp` 的 kvrepl dump 块、`custom_all_reduce.cu` 的 `[ALLREDUCE-UNREG]` 回溯、`gemm_wrapper.cu` 的 `[GEMM-FAIL]` 回溯）。上述 bug 修复为正式代码改动保留。（`qsa_attention.cpp` / `gated_deltanet_*.cpp` / `linear.h` 无插桩。）

### C.3 TP=8 验收（2026-09-14）—— 通过

配置：`tensor_para_size=8` + `expert_para_size=8`（EP=8 ⇒ 512 experts / 8 = **64 experts/卡**）、`block_token_num=64`、`max_step_tokens=max_token_len=1024`、`KLLM_MAX_DEVICE_BLOCKS=200`、`MULTI_STREAM=0`、`SELECT_ALL_REDUCE_BY_SIZE=1`。启动脚本与 yaml：`~/.claude/jobs/81fb04aa/tmp/launch_tp8_final.sh` + `qwen4_exp_tp8.yaml`，端口 7795。

**E6 加载不 OOM**：8 卡各驻留 29,404 MiB（≈28.7 GiB），全程无 cudaMalloc OOM。

**F7 总参数聚合**：checkpoint 索引实测 152,089 个张量 ⇒ **180,007,507,860 参数（180.008 B）/ 185,502,232,570 B（185.5 GB）**，与 `model.safetensors.index.json` 的 `metadata.total_size` 逐字节一致。分项：MoE+hc 121.74B、PLE 51.23B、GDN 2.09B、MTP 2.61B、embed+hc-mixer 0.64B、lm_head 0.64B、FA/QSA 0.62B、visual tower 0.45B（非视觉部分 179.56B）。需求单写的「176B」是模型名义规模，**实测 checkpoint 为 180.008B**（差异来自 PLE n-gram 表 51.2B 与 MTP 2.6B 的计入口径），本报告一律按实测值记录。

**E2/F6 前 8 层逐层 allclose 对拍**：5-token probe（`The capital of France is` → ids [760, 6511, 314, 9338, 369]）走 `/v1/embeddings`（prefill-only，保证 dump 的最后一次前向即 probe prefill，dump 文件恰为 5 行 × 10240），与纯 torch 参考链（`generated/qwen4_exp_ref`）逐层比较（脚本 `check_chain8.py`，阈值 0.35，结论 `CHAIN OK`）：

| 边界 | L0 (embed) | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 |
|---|---|---|---|---|---|---|---|---|---|
| max&#124;diff&#124; | 0.00000 | 0.00304 | 0.00310 | 0.00407 | 0.00524 | 0.00722 | 0.01206 | 0.01101 | 0.01051 |

- 每层 **8 个 attn-TP rank 的 bank 两两 `rank spread = 0.00000`**（每层末尾 all-reduce 后各 rank 应位级一致）。
- worst = 0.01206（L6），bf16 噪声量级，远低于阈值。

**KV 头复制（TP=8 专属语义）**：`check_kvrepl.py` 检 layer 3 的 `k_proj`/`v_proj`：rank 0–3 → kv head 0、rank 4–7 → kv head 1（`num_kv_head_replicas = 8/2 = 4`，`shard_id = kv_tp_rank/4`），8 个 rank **全部 bitwise 相等（maxdiff=0.0）** 且与 checkpoint 对应行一致 ⇒ **KV REPLICATION OK**。

**端到端**：greedy `The capital of France is` → ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome.`（16 token，`finish_reason=stop`）。

**QSA 越界修复的直接证据**：完整 16 步 warmup（64,128,…,1024 token，`context_rows` 最大 1024）全部零 `illegal memory access`、零 `CUBLAS_STATUS_INTERNAL_ERROR`。

**本轮修复的 4 个 bug（均为正式代码改动，TP≥8 路径专属）：**

1. **`QsaPackedKv::Ensure` 冻结 V → 越界写（崩溃根因）**：`packed_ctx` 是唯一 `with_v=true` 且 `need` 会随 prompt 增长（64→128→…→320 行）的池，而 `Ensure` 只增长 K、不重分配 V，V 停在首次前向的 64 行 × 512B = 32,768B；`QsaGatherContextKv` 按 `context_rows` 写 320 行 = 163,840B ⇒ 越界写 128KB，稀疏 kernel `_sparse_gqa_chunk_prefill` 随之越界读。每步 warmup 超界 +32KB，第 5 步（320 token）撞进未映射 VA 触发 fault（8 rank 中 7 个 fault、1 个幸存 = 典型 heap-overrun VA 抽签）。定位链：dump 文件字节数正确但**全零** ⇒ sticky CUDA error 必在该 dump 之前 ⇒ 结合纳秒级 mtime 收敛到 layer 3（QSA）；`CUDA_LAUNCH_BLOCKING=1` 下 `cuLaunchKernelEx` 直接报出 kernel 名与 `grid_x=320`。修复：`Ensure` 同时比较**行数与行宽**，V 与 K 一同重分配。
2. **PLE 全表 all-reduce 走了未注册缓冲的 custom 路径**：`scratch.embeddings` / `ple_output` 都不是 custom all-reduce 唯一注册的那个 buffer（该实现只接受自有注册地址，否则抛 "buffer address ... is not registered!"）。TP=2 时该调用恰好被 TRT 层（阈值 5MB，接受任意指针）吸收；TP≥8 时 TRT 层不建（`kTrtReduceThreshold` 分支只在 tp_size∈{2,4} 时创建），落到 custom 分支即抛异常。修复：`TpCommunicator::AllReduce` 增加 `use_custom_allreduce` 开关，PLE 处显式置 false 走 TRT/NCCL。
3. **GDN 惰性 cubin 生成目录 ≠ wrapper 解析目录**：wrapper 只从 `$KSANA_TRITON_KERNEL_PATH/triton_kernel_files` 的**子目录**取产物，而 `gen_gdn_cubins.py` 的 OUT 解析顺序是 env → `<repo>/build/triton_kernel_path.txt` → `~/.cache`；out-of-tree 构建（仓库根下无 `build/`）退化成 `~/.cache` 平铺目录 ⇒ 生成成功但永远扫不到，首次触达某几何即抛 "Failed to find triton kernel artifact"。修复：`EnsureGdnCubins` 把 wrapper 已选定的目录反推为 `KSANA_TRITON_KERNEL_PATH` 前缀传给子进程，强制两边同树。
4. **PLE shard 合并峰值 = 2× 表大小 → TP=1 OOM**（详见 C.4）：`MoveToDevice` + `AutoMergeWeight` 要求各 shard 与拼接结果同时在卡上。修复：整块分配目标表，逐 shard 从 host 直接拷进自己的行区间。

### C.4 TP=1 验收（2026-09-14）—— 通过

`tensor_para_size=1` + `expert_para_size=1` ⇒ **512 experts 全量落单卡**，PLE 表不分片（128 个 shard 全部落在 rank 0）。单卡放不下完整 180B checkpoint（PLE 整表 320001536×160 bf16 = 51.266 GB，加上 MoE 121.7B 权重后 ≈ 240GB），故按 0-clarification 的口径用**裁切模型**做逐层验证：`model_tp1_8l` = 完整 checkpoint 的 layer 0–7 子集（另保留 embed / PLE / final norm / lm_head，去掉 MTP），24895 个张量、138 个 PLE key（含 **全部 128 个 shard**）、实占 81.3 GB。裁切与全模型逐字节同源，因此复用同一套 torch 参考链。

配置：`KLLM_MAX_DEVICE_BLOCKS=32`、`max_step_tokens=max_token_len=1024`、GPU0 单卡。脚本/yaml：`launch_tp1_8l.sh` + `qwen4_exp_tp1_8l.yaml`，端口 7796。

**E6 加载不 OOM**：修好 PLE 合并路径（下述 bug 4）后，rank 0 打印 `merged shards [0, 128) into ...ngram_embedding.weight (320001536x160, global rows [0, 320001536))`，GPU0 峰值 **85,833 MiB**（未修复前在 11:14 / 11:18 两次撞死在同一处 `cudaMalloc`：`CUDA runtime error: out of memory ... nvidia_device.cpp:111`）。

**E2/F6 前 8 层逐层 allclose 对拍**：同一 5-token probe（`The capital of France is` → ids [760, 6511, 314, 9338, 369]），同样走 `/v1/embeddings`（prefill-only），`check_chain8.py` 结论 **CHAIN OK**（裁切模型无 layer 8，其 L8 边界 = 最后一层输出 = `lm_hcin` dump，已在检查脚本输入目录中按别名对齐）：

| 边界 | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 |
|---|---|---|---|---|---|---|---|---|---|
| TP=1 max&#124;diff&#124; | 0.00000 | 0.00286 | 0.00281 | 0.00308 | 0.00294 | 0.00389 | **0.01206** | 0.01101 | 0.00968 |
| TP=8 max&#124;diff&#124; | 0.00000 | 0.00304 | 0.00310 | 0.00407 | 0.00524 | 0.00722 | 0.01206 | 0.01101 | 0.01051 |

worst = 0.01206（同为 L6），逐层与 TP=8 同量级（bf16 噪声），远低于阈值 0.35。**TP=1 与 TP=8 两个方向的逐层对拍均通过**，满足验收条件。

- TP=1 无 rank 概念，故 `rank spread` 恒为 0；两方向在 L6–L8 的 diff 完全重合（0.01206 / 0.01101），说明残差主链的数值偏差与并行切分方式无关，来源是 bf16 累加顺序。
- 端到端：TP=1 服务同样正常返回 embedding；未做长 greedy 生成（本机只有裁切 8 层，语义生成无意义）。

**`QsaPackedKv::Ensure` 修复在 TP=1 下的回归验证**：完整 16 步 warmup（64→1024 token）零 `illegal memory access`、零 `CUBLAS_STATUS_INTERNAL_ERROR`。

**kimi_k3 同类隐患（同源，已于 2026-09-17 修复）**：`csrc/models/kimi_k3/kimi_k3_model.cpp:173` 的 `tp_comm_->AllReduce(moe_buffer_tensors, latent_buffer, ...)` 与 bug 2 同源，已加 `use_custom_allreduce=false`（落点 `kimi_k3_model.cpp:171-181`）。**原记录中"TP≥8 才触发"不准确：因 Kimi-K3 是 MLA 模型，TRT reduce 层在 TP=2 也不建，该隐患在 TP=2 即成立。** 静态闭环与端到端复现未达成的原因见 §B「`kimi_k3_model.cpp:173` 同源隐患已于 2026-09-17 修复」条、`1-change-plan.md §H.5-4` / `§H.5-9`。

### C.5 长上下文启动挂死：`KLLM_MAX_DEVICE_BLOCKS` 与 `max_token_len` 的配额关系（2026-09-18）

**现象**：把 `max_token_len` 从 1024 改成 2048 后，服务启动"长时间没反应"——进程在、端口不通、日志停在 warmup 之前。

**根因链**（全部经代码与实验双向确认）：

1. `max_token_len: 2048`；因 `split_fuse_token_num: 0`（默认），`schedule_config_parser.cpp:1206-1213` 把 `max_step_token_num` 重置为 `max_token_len` = 2048。日志：`Set max_token_len to 2048`。
2. `KLLM_MAX_DEVICE_BLOCKS=32` + `block_token_num: 64` + `launch_block_threshold: 2.0` ⇒ `schedule_config_parser.cpp:1504` 的 `usable_tokens = (32 - 2) * 64 = 1920 < 2048`，于是

   ```
   ERR| Since available device blocks are insufficient, max_step_token_num is reduced from 2048 to 1920
   WARN| Unable to support configured max_token_len (2048), max available context length is 1920
   ```

3. 启动 warmup（`inference_engine.cpp:662`）按 64 递增发起 `min(max_seq_len, 2048)` 以内的请求，共 32 条，最后一条正是 2048 token。
4. 该请求占不到 block。`PrefixCacheManager::GetRequestStepBlockNumber` 的 block 数是 `(L + block_token_num) / block_token_num`（`prefix_cache_manager.cpp:114`，比朴素上取整**多一块**）：1984 token 需 `(1984+64)/64 = 32` 块 ≤ 32 可准入，2048 token 需 `33` 块 > 32 被拒。
5. `inference_engine.cpp` 的 `req->waiter->Wait()` **无超时** ⇒ 启动永久阻塞，服务一直不 ready，调度器持续打印 `waiting_req_num=1`。

**判定式**：配置要支持 `max_token_len`，须

```
KLLM_MAX_DEVICE_BLOCKS >= ceil(max_token_len / block_token_num) + launch_block_threshold
```

本例 = `32 + 2 = 34`。

**实验对照**（同一 8 层截断 checkpoint、TP=1、同一 yaml 仅改 `max_token_len: 2048`、同一张卡，仅 `KLLM_MAX_DEVICE_BLOCKS` 不同）：

| blocks | `max_step_token_num` | 执行器实跑的 prefill 长度 | warmup 结束 | 调度器 |
|---|---|---|---|---|
| 32 | 被降为 1920 | 64, 128, …, 1920, **1984**，无 2048 | **否**（`End to do warmup run` 计数 = 0） | 持续 `waiting_req_num=1, free_block_num=32` |
| 34 | 2048（无降级日志） | 64, 128, …, 1984, **2048** | 是（87.461s → 97.139s） | `waiting_req_num=0` |

34 块那一轮另发了一次真实请求：5 token prompt 正常返回 `[91292, 30311, 60751, 239217, 25820, 65138, 54000, 225110]`，1901 token prompt 正常返回 4 个 token。**最大上下文端到端可用**（warmup 那条 2048 token 请求走的是同一条准入路径）。

**失败的可见形态**是"最后一个成功的步长"而不是报错：32 块时执行器跑到 1984 就停住，2048 从未执行。

**通用结论已写入 `docs/ksana_env_guide.md`** 的 `KLLM_MAX_DEVICE_BLOCKS` 小节（含判定式、两条 parser 日志、`+1` 块的细节）。注意 `max_step_token_num` 会被重置为 `max_token_len`，所以只调低 `max_step_token_num` 不能绕开该约束。

## D. 环境信息【必填】

- 容器 `ksana-lxj-1`（docker de8f32a7…），Linux，Python 3.10（/data/miniconda3/envs/env-3.10），8x 97GB GPU（当前全被外部容器占用）。
- 源码 `/data1/xingjinglu/KsanaLLM-lxj` @ `29ff5b7c9`，build `/data1/xingjinglu/rdma_build`，sglang 参考 `/data1/xingjinglu/sglang`（PR #36497），cubin `/data1/xingjinglu/triton_kernel_files/qwen4_exp_qsa_triton/`。
- 工作区说明：验证在共享工作区 HEAD 上执行；auto-commit hook 可能以泛化 message 提交工作树（历史见 `d0548bb3a`）。
