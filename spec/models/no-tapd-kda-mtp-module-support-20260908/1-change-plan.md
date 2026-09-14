### A. 问题分析与方案总述【必填】

- 问题分析：当前分支已经形成“原 `mamba-state` 块布局 + 外层完整状态槽组”的 chain Verify 雏形，并新增了 `kda_committed_index` 请求字段。代码调研确认该字段不是超范围的临时 adapter 状态：`MtpDecoderAdapter::Verify` 在 executor 侧得到本轮 accepted draft 数，`ModelDriver::UpdateSamplingOutput` 在结果回传后恢复 scheduler 侧镜像，下一轮再经 `ScheduleOutput -> ExecutorRequestManager -> ModelBuilder -> ForwardRequest` 供 KDA AttentionMeta 选择 source state。两个发布点分别维护跨进程/线程的不同请求对象，不能删去任一侧。现有缺口是生命周期约束与测试不完整，同时 Builder/Layer 的校验和数值矩阵仍主要覆盖 `S=3、P=5` 的单轮样例。当前 `KimiK3DecoderLayer` 的 KDA 分支为空，目标模型没有 draft/NextN 层，配置解析还会在 `num_nextn_predict_layers==0` 时把 `mtp_step_num` 归零，因此仍不能把上述传播解释为 Kimi 整模型 MTP 可用。
- 方案总体思路：保留 committed-state 传播，并把语义固定为：令 `K=mtp_step_num`、`S=K+1`，上一轮存在 MTP draft 时发布 `accepted_draft_num` 作为零基候选版本 `[0,K]`；无 MTP draft 的单 token 后处理保留 bookmark，prefill/recompute 显式归 0。scheduler/executor 镜像通过既有 `GenerationResult.accepted_tokens`、ScheduleOutput full/patch/snapshot 和请求复制保持一致。KDA 状态仍使用每请求 `P=mamba_state_buffer.shape[1]` 个原样完整 `KDAStateLayout` block，仅 `[0,S)` 是本轮有效候选；AttentionMeta 映射 `slot*P+version`，NVIDIA Layer 执行 chain `causal-conv -> recurrent -> gated RMSNorm`，kernel 通过 runtime `state_slot_stride` 跨完整 block。验收由 Module/算子、metadata 和状态传播单测组成，不接入 Kimi 模型或服务 E2E。
- 方案取舍：不采用历史提交 `71217d2f` 的 conv/recurrent 双 arena 与 MTP 感知 Layout，因为它改变了 `KDAStateLayout` 尺寸、偏移和所有权契约；不新增 KDA 专用 SamplingOutput 字段，复用 `GenerationResult.accepted_tokens` 作为 executor 到 scheduler 的既有真源；不恢复 `KimiK3DecoderLayer` 的 production dispatch，也不新增 draft/NextN 层或 Cache snapshot/restore。这样既保留跨轮选择所必需的状态协议，又维持“Module/算子能力不等于整模型能力”的范围边界。

### B. 代码定位【必填】

#### Phase A：固化 committed-state 生命周期与范围栅栏

- `csrc/runtime/infer_request.{h,cpp}`、`csrc/runtime/executor_infer_request.h`、`csrc/runtime/forward_request.h` — 保留默认 0 的 `kda_committed_index` 于 scheduler request、executor request、incremental patch 和模型 forward request；注释统一为“当前请求 KDA 完整状态组内已提交的零基版本”。`InferRequest::ResetPrefillingTokens` 在首次 prefill/recompute 生命周期归 0，普通 decode 不自行清零。
- `csrc/runtime/speculative/mtp/mtp_decoder_adapter.cpp` — `MtpDecoderAdapter::Verify` 在调用 `DefaultFilterDraftTokens` 前记录“本轮是否有 MTP draft”；有 draft 时用其返回的 `accepted_draft_num` 更新 executor 镜像，无 draft 时保留原值。发布前做 `size_t -> uint32_t` 边界保护；不改变通用 generated/accepted token 语义。
- `csrc/engine/model_driver.cpp`、`csrc/runtime/sampling_output.h` — `ModelDriver::UpdateSamplingOutput` 在用下一轮 `gen_result.draft_tokens` 覆盖请求前记录旧 MTP draft 是否存在；有 draft 时用既有 `gen_result.accepted_tokens.size()` 更新 scheduler 镜像，无 draft 时保留原值。`GenerationResult` 已传输 accepted token 前缀，不新增 KDA 专用序列化字段；`sampling_output.*` 中与该协议无关的 include、注释或格式噪声恢复基线。
- `csrc/runtime/schedule_output.{h,cpp}` — `InferRequestSerializationSnapshot` 固化 `kda_committed_index`；full request 与 incremental patch 的 serialize/deserialize 均按同一 `uint32_t` 顺序携带它，构造 patch 时优先使用 launch 时 snapshot，避免异步序列化读到后一轮值。
- `csrc/executor/executor_request_manager.cpp`、`csrc/executor/model_builder.cpp` — `ExecutorRequestManager::UpdateInferRequest` 把 patch 值应用到 executor 镜像；`ModelBuilder::BuildForwardRequestFromInferRequest` 每轮复制到 `ForwardRequest`，不得缓存旧版本或由 kernel 反查 scheduler 状态。
- `csrc/runtime/speculative/mtp/mtp_decoder_adapter_test.cpp`、`csrc/engine/model_driver_test.cpp`、`csrc/runtime/infer_request_test.cpp`、`csrc/runtime/schedule_output_test.cpp`、`csrc/executor/executor_request_manager_test.cpp` — 补齐 accepted `0/mid/K`、无 draft 保留、prefill/recompute reset、full/patch/snapshot round-trip 和 patch 应用断言；两处发布结果必须对等价 fixture 得出相同版本。
- `csrc/executor/model_builder_test.cpp`、`csrc/executor/CMakeLists.txt` — 增加最小 `BuildModelInput`/forward request fixture，断言 executor request 的 committed version 原样进入 `ForwardRequest`；只验证字段复制，不启动 Kimi 模型或 GPU forward。
- `csrc/models/kimi_k3/kimi_k3_model.{h,cpp}` — 作为范围栅栏保持不变：不新增 `KimiDeltaAttention` 成员，不恢复 KDA production dispatch，不添加 draft/NextN 层。

Phase A 先把跨轮 source-version 真源和镜像同步固定下来；Phase B 才允许 AttentionMeta 消费该值。状态传播单测通过只说明内部协议成立，不提升整模型验收层级。

#### Phase B：定义并校验 KDA Verify metadata 与 Layout 兼容性

- `csrc/models/kimi_k3/attention_meta/kimi_k3_attention_meta.{h,cpp}` — 在 `KimiK3SharedAttentionMeta::Init` 分配 `state_group_indices_tensor`、`verify_cu_seqlens_tensor`，记录 `verify_tokens_per_request=S`；`mamba_state_buffer` 保持 `[slot_pool_capacity, P, original_state_block_size]`。当 `mtp_step_num>0` 时校验 `1<=K<=5`、`S<=P`，拒绝 RuntimeConfig 可见的 Prefix/Flexible Cache、P/D (`separate_prefill_decode`) 和其他 speculative method 组合；`mtp_step_num==0` 保持原单槽行为。
- `csrc/models/kimi_k3/attention_meta/kimi_k3_attention_meta_creator.cpp` — `KimiK3AttentionMetaCreator::BuildAttentionMetas` 每轮同时重置 source-state、destination-group、verify-cu-seqlens 三个共享 backing tensor 的 view cursor，确保多个 page bucket 不重叠。
- `csrc/models/kimi_k3/attention_meta/kimi_k3_attention_meta_builder.{h,cpp}` — `KimiK3PagedAttentionMetaBuilder::PrepareStateIndices` 仅接受 `q_seq_len==1` 或 `q_seq_len==S`；验证 `total_dp_input_ids_len==B*q_seq_len`、slot 已分配并落在 `mamba_state_buffer.shape[0]`、`version<S<=P`、`slot*P+version<=INT32_MAX` 及共享 view 容量。source 使用 `slot*P+version`，Verify destination 使用 request slot，`cu_seqlens` 生成 `[0,S,...,B*S]`；Flash/prefill 固定使用每组第 0 行并复用 reset 语义。
- `csrc/models/kimi_k3/attention_meta/kimi_k3_attention_meta_builder_test.cpp` — 覆盖来自 `ForwardRequest::kda_committed_index` 的 `0/mid/K` 映射、不同 q-len bucket 的 backing view、非连续/reorder slot 和全部失败条件；错误必须在 H2D/kernel launch 前包含实际值与允许范围。
- `csrc/cache_manager/cache_layout/kda_cache_layout_test.cpp` — 增加参数化 Layout snapshot：同一 model/pipeline 下分别设置 `mtp_step_num=0/1/3/5`，比较 `KDAStateLayout::GetBlockCacheSize`、逐层 conv/recurrent offset、inactive placeholder、recurrent dtype 和 nextn local-layer inclusion，覆盖 TP1/TP2。`kda_cache_layout.h` 与 `mamba_cache_layout.h` 不做功能改动。

#### Phase C：完成 chain Verify Layer 与 AOT ABI

- `3rdparty/LLM_kernels/csrc/kernels/nvidia/kda/fused_sigmoid_gating_recurrent.py` — 给 `fused_sigmoid_gating_delta_rule_update_kernel` 增加非 constexpr runtime `state_slot_stride`；Verify 读取 source full-state 和写 intermediate candidate 时均按该 stride 跨完整 block，decode 保持原 dense fallback。checkpoint store 前不得改变 source tile 的读取顺序，保证 source/destination 同 allocation 可别名。
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/kda/generate_kda.py` — `_generate_sigmoid_recurrent` 在 decode、verify-chain、verify-tree 生成调用中传入同一 ABI 槽，并在 `_runtime_arg_names` 期望列表中把它固定在 `cache_steps` 后；由现有 KDA MD5 机制触发 FP32/BF16 state artifact 重生成。tree artifact 仅维持共享 generator ABI，不代表 KDA Module 支持 tree。
- `csrc/kernels/nvidia/kda_kernel_wrapper.{h,cpp}` — 在 `KdaRecurrentUpdateParams` 增加 `state_slot_stride`，`InvokeFusedSigmoidGatingDeltaRuleUpdate` 的三种 artifact 参数数组与 generator 顺序完全一致；Verify-chain 取完整 block 的 element stride，`cache_steps` 取物理 `P`。压回当前分支的纯格式变化，只保留 ABI 所需语义 diff。
- `csrc/layers/kda_attention_layer.h`、`csrc/layers/nvidia/kda_attention_layer.cpp` — 增加 `KdaVerifyInputs`、`KdaAttentionLayer::ForwardVerify`、`RunVerifyConv`、`RunVerifyCore`；固定 `KdaForwardMode::kTargetVerifyChain`，先写每步 conv window，再写同版本 recurrent state，最后执行既有 gated RMSNorm。conv destination group stride 使用 `P*conv_state_slot_stride`，recurrent `cache_steps=P` 且 `state_slot_stride=ssm_state_slot_stride`。
- `csrc/layers/nvidia/kda_attention_layer.cpp` — `ForwardVerify` 在指针解引用/launch 前校验必需 tensor/state/output 非空，`2<=S<=6`、`P>=S`、`B>0`、`num_tokens==B*S`、source/group tensor 长度为 `B`、cu-seqlens 长度为 `B+1`、full-block stride 足以容纳本层 conv/recurrent segment，并检查所有 `size_t -> int` 转换不溢出；失败不静默回退 decode。
- `csrc/modules/attention/kimi_delta_attention.cpp` — `KimiDeltaAttention::Forward` 从原 block size 推导 BF16 conv 与 FP32 recurrent 的跨 block element stride；paged bucket 仅在 `q_seq_len==1` 走 `ForwardDecode`、`q_seq_len==S` 走 `ForwardVerify`，每段 view 用 `total_dp_input_ids_len` 推进 offset，并在结尾要求总 token 精确覆盖。其他 q-len/tree 模式在 Module 边界失败。

Phase C 只消费 Phase B 给出的 source line、destination group 和 cu-seqlens；kernel 不解析 request、accepted token 或 scheduler 语义。

#### Phase D：扩大数值与边界证据

- `csrc/kernels/nvidia/kda_kernel_wrapper_test.cpp` — 校验 recurrent runtime stride 的 C++ 参数顺序并实际加载 decode/verify-chain FP32-state artifact；H20/SM90a 所需 chain artifact 缺失时失败而非 skip，BF16-state artifact 作为生成配置兼容回归。
- `csrc/layers/nvidia/kda_attention_layer_test.cpp` — 把现有 `S=3、P=5` 用例扩成有限参数矩阵，联合覆盖 `S=2..6`、`P==S/P>S`、单/多请求、request group reorder、source version `0/mid/K`；用未使用 slot、group 和 block padding sentinel 检查无越界，并与逐 token decode 的 output/conv/recurrent state oracle 比较。
- `csrc/modules/attention/kimi_delta_attention_test.cpp` — 扩展 `VerifyThenSelectedDecodeMatchesSequentialOracle`：同一 prefill state 下连续至少三轮 Verify，覆盖 `0 -> mid -> K` 与 `K -> 0 -> mid` 选择、Verify 后转普通 decode、普通 decode/Verify 混合 page bucket、非连续 slot/batch reorder，并覆盖 TP1/TP2 local-head shape。全量 `S=2..6` 放在显式 P/S 的 Layer 参数测试，Module 至少保留一个 `P>S` 代表配置。
- `csrc/modules/attention/kimi_delta_attention_test.cpp` — 重跑原 low-rank/full-rank prefill、chunk prefill 和单 token decode，用 `mtp_step_num=0` 证明普通路径未回归。

### C. 调用链影响【必填】

- `MtpDecoderAdapter::Verify` — 调用 `DefaultFilterDraftTokens(ExecutorInferRequest)` 后立即更新 executor 镜像；`ModelRunner::HandlePostprocess` 再把 `spec_state.accepted_tokens` 放入既有 `GenerationResult`。这是本轮执行侧状态，不能由 scheduler 写入替代。
- `ModelDriver::UpdateSamplingOutput` — 消费 `GenerationResult.accepted_tokens` 并更新对应 `InferRequest`；它维护 scheduler 镜像，供下一次调度快照使用。两处发布逻辑的共同前置条件都是“被替换前的旧 request 含 MTP draft”，结果都等于同一 accepted prefix 长度。
- `ScheduleOutput::LaunchScheduleOutput` / `ScheduleOutputParser::{SerializeScheduleOutput,DeserializeScheduleOutput}` — scheduler 的 `InferRequest` 通过 launch snapshot、full request 或 incremental patch 变成 `ExecutorInferRequest`；分布式路径走 positional packet，本地路径仍需保持两个对象语义一致。
- `ExecutorRequestManager::UpdateInferRequest` / `ModelBuilder::BuildForwardRequestFromInferRequest` — patch 更新 live executor request，ModelBuilder 每轮复制到 `ForwardRequest`；`KimiK3PagedAttentionMetaBuilder::PrepareStateIndices` 最终读取该值并计算 `slot*P+version`。
- `KimiK3AttentionMetaCreator::BuildAttentionMetas` — 调用方为 `ModelInput::PrepareInputInfo`，page buckets 随后由 `ModelInput::PrepareDecode` 调用 Kimi Paged builder；共享 tensor cursor 的修改影响同一 forward 内所有 Kimi page bucket，但不改变基类路由协议。
- `KimiDeltaAttention::Forward` — 当前 production 调用方为空，`KimiK3DecoderLayer::CommonAttn` 的 KDA 分支仍未实例化 Module；本期执行入口是 Module/Layer test harness，因此传播链和 Module PASS 不能外推为 `KimiK3Model` E2E PASS。
- `KdaAttentionLayer::ForwardVerify` — 调用方为 `KimiDeltaAttention::Forward` 和 `KdaAttentionLayerTest`；依次调用 `RunVerifyConv -> RunVerifyCore -> RunOutputNorm`，不改变既有 `ForwardPrefill` / `ForwardDecode` 签名。
- `InvokeFusedSigmoidGatingDeltaRuleUpdate` / `KdaRecurrentUpdateParams` — 调用方为 `RunVerifyCore` 与 wrapper test；Python kernel 由 `generate_kda.py` AOT 编译，`TritonWrapper` 按 JSON runtime 参数顺序加载，任一侧增删/换序都会同时影响 decode、verify-chain、verify-tree artifacts。
- `KDAStateLayout` / `MambaModelCacheLayout::RegisterLayouts` — 调用方包括 CacheLayoutFactory、`ScheduleConfigParser::InitializeKVCacheConfigs` 和 `KimiK3SharedAttentionMeta::Init`；本期只增加回归测试，不改注册名、block size 或 offset，现有 cache manager 无迁移。

### D. 数据兼容【真实无变更时整节删除】

- `kda_committed_index` 是内部请求状态，所有新建对象默认 0，等价于历史每组首行；它不进入用户 API、模型权重或持久化 Cache。`GenerationResult` 继续使用既有 `accepted_tokens` 字段，不新增外部协议。
- ScheduleOutput full/patch 是未带 schema version 的位置序列化；新增 `uint32_t` 后，新旧 producer/consumer 混跑会错读后续字段。本期不扩大为通用协议版本化改造，部署与回退要求 engine/executor 使用同一构建版本，并用 full、patch、launch snapshot 三类 round-trip 测试锁定字段顺序和默认值。
- AOT cubin/json 属于构建产物而非运行数据；Python kernel ABI 变化后必须整组重生成，不能让新 wrapper 加载旧参数表。

### E. 测试要点【必填】

- `[T01] Layout regression` — 运行 `cache_layout_test --gtest_filter=KDAStateLayoutTest.*:KDAStateLayoutFactoryTest.*`；`mtp_step_num=0/1/3/5` 下 size/offset/type snapshot 二元相等，TP1/TP2 和 nextn local-layer case 均通过，Layout 头文件无语义 diff。
- `[T02] Layer/kernel full-state candidates` — 运行 `moe_layers_test --gtest_filter=KdaAttentionLayerTest.*`；参数矩阵联合覆盖 `S=2..6`、`P==S/P>S`、B=1/B>1、reorder group 和 source `0/mid/K`。每步 output、conv window、recurrent state 与顺序 decode oracle 在阈值内，所有 guard/padding/无关 group 保持 sentinel，CUDA sync success。
- `[T03] Metadata and failure matrix` — 运行 `kimi_k3_attention_meta_builder_test`；合法 case 精确得到 `source=slot*P+version`、destination slot、`cu_seqlens=[0,S,...,B*S]`，混合 bucket view 不重叠；非法 q-len、`B*S` 不匹配、未分配/越界 slot、`version>=S`、`P<S`、共享 tensor 容量不足和 INT32 overflow 均在 launch 前明确失败。Layer 测试另断言 conv destination pitch 与 recurrent `cache_steps` 都是 `P`。
- `[T04] Module numerical/rolling state` — 运行 `module_kda_test --gtest_filter=KimiDeltaAttentionTest.*`；逐 token decode 为 oracle，Verify output 最大绝对误差 `<=2e-2`，从选中 candidate 续算与对应 prior Verify 最大绝对误差 `<=5e-3`；两种三轮选择序列、Verify->decode、混合 bucket、slot reorder 和 TP1/TP2 shape 均通过，token view 总量无错位。
- `[T05] AOT ABI and H20 launch` — 生成阶段 `_runtime_arg_names` 与 expected list 完全相等；`kda_kernel_wrapper_test` 中 decode 与 verify-chain 的 FP32-state json/cubin 均可加载，`state_slot_stride` 参数位置一致且 launch/sync 成功。H20/SM90a 验收不得跳过 required chain artifact；BF16-state case 按构建配置记录是否生成。
- `[T06] Unsupported combinations and rollback` — `KimiK3SharedAttentionMeta::Init` 对 `K>5`、`P<S`、Prefix/Flexible、P/D 及其他 speculative method 组合明确失败；Module 对非 `1/S` q-len 明确失败且没有 tree mode 入口。Global Cache/offload/remote 因没有 Kimi production wiring 仍不可达；`mtp_step_num=0` 时原 prefill/decode 全部通过，committed 字段保持默认 0 且不改变其他模型行为。
- `[T07] Committed-state lifecycle` — 运行 `mtp_decoder_adapter_test`、`model_driver_test`、`infer_request_test`、`schedule_output_test`、`executor_request_manager_test` 和新增 `model_builder_test`：accepted `0/mid/K` 在 executor/scheduler 发布为同一值；旧 request 无 MTP draft 时原值不变；`ResetPrefillingTokens` 后为 0；full/patch/snapshot round-trip、patch apply、ForwardRequest copy 全部等值。另由 T03 证明超界值无法进入 kernel。
- `Scope regression` — `rg -n "kda_committed_index" csrc` 的命中必须覆盖且仅覆盖上述生命周期字段、发布/复制/消费点与对应测试；`git diff team/master...HEAD -- csrc/models/kimi_k3/kimi_k3_model.*` 为空，不存在 draft/NextN、Cache snapshot/restore 或服务 E2E 接入。

### F. 灰度回滚【真实无变更时整节删除】

- 配置回滚：将 `mtp_step_num` 设为 0，`S=1`，AttentionMeta 不构造 Verify destination/cu-seqlens，Module 只接受原 prefill 与单 token decode；目标 Kimi 模型没有 nextn layer 时，现有 `ScheduleConfigParser` 本就执行该回退。committed 字段保持 0，不触发额外状态寻址。
- 代码回滚：若 Verify 路径有问题，可同一发布版本移除 committed-state 字段/发布/序列化、`KdaVerifyInputs` / `ForwardVerify`、Kimi Paged Verify metadata、runtime stride 参数和对应 AOT artifact，再生成原 ABI artifact。ScheduleOutput 新旧位置协议不能混跑，engine/executor 必须原子升级或回退。
- 范围隔离：回滚只移除 KDA 对 accepted-state 的消费及本期新增字段，不改变 `DefaultFilterDraftTokens`、`GenerationResult.accepted_tokens` 或其他模型的 speculative 输出语义；`KDAStateLayout` / `mamba-state` 从未变化，无状态迁移或 Cache 清理。

### G. 风险待办【必填，可为空】

- executor 与 scheduler 是两个独立镜像；若只更新一侧，下一次本地 forward 可能短期看似正确，但经过 ScheduleOutput full/patch 后会被旧值覆盖。T07 必须分别断言两处发布和下一轮复制结果。
- 两处发布都必须在 draft tokens 被下一轮值替换前捕获“旧请求是否有 MTP draft”；若改用替换后的值，最后一轮或 q_len=1 会误清零/误发布。accepted 数还需在收窄为 `uint32_t` 前校验，最终由 Builder 保证 `<S`。
- ScheduleOutput 没有 schema version，新增位置字段导致 mixed-version packet 不兼容；部署说明与回滚必须要求 engine/executor 同构建，不能把单版本 round-trip PASS 解释为滚动兼容。
- `GetDecodeTokenNumThreshold()` 是 process-static 缓存；同一测试进程依次改多个 `mtp_step_num` 不会刷新 `P`。全量 S 矩阵应在 Layer 层显式传 P，或使用独立进程配置，不能依赖测试顺序。
- P、block bytes、slot capacity 最终进入 `int` kernel ABI；若只在乘法后 `static_cast<int>`，大 batch/block 可能截断并 OOB。Builder/Module/Layer 必须在乘法前后分别检查上界。
- source 和 destination 共用 allocation；source version 恰为本轮 destination 行时，conv/recurrent kernel 必须先完成当前 tile/window 的 source load 再 store。多 source-version 与 sentinel 测试是合入门槛。
- AOT `state_slot_stride` 进入 decode artifact ABI；只重生成 verify-chain 或只改 C++ verify 参数表都会参数错位。需失效旧 KDA MD5 stamp 并确认整组产物来自同一源码 revision。
- 历史 `71217d2f` split-state 和 `2fc7a3aa` KDA Prefix Cache 分支均不属于本方案；不得摘取其中 Layout、双 arena、snapshot/restore 或 cache-manager 生产链代码。传播链与 Module 单测 PASS 仍不得写成整模型 MTP PASS。

### Env 执行环境提示【必填，本项目新增】

- 本次改动能否在编码环境内做语法/类型级自检？能。现有 `build/` 为 `WITH_CUDA=ON`、`WITH_STANDALONE_TEST=ON`、`SM=90a`，CMake 缓存使用 `/usr/local/cuda/bin/nvcc`（CUDA 12.8）；可通过既有 CMake targets 增量编译。
- 是否涉及需要容器内才能验证的行为？需要独立容器/验证阶段复跑 GPU 数值、alias/OOB、cubin ABI 和 CUDA launch；当前编码环境有 8 张 H20 与现成 KDA artifacts，可在 `/ai-go` 预检，但不能替代 `/ai-verify`。
- 建议的验证范围（增量单测目标）：`cache_layout_test` KDA filter、`kimi_k3_attention_meta_builder_test`、`moe_layers_test --gtest_filter=KdaAttentionLayerTest.*`、`kda_kernel_wrapper_test`、`module_kda_test --gtest_filter=KimiDeltaAttentionTest.*`、`mtp_decoder_adapter_test`、`model_driver_test`、`infer_request_test`、`schedule_output_test`、`executor_request_manager_test`、`model_builder_test`；另执行 `git diff --check` 与 scope `rg`。
- 是否预判需要集成测试：否。状态机、镜像同步和 ScheduleOutput round-trip 均可作为内部 unit 覆盖；本期明确不连接 `KimiK3Model`、draft/NextN、Cache snapshot/restore 或服务链，整模型/服务测试不可达且不作为 PASS 条件。自动化程度：可全自动，但 H20 环境必须把 required artifact 缺失判为失败而不是 skip。
