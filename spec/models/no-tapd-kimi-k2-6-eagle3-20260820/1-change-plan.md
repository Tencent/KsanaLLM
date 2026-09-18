### A. 问题分析与方案总述【必填】

- 问题分析：当前分支 `0813_KimiK26` 的 `6d259e63`、`476a46eb`、`9b1e56bd` 已包含 Kimi-K2.6 Eagle3 实现及验证修复，但此前缺少可供工作流逐项核对的正式代码投影。代码层面的核心矛盾是 Kimi Target 使用 61 层 MLA，外置 Draft checkpoint 是一层 Llama MHA；两者既不能共用物理 KV page 几何，也不能让 Draft 建立独立的请求/cache 生命周期。Draft 还会跨 Target forward 与多次 `kNextN` forward 复用模型内 hidden，若请求顺序、临时状态、stream 依赖或完成通知处理不完整，会产生跨请求 hidden 错配、状态污染或永久等待。
- 方案总体思路：沿用当前已验证实现，将 checkpoint 能力发现与 YAML 运行开关分离；由 `DeepSeekV3Model` 持有 Target hidden 抓取、单层 Draft runtime 和 Draft head，由 `Eagle3DecoderAdapter` 接入统一投机解码框架。KV cache 保留一套由原 CacheManager 管理的逻辑 block ID，并建立等长、同 base ID 的 Target MLA/Draft MHA 双 device pool；attention meta 在前向阶段派生 Draft-local page table 和物理层 0 指针。blocked paged FA3 和 E4M3 差异限制在 NVIDIA attention 边界，通用上层继续使用统一元数据。该方案复用既有 Target 验证、调度和请求回收语义，同时避免第二套 CacheManager 的一致性成本和复合 block 的 LCM padding。
- 实施口径：这是对现有实现的追认式规格。`/ai-go` 应以当前 HEAD 为起点按下列阶段做覆盖审计，只修复与本计划不一致的缺口，不重复实现；Kimi 多模态插件由独立分支维护，不纳入 Eagle3 提交历史。

### B. 代码定位【必填】

#### Phase A：能力发现、运行配置与 Draft 模型（后续阶段的前置）

- `csrc/configure/model_config.h`、`csrc/configure/schedule_config_parser.h` — 定义 `Eagle3DraftConfig`；parser 在无 checkpoint 时将 `eagle3_step_num` 清零，下游只看 `eagle3_step_num > 0` — 涉及接口：`HasEagle3Draft(const Eagle3DraftConfig&)`、`ModelConfig::eagle3_config`、`RuntimeConfig::eagle3_step_num`。
- `csrc/models/deepseek_v3/{deepseek_v3_config.h,deepseek_v3_config_parser.cpp}`、`csrc/models/eagle3/eagle3_draft_config.h` — 从 `<model_dir>/draft_model/config.json` 发现 `LlamaForCausalLMEagle3` 并写入公共 ModelConfig；缺失或其它架构静默保持 Target-only，已识别 Eagle3 后对单层结构、hidden/vocab、aux layer、RoPE、残差语义和 vocab mapping 做硬校验 — 涉及接口：`PrepareDeepSeekV3Attributes(...)`、`DeepSeekV3ConfigParser::ParseModelConfig(...)`、`ParseEagle3DraftConfig(...)`、`ResolveAuxLayerInputs(...)`。
- `csrc/configure/schedule_config_parser.{h,cpp}`、`csrc/configure/global_context.{h,cpp}`、`csrc/configure/environment.cpp` — 解析并传播 `eagle3_step_num`，聚合 speculative token/KV 预算，自动打开 blocked multi-token KV 并据统一最大 Draft 深度设置 decode threshold；限制 Eagle3 与 MTP、DSpark、PTP、CPU speculative、PD/PP、DSA/DSV4、flexible cache copy 的组合；统一解析 `kv_cache.dtype` 并加载 Draft scale；按 Target+Draft 成对成本计算相同 block 数 — 涉及接口：`ScheduleConfigParser::ParseScheduleConfig(...)`、`UpdateMembers(...)`、`UpdateModelConfig(...)`、`InitializeKVCacheConfigs(...)`、`InitializeBlockManagerConfig(...)`、`CalculateBlockNumber(...)`、`ResetPipelineBlockNumber()`、`PrepareEagle3DraftKVScale(...)`、`GlobalContext::GetEagle3StepNum()`、`GetDraftStepNum()`、`GetDecodeTokenNumThreshold()`。
- `csrc/models/eagle3/eagle3_draft_model_config.h` — 从 Target 基础设施配置派生 Draft 独立的 Llama MHA 几何、full-dimension YaRN RoPE、norm 和 scale slot，同时清除 MLA/MoE/DSA 属性 — 涉及接口：`BuildEagle3DraftModelConfig(const ModelConfig&)`、`GetEagle3DraftMaxHiddenWidth(...)`。
- `csrc/models/eagle3/eagle3_draft_weight_loader.{h,cpp}`、`csrc/models/deepseek_v3/deepseek_v3_weight_loader.cpp` — 从 Draft safetensors 加载 `fc/norm/lm_head/midlayer`，校验 shape，按 attention TP/TP8 切分并融合 QKV/gate-up；Draft 未启用时不加载 — 涉及接口：`Eagle3DraftWeightLoader::Load(...)`、`DeepSeekV3WeightLoader::PostProcessModelWeights(...)`。
- `csrc/models/eagle3/eagle3_llama_decoder_layer.{h,cpp}`、`csrc/models/eagle3/eagle3_draft_runtime.{h,cpp}` — 实现 `3H -> H` FC、token embedding/hidden 双 norm、`2H` MHA 输入、FFN、chain hidden、gather、Draft final norm/lm_head；第一步消费 Target aux hidden，后续步骤消费上一 Draft hidden — 涉及接口：`Eagle3LlamaDecoderLayer::Forward(...)`、`Eagle3DraftRuntime::Init(...)`、`CaptureAuxHidden(...)`、`MarkAuxHiddenFresh()`、`Forward(...)`。
- `csrc/models/eagle3/eagle3_intermediate_workspace.{h,cpp}`、`csrc/models/base/forwarding_context.{h,cpp}`、`csrc/models/common/common_model.{h,cpp}` — 用两块 `[max_tokens, 3H]` 存储提供 aux/gather/attention/chain/normed 的有界别名 view，通用 forwarding buffer 只保留 Draft 必需的 H 宽，并在消费 gather index 前等待 H2D 完成事件 — 涉及接口：`Eagle3IntermediateWorkspace::Init(...)`、`CheckedView(...)`、各 `*View(...)`、`SelectEffectiveStepTokenNum(...)`、`GetEagle3DraftMaxHiddenWidth(...)`。
- `csrc/models/deepseek_v3/deepseek_v3_model.{h,cpp}` — Target 主前向在配置的 decoder-input 位置抓取完整 residual hidden；`RunMode::kNextN` 调用同一模型实例内的 Draft runtime，并复用 Draft head 输出 logits — 涉及接口：`DeepSeekV3Model::CreateLayers(...)`、`LayerForward(...)`、成员 `eagle3_draft_`。
- `csrc/models/CMakeLists.txt` — 将 `csrc/models/eagle3/` 生产源纳入 models target；不得把 Python 多模态插件作为本需求依赖。

#### Phase B：投机解码编排、状态与统一资源预算（依赖 Phase A）

- `csrc/runtime/speculative/eagle3/eagle3_decoder.{h,cpp}`、`csrc/runtime/speculative/mtp/mtp_state_guard.{h,cpp}` — 使用完整 `ModelBuilder -> ModelExecutor -> ModelSampler` 管线循环 N 次 `RunMode::kNextN`；安装 gather builder，锁定请求更新，使用 RAII 恢复临时请求状态，并保证任意退出路径清理 builder/发送完成通知。当前 guard 只恢复四个字段，施工时必须把 Draft 循环临时改写的 `sampling_token_num` 一并纳入 `SavedState`；若共享 guard 的 MTP/DSpark 语义验证不允许扩展，则改用 Eagle3 专用 RAII，但不得遗漏该字段 — 涉及接口：`Eagle3Decoder::ComputeSchedulingInfo(...)`、`ExecuteForward(...)`、`PrepareForMainForward(...)`、`Shutdown()`、`Eagle3ForwardCompletionGuard`、`MtpStateGuard::{SavedState,MtpStateGuard,~MtpStateGuard}`。
- `csrc/runtime/speculative/eagle3/eagle3_decoder_adapter.{h,cpp}` — 注册资源 estimator 和 post-init decoder；采样节点在下一次 Target forward 前等待上一轮 Draft 完成；验证阶段复用 `DefaultFilterDraftTokens`；声明 Eagle3 必须独占 — 涉及接口：`PreMainForward(...)`、`ExecuteForward(...)`、`Verify(...)`、`IsCombinableWith(...)`、`EstimateEagle3Profile(...)`。
- `csrc/runtime/speculative/orchestration/composite_speculative_decoder.cpp`、`csrc/runtime/speculative/common/speculative_resource_profile.{h,cpp}` — 双向检查 decoder 兼容性；聚合独立的 `extra_kv_tokens`，不能再以 `workload_multiplier` 代替 KV 深度 — 涉及接口：`CompositeSpeculativeDecoder::AreAllCompatible()`、`HandlePostprocess(...)`、`VerifyDraftTokens(...)`、`SpeculativeRegistry::Aggregate(...)`。
- `csrc/batch_scheduler/event_driven_scheduler/{continuous_batching_backend.cpp,global_cache_query_hook.cpp}`、`csrc/batch_scheduler/strategy/continuous_batching.cpp`、`csrc/cache_manager/{cache_manager_interface.h,direct_cache_manager.*,prefix_cache_manager.*}` — V1/EDS/global-cache-query 使用同一 registry-derived Draft KV 深度，input 与 lookahead 分别向上取整，准入 token 容量与 KV block 预留保持一致 — 涉及接口：`GetAggregatedSchedulingInfo()`、`ProcessPrefillingQueue(...)`、`GlobalCacheQueryHook::PrepareRequest(...)`、`ContinuousBatchingStrategy::ProcessWaitingQueue()`、`GetRequestStepBlockNumber(..., draft_token_num)`。
- `csrc/models/base/gather_index_builder_interface.h`、`csrc/runtime/speculative/mtp/mtp_gather_index_builder.{h,cpp}`、`csrc/models/base/model_input.{h,cpp}` — 主前向记录请求对应 hidden 行，Draft 前向保持主前向请求顺序并构造 gather index；用 event 建立 H2D 到主计算 stream 的依赖 — 涉及接口：`UpdateMainForward(...)`、`BuildGatherIndices(...)`、`GetGatherReadyEvent()`、`ModelInput::PrepareNextNGatherIdx(...)`、`SetExternalGatherIdxBuilder(...)`。
- `csrc/executor/{inference_executor.cpp,executor_runtime.cpp,model_runner.cpp}`、`csrc/runtime/fast_path_controller.cpp`、`csrc/samplers/sampler.cpp` — 初始化后注册并校验 decoder；在主 forward 前调用 `PreMainForward`，postprocess 中先 Target 验证再生成新 Draft；Eagle3 禁用 build-ahead，TP>1 时以统一 Draft step 判断 token broadcast — 涉及接口：`InferenceExecutor::Initialize(...)`、`ExecutorRuntime::Initialize()`、`Forward(...)`、`Shutdown()`、`ModelRunner::HandlePostprocess*`、`FastPathController::Initialize(...)`、`Sampler::SelectTopkTokens(...)`。

#### Phase C：Target/Draft 双 KV 池与地址传播（依赖 Phase A，供 Phase D 消费）

- `csrc/cache_manager/cache_layout/eagle3_cache_layout.h`、`cache_layout_factory.h`、`mla_cache_layout.h` — 注册 61 层 Target MLA `kv-cache` 与单物理层 Draft MHA `draft-kv-cache`；逻辑执行层 61 不进入 Target layout，Draft 物理 cache index 固定为 0 — 涉及接口：`Eagle3DraftBlockCacheLayout`、`Eagle3MlaModelCacheLayout::Initialize(...)`、`CacheLayoutFactory::CreateModelCacheLayout(...)`、`MlaBlockCacheLayout::ComputeMlaPagesPerBlock(...)`。
- `csrc/engine/{inference_engine.cpp,model_driver.*}`、`csrc/executor/{inference_executor.*,model_runner.*,executor_runtime.*}` — engine 依据 `draft_device_allocator_config` 创建与 Target 等长的 Draft device allocator，并传到 executor runtime/ModelBuilder；Draft 不创建 host cache manager — 涉及接口：`InferenceEngine::Initialize(...)`、`ModelDriver::CreateBlockManager(...)`、`InferenceExecutor::Initialize(...)`、各 `SetDraftBlockAllocatorManager(...)`。
- `csrc/ipc/functions/create_block_manager.{h,cpp}`、`csrc/ipc/ipc_func_wrapper.{h,cpp}` — 在 engine/executor IPC request 中序列化可选 Draft allocator map，executor callable 在模型输入构建前初始化该池 — 涉及接口：`CreateBlockManagerRequest::Serialize/Deserialize`、`CreateBlockManagerCallable::Call(...)`、`SetDraftBlockAllocatorManager(...)`、`IpcFuncWrapper::CreateBlockAllocatorManager(...)`。
- `csrc/executor/model_builder.{h,cpp}`、`csrc/runtime/forward_request.h` — 校验 Target/Draft allocator 的 block 数和 base ID 相同；沿请求现有 block ID 生成 Draft 偶数 K page ID，并传递 Draft pool base/size — 涉及接口：`ModelBuilder::BuildForwardRequestFromInferRequest(...)`、`BuildFlatKVCacheBlkIds(...)`、`ForwardRequest::eagle3_draft_kv_page_ids`、`draft_block_base_addr`、`draft_pool_block_num`。
- `csrc/models/base/attention_meta/{attention_meta.h,attention_meta_builder.*,attention_meta_creator.cpp}`、`csrc/models/base/model_input.{h,cpp}`、`csrc/models/deepseek_v3/attention_meta/deepseek_v3_attention_meta_builder.cpp` — Target 指针表只按 61 层构造；Draft 单独构造 `[1, blocks*2]` KV list、物理层 0 base pointer 和 request page table，并检查偶数 page ID/池边界 — 涉及接口：`PrepareKVCachePtrs(...)`、`PrepareKVCacheBlockTable(...)`、`AttentionMetaCreator::InitStandardSharedAttentionMeta(...)`、`AttentionBuilderConfig::{target_layer_num_on_node,draft_block_size,draft_kv_cache_layer_offsets}`。

#### Phase D：blocked paged FA3、E4M3 与 workspace（依赖 Phase C）

- `csrc/modules/basic/{flash_attention.*,paged_attention.*}` — 仅 Draft MHA 切换到 Draft KV list/base/page table 和物理 cache index 0；prefill/decode 按实际 q bucket 调用；为 E4M3 连续 Q 与 K/V descale 预留独立 workspace — 涉及接口：`FlashAttention::Forward(...)`、`PagedAttention::Forward(...)`、成员 `use_draft_kv_pool_`。
- `csrc/layers/{attention_layer.h,flash_attention_layer.h,paged_attention_layer.h}`、`csrc/layers/nvidia/{attention_layer.cpp,flash_attention_layer.cpp,paged_attention_layer.cpp}` — 在保持逻辑 layer index 61 用于权重/进度的同时允许 `kv_cache_layer_index=0`；向 kernel wrapper 传递 `use_eagle3_paged_fa3` 和 Q workspace — 涉及接口：`FlashAttentionLayer::CudaForwardParams`、`PagedAttentionInputs`、`FlashAttentionLayer::Forward(...)`、`PagedAttentionLayer::ForwardT(...)`。
- `csrc/kernels/nvidia/attention_kernel_wrapper.{h,cpp}` — blocked prefill/decode 组织 page table、实际 KV length 和 cache view；E4M3 时把 strided BF16 Q 量化到连续 FP8 Q，并生成 q/k/v descale；显式拒绝未实现的 E5M2/不兼容几何 — 涉及接口：`AttenVarlen(...)`、`InvokePagedAttention(...)`、`PrepareEagle3PagedFp8Q(...)`。
- `csrc/kernels/nvidia/flash_attn_cpp_wrapper.{h,cpp}` — 仅在 Draft 标记、page table、page size 64、SM90-99、RoPE 和 FA3 符号齐备时选择 paged FA3；prefill 传 `seqused_k` 且只在 FA3 边界移除 `cu_seqlens_k`，decode 保持 4D Q 且移除 `cu_seqlens_q`；真实调用失败后进程内禁用该路径并进入兼容 backend — 涉及接口：`CallFA3Varlen(...)`、`CallFA3Kvcache(...)`、`CanUseEagle3PagedFA3(...)`、`InvokeMhaVarlenFwd(...)`、`InvokeMhaFwdKvcCache(...)`、参数 `use_eagle3_paged_fa3/page_size`。
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/paged_attention/cache_copy_flash_attn_layout.{h,cu}` — 扩展量化拷贝以分别接受 source/destination token stride，保留原同 stride overload 的兼容行为 — 涉及接口：`ConvertToCacheType(..., src_stride_size, dst_stride_size, ...)`。

#### Phase E：聚焦验证与构建接入（依赖 Phase A-D）

- `csrc/cache_manager/cache_layout/cache_layout_test.cpp` — 核对 TP8、`block_token_num=64` 下 BF16/E4M3 的 Target/Draft block 大小、61 层边界和公共 forwarding width — 涉及用例：`Eagle3CacheLayoutTest.*`。
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/paged_attention/paged_attention_test.cu` — 核对 Q 从融合 QKV stride 写入紧凑 E4M3 workspace — 涉及用例：`ConvertToCacheTypeStrideTest.ReadsStridedRowsAndWritesCompactRows`。
- `csrc/runtime/speculative/eagle3/eagle3_decoder_adapter_test.cpp`、`csrc/runtime/speculative/orchestration/{composite_speculative_decoder_test.cpp,speculative_resource_profile_test.cpp}` — 核对 Eagle3 独占、双向兼容性和 `extra_kv_tokens` 聚合 — 涉及用例：`Eagle3DecoderAdapterTest.RunsAsTheOnlySpeculativeDecoder` 及对应 compatibility/resource profile 用例。
- `csrc/ipc/functions/pd_v2_ipc_functions_test.cpp`、`csrc/cache_manager/cache_layout/cache_layout_test.cpp`、`csrc/layers/attention_layer_test.cpp`、`csrc/runtime/CMakeLists.txt` — 核对 allocator IPC round-trip、layout/attention 参数契约并注册测试 target。

### C. 调用链影响【必填】

- Checkpoint 与开关链：`DeepSeekV3ConfigParser::ParseModelConfig` -> `ParseEagle3DraftConfig` -> `ScheduleConfigParser::ParseScheduleConfig/UpdateMembers/UpdateModelConfig` -> `CacheLayoutFactory::CreateModelCacheLayout` -> `InitializeBlockManagerConfig/CalculateBlockNumber`。缺 Draft 或 step=0 在链首短路；已识别但不兼容的 Draft 在启动期失败。
- Decoder 注册链：`InferenceExecutor::Initialize` -> `SpeculativeRegistry::RunPostInitSetups` -> Eagle3 `RegisterPostInitSetup` -> `ExecutorRuntime::RegisterPostInitCallback` -> `Eagle3DecoderAdapter` -> `CompositeSpeculativeDecoder::Register` -> `ExecutorRuntime::Initialize::AreAllCompatible`。兼容性必须双向检查，防止宽松 decoder 掩盖 Eagle3 的独占要求。
- Target 验证与 Draft 生成链：`ModelRunner::HandleExecute` -> `ExecutorRuntime::Forward` -> `CompositeSpeculativeDecoder::PreMainForward` -> `DeepSeekV3Model::LayerForward(kMain)` 抓取 aux hidden -> Target sampling -> `CompositeSpeculativeDecoder::HandlePostprocess` -> `VerifyDraftTokens/DefaultFilterDraftTokens` 验证上一轮候选 -> `Eagle3Decoder::ExecuteForward` 生成下一轮候选。
- Draft 单步链：`Eagle3Decoder::ExecuteForward` -> `ModelBuilder::BuildModelInput(..., kNextN)` -> `ModelExecutor::Forward` -> `DeepSeekV3Model::LayerForward(kNextN)` -> `Eagle3DraftRuntime::Forward` -> `Eagle3LlamaDecoderLayer::Forward` -> Draft norm/lm_head -> `ModelSampler::Sampling`。每步写入 `spec_state.draft_tokens.mtp`，退出时由 RAII 恢复 forwarding/KV/prefix、`forwarding_tokens_draft_num` 和 `sampling_token_num` 临时状态。
- Hidden 对齐与串行链：`Eagle3DecoderAdapter::PreMainForward` 等待 `previous_draft_done_` 并安装 `MtpGatherIndexBuilder` -> 主前向 `UpdateMainForward` 保存行位置 -> Draft `BuildGatherIndices` + H2D event -> `Eagle3DraftRuntime::CaptureAuxHidden/Forward` 消费 -> `Eagle3ForwardCompletionGuard` 清理 builder 并通知。任何 Status/异常/空请求出口都必须走 guard。
- 调度资源链：`EstimateEagle3Profile` -> `SpeculativeRegistry::Aggregate` -> V1/EDS `GetAggregatedSchedulingInfo` 与 `GlobalCacheQueryHook::PrepareRequest` -> `CacheManagerInterface::GetRequestStepBlockNumber(input, extra_kv_tokens)`。`extra_kv_tokens=N`、`extra_token_capacity=N-1`、`workload_multiplier=N` 三者不可互相替代。
- 双池创建链：`ScheduleConfigParser::InitializeKVCacheConfigs/CalculateBlockNumber` -> `InferenceEngine`/`ModelDriver::CreateBlockManager` -> `CreateBlockManagerRequest` IPC -> `InferenceExecutor` Draft allocator -> `ModelRunner` -> `ExecutorRuntime` -> `ModelBuilder::SetDraftBlockAllocatorManager`。engine/executor 必须同时收到同一数量和 base ID 契约。
- Draft 地址链：请求现有 `kv_cache_blocks` -> `ModelBuilder::BuildFlatKVCacheBlkIds` -> `ForwardRequest::eagle3_draft_kv_page_ids` -> `ModelInput`/`PrepareKVCachePtrs`/`PrepareKVCacheBlockTable` -> `FlashAttention` 或 `PagedAttention` -> NVIDIA layer/kernel。逻辑执行层 61 只在 cache 寻址处转换为物理层 0。
- FA3/E4M3 链：Draft `FlashAttention::Forward`/`PagedAttention::Forward` -> NVIDIA layer -> `AttenVarlen`/`InvokePagedAttention` -> `PrepareEagle3PagedFp8Q`（仅 E4M3） -> `InvokeMhaVarlenFwd` 或 `InvokeMhaFwdKvcCache` -> paged FA3；条件不满足或真实调用失败时继续走既有兼容 backend，上层 page table 不变。

### D. 数据兼容【真实无变更时整节删除】

- `setting.batch_scheduler.eagle3_step_num` 是新增可选配置，默认值为 `0`；旧 YAML、缺少 `draft_model/` 的模型目录以及 `draft_model/` 中的其它 NextN 架构均保持 Target-only，不要求配置迁移。
- Eagle3 checkpoint 是 `<model_dir>/draft_model/` 下的可选附属数据；一旦识别为 `LlamaForCausalLMEagle3`，不兼容 shape/flags/RoPE/vocab mapping 必须启动失败，不能静默降级为可疑数值。
- Target 与 Draft 共用现有 `setting.quantization_config.kv_cache.dtype`。`auto` 保持既有 dtype 解析；`fp8_e4m3` 同时作用于两池；不新增 Draft 独立 dtype。Draft `kv_cache_scales.json` 可缺省，缺省时只初始化逻辑 Draft 层为 unit scale 并告警，不覆盖 Target calibration。
- `CreateBlockManagerRequest` 增加内部 Draft allocator 配置，engine 与 executor 必须同版本原子部署；该 IPC 不对客户端或持久化数据暴露，不提供跨版本 wire compatibility。
- 请求/响应 API、token 接受规则及 CacheManager 持久状态结构不变；Draft pool 不建立第二份请求状态或 host swap 数据。

### E. 测试要点【必填】

- `T01 / sandbox`：分别以无 `LlamaForCausalLMEagle3` checkpoint、有效 checkpoint 但 `eagle3_step_num=0` 启动 Kimi-K2.6，并发送现有 API 请求。二元通过条件：两种配置均启动并成功响应，日志/运行时未注册 Eagle3 decoder、未创建 Draft allocator、Draft token 计数为 0；否则失败。
- `T02 / sandbox`：分别将 Eagle3 与 MTP、DSpark、PTP、CPU/Trie speculative 组合启用。二元通过条件：每个冲突组合均在配置解析或 decoder 初始化阶段返回非成功状态，并包含可定位双方机制的错误；任何组合进入服务请求阶段即失败。
- `T03 / manual integration`：在 TP8、8 卡 H20、`block_token_num=64`、`eagle3_step_num=3`、`kv_cache.dtype=auto` 下分别执行 GSM8K、`requests_32k-64k_100_v2`、`requests_64k-128k_60_v2`。二元通过条件：三个数据集的计划请求全部完成且 failed/error request 为 0，无 engine/executor 错误；同时完整记录 resolved dtype、吞吐、延迟、GSM8K 精度和 Draft 接受率。
- `T04 / manual integration`：保持 T03 的模型、硬件、数据集、并发和采样口径，仅改为 `kv_cache.dtype=fp8_e4m3`。二元通过条件：三个数据集的计划请求全部完成且 failed/error request 为 0，无 engine/executor 错误；日志确认 Target/Draft 均解析为 E4M3，并完整记录与 T03 同字段的结果及 unit/non-unit Draft scale 来源。
- `T05 / manual comparison`：在相同 Kimi-K2.6 模型、8 卡 H20、请求集、并发、采样参数和输出上限下运行 KsanaLLM Eagle3 与线上 SGLang。二元通过条件：双方版本/镜像、完整配置和吞吐/延迟/精度结果均可追溯并形成同字段表格；当前不以任一数值高低判失败，缺任一侧配置或结果则失败。
- `补充实现验证（不升级为正式验收项）`：编译 `models/runtime` 及受影响目标；运行 `Eagle3CacheLayoutTest`、`ConvertToCacheTypeStrideTest`、`Eagle3DecoderAdapterTest`、speculative resource/compatibility、CreateBlockManager IPC 用例。二元通过条件：编译成功且所列用例 0 失败。该组只保护地址、布局、互斥和量化 stride 契约，不替代 T01-T05。
- `补充异常边界（不升级为正式验收项）`：用可控 fake executor/sampler 让 Draft 第 1 至 N 步返回 Status 错误，核对 `forwarding_tokens`、`kv_cached_token_num`、`prefix_cache_len`、`forwarding_tokens_draft_num`、`sampling_token_num`、external gather builder 和 waiter 恢复。二元通过条件：下一次主 forward 不阻塞且各字段与进入 Draft 前一致。

### F. 灰度回滚【真实无变更时整节删除】

- 灰度：先在一组完整 TP8/8 卡 H20 实例部署同版本 engine/executor，以 `eagle3_step_num=3` 完成 T03/T04/T05 的人工结果核对后再扩大实例范围；客户端无须切换 API。未给出数值门槛时，扩量结论由需求方基于完整比较表人工确认。
- 首选回退：将 `setting.batch_scheduler.eagle3_step_num` 设为 `0` 并重启全部 TP8 进程。回退确认条件是 Eagle3 decoder/Draft allocator 未注册、请求成功且 Draft token 计数为 0；只热改配置而不重启不视为完成回退。
- 代码回退：若 step=0 仍不能恢复，整体回退到上线前已验证的同版本 engine/executor 镜像并重启；不得只回退 IPC、allocator 或 attention 子模块形成混合版本。保留原 Target checkpoint 与 API 配置以缩小变量。

### G. 风险待办【必填，可为空】

- 当前 Kimi Draft checkpoint 缺少 `kv_cache_scales.json`，`fp8_e4m3` 会使用 unit scale。触发条件是 T04 启动日志出现 unit-scale 告警；影响是 Draft 接受率或精度可能变化，必须以 T04 的完整真实数据集结果人工判断。
- `flash_attn_3` 动态符号存在不代表部署版本支持 paged varlen/kvcache 的实际参数组合。触发条件是首次 paged 调用抛异常；功能可进入兼容 backend，但 T03-T05 的性能结果会受影响，结果记录必须包含 FA3 版本和 fallback 日志。
- hidden workspace 的别名正确性依赖 gather、FC、norm、concat 和 attention 位于既定 stream 顺序。后续若引入并行 stream、CUDA graph 或异步 FC/gather，可能覆盖尚未消费的数据；修改这些执行点时必须重新审计 event 和 view 生命周期。
- 当前 `MtpStateGuard` 未保存 `sampling_token_num`，而 Eagle3 Draft 循环会临时把它改为单 token 采样。若不补齐，正常或异常退出后可能丢失下一次 Target 验证所需的 `1 + draft_count`；该项是 `/ai-go` 的明确代码缺口，并需同时确认共享 guard 对 MTP/DSpark 的行为影响。
- 双池共享 ID 依赖 engine/executor 同版本、相同 block 数和 base ID。滚动发布形成混合 IPC schema或任一侧单独限流 block 数会在启动/前向失败；部署必须以整组 TP8 进程为单位。
- 当前正式需求新增的两组 32K-128K 真实数据集结果尚未写入报告；现有 GSM8K 记录只能证明已跑通部分口径，不能代替 T03-T05 的最终验收证据。
- 线上 SGLang 版本、镜像、完整配置和比较值仍由需求方在最终验收前补齐；这不阻塞实现，但在补齐前不能给出“追平”或性能优劣结论。

### Env 执行环境提示【必填，本项目新增】

- 本次改动能否在编码环境内做语法/类型级自检？能。当前 workspace 有已配置的 `build/Makefile`、CMake 工具和 8 张可见 H20，可编译受影响 target 并运行聚焦 C++/CUDA 单测；`ai-design` 本阶段只产出文档，实际命令由 `/ai-go` 和 `/ai-verify` 记录。
- 是否涉及需要容器内才能验证的行为（如依赖运行时环境、外部服务、GPU 等）？是。正式行为依赖 Kimi-K2.6 Target/Draft checkpoint、TP8 NCCL、H20/SM90、部署版 `flash_attn_3`、三组真实数据集和线上 SGLang，必须在生产等价容器/服务环境验证。
- 建议的验证范围（增量单测目标）：`models`、`runtime` 编译目标；`Eagle3CacheLayoutTest.*`、`ConvertToCacheTypeStrideTest.ReadsStridedRowsAndWritesCompactRows`、`Eagle3DecoderAdapterTest.RunsAsTheOnlySpeculativeDecoder`、`MtpStateGuard` 的五字段正常/异常恢复用例、`CompositeSpeculativeDecoderTest` 的双向 compatibility 用例、`SpeculativeResourceProfileTest` 的 KV aggregation 用例、`CreateBlockManager` serialization/callable/callback 用例。
- 是否预判需要集成测试：是，单测无法覆盖动态 FA3、TP8 通信、真实 checkpoint hidden 数值、长上下文容量和 SGLang 对比；建议的自动化程度：服务启动与请求执行可脚本化，T01-T04 的请求成功数可自动判定，T03-T05 的吞吐/延迟/精度比较需人工触发并由需求方人工判定结果。
