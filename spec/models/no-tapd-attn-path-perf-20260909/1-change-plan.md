### A. 问题分析与方案总述【必填】

> **rev6 说明**：本计划按分支 `kunlun-gptmoe-opt-0910` 实际落地代码重写（原计划仅覆盖改动组 1）。改动组 1 的内容与原计划一致（已完成）；改动组 2/3/4 为范围扩展后按提交记录回写的施工清单。

- 问题分析（代码调研确认）：
  1. **attn 路径（原优化项02+03）**：`XpuFlashAttentionContext` 构造 `xdnn::VectorParam` 时第三成员（device_ptr）传 `nullptr`，`xfa::flash_attention_context_vllm` 内部 `VectorParam::to_xpu()` 每次调用自行 H2D 拷贝 lod 数组——每 layer 2 次（qlod+kvlod），且拷贝延迟完全暴露在关键路径；设备镜像 `ModelInput::dp_prefill_q_offset_int32_tensor` 已存在，只是调用链没传下去。`FlashAttentionLayer::ForwardT`（KUNLUN）的 `XpuReshapeCachedKV` 无条件执行，`use_cache=false` 负载产生每层 `2×tokens×kv_dim×sizeof(T)` 的无效随机写。
  2. **add_norm 分离计算**：gpt_moe 的 GPT 风格 LayerNorm 用分离 `Add` + `Layernorm` 模块实现（pre/post attention 各一处，TP>1 时 AllReduce 后另有独立 add），`AddNormLayer` 只支持 RMSNorm；LLM_kernels 仓库中存在 legacy gpt_moe-branch 的 fused add-layernorm CUDA kernel 但被静默（未接入 wrapper）；KUNLUN 无对应 fused wrapper。
  3. **embedding D2D 中转**：`LookupEmbedding` batch_shared 激活时，embedding lookup 先写 full 布局 `residual_buffer`，再全量 `MemcpyAsync` D2D 到 `hidden_buffer_tensors_0` scratch，`GatherFirstDimLayer` 再从 scratch dedup-gather 回 `residual_buffer`——中转 D2D 纯冗余（embedding 写入时即可直接落 scratch）。
  4. **lm_head 前恢复共享前缀**：`LmHead` 前的还原块（全量 D2D + `GatherFirstDimLayer(full_idx_from_shared)`）把 dedup 布局还原为 full，使共享前缀 token 的 lm_head_proj/softmax 对每个共享者重复计算；还原本身还有一次全量 D2D 拷贝。采样阶段概率行按 full 布局连续拷贝，而 dedup 布局下共享行在源请求处。
- 方案总体思路：复用代码库既有模式的最小侵入改动，不新增 H2D/同步/调度侧逻辑：
  - 改动组 1 照搬 `XpuFlashMlaAttention` 的签名模式（尾参 device_ptr 传 VectorParam 第三成员，`nullptr` 显式回退）+ CUDA 分支的 `flag_tensor` 消费写法。
  - 改动组 2 以 `norm_type_` 字段扩展 `AddNormLayer`（向后兼容默认 RMSNORM），module 层字符串透传；KUNLUN 接 `infer_ops::fused_add_layer_norm`，NVIDIA 恢复 LLM_kernels legacy kernel；gpt_moe 镜像 `SimpleDecoderLayer` 的跨层 residual handoff 模式接入融合路径。
  - 改动组 3 以 `emb_output` 出参改变 embedding 输出落点（调用方持有），batch_shared 时落 scratch、非 batch_shared 直落 `residual_buffer[0]`（行为不变）。
  - 改动组 4 删除 LmHead 前还原块，dedup 布局贯穿 lm_head/softmax；共享概率行后置到 `Sampler::CopyProbsOutput` 按行 gather；执行期 logits 行数收缩引入 `own_logits_row_num`（物理）/`sampling_token_num`（逻辑）双值；不支持场景全部 fail-loud（配置期互斥、运行期断言、target 守卫）。

### B. 代码定位【必填】

**改动组 1 — attn 路径（原优化项02+03，提交 bd4a2ea66 + ddecce8c2，已完成）**

1. `csrc/kernels/kunlun/attention_kernel_wrapper.h` — `XpuFlashAttentionContext` 声明尾部追加 `const TID* qlod_device, const TID* kvlod_device`（必传、无默认值；显式传 `nullptr` 回退旧路径）
2. `csrc/kernels/kunlun/attention_kernel_wrapper.cpp` — fp16 主模板 + bf16 特化 + fp32 stub 特化 + 显式实例化声明四同步：签名追加两参数；`qlod_param = {qlod, qlod_len, const_cast<TID*>(qlod_device)}`，`kvlod_param` 同理
3. `csrc/layers/flash_attention_layer.h` — `KunlunForwardParams` 追加 `const Tensor* qlod_device;` 与 `bool use_cache;`（均必填无默认值）
4. `csrc/modules/basic/flash_attention.cpp` — KUNLUN 分支：`params.qlod_device = &model_input->dp_prefill_q_offset_int32_tensor; params.use_cache = forward_context.flag_tensor.GetPtr<bool>()[0];`
5. `csrc/layers/kunlun/flash_attention_layer.cpp` — FA 调用传设备 lod（`qlod_dev_ptr` 直接解引用，layer 强制完备输入；同一指针传 `qlod_device`/`kvlod_device`）；KV scatter 块整体包 `if (p.use_cache)`
6. `csrc/layers/kunlun/kunlun_attention_test.cpp` — 新增 `KVScatterSkippedWhenUseCacheFalse` / `LodDevicePtrPathMatchesFallback` 两用例 + 既有用例完备输入整改（必传字段显式赋值）

**改动组 2 — add_norm 融合算子（提交 01561f32c/91599fd74/e77408a72/f07df6977/2b83cb48a/58d64a07c/105f4af14/2aa216334/1d4d16cf9，已完成）**

7. `csrc/kernels/kunlun/basic_kernel_wrapper.h/.cpp` — 新增 `XpuFusedAddLayerNorm`（`infer_ops::fused_add_layer_norm` 后端：z=layer_norm(x+y) mean-subtracting、z_add=x+y，in-place 映射 x/z=input、y/z_add=residual）；float/float16/bfloat16 三实例化
8. `3rdparty/LLM_kernels/csrc/kernels/nvidia/layernorm/layernorm.cu/.h` — 恢复 `InvokeFusedAddLayerNorm`（legacy gpt_moe-branch 融合 kernel：无 per-channel beta、one-pass statistics、`DispatchGeneralAddBiasResidualLayerNormOptUnrollFactor` opt_version=2；nullptr 用 `static_cast` 避免编译失败）
9. `csrc/kernels/nvidia/basic_kernel_wrapper.h/.cpp` — `InvokeFusedAddLayerNorm` 声明与包装
10. `csrc/layers/add_norm_layer.h` — `AddNormLayer` 加 `NormType norm_type_ = RMSNORM` 成员；Forward 注释说明双 flavor
11. `csrc/layers/kunlun/add_norm_layer.cpp` — `Init` 解析可选第 2 参数 `NormType`；`Forward` 按 `norm_type_` 分派 `XpuFusedAddLayerNorm` / `XpuFusedAddRmsNorm`
12. `csrc/layers/nvidia/add_norm_layer.cpp` — 同上分派 `InvokeFusedAddLayerNorm` / `InvokeFusedAddRmsNorm`
13. `csrc/layers/ascend/add_norm_layer.cpp` — `Init` 接受可选 norm_type，非 RMSNORM 返回 `RET_UNDEFINED_REFERENCE`（仅支持 RMSNORM）
14. `csrc/modules/basic/add_norm.h/.cpp` — `AddNorm` 构造函数加 `norm_type_str`（默认 `"rmsnorm"`），字符串→NormType 解析（非法 `KLLM_THROW`）
15. `csrc/modules/basic/fuse_pre_attention_add_norm.h/.cpp` + `fuse_post_attention_add_norm.h/.cpp` + `all_reduce_fused_norm_add.h/.cpp` — 构造函数透传 `norm_type_str`
16. `csrc/modules/basic/all_reduce_fused_norm_add.cpp` — 放开 norm_type 限制支持 layernorm：构造期接受 `"layernorm"`；`Forward` 中 `use_custom = use_custom && (norm_type_ == RMSNORM)` 最后门控（custom 融合层 RMSNorm-only，LayerNorm 走 tp_comm + Fuse*AddNorm 路径）
17. `csrc/models/gpt_moe/gpt_moe_model.h/.cpp` — `GptMoeDecoderLayer` 重构：删 `adds_`/`input_layernorms_`/`post_attention_layernorms_` 分离模块；接入 `pre_attention_add_norm_`（FusePreAttentionAddNorm）+ `fused_all_reduce_norm_add_pre_attn_`/`_post_attn_`；跨层 residual handoff（fp16/bf16 `use_fused_add_layernorm_=true`；非首层 `need_add_residual_before_attn_`；非末层 `need_add_residual_after_mlp_=false`）；TP=1 修复（`GetModelCommunicator()` 判空：pre-attn 走普通融合路径 need_add_residual=false、MoE 输出经 `adds_` 折入）
18. `csrc/models/base/fake_weight_for_test.h` — 非 CUDA/ACL 后端用 `half_float::half` 便携 fp32→fp16 转换（消除 cuda-only `__float2half` 依赖）
19. 测试：`csrc/kernels/kunlun/kunlun_kernel_test.cpp`（FusedAddLayerNormTest / NoBiasTest / Benchmark）、`3rdparty/.../layernorm_test.cu`（InvokeFusedAddLayerNorm）、`csrc/kernels/nvidia/kernel_wrapper_test.cpp`（InvokeFusedAddLayerNormTest）、`csrc/layers/misc_layer_test.cpp`（AddNormLayerTest：legacy 默认/显式 RMSNORM/LAYERNORM/in-place 别名 4 case）、`csrc/modules/basic/add_norm_test.cpp`（ForwardRMSNormDefault / ForwardRMSNormExplicit / ForwardLayerNorm / ConstructorInvalidNormType / AddNormLayerInit）、`csrc/modules/CMakeLists.txt`（注册 add_norm_test）

**改动组 3 — embedding D2D 消除（提交 392eb866a，已完成）**

20. `csrc/models/base/model_delegate.h` — 虚签名 `EmbedTokensUseGpu(Tensor&, ForwardingContext&, Tensor& emb_output)`（emb_output 调用方持有）
21. `csrc/models/common/common_model.h/.cpp` — `EmbedTokensUseCpu`/`EmbedTokensUseGpu` 加 `Tensor& emb_output` 出参（lookup 与 TP>1 AllGather 均围绕 emb_output）；`LookupEmbedding`：batch_shared_active 时 `emb_output = &hidden_buffer_tensors_0[0]`（staging），`GatherFirstDimLayer` 直接从 scratch dedup-gather 到 `residual_buffer`，**删除全量 D2D 中转**；非 batch_shared 时 `emb_output = &residual_buffer[0]`（行为不变）
22. `csrc/runtime/speculative/mtp/mtp_decoder.cpp` — 调用点传 `residual_buffer[0]`

**改动组 4 — lm_head D2D 消除 + 采样按行 gather（提交 d48b84f47/ba3914650/fba6ae848/a47acb19c/367aa8ea5，已完成）**

23. `csrc/configure/schedule_config_parser.cpp` — `enable_batch_shared` 与 `min_flexible_cache_num>0` 配置期互斥（告警 + 关闭 batch_shared；token 下标漂移与 dedup 布局不自洽）
24. `csrc/runtime/forward_request.h` — `ForwardRequest` 加 `size_t own_logits_row_num = 1`（物理值：dedup 自有 logits 行数）
25. `csrc/runtime/executor_infer_request.h/.cpp` — `own_logits_row_num` 字段（默认 `kStepGenerateTokenNum`）；`GetSamplingRequest` 把 `&shared_req_ids` 填入 `SamplingRequest`（生命周期同请求对象）
26. `csrc/runtime/sampling_request.h` — 加 `const std::vector<int64_t>* shared_req_ids`（逐前缀 token 源请求 id，trie 节点创建者拍平）与 `size_t own_logits_row_num = 1`
27. `csrc/executor/model_builder.h` — `ReorderInferRequests`：`own_logits_row_num = ComputeExecutionSamplingTokenNum(req)`（custom-logits 请求收缩为 slice 中 `i >= shared_r` 的自有位置数，区间算术实现；非 custom-logits 原样返回），`logits_offset` 按它紧凑累加；`sampling_token_num` 保持逻辑值不收缩
28. `csrc/models/base/model_input.cpp` — `ParseFromRequests` 的 `total_sampling_token_num_` 按 `own_logits_row_num` 累加；`PrepareBatchShared`：input-refit 运行期兜底断言（dedup 跳过但 sampling 行数已收缩的冲突报错）、`is_valid_source` 源请求 P5 约束（仅消费端会 gather 时校验 + `validated_src_index` 备忘去重）、`logits_idx_list` 用 dedup 行号登记（`dedup_row_offset` 推进）
29. `csrc/models/common/common_model.cpp` — `LmHead`：删除「恢复共享前缀」块（全量 D2D + `GatherFirstDimLayer(full_idx_from_shared)`），替换为 fail-loud 守卫（BatchShared 与 `transformer`/`layernorm` 中间层目标不兼容）；dedup 布局贯穿 lm_head/softmax
30. `csrc/samplers/sampler.h/.cpp` — `req_id_to_index_` 成员；`CopyProbsOutput`：any_shared 时建完整 req_id→下标映射（always clear），打分请求逐逻辑位置换算行号（自有位置 `logits_offset + self_own_ordinal`，共享位置 `src.logits_offset + (index - src_shared)`）；`CopyProbsOutputToRequests`：结果 token 同构 gather（产出 `logits_custom_length` 个 token，全复用请求非空；映射复用 `CopyProbsOutput` 所建）
31. 测试修复：`csrc/models/base/model_input_cur_pairs_test.cpp`、`csrc/models/gpt_moe/gpt_moe_test.cpp`、`csrc/samplers/sampler_test.cpp` — 单测直构请求补 `own_logits_row_num` 显式赋值（与生产 `ParseFromRequests`/`model_builder` 一致）

### C. 调用链影响【必填】
- `XpuFlashAttentionContext` — 唯一生产调用方 `flash_attention_layer.cpp:191`（同步更新）；测试直调走 wrapper 直调用例
- `KunlunForwardParams` — 构造方：生产 1 处（`flash_attention.cpp`）+ 测试 3 处，全部显式赋值两新字段
- `ModelDelegate::EmbedTokensUseGpu` — 虚签名变更，子类 `CommonModel` 与调用方（`LookupEmbedding` / `mtp_decoder.cpp`）同步；无其他 override
- `AddNormLayer::Init` — 参数向量向后兼容（第 2 参数可选）；既有单参数调用点行为不变（RMSNORM 默认）
- `AddNorm`/`FusePre/PostAttentionAddNorm`/`FusedAllReduceNormAdd` 构造函数 — 新参带默认值 `"rmsnorm"`，既有调用点（非 gpt_moe 模型）源兼容
- `GptMoeDecoderLayer` — 接口不变（`Forward` 签名同旧）；内部 buffer 流向改变（跨层 handoff + TP=1/TP>1 分叉），仅 gpt_moe 模型受影响
- `LookupEmbedding` — 所有 `CommonModel` 派生模型共用；非 batch_shared 路径行为不变（emb_output 即 residual_buffer[0]）
- `ForwardRequest.sampling_token_num` — **语义收窄为逻辑值**：执行期行数一律看 `own_logits_row_num`；调度/规划侧仍按完整 `logits_custom_length` 预留上界（双值语义）
- `Sampler::CopyProbsOutput`/`CopyProbsOutputToRequests` — 非 batch-shared 批零行为变化（`shared_size==0` 退化为原连续拷贝语义，`req_id_to_index_` 保持空）
- 上游只读链路（目标 1）：`ShouldFlashUseCache` → `model_input->use_cache` → `flag_tensor` → `flash_attention.cpp` 消费；NVIDIA `AttenVarlen` 同源消费，无分叉

### E. 测试要点【必填】
- [unit] `kunlun_layer_test --gtest_filter=*FlashAttention*`：既有用例回归 + `KVScatterSkippedWhenUseCacheFalse`（哨兵断言 scatter 被跳过）+ `LodDevicePtrPathMatchesFallback`（设备镜像 vs nullptr 回退 bit-exact）
- [unit] `kunlun_kernel_test`：`FusedAddLayerNormTest` / `FusedAddLayerNormNoBiasTest`（数值正确性）+ `FusedAddLayerNormBenchmark`（性能参考）
- [unit] nvidia `kernel_wrapper_test`：`InvokeFusedAddLayerNormTest`；LLM_kernels `layernorm_test.cu`
- [unit] `misc_layer_test`：`AddNormLayerTest`（legacy 默认 / 显式 RMSNORM / LAYERNORM / in-place 别名 4 case）
- [unit] `add_norm_test`：`ForwardRMSNormDefault` / `ForwardRMSNormExplicit` / `ForwardLayerNorm` / `ConstructorInvalidNormType`（非法 norm_type 抛异常）/ `AddNormLayerInit`（Init 参数解析）
- [unit] `sampler_test` / `model_input_cur_pairs_test` / `gpt_moe_test`：既有用例全量回归（含 `PrepareDeviceLogitsRejectsRangePastCapacity` 物理行数越界修订）
- [compile] `WITH_KUNLUN=ON` 与 `WITH_CUDA=ON` 双工具链全量编译（改动组 1 实例化声明同步、改动组 2 双后端 wrapper、fake_weight 便携转换均为编译期硬暴露）
- [integration] 端到端（带卡容器）：① gpt_moe 打分/生成输出与改动前逐 token 一致（add_norm 融合 + lm_head gather 数值等价）；② batch_shared 打分批（含全复用请求）正确结束并返回 `logits_custom_length` 行概率；③ max_new_tokens=1 负载 greedy 一致 + xprofiler 计数（H2D -2×L/step、reshape_and_cache=0、embed/lm_head D2D 归零、lm_head_proj/softmax 行数收缩）；建议人工触发 + 人工判定

### G. 风险待办【必填】
- dedup 三处一致性（改动组 4）：`model_builder` 行数计算 / `model_input` 行号登记 / `sampler` 行号换算，任一漂移即静默错位——由单测 + fail-loud 断言（源请求不在批内、越界）兜底
- `own_logits_row_num` 默认值 1：单测直构请求漏设置会越界/取错行（已在 3 个测试文件修复，review 需警惕新增直构点）
- gpt_moe TP=1 buffer 流向：AllReduce no-op 时 MoE 输出在 `reduce_buffer_tensors`，跨层 handoff 不适用（`adds_` 兜底，提交 1d4d16cf9 修复）；多卡验证待容器
- BatchShared 兼容面收窄：flexible cache（配置期关）、input-refit（运行期断言）、transformer/layernorm 中间层目标（fail-loud）三类场景被排除——需确认线上无此类组合负载
- `FusedAllReduceNormAdd` LayerNorm 路径走 tp_comm + Fuse*AddNorm（非 custom 融合），多卡性能收益取决于 tp_comm 路径开销
- 目标 1 遗留：`flash_attention_layer.cpp:175` 的 `StreamSynchronize` 不动（超范围，澄清已排除）；MLA use_cache 门控（rev4 回退，平台对齐）

### Env 执行环境提示【必填】
- 本次改动能否在编码环境内做语法/类型级自检：**不能**——编码环境为 macOS（darwin），无 XPU/CUDA SDK 工具链，无法本地编译验证；仅能做静态 review
- 是否涉及需要容器内才能验证的行为：是——XPU/CUDA kernel 行为（VectorParam H2D 跳过、scatter 跳过、fused add_layernorm 数值）、多卡（TP>1 AllReduce 融合路径）、batch_shared 端到端布局
- 建议的验证范围（增量单测目标）：`kunlun_layer_test --gtest_filter=*FlashAttention*`；`kunlun_kernel_test --gtest_filter=*FusedAddLayerNorm*`；nvidia `kernel_wrapper_test --gtest_filter=*LayerNorm*`；`misc_layer_test --gtest_filter=*AddNorm*`；`add_norm_test`；`sampler_test`；`model_input_cur_pairs_test`；`gpt_moe_test`；双后端全量编译
- 是否预判需要集成测试：是——输出一致性、batch_shared 打分批生命周期、性能计数均需带卡环境；建议自动化程度：需人工触发 + 人工判定结果（性能计数对比无现成断言）
