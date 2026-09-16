## Summary Card【必读】
- 改动范围（implementation_scope）：**rev6 范围扩展重写**——分支 `kunlun-gptmoe-opt-0910`（merge-base `8aecf285f` → HEAD `367aa8ea5`）共 16 个提交、53 个业务文件（另有 spec 6 文件），覆盖 change-plan 4 个改动组全部 31 个改动点：① attn 路径 h2d/use_cache（6 文件）② add_norm 融合算子（20 文件）③ embedding D2D 消除（4 文件）④ lm_head dedup 贯穿 + 采样 gather（14 文件）；受影响模块：`csrc/kernels/`（kunlun+nvidia+3rdparty）、`csrc/layers/`、`csrc/modules/basic/`、`csrc/models/`（base/common/gpt_moe/deepseek_v3/v4/qwen3_5）、`csrc/samplers/`、`csrc/runtime/`、`csrc/executor/`、`csrc/configure/`
- 调用链摘要（call_chain_summary）：
  - ① `flash_attention.cpp`（KUNLUN 分支，下传 qlod_device + 消费 flag_tensor）→ `FlashAttentionLayer::ForwardT` → `XpuFlashAttentionContext`（VectorParam 第三成员设备指针）+ `XpuReshapeCachedKV`（use_cache 门控）
  - ② `AddNorm`/`FusePre/PostAttentionAddNorm`/`FusedAllReduceNormAdd`（norm_type_str 透传）→ `AddNormLayer::Forward`（norm_type_ 分派）→ KUNLUN `XpuFusedAddLayerNorm` / NVIDIA `InvokeFusedAddLayerNorm`；gpt_moe `GptMoeDecoderLayer::Forward`（pre-attn 融合 → MHA → AllReduce+融合 post-attn → gates → MoE → residual handoff/TP=1 adds_）
  - ③ `LookupEmbedding`（emb_output 指向 scratch 或 residual_buffer）→ `EmbedTokensUseGpu/Cpu`（lookup + AllGather 围绕 emb_output）→ `GatherFirstDimLayer`（scratch dedup-gather，无 D2D 中转）
  - ④ `model_builder.ReorderInferRequests`（own_logits_row_num 收缩 + logits_offset 紧凑）→ `ModelInput::PrepareBatchShared`（dedup 行号登记 + P5 源约束 + 兜底断言）→ `CommonModel::LmHead`（dedup 贯穿，无还原块，fail-loud target 守卫）→ `Sampler::CopyProbsOutput`（共享行按源请求 gather）→ `CopyProbsOutputToRequests`（结果 token 同构 gather，全复用请求非空）
- 兼容风险（compat_risks）：`XpuFlashAttentionContext` 两参数与 `KunlunForwardParams` 两字段必填无默认值（全部构造点显式赋值）；`ModelDelegate::EmbedTokensUseGpu` 虚签名变更（子类+调用方已同步，无其他 override）；`AddNorm*` 构造函数新参带默认值 `"rmsnorm"`（既有调用点源兼容）；`sampling_token_num` 语义收窄为逻辑值（执行期行数一律看 `own_logits_row_num`，单测直构点已全部补显式赋值）；BatchShared 兼容面收窄（flexible cache 配置期互斥 / input-refit 运行期断言 / transformer+layernorm 目标 fail-loud）
- 测试前置（test_prep）：需带卡容器，`WITH_KUNLUN=ON` / `WITH_CUDA=ON` 双工具链 + `-DWITH_TESTING=ON`；首轮验证顺序：编译 → 既有用例全量回归 → 新增用例（FlashAttention 2 + add_norm 系 10+）→ batch_shared 打分批端到端
- 需回源（needs_reread）：无（31/31 改动点已按提交记录映射，无 design 未决项）

## Verification Handoff【必填】
- 本地自检能力：**无编译条件，未验证**（编码环境 macOS 无 XPU/CUDA SDK；仅做静态复核——4 个改动组的签名一致性、构造点完备性、dedup 三处行号换算一致性已按提交 diff 人工核对）
- 增量单测范围（unit_test_targets）：
  - `kunlun_layer_test --gtest_filter=*FlashAttention*`（既有 2 用例回归 + 新增 `KVScatterSkippedWhenUseCacheFalse`、`LodDevicePtrPathMatchesFallback`）
  - `kunlun_kernel_test --gtest_filter=*FusedAddLayerNorm*`（`FusedAddLayerNormTest` / `FusedAddLayerNormNoBiasTest` / `FusedAddLayerNormBenchmark`）
  - nvidia `kernel_wrapper_test --gtest_filter=*LayerNorm*`（`InvokeFusedAddLayerNormTest`）；LLM_kernels `layernorm_test.cu`
  - `misc_layer_test --gtest_filter=*AddNorm*`（`AddNormLayerTest` 4 case）
  - `add_norm_test`（`ForwardRMSNormDefault` / `ForwardRMSNormExplicit` / `ForwardLayerNorm` / `ConstructorInvalidNormType` / `AddNormLayerInit`）
  - `sampler_test` / `model_input_cur_pairs_test` / `gpt_moe_test` 既有用例全量回归
  - 双后端全量编译（`WITH_KUNLUN=ON`、`WITH_CUDA=ON`）
- 覆盖缺口对照（change-plan §E → 增量单测）：
  - [unit] attn 新增 2 用例 → ✓ 已编写（提交 bd4a2ea66）
  - [unit] add_norm 系 10+ 用例 → ✓ 已编写（提交 01561f32c/e77408a72/105f4af14）
  - [unit] sampler/model_input/gpt_moe 回归 → ✓ 既有用例已按新语义修订（提交 a47acb19c/367aa8ea5）
  - [compile] 双后端全量编译 → ✗ 未覆盖（编码环境无工具链，容器侧执行）
  - [integration] 输出一致性 + batch_shared 生命周期 + profiler 计数 → ✗ 未覆盖（需带卡端到端环境）
- 是否需要集成测试：**是**（`pending_integration_decision`）：① gpt_moe 融合前后输出逐 token 对比（含 TP>1）；② batch_shared 打分批（含全复用请求）正确结束且返回 `logits_custom_length` 行概率；③ max_new_tokens=1 负载 greedy 一致 + xprofiler 计数（H2D -2×L/step、reshape_and_cache=0、embed/lm_head D2D 归零、lm_head_proj/softmax 行数收缩）；建议自动化程度：需人工触发 + 人工判定结果
- 已知不确定项（供容器侧失败归因参考）：
  - **可能导致编译失败**：① 改动组 1 的显式实例化声明/fp32 stub 漏同步（已按 diff 核对四同步，预期通过）；② `fake_weight_for_test.h` 的 `half_float` 头路径（`3rdparty/half/include/half.hpp`）在 KUNLUN 工具链的可用性（提交 f07df6977 修复后预期通过）
  - **可能导致测试失败**：① `LodDevicePtrPathMatchesFallback` 假设 xfa kernel 确定性（同输入 bit-exact），若平台存在非确定性归约需放宽为 `EXPECT_NEAR`；② gpt_moe 融合 add_layernorm 与分离 Add+Layernorm 的数值容差（fused one-pass 统计 vs 分离两步，fp16 下可能有 ULP 级差异——单测已用 fp16 容差断言，端到端逐 token 对比若失败优先排查此处）；③ batch_shared 打分批的源请求跨请求 gather 依赖同批调度（`req_id_to_index_` 找不到源请求会 fail-loud 报错而非静默错位）
  - **多卡专属**：TP>1 的 `FusedAllReduceNormAdd` LayerNorm 路径走 tp_comm + Fuse*AddNorm 回退（非 custom 融合层），功能正确性无虞、性能收益需 profiler 确认；gpt_moe 跨层 residual handoff 依赖 AllReduce 实际搬运上层 MoE 输出，TP=1 已独立修复（提交 1d4d16cf9）
- 工作区状态：**全部改动已提交**（分支 `kunlun-gptmoe-opt-0910`，HEAD `367aa8ea5`，工作区干净）；容器侧以 `git rev-parse HEAD == 367aa8ea5dba135e29f5483b78079d9edc6689a1` 校验

## 修改文件清单（53 业务文件，按改动组）

**改动组 1 — attn 路径（6 文件，提交 bd4a2ea66 + ddecce8c2）**
| 文件 | 改动 |
|---|---|
| `csrc/kernels/kunlun/attention_kernel_wrapper.h` | 声明尾部参数 qlod_device/kvlod_device（必传无默认值） |
| `csrc/kernels/kunlun/attention_kernel_wrapper.cpp` | fp16 模板 + bf16 特化 + fp32 stub + 实例化声明四同步；VectorParam 第三成员设备指针 |
| `csrc/layers/flash_attention_layer.h` | KunlunForwardParams 加 qlod_device/use_cache（必传无默认值） |
| `csrc/modules/basic/flash_attention.cpp` | KUNLUN 分支下传 qlod_device + 消费 flag_tensor |
| `csrc/layers/kunlun/flash_attention_layer.cpp` | FA 调用传设备 lod（直接解引用）+ KV scatter use_cache 门控 |
| `csrc/layers/kunlun/kunlun_attention_test.cpp` | 新增 2 用例 + 既有用例完备输入整改 |

**改动组 2 — add_norm 融合（20 文件，9 提交）**
| 文件 | 改动 |
|---|---|
| `csrc/kernels/kunlun/basic_kernel_wrapper.h/.cpp` | 新增 XpuFusedAddLayerNorm（infer_ops 后端，3 dtype 实例化） |
| `3rdparty/LLM_kernels/.../layernorm/layernorm.cu/.h` | 恢复 InvokeFusedAddLayerNorm（legacy kernel，static_cast nullptr 修复） |
| `csrc/kernels/nvidia/basic_kernel_wrapper.h/.cpp` | InvokeFusedAddLayerNorm 声明与包装 |
| `csrc/layers/add_norm_layer.h` | norm_type_ 成员（RMSNORM 默认） |
| `csrc/layers/kunlun|nvidia|ascend/add_norm_layer.cpp` | Init 可选 norm_type 解析 + Forward/Init 按 flavor 分派（ascend 非 RMSNORM 报错） |
| `csrc/modules/basic/add_norm.h/.cpp` | 构造函数 norm_type_str（默认 "rmsnorm"，非法值 KLLM_THROW） |
| `csrc/modules/basic/fuse_pre_attention_add_norm.h/.cpp` | 构造函数透传 norm_type_str |
| `csrc/modules/basic/fuse_post_attention_add_norm.h/.cpp` | 构造函数透传 norm_type_str |
| `csrc/modules/basic/all_reduce_fused_norm_add.h/.cpp` | 支持 layernorm；use_custom 最后按 RMSNORM 门控 |
| `csrc/models/gpt_moe/gpt_moe_model.h/.cpp` | 融合路径接入 + 跨层 residual handoff + TP=1 修复（adds_ 兜底） |
| `csrc/models/base/fake_weight_for_test.h` | 非 CUDA/ACL 后端 half_float 便携 fp16 转换 |
| 测试 5 文件 + `csrc/modules/CMakeLists.txt` | kunlun_kernel_test / layernorm_test.cu / kernel_wrapper_test / misc_layer_test / add_norm_test 新用例；注册 add_norm_test |

**改动组 3 — embedding D2D（4 文件，提交 392eb866a）**
| 文件 | 改动 |
|---|---|
| `csrc/models/base/model_delegate.h` | EmbedTokensUseGpu 虚签名加 emb_output 出参 |
| `csrc/models/common/common_model.h/.cpp` | EmbedTokensUseGpu/Cpu 出参化；LookupEmbedding batch_shared 走 scratch + dedup-gather（删全量 D2D 中转） |
| `csrc/runtime/speculative/mtp/mtp_decoder.cpp` | 调用点传 residual_buffer[0] |

**改动组 4 — lm_head dedup 贯穿 + 采样 gather（14 文件，5 提交）**
| 文件 | 改动 |
|---|---|
| `csrc/configure/schedule_config_parser.cpp` | batch_shared 与 flexible cache 配置期互斥 |
| `csrc/runtime/forward_request.h` | own_logits_row_num 字段 |
| `csrc/runtime/executor_infer_request.h/.cpp` | own_logits_row_num 字段；GetSamplingRequest 填 shared_req_ids |
| `csrc/runtime/sampling_request.h` | shared_req_ids 指针 + own_logits_row_num 字段 |
| `csrc/executor/model_builder.h` | ComputeExecutionSamplingTokenNum（own_logits_row_num 收缩 + logits_offset 紧凑累加，区间算术） |
| `csrc/models/base/model_input.cpp` | total 按 own 累加；PrepareBatchShared 兜底断言 + P5 源约束（consumer_gathers 收窄 + 备忘去重）+ dedup 行号登记 |
| `csrc/models/common/common_model.cpp` | LmHead 删恢复块（D2D+GatherFirstDim）→ fail-loud target 守卫；dedup 贯穿 |
| `csrc/samplers/sampler.h/.cpp` | req_id_to_index_；CopyProbsOutput 按行 gather；CopyProbsOutputToRequests 结果 token 同构 gather |
| 测试 3 文件（model_input_cur_pairs_test / gpt_moe_test / sampler_test） | 单测直构请求补 own_logits_row_num 显式赋值 |

## 修复历史（每次完整自包含）
- revision 6（2026-09-15 12:10，范围扩展重写）：按用户指令把 spec 重写为覆盖分支 `kunlun-gptmoe-opt-0910` 全部实际改动（16 提交）。原 rev1-5 的 attn 部分（改动组 1）已提交固化（`bd4a2ea66` 施工 + `ddecce8c2` rev5 必传化），文档描述不变；新增 3 个改动组按提交回写：
  - **改动组 2**（add_norm 融合）：`01561f32c` KUNLUN XpuFusedAddLayerNorm wrapper+单测 → `91599fd74` 恢复 LLM_kernels cuda kernel + AddNormLayer norm_type 分派（三后端）+ 4 个 module 构造函数透传 → `e77408a72` 5 文件单测 → `f07df6977` KUNLUN cuda-only 头修复（half_float）→ `2b83cb48a` nullptr static_cast 修复 → `58d64a07c` FusedAllReduceNormAdd 放开支持 layernorm → `105f4af14` AddNormLayerInit 单测 → `2aa216334` gpt_moe 接入融合 + 跨层 residual handoff → `1d4d16cf9` TP=1 buffer 使用错误修复（adds_ 兜底 + communicator 判空）
  - **改动组 3**（embedding D2D）：`392eb866a` EmbedTokensUseGpu/Cpu 出参化 + LookupEmbedding scratch 直写（删全量 D2D 中转）+ mtp_decoder 同步
  - **改动组 4**（lm_head dedup 贯穿）：`d48b84f47` 删 LmHead 恢复块 + own 行数收缩 + shared_req_ids 下传 + CopyProbsOutput 按行 gather + 三类 fail-loud 守卫 → `ba3914650` 拆分 sampling_token_num（逻辑）/own_logits_row_num（物理），修复全复用请求 finish token 缺失（500QPS planning_task 断言崩溃）+ 结果 token 同构 gather → `fba6ae848` own_num 区间算术 + req_id_to_index_ 统一由 CopyProbsOutput 建 → `a47acb19c` kunlun 单测修复（P5 约束收窄至 consumer_gathers + 容量越界用例补 own 字段）→ `367aa8ea5` cuda 单测修复 part1（3 测试文件补 own_logits_row_num）
- revision 5（2026-09-10 12:30，用户指令：layer 参数字段同 wrapper 必传策略）：`KunlunForwardParams` 两字段移除默认值；单测补显式赋值；全部构造点无默认值依赖。（提交固化：`ddecce8c2`）
- revision 4（2026-09-10 11:36，用户回退 MLA 附带项）：改动组 3（原 MLA 门控三处）全部回退，MLA 恢复无条件写入（CUDA MLA 不感知 use_cache，平台对齐）；有效范围收窄为 11 改动点/6 文件。
- revision 3（2026-09-10 11:32，用户重构 + FIX-1/FIX-2 整改）：用户重构（qlod_dev_ptr 直接解引用、删空保护）暴露 4 处测试空指针崩溃链 → FIX-2 完备输入整改（3 用例补 qlod_dev 设备镜像 + identity norm 权重；LodDevicePtrPathMatchesFallback 重构为 wrapper 直调）。
- revision 2（2026-09-10 11:16，必传 + fp32 stub 漏改）：wrapper 两新参数去默认值改必传；自查修复 fp32 stub 特化签名漏同步（P1 级编译失败隐患）。
- revision 1（2026-09-10 11:05，首次施工）：attn 路径 14/14 改动点按原计划 §B 落盘。
