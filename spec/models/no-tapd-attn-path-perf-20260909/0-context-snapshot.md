## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：2
- 关键结论数：11；待确认缺口数：0
- 最近一次更新阶段：design（rev6 范围扩展重写）
- 范围变更（rev6）：原「优化项02+03（attn 路径）」扩展为 4 大项（+ add_norm 融合、embed D2D、lm_head/采样 gather）。扩展的 3 项**未做新的 ai_docs 检索**（用户在分支上直接施工，文档为按提交记录回写），相关结论均以代码调研（分支提交 diff）为依据；原 BatchShared 专项文档（code_wiki/6.1、6.）与目标 3/4 相关，恢复为参考背景但未重读原文。

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/1.2. 核心特性与架构特点.md` — 相关原因：多后端统一接口范式 — 结论摘要：上层基于统一接口、后端差异由编译单元替换（KUNLUN 细节 ai_docs 覆盖有限）
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — 相关原因：kernels/layers/modules 归属划分 — 结论摘要：`modules/basic/` 与 `kernels/kunlun|nvidia/` 均归 models 子域
- [design 补充] 无新增 ai_docs 命中——扩展范围（add_norm/emb_output/lm_head gather）的专项检索未执行，以分支提交（见 2-coding-snapshot §修复历史 rev6）为准

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】

**目标 1（attn 路径，原优化项02+03）**：
- KUNLUN xfa `VectorParam`/`use_cache` 无 ai_docs 专项文档，细节以代码为准：正确模式以 `XpuFlashMlaAttention`（`attention_kernel_wrapper.cpp:492-501`，device_ptr 传入 VectorParam 第三成员）与 NVIDIA `AttenVarlen`（`attention_kernel_wrapper.cpp:218/261-276`，use_cache 门控）为参照
- `flag_tensor` 是 `AttentionForwardContext` 的成员：`FlashAttention::Forward` 参数名 `forward_context`（CUDA 分支 136 行已有消费先例），读法 `forward_context.flag_tensor.GetPtr<bool>()[0]`
- `KunlunForwardParams` 两新字段 `qlod_device`/`use_cache` 与 wrapper 两新参数均**必填无默认值**（rev5/提交 ddecce8c2 落地）：全部构造点（生产 1 + 测试）显式赋值；单测原则：显式构建全部参数，不依赖默认值
- [rev4 回退结论] MLA 的 KV cache 写入**不做 use_cache 门控**：CUDA MLA 路径不感知 use_cache，Kunlun 单侧门控造成平台间行为分叉；平台对齐优先

**目标 2（add_norm 融合）**：
- `AddNormLayer` 的 norm 分派由 `norm_type_` 字段驱动：`Init` 参数向量第 2 位可选 `NormType`（缺省 RMSNORM 保持向后兼容）；module 层（`AddNorm` 等 4 个）构造函数以字符串 `"rmsnorm"`/`"layernorm"` 透传，非法值 `KLLM_THROW`
- KUNLUN fused kernel：`infer_ops::fused_add_layer_norm`（mean-subtracting，`z = layer_norm(x+y)`、`z_add = x+y`；in-place 映射 x/z=input、y/z_add=residual）；NVIDIA 侧恢复 LLM_kernels `InvokeFusedAddLayerNorm`（legacy gpt_moe-branch 融合 kernel：无 per-channel beta、one-pass statistics、opt_version=2）
- `FusedAllReduceNormAdd` 的 custom 融合层（`AllReduceResidualAddNormLayer`）**仅支持 RMSNorm**：`use_custom = use_custom && (norm_type_ == RMSNORM)` 最后门控，LayerNorm 走 tp_comm + `Fuse*AddNorm` 回退路径（两 flavor 均支持）
- gpt_moe 跨层 residual handoff 镜像 `SimpleDecoderLayer`：fp16/bf16（`use_fused_add_layernorm_`）下非首层 `need_add_residual_before_attn_=true`（上层 MoE 输出留在 shared buffer，由本层 fused pre-attn add+norm 折入）、非末层 `need_add_residual_after_mlp_=false`（本层 MoE residual 延迟到下层）；TP=1（`GetModelCommunicator()==nullptr`）时 AllReduce 是 no-op，pre-attn 走普通融合路径（residual 已完整）、MoE 输出经 `adds_` 直接折入（提交 1d4d16cf9 修复）
- 测试权重工具 `fake_weight_for_test.h` 的 fp32→fp16 转换在非 CUDA/ACL 后端（KUNLUN）须用 `half_float::half` 便携实现（`__float2half` 为 cuda-only 内建，提交 f07df6977 修复）

**目标 3（embedding D2D）**：
- `emb_output` 所有权语义：**调用方持有**（`residual_buffer` 或 batch-shared staging scratch）；`EmbedTokensUseGpu` TP>1 的 AllGather 也围绕 `emb_output` 展开（`emb_output_tensors` 局部向量 + 回写）
- batch_shared 激活时 embedding 直接写 `hidden_buffer_tensors_0` scratch，`GatherFirstDimLayer` 从 scratch dedup-gather 到 `residual_buffer`（索引 `shared_idx_from_full_tensor`），不再有全量 D2D 中转

**目标 4（lm_head/采样 gather）**：
- dedup 布局**三处一致性约束**：① `model_builder.h` ReorderInferRequests 的行数计算（`ComputeExecutionSamplingTokenNum`）② `model_input.cpp` `logits_idx_list` 的 dedup 行号登记（`dedup_row_offset` 按 `own_logits_row_num` 推进）③ `sampler.cpp` `CopyProbsOutput`/`CopyProbsOutputToRequests` 的行号换算——任一不一致即静默错位
- **双值语义**（提交 ba3914650，修复 finish token 缺失）：`sampling_token_num` = 逻辑值（采样输出位置数，打分请求恒为 `logits_custom_length`，**绝不收缩**——全复用共享前缀的请求收缩到 0 会导致 `sampling_result_tokens` 空、finish token 缺失、请求永不结束）；`own_logits_row_num` = 物理值（dedup 后自有 logits buffer 行数，`logits_offset` 按它累加）；非 custom-logits 请求两者相等
- 源请求 P5 约束（fail-loud）：供出共享前缀概率行的源请求必须 custom-logits 且 logits slice 为 `[(0, R)]` 单连续区间，`row = src.logits_offset + (index - src_shared)` 才成立；**仅当消费端会 gather 时才校验**（普通生成请求只做隐藏态去重，采样绝不跨请求 gather，提交 a47acb19c 收窄）
- `req_id_to_index_` 映射由 `CopyProbsOutput` 统一建立（always clear + 按 any_shared 条件重建），`CopyProbsOutputToRequests`（后调用）直接复用；源请求可能排在本请求之后，gather 前必须建完整映射
- `shared_req_ids` 是 `SamplingRequest` 的裸指针字段，指向 `ExecutorInferRequest::shared_req_ids`（生命周期同请求对象，采样 pass 内有效）

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- ~~02/03 修改后测试兼容性~~ — 已查实关闭（必传无默认值策略，全部构造点显式赋值）
- 扩展 3 项（add_norm/emb/lm_head）无 ai_docs 检索记录，文档按提交 diff 回写；若 review 需要可补充检索 `code_wiki` 的 norm/模块章节

## D. 供 review 核对的约束清单【必填】
- 目标 1：显式实例化声明与 fp32 stub 特化均须与新签名同步（漏改即编译失败）；`kvlod_device` 与 `qlod_device` 传同一设备张量（对齐 host 侧别名）；fp16 模板与 bf16 特化两处都要改；MLA 不做门控（平台对齐 CUDA）
- 目标 2：`AddNormLayer::Init` 向后兼容（单参数调用 = RMSNORM 默认）；Ascend 非 RMSNORM 显式报错；`FusedAllReduceNormAdd` custom 路径 RMSNORM-only 门控在 use_custom 所有置 true 路径之后；gpt_moe TP=1 与 TP>1 的 buffer 流向不同（TP=1 MoE 输出在 reduce_buffer_tensors，须 `adds_` 折入）
- 目标 3：`emb_output` 全部调用方（含 `mtp_decoder.cpp`）已同步新签名（虚函数 `ModelDelegate::EmbedTokensUseGpu` 签名变更，子类与调用方必须一致）
- 目标 4：dedup 三处一致性；`sampling_token_num` 逻辑值绝不收缩；BatchShared 与 flexible cache 配置期互斥、与 input-refit 运行期断言兜底、与 transformer/layernorm 中间层目标 fail-loud；单测直构 `ForwardRequest`/`SamplingRequest` 须显式设置 `own_logits_row_num`（默认 1 会导致越界/取错行，提交 367aa8ea5/a47acb19c 修复）
- 全局：NVIDIA 路径与 KUNLUN 路径行为对齐（add_norm 双后端同分派、embedding/lm_head 改动平台无关）；不改 `ai_docs` 声明的任何对外不变量
