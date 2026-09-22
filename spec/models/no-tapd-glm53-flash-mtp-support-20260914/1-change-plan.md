# GLM-5.3-Flash MTP 设计方案

核对日期 2026-09-18，实现基线 `5383ca9edf02f699ecbacdeff5772f4a360aca93`（GLM53FlashMTP）。本文件描述该基线与本地 Review 小修复后的结构与行为，补丁尚未提交；G01–G06 单列防护和验证状态，测试源码存在不等于已通过。r6 从零实施步骤由本版取代。

## A. 总体结构与适用范围

MTP 使用已有驱动，新增模型接入与 KPOOL 多 token 写入，并扩展 KDA 对短 context 的处理：

```text
main: CommonModel::Forward
        → Glm5NextModel::LayerForward（mHC + KDA/DSA 骨干）
        → final_mhc + model.norm → 保存全 token 的 D 宽 hidden → logits

draft: MtpDecoder::ExecuteForward
        → UpdateBeforeForward(kNextN) → Parse/attention metadata
        → GPU embedding → Glm5NextMtpDraftModel::ForwardLayer
        → Glm5NextMtpLayer（norm/gather/concat/eh_proj/AllGather）
        → Glm5NextDecoderLayer（普通 norm/residual + DSA/MoE）
        → shared_head.norm → 保存 D 宽 hidden → LmHeadPost → sampling
```

符号：D=hidden_units，H=hc_mult，K=mtp_step_num，P=GetDecodeTokenNumThreshold()，C=index_kpool，R=C-1+P，E=bucket 内每请求输入 token 数，A=num_accepted_tokens，B=max_batch_size，T=max_step_token_num。

本范围为单 NextN、NVIDIA、BF16 激活、固定 chain MTP。GLM KPOOL 现有参数为 C=4、head dim=128、index_topk=2048、page size=64；生成脚本覆盖 K=0..5。MTP+blocked multi-token KV 且无 PTP 时 P=K+1；P 是进程静态值。支持范围、启动检查和运行验收是三件不同的事：当前没有完整 GLM 专用配置准入，也没有本轮 GPU 报告。

## B. 模型、权重与 hidden 协议

### B1. 复用同一个 decoder

[glm5_next_model.cpp](../../../csrc/models/glm5_next/glm5_next_model.cpp) 的 Glm5NextDecoderLayer 根据 layer_idx 与 num_layer 分支。骨干创建 pre/post attention Mhc，按 kda_layers 选择 KDA/MLA；NextN 创建 input/post-attention RMSNorm，attention 固定 MLA，FFN 使用 MoE 与 shared expert。两次残差分别走 Add，不新建旧方案中的 Glm5NextMtpDecoderLayer。

Glm5NextModel::CreateLayers 在采样节点且 K>0 时，仅为 lower_nextn_layer_idx 创建一层 Glm5NextDecoderLayer 和 Glm5NextMtpLayer，再创建 shared_head.norm、外部 hidden 与 Glm5NextMtpDraftModel。使用 CommonModel 的 draft_model_，没有同名字段遮蔽。K=0 或非采样节点不挂 draft。模型构造在 K>0 时于 InitRunConfig 前要求 num_nextn_predict_layers==1，拒绝多层配置，见 G01；K=0 保持原行为。

### B2. 投影与权重

Glm5NextMtpLayer::ForwardProjection 的顺序是：

1. 对本轮 embedding 做 enorm。
2. 从外部 history 按 GetEffectiveNextNGatherIdxTensor gather 到独立工作区，再做 hnorm。
3. 按 `[enorm(e), hnorm(h)]` 沿特征维 concat。
4. eh_proj 计算局部输出，经 TpCommunicator::AllGather 恢复 D 宽。
5. Glm5NextMtpLayer::Forward 调用普通 NextN decoder。

[DeepSeekV3 loader](../../../csrc/models/deepseek_v3/deepseek_v3_weight_loader.cpp) 的 eh_proj 分支按 checkpoint W=[D,2D] 的 axis=0 切片，再按 fc_use_transb_layout_ 决定转置。TP=n、rank=r 时 W_r=W[rD/n:(r+1)D/n,:]，X 为完整 [T,2D]，局部 Y_r=XW_r^T 为 [T,D/n]，AllGather 后为 [T,D]，不做投影结果求和。D=4096、TP4 时 shard=[1024,8192]；设备转置布局可为 [8192,1024]。

[GLM loader](../../../csrc/models/glm5_next/glm5_next_weight_loader.cpp) 规范化 model.language_model 前缀及 shared_experts 名字。K=0、非采样节点或范围外 NextN 权重被过滤；NextN 的 hc_attn/hc_ffn、独立 embedding 和 shared_head.head 被过滤，复用主 embedding/lm_head。APE 由 BF16/FP32 输入转为 FP32 设备数据，compress gate 沿既有路径加载；eh_proj/norm/attention/MoE 不统一强制为同一种权重 dtype。缺权重和非法组合尚没有旧方案承诺的完整预检。

### B3. 保存点与入口边界

K>0 时 Glm5NextModel 构造函数在 InitRunConfig 前将 return_hidden_states_before_norm 设 false；外部缓冲预分配 T*D 个 BF16 元素，保存时按真实 tensor 更新有效 shape/dtype。骨干内部仍保留 H*D residual。

| 写入方 | 保存内容 | 后续消费者 |
| --- | --- | --- |
| target | final_mhc 的 mean 与 model.norm 之后、logits gather 前的全 token [T_main,D] | 本轮第一个 draft |
| draft | 普通 decoder 结果经 shared_head.norm 后的 [T_draft,D] | 下一个 draft |
| 下一轮 target | 新一轮 target norm 后结果，覆盖有效行数 | 新一轮 draft |

[CommonModel](../../../csrc/models/common/common_model.cpp) 的 SaveNextStepHiddenBuffer 在此配置下不复制，SaveNextStepNormedHiddenBuffer 才实际保存。Glm5NextMtpDraftModel::ForwardMhcNormLmHead 只调用 shared_head.norm，不执行 MHC 或 lm_head；随后驱动调用 LmHeadPost。MTP 层没有 squeeze。

当前生产调用规避了通用 head fallback，但代码没有 GLM 专用 Forward(kNextN)/LayerForward(kNextN) 拦截；LayerForward 的 run_mode 参数不控制骨干循环。也没有在 ForwardProjection 入口显式断言历史宽度 D。本文不将使用约定表述为已实现的误用防护，见 G02。

## C. 阶段、KDA 状态与驱动

### C1. 使用现有 run_mode

[mtp_decoder.cpp](../../../csrc/runtime/speculative/mtp/mtp_decoder.cpp) 为每步 NewModelInput 设置 kNextN，并传给 UpdateBeforeForward。它先对 ModelInput(0) 手工脱挂 external gather builder，Parse 后回挂，再构建 draft gather，防止 draft 准备覆盖 main 的 gather 位置。

[ModelInput::ParseFromRequests](../../../csrc/models/base/model_input.cpp) 入口直接赋值 builder_config_->run_mode=run_mode。builder 持有该配置的引用，本次 Build 即可读到阶段；Parse 结束不恢复，下一次调用再更新。没有新增 is_mtp_draft，没有阶段 RAII。

[Kimi flash/paged builder](../../../csrc/models/kimi_k3/attention_meta/kimi_k3_attention_meta_builder.cpp) 先完成 DeepSeekV3 的 MLA/DSA 准备，再在 kNextN 时返回，跳过 KDA pointer/state/conv/chunk 准备和新请求清零。GLM 子类继续准备自己的 KPOOL。因此“draft 不执行 KDA layer”和“draft metadata 不修改 KDA state”由不同环节保证。

[DeepSeek-V4 builder](../../../csrc/models/deepseek_v4/attention_meta/deepseek_v4_attention_meta_builder.cpp) 配套删除 C4 indexer 的 kMain 外层守卫，仅保留 dsv4_attn 非空和请求非空条件。旧实现 builder mode 固定 main，实际一直会进入该准备；现在显式传 kNextN 后仍准备 C4，避免因 mode 传递而漏掉它。这是允许偏离 r6 的源码依据，不能据此声称所有非 main 模式或并发场景已回归，见 G05。

### C2. KDA 的 chain 路径不只用于 speculative verify

mamba_state_buffer 是继承 Kimi 的真实字段，TYPE_BYTES 形状为 [slot_pool_capacity,P,state_block_size]；资源名仍为 mamba_slot，并非模型新增 Mamba 层。物理 line 编号=slot*P+line_in_group，各 layer 在完整物理 stride 内使用自己的 payload。

| 请求阶段与 E | 读取 state_indices | 执行与写回 |
| --- | --- | --- |
| context，E=1 | slot*P | decode 原位推进 canonical line 0，无额外 commit |
| context，1<E<=P | slot*P | chain 写逐 token checkpoint；最后再 commit 最终状态到 line 0 |
| 非 context，E=1 | slot*P+(A-1) | 单 token decode |
| 非 context，E=P>1 | slot*P+(A-1) | chain 写 P 个 checkpoint，后续按接受数选择 |
| 非 context，1<E<P | 不准入 | builder 拒绝，未扩大 speculative 请求契约 |
| draft kNextN | 不准备 KDA | 只准备继承的 MLA/DSA 与 GLM KPOOL |

context 行不使用 A 选择 KDA 状态；非 context 检查 A∈[1,P]。GLM paged builder 另有全请求 A 范围检查。state_group_indices 保存请求 slot，cu_seqlens 按固定 E 打包。任意多 token bucket 可包含 E=P 的 context 和 verify；commit_dst_indices 为 context 填 group base，其余填 -1；没有 context 时传 nullptr。共享 commit backing 为 B，verify_cu_seqlens 为 2B，容纳每个 bucket 独立的 [batch+1] offsets。

例如 P=6、slot=2、context 尾段 E=3：从物理 line 12 读旧状态，chain 将 s1/s2/s3 写到 line 12/13/14，最后把 s3 再写到 line 12。下一轮 context/decode 从 canonical line 12 读 s3。纯 verify 不做这次覆盖，A=2 时从 line 13 选择 s2。

路径为 Kimi builder → [KimiDeltaAttention](../../../csrc/modules/attention/kimi_delta_attention.cpp) → [KdaAttentionLayer](../../../csrc/layers/nvidia/kda_attention_layer.cpp) → [KDA wrapper](../../../csrc/kernels/nvidia/kda_kernel_wrapper.cpp) → Conv1d/recurrent Triton。COMMIT_CONTEXT_STATE 在最后 token checkpoint 写完后提交；只作用当前 layer 的窗口/状态区域。

wrapper 用 commit_dst_indices 是否非空选择 COMMIT=0/1，只允许 verify-chain 携带 commit。当前 Conv1d 与 recurrent chain 通过共享 launch helper 按变体追加业务指针，再由 TritonArgs 追加两个隐式 scratch 指针；已不是依赖 COMMIT=0 的空指针占用 scratch 槽的旧写法。[generate_kda.py](../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/kda/generate_kda.py) 同步校验参数名字并生成带 COMMIT 后缀的 artifact。

### C3. MTP 正常流程与失败边界

驱动在 infer_req_mutex 下用 MtpStateGuard 保存/恢复 forwarding_tokens、kv_cached_token_num、prefix_cache_len、forwarding_tokens_draft_num；按已接受前缀准备第一步输入，随后每次追加一个 draft。每步 sampling_result_tokens.back() 被加入 draft 列表后立即清空 sampling_result_tokens，包含最后一步。

当前仍忽略 BuildModelInput、ForwardLayer、head、sampling 等多个 Status；shared_head.norm 的 Status 也未透出。gather 回挂、SetIsForwardingLayers(false) 与整轮 CleanupAfterMtpForward 没有完整异常 guard。draft token 是逐步发布到请求结构，正常路径才 Notify；adapter 忽略 Wait 和 ExecuteForward 的返回值。原 r6 的 failed→Stop→阻止 main→清理后 fatal 协议**未实现**，见 G03。

metadata builder 会记录既有 rotary_embedding_event，gather builder 另行异步上传索引；MtpDecoder 没有新增覆盖最后 metadata/gather 提交的专用完成事件。不能用 input_ids_event 或局部同步推出全部上传已安全，G05 要核查实际消费链。

## D. KPOOL 路由、计划与 cache

### D1. 三条路径

| 路径 | builder/metadata | module→layer→wrapper | tail 行为 |
| --- | --- | --- | --- |
| flash extend | PrepareKpoolPlan；KpoolAssemblePlan 五列、KpoolTailScatterPlan 四列 | FlashSparseMlaIndexerLayer → InvokeKpoolAssembleScatter → InvokeScatterKpoolTailUpdates | 先消费历史 tail，压缩完整 pool，再保存余数 |
| paged E=1 | state_indices 与逐 query seq_lens | PagedSparseMlaIndexerLayer → InvokeKpoolDecodeUpdate | 写单 token，必要时压缩 |
| paged E>1 | PrepareKpoolWritePlan；KpoolWritePlan 三列 | PagedSparseMlaIndexerLayer → InvokeKpoolWriteTailAndMaybeCompress | 先写全部 E 个 raw K/score，再从 ring 压缩闭合 pool |

证据：[GLM builder](../../../csrc/models/glm5_next/attention_meta/glm5_next_attention_meta_builder.cpp)、[plan 类型](../../../csrc/models/base/attention_meta/kpool_attention_meta.h)、[module](../../../csrc/modules/attention/sparse_mla_indexer.cpp)、[paged layer](../../../csrc/layers/nvidia/paged_sparse_mla_indexer_layer.cpp)、[flash layer](../../../csrc/layers/nvidia/flash_sparse_mla_indexer_layer.cpp)。三路都在 K LayerNorm 后更新 cache，再计算 query logits/top-k。

paged builder 保证 E∈[1,P] 和 bucket 同长；module 按 skip_tokens 切 K/score 为当前 bucket view，只传 write plan 或单 token state_indices。layer 没有显式 q_seq_len 参数，使用 total_k_tokens==batch_size 分流，多 token 时 N=total_k_tokens/batch_size。r8 在 layer 入口增加 batch>0、batch 上限、K 行整除、N 上限、互斥指针、dtype 和计划行列校验，并在 LayerNorm/kernel 前执行；保持现有分流，不新增 q_seq_len 参数。

### D2. 融合 write plan 与容量

令 L=forwarding_tokens.size()-E，则每个请求一行：

- req：kpool_slot 对应的 tail slot。
- write_start：逻辑起点 L。
- write_loc：闭合 pool 的物理 cache 地址，未闭合候选填 -1。

闭合 pool 数为 floor((L+E)/C)-floor(L/C)，最多 ceil(E/C)。第 j 个 pool_id=floor(L/C)+j，物理地址为 block_ids[pool_id/64]*64+pool_id%64。builder 检查 slot、block table、闭合 pool 容量和多 bucket 累加 write cursor。

[shared meta](../../../csrc/models/glm5_next/attention_meta/glm5_next_attention_meta.cpp) 分配：

| backing | 容量 |
| --- | --- |
| kpool_seq_lens | T |
| kpool_state_indices | B |
| write_plan.req / write_start | B |
| write_plan.write_loc | [B,ceil(P/C)] |
| assemble_plan 各列 | floor(T/C)+B |
| tail_scatter_plan 各列 | B，仅 flash remainder |

assemble/tail/write plan 使用独立追加 cursor，backing shape 保留容量；creator 每轮重置 cursor。seq_lens/state_indices 仍沿用 shape 作为游标的机制；flash/paged seq_lens 在 GetView/H2D 前按 runtime.max_step_token_num 检查累计容量。KDA paged 同样在上传前按 runtime.max_batch_size 检查 state/group/commit 和 2B cu_seqlens 容量。源 token 行号相对 bucket，不再次加 skip_tokens。旧 B*ceil(P/C) 分段 tail scatter 扩容已取消。

### D3. raw tail、拒绝重算与数值

[fused kernel](../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/dsa/kpool_write_tail_kernel.py) 每请求一个 program，先将 b*N+i 的 K/score 写入 `(L+i)%R`，再按 pool 顺序从 ring 读取 C 行，加入 APE、online softmax pooling，调用既有 _quantize_fp8，写 FP8 K 和 FP32 scale 的同一 allocation 双视图。沿用 Ksana 量化，没有引入上游 Hadamard。

R=C-1+P 且 N<=P，能同时保存所需历史余数与本轮全部 raw 候选。C=4、L=2、E=2 时位置 2/3 虽已组成完整 pool 仍留在 ring；若 A=1，下轮从位置 3 续写，位置 2 仍可用于重算。kernel 没有接受数入参或运行时 write mask，当前闭合 pool 都会计算；拒绝后的逻辑长度、后续覆盖与每 query 可见性共同保证有效状态。

每 query raw seq_len=L+i+1，pooled length=floor(raw_len/C)，用于 logits/top-k 选择；不能因为最后一个 query 已形成 pool 就让之前的 query 读取它。raw tail/地址/有效范围要求精确；decode 与 assemble/fused 累加顺序可能不同，固定语料的 FP8/scale 精确断言不外推到任意输入。

### D4. AOT 与布局

[wrapper](../../../csrc/kernels/nvidia/kpool_kernel_wrapper.cpp) 新增 KpoolWriteTailParams 调用，key 包含 N/PS/TS/SPP/HD/RS。[生成器](../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/dsa/generate_kpool_write_tail.py) 禁止 6 个 stride/pitch scalar 被特化，检查 PTX 为 10 个 pointer、6 个 int32、2 个隐式 scratch pointer。参数顺序由 wrapper 与生成器共同约束。r8 wrapper 还检查 batch/N/ring、write_loc_stride>=ceil(N/C) 及必需的 cache/chunk/tail/plan 指针。

[creator](../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/dsa/kpool_write_tail_creator.sh) 生成 P=2..6、N=2..P 共 15 个组合，TS=3+P；原 decode/assemble/scatter 扩为 TS=4..9。[CMake](../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/dsa/CMakeLists.txt) 在 SM90/SM90A 条件下注册生成任务，并把共享量化源码纳入依赖。当前未实际生成/加载这些 artifact。

[kpool cache layout](../../../csrc/cache_manager/cache_layout/dsa_kpool_cache_layout.h) 的 tail 公式仍为 R，KDA 仍使用 mamba-state；资源为 mamba_slot/kpool_slot。NextN 使用 DSA/KPOOL 对应区域，KDA layout 对非 KDA 层保留零大小占位。本轮实现扩展 metadata 和 kernel 调度，未另造数据 cache 格式。schedule parser 对 GLM MLA 将 block_token_num 设为 64。

## E. 测试覆盖与验收证据

以下是源码覆盖映射，不是运行结果。真实 CUDA 用例本轮均未运行；已用 CPU 替身执行新增防护的实际函数和 CMake 注册，见评审记录。历史 reference/ 工具与报告缺失，不能计为当前 GPU PASS。

| ID | 当前测试源码/目标 | 覆盖与剩余边界 |
| --- | --- | --- |
| T01 | glm5_next_model_test | RealModelExposesDraftAndNormedDWidthCapacity、NonSamplingNodeHasNoDraft；增加多 NextN 构造拒绝测试；K=0 已注册独立进程 |
| T02 | glm5_next_model_test、glm5_next_weight_loader_test | bridge 调用/分片与模型夹具；没有随仓库交付的真实权重 bridge golden 或完整上游 decoder/head 对照 |
| T03 | glm5_next_weight_loader_test | NextNWhiteListAndDisabledFiltering、NextNProjectionShardsCheckpointOutputAxis、APE FP32；不等于完整缺权重预检 |
| T04 | cache_layout_test、GLM/Kimi builder 测试 | layout 公式、shared 分配、multi-bucket view；补累计 seq-lens/commit 的上限与拒绝前不上传测试；实际显存/KV 容量待测 |
| T05 | glm5_next_attention_meta_builder_test、module_sparse_mla_indexer_test | P/E 计划 oracle、容量/slot/block table、bucket-local 源行、混合长度及 layer 错误指针/整除/计划尺寸的负向测试 |
| T06 | kpool_kernel_wrapper_test、module_sparse_mla_indexer_test | Frozen84CasesMatchFp64OracleAndRawTailExactly、FusedRejectReplayMatchesSequentialDecodeForEveryAcceptance、跨页拒绝重算和 mask |
| T07 | glm5_next_model_test | 专用 draft 路径有夹具；公共非 main 入口保护没有实现/测试 |
| T08 | Glm5NextMtpFullDriverTest（glm5_next_model_test 内） | 实际 MtpDecoder + 测试权重，norm/history/KDA、K=2 的 A=2、K=5 同批 A=1/3/6；非真实 checkpoint E2E |
| T09 | 待服务 E2E 报告 | 同权重/配置 K=0 与 K=1 greedy token ID；K=5 覆盖记录和 K=0 重启回退 |
| T10 | 待性能报告 | K=0/1/5 × 并发 1/8/32/128，记录实际 batch、吞吐/TPOT/TTFT/接受数/显存/KV blocks |
| T11 | Kimi/GLM builder、glm5_next_model_test、module_kda_test、KdaAttentionLayerTest | prefix=0 draft KDA 隔离、context commit、多 layer/FP32/BF16；KdaAttentionLayerTest 实际编入 moe_layers_test |
| T12 | 仅既有 mtp_decoder_adapter_test 的基础路径 | 无旧方案要求的完整 Status/异常/Stop/fatal 注入；没有 mtp_decoder_test target |

关键 KDA 用例为 Paged_ContextTailReadsLineZeroAndPlansCommit、Paged_MixedBucketCommitsOnlyTheContextRow、Paged_CommitViewsStayDistinctAndClearOnReuse、ContextCommitsMatchCopiesAcrossLayersAndStateDtypes。KPOOL 固定测试名保留 Frozen84Cases，其覆盖与判据以当前循环/断言为准，不用旧 H20 报告代替。

## F. 配置、验证顺序与回退

当前 parser 读取 mtp_step_num；num_nextn_predict_layers=0 时警告并将 K 置 0，GLM 模型构造另外在有效 K>0 时要求恰好一个 NextN。enable_speculative_decoding=false 不是关闭 MTP 的充分条件。prefix 禁止、CPU embedding 拒绝等 r6 要求未新增到 parser，不能写成当前能力。后续测试使用单层、GPU embedding、prefix=false、CUDA graph=false、无其他 speculative decoder 的配置，并保存解析后参数。

继续验证先审查 G01–G05，再确认 AOT/单测与真实模型结果，最后形成 K=1 E2E 和 K=5 覆盖及 T10 报告。K=5 失败/OOM 需记录；不预设必然加速。具体已有 target 和命令见 [交接说明](2-implementation-handoff.md)。

回退设置 mtp_step_num: 0、关闭其他 speculative decoder 后重启相应实例，核对 P=1、无 draft 模型/token。P 与 cache 不能热切换；代码回退和配置回退需配套，不能在线只撤 KPOOL 多 token 路由。本轮没有启动服务或实际执行回退。

## G. 未完成项与验证边界

| ID | 当前缺口/证据 | 后续完成条件 |
| --- | --- | --- |
| G01 | 本地代码已修：K>0 模型构造要求恰好一个 NextN，新增多层配置负向用例 | 在目标 CUDA 环境运行该用例与 K=0 回归；完整 Status 传播仍归 G03 |
| G02 | GLM 未 override 公共 Forward，LayerForward 不按 run_mode 拦截；ForwardProjection 无专用 D 宽检查 | 如保留专用入口范围，补非 main/错误宽度误用保护及测试；不得声称现有调用约定已构成防护 |
| G03 | MTP 多个 Status、norm Status、adapter Wait/ExecuteForward 返回值未处理；局部和整轮清理缺异常保证 | 单独修复失败传播/清理/发布/waiter 协议，补 T12；目前不能承诺失败后继续 main 或实例 fatal 已实现 |
| G04 | 单层已在模型构造检查；schedule_config_parser 未新增 GLM prefix、CPU embedding 等统一检查；K>5 超过现有 AOT 生成范围 | 在使用边界内验证，后续让非法配置明确拒绝或扩展实现/测试；部署文档不代替启动检查 |
| G05 | run_mode 由 Parse 持久更新，DSv4 C4 守卫已改；gather H2D 晚于 Parse，无 MTP 专用最终 barrier | 验证 main→NextN→main、DSv4 C4 和相关并发/slot 行为；核查最后上传至首次 GPU 消费的事件依赖，必要时修复 |
| G06 | reference/ 文件不在仓库；无本轮 CUDA/AOT/GPU、真实权重、TP4、E2E、性能和回退报告 | 归档可复现命令、代码/权重/配置/artifact 标识、实际结果和 skip；未运行不填 PASS |

本次按用户授权落实简单 Review 修复，未改 kernel 数学、运行阶段或 MTP 失败生命周期，未部署。不得以删除测试、静默关 MTP 或放宽固定断言关闭剩余问题。
