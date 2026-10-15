# 2-coding-snapshot — EAGLE3 draft d2t 词表映射（revision 10）

## Summary Card【必读】
- 改动范围（implementation_scope）：change-plan rev2 §B 全部 9 个生产改动点（Phase A 配置+加载 3 文件 / Phase B 前向布局 2 文件 / Phase C 采样映射+注入 4 文件）+ 2 个测试文件扩展；`csrc/kernels/` 零改动（按 rev2 复用 `IndexSelect1D<int32_t,int32_t>`）。rev2 起含用户人工 review 修订；rev3 起含 Phase D（default rope）/ Phase E（draft KV ATB 路由）；**rev9 起含真机联调 bugfix 批次**（见修复历史 revision 9，git `c9dca623c..8d288933b` 共 16 个提交，另补记遗漏的 `e0aa44d01`），改动面扩展至 `model_input` / `model_builder` / kunlun 层（concat_layer / copy_layer）/ eagle3 runtime 等
- 调用链摘要（call_chain_summary）：`ParseEagle3DraftConfig`（配置期，draft_vocab_size 解析/回退/范围校验）→ `Eagle3DraftWeightLoader::Load`（d2t 差值构建 hot_token_id → `dev_weights_map["eagle3.d2t.hot_token_id"]` int32 device 常驻；t2d 存在性校验后跳过；embed/lm_head 复用校验；**kunlun 侧权重保持 HF [N,K] layout 不转置**，fc/qkv fusion 按 trans_b=true）→ `InferenceExecutor::LoadWeights`（**注入改为：sampler 已存在则直接 `SetDraftTokenMap`，否则 `RegisterPostInitCallback` 延迟注入**——rev9 `f99f8b4ce` 修复注入时序）→ 前向：`ForwardingContext::UpdateAfterForward(forward_reqs, run_mode)`（**调用处传参**，签名带默认 kMain）切换 draft 紧凑布局 → 采样：`ModelSampler::LaunchSampling` 传 `model_output->run_mode` → `Sampler::PrepareDeviceLogitsAndParameter`（vocab_size_padded 切 draft_vocab_pad + draft 行跳过 penalty/ngram）→ `SelectTopkTokens`（rank0 topk 后 `IndexSelect1D` scratch 映射 + D2D 回拷，先于 TP 广播/D2H；**主模型采样 token 经 kunlun broadcast 同步所有 TP rank**——rev9 `c9dca623c`）
- 兼容风险（compat_risks）：全词表 draft（nvidia 版）/非 EAGLE3 模型全路径走默认值（run_mode=kMain、map=nullptr、draft_vocab=vocab），字节级等价；MTP 路径 nextn_lm_head_=nullptr 且 draft_vocab 回退相等，布局与头宽双零差异；既有测试 `RejectsVocabularyRemappingTensors` 语义保留（pruned=false 分支仍拒载）。**d2t 值域/单调性不再运行时校验**（rev2 review 决策：信任模型正确性），d2t 语义错误只能经真机验收发现（**rev9 真机已验证：单请求 draft 接受率 ~42%**，见 `3-verify-report.md`）
- 测试前置（test_prep）：容器需 XPU 工具链（kunlun 编译目标）；`eagle3_draft_weight_loader_test` 依赖 pybind11/torch（既有 fixture 已带）；**已在容器内人工验证通过**（2026-10-08 补录，见 `3-verify-report.md`）
- 需回源（needs_reread）：`1-change-plan.md` §B Phase A/B/C + Phase D/E/F；`0-clarification.md` INV1/INV5/INV6（INV3 的单调/值域部分已按 review 弱化为存在性+头宽校验）

## Verification Handoff【必填】
- 本地自检能力：编码侧 macOS 无 XPU 工具链，**编译与单测由容器完成**——rev9 期间已迭代多轮（`0446eb708` 编译修复、`e5d91a33e` lint、`7559a21a2` CUDA 编译修复、`8d288933b` 单测批次），最终容器人工验证通过（见 `3-verify-report.md`）
- 增量单测范围（unit_test_targets）：
  - `eagle3_draft_config_test`（新增 `ParsesDraftVocabSizeWithFallbackAndRangeCheck`；既有用例回归）
  - `eagle3_draft_weight_loader_test`（新增 3 个用例：`LoadsD2tHotTokenMapForPrunedDraft` / `RejectsPrunedDraftMissingMappingTensors` / `RejectsPrunedDraftWithInconsistentHeadOrEmbedding`；既有 3 用例回归；`RejectsInvalidD2tValues` 已随校验移除而删除）
  - `samplers_test`（Sampler 签名扩展后的既有回归）
  - `eagle3_draft_runtime_test`、`eagle3_llama_decoder_layer_test`（eagle3 模型侧回归）
  - `kunlun_kernel_test`（IndexSelect1D 现有 int32 用例回归）
- 覆盖缺口对照（change-plan §E → 覆盖状态）：
  - T01/T02（存在性拒载）/T03/T05/T07 → 已覆盖（loader/config 新用例）
  - T02 的「非单调/值域越界」子项 → **按 review 移除校验，相应断言已删**
  - T04 → 已覆盖（既有用例即零回归断言；config 侧回退用例新增）
  - T06（sampler draft vocab 维度与映射）→ **仍未独立覆盖**：无 samplers_test 新增桩；由加载层用例 + T09 真机兜底（真机接受率 ~42% 已实测，闭合实证）
  - T08（UpdateAfterForward draft 布局）→ **仍未独立覆盖**：ForwardingContext 无独立单测 target，经 eagle3_draft_runtime_test 间接回归
  - T09（真机）→ **已实测（部分）**：单请求 draft_hit_rate ~42%（`f99f8b4ce` 记录）；TP>1 一致性等其余子项见 `3-verify-report.md` §C
- 是否需要集成测试：**是**，`pending_integration_decision`——T09 昆仑真机 kimi-k2.6 EAGLE3 端到端（draft id 值域、接受率、TP 一致性、d2t 真实语义 dump）需人工触发与人工判定
- 已知不确定项（供容器侧失败归因参考）——**rev9 起全部裁决完毕，容器/真机结论如下**：
  - `sampler.h` 新增 `#include "models/base/base_model.h"`（RunMode 可见性）——**已裁决：容器编译通过**
  - `eagle3_draft_weight_loader.cpp` 的 host Tensor 构造即分配 + `MoveToDevice` 的 stream 归属——**已裁决：真机加载成功**（rev8 修复 BOOL/INT64 dtype 映射后）
  - `model_sampler.cpp` 构造期 `context_->global->GetTensorParallelSize()` 可用性——**已裁决：编译与初始化均通过**
  - `InferenceExecutor::LoadWeights` 注入若早于 ExecutorRuntime 构造会静默跳过——**已裁决：该风险真机成真**（`GetModelSampler()==null` 时直接注入被丢弃 → d2t 映射失效、draft 接受率 0%）；rev9 `f99f8b4ce` 修复：已存在则注入、否则 `RegisterPostInitCallback` 延迟注入
- 实现偏差（相对 change-plan rev2 §B，均不改变设计语义）：
  1. **in-place 映射 → scratch + D2D 回拷**：`kernels/index_select_1d.h:15` 明确禁止 output alias index；映射写 `device_token_map_scratch_` 后同 stream 异步拷回
  2. **`eagle3_draft_runtime.h` getter 未实现**：注入点直接查 `dev_weight->GetWeightTensor("eagle3.d2t.hot_token_id")`
  3. **R6 具体化防御**：pruned draft 行跳过 repetition penalty 与 no-repeat-ngram（target 词表步长在 draft 紧凑布局上越界读）
  4. **run_mode 传递机制（rev2 review 定稿）**：`UpdateAfterForward` 调用处显式传参（`common_model.cpp` 主 Forward 与 `common_model_xpu_graph.cpp` finish_full_graph），**非** UpdateBeforeForward 成员锁存；`LmHeadPost` 路径（target-head-only）用默认 kMain——语义恒正确而非巧合
  5. **校验精简（rev2 review 定稿）**：d2t/t2d 存在性合并为一条 check；shape/值域/单调性校验全部移除（信任模型正确性）；hot map 长度跟随 d2t tensor 实际 shape（防越界读，非防御检查）；`ForwardingContext::Init` 的 draft_vocab 非 0 check 移除（ParseEagle3DraftConfig 已保证）
- 不变量映射（INV → 代码位置）：INV1（零回归）→ 默认参数 + nullptr map 短路；INV3（弱化后：存在性+embed/lm_head 头宽校验）→ loader 存在性合并 check 与 embed/lm_head 校验；INV5（vocab 维度）→ `PrepareDeviceLogitsAndParameter` 切换；INV6（映射时序）→ `SelectTopkTokens` 内 rank0 topk 后、TP 广播/D2H 之前

## 修复历史
- revision 10：review 修复（`4-reviews/20261008-1041-verify_informed.md` FIX-1，P1）——`SelectTopkTokens` 的 d2t 映射 scratch→out 回拷由 `MemcpyAsync` 改为 kernel-launch `XpuCopy<int32_t>`（`XpuCopy<uint32_t>` 无实例化，位模式等价；失败抛 `RET_INFER_FAILED`）：消除与 `IndexSelect1D` kernel 输出之间的 DMA/kernel 竞态（`f99f8b4ce` 修复的同族隐患，见报告 C 节）。同报告 FIX-2/FIX-3（P2）经用户裁决不采纳。**本地未编译**（macOS 无 XPU 工具链），需容器侧下次回归编译 + `samplers_test`。
- revision 9：**真机联调 bugfix 批次补录**（git `c9dca623c..8d288933b`，2026-09-21 ~ 09-30，共 16 个提交；实现链总区间 `2eee348c2..8d288933b`，即 change-plan Phase F）。逐提交记录：
  1. `c9dca623c`：① `model_input` 初始化 `draft_layer_kv` shape（防 shape=0 越界读）；② sampler 实现 kunlun broadcast——主模型采样 token 广播到所有 TP rank（闭合 change-plan **R2** 风险）；③ draft weight loader 对 KUNLUN **不转置**：`FuseQkv` 与 `fc.weight` 跳过 `PermuteWeight`，保持 HF [N,K] layout 适配 kernel trans_b=true（CUDA 行为不变，`fc_use_transb_layout_` 分支）
  2. `f750fb7b6`：① 新实现 `concat_layer`（kunlun，`eagle3_llama_decoder_layer` draft 链拼接用）；② `paged_mla_attention_layer` 放开 q_seq_len=1 限制（支持 decode 多 token / verify 批次 q_seq_len>1）；③ `model_input_test` 新增 234 行
  3. `d797a6bc3`：`model_builder` kNextN 分支重建 logits_offset 时补 `own_logits_row_num = sampling_token_num`（闭合 change-plan **R1** 风险）
  4. `0ab7bfabf`（ethan）：`own_logits_row_num` 改用 `ComputeExecutionSamplingTokenNum(req)` 并以累加值推进 logits_offset
  5. `cdd1d529a`（ethan）：新增 `Eagle3DraftWeightView`（`BaseWeight` 装饰器）——draft MHA/MLP 的 `model.layers.<idx>.*` 权重名在 draft 命名空间解析为 `eagle3.*` 前缀，保留 local layer 0 给独立 KV pool
  6. `9d9b11d67`：verify 阶段 slot 分配修复——原按每请求 1 个 slot，实际 verify 批每请求转发 q_seq_len（= draft_num + 1，典型 4）个 token 需要 4 slots；旧单 slot 只写最后一个 verify token 的 KV 且层间 slot 数组越界污染 target KV cache。修复：`decode_multi_token_write` 时禁用 inpage addone 捷径、按 req-major 全量重建 per-token slot mapping
  7. `f99f8b4ce`（**核心双修复**，单请求 draft_hit_rate 0% → ~42%）：① **d2t 注入时序**——`LoadWeights()` 在 weight-load IPC 进程上执行，早于 `ExecutorRuntime::Initialize()` 构造 `ModelSampler`，直接注入遇 `GetModelSampler()==null` 被静默丢弃 → `draft_token_map_` 恒 null → sampler 全词表采样无 d2t 重映射（接受率 0%）。修复：sampler 已存在则立即注入，否则 `RegisterPostInitCallback` 延迟到 sampler 构造后注入（闭合 change-plan **R5** 风险）；② **aux-hidden 拷贝 DMA/kernel 竞态**——kunlun `MemcpyAsync/Memcpy2DAsync` 走 xpu_memcpy_async（DMA 提交，不与同 stream kernel 队列保序），排在 RMSNorm/add kernel 之后的拷贝可能先于 kernel 执行，快照到 add 前数据 → 同一请求接受率 33% vs 100% 随机漂移。修复：三处热路径拷贝（CaptureAuxHidden strided capture、Forward 链连续性拷贝、decoder layer 链步 seed）改 kernel-launch `XpuCopy/XpuCopy2d`（对齐 HY3 MTP hidden-copy 修复）；③ 附带：`eagle_aux_hidden_state_layer_ids` 接受嵌套在 `"eagle_config"` 下的布局（Kimi-K2.6 draft config 实际格式），ids 原样消费无 +1 偏移
  8. `6cdfd123c`：hot_token_map 注入逻辑从 `inference_executor.cpp` 提取封装（含 post-init 回调注册），删除 `eagle3_draft_config.h` 中 5 行残留
  9. `d7636d743`：kunlun kernel 拷贝提取为 `copy_layer`（ascend/kunlun/nvidia 三平台实现），`eagle3_draft_runtime` / `eagle3_llama_decoder_layer` 相应简化（-134 行）
  10. `7158d76d7`：删除遗留 debug 文件 include
  11. `e5d91a33e`：lint 修复（model_input_test / eagle3_draft_runtime_test）
  12. `cc41feb53`：PD 分 batch forward 导致 aux 取不对、meta 互相覆盖——`Eagle3DraftRuntime` per-batch aux/meta 隔离，`mtp_gather_index_builder` 请求内偏移修正，`eagle3_decoder`/`mtp_decoder` 传递修复
  13. `2d229588b`：补 MLA decode attn bs>1、q_seq_len>1 单测（kunlun_attention_kernel_test 140 行）
  14. `59182a06c`：draft_step=0 时 q_seq_len 可能 >1，但走了不支持的 PagedAttention——改走 FlashAttention（`model_builder` 判定 + `flash_attention_layer`/`model_input`/`forward_request` 支持传递 + 481 行测试）
  15. `7559a21a2`：`model_input.cpp` CUDA 编译失败修复（跨平台零回归）
  16. `8d288933b`：kunlun 单测批次——`attention_kernel_wrapper`/`kunlun_attention_test`/`w4a8_layer_test`/`model_input_test`/`eagle3_draft_runtime_test`/`eagle3_draft_weight_loader_test` 增强（loader 测试 +112 行）+ `models/CMakeLists` 测试目标
- 补记（rev6~7 之间遗漏，git `e0aa44d01`，2026-09-20）：kunlun `attention_layer.cpp` plain-yarn 分支改用预计算 `yarn_attention_factor`（≥0 时覆盖 `0.1·ln(factor)+1` 默认公式，对齐 nvidia `common_mscale` 逻辑）——即 change-plan Phase D **R7** 所记既有 gap 的修复；kunlun kimi 模型走 default rope 不触发该路径
- revision 8：真机首次加载崩溃修复（用户报障：`std::out_of_range: map::at` ×5（TP 5 卡），日志停在 t2d 权重名枚举后）——归因：`pytorch_safetensor_file_loader.cpp:51-56` 的 `GetTensorDataType` type_map 缺 **"BOOL"** 条目，t2d 是 torch.bool（safetensors dtype "BOOL"）→ `type_map.at("BOOL")` 抛出（"U8"≠bool，safetensors 规范中独立类型）。单测未暴露因测试全走 pytorch bin 格式（safetensors 路径零覆盖）。修复：① safetensors loader 补 `{"BOOL", TYPE_BOOL}`；② 同步排查发现 **bin loader 更严重的坑**——`GetTensorDataType(c10::ScalarType)` 缺 `kInt64`（**d2t 是 int64**，落到 default→TYPE_INVALID，单测容器首跑也会崩）与 `kBool`，一并补 `kInt64→TYPE_INT64`、`kBool→TYPE_BOOL`。
- revision 7：Phase E（kunlun draft KV pool ATB 路由）施工（change-plan rev4 §E）——
  ① `PrepareATBDraftKVCache`：draft 池 k/v base 内联构建（`req->draft_block_base_addr`，total = draft_pool_block_num×2 虚拟页块，v_base = +draft_block_size_/2——target 公式 layer_num=1 退化）+ 单层 slot_mapping（`slot = page × block_token_num + inner`，page 取 `eagle3_draft_kv_page_ids`）+ 单层 block_table（page 直拷，与 cuda `eagle3_draft_block_table` 同值）+ attr/seq_len 收尾（不走 ATB pack/graph 钉宽/sig/inpage addone——R10 简化）；`PrepareATBKVCache` 按用户 review 保持原样不抽取公共 helper（其复杂度不值得为 8 行公共段拆函数）；
  ③ `ParseFromRequests` 末尾分派 `kNextN && eagle3_step_num>0 → draft 版`（判据与 attention_meta_creator 一致；MTP/EAGLE3 互斥 + draft 层仅 kNextN 运行（deepseek_v3_model.cpp:506-515）已验证）；
  ④ Init：draft tensor 分配（单层容量）+ draft MHA 几何缓存（per-atn-tp，源自 base_cfg_->eagle3）；
  ⑤ modules kunlun 段路由：flash 三件（slot_mapping/k/v base）+ paged 四件（+block_table），`use_draft_kv_pool_` 判定（cuda 段同款）；
  ⑥ Gate 0 已裁决通过（page×2 虚拟块号 + v_base=base+半块 与 kernel 双基址连续寻址数学吻合），无需改池布局或 cuda builder。
  测试：T12（draft 用例）与 T13（target 零回归）尚未补充——model_input_test 的既有 PrepareATBKVCache 用例构成 T13 安全网；T12 列为待办（**rev9 已补**：`f750fb7b6` 新增 model_input_test 234 行 + `9d9b11d67` verify slot 用例 + `8d288933b` 再增强）。
- revision 6：Phase D（default rope）施工（change-plan rev3 §D）——
  ① `FillEagle3DraftModelConfig` rope 校验放宽 `yarn` → `yarn || default`；
  ② `Eagle3DraftRuntime::Init` 的 `draft_positions` 按 rope type 分支：yarn 保持 `original_max_position_embeddings × factor`，default 用 `eagle3_config_.max_position_embeddings`（修复越界写：kunlun draft rope_scaling=null 时 original_max_position_embeddings 是 struct 默认 8192 无 json 来源，yarn 公式分配 8192 行而 attention layer 按 max_position_embeddings=262144 填充，~32x 越界写）；
  ③ 新增测试 T10（`AcceptsDefaultRopeDraft`：null rope_scaling → type=default + Fill 放行 + draft_cfg 传播）、T11（`InitAllocatesDraftRotaryCacheFromDraftDefaultGeometry`：default 下 cache shape = {head_dim, max_position_embeddings}，构造 original=64/factor=2 使错误公式必然 fail）；
  ④ 频率公式与 attn_scale 确认零改动（generic layer else 分支已支持 default；kunlun attn_scale 路径无 mscale）。
- revision 5：用户 refactor engine/executor 填值块（复核无 bug：无条件先设 vocab_size 再 pruned 覆盖、Set 在赋值后、IsEagle3Active 短路安全、worker 进程由 executor 填值覆盖）+ 4 点意见修订——
  ① `device_token_map_buffer_` 声明与分配均去 `ENABLE_KUNLUN` 条件（跨平台，CUDA 适配后自动生效）；分配判据：构造期 `draft_token_map_` 尚未注入（LoadWeights 后才 Set），改用 `max_draft_vocab_size != max_vocab_size`（构造期可得的 pruned 判据，与运行时判据同语义）；
  ② 确认用户删除 `max_draft_vocab_size` 0-fallback 安全：`max_draft_vocab_size==0 && draft_token_map_!=nullptr` 组合不可达（map 注入点 `InferenceExecutor::LoadWeights` 所在进程必先经 Initialize 填值点，字段恒非 0）；
  ③ `SelectTopkTokens` 公共条件 `if (run_mode != kMain && draft_token_map_)` 外提到 `#ifdef/#else` 之上；
  ④ 用户统一局部变量名 `pruned_draft_vocab`，penalty/ngram 引用已对齐。
- revision 4：针对用户对 sampler 部分的人工 review（5 点意见）修订——
  ① `device_token_map_scratch_` → `device_token_map_buffer_`（命名后缀统一）；
  ② 删除 `Sampler::SetDraftVocabPad` / `draft_vocab_pad_`，draft 词表宽度改由 `BatchSchedulerConfig::max_draft_vocab_size` 持有（新字段，0=未填充回退 max_vocab_size；engine/executor 两处 `max_vocab_size` 填值点同步以 `IsEagle3Active && pruned` 判定填入，`ModelSampler` 构造注入块整块删除）；
  ③ **sampler 全用未 pad 原始值**：`PrepareDeviceLogitsAndParameter` 按 run_mode 选 `max_draft_vocab_size`（原始 32000，非 DivRoundUp pad 值）——与 target 路径对称（`max_vocab_size` 本就是原始值）；同步修正 `UpdateAfterForward` draft 分支 byte_offset 改用未 pad 的 `draft_vocab_size_`（原 pad 版在 tp 不整除 32000 时与 sampler 行定位错位；target 分支本就用原始值）；
  ④ penalty/ngram 跳过维持（理由修正为准确版本）：行 stride 修正后行定位已对，但两者均按 **target 空间 token id 索引 logits 列**，draft 行仅 32000 列，target id 直接索引会**列越界**；支持需 t2d（target→draft）反向映射（用户判断正确，ngram 还需 draft 空间重建树）；
  ⑤ `SelectTopkTokens` 的 kunlun 映射与非 kunlun 报错合并为 `#ifdef ENABLE_KUNLUN / #else`（同在 rank0 块内，两分支条件相同；非 kunlun 平台 rank0 fail-fast 足够）。
- revision 3：针对用户对「删除 `draft_vocab_size > 0` 条件安全性」追问的修复——查实 `eagle3` 指针在 **Discover 阶段**即绑定（`deepseek_v3_config_parser.cpp:152-155`，只要模型目录含 draft_model），而 `draft_vocab_size` 仅在 `IsEagle3Active`（eagle3_step_num > 0）时由 Parse 填充；「discovered-but-inactive」组合（同目录、eagle3_step_num=0、尤其叠加 MTP 的 kNextN）下指针非空但值为默认 0 → 非 kMain 布局全 0 → CastLayer 崩溃。修复：`ForwardingContext::Init` 改用 `IsEagle3Active(base_cfg->eagle3, runtime_config.eagle3_step_num)` 门控（与 `deepseek_v3_model.cpp:432` 创建 draft runtime 的条件同源），三场景（非 deepseek / active / inactive）均验证安全；`ModelSampler` 构造的 pruned 判定同步改为 `IsEagle3Active(model_config->eagle3, batch_scheduler_config.eagle3_step_num)`（值同源：`schedule_config_parser.cpp:1364` 直接赋值），吸收原 `nullptr` 与 `> 0` 两个子条件。（rev4 后 ModelSampler 判定已上移至 engine/executor 填值点）
- revision 2：针对用户人工 review（非 sampler 部分）的 3/4 号意见修订——
  ① `UpdateAfterForward` 改为调用处传 run_mode 参数（删除 `UpdateBeforeForward` 锁存与 `current_run_mode_` 成员；`common_model.cpp:837` 与 `common_model_xpu_graph.cpp` 显式传参，`LmHeadPost`/测试 helper 走默认 kMain）；
  ② 精简 `// 可以移除？` 标注的 check：d2t/t2d 存在性合并一条、d2t/t2d shape 校验移除、d2t 值域/单调性校验移除（map 长度跟随 d2t 实际 shape 防越界读）、`ForwardingContext::Init` 非 0 check 移除；
  ③ 同步删除测试用例 `RejectsInvalidD2tValues`（对应校验已不存在）。
  （用户另自行修改：省略部分注释、`Init` 中 `draft_vocab_size > 0` 条件简化——rev3 证明该简化不安全并修复）
- revision 1：首次产出（见 meta.yaml status_history 2026-09-18T15:55 记录）
