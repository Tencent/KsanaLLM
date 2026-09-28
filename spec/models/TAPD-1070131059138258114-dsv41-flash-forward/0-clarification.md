---
spec_version: "1"
spec_type: change
id: "1070131059138258114"
status: draft
subdomain: models
cross_subdomains: []
complexity: XL
work_type: feature
---

# DeepSeek-V4.1 model forward 流程搭建

> 需求来源：TAPD story #1070131059138258114「支持 dsv4.1-flash 模型权重解析及前向推理流程搭建」的前向分支；单据正文本会话未拉取（F1 降级），素材为分支 `dev-920-dsv41-forward` 的 commit `b7aaaa16`（add model forward pipeline，含 `4de93cf2` / `2f07d7ea` 两次修复）+ `deepseek_v41_forward_pipeline.md`。同一 TAPD 的配置解析/权重加载部分已由 MR !2058 合入，落在 `spec/models/TAPD-1070131059138258114-dsv41-flash-config-weight-load/`；本目录是该单的前向半场。
>
> 复杂度说明：涉及 `models/deepseek_v41`（model / dspark / mtp_draft_model / attention_meta）、`models/common`、`models/base/layer_creation_context`、`configure/model_structures`、测试目标注册 ≥6 个模块，按影响面就高定为 `XL`。

### A. 工作类型（work_type）【必填，先于目标】

`feature` — 功能实现（为 DeepSeek-V4.1 新增独立的 model forward 实现并完成模块接线）。

### B. 目标（goal）

DeepSeek-V4.1 复用 V4 的权重信封（DSv4 attention / MHC / FP4 MoE / DSpark MTP），但在前向语义上有四处**无法靠参数化复用 V4 实现**的差异，因此 V4 的 forward 不能直接服务该模型：

1. **shift-mHC**：子层用「上一个子层算出的」折叠系数（而非自己的），末尾折叠无 `hc_head` 权重（checkpoint 不提供），必须走 `FinalShiftForward`；
2. **CSA2 层级注意力**：compress ratio 0/1/2 + kv-source / index-source 层角色，attention 是 `Dsv41Mqa` 而非 `Dsv4Mqa`；
3. **Engram n-gram 记忆**：层前的异步 hash + gather，会把偏置写回 hc 残差流，V4 完全没有该模块；
4. **3-stage DSpark 草稿头**：目标层 hidden 抓取时机是【层输入】且按 hc 维取均值（V4 抓层输出），head stage 另有 `confidence_head`。

本轮已落地的做法是**在 `csrc/models/deepseek_v41/` 下新建一套 forward 实现，`csrc/models/deepseek_v4/` 零改动**：decoder layer 走 shift 子层序列（`PreShiftForwardWithNorm` + `PostForward`），模型层按 `kMain / kNextN / kDSpark` 三分支编排 Engram 与 DSpark，`CommonModel` 只新增一个向后兼容的折叠虚钩子（默认实现逐字保留 V4 的 `hc_head` 行为）。

**在不改动 `csrc/models/deepseek_v4/` 既有实现的前提下，为 `deepseek_v41` 建成独立可装配、可按 SERIAL 路径前向的 model forward：层编排 = 层前 Engram → DSpark target 抓取 → decoder layer（shift-mHC attn/ffn + MoE），末尾 shift 折叠 + final norm + lm_head；并接线 Engram 三段式、DSpark 三 stage、`kMain/kNextN/kDSpark` 三条 run mode。本轮验收以「编译通过 + 结构与语义对齐参考实现」为准，不含端到端数值对拍。**

### C. 非目标（non_goals）

- 不修改 `csrc/models/deepseek_v4/` 下任何既有文件；V4 行为必须逐位不变。
- 不做 VL 路由（`e_score_correction_bias_vl` / `vision_topk`）：`bias_vl` 已被权重加载按 VL 权重丢弃，`image_token_id` 未透传到文本配置，MoE 也只有单一 gate-extra-weight 槽；本轮仅留 `TODO(winminkong)`。
- 不做 MoE 多流 / SBO / TBO / CP 优化：`CommonMlp` 只实现 SERIAL（EP+DP 的 Memcpy 回填属正确性要求，保留）。
- 不做 decoder SWA bounded replay 的实际启用：仅预留 tail 布局与 `late_layer_start` 边界，`enable_decoder_swa_bounded_replay` 在配置解析处 fail-fast。
- 不移植经典 MTP 层（`e_proj` / `h_proj` / `enorm` / `hnorm`）：checkpoint 无这些权重，DSpark 关闭时不做任何回退。
- 不接线 `confidence_head.proj` 的 concat + projection 计算（权重绑定，计算留给接受策略）。
- 不支持 pipeline parallel（shift 系数无法跨 rank 传递，构造期断言）。
- 本轮不做端到端数值对拍 / 吞吐验收，也不跑真实 checkpoint 推理。

### D. 影响面（impact_surface）

本分支自有改动 13 文件 / +1436 -127（`a47ee593..HEAD`）：

- V4.1 模型主体（新增/扩展）：`csrc/models/deepseek_v41/deepseek_v41_model.h`、`deepseek_v41_model.cpp`（`DeepSeekV41DecoderLayer` + `DeepSeekV41Model` + `BuildEngramRequests`）
- DSpark：`csrc/models/deepseek_v41/deepseek_v41_dspark.h`、`deepseek_v41_dspark.cpp`、`deepseek_v41_mtp_draft_model.h`、`deepseek_v41_mtp_draft_model.cpp`
- 预留 tail：`csrc/models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail.h`、`.cpp`、`deepseek_v41_late_layer_tail_test.cpp`
- 公共层扩展：`csrc/models/common/common_model.h`（新增 `FoldHiddenBeforeLmHead` 虚钩子）、`common_model.cpp`（`LmHead` 改为调用该钩子）
- 配置结构：`csrc/configure/model_structures.h`（`Dsv4AttnConfig` 增加 `kv_source_layer_ids` / `index_source_layer_ids` / `candidate_source_layer_id` / `HasSourceLayerConfig` / `LateLayerStart`）
- 构建：`csrc/models/CMakeLists.txt`（注册 `deepseek_v41_late_layer_tail_test`）
- 上游依赖（不在本 diff 内，但本编排依赖其行为）：`csrc/modules/engram/*`（MR !2072）、`csrc/models/deepseek_v41/attention_meta/*`（MR !2073）、`csrc/runtime/model_instance.cpp` 的 `deepseek_v41` 分派

### E. 行为不变量（invariants）

- **V4 零回归**：`CommonModel::LmHead` 改调虚钩子后，默认实现与改前「`run_mode != kMain && nextn_final_mhc_` → `nextn_final_mhc_->FinalForward`，否则 `final_mhc_->FinalForward`」逐字等价；未覆写该钩子的模型行为不变。
- **无 hc_head 权重**：V4.1 路径不得构造名为 `model.hc_head` 的 `Mhc`（`nextn_final_shift_mhc_` / `initial_mhc_` 均以空权重名构造），否则权重缺失会在装配期失败。
- **shift 子层契约**：只有全局第一个子层（层 0 的 attention）用 one-hot 恒等 pre；其余子层消费上一个子层发布的 pre；`PreShift`/`Post` 成对且相邻；末尾折叠用 `FinalShiftForward` 且**不做 RMSNorm**，final norm 由 `lm_head_prenorm_` / `nextn_shared_head_norm_` 恰好承担一次。
- **Engram 与 capture 的先后**：`engram_module_.ApplyLayer` 必须排在 DSpark capture **之前**（capture 读的是 post-engram、pre-attention 的残差），两者都在该层 `Forward` 之前。
- **Engram token 分界**：`BuildEngramRequests` 必须用 `GetSkipTokenNum()` / `GetInputIdsLength()` 口径切「已缓存 / 新增」，不得直接读 `kv_cached_token_num`（flexible cache 下 `prefix_cache_len` 会被抬高）；`history` 取 prefix 尾部至多 `max_ngram-1` 个 token，`max_ngram == 0` 时不得下溢。
- **Engram 生命周期**：`SubmitStep` 之后无论中间层是否失败都必须到达 `EndStep()`（否则下一次 `SubmitStep` 会卡死）；`engram_active` 为假时二者都不执行。
- **DSpark 抓取时机**：目标层抓**层输入**，按 hc 维取均值，按 `num_target * hidden` 的 pitch 写入；`dspark_slot` 只对实际访问到的目标层自增。
- **MoE 口径**：`use_e_score_correction_bias == true` 时走带 `ffn.gate.bias` 映射的 ctor；`num_hash_layers == 0` ⇒ `MoE::Forward` 的 `input_ids` 传 `nullptr`；只走 SERIAL，不分配多流专用 buffer、不调用 `AttachSharedExpertForOverlap`。
- **PP 拒绝**：`pipeline_config_.lower_layer_idx != 0` 时 `CreateLayers` 必须 `KLLM_CHECK` 失败而非产出错误数值。
- **DSpark 关闭即无投机层**：`dspark_block_size == 0` 或 `mtp_step_num == 0` 时不创建任何 speculative layer，也不回退到经典 MTP。
- **预留接口不参与计算**：`BuildLateLayerTailLayout` 无生产调用点；`deepseek_v41_late_layer_tail*` 仅测试目标；`late_layer_start_` 当前只写日志。
- **折叠钩子的前置条件**：`FoldHiddenBeforeLmHead` 只在采样节点被调用（`LmHead` 的调用点由 `IsSamplingNode()` 守卫），因此 `nextn_final_shift_mhc_ != nullptr` 恒成立。

### F. 功能分支（functional_branches）

- run mode 三分支：`kMain`（层循环 + Engram + DSpark 抓取 + InjectKV）、`kNextN && draft_model_`（逐 stage 推进草稿层）、`kDSpark && !dspark_layers_.empty()`（一次跑完全部 stage）。
- Engram 开关：`EngramActive()`（`engram_config.Enabled()`）为假时 `SubmitStep` / `ApplyLayer` / `EndStep` 全不执行。
- Engram 请求三分支：`skip >= total`（全缓存，跳过该请求）/ `skip > 0`（decode 或分块 fuse，注入 prefix 尾部 history）/ `skip == 0`（prefill 首步，无 history）；`forward_reqs_ == nullptr` 或 tokens 为空时该请求被跳过。
- DSpark 开关：`base_model_config_->dspark != nullptr && dspark_block_size > 0 && mtp_step_num > 0` 才建 stage；否则打日志直接 `return`。
- 层类型分支：`layer_idx >= first_k_dense_replace_` 走 MoE（+ shared expert），否则 `TwoLayeredFFN`。
- 节点角色分支：`IsSamplingNode()` 才建 `nextn_final_shift_mhc_`、draft head 权重（`shared_head.norm` / `markov_head` / `confidence_head`）与 `dspark_layer_`。
- EP+DP 分支：`enable_full_shared_expert && GetModelCommunicator()` 时 MoE 前后做 DP 切片 Memcpy 回填（正确性要求，非多流优化）。
- DSpark stage 角色分支：`is_embed_layer`（`main_proj` + `main_norm`）/ 中间 stage / `is_head_layer`（`confidence_head.proj` 绑定）；`InjectKVForward` 用 `num_target_layers_ > 0` 判定是否走 main_proj 跳。
- DP 切片越界防御：`attn_dp_group_id_` 越界时 `dp_token_offset` 取 0；`dp_total_tokens == 0` 时 `InjectKV` 直接返回。
- 失败路径：`ForwardDecoderLayers` 返回非 OK 时仍先执行 `EndStep` 再向上返回；`FoldHiddenBeforeLmHead` 的 `workspace_tensors` 为空或 `nextn_final_shift_mhc_` 为空时 `KLLM_CHECK` 失败；`DSparkInjectKV` 非 bf16 / `block_token_num` 非 2 的幂或不在 {2,64,256} / `emb` 权重缺失（engram mmap）均在构造期或前向早期报错。

### G. 建议测试点（suggested_tests）

> 回溯文档：本轮为「代码已落、产物补齐」，测试点与已落地用例一一对应；未覆盖项在 `expect` 中标注。

- id: T01
  scenario: `BuildEngramRequests` 的 prefill / decode / 全缓存 / 空 tokens / history 截断五分支（含 `max_ngram-1` 上限与 `forward_reqs` 为空）
  expect: token 分界、`history` 起点与长度、`token_num` 与 `GetInputIdsLength()` 口径一致
  covers: invariant「Engram token 分界」/ functional_branch「Engram 请求三分支」
  check_type: unit
  check_id: `csrc/models/deepseek_v41/deepseek_v41_model_test.cpp`（`BuildEngramRequests*` 6 例）
- id: T02
  scenario: `BuildLateLayerTailLayout` 的窗口内 / 超窗 / 多请求拼接 / `window == 0` / 空请求
  expect: `token_indices` 为各请求尾部 `window` 行的全局行号；`tail_starts = extend_len - tail_len`；`window == 0` 返回错误码
  covers: invariant「预留接口不参与计算」/ §C「不做 bounded replay 启用」
  check_type: unit
  check_id: `csrc/models/deepseek_v41/attention_meta/deepseek_v41_late_layer_tail_test.cpp`
- id: T03
  scenario: V4.1 配置解析后的 `engram_config` / `type` / `num_hash_layers` 与 `ForwardRequest` 口径（`GetSkipTokenNum` / `GetInputIdsLength`）一致
  expect: `engram_layer_ids` {1,14}、`NumHashCols == (max_ngram-1)*n_heads`、空 tokens 时二者均为 0
  covers: §D 配置结构 / invariant「Engram token 分界」
  check_type: unit
  check_id: `csrc/models/deepseek_v41/deepseek_v41_model_test.cpp`（`ConfigHasEngramFields` / `EngramConfigNumHashCols` / `EmptyForwardingTokensHasZeroLength`）
- id: T04
  scenario: `CommonModel::LmHead` 折叠钩子的默认实现等价性（`run_mode != kMain && nextn_final_mhc_` / `final_mhc_` / 两者皆空 三分支）
  expect: 与改动前逐字等价，V4 走 `hc_head` 学习式折叠
  covers: invariant「V4 零回归」
  check_type: unit
  check_id: [待定]（当前**无**对应用例，见 §K / review P2）
- id: T05
  scenario: 远程构建（cmake + make）通过，`deepseek_v41_model` / `deepseek_v41_late_layer_tail_test` 目标可编译链接
  expect: 零编译错误；本轮唯一验收手段
  covers: goal 整体
  check_type: sandbox
  check_id: remote-build（容器侧，本会话未执行）
- id: T06
  scenario: DSpark stage 推进次数与 `mtp_step_num` 的一致性（每次草稿前向应跑完全部 3 个 stage）
  expect: 不一致时必须显式报错而非只跑 stage 0
  covers: functional_branch「run mode 三分支」/ invariant「DSpark 关闭即无投机层」
  check_type: unit
  check_id: [待定]（当前**无**，见 §K / review P1-1）

### H. 资源/硬件约束（resource_constraints）

- Engram embed 表约 98GB/层（层 1、14）：`engram_mmaps_` 以 `SafetensorMmap` 零拷贝映射模型目录下的 `*.safetensors`，张量为 mmap 视图（`embed_on_device = false`），因此**模型目录必须可 mmap 且文件名/键名匹配**（同时探测 `model.layers.N.…` 与 `layers.N.…` 两种拼写）；缺表在启动期返回 `RET_MODEL_INVALID`。
- `moe_buffer_` = `max_step_token_num * hidden_units`；`dspark_hidden_tensor_` = `max_step_token_num * hidden_units * num_target`；`dsv41_attn_buffer_`（kv_compressed_output / topk_indices）与 Engram workspace 由 `BufferManager` 预分配。
- Engram gather 使用 4 个 gather 线程 + 异步 stream；decode + batch=1 时 layer 14 的 gather 在预取流上，主流程只做 `apply_gate`。
- TP > 1 时 Engram embed 表按行分片（各 rank 只 gather 自己区间、其余置零，再 `all_reduce` 重组）；`wkv` / `q_weight` / `k_weight` 不分片；gate 输入在各 rank 相同，无需 scalar all-reduce。
- 仅 NVIDIA 后端（`Dsv41Mqa` / Engram / DSparkInjectKV kernel）；`DSparkInjectKV` 要求 `kv_buffer.dtype == TYPE_BF16` 且 `block_token_num ∈ {2, 64, 256}`。

### I. 回退方案（rollback）

- 代码级：整体 revert 本分支三个 commit（`b7aaaa16` + `4de93cf2` + `2f07d7ea`），`csrc/models/deepseek_v4/` 与其它模型不受影响；`common_model` 钩子的默认实现保持 V4 行为，故回退风险集中在 V4.1 目录本身。
- 配置级隔离（无需改码即可关闭单项能力）：`mtp_step_num = 0` ⇒ 不建 DSpark（且 `enable_dspark` 为假时明确 `return`）；移除 `engram_layer_ids` ⇒ Engram 关闭（`EngramActive()` 为假）；`enable_decoder_swa_bounded_replay = true` ⇒ 配置解析期直接失败（tail 未接线）；PP 配置 ⇒ 构造期断言失败。
- 无数据格式 / 持久化迁移负担（本分支不落盘任何新格式）。

### J. 风险备注（risk_notes）

- **DSpark stage 推进与 `mtp_step_num` 无一致性校验**：`DeepSeekV41MtpDraftModel::ForwardLayer` 每次只跑 1 个 stage 并自增（跑满上界后回绕），而 `MtpDecoder` 的循环次数是 yaml 的 `mtp_step_num`（草稿 token 数，不是 stage 数）。若 `mtp_step_num < 3`，一次草稿前向只会跑 stage 0，静默产出错误草稿；参考实现是在一次 forward 内跑完 3 个 stage。已计入 review P1-1。
- **`late_layer_start_` 恒为 0**：`Dsv4AttnConfig::LateLayerStart()` 依赖 `kv_source_layer_ids`，但仓库内没有任何写入方（解析器写的是 `Dsv41AttnConfig::dsv41_attn_config`），代码与注释声称的「21」不会出现。当前仅写日志故无害，但 tail 落地时若直接消费该值，会把**所有**层当作 late layer。已计入 review P1-2。
- **`ForwardHead` 的 token 索引无下界检查**：`tokens[tokens.size() - dspark_block_size_ + step_index]` 为 `size_t` 运算，`tokens.size() < dspark_block_size_` 时下溢成巨值越界读。已计入 review P2。
- **折叠钩子无单测**：`common_model` 是 V4 与其他模型共用的公共层，本轮把内联逻辑改为虚钩子却无等价性用例，「V4 零回归」目前只靠人工逐字核对。已计入 review P2。
- **shift-mHC 的跨层共享 buffer 顺序敏感**：`h_pre_buffer` / `h_post` 等跨层共享，子层顺序错乱表现为数值错误而非崩溃，难以靠断言发现。
- **DSpark 的 `confidence_head.proj` 未接线**：权重已绑定，但 `cat([hidden, markov_embed]) -> proj -> [B,1]` 未计算，投机接受策略退化为无 confidence 裁剪（不直接 accept）。
- **Engram 依赖 98GB 级 mmap**：模型目录不可读 / 键名拼写不符 / mmap 失败会在启动期报错（fail-fast），但失败的定位成本高（错误信息只给候选键名）。
- **经典 MTP 路径缺失且不回退**：若上游误把 V4.1 配成非 DSpark 的 MTP（`num_nextn_predict_layers > 0` 但 `dspark_block_size == 0`），本轮只会打一条 INFO 日志并**不建任何投机层**，业务侧表现为"草稿不起作用"而非报错。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [ ] [BLOCK] TAPD story #1070131059138258114 正文本会话未拉取（F1 降级）：本文澄清由 `b7aaaa16` 与 `deepseek_v41_forward_pipeline.md` 回溯生成，需事后补拉核对标题/描述/验收标准与本文一致；同时确认「前向半场」是否应复用同一 story 目录（本文新建 `…-dsv41-flash-forward` 与既有 `…-dsv41-flash-config-weight-load` 并列）
- [ ] [?] DSpark 三 stage 与 `mtp_step_num` 的对应关系：是否要求 `mtp_step_num == 3`（=stage 数）才允许启用 DSpark？还是需要改成一次 forward 内跑完全部 stage？
- [ ] [?] 本轮验收口径：是否仅为「编译通过 + 结构对齐」，还是要求真实 checkpoint 前 N 层对拍（当前 T05 只覆盖编译）
- [ ] [?] `late_layer_start` 的取值来源：`Dsv4AttnConfig`（当前无写入方）与 `Dsv41AttnConfig::dsv41_attn_config`（解析器实际写入）应保留哪一个？
- [ ] [?] `confidence_head` 是否属于本轮范围（当前只绑权重、不接计算）
- [ ] [AUTO?] 是否为 `common_model` 折叠钩子补默认实现等价性单测——AI 倾向按「本轮不补、随 bounded replay 落地一并补」处理（T04 已登记缺口）
