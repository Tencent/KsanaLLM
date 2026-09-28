## 0. Summary Card【必读】
- 检索是否命中：是（部分）；命中文档数：4
- 关键结论数：5；待确认缺口数：2
- 最近一次更新阶段：clarify
- 说明：关键词 `engram` / `mHC` 在 `ai_docs/` **零命中**（engram 模块为 MR !2072 新增能力，知识库尚未覆盖；`Mhc` 亦无专文）；以下命中来自 MTP/DSpark 多步预测、执行器前向链路与模型框架等既有主题的间接相关文档。

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/5.1. 执行器流水线.md` — 相关原因：MTP forward 的调用位置与线程模型 — 结论摘要：`MtpForward` 跑在 postprocess 线程，与下一步主前向（execute 线程）可能并发进入不同 `RunMode` 的 collective 而死锁，靠 `Waiter prev_mtp_done_` 显式串行协调；是否启用由 `serialize_main_mtp_ = IsSamplingNode && mtp_step_num>0 && max_pp_batch_num>1` 在构造期算定
- `ai_docs/code_wiki/5.2. 采样算法与投机解码.md` — 相关原因：投机解码与 MTP/draft 的启用边界 — 结论摘要：MTP/swap/draft 被显式排除在 build-ahead 之外（`FastPathController::InitializeAtStartup` 硬条件）；投机收益取决于接受率，低命中率草稿应关闭
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — 相关原因：模型目录分层与 dispatch 真源 — 结论摘要：按模型类型控制行为必须走 `model_arch` 枚举 / substring 路由；自定义注意力模型在 `csrc/models/<model>/attention_meta/` 内置 creator 并覆写 `CreateCustomAttentionMetaCreator`（本分支的 `DeepSeekV41AttentionMetaCreator` 即此模式）
- `ai_docs/code_wiki/8. 模型与算子框架.md` — 相关原因：Base/CommonModel 扩展与模块-层分工 — 结论摘要：新模型沿用「模型目录 + attention_meta creator + modules 内模块 + layers 实现」的既有分层；共享层（CommonModel 等）新增 API 必须保持既有模型行为不变

## B. 关键结论（供 go 编码遵守）【必填】
- **`mtp_step_num` 是草稿 token 数（MTP 前向步数），不是模型内部层/stage 数**（5.1 的 `for mtp_step < mtp_step_num_` 循环语义）——任何「一次前向要跑几个内部单元」的假设都必须显式校验，不能隐含由 `mtp_step_num` 保证
- MTP/DSpark 前向与主前向共用 `CommonModel::forward_mutex_` 与集体通信，必须在 `prev_mtp_done_` 的串行协调下执行（5.1）；新增 run mode 分支不得绕过该协调
- 共享层扩展遵循「默认实现 = 改动前行为」原则（8./8.1）：本分支在 `CommonModel` 上只新增一个可覆写虚钩子，V4 的 `hc_head` 折叠路径必须逐字保留
- 自定义 attention/meta 走 `csrc/models/<model>/attention_meta/` 的 creator 覆写（8.1），不在通用路径里加 model_type 字符串判断
- MTP/draft 路径默认被 build-ahead 关闭（5.2）：本分支不假设 build-ahead 生效，也不为其做特化

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- Engram 模块的三段式语义（`SubmitStep` / `ApplyLayer` / `EndStep` 的 staged-token 契约、history 语义、TP 行分片 + all-reduce 口径）在 `ai_docs/` 零命中 — 假设：以 `csrc/modules/engram/engram_module.h` 头注释、`engram_*_test.cpp` 与 `deepseek_v41_forward_pipeline.md` 为真源 — 影响：若 staged/apply 的 token 序或分界口径与实际不符，prefill 分块 / 前缀命中场景会整步失败（fail-fast，不静默错位）
- shift-mHC 的 `h_pre_buffer` 跨层共享约束无 ai_docs 覆盖 — 假设：`PreShift`/`Post` 必须成对且相邻，且只有全局首子层用恒等 pre — 影响：顺序或 `is_first_sublayer` 传错表现为数值错误而非崩溃，需靠对拍发现
- DSpark 多 stage 与 `mtp_step_num` 的对应关系无文档 — 假设：以参考实现「一次 forward 跑完 3 个 stage」为准，`ForwardLayer` 的逐 stage 自增仅在调用方循环次数恰为 3 时等价 — 影响：不一致时静默只跑 stage 0（见 clarification §J / review P1-1）

## D. 供 review 核对的约束清单【必填】
- V4 零回归：`CommonModel::LmHead` 折叠改虚钩子后，默认实现与改前逐字等价；`dsv4_attn` 路径行为不变
- 无 hc_head：V4.1 不得构造名为 `model.hc_head` 的 `Mhc`（空权重名 + `FinalShiftForward`，且不重复做 norm）
- Engram 顺序与分界：`ApplyLayer` 在 DSpark capture 之前、层 `Forward` 之前；请求切分用 `GetSkipTokenNum()` 口径；`SubmitStep` 后必达 `EndStep`
- DSpark：目标层抓层输入（pre-attention、post-engram）并做 hc 维均值；stage 角色由 `is_embed_layer` / `is_head_layer` 决定；`main_proj`/`main_norm` 只属于 embed stage
- MoE：走带 `e_score_correction_bias` 的 ctor、`input_ids = nullptr`（`num_hash_layers == 0`）、只实现 SERIAL（无多流 buffer、无 `AttachSharedExpertForOverlap`）；EP+DP 的 Memcpy 回填必须保留
- 边界显式失败：PP（`lower_layer_idx != 0`）、bounded replay 开关、engram 表缺失、`DSparkInjectKV` 非 bf16 或 block size 非法，均在构造期/前向早期 KLLM_CHECK 或返回错误码，不静默降级
