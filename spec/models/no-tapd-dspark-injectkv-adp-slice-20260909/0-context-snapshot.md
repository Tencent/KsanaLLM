## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5（另有调度/投机总览低相关未列出）
- 关键结论数：6；待确认缺口数：1（loc 长度检查松紧，见 §C）
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/5. 执行器与采样解码.md` — 相关原因：DSparkForward vs MTP — 结论摘要：V4 上 `mtp_step_num` 走 DSpark（pad noise、logits `[block,B,V]`、`ForwardHead`），不是 MTP 逐步 `kNextN`。
- `ai_docs/code_wiki/5.1. 执行器流水线.md` — 相关原因：主前向与 DSpark 串行 — 结论摘要：采样节点上 DSpark 与下一轮 `kMain` 争 `dspark_hidden_tensor_`，须 Wait/Notify；不解释 DP 间 hit 不对称。
- `ai_docs/code_wiki/8. 模型与算子框架.md` — 相关原因：V4 = DSA + DSpark，`ForwardHead` — 结论摘要：未写 InjectKV 与 ADP token 布局的对齐约定。
- `ai_docs/code_wiki/5.2. 采样算法与投机解码.md` — 相关原因：接受率定义 — 结论摘要：hit/draft 按位置统计；未区分 per-DP ACCESS 与 executor 全局 `Draft hit rate:` 拷贝。
- `ai_docs/code_wiki/4.2. 调度策略与负载均衡.md` — 相关原因：`attn_dp_group_id` 进组 — 结论摘要：只解释请求进哪组；enqueue 均匀不能推出 DSpark KV 正确。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 主 Attention（`Dsv4Mqa`）已按 `attn_dp_group_offsets_` 切本组再写 KV；InjectKV 必须用同一套 offset/`dp_total`，不能用全 batch `shape[0]` 从行 0 zip 本 DP 的 loc。
- `raw_out_loc` 与 `rotary_embedding_pos` 已是本 DP 长度；只切 hidden/wkv，不要对 loc/pos 再加 offset。
- 本实验 yaml 的 `mtp_step_num: 5` 启用的是 DSpark，与 MTP 互斥；不要按 MTP gather/`next_step_hidden` 改这条路径。
- 单机 TP+ADP 下各 rank `IsSamplingNode()` 为真，DP1 组自己的 InjectKV 也会写自己的 SWA；修切片即可，不必改成「只 GPU0 inject」。
- `[design 补充]` capture 与 `main_proj`/`wkv` 保持全 batch：embed 层原地把 `dspark_hidden` 从 `[T,n*H]` 收成 `[T,H]`，后续层共用；不可在 proj 前切行写回 buffer 头。只在 `InjectKV` 对 wkv 输出 `GetView`。
- `[design 补充]` `Tensor::GetView(shape, offset)` 的 offset 是 **元素个数**（× dtype 字节）。切片为 `GetView({dp_total, head_dim}, row_offset * head_dim)`，对齐 `Dsv4Mqa` 的 `offset * hidden_units`。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- InjectKV ADP 切片约定未入库 — 假设：capture 可继续抓全 batch AllReduced residual，只在 inject 入口切 — 影响：若某 rank 上 capture 并非全量正确，只切 inject 不够。→ **[design 已确认假设成立]**：`LayerForward` capture 用 AllReduce 后 residual；不改 capture。
- 无 ADP>1 的 DSpark 单测 — 假设：可用伪造 `[DP0|DP1]` hidden + 短 loc 的单元锁 offset，不必四卡 serving — 影响：夹具若仍 ADP=1 会再次漏过。→ **[design]** host 测 `ResolveDSparkInjectKvRange`；四卡 ACCESS 仍是集成，不充当 unit。
- idle rank（`dp_total==0`）InjectKV 行为未文档化 — 假设：应直接跳过，禁止用全 batch `num_tokens` 扫空 loc — 影响：漏跳过会 OOB 写本 DP 池。→ **[design]** `InjectKVForward` 入口整段 skip（含 embed proj）。
- `[design 补充]` `raw_out_loc_tensor.shape[0] == dp_total` 是否在所有 kMain 分桶下成立 — 假设：PrepareOutLoc 累加等于 `dp_context+dp_decode` — 影响：过严 CHECK 会把合法分桶打成崩溃；go 若踩到改为 `>=` 或收窄检查范围。

## D. 供 review 核对的约束清单【必填，可为空】
- `InjectKV` 的 `num_tokens` 等于本 DP `dp_context_tokens + dp_decode_tokens`，wkv 输出视图从 `row_offset * head_dim` 起；loc/pos 不加 offset。
- idle：`InjectKVForward` 整段 return，不跑 `main_norm`，不调 kernel。
- 不把 `PrepareOutLoc` 改成全 batch；不改调度进组与 rank0 topk broadcast；不改 fused InjectKV kernel 签名。
- `ADP=1` 与 `mtp_step_num=0` 无行为回归。
- 不得用 `enable_full_shared_expert` 的他 DP memset 当本 bug 的修法。
- 不得在 `main_proj`/`main_norm` 之前把 `dspark_hidden` 压成本地行再写回同一 buffer。
