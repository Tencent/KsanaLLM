## 0. Summary Card【必读】
- 检索是否命中：是（部分命中）；命中文档数：5（另：全库关键词 `GDN` / `mamba` **零命中**）
- 关键结论数：5；待确认缺口数：3
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域划分真源 — 结论摘要：`cache_manager` 含 prefix cache / 块管理；`models` 含 layer 与 forward 编排；`batch_scheduler` 归 `scheduler`
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` — 相关原因：Prefix/Direct/SWA 三实现与工厂选型 — 结论摘要：`enable_prefix_caching` 决定工厂（Prefix vs Direct）；SWA 作为辅助缓存注入前两者，承载 SWA 块
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md`（§4 LFU 驱逐与内容固定） — 相关原因：`content-fixed` 与回收语义 — 结论摘要：`SetSWABlockContentFixed` = 内容写入完成才固定（可复用），LFU 驱逐先丢未固定块 ⇒ 本次盖章判据的语义出处
- `ai_docs/code_wiki/5.2. 采样算法与投机解码.md`（§5） — 相关原因：MTP 草稿/接受机制 — 结论摘要：只覆盖通用「草稿生成 → 目标模型验证」链，**未覆盖草稿步与 GDN state 的交互**
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — 相关原因：`attention_meta` 元数据工厂 — 结论摘要：元数据工厂按注意力类型（MHA/MLA/DSA）构建，未覆盖 GDN / linear-attn；GDN state 池与快照在其范围外

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- SWA 块的语义是「绑定 FA 块 + **content-fixed 后才可复用**」；GDN 复用它承载 state 快照，必须保持「无快照内容不盖 fixed」——否则即假命中（详见 `6.2` §4）
- 快照发布/恢复一律 host 侧 D2D，kernel 恒见单 working 槽（硬约束的可验证形式：kernel 入参无快照地址）
- 发布点 = 64 边界（`kGdnChunkSize`） ⇒ GDN 下 `block_token_num` 必须钉成 64
- 恢复每请求只做一次（一次性 latch），**不能用 `step==1` 判**（patch 会把 step 重置回调度器值，MTP decode 与 chunk 续块每步都是 1，会误触发）
- 非 GDN 路径必须零行为变更（dsv4 SWA 的 Transfer 分支与盖章语义保持原样）

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- GDN state 池 / 快照池在 ai_docs 中无任何文档（全库 `GDN` / `mamba` 零命中）— 假设：以代码注释与本次 spec 为准 — 影响：后续 review 与接力缺少 wiki 锚点，建议 reflect 阶段补 `ai_docs`（见 ai-reflect）
- 快照池在 `enable_prefix_caching=0` 时是否仍建 — 假设：按现状（布局注册即建池）— 影响：PC 关时多一份按 `swa_block_num_ratio` 计的显存开销
- 长 prompt 多 chunk 命中路径未固化 e2e — 假设：会话内已验证长 prompt 重复命中且冷热输出逐字节一致 — 影响：回归无守护

## D. 供 review 核对的约束清单【必填，可为空】
- diff 中不得出现 kernel / cubin 生成脚本 / wrapper ABI 文件（硬约束）
- kernel 入参无快照地址；快照仅 host 侧 D2D 触碰
- GDN 下只有最末新满块被盖 content-fixed；merge 到无快照的 dst 时释放 src、不 Transfer
- `run_mode==kNextN` 必须早退于 GDN prefill meta（不清零 / 不发布）；paged 侧不改
- 非 GDN 路径行为零变更（含 dsv4 SWA、无 SWA 两种）
- GDN 下 `block_token_num==64`、`sliding_window_size==1`
