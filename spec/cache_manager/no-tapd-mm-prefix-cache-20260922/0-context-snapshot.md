## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5（另有配置/PD 文档提及 prefix cache，相关度低，未列入）
- 关键结论数：6；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域匹配 — 结论摘要：prefix cache 归 `cache_manager`，调度入口归 `scheduler`。
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` — 相关原因：现有 prefix 匹配 — 结论摘要：跨请求复用走 `PrefixCacheManager`，按 token 序列匹配，不是按图像单独建树。
- `ai_docs/code_wiki/6. KVCache缓存管理.md` — 相关原因：cache 职责边界 — 结论摘要：prefix caching 与 intra-batch 共享是两条正交能力。
- `ai_docs/code_wiki/11.1. 视觉插件与接口.md` — 相关原因：入队前的图像处理 — 结论摘要：多模态经 `python/ksana_plugin` 预处理，用 sentinel 占位再 refit embedding。
- `ai_docs/code_wiki/12. 部署配置与使用.md` — 相关原因：现有开关 — 结论摘要：prefix cache 由 `enable_auto_prefix_cache` 控制，文档未写视觉互斥。
- [design 补充] `ParseScheduleConfig` — 视觉互斥只在这一处；随后 GDN 关闭 prefix 与视觉无关。
- [design 补充] `PrepareInputIds` / `LookupEmbedding` — prefix 键与 embedding 下标是同一份 token，查表前必须夹紧，且不能改 `forwarding_tokens`。
- [design 补充] `KsanaPlugin._preprocess` — 前处理异常目前被吞掉，缺 hash 必须改成向外抛。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 图像身份写进 token id，再交给现有 `PrefixCacheManager`。不要为图像另建一棵 cache 树。
- content hash 与 `pad_value` 替换发生在进入 waiting 之前的 VL 前处理，与 Qwen 跑 ViT 的同一步。不要放到引擎 forward 里。
- 只解除视觉与 prefix cache 的互斥。intra-batch prefix cache、split fuse 与视觉的互斥保持现网。
- 本轮验收用 Qwen。不要为了本需求实现 V4.1 ViT，也不要做视觉 embedding 缓存。
- [design 补充] 替换放在 `_scatter_embeds` 之后。scatter 仍按 `image_token_id` 找区间。
- [design 补充] `PrepareInputIds` 夹紧 `input_ids_cpu`，不改 `forwarding_tokens`，这样 prefix 匹配仍看到 `pad_value`。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- 视觉与 prefix cache 的互斥只在 `schedule_config_parser.cpp` — [design 补充] 已核对，没有第二处因 `is_visual` 关闭 prefix。GDN 那段另计，不在本次改动里。
- 未接线的视觉插件（internvl、旧 qwen_vl、arc）— 假设：本轮不对它们开 prefix cache — 影响：解析器全局放开后，这些模型开 prefix 会错共享 KV。

## D. 供 review 核对的约束清单【必填，可为空】
- 开关关闭时不得改写图像 token。
- 缺 content hash 必须失败，不得用原始 `image_token_id` 进入 prefix 匹配。
- 纯文本请求的 token 与匹配行为不得变化。
- `pad_value` 必须落在有符号 32 位整数内。
- 不新增 yaml 开关，回退只关 `enable_auto_prefix_cache`。
- [design 补充] 不得修改 `forwarding_tokens` 来迁就 embedding；只夹 `input_ids_cpu`。
- [design 补充] `MmPrefixCacheError` 必须从 `KsanaPlugin.preprocess` 抛出，请求不得进入 `generate`。
- [design 补充] 不改 `PrefixCacheManager`。split fuse / batch shared 与视觉的降纯文本逻辑保持。
