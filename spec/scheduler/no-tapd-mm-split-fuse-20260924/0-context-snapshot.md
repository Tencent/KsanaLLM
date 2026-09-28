## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：3（另有部署文档只写了 `split_fuse_token_num` 的配置含义，未列入）
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域匹配 — 结论摘要：切块归 scheduler，refit 与 forward 归 models。
- `ai_docs/code_wiki/11.1. 视觉插件与接口.md` — 相关原因：embedding 从哪来 — 结论摘要：插件把视觉向量以 refit 写回 token 流，位置由插件给出。
- `ai_docs/code_wiki/6.1. 缓存管理器与复用.md` — 相关原因：batch shared 与视觉 — 结论摘要：视觉模型在解析期强制关掉 intra-batch prefix cache。
- `ai_docs/code_wiki/12. 部署配置与使用.md` — 相关原因：现有开关 — 结论摘要：`split_fuse_token_num` 是单次处理的最大 token 数，没有视觉切 embedding 的说明。
- [design 补充] `InferRequest` 组 inflight — `forwarding_tokens` 收到当前块右端，`kv_cached_token_num` 是块左端。
- [design 补充] `ClipRefitToTail` — 只裁左端。span 跨过块右端时向量仍留在这次 forward 上。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 切分发生在文本组 batch，不在插件里按块重算。插件可以继续给出整段绝对位置。
- 当前块只保留与这段 token 相交的 embedding，写入下标用这段内的下标。没切开则不要改位置。
- 不按图像、视频、音频分叉。同一次 refit 的向量用同一套裁剪。
- batch shared 与视觉的互斥保持。split fuse、prefix cache 可以和视觉同时开。
- [design 补充] 裁剪窗口是 `[GetSkipTokenNum(), forwarding_tokens->size())`。不要用剩余整段的长度当右端。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- 文档没写 split fuse 如何裁 refit — 假设：与 prefix 命中后按 skip 裁尾段是同一类坐标变换，只是窗口换成当前块 — 影响：若窗口算成「去掉 cache 后的剩余整段」，下一段仍会错位。
- 文档没写 mrope / additional tensor — 假设已由代码核对：Qwen 的位置张量按整段绝对下标展开，`PrepareMRopePos` 已按 `[skip, token_len)` 截。V4.1 的 additional tensor 为空。 — 影响：若有插件只写视觉 token 的短向量，按 `skip * 3` 截会错。

## D. 供 review 核对的约束清单【必填，可为空】
- `split_fuse_token_num = 0` 时不得改写多模态 embedding 的位置。
- 实际未切开时，写入位置与不切块相同。
- 切开后，下一段不得使用整段请求的绝对下标。
- 文本阶段不得按模态分成多套裁剪。
- 不新增开关。回退只把 `split_fuse_token_num` 设为 0。
- batch shared 仍使视觉降成纯文本。
- [design 补充] refit 必须同时裁窗口右端。只丢 `skip` 左侧不算完成。
- [design 补充] mrope 首块只拷本块 token 的位置；deepstack 段按同一窗口裁，不得整段拷入。
