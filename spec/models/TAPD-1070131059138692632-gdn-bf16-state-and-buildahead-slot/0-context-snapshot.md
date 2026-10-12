## 0. Summary Card【必读】

- 检索是否命中：**部分命中**；命中文档数：**2**（`ai_docs/code_wiki/` 共 37 篇，其余 35 篇与本需求无关，未列出）
- 关键结论数：3；待确认缺口数：3
- 最近一次更新阶段：`design`

## A. 检索到的相关文档【clarify 起草，design 可追加】

- `ai_docs/code_wiki/4.1. 调度流程与状态机.md` — 初版调度器修复的背景资料（该修复已移出本 MR）。调度器按 `batch_states_[dp_idx][multi_batch_id]` 组织状态；当前 MR 的双槽改动仅涉及 `ModelInput` 的 meta 与 state 池。
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md` — 相关原因：本需求的 bf16 改动落在 `csrc/cache_manager/cache_layout/` 下 — 结论摘要：该篇讲的是 `SWACacheManager` 对 **SWA KV 块**的 LFU 驱逐与内容固定，与本次改的 **GDN state 池**（`GdnBlockLayout`，同目录但不同布局类）**不是同一个对象**；可复用的只有"同目录下有多个 `BaseBlockCacheLayout` 实现，各自注册名称"这一结构认识。
- `[design 补充]` 无新增命中（design 阶段按 `GdnBlockLayout` / `GdnConfig` 关键词二次检索 `ai_docs/`，零命中）。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】

- `multi_batch_id` 是调度器的第一类概念（二维矩阵的第二维），任何"按槽"的行为都必须显式带这个维度；**不要**写成隐含的全局单例假设。
- `batch_states_[dp_idx][multi_batch_id]` 的调度槽与 `ModelInput` 的输入缓冲槽是不同概念；本 MR 的双槽改动只补齐输入 meta 并共享 state 池。
- `csrc/cache_manager/cache_layout/` 下是**多套并存的布局**（SWA / KDA / GDN 各一），按名字注册、按名字取用；改动其中一套时不要假设其余套同构。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】

- **GDN state 池的存在与形态在 `ai_docs/` 里完全无描述** — 假设：该池是 `GdnBlockLayout` 自持、随 `Qwen35SharedAttentionMeta` 构建、按 `mamba_slot` 索引 — 影响：review 阶段无法用知识库交叉核对，只能以代码与 `spec/` 内的历史条目为准。
- **rec state 的 dtype 约定** — Python 的 `STATE_DTYPE` 与 C++ 的池宽度、元素行距和 cubin token 仍需手动保持一致。文件名失配会导致加载失败，布局或元素行距失配也可能造成数值错误；跨语言单源重构留作后续。
- **build-ahead 的第二槽在什么条件下才启用** — 假设：由 `enable_executor_build_ahead` + `max_pp_batch_num > 1` 共同决定，对应 `ForwardingContext::HasDoubleModelInput()` — 影响：若判定条件比假设更宽（例如某些路径下总是双槽），则"单槽不受影响"这条结论需要重验。

## D. 供 review 核对的约束清单【必填，可为空】

- **C-1**：rec state dtype 改动需同步四类点位：Python 的 `STATE_DTYPE` 与 token、layout 的字节尺寸及 `*Elems()` 换算、wrapper 的 `"SSM"` 键值、对应测试的池尺寸与 token。当前固定 bf16，跨语言单源重构留作后续。
- **C-2**：kernel 参数里凡以"元素数"为单位的量（`rec_row_stride_elems` / `conv_slot_stride_elems` / `slot_stride`），其除数必须是**池的**元素宽度，不是"当前变量碰巧的"类型宽度。
- **C-3**：`GdnBlockLayout` 是 GDN 几何的唯一来源；新增消费点应调它的 accessor，而不是在调用侧重现公式。
- **C-4**：调度器空闲推进修复已移出本 MR，`BatchSchedulerInterface` 保持原实现。
- **C-5**：两槽共池依赖 `Tensor` 的 reference 共享（浅拷贝）；review 时应确认没有引入深拷贝。
