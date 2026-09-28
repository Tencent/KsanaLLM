## 0. Summary Card【必读】
- 检索是否命中：是（部分）；命中文档数：4
- 关键结论数：5；待确认缺口数：2
- 最近一次更新阶段：clarify
- 说明：关键词 `CSA2` / `deepseek_v41` / `Dsv41` 在 `ai_docs/` 无直接命中（本需求为新增能力，知识库尚无覆盖）；以下命中来自 CSA/DSA/attention_meta/cache-layout 等既有主题的间接相关文档。

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — 相关原因：模型目录结构、`model_arch` 枚举 dispatch 真源、attention_meta 工厂模式 — 结论摘要：任何按模型类型控制行为的功能必须走 `model_arch` 枚举/substring 路由，不可另做字符串匹配；自定义注意力模型在 `csrc/models/<model>/attention_meta/` 内置 creator 并覆写 `CreateCustomAttentionMetaCreator`
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — 相关原因：MLA/FlashSparseMla 能力门禁与 CMake 架构分支陷阱 — 结论摘要：能力判定写成 `IsXxxSupported()` 查询而非 SM 代际查询；被 CMake 条件包住的 kernel 目录在不满足架构时走 `#else` 空实现分支——吞吐正常但输出是垃圾，只能靠逐 token 比对发现
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md` — 相关原因：cache layout 注册与工厂单点 — 结论摘要：模型级 layout 经 `CacheLayoutFactory` 从 `BaseModelConfig` 派生，是 sub-config 指针 → layout flags 的唯一映射点（本需求在此新增 dsv41 分支）
- `ai_docs/code_wiki/8. 模型与算子框架.md` — 相关原因：Base/CommonModel 扩展与模块-层分工 — 结论摘要：新注意力形态沿用"模型目录 + attention_meta creator + modules/attention 模块 + layers/nvidia 层实现"的既有分层，无需新框架

## B. 关键结论（供 go 编码遵守）【必填】
- V4.1 接入复用 V4 链路（`deepseek_v4` substring 路由 → `DeepSeekV4Model`/WeightLoader），新增行为必须由 `dsv41_attn` 指针非空驱动，禁止新做一套 model_type 字符串匹配（见 8.1 的 model_arch 真源原则）
- cache layout 分支必须收敛在 `CacheLayoutFactory` 单点（6.2），不得在 allocator 侧另判 `dsv41_attn`
- 新 kernel 若被 CMake 架构条件包裹，`#else` 空实现分支也要显式实例化全部模板组合保证链接（8.2 的 SM120 教训）；新能力暴露 `IsXxxSupported()` 式查询
- flash sparse MLA 已有门禁模式（`IsFlashSparseMlaSupported()`，消费点 `paged_sparse_mla_attention_layer.cpp::Init()`），V4.1 hierarchical indexer 参数沿用该层的 param 顺序扩展（尾部追加，V4 调用方补 0）

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- CSA2 数值语义（C1/C2 融合 kernel、pair pooling、层级候选打分的精确语义）无 ai_docs 覆盖 — 假设：以 `3rdparty/.../deepseek_v41/c1.h/c2.h` 头注释与对应 `_test.cu` 为真源 — 影响：若注释与实现有出入，后续 design/review 的语义判断会传导错误
- `Dsv41AttnConfig` 的 checkpoint JSON 字段来源无文档 — 假设：与 `Dsv4AttnConfig` 同由 config parser 路径注入（本 commit 缺失，见 clarification §K BLOCK）— 影响：真实模型接入时字段名/结构不匹配会静默走默认值（层级关闭、全层 kv-source）

## D. 供 review 核对的约束清单【必填】
- V4（ratio 4/128）路径零回归：`dsv41_attn == nullptr` 时 layout/indexer/param 序列与改动前一致
- 仅 kv-source 层分配主 KV cache，非源层 offset 别名前一个 kv-source 层
- C1 行 = 512B fp8_e4m3 无 scale；indexer K 行 = 128B fp8 + fp32 scale
- hierarchical 硬约束：block_size==8、topk_blocks==2048、候选源层 ratio 1，违反必须 KLLM_CHECK 报错而非静默降级
- topk `page_table==nullptr` 跳过 page 变换（层级候选过滤路径新增能力；被删 `swa_topk_idxs` 为父提交即无调用点的死代码，已核实零引用）
- C2 偶数位不写 cache（`out_loc=-1`），ring 寻址 `slot * ring_size + pos % ring_size`
