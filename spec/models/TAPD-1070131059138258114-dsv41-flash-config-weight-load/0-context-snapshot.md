## 0. Summary Card【必读】

- 检索是否命中：命中（部分）；命中文档数：3（另 2 篇为弱相关）
- 关键结论数：5；待确认缺口数：4
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】

以 `engram` / `V4.1` / `v41` / `dsv4_attn` / `compress_ratios` / `weight_map` 关键词检索 `ai_docs/`：

- **强命中** `ai_docs/code_wiki/10.2. 量化适配与权重重映射.md` §5「weight_map 权重重命名接入机制」 — 给出了本次最直接的机制约定：`InitRegexPatterns` 编译正则 → `GetCustomWeightMap` 逐名 `regex_search`，**命中第一个模式即 `break`**，JSON 键顺序因此有语义（"先行后层级"）；文件按「模型目录优先、随库 `python/weight_map/` 兜底」两级定位；后缀随格式（`_weight_map.json` / `_gguf_weight_map.json`）。
- **强命中** `ai_docs/code_wiki/10. 模型权重加载.md` 与 `10.1. 加载流程与多格式.md` — 加载三段式（配置解析 → 多格式装载 → 量化适配与重映射）与 Host→Device 复制 / Permute / Cast 的通用能力边界，本次 V4.1 加载器正是「在既有三段式上追加一个模型特化子类」。
- **强命中** `ai_docs/code_wiki/8.1. 模型框架与实现.md` §3.3「注册与创建路径」 — `ModelInstance::Load()` 按 `model_type` 子串路由到模型模板；`ARCH_DEEPSEEK_V41` 的注册必须与之对齐（本次已注册 `"deepseek_v41"`）。
- 弱相关：`ai_docs/code_wiki/6.2. 块分配与缓存布局.md`、`6. KVCache缓存管理.md` 提到 `dsv4_attn` / `compress_ratios`，但只涉及缓存布局对层数的消费，与本次配置解析/权重加载不在同一层。
- **未命中**：`engram`、`V4.1`、`v41`、`DSpark` 专项文档均 0 命中；`ai_docs/modules.md` 仅作为子域匹配索引命中 `models`，不计入知识命中。

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】

1. **weight_map 是「第一个匹配即 break」的语义**（10.2 §5.3）：多源名映射到同一 target 时，最终结果取决于键顺序与 host 权重表遍历顺序；编写新 map 时必须保证「同一 checkpoint 不会同时提供会命中同一 target 的两个源名」，否则会静默丢权重。V4.1 的 `markov_head.embed/head` 与 V4 的 `markov_w1/w2` 属两代命名，经核对两个已发布 checkpoint 的 `index.json` 互斥（V4.1 只有 `markov_head.embed/head`；V4-Flash 连 markov 张量都没有），故别名保留不会触发该风险。
2. **map 文件定位有兜底**（10.2 §5.2）：新增的 `deepseek_v41_weight_map.json` 既可放模型目录，也可随库分发；`deepseek_v41` 的 model_type 必须与文件名前缀严格一致，否则 `GetWeightMapPath` 找不到文件、所有权重名不重写，加载器会整体走错分支。
3. **模型注册只需两处**（8.1 §3.3 + 10.x）：`model_type` 字符串 ↔ `ModelArchitecture` 枚举，再加 config/weight loader 两个 factory；`ModelInstance::Load` 的模型类选择沿用 `deepseek_v4` 子串即可命中 `DeepSeekV4Model`，本次无需新模型类。
4. **加载器是「三段式」之间的增量点**（10.1 / 10.2）：V4.1 只需要在 `FilterWeightNames`（原生名阶段）、`ProcessModelWeights`（重命名后阶段）两个钩子上做模型特化，其余 TP 切分 / 量化绑定 / permute 全部复用 V4 通道，这也是本轮把「V4.1 自有权重」限定为「Engram + 未融合 compressor」的依据。
5. **`*scale_inv` 的绑定是「按名查找」而非「按引用传递」**（10.2 §4/§5 与 `deepseek_v4_weight_loader.cpp:960-971`）：自定义加载器只要保证权重与其 `_scale_inv` 以同名规则产出（含分片形状一致），V4 的 `PostProcessModelWeights` 就能自动绑定；反之缺一即 `KLLM_THROW("weight scale inv not found")`。Engram 表的分片必须让 weight 与 scale 使用同一行区间，否则会在 PostProcess 阶段才暴露。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】

1. **Engram 模块的加载契约（每卡行区间 vs 全量复制、lookup 越界掩码语义）** — 假设：与训练侧参考实现 `ParallelEngramEmbedding` 一致（每 rank `ceil(rows/tp)` 连续行 + 末 rank 零填充 + 查表对越界 bucket id 做 mask） — 影响：若 `ai_docs` 后续补充 Engram 文档或 Step 4/5 的 module 实现采用不同布局，需回改加载器分片数学。
2. **`engram.embed.weight_scale_inv` 的真实 dtype** — 假设：checkpoint 以 E8M0（1B）存储 32 宽 blockwise scale — 影响：V4 的 `PreProcessModelWeights` 会把它在 host 侧转成 FP32（4B），Engram scale 的 host/device 占用放大 4 倍（约 3GB → 12GB/层）。本地无 safetensors 分片，未证实，需真机首载确认（见 review D-2）。
3. **DSpark 阶段的 MoE 拓扑** — 假设：阶段 `mtp.N.ffn.*` 的专家数与 `dspark_n_routed_experts`（V4.1 为 128）一致，gate 行数等于该值，`0` 表示与主干同构（解析期归一化为主干数） — 影响：这是「阶段专家张量按 128 分配、gate 行数 128、top-k 到不了槽外」三者自洽的前提；若 checkpoint 的 MTP gate 实际按主干专家数分配，加载期行数断言会直接 fail-fast（宁可报错也不要静默错路由）。EP>1 时该自洽性还会被「专家窗口按主干推导」破坏，故构造函数对 EP>1 直接拒绝。
4. **`compress_ratios` 在 `json_model_override_args` 改小 `num_layer` 后的重排** — 假设：`RealignDsv4CompressRatiosAfterOverride` 只截断主干前缀并追加尾部 MTP 项，前缀索引语义不变，因此「layer 20 → ratio 1 → 保留独立 `compressor.wkv`」的判定始终成立 — 影响：若未来重排策略变化使主干层号平移，需要按「绝对层号」重新核对未融合判定。

## D. 供 review 核对的约束清单【必填，可为空】

- V4.1 自有加载集合只允许 `IsV41OwnedWeightName` 认定的两类：`*.engram.*` 与「`compress_ratios[layer] <= 1` 层的 `compressor.wkv`」；委派给 V4 的集合中不得出现任何 MoE 专家张量（否则破坏 V4 按层专家分组）。
- `compress_ratios` 按主干**绝对**层号索引；`model.mtp.<K>.*` 的 `K` 是阶段相对序号，任何需要用 `compress_ratios` 的判定都必须显式拒绝 `.mtp.` 命名空间。
- 视觉分支权重（`vision.` / `aligner.` / `image_start|end|newline` / `bias_vl`）必须在 `FilterWeightNames` 阶段被丢弃，不得进入 V4 的直拷贝兜底分支。
- Engram 表与其 `_scale_inv` 必须使用**同一**行区间分片；所有 rank 的 `local_rows` 之和等于 `total_rows`，零填充尾部不得被查表命中。
- Engram 哈希表默认不上卡：只有 `ENABLE_DSV41_ENGRAM_DEVICE_TABLE` 启用时才分片到 device（未启用则跳过，且不得影响其余 Engram 权重与其它 V4.1 权重的加载）。
- weight_map 的「第一个匹配即 break」语义下，不得出现「同一 checkpoint 会同时提供、且映射到同一 target」的两条规则。
- 解析期必须保证 `mla_config.kv_lora_rank > 0`（否则 `num_hash_layers == 0` 时 `dsv4_attn` 不再绑定，注意力层类型会静默改变）。
- 专家张量必须按**层自己的**专家数分配（MTP/DSpark 阶段用阶段专家数，主干层用主干数）；主干层的分配结果不得改变；`dspark_n_routed_experts` 缺键时必须归一化为主干数，不能留给下游各自回落。
- EP>1 与「阶段专家数少于主干」的组合必须 fail-fast：专家窗口（`expert_map`）仍按主干推导，放开 EP 前不得移除该校验。
