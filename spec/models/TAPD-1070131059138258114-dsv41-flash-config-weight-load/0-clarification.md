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

# DeepSeek-V4.1-Flash 配置解析与权重加载适配

> 需求来源：TAPD story [1070131059138258114](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059138258114)。本会话未拉取单据正文（`fetch_status=degraded`），以分支 `support_dsv41_flash` 的 commit `5cb89f11` **add config parser and weight load** 与方案文档 `deepseek_v41_flash_weight_sharding.md` 为素材回溯澄清；单据原始验收标准需人工核对（见 §K-2）。
>
> MR：[RondaServing/LLM/KsanaLLM!2058](https://git.woa.com/RondaServing/LLM/KsanaLLM/-/merge_requests/2058)。
>
> 主子域 `models`（关键词高度匹配：model / weight / model_loader / model_adaptation），单子域、单仓。
>
> 复杂度说明：影响面覆盖 config 解析（V4 共享解析器抽取 + V4.1 解析器）、model_structures、架构枚举、两层 factory 注册、权重加载器（V4 派生 + Engram 分片）、weight map、构建与两组单测，≥6 个模块/19 个文件，按影响面维度就高定为 `XL`；单仓、单人可闭环。

### A. 工作类型（work_type）【必填，先于目标】

`feature` — 功能实现（为一念推理框架新增 DeepSeek-V4.1-Flash 的配置解析与权重加载能力）。次要动机：把 DeepSeek-V4 的解析逻辑抽成可复用的 `ParseV4Config`，属手段而非主线。

### B. 目标（goal）

一念（KsanaLLM）此前已支持 DeepSeek-V4-Flash，但 DeepSeek-V4.1-Flash 不能直接复用：checkpoint 换了 VL 风格的配置布局（文本参数嵌在 `text_config`，special token / `quantization_config` 在顶层），去掉了 hash layer（`gate.tid2eid`），新增了 Engram n-gram 记忆（`layers.{1,14}.engram.*`）、indexer 的 `wk`/`k_norm`、以及 DSpark MTP 的 `main_proj`/`main_norm`/`markov_head`/`confidence_head`；同时 `compress_ratios` 语义从 V4 的 0/4/128 变为 0/1/2，导致 layer 20 只有 `compressor.wkv` 而没有 `compressor.wgate`。

**在不动 V4 既有行为的前提下，让 V4.1-Flash 的 config.json 能被正确解析、其文本权重（含「大表行区间分片」的 Engram 哈希表）能被正确加载并按 TP 分卡，使该模型具备进入后续 module / forward 适配（Step 4/5）的加载期前置条件。**

### C. 非目标（non_goals）

- 不实现 V4.1 的 module / forward / kernel（Step 4/5）：`Engram` module、compressor 对「无 APE + 仅 wkv」的适配、DSpark 阶段的实际前向均不在本需求内。
- 不做视觉塔适配：`vision.*` / `aligner.*` / `image_*` / `gate.bias_vl` 一律过滤丢弃（本 checkpoint 为 VL 模型，本次仅文本主干）。
- 不做数值精度 / 端到端推理验收：本轮交付级别为 `IMPLEMENTED`（代码路径 + 聚焦单测），不追求 `REDUCED_NUMERIC_PASS` / `FULL_LOAD_PASS`。
- 不支持 expert parallel（本轮交付边界）：只交付 **TP** 支持。DSpark 阶段 128 专家与主干 384 专家不一致时，每 rank 的专家**窗口**（`expert_map` 与 `expert_start_id/end_id`）仍按主干专家数推导，EP>1 会取错分片并越界写更小的阶段张量；构造函数 `KLLM_CHECK` 直接失败属于**有意设计**，不在此需求内把窗口改成按层推导（后续独立需求）。
- 不跟进 `dspark_num_experts_per_tok` 的运行期消费（属 Step 4/5 的 gate / kernel 范畴），本轮只解析并保留该字段。

### D. 影响面（impact_surface）

- V4.1 配置：`csrc/models/deepseek_v41/deepseek_v41_config.h`、`csrc/models/deepseek_v41/deepseek_v41_config_parser.h`、`csrc/models/deepseek_v41/deepseek_v41_config_parser.cpp`
- V4.1 权重加载：`csrc/models/deepseek_v41/deepseek_v41_weight_loader.h`、`csrc/models/deepseek_v41/deepseek_v41_weight_loader.cpp`、`csrc/models/deepseek_v41/deepseek_v41_weight_utils.h`
- Weight map：`python/weight_map/deepseek_v41_weight_map.json`
- 共享解析器抽取：`csrc/models/deepseek_v4/deepseek_v4_config_parser.h`、`csrc/models/deepseek_v4/deepseek_v4_config_parser.cpp`
- 共享加载器按层专家数：`csrc/models/deepseek_v4/deepseek_v4_weight_loader.h`、`csrc/models/deepseek_v4/deepseek_v4_weight_loader.cpp`（`GetLayerNumRoutedExperts` + 每层专家张量形状）
- 配置结构：`csrc/configure/model_structures.h`（新增 `EngramConfig`、DSpark 专家数字段及 `DsparkConfig::RoutedExperts`）、`csrc/configure/schedule_config_parser.h`、`csrc/configure/schedule_config_parser.cpp`
- 架构与注册：`csrc/models/base/model_arch.h`、`csrc/models/base/model_arch.cpp`、`csrc/model_loader/config_parser/model_config_parser_factory.cpp`、`csrc/model_loader/weight_loader/model_weight_loader_factory.cpp`
- 构建与测试：`csrc/models/CMakeLists.txt`、`csrc/models/deepseek_v41/deepseek_v41_config_parser_test.cpp`、`csrc/models/deepseek_v41/deepseek_v41_weight_loader_test.cpp`

### E. 行为不变量（invariants）

- V4 行为不变：抽出的 `ParseV4Config` 对既有 V4 / V3 / Kimi-K3 配置的解析结果与抽取前逐字段一致（回归测试 `deepseek_v4_config_parser_test` / `deepseek_v3_config_parser_test` / `kimi_k3_config_parser_test` 全绿）。
- 配置布局可双向兼容：`config.json` 有 `text_config` 时按 VL 布局 flatten（仅提升硬编码的 8 个顶层键），已扁平化的配置原样解析，两条路径产出同一份 `DeepSeekV41Config`。
- 强制覆盖必须生效：`num_hash_layers == 0` 且 `moe_config.use_e_score_correction_bias == true`，二者都不取自 checkpoint。
- `dsv4_attn` 必须保持绑定：`mla_config.kv_lora_rank > 0`（`ConvertModelConfigToLayerCreateInfo` 的条件是 `num_hash_layers > 0 || mla->kv_lora_rank > 0`，而 `num_hash_layers` 被强制为 0），违反时解析期 `KLLM_CHECK` 失败而不是静默改变注意力层类型。
- 视觉权重必须被丢弃：`FilterWeightNames` 之后不再存在任何 `vision.` / `aligner.` / `image_*` / `bias_vl` 权重名。
- Engram 哈希表按行区间分片：每个 TP rank 保存 `ceil(total_rows / tp)` 行、起始于 `rank * part_rows`，最后一个 rank 的尾部零填充；所有 rank 的 `local_rows` 之和恰好等于 `total_rows`，且零填充行永不被查表命中。
- Engram 哈希表默认**不上卡**：仅当环境变量 `ENABLE_DSV41_ENGRAM_DEVICE_TABLE` 被显式启用（`IsEnvEnabled` 语义：`1`/`true`/`yes`）时，才把 `engram.embed.{weight,weight_scale_inv}` 分片加载到 device；未启用时跳过该表（INFO 日志），其余 Engram 权重（`wkv`/`q_weight`/`k_weight`）与其它 V4.1 权重照常加载。
- Engram 分片契约与 checkpoint 一致：当配置声明了 `engram_num_embeddings` 时，checkpoint 行数必须与之相等，否则加载期 `KLLM_CHECK` 失败。
- Engram 行区间索引空间不混用：`compress_ratios` 按主干绝对层号索引，`model.mtp.<K>.*` 的 `K` 是阶段相对序号，二者不得互相代入（`.mtp.` 命名空间一律不做 V4.1 自有判定）。
- `compress_ratios[layer] <= 1` 的层其 `compressor.wkv` 必须独立加载（不得被 V4 的 `wkv`+`wgate` 融合路径接走，否则 `wkv_gate` 下半部未初始化）。
- DSpark 阶段专家数在配置解析期归一化：config.json 未提供 `dspark_n_routed_experts` 时取 `moe_config.num_experts`（对齐参考实现 `ModelArgs.get_moe_config`），下游读到的是确定值。
- **专家张量按层自己的专家数分配**：`layer_idx >= num_layer` 的层（MTP/DSpark 阶段）用 `dspark_n_routed_experts`，其余用 `moe_config.num_experts`；不得按主干数量为 DSpark 阶段分配后只填前 128 槽（那是 3 倍显存浪费）。
- DSpark gate 行数必须等于该阶段自己的专家数：只有这样才能保证 top-k 永远不会命中该阶段不拥有的专家槽位。
- 主干层专家数与实现保持不变：`n_routed_experts=256/384` 的层仍按主干数量分配与加载（V4 行为零变化）。
- 除上述自有权重外，其余权重一律委派 `DeepSeekV4WeightLoader`，且委派集合中不含任何 MoE 专家权重（不破坏 V4 的按层专家分组）。
- ROLLBACK/兼容：`DeepSeekV41Config` 派生自 `DeepSeekV4Config`，`dynamic_cast<DeepSeekV4Config *>` 的既有调用点（`environment.cpp` 的 compress_ratios 重排、`schedule_config_parser.cpp` 的 DSpark block size）行为不变。

### F. 功能分支（functional_branches）

- 配置布局分支：嵌套 `text_config`（VL）vs 已扁平配置。
- V4 默认覆盖分支：`num_hash_layers` / `use_e_score_correction_bias` 被强制改写。
- Engram 分支：`engram_layer_ids` 存在（走 `NumEmbeddingsForLayer` 交叉校验 + 行区间分片）vs 缺失（`Enabled()==false`，打 WARNING 后按无 Engram 模型继续）vs 数量不匹配（`KLLM_CHECK` 失败）。
- 权重归属分支：Engram 权重 / 未融合 `compressor.wkv`（V4.1 自有）vs 其余（委派 V4）。
- Engram 表加载开关分支：`ENABLE_DSV41_ENGRAM_DEVICE_TABLE` 启用 → `engram.embed.*` 走 config 行数交叉校验 + 行区间分片上卡；未启用 → 跳过该表并打 INFO（其余 Engram 权重仍复制上卡）。
- VL 过滤分支：命中 `vision.`/`aligner.`/`image_*`/`bias_vl` 即丢弃；文本权重保留。
- DSpark 阶段分支：`dspark_n_routed_experts` 与主干不同 → 专家张量按阶段自己的数量分配，EP<=1 放行；EP>1 → `KLLM_CHECK` 失败（专家窗口仍按主干推导）。
- 专家数分支：主干层（`layer_idx < num_layer`）用 `moe_config.num_experts`；MTP/DSpark 阶段（`layer_idx >= num_layer`，已在 `ProcessModelWeights` 中把 `model.mtp.<K>` 改写为 `model.layers.<num_layer+K>`）用 `dspark_n_routed_experts`；FP4 与 FP8 两条专家加载路径同规则。
- 失败分支：EP>1 且 DSpark 专家数不同于主干（fail-fast）；Engram 声明行数与 checkpoint 不符（fail-fast）；gate 行数与阶段专家数不符（fail-fast）。
- 兼容分支：空 `compress_ratios` / 未知层号 / 越界层号 → 交回 V4 融合逻辑，保证纯 V4 checkpoint 不受影响。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: `deepseek_v41_config_parser_test` 全量 11 个用例：VL 布局 flatten 与顶层键提升、两个 V4 默认被覆盖、V4 子配置全部绑定、source layer 列表解析与缺失降级、Engram 解析与缺失/数量不匹配分支、已扁平配置、架构枚举映射、`kv_lora_rank > 0` 且 `dsv4_attn` 仍绑定。
  expect: 全部 PASSED；Engram 数量不匹配时 `EXPECT_THROW`；无 `engram_layer_ids` 时 `Enabled()==false` 且不抛错。
  covers: 配置布局不变量、强制覆盖不变量、`dsv4_attn` 绑定不变量、Engram 分支。
  check_type: unit
- id: T02
  scenario: `deepseek_v41_weight_loader_test` 名字分类用例：VL 过滤、Engram 分类（仅 embed 表算分片）、未融合 compressor 判定、`.mtp.` 命名空间拒绝、组合归属判定。
  expect: 全部 PASSED；`model.layers.20.self_attn.compressor.wkv.weight` 被本加载器认领，`model.layers.2.*` 与全部 `.mtp.*` 不被认领。
  covers: 视觉权重丢弃不变量、`compress_ratios<=1` 独立加载不变量、行区间索引空间不混用不变量。
  check_type: unit
- id: T03
  scenario: `V41EngramRowShardTest` 行分片数学纯函数用例：整除、不整除（末 rank 零填充）、`total_rows < part_rows`、`row_start >= total_rows`、零行表、tp=1、tp=0 防御。
  expect: 各边界下 `part_rows`/`row_start`/`local_rows` 与参考 `ParallelEngramEmbedding` 一致；所有 rank 的 `local_rows` 之和等于 `total_rows`。
  covers: Engram 行区间分片不变量。
  check_type: unit
- id: T04
  scenario: 远端编译 + 回归：`cmake -DSM=90a -DWITH_TESTING=ON -DWITH_STANDALONE_TEST=ON` 后 `make -j`，并跑 `deepseek_v4_config_parser_test` / `deepseek_v3_config_parser_test` / `kimi_k3_config_parser_test`。真机加载 V4.1 checkpoint 后校验 MTP 阶段专家张量形状为 128 槽（不再是 384）。
  expect: 编译 0 error；上述回归全 PASSED（`environment_test` 的失败须确认与本改动无关的环境性失败）；MTP 阶段 expert 张量首维为 128、阶段显存占用不随主干专家数放大。
  covers: V4 行为不变不变量、专家张量按层分配不变量。
  check_type: sandbox
- id: T05
  scenario: 失败路径：EP>1 且 DSpark 专家数 ≠ 主干专家数时构造加载器，或 DSpark gate 行数 ≠ 阶段专家数时加载权重。
  expect: `KLLM_CHECK` 显式失败，不产生静默的错误权重。
  covers: 失败分支（EP / gate 行数）。
  check_type: unit
  check_id: T05-PARTIAL（gate 行数断言与专家数决策已可测；EP>1 构造在现有测试夹具下不可达，见 §J-1）
- id: T06
  scenario: 专家数归一化与按层决策：解析器在 config.json 缺 `dspark_n_routed_experts` 时归一化为 `n_routed_experts`；`DsparkConfig::RoutedExperts` 在声明值存在时取声明值、为 0 时回落主干数。
  expect: 缺失键解析出 384（主干 384）；声明 128 时取 128；直接构造 `DsparkConfig{}` 时 `RoutedExperts(256)==256`。
  covers: DSpark 阶段专家数归一化不变量、专家张量按层分配不变量（决策部分）。
  check_type: unit
- id: T07
  scenario: 真机加载 V4.1：分别在「未设置」与「设置 `ENABLE_DSV41_ENGRAM_DEVICE_TABLE=1`」两种情况下启动，观察启动日志与显存占用。
  expect: 未设置时日志出现 `Engram device table disabled` 与 `skipping Engram hash table …`，device 上不存在 `engram.embed.*`；设置后 4 个 `engram.embed.*` 张量按 `ceil(rows/tp)` 行分片上卡，且 config 行数交叉校验通过。
  covers: Engram 表默认不上卡不变量、Engram 表加载开关分支。
  check_type: sandbox

### H. 资源/硬件约束（resource_constraints）

- 目标硬件 NVIDIA SM90 / SM90A（与 V4-Flash 一致）；本轮无 GPU 侧新算子，单测为 host 侧纯函数 + 配置解析。
- Host 内存：Engram 哈希表单层 `384,006,168 × 256B ≈ 98GB`（两层），加载期需先在 host 侧 stage 完整张量再切片；TP 越大单卡分片越小。
- 无新增通信 / 异构 fallback；EP>1 直接拒绝而非降级。

### I. 回退方案（rollback）

- 单 commit 整体回退（`git revert 5cb89f11`）即可移除 V4.1 解析器 / 加载器 / weight map 与架构注册；`python/weight_map/deepseek_v41_weight_map.json` 为纯新增文件，回退后无残留引用。
- V4.1 能力无运行时开关，通过 `model_type=deepseek_v41` 触发；未使用该 model_type 的模型完全不受影响（`ParseV4Config` 抽取为纯重构，回归测试兜底）。
- 若仅需临时关闭某类 V4.1 自有加载逻辑，可通过让 `compress_ratios` 全为 0 使 `IsV41UnfusedCompressorWeightName` 恒为 false（Engram 部分需改代码，无开关）。

### J. 风险备注（risk_notes）

1. **DSpark EP>1 构造路径无单测覆盖**：`DeepSeekV41WeightLoader` 构造函数需要 `Environment` + `Context`，仓库内现有 weight loader 测试（grep `WeightLoader(` 于 `*_test.cpp`）无构造先例，因此「EP>1 抛错」目前只由代码审查 + `KLLM_CHECK` 保证，未被测试锁定。
2. **Engram 行数与真实 checkpoint 的一致性只在运行期校验**：`expected_rows == 0 || expected_rows == host_weight_tensor.shape[0]` 依赖 `engram_num_embeddings` 被正确解析；若该键缺失（值为 0）校验会被短路，错误分片不会被发现。
3. **`engram.embed.weight_scale_inv` 的 dtype 决定 host 内存放大倍数**：若 checkpoint 以 E8M0（1 字节）存储，V4 的 `PreProcessModelWeights` 会在 host 侧原地转成 FP32（4 字节），对 `384M × 8` 的 scale 是约 3GB → 12GB 的额外 host 占用；本轮未在真机确认。
4. **EP>1 仍不可用于 V4.1 DSpark**：专家张量已按层分配（不再浪费显存），但每 rank 的专家**窗口**仍按主干专家数推导，EP>1 时会取到错误分片；构造函数 fail-fast 只是兜底，窗口改成按层推导是后续独立改造项。
5. **`dspark_num_experts_per_tok` 目前无消费者**：只解析与保留，实际 top-k 行为由 Step 4/5 的 gate/kernel 决定；若后续模块忘记消费该字段，会退回主干 topk 6 而静默出错。
6. **按层专家数只改变了「张量形状」，未改变「专家映射」**：EP=1 时 `expert_map` 是恒等映射，所以阶段自己的专家 id（主干 id 的子集）仍映射到自己、与 128 槽张量一致；这一点依赖 EP=1 这个前提，改为按层窗口前不可放开 EP。
7. **未对拍真实 checkpoint**：本轮未做权重加载后的数值对比（无 SGLang 对拍），加载正确性只到「名字映射 + 切分契约 + 单测」层面；`process.md` 已记录该缺口。
8. **Engram 表默认不上卡是一个运行期契约**：后续 Step 4/5 的 Engram module 必须与 `ENABLE_DSV41_ENGRAM_DEVICE_TABLE=1` 同时启用，否则模块取不到 `engram.embed.weight`；该约束目前只有 INFO 日志提示，没有硬校验（module 还没实现）。
9. **环境变量开关不可单测**：`enable_engram_device_table_` 在构造函数里读取，而构造需 `Environment` + `Context`（§J-1 同一夹具缺口），因此这条分支目前只能靠代码审查 + 真机日志确认。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [ ] [BLOCK] 交付边界止于 Step 1（配置解析）+ Step 2（权重加载），Engram / compressor 的 module 与 forward 属后续需求 — commit 事实如此，需确认与 TAPD 单预期一致。
- [x] [已确认 2026-09-18] 并行度边界：本轮**只支持 TP，不支持 EP**（DSpark 阶段专家数少于主干时 EP>1 直接 fail-fast，属交付边界而非待修 bug）— 已与用户确认；单据侧部署预期仍需人工核对。
- [ ] [?] TAPD story 1070131059138258114 的原始标题 / 描述 / 验收标准本会话未拉取，本文件以分支 commit `5cb89f11` + `deepseek_v41_flash_weight_sharding.md` 回溯成文 — 请人工核对，有出入以 TAPD 为准回写。
- [ ] [?] §J-3 的 scale dtype 放大问题是否需要在真机加载时提前确认（涉及 host 内存规划）。
- [ ] [AUTO?] `cross_subdomains` 为空、单子域 models — AI 默认按单子域处理。
- [ ] [AUTO?] complexity=XL（按影响面 ≥6 模块就高定档；单仓单人）— AI 默认 XL，需人扫一眼。
