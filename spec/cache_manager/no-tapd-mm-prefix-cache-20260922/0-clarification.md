---
spec_version: "1"
spec_type: change
id: "no-tapd-mm-prefix-cache-20260922"
status: draft
subdomain: cache_manager
cross_subdomains: [scheduler]
complexity: L
work_type: feature
---

> 需求来源：会话口述，无 TAPD。按「跨 cache_manager + scheduler、放开视觉模型与 prefix cache 的互斥并新增入队前 token 改写」定为 **L**。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）

次要动机：多轮相同图像不必重算已缓存的 LLM KV。主类型仍是 feature。

### B. 目标（goal）

问题 1：视觉请求里同一张图的占位 token 都是同一个 `image_token_id`。prefix cache 只按 token id 序列匹配，不同图片会被当成同一段前缀。

问题 2：现有解析把视觉模型和 prefix cache 做成互斥。请求 `enable_auto_prefix_cache` 时会把 `is_visual` 置否，视觉模型又会把 `enable_prefix_caching` 关掉，视觉请求实际上进不了 prefix cache。

**在进入 waiting、构建请求之前，由前处理为每张图计算 content hash，并把该图的全部占位 token 换成同一个词表外 `pad_value`。文本 token 不动。之后沿用现有 prefix cache：相同文本前缀加相同图像 content hash 时，第二次请求命中已有 LLM KV。视觉模型可以打开 prefix cache。DeepSeek V4.1 Flash 走同一入口，但本轮不实现它的 ViT，验收用已有 ViT 的 Qwen。**

### C. 非目标（non_goals）

- 不实现 DeepSeek V4.1 Flash 的 ViT，也不做视觉 embedding 缓存
- 不在本轮用 V4.1 Flash 做端到端验收
- 不新增 yaml 开关；回退只用现有 `enable_auto_prefix_cache`
- 不改 prefix cache 的 block 对齐、淘汰和块分配
- 不把「缺 content hash」做成降级：不得带着未替换的 `image_token_id` 去匹配
- 不放开 split fuse、intra-batch prefix cache 与视觉模型的既有互斥；只放开 prefix cache
- 视频、音频占位本次不改（见 §K）

### D. 影响面（impact_surface）

- 入队前的 VL 前处理：`python/ksana_plugin/qwen3_vl/ksana_plugin.py`、`python/ksana_plugin/qwen2_vl/ksana_plugin.py`、`python/ksana_plugin/qwen3_5_vl/ksana_plugin.py`（Qwen 在进 waiting 前做 ViT 并写出 `input_tokens`；content hash 与 `pad_value` 替换加在这一步）
- 视觉与 prefix cache 的互斥：`csrc/configure/schedule_config_parser.cpp`、`csrc/configure/schedule_config_parser_test.cpp`
- 匹配消费方（本轮预期只消费改写后的 token id，不新做一棵图像树）：`csrc/cache_manager/prefix_cache_manager.h`
- 模型启动时可读的图像占位 id：各 VL 插件使用的 `image_token_id`（V4.1 配置里已有该字段，本轮不接 ViT）
- 开关：`setting.batch_scheduler.enable_auto_prefix_cache`

### E. 行为不变量（invariants）

- `enable_auto_prefix_cache=false` 时，前处理不把图像占位换成 `pad_value`，送入匹配的 token 序列与改动前一致。
- `enable_auto_prefix_cache=true` 时，同一张图的全部占位 token 变成同一个词表外整数；文本 token 的 id 不变；content hash 不同的图，这个整数不同。
- 多图请求按图像顺序各自替换，一张图的 `pad_value` 不写入另一张图的区间。每张图的 token 数在构建请求时按该图计算，不填到模型最大 token 数。`image_token_id` 来自模型启动时的配置。
- 相同文本前缀且相同图像 content hash 的第二次请求，prefix cache 命中区间覆盖该图像占位段（命中长度仍遵守现有 block 对齐）。
- 相同文本前缀但图像 content hash 不同时，不得把另一张图的 KV 当成这一张图命中。
- 纯文本请求的 token 序列与 prefix 匹配行为与改动前一致。
- 视觉模型打开 `enable_auto_prefix_cache` 后，解析结果里 `is_visual` 仍为真且 `enable_prefix_caching` 仍为真。解析器不再因 prefix cache 把 `is_visual` 置否，也不再因 `is_visual` 把 prefix cache 关掉。
- 前处理没有产出某张图的 content hash 时，该请求失败并报错，不得进入 prefix 匹配。
- `pad_value` 必须落在有符号 32 位整数范围内。prefix cache 的 token 序列类型是 `std::vector<int>`。

### F. 功能分支（functional_branches）

- 开关关闭：不计算用于替换的 `pad_value`，不改 token，视觉请求与现在一样不走这套 cache 身份。
- 开关打开、单图：前处理产出 content hash，占位段全部换成同一个 `pad_value`，再入 waiting。
- 开关打开、多图：每张图独立 content hash 与 `pad_value`，只替换自己的 token 段。
- 相同前缀 + 相同 hash：第二次命中已有 LLM KV，命中长度按 block 对齐。
- 相同前缀 + 不同 hash：图像段不互相命中。
- 前处理未产出 content hash：请求失败并报错。这不是可配置降级。
- 纯文本：不进入图像替换。
- 视觉 + prefix cache：两者同时保持开启。split fuse、intra-batch prefix cache 与视觉的互斥仍按现网。
- 验收模型：Qwen（已有 ViT）。V4.1 Flash 本轮只保留同一入口，不做端到端。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 解析视觉模型配置且 `enable_auto_prefix_cache=true`
  expect: 解析后 `is_visual=true` 且 `enable_prefix_caching=true`
  covers: functional_branch「视觉 + prefix cache」
  check_type: unit
  check_id: schedule_config_parser_test
- id: T02
  scenario: 解析视觉模型配置且只打开 split fuse 或 intra-batch prefix cache，不打开 prefix cache
  expect: 这两项与视觉的互斥仍在，不会因为本需求被一并放开
  covers: functional_branch「视觉 + prefix cache」
  check_type: unit
  check_id: schedule_config_parser_test
- id: T03
  scenario: 开关打开，一个请求两张图，content hash 不同，每张图各有一段占位 token
  expect: 两段分别被写成两个不同的词表外 `pad_value`，段外文本 token 不变
  covers: functional_branch「开关打开、多图」
  check_type: unit
- id: T04
  scenario: 开关关闭，请求含图像占位
  expect: `input_tokens` 仍是原来的 `image_token_id` 重复段
  covers: functional_branch「开关关闭」
  check_type: unit
- id: T05
  scenario: 开关打开，前处理没有产出某张图的 content hash
  expect: 请求失败并报错，该请求不进入 prefix 匹配
  covers: functional_branch「前处理未产出 content hash」
  check_type: unit
- id: T06
  scenario: Qwen，同一文本前缀、同一张图，连续两次请求，prefix cache 打开
  expect: 第二次命中覆盖该图像占位段的 LLM KV（长度按 block 对齐）
  covers: functional_branch「相同前缀 + 相同 hash」
  check_type: manual
- id: T07
  scenario: Qwen，同一文本前缀、两张不同图，prefix cache 打开
  expect: 第二次不把第一张图的 KV 当成第二张图命中
  covers: functional_branch「相同前缀 + 不同 hash」
  check_type: manual

### H. 资源/硬件约束（resource_constraints）

`pad_value` 必须落在有符号 32 位整数内，因为 `PrefixCacheManager` 用 `std::vector<int>` 保存 token id。本轮不增加视觉 embedding 的显存占用。

### I. 回退方案（rollback）

关闭 `setting.batch_scheduler.enable_auto_prefix_cache`。关闭后前处理不做 `pad_value` 替换，prefix cache 不启用，行为与现在关闭该开关一致。不新增开关。

### J. 风险备注（risk_notes）

- `schedule_config_parser.cpp` 把 prefix cache、intra-batch prefix cache、split fuse 放在同一个 `is_visual` 判断里。只放开 prefix cache 时必须拆开条件，避免顺手放开另外两项。
- content hash 的碰撞会让两张不同图得到同一个 `pad_value`，从而错误共享 KV。哈希空间要在 design 里定死，不能只用过短的截断。
- V4.1 Flash 本轮没有 ViT，Qwen 上通过不能说明 V4.1 的图像 token 展开已经可用。同一入口留下之后，V4.1 仍要单独接前处理才能端到端命中。
- 替换发生在入 waiting 之前。若有路径绕过 VL 前处理把原始 `image_token_id` 送进调度，打开 prefix cache 后会回到「不同图共享 KV」。design 需要确认请求只有这一条入口。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [x] [AUTO?] `pad_value` 采用 SGLang 的算法：`1_000_000 + (content_hash % 2^30)`，且启动时要求词表大小小于 `1_000_000`。未反对则 design 按此实现。 → 按此实现；`vocab_size == 0` 的测试夹具不触发启动检查（由 change-plan 锁定）
- [x] [AUTO?] 视频、音频占位本次不改，只处理图像。 → 只替换 `image_token_id` 区间，视频区间不动（由 change-plan 锁定）
- [x] [AUTO?] content hash 对前处理已经拿到的原始图像字节做稳定哈希（建议 SHA-256，取前 8 字节转成整数），不哈希 ViT 输出。 → SHA-256 前 8 字节、大端；取 resize / ViT 之前的原始字节（由 change-plan 锁定）
