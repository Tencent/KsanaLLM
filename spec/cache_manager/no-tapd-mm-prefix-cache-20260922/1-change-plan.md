---
spec_version: "1"
spec_type: change-plan
id: "no-tapd-mm-prefix-cache-20260922"
status: designing
subdomain: cache_manager
complexity: L
work_type: feature
---

### A. 问题分析与方案总述【必填】

- 问题分析：prefix 匹配读的是 `InferRequest::GetPrefillingTokens()`，和送进 `ModelInput::PrepareInputIds` 的 `forwarding_tokens` 是同一份 `std::vector<int>`。`EmbLookupLayer` 用这份 id 做 embedding 下标，查完之后 `LookupEmbedding` 才按 `input_refit_embedding.pos` 覆盖视觉向量。若把图像占位直接换成词表外的 `pad_value`，查表会越界，覆盖来不及发生。Qwen 插件在 `_scatter_embeds` 里仍用 `image_token_id` 对区间，替换必须发生在 scatter 之后、`_write_to_ksana_input` 之前。另外 `KsanaPlugin._preprocess` / `_preprocess_decoupled` 把前处理异常记日志后吞掉，请求仍会 `generate`，缺 hash 时拦不住入队。视觉与 prefix cache 的互斥只在 `ScheduleConfigParser::ParseScheduleConfig`：`is_visual` 且（prefix cache 或 batch shared 或 split fuse）会把 `is_visual` 置否并保留这些特性；随后若 `is_visual` 仍为真，再把 prefix cache 关掉。`enable_prefix_caching` 没有第二处因视觉被关掉（GDN 那段与视觉无关，不动）。
- 方案总体思路：cache 键和 embedding 下标分开处理。请求 token 序列带 `pad_value`，供现有 `PrefixCacheManager` 按原样匹配，不改它的树和 block 逻辑。`PrepareInputIds` 拷进 `input_ids_cpu` 时把 `>= vocab_size` 的 id 夹到 `vocab_size - 1`，不改 `forwarding_tokens`。视觉向量仍靠 refit 按位置覆盖。前处理只在 `enable_auto_prefix_cache=true` 时，对原始图像字节做 SHA-256 并替换图像区间；视频区间不改。缺 hash 抛专用异常并向上抛出，不调用 `generate`。解析器把 prefix cache 从「视觉则降成纯文本 / 再关掉 prefix」里拿掉；split fuse 与 batch shared 仍沿用现在的降纯文本。不新做图像树，因为匹配键已经在 token id 里，另建树会和 block 对齐各写一套。

### B. 代码定位【必填】

Phase A 与 Phase B 无互相依赖，可并行。Phase C 依赖 A 已放开开关，否则插件替换了 token 也进不了视觉+prefix 的运行配置。

Phase A — 解析器只放开 prefix cache

- `csrc/configure/schedule_config_parser.cpp` — `ParseScheduleConfig` 里视觉互斥拆开 — 函数：`Status ScheduleConfigParser::ParseScheduleConfig(...)`。`enable_batch_shared` 或 `split_fuse_token_num > 0` 时仍把 `is_visual` 置否并保留这两项。`enable_prefix_caching` 不再参与这个判断，后面的 `if (model_config.is_visual)` 也不再把它置 false。`is_visual && enable_prefix_caching && vocab_size >= 1000000` 时启动失败（`vocab_size == 0` 的测试夹具不触发）。GDN 关闭 prefix cache 的分支不动。
- `csrc/configure/schedule_config_parser_test.cpp` — 现有 `VisualModelServesTextOnlyWhenPrefixCachingRequested` 的 yaml 同时开了 split fuse（`CreateTempYamlConfig(true, 256)`），该用例仍应 `is_visual=false`。另加 prefix-only 用例 — 函数：新 `TEST_F`，`split_fuse_token_num=0`、batch shared 关、`enable_auto_prefix_cache=true`、`is_visual=true`，解析后两者都为真。再加 split-fuse-only、batch-shared-only：不能同时 `is_visual=true` 且该项仍开启。

Phase B — 入 waiting 前替换，且 embedding 不下标越界

- `python/ksana_llm/arg_utils.py` — 从 yaml 读开关 — `EngineArgs` 增加字段，读 `setting.batch_scheduler.enable_auto_prefix_cache`，缺省 false。
- `python/ksana_llm/ksana_engine.py` — 把开关传给插件 — `_prepare` 里 `plugin_kwargs["enable_mm_prefix_cache"]`，约在现有 `plugin_kwargs` 构造处（`preprocess` 调用之前）。
- `python/ksana_plugin/mm_prefix_cache.py` — 新建共享函数，三个 Qwen 插件共用，避免各写一套哈希。`content_hash_from_bytes(data: bytes) -> int`：SHA-256 前 8 字节、大端无符号。`pad_value(content_hash: int) -> int`：`1_000_000 + (content_hash % (1 << 30))`。`replace_image_spans(input_tokens, spans, hashes)`：`spans` 为图像占位的闭区间，与 `hashes` 等长；某一张没有 hash 则抛 `MmPrefixCacheError`。文本和视频区间不写。
- `python/ksana_plugin/qwen3_vl/ksana_plugin.py` — 图像原始字节在 `_prepare_inputs` 里、`_fetch_image_cv` / `fetch_image` 之前取：本地文件读文件字节，`data:image` 解出字节，HTTP 用下载 body。哈希放进 `context`。`preprocess_after_encode` 在 `_scatter_embeds` 之后、`_write_to_ksana_input` 之前，仅当 `enable_mm_prefix_cache` 为真时替换 `image_token_id` 区间。`qwen2_vl/ksana_plugin.py`、`qwen3_5_vl/ksana_plugin.py` 同样接在各自写出 `ksana_python_input.input_tokens` 之前。视频 token 不替换。
- `python/ksana_llm/ksana_plugin.py` — 缺 hash 必须失败到请求入口 — `_preprocess`、`_preprocess_before_encode`、`_preprocess_decoupled` 里对 `MmPrefixCacheError` 记录后重新抛出。其它异常仍保持现在的记日志后返回。`encode_input is None` 的旧失败路径不改。
- `csrc/models/base/model_input.cpp` — 只夹查表用的 id — `ModelInput::PrepareInputIds` 在 `input_ids_cpu.insert` 处改为逐个拷贝：`vocab_size > 0` 且 `id >= vocab_size` 时写入 `vocab_size - 1`。`vocab_size` 取 `Singleton<Environment>::GetInstance()->GetBaseModelConfig()->vocab_size`。不修改 `forwarding_tokens`。

Phase C — 明确不改

- `csrc/cache_manager/prefix_cache_manager.h` / `.cpp` — 不改。`GetRequestPrefixBlockNumber` 继续吃 `GetPrefillingTokens()`。
- 不实现 V4.1 ViT，不改 `python/ksana_plugin/internvl_chat`、`internlmxcomposer2`、`qwen_vl`、`arc_hunyuan_video`。见 §G。

### C. 调用链影响【必填】

- `ScheduleConfigParser::ParseScheduleConfig` — 调用方：进程启动配置解析；测试 `schedule_config_parser_test.cpp` 的 `VisualModelServesTextOnlyWhenPrefixCachingRequested`、`BatchSharedInterceptsFlexibleCache`。后者是纯文本模型，行为不变。
- `KsanaPlugin.preprocess` / `preprocess_after_encode` — 调用方：`ksana_engine.py` 在 `self._serving.generate` 之前调用 `self._ksana_plugin.preprocess`。异常抛出后不得再 `generate`，请求不进 waiting。
- `InferRequest::GetPrefillingTokens` — 调用方：`continuous_batching.cpp` 约 815 行、`continuous_batching_backend.cpp` 约 594 行、`global_cache_query_hook.cpp` 约 128 行、`model_perf_backend.cpp` 约 629 行。它们读到的应已是替换后的 id，这些调用点本身不改。
- `ModelInput::PrepareInputIds` — 调用方：模型输入组 batch。夹紧只影响 `input_ids` 张量，不影响 prefix 匹配已经用过的 token 向量。
- `CommonModel::LookupEmbedding` → `EmbLookupLayer::Forward` — 不改函数签名。它消费夹紧后的 `input_ids`，随后 `input_refit_layer_->Forward` 按位置覆盖视觉 embedding。

### D. 数据兼容【真实无变更时整节删除】

- 不迁移已有 KV block。旧序列若含 `image_token_id`，与新的 `pad_value` 序列对不上，不会误命中。这是预期：视觉模型以前被降成纯文本，不存在「同一图像占位已按 pad 入库」的旧数据。

### E. 测试要点【必填】

- T01 单元：`schedule_config_parser_test` 新用例，视觉模型、只开 `enable_auto_prefix_cache`、split fuse 为 0、batch shared 关。通过条件：解析后 `is_visual=true` 且 `enable_prefix_caching=true`。
- T02 单元：同文件，视觉模型只开 split fuse，或只开 batch shared，prefix cache 关。通过条件：不能同时 `is_visual=true` 且该项仍开启（保持现在的降纯文本）。既有 `VisualModelServesTextOnlyWhenPrefixCachingRequested`（prefix 与 split fuse 同时开）仍通过。
- T03 单元：`mm_prefix_cache` 纯函数。两个不同 hash、两段占位。通过条件：两段各自全是对应的 `pad_value`，两值不同，段外 token 不变，值均 `< 2^31` 且 `>= 1_000_000`。
- T04 单元：`enable_mm_prefix_cache=false` 时三个 Qwen 插件的写出路径不调用替换。通过条件：`input_tokens` 仍是 `image_token_id` 重复段。可用直接调用替换函数的包装测试：标志为假时函数不被调用，token 列表与输入相同。
- T05 单元：`replace_image_spans` 在 hash 缺失时抛 `MmPrefixCacheError`；`KsanaPlugin` 对该类型重新抛出。通过条件：异常离开 `preprocess`，调用方可以不执行 `generate`。
- T06 人工：Qwen，同一文本、同一张图、prefix cache 开，连续两次请求。通过条件：第二次 prefix 命中 token 数覆盖该图像占位段（允许按 block 向下对齐）。
- T07 人工：Qwen，同一文本、两张不同图。通过条件：第二次命中长度停在图像段之前，不把第一张图的 KV 当成第二张图。
- 补充单元：`PrepareInputIds` 或同等可测拷贝。`forwarding_tokens` 含 `>= vocab_size` 的 id。通过条件：`input_ids_cpu` 中这些 id 变为 `vocab_size - 1`，原 `forwarding_tokens` 不变。`vocab_size == 0` 时不夹。

### F. 灰度回滚【真实无变更时整节删除】

- 回退：yaml 关闭 `setting.batch_scheduler.enable_auto_prefix_cache`。插件不做替换；prefix cache 不启用。不新增开关。
- 只开 prefix、不开 split fuse / batch shared 时，视觉服务保持 `is_visual=true`。若同时开了 split fuse 或 batch shared，仍按现网降成纯文本，本阶段不改变这条。

### G. 风险待办【必填，可为空】

- `internvl_chat`、`internlmxcomposer2`、旧 `qwen_vl`、`arc_hunyuan_video` 本阶段不接替换。解析器放开后，这些模型若打开 prefix cache，不同图仍是同一个 `image_token_id`，会错共享 KV。验收只跑已接线的 Qwen。接其它视觉插件前不要对它们开 prefix cache。
- 绕过插件的请求（无 `messages` / `prompt`，直接带 `input_tokens`）不会替换。`KsanaPlugin._needs_plugin_preprocess` 对这类请求返回假。这种入口开 prefix cache 同样会错共享。
- 哈希对象必须是 resize / ViT 之前的原始字节。哈希 resize 后的 ndarray 会随 `max_pixels` 变化，同一张图会 miss。
- `pad_value` 碰撞空间是 `2^30`。两张图若模 `2^30` 相同，会错共享 KV。本阶段接受这个截断，不把完整 32 字节放进 token id（`vector<int>` 放不下，且 embedding 路径只认一个 int）。
- 同时打开 split fuse 与 prefix cache 的视觉部署仍会被降成纯文本，图像前处理不会跑。这不是 prefix 接线失败。

### Env 执行环境提示【必填，本项目新增】

- 本次改动能否在编码环境内做语法/类型级自检？能。解析器改动用 `dpv3_mn_test` 里的 `schedule_config_parser_test`；Python 哈希与替换用无 GPU 的单元测试。
- 是否涉及需要容器内才能验证的行为？T06/T07 需要已加载 Qwen VL 插件的服务和 GPU。解析器与纯函数测试不需要。
- 建议的验证范围（增量单测目标）：`schedule_config_parser_test`（T01/T02）、`python` 下 `mm_prefix_cache` 与插件替换测试（T03/T04/T05）、`PrepareInputIds` 夹紧用例。
- 是否预判需要集成测试：是，T06/T07。自动化程度：需人工触发 Qwen 服务并对照 prefix 命中 token 数。
