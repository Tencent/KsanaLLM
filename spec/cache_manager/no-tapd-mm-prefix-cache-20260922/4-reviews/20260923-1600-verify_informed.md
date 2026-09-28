# no-tapd-mm-prefix-cache-20260922 — Review 报告

> Source: 会话口述  |  Subdomain: cache_manager  |  Complexity: L
> Date: 2026-09-23 16:00

当前 `meta.yaml.status` 仍是 `blocked`，不是 `verifying`。本次不把状态改成 `reviewing`。

## 0. Summary Card【必读】
- review_mode: verify_informed
- model: opus
- 基于 3-verify-report.md revision 1（compile=fail, unit=skipped_due_to_compile_fail, integration=not_run）
- Findings：P0=3 / P1=2 / P2=4
- Spec 偏离：minor=3 / major=2

一句话结论：解析器已经放开视觉和 prefix cache 的互斥，Qwen 插件也会在入队前把图像占位换成 pad。缺 hash 时会失败，开关关闭时不改写 token。问题出在命中之后：refit 和 mrope 仍按全序列绝对位置写入，没有扣掉已命中长度；视频占位没有改写，不同视频会共享 KV；wheel 安装后 `mm_prefix_cache.py` 的加载路径是错的。E2E 只证明了命中长度，没有证明命中之后的输出。

## A. 总览
- Scope：产品与单测 12 文件，约 +446 / −44 行（已修改 10 文件 +244/−44；新增 `mm_prefix_cache.py` 130 行、`test_mm_prefix_cache.py` 72 行）。`scripts/e2e/mm_prefix_cache/` 约 767 行，不算产品 diff。
- 覆盖维度：命中后 refit/mrope、视频占位、wheel 导入路径、未接线视觉模型、采样器下标、§D 约束、L1/L2/L3。

主链路：`arg_utils.py` 读出 `enable_auto_prefix_cache`，`ksana_engine.py` 把它放进 `plugin_kwargs`。插件对原始字节算 hash，在 scatter 之后替换图像占位。`PrepareInputIds` 只夹 embedding 用的副本。

## B. P0 必改项

### P0-1 prefix 命中后，视觉 refit 和 mrope 仍按全序列绝对下标写入

- `csrc/models/base/model_input.cpp:667-673` — `input_refit_pos_offset = input_refit_pos[idx] + pos_offset`。`pos` 是插件写入的全序列绝对下标，`pos_offset` 按已经扣过 skip 的 `GetInputIdsLength()` 累加（`csrc/runtime/forward_request.h:204-216`），没有再减本请求的 skip。
- `csrc/layers/nvidia/input_refit_layer.cpp:37-41` — 越界时静默跳过，不写日志。
- `csrc/models/base/model_input.cpp:720-745` — `kv_cached_token_num > 0` 时 mrope 走续传，尾段里的图像 token 拿不到 3D 网格位置。
- 这条路径是 `csrc/configure/schedule_config_parser.cpp:602-607` 放开互斥之后才会走到。
- 证据：命中停在图像之前时，尾段行数小于图像绝对起点，refit 被跳过，新图只剩夹紧后的 `vocab_size-1` embedding。E2E 的 C03 尾段是 196−176=20，图像起点在 180，正好落在这个区间。`NOTES.md` 已说明生成句不能当颜色证据，E2E 只查了命中长度。这是代码推导，还没有运行时日志。
- 建议：按 `GetSkipTokenNum()` 裁剪并平移 refit 与 mrope。先打日志用 C03 复现，再补「大图加长尾段、开关开和关的 greedy 输出一致」。

### P0-2 视频占位不改写，不同视频会共享 KV

- `python/ksana_plugin/mm_prefix_cache.py:83-88` 只收 `image_token_id` 区间。视频区间原样留下。`test_mm_prefix_cache.py` 还断言视频不改写。
- 证据：文本前缀相同、视频分辨率和帧数相同时，视频段都是同一串 `video_token_id`，prefix cache 会命中。发生在已接线的 Qwen2/3/3.5-VL 上。
- 建议：视频也按原始字节替换，或者开关打开且请求带视频时直接失败、不参与匹配。需要人确认选哪一种。

### P0-3 wheel 安装后加载不到 `mm_prefix_cache.py`

- `python/ksana_llm/ksana_plugin.py:23-32` 按源码树拼 `../ksana_plugin/mm_prefix_cache.py`，模块导入时就执行。
- `setup.py:436-442` 把 `python/ksana_plugin` 复制到 `ksana_llm/ksana_plugin/`。拼出来的路径在 site-packages 下不存在。`python/ksana_llm/__init__.py:100` 会 `from .ksana_plugin import PluginConfig`，`import ksana_llm` 会失败，纯文本也起不来。
- E2E 用 `PYTHONPATH` 跑源码树，所以没暴露。
- 建议：同时兼容 wheel 布局和源码布局，装完 wheel 后跑一次 `import ksana_llm`。

## C. P1 应改项

### P1-1 未接线视觉模型放开 prefix cache 后，会从降纯文本变成错误共享 KV

- `csrc/configure/schedule_config_parser.cpp:602-607` 对所有 `is_visual` 放开。旧 qwen_vl、InternVL、arc_hunyuan 插件没有调用替换。改动前这些模型开 prefix cache 会被降成纯文本。
- 计划里写过「验收只跑 Qwen」，但没有代码防护。绕过插件、直接带 `input_tokens` 的入口同类。
- 建议：按 model_type 白名单放开，或者插件未声明支持时启动失败。

### P1-2 采样器把请求 token 当 logits 下标，pad 会越界

- `csrc/samplers/sampler.cpp:595-597` 用 `input_tokens[index + 1]` 做列偏移。图像前一位的下一个 id 是 pad 时，会按约 1e9 的列去读 logits。
- `csrc/samplers/sampler.cpp:270` 的 `norepeat_ngrams_[repeat_ids[i]]` 数组长度是 `vocab_size`。用户显式开 `no_repeat_ngram` 时，pad 下标会写越界。
- 建议：这两个入口跳过 `>= vocab_size` 的 id，或开关打开时拒绝多模态请求带这两类参数。

## D. P2 建议项

- `python/ksana_plugin/qwen2_vl/ksana_plugin.py:164-172`（qwen3_vl、qwen3_5_vl 同样）— 未配置的 `min/max_pixels` 不再传 `None`。修的是本地文件缩放，不在 change-plan 条目里。
- `python/ksana_plugin/mm_prefix_cache.py:59-64` — `urlopen` 没有超时。正常路径会先落本地文件。
- `python/ksana_llm/arg_utils.py` 读的是 yaml 原值。C++ 因 GDN 或 split fuse 关掉 prefix cache 时，插件仍会替换。
- 单测停在纯函数：T04 没走插件开关，T05 没走到重新抛出，`ClampEmbeddingTokenIdTest` 没断言 `forwarding_tokens`，词表 ≥ 1e6 拒绝启动没有用例。

## E. 需求完整度
- `1-change-plan.md` §B 改动点：计划内路径都已实现。`model_input.h` 的内联夹紧、smart_resize、refit/mrope、采样器不在原 §B。
- `0-clarification.md` §E/§F：开关关闭不改写、缺 hash 失败、pad 范围、多图分段、命中长度，代码和 E2E 对得上。命中之后的 embedding 正确性不成立（P0-1）。视频「不改写」没有配套的安全语义（P0-2）。
- `0-context-snapshot.md` §D 约束清单：
  1. 开关关闭不改写图像 token：遵守。
  2. 缺 hash 必须失败：已接线的图像路径遵守。视频和未接线模型不遵守。
  3. 纯文本 token 与匹配不变：逻辑遵守。wheel 导入失败，部署上不遵守。
  4. pad 落在有符号 32 位内：遵守。
  5. 不新增 yaml 开关：遵守。
  6. 只夹 `input_ids_cpu`，不改 `forwarding_tokens`：遵守。
  7. `MmPrefixCacheError` 从 preprocess 抛出、不进入 generate：代码路径遵守，单测没覆盖到抛出点。
  8. 不改 `PrefixCacheManager`，split fuse / batch shared 仍降纯文本：遵守。对应 gtest 写了，没跑。

## SC. Spec Check Report

```markdown
## Spec Check Report
- spec: 0-clarification.md ; 1-change-plan.md
- spec_type: change
- level_run: L1+L2+L3
- result: FAIL
- summary: 结构齐全，命中后的 refit/mrope 和视频共享 KV 与不变量不一致；官方集成测试未跑。

### Errors
- [R-COR-01] 命中路径上 refit/mrope 仍用全序列绝对位置，新图 embedding 会丢或写错。
  evidence: csrc/models/base/model_input.cpp:667-673, 720-745
- [R-COR-02] 视频占位不改写，视觉与 prefix cache 同开后不同视频共享 KV。
  evidence: python/ksana_plugin/mm_prefix_cache.py:83-88
- [R-PKG-01] wheel 布局下 mm_prefix_cache.py 路径不存在，import ksana_llm 失败。
  evidence: python/ksana_llm/ksana_plugin.py:23-32 ; setup.py:436-442
- [R-TEST-01] 官方 compile=fail（Mooncake CMakeCache 串目录，so 缺符号）。
  evidence: 3-verify-report.md
- [R-TEST-03] integration=not_run，而 change-plan 预判了 T06/T07 集成测试。报告外 E2E 不能替代官方结论。
  evidence: 3-verify-report.md §C ; runs/20260923_151902

### Warnings
- [R-DIFF-01] model_input.h 未在 plan §B 声明；三个 Qwen 插件里的 smart_resize 超出原条目。
- [R-TEST-01] T01/T02/夹紧 gtest 已写未跑；T04/T05 只覆盖纯函数。
- [R-TEST-02] T06/T07 为人工项。报告外 E2E 只证明命中长度。

### Passed
- [R-STRUCT-01] clarification 的 feature 必填节齐全。
- [R-PLAN-01] change-plan 必填节齐全。
- [R-DIFF-02] PrefixCacheManager 与未接线插件不在 diff 中，符合「本轮不改这些文件」。
- [R-CON-01] 开关关闭不改写、pad 范围、不新增 yaml 开关、只夹 input_ids_cpu，代码层成立。
```

## SR. Spec Reconciliation

### SR-1 [minor] 1-change-plan.md §B：夹紧写在头文件
- **偏离描述**：plan 只写了 `model_input.cpp`，实现把 `ClampEmbeddingTokenId` 放在 `model_input.h`。
- **判定理由**：内联函数放头文件是实现取舍，不是行为写错。
- **建议**：`ai-review --reconcile` 时在 §B 补上 `model_input.h`。

### SR-2 [minor] 三个 Qwen 插件的 smart_resize
- **偏离描述**：未传 `min/max_pixels` 时不再把 `None` 送进 `smart_resize`。plan 没有这条。
- **判定理由**：修的是本地文件缩放比较失败，逻辑合理，但不属于本需求原条目。
- **建议**：补进 plan，或拆成独立提交。

### SR-3 [major] 1-change-plan.md §A/§C：refit 在命中后仍按绝对位置覆盖
- **偏离描述**：spec 假设 embedding 下标是唯一需要处理的消费方，refit 在 prefix 命中后仍然对齐。
- **判定理由**：实现按 spec 做了夹紧和替换，但 spec 漏了 skip 之后的坐标系。这是规格没覆盖到的真实缺陷，代码也要改，不能只改文档。
- **建议**：先修 P0-1，再 `--redo` 补 plan 的调用链和「开关开/关输出一致」测试点。

### SR-4 [major] 0-clarification.md §C/§K：视频本次不改
- **偏离描述**：只写了视频不改写，没写 prefix cache 打开时视频请求能不能参与匹配。
- **判定理由**：按字面不改写会错误共享 KV。需要人选定「也改写」或「带视频就拒绝」。
- **建议**：确认语义后走 `ai-clarify --redo` 或 `--reconcile` 补不变量，再改代码。

### SR-5 [minor] CASES.md 与 front matter 状态
- **偏离描述**：CASES 写词表拒绝启动「走单测」，实际没有这条用例。clarification/plan 的 front matter 仍是 draft/designing。
- **判定理由**：文档过时，不影响运行。
- **建议**：`--reconcile` 改措辞并补单测，或删掉「走单测」。

## 待修复清单
- [ ] FIX-1 [P0] `model_input.cpp:667` refit/mrope 按 skip 裁剪 — 状态: open
- [ ] FIX-2 [P0] `mm_prefix_cache.py:83` 视频占位不得错误共享 KV — 状态: open
- [ ] FIX-3 [P0] `ksana_plugin.py:23` wheel 与源码都能加载 — 状态: open
- [ ] FIX-4 [P1] `schedule_config_parser.cpp:602` 未接线视觉模型不要静默共享 KV — 状态: open
- [ ] FIX-5 [P1] `sampler.cpp:595` pad 不得作为 logits 下标 — 状态: open
- [ ] FIX-6 [P2] smart_resize、urlopen 超时、开关读最终配置、单测补路径 — 状态: open
- [ ] FIX-7 [P1] `dpv3_mn_test` 干净重编后重跑 ai-verify — 状态: open
