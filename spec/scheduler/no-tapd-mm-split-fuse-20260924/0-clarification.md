---
spec_version: "1"
spec_type: change
id: "no-tapd-mm-split-fuse-20260924"
status: draft
subdomain: scheduler
cross_subdomains: [models]
complexity: L
work_type: feature
---

> 需求来源：会话口述，无 TAPD。视觉模型今天开 split fuse 会被降成纯文本。按「调度切块 + 模型侧 refit embedding」定为 **L**。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）

次要动机：切开的块上 embedding 位置必须对，避免 prefix cache 那次评审里绝对下标写错位。主类型仍是 feature。

### B. 目标（goal）

问题 1：视觉 checkpoint 打开 `split_fuse_token_num > 0` 时，解析把 `is_visual` 置否，多模态请求进不了 split fuse。

问题 2：插件给出的 refit 位置是整段请求上的绝对下标。块被切开、或 prefix cache 命中掉了前缀之后，若仍按绝对下标写入，embedding 会落到当前 forward 之外或错位。

**Qwen 与 DeepSeek-V4.1 走同一套切分：在文本组 batch 时，按当前这块实际计算的 token 裁多模态 embedding，写入位置用这块里的下标。不按图像、视频、音频区分 embedding 种类。split fuse 与 prefix cache 可以同时开。没被切开时位置保持不动。验收用 Qwen，同时看最后一次 prefill 的 logits 和贪心文本。**

### C. 非目标（non_goals）

- 不放开 intra-batch prefix cache（batch shared）与视觉的互斥
- 不新增 yaml 开关
- 不要求一张图或一段视频必须落在同一块里
- 不在本轮用 DeepSeek-V4.1 做服务验收；它只要求走同一套切分代码
- 不改 prefix cache 的 token 改写规则；命中长度仍按现有 block 对齐
- logits 不要求与关 split fuse 逐位相同

### D. 影响面（impact_surface）

- 视觉与 split fuse 的互斥：`csrc/configure/schedule_config_parser.cpp`
- 当前块上的 refit 裁剪：组 batch / 准备模型输入的文本路径（prefix 命中后已有按 skip 裁尾段的逻辑，split fuse 的下一段要按这一段的 token 范围同样裁）
- 插件仍输出整段绝对位置：`python/ksana_plugin/` 里已接线的 Qwen 与 `deepseek_v41`。切分发生在文本阶段，不在插件里按块重写
- 开关：现有 `setting.batch_scheduler.split_fuse_token_num`、`setting.batch_scheduler.enable_auto_prefix_cache`

### E. 行为不变量（invariants）

- `split_fuse_token_num = 0` 时，多模态请求的 token、embedding 和生成文本与改动前一致。
- `split_fuse_token_num > 0` 且视觉模型会改写或回填多模态 embedding 时，解析后 `is_visual` 仍为真，split fuse 仍开启。`enable_batch_shared` 仍把视觉降成纯文本。
- 请求长度没有超过切块上限、实际没有切开时，embedding 的写入位置与不切块相同。
- 实际切开时，每一段只保留与这段 token 相交的 embedding。整段都在这段之前或之后的 span 不写入这段。相交的 span 只保留这段里的那一截，写入下标是这段内的下标，不是整段请求的绝对下标，也不是去掉 prefix cache 之后剩余整段的下标。
- 文本阶段不按模态拆开处理：图像、视频以及同一次 refit 里的其它 embedding 用同一套裁剪。
- 同一条 Qwen 请求，split fuse 关为金标。打开后贪心文本与金标一致。最后一次 prefill 的 logits 允许误差；先比这次输出，对不上再按 token 下钻。
- prefix cache 与 split fuse 同时打开，并且剩余部分真的被切开时，下一段的 embedding 写入和计算仍满足上面的位置规则，贪心文本仍与金标一致。
- 纯文本请求在 split fuse 开或关时的切块行为与改动前一致。

### F. 功能分支（functional_branches）

- split fuse 关闭：不裁切，视觉请求与现在不切块时一样。
- split fuse 打开、长度未超过一块：不切开，embedding 位置与关闭时一致。
- split fuse 打开、切在纯文本上，多模态 span 完整落在某一块：那一块带上整段 span，其它块不写它。
- split fuse 打开、切在多模态 span 中间：前一块只写前半，后一块只写后半，两边的下标都是各自块内的。
- 多段多模态（两张图或图加视频）：每段各自按与当前块的交集裁，不把另一段的 embedding 写进这一块。
- prefix cache 命中后再切剩余：下一段按剩余里这一块的 token 定位，不用绝对下标。
- prefix cache 与 split fuse 都开，但剩余没有被切开：只按命中 skip 裁，不再多切一刀。
- batch shared 打开：视觉仍降成纯文本，本需求不改变这条。
- 纯文本：切块与改动前一致，没有多模态 embedding 可裁。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 视觉模型、`split_fuse_token_num > 0`、prefix cache 可同时为真、batch shared 关
  expect: 解析后 `is_visual=true` 且 split fuse 仍大于 0
  covers: functional_branch「split fuse 打开」
  check_type: unit
  check_id: schedule_config_parser_test
- id: T02
  scenario: 视觉模型只开 batch shared，split fuse 为 0
  expect: 仍降成纯文本，batch shared 保持
  covers: functional_branch「batch shared 打开」
  check_type: unit
  check_id: schedule_config_parser_test
- id: T03
  scenario: 一段 embedding 的绝对区间与当前块不相交、刚好卡在块首、或从块中间切开
  expect: 不相交则丢弃；相交则只保留块内那一截，写入下标从块内起点算
  covers: functional_branch「切在多模态 span 中间」
  check_type: unit
- id: T04
  scenario: Qwen，同一请求，split fuse 关 vs 开，长度不足以切开
  expect: 贪心文本一致；最后一次 prefill logits 先对比，允许误差
  covers: functional_branch「长度未超过一块」
  check_type: manual
- id: T05
  scenario: Qwen，单图，切块边界落在图像 span 中间
  expect: 两段都正常返回；贪心文本与关 split fuse 一致；最后一次 prefill logits 先对比
  covers: functional_branch「切在多模态 span 中间」
  check_type: manual
- id: T06
  scenario: Qwen，两张图或图加视频，边界只切开其中一段
  expect: 被切开的那段前后块各带自己的半段；另一段只出现在它所在的块；文本与关 split fuse 一致
  covers: functional_branch「多段多模态」
  check_type: manual
- id: T07
  scenario: Qwen，prefix cache 与 split fuse 同时开。先写入一条长请求，再发同一条且剩余部分会被切开
  expect: 下一段 embedding 用该段内下标；贪心文本与两边都关时一致；最后一次 prefill logits 先对比
  covers: functional_branch「prefix cache 命中后再切剩余」
  check_type: manual
- id: T08
  scenario: Qwen，纯文本，split fuse 开
  expect: 切块与生成文本和改动前纯文本路径一致，不因本需求改变
  covers: functional_branch「纯文本」
  check_type: manual
- id: T09
  scenario: Qwen，视频 span 被块边界切开
  expect: 与图像同一套裁剪；贪心文本与关 split fuse 一致
  covers: functional_branch「切在多模态 span 中间」
  check_type: manual

### H. 资源/硬件约束（resource_constraints）

不新增一块视觉 embedding 缓存，也不把整段 embedding 重复塞进每一块。每一块只带与自己相交的那一截。

### I. 回退方案（rollback）

把 `setting.batch_scheduler.split_fuse_token_num` 设回 0。关闭后不做切块裁剪。不新增开关。prefix cache 仍用现有 `enable_auto_prefix_cache` 单独关闭。

### J. 风险备注（risk_notes）

- 插件继续写绝对下标。若文本阶段漏掉某条 refit（含 additional tensor），下一段会再次把绝对下标写进当前块，这是 prefix cache 评审里已经出现过的错位。
- Qwen 的 mrope 位置也是按整段序列写的。文本阶段若只裁 embedding、不裁配套的位置 tensor，切块后的视觉 token 位置会错。
- DeepSeek-V4.1 与 Qwen 共用切分代码，但本轮服务验收只跑 Qwen。V4.1 的 MoE 视觉 bias 依赖当前块里的 `image_token_id`，切块后这段 id 必须仍在，否则只裁 embedding 不够。
- logits 允许误差，但没有约定数值阈值。先比最后一次 prefill；阈值要在设计里写成可执行的对比方式，不能只写「差不多」。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [x] [AUTO?] 误差不设固定 atol。验收先记录最后一次 prefill logits 的差异，贪心文本必须与关 split fuse 逐 token 一致。差异大到文本可能变，再按 token 下钻。未反对则 design 按此写对比，不在澄清里定一个常数。 → 按此确认
- [x] [AUTO?] 绕过插件、直接带 `input_tokens` 的请求，以及未接线的视觉模型，不进本轮 Qwen 验收。未接线模型开 split fuse 时是否仍降成纯文本，由 design 按「只有会回填 embedding 的模型保持视觉」决定。 → 按此确认
- [x] [AUTO?] DeepSeek-V4.1 必须走同一套文本阶段切分，但不进本轮服务验收。 → 按此确认
- [x] [?] 服务验收用哪个 Qwen？ → 只用 Qwen2.5-VL-7B-Instruct-17879；Qwen3-VL 的 deepstack 只做单测（由 change-plan 查实本机无 Qwen3-VL 权重）
