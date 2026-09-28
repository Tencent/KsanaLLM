---
spec_version: "1"
spec_type: change-plan
id: "no-tapd-mm-split-fuse-20260924"
status: designing
subdomain: scheduler
complexity: L
work_type: feature
---

### A. 问题分析与方案总述【必填】

- 问题分析：`ScheduleConfigParser::ParseScheduleConfig` 在 `is_visual && (enable_batch_shared || split_fuse_token_num > 0)` 时把 `is_visual` 置否，紧接着若 `is_visual` 仍为真再把 `split_fuse_token_num` 置 0。会回填 embedding 的模型因此进不了 split fuse。切块本身在 `InferRequest` 组 inflight 时已经把 `forwarding_tokens` 收到 `[0, prefill_start_offset + prefill_token_num)`，`kv_cached_token_num` 设为 `prefill_start_offset`（`infer_request.cpp` 约 509–520 行）。`GetSkipTokenNum()` 就是当前块的左端，`forwarding_tokens->size()` 就是右端。`PrepareInputRefit` 调用的 `ClipRefitToTail` 只丢掉 `skip` 之前的 span，`keep_tokens` 一直保留到 span 末尾。span 跨过当前块右端时，多出来的向量仍挂在这次 forward 上。块内那一截与块外那截混在同一次拷贝里，下一块再按绝对下标写，就会重复 prefix cache 评审里的错位。
- 同一窗口问题还有两处：`PrepareMRopePos` 在 `kv_cached_token_num == 0` 时把 `additional_tensors[0]` 整段拷入（`model_input.cpp` 733–744 行），长度是整段 3×N，不是首块 token 数。首块被切开时位置溢出，并把同批后续请求的位置整体推后。`kv_cached_token_num > 0` 分支已按 `[skip, token_len)` 截，右端正确。`PrepareDeepstack` 用插件的绝对 `seg_starts`，每个 prefill 块都整段拷入每层 deepstack 向量（803–844 行），完全不看 skip 与右端。prefix cache 路径同样受影响，Qwen2.5-VL 没有 deepstack 所以之前的 E2E 没暴露。
- 方案总体思路：解析器只对会回填的模型放开 split fuse，batch shared 仍降纯文本。所有按 token 下标写入的多模态数据统一用当前块窗口 `[GetSkipTokenNum(), forwarding_tokens->size())`：refit embedding、mrope 位置、deepstack 段。左端行为与现在的 prefix 裁尾相同，多一个右端截断。不在插件里按块重写位置，因为调度已经把本次 token 收成这块。不另做图像/视频分支。

### B. 代码定位【必填】

Phase A 与 Phase B 无互相依赖，可并行。Phase B 不依赖解析器；解析器不放开时，视觉请求到不了切块，裁剪窗口在单测里仍要能测。

Phase A — 解析器放开会回填的模型

- `csrc/configure/schedule_config_parser.cpp` — `ParseScheduleConfig`。`enable_batch_shared` 仍把 `is_visual` 置否并保留 batch shared。`split_fuse_token_num > 0` 时，仅当 `!VisualModelRewritesImagePrefix(model_config.type)` 才降成纯文本并保留 split fuse。白名单与 prefix cache 同一份：`qwen2_vl`、`qwen2_5_vl`、`qwen3_vl`、`qwen3_5`、`qwen3_5_vl`、`deepseek_v41`。白名单模型不再进入后面的 `if (model_config.is_visual) split_fuse_token_num = 0`。非白名单被降成纯文本后，这段清零自然不会跑到。函数：`Status ScheduleConfigParser::ParseScheduleConfig(...)`。
- `csrc/configure/schedule_config_parser_test.cpp` — 现有「视觉 + split fuse → is_visual false」若模型 type 不在白名单，保持降纯文本。新增：type 为 `qwen2_5_vl` 或 `deepseek_v41`，`split_fuse_token_num > 0`，prefix cache 可同时为真，batch shared 关，解析后 `is_visual` 仍真且 `split_fuse_token_num` 不被改成 0。再保留一条 batch shared：即使 type 在白名单，`is_visual` 仍为假。

Phase B — 按当前块窗口裁 refit

- `csrc/models/base/model_input.h` — `ClipRefitToTail` 增加窗口右端。签名改为 `ClipRefitToTail(int64_t abs_pos, size_t emb_tokens, size_t win_begin, size_t win_end)`。`win_end <= win_begin` 或 span 与 `[win_begin, win_end)` 不相交则丢弃。相交时 `src_token` 仍是绝对起点到窗口左端的偏移（起点在窗口内则为 0），`dst_token = max(abs_start, win_begin) - win_begin`，`keep_tokens` 停在 `min(abs_start + emb_tokens, win_end)`。不按模态分支。
- `csrc/models/base/model_input.cpp` — `ModelInput::PrepareInputRefit`。`win_begin = forward_req.GetSkipTokenNum()`，`win_end = forward_req.forwarding_tokens->size()`。这个 `size` 在 split fuse 下就是 `prefill_start_offset + prefill_token_num`，不是剩余整段。日志打 `mm_split_refit win_begin= win_end= abs_pos= dst_in_req= kept_tokens=`。
- `csrc/models/base/model_input.cpp` — `ModelInput::PrepareMRopePos` 的 `kv_cached_token_num == 0` 视觉分支。拷贝长度改成 `min(GetElementNumber(), forwarding_tokens->size() * 3)`，只取首块的位置。`kv_cached_token_num > 0` 分支已经按 `[skip, token_len)` 截，不改公式。
- `csrc/models/base/model_input.cpp` — `ModelInput::PrepareDeepstack`。每个 segment 用 `ClipRefitToTail(seg_start, seg_len, win_begin, win_end)` 裁：丢弃不相交的段；相交的段写 `batch_offset + dst_token`，源行从该段在视觉向量里的行偏移加 `src_token` 开始，长度 `keep_tokens`。每层只拷被保留的行，不再整段拷入。
- `csrc/models/base/model_input_test` 或同等可在 `dpv3_mn_test` 编译的用例 — 给 mrope 首块截断与 deepstack 段裁剪各补一条纯 CPU 断言；若 `ModelInput` 构造依赖过重，抽出按窗口计算段偏移的内联函数放 `model_input.h`，测函数本身。
- `csrc/configure/schedule_config_parser_test.cpp` — `ClipRefitToTailTest` 补右端：span 完全在 `win_end` 之后则丢弃；起点在窗口内但越过 `win_end` 则 `keep_tokens` 只到右端；`win_end` 等于序列长度时与现在的只裁左端一致。

Phase C — 明确不改

- `python/ksana_plugin/` — 不改。插件继续写整段绝对 `pos`。
- `csrc/runtime/infer_request.cpp` — 不改 inflight 的 token 截断。窗口右端直接读截断后的 `forwarding_tokens->size()`。
- `csrc/cache_manager/prefix_cache_manager.h` — 不改。

### C. 调用链影响【必填】

- `ScheduleConfigParser::ParseScheduleConfig` — 调用方：进程启动配置解析；测试 `schedule_config_parser_test.cpp` 里视觉 + split fuse、视觉 + prefix、视觉 + batch shared 的用例。纯文本用例不进 `is_visual` 分支。
- `ClipRefitToTail` — 调用方：`ModelInput::PrepareInputRefit`（`model_input.cpp` 约 673 行）和 `ClipRefitToTailTest`。没有第二处调用。
- `InferRequest` 组 inflight（`infer_request.cpp` 约 509–520 行）— 不改。它决定 `forwarding_tokens` 的右端；`PrepareInputRefit` 只读这个长度。
- `ModelInput::PrepareMRopePos` — 调用方：组 batch。只改首块视觉分支的拷贝长度；续块仍从 `additional_tensors[0]` 按 `[skip, token_len)` 拷贝。
- `ModelInput::PrepareDeepstack` — 调用方：组 batch，仅 Qwen3-VL 这类 `num_deepstack_layers > 0` 的模型。改成按窗口裁段；`deepstack_data.segments` 的消费方（decoder 层注入）不改接口，只会收到更短或更少的段。

### E. 测试要点【必填】

- T01 单元：`schedule_config_parser_test`。type=`qwen2_5_vl`，`split_fuse_token_num>0`，prefix cache 开，batch shared 关。通过条件：`is_visual==true` 且 `split_fuse_token_num` 保持 yaml 原值。`deepseek_v41` 再写一条同样断言。
- T02 单元：同文件，type 在白名单，只开 batch shared。通过条件：`is_visual==false`，batch shared 仍为真。
- T03 单元：`ClipRefitToTail`。窗口 `[80, 112)`，span `[100, 140)`。通过条件：不丢弃，`src_token==0`，`dst_token==20`，`keep_tokens==12`。span `[0, 40)` 与窗口不相交则丢弃。span `[200, 208)` 在窗口右侧则丢弃。`win_end` 大于 span 末尾时，结果与只传左端的旧用例一致。
- T04 人工：Qwen，同一请求，长度不超过 `split_fuse_token_num`。通过条件：开与关的贪心文本逐 token 一致；记录最后一次 prefill logits 的差异，不要求逐位相同。
- T05 人工：Qwen，单图，块边界落在图像 span 内。通过条件：两段都返回；贪心文本与关 split fuse 一致；executor 日志里该步 `mm_split_refit` 的 `kept_tokens` 小于整段 span，且 `dst_in_req + kept_tokens` 不超过该步 input 长度。
- T06 人工：Qwen，两张图或图加视频，边界只切开其中一段。通过条件：未相交的那段在该步 `kept_tokens` 不出现；文本与关 split fuse 一致。
- T07 人工：Qwen，prefix cache 与 split fuse 同时开，剩余部分被切开。通过条件：下一段日志的 `win_begin` 等于该步 `GetSkipTokenNum()` 对应的已缓存长度，`dst_in_req` 相对 `win_begin` 而不是绝对下标；贪心文本与两边都关时一致。
- T08 人工：Qwen 纯文本，split fuse 开。通过条件：生成文本与改动前纯文本切块一致。
- T09 人工：Qwen，视频 span 被切开。通过条件：与 T05 同一套 `kept_tokens` 判断；文本与关 split fuse 一致。
- T10 单元：mrope 首块。整段 N 个 token 的位置张量，首块 `forwarding_tokens` 只有 M<N。通过条件：写入 3×M 个位置，与整段前 3×M 相同。
- T11 单元：deepstack 段裁剪。段 `[100,140)`，窗口 `[80,112)`。通过条件：写入起点 `batch_offset+20`，源行偏移 0，保留 12 行；段 `[0,40)` 丢弃。
- T12 不做服务验收：用户确认服务端只用 Qwen2.5-VL。deepstack 段裁剪由 T11 单测覆盖，Qwen3-VL 端到端不在本轮。
- 对比方式：不设 atol。logits 用服务同一请求 `max_tokens=1` 取首个生成 token 的 logprobs（top-k 取最大可用值），对比 split fuse 关/开两次的 top-1 token 与 top-k 概率最大差。贪心文本必须逐 token 一致。文本不一致时再按 token 下钻。验收脚本固定取法，不在对话里临时拼。

### F. 灰度回滚【真实无变更时整节删除】

- 回退：yaml 把 `setting.batch_scheduler.split_fuse_token_num` 设为 0。窗口右端等于整段长度，裁剪退回只丢 prefix 左侧。不新增开关。
- prefix cache 仍单独用 `enable_auto_prefix_cache` 关闭。batch shared 与视觉的互斥不随本阶段放开。

### G. 风险待办【必填，可为空】

- `PrepareMRopePos` 假定 `additional_tensors[0]` 按整段绝对下标展开、每 token 3 行。若某个插件只写入视觉 token 的短向量，按 `skip * 3` 去截会错。Qwen 当前是整段展开。DeepSeek-V4.1 的 `additional_tensors` 为空，不走这条。
- 最后一个 prefill 块若带 MTP draft，`forwarding_tokens` 比位置张量长，续块的视觉位置分支会退回 1D。这是现有行为，本需求不改；验收关闭 MTP。
- deepstack 在 prefix cache 路径上同样没有按 skip 裁，属于上一需求漏掉的点。本次一并修，Qwen3-VL 的 prefix cache 结果可能因此改变。本轮服务验收只用 Qwen2.5-VL，这条只靠 T11 单测。
- DeepSeek-V4.1 的 `is_visual` 今天仍是 false，解析器的 split fuse 降级本来就不会打到它。白名单测试要把 `is_visual` 设真才能覆盖解析分支。运行时切块是否正确，靠 Phase B 的窗口，不靠 `is_visual`。
- V4.1 的 MoE 视觉 bias 看当前块 `input_ids` 里的 `image_token_id`。`forwarding_tokens` 已按块截断，夹紧后的 id 只含这块。本阶段不改夹紧。服务验收不跑 V4.1，这条靠代码阅读，不靠 E2E。
- 未接线视觉模型开 split fuse 仍降成纯文本。绕过插件的请求没有 refit，窗口裁不到任何 span。

### Env 执行环境提示【必填，本项目新增】

- 本次改动能否在编码环境内做语法/类型级自检？能。`ClipRefitToTail` 与解析器用例都在 `schedule_config_parser_test` 里，不需要 GPU。
- 是否涉及需要容器内才能验证的行为？T04–T09 需要已加载 Qwen VL 的服务、GPU，以及能取出最后一次 prefill logits 的请求。T01–T03 不需要。
- 建议的验证范围（增量单测目标）：`schedule_config_parser_test` 的视觉 split fuse / batch shared 用例和 `ClipRefitToTailTest`。
- 是否预判需要集成测试：是，T04–T09。自动化程度：需人工触发 Qwen 服务；文本是否逐 token 一致可以脚本判断；logits 先记最大差，不设通过阈值。
