---
spec_version: "1"
spec_type: change
id: "kimi-k2-6-eagle3"
status: draft
subdomain: models
cross_subdomains:
  - cache_manager
  - scheduler
  - distributed
complexity: XL
work_type: feature
---

# Kimi-K2.6 Eagle3 Draft Model 支持需求澄清

### A. 工作类型（work_type）

`feature` - 功能实现（为现有 `0813_KimiK26` 分支实现补齐正式需求规格）。

### B. 目标（goal）

Kimi-K2.6 的 Target 模型尚需以正式需求规格描述外置 Eagle3 Draft Model 的完整支持边界。该能力利用 Target 中间层 hidden state 生成候选 token，再由 Target 批量验证，目标是在不改变 Target 计算语义和客户端 API 的前提下，提高解码效率，并与线上 SGLang 在相同 8 卡 H20 环境和真实数据集上形成可比较的性能结果。

范围以本规格和 `docs/design/speculative_decoding/kimi-k2-6-eagle3.md` 的实现契约为准，包括 checkpoint 解析、Draft 模型与权重加载、Target hidden 抓取、多步 Draft 和候选验证、Target/Draft 双 KV 池、blocked paged FA3、E4M3 数据路径及中间 workspace 显存优化。

**为 Kimi-K2.6 文本模型提供可配置、可回退且可与线上 SGLang 同口径评估的 Eagle3 推测解码能力。**

### C. 非目标（non_goals）

- 不支持 Eagle3 Draft 的 E5M2 Q/K/V 数据路径。
- 不扩展到 Kimi-K2.6 之外的 Target 模型、多模态模型、非 TP8 拓扑或非 H20 硬件的正式验收。
- 不新增或变更客户端 API、请求字段和响应协议。
- 不新增独立的 Draft KV dtype；Target 与 Draft 继续共用 `kv_cache.dtype` 配置入口。
- 不把 token/hidden 对齐、双 KV 池内部生命周期及 FA3 与 dense 数值对比等内部专项回归测试列为本需求验收项。
- 不把 FA3 不可用时的服务连续性列为本需求验收测试项。

### D. 影响面（impact_surface）

- 模型与配置：`csrc/configure/model_config.h`、`csrc/models/eagle3/`、`csrc/models/deepseek_v3/`，负责 Draft checkpoint 识别、配置派生、权重加载、hidden 抓取和 Draft forward。
- 推测解码与请求状态：`csrc/runtime/speculative/eagle3/`、`csrc/runtime/speculative/common/`、`csrc/models/base/model_input.*`，负责多步 Draft、Target 验证、资源申报和临时状态恢复。
- KV Cache：`csrc/cache_manager/cache_layout/`、`csrc/executor/model_builder.*`、`csrc/models/base/attention_meta/`，负责 Target MLA 与 Draft MHA 双物理池及共享逻辑 block ID。
- 调度与运行时：`csrc/configure/schedule_config_parser.*`、`csrc/engine/`、`csrc/executor/`，负责 `eagle3_step_num`、KV dtype、paired block 容量和 allocator 传递。
- 分布式与 IPC：`csrc/ipc/functions/create_block_manager.*` 及 TP 权重切分路径，负责 TP8 环境下 Draft allocator 配置传播和权重装载。
- Attention 与算子：`csrc/modules/basic/`、`csrc/layers/nvidia/`、`csrc/kernels/nvidia/`，负责 blocked paged prefill/decode、FA3 参数组织、E4M3 Q workspace、量化及 descale。
- 对外配置与 checkpoint：`setting.batch_scheduler.eagle3_step_num`、`quantization_config.kv_cache.dtype`、`<model_dir>/draft_model/`；客户端 API 不变。

### E. 行为不变量（invariants）

- 未发现 `LlamaForCausalLMEagle3` checkpoint，或 `eagle3_step_num=0` 时，服务必须走原 Target-only 路径，不创建 Eagle3 活跃执行链，客户端 API 行为保持不变。
- Draft 候选 token 必须经 Target 模型验证后才能进入最终输出；Eagle3 不得改变 Kimi-K2.6 Target 模型的计算语义。
- Draft 循环正常结束或异常退出后，forwarding token、采样 token 数、prefix 长度、KV 已缓存长度及完成通知必须恢复或释放，不得污染下一轮推理或造成等待不结束。
- Target MLA 与 Draft MHA 必须使用独立物理 KV 池，同时保持相同的逻辑 block ID 数量和基址关系；请求分配、回收、取消及结束时两池生命周期一致。
- `kv_cache.dtype=auto` 与 `kv_cache.dtype=fp8_e4m3` 两条配置路径都必须完成服务启动和真实数据集请求；E5M2 不得被误当作已支持组合。
- FA3 paged 路径不可调用时必须使用已有兼容 attention 后端处理请求；允许性能下降，但不得改变上层 page table 和请求语义。此项不纳入本需求验收测试。
- Eagle3 必须作为唯一的模型型 Draft 解码器运行；与 MTP、Trie/PTP 等其它 Draft 机制同时启用时，服务必须在启动期明确拒绝冲突配置。

### F. 功能分支（functional_branches）

- Checkpoint/开关分支：无 Eagle3 checkpoint 或 `eagle3_step_num=0` 时走 Target-only；存在有效 checkpoint 且 step 大于 0 时启用 Eagle3；识别到 Eagle3 架构但参数不兼容时启动失败并报告配置问题。
- Draft 互斥分支：只启用 Eagle3 时进入多步 Draft；与其它 Draft 机制同时启用时启动失败，不组合执行。
- KV dtype 分支：`auto` 使用模型默认精度；`fp8_e4m3` 使用 E4M3 Q/K/V；Draft scale 文件缺失时使用 unit scale 并输出告警；E5M2 拒绝进入 Eagle3 FA3 paged 路径。
- Attention 分支：prefill 与 decode 均使用 blocked paged 元数据；满足条件时进入 FA3，否则使用兼容后端。兼容后端分支保留为行为约束，不列为验收测试。
- KV Cache 分支：Target MLA 与 Draft MHA 分别使用独立 allocator 和物理布局，共享同一请求的逻辑 block ID 和数量。
- 请求分支：支持 TP8 下多请求并发和长上下文数据；每轮先由 Target 验证上一轮候选，再生成下一轮 Draft token。
- 验收分支：`auto` 与 `fp8_e4m3` 分别跑 GSM8K、`requests_32k-64k_100_v2` 和 `requests_64k-128k_60_v2`，并与线上 SGLang 做同口径比较。

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 不提供 Eagle3 checkpoint，或将 `eagle3_step_num` 设置为 0 后启动 Kimi-K2.6 服务并发送请求。
  expect: 服务进入 Target-only 路径，现有 API 请求成功，未激活 Eagle3 Draft 执行链。
  covers: Checkpoint/开关兼容分支；Target-only 不变量。
  check_type: sandbox
- id: T02
  scenario: 在同一配置中同时启用 Eagle3 与 MTP、Trie/PTP 或其它 Draft 机制。
  expect: 服务在启动期拒绝冲突配置，并输出可定位互斥原因的错误信息。
  covers: Draft 互斥失败分支。
  check_type: sandbox
- id: T03
  scenario: 在 TP8、8 卡 H20、`block_token_num=64`、`eagle3_step_num=3` 下，以 `kv_cache.dtype=auto` 运行 GSM8K、`requests_32k-64k_100_v2` 和 `requests_64k-128k_60_v2`。
  expect: 数据集请求全部完成，无 engine/executor 错误；记录吞吐、延迟、精度和 Draft 接受率。
  covers: `auto`、并发、长上下文和真实数据集分支。
  check_type: manual
- id: T04
  scenario: 使用与 T03 相同的硬件、服务和数据集配置，将 `kv_cache.dtype` 改为 `fp8_e4m3`。
  expect: 数据集请求全部完成，无 engine/executor 错误；记录与 T03 同口径的吞吐、延迟、精度和 Draft 接受率。
  covers: E4M3、Draft KV scale 和真实数据集分支。
  check_type: manual
- id: T05
  scenario: 使用相同模型、硬件、请求集和并发口径，对 KsanaLLM Eagle3 与线上 SGLang 运行比较测试。
  expect: 完整记录双方配置及吞吐、延迟和精度结果，供需求方人工评审；本阶段不设置数值门槛。
  covers: 与线上 SGLang 形成可比较结果的目标。
  check_type: manual

### H. 资源/硬件约束（resource_constraints）

- 正式验收环境为 TP8、8 卡 H20，`block_token_num=64`、`eagle3_step_num=3`。
- 分别验证 `kv_cache.dtype=auto` 和 `kv_cache.dtype=fp8_e4m3`。
- 模型目录必须包含 Kimi-K2.6 Target checkpoint；Eagle3 启用场景必须包含架构为 `LlamaForCausalLMEagle3` 的 `draft_model/` checkpoint。
- 长上下文验收数据集为 `requests_32k-64k_100_v2` 和 `requests_64k-128k_60_v2`，另保留 GSM8K 性能与精度验证。
- FA3 paged 路径依赖部署环境提供兼容的 `flash_attn_3` 动态接口；具体运行版本需随比较结果一并记录。

### I. 回退方案（rollback）

将 `setting.batch_scheduler.eagle3_step_num` 设置为 `0` 并重启服务，使 Kimi-K2.6 恢复 Target-only 路径；若配置回退仍不能恢复服务，则回退包含 Eagle3 实现的代码版本并重新部署。

### J. 风险备注（risk_notes）

- 当前 Kimi Draft checkpoint 未提供 `kv_cache_scales.json`；E4M3 使用 unit scale 并告警，可能影响真实数据集精度，需用 T04 的同口径结果人工判断。
- 不同 `flash_attn_3` 部署版本对 paged varlen/kvcache 参数组合的支持可能不同；触发兼容后端后功能语义应保持，但性能比较结果可能下降。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [x] [?] 补充线上 SGLang 的具体版本/镜像、完整比较配置及最终比较值。处置已确认：暂缓补充；负责人：需求方；时点：最终验收前。
