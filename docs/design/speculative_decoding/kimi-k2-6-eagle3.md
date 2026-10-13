# Kimi-K2.6 Eagle3 Draft Model 设计与实现契约

> 状态：实现完成，revision 2 编译与聚焦单测通过；真实模型 Integration 和 SGLang 同口径比较待执行。
>
> 适用范围：Kimi-K2.6 文本模型、外置 `LlamaForCausalLMEagle3` Draft checkpoint、TP8 / 8 卡 H20 验收环境。

## 1. 背景与目标

Kimi-K2.6 Target 由 61 层 MLA 组成，Eagle3 checkpoint 在 Target 之外提供一层 Llama MHA Draft 模型。Target 正常前向时抓取中间层 hidden，Draft 使用这些 hidden 连续生成候选 token，下一轮 Target 再批量验证候选前缀。

本设计的目标是在不改变客户端 API 和 Target 计算语义的前提下，接入完整的 Eagle3 推测解码链路：

- 发现并加载外置 Draft checkpoint；
- 抓取 Target hidden，并执行多步 Draft forward；
- 复用统一投机解码的候选验证与命中统计；
- 为 Target MLA 和 Draft MHA 建立独立物理 KV 池；
- 为 Draft blocked attention 接入 paged FA3 和 E4M3 数据路径；
- 通过专用 workspace 控制中间张量常驻显存；
- 保持 Target-only 可回退，并在不支持的组合上启动失败。

## 2. 支持边界

| 条件 | 行为 |
| --- | --- |
| 无 `draft_model/`，或架构不是 `LlamaForCausalLMEagle3` | 保持 Target-only，不创建 Eagle3 执行链 |
| `eagle3_step_num=0` | 保持 Target-only，不创建 Draft allocator |
| 有效 Eagle3 checkpoint 且 `eagle3_step_num>0` | 启用 Eagle3 |
| Eagle3 与自定义 logits 打分请求 | 保留 Target 打分；Draft 前向和采样副本只生成候选 token，不输出打分结果 |
| 已识别 Eagle3、`eagle3_step_num>0`，但 shape、RoPE、hidden、vocab 或残差配置不兼容 | 启动失败，不静默降级 |
| `kv_cache.dtype=auto` | 使用解析后的默认 KV dtype |
| `kv_cache.dtype=fp8_e4m3` | Target/Draft 两池使用 E4M3 KV；Draft Q 使用连续 FP8 workspace |
| E5M2 | 不属于已支持的 Eagle3 paged FA3 组合 |
| Eagle3 与其它 Draft decoder 同时启用 | 启动或 decoder 初始化阶段失败 |
| PD、PP、DSA/DSV4、flexible cache copy | Eagle3 active 时启动失败 |
| global/remote cache connector endpoint 非空 | Eagle3 active 时启动失败 |
| MHA Target + 单层 MHA Draft | 当前未支持。今天在 Llama 上打开 Eagle3 会同时缺 Draft 池、Target 层误切 Draft 池；缺口见 [Eagle3 MHA Target](./eagle3-mha-target.md) |

Eagle3 与 global/remote cache 的互斥是当前协议边界，不是性能降级策略。远端协议只传输 Target block；如果允许远端命中跳过本地 prefill，配对的 Draft block 会保持旧内容。因此在协议能够原子传输双池之前，不能放宽此门禁。

## 3. 整体架构

```text
draft_model/config.json
        |
        v
Eagle3DraftConfig ---------> ScheduleConfigParser
        |                            |
        |                            +--> 运行门禁 / 调度预算
        |                            +--> Target/Draft allocator 配置
        v
Eagle3DraftWeightLoader
        |
        v
DeepSeekV3Model --抓取 aux hidden--> Eagle3DraftRuntime
        ^                                  |
        |                                  v
Eagle3DecoderAdapter --> Eagle3Decoder --> ModelBuilder / Executor / Sampler
        |
        v
CompositeSpeculativeDecoder --> Target 验证 / 接受率统计
        |
        v
Draft page table --> blocked paged attention --> FA3 或兼容后端
```

模型侧将 Eagle3 作为 Kimi Target 的附属 runtime；解码侧通过 `SpeculativeDecoderInterface` 接入统一编排。主推理流程不感知 Draft checkpoint 的内部结构。

## 4. Checkpoint 与运行开关

### 4.1 Checkpoint 发现

Draft checkpoint 位于 Target 模型目录下：

```text
<model_dir>/
├── config.json
├── model-*.safetensors
└── draft_model/
    ├── config.json
    ├── model-*.safetensors
    ├── model.safetensors.index.json
    └── kv_cache_scales.json       # 可选
```

配置采用两阶段处理。模型解析阶段的 `DiscoverEagle3DraftConfig` 只读取 `architectures[0]`；当其为 `LlamaForCausalLMEagle3` 时记录 Draft 路径，不解析任何依赖 Target 几何的字段。schedule 解析完成后，只有 `eagle3_step_num>0` 才调用 `ParseEagle3DraftConfig` 完整解析并校验 hidden、vocab、RoPE 和 aux 层。

因此，发现 checkpoint 不代表一定启用，是否 active 统一由 `IsEagle3Active(config, eagle3_step_num)` 判断。`eagle3_step_num=0` 时，即使 Draft 配置与裁剪后的 Target 不兼容，也必须保持 Target-only 启动；启用 EAGLE3 时则 fail-fast，不能静默降级。

### 4.2 配置传播

`setting.batch_scheduler.eagle3_step_num` 从 YAML 进入 `BatchSchedulerConfig` 和 `RuntimeConfig`。只有 active 时才加载 Draft 权重、创建 Draft allocator、注册 Eagle3 decoder，并启用对应的 cache layout 和 attention 元数据。

这条 active 判定必须在模型、executor、cache、attention 和权重加载各层保持一致，避免只初始化半条链路。

## 5. Target 与 Draft 执行链

### 5.1 Hidden 抓取

Kimi-K2.6 Target 的默认辅助层为 2、30、58。三层 `[T, H]` hidden 按 hidden 维拼为 `[T, 3H]`，再根据 batch 内请求位置 gather 出 Draft 当前需要的行。

Draft 第一步执行 `3H -> H` 的 FC，并与当前 token embedding 组合；后续步骤使用上一 Draft step 的 chain hidden，不再重复消费 Target aux hidden。同一物理 Draft 层连续执行 `eagle3_step_num` 次。

### 5.2 层号契约

Draft 逻辑层号 `draft_layer_idx` 保持 61，用于 aux 抓取和日志；Draft 模块的本地层号与 Draft KV cache 的物理层号固定为 0，用于单层 MHA pool 寻址。两种层号不能合并：

```text
logical Draft layer     = 61
local Draft layer       = 0
physical Draft KV layer = 0
```

Draft 与 Target 共用一张权重表，而本地层号 0 生成的 `model.layers.0.*` 也是 Target 第 0 层的权重名。因此 Draft 层权重存为 `eagle3.model.layers.0.*`，Draft 模块查权重时经过 `Eagle3DraftWeight`（`eagle3_draft_weight.h`）：本地 `model.layers.0.*` 转到 `eagle3.model.layers.0.*`；FC、norm 和 lm_head 本身就是 `eagle3.*`，原样透传。它只转发查询，不复制显存，也不修改 Target 权重表。

### 5.3 Target 验证顺序

每轮按以下顺序执行：

1. Target 验证上一轮候选，并只接受匹配前缀；
2. Target 正常前向抓取本轮 aux hidden；
3. Target 采样当前 token；
4. Eagle3 串行执行 N 次 Draft forward；
5. 生成的 Draft token 留待下一轮 Target 验证。

Draft token 在 Target 验证之前不能进入最终响应。

## 6. 投机解码编排与请求状态

### 6.1 统一编排

`Eagle3DecoderAdapter` 注册到 `CompositeSpeculativeDecoder`。Composite 在 postprocess 中先执行候选验证，再更新下一轮采样容量，最后调用模型型 Draft decoder。

兼容性是双向契约。Composite 必须同时检查 `A.IsCombinableWith(B)` 和 `B.IsCombinableWith(A)`；Eagle3 返回只允许独占运行，防止其它 decoder 的宽松实现掩盖冲突。

### 6.2 串行与完成通知

Target aux hidden、Draft chain hidden 和 workspace 属于同一模型实例。采样节点必须串行执行 Target -> Draft，下一轮 Target 在上一轮 Draft 完成前不能覆盖这些数据。

`Eagle3ForwardCompletionGuard` 负责所有退出路径：

- 清理 external gather builder；
- 通知等待下一轮 Target 的 waiter；
- 在 Status 失败、异常或空请求路径上保持相同清理语义。

### 6.3 五字段状态恢复

Draft forward 会临时改写请求字段。共享的 `MtpStateGuard` 在构造时保存、析构时恢复以下五项：

1. `forwarding_tokens`；
2. `kv_cached_token_num`；
3. `prefix_cache_len`；
4. `spec_state.forwarding_tokens_draft_num`；
5. `sampling_token_num`。

`sampling_token_num` 必须恢复到进入 Draft forward 前的 Target 验证容量。该 guard 同时被 MTP、DSpark 和 Eagle3 使用，新增字段时必须验证三个调用方的语义，并覆盖正常退出与栈展开恢复。

`own_logits_row_num` 和 `logits_offset` 不由 guard 恢复。Eagle3 Draft forward 不重排请求（Draft hidden 按上一轮主 forward 的行序打包），但 `ModelBuilder` 仍按当前 `sampling_token_num` 重算这两项，不能沿用主 forward 的采样行数。

自定义 logits 的 slice 只描述 Target 打分位置。Draft 的 `ForwardRequest` 副本（`ModelBuilder` kNextN）和 `SamplingRequest` 副本（`ModelSampler` 非 main 采样）将 `logits_custom_length` 置零、`request_target` 换成空 map；原请求及其缓存保留 Target 打分配置。混合 batch 的普通生成请求照常执行 Draft，保持配对的 Draft KV 更新。

## 7. Target/Draft 双 KV 池

### 7.1 为什么必须分池

Target 是 61 层 MLA，Draft 是单层 MHA，两者的 page 几何和 K/V 偏移不同，不能放入同一物理 block。实现保留一套请求级逻辑 block ID，并创建两套 device allocator：

| Pool | 布局 | 用途 |
| --- | --- | --- |
| Target pool | 61 层 MLA `kv-cache` | Target prefill/decode |
| Draft pool | 单物理层 MHA `draft-kv-cache` | Eagle3 Draft prefill/decode |

### 7.2 配对不变量

Target/Draft allocator 必须满足：

- device block 数相同；
- base block ID 相同；
- `block_token_num` 相同；
- 每个 attention DP group/rank 都成功创建 Draft allocator；
- 请求分配、回收、取消和结束时两池生命周期一致。

`ModelBuilder` 从请求已有逻辑 block ID 派生 Draft K/V page ID。Target attention 只消费 Target 指针表；Draft attention 单独消费 Draft base、page table 和物理层 0 offset。

### 7.3 Engine/Executor IPC

`CreateBlockManagerRequest` 在 engine/executor 之间传播可选 Draft allocator 配置。该 IPC 没有跨版本兼容承诺，部署时必须原子更新同一 TP8 组内的 engine/executor，不能只滚动一侧。

Draft pool 为 device-only，不创建第二份 CacheManager 请求状态，也不建立独立 host swap 生命周期。

### 7.4 Remote cache 门禁

当前 global cache query/put 协议只读取和写入主 `block_allocator_manager_`。Eagle3 active 且 `global_cache_connector.service_endpoint` 非空时，`ScheduleConfigParser::UpdateModelConfig` 必须启动失败。

未来如果支持此组合，Query/Put 协议必须把 Target/Draft block 作为原子对传输、确认和回滚；只删除启动门禁会造成 Draft 读取陈旧 KV。

## 8. Paged FA3 与 E4M3

### 8.1 后端边界

上层 modules/layers 继续使用统一的 paged attention 元数据。Eagle3 特殊处理收敛在 NVIDIA attention wrapper，只有 Draft MHA 切换到 Draft KV list、base、page table 和物理 cache index 0。

paged FA3 至少要求：

- 当前调用来自 Eagle3 Draft cache；
- page table 存在，page size 为 64；
- GPU compute capability 在 SM90-99；
- RoPE 和 head 几何满足接口要求；
- 部署环境存在所需 `flash_attn_3` 动态符号。

条件不满足时继续使用已有兼容 attention backend，上层 page table 和请求语义不变。真实 FA3 调用异常后可在进程内禁用该路径，避免重复进入已知不兼容接口；这不替代正式服务验收。

### 8.2 Prefill 与 Decode 契约

Paged prefill 使用 `page_table + seqused_k`。FA3 的 paged varlen 接口不能同时接收 cumulative `cu_seqlens_k` 和 page table，因此只在 FA3 边界移除 `cu_seqlens_k`。

Paged decode 保持 FA3 kvcache 所需的 4D Q，并移除不适用的 `cu_seqlens_q`。prefill/decode 的参数改写不能泄漏到其它 attention backend。

### 8.3 E4M3 Q/K/V

`fp8_e4m3` 路径使用独立连续 Q workspace。融合 QKV 的 source row stride 与紧凑 Q destination stride 不相同，量化拷贝必须显式传递两种 stride，不能沿用单 stride 假设。

K/V descale 和 Q descale 在 wrapper 边界组织。E5M2 不属于已实现组合。Draft `kv_cache_scales.json` 可以缺失；缺失时只为 Draft 物理层使用 unit scale 并告警，不能覆盖 Target calibration。

## 9. Workspace 与调度预算

### 9.1 中间 Workspace

`Eagle3IntermediateWorkspace` 使用两块有界存储，为 aux、gather、attention input、chain hidden 和 normed hidden 提供生命周期不重叠的 view。通用 forwarding buffer 只保留 Draft 必需的 H 宽度，不因 Eagle3 永久扩大到 3H。

别名复用依赖既定 stream 顺序和 gather H2D event。后续引入并行 stream、CUDA graph 或异步 FC/gather 时，必须重新审计 view 生命周期和 event 依赖。

### 9.2 调度资源

对 `eagle3_step_num=N`：

```text
extra_kv_tokens      = N
extra_token_capacity = N - 1    # N=0 时为 0
workload_multiplier  = N
```

`extra_kv_tokens` 是 KV block 预留口径，不能用包含其它工作量的 `workload_multiplier` 替代。V1、EDS 和 cache 相关调度路径必须消费同一 registry 聚合结果。Eagle3 同时关闭 executor build-ahead，避免共享 hidden 和多 token 状态被下一轮提前覆盖。

## 10. 验证状态

### 10.1 已完成

revision 2 在 8 卡 H20 容器中完成：

- 9 个 manifest 派生目标编译通过；
- 9 组聚焦测试共 47 passed / 0 failed；
- 覆盖 global-cache 启动门禁、五字段状态恢复、Eagle3 独占、双向兼容、资源聚合、cache layout、FP8 stride、allocator IPC 和基础 attention 参数契约；
- `LayerTest.AttentionLayerTest` 加载到 `flash_attn_3` 3.0.0b1。

自定义 logits 修复另有 2 个 CUDA 定向用例（`model_sampler_test`）：打分与普通生成混合 batch 的 Draft 前向/采样副本，以及 Draft 采样后 Target 概率和 input logprobs 不被覆盖；两者在修复前的代码上均失败。

这些结果证明编译、单元契约和基础 FA3 依赖可用，但不等价于真实 Kimi paged FA3 服务验收。

### 10.2 尚未完成

本轮 handoff 未提供模型、数据、服务启动和比较命令，因此 Integration 记录为 `not_run`。以下结论尚不能从当前验证推出：

- checkpoint 缺失和 step=0 的真实服务 Target-only 行为；
- Eagle3 与全部冲突机制的完整启动矩阵；
- `auto` 和 `fp8_e4m3` 下 GSM8K、32K-64K、64K-128K 请求全部成功；
- 真实长上下文稳定性、精度和接受率；
- 同一真实模型开启/关闭 Eagle3 的 Target 打分一致性（`not_run`）；
- 同一真实模型 `topk=1` 的生成 token 序列一致性（`not_run`）；
- 相同口径下 KsanaLLM 与线上 SGLang 的性能比较。

性能比较不预设数值门槛，但必须保留双方版本、镜像、模型、硬件、请求集、并发、采样参数、吞吐、延迟和精度记录，缺任一侧配置或结果都不能称为同口径比较。

## 11. 回退

首选回退：

1. 将 `setting.batch_scheduler.eagle3_step_num` 设为 0；
2. 重启同一 TP8 组内全部进程；
3. 确认 Eagle3 decoder 和 Draft allocator 未注册，Draft token 计数为 0；
4. 用原客户端 API 验证 Target-only 请求成功。

如果配置回退仍不能恢复，则整体回退包含 Eagle3 的同版本 engine/executor 镜像。不能只回退 IPC、allocator 或 attention 子模块形成混合版本。

## 12. 维护检查清单

修改 Eagle3 相关链路时至少核对：

- checkpoint 发现与 runtime active 判定是否仍然分离；
- Eagle3 是否保持独占 decoder；
- Target/Draft 是否继续串行使用共享 hidden；
- 五个临时请求字段、gather builder 和 waiter 是否在所有出口恢复；
- Target/Draft allocator 的 block 数、base ID 和生命周期是否一致；
- 逻辑层 61 与物理 cache 层 0 是否仍然分离；
- global/remote cache 是否仍被启动门禁保护；
- FA3 参数改写是否只发生在 Eagle3 Draft 边界；
- E4M3 Q 的 source/destination stride 是否分别传递；
- 新增 Target 架构或放宽 BatchShared 时，Draft 自有行数和共享前缀布局是否仍然一致；
- 单测结果是否被错误表述为真实模型 Integration 结果。

## 13. 参考

- [正式需求澄清](../../../spec/models/no-tapd-kimi-k2-6-eagle3-20260820/0-clarification.md)
- [代码改动计划](../../../spec/models/no-tapd-kimi-k2-6-eagle3-20260820/1-change-plan.md)
- [revision 2 编码快照](../../../spec/models/no-tapd-kimi-k2-6-eagle3-20260820/2-coding-snapshot.md)
- [revision 2 验证报告](../../../spec/models/no-tapd-kimi-k2-6-eagle3-20260820/3-verify-report.md)
- [verify-informed 确认评审](../../../spec/models/no-tapd-kimi-k2-6-eagle3-20260820/4-reviews/20260820-2319-verify_informed.md)
- [Eagle3 MHA Target 缺口](./eagle3-mha-target.md)
