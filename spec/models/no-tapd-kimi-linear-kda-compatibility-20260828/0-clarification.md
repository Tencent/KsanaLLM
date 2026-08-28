---
spec_version: "1"
spec_type: change
id: "kimi-linear-kda-compatibility"
status: draft
subdomain: models
cross_subdomains:
  - cache_manager
complexity: XL
work_type: feature
---

# Kimi-Linear-48B-A3B-Instruct 与 KDA 原生推理兼容

> 需求来源：会话口述。目标模型：<https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/tree/main>。
>
> 复杂度说明：主子域为 `models`，KDA 请求状态布局跨 `cache_manager`；影响配置、模型注册、权重加载、混合注意力编排、layer、CUDA kernel、运行时资源和测试等 6 个以上模块，按影响面就高定为 `XL`。

### A. 工作类型（work_type）【必填，先于目标】

`feature` — 功能实现（新增模型兼容与对外推理能力）。

### B. 目标（goal）

Kimi-Linear-48B-A3B-Instruct 是 BF16 MoE 混合线性注意力模型；其配置包含 20 个 Kimi Delta Attention（KDA）层和 7 个 full-attention/MLA 层。上游 Transformers 参考路径依赖 `fla-core`，KsanaLLM 需要通过仓库内原生 C++/CUDA 链路完成模型识别、权重加载、混合层派发以及 prefill/decode。

**让 KsanaLLM 直接加载指定 Hugging Face checkpoint，复用 `KimiDeltaAttention -> KdaAttentionLayer -> KDA AOT CUDA kernel` 原生链路，在 NVIDIA H20 上以 BF16 支持 TP1/TP2 推理；TP1 完成单请求最小生成，TP2 完成单请求与 32 并发，并在统一 EvalScope 配置下使 GSM8K 得分与 vLLM 或 SGLang 参考后端相差不超过 1 个百分点。**

### C. 非目标（non_goals）

- 不兼容 Kimi-Linear Base checkpoint 或其它未明确列出的 Kimi 模型变体
- 不支持量化 checkpoint、非 BF16 权重或 `TP` 为 1/2 之外的并行规格
- 不支持 Ascend、昆仑等非 NVIDIA 后端
- 不新增 prefix cache 能力，不做 1M 长上下文专项验收
- 不设吞吐、TTFT、TPOT 等性能优化目标
- 不修改模型仓库自带 chat template/tokenizer 行为
- 不引入运行时 Python `fla-core` 依赖

### D. 影响面（impact_surface）

- 配置与架构识别：`csrc/configure/model_config.{h,cpp}`、`csrc/model_loader/config_parser/`、`csrc/models/base/model_arch.cpp`
- 模型与运行时注册：`csrc/models/kimi_linear/`、`csrc/runtime/model_instance.cpp`
- BF16/TP 权重加载：`csrc/models/kimi_linear/kimi_linear_weight_loader.{h,cpp}`、`csrc/model_loader/weight_loader/`
- 混合注意力前向：`csrc/models/kimi_linear/kimi_linear_model.{h,cpp}`、`csrc/modules/attention/kimi_delta_attention.{h,cpp}`
- KDA layer 与 NVIDIA kernel：`csrc/layers/kda_attention_layer.h`、`csrc/layers/nvidia/kda_attention_layer.cpp`、`csrc/kernels/nvidia/kda_kernel_wrapper.{h,cpp}`、`3rdparty/LLM_kernels/csrc/kernels/nvidia/kda/`
- KDA 状态布局与请求生命周期：`csrc/cache_manager/cache_layout/kda_cache_layout.h`、`csrc/cache_manager/mamba_cache_manager.{h,cpp}`、`csrc/executor/inflight_resource.{h,cpp}`
- 构建与验证：`csrc/models/CMakeLists.txt`、相关 config/weight/layer/kernel/cache 单测，以及 EvalScope GSM8K 端到端验证配置
- serving API 与通用调度策略沿用现状，不新增对外协议或 scheduler 行为

### E. 行为不变量（invariants）

- 指定 checkpoint 的 27 个 decoder layer 必须由配置完整且无重叠地划分为 20 个 KDA 层和 7 个 full-attention/MLA 层；任何层不得静默走错误注意力实现
- `model_type=kimi_linear` 必须路由到独立模型、配置和权重加载路径；未知 KDA 权重名或不支持配置必须明确失败，不得静默忽略或回退到 MLA/其它模型
- 同一请求的 KDA recurrent/conv 状态须在 prefill 到 decode 间连续；不同请求的状态按 request 隔离，单请求与 32 并发均不得发生跨请求读写
- TP1 不切分的权重语义与 TP2 分片聚合后的权重语义一致；两种 TP 路径均不得遗漏、重复加载或错分 KDA、MLA、MoE 权重
- 单张 H20、TP1、BF16 必须能加载同一 checkpoint 并完成至少一次最小文本生成；该路径不承担 GSM8K 或并发验收
- H20 x 2、TP2、BF16 下，单请求及 32 并发的 GSM8K 得分均须与同配置参考后端相差不超过 1 个百分点
- KsanaLLM 与参考后端须使用相同 checkpoint、EvalScope 数据/提示与解码配置、模型自带 chat template/tokenizer 和答案提取规则
- Kimi-Linear 专属注册和派发不得改变其它已支持模型的配置解析、权重加载与前向行为

### F. 功能分支（functional_branches）

- 配置成功路径：识别 `KimiLinearForCausalLM` / `model_type=kimi_linear`，解析 MoE、MLA 和 `linear_attn_config`
- TP 路径：TP1 完整权重装载与最小生成；TP2 按 KDA/MLA/MoE 各自维度切分并完成端到端推理
- 混合层路径：`kda_layers` 进入 KDA Module，`full_attn_layers` 进入 full-attention/MLA，dense 首层与后续 MoE 层按配置派发
- KDA 前向路径：短序列 prefill、分块 prefill 与逐 token decode 均更新并消费正确的请求状态
- 请求路径：单请求完成 prefill/decode；32 并发请求独立分配、使用和释放 KDA 状态
- 失败路径：非 BF16/量化、非 NVIDIA、非法或重叠 layer 列表、不支持的 TP size、未知权重后缀均返回明确错误
- 对齐路径：TP2 分别以单请求和 32 并发运行完整 GSM8K test split，并与一个支持该 checkpoint 的 vLLM 或 SGLang 基线对比

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 用目标 checkpoint 的 `config.json` 运行配置解析测试，并注入缺字段、越界/重复/重叠 layer、量化和不支持 TP size 等非法配置
  expect: 合法配置得到 27 层、20 KDA + 7 full-attention 的完整划分；非法配置在加载前返回可定位错误
  covers: 配置成功路径、失败路径、混合层划分不变量
  check_type: unit
- id: T02
  scenario: 对目标权重命名与 shape 分别执行 TP1/TP2 权重加载测试，覆盖 KDA 投影/卷积/状态参数、MLA、dense/MoE expert/shared expert 与 lm_head
  expect: TP1 保留完整张量，TP2 按声明维度切分且两 rank 覆盖完整权重；未知 KDA 后缀明确失败
  covers: TP 路径、权重完整性不变量、未知权重失败路径
  check_type: unit
- id: T03
  scenario: 构造同时含 KDA/full-attention 层的模型输入，覆盖短序列 prefill、跨 KDA chunk 边界的 prefill 和连续 decode
  expect: 每层只调用配置指定的注意力实现；`KimiDeltaAttention -> KdaAttentionLayer -> KDA AOT kernel` 各路径成功执行，状态跨 prefill/decode 连续
  covers: 混合层路径、KDA 前向路径、注意力派发与状态连续性不变量
  check_type: unit
- id: T04
  scenario: 对相同确定性 prompts 分别串行运行与 `concurrency=32` 运行，并穿插不同输入长度、完成和释放顺序
  expect: 每个请求的输出与其串行结果一致；请求完成后状态可回收复用，且无跨请求污染、越界或 use-after-free
  covers: 请求路径、并发状态隔离不变量
  check_type: sandbox
- id: T05
  scenario: 在单张 H20 上以 TP1/BF16 加载完整目标 checkpoint，沿现有服务或推理入口提交一个最小确定性生成请求
  expect: 模型启动且至少一个请求生成完成，无 OOM、kernel 加载失败或运行时 `fla-core` 依赖
  covers: TP1 路径、TP1 最小生成不变量、资源高风险
  check_type: sandbox
- id: T06
  scenario: 在 H20 x 2、TP2/BF16 上，以统一 EvalScope 配置对 KsanaLLM 和选定参考后端执行 GSM8K 完整 test split，KsanaLLM 使用单请求模式
  expect: 两端均无失败样本，KsanaLLM GSM8K 得分与参考后端绝对差不超过 1 个百分点
  covers: 对齐路径、TP2 单请求正确性不变量
  check_type: sandbox
- id: T07
  scenario: 保持 T06 的模型、数据和解码设置不变，将 KsanaLLM 请求并发设为 32 后重跑 GSM8K
  expect: 无失败请求或状态串扰；GSM8K 得分与同配置参考后端绝对差不超过 1 个百分点
  covers: 对齐路径、32 并发请求路径、并发正确性不变量
  check_type: sandbox
- id: T08
  scenario: 运行受影响的 cache、runtime、KDA 及模型测试，并选取复用公共路径的既有模型做加载/前向回归
  expect: 既有测试全部通过，非 `kimi_linear` 模型行为不变
  covers: 现有模型不回归不变量
  check_type: unit

### H. 资源/硬件约束（resource_constraints）

- 目标 checkpoint 索引声明 BF16 权重大小为 `98,245,528,576` bytes（约 91.5 GiB），TP1 在 96 GB H20 上仅有很小运行时显存余量
- TP1：单张 H20，仅验收完整 checkpoint 的最小单请求生成；不跑 GSM8K 或并发
- TP2：H20 x 2，承担单请求、`concurrency=32` 和完整 EvalScope GSM8K 验收
- KDA 走 NVIDIA 原生 C++/CUDA 与 AOT kernel；运行时不得依赖 Python `fla-core`
- EvalScope 与参考后端环境须记录版本、启动参数和完整评测配置，以便复现 1 个百分点阈值

### I. 回退方案（rollback）

- 不增加运行时功能开关；优先撤销 `kimi_linear` 的架构映射、配置/权重工厂和 `ModelInstance` 注册后重新部署，使该 checkpoint 明确返回“不支持模型”
- 回退 standalone Kimi-Linear 模型代码时保留已有消费者仍使用的共享 KDA layer/kernel/cache 基础设施，避免连带影响 Kimi-K3 等模型
- 若变更修改了共享 KDA 接口，须将调用方、AOT artifact 与测试同步回退到同一 ABI 版本后再部署

### J. 风险备注（risk_notes）

- TP1 显存风险高：权重约 91.5 GiB，单张 96 GB H20 留给 CUDA context、allocator、workspace、KDA 状态和输出 buffer 的空间有限，最小生成仍可能 OOM
- KDA AOT artifact 与 H20 架构、CUDA/toolchain 或 wrapper ABI 不一致会在加载或首次 launch 时失败，普通 CPU 单测无法覆盖
- 32 并发会放大 per-request recurrent/conv 状态的分配、释放与复用错误，可能表现为结果串扰而非显式崩溃
- vLLM/SGLang、EvalScope 版本或解码/答案提取配置差异会改变 GSM8K 分数；未固定环境时“1 个百分点”不可复现
- KDA layer/kernel/cache 是共享能力；standalone Kimi-Linear 的适配若改动共享接口，可能回归 Kimi-K3 或其它线性注意力模型

### K. 需要人确认的点（待确认清单）

- [x] [?] 完整验收选用 vLLM，并在验证前固定实际可用版本——用户已确认
- [x] [?] EvalScope 版本与最终配置（shot 数、解码参数、答案提取规则等）在 `/ai-design` 固定；完整 GSM8K test split、两端完全同配置、不改 chat template——用户已确认
- [x] [?] 若 TP1 最小生成因显存不足失败，当前不引入 CPU offload，OOM 视为验收失败并重新评估范围——用户已确认
- [x] [AUTO?] TP1 smoke 使用模型 README 的最小问答 prompt、greedy decoding、`max_new_tokens=16`，不承担正确性评分——用户已确认采用默认
