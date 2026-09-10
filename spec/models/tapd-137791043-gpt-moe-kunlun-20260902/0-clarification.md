---
spec_version: "1"
spec_type: change
id: "tapd-137791043-gpt-moe-kunlun-20260902"
status: draft
subdomain: models
cross_subdomains: []
complexity: L
work_type: feature
---

### A. 工作类型（work_type）
`feature` — 功能实现：让 KsanaLLM 在 KUNLUN（昆仑芯 P800 / XPU）平台上支持 `gpt_moe` 模型的**权重加载**与**推理**。

### B. 目标（goal）
KsanaLLM 已有 `csrc/models/gpt_moe/` 脚手架（config / config_parser / model / weight_loader）且已注册进框架，但从未在 KUNLUN 上跑通。经权重与代码比对，`gpt_moe` **并非** Qwen2/3-MoE 的近亲：它是 GPT-2 家族的 MoE 变体——**learned absolute position embedding**（非 RoPE）、**真 LayerNorm**（带均值中心化，非 RMSNorm）、**fused QKV（W_pack）**、**非门控 GELU 专家 MLP**（非 SwiGLU 的 gate+up 双投影）。

因此工作分两块：
1. **加载侧**：修正 `gpt_moe` 自有 config 解析与 custom weight method 的若干缺陷，使权重张量正确落位（公共加载逻辑基本可复用，只动 custom method 与 config 解析）。
2. **KUNLUN 推理侧**：补齐三个 KUNLUN 后端算子缺口——非门控 GELU 专家路径、learned absolute position embedding 的 emb-lookup、以及 learned-absolute 场景下 attention 不得误加 RoPE。

**统一结论：让 gpt_moe（GPT-2 式 MoE：绝对位置编码 + LayerNorm + 非门控 GELU 专家）在 KUNLUN 上正确加载并前向，NVIDIA 侧行为不回归。**

### C. 非目标（non_goals）
- 不改 Qwen2/3-MoE、不改 NVIDIA 后端既有正确路径的语义（仅在必要处扩展分支）。
- 不做量化 / TP>1 的专项调优（首版以 `tensor_para_size=1`、FP16 为准，example yaml 已如此配置）。
- 不引入训练侧改动。

### D. 影响面（impact_surface）
- 加载与配置：`csrc/models/gpt_moe/gpt_moe_config_parser.cpp`、`csrc/models/gpt_moe/gpt_moe_config.h`、`csrc/models/gpt_moe/gpt_moe_weight_loader.cpp`、`csrc/models/gpt_moe/gpt_moe_model.cpp`
- KUNLUN 推理算子：`csrc/layers/kunlun/kunlun_moe_layer.cpp`、`csrc/kernels/kunlun/moe_kernel_wrapper.cpp`、`csrc/layers/kunlun/emb_lookup_layer.cpp`、`csrc/layers/kunlun/attention_layer.cpp`
- 公共编排参考（不一定改）：`csrc/models/common/common_model.cpp`、`csrc/modules/basic/moe.cpp`、`csrc/layers/base_moe_layer.h`、`csrc/layers/moe_layer_factory.cpp`
- 部署样例：`examples/ksana_llm_gpt_moe_kunlun.yaml`

### E. 行为不变量（invariants）
- E1：加载后 `head_num=12`、`num_experts=8`、`experts_topk=2`、`moe_intermediate_size=1536`、`hidden_size=768`、`num_layers=12`（与 model.bin 张量形状及 config.json 一致）。
- E2：专家 MLP 走**非门控 GELU**（FC1: `[I,H]` 单投影 → GELU → FC2: `[H,I]`），FC1 输出维度为 `I=1536` 而非 `2I`。
- E3：位置编码为 **learned absolute**——token embedding 与 `model.embed_positions.weight[pos]` 相加；attention 阶段**不施加** RoPE。
- E4：归一化为**真 LayerNorm**（减均值 + 方差归一 + weight 仿射，**无 bias**），非 RMSNorm。
- E5：`tie_word_embeddings=true`，lm_head 复用 `embed_tokens`。
- E6：NVIDIA 后端对 gpt_moe 及所有既有模型的输出不因本次改动而变化。

### F. 功能分支（functional_branches）
- F1：MoE 激活函数分支——`activation_function=="gelu"` → 非门控 GELU 路径；`"swiglu"`（既有 Qwen）→ 原门控路径。KUNLUN 侧当前**只有** swiglu 分支，需新增 gelu 分支。
- F2：位置编码分支——`PositionEncoding::LEARNED_ABSOLUTE` 时 KUNLUN emb-lookup 需叠加位置向量；attention 需归入"不加 rope"路径。
- F3：LayerNorm 分支——`NormType::LAYERNORM` 且 bias 指针为 `nullptr` 时走无 bias 的真 LayerNorm（KUNLUN 已支持，需回归确认）。
- F4：fused QKV 拆分——`W_pack[3H,H]` 按 TP 切分为 q/k/v（MHA 下各 1/3）。

### G. 建议测试点（suggested_tests）
- id: T01
  scenario: 用 `gpt_moe_config_parser` 解析目标 config.json
  expect: `head_num==12`（当前读错 key "n_heads" → 回退 8），`num_experts==8`、`experts_topk==2`、`moe_intermediate_size==1536`
  covers: E1 / F4
  check_type: unit
- id: T02
  scenario: KUNLUN MoE 层在 `activation_function=="gelu"` 下前向
  expect: FC1 输出维度 `=I` 且经 GELU（非 swiglu），数值与参考实现（NVIDIA gelu MoE 路径）在容差内一致
  covers: E2 / F1
  check_type: unit
- id: T03
  scenario: KUNLUN emb-lookup 在 LEARNED_ABSOLUTE 下前向
  expect: 输出 = token_emb + pos_emb[position]，与 NVIDIA 侧一致；position 递增正确
  covers: E3 / F2
  check_type: unit
- id: T04
  scenario: KUNLUN attention 在 LEARNED_ABSOLUTE 下前向
  expect: 不施加 RoPE（等价 no_rope），与 NVIDIA gpt_moe 输出在容差内一致
  covers: E3 / F2
  check_type: unit
- id: T05
  scenario: 端到端：KUNLUN 加载 `/data1/models/gpt_moe_256_12layers_260724/` 并做一次前向/短文本生成
  expect: 无 shape/加载报错，logits 有限且与 NVIDIA 后端同输入结果在容差内一致
  covers: E1~E6
  check_type: manual

### H. 资源/硬件约束（resource_constraints）
- 需 KUNLUN（XPU）容器/设备做真机验证；编码环境仅能做编译/语法级自检。
- 首版 `tensor_para_size=1`、FP16；权重源为 float32 的 `model.bin`（PyTorch 格式，非 safetensors），加载后 PostProcess 转 weight_data_type。

### I. 回退方案（rollback）
- KUNLUN 新增分支均以 `activation_function` / `PositionEncoding` 值为条件门控，不命中即走原路径；出问题可仅回退 `csrc/layers/kunlun/`、`csrc/kernels/kunlun/` 与 `csrc/models/gpt_moe/` 的本次改动，不影响其它模型与 NVIDIA 后端。

### J. 风险备注（risk_notes）
- R1：`experts_topk` **无法从权重形状推断**，config.json（openai-gpt 基座）也无 `num_experts_per_tok`/`topk` 字段；当前取 KsanaLLM gpt_moe 解析器默认值 `2`（见 §K 已确认）。若 checkpoint 训练时用的不是 2，推理结果会系统性偏差——需 checkpoint 属主最终确认。
- R2：KUNLUN MoE 非门控 GELU 路径为**新增**，`moe_kernel_wrapper.cpp` 现无 MoE 级 GELU wrapper（basic 级 `XpuGatedGelu(gated=nullptr)` 存在），FC1 维度从 `2I` 改 `I` 涉及 buffer 尺寸/分支，易与既有 swiglu 路径耦合出错。
- R3：`gpt_moe_model.cpp` 构造 MoE 用的权重名是 `.mlp.experts.gate_proj.weight`（把 up_proj 改名成 gate_proj 喂入），命名与 Qwen 的 `up_gate_proj` 不同，加载/推理两侧命名必须端到端对齐，否则查权重失败。
- R4：learned-absolute 在 NVIDIA 侧"恰好正确"（无匹配分支自然跳过 rope），KUNLUN 侧需显式处理，两后端实现路径不对称，回归时须双端对拍。

### K. 需要人确认的点（待确认清单）
- [x] [BLOCK] `experts_topk` 取值？ → 取 **2**（依据：config.json 为 openai-gpt 基座，无 `num_experts_per_tok`；`GptMoeConfigParser` 与 `PrepareGPTMoEAttributes` 均默认 topk=2；gate 权重 `[8,768]` 仅能推出 num_experts=8，无法推 topk。除非 checkpoint 属主另行指定，采用默认 2）（由 clarify 分析查实）
- [x] [BLOCK] 归一化是 LayerNorm 还是 RMSNorm？ → **真 LayerNorm（无 bias）**（依据：config.json 用 `layer_norm_epsilon=1e-5`（LN 约定，非 `rms_norm_eps`），model_type=`openai-gpt`（GPT-2 用 nn.LayerNorm 带均值中心化）；KsanaLLM `gpt_moe_model.cpp::GetModelRunConfig` 已置 `NormType::LAYERNORM` 且 decoder 以 "layernorm" 构造；model.bin 无 bias 张量 → 无 bias 仿射）（由 clarify 分析查实）
- [x] [?] `experts_topk` 取值确认 → **2**，用户已确认使用默认值，无需再向 checkpoint 属主核实（2026-09-02 会话确认）
- [ ] [AUTO?] 首版是否只需支持 `tensor_para_size=1` + FP16？（AI 倾向：是，example yaml 已如此）
