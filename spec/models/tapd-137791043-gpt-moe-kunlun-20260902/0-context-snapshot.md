## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：3
- 关键结论数：5；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- ai_docs/code_wiki/10. 模型权重加载.md — 相关原因：本需求核心是权重加载适配 — 结论摘要：加载走 load/process custom method 注册模式，公共逻辑可复用，模型自有 method 单独适配。
- ai_docs/code_wiki/8.1. 模型框架与实现.md — 相关原因：模型 forward 编排与 layer 装配 — 结论摘要：decoder 层由 model.cpp 用 NormType/PositionEncoding 等 RunConfig 驱动装配。
- ai_docs/code_wiki/10.1. 加载流程与多格式.md — 相关原因：model.bin(PyTorch) 与 safetensors 多格式加载 — 结论摘要：支持 PyTorch bin 格式，PostProcess 做 dtype 转换。

## B. 关键结论（供 go 编码遵守）【必填】
- gpt_moe 是 GPT-2 式 MoE，与 Qwen 的 RoPE/RMSNorm/SwiGLU 三点均不同；不要按 Qwen 路径想当然复用（learned-absolute pos + 真 LayerNorm + 非门控 GELU 专家）。
- KUNLUN 新增分支一律以 `activation_function` / `PositionEncoding` 值门控，命中才走新路径，保证 NVIDIA 与既有模型零回归（对齐 [[gpt-moe-kunlun-gaps]] 的三处缺口）。
- 加载侧只动 gpt_moe 自有 config 解析与 custom weight method；公共加载逻辑复用，不改注册框架。
- MoE 权重命名端到端对齐：模型侧把 up_proj 改名 gate_proj 喂 mlp_gate_up_proj，非门控路径 FC1 维度是 I 不是 2I。
- LayerNorm 无 bias（weight-only 仿射），KUNLUN layernorm_layer 已支持 bias=nullptr，回归确认即可，无需新算子。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- experts_topk — 假设：2（KsanaLLM 默认，config/权重均无法推） — 影响：若 checkpoint 实际非 2，推理结果系统性偏差。
- KUNLUN 非门控 GELU MoE 数值参考 — 假设：以 NVIDIA gelu MoE 路径为对拍基准 — 影响：若两端 GELU 近似实现差异大，容差需放宽或定位内核。

## D. 供 review 核对的约束清单【必填】
- [约束1] `gpt_moe_config_parser.cpp` 读 head 数必须用 config.json 真实 key `n_head`（当前误用 `n_heads` 回退 8）。
- [约束2] KUNLUN MoE gelu 路径 FC1 输出维度 = moe_intermediate_size（I），非 2I；不得复用 swiglu 的 XpuSwiglu。
- [约束3] KUNLUN emb_lookup 在 LEARNED_ABSOLUTE 下必须叠加 pos_weight_[position]，不能只做 token 查表。
- [约束4] KUNLUN attention 在 LEARNED_ABSOLUTE 下必须等价 no_rope（不加载/不施加 cos_sin_cache）。
- [约束5] tie_word_embeddings=true：lm_head 必须复用 embed_tokens，不得额外分配。
- [约束6] NVIDIA 后端路径不得因本次改动改变语义（新增分支以枚举值门控）。

<!-- [design 补充] 见 1-change-plan.md：三处 KUNLUN 缺口定位到具体行；basic 级 XpuGatedGelu(gated=nullptr) 可复用为 MoE GELU 的底层内核，避免从零写 kernel。 -->
