# Qwen4-Exp (Qwen3.8-Flash-Next-FP8) 结构特点分析

> **归属**：Qwen4-Exp / Qwen3.8-Flash-Next-FP8 适配任务（TAPD story 1070131059137943216）
> **产出**：2026-09-09（承接 `1-change-plan.md` 与 `4-reviews/kernel-diff-t10-gdn-t11-qsa.md`）
> **数据来源标记**：
> - `[ckpt]` = 实测 `/data1/models/Qwen3.8-Flash-Next-FP8/config.json` + `model.safetensors.index.json`（2026-09-09）
> - `[sglang]` = sglang PR#36497 分支 `9b2aee2283` 代码（`/data1/xingjinglu/sglang/python/sglang/srt/models/qwen4_exp.py` 等）
> - `[review]` = 4-reviews kernel-diff 判定结论；`[plan]` = 1-change-plan + 2-handoff-manifest 阶段状态
> - `[paper]` = 官方设计报告 arXiv:2608.30320《On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability》（Qwen Team 2026-08-26，github QwenLM/Qwen3.8-Flash-Next/tech_report.pdf）
> - `[Q卡]` = Qwen/Qwen3.8-Flash-Next（-FP8）模型卡；`[HF-trf]` = transformers main `models/qwen4_exp/` 源码

---

## 0. 摘要

Qwen3.8-Flash-Next-FP8 是 Qwen4 架构的 preview 版（HF `Qwen4ExpForConditionalGeneration`，`model_type=qwen4_exp`），承接 Qwen3-Next（GDN 线性注意力 + MoE）并叠加三大新特性：**hyper_connection（4 路 gated residual）**、**PLE（prior-token lookup embedding，ngram 表）**、**QSA（Qwen sparse attention indexer）**，外加 **MTP 单层自回归预测**。与 Qwen3-Next-80B-A3B 是不同模型，不可混用参考实现。

语言侧关键数字 `[ckpt]`：48 层（36 linear_attention + 12 full_attention 交错），hidden 2560，hc 4 路（hc_dim=10240），MoE 512/10，PLE 表 128 shard fp8 ≈ 51GB，全量权重 131 safetensors ≈ 185.5GB 存储。

**参数官方口径 `[paper][Q卡]`**：主干（不含 n-gram 表）125B + PLE n-gram 表 ~51B + MTP 1 层 ~4B；激活 ~6B/token。主干+表 = 176B（与 [plan] 早期口径一致）。bf16 版整仓 ≈360GB，FP8 版 ≈185.6GB。

交付范围见 `0-clarification.md`（本期不含 VLM forward）。

---

## 1. 模型定位与命名

| 项 | 值 | 来源 |
|:---|:---|:---|
| HF class | `Qwen4ExpForConditionalGeneration` | [ckpt] |
| model_type | `qwen4_exp`（text_config 内 `qwen4_exp_text`） | [ckpt] |
| 本地路径 | `/data1/models/Qwen3.8-Flash-Next-FP8` | — |
| 易混模型 | `Qwen3-Next-80B-A3B`（Qwen3 preview，HF `Qwen3NextForCausalLM`） | [plan] |
| 词表 | 248320（无 tied embedding） | [ckpt] |
| 参数量 | 主干 125B（不含 PLE 表）+ PLE 表 ~51B + MTP ~4B；激活 ~6B/token；主干+表=176B | [paper][Q卡] |

config.json 顶层结构：`text_config`（语言）+ `vision_config`（视觉）+ `quantization_config`（fp8）+ `architectures`。权重 131 个 safetensors，152089 个 key，`total_size=185.5GB`。

---

## 2. 语言模型配置真值表（实测 config.json）

### 2.1 总体几何

| 参数 | 值 | 备注 |
|:---|:---|:---|
| hidden_size | **2560** | 单路；hc 4 路后残差流宽 10240 |
| num_hidden_layers | 48 | 36 linear + 12 full |
| full_attention_interval | 4 | 第 3,7,11,…,47 层 full（0-based），余 36 层 linear |
| max_position_embeddings | 262144 | |
| num_attention_heads / num_key_value_heads | 24 / 2 | full-attn GQA |
| head_dim | 256 | |
| partial_rotary_factor | 0.25 | 每头仅 64 dim 做 RoPE |
| rope_theta | 10_000_000 | mrope interleaved，section [11,11,10] |
| rms_norm_eps | 1e-6 | |
| attention_bias / attention_dropout | False / 0.0 | |
| output_gate_type | sigmoid | attn 输出门控类型（无独立 gate 权重 tensor） |
| dtype | bfloat16 | 存储主 dtype（fp8 见 §2.3） |

### 2.2 三大新特性参数

| 参数 | 值 | 含义 |
|:---|:---|:---|
| hc_count | 4 | hyper_connection 残差路数 |
| hc_lowrank | 320 | mix 门控中间秩 |
| ngram_size / heads_per_ngram | 3 / 8 | PLE 历史 token 数 / 每 ngram 阶 head 数 |
| ngram_vocab_size_base | 20_000_000 | 每 head 词表基数 |
| split_ngram_parts | 128 | PLE 表切分数（checkpoint 直接分 128 片存） |
| make_ngram_vocab_size_divisible_by | 128 | |
| ple_embed_dim | 2560 | PLE 输出宽（= 16 head × 160） |
| ple_conv_kernel_size | 4 | PLE conv1d 核宽 |
| ple_layer_ids | [2] | **1-based** → 实际挂 HF `layers.1`（0-based），见 §6.4 |
| indexer_budget | 2048 | QSA 每层 top-k 预算 |
| indexer_compress_ratio | 4 | QSA key 池压缩比 |
| indexer_n_heads / indexer_kv_heads | 4 / 1 | indexer 用 MQA 几何 |
| indexer_head_dim | 128 | |

### 2.3 MoE 与量化

| 参数 | 值 |
|:---|:---|
| num_experts / num_experts_per_tok | 512 / 10 |
| moe_intermediate_size / shared_expert_intermediate_size | 640 / 640 |
| norm_topk_prob | True |
| mlp_only_layers | 无（48 层全 MoE，无 dense 层） |
| 量化 | ModelOpt fp8，activation_scheme=dynamic，weight_per_tensor=False，**block_size [128,128]**，每张量附 `weight_scale_inv` |
| 不量化白名单（modules_to_not_convert） | embed_tokens、lm_head、hyper_connection_mixer、各层 `attn_hyper_connection` / `mlp_hyper_connection`、linear_attn 相关（见 §6.5 实测分布） |

### 2.4 MTP 配置

`text_config.mtp`：`{hybrid: True, layer_types: ["full_attention"], num_hidden_layers: 1, mtp_use_hidden_state_from_layer: None, rope_theta: 10_000_000}` `[ckpt]`。主模型最后 1 层 hidden 供 MTP 捕获（`[sglang] Qwen4ExpModel` 内 `_is_layer_to_capture` + `aux_hidden_states`）。

### 2.5 layer_types 实况

config 显式给出 48 项 `layer_types`：每 4 层一组 `[linear, linear, linear, full]`。代码层不再靠 `full_attention_interval` 推算（属性存在，但 checkpoint 已展开）。full 层 id = 3,7,11,…,47；linear 层 = 其余 36 个。

---

## 3. 权重图盘点（实测 safetensors index）

### 3.1 命名前缀树

```
lm_head.weight                                      [248320, 2560]      bf16  顶层（main 与 mtp 共享）
model.language_model.embed_tokens.weight            [248320, 2560]      bf16
model.language_model.hyper_connection_mixer.        hc_norm / input_mix_weight_down / input_mix_weight_up   [顶层混合器，无 combine]
model.language_model.layers.<0..47>.
├─ linear_attn.*       (36 层: id ∉ 3+4k)
│    conv1d.weight / in_proj_qkv.weight / in_proj_z.weight /
│    in_proj_a.weight / in_proj_b.weight / out_proj.weight / norm.weight
│    A_log / dt_bias                      (标量参数, fp32)
├─ self_attn.*         (12 层: id ∈ 3+4k)
│    q_proj / k_proj / v_proj / o_proj .weight    (各自独立, 无打包)
│    q_norm.weight / k_norm.weight
│    indexer.index_qk_proj.weight / indexer.k_layernorm.weight / indexer.q_layernorm.weight
├─ ple.*              (仅 layer 1)
├─ attn_hyper_connection.*   hc_norm / input_mix_weight_down / input_mix_weight_up / block_inject_weight
├─ mlp_hyper_connection.*    同上 4 件
└─ mlp.*
     gate.weight (router) / shared_expert_gate.weight
     experts.<0..511>.{gate_proj,up_proj,down_proj}.weight (+ .weight_scale_inv)
     shared_expert.{gate_proj,up_proj,down_proj}.weight
mtp.* (MTP 专属, 仅 8 个非层 tensor + 1 层)
     pre_fc_norm_embedding.weight / pre_fc_norm_hidden.weight
     fc_embedding.weight / fc_hidden.weight
     hyper_connection_mixer.* (3 件)
     layers.0.self_attn.* (+ indexer) / attn_hyper_connection.* / mlp_hyper_connection.* / mlp.*
model.visual.*  (333 keys, 27 ViT block + patch_embed/pos_embed/merger)
```

### 3.2 分层实测统计

| 组件 | 计数 | 说明 |
|:---|:---|:---|
| linear_attn.out_proj | 36 | 36 个 linear 层全套齐 |
| self_attn.q_proj | 13 | 12 full 层 + mtp 1 层 |
| self_attn.indexer.index_qk_proj | 13 | 12 + mtp，**每个 full 层都有 QSA indexer** |
| attn_/mlp_hyper_connection 各 4 tensor | 48×2 | 每层各一实例 |
| mlp.gate | 48(+1 mtp) | router 权重名是 `gate`，全库无 "router" 字样 |
| mlp.experts.* | 147456 | 512 exp × 48 层 × 6 tensor（3 proj × weight/scale_inv） |
| mlp.shared_expert.* | 144 | 48 层 × 3 proj，无 scale → **bf16** |
| ple.ple_embedding | 132 | 128 shard + weight_scale + layer_multipliers + ngram_heads_vocab_sizes + ngram_heads_offsets |

### 3.3 FP8 / bf16 实测分布

| 子系统 | dtype | 证据 |
|:---|:---|:---|
| experts gate/up/down_proj | fp8 E4M3 + `weight_scale_inv` | 每 proj 有 scale_inv tensor |
| mlp.gate（router） | **bf16** | 无 scale_inv |
| shared_expert 三 proj / shared_expert_gate | **bf16** | 无 scale_inv |
| linear_attn 全套（含 in_proj_qkv 等） | **bf16** | 无 scale_inv |
| hyper_connection 全部 | **bf16** | 无 scale_inv；且 4 层模型级/层级 HC 全卡 replicated，无 TP 切分（[plan]） |
| PLE proj / norm / conv | bf16 | 无 scale_inv |
| PLE 表 ngram_embedding | **fp8 × 128 shard** + 单 `weight_scale` | `shard_N.weight` [2500012, 160] × 128 → 合并 [~320M, 160] ≈ 51GB（[plan] 实测） |
| embed_tokens / lm_head | bf16 | 白名单 |
| full-attn self_attn 全套（q/k/v/o_proj、q/k_norm、indexer 3 权重） | **bf16** | 白名单 65 + 13 项 |
| vision 塔 / mtp 的 fc 与融合层 | **bf16** | 白名单（112 / 4 项） |
| routed experts 与 PLE 表 | **fp8** | 全仓唯二量化对象 |
| A_log / dt_bias | fp32 | sglang mamba_ssm_dtype=float32 |

**结论（白名单全量 943 项实测）`[ckpt]`**：除 routed experts（gate/up/down + scale_inv）与 PLE n-gram 表外，仓库全部模块保持 bf16——HC、GDN linear_attn、full-attn（含 QSA indexer）、router `mlp.gate`、shared_expert、embed/lm_head、vision、MTP 融合层均在排除名单。

### 3.4 结构要点

- **无 `model.language_model.norm`（无最终 RMSNorm）** `[ckpt]`：48 层输出 4 路残差流 [10240] 直接进顶层 `hyper_connection_mixer.mix` 归并为单路 [2560] 再 lm_head。
- **每层无 input_layernorm / post_attention_layernorm** `[ckpt]`：归一化职能全在 HC 的 `hc_norm`（Gemma 式）与 attn 内部 q/k_norm。
- **router 权重名 = `mlp.gate.weight`**：sglang 侧 Qwen3_5MoE → `Qwen2MoeSparseMoeBlock` 语义，无独立 "router" key。
- `mtp.layers.0` 无 ple（`ple_layer_ids=[]`）`[sglang]`。

---

## 4. 层块数据流（sglang forward 时序）

```
embed_tokens → [T, 2560]
   │   (Qwen4ExpModel.forward, [sglang] qwen4_exp.py L1690-1720)
   ▼
for layer in layers[0..47]:
   1. （可选）PLE 注入 — 仅 layer 1（ple_layer_ids 1-based）:
      ple_query = hidden[10240] + residual
      hidden += ple(ple_query)                 # 见 §6.4
      [sglang] L1332-1350 (Qwen4ExpLayerExtensionMixin)
   2. attn_hc.mix:    hidden, residual = attn_hyper_connection.mix(hidden[10240])
      → 4 路门控加权混合出单路 [2560] 给 attention 块；同时携带 4 路 residual
   3. attention 块（按 layer_types 分派）:
      linear 层 → Qwen3_5GatedDeltaNet（GDN, 无 KV cache, conv1d 状态）
      full 层   → Qwen3_5AttentionDecoderLayer + QSA indexer 稀疏 MQA
   4. attn_hc.combine: hidden = attn_hyper_connection.combine(attn_out[2560], residual)
      → attn 输出按逐路注入系数加权写回 4 路残差流 [10240]
   5. mlp_hc.mix:    hidden, residual = mlp_hyper_connection.mix(hidden)
   6. MoE 块（512 exp top-10 + shared expert）
   7. mlp_hc.combine: hidden = mlp_hyper_connection.combine(moe_out, residual)  → [10240]
   [sglang] L1330-1368 + qwen3_5.py 的 attn/mlp stage
   （解码层在 qwen3_5 基类上删除了 input_layernorm/post_attention_layernorm/layer_communicator，
     attn 输出经 attn_tp_all_reduce 后进 combine）

最终: hidden[10240] → model.hyper_connection_mixer.mix → [2560] → lm_head
```

**注意两个方向相反的角色**：`mix` 在**块输入侧**把 4 路残差流压成单路喂给块；`combine` 在**块输出侧**把单路块输出按门控系数注入回 4 路残差流。`GatedResidual(use_combine=False)` 的顶层 mixer 只做 mix（模型出口归并），不携带残差 `[sglang] L1669, L1718`。

---

## 5. HyperConnection（4 路 gated residual）

- **结构** `[sglang] layers/hyperconnection.py::GatedResidual`，每层 2 实例（attn_hc、mlp_hc），每实例 4 tensor `[ckpt]`：`hc_norm.weight`（Gemma 式 RMSNorm，作用在 4 路 concat [10240]）、`input_mix_weight_down`（[10240]→低秩 320）、`input_mix_weight_up`（320→[10240]）、`block_inject_weight`。
- **mix（读门）**：每分支独立 RMSNorm（各带 gain γ_i）→ 4 路 concat [10240] → `input_mix_weight_down`（10240→320）→ SiLU → `input_mix_weight_up`（320→10240）→ sigmoid → 与 4 分支逐元素相乘后**取均值** → 单路 [2560]（论文 Eq.30，GR = Gated Residual）`[paper][HF-trf]`。
- **combine（写门）**：残差流 norm 后经 `block_inject_weight`（10240→4 标量）→ `2·sigmoid(·/hc_count)` → 逐路 `R_i ← R_i + g_i·block_out` 注入回 4 路 `[paper][sglang]`。
- 论文补充：推理/服务时 4 路残差流值域窄，可 **FP8 存储**（相对 bf16 减半带宽，几乎无损）；曾试"稀疏写"（只写门值最高的两路）变体，最终未用 `[paper]`。
- **hc_per_branch_norm=True**：每路分支独立 norm（Gemma 式 +1）。
- **权重全 bf16、全卡 replicated，无任何 TP 切分** `[plan]` —— 与 Ksana 现有 ColumnParallel 权重布局相反，是 HC 层加载/forward 独特点。
- 顶层 `hyper_connection_mixer`（模型级 1 实例，3 tensor，无 block_inject）负责最终出口归并。

Ksana 落点：`csrc/layers/nvidia/hyper_connection_layer.{h,cpp}`（Phase B1 已落地）+ fused CUDA 版 `qwen4_exp_hc_mix` / `hc_combine` 与未 fused 回退（B2，`InvokeCublasGemm x2` + 3 个 post-op kernel）`[plan]`。

---

## 6. 子系统逐个说明

### 6.1 GDN linear_attention（36 层）

- 权重（每层 9 tensor + 2 标量）`[ckpt]`：`conv1d.weight`（卷积核宽 4）、**打包布局** `in_proj_qkv.weight` / `in_proj_z.weight` / `in_proj_a.weight` / `in_proj_b.weight`、`out_proj.weight`、`norm.weight`、`A_log` / `dt_bias`（fp32，KD/KI 混合参数）。
- 几何：linear_num_key_heads=16、linear_num_value_heads=48、key/value head_dim=128、conv kernel=4 `[ckpt]`（比 Qwen3.5 同族 v_heads 更大）。
- 语义：Gated Delta Network SSM 线性注意力，无 KV cache；解码走 recurrent 状态（conv1d 状态 + A_log/dt_bias 衰减），prefill 走 chunk 化 FLA 六链。
- **Ksana 判定：完全复用 `GatedDeltaNetLayer`**（`csrc/layers/gated_deltanet_layer.h/cpp` + `gdn_kernel_wrapper`，Qwen3.5 已在生产用），模型层只需按 `layer_types` 分派，≈0 新 kernel `[review] T10 PASS`。
- 注意：Ksana 复用路径里权重需在 loader 端把 HF 打包的 qkvz/ba 解包（qwen3_5_moe loader 已有先例）。

### 6.2 QSA full_attention（12 层 + MTP 1 层）

- **12 个 full 层全部带 QSA indexer**（13 个 index_qk_proj）`[ckpt]`；`layer_types` 中无独立 `"qwen_sparse_attention"` 标签，config 有 indexer_* 参数即启用（`is_qwen_qsa` 路径）`[sglang] L1492-1503`。
- full-attn 本体：GQA 24/2 head_dim 256，partial RoPE 25%，q/k GemmaRMSNorm（`q_norm`/`k_norm`）。
- **indexer 权重（weight-free 的例外）**：`index_qk_proj`（hidden→[indexer_n_heads? 4 × 128]）、`q_layernorm`、`k_layernorm`。Indexer 对每层自己做「压缩 → top-k → 块索引展开」稀疏注意力，budget=2048、compress_ratio=4，MQA 几何（indexer_kv_heads=1）。
- **官方机制语义 `[paper][Q卡]`**：以微块（micro-block）粒度打分而非逐 token；每 query 预算 2048 token = 512 完整块（2048/compress 4）+ 最后一个不完整块的尾部 token；indexer 有**自己的 KV cache 通道**；预训练主干用 dense full-attention，continued-pretraining 阶段才换成 QSA，发布 checkpoint `layer_types` 仍写 `full_attention`，推理时由框架映射为稀疏注意力 `[HF-trf]`。
- **Ksana 判定：不可复用 `flash_sparse_mla_indexer_layer`（DSA）** `[review] T11 FAIL`——DSA 是 DeepSeek-V4 MLA 索引器（读 k_lora、带 weights）；QSA 是 fused-QK weight-free 索引器。需新建：
  - CUDA kernel（自 sglang 移植）：`qsa_fast_topk` / `average_pool_qsa_keys` / `expand_qsa_block_indices` / `qsa_mqa_prefill` / `qsa_mqa_decode`
  - C++ layer：`qsa_indexer_layer` + `qsa_mqa_attention_layer`
  - weight_loader：`index_qk_proj` / `k_layernorm` / `q_layernorm` 加载路径（当前只计数警告）
  - 这是 Phase C 最重单项 `[plan]`（C3 待办）。

### 6.3 PLE（prior-token lookup embedding，仅 layer 1）

- **位置**：`ple_layer_ids=[2]`（1-based）→ 挂在 **HF `layers.1`**（0-based），该层是 linear_attention 层 `[ckpt]`。代码内校验 `(layer_id+1) ∈ ple_layer_ids`。
- **作用**：用前序 token（ngram_size=3，看过去 2 token）做无位置历史查询：从超大 ngram 表取行，经门控+带状态 conv 注入残差流，给第 2 层提供 token 级记忆。
- **权重树**（`layers.1.ple.*`，全 bf16 除表）：`ple_embedding.ngram_embedding.shard_0..127.weight` [2500012,160] fp8 + `weight_scale` + buffers `layer_multipliers`[3] / `ngram_heads_vocab_sizes`[16] / `ngram_heads_offsets`[16]（i64，直接加载，不需重算 splitmix64/nextprime——那只是 ckpt 生成时用）；`key_proj` [10240,2560] / `value_proj` [2560,2560] / `norm_key`/`norm_query`/`norm_conv` / `conv1d`（depthwise, k=4, dil=3）`[plan]` 实测。
- **16 个 hash head**：8 个 n=2（`mix = t·m0^(t-1)·m1`）+ 8 个 n=3（再乘 `m2^(t-2)`），eos 段内重置；`ids = mix % head_size + offset`（i64）→ 查表 × scale → [2560] → key/value_proj → grouped RMSNorm(+1, group=2560) → gate=sigmoid(√|g|·sign g)·value → depthwise conv1d(state 9 列) → silu → gated+conv 输出 [10240] 加回 hidden `[plan]`。
- **forward 时序**（engine 集成要点 `[sglang]`）：
  1. `_prepare_ple_batch`：模型 forward 开始时按每个 request 历史构建 ngram context（qwen4_exp.py L134）
  2. 层循环内**提前一层的 prefetch**：进入 layer i 时对 layer i+1 的 PLE `start_prefetch`（host 侧 pinned 表 → 流式 prefetch 与计算重叠，L1690-1700）
  3. layer 1 forward 时同步查表+conv+gate 注入
  4. 层循环结束后 `_commit_ple_batch` 更新各 request 历史状态（L302, L1715）
  - 表可 offload pinned/file（`Qwen4ExpPinnedHostEmbedding`）；本任务不做 offload 版（`qwen4_exp_ple_table.py` 不在范围 `[plan]`）。
- **Ksana 状态**：真 `Qwen4ExpPLELayer` 已落地（`csrc/layers/ple_layer.{h,cpp}` + `qwen4_exp_ple` CUDA + `qwen4_exp_ple_triton` AOT，Phase B4v2）；`MergePleShards()` regex 拼 128 shard → 单表（G1 遗留：现每 rank 物化整表 ~51GB，TP>1 不可行，Phase C 需改 host 侧按本 rank 行切片，对齐 sglang `copy_ple_rows_to_tp_embedding` 行交集语义）`[plan]`。

### 6.4 MoE

- 每层 `mlp.*` `[ckpt]`：`gate.weight`（router，[2560,512]，bf16）、512 expert × {gate_proj, up_proj, down_proj}（fp8 blockwise [128,128]，每 proj 附 `weight_scale_inv`）、`shared_expert` 3 proj（bf16）、`shared_expert_gate.weight`（bf16）。
- 语义：top-10 softmax router + norm_topk_prob + shared expert（每层都走 shared，`shared_expert_gate` 产出门控强度）。
- inter 仅 640（窄 FFN × 512 专家摊薄），与 dense 层无关（本模型无 dense 层）。
- Ksana：MoE 侧结构等同 qwen3_5_moe 既有路径（FP8 blockwise 白名单一致），专家名/scale 布局一致，可走既有 loader 家族（`qwen3_5_moe_weight_loader` 已处理同类 fp8+scale_inv）。

### 6.5 顶层与 MTP

- 顶层：embed_tokens bf16 → 48 层 → 模型级 `hyper_connection_mixer.mix` → lm_head；**无 final norm**；lm_head 与 MTP **共享**（`mtp` 名下无 head tensor）。
- MTP（`qwen4_exp_mtp.py::Qwen4ExpForCausalLMMTP`）`[sglang]`：
  - 主模型捕获最后层 hidden（aux_hidden_states），MTP 输入 = `pre_fc_norm_embedding(embed)`（[2560]）+ `pre_fc_norm_hidden(hidden)`（[10240]）各自 norm 后经 `fc_embedding` / `fc_hidden` 相加（hc_count>1 的 `_fuse_residual_linear_shared` 路径；hc≤1 走 `fc(cat)` 标准融合，本模型不触发）
  - 单层 full_attention（带 QSA indexer）+ 完整双 HC（hc_count 继承主模型 4）+ MoE → 共享 lm_head logits
  - 推理为 speculative draft（1 层 next-token 预测）。

### 6.6 Vision 分支（范围外，仅记录）

`model.visual.*` 333 keys：patch_embed / pos_embed / 27 个 ViT block / merger；vision_config 含 temporal_patch_size、spatial_merge_size、deepstack_visual_indexes、video_preprocessor_config；mrope section [11,11,10] interleaved 服务图文视频。本期交付不含 VLM forward（`0-clarification.md`），Ksana 语言-only forward 需确认 `language_model_only` 配置位行为。

---

## 7. 易混点对照表

| 概念 | Qwen4-Exp 实况 | 易混淆对象 | 判定 |
|:---|:---|:---|:---|
| linear_attn | GDN（Gated DeltaNet），qwen3.5 同族 | Kimi KDA（`kda_attention_layer`，q_conv1d 三分开权重） | 用 GDN 家族，非 kda `[review]` |
| 稀疏索引器 | QSA（fused-QK、weight-free、MQA 几何） | DeepSeek V4 DSA（MLA、k_lora、带 weights） | 不可互用，需新建 QSA `[review]` |
| PLE | prior-token lookup + 门控 conv 注入残差（挂 layers.1） | longcat 的 speculative ngram（`n_gram_embedding.py::NgramEmbedding`，长上下文投机） | 完全不同结构，曾误移植后回滚 `[plan]` |
| MTP | 1 层 full-attn speculative，hc 输入融合 | qwen3_next_mtp（无 HC 标准融合） | 本模型走 hc>1 融合路径 |
| 官方术语 | Qwen Sparse Attention（QSA） | "DSA"/"dynamic sparse" 只是 sglang 后端文件名（dsa_backend.py 等） | 对齐与命名以 QSA 为准 |
| router 权重名 | `mlp.gate.weight`（全库无 "router" key） | DeepSeek 系 `router.weight` 命名 | 加载/weight_map 需按 gate 名 |

---

## 8. 对 KsanaLLM 适配落点总表

| 子系统 | 结论 | 新增/复用 | Ksana 文件 | 状态 |
|:---|:---|:---|:---|:---|
| 配置解析 | Qwen4ExpConfig 继承 DeepSeekV3Config，G4 注意字段污染 | 复用+扩展 | `csrc/models/qwen4_exp/qwen4_exp_config{,_parser}.*` | ✅ Phase A（13/13 测试过） |
| GDN linear attn | 复用 GatedDeltaNetLayer | **≈0 新 kernel** | `gated_deltanet_layer` + model.cpp 分派 | ⏳ C3 接线 |
| HyperConnection | 新 layer + fused/回退 kernel | 新建 | `csrc/layers/nvidia/hyper_connection_layer.*` + `qwen4_exp_hc_mix`/`hc_combine` | ✅ Phase B1/B2 |
| PLE | 真 Qwen4ExpPLELayer | 新建 | `csrc/layers/ple_layer.*` + `qwen4_exp_ple`(CUDA) + `qwen4_exp_ple_triton`(AOT) | ✅ Phase B4v2（G1 遗留 TP 切片） |
| QSA | 新子系统 | 新建 3-5 kernel + 2 layer + 1 module | `qsa_indexer_layer` / `qsa_mqa_attention_layer` | ⏳ C3（最重） |
| MoE FP8 | 同 qwen3_5_moe 既有路径 | 复用 | loader/专家家族 | ✅ 骨架就绪 |
| 权重加载 | MergePleShards + 各层新权重路径 | 扩展 | `qwen4_exp_weight_loader.*` | ✅ B4v2；C2 需补 HC/PLE forward 权重名 plumbing |
| 模型骨架 | Qwen4ExpDecoderLayer 包 Qwen3_5Moe | 新建 | `qwen4_exp_model.{h,cpp}` | ✅ C1 骨架（编译干净） |
| MTP | hc=5 输入融合 1 层 decoder | 新建 | qwen4_exp mtp | ⏳ C4 |
| 验收 | 前 N=8 层逐层对拍 sglang | — | `qwen4_exp_test` | ⏳ C5（需先清 DISABLE_GENERATE_TRITON_KERNEL 并生成 hc_mix/PLE cubin） |

---

## 9. 推理/引擎侧注意清单

1. **HC 全 replicated**：4 路 [10240] 中间流不 TP 切分，但 attn/MoE 的 TP all_reduce 每层仍在 → 通信模式 = 每层 2 次块级 all_reduce（attn 出 + moe 出），与既有 MoE all_reduce 可融合点不同。
2. **无 KV cache 层占 3/4**：GDN decode 状态（conv1d + recurrent）需要与既有 gated_deltanet 状态管理同构接入；cache_manager 涉及（cross_subdomain）。
3. **PLE 时序耦合 forward batch**：`prepare → (层循环内 提前层 prefetch) → commit` 是模型级协议，`ple_batch` 需随 forward_batch 流经 scheduler/PP；prefetch 依赖 next-layer PLE 的 host 表 → 需确认本任务不 offload 时仍走 pinned/显存布局。
4. **PLE 表 51GB fp8 单表**：TP>1 必须行切片上卡（G1），对拍前 TP=1 可先整表。
5. **fp8 blockwise [128,128] + scale_inv**：kernel 需 E4M3 逐块反缩放；Ksana qwen3_5_moe 已铺此模式。
6. **RoPE**：partial 0.25 + mrope section [11,11,10] interleaved（文本场景 mrope 与部分旋转叠加，需要与 qwen3_5 既有实现核对 geometry 差异，语言-only 时 section 仍生效？——待 C3/C5 验证）。
7. **fp8 白名单与 dtype 边界**：全 bf16 白名单部件（HC、linear_attn、full-attn 全套、gate、shared_expert、PLE proj、vision、MTP fc）在 fp8 主链并存，weight_loader 与 gemm 分派需按 dtype 走不同路径，勿统一转 fp8。
8. **QSA 双 KV 通道**：12 个 QSA 层除主 KV 外各带 indexer 自己的 KV cache（sglang 侧 build_group/pending_ring_slots metadata），cache_manager 需双通道管理；MTP 投机解码跨步共享 top-k 索引（`index_share_for_mtp_iteration`），C4 落地时与 draft 机制绑定。
9. **MTP 服务形态**：官方 serving 用 SGLang `--speculative-algo NEXTN --speculative-num-steps 3 --speculative-num-draft-tokens 4`；Ksana 若走自家 draft 路径需自行核对等价语义 `[Q卡]`。

---

## 10. 参考文件索引

| 主题 | 文件 |
|:---|:---|
| sglang 主模型（PLE/HC/层逻辑） | `sglang/python/sglang/srt/models/qwen4_exp.py`（Qwen4ExpNGramEmbedding L448、Qwen4ExpPLELayer L919、extension mixin L1271、Qwen4ExpModel L1633；prepare/commit L134/L302） |
| sglang MTP | `sglang/python/sglang/srt/models/qwen4_exp_mtp.py` |
| sglang 配置 | `sglang/python/sglang/srt/configs/qwen4_exp.py` |
| sglang GDN（linear 层基类） | `sglang/python/sglang/srt/models/qwen3_5.py::Qwen3_5GatedDeltaNet` L232 |
| sglang HC | `sglang/python/sglang/srt/layers/hyperconnection.py` |
| sglang QSA | `sglang/python/sglang/srt/layers/attention/qsa/*`（qsa_indexer.py / mqa.py / kernel.py） |
| Ksana kernel 判定 | `spec/models/…/4-reviews/kernel-diff-t10-gdn-t11-qsa.md` |
| Ksana 阶段/遗留 | `spec/models/…/2-handoff-manifest.json`、`1-change-plan.md` |
| 本任务澄清基线 | `spec/models/…/0-clarification.md`、`0-context-snapshot.md` |
| 官方设计报告 | arXiv:2608.30320（github QwenLM/Qwen3.8-Flash-Next/tech_report.pdf；网络受限时走 modelscope 官方镜像取模型卡与 config） |
| HF 官方实现 | transformers main `models/qwen4_exp/`（modeling / configuration / modular） |
| 官方模型卡 | Qwen/Qwen3.8-Flash-Next 与 -FP8（总参 125B+51B+4B、PLE/QSA 语义） |
