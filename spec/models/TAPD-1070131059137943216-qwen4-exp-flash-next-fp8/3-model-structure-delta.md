# Qwen4-Exp / Qwen3.8-Flash-Next-FP8 模型结构变化对照（含覆盖度核查表）

> **归属**：TAPD story 1070131059137943216
> **产出**：2026-09-17
> **用途**：给后续接手/审计的人一份**结构变化清单 + 可核查断言**，用来判断当前实现（`csrc/models/qwen4_exp/`、
> `csrc/layers/{hyper_connection,ple,gated_deltanet}_layer`、`csrc/modules/attention/qsa_attention`）
> **是否覆盖、是否正确**。
> **数据来源**（三方交叉，优先级从高到低）：
> - `[ckpt]` = 实测 `/data1/models/Qwen3.8-Flash-Next-FP8/config.json` + `model.safetensors.index.json`
>   + 逐 shard safetensors header（**张量形状/dtype 全部逐一读过 header，非推断**）
> - `[code]` = 本仓 C++ 实现（file:line）
> - `[sglang]` = 本地 `/data1/xingjinglu/sglang` PR#36497（branch `36497_qwen3.8_next_flash`，commit `9b2aee2283`）
> - `[vr]` = `3-verify-report.md`（数值证据）
>
> 与既有 `3-architecture-analysis.md` 的分工：那份是**调研结论 + 适配决策**（为什么这么落），
> 这份是**结构差异台账 + 覆盖度矩阵**（实现了没、对不对、怎么查）。两者互补，不重复。

---

## 0. 怎么用这份文档

每条结构变化给三样东西：

1. **模型要求**——从 `[ckpt]` 读出来的、可证伪的断言（形状/公式/语义）
2. **实现落点**——`[code]` 里承接它的位置
3. **核查方法**——怎么独立验证它（命令 / 文件 / 单测名），以及**当前状态**

状态口径：

| 标记 | 含义 |
|:---|:---|
| ✅ | 已覆盖，**且有数值对拍 / 单测 / 逐点核对的代码路径**之一作为证据 |
| ⚠️ | 已覆盖，但只有隐式/运行时覆盖，**未固化为可回归验证** |
| ❌ | 未覆盖 |

> 注意 ✅ 的三种证据强度不同：**数值对拍 > 单测 > 读代码**。表里凡是以"读代码 + grep"
> 结案的行（多为**否定性结论**，如"不存在某字段"），证据类型都写在「核查方法」列里，
> 审计时按需重新执行即可。**否定性结论尤其容易因后续改动而失效**，建议每次审计重跑对应 grep。

**审计时的建议顺序**：先看 §6「未覆盖/未验证清单」（那是真正的风险面），再用 §5 矩阵逐条抽查。

---

## 1. 基线、命名与一个易错前提

### 1.1 基线是什么

KsanaLLM 已有 27 个模型。Qwen4-Exp 的**语言主链与 `qwen3_5_moe` 同源**：GDN 线性注意力 + 混合注意力
（全注意力/线性注意力交错）+ MoE + FP8 blockwise 量化 + MTP。因此：

- **可以白嫖的**：GDN layer/kernel、MoE 全套（含 512 专家 FP8 blockwise）、paged attention、KV cache 骨架、
  FP8 白名单机制、TP/EP 切分框架。
- **必须新增的**：hyper_connection、PLE、QSA 三个子系统，以及残差流的结构性改写。

**这条基线的意义**：`Qwen4ExpConfig` 继承的是 `Qwen3_5MoeConfig`，**不是** `DeepSeekV3Config`
（见 `csrc/models/qwen4_exp/qwen4_exp_config.h:67`）。早期计划曾写继承 DSV3，那样会白拿
`mla_config` / `dsa_config` 等无用字段，下游看到非空配置可能误走 MLA 路径。**审计时如果发现有人把它改回
继承 DSV3，那是一个真 bug 隐患，不是风格问题。**

### 1.2 命名坑（先看这张表，很多误判源于此）

| 概念 | Qwen4-Exp 实况 | 容易混到哪去 | 判定 |
|:---|:---|:---|:---|
| `linear_attn` | GDN（Gated DeltaNet），Qwen3.5 同族 | Kimi 的 KDA（`kda_attention_layer`，权重 `q_conv1d/k_conv1d/v_conv1d` 三分开） | **不复用 KDA**；Ksana 复用 `gated_deltanet_layer`，直接吃 fused `conv1d` |
| 稀疏索引器 | **QSA**（fused-QK、weight-free、MQA 几何） | DeepSeek V4 的 DSA（MLA 语义、读 `k_lora`、indexer 带权重） | **不可互用**；Ksana 新写 QSA 子系统 |
| PLE | prior-token lookup + 门控 conv 注入残差，挂 `layers.1` | longcat 的投机 ngram（`n_gram_embedding.py::NgramEmbedding`） | **完全无关**；早期曾误移植，已回滚 |
| `hc_*` | hyper_connection（Gated Residual，4 路残差银行） | DeepSeek V4 的 **MHC**（`MhcConfig`，有 sinkhorn 迭代） | **不是一回事**。Ksana 侧只是**借用** `BaseModelConfig::mhc` 当宽度载体（`hc_mult = hc_count`），**不实例化 Mhc module、不跑 MHC kernel** |
| 官方术语 | Qwen Sparse Attention（**QSA**） | "DSA" 只是 sglang 后端**文件名**（`dsa_indexer.py` / `dsa_backend.py`） | 命名以 QSA 为准 |
| router 权重名 | `mlp.gate.weight` | DeepSeek 系 `router.weight` | 全库无 "router" 字样，加载按 `gate` 名 |

### 1.3 一个必须先摆清的前提：hidden_size ≠ 残差流宽度

`config.json` 里 `hidden_size = 2560`，但这只是**每一路**的宽度。真实的层间残差流是
**4 路门控残差银行**，宽度 `hc_count × hidden_size = 4 × 2560 = 10240`。

```
如果某处代码把层间 hidden 当成 2560 处理 —— 就是 bug。
层间张量一律是 [rows, 10240]。
```

这是整套适配里**最容易系统性做错**的一点，也是 §1.2 里"MHC 只是借壳"背后的真实原因：
Ksana 需要一个"per_token_width 不是 hidden_size"的表达位，复用了 `MhcConfig::hc_mult` 来承载。

---

## 2. 全局结构变化

### S1 — 残差流从单路变 4 路银行

| 项 | 内容 |
|:---|:---|
| **模型要求** | 层间残差 = `[rows, hc_count × hidden_size] = [rows, 10240]`。`hc_count=4`、`hc_lowrank=320` |
| **实现落点** | `Qwen4ExpConfig::mhc_config`（`.hc_mult = hc_count`，`qwen4_exp_config.h:79`）→ 影响 `ForwardingContext::max_dim` 与 `ModelRunner::GetHiddenShape` 的 `per_token_width`；`Qwen4ExpDecoderLayer::Forward` 的 `residual_buffer[0]` 即该银行 |
| **核查方法** | dump 层间张量，断言第二维 = 10240（不是 2560）；或读 `GetHiddenShape` 单测 |
| **状态** | ✅（`[vr]` §C.3/§C.4 逐层 dump 都是 5 行 × 10240） |

**`hc_mult` 承载链（4 个触点，全部是既有代码，Qwen4-Exp 未新增任何宽度 plumbing）**

这是"10240 到底怎么传到 runtime 的"的完整答案——审计时如果怀疑宽度不对，就沿这条链查：

| # | 触点 | 位置 | 作用 |
|:---|:---|:---|:---|
| 1 | **承载写入**（唯一的 qwen4 改动） | `qwen4_exp_config_parser.cpp:41-44`<br>`mhc = &mhc_config; hc_mult = hc_count; hc_sinkhorn_iters = 0; hc_eps = 0.0f;` | 借 `BaseModelConfig::mhc` 表达"per-token 宽度 ≠ hidden_size"。**sinkhorn_iters=0 / eps=0 是刻意的**：保证不触发 MHC kernel 路径 |
| 2 | config → layer 视图 | `csrc/models/base/layer_creation_context.h:83`<br>`if (mc.mhc && mc.mhc->hc_mult > 1) info.mhc = mc.mhc;` | 把宽度传进 `LayerCreateInfo::mhc`（声明 `:54`） |
| 3 | **buffer 尺寸** | `csrc/executor/model_runner.cpp:163`<br>`per_token_width = hidden_units * (mhc ? mhc->hc_mult : 1)` | `GetHiddenShape` 的每 token 宽度 = 10240 |
| 4 | **scratch 上界** | `csrc/models/base/forwarding_context.cpp:77`、`:104`<br>`max({..., hidden_units * (mhc ? mhc->hc_mult : 1), ...})` | `ForwardingContext::max_dim` 覆盖银行宽度 |

> **这条链的设计意图（写代码的人当时就注明了）**：`hc_mult` 使 `max_dim` 覆盖 `[t, 10240]` 银行，
> 且**与 MTP 的 next-step hidden 宽度天然一致**（因为 MTP 输入接的就是 hc 银行，见 §S10）。
> 两者共用一个宽度来源，是 S1 与 S10 能同时对上的原因。

> ⚠️ **潜伏约束**：`csrc/layers/nvidia/mhc_layer.cpp:23` 有
> `KLLM_CHECK_WITH_INFO(hc_mult_ == 4, "MhcLayer requires hc_mult == 4")`，且 `:63/:92` 把
> `hc_post_mult_value` 硬编码为 2。
> Qwen4-Exp **从不实例化 `MhcLayer`**（走 `HyperConnectionLayer`），所以当前是休眠的。
> 但它意味着：`hc_count` 这个值**同时被两条语义链消费**——HC 的真实 bank 宽度，以及 MHC 的
> "必须 = 4" 契约。若将来把 `hc_count` 改成 ≠4，而某条路径又碰巧走到 `MhcLayer`，会直接 abort。

### S2 — 层内**没有**任何 LayerNorm，模型**没有** final norm

| 项 | 内容 |
|:---|:---|
| **模型要求** | 全库无 `input_layernorm` / `post_attention_layernorm`；无 `model.language_model.norm`（final norm）。归一化职能移进 HC 的 `hc_norm` 与 attention 内部的 q/k_norm |
| **实现落点** | `Qwen4ExpModel::LmHead` override —— 注释标记 **POST_NORM**：不经 final norm，直接用尾部 `hyper_connection_mixer.mix` 把银行压回 `[rows, 2560]` 再进 `CommonModel::LmHead`（`qwen4_exp_model.h:143,161`） |
| **核查方法** | `grep -c input_layernorm` 应为 0；检查 `LmHead` 路径中 mixer 调用先于 lm_head |
| **状态** | ✅ |

> ⚠️ **审计要点**：`qwen3_5_moe` 的 decoder 基类**有**这两个 layernorm。Qwen4-Exp 是"删掉它们、换成两对
> HC"。如果发现基类的 LN 仍被执行（或 HC 挂载点少了一对），输出会整体偏移。§S4 给了计数断言。

### S3 — 每层 4 个 HC 挂载点 + 模型尾部 1 个 mixer

| 项 | 内容 |
|:---|:---|
| **模型要求** | 每层顺序：`PLE(仅 layer1) → attn_hc.mix → attention → attn_hc.combine → mlp_hc.mix → MoE → mlp_hc.combine`。即每层 **mix ×2 + combine ×2**；模型出口另有 `hyper_connection_mixer` 只做 **mix ×1**（无 combine） |
| **计数口径** | L 层主 forward：**mix = 2L+1，combine = 2L**。48 层 = **mix 97 / combine 96**。MTP 开启时每个 draft 步另 +3 mix / +2 combine |
| **实现落点** | `qwen4_exp_model.cpp:194/210/215/251`（层内 2+2）、`:792`（尾部 mixer）；`mtp_mixer_`（`qwen4_exp_model.h:216`） |
| **核查方法** | `bin/qwen4_exp_test --gtest_filter='*ForwardHyperConnectionCallCounts*'`——fake-weight 虚拟模型（L=4）跑 prefill+decode 两次 `kMain`，断言 `mix == 2*(2L+1) == 18`、`combine == 2*2L == 16`，并附 `fused_mix_calls == mix_calls` 证明 4 条 fused 快路真被命中 |
| **状态** | ✅（T08 已结案，`[vr]` §B） |

> **口径纠正（重要，避免按需求单误判）**：需求单/澄清里写的 `hc_mix == 4×48 = 192` 是**误**。
> 192 指的是 hc **算子总数**（mix+combine），不是 mix 单算。正确口径见上。

### S4 — `layer_types`：48 层 = 36 GDN + 12 全注意力

| 项 | 内容 |
|:---|:---|
| **模型要求** | `layer_types` 48 项，实测**全注意力层 id = 3,7,11,15,19,23,27,31,35,39,43,47**（共 12 个），其余 36 层为 `linear_attention`。checkpoint 已显式展开该数组，**不要再靠 `full_attention_interval=4` 推算** |
| **实现落点** | `GdnConfig::full_attention_layers` + `IsFullAttentionLayer()`（`csrc/configure/model_structures.h`），由 `Qwen3_5ConfigParser::ParseModelConfig` 落地；`Qwen4ExpDecoderLayer` 按 `is_full_attn_` 分派 `deltanet_` / `mha_`+`qsa_` |
| **核查方法** | 单测读 config 后断言 FA id 集合 = 上面 12 个；或运行时 trace 每层分派分支 |
| **状态** | ✅ 2026-09-17 收口（T07）：`bin/qwen4_exp_dispatch_test::LayerDispatchAndPleTriggerPosition` 按 4 层虚拟 config（`[lin,lin,lin,full]`）逐条断言 forward 入口 trace 的分派序列与 `is_full_attn`/`is_ple_layer` 标志。真实 checkpoint 的 48 项序列仍只有运行时隐式覆盖（逐层对拍全跑通），单测口径是 4 层虚拟模型 |

### S5 — 48 层**全部**是 MoE，无 dense 层

| 项 | 内容 |
|:---|:---|
| **模型要求** | `first_k_dense_replace` 不存在等价物（`mlp_only_layers` 为空）→ 每层都走 MoE。512 experts / top-10 / `norm_topk_prob=True` / 每层都过 shared expert |
| **实现落点** | `MoE` + `TwoLayeredFFN`（shared）+ `shared_expert_gate_` + `Sigmoid` + `Mul`（`qwen4_exp_model.h:127-132`）；语义与 `qwen3_5_moe` 同构，直接复用 |
| **核查方法** | `[vr]` §C.2 已对 L0–L36 逐层对拍 ✓ |
| **状态** | ✅ |

### S6 — 真实规模口径

| 项 | 需求单 | **实测 `[ckpt]`** |
|:---|:---|:---|
| 参数量 | 176B | **180,007,507,860（180.008 B）** |
| 张量数 | — | 152,089 |
| 存储 | 185.5 GB | 185,502,232,570 B（与 index `metadata.total_size` 逐字节一致） |
| 分项 | — | MoE+hc 121.74B / **PLE 51.23B** / MTP 2.61B / GDN 2.09B / FA+QSA 0.62B / embed+lm_head 1.28B / vision 0.45B |

**差异来源**：需求单的"176B"是模型名义规模，实测口径把 PLE n-gram 表 51.2B 与 MTP 2.6B 计了进去。
**审计时以 180.008B 为准**，任何"加载后应等于 176B"的断言都是错的。

---

## 3. 三个新子系统 + 一处主链改写

### S7 — hyper_connection（Gated Residual）

**权重（每实例 4 张，`[ckpt]` 实测形状）**

| 张量 | 形状 | 说明 |
|:---|:---|:---|
| `hc_norm.weight` | `[10240]` | `= [hc*hs]`，**grouped Gemma 式** RMSNorm（scale = `1+w`，group = `hs` = 2560），**每路独立权值** |
| `input_mix_weight_down.weight` | `[320, 10240]` | `= [hc_lowrank, hc*hs]` |
| `input_mix_weight_up.weight` | `[10240, 320]` | `= [hc*hs, hc_lowrank]` |
| `block_inject_weight.weight` | `[4, 10240]` | `= [hc, hc*hs]`；**顶层 mixer 没有这张** |

实例数：48 层 × 2（attn/mlp）= 96，+ 顶层 `hyper_connection_mixer`（3 张，无 inject），
+ `mtp.hyper_connection_mixer`（3 张，`hc` 同为 4）。实测 `hyper_connection` 相关 key 共 **398** 个。

**计算过程**

```
Mix（读门：4 路 → 单路）
  R     = hyper_input                              # [T, hc*hs] = [T, 10240]
  Rn    = GroupedGemmaRMSNorm(R, hc_norm, group=hs)   # 每 2560 一段独立归一，scale = 1+w
  t     = Rn @ W_down^T                            # [T, 320]
  u     = silu(t / hc_count) @ W_up^T              # [T, 10240]
  g     = sigmoid(u).view(T, hc, hs)               # 逐通道门
  mixed = mean_hc( g * Rn.view(T, hc, hs) )        # [T, hs] = [T, 2560]
  return (mixed, residual_pair = (R, Rn))

Combine（写门：单路 → 4 路）
  inj   = Rn @ W_inject^T                          # [T, hc] = [T, 4]
  w     = 2 * sigmoid(inj / hc_count)              # 逐路注入系数
  R_i  += w_i * block_output                       # i ∈ [0, hc)
```

注意 Mix 里的 `t / hc_count` 除法和 Combine 里的 `2 * sigmoid(·/hc_count)` ——
这两个缩放都在 unfused 回退 kernel 的名字里（`ple_hc_silu_scale` / `ple_hc_combine_broadcast`），
不是笔误。

| 项 | 内容 |
|:---|:---|
| **TP 语义（硬约束）** | **权重全卡 replicated，绝不切分**。sglang 侧 `input_mix_weight_{down,up}` / `block_inject_weight` 是裸 `nn.Linear`，不是 Column/RowParallelLinear。做成 TP 切分会引入不该有的 collective，跨卡立刻发散且极难定位 |
| **融合几何（硬约束）** | fused 快路走编译期 AOT cubin，按 `(hc, hidden, lowrank)` 查表，产物只有 `_hc_mix_persistent_kernel_HC_4_HS_2560_LOWRANK_320`。准入条件 `hc*hs % 2048 == 0`。**这是本 checkpoint 的 MTP 层 `hc` 必须 = 4（不 +1）的原因**：4×2560=10240 ✓，5×2560=12800 ✗ |
| **实现落点** | `csrc/layers/hyper_connection_layer.{h,cpp}`（+ `csrc/layers/nvidia/hyper_connection_layer.cpp`）；fused kernel `3rdparty/.../moe/qwen4_exp_hc_mix/`；unfused `3rdparty/.../others/sglang/main/qwen4_exp_hc_combine/` |
| **核查方法** | ① `bin/moe_layers_test --gtest_filter='HyperConnection*'`（4/4）；② T08 计数（§S3）；③ `[vr]` §C.2 已对拍 ForwardMix + ForwardCombine 全层 |
| **状态** | ✅ |

> **审计要点**：`CreateHyperConnectionWeights` 里对 parser 出来的 hc 几何做了 `KLLM_CHECK`，
> config 与 cubin 几何一旦漂移会**立即失败**，而不是拖到 `InvokeHcMix` 才报 "cubin not found"。
> 这个检查如果在重构中被删掉，会把一个清晰的失败变成一个难查的运行时错误。

### S8 — PLE（N-gram / prior-token lookup embedding）

**只有 1 层用**：`ple_layer_ids=[2]` 是 **1-based** → 实际挂 HF `layers.1`（0-based），是一个 GDN 层。
`[ckpt]` 实测 `model.language_model.layers.1.ple.*` 共 138 个 key。

**权重（`[ckpt]` 实测）**

| 张量 | 形状 / dtype | 说明 |
|:---|:---|:---|
| `ple_embedding.ngram_embedding.shard_0..127.weight` | `F8_E4M3 [2500012, 160]` × 128 | 合并后 `[320001536, 160]` ≈ **51.2 GB** |
| `ple_embedding.ngram_embedding.weight_scale` | `BF16 [1]` | **per-tensor scale**，不是 blockwise |
| `ple_embedding.layer_multipliers` | `I64 [3]` | ngram hash 用 |
| `ple_embedding.ngram_heads_vocab_sizes` | `I64 [16]` | 每 head 表尺寸 |
| `ple_embedding.ngram_heads_offsets` | `I64 [16]` | 每 head 段起始偏移 |
| `key_proj.weight` | `BF16 [10240, 2560]` | `= [hc*hs, 16×160]` |
| `value_proj.weight` | `BF16 [2560, 2560]` | |
| `norm_key` / `norm_query` / `norm_conv` | `BF16 [10240]` | grouped Gemma 式 |
| `conv1d.weight` | `BF16 [10240, 1, 4]` | **depthwise**，kernel 4，dilation 3 |

关键点：`ngram_heads_vocab_sizes` / `offsets` / `layer_multipliers` 直接存在 checkpoint 里，
**不需要 C++ 侧重算素数或 splitmix64**（那是 checkpoint 生成时的工具链做的事）。

**计算过程（7 步）**

```
(1) ngram context：每 token 取 [prev2, prev1, cur]，来自 request 历史池 + 当前 ids
(2) ngram hash → [T, 16] int64 表行号
      heads 0..7  (n=2)：mix = t ⊗ m0^(t-1) ⊗ m1
      heads 8..15 (n=3)：再 ⊗ m2^(t-2)
      eos_token_id=248044 处段内重置；ids = mix % head_size + offset
(3) fp8 表 gather × weight_scale → [T, 16, 160] bf16 → flatten [T, 2560]
(4) key_proj → [T, hc*hs=10240]；value_proj → [T, hs=2560]
      query = hc 银行拼接后的层输入 [T, 10240]
(5) grouped Gemma RMSNorm（group=hs=2560，scale=1+w）分别归 key 与 query
      gate[t,h] = Σ_hs (key_normed · query_normed) / sqrt(hs)
(6) act = sigmoid( sqrt(|gate|.clamp_min(1e-6)) · sign(gate) )
      gated[t,h,:] = act[t,h] · value[t,:]                      # [T, hc, hs]
(7) norm_conv → 带状态的膨胀 depthwise 因果短卷积（k=4, dilation=3, state=9 列）
      output = gated + silu(conv)                                # [T, 10240]
```

输出**加回**银行，然后才进该层的 `attn_hyper_connection.mix`。

| 项 | 内容 |
|:---|:---|
| **TP 语义** | 表按 **vocab 行**切片到卡上：`table_row_base` / `table_rows` 是本 rank 的全局行区间，区间外 gather 出零，靠**层间一次 TP all-reduce** 复原。**位置必须在 replicated 的 key/value 投影之前**——对齐 sglang 的 `reduce(gather(ids))` |
| **持久状态** | `history_pool [slots, 2] int64`（ngram 历史，EOS 填充）+ `conv_state [slots, 9, hc*hs]`（短卷积状态，零填充）。**dilation = ngram_size = 3 → 感受野跨 prefill/decode 边界，状态必须持久** |
| **实现落点** | `csrc/layers/ple_layer.{h,cpp}`（+ `csrc/layers/nvidia/ple_layer.cpp`）；两段式 `ForwardEmbedding` → **[模型层插 TP all-reduce]** → `ForwardProjection`；`Qwen4ExpPleContext`（`qwen4_exp_model.h:38`）；kernel 落 `.../sglang/main/qwen4_exp_ple/`（CUDA）与 `qwen4_exp_ple_triton/`（ngram hash，triton AOT） |
| **核查方法** | ① T12 `Qwen4ExpPleShardParseTest`（5 case，含负例）；② `[vr]` §C.2 PLE 全链 + §C.4 layer 1 对拍（hash ids **位级一致**） |
| **状态** | ✅ |

> **审计要点（历史踩坑 3 处，值得逐一回看代码）**
> 1. `MergePleShards` 早期用 `MoveToDevice + AutoMergeWeight`，峰值 = **2× 表（102 GB）**，TP=1 必然 OOM。
>    正确做法：整块分配目标表，逐 shard 从 host 直接 H2D 拷进自己的行区间（峰值 85,833 MiB）。
> 2. `BuildPleContext` 曾用 `batch.token_ids_i64.shape[0]` 判容量，但该 shape 每 forward 被改写成实际行数
>    → 1-token warmup 之后**所有更大的 prefill 静默跳过 PLE**（不报错！）。现已改为显式容量字段
>    `ctx.rows_cap / ctx.req_cap`。
> 3. fp8 gather 的 scale dtype：kernel 按 bf16 读 `weight_scale`，实际 loader 物化为 FP32 → scale=0 →
>    **PLE 输出全零**。全链（kernel/decl/launcher/实例化/call-site）已改为 dtype 感知。
>
> 这三处都是"静默错"，不是崩溃。审计时这三段代码值得重点看。

### S9 — QSA（Qwen Sparse Attention indexer）

**只在 12 个全注意力层 + MTP 层上启用**（实测 `index_qk_proj` 共 13 份 = 12 + 1）。

**启用判据**：`layer_types` 里**没有** `"qwen_sparse_attention"` 标签；信号是 config 里
**出现了 `indexer_n_heads`**（sglang 的 `is_qwen_qsa`）。

**indexer 权重（`[ckpt]` 实测）**

| 张量 | 形状 | 说明 |
|:---|:---|:---|
| `self_attn.indexer.index_qk_proj.weight` | `BF16 [640, 2560]` | `= [(indexer_n_heads 4 + indexer_kv_heads 1) × 128, hidden]`，**Q/K 融合** |
| `self_attn.indexer.q_layernorm.weight` | `BF16 [128]` | |
| `self_attn.indexer.k_layernorm.weight` | `BF16 [128]` | |

**计算过程**

```
(1) index_qk_proj → [T, 4×128 + 1×128]，q/k 各自过 q_layernorm / k_layernorm
(2) 压缩：KV 按 compress_ratio=4 折成 micro-block，逐【块】而非逐 token 打分
(3) top-k：每 query 预算 indexer_budget=2048 token
           = 512 个完整块（2048/4）+ 末尾不完整块的尾部 token
(4) 展开：块索引 → token 索引
(5) 稀疏 MQA（indexer_kv_heads=1）只在选中行上做 attention
(6) 主 attention 本体：GQA 24/2 head_dim 256，partial RoPE，sigmoid output gate，o_proj
```

**与 DSA 的本质区别（决定"不能复用"）**：DSA 是 MLA 语义、读 `k_lora`、indexer **带权重**；
QSA 是 fused-QK、**weight-free**、**MQA** 几何。接口 / 权重集合 / kernel 集合三者全不匹配。

**双 KV 通道（本子系统最特殊的显存结构）**

```
k_state_ring       [num_fa_layers, ring_slots + max_tokens, 128]   ring_slots = ratio × (slot_pool + 1)
compressed_k       [num_fa_layers, compressed_slots, 128]          compressed_slots = (num_blocks+1) × comp_page
rope_position_ring [ring_slots + max_tokens, 3] int64              位置只依赖 (req,pos)，全层共享
indexer_cos_sin    [max_pos, rotary_dim] fp32                      ← 模型 RoPE cache 是 storage dtype，QSA 自持 fp32 一份
```

压缩 K 池**与主 KV cache 共用 block id 空间**：
`compressed_slot = (block_id + 1) × comp_page + (pos % block_token_num) / ratio`。
**page 0 保留为哑元 sink**，让 `block_id < 0` 的无效表项映射到可读零页，而不是回卷到真实页。

**ring 区 + chunk staging 区双区并存的原因**（移植时最容易漏的机制）：KsanaLLM 的 scheduler
**不保证** chunk 前缀是 ratio 对齐的，而 sglang 靠
`torch._assert_async((prefix_lens % ratio == 0).all())` 强行保证。放松该假设后，
一条行**不能直接落进它的 ring slot**——它这一轮可能还要被当作跨 chunk 组的旧成员读。
所以每次 forward 的所有行（含 decode 行）先 staging 到 chunk 区，compress 后再 scatter 回 ring。

| 项 | 内容 |
|:---|:---|
| **实现落点** | `csrc/modules/attention/qsa_attention.{h,cpp}`（`QsaBuffers` / `QsaPackedKv` / `Qwen4ExpQsaAttention`）+ `csrc/kernels/nvidia/qsa_kernel_wrapper.{h,cpp}` + triton AOT 链；kernel 落 `.../sglang/main/qwen4_exp_qsa/` 与 `qwen4_exp_qsa_triton/` |
| **为什么不做成 `*_layer`** | QSA 需要同时持有 KV cache 池、block table、跨层共享 meta 与 expand/topk/sparse-gqa 多段 kernel；做成独立 layer 反而要往外暴露一堆上下文，接在 attention module 上更自然 |
| **核查方法** | ① `bin/qsa_triton_test`（7/7）+ `tools/qsa_triton_golden_check.py`（7/7 vs 上游 triton/tilelang，对拍非空洞——曾以单字节污染精确检出）；② `bin/qsa_indexer_test`(2) + `bin/qsa_aux_kernels_test`(13)；③ `[vr]` §C.2 QSA L3 全链 + decode 逐 stage |
| **状态** | ✅ |

> **审计要点**
> - `QsaPackedKv::Ensure` 必须**同时比较行数与行宽**。早期只增长 K 不重分配 V，
>   导致 `packed_ctx` 的 V 冻结在首次前向的 64 行，每步 warmup 越界写 +32KB，第 5 步撞未映射 VA。
> - indexer MQA prefill 的 cubin 输出 **raw sum**，模块侧要乘 `QsaScaleF32`（1/n_heads）。
> - 稀疏 GQA kernel 的 indices 是 **request-local** 语义（prefill 按 `cu_seqlens[r]` 偏移 K，
>   chunk 按 `cu_k[batch]`）。喂全局索引会越界读 packed K/V 产生 NaN —— 测试输入也必须生成局部索引。

### S10 — MTP：输入接的是 **hc 银行**，不是 hidden

**权重（`[ckpt]` 实测）**

| 张量 | 形状 | 说明 |
|:---|:---|:---|
| `mtp.pre_fc_norm_embedding.weight` | `[2560]` | 对 embedding 归一 |
| `mtp.pre_fc_norm_hidden.weight` | **`[10240]`** | **对 4 路 hc 银行归一（不是 2560！）** |
| `mtp.fc_embedding.weight` | `[2560, 2560]` | |
| `mtp.fc_hidden.weight` | `[2560, 2560]` | |
| `mtp.hyper_connection_mixer.*` | 3 张，hc_norm `[10240]` | `hc` 同为 4 |
| `mtp.layers.0.self_attn.*` | 与主模型 FA 层同构，**含 indexer** | 1 层 full-attn + QSA |

**结构**：`fc_embedding(norm(embed)) + fc_hidden(norm(hc_bank))` → 相加（`hc_count > 1` 走的
`_fuse_residual_linear_shared` 路径，**不是**标准 `fc(cat)`）→ 1 层 full-attn（QSA，`rope_theta=1e7`
独立）+ 双 HC + MoE → **与主模型共享 `lm_head`**（`mtp` 名下无 head 张量）。

相关 config（`[ckpt]`）：`mtp.hybrid=True`、`mtp.layer_types=["full_attention"]`、
`mtp_use_hidden_state_from_layer=None`、`mtp_use_dedicated_embeddings=False`、
`mtp_num_hidden_layers=1`、`mtp.rope_theta=1e7`、`ple_layer_ids=[]`（MTP 层无 PLE）。

| 项 | 内容 |
|:---|:---|
| **实现落点** | `qwen4_exp_model.cpp:548` 构造 `Qwen4ExpMtpDraftModel`；`qwen4_exp_mtp_layer.{h,cpp}`；`qwen4_exp_mtp_draft_model.h`（仅 .h，实装内联）；`next_step_hidden_tensors_` + `mtp_mixer_`（`qwen4_exp_model.h:213-219`） |
| **核查方法** | 无。**这条路径从未执行过** |
| **状态** | ⚠️ **接线完整但零执行** —— 所有验收运行都是 `enable_mtp_module: false` |

### S11 — 复用部分中被**改动**的参数（不是"照搬"，是"改三个地方"）

这三处是"看起来能复用、实际必须改"的地方，漏掉任何一处都会静默出错：

| # | 变化 | 模型要求 | 实现落点 | 状态 |
|:---|:---|:---|:---|:---|
| S11.1 | **GDN gating 激活 = sigmoid** | `output_gate_type=sigmoid`；Qwen3.5/3.6 是 `swish` | `GdnConfig::output_gate_type`（`model_structures.h:278`）→ `GdnAttentionLayerParameters` → RMSNormGated kernel 的 `ACT` key | ✅（曾硬编码 silu，已修；需配套生成 sigmoid cubin） |
| S11.2 | **GDN value heads = 48** | `in_proj_qkv [10240,2560]`（=16×128×2 + 48×128）、`in_proj_z [6144,2560]`、`in_proj_a/b [48,2560]`、`A_log/dt_bias [48]` | `GdnConfig::num_value_heads` | ✅ 复用 |
| S11.3 | **`A_log` / `dt_bias` 磁盘是 BF16，语义是 FP32** | config 写 `mamba_ssm_dtype=float32`，但 `[ckpt]` 实测两张张量都是 **BF16** | `qwen3_5_weight_loader.cpp:302` 的 `CastGdnFp32Params` 升型 | ✅（`qwen3_5_weight_loader_test.cpp:457-462` 有断言） |

### S12 — 全注意力层的两个细节

| 项 | 模型要求（`[ckpt]` 实测） | 实现落点 | 状态 |
|:---|:---|:---|:---|
| **q_proj 融合 output gate** | `q_proj [12288, 2560] = 2 × 24 heads × 256`；`output_gate_type=sigmoid`。**不是** 24×256=6144 | QSA postprocess 拆门控 + Permute2D（`[vr]` §C.1 提到 "unpacked 12 FA layers"） | ✅ |
| k/v/o 形状 | `k_proj/v_proj [512, 2560] = 2 kv heads × 256`；`o_proj [2560, 6144]` | 复用 Qwen3.5 FA | ✅ |
| q/k norm | `q_norm/k_norm [256]`，Gemma 式（scale = 1+w），作用在 **head_dim** | 复用 | ✅ |
| **partial RoPE** | `partial_rotary_factor=0.25` → rotary 维 = `256 × 0.25 = 64`；θ=1e7 | 复用 Qwen3.5 的 partial rope | ✅ |
| **mRoPE** | `mrope_interleaved=true`、`mrope_section=[11,11,10]`（和 = 32 = 64/2） | 文本场景 mRoPE 退化为普通 RoPE，**本期按普通 rope 处理** | ⚠️ 已记录为前提（澄清 §K [?]），未做 VLM 故不可验证 |
| **KV head 复制** | `num_kv_heads=2 < TP=8` → `num_kv_head_replicas = 4`，`shard_id = kv_tp_rank / 4` | `ReloadKvHeadReplicatedAttentionWeights`（`qwen4_exp_weight_loader.h`）；调度侧 `qsa_kv_head_replicated` 例外（`schedule_config_parser.cpp:1152`） | ✅（`[vr]` §C.3：8 rank bitwise 相等） |

### S13 — Vision 塔（本期范围外）

`model.visual.*` 共 **333** 个 key：patch_embed / pos_embed / 27 个 ViT block / merger。
`vision_config` 含 `temporal_patch_size=2`、`spatial_merge_size=2`、`deepstack_visual_indexes=[]`；
顶层有 `image_token_id=248056` / `video_token_id=248057` / `vision_start_token_id=248053` /
`vision_end_token_id=248054`；`language_model_only=False`。

| 项 | 内容 |
|:---|:---|
| **实现落点** | weight loader 按 `model.visual.` / `.visual.` 前缀**显式跳过**（`qwen4_exp_weight_loader.cpp:89`） |
| **核查方法** | 加载含 visual 的全量 checkpoint 不报错即可（TP=8 全量加载通过 = 隐式验证）；**2026-09-16 起**由 `qwen4_exp_weight_loader_test.cpp` 做显式断言：checkpoint 里 21 种 vision 命名模式全部被 `IsVisionWeight` 命中并被 `FilterWeightNames` 删除 |
| **状态** | ✅ 2026-09-16 收口（T09，`bin/qwen4_exp_weight_loader_test` 12/12）。附带事实：本 checkpoint 333 个 vision key 全是 `model.visual.` 前缀，基类前缀规则已够用，覆写的 `.visual.` 子句为防御性 |
| **风险** | tokenizer / chat_template 若被上层调用且未关多模态，会在 embed 阶段直接命中未适配路径 |

---

## 4. 关键数据结构变化对照

"C++ 引擎里加新特性不是加文件，是往既有共享结构里挤" —— 这张表是工程量所在。

| 层 | 结构 | 文件 | 变化 |
|:---|:---|:---|:---|
| 分派 | `enum class ModelArchitecture` | `csrc/models/base/model_arch.h` | 追加 `ARCH_QWEN4_EXP` |
| 分派 | `model_type_to_archs` / `arch_to_model_type` | `csrc/models/base/model_arch.cpp` | 双向映射 `"qwen4_exp"` |
| 分派 | `CreateModelConfigParser()` switch | `model_loader/config_parser/model_config_parser_factory.cpp` | 新 case |
| 分派 | `CreateModelWeightLoader()` switch | `model_loader/weight_loader/model_weight_loader_factory.cpp` | 新 case |
| 分派 | model_type 字符串分派 | `csrc/runtime/model_instance.cpp:58` | **必须排在 `"qwen3_5_moe"` / `"qwen"` 之前**（`text_config.model_type` 是 `qwen4_exp_text`，否则被前缀误命中） |
| 分派 | weight_map | `python/weight_map/qwen4_exp_weight_map.json` | 剥离 `model.language_model.` 前缀 |
| 配置 | **`Qwen4ExpConfig : Qwen3_5MoeConfig`** | `models/qwen4_exp/qwen4_exp_config.h:67` | 新增三个 sub-config（下三行）+ `mhc_config` 借壳 + `mtp_rope_theta` |
| 配置 | `HyperConnectionConfig` | 同上 `:18` | `hc_count` / `hc_lowrank` / `hc_per_branch_norm` / `mtp_hc` |
| 配置 | `PleConfig` | 同上 `:36` | `layer_ids` / `ngram_size` / `heads_per_ngram` / `ngram_heads` / `ngram_vocab_size_base` / `split_ngram_parts` / `make_ngram_vocab_size_divisible_by` / `ple_conv_kernel_size` / `ple_embed_dim` / `eos_token_id` |
| 配置 | `QsaConfig` | 同上 `:52` | `enable` / `indexer_budget` / `indexer_compress_ratio` / `indexer_head_dim` / `indexer_n_heads` / `indexer_kv_heads` |
| 配置 | `GdnConfig`（共用） | `csrc/configure/model_structures.h:278` | 新增 `output_gate_type`（swish/silu/sigmoid/none）；`full_attention_layers` + `IsFullAttentionLayer()` |
| 配置 | `DsaConfig::indexer_rope_interleave` | 同上 `:192` | 被 QSA 侧复用 |
| 运行时 | `ForwardingContext::max_dim` / `GetHiddenShape().per_token_width` | — | 按 hc 银行 10240 |
| 运行时 | `Qwen3_5SharedAttentionMeta : StandardSharedAttentionMeta` | `models/qwen3_5/attention_meta/qwen3_5_attention_meta.h:70` | GDN 侧复用：`block_layout`（"mamba-state"）/ `state_buffer` / `slot_resource` / `GdnPrefillMetaCache` |
| 运行时 | **`QsaBuffers` / `QsaPackedKv`** | `csrc/modules/attention/qsa_attention.h:33,90` | **全新**：per-FA-layer 持久池（`k_state_ring` / `compressed_k` / `rope_position_ring`）+ 全层共享 per-forward scratch + 5 个惰性扩容池 + per-forward 标量 |
| 运行时 | `Qwen4ExpPleContext` | `models/qwen4_exp/qwen4_exp_model.h:38` | **全新**：`PleWeights` / `PleBatch` / `PleScratch` + `history_pool` / `conv_state` / `table_row_base` / `rows_cap` / `req_cap` |
| 运行时 | `HyperConnectionLayer` | `csrc/layers/hyper_connection_layer.h` | 全新 layer + `fused_path_ok_` + unfused scratch ×3 + `CallCounts` / `GetGlobalCallCounts()` / `ResetGlobalCallCounts()` |
| cache | "mamba-state" `GdnBlockLayout` 注册 | `cache_layout/gdn_block_layout.h` | GDN conv/recurrent state 池（Qwen3.5 已提供，Qwen4-Exp 直接消费） |
| cache | QSA 压缩 K 池 | — | **独立显存，但与主 KV cache 共用 block id 空间**（`compressed_slot = (block_id+1)*comp_page + …`，page 0 为哑元 sink） |
| 通信 | `TpCommunicator::AllReduce(..., use_custom_allreduce)` | `models/communicator/tp_communicator.*` | PLE 全表 all-reduce 的 buffer 不是 custom all-reduce 注册地址 → PLE 调用点必须显式置 `false`（TP≥8 时 TRT 层不建） |
| 调度 | `BatchSchedulerConfig::mtp_step_num` | `schedule_config_parser.h:494` | MTP 的唯一开关。**不存在 `enable_mtp` config 字段**——它只是 `forwarding_context.cpp:57` 的局部量，MTP 纯由 `mtp_step_num > 0` 驱动 |
| 调度 | `PipelineConfig::lower/upper_nextn_layer_idx` | `schedule_config_parser.h:253-254` | `Qwen4ExpModel::CreateLayers` 靠这对字段决定是否构建 MTP 层（`qwen4_exp_model.cpp:510`） |

### 4.1 双 cache 的落点：**没有新增 factory 分支**

Qwen4-Exp 的"KV cache + GDN state"双 cache 走的是既有通路，`CreateModelCacheLayout`
（`csrc/cache_manager/cache_layout/cache_layout_factory.h:22-36`）的 5 分支判定顺序一个都没改：

```
dsv4_attn != nullptr   → DeepSeekV4ModelCacheLayout     (:23)
dsa != nullptr         → DsaModelCacheLayout            (:26)
use_linear_attn        → MambaModelCacheLayout          (:29)  ← Qwen4-Exp 落这里
mla != nullptr         → MlaModelCacheLayout            (:32)
default                → MhaModelCacheLayout            (:35)
```

`use_linear_attn` 由 `qwen3_5_config_parser.cpp:162` 设置：
`use_linear_attn = full_attention_layers.size() < num_layer` —— Qwen4-Exp 是 `12 < 48 = true`。

由此得出两个审计要点：

**① cache“类型”是字符串键，不是 enum。** `BaseModelCacheLayout`（`base_cache_layout.h:70-103`）
内部是 `std::unordered_map<std::string, std::shared_ptr<BaseBlockCacheLayout>>`。在用的键：
块级 `"kv-cache"` / `"mamba-state"`，kv 子级 `"conv"` / `"recurrent"`。
**全库不存在** `enum class CacheType`、`CacheSpec`/`LayerCacheSpec`、`HybridCache`、`state_cache`、
`GetLinearAttentionStateSize` —— 别按这些名字去找代码或写需求。

**② GDN state 池**不走 `MambaCacheManager`（**这一条容易搞错，已实测澄清**）。
两者只是**通过 `"mamba-state"` 这个块级注册布局产生联系**：

| | GDN 的 conv/recurrent **state** | mamba/SWA 的 **KV block** |
|:---|:---|:---|
| 谁分配 | `Qwen3_5SharedAttentionMeta::InitGdnStatePool`（`qwen3_5_attention_meta_creator.cpp:42-54`）直接 `Tensor(LOCATION_DEVICE, {TotalBytes})` | `MambaCacheManager`（`mamba_cache_manager.h:28-53`）|
| 谁调用 | shared meta 自持，**无外部 allocator** | `DirectCacheManager`（`direct_cache_manager.cpp:198/277`）—— 唯一调用点，且参数名就是 `mamba_kv_cache_block_id` |
| 几何来源 | `GdnBlockLayout::TotalBytes()`（经 `"mamba-state"` 注册布局取） | `BlockManagerConfig::mamba_device_allocator_config` + `mamba_block_num_ratio`（`schedule_config_parser.h:156`，默认 0.1）|
| KimiK3 是否同路 | **是** —— KimiK3 的 `mamba_state_buffer` 也由自己的 shared meta 自持（`kimi_k3_attention_meta_builder.cpp:29-42`） | — |

> **结论**：`MambaCacheManager` **不是** GDN/KDA state 的通路。把 Qwen4-Exp 的 GDN state 接到
> `MambaCacheManager` 上是个**错误改法**。源码注释里的 "KimiK3 同款" 指的正是
> **self-managed state pool** 这条自持路径，与 `MambaCacheManager` 无关。

`GdnBlockLayout` 自身有单测：`csrc/cache_manager/cache_layout/gdn_block_layout_test.cpp`
共 **11** 个 case（`InitializeTwiceFails` / `InitializeRejectsNonDivisibleHeads` /
`GeometryMatchesHandCalc` / `SlotsScaleWithBatch` / `LayerOffsetsMatchHandCalc` /
`GetKvCacheLayerOffsetsLocalIndex` / `GetKvCacheLayerOffsetsFullAttnLayerThrows` /
`GetKvCacheLayerOffsetsThrowsOnInvalid` / `GetKvCacheLayerOffsetsPpWindow` /
`GdnLayerIndexOfHybridWindow` / `MtpGeometryMatchesHandCalc`），
其中 `MtpGeometryMatchesHandCalc` 是 MTP 几何**唯一**被单测覆盖的地方（见 §6 G-1）。

---

## 5. 覆盖度矩阵（审计主表）

| ID | 断言（可证伪） | 实现落点 | 核查方法 | 状态 |
|:---|:---|:---|:---|:---|
| S1 | 层间残差 = `[rows, 10240]` | `mhc_config.hc_mult` | dump 层间张量第二维 | ✅ |
| S2 | 无 input/post LN、无 final norm | `LmHead` POST_NORM override | `grep input_layernorm` = 0 | ✅ |
| S3 | mix `2L+1` / combine `2L`（L=48 → 97/96） | 96 层内实例 + 尾部 mixer | `bin/qwen4_exp_test --gtest_filter='*CallCounts*'` | ✅ |
| S4 | FA 层 = {3,7,…,47} 共 12 层 | `GdnConfig::full_attention_layers` | 单测断言集合 | ✅ T07 2026-09-17（4 层虚拟 config 版本，`bin/qwen4_exp_dispatch_test`）；真实 48 项序列仍靠逐层对拍隐式覆盖 |
| S5 | 48 层全 MoE | `MoE` + `TwoLayeredFFN` | `[vr]` §C.2 L0–L36 | ✅ |
| S6 | 总参数 180.008B / 152,089 张量 | — | 逐 tensor 求和 vs index `total_size` | ✅（脚本核对，逐字节一致）；配套的 T04 dtype 隔离见 G-5：无代码载体，不固化为单测 |
| S7 | HC：4 张量/实例、replicated、fused 准入 `hc*hs%2048==0` | `hyper_connection_layer` | `bin/moe_layers_test --gtest_filter='HyperConnection*'` 4/4 | ✅ |
| S8 | PLE：16 head hash、fp8 per-tensor scale、dilation 3、state 9 列 | `ple_layer` 两段式 + `CheckKernelGeometry()`（几何锁步校验，2026-09-17 加） | `[vr]` §C.2（hash ids 位级一致）+ T12 5 case + **`bin/moe_layers_test --gtest_filter='PleLayerGeometryTest.*'` 5/5**（几何契约：这 5 个数值全部与 kernel baked `kPle*` 常量逐项绑死，并用真 checkpoint 的 `text_config` 复核） | ✅ |
| S8b | PLE 表按 rank 行切片，不物化整表 | `MergePleShards` | TP=8 每 rank ~6.4GB；TP=1 峰值 85,833 MiB | ✅ |
| S9 | QSA：启用判据 = `indexer_n_heads` 存在；13 层带 indexer | `QsaConfig::enable` + `use_qsa_` | `qwen4_exp_config_parser_test`（含 enable 信号 case） | ✅ |
| S9b | QSA 7 个 AOT wrapper 与上游数值一致 | `qsa_kernel_wrapper` | `bin/qsa_triton_test` 7/7 + `tools/qsa_triton_golden_check.py` 7/7 | ✅ |
| S9c | QSA 双 KV 通道 + ring/staging 双区 | `QsaBuffers` / `QsaPackedKv` | warmup 16 步（64→1024）零 illegal access | ✅ |
| S10 | MTP：输入 bank 归一化 `[10240]`、hc=4、共享 lm_head | `qwen4_exp_mtp_layer` / `mtp_mixer_` | **无 —— 该路径从未执行** | ⚠️ |
| S11.1 | GDN gating 激活 = sigmoid | `GdnConfig::output_gate_type` | 单测读 config；sigmoid cubin 存在 | ✅ |
| S11.2 | GDN v_heads = 48 | `GdnConfig::num_value_heads` | 权重形状断言 | ✅ |
| S11.3 | `A_log`/`dt_bias` BF16→FP32 升型 | `CastGdnFp32Params` | `qwen3_5_weight_loader_test.cpp:457` | ✅ |
| S12.1 | `q_proj [12288,2560]` 融合 output gate | QSA postprocess 拆门控 | 权重形状 + o_proj 对拍 0.0018 | ✅ |
| S12.2 | partial RoPE rotary 维 = 64，θ=1e7 | 复用 Qwen3.5 | `[vr]` §C.2 QSA L3 | ✅ |
| S12.3 | mRoPE section [11,11,10] | 文本退化为普通 rope | **不可验证**（本期无 VLM） | ⚠️ |
| S12.4 | KV head 复制（TP=8 → 4 rank/kv head） | `ReloadKvHeadReplicatedAttentionWeights` | `check_kvrepl.py`，8 rank bitwise 相等 | ✅ |
| S13 | Vision `model.visual.*` 安全 skip | `qwen4_exp_weight_loader.cpp:89` | TP=8 全量加载通过（隐式）+ `qwen4_exp_weight_loader_test.cpp` 12/12 显式断言 21 种真实命名模式 | ✅ T09 2026-09-16 收口 |
| S14 | TP=1 与 TP=8 前 8 层逐层 allclose | — | `check_chain8.py`，worst 0.01206（阈值 0.35）。**口径注意**：该结论的参照物是 **torch 参考链**（`qwen4_exp_ref.py`）；验收口径要求的参照物是 **sglang**（前几层 + 固定文本输入），**尚未按新口径重跑**，见 G-12 | ✅（torch 链口径） |
| S15 | bank 宽度 10240 经 `MhcConfig::hc_mult` 传到 runtime（4 触点，未新增 plumbing） | `qwen4_exp_config_parser.cpp:41-44` → `layer_creation_context.h:83` → `model_runner.cpp:163` / `forwarding_context.cpp:77,104` | 断言 `per_token_width == 10240`；`hc_sinkhorn_iters == 0` 保证不走 MHC kernel | ✅ |
| S16 | 双 cache 不新增 factory 分支，走 `use_linear_attn → MambaModelCacheLayout` | `cache_layout_factory.h:29`；`use_linear_attn` 由 `qwen3_5_config_parser.cpp:162` 置 `12<48=true` | `bin/gdn_block_layout_test`（**11** case，含 `MtpGeometryMatchesHandCalc`） | ✅ |
| S16b | GDN state 池由 shared meta 自持，**不经** `MambaCacheManager` | `InitGdnStatePool`（`qwen3_5_attention_meta_creator.cpp:42-54`） | 唯一调用 `AllocateRequestMambaBlock` 的是 `direct_cache_manager.cpp:198`（且是 KV block） | ✅ |
| S17 | MTP 开关是 `mtp_step_num > 0`，无 `enable_mtp` 字段 | `schedule_config_parser.h:494` | `grep -rn "enable_mtp" csrc/configure/` 应为空 | ✅ |

---

## 6. 未覆盖 / 未验证清单（真正的风险面）

按风险从高到低：

| # | 项 | 性质 | 影响 | 备注 |
|:---|:---|:---|:---|:---|
| G-1 | **MTP forward 零执行**（S10） | 写了没验 | `mtp_step_num > 0` 时行为未知。code path 已接线、权重有 postprocess，但**一次都没跑过**。**唯一被覆盖的是几何**：`gdn_block_layout_test::MtpGeometryMatchesHandCalc` 验了 MTP 的 slot 几何，不涉及 forward 数值 | `qwen4_exp_model.cpp:548` |
| G-1b | `hc_count` 同时承担两条语义链 | 潜伏约束 | `mhc_layer.cpp:23` 硬断言 `hc_mult == 4`。当前休眠（Qwen4-Exp 不实例化 `MhcLayer`），但若将来 `hc_count` 改成 ≠4 且某路径走到 `MhcLayer`，会直接 abort | §S1 承载链 |
| G-2 | **QSA 的 MTP 索引共享未实现** | 未覆盖 | `index_share_for_mtp_iteration` 只被 deepseek_v3 / dsv4 路径消费（`multihead_latent_attention.cpp:57`、`dsv4_mqa.cpp:167`），**qwen4_exp 侧无引用**。sglang 侧 QSA 支持跨 MTP 步共享 top-k 索引 | 开 MTP 时必须一起处理 |
| G-3 | **hc-mix 非确定性** | 非 bug，已实测量化 | `_hc_mix_persistent_kernel` phase A 用 fp32 `atomic_add` 累加，tile 到达顺序不定 → `t_raw` run 间必差（50 次启动 49/49，数个 fp32 ulp）。**但可见 bf16 输出只在 rows≥8 才差**（rows≤4：逐位相同，rows=1 累计 99 次启动 0 差异；rows=16：32/49，差整 1 个 bf16 ulp）。**故原记载"1-ulp 噪声经 L37 近贴边 router 翻专家 → greedy run 间不唯一"在本任务形状（bs≤4 decode = rows≤4）上不成立**——输出逐位相同的 kernel 无法扰动 router；prefill rows>16 走 unfused 路（无 atomic、定序归约）。历史那次 run 间不唯一的新归因本轮未重建 | 工具 `tools/hc_mix_determinism_probe.py`（report-only）。**决定不改**：确定性 split-K 需 partial 缓冲（≈+10% phase A 流量，或改分片 ~+5% 但要重调 BLOCK_K）；偏离上游声明；cubin 按名字加载、需构建期生成链重跑才生效；且会使 TP=1/TP=8 golden 对拍结论失效。见 `1-change-plan.md §H.5-5` |
| G-4 | T02/T06 golden 对拍**不可回归** | 验证形态缺陷（2026-09-17 复核：**可回归形态不存在**） | 依赖运行时 `QWEN4_REF_DUMP` + 外部 python + 外部参照物（跨容器、大文件），插桩已在提交前移除（`grep -rn "QWEN4_REF_DUMP" csrc/` 零命中）。计划原选项①"`bin/` 下 gtest + 小体积参考 dump 入库 → 可回归"**不成立**：对拍目标由真 180 GB checkpoint 前向产生，fake-weight gtest 只能自比（T07/T08 已覆盖），且 `.pt` 参考 gtest 也读不了 | 脚本 + 数 GB dump 在 `/root/.claude/jobs/81fb04aa/tmp/`；参考张量 3.4 MB 在 build 树 `generated/qwen4_exp_ref/`。是否入库留档待用户定 |
| G-5 | T04 未固化为单测 | **非验证形态缺陷，是设计上无载体** | 2026-09-17 复查：KsanaLLM 侧不存在"按名字判定是否 FP8"的生产谓词——`is_fp8_blockwise` 是单一全局开关（`configure/model_structures.h:139`），per-tensor dtype 来自 checkpoint 自身，上游 `modules_to_not_convert` 在 `csrc/` 零命中（`grep` 无结果）。写单测只能断言测试自己手写的名字表（同义反复）或载入 180 GB 真权重（sandbox，已被 T01/T05 全量加载覆盖）。layer_types 分派（S4）已于 2026-09-17 由 T07 固化 | 见 §5 状态列；T04 维持 ⚠️ 并注明理由 |
| G-6 | Vision forward | 明确范围外 | `language_model_only=False`，上层若未切"关多模态"会在 embed 阶段命中未适配路径 | 需上层配合 |
| G-7 | mRoPE 正确性 | 前提未验证 | 本期按普通 rope 处理。无 VLM 输入故**测不了**，不是"验证通过" | 澄清 §K [?] |
| G-8 | TP=2 / TP=4 未验收 | 范围外 | 本期口径只要求 TP=1 与 TP=8（TP=2 有历史 smoke，commit `1e79842dd`） | — |
| G-9 | `kimi_k3_model.cpp:173` 同源隐患 | **已修（2026-09-17），静态闭环** | 与 PLE all-reduce 同源（落到只接受注册地址的 custom all-reduce 即抛）。已加 `use_custom_allreduce=false`（`kimi_k3_model.cpp:171-181`，同 `qwen4_exp_model.cpp:227`）。**TP 口径更正**：因 Kimi-K3 是 MLA 模型，TRT reduce 层在 `tp_size==2` 也不建（`base/model_communicator.cpp:44-64`），故隐患在 **TP=2 即成立**，非原记的 TP≥8。同名两处（`:105`/`:194`）走 `reduce_buffer_tensors`，无此问题 | 端到端复现未达成（Kimi-K3 在本 build 跑不起来），见 `1-change-plan.md §H.5-9`；`make -j8 models` + `make -j8 torch_serving` 通过 |
| G-10 | GDN state 易被误接到 `MambaCacheManager` | 认知陷阱 | 见 §4.1②。`MambaCacheManager` 管的是 mamba/SWA 的 **KV block**，不是 GDN 的 recurrent state。接错会导致 state 被当成 KV 块管理 | 改 GDN state 显存前先读 §4.1② |
| G-11 | **编译期常量几何**（PLE / hc / AttnRes eps）——同属"kernel 几何写死、无运行时兜底"，但**兜底程度不同，勿混为一谈** | PLE **已收口**；hc 已有校验；AttnRes 缺变体 | ① **PLE**：`ple_kernels.h:42-52` 的 `kPle*` 常量与 kernel 入口不接几何参数 → 2026-09-17 在 `PleLayer::Init` 加 `CheckKernelGeometry()`（10 项，含派生量）+ `ForwardProjectionT` 的 `conv_state` 形状守卫，`PleLayerGeometryTest` 5/5 钉住（S8）。② **hc**：fused Mix 只发布了 `_hc_mix_persistent_kernel_HC_4_HS_2560_LOWRANK_320`，但模型侧 `CreateHyperConnectionWeights` 已有 `KLLM_CHECK`（§H.5-8 第 8 条）。③ **AttnRes eps**：`attn_res_layer.cpp:19-21` **已是正确的 fail-loud**，缺口不是校验而是**没有第二个 eps 的 cubin 变体**（`FIXED_EPS=1e-6` 编进 AOT cubin），本机两个 Kimi-K3 checkpoint 的 `rms_norm_eps` 都是 1e-5 → 任何 Kimi-K3 都无法初始化 | PLE 与 hc 有校验；③ 仍未修（`1-change-plan.md §H.5-9` 限制 1、`2-coding-snapshot.md` 遗留 13）。**三者的共同教训**：kernel 接不接几何参数、cubin 有没有变体，决定了"换 weight 能不能只改 config" |
| G-12 | 对拍口径已从 **torch 参考链**改为 **sglang 参照物**（2026-09-17 用户给出），**VR §C 的 `CHAIN OK` 尚挂在旧口径下** | 口径待重跑对齐 | 新口径：**加载模型前几层**，用**同一个固定文本输入**分别喂 sglang 与 KsanaLLM，逐层比对两边输出。"固定输入"是新增收敛条件（两侧逐 token 相同，差异才能归因到实现）。此前用的 `qwen4_exp_ref.py` + `ref_l*.pt` 是 torch 链，**不是**验收口径里的 sglang 侧；sglang 侧参考在 PR#36497 工作树，跨容器、同样进不了 CI | 未重跑（本轮不做）。故本文件与 VR 中对拍类结论（S14 等）**口径标注为 torch 链**，不能说已按 sglang 口径验收。详见 `1-change-plan.md §H.5-1` |

**"没做" 与 "做了没验" 的区分很重要**：G-1 / G-7 属于后者。
审计时不要把"代码存在"当成"功能正确"。

---

## 7. 核查方法速查

```bash
# 编译（源码 /data1/xingjinglu/KsanaLLM-lxj，构建目录 /data1/xingjinglu/rdma_build）
cd /data1/xingjinglu/rdma_build && make -j32

# 单测
bin/qwen4_exp_config_parser_test      # 13 case：config 解析 + PLE shard 解析（T12）
bin/qwen4_exp_test                    # T08：hc 调用计数（mix=2(2L+1) / combine=2·2L）
bin/qsa_triton_test                   # 7 case：QSA AOT wrapper golden
bin/qsa_indexer_test                  # 2 case
bin/qsa_aux_kernels_test              # 13 case
bin/moe_layers_test --gtest_filter='HyperConnection*'   # 4 case（HC 层）
bin/gdn_block_layout_test             # 11 case：GDN 几何 + 层偏移 + MTP 几何（唯一 MTP 覆盖）

# QSA 与上游 sglang 数值对拍（需 oracle env）
tools/qsa_triton_golden_check.py      # 7/7 PASS

# 权重侧独立核对（不依赖引擎）
python3 - <<'EOF'
import json,struct                       # 逐 shard 读 header 校验形状/dtype
idx=json.load(open('/data1/models/Qwen3.8-Flash-Next-FP8/model.safetensors.index.json'))
print(len(idx['weight_map']), idx['metadata']['total_size'])   # 152089 / 185502232570
EOF
```

**结构性 grep 自检**（快速判断有没有人把某条约束改坏）：

```bash
grep -rn "hc_count\|hc_mult" csrc/models/qwen4_exp/ csrc/layers/hyper_connection_layer.h   # hc=4 是否贯穿
grep -rn "use_custom_allreduce" csrc/                                                       # PLE all-reduce 开关
grep -rn "output_gate_type" csrc/                                                           # sigmoid vs swish
grep -c "input_layernorm" csrc/models/qwen4_exp/qwen4_exp_model.cpp                         # 应为 0
grep -rn "index_share_for_mtp_iteration" csrc/                                              # 确认 qwen4_exp 仍无引用（G-2）
grep -rn "hc_mult" csrc/executor/model_runner.cpp csrc/models/base/forwarding_context.cpp   # bank 宽度承载链（§S1）
grep -rn "enable_mtp" csrc/configure/                                                       # 应为空：MTP 由 mtp_step_num 驱动（S17）
grep -rn "AllocateRequestMambaBlock\|FreeRequestMambaBlock" csrc/ | grep -v _test | grep -v "mamba_cache_manager\."
#  → 只应剩 direct_cache_manager.cpp:198（分配）与 :277（释放）。若出现 gdn/qwen3_5/qwen4_exp
#    下的调用点，说明 GDN state 被误接到 MambaCacheManager（§4.1② / G-10）
```

---

## 8. 参考文件索引

| 主题 | 文件 |
|:---|:---|
| 模型结构调研（为什么这么落） | `3-architecture-analysis.md` |
| 落点清单 / 测试点 / 风险结案 | `1-change-plan.md`（§B/§E/§G/§H） |
| 数值证据 | `3-verify-report.md` |
| 交付范围与不变量 | `0-clarification.md` |
| kernel 复用判定（T10 GDN / T11 QSA） | `4-reviews/kernel-diff-t10-gdn-t11-qsa.md` |
| C++ 实现 | `csrc/models/qwen4_exp/*`、`csrc/layers/{hyper_connection,ple}_layer.*`、`csrc/modules/attention/qsa_attention.*` |
| sglang 参考 | `python/sglang/srt/models/qwen4_exp{,_mtp}.py`、`configs/qwen4_exp.py`、`layers/hyperconnection.py`、`layers/hc_mix_triton.py`、`layers/attention/qsa/*` |
| checkpoint（真值） | `/data1/models/Qwen3.8-Flash-Next-FP8/`（`config.json` + `model.safetensors.index.json`） |
