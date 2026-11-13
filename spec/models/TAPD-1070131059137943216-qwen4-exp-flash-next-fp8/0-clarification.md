---
spec_version: "1"
spec_type: change
id: "1070131059137943216"
status: draft
subdomain: models
cross_subdomains: [cache_manager, distributed]
complexity: XL
work_type: feature
---

### A. 工作类型（work_type）

`feature` — 功能实现（新增能力）

在 KsanaLLM 框架 Nvidia 平台上新增对 **Qwen3.8-Flash-Next-FP8** 模型的推理支持。该模型 HF architectures 为 `Qwen4ExpForConditionalGeneration`，`model_type=qwen4_exp`，是 Qwen4 架构的 preview 版本（承接 Qwen3-Next 的 GDN + hybrid attention 设计，并新增 hyper_connection / PLE / QSA 三大特性）。

### B. 目标（goal）

- 模型规模：176B 总参数（含 51B N-gram 嵌入 PLE）、6B 激活 / token；48 层 language model + 1 层 MTP；FP8 blockwise 128×128 量化；本地路径 `/data1/models/Qwen3.8-Flash-Next-FP8`。
- 参考实现：SGLang PR #36497（本地 `/data1/xingjinglu/sglang`，branch `36497_qwen3.8_next_flash`，commit `9b2aee2283 @ 2026-09-05`）。
- **目标：完成语言模型全模块推理适配，覆盖 GDN + QSA hybrid attention + hyper_connection (Gated Residual) + PLE (N-gram Embedding) + MoE (512 experts / top-10 / shared_expert) + FP8 blockwise + MTP (1 层)；TP=1 与 TP=8 两个方向前 N=8 层逐层 allclose 对拍 SGLang 通过（bf16 atol=rtol=1e-2）**。
- 本期不启用 VLM forward（仅兼容权重加载不报错）。

### C. 非目标（non_goals）

- 不做训练支持（仅推理）
- 不做 FP4 / NVFP4 变体（本次仅 FP8 blockwise）
- 不做除 MTP 一层外的其他投机解码
- 不启用 VLM forward（视觉权重按 skip 处理）
- 不覆盖 TP=2 / TP=4（本期仅 TP=1 与 TP=8）
- 不做 YaRN 长上下文扩展（原生 262K 即验收上限）
- 不做 PLE file-backed unified-memory 变体（本次全内存加载）

### D. 影响面（impact_surface）

**新增目录/文件**：
- `csrc/models/qwen4_exp/`：`qwen4_exp_config.h`、`qwen4_exp_config_parser.cpp/.h`、`qwen4_exp_weight_loader.cpp/.h`、`qwen4_exp_model.cpp/.h`、`qwen4_exp_test.cpp`、`CMakeLists.txt`
- `csrc/layers/nvidia/`：
  - `qwen4_exp_gdn_attention_layer.cpp/.h`（若 `kda_attention_layer` 无法直接复用则新增；否则仅 shim）
  - `hyper_connection_layer.cpp/.h`（对齐 sglang `layers/hyperconnection.py` + `hc_mix_triton.py`）
  - `n_gram_embedding_layer.cpp/.h`（对齐 sglang `layers/n_gram_embedding.py` + `models/qwen4_exp_ple_table.py`）
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/qwen4_exp/`：`gdn_with_output`、`fused_qkvzba_split_reshape_cat`、`hc_mix_triton`、`hc_combine`、`n_gram_embedding_lookup`
- `python/weight_map/qwen4_exp_weight_map.json`

**修改已有文件**：
- `csrc/models/base/model_arch.h/.cpp`：新增 `ARCH_QWEN4_EXP`
- `csrc/model_loader/config_parser/model_config_parser_factory.cpp`：注册 Qwen4ExpConfigParser
- `csrc/model_loader/weight_loader/model_weight_loader_factory.cpp`：注册 Qwen4ExpWeightLoader
- `csrc/models/common_moe/moe_config.h`：`PrepareQwen4ExpAttributes()`
- `csrc/models/CMakeLists.txt`：`add_subdirectory(qwen4_exp)`

**复用（不改动）**：
- `csrc/layers/nvidia/flash_sparse_mla_indexer_layer.*`（QSA indexer 参考路径，语义需比对）
- `csrc/layers/nvidia/flash_attention_layer.*` / `paged_attention_layer.*`（full_attention 复用 GQA）
- `csrc/layers/nvidia/moe_layer.*` 系列 + `moe_layer_factory`（FP8 blockwise MoE 复用 deepseek_v3 路径）
- `csrc/models/deepseek_v3/deepseek_v3_weight_loader.cpp`（FP8 blockwise `weight_scale_inv` 加载参考）
- `csrc/models/glm4_moe/` 或 `deepseek_v3/`（MTP pipeline 参考）

**hyper_connection 关键参数与 TP 语义**（读 sglang `layers/hyperconnection.py` + `hc_mix_triton.py` 后补充）：
- `HyperConnectionConfig`：`hc_count=4`、`hidden_size` 与主 hidden_size 相同、`hc_lowrank=320`（config.json）、`hc_per_branch_norm=False`（默认，即 hc_norm 只对单 branch 归一化）、`mtp_hc=True`（MTP 情况下 hc_count+1）。
- 实际启用类为 `GatedResidual`（在 `HYPERCONNECTION_CLASS_DICT["gated_residual_simple"]`），继承 `HyperConnectionBase`。
- 数据流：`mix()` 先 `hc_norm` → `input_mix_weight_down (hc*hs → lowrank)` → SiLU → `input_mix_weight_up (lowrank → hc*hs)` → sigmoid → 元素乘 `hyper_input_normed` 后按 hc 维求均值，得到 `[..., hs]`（**收缩 hc 通道**）。返回 `(mixed_input, residual_pair)` 供 block 消费。
- `combine()` 用 `block_inject_weight (hc*hs → hc)` 输出 `[..., hc]` 门控 → 与 block_output 广播乘 → 加到 residual reshape 到 `[..., hc, hs]` 上 → flatten 回 `[..., hc*hs]`。
- **TP 语义**：`input_mix_weight_down` / `input_mix_weight_up` / `block_inject_weight` 都是 `nn.Linear` 直接实例化（**未标记为 ColumnParallel/RowParallel**），且 hc_lowrank=320 数值不大 → sglang 实现里 **hyper_connection 是每卡本地全量复制的，无 TP 切分、无 collective 调用**。跨 TP 的通信发生在其它模块（attention / MoE），hyper_connection 只处理已 all-reduce/all-gather 后的 hidden 副本。
- **落地要求**：KsanaLLM 侧 hyper_connection 权重按"replicated"策略加载到每卡（与 embed_tokens 类似），不切分；forward 内部无跨卡通信。

**PLE (N-gram Embedding) TP 语义**（读 sglang `layers/n_gram_embedding.py` + `models/qwen4_exp_ple_table.py` 后补充）：
- 结构：`NgramEmbedding` 内含 `word_embeder`（普通 vocab embedding）+ `oe_embeder`（over-embedding，就是 n-gram 表）+ `oe_projection`（`[n_grams, oe_hidden_dim, embedding_dim]` 后投影）。
- `over_embedding_n` = `ngram_size=3` → n_grams=(n-1)*k=2*8=16 分支（config: `heads_per_ngram=8`）；`over_embedding_m` 用于计算 hash 表尺寸；hash mod 由 `pow(num_embeddings, delta, mod)` 决定。
- `num_embeddings=ngram_vocab_size_base=20_000_000`。
- **TP 切分**：`VocabParallelEmbedding` 天然按 vocab 维度切；`oe_embeder` 也用 `VocabParallelEmbedding`（在 `exclusive_oe_embedder_size_sums[-1]` 上再做切分）。`load_weight` 里的 shard 逻辑：
  - `.embed_tokens.` → word_embeder（正常 vocab parallel）
  - `model.ngram_embeddings.embedders.<index>.weight` → 落到 `oe_embeder` 内 `[oe_weight_start, oe_weight_end)` 区间；每卡按 `shard_indices.org_vocab_{start,end}_index` 决定实际拷贝范围。
  - `model.ngram_embeddings.post_projs.<index>.weight` → 直接 `oe_projection[index].copy_(w.t())`。
- 权重名与 HF `.safetensors` 存放不同：**Qwen4-Exp HF 权重是 `model.language_model.layers.2.ple.ple_embedding.shard_N.weight`**（sharded），加载器需要把 shard_0..shard_127 按顺序拼接到 sglang 的 `model.ngram_embeddings.embedders.<index>` 逻辑上。
- `oe_projection` 也是逐 index 直接 copy_transpose，非 TP 切分。
- **落地要求**：Ksana 侧 PLE 加载需要：(1) `word_embeder` 按 vocab TP 切；(2) `oe_embeder` 按 vocab TP 切；(3) `split_ngram_parts=128` 个 shard 需拼接到 oe_embeder 表中；(4) `oe_projection` 每卡全量复制。TP=8 时 word/oe_embeder 按 vocab 均分 1/8；oe_projection 全复制。

### E. 行为不变量（invariants）

- **E1**：加载 `Qwen3.8-Flash-Next-FP8` 完整权重后总参数量 = 176B，无未使用 tensor 也无缺失 tensor；FP8 tensor 附带 `weight_scale_inv` 且 shape 匹配 `weight_block_size=[128,128]`。
- **E2**：TP=1 前 8 层裁剪 forward 时，每层 hidden_states 对拍 SGLang PR#36497 输出 `torch.allclose(atol=1e-2, rtol=1e-2)`；MTP 1 层单独对拍通过。
- **E3**：`layer_types` 循环严格按 config：`[linear, linear, linear, full] × 12` = 48 层，`full_attention_interval=4`；forward trace 中每层类型与 config 一致，无跳层或错序。
- **E4**：PLE 分支只在 `ple_layer_ids=[2]` 触发，其他层的 hidden_states 中不包含 PLE 贡献；PLE 表本期全内存加载。
- **E5**：`config.quantization_config.modules_to_not_convert` 白名单严格生效：`linear_attn.{A_log,conv1d,dt_bias,in_proj_{a,b,qkv,z},out_proj,norm}`、`shared_expert.{gate,up,down}_proj`、`shared_expert_gate`、`*_hyper_connection.*`、`lm_head`、`embed_tokens`、`hyper_connection_mixer.*` 全部保持 bf16，未被 FP8 化。
- **E6**：TP=8 时 EP=8（512 experts / 8 = 64 experts/卡）、full_attention QKV/O 按 TP=8 切分、PLE 表按 shard 分配；加载不 OOM、总参数聚合 = 176B。
- **E7**：每层 attn 前后 + mlp 前后共 4 组 hc_mix，任一通道被跳过即视为回归；`layers.<n>.attn_hyper_connection.*` 和 `layers.<n>.mlp_hyper_connection.*` 权重全部参与 forward。

### F. 功能分支（functional_branches）

- **F1**：`linear_attention` 层 forward — GDN(linear_attn) + hyper_connection(attn) + shared_expert MoE + hyper_connection(mlp)
- **F2**：`full_attention` 层 forward — QSA(indexer + attention kernel) + q/k_norm + partial rope (factor=0.25) + hyper_connection(attn) + MoE + hyper_connection(mlp)
- **F3**：PLE 层（`layer=2`）forward — 常规 layer 之外，PLE 分支 lookup + conv1d + 汇聚，输出叠加到 hidden
- **F4**：MTP 层 forward — 独立 embed（`mtp.fc_embedding` / `mtp.fc_hidden`）+ full_attention + hyper_connection + MoE，`rope_theta=10M` 独立
- **F5**：FP8 blockwise 权重加载 — MoE experts + full_attention QKV/O 走 FP8 + `weight_scale_inv`；白名单模块走 bf16
- **F6**：TP=1 单卡加载与前 N 层 forward（模型完整加载可能 OOM，本目标仅前 N 层裁剪版单卡跑通）
- **F7**：TP=8 多卡加载与完整 forward — expert EP=8、attention TP=8、PLE 表 shard 分配
- **F8**：Vision 权重兼容加载 — `model.visual.*` 权重被安全 skip 或加载但不触发 forward，主链路 forward 不报错

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: 加载完整权重（TP=1，前 N=8 层裁剪版）
  expect: 无缺失/多余 tensor；bf16 参数数量与期望匹配；FP8 参数 shape 匹配 weight_block_size
  covers: E1、F5
  check_type: unit
- id: T02
  scenario: 前 N=8 层 hidden_states 逐层对拍（TP=1，输入固定）
  expect: 每层 allclose vs SGLang atol=1e-2 rtol=1e-2
  covers: E2、F1/F2/F3
  check_type: manual
- id: T03
  scenario: MTP 1 层单独对拍（TP=1，输入固定 hidden）
  expect: mtp hidden allclose vs SGLang
  covers: E2、F4
  check_type: manual
- id: T04
  scenario: 白名单 FP8 隔离检查
  expect: linear_attn / shared_expert / hyper_connection / lm_head / embed_tokens / hyper_connection_mixer 全部保持 bf16
  covers: E5、F5
  check_type: unit
- id: T05
  scenario: TP=8 完整权重加载
  expect: 8 卡加载无 OOM；总参数聚合 = 176B；每卡 expert = 64
  covers: E6、F7
  check_type: sandbox
- id: T06
  scenario: TP=8 前 N=8 层逐层对拍
  expect: 每层 allclose；跨卡 collective 无误差累积超阈
  covers: E2、E6、F7
  check_type: manual
- id: T07
  scenario: layer_types 循环 & PLE 触发位置
  expect: forward trace layer_index=[0,1,2,3] 命中 [linear,linear,linear+PLE,full]，[4..7] 命中 [linear,linear,linear,full]
  covers: E3、E4、F1/F2/F3
  check_type: unit
- id: T08
  scenario: hyper_connection 4 通道调用完整性
  expect: 每层 attn/mlp 前后各触发一次 hc_mix，共 4×48=192 次；MTP 层 4 次
  covers: E7、F1/F2/F4
  check_type: unit
- id: T09
  scenario: Vision 权重加载兼容
  expect: `model.visual.*` 权重按 skip 处理（或加载不触发 forward），主链路 forward 无报错
  covers: F8
  check_type: unit

### H. 资源/硬件约束（resource_constraints）

- **硬件**：Nvidia，H200 / B200 类高显存卡（sglang 官方推荐 H200/B200/B300/GB300）。
- **单卡显存**：模型 176B / FP8 单卡不足以承载完整参数（PLE 51B 独占内存较大），因此 **TP=1 仅用于前 N=8 层裁剪版对拍**，完整模型验证需 TP=8。
- **PLE 表存放**：本次先全内存加载，`ple_layer_ids=[2]` 单层；file-backed unified-memory 后续（sglang 已提供 `qwen4_exp_ple_table.py` 参考）。
- **MoE 显存**：512 experts × FP8 blockwise → TP=8 时每卡 EP=64 experts，需按 sglang 侧同样的 EP 切分策略。
- **QSA indexer**：`indexer_budget=2048`、`indexer_compress_ratio=4`、`indexer_head_dim=128`、`indexer_n_heads=4`、`indexer_kv_heads=1` —— 参数写入 config 后需与 sglang `dsa_indexer.py` 语义对齐。

### I. 回退方案（rollback）

- 新增目录 `csrc/models/qwen4_exp/` 与 `csrc/layers/nvidia/{hyper_connection,n_gram_embedding,qwen4_exp_gdn}_layer.*` 与 kernel 移植目录均为独立新增，不影响其他模型。
- `ARCH_QWEN4_EXP` 若未被 config.json 匹配则完全不启用，其他模型 forward 路径无变化。
- 紧急回滚方案：从 `model_arch.cpp` / 两个 factory / `csrc/models/CMakeLists.txt` 摘掉 qwen4_exp 引用即可，无兼容负担。

### J. 风险备注（risk_notes）

- **R1**：SGLang PR#36497 尚未合入 main，代码仍在演进；本次对拍以 commit `9b2aee2283 @ 2026-09-05` 为锁定基准。若期间上游有关键修复需评估是否 rebase。
- **R2**：`kda_attention_layer`（Kimi Linear KDA）权重名与 Qwen4-Exp GDN 高度相似（`A_log` / `dt_bias` / `conv1d` / `in_proj_{a,b,qkv,z}` / `out_proj`），但 kernel 语义可能不同 —— 需 kernel 级对拍验证是否可复用；不可复用则新增 `qwen4_exp_gdn_kernel`。
- **R3**：KsanaLLM 已有 `flash_sparse_mla_indexer_layer` 为 DeepSeek V4 DSA 变体，QSA 语义（按 block 独立压缩、每层独立 indexer 权重）与其不完全等价；需读 sglang `dsa_indexer.py` 决策是复用还是新增。
- **R4**：hyper_connection 在 sglang 侧**无 TP 切分**（`GatedResidual` 内 `input_mix_weight_{down,up}` 与 `block_inject_weight` 均为本地 `nn.Linear`），Ksana 落地须按 replicated 策略加载全卡一致；若误做成 ColumnParallel/RowParallel 会引入错误 collective，跨卡 hidden 立即发散且难定位。（详见 §D 追加段）
- **R5**：PLE 51B 表：`word_embeder` + `oe_embeder` 都用 `VocabParallelEmbedding` 按 vocab 维切分；`oe_projection` 每卡全复制；HF 权重命名 `ple.ple_embedding.shard_0..127` 与 sglang 内部 `ngram_embeddings.embedders.<index>` 之间需要**权重名映射与 shard 拼接**——本次需在 weight_loader 中新增该转换路径。（详见 §D 追加段）
- **R6**：FP8 blockwise `weight_scale_inv` 命名与 deepseek_v3 一致，但 `modules_to_not_convert` 白名单需严格前缀匹配（`shared_expert` 不能被误当 expert 处理、`hyper_connection_mixer` 全局与 layer 级需分开）。
- **R7**：多模态权重（`model.visual.*` + `image_token_id` + `video_token_id`）本期不参与 forward，但 tokenizer / chat_template 若被上层调用需支持"关掉多模态"路径 —— 若上层未做该切换会在 embed 阶段直接命中未适配路径。

### K. 需要人确认的点（待确认清单）

- [x] [BLOCK] **kda_attention_layer 能否直接复用** — ~~原策略：先试复用，kernel 级 diff 不达阈则新增独立 GDN kernel~~。**[Phase B 更新]** T10 kernel diff 完成：**不用 kda**，直接复用 KsanaLLM 独立的 `csrc/layers/gated_deltanet_layer.h/cpp` + `gdn_kernel_wrapper`（Qwen3.5 已在用）。详见 `4-reviews/kernel-diff-t10-gdn-t11-qsa.md § T10`。
- [x] [BLOCK] **QSA indexer 是否复用 `flash_sparse_mla_indexer_layer`** — ~~原策略：先试复用，语义不达则新移植~~。**[Phase B 更新]** T11 kernel diff 完成：**无法复用**（DSA MLA vs QSA MQA 语义完全不同，接口/权重/kernel 集合均不匹配）。Phase C 需新增独立 QSA 子系统（3~5 CUDA kernel + 2 layer + 1 module + weight_loader 扩展）。详见 `4-reviews/kernel-diff-t10-gdn-t11-qsa.md § T11`。
- [x] [BLOCK] **hyper_connection TP 通信语义** — 已核对 sglang `layers/hyperconnection.py`：**GatedResidual 无 TP 切分，权重全卡 replicated 加载，forward 内部无跨卡通信**；详见 §D 追加段与 §J R4。
- [x] [BLOCK] **PLE TP 切分方案** — 已核对 sglang `layers/n_gram_embedding.py`：word_embeder + oe_embeder 走 `VocabParallelEmbedding` 按 vocab 维切；`oe_projection` 全卡复制；HF `ple.ple_embedding.shard_0..127` 需在 weight_loader 中拼接到 sglang 逻辑上；详见 §D 追加段与 §J R5。**[design 补充]** shard 拼接不能落到 `weight_map` JSON（该文件仅支持简单正则），必须在 `qwen4_exp_weight_loader.cpp` 中新增 `MergePleShards()`（见 1-change-plan.md §G G1、§E T12）。
- [ ] [?] MTP 一层是否也需要 hyper_connection？权重清单中 `mtp.layers.0.attn_hyper_connection.*` / `mtp.mlp_hyper_connection.*` 都存在 —— 是。此项默认按"是"处理，不阻塞。
- [ ] [?] `partial_rotary_factor=0.25` 在 KsanaLLM RoPE 实现里是否直接支持？若不支持需新增。
- [ ] [?] MRoPE（`mrope_interleaved=true`, `mrope_section=[11,11,10]`）本期是否需要正确实现？由于不做 VLM forward，MRoPE 只在纯文本上等价于普通 rope，本期先按普通 rope 处理，标 [?]。
- [ ] [AUTO?] `activation_scheme=dynamic` 意味着 activation 侧 FP8 是动态 scale（vs static），需在 forward 中每步计算 activation scale —— 与 deepseek_v3 路径一致，按 N/A 处理。
- [ ] [AUTO?] `tie_word_embeddings=false` — lm_head 与 embed_tokens 各自独立加载，非 tied。默认 N/A。
- [ ] [AUTO?] `output_router_logits=false` — MoE router logits 不外输出，按 N/A。
