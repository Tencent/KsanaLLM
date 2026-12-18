# Kernel Diff 报告 — T10 GDN + T11 QSA Indexer

> **归属**：Qwen4-Exp / Qwen3.8-Flash-Next-FP8 适配任务  
> **模式**：静态代码对比（sglang PR#36497 vs KsanaLLM 现有实现）  
> **产出时间**：2026-09-08  
> **参考锁定**：sglang branch `36497_qwen3.8_next_flash` @ `9b2aee2283`  
> **对应 change-plan §K 决策点**：K1（GDN 复用）、K2（QSA 复用）

本报告解决 `0-clarification.md §K` 中标记的两条 [BLOCK] 决策：Qwen4-Exp linear_attention 层的 GDN kernel 与 full_attention 层的 QSA indexer，能否复用 KsanaLLM 现有实现。结论直接影响 Phase C `qwen4_exp_model.cpp` forward 编写量。

---

## T10 · GDN Kernel Diff

### 对比对象

| 侧 | 路径 | 说明 |
|:---|:---|:---|
| sglang | `python/sglang/srt/models/qwen3_next.py::Qwen3GatedDeltaNet` (L85–L466) | Qwen3-Next / Qwen4-Exp 的 linear_attention 层实现 |
| KsanaLLM | `csrc/layers/gated_deltanet_layer.h/cpp` + `csrc/kernels/nvidia/gdn_kernel_wrapper.{h,cpp}` (658 行) | 独立 GDN kernel 子系统（**非** kda_attention_layer） |

### 判定结果 — ✅ **完全复用 `GatedDeltaNetLayer`**

**证据链**：

1. **KsanaLLM 已有独立 GDN kernel wrapper**（不是我们担心的 kda 家族）。发现路径：
   - `csrc/kernels/nvidia/gdn_kernel_wrapper.cpp` (658 行)
   - `csrc/kernels/nvidia/gdn_kernel_wrapper.h` — 完整 API
   - AOT cubin 源：`3rdparty/LLM_kernels/csrc/kernels/nvidia/others/vllm/main/gdn/`（从 vllm 移植）
   - `triton_wrapper.cpp` 里独立注册的 kernel_key_map：`chunk_gated_delta_rule_fwd_kernel_h_blockdim64` / `gdn_chunk_gated_delta_rule_fwd_kernel_h_blockdim64` / `fused_recurrent_gated_delta_rule_*` / `fused_sigmoid_gating_delta_rule_update_kernel` / `fused_post_conv_kernel` / `chunk_local_cumsum_scalar_kernel` / `chunk_scaled_dot_kkt_fwd_kernel` / `gdn_recompute_w_u_fwd_kernel` / `chunk_fwd_kernel_o` / `merge_16x16_to_64x64_inverse_kernel` / `gdn_causal_conv1d_update_kernel` / `causal_conv1d_fwd_kernel` / `causal_conv1d_update_kernel` / `rmsnorm_gated_kernel` / `l2norm_fwd_kernel`

2. **prefill 六链完全对齐 sglang FLA delta rule 语义**：
   - `InvokeGdnFusedConvC1` + `Boundary` — 融合 conv1d + post_conv (拆 q/k/v/g/beta)
   - `InvokeGdnChunkCumsum` → `ChunkKkt` → `ChunkInverse` → `ChunkWyFast` → `ChunkH` → `ChunkO` — 逐一映射到 sglang FLA 的六阶段 chunk-wise 计算
   - `InvokeGdnRmsNormGated` — 对应 sglang `FusedRMSNormGated` (含 `activation` output gate)

3. **decode 路径两种变体全覆盖**：
   - `InvokeGdnConvUpdate` — spec=VL1/SPEC1 与 legacy=VL0/SPEC0 共用
   - `InvokeGdnFusedRecurrentFwd` — spec decode 主 kernel（含 varlen + num_accepted）
   - `InvokeGdnPackedDecode` — legacy fused q/k/v split + L2norm + recurrent

4. **权重形状一一对应**：
   | sglang HF 权重 | GdnAttentionLayerParameters 字段 |
   |:---|:---|
   | `linear_attn.conv1d.weight` [conv_dim, 1, KW] | `conv1d_weight` [conv_dim, 1, KW] |
   | `linear_attn.A_log` [num_v_heads / TP] fp32 | `A_log` [num_value_heads / TP] fp32 |
   | `linear_attn.dt_bias` [num_v_heads / TP] fp32 | `dt_bias` [num_value_heads / TP] fp32 |
   | `linear_attn.norm.weight` [head_v_dim] | `norm_weight` [head_v] |
   | HF geometry: `linear_num_key_heads=16 / linear_num_value_heads=48 / linear_key_head_dim=128 / linear_value_head_dim=128 / linear_conv_kernel_dim=4` | 完全同名字段 |
   | `chunk_size` 默认 64（sglang FLA `FLA_CHUNK_SIZE`） | `chunk_size = kGdnChunkSize = 64` |

5. **调用侧已有先例**：`csrc/models/qwen3_5/attention_meta/qwen3_5_attention_meta_builder.cpp` 与 `csrc/modules/attention/gated_deltanet_attention.cpp` **已在生产使用** `GatedDeltaNetLayer`。Qwen3.5 / Qwen3.6 hybrid 就是 Qwen3-Next 的直接前身，几何完全一致。

**权重命名差异（sglang packed vs Ksana split）不是 kernel 层问题**：sglang HF checkpoint 存 `in_proj_qkvz.weight`（QKVZ 打包）+ `in_proj_ba.weight`（BA 打包），KsanaLLM 的 `weight_loader` 已经处理过这种 packed 布局（`Qwen3_5MoeWeightLoader` 里的 `mamba_v2_sharded_weight_loader` 等价路径），到 `GatedDeltaNetLayer::Forward*` 输入时已经解成 `mixed_qkv` + `z` + `ba` 三张 tensor，与 sglang `fused_qkvzba_split_reshape_cat` 输出的 4 路（`mixed_qkv/z/b/a`）等价（`ba` 是 `b/a` 交错，layer 内部再 split）。

### 对 Qwen4-Exp forward 的影响

**Phase C 的 `qwen4_exp_model.cpp::LayerForward` 对 linear_attention 层的路径**：

```cpp
if (config_->gdn_config.IsFullAttentionLayer(layer_idx) == false) {
  // linear_attention 层，直接调 GatedDeltaNetAttention module（继承自 qwen3_5）
  layer_output = gated_deltanet_attention_.Forward(hidden_states, forward_batch, layer_idx);
}
```

**新增编码量**：**≈ 0 行 GDN kernel**（Qwen3.5 已铺好），只需在 model.cpp 里按 `layer_types` 分派即可。

### T10 status: ✅ **PASS — 复用 GatedDeltaNetLayer**

---

## T11 · QSA Indexer Diff

### 对比对象

| 侧 | 路径 | 说明 |
|:---|:---|:---|
| sglang | `python/sglang/srt/layers/attention/qsa/{qsa_indexer.py, kernel.py, glue.py, mqa.py, metadata.py, ...}` (~2500 行) | Qwen4-Exp 专用 QSA indexer 子系统（PR#36497 新增） |
| sglang qwen4_exp | `models/qwen4_exp.py::Qwen4ExpAttentionDecoderLayer` (L1478+) → `self.indexer = build_qsa_indexer(...)` + `qsa_mqa_prefill/decode` sparse attn | 消费方 |
| KsanaLLM | `csrc/layers/flash_sparse_mla_indexer_layer.{h,cpp}` | DeepSeek V4 DSA 的 sparse indexer（**MLA 家族**） |

### 判定结果 — ❌ **不可复用；Phase C 需要新增独立 QSA 子系统**

**证据链**：

1. **QSA vs DSA 是两种不同的稀疏索引器**：
   - **DSA (DeepSeek V4)**：面向 MLA，索引器读取 `k_lora`（compressed KV），使用 `flash_sparse_mla_indexer_layer::FlashSparseMlaIndexerParams` 里的 `k_norm_bias` / `weights` / MLA 结构参数。
   - **QSA (Qwen4-Exp)**：面向 MQA / GQA（`indexer_kv_heads=1`，`indexer_n_heads=4`），直接对 QK 做 fused 索引，无 `k_lora` / `MLA` 概念。sglang `QSAIndexer.__init__` 说明：*"Config-driven fused-QK, weight-free sparse-attention indexer"*（相较 DSA 的 `weights` 参数，QSA 是 **weight-free** 的）。

2. **接口不匹配**：
   | 概念 | DSA (`FlashSparseMlaIndexerParams`) | QSA (`QSAIndexer.__init__`) |
   |:---|:---|:---|
   | 输入 | `q` (含 MLA rope 部分) / `k_lora` (compressed) | `hidden_states` / `positions` / `forward_batch` |
   | 权重 | `k_norm_weight` + `k_norm_bias` + `weights` (MLA-specific) | 无 weight (`index_qk_proj` 权重在层外) |
   | 输出 | topk indices (with MLA layout) | topk indices for MQA/GQA sparse attn |
   | 后置 attn | `flash_sparse_mla_attention_layer` (MLA) | `qsa_mqa_prefill/decode` (MQA) |

3. **QSA 依赖的 CUDA kernel 集合在 KsanaLLM 完全缺失**：
   - `qsa_fast_topk` (sparse top-k with per-layer independent compression)
   - `average_pool_qsa_keys` (block-level compression to build key pool)
   - `expand_qsa_block_indices` (block → token index expansion)
   - `qsa_mqa_prefill` / `qsa_mqa_decode` (MQA sparse attention forward)
   - `build_group_ring_slots` / `build_pending_ring_slots` (metadata, host-side)
   - `build_rope_position_matrix` (RoPE-aware position mapping)

4. **权重命名对齐 HF `.safetensors`（layer 内部消费）**：
   ```
   model.language_model.layers.<n>.self_attn.indexer.index_qk_proj.weight
   model.language_model.layers.<n>.self_attn.indexer.k_layernorm.weight
   model.language_model.layers.<n>.self_attn.indexer.q_layernorm.weight
   ```
   这些权重目前**未在** `Qwen4ExpWeightLoader::IsQsaIndexerWeight()` 处理为具体加载路径（只计数警告）。

### Phase C QSA 落地方案

需要新增：
1. **CUDA kernel（移植自 sglang，走 port-kernel-to-ksanallm skill）**：
   - `qwen4_exp_qsa_topk/` — `qsa_fast_topk` + `average_pool_qsa_keys` + `expand_qsa_block_indices`
   - `qwen4_exp_qsa_mqa/` — `qsa_mqa_prefill` + `qsa_mqa_decode`（如需要）
2. **C++ Layer**：
   - `csrc/layers/nvidia/qsa_indexer_layer.{h,cpp}` — 封装 topk + pool + expand
   - `csrc/layers/nvidia/qsa_mqa_attention_layer.{h,cpp}` — sparse attention forward（如不复用现有 flash attention）
3. **Module**：
   - `csrc/modules/attention/qsa_attention.{h,cpp}` — 组装 `q_proj/k_proj/v_proj + q/k_layernorm + indexer + qsa_mqa`
4. **weight_loader 扩展**：
   - `Qwen4ExpWeightLoader` 增加 `indexer.index_qk_proj/k_layernorm/q_layernorm` 加载路径

**预估工作量**：3~5 个 CUDA kernel port + 2 个 layer + 1 个 module + weight_loader 拓展。**这是 Phase C 中最重的单项工程**（远超 hyper_connection / PLE 复杂度）。

### T11 status: ❌ **FAIL — 无法复用 flash_sparse_mla_indexer_layer；需 Phase C 新增独立 QSA 子系统**

---

## 汇总影响

| 决策点 | 澄清 §K 假设 | 本次结论 | Phase C 影响 |
|:---|:---|:---|:---|
| **K1 GDN kernel** | 尝试复用 `kda_attention_layer`（Kimi KDA）；不达则新增 | **不用 kda；复用 `GatedDeltaNetLayer`（Ksana 独立 GDN 子系统，Qwen3.5 已在用）** | ✅ 大幅节省工作量（几乎零 kernel 层新增） |
| **K2 QSA indexer** | 尝试复用 `flash_sparse_mla_indexer_layer`；不达则新移植 | **无法复用（DSA vs QSA 语义完全不同）；Phase C 需新增独立 QSA 子系统** | ⚠️ Phase C 最大新增项：3~5 个 CUDA kernel port + 2 个 layer + 1 个 module + weight_loader 扩展 |

**净效应**：GDN 完全免费复用（原预估 kda + 可能新移植的工作量清零），QSA 需要更投入（相当于把节省的 GDN 工作量投到 QSA 里）。**总体 Phase C 工作量与之前预估持平，但风险重心从 GDN 移到 QSA**。

## 建议

1. **修正 change-plan §B**：把 K1 的 kda 复用假设改成 "复用 `GatedDeltaNetLayer`"；把 K2 的 flash_sparse_mla_indexer 复用假设改成 "新增 QSA 子系统"。
2. **Phase C 优先级重排**：QSA 放最前面（它是 full_attention 层的核心），GDN 位仅需 model.cpp 内 `layer_types` 分派 boilerplate。
3. **可能的加速**：sglang QSA 与 DeepSeek V4 DSA 虽语义不同，但可能共享某些底层原语（如 top-k with mask）。Phase C QSA kernel port 阶段可以先 grep KsanaLLM 已有的 top-k 实现（`3rdparty/.../sglang/main/topk*`）作为潜在复用点。
