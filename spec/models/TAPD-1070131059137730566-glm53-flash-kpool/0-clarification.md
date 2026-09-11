---
spec_version: "1"
spec_type: change
id: "1070131059137730566"
status: draft
subdomain: models
cross_subdomains: [cache_manager]
complexity: XL
work_type: feature
---

> TAPD：[GLM-5.3-Flash 支持需求](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059137730566)
> 反写说明：本澄清由已合入提交 `e2a75f0ad9f530f6ca07f5c72287fdb4b4788969` 回溯，描述**已落地行为**，不是待开发需求。该提交跨 `models`（新增 glm5_next 模型全套 + DSA kPool 算子/layers/modules + attention_meta 重构）与 `cache_manager`（`MambaModelCacheLayout` 双布局注册 + `DsaKpoolTailCacheLayout`）两子域，主子域 `models`。按「影响面 ≥6 模块（glm5_next 模型 / attention_meta / kernels（dsa·mhc·kda）/ cache_layout / layers / modules/attention / configure 共 96 文件）、跨 2 子域」就高定为 XL。`work_type=feature` 按提交 `[feat] Support GLM-5.3-Flash` 落地。

### A. 工作类型（work_type）【必填，先于目标】
`feature` — 功能实现（新增能力/配置/对外行为）

次要动机：c4_indexer→通用 indexer attention_meta 重构含 refactor 成分；AOT Triton kpool 算子含 perf 成分。主类型仍是 feature。

### B. 目标（goal）

问题 1：GLM-5.3-Flash（model_type `glm5_next`：DeepSeek 风格 MoE + 纯 nope MLA（`qk_rope_head_dim=0`、`qk_nope_head_dim=256`）+ KDA/DSA-kPool 混合层 + mHC 超连接）此前无法在 KsanaLLM 加载与推理——无 config 解析分支、无模型实现、无权重装载器、无 `ModelInstance::Load` 路由。

问题 2：其 DSA indexer 使用 k-pool 压缩（`index_kpool` 个连续 indexer K token 经 softmax 加权聚合成一个 FP8 cache 条目，top-K 在 pool 粒度进行），现有通路均不支持：`TopKLayer` 只做 token 粒度 radix top-K；DSV4 C4 路径直接把 KV 压缩进缩减 block（与 kpool 的「block 保持 64 全量 FP8 槽、每 compress_ratio 个 block 一个 indexer 区域」几何不同）；未满 pool 的 token 需要 per-request tail ring 缓存，无对应 cache layout。

**为 GLM-5.3-Flash 建立 `glm5_next` 全链路支持（config 解析 → 权重装载 → attention_meta → forward 路由），并实现 DSA kPool 压缩通路（pool 聚合 FP8 cache、tail ring、pool 级 top-K 变换）与无 hc_head 权重的 mHC mean 归约路径。**

### C. 非目标（non_goals）

- 不含视觉塔 forward——`model.visual.` 权重仅被 `FilterWeightNames` 跳过（沿用 language_model 骨架），多模态能力不在本提交
- 不改 DSV3 / DSV4 / KimiK3 / KimiLinear 既有 forward 行为——共享 indexer attention meta 重构（c4 专属字段下沉、`InitCore` 的 compress_ratio 参数化、删恒分配的 `expanded_seq_len_tensor`）对存量模型行为等价，由既有单测保护
- kpool 路径判定不做独立配置开关——由 `(index_topk == 2048 && compress_ratio == 4)` 隐式推断；DSV4 C4 保持 `index_topk == 512`，两条 compress_ratio=4 路径不碰撞
- 不含 PD 分离 / 调度器改动；不含 AMD / Ascend 等非 NVIDIA 后端的 kpool / mHC-mean 实现
- pool 组选择数 `SGL_GROUP_TOPK`（默认 512）为编译期常量，不做成运行时可配

### D. 影响面（impact_surface）

- `csrc/configure/model_config.h` / `model_config_parser.cpp`（`DsaConfig.index_kpool`；`glm5_next` 分支：`text_config` 展平 + 顶层 `quantization_config` 合并）
- `csrc/model_loader/config_parser/model_config_parser_factory.cpp` / `weight_loader/model_weight_loader_factory.cpp`（glm5_next parser / loader 注册）
- `csrc/models/glm5_next/`（新增全套：`glm5_next_config.{h,cpp}` / `glm5_next_config_parser.{h,cpp}` / `glm5_next_model.{h,cpp}` / `glm5_next_weight_loader.{h,cpp}` + `attention_meta/` 四件套，含 410 行 builder / 280 行 config / 329 行 weight 三单测）
- `csrc/models/base/model_arch.{h,cpp}`（`ARCH_GLM5_NEXT` 双向注册）；`csrc/runtime/model_instance.cpp`（glm5_next 路由）
- `csrc/models/base/attention_meta/{c4_indexer_*, indexer_*}`（重构：c4 专属字段移除、`InitCore(compress_ratio)` 参数化、`expanded_seq_len_tensor` 删除）
- `csrc/models/kimi_k3/`（`mhc_buffers_` 提升至 `CommonModel`；`InitKimiK3FlashMeta` 提 protected 供 GLM 复用）；`csrc/models/deepseek_v3|v4/`（weight_impl / loader / meta_creator 适配重构）
- `csrc/modules/attention/{sparse_mla_indexer, multihead_latent_attention, kimi_delta_attention}.{h,cpp}`（kpool gate/ape 投影、纯 nope 支持）；`csrc/modules/basic/mhc_test.cpp`
- `csrc/layers/{flash_sparse_mla_indexer_layer, paged_sparse_mla_indexer_layer, topk_layer}.h` + `csrc/layers/nvidia/` 实现（kpool 14 个张量参数、`ForwardKPool`、`NO_ROPE` 接受、`pool_size` 参数）
- `csrc/kernels/nvidia/kpool_kernel_wrapper.{h,cpp}` + 单测（AOT artifact 封装：`KpoolGeometry` / `KpoolDecodeUpdateParams` / `KpoolAssembleScatterParams`）；`csrc/kernels/nvidia/triton_wrapper.cpp`
- `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/dsa/`（新增 `generate_kpool_assemble_scatter.py` / `generate_kpool_decode_update.py` / `kpool_*_kernel.py` / 两个 creator.sh / `kpool_topk_transform.{cu,h}` + 300 行单测）
- `3rdparty/LLM_kernels/.../mhc/`（新增 `mhc_mean.cu` + 单测）；`.../deepseek_v4/fused_rope_quant_scale.{cu,h}`（GLM 复用适配 + 单测重排）；`.../elementwise/concat_mla.cu`（`qk_nope_head_dim=256` + `QK_ROPE_HEAD_DIM=0` 编译期分支）
- `csrc/cache_manager/cache_layout/{cache_layout_factory.h, mamba_cache_layout.h}`（linear+dsa 混合放行：KLLM_CHECK 只再拒 dsv4；`use_dsa` 时注册 `kv-cache`=DsaBlockCacheLayout + `tail-cache`=DsaKpoolTailCacheLayout）；`dsa_kpool_cache_layout.h` + 单测（新增）
- `csrc/layers/nvidia/{flash_mla_attention_layer, flash_sparse_mla_attention_layer, paged_sparse_mla_attention_layer, mhc_layer}.cpp`、`csrc/layers/matmul_layer_factory.cpp`（适配）

本次不涉及：PD / 调度、serving 入口、其他既有模型行为。

### E. 行为不变量（invariants）

- 存量模型零行为变化：dsv3 / dsv4（C4 走 `index_topk==512`，仍走 `block_size /= compress_ratio` 缩减分支）/ kimi_k3 / kimi_linear 的 config 解析与 forward 路径不变；共享 meta 重构仅删 c4 专属字段并参数化 compress_ratio，由 `indexer_attention_meta_test` 等既有单测保护
- kpool 路径判定唯一且不碰撞：`use_kpool_ = (index_topk == 2048 && compress_ratio == 4)`；kpool 分支要求 `block_token_num == 64` 且不缩减 block（FP8 槽全量，pooled page 覆盖 `64 * compress_ratio` tokens，落在每 compress_ratio 个 block 的 indexer 区域）
- tail ring 几何：`tail_token_num = index_kpool - 1 + GetDecodeTokenNumThreshold()`；每层 k / score 两等大区域（`tail_token_num * index_head_dim * sizeof(weight_data_type)`）；`DsaKpoolTailCacheLayout::GetKvCacheLayerOffsets` 仅接受 `"k"` / `"score"`，其余 throw
- tail 布局不入主 KV 循环：`DsaKpoolTailCacheLayout::GetActiveKvCacheTypes()` 返回空
- 纯 nope MLA 约束：`mla_use_nope=true` 时 `qk_rope_head_dim` 必须为 0、`qk_head_dim == qk_nope_head_dim + qk_rope_head_dim`（KLLM_CHECK）；`rope_head_dim == 0` 时跳过 RoPE 初始化且 `PositionEncoding::NO_ROPE` 合法
- 层表全覆盖：`kda_layers`（0-based，入 KimiLinearAttnConfig 时 +1 转 1-based）与 `full_attn_layers` 必须恰好覆盖每个 decoder layer 各一次（重复 / 缺失 / 越界均 KLLM_CHECK 失败）；`use_mla = full_attn_layers 非空`、`use_dsa` 恒 true
- mHC 双路径：`fn_w`（hc_head 权重）为空 → `InvokeMhcMeanReduce`（等价 `hidden.unflatten(-1,(hc_mult,hidden_dim)).mean(-2)`，要求 `hidden_dim*hc_mult == hidden.shape[1]`）；非空 → 原 DeepGEMM + Triton fuse 路径不变
- kpool state 槽位：复用 DSV4 `CompressorSlotResource`；`layer_kpool_state_ptr_tensor` 布局固定 `[1 + 2*layer_num_on_node]`（slot0=total_block_num 惰性，1+2i=k 指针，2+2i=score 指针），Init 存偏移、Prepare 解析为绝对指针
- `MambaModelCacheLayout` 在 `use_dsa` 时要求 `index_kpool > 1`（KLLM_CHECK），且 `use_linear_attn + use_dsa` 混合合法、`use_linear_attn + use_dsv4_attn` 仍拒绝
- kpool / mHC GEMM 相关权重（gate / ape）要求 fp32 存储：GLM-5.3-Flash 以 bf16 发售，装载期 host bf16 → device → cast fp32（仅接受 fp32/bf16 源）
- `TopKLayer` 仍要求 `k ∈ {512,1024,2048}`；kpool 新增 `pool_size > 0` 校验

### F. 功能分支（functional_branches）

- MLA 层 vs KDA 层派发：`kimi_linear_config.IsKdaLayer(layer_idx)` 为真构造 `kda_`（KimiDeltaAttention，真实 forward 非 stub），否则构造 `mla_`；`CommonAttn` 按 `mla_` 非空派发
- dense vs MoE 派发：`layer_idx >= first_k_dense_replace` 走 MoE（`moe_` + shared expert + expert gate，`use_vllm_moe`、noaux_tc），`<` 走 dense `mlp_`
- kpool vs DSV4 C4：Init 期 `use_kpool_` 分支——kpool 要求 `block_size == 64` 不缩减；C4 走 `block_size % compress_ratio == 0` 后缩减
- extend（assemble）vs decode（update）：extend 按 per-pool 计划（`kpool_assemble_req / n_from_tail / chunk_src_start / tail_logical_base / write_loc`）softmax tail+chunk 后 FP8 量化写页；decode 对 tail 窗口 softmax、pool 关闭时写 FP8 页、新 token 恒写 tail slot
- 整除 / 非整除 tail：`kpool_tail_*` scatter 计划仅在存在非整除尾巴时填充；`n_pools == 0` 跳过 assemble launch
- `rope_head_dim == 0`（纯 nope）：跳过 `InitYarnRotaryEmbedding`；`concat_mla` 走 `QK_ROPE_HEAD_DIM=0` 编译期空操作分支；`qk_nope_head_dim=256` 新增向量类型
- nextn / MTP 层：`GetIndexerSkipLayers`（env `KLLM_INDEX_TOPK_PATTERN` / `_FREQ` / `_OFFSET` 可覆盖，GLM 默认空）跳过部分 indexer 权重；cache layout 的 `node_layer_num` 计入 nextn 层
- mHC 有 / 无 hc_head 权重双路径（见不变量）；`use_mhc` 默认 true（GLM 架构必带超连接），显式 `"mhc": false` 会被 `KLLM_CHECK_WITH_INFO` fail-fast 拒绝

### G. 建议测试点（suggested_tests）

- id: T01
  scenario: `glm5_next_config_parser_test`——backbone 解析（MoE 字段映射 n_routed_experts/first_k_dense_replace/noaux_tc、纯 nope MLA 校验、kda_layers 0-based→1-based、full_attn_layers 补全、重复/越界/未覆盖层 id 报错、mhc/hc_mult、index_kpool 默认 1）
  expect: 字段映射正确；非法层表 / `mla_use_nope` 且 rope_dim≠0 → `KLLM_CHECK` 失败
  covers: 层表全覆盖不变量、纯 nope MLA 约束
  check_type: unit
- id: T02
  scenario: `glm5_next_attention_meta_builder_test`——kpool 元数据构建（state indices / seq lens、assemble 计划 4+1 张量、tail scatter 计划、`layer_kpool_state_ptr_tensor` 槽位布局、shared 张量形状）
  expect: host 暂存与 device tensor 形状/取值与公式一致
  covers: kpool state 槽位不变量、整除/非整除 tail 分支
  check_type: unit
- id: T03
  scenario: `glm5_next_weight_loader_test`——`CanonicalizeName`（`model.language_model.` 前缀剥离、`shared_experts`→`shared_expert`）、`FilterWeightNames`（`model.visual.` skip、pipeline 层范围、非 master embedding / 非 tail lm_head skip）、bf16→fp32 device cast
  expect: 重映射与过滤规则逐一命中；非 fp32/bf16 dtype 报错
  covers: 权重 fp32 化不变量
  check_type: unit
- id: T04
  scenario: `kpool_topk_transform_test`——pool 级 radix top-K + page table 变换（pool_size>1、group 展开 ×pool_size、tail append 预留列、prefill batch_indices 直查 vs decode dispatch、page_bits 2 的幂）
  expect: 选块与索引变换与 CPU 参考一致
  covers: pool 级 top-K 功能分支
  check_type: unit
  carrier: sm90 实机（CUDA kernel，PDL）
- id: T05
  scenario: `kpool_kernel_wrapper_test`——AOT Triton artifact 装载与 `KpoolDecodeUpdate` / `KpoolAssembleScatter` 真实 launch（tail ring 读写、FP8 页写入、n_pools==0 跳过）
  expect: launch 成功且 `cudaGetLastError()==cudaSuccess`
  covers: extend/decode 双分支、空 pool 计划分支
  check_type: unit
  carrier: sm90 实机
- id: T06
  scenario: `dsa_kpool_cache_layout_test`——tail 布局几何（`tail_token_num = index_kpool-1+decode_threshold`、k/score 等大区域、含 nextn 层的 node_layer_num、非法 layer_index / kv_cache_type throw、`GetActiveKvCacheTypes()` 为空）
  expect: 偏移与 block size 与公式一致；非法入参 throw
  covers: tail ring 几何不变量、tail 不入主 KV 不变量
  check_type: unit
- id: T07
  scenario: `mhc_mean_test` + `mhc_test.cpp`——mean 归约 kernel 数值（等价 `unflatten(...).mean(-2)`）与 `Mhc` 模块 fn_w 空 / 非空双路径
  expect: 数值对齐参考；fn_w 空走 mean、非空走 DeepGEMM 路径
  covers: mHC 双路径不变量
  check_type: unit
- id: T08
  scenario: `topk_layer_test`——`ForwardKPool`（k=2048 / pool_size=compress_ratio）输出形状与取值；原 `ForwardV2` 用例不回归（Init 新增 pool_size 参数后旧调用兼容）
  expect: kpool 输出 `[num_works, out_cols]` INT32；V2 行为不变
  covers: kpool 判定不碰撞不变量
  check_type: unit
- id: T09
  scenario: 共享重构回归——`concat_mla_test`（nope 256 / rope 0）、`fused_rope_quant_scale_test`、`indexer_attention_meta_test`（c4 字段删除后 dsv4 路径不破坏）
  expect: 改造前后用例全过
  covers: 存量模型零行为变化不变量
  check_type: unit
- id: T10
  scenario: 端到端 GLM-5.3-Flash 推理——真实权重加载（bf16 + 顶层 quantization_config）、MLA/KDA 混合层 forward、mHC、prefill/decode 双路、与参考实现对齐
  expect: 生成质量与 HF/官方参考一致；无运行期错误
  covers: 全部功能分支集成
  check_type: manual
  note: 需 GLM-5.3-Flash 真实权重与 sm90 环境，单测为本地验证上限

### H. 资源/硬件约束（resource_constraints）

- kpool / mHC kernel 要求权重 fp32 存储，GLM-5.3-Flash 发售为 bf16 → 装载期同步 host→device 拷贝后 device cast（瞬时显存 = bf16 原值 + fp32 副本，仅限 gate/ape 等 kernel 直连权重）
- indexer cache 为 FP8（E4M3）；kpool 页几何下每 compress_ratio 个 block 才有一个 indexer 区域（显存相对 C4 更省）
- DSA kpool / mHC-mean kernels 仅 NVIDIA 后端（`ENABLE_CUDA`，sm90 PDL：`cudaGridDependencySynchronize`）
- kpool state buffer：`[slot_pool_capacity, block_cache_size]` DEVICE BYTES 连续池，slot 复用 DSV4 `CompressorSlotResource`（per-request，非 prefix-cache 兼容）
- mHC `hc_mult=4` 使 hidden 状态在超连接内部 4 倍扩张（`mhc_buffers_` 共享池，已提升至 CommonModel 避免逐层重复分配）

### I. 回退方案（rollback）

- revert 本 commit 即完全回退：glm5_next 全部为新文件；接线点（model_arch / model_instance / factory / parser）恢复后存量模型不受影响
- 配置天然门控：模型仅由 `model_type == "glm5_next"` 路由触达；kpool 分支额外要求 `index_topk==2048 && compress_ratio==4`，其他模型配置不命中
- 共享重构（c4_indexer→indexer 通用化、mhc_buffers_ 提升、linear+dsa 混合放行）回退须同步 dsv3 / dsv4 / kimi_k3 / glm5_next 引用点，不能单独回退一半

### J. 风险备注（risk_notes）

- kpool 路径靠 `(index_topk==2048 && compress_ratio==4)` 隐式推断而非显式配置：未来若有模型恰好同配但语义非 kpool，会静默误入 kpool 分支（靠 `block_size==64` KLLM_CHECK 兜底报错）
- `CacheLayoutFactory` 放开了 `use_linear_attn + use_dsa` 组合校验（原 KLLM_CHECK 拒绝）：除 GLM 外尚无第二用户，若 kimi_linear 系模型被误配 `use_dsa` 将进入未验证组合
- 共享 meta 重构删除了原「Always allocate」的 `expanded_seq_len_tensor`：dsv4 C4 路径**已实机回归验证无影响**（2026-09-03 确认），残余风险仅剩后续改动的单测保护（`indexer_attention_meta_test`）
- bf16→fp32 权重 cast 是同步拷贝：百 B 级权重中 gate/ape 虽小，但若后续把更多权重纳入 fp32 强制集，装载时长与显存峰值会劣化
- AOT Triton artifact 按几何特化（PS/TS/HD/SPP 四维）：kpool 组合爆炸时编译产物体积与首次装载耗时需关注（creator.sh 生成 + KpoolGeometry 匹配）
- `SGL_GROUP_TOPK=512` 编译期常量与运行时 `index_topk=2048` 的语义耦合：改 topk 配置不会改组选择数，需二进制级一致

### K. 需要人确认的点（待确认清单）

- [x] [?] TAPD 单范围 vs 本提交范围 — ✅ 已确认：本提交即该单全部，视觉塔 / 量化变体无后续 MR（2026-09-03）
- [x] [?] `use_linear_attn + use_dsa` 混合放行是否有 GLM 之外的计划用户 — ✅ 已确认：仅 GLM，无意扩展；kimi 系误配风险保留在 §J（2026-09-03）
- [x] [?] dsv4 C4 端到端在 `expanded_seq_len_tensor` 删除后是否已实机回归 — ✅ 已确认：已实机回归过，§J 第三条风险降级为「已验证，单测保护即可」（2026-09-03）
- [AUTO?] T10 端到端挂真实 GLM-5.3-Flash 权重 + sm90 环境执行（单测为本地验证上限）
- [AUTO?] `SGL_GROUP_TOPK` 默认 512 与 GLM `index_topk=2048 / index_kpool` 语义匹配（按「pool 组 top-K=512、展开后覆盖 2048」理解）
