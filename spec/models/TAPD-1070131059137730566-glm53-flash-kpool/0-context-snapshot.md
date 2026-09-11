## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5
- 关键结论数：5；待确认缺口数：3
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域划分真源 — 结论摘要：`glm5_next` 模型 / attention_meta / layers / kernels 归 `models`；`cache_layout` 归 `cache_manager`；本需求跨两者，主 `models`
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md` §5 — 相关原因：cache_layout 工厂判型与布局偏移规则 — 结论摘要：判型优先级 `use_dsv4_attn → use_dsa → use_mla → 默认 MHA`；`DsaKpoolTailCacheLayout` 是**新增 block 布局**（注册名 `tail-cache`，与 `kv-cache` 双注册于 `MambaModelCacheLayout`），且 factory 放开 `use_linear_attn+use_dsa` 组合——ai_docs 未收录，本提交为新增真源
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` §5 — 相关原因：新模型接入路径与 attention_meta 工厂 — 结论摘要：接入 = 继承 `CommonModel`/`CommonWeight` + `ModelInstance::Load()` 按 model_type 路由 + 覆写 `CreateCustomAttentionMetaCreator`；`Glm5NextAttentionMetaCreator` 继承 `KimiK3AttentionMetaCreator`（后者继承 DSV3）形成三层复用链，ai_docs 仅列 DSV3/V4/KimiK3 creator，需更新
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — 相关原因：kernel wrapper 落点约定 — 结论摘要：nvidia 侧算子经 `csrc/kernels/nvidia/*_kernel_wrapper` 封装（kda 先例）；`kpool_kernel_wrapper` 是新增落点，封装 3rdparty AOT Triton artifact，符合约定
- `ai_docs/code_wiki/10.1. 加载流程与多格式.md` — 相关原因：权重名重映射先例 — 结论摘要：`BaseModelWeightLoader` 承载重命名/复制/类型转换；`Glm5NextWeightLoader` 的 `CanonicalizeName`（`model.language_model.` 前缀剥离 + 复数→单数）与 bf16→fp32 device cast 沿用该底座

## B. 关键结论（供 go 编码遵守）
- 新模型接入须同时补四处注册：`model_arch.{h,cpp}`（ARCH 枚举双向表）、`model_instance.cpp`（Load 路由）、`model_config_parser.cpp`（type 分支 + text_config 展平）、`model_weight_loader_factory.cpp`——漏任一处即 glm5_next 无法加载（见 `8.1 §接入路径`）
- `MambaModelCacheLayout` 的 `use_dsa` 分支要求 `index_kpool > 1`，且注册顺序为 `kv-cache`(DsaBlockCacheLayout) + `tail-cache`(DsaKpoolTailCacheLayout) + `mamba-state`(KDA)；tail 布局 `GetActiveKvCacheTypes()` 返回空，不得加入主 KV 循环（见 `6.2 §5`）
- 混合注意力模型的 attention_meta 复用走继承链而非复制：GLM→KimiK3→DSV3 逐层叠加（GLM 仅新增 kpool 状态步骤）；改 KimiK3/DSV3 meta 会波及 GLM，改动须三模型同测
- kpool 权重（gate/ape）与 mHC GEMM 要求 fp32：新权重接入时先判 dtype，bf16 源走 `CastHostTensorToFp32Device`（仅 fp32/bf16 合法），禁止直接消费 bf16 指针
- c4_indexer→indexer 通用化后，dsv4 C4 专属字段不得回流到 `base/attention_meta` 公共层；C4 特化留在 dsv4 侧

## C. 待确认缺口（ai_docs 未覆盖）
- kpool pool 语义细节 — 假设：softmax 池化权重来自 gate 投影打分，pool 关闭时写 FP8 页、未满 pool 进 tail ring，decode 每 token 更新 tail — 影响：若实际是懒 flush 或其它时机，T02/T05 断言方向需修正
- mHC（超连接）无 hc_head 的 mean 归约 — 假设：GLM 变体无 hc_head 权重属官方设计而非权重裁剪 — 影响：若官方另有 hc_head，装载会静默走 mean 路径产生错误输出（无报错）
- kpool state slot 复用 DSV4 `CompressorSlotResource` — 假设：slot 分配/回收契约与 DSV4 压缩器状态完全一致（per-request、SplitFuse OK、DP 对齐）— 影响：若 DSV4 侧有专属回收逻辑会与 GLM 生命周期不符

## D. 供 review 核对的约束清单
- 不改 dsv3 / dsv4 / kimi_k3 / kimi_linear 既有行为；共享重构仅限字段下沉与参数化，dsv4 C4 仍走 `block_size /= compress_ratio` 缩减分支
- kpool 判定 `(index_topk==2048 && compress_ratio==4)` 不得引入独立开关；DSV4 C4 `index_topk==512` 不碰撞
- `tail-cache` 布局不入主 KV 循环；`GetKvCacheLayerOffsets` 仅接受 `"k"`/`"score"`
- `mla_use_nope=true` ⇒ `qk_rope_head_dim==0`；`rope_head_dim==0` 跳过 RoPE 初始化、`NO_ROPE` 合法
- kda_layers 0-based 入库前 +1（KimiLinearAttnConfig 1-based 语义）；层表全覆盖校验不得放宽
- `model.visual.` / `rotary_emb.inv_freq` 权重 skip；`model.language_model.` 前缀与 `shared_experts→shared_expert` 重映射
- factory：`use_linear_attn+use_dsa` 放行、`use_linear_attn+use_dsv4_attn` 仍拒绝（KLLM_CHECK）
- kpool/mhc kernel 直连权重 fp32（bf16 源 device cast）；AOT artifact 几何键 PS/TS/HD/SPP 与 `KpoolGeometry` 一致
