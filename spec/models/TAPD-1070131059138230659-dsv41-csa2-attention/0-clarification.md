---
spec_version: "1"
spec_type: change
id: "1070131059138230659"
status: draft
subdomain: models
cross_subdomains:
  - cache_manager
complexity: XL
work_type: feature
---

# DeepSeek-V4.1 CSA2 压缩稀疏注意力支持

> 需求来源：commit a949f4b（`[feat] Support CSA2`）回溯澄清，关联 TAPD story #1070131059138230659（拉取超时，按 F1 降级为 commit 素材，见 §K 首条）。主子域为 `models`；V4.1 cache layout 跨 `cache_manager`。
>
> 复杂度说明：涉及 configure / models / modules/attention / layers / cache_manager / kernels（主仓 + 3rdparty/LLM_kernels）≥6 个模块，按影响面就高定为 `XL`。

### A. 工作类型（work_type）【必填，先于目标】

`feature` — 功能实现（为 DeepSeek-V4.1 新增 CSA2 压缩稀疏注意力前向路径）。

### B. 目标（goal）

DeepSeek-V4 已实现第一代 CSA（compress ratio 4/128 的 gated-pooling 压缩 + 稀疏 MLA indexer）。DeepSeek-V4.1 采用新一代 CSA2 注意力：轻量 token 压缩（每层 ratio 1 或 2）、按层角色的 KV cache 共享（仅 kv-source 层落 cache，index-source/非源层复用）、层级式 indexer 候选块预筛（candidate blocks top-k）；当前仓库无法承载该结构。

**在保持 DeepSeek-V4（ratio 4/128）既有路径行为不变的前提下，为 DeepSeek-V4.1 落地 CSA2 前向路径：ratio 1/2 压缩器（C1/C2 融合 kernel + CompressorV41 模块）、kv-source 专属的 DeepSeekV41 cache layout、层级 indexer 候选块过滤（Triton AOT kernel + topk2048）、以及配套 attention_meta 工厂与 Dsv41AttnConfig 配置结构。**

### C. 非目标（non_goals）

- 不改变 DeepSeek-V4（compress_ratio ∈ {4,128}）既有压缩、indexer 与 cache 布局行为；`c4_indexer` 以全 0 hierarchical 参数保持原语义。
- 不含 `Dsv41AttnConfig` 的 checkpoint JSON / config 解析 wiring 与真实 V4.1 权重加载适配（本 commit 中该配置仅由测试构造，是否属于本需求验收范围见 §K BLOCK 项）。
- 不含 scheduler / 服务层 / PD 分离 / prefix cache 等 cache 复用策略改动。
- 不含非 NVIDIA 后端（全部 kernel 位于 `csrc/kernels/nvidia` 与 `3rdparty/LLM_kernels/.../nvidia`）。
- 不含 FP8 cache 行格式之外的量化方案与层级模式的参数泛化（block_size 固定 8、topk_blocks 固定 2048）。

### D. 影响面（impact_surface）

- 配置结构：`csrc/configure/model_structures.h`（新增 `Dsv41AttnConfig`）、`csrc/models/base/base_model_config.h`（`dsv41_attn` 指针）、`csrc/configure/schedule_config_parser.cpp`（格式化微调）
- V4.1 模型与元数据（新增目录）：`csrc/models/deepseek_v41/{deepseek_v41_config.h, attention_meta/deepseek_v41_attention_meta.*, _builder.*, _creator.*, deepseek_v41_compressor_builder.*}`
- V4 侧配套调整：`csrc/models/deepseek_v4/attention_meta/{deepseek_v4_attention_meta.*, deepseek_v4_compressor_builder.*, deepseek_v4_attention_meta_creator.cpp}`
- 基座元数据扩展：`csrc/models/base/attention_meta/{indexer_attention_meta.h, indexer_attention_meta_builder.cpp, indexer_attention_meta_test.cpp, dsa_shared_attention_meta.*, indexer_shared_attention_meta.*}`
- Module 层：`csrc/modules/attention/{compressor_v41.h/.cpp(新), compressor_v41_test.cpp(新), sparse_mla_indexer.h/.cpp, dsv4_mqa.h/.cpp, compressor.cpp, compressor_test.cpp, c4_indexer.cpp}`
- Layer 层：`csrc/layers/{compressor_layer.h, flash_sparse_mla_indexer_layer.h}`、`csrc/layers/nvidia/{compressor_layer.cpp, flash_sparse_mla_indexer_layer.cpp, paged_sparse_mla_indexer_layer.cpp}`
- Cache layout：`csrc/cache_manager/cache_layout/{deepseek_v41_cache_layout.h(新), cache_layout_factory.h, cache_layout_test.cpp, mamba_cache_layout_test.cpp}`
- Kernel 封装与测试（主仓）：`csrc/kernels/nvidia/{candidate_blocks.h(新), candidate_blocks_test.cpp(新), triton_wrapper.h/.cpp}`；CMake：`csrc/kernels/{CMakeLists.txt, nvidia/CMakeLists.txt}`、`csrc/models/CMakeLists.txt`、`csrc/modules/CMakeLists.txt`
- Kernel 实现（3rdparty/LLM_kernels）：`.../nvidia/others/sglang/main/deepseek_v41/`（C1/C2 CUDA kernel + 测试 + Triton AOT 生成脚本）、`.../main/topk/`（page_table 可空化）、`.../nvidia/swa_topk_idxs/`（整目录删除，父提交即无调用点的死代码）、相关 CMakeLists
- 推理路径：DeepSeek-V4.1 模型 forward（compressor → indexer → MQA attention）全前向链

### E. 行为不变量（invariants）

- V4 兼容：`dsv4_attn != nullptr && dsv41_attn == nullptr` 时，cache layout 工厂仍创建 `DeepSeekV4ModelCacheLayout`，`c4_indexer`/sparse indexer 的 hierarchical 三参数为全 0，V4 前向行为与改动前逐位一致。
- 仅 `kv_source_layer_ids` 内的层分配并写入主 KV cache；非源层 `GetKvCacheLayerOffsets` 返回的 offset 与最近的前一个 kv-source 层别名（不新增显存占用）；ratio-0 层主 KV footprint 为零。
- ratio 1：每个 token 都完成 C1 存储（`c1_out_loc` 全部 ≥ 0）；ratio 2：仅奇数位置完成 pair pooling 并落 cache（`c2_out_loc` 在偶数位为 -1，kernel 跳过写），偶数 token 仅驻留 state ring。
- C1 主 KV 存储行 = 512 字节 fp8_e4m3（nope+rope 整行，无 per-row scale）；indexer K 存储行 = 128 字节 fp8 abs-max 组 + 1 个 fp32 scale；两条格式契约由 kernel 与 layout 共同遵守。
- 层级 indexer 仅当 `candidate_source_layer_id >= 0 && candidate_block_size > 0` 启用；启用时必须满足 `candidate_block_size == 8`、`candidate_topk_blocks == 2048`、候选源层 compress_ratio == 1（`KLLM_CHECK_WITH_INFO` 强制，违反即报错退出）。
- 层级候选发布：源层对新可见块 pinned +inf 保证入选；消费层（`layer_idx > candidate_source_layer_id`）只在已发布候选块内计分，块外 logits 被屏蔽。
- 纯 index-source 层跳过 wk 投影与 indexer K 存储，其 `wk` 输入改由 kv-source 层 compressor 发布的 pre-RoPE latent 提供（`SparseMlaIndexer::Forward` 的 `latent` 入参）。
- C2 state ring：`ring_size >= 2`（无投机解码 = 2；有 draft 时取 pow2 ≥ 2+draft），行寻址 `slot_id * ring_size + pos % ring_size`。
- topk kernel：`page_table == nullptr` 时跳过 page 变换直接输出 raw indices，原有传 page_table 的调用行为不变（该可空分支为层级候选过滤路径新增能力；被删 `swa_topk_idxs` 在父提交即无调用点，属死代码清理，非语义承接）。

### F. 功能分支（functional_branches）

- 压缩比分流：`compress_ratio ∈ {1,2}` 时 `dsv4_mqa` 挂载 `CompressorV41` + `SparseMlaIndexer`（`∈ {4,128}` 维持原 V4 compressor 分支）；ratio 1 走 `ForwardC1`，ratio 2 按 prefill/decode 分别走 `ForwardC2Prefill` / `ForwardC2Decode`（`flash_c2_prefill` 同时作为 MTP-verify 入口）。
- 层角色三分支：kv-source（写 cache + 发布 latent）、index-source（只读共享 indexer cache、跳过 wk 与 K store）、非源层（offset 别名前一个 kv-source 层）。
- 层级 indexer 模式：`hierarchical_mode_ = 0`（关，走原 topk 路径）/ `1`（源层：causal mask → 块分数 → topk2048 发布候选表）/ `2`（消费层：flags 标记 + mask 屏蔽块外 logits）。
- flash（prefill）与 paged（decode）双路径：`IsPaged`（input_len==1 且有前缀）判定，dp group 内 `dp_reqs`/`dp_tokens` 切分共享张量视图。
- 失败路径：compress_ratio 非 {1,2}、hierarchical 参数违反硬约束、`InflightResourceManager` 未接线（compressor slot 取不到）均 `KLLM_CHECK_WITH_INFO` 显式报错。

### G. 建议测试点（suggested_tests）

> 回溯文档：以下测试点与 commit a949f4b 已落地的测试一一对应，作为该需求的可执行验收基线。

- id: T01
  scenario: C1 kernel（`flash_c1_norm_rope_store`）norm/无 norm 两分支、RoPE 位置（C1 vs C2 tail 的 positions-1）、fp8 存储行数值、`out_loc < 0` 跳写
  expect: 与逐元素 CPU 参考实现数值一致；跳写行 cache 不被污染
  covers: invariant「C1 存储行格式」/「ratio 1 每 token 落 cache」
  check_type: unit
  check_id: `3rdparty/.../deepseek_v41/c1_test.cu`
- id: T02
  scenario: C2 kernel（`flash_c2_decode/prefill`）奇偶 pair 闭式 softmax pooling、state ring 跨 batch 状态保持、偶数位只驻留不写、MTP-verify 入口行为
  expect: 奇数行 latent 与 oracle 一致；偶数行输出未写；ring 行寻址正确
  covers: invariant「ratio 2 仅奇数位落 cache」/「C2 ring 寻址」
  check_type: unit
  check_id: `3rdparty/.../deepseek_v41/c2_test.cu`
- id: T03
  scenario: `CompressorV41` 模块前向（ratio 1 wkv / ratio 2 wkv_gate），fp32 与 bf16 内部状态 dtype 两分支
  expect: 输出 latent 形状 [total_tokens, 512] 且数值与参考一致；workspace 复用无越界
  covers: functional_branch「压缩比分流」
  check_type: unit
  check_id: `csrc/modules/attention/compressor_v41_test.cpp`
- id: T04
  scenario: 层级候选过滤（`ApplyCandidateFilter`）源层发布 topk2048 候选 / 消费层块外屏蔽 / 新块 pinned +inf / `page_table=nullptr` raw indices
  expect: 候选表与暴力 top-k 一致；被屏蔽位置不产生 topk 候选
  covers: invariants「层级候选发布」「topk page_table 可空」
  check_type: unit
  check_id: `csrc/kernels/nvidia/candidate_blocks_test.cpp`
- id: T05
  scenario: `DeepSeekV41CacheLayout`：kv-source 分配 [indexer|attention] 对、非源层别名、index-source 组合、ratio-0 零 footprint、SWA 布局统一步长寻址
  expect: 各层 offset 满足别名/零占断言；`GetBlockCacheSize` 与解析式一致
  covers: invariant「仅 kv-source 层占显存」
  check_type: unit
  check_id: `csrc/cache_manager/cache_layout/cache_layout_test.cpp`（V4.1 用例组）
- id: T06
  scenario: indexer attention meta 分块/索引：compress_ratio 2 的 cu_seq_len、prefix 导致的 KV split、chunk 切分重启计数
  expect: 与 compress_ratio 4 的既有行为对照语义正确
  covers: functional_branch「flash/paged 双路径」
  check_type: unit
  check_id: `csrc/models/base/attention_meta/indexer_attention_meta_test.cpp`
- id: T07
  scenario: V4 回归：原 `compressor_test` / V4 cache layout / dsv4_mqa 用例全量通过
  expect: 零回归
  covers: invariant「V4 兼容」
  check_type: unit
  check_id: `csrc/modules/attention/compressor_test.cpp` 等
- id: T08
  scenario: 真实 DeepSeek-V4.1 checkpoint 加载并推理（若 §K 端到端口径确认为验收范围）
  expect: [待定] 输出正确性/吞吐门槛由 TAPD story 验收标准补齐
  covers: goal 整体
  check_type: manual
  check_id: [待定]

### H. 资源/硬件约束（resource_constraints）

- 仅 NVIDIA 后端；C1/C2 kernel 使用 FP8 e4m3 存储与 PDL（prefill parking 依赖 grid 顺序等待），最低 SM 架构 [待定]（见 §K）。
- 层级候选 cubin 以 group=8（=candidate_block_size）烧录进产物；构建期由 CMake 调 `candidate_blocks_creator.sh` 用 Triton AOT 生成（脚本限定单 GPU 编译，构建环境需 GPU + python/triton）。
- ratio-2 ring 状态驻留显存 `[slot_pool_capacity, c2_slot_num, block_cache_size]`，复用 V4 `compressor_slot` inflight 池，依赖 `InflightResourceManager` 在 worker 线程启动前完成接线。
- 层级模式硬约束：block_size==8、topk_blocks==2048、候选源层 ratio 1（KLLM_CHECK 强制，不支持参数泛化）。

### I. 回退方案（rollback）

- 无运行时开关，靠配置指针天然隔离：`BaseModelConfig.dsv41_attn == nullptr` 时所有新路径（cache layout 工厂分支、`SparseMlaIndexer`/`dsv4_mqa` V4.1 分支、hierarchical 参数）均不激活，V4 及其他模型行为不受影响。
- 回退操作：整体 revert 单个 commit a949f4b（含 3rdparty/LLM_kernels 内 kernel、`swa_topk_idxs` 删除与 CMake 变更一并回退）；无数据格式/持久化迁移负担。

### J. 风险备注（risk_notes）

- `Dsv41AttnConfig` 无解析 wiring：仓库内仅测试手工构造 `dsv41_attn`（`cache_layout_test`/`compressor_v41_test`），未见 model JSON → 配置的解析路径；真实 checkpoint 接入时会出现"结构就绪但字段无法注入"，层级/kv-source 语义全靠这些字段驱动。
- `swa_topk_idxs` 整目录删除：经评审核实（go_only SR-1，git grep 父提交仅自引用）该 kernel 无任何调用点，属死代码清理、无断链风险；topk `page_table==nullptr` 分支为层级候选路径新增能力，与旧 kernel 无承接关系。
- C2 ring 依赖 inflight slot 生命周期（调度侧分配/驱逐 vs forward 异步执行）：时序错配时 odd token 可能读到过期 partner 分数，且无显式检测。
- `ring_size` 的 pow2 ≥ 2+draft 约束在调度侧的保证点不明确；违反时 `pos % ring_size` 寻址静默错读。
- Triton cubin 构建依赖 GPU 可见的构建环境；无 GPU 的 CI/容器环境会在 CMake 阶段失败（`candidate_blocks_creator.sh` 硬需求）。

### K. 需要人确认的点（待确认清单，本项目沿用 wx 三级标记）

- [ ] [BLOCK] TAPD story #1070131059138230659 拉取超时（内网 MCP 不可达，F1 降级）：本澄清由 commit a949f4b 回溯生成，需求原文未核对；需事后补拉核对标题/描述/验收标准与本文是否一致
- [ ] [BLOCK] `Dsv41AttnConfig` 注入路径：本 commit 未含 checkpoint JSON → 配置的解析 wiring。真实模型接入（含字段名约定）是本需求验收的一部分，还是后续单独需求？
- [ ] [?] model_instance 路由：`deepseek_v41` model_type 经 substring 匹配落到 `deepseek_v4` 实例（复用 DeepSeekV4Model/WeightLoader，未新增 V4.1 模型类）是否即最终接入方案
- [ ] [?] 端到端验收口径：是否要求真实 V4.1 权重推理通过（T08），还是仅 kernel/模块/布局单测（T01~T07）即可视为本需求完成
- [ ] [?] SM 架构下限：FP8 e4m3 + PDL 需要明确支持的最低 SM（SM90 / SM100 / SM120）
- [ ] [AUTO?] MTP draft 场景的 `ring_size`（pow2 ≥ 2+draft）取值是否由调度侧统一保证——AI 倾向按"本期仅 ring_size=2（无投机），draft 场景待调度侧落地"处理
