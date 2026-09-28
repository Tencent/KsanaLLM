### A. 问题分析与方案总述

- **问题分析**：DeepSeek V4.1 Flash 在 KsanaLLM 中缺少 engram 推理路径。engram 是一种 n-gram embedding 技术，通过压缩 token → 多层哈希 → ~100GB 嵌入表行查找 → FP8 反量化 → warp-reduce gate 将 n-gram 上下文信息融入 hidden-state 残差流。模型在 layer 1 和 layer 14 各有独立的 engram embedding table（每层 ~100GB，FP8 e4m3，block_size=32，head_dim=256）和共享的 wkv/gate 投影参数。当前仓库已有 DeepSeekV4Model 基类，V4.1 以继承方式扩展。

- **方案总体思路**：采用**继承 DeepSeekV4Model + 注入 EngramModule** 的架构：
  1. 模型层（`deepseek_v4_1/`）：新增 `DeepSeekV41Config`/`DeepSeekV41Model` 等 5 个文件，继承 V4 父类，重写 `CreateLayers`（注入 engram 层）和 `LayerForward`（在 decoder 循环中穿插 ApplyLayer）。权重加载器继承 V4，追加过滤 engram embed/scale 权重（约 200GB）不进入正常 CopyToDevice 路径。
  2. 模块层（`modules/engram/`）：自包含的 engram 子模块，含哈希计算（Compress + ComputeHashIds）、嵌入表操作（TP 行分片 + 主机多线程 gather）、异步 Prefetch 流水线（worker 线程 gather + H2D 拷贝与 GPU decoder 层重叠）、FP8 反量化 + wkv 投影 + warp-reduce gate。
  3. 内核层（`layers/nvidia/`）：`engram_compute.cu`（DequantKernel + GateKernel）和 `engram_gather.cu`（DeviceGatherKernel）。
  4. 工具层：`SafetensorMmap`（RAII mmap 零拷贝加载）+ 工厂注册点（3 个 switch/else-if 分支）。

  方案选择理由：(a) 继承 DeepSeekV4Model 复用 decoder 层架构，仅 engram 部分差异化为 V4.1 特有；(b) EngramModule PIMPL 封装 + 生命周期 API（Init→AddLayer→SubmitStep→ApplyLayer→EndStep）使 engram 与模型层松耦合，可独立测试；(c) 异步 Prefetch 利用 worker 线程让 host gather 与 GPU forward 重叠，挖掘 decoder 层计算窗口；(d) SafetensorMmap 零拷贝避免 ~200GB 嵌入表进入 CPU 内存。

### B. 代码定位

**Phase A — 工厂与配置层（8 个文件，纯增量 switch/if-else 分支）**

- `csrc/models/base/model_arch.h:52-53` — 新增 `ARCH_DEEPSEEK_V4_1` 枚举值
- `csrc/models/base/model_arch.cpp:46,71` — 新增双向映射 `"deepseek_v41" ↔ ARCH_DEEPSEEK_V4_1`
- `csrc/model_loader/config_parser/model_config_parser_factory.cpp:48-51` — 新增 `case ARCH_DEEPSEEK_V4_1: DeepSeekV41ConfigParser`
- `csrc/model_loader/weight_loader/model_weight_loader_factory.cpp:103-106` — 新增 `case ARCH_DEEPSEEK_V4_1: DeepSeekV41WeightLoader`
- `csrc/runtime/model_instance.cpp:114-116` — 新增 `else if find("deepseek_v41"): DeepSeekV41Model`（位于 v4 分支前，字符串不误匹配）
- `csrc/model_loader/config_parser/pytorch_config_parser.cpp:94-116` — 新增 `if model_type=="deepseek_v41": flatten text_config`（展平嵌套的 text_config JSON、回填 quantization_config/vision_config、补 moe_intermediate_size→intermediate_size、补 num_hash_layers=3）
- `csrc/models/CMakeLists.txt:27,70-72` — GLOB 新增 `deepseek_v4_1/*.cpp` + 3 个测试二进制
- `csrc/modules/CMakeLists.txt:17` — 链接 `llm_kernels_nvidia_kernel_gather`；`:57-64` — 9 个 engram 测试二进制

**Phase B — DEEPSEEK_V4_1 模型层（5 个新文件）**

- `csrc/models/deepseek_v4_1/deepseek_v4_1_config.h:14-40` — `DeepSeekV41Config` 继承 `DeepSeekV4Config`，新增 8 个 engram 字段（engram_layer_ids, engram_num_embeddings, engram_max_ngram_size, engram_vocab_size, engram_n_heads, engram_head_dim, engram_pad_token_id, engram_compressed_vocab_size）
- `csrc/models/deepseek_v4_1/deepseek_v4_1_config_parser.cpp` — `DeepSeekV41ConfigParser::ParseModelConfig` 继承 V4 解析，追加 engram 字段读取（含 engram_num_embeddings 的 size_t→int64_t 转换）
- `csrc/models/deepseek_v4_1/deepseek_v4_1_config_parser.h` — 声明
- `csrc/models/deepseek_v4_1/deepseek_v4_1_model.h:23-60` — `DeepSeekV41Model` 继承 `DeepSeekV4Model`，声明：Forward（override，保存 forward_reqs_ 供 LayerForward 用）、CreateLayers（override，注入 engram）、LayerForward（override，穿插 ApplyLayer）、BuildEngramConfig（私有）、LoadEngramLayerWeights（私有）；成员：`v41_config_`、`engram_module_`、`engram_mmaps_`（vector<SafetensorMmap>）
- `csrc/models/deepseek_v4_1/deepseek_v4_1_model.cpp` — 核心实现：
  - `Forward:33-37` — 保存 forward_reqs_ 后调父类
  - `CreateLayers:40-119` — ① 调父类 CreateLayers ② TP 信息日志 ③ 扫描 safetensors 目录 → 仅 mmap 含 engram embed 的文件 ④ Init engram_module_ ⑤ PP 安全注册 engram layers
  - `LayerForward:121-204` — ① 仅 kMain 模式 ② BuildEngramRequests 从 ForwardRequest 构建 EngramStepRequest ③ SubmitStep ④ decoder 循环中对 HasLayer 的层 ApplyLayer ⑤ 最后 EndStep（使用手动 Status 变量确保 EndStep 总被调用）
  - `BuildEngramConfig:206-225` — 从 V41Config 填充 EngramModuleConfig
  - `BuildEngramRequests:227-273` — 构建 EngramStepRequest 列表：decode（kv_cached>0）时 tail 历史 + 新 token；prefill（kv_cached=0）时 self-contained
  - `LoadEngramLayerWeights:275-352` — ① 从 weight registry 获取 q_weight/k_weight ② 从 engram_mmaps_ 中 mmap 视图加载 embed_weight/embed_scale（候选 key: model.layers.N.engram.embed.* 和 layers.N.engram.embed.*）

- `csrc/models/deepseek_v4_1/deepseek_v4_1_weight_loader.cpp:17-41` — `DeepSeekV41WeightLoader::FilterWeightNames` 继承 V4，追加过滤 `".engram.embed."` 模式（将 ~200GB embed/scale 权移除出 CopyToDevice 路径）

**Phase C — Engram 子模块（8 个新文件）**

- `csrc/modules/engram/engram_module.h` — `EngramModuleConfig`、`EngramLayerWeights`、`EngramStepRequest`、`EngramModule` 类接口声明（Init / AddLayer / SubmitStep / ApplyLayer / EndStep / HasLayer / num_layers / n_hash_cols / SetSkipComputeForTest）
- `csrc/modules/engram/engram_module.cpp` — 核心实现：
  - `Impl` 结构体（:45-171）：LayerState（embedding table + wkv + gather buffers + local_indices）、prefetch 流水线（workers / prefetch_done / prefetch_event）、TP 基础设施（tp_size_ / ar_ready_event_ / AllReduceInPlace）、step 状态（step_open / step_error / step_tokens）、hash_caches_ / compressed_tokens / step_requests / hash_ids
  - `Init:253-294` — ① EngramMetaLoader::LoadOrGenerate ② 读取 hidden_units/hc_mult/layernorm_eps ③ 启动单 worker ThreadPool ④ 创建 prefetch_event ⑤ 记录 tp_size
  - `AddLayer:296-394` — ① 状态检查（initialized / step not open / no duplicate）② shape 校验（embed rows/width、scale dims、gate dims）③ 创建 LayerState → EngramEmbeddingTable::Init ④ 可选创建 wkv Linear ⑤ 分配 per-layer gather buffers（host+device）
  - `SubmitStep:396-541` — ① 状态检查 ② token 校验 ③ compressed_tokens 重分配防护（history 在 main 之前写入）④ per-request hash cache（命中→复用、miss→Compress+缓存）⑤ 构建 step_requests → ComputeHashIds ⑥ 设置 step_open=true ⑦ 提交 PrefetchAllLayers 到 worker
  - `PrefetchAllLayers:176-215` — 遍历 layers 逐层：BuildLocalIndices → GatherWeight/GatherScale → [host mode: H2D copy] → EventRecord(prefetch_event, h2d_stream)
  - `ApplyLayer:543-652` — ① 状态检查 + step_error guard ② layer_idx 校验 ③ residual shape 校验 ④ prefetch_done.get() + StreamWaitEvent(prefetch_event) ⑤ [test: skip_compute] ⑥ LaunchEngramDequant ⑦ [TP>1: AllReduceInPlace] ⑧ wkv.Forward ⑨ LaunchEngramGate
  - `AllReduceInPlace:228-248` — ① EventRecord→StreamWaitEvent 跨 compute/comm 流同步 ② model_comm null 检查 ③ model_comm->ReduceSum（use_custom=false 强制 NCCL 路径）
  - `EndStep:654-685` — ① prefetch_done.get()（try-catch）② step 状态清空 ③ compressed_tokens/step_requests/hash_ids clear ④ hash_caches_ clear
  - `Impl::~Impl:111-128` — ① prefetch_done wait_for(5s) ② workers->Stop() ③ [tp>1] EventDestroy

- `csrc/modules/engram/engram_hash.h` / `engram_hash.cpp` — `EngramHashMap`: Compress (token→compressed_id，基于 EngramMeta.token_map)、ComputeHashIds（XOR rolling hash + prime modulo + offset，与 Python NgramHashState 机制一致）
- `csrc/modules/engram/engram_meta.h` / `engram_meta.cpp` — `EngramMeta`/`EngramMetaLoader`：OLS 线性代数生成哈希参数素数（primes）、倍数（multipliers）、偏移（offsets），含二进制 blob 缓存 + Python 生成器调用 + 原子发布 + fingerprint 校验
- `csrc/modules/engram/engram_embedding_table.h` / `engram_embedding_table.cpp` — `EngramEmbeddingTable`：TP 行分片（row_offset→rows_local）、BuildLocalIndices（hash_id→local row, out-of-shard→sentinel）、GatherWeight/GatherScale（host 多线程或 device kernel）

**Phase D — GPU Kernel 层（4 个新文件）**

- `csrc/layers/engram_compute.h` — `LaunchEngramDequant` / `LaunchEngramGate` 声明
- `csrc/layers/engram_gather.h` — `LaunchEngramGather` 声明
- `csrc/layers/nvidia/engram_compute.cu:23-31` — `EngramDequantKernel`: e4m3 * 2^(e8m0_byte - 127) → bf16，block_size=32
- `csrc/layers/nvidia/engram_compute.cu:33-83` — `EngramGateKernel`: warp-reduced h*q*k + rsqrtf norm + signed sqrt sigmoid → 融合写入 residual
- `csrc/layers/nvidia/engram_gather.cu` — Device-side gather kernel（每线程读一行）

**Phase E — 工具类（1 个新文件）**

- `csrc/utils/safetensor_mmap.h` — `SafetensorMmap` 类：RAII mmap + JSON header 解析 + HasTensor(name) 探测 + CreateTensorView(name) 零拷贝 Tensor 视图

**Phase F — 工具脚本（2 个新文件）**

- `tools/gen_engram_meta.py` — Python 生成器：生成 OLS 素数表/倍数表/偏移表 + token 压缩映射，写入二进制 blob（含 SHA-256 fingerprint）
- `tools/verify_engram_allreduce.py` — 端到端 TP 验证脚本：加载真实权重 + 模拟行分片 + NCCL AllReduce

### C. 调用链影响

- `csrc/runtime/model_instance.cpp:114-116` → `DeepSeekV41Model::CreateLayers` → ① `DeepSeekV4Model::CreateLayers`（复用 decoder 层）② `engram_module_.Init()` ③ `engram_module_.AddLayer()` — **仅 touch v4.1 模型**
- `DeepSeekV41Model::Forward:33-37` → `DeepSeekV4Model::Forward` → ... → `LayerForward` → `engram_module_.SubmitStep(requests, ctx)` → decoder 循环中 `engram_module_.ApplyLayer(layer_idx, residual, ctx)` → finally `engram_module_.EndStep()` — **仅 v4.1 model_type=deepseek_v41 时触发**
- `pytorch_config_parser.cpp:94-116` → 展平 text_config → 仅 `model_type=="deepseek_v41"` 生效
- `model_config_parser_factory.cpp:48-51` / `model_weight_loader_factory.cpp:103-106` → 仅 `ARCH_DEEPSEEK_V4_1` 路由命中
- `model_arch.h` / `model_arch.cpp` → 枚举值与映射表的纯增量追加，不影响已有枚举值语义

### D. 数据兼容

（无数据格式变更，本节删除）

### E. 测试要点

**来自 clarification §G 的逐条映射：**

| 澄清ID | 测试要点 | check_type |
|--------|---------|-----------|
| T01 | 非 DSV4.1 模型工厂不创建 DeepSeekV41Model — 已验证通过现有模型加载流程不受影响 | unit |
| T02 | Init 参数校验：max_token_num=0 → RET_INVALID_ARGUMENT；layer_ids 为空 → RET_INVALID_ARGUMENT；meta 不覆盖所有 layer_ids → RET_MODEL_INVALID — `engram_module_error_test.cpp` 覆盖 | unit |
| T03 | AddLayer 参数校验：未 Init / step 打开 / 重复注册 / embed_weight shape 不匹配 / embed_scale shape 不匹配 / q_weight/k_weight shape 不匹配 — `engram_module_error_test.cpp` 覆盖 | unit |
| T04 | SubmitStep 参数校验：未 Init / 无 layer / 上一步未关闭 / CUDA graph 捕获 / null token buffer / token 超限 — `engram_module_error_test.cpp` 覆盖 | unit |
| T05 | ApplyLayer 参数校验：step 未打开 / step_error 已置 / layer 不存在 / residual shape 不匹配 / hash_ids 为空 — `engram_module_error_test.cpp` 覆盖 | unit |
| T06 | EndStep 幂等性：连续两次调用不崩溃 — `engram_integration_test.cpp:318-327` 覆盖 | unit |
| T07 | Step 隔离：两个连续完整 step 结果一致 — `engram_integration_test.cpp:329-345` 覆盖 | unit |
| T08 | Prefetch 重叠：200ms 延迟后 ApplyLayer 耗时远小于无延迟 — `engram_prefetch_test.cpp:318-344` 覆盖 | unit |
| T09 | 真实权重 203GB 嵌入表 mmap 加载完成 SubmitStep→ApplyLayer→EndStep 流水线 — `engram_real_weights_test.cpp` 覆盖 | unit |
| T10 | TP>1 时 model_comm=nullptr → RET_RUNTIME_FAILED — 代码实现已就位，sandbox 验证待完成 | sandbox |

**本阶段补充的测试点：**

- T11: `hash_caches_` 不清空导致 long-running session 内存泄漏 — 通过 `EndStep` 后检查 `hash_caches_.size() == 0` 验证
- T12: `destructor prefetch drain` — 析构时 prefetch worker 仍在运行，确保 wait_for(5s) 正常返回且不崩溃
- T13: `compressed_tokens 重分配` — 构建大量 history token 触发 push_back 重分配后，主 token 的 data() 指针不悬垂
- T14: `token_tags 死 token 标记` — 当 token_tags[i]==kDeadToken 时，Compress 返回 kDeadToken，破坏 n-gram 连续性

**已覆盖的测试二进制**（9 个，57 用例）：
- `module_engram_meta_test`（7 用例）：meta 生成、缓存、fingerprint 校验
- `module_engram_hash_test`（5 用例）：Compress/ComputeHashIds 正确性
- `module_engram_table_test`（7 用例）：host/device gather、TP 分片、out-of-shard sentinel
- `module_engram_interface_test`（5 用例）：初始状态查询
- `module_engram_compute_test`（2 用例）：Dequant/Gate 数值正确性
- `module_engram_error_test`（19 用例）：Init/AddLayer/SubmitStep/ApplyLayer 19 个错误路径
- `module_engram_prefetch_test`（2 用例）：Prefetch 重叠 + 正确性
- `module_engram_integration_test`（7 用例）：完整流水线 + 幂等性 + Step 隔离
- `module_engram_real_weights_test`（3 用例）：真实权重 mmap + pipeline

### F. 灰度回滚

- **回退方式**：不加载 `model_type=="deepseek_v41"` 模型即不触发任何 engram 路径。工厂 switch/else-if 分支 + `LayerForward` 中 `v41_config_->engram_layer_ids.empty()` 检查确保纯增量不影响原有流程。
- **单 commit 发布**：`support_dsv41_engram` 分支 1 个 squashed commit on top of `upstream/master`。回退即 revert 该 commit。
- **开关**：无需运行时开关——加载模型时 model_type 决定是否走 engram 路径，属于静态配置路由。

### G. 风险待办

- `tools/verify_engram_allreduce.py` 尚未在真实多卡 TP 环境跑通端到端验证。该脚本模拟行分片 + NCCL AllReduce，需要至少 2 GPU 的 NCCL 环境。若验证失败，TP>1 时嵌入表 AllReduce 可能出现静默数值错误。
- engram 路径未接入 Metrics — 缺少 Prefetch/Dequant/Gate/AllReduce 各阶段的延迟 histogram。线上 engram 性能退化将不可见，排查只能依赖日志。
- host gather 模式的 CPU 负载：~100GB 嵌入表在 CPU 上随机行访问，每个 token 查 24 行（(4-1)*8），高 QPS 下可能成为 CPU 瓶颈。当前无 embed_on_device 回退。
- 203GB 嵌入表在 mmap 期间不能修改（如在线更新权重），否则 gathered 结果出现数据竞态。
- 第二次 `EndStep` 调用作为幂等保护虽然安全，但 `hash_caches_` 的 clear 会丢失 compressed history 缓存——下个 step 的 `SubmitStep` 需重新 Compress，增加少量 CPU 开销。

### Env 执行环境提示

- **本次改动能否在编码环境内做语法/类型级自检？** 能。engram 全部 57 个测试用例（9 个二进制）在 GPU 0 单卡环境均可运行编译与执行。其中 `real_weights_test` 依赖模型文件（`/home/yancyliu/models/DeepSeek-V4.1-Flash/tokenizer.json` + safetensors），无此文件时 GTEST_SKIP。
- **是否涉及需要容器内才能验证的行为？** 是。TP > 1 场景（NCCL AllReduce）需要多 GPU + NCCL 运行时，编码环境单 GPU 无法验证。`tools/verify_engram_allreduce.py` 同样依赖多卡环境。
- **建议的验证范围（增量单测目标）**：
  ```
  module_engram_meta_test      # 7 tests — meta generation, cache, fingerprint
  module_engram_hash_test       # 5 tests — Compress, ComputeHashIds
  module_engram_table_test      # 7 tests — gather, TP sharding
  module_engram_interface_test  # 5 tests — uninitialized state queries
  module_engram_compute_test    # 2 tests — Dequant/Gate correctness
  module_engram_error_test      # 19 tests — error paths
  module_engram_prefetch_test   # 2 tests — prefetch overlap
  module_engram_integration_test # 7 tests — pipeline, idempotency, isolation
  module_engram_real_weights_test # 3 tests — real weights mmap + pipeline
  ```
- **是否预判需要集成测试**：是 — TP > 1 的端到端 AllReduce 正确性需要多 GPU 环境验证。建议自动化程度：需人工触发（需分配多 GPU 资源），需人工判定结果（对比 TP=1 与 TP=N 的 gate 输出数值一致性）。