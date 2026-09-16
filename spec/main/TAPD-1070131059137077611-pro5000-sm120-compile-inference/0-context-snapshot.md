## 0. Summary Card【必读】
- 检索是否命中：是（部分命中）；命中文档数：10（保留关联度最高 5 篇，另有 5 篇低相关度未列出）
- 关键结论数：7；待确认缺口数：1
- 最近一次更新阶段：go（rev3/rev4 修复期补记 §D 三条，clarify 起草，design 补充代码调研结论）
- 注：`pro5000 / blackwell / sm120` 关键词在 ai_docs 中**零命中**（知识库尚未覆盖新硬件），命中均来自 cmake/编译与 fp8/fa 关键词

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/12.1. 配置体系与部署构建.md` — 相关原因：构建链路（setup.py/CMake/docker）与部署形态 — 结论摘要：编译适配集中在源码 CMake 层，docker/wheel 产物链路独立（本 MR 不做）
- `ai_docs/code_wiki/8. 模型与算子框架.md` — 相关原因：内核/设备抽象与后端分发机制 — 结论摘要：五层分层解耦（models→layers→modules→kernels→device），新增硬件只需补齐底层算子与设备实现，模型层无需改动
- `ai_docs/code_wiki/1.1. 工程结构.md` — 相关原因：仓库结构定位 CMake/子项目布局 — 结论摘要：3rdparty 子项目与 csrc 目录划分，为 CMake 适配提供定位
- `ai_docs/code_wiki/10.2. 量化适配与权重重映射.md` — 相关原因：FP8 权重格式与 weight_map 机制 — 结论摘要：权重格式适配走 weight_map/加载层，FP8 权重加载与内核执行路径分离
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — 相关原因：模型实现层 — 结论摘要：模型适配层对硬件透明，Qwen3/DeepSeek 无需为本 MR 改动

## B. 关键结论（供 go 编码遵守）【必填】
- 设备抽象层在编译期通过宏（`ENABLE_CUDA`/`ENABLE_ACL`/`ENABLE_TOPS`）选定单一设备分支；SM120 属 NVIDIA 后端路径，大概率复用 `ENABLE_CUDA` + arch 判断，不引入新设备宏（待 design 确认）
- kernels 按后端分目录（nvidia/ascend/zixiao）实现，SM120 专属内核（blockwise_gemm_sm120.cuh）应落在 nvidia 目录并条件编译
- 层工厂按五元组 `(weight_type, input_type, output_type, quant_mode, backend)` 分发，FP8 路径复用现有分发机制
- FA4 兜底为 Python 侧依赖（flash-attn-4），与 C++ FA3/FA2 路径的实现形态不同（见 §C 缺口 3）
- [design 补充] FA4 为**运行时检测的可选依赖**：仓库 requirements.txt/setup 未声明 flash-attn-4，`HasFA4()` 用 py::module::import 探测 + 静态缓存，缺失时仅告警
- [design 补充] FA 分派三分支（wrapper 内）：FA3、FA2 `sm∈[80,120)`、FA4 `sm≥120`
- [review rev2 更正] **FA3 的可执行架构是 `sm∈[90,100)`（Hopper wgmma 专属），不是 `[90,120)`**。原设计把库枚举条件放宽为 `>=90` 并称"与分派层互补"，实为口径分裂：枚举层加载了 FA3 符号 → `HasFA3()`/`IsUsingFA3()` 为真 → SM100 被误分派到 FA3、SM120 上 `IsUsingFA3()` 对消费方说谎。现统一为单一判定 `FlashAttentionBackend::IsFa3ArchSupported(sm)`（`>=90 && <100`），库枚举与运行时分派共用
- [design 补充] FA4 能力限制：无 paged-KV（`enable_blocked_multi_token_forwarding_kv=false` 必需）、单序列 per-call 实测路径、`KSANA_FA4_CONTIGUOUS`/`KSANA_FA4_SPLIT_BATCH` env 开关

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- [design 已查实] SM120 是否引入新设备/编译宏 → **不引入**：仍走 `ENABLE_CUDA`，SM120 经运行时 `GetCudaComputeCapability()` 分派；CMake 层用 `HAS_SM120/HAS_SM120A` 变量 + `ENABLE_BLOCKWISE_GEMM_SM120` 宏隔离
- [design 已查实] FA4 Python 兜底与 C++ 主链路的集成方式 → **进程内 pybind**（`py::module::import("flash_attn.cute.interface")`），非子进程
- 开源原生 FP8 权重格式与仓库加载路径匹配性 — 假设：weight_map 可覆盖（分支已有 qwen3_weight_map.json 改动）— 影响：若不匹配需额外加载适配，超出纯编译+推理范围；**本阶段未深查，留待 go/verify 真机验证时确认**
- [design 新增] SM120 上 FP4/E2M1 软件回退未实现（quantization.cuh/hadamard_quant.cuh 仅禁用）— 假设：业务当前只需 FP8/BF16 — 影响：若需 FP4 属后续迭代

## D. 供 review 核对的约束清单【必填】
- SM120 专属改动必须条件编译/架构判断隔离，不影响 ascend / zixiao / 其它 NVIDIA 架构（Hopper/Ampere）的编译与行为
- FA3 Hopper 判定修复后，非 SM120 架构注意力路径行为保持不变
- local_diff 对比需保证同权重、同 prompt、同 seed 口径（人工评估的客观性前提）
- [design 补充｜review rev2 修订] 架构判定口径须一致——**实际存在三处**，原条目只列了两处：① CMake 字符串精确匹配（90/90a）；② wrapper 运行时分派；③ `flash_attention_backend.cpp::DetermineAllLibraries` 的库枚举。②③ 必须共用 `FlashAttentionBackend::IsFa3ArchSupported()`，不得各写区间字面量（口径分裂是 review P1-1/P1-2 的根因）
- [design 补充] SM120 上 `enable_blocked_multi_token_forwarding_kv` 必须为 false（FA4 无 paged-KV），违反时报错须清晰可预期
- [review rev2 新增] `IsUsingFA3()` 的语义是「**FA3 会被真正分派执行**」，不是「配置里选了 FA3」。其消费方（FP8 KV cache 反向拷贝跳过、MLA 能力门禁、单测 kv-fp8 开关）都据此跳过/启用自己的步骤，返回值失真会导致**静默错误结果**而非报错。新增架构时必须同步复核该函数
- [review rev2 新增] MLA 门禁不得写成「必须 FA3」：MLA 走非 paged varlen 路径（`block_table` 恒为 `nullopt`），FA3 与 FA4 均可服务，SM120 由 FA4 承担。同时**非 SM120 架构的门禁结论必须与改动前一致**（`sm∈[80,120)` 上 varlen 会优先落 FA2/vLLM，二者不服务 MLA，故仍应拒绝）
- [review rev2 新增] SM120 blockwise FP8 内核的 shape 支持面为 `n % 128 == 0 && k % 128 == 0`；不满足者属不支持配置，**必须响亮报错**，不得静默 skip（会让 `out` 保留脏数据）或静默降级
- [2026-08-25 补记｜已升格为 §E 不变量] 上面两条「不得静默降级」原本**只**存在于本清单，未进 `0-clarification.md §E`，因此**没有任何测试点覆盖**它 → P1-6 逃过全部验收：MLA paged decode 内核（`InvokeFlashMla`）在 SM120 被编译为空函数体、调用点无守卫，服务能启动、能出 token、吞吐 1917 tok/s 全部正常，**只有内容是垃圾**（U+FFFD + 单行数百个「离」，实证见 `2-coding-snapshot.md` 的「P1-6 的端到端证据」一节与 `0-clarification.md §G T04`）。
  **教训（后续需求同样适用）**：本清单里的约束若未同时写进 `§E invariants`，就不会长出 `§G` 测试点，等于没有验收兜底。现已把该条提升为 `0-clarification.md §E` 的第一条不变量，并补 **T10（SM120 护栏必须触发）/ T11（Hopper 护栏不得误触发）** 两个测试点。
- [2026-08-25 补记] 「空函数体 + 无守卫」是本仓的一类**系统性风险**，不止 FlashMLA：任何被 `if(HAS_SM90A)` 之类 CMake 条件包住的内核，在不满足条件的架构上都会退化成空实现且不报错。已加护栏的入口：`IsFlashMlaSupported()`（`flash_mla.h/.cu`）、`IsFlashSparseMlaSupported()`（`flash_sparse_mla.h/.cu`），消费点为 `paged_mla_attention_layer.cpp` / `paged_sparse_mla_attention_layer.cpp` 的 `Init()`。新增此类架构条件内核时须同步提供 `IsXxxSupported()` 并在 `Init()` 期报错——**注意不能用 `#ifndef ENABLE_XXX` 在 layer 侧判断**，`add_definitions()` 是目录作用域的，宏在 `csrc/layers` 里不可见，会让 Hopper 也误报错
