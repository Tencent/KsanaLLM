# TAPD 同步摘要（§B 目标精简版，可直接粘贴）

## 标题（name）
一念支持 Pro5000（SM120）编译与普通推理

## 描述（description）

**背景**：一批 Pro5000（Blackwell 架构，SM120/SM120a）卡将用于 LLM 场景，KsanaLLM 需支持在 Pro5000 环境下正常编译与普通推理。

**目标**：KsanaLLM 在 Pro5000 环境**全量编译通过 + 普通推理跑通**。

**验证范围与结论（2026-08-26 实测定案）**：
- ✅ Qwen3-0.6B：BF16 与 FP8 均可运行；BF16 经 local_diff 与 N 卡（H20）基准比对判 pass（跨平台差异未超出平台内噪声），FP8 为间接正证（§E 口径无 N 卡基准，用户决策撤掉）
- ❌ DeepSeek 系列（MLA 模型）：**SM120 暂不支持**。MLA decode 走 paged MLA 路径，依赖 FlashMLA 内核（sm90a wgmma 专属），SM120 无此内核。DS-V2-Lite BF16 实测输出为乱码（U+FFFD + 数百个「离」），已定案；本 MR 的正确终态 = 加载期 Init 护栏报错（`IsFlashMlaSupported()` 检查，响亮拒绝而非实现内核），非正常推理（详见设计概要"已知风险"）
- ⬛ DS-V2-Lite FP8：已剔除（MLA `kv_a_proj_with_mqa` 输出维 576 不满足 SM120 blockwise FP8 内核 n%128 要求）
- 部署形态：单卡 ✅、多卡 TP=2 ✅（与单卡 local_diff：lev 0.443 / rouge 0.834，为全部对照组最接近一档）；**PD 分离 ⏸️ 未验证**（用户 2026-08-26 决策缓验，零证据）

**验收口径**：
- 全量编译通过（SM120 架构配置）
- 推理输出与 NVIDIA 卡（同权重）结果经内部 local_diff 脚本对比应近似，差异较大时人工评估给出打分结果
- 多卡（TP=2）输出与单卡尽量一致（local_diff 口径）；PD 分离能启动并推理出合理结果

**主要改动方向**：CMake 编译适配（SM120/120a 架构、libcurl/libzmq/tbb 编译器透传、blockwise_gemm/moe 子目录构建）、SM120 原生 FP8 blockwise 内核（blockwise_gemm_sm120.cuh）、注意力走 FA4 兜底（FlashAttention 升级 FA4）、FA3 Hopper 判定修复（IsFa3ArchSupported 收敛到 [90,100)）、FlashMLA/SparseMLA 空实现护栏（IsFlashMlaSupported，非 SM90a 构建启动即报错）、DeepGEMM 条件编译、examples/ksana_llm.yaml 配置说明更新（不在 examples 下新增文件）。

**非目标（本 MR 不做）**：性能评估/性价比 benchmark（后续排期）；docker 镜像与 wheel 发布产物（合入后另行处理）；CUDA 工具链及其余依赖升级（仅 FlashAttention 升级 FA4）。

**环境**：4 × Pro5000（每卡 73415MiB），Driver 580.82.07，CUDA toolkit 12.8。

（来源：`spec/main/TAPD-1070131059137077611-pro5000-sm120-compile-inference/0-clarification.md`，2026-08-24 澄清）

---

# 设计概要（ai-design 追加，2026-08-24）

## 方案总述（1-change-plan.md §A 摘要）
改动已在开发分支 `dev_260821_pro5000_cmake` 实现（commit 94ba76e9 + a0099789 + 515b9180），方案要点：
- **CMake 按架构变量条件编译**（`HAS_SM120/HAS_SM120A`），不引入新设备宏（SM120 仍属 `ENABLE_CUDA` 后端）
- **SM120 专属内核以 `ENABLE_BLOCKWISE_GEMM_SM120` 宏隔离**（3rdparty/LLM_kernels 内）
- **注意力 SM120 跳过 FA3/FA2 走 FA4 Python 兜底**（`flash_attn.cute.interface.flash_attn_varlen_func`，pybind 进程内调用，运行时检测可选依赖）
- **无 `cvt .e2m1x2` 的量化路径加 SM120 架构防护**（禁用 FP4/E2M1 硬件转换）

## 主要改动点（1-change-plan.md §B 摘要）
- CMake/编译适配：`cmake/nvidia.cmake` + `3rdparty/LLM_kernels/cmake/nvidia.cmake`（SM120/120a 变量）；顶层 `CMakeLists.txt`（FA3 Hopper 判定改字符串精确匹配 90/90a，修复 "120a" 数值解析误判）；`cmake/external/{libcurl,libzmq,tbb}.cmake`（CMAKE_C_COMPILER 透传）；blockwise_gemm/moe 子目录 SM120 构建支持
- SM120 内核：`blockwise_gemm_sm120.cuh`（新增，CUTLASS SM120 blockwise FP8 GEMM）；`quantization.cuh`/`hadamard_quant.cuh`（SM120 无 cvt .e2m1x2 防护）
- 注意力：`flash_attn_cpp_wrapper.cpp`（HasFA4 检测 + FA4 varlen 调用 + 三分支分派：FA3 sm∈[90,100) / FA2 sm∈[80,120) / FA4 兜底；`IsMlaAttentionAvailable` 在 sm∈[90,100) 且无 FA3 时回落 FA4；`FlashAttnImplChoice` 枚举新增 `FA4` 值供用户强制指定；`InvokeMhaVarlenFwd`/`InvokeMhaFwdKvcCache` forced-choice switch 增加 FA4 case）；`flash_attention_backend.cpp`（FA3 枚举口径对齐）
- 层：`blockwise_matmul_layer.cpp`（DeepGEMM 仅 SM90/90a + ENABLE_DEEPGEMM 条件编译）
- 样例：`examples/ksana_llm.yaml`（`flash_attn_impl` 各取值说明补全，含 fa4 及其 SM120 paged-KV 限制）。不在 `examples/` 下新增示例文件，Pro5000 部署配置由使用方按现有样例自行调整（TP=2/PP=1）

## 已知风险（设计阶段确认）
- FA4 依赖未声明进 requirements（运行时检测，部署环境需预装 flash-attn-4）
- FA4 无 paged-KV 支持（SM120 上 `enable_blocked_multi_token_forwarding_kv` 必须为 false；SM90/90a 上 FA4 支持 paged KV，无此限制）
- SM120 上 MTP（多 token 推测解码）暂不可用：blocked KV 路径被 FA4 paged-KV 断言阻断，待上游 FA4 支持 SM120 paged KV 后跟进
- ⚠️ **DeepSeek 系列（MLA 模型）在 Pro5000（SM120）暂不支持**：MLA decode 走 paged MLA 路径，依赖 FlashMLA 内核（sm90a wgmma 专属，SM120 无此内核），加载期护栏报错为当前正确终态；后续 MLA 改走非 paged varlen 路径（FA4 可服务）或 FlashMLA 适配 SM120 后解除
- FA4 首次 forward 有 JIT 编译延迟（CuTeDSL），预热覆盖后体感与 FA3/FA2 Init 时机接近
- FP8 跨平台数值口径无 N 卡基准（用户决策撤掉），本 MR 内为间接证据

（来源：`spec/main/TAPD-1070131059137077611-pro5000-sm120-compile-inference/1-change-plan.md`，2026-08-24 design）
