## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：3
- 关键结论数：4；待确认缺口数：3
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/12.1. 配置体系与部署构建.md` — 相关原因：描述了配置解析体系（Environment → YamlReader → 各 Config），双通道（YAML + 环境变量）机制 — 结论摘要：环境变量注入应在 `Environment::ParseConfig` / `ScheduleConfigParser::ParseScheduleConfig` 阶段完成，与现有 `setenv` 模式一致
- `ai_docs/code_wiki/3.1. 引擎初始化与生命周期.md` — 相关原因：描述了引擎初始化时序，`Initialize` 第一步是 `InitDeviceCommunication` — 结论摘要：C++ 侧环境变量注入必须在 `Initialize` 的设备通信初始化之前完成，`ParseScheduleConfig` 在 `Initialize` 之前调用，时序正确
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` — 相关原因：描述了 Layers→Modules→Kernels→Device 四层分离与平台目录结构 — 结论摘要：平台目录分离是现有架构模式，`csrc/device/{nvidia,ascend,zixiao,kunlun}/` 已是成熟模式，configure 层可复用
- [design 补充] `csrc/model_loader/weight_loader/model_weight_loader_factory.cpp` — 相关原因：模型 weight loader dispatch 真源 — 结论摘要：通过 `switch (model_arch)` 分发，`model_arch` 枚举是 dispatch 唯一真源，环境变量按模型控制必须对齐此枚举

## B. 关键结论（供 go 编码遵守）【必填】
- CONCL-1：C++ 侧平台目录分离编译模式参照 `csrc/device/CMakeLists.txt`——先排除所有平台子目录 cpp，再按 `WITH_CUDA`/`WITH_KUNLUN`/`WITH_ACL` 分别 glob。`configure/CMakeLists.txt` 当前用 `GLOB_RECURSE` 无差别收集，需改为同等模式。参见 `csrc/device/CMakeLists.txt:7-53`
- CONCL-2：现有 `schedule_config_parser.cpp:194-197` 的 cuda_graph `setenv` 逻辑已验证可用，迁移时保持 `overwrite=0` 语义和相同的 warning 日志。参见 `schedule_config_parser.cpp:180-206`
- CONCL-3：Python 侧 `sync_visible_devices()` 在 `serving_server.py:12` 调用、`import torch` 在 `serving_server.py:17`——环境变量注入必须在两者之间完成。参见 `python/serving_server.py:10-17`
- CONCL-4：`kimi.sh` 中的 11 个环境变量需全部迁移。其中 7 个是 Kunlun 平台通用（XMLIR/XPUAPI/BKCL/XPU_FLASH_ATTENTION），2 个是 Kimi 模型特定但无害即设（XINFER_QUANT_SDNN, XINFER_SIGMOID_GROUP_TOPK_UNSTABLE），2 个是 PyTorch 读取（CUDA_DEVICE_ORDER, PYTORCH_CUDA_ALLOC_CONF）。参见 `一念适配方案/环境变量/kimi.sh`
- CONCL-5：模型 dispatch 真源是 `ModelWeightLoaderFactory::CreateModelWeightLoader`（`csrc/model_loader/weight_loader/model_weight_loader_factory.cpp:35-128`），通过 `switch (model_arch)` 分发。`model_arch` 枚举定义于 `csrc/models/base/model_arch.h`，`model_type` 字符串到 `model_arch` 的映射表定义于 `csrc/models/base/model_arch.cpp:19-47`。环境变量按模型控制时必须使用 `model_arch` 枚举判断（如 `ModelArchitecture::ARCH_KIMI_LINEAR`、`ARCH_KIMI_K3`、`ARCH_DEEPSEEK`），与 weight loader dispatch 保持一致。注意 `kimi_k2`/`kimi_k25` 映射到 `ARCH_DEEPSEEK`（共享 DeepSeekV3WeightLoader），而 `kimi_k3` 映射到 `ARCH_KIMI_K3`（独立 KimiK3WeightLoader），`kimi_linear` 映射到 `ARCH_KIMI_LINEAR`（KimiLinearWeightLoader 继承自 DeepSeekV3WeightLoader）

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- GAP-1：`XMLIR_ENABLE_FAST_FC` 的读取时机 — 假设：在 XPU runtime 初始化时读取一次 — 影响：如果在 `ParseScheduleConfig` 之后、runtime 初始化之前注入则可生效；若 runtime 已初始化则 `setenv` 无效
- GAP-2：`XPU_FLASH_ATTENTION_DECODER_USE_BALANCE` 和 `XPU_FLASH_ATTENTION_DECODER_DYNAMIC_PARTITION` 的读取时机 — 假设：在首次 flash attention decode 调用时读取 — 影响：如果只在首次调用时读取，C++ 侧注入时机足够；若在 runtime 初始化时读取则需提前
- GAP-3：NVIDIA 侧 `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` 是否为所有 NVIDIA 模型的合理默认 — 假设：是通用优化 — 影响：某些模型可能需要 `expandable_segments:True` 而非 `cudaMallocAsync`

## D. 供 review 核对的约束清单【必填】
- CONST-1：所有 `setenv` 使用 `overwrite=0`；Python 侧使用 `os.environ.setdefault()`——用户手动设置优先
- CONST-2：不引入 `#ifdef ENABLE_KUNLUN` 宏条件编译做平台选择——平台选择由 CMake 目录分离实现
- CONST-3：现有 cuda_graph 分支的 4 个环境变量迁移后触发条件不变（`enable_cuda_graph == true`）
- CONST-4：Python 侧注入在 `sync_visible_devices()` 之后、`import torch` 之前
- CONST-5：C++ 侧注入在 `ParseScheduleConfig` 结尾调用，传入 `runtime_config_` 和 `model_config`
- CONST-6：`configure/CMakeLists.txt` 修改后，现有顶层 cpp（`environment.cpp`、`schedule_config_parser.cpp` 等）仍被编译
- CONST-7：`docs/kunlun/` 新建文档说明所有 Kunlun 环境变量及其默认值
- CONST-8：按模型类型控制环境变量时使用 `model_config.model_arch`（`ModelArchitecture` 枚举），与 `ModelWeightLoaderFactory::CreateModelWeightLoader` 的 dispatch 对齐。参见 `csrc/model_loader/weight_loader/model_weight_loader_factory.cpp:35-128` 和 `csrc/models/base/model_arch.cpp:19-47`
