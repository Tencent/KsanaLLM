## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：11（强相关 5，另有 6 篇低相关度未列出）
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/8. 模型与算子框架.md` — ModelConfig 在模型 Load/Forward 分派与后端选择中的角色 — 结论：`Load()` 按 `model_config_.type` 分派到具体模型类，后端选择由 ModelConfig/RuntimeConfig 传入
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` — weight_instance/model_instance 是模型框架核心 — 结论：`csrc/runtime/weight_instance.h`、`csrc/runtime/model_instance.h` 为框架 Sources，weight 经 `weight_instance->GetWeight()` 注入模型
- `ai_docs/code_wiki/3.1. 引擎初始化与生命周期.md` — 引擎初始化读 ModelConfig — 结论：初始化从 Environment 读 RuntimeConfig/ModelConfig/PipelineConfig，是 ModelConfig 的消费入口之一
- `ai_docs/code_wiki/6. KVCache缓存管理.md` — CacheLayoutFactory 按 ModelConfig 特性选布局 — 结论：`CacheLayoutFactory.CreateModelCacheLayout` 按 ModelConfig 特性开关三选一布局，cache_manager 子域是 ModelConfig 的消费方
- `ai_docs/code_wiki/10.2. 量化适配与权重重映射.md` — QuantMode 定义于 model_config.h — 结论：`enum QuantMode`（Dense/MoE 共 10 取值）位于 `csrc/configure/model_config.h`，重构需保持量化配置语义不变

## B. 关键结论（供 go 编码遵守）
- `ModelConfig` 真源为 `csrc/configure/model_config.h`，被 models / cache_manager / scheduler 三处依赖；重构目标是去掉这一「万能对象」，改为按模型独立、继承体系化的 config
- 目标结构形态：保留统一基类 + 派生各模型 config 的继承体系（如 BaseModelConfig + LlamaConfig/QwenConfig/DeepSeekConfig 等）
- `QuantMode` 等量化枚举与 `ModelConfig` 同文件，重构时量化语义（Dense/MoE 分支、weight_map 重命名）须保持不变
- `CacheLayoutFactory.CreateModelCacheLayout` 依赖 ModelConfig 特性开关，重构后 cache_manager 侧需改用新的 config 接口（属 cross_subdomains=cache_manager）

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- ai_docs 未描述「按模型独立 config 继承体系」的具体类结构与迁移步骤 — 假设：保留 BaseModelConfig 基类，各模型派生专属 config — 影响：若假设的继承粒度与团队预期不符，重构结构需返工 — **[design 已确认]** 实际结构：`BaseModelConfig` + 各模型 `XxxConfig` 子类，且存在二级继承（`DeepSeekV4Config : DeepSeekV3Config`、`Qwen3_5Config : QwenConfig`），与假设一致
- ai_docs 未明确 `weight_instance` 移除后权重在 models 内部的传递路径 — 假设：权重改由模型实例/权重容器直接持有 — 影响：影响 models 内部接口设计与 layer 构造注入方式 — **[design 已确认]** 实际路径：`BaseWeight` 直接持有 `weights_map_`，经 `InferenceExecutor::weight_` → `ModelRunner::model_weight_` → `ExecutorRuntime::model_weight_` → `ModelExecutor::model_weight_` 传递

## D. 供 review 核对的约束清单
- 纯重构：对外行为、推理结果、精度保持不变，不得夹带未声明的功能/行为变更
- 推理全流程不再依赖 `ModelConfig` 万能对象
- 不同模型使用自己的 config（统一基类 + 派生继承体系）
- 移除 `weight_instance` 对象，补齐缺少的单元测试
- 适配昆仑芯（XPU）相关修改，不破坏异构硬件通用适配层
- [design 补充] `BaseModelConfig` 禁止拷贝/赋值（`= delete`），防止子 config 裸指针悬空/切片
- [design 补充] 子 config 裸指针（`const MoeConfig* moe` 等）的解引用前须判空（`KLLM_CHECK_WITH_INFO`）
- [design 补充] 不新增 `model_attributes` 字符串万能 map、不新增 `Singleton<Environment>::GetBaseModelConfig()` 全局单例调用
