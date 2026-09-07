---
spec_version: "1"
spec_type: change
id: "136960114"
status: draft
subdomain: models
cross_subdomains: [cache_manager, scheduler]
complexity: XL
work_type: refactor
---

> 复杂度定为 XL：按「影响面模块/文件数 ≥6」与「变更数据/配置结构」两维度就高定档。

### A. 工作类型（work_type）

`refactor` — 架构重构（模型配置解耦，去 `ModelConfig` 万能对象；纯内部结构重组，默认行为不变）

### B. 目标（goal）

现状：所有模型的 model_config 配置混在一起，`ModelConfig`（定义于 `csrc/configure/model_config.h`）作为「万能对象」被 models、cache_manager（`CacheLayoutFactory.CreateModelCacheLayout` 按 ModelConfig 特性选布局）、scheduler（`InferenceEngine` 初始化读 ModelConfig）多处依赖，配置耦合、难以按模型独立维护。

重构范围：
1. 模型配置解耦：不同模型使用自己的 config 配置，目标形态为「保留统一基类 + 派生各模型 config 的继承体系」；
2. 整个推理流程均不再依赖 `ModelConfig` 万能对象；
3. 移除 `weight_instance` 对象，补齐缺少的单元测试；
4. 需 rebase 最新 master，适配最新修改及昆仑芯（XPU）相关修改。

行为不变意图：纯重构，不改变对外行为、推理结果与精度，不夹带任何未声明的功能/行为变更。

**目标：把 `ModelConfig` 从「万能对象」重构为按模型独立、继承体系化的配置结构，使推理全流程不再依赖单一全能配置对象，同时保证行为与精度不变。**
