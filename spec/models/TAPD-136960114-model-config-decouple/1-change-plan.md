---
spec_version: "1"
spec_type: change-plan
id: "136960114"
status: draft
subdomain: models
cross_subdomains: [cache_manager, scheduler]
complexity: XL
work_type: refactor
---

> 本 plan 为「逆向补写」：代码改动（4 笔 commit，`ac961358` + 3 笔收尾）已完成并提交，本文件按 change-plan 模板将其映射为可执行改动地图，供 `ai-go` 落 `2-coding-snapshot.md`、`ai-review` 核对覆盖度。

### A. 问题分析与方案总述

- 问题分析（代码层面）：
  - `csrc/configure/model_config.h` 的 `ModelConfig`（506 行）是「万能对象」，被 models（`Load()` 按 `model_config_.type` 分派）、cache_manager（`CacheLayoutFactory.CreateModelCacheLayout` 按 ModelConfig 特性选布局）、scheduler（`InferenceEngine` 初始化读 ModelConfig）三处依赖，配置耦合、难按模型独立维护。
  - `csrc/runtime/weight_instance.h` 的 `WeightInstance` 是独立权重承载类，与 ModelConfig 强耦合，且其 virtual interface 已被 `std::function` 替代。
  - 迁移后新基类 `BaseModelConfig` 用裸指针（`const MoeConfig* moe` 等）指向子类值成员，存在「拷贝即悬空/切片」风险（已有 `moe_layer_test.cpp` 4 处 `BaseModelConfig new = model_config` 反模式证据）。
- 方案总体思路：
  1. **配置解耦**：`ModelConfig` → `BaseModelConfig`（统一基类，~50 共享字段）+ 各模型 `XxxConfig` 子类（`LlamaModelConfig`/`DeepSeekV3Config` 等）+ 子 config 结构抽到 `model_structures.h`（`MoeConfig`/`MlaConfig`/`DsaConfig`/`QuantConfig` 等）；
  2. **权重解耦**：`WeightInstance` → `BaseWeight`（`csrc/models/base/base_weight.h`，直接持有 `weights_map_`）；
  3. **止血加固（方案 C）**：`BaseModelConfig` 加 `= delete` 拷贝/赋值根除拷贝悬空；多处无条件解引用加 `KLLM_CHECK_WITH_INFO` 判空（Phase B 初版 4 处，后续 review 又补齐多处，见 MR #1966 评论）；
  4. **收尾清理**：删除 `model_attributes` 字符串万能 map（11 处死字段）、`model_weight_` 死成员、`WeightInstance` 命名残留、过时 TODO 注释。

### B. 代码定位

**Phase A — 配置/权重解耦（commit `ac961358`，已完成）**

- `csrc/configure/model_config.h` / `model_config_parser.cpp` / `model_config_parser.h` / `model_config_parser_test.cpp` — **删除** `ModelConfig` 万能对象及其 parser/测试；
- `csrc/configure/model_structures.h` — **新增** 子 config 结构：`RoPEScalingFactor`/`QuantConfig`/`MoeConfig`/`MlaConfig`/`DsaConfig`/`MhcConfig`/`AttnResConfig`/`Dsv4AttnConfig`/`DsparkConfig`/`KimiLinearAttnConfig`/`KimiK3VisionConfig`/`GdnConfig`；
- `csrc/models/base/base_model_config.h` — **新增** `BaseModelConfig` 基类（~50 共享字段 + 10 裸指针子 config），`virtual ~BaseModelConfig()`；
- 各模型 `csrc/models/*/xxx_config.h` — `XxxConfig : public BaseModelConfig` 子类（保留模型特定字段 + 子 config 值成员）；
- 各模型 `csrc/models/*/xxx_config_parser.h/.cpp` — `XxxConfigParser : public BaseModelConfigParser`，解析 config.json 后手动 `->x = &x_config` 绑定子 config 指针；
- `csrc/runtime/weight_instance.h` / `.cpp` / `weight_instance_inferface.h` / `weight_instance_test.cpp` — **删除** `WeightInstance` 类；
- `csrc/models/base/base_weight.h` / `.cpp` — `BaseWeight`（持有 `weights_map_`、`required_layer_idx_`）；
- `csrc/configure/environment.h/.cpp` — `GetBaseModelConfig()` / `SetBaseModelConfig()` 接口（返回 `shared_ptr<BaseModelConfig>`）；
- 适配层：`cache_manager/cache_layout/`、`layers/`、`modules/`、`engine/`、`executor/`、`samplers/` 等约 300 文件由 `ModelConfig` 改为 `BaseModelConfig` 访问。

**Phase B — 止血加固 + 死字段清理（commit `f83e7cf2`，已完成）**

- `csrc/models/base/base_model_config.h` — 加 `BaseModelConfig() = default;` + `= delete` 拷贝构造/赋值；
- `csrc/layers/moe_layer_test.cpp` — 4 处 `BaseModelConfig new_model_config = model_config` 改为「临时改 `weight_data_type` + 转换 + 恢复」；
- `csrc/models/base/model_input_test.cpp` — 新增 `CopyBaseModelConfigFields` 辅助函数（显式复制 45 非指针字段），替换 `static_cast<BaseModelConfig&>(*mla_config) = *parsed_config` 切片赋值；
- `csrc/modules/attention/dsv4_mqa.cpp` / `kimi_delta_attention.cpp`、`csrc/modules/basic/mhc.cpp`、`csrc/models/deepseek_v4/deepseek_v4_model.cpp` — 4 处无条件解引用加 `KLLM_CHECK_WITH_INFO` 判空（Phase B 初版；后续 review 发现并修复更多处未判空，见 MR #1966 评论）；
- 11 个子类 `config.h` — 删除 `std::unordered_map<std::string,std::string> model_attributes` 死字段；
- `csrc/executor/inference_executor.h` — 删除死成员 `model_weight_`；
- 15 处注释 — 清理指向已删 `PrepareXXXAttributes` 函数的误导注释。

**Phase C — 绕道修正 + 命名/TODO 清理（commit `a7254b6d` + `8e6e4895`，已完成）**

- `csrc/runtime/model_instance.h:91` — `GetLayerNum()` 改用 `base_cfg_->num_layer`（去全局单例绕道）；
- `csrc/modules/attention/dsv4_mqa.cpp:30` — 改用 `creation_context.base_cfg`；
- `csrc/runtime/model_instance.h/.cpp`、`csrc/executor/inference_executor.cpp` — `weight_instance_` → `weight_`、`weight_instance` → `weight` 命名清理；
- `csrc/configure/environment.h` / `schedule_config_parser.h` — 4 处过时 TODO 注释清理。

### C. 调用链影响

- `BaseModelConfig`（替代 `ModelConfig`）— 消费方：`cache_manager`（`CacheLayoutFactory.CreateModelCacheLayout`）、`scheduler`/`engine`（`InferenceEngine` 初始化）、`executor`（`InferenceExecutor::LoadWeights`）、`layers`（`LayerCreationContext.base_cfg`）、`samplers` 等全链路；
- `BaseWeight`（替代 `WeightInstance`）— 消费方：`ModelInstance::SetModelWeight`、`ModelRunner`、`ExecutorRuntime`、`ModelExecutor`、各模型的 `Forward`/`Load`；
- `Environment::GetBaseModelConfig()` — 50+ 处全局单例访问（已立约定收敛，2 处 A 类已修正，B 类 30+ 处留待方案 B）。

### E. 测试要点

- 单测（unit，已补齐 21 个 `config_parser_test`，其中本次新增 13 个）：每个 parser 用「非默认值 config.json」验证核心字段（head_num/hidden_units/inter_size/vocab_size/num_layer/moe->num_experts 等）解析正确，捕捉漏解析/回归；
- 单测（unit）：`moe_layers_test`（含 4 处拷贝重写的 `MoeLayerTest`/`CutlassGroupWint4Afp8MoeLayerOnlyTest` 等）、`model_input_test`（`CopyBaseModelConfigFields` 路径）；
- 编译自检：`torch_serving` + `moe_layers_test` + `model_input_test` 均编译通过（exit=0）；
- 端到端（integration，待验证）：真实模型推理输出一致性，证明「纯重构行为不变」——当前未跑。

### G. 风险待办

- **方案 B 未做（`std::optional` 值成员根治）**：裸指针子 config（`const MoeConfig* moe` 等）仍手动绑定 80+ 处，漏绑风险靠 `= delete` 拷贝 + 判空缓解但未根治，应作为独立重构排期；
- **端到端推理一致性未验证**：真实模型推理输出未对比，是「纯重构行为不变」的最终证明缺口；
- 测试侧「手动绑指针」18 个文件（`->x = &x_config`）随方案 B 一并消除。

### Env 执行环境提示

- 本次改动能否在编码环境内做语法/类型级自检？**能**（纯 C++ 编译，无外部运行时依赖），已验证 `torch_serving`/`moe_layers_test`/`model_input_test` 编译通过；
- 是否涉及需要容器内才能验证的行为？**端到端推理一致性需真实模型 + GPU**，属容器/GPU 环境验证；
- 建议的验证范围（增量单测目标）：`config_parser_test`（21 个）、`moe_layers_test`、`model_input_test`；
- 是否预判需要集成测试：**是**（纯重构行为不变需真实模型推理对比），建议人工触发 + 人工判定输出一致性。
