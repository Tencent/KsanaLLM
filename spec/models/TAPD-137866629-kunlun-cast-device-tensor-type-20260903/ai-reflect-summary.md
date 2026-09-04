# ai-reflect 收尾记录

> 需求：spec/models/TAPD-137866629-kunlun-cast-device-tensor-type-20260903/
> Date: 2026-09-03 14:30
> 触发状态：`pending_verification`（非标准触发点 `reviewing`；用户跳过 verify + go_only review 完成 + P1 wontfix → 用户显式要求收尾）

⚠️ 状态警告：`status=pending_verification` 而非 `reviewing`，未走标准 `ai-verify → ai-review(verify_informed)` 路径。本次 reflect 应用户要求推进到 `done`，但**昆仑设备侧数值等价性与编译均未经 verify 确认**，该风险记录在案。

## ai_docs 更新建议清单
> 来源：0-context-snapshot.md §C + 4-reviews/20260903-1427-go_only.md + 3-verify-report.md（不存在，verify 跳过）

### 1. [proposed] `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md`
- **建议内容**：补充昆仑 `CastDeviceTensorType`（权重加载期设备张量类型互转）已从"静默 no-op"变为"真实转换"，经 `XpuCastDeviceTensor`（`basic_kernel_wrapper.cpp`）分派到 `XpuCast<TX,TY>`；覆盖 fp32/fp16/bf16 全互转，不支持组合 `KLLM_THROW`。与 CUDA 差异：昆仑一律 out-of-place（含 bf16↔fp16），CUDA bf16↔fp16 为 in-place。
- **来源证据**：`0-context-snapshot.md §A`（命中 `ai_docs/code_wiki/8.2` 描述昆仑 cast 为 stub）；`1-change-plan.md §B Phase A/B`；`4-reviews/20260903-1427-go_only.md §E` 约束清单核对第 1/2 条
- **状态**：proposed

### 2. [proposed] `ai_docs/code_wiki/10.1. 加载流程与多格式.md`
- **建议内容**：更新 §6 中 `CastDeviceTensorType` 的支持矩阵：昆仑（`ENABLE_KUNLUN`）已补齐，不再是"暂不支持"；并注明 deepseek_v3 的 e_score/scale host 端 cast 已收敛到 `PostProcessModelWeights` 的统一 `CastDeviceTensorType` 路径（load 阶段只做 raw H2D）。
- **来源证据**：`0-context-snapshot.md §A`（命中 `ai_docs/code_wiki/10.1 §6`）；`1-change-plan.md §B Phase C`；`2-coding-snapshot.md` Summary Card
- **状态**：proposed

### 3. [proposed] `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md`（补充 design 修正）
- **建议内容**：补注昆仑 `XpuCast` 的两个易错点：(1) `float16` 在 ksana 是 `int16_t` typedef，但 `XpuCast` 内部经 `xdnn_t`/`xcast` 已处理 reinterpret，调用方**无需**在 `ksana_llm` 命名空间外分派；(2) `XpuCast` 形参是 `xpukernel::Context*`（即 `xpytorch::xpu::api::Context*`），须用 `GetXpuKernelCtxPtr`（`device_context.h:45`）获取，**不是** `GetDeviceCtxPtr` 返回的 `xdnn::Context*`（那是 `Permute` 用的）。
- **来源证据**：`0-context-snapshot.md §B` 第 2/3 条（标 `[design 修正]`）
- **状态**：proposed

## 未采纳为建议的内容
- Review P1-1/P1-2（PostProcess cast 耦合、e_score 守卫风格不一致）：用户裁定 wontfix，不沉淀
- deepseek_v3 收敛后数值等价性：未经 verify 确认，无定论可沉淀
- bf16↔fp16 out-of-place vs CUDA in-place 差异：已在 `1-change-plan.md §G 风险2` 与 `0-context-snapshot §D` 记录，属 spec 内既有内容，非 ai_docs 缺失

## meta.yaml 状态推进
- `status: pending_verification → done`
- `knowledge_base_feedback.status: not_started → proposed`（3 条 proposed，待用户确认后改 done）
- 追加 `status_history`
