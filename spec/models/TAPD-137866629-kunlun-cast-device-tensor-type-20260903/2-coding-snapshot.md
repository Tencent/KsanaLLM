## Summary Card【必读】
- 改动范围（implementation_scope）：昆仑 kernel 层新增 out-of-place dtype 分派 `XpuCastDeviceTensor`（`csrc/kernels/kunlun/basic_kernel_wrapper.{h,cpp}`）；`base`/`common` 两处 `CastDeviceTensorType` 各加**相同**的 `#ifdef ENABLE_KUNLUN` 分支；deepseek_v3 收敛 2 处 **load-phase host cast**（e_score bias @ `ProcessModelWeights`、简单 scale @ `LoadW4A8KlxWeightScale`）—— 改为「load 原始 dtype + 依赖 `PostProcessModelWeights` 既有 cast」，不在 load 阶段新增 cast 调用；**Rev3 追加**：W4A8_KLX **孤儿源 scale** 采用「即用即 erase / 不存」——`CreateW4A8KlxScales` 在派生 scale 生成后就地 `erase` 消费掉的源（`deepseek_v3_weight_loader.cpp:169-170/197/282-283`），`LoadW4A8KlxWeightScale` 对 `kv_b_proj.weight_scale` 直接不写入设备 map；孤儿是死权重，erase 触发 Tensor 析构真正释放显存；通用兜底循环无 weight_scale 特判；新增 1 个 kernel 单测。
- 调用链摘要（call_chain_summary）：`CastDeviceTensorType`（base 被 ~15 模型复用；common 由 qwen 等经 `common_weight_loader_->`）→ 昆仑分支 → `GetXpuKernelCtxPtr` 取 `xpytorch::xpu::api::Context*` → `XpuCastDeviceTensor` → `XpuCast<TX,TY>`。deepseek_v3 唯一的设备 cast 入口是 `PostProcessModelWeights`（scale @ `446/482`、e_score @ `547`、weight @ `541/550/556`），`ProcessModelWeights`/`LoadW4A8KlxWeightScale` 只 load 原始 dtype，不 cast（遵循 load/post-process 分工约定）。
- 兼容风险（compat_risks）：bf16↔fp16 昆仑走 out-of-place（CUDA 为 in-place），调用方须用重写后的 `input_tensor` 引用。deepseek_v3 侧：Phase A/B 使 `PostProcess` 的 `446/482/547` 由 no-op 变真实转换，**这正是**允许移除 load-phase host cast 的前提；移除后数值等价（bf16→fp32 仍发生一次，只是从 load 移到 post）。已核对 `CreateW4A8KlxScales`（在 cast 循环之前运行）对简单 scale 全部 dtype-agnostic（`GetDTypeSize`/`GetTotalBytes` 字节拷贝保留 dtype，446/482 之后才 cast），其 FP32 假设读取（w_uk_t:312 / w_uv:369）只触及 host-split 分支产出的 `kv_b_nope`/`v_head` scale（本就 FP32，未改）。无数据格式/灰度开关变更。
- 测试前置（test_prep）：需昆仑 XPU + xdnn/xpytorch SDK 的容器；编码环境无 SDK，`ENABLE_KUNLUN` 分支无法本地编译。首轮关注 `kunlun_kernel_test` 的 `CastDeviceTensorDispatchTest`。
- 需回源（needs_reread）：`1-change-plan.md §B`（三阶段落地边界）、`§G`（4 条风险）。

## Verification Handoff【必填】
- 本地自检能力：**无编译条件，未验证**。编码环境无昆仑工具链（`xpu/kernel/cluster3_type.h` 等 SDK 头缺失），`ENABLE_KUNLUN` 代码路径无法本地编译；LSP 报的全部诊断均为 SDK/工程 include 路径未解析，非代码缺陷。容器侧必须重新权威编译。
- 增量单测范围（unit_test_targets）：
  - `kunlun_kernel_test`（新增 `KunlunKernelWrapperTest.CastDeviceTensorDispatchTest`：fp32↔fp16 round-trip 经 `XpuCastDeviceTensor` 分派路径；不支持对 INT8 返回 -1）。
- 覆盖缺口对照（change-plan §E 逐条）：
  1. `XpuCastDeviceTensor` 六方向数值 → **部分覆盖**：新单测覆盖 fp32↔fp16 双向；fp32↔bf16、fp16↔bf16 未单独加用例（依赖既有 `XpuCast` 实例化正确性，已被 `CastFloat16RoundTripTest` 等间接覆盖）。
  2. 不支持组合返回 -1 → **已覆盖**（INT8 用例）。
  3. `CastDeviceTensorType`（base/common）昆仑真实改 dtype / 不支持 `KLLM_THROW` → **未加独立单测**：需 models 层昆仑构建 + 设备，建议集成或后续在 `common_model_weight_loader_test` 昆仑分支补；当前靠 kernel 单测 + 代码走查。
  4. deepseek_v3 移除 load-phase host cast 后 e_score/scale 数值与移除前等价、kv_b/`*7`/`*127`/dequant 零变化 → **需集成**（端到端加载对比）。关键等价论据：`PostProcess` 的 `547`(e_score)/`446`/`482`(scale) 经 Phase A/B 后已能真实 cast，且 `CreateW4A8KlxScales` 对简单 scale dtype-agnostic，故 bf16→fp32 仍恰好发生一次、结果不变。
  5. qwen/qwen3_moe 回归 → **需集成**（端到端加载）。
- 是否需要集成测试：**是** → `pending_integration_decision`（自动化未决：无昆仑 CI 时需人工触发 deepseek_v2/qwen 端到端加载+推理 smoke，人工判定数值等价）。
- 已知不确定项（供容器侧失败归因参考）：
  - `XpuCastDeviceTensor` 中 `XpuCast<TX,TY>` 以 ksana `float16`/`bfloat16` typedef 实例化（`basic_kernel_wrapper.cpp:122-130` 已存在），若某 SDK 版本对 cast 模板有额外约束 → **可能编译失败**。
  - `GetXpuKernelCtxPtr` 返回的 `xpytorch::xpu::api::Context*` 与 `XpuCast` 形参类型一致性 → 若头部前向声明与 SDK 实体不一致 → **可能编译失败**（风险 3）。
  - deepseek_v3 已不在 load 阶段做任何 cast；scale/e_score 的 bf16/fp16→fp32 全部由 `PostProcess`（`446/482/547`）在 `GetMemoryManageStream` 上完成。若历史上某 scale 进入 `PostProcess` 时其对应 weight 非 INT8（不进 `426` 循环）且被某 kernel 当 FP32 消费 → **可能数值失败**（已核对：绑定型 scale 均在 `426` 循环 cast；FP32-假设消费仅在 host-split scale，安全）。
  - bf16↔fp16 out-of-place 若有调用方缓存旧指针 → **可能测试失败**（风险 2）。

## Rev3 补丁：W4A8_KLX 孤儿源 scale（即用即 erase / 不存）
- 现象（`build_test/kunlun_kimi_model_loader_test.log`，模型 `Kimi-K2.6-klx-w4a8-gptq`，走 `KimiLinearWeightLoader` → deepseek_v3 base loader）：12 个源 `.weight_scale`（`q_a_proj` / `kv_a_proj_with_mqa` / `q_b_proj` / `kv_b_proj` / `mlp.gate_proj` / `mlp.up_proj` / `shared_expert.{gate,up}_proj`，layer 0/1）实测 dtype=bf16(10)，golden 期望 fp32(12)（`kunlun_kimi_model_loader_test.cpp:108`）。派生/绑定 scale（`fused_lora_a_proj`/`q_b_nope_rope`/`gate_up_proj`/`kv_b_nope`/`v_head`/`combined`/`w_uk_t`/`w_uv`/`o_proj`）均正确 FP32。
- 根因：源 weight 融合/改名时**从未以自己的名字进 map**（load 阶段直接融合/切分成 `fused_lora_a_proj.weight`/`q_b_nope_rope_proj.weight` 等新名）；而源 `.weight_scale` 被单独 load/生成进 map 后**未随之清理**。无同名 INT8 weight 绑定 → 不进 `426-509` 绑定循环、不入 `post_processed_weights` → 落到通用兜底循环。Phase A/B 之后（① `CastDeviceTensorType` 变真实、② 简单 scale 改 load 原始 bf16）把孤儿降精度到 weight_data_type(bf16)。
- 修复（**即用即 erase / 不存**，在消费点就地清理，而非兜底统一收集）：孤儿是死权重（无 kernel 消费），在它被消费/生成处立即释放，使其从不残留到兜底循环：
  - `CreateW4A8KlxScales`：concat/split 出派生 scale 后就地 `dev_weights_map.erase` 消费掉的源——`q_a_proj`+`kv_a_proj_with_mqa`（step1，`:169-170`）、`q_b_proj`（step2，`:197`）、dense/shared `gate_proj`+`up_proj`（step4，`:282-283`）。此函数用 targeted `find()`（非整表 range-for），inline erase 无迭代器失效；erase 触发 `Tensor::~Tensor`→`ReleaseImpl`→`FreeAsync` **真正释放显存**（stream-ordered，排在上面的拷贝之后；派生 scale 是独立 D2D 拷贝，不 alias 源）。
  - `LoadW4A8KlxWeightScale` kv_b 分支：`kv_b_proj.weight_scale` 的 nope/v_head/combined 派生量本就从 host fp32 buffer gather，其设备副本 `dev_full` 存完从未被读——**直接不再写入 map**（删除死分配+H2D+存储，`:614` 附近），比"存了再 erase"更省一次分配。
  - 通用兜底循环**移除** Rev3 早期临时加的 weight_scale 特判——源孤儿已在上游消失，无 weight_scale 会漏到 weight_data_type 降精度。
- 测试侧零改动：C++ 测试遍历实际 on-device 权重（`GetWeightNames()`），不断言期望名单 → 清理掉的 scale 不被 dtype 校验。Python checker 的 `check_torch_tensor_equal`（37-39）对缺失 dump 打印 `[SKIP]` 并 `return True`；4 个源 scale 检查（`check_q_a_proj_scale`/`check_kv_a_proj_scale`/`check_q_b_proj_scale`/`check_kv_b_proj_scale`）读源名 dump → SKIP。派生 scale 检查读派生名 dump + 从 safetensors 算期望，不受影响。
- 已确认无外部消费者：全仓 grep 这几个源 scale 设备名，唯一读者是 `CreateW4A8KlxScales` 自身；其余匹配均为其它量化路径（fp8 `weight_scale_inv`、gptq、experts up_gate 堆叠）。
- 复验：需容器侧重跑 `kunlun_kimi_model_loader_test` 的 `TestKimiK26WeightLoaderAndVerify`，确认 12 个源 scale 从 on-device 权重表消失（C++ 不再报 dtype 失败）、checker 对源 scale 打印 `[SKIP]`、整体 SUCCESS。
