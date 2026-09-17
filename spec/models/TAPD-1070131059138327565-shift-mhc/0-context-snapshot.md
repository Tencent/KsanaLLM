## 0. Summary Card【必读】

- 检索是否命中：否；命中文档数：0
- 关键结论数：0；待确认缺口数：3
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】

（无。以 `mhc` / `hyper-connection` / `Hyper-Connection` / layer / kernel 关键词检索 `ai_docs/`，未检索到 mHC 相关文档；`ai_docs/modules.md` 仅作为子域匹配索引命中 `models`，不计入知识命中。）

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】

- 为空原因：`ai_docs/` 尚无 mHC / Hyper-Connection 方向沉淀；本需求结论以代码内注释与既有实现为准（`csrc/modules/basic/mhc.h`、`csrc/kernels/nvidia/mhc_kernel_wrapper.h` 头注释含 shifted 语义的权威描述）。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】

- mHC Shifted 变体的模型侧接线规范（目标模型、配置字段名、开关默认值） — 假设：由后续需求承接，本需求仅交付 module 层能力 — 影响：若 TAPD 单实际含模型接线，需扩范围并升 cross_subdomains。
- `h_pre_buffer` 跨 `pre_attention_mhc_` / `post_attention_mhc_` 两实例共享的生命周期约束 — 假设：同步串行执行下"下一 sublayer 立即消费"成立 — 影响：若未来 layer overlap / 乱序执行，需引入双缓冲或 per-sublayer buffer。
- hidden 5120 对应的目标模型身份 — 假设：GLM-5.3-Flash 系（与 cf3ad898 [feat] Support GLM-5.3-Flash 同期改动 mhc 目录） — 影响：验收环境选择与 AOT artifact 供给。

## D. 供 review 核对的约束清单【必填，可为空】

- 非 shift 路径（PreBigFuse / PreBigFuseWithNorm / HeadBigFuse）迁移后数值行为不变，接口签名不变。
- ascend 无 mHC 实现（stub 已删）；kunlun 全接口 `KLLM_THROW` fail-fast。
- `h_pre_identity_buffer` 在 `CreateBuffers` 一次性初始化，运行期只读。
- AOT 矩阵 hidden ∈ {4096, 5120, 7168}：`mhc_compile.py` 生成端与 `mhc_kernel_wrapper` C++ 端参数列表必须一致。
- `mhc_kernel_wrapper_test` 仅 SM90/SM90A 注册；非目标平台不得以 skip 冒充通过。
