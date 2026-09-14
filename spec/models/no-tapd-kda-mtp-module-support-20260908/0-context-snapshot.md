## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：5
- 关键结论数：6；待确认缺口数：0（clarify 阶段 3 项均已由代码调研查实）
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域划分真源 — 结论摘要：模型 forward、layer 与 kernel 归 `models`，状态布局归 `cache_manager`，engine 调度编排归 `scheduler`；本需求主 `models`、跨 `cache_manager` 与 `scheduler`
- `ai_docs/code_wiki/8.2. 算子封装与硬件后端.md` §4 — 相关原因：KDA kernel 接入约定 — 结论摘要：NVIDIA KDA 通过独立 `kda_kernel_wrapper` 落地，上层经统一 C++ wrapper 调用后端实现
- `ai_docs/code_wiki/8.1. 模型框架与实现.md` §5 — 相关原因：AttentionMeta 扩展点 — 结论摘要：特殊注意力模型应通过专属 creator/builder 构造 forward 所需状态索引和调度张量
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md` §5 — 相关原因：状态布局兼容约束 — 结论摘要：Block Layout 逐层计算绝对字节偏移并包含 MTP 层；模型级 Layout 通过稳定类型名注册和查询
- `ai_docs/code_wiki/5. 执行器与采样解码.md` §3.2 — 相关原因：划清通用 MTP 生产链边界 — 结论摘要：整模型 MTP 还包含 NextN forward 与模型挂接；本期只保留现有 Verify accepted count 到下一轮 KDA source version 的请求状态传播，不以此宣称整模型可用

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- KDA 特有 metadata 应收敛在 `KimiK3AttentionMetaCreator` 及 builder，不把候选状态寻址散落到通用 scheduler。
- KDA 算子改动应保持 `Module -> NVIDIA Layer -> kda_kernel_wrapper -> AOT artifact` 的现有分层和 ABI 一致性。
- 原始 Block Layout 的绝对 byte offset、稳定 registry key 与 inactive layer placeholder 是兼容契约，MTP 只能扩展外层寻址协议。
- `P=mamba_state_buffer.shape[1]` 是物理 stride 真源，`S=mtp_step_num+1` 只描述本轮有效 token/candidate 数；所有跨请求地址必须用 `P`。
- committed-state 传播的两个发布点服务不同镜像：`MtpDecoderAdapter::Verify` 更新 executor request，`ModelDriver::UpdateSamplingOutput` 更新 scheduler request；二者都基于本轮 accepted draft 数，不能因表面重复而删除任一侧。
- Module/算子与请求状态传播能力和生产 E2E 是两个验收层次；本需求不得把前者表述成后者。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- `ai_docs` 尚未描述 KDA MTP 完整候选状态协议 — design 已查实：采用 `docs/design/speculative_decoding/kda_mtp_state_layout_compatible_design.md` 的 full-state group，历史 `71217d2f` split-state 方案明确排除。
- `ai_docs` 未记录 Kimi 模型可用的 draft/NextN 层 — design 已查实：`KimiK3DecoderLayer` 的 KDA 分支未实例化 Module，且 `ScheduleConfigParser` 在 `num_nextn_predict_layers==0` 时把 MTP 归零；本期无整模型入口。
- 未支持 Cache/speculative 组合的统一校验入口 — design 已查实：RuntimeConfig 可见组合放在 `KimiK3SharedAttentionMeta::Init`，shape/slot/version 放在 Paged Builder，kernel 形状放在 `ForwardVerify`；Global/offload/remote 因生产入口保持未接入而不可达。

## D. 供 review 核对的约束清单【必填，可为空】
- `KDAStateLayout` / `mamba-state` 块内布局与 MTP 关闭路径无功能变化。
- Conv/recurrent candidate 共用完整状态版本，物理 stride/cache steps 取 `P`，不得取 `S`。
- Verify 输出及候选状态对齐逐 token decode oracle，并覆盖 `P>S`、alias、guard region、多请求和状态切换。
- AOT generator 与 C++ wrapper ABI 同步，H20 验收不得因 artifact 缺失而跳过。
- 最终 diff 必须保留并验证 `accepted_draft_num -> ExecutorInferRequest/InferRequest -> ScheduleOutput full/patch/snapshot -> ModelBuilder -> ForwardRequest` 的 committed-state 传播；无 MTP draft 时保留 bookmark，prefill/recompute 时归 0。
- executor 与 scheduler 的发布结果必须一致，且发布前捕获“上一轮是否存在 MTP draft”，不能在 draft tokens 已替换为下一轮内容后判断。
- `KimiK3DecoderLayer` 保持未挂接 KDA Module；Module/算子单测 PASS 不得写成整模型 MTP PASS。

## E. 代码调研结果摘要【design 补充】
- 当前分支相对 `team/master` 修改 28 个文件；经用户在 design 阶段再次确认，engine/executor/runtime 的 committed-state 传播是 KDA 跨轮续算的必要支撑，应保留并补齐生命周期单测，而不是按 Module 验收边界撤回。
- `KimiDeltaAttention::Forward` 当前只有 Module test harness 调用；`KdaAttentionLayer::ForwardVerify` 只有该 Module 和 Layer test 调用，适合将验收封闭在 unit 层。
- `KDAStateLayout` 当前没有随本分支变化，仍是逐层 `[conv_state | recurrent_state]` 的原始 block；`P` 来自 `mamba_state_buffer.shape[1]`，`S` 只表示有效候选数。
- 历史提交 `71217d2f` 曾改写 Layout 并拆分 typed arenas，是本次明确规避的兼容风险；`2fc7a3aa` 的 Prefix Cache 状态协议也不纳入本期。
- 编码环境已有 H20/SM90a build、CUDA 12.8 编译器和 KDA cubin/json，可执行增量编译与 GPU unit；仍需 `/ai-verify` 独立复跑。

## F. 用户范围修订【design 补充 r3】
- 用户确认：`scheduler/executor/Sampling/MTP adapter` 中与 `kda_committed_index` 有关的状态传播需要实现；此前“全部撤回”的设计判断作废。
- 收口边界调整为：传播链实现与单测在范围内；draft/NextN 层、`KimiK3Model` KDA production dispatch、Cache snapshot/restore 和整模型/服务 E2E 仍不在范围内。
- `DefaultFilterDraftTokens` 返回 accepted draft 数并同步 executor 的 accepted token 前缀；`ModelRunner` 将其装入既有 `GenerationResult.accepted_tokens`，因此 scheduler 侧可用同一计数恢复镜像，无需给 `SamplingOutput` 再新增 KDA 专用字段。
