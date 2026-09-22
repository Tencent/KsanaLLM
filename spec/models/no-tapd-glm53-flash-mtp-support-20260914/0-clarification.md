---
spec_version: "1"
spec_type: change
id: "glm53-flash-mtp-support"
status: developing
subdomain: models
cross_subdomains:
  - cache_manager
  - scheduler
complexity: XL
work_type: feature
---

# GLM-5.3-Flash MTP：范围与实现契约（r8）

2026-09-18 按 `GLM53FlashMTP` 分支 `5383ca9edf02f699ecbacdeff5772f4a360aca93` 反向校准。该提交已包含 NextN 模型、KDA context commit、KPOOL 融合写入及相关测试源码。本版包含该基线上的本地 Review 小修复；改动尚未提交，已有实现不表示 GPU、真实权重或端到端验收已通过。

调用链、容量公式、测试映射与未完成项统一维护在 [1-change-plan.md](1-change-plan.md)。[评审记录](4-reviews/20260914-design-review.md)说明旧要求如何被替代，以及哪些问题仍是代码缺口。r1–r7 不再作为当前实施指令。

## A. 目标与范围

为 `glm5_next` 接入 `MtpDecoder → DraftModelInterface`，使单个 NextN 层重复生成 draft token；target 继续执行含 mHC、KDA 和 DSA 的骨干。实现涉及模型/权重加载、Parse 的运行阶段、共享 Kimi metadata、KDA module/layer/kernel/AOT、GLM KPOOL metadata/module/layer/kernel/AOT。

旧方案把 KDA kernel/AOT、KPOOL ABI 和 DeepSeek-V4 builder 列为不改范围，现撤销这些限制。数据 cache 注册名和布局公式、CommonModel hidden 保存与 head fallback 沿用原实现。

本文描述单 NextN、NVIDIA、BF16 激活、GLM KPOOL 几何 C=4、index head dim=128、index_topk=2048、page size=64、K=1..5 的固定 chain 路径；K=0 是关闭路径。范围来自当前构造方式和 AOT 矩阵，不表示 parser 已对范围外配置全部做启动拒绝。

prefix cache、Flexible/Global Cache、P/D 分离、offload/remote loading、CPU embedding、CUDA graph、tree/可变 draft 长度、其他 speculative decoder 组合、多 NextN 层和非 NVIDIA 组合均未在本需求中完成验收。原定 TP4、K=1 首期 E2E 门槛和 K=5 覆盖记录保留为验证目标；没有当前运行报告支持放量结论。

## B. 符号与状态来源

`D=hidden_units`，`H=hc_mult`，`K=mtp_step_num`，`P=GetDecodeTokenNumThreshold()`，`C=index_kpool`，`R=C-1+P`，`E=当前请求输入 token 数`，`A=num_accepted_tokens`。预期 GLM checkpoint 的 D/H 为 4096/4；代码按配置读取，不硬编码层号 45。

MTP 和 blocked multi-token KV 开启、无 PTP 时 P=K+1；K=0 时 P=1。P 是 process-static。GLM paged builder 检查 1<=E<=P、同 bucket 长度一致和 1<=A<=P。新请求的首个 draft 可走 flash 全 prompt；部分接受后的首步 paged draft 补算 E=A，随后 E=1。

## C. 当前实现契约

1. `Glm5NextModel` 在 K>0 时于 InitRunConfig 前设置 `return_hidden_states_before_norm=false`。采样节点创建单个 NextN、共享 head norm 和 max_step_token_num*D 个 BF16 元素的外部 hidden 缓冲，使用继承的 draft_model_。K=0 或非采样节点不创建 draft。
2. 没有独立 Glm5NextMtpDecoderLayer。`Glm5NextDecoderLayer` 按层号分支：骨干使用 mHC；NextN 使用 RMSNorm、Add、MLA/DSA、MoE 与共享专家，不构造 KDA 或 mHC。
3. `Glm5NextMtpLayer` 执行 enorm(e)、gather 历史 hidden、hnorm(h)、[e,h] concat、eh_proj、TP AllGather，再进入 decoder。外部历史是 norm 后 D 宽；draft 不 squeeze，也不原地改写历史输入。
4. eh_proj 按 checkpoint [D,2D] 的 axis=0 分片，局部输出经 AllGather 恢复 D 宽。权重按既有混合精度处理；GLM loader 规范化名字、过滤 NextN 的 hc/独立 embedding/head，APE 转 FP32。不能推导整个 NextN 全为 BF16。
5. target 在 final MHC 与 model.norm 后保存全 token hidden；draft 在 shared_head.norm 后调用 SaveNextStepNormedHiddenBuffer，再走 LmHeadPost。前置 SaveNextStepHiddenBuffer 在该配置下不复制；正常路径只施加一次 draft head norm。
6. MTP 准备阶段传 kNextN；`ModelInput::ParseFromRequests` **直接更新现有 builder_config_->run_mode**。Parse 结束不恢复，下次 Parse 再覆盖。没有 is_mtp_draft。Kimi flash/paged builder 先执行 DeepSeekV3 基类，再在 kNextN 时返回，避免准备或清零骨干 KDA 状态。
7. DeepSeek-V4 两个 builder 已取消 C4 indexer 外层 run_mode==kMain 条件；有 dsv4_attn 且请求非空时，main/NextN 都准备 C4 metadata。配套变更防止实际传入 kNextN 后跳过原先会执行的准备；跨模型回归仍待证据，不能宣称旧字段消费行为完全没变。
8. target KDA 按请求阶段区分：非 context 仍只接受 E=1 或 E=P，读取 slot*P+(A-1)；context 可取 E=1..P，读取 slot*P。E>1 使用 chain；context 行最终 Conv1d/recurrent 状态提交到 canonical line 0，verify 行只保留逐 token checkpoint。
9. commit_dst_indices 对 context 行为 group base，对同 bucket 的 verify 行为 -1；纯 verify bucket 不传。kernel 的 COMMIT_CONTEXT_STATE 与 wrapper 的 COMMIT=0/1 specialization 已实现，业务参数表按变体分别构造。
10. KPOOL 三条路径：flash assemble 完整 pool 后 scatter remainder；paged E=1 decode-update；paged E>1 新增 fused write-tail-and-compress。多 token paged 先保存全部 E 个 raw K/score，再从 ring 读取闭合 pool 并量化写 cache。
11. paged 使用 `KpoolWritePlan {req, write_start, write_loc}`，每请求一行，不再使用九列 assemble/scatter 或分段 scatter。flash 保留五列 assemble 与四列 tail 计划，tail backing 为 max_batch_size；write_loc backing 为 [max_batch_size,ceil(P/C)]。
12. R 覆盖最多 C-1 个历史 token 与 P 个新 token，raw tail 支持拒绝后重算。每个 query 的 raw seq_len 是 prefix+i+1；pooled logits/top-k 按各 query 的有效长度限制可见性。被拒绝的未来 cache 依赖长度限制和后续覆盖，不要求立即擦除。
13. module 按 bucket 切出 K/score view，plan 源坐标为 bucket-local；layer 以 token 数与 batch 数判断单/多 token，多 token 的 N 由二者相除得到。没有新增显式 q_seq_len layer 参数；layer 现在额外检查 batch、整除关系、N 上限、指针、dtype 和计划形状。
14. KDA state group、KPOOL ring 与 AOT 必须使用同一个 P。当前 decode/assemble/scatter 生成 TS=4..9，fused 生成 P=2..6、N=2..P 共 15 个组合；旧 artifact 包不能代表新增 key/TS 已可用。
15. MTP 沿用 MtpStateGuard 恢复 host 请求字段；gather 脱挂/回挂仍是手工操作，draft token 逐步写入列表。完整 Status、失败 Stop/Wait、异常清理和终止实例协议尚未实现，不属于当前已有保证。

## D. 已知限制与评审处理

| 项目 | 当前事实 | 处理 |
| --- | --- | --- |
| 运行阶段 | 直接写 run_mode，DSv4 配套调整 | C6/C7 替代旧 is_mtp_draft 要求，保留跨模型回归 |
| 多 NextN | 只建 lower_nextn_layer_idx，GLM 模型构造在 K>0 时要求恰好一个 NextN | G01 代码已修，新增负向用例待 GPU 环境执行 |
| 公共入口/宽度 | 没有非 main Forward/LayerForward 拦截或 MTP 专用 D 宽拒绝 | 专用入口使用约定与缺失防护分开，见 G02 |
| 失败处理 | 多个 Status 和 Wait 返回值未消费；仅有 host state guard | G03 保留代码缺口，不承诺异常后可继续推理 |
| 配置准入 | 已有单层模型构造检查；无完整 GLM prefix/CPU embedding 等统一校验；0 NextN 时通用 parser 警告并置 K=0 | G04 区分验证范围与实际准入 |
| 同步/外部证据 | 无 MTP 专用末次 H2D barrier；reference 文件未随仓库交付 | G05/G06 待验证，不以历史 PASS 关闭 |

G01–G06 证据和完成条件见 [方案未完成项](1-change-plan.md#g-未完成项与验证边界)。文档对齐解决陈述冲突，不关闭代码或验证问题。

## E. 测试与回退

T01–T12 以 [方案测试矩阵](1-change-plan.md#e-测试覆盖与验收证据)为准。已有模型/实际驱动夹具、builder、权重、KPOOL wrapper/module、KDA commit 测试源码；模型夹具使用测试权重，不能代替真实 checkpoint 上游对照。当前未取得这些测试在该基线上的运行报告。

本轮完成小修复、源码及文档校验，CPU 替身验证覆盖实际 wrapper/validator/builder 函数和 CMake 注册；本机 macOS arm64 无 nvcc，未运行完整 CUDA/AOT/GPU/E2E。旧 reference 工具、golden、H20 报告在当前目录不存在，历史数字不能作为本轮验收结果。

关闭 MTP 需设置 mtp_step_num: 0，保持其他 speculative decoder 未开启，并重启对应模型服务。仅 enable_speculative_decoding: false 不会关闭 MTP。重启重新计算 P/cache，核对 P=1、没有 draft 模型与 draft token。该回退步骤尚无本轮运行证据。
