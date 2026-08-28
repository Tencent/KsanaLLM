## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：6（列出最高相关 5 篇，另 1 篇低相关未列出）
- 关键结论数：5；待确认缺口数：4
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域划分唯一真源 — 结论摘要：模型结构/权重/layer/forward 归 `models`，KDA 状态布局归 `cache_manager`，本需求主子域为 `models` 并跨 `cache_manager`
- `ai_docs/code_wiki/8. 模型与算子框架.md` §2/§5.5/§6 — 相关原因：模型注册与 KDA NVIDIA wrapper — 结论摘要：新模型沿 CommonModel、权重、attention meta、layer factory 四个扩展点接入；KDA kernel 落点位于 NVIDIA 专属 wrapper
- `ai_docs/code_wiki/10.1. 加载流程与多格式.md` §1/§7 — 相关原因：SafeTensor 与模型权重适配 — 结论摘要：加载链固定为配置解析、文件读取、权重映射、H2D/布局转换；模型专属 loader 应复用公共底座并显式处理差异权重
- `ai_docs/code_wiki/6.2. 块分配与缓存布局.md` §5/§6 — 相关原因：KDA recurrent/conv 状态需要模型级独立布局 — 结论摘要：模型布局按名称注册 block layout，逐层计算绝对偏移；多 GPU 的设备块按 group/device 独立持有
- `ai_docs/code_wiki/5.1. 执行器流水线.md` §6 — 相关原因：32 并发下 KDA 状态生命周期 — 结论摘要：per-request 瞬时资源按 req_id 分配，完成/重计算时幂等释放，读写由调度不变量与锁保护

## B. 关键结论（供 go 编码遵守）【必填，可为空但需说明为空原因】
- 模型适配须沿架构映射、配置解析、权重 loader、`CommonModel` 前向与 layer/kernel 分层接入，不把模型特例泄漏到通用 serving API
- KDA 是 NVIDIA 专属算子族；本需求限定 CUDA/BF16，非 NVIDIA 或量化配置应在初始化阶段明确失败
- TP 权重加载须复用统一 SafeTensor 流程，只在模型专属 loader 中处理 KDA/MLA/MoE 的命名、重排与切分差异
- KDA 状态必须作为独立模型级布局接入，并按设备独立分配；不能混入普通 KV offset 后依赖隐式解释
- 32 并发的状态隔离应复用 `InflightResourceManager` 按 req_id 分配/释放契约，并覆盖完成、回收和槽位复用路径

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填，可为空】
- standalone Kimi-Linear 文档缺口 — 假设：可复用现有 Kimi/DeepSeek MoE 公共模型骨架并增加 KDA/MLA 混合派发 — 影响：若权重或前向语义差异更大，`ai-design` 需扩大代码定位
- TP1 显存可行性 — 假设：单张 96 GB H20 能通过现有内存策略容纳约 91.5 GiB 权重并完成最小生成 — 影响：假设错误将直接阻塞 TP1 验收
- KDA AOT/H20 兼容性 — 假设：现有 cubin 生成与加载链覆盖目标 H20/CUDA 环境 — 影响：假设错误需补 artifact 生成或 ABI 适配
- EvalScope 基线 — 假设：选定 vLLM 或 SGLang 版本能加载该 checkpoint，且可与 KsanaLLM 共用完整评测配置 — 影响：假设错误会使 1 个百分点阈值无法复现

## D. 供 review 核对的约束清单【必填，可为空】
- 仅支持指定 Instruct checkpoint、BF16、NVIDIA、TP1/TP2；不新增量化或其它后端的隐式 fallback
- 27 层严格划分为 20 KDA + 7 full-attention/MLA，未知 KDA 权重或配置必须失败
- KDA 状态按 request 隔离并覆盖 prefill/decode、完成释放及 32 并发复用
- 运行时使用仓库原生 KDA C++/CUDA/AOT 链路，不依赖 `fla-core`
- TP1 完成单卡 smoke；TP2 的单请求与 32 并发 GSM8K 均满足相对参考后端不超过 1 个百分点
