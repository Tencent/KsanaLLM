## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：3
- 关键结论数：4；待确认缺口数：2
- 最近一次更新阶段：clarify

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/code_wiki/10.1. 加载流程与多格式.md` — 相关原因：权重加载三段式框架与工厂分派 — 结论摘要：config_parser（ModelConfigParserFactory 按 ModelArchitecture 分派）→ file_loader → weight_loader（BaseModelWeightLoader 公共底座，张量操作统一内存管理流）
- `ai_docs/code_wiki/10.2. 量化适配与权重重映射.md` — 相关原因：FP8 量化适配与 weight_map 重命名 — 结论摘要：WeightMethod 聚合六类量化子方法（含 Fp8E4m3Method），weight_map 是正则 key → 标准名的重命名映射 JSON
- `ai_docs/code_wiki/10. 模型权重加载.md` — 相关原因：领域总览 — 结论摘要：配置解析决定模型结构与量化诉求，权重加载上游衔接格式识别、下游衔接量化处理

## B. 关键结论（供 go 编码遵守）【必填】
- 新模型接入必须注册 config parser factory + weight loader factory 双注册，否则分派不到（10.1 §2.1）
- 权重装载的 GPU 操作走设备抽象层与内存管理流，不裸调 CUDA（10.1 §1.2）——本 MR 已遵此（裸 CUDA 改 MemcpyAsync 等）
- FP8 量化适配走 WeightMethod 体系（Fp8E4m3Method / scales 绑定），weight_map 负责 key 重命名（10.2）——本 MR 的 BindFp8WeightScales + qwen3_5_weight_map.json 正落此分层
- 架构归一化有先例（qwen2_vl→qwen2、hunyuan 拆分，10.1 §2.2）：VL wrapper 摊平是既有模式的延续

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- HF `qwen3_5`/`qwen3_5_moe` 官方 config schema 细节（`mtp_num_hidden_layers`、`num_shared_experts` 缺省语义、`vision_config` 形态）ai_docs 未记录 — 假设：以 transformers 官方实现 + 本机 35B checkpoint 实证为准 — 影响：若 schema 变体更多，contains() 保护可能不够
- attn_dp 除法语义（tp/attn_dp=attn_tp）与无 EP 假设 — 假设：dev_rank 恒 < tp_ — 影响：多卡实测（220）未跑，若未来引入 EP 需重审

## D. 供 review 核对的约束清单【必填】
- 双工厂注册齐全（config parser + weight loader，dense 与 MoE 各一）
- GPU 权重操作走设备抽象层（MemcpyAsync / Memcpy2DAsync），无裸 CUDA 调用
- 量化判定以权重 dtype 为权威源；quant_method 缺失显式报错
- MoE 继承链不引入切片拷贝丢成员（CreateConfig 虚工厂产出派生对象）
- norm 权重直拷 + `norm_weight_shifted` 标记，loader 无 +1 回写
