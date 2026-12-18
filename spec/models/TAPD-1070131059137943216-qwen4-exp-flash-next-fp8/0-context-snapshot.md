## 0. Summary Card【必读】
- 检索是否命中：否（ai_docs 无关键词命中）；命中文档数：0；代码调研命中 5 处直接参考
- 关键结论数：8；待确认缺口数：3
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- 未检索到相关文档：`ai_docs/` 无 `qwen3-next` / `qwen4_exp` / `hyper_connection` / `PLE` / `gated_delta` / `mamba` / `linear attention` 关键词命中。
- 参考实现来源为**框架外**：SGLang PR #36497（本地 `/data1/xingjinglu/sglang`，branch `36497_qwen3.8_next_flash`，commit `9b2aee2283 @ 2026-09-05`）；官方架构说明：sglang cookbook `docs/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next.mdx`。
- [design 补充] `ai_docs/code_wiki/10.*.md`（权重加载多格式、量化适配）—— 覆盖 FP8 blockwise 加载规范，本次可直接遵循 deepseek_v3 分支路径，不再另立门户。
- [design 补充] `ai_docs/code_wiki/7.*.md`（分布式并行与集群通信、四类并行策略）—— TP=8 时 hyper_connection 走 replicated、PLE 走 VocabParallel 与 code_wiki 描述一致，无需引入新并行原语。
- [design 补充] `ai_docs/code_wiki/8.*.md`（模型与算子框架）—— 复用 `MoeLayerFactory` + `attention_layer` 系列的模式与 code_wiki 一致。

## B. 关键结论（供 go 编码遵守）
- **参考锁定 commit**：sglang branch `36497_qwen3.8_next_flash` @ `9b2aee2283`；对拍与代码翻译**均以此为准**，不引用 sglang main。
- **架构 = Qwen4-Exp**（HF architectures `Qwen4ExpForConditionalGeneration`），不是 Qwen3-Next；两者虽同源，但 hyper_connection / PLE / QSA 是 Qwen4-Exp 独有，Qwen3-Next 版本无。
- **FP8 blockwise 白名单**：`modules_to_not_convert` 中的模块（linear_attn 全部、shared_expert、hyper_connection、lm_head、embed_tokens、hyper_connection_mixer）**必须保持 bf16**，加载器需精确按前缀匹配跳过。
- **本次交付范围**：全语言模块（GDN + QSA + MoE FP8 + hyper_connection + PLE + MTP），**不含 VLM forward**（vision 权重按 skip 处理）；验收 TP=1 与 TP=8 前 N=8 层逐层 allclose 对拍。
- **FP8 blockwise `weight_scale_inv` 加载路径**与 KsanaLLM `deepseek_v3_weight_loader.cpp` 语义一致，可直接复用；`weight_block_size=[128,128]`。
- [design 补充] **Config 继承路径固定**：`Qwen4ExpConfig : public DeepSeekV3Config`（与 `KimiLinearConfig` 同款），并复用 `Parse<Model>Attributes(json, config)` 约定；澄清 §D 中的"`common_moe/moe_config.h` + `PrepareQwen4ExpAttributes()`"是臆造，本 plan §B 已修正，勿再落回该路径（见 change-plan §G G2）。
- [design 补充] **Factory 注册必须一并三处**：`model_arch.h/.cpp`、`model_config_parser_factory.cpp`、`model_weight_loader_factory.cpp`；缺一即 `GetModelArchitectureFromString("qwen4_exp")` 返回 unknown 或 factory 找不到 case。
- [design 补充] **权重名映射**：`python/weight_map/qwen4_exp_weight_map.json` 只能做**简单正则映射**（如剥离 `language_model.` 前缀），PLE 128 shard 拼接必须在 C++ weight_loader 中做（新增 `MergePleShards()`；见 change-plan §G G1）。

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- `kda_attention_layer` 是否可直接复用作为 GDN kernel — 假设：权重语义可能同（都是 GatedDeltaNet 家族） → 尝试直接复用；但**权重命名不同**（kda 用 `q/k/v_conv1d` 三分开，Qwen4-Exp 用单 `conv1d` fused），须做名字转换 shim（见 change-plan §G G3）。影响：不同则新增独立 GDN kernel + 权重名转换双双上马，Step 4 工作量翻倍。
- QSA indexer 是否复用 `flash_sparse_mla_indexer_layer` — 假设：DSA 家族共用底层 indexer 接口；影响：不同则需从 sglang `dsa_indexer.py` 新移植（见 change-plan §B Phase B）。
- Qwen4ExpConfig 继承 DeepSeekV3Config 后的字段污染 — 假设：mla_config / dsa_config 字段留空 downstream 不误读；影响：若 downstream 通过"是否有 dsa_config"判定走 sparse attn 路径，可能误分派（见 change-plan §G G4）。

## D. 供 review 核对的约束清单
- **C-D01**：`csrc/models/qwen4_exp/` 目录新建，架构枚举 `ARCH_QWEN4_EXP` + 两个 factory + `model_arch.cpp` 映射齐全（4 处，缺一即失败）。
- **C-D02**：新增算子（GDN / hc_mix / hc_combine / n_gram_embedding_lookup）落到 `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/qwen4_exp/` 下，通过 `port-kernel-to-ksanallm` skill 移植（wrapper + gtest + clang-format）。
- **C-D03**：FP8 blockwise 加载严格执行 `modules_to_not_convert` 白名单；跑 T04 单测通过。
- **C-D04**：前 N=8 层裁剪版 TP=1 与 TP=8 逐层 allclose 对拍通过（atol=rtol=1e-2）；不达标不进入 review。
- **C-D05**：`layer_types` 循环、`ple_layer_ids=[2]`、`hyper_connection` 4 通道调用、MTP 独立 rope 参数（`rope_theta=10M`）—— 每一项须能通过 forward trace / unit test 证伪。
- **C-D06**：不新增未使用的 tensor、不遗漏 config 字段解析；权重加载覆盖率 100%。
- [design 补充] **C-D07**：`Qwen4ExpConfig` 继承 `DeepSeekV3Config` 拿的 mla_config / dsa_config **不得**被 qwen4_exp forward 消费；如 downstream 用它们判定路径需在 review 阶段核对（见 §C 缺口 3、change-plan §G G4）。
- [design 补充] **C-D08**：`weight_map/qwen4_exp_weight_map.json` 只做正则映射；PLE shard 拼接、Vision 权重 skip 走 C++ weight_loader；review 时核对两者是否落到 weight_map JSON（错落到 JSON 就是回归）。
- [design 补充] **C-D09**：`kda_attention_layer` 若复用，必须有权重名转换 shim（`conv1d` ↔ `q/k/v_conv1d`）；review 阶段核对 shim 逻辑与 T10 kernel diff 结果匹配。
