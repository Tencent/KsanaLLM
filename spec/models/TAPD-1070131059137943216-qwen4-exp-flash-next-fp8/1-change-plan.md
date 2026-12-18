### A. 问题分析与方案总述

**问题分析**（基于本阶段代码调研）：

- KsanaLLM 已支持 27 个模型（`csrc/models/`），Qwen 家族含 `qwen`/`qwen2_moe`/`qwen3_moe`/`qwen3_5`/`qwen3_5_moe`，但**均不支持** Qwen4-Exp（HF `Qwen4ExpForConditionalGeneration`）的三大新特性：`hyper_connection` (Gated Residual, 4 通道)、`PLE` (N-gram Embedding, 51B)、`QSA indexer`（每层独立压缩，与 DeepSeek V4 DSA 不完全等价）。全仓 grep 三个关键词均为 0 命中。
- `kimi_linear` 已提供 Gated Delta 家族的 attention layer（`csrc/layers/nvidia/kda_attention_layer.cpp`，249 行），权重命名为 `q_conv1d/k_conv1d/v_conv1d`（三分开），而 Qwen4-Exp GDN 权重命名为单一 `conv1d` + `in_proj_{a,b,qkv,z}`——**layer 可能可复用，但 weight_loader 必须做名字合并转换**。
- Ksana 框架内**没有** `csrc/models/common_moe/moe_config.h` 与 `Prepare<Model>Attributes()` 约定（澄清 §D 里的臆造）；实际约定是 `Parse<ModelName>Attributes(json, config)` 函数写在 `<model>/<model>_config.cpp`，被 `<model>_config_parser.cpp::ParseModelConfig()` 调用。`kimi_linear_config.h` 里 `struct KimiLinearConfig : public DeepSeekV3Config` 继承拿 quant_config / moe_config / expert_parallel_config —— Qwen4-Exp 可复用此路径。
- FP8 blockwise `weight_scale_inv` 加载已在 `csrc/models/deepseek_v3/deepseek_v3_weight_loader.cpp` 落地（L403~L1234 多处），Qwen4-Exp 只需继承相同白名单机制。
- `csrc/model_loader/config_parser/model_config_parser_factory.cpp` 与 `.../weight_loader/model_weight_loader_factory.cpp` 走的是 `switch(ModelArchitecture)` 分派 —— 新增 `ARCH_QWEN4_EXP` 后需同时在两个工厂 + `model_arch.h/.cpp` 添加分支，缺一个即模型无法识别。

**方案总体思路**：

按已有"新增模型 = 新建目录 + 复制最近似模型 + 修改差异"模式落地，**继承 `DeepSeekV3Config` 白嫖 FP8 blockwise + MoE + expert_parallel 三块公用配置**（与 `kimi_linear` 同款），只需为 Qwen4-Exp 独有的 hyper_connection / PLE / QSA / GDN 参数新增 struct 字段。

分 3 个阶段落地，先出 P0 骨架跑通、再堆完整对拍：

- **Phase A（P0，最小骨架）**：模型识别 + 配置解析 + 权重加载器骨架（仅 tensor name 匹配、不做数值 forward）；能通过 T01（TP=1 前 8 层裁剪版加载不缺 tensor）
- **Phase B（P1，逐 module 补齐）**：hyper_connection module、PLE module、QSA indexer module、GDN kernel 复用/新增、逐个 layer 类型 forward；能通过 T02 单层 hidden_states 对拍
- **Phase C（P2，全 forward + TP=8）**：整合 forward 循环 + MTP + Vision skip；能通过 T05/T06 完整加载对拍

三大**未参考模块**（hyper_connection / PLE / QSA）复用/新增决策已在 §K 回填（详见 §B、§G）。

### B. 代码定位

#### Phase A — 最小骨架（P0）

- `csrc/models/base/model_arch.h` L11–L52 — 枚举尾部追加 `ARCH_QWEN4_EXP` — 涉及：`enum class ModelArchitecture`
- `csrc/models/base/model_arch.cpp` L19–L46（`model_type_to_archs`、`arch_to_model_type`）— 新增两个映射项 `{"qwen4_exp", ModelArchitecture::ARCH_QWEN4_EXP}` — 涉及：`GetModelArchitectureFromString()` / `GetModelTypeFromArchitecture()`
- **新增** `csrc/models/qwen4_exp/qwen4_exp_config.h` — 定义 `struct Qwen4ExpConfig : public DeepSeekV3Config`（继承拿 quant_config / moe_config / expert_parallel_config），新增字段 `Qwen4ExpAttnConfig qwen4_exp_config`（含 `hc_count/hc_lowrank/hc_per_branch_norm`、`layer_types[]`、`full_attention_interval`、`linear_num_key_heads/value_heads/key_head_dim/value_head_dim/conv_kernel_dim`、`indexer_budget/compress_ratio/head_dim/n_heads/kv_heads`、`ple_layer_ids/ngram_size/heads_per_ngram/ngram_vocab_size_base/split_ngram_parts`、`mtp_num_hidden_layers/mtp_rope_theta`、`partial_rotary_factor`）+ `void ParseQwen4ExpAttributes(const nlohmann::json&, Qwen4ExpConfig&)` 声明
- **新增** `csrc/models/qwen4_exp/qwen4_exp_config.cpp` — 实现 `ParseQwen4ExpAttributes()`：从 `config.json.text_config.*` 抽字段，处理**默认值缺失**（参考 sglang `configs/qwen4_exp.py` 的 hardcoded 默认）
- **新增** `csrc/models/qwen4_exp/qwen4_exp_config_parser.{h,cpp}` — 参考 `csrc/models/kimi_linear/kimi_linear_config_parser.cpp`；`ParseModelConfig()` 内先调 `ParseDeepSeekV3Attributes`（继承 quant_config 白名单逻辑），再 `ParseQwen4ExpAttributes`
- **新增** `csrc/models/qwen4_exp/qwen4_exp_weight_loader.{h,cpp}` — 骨架版仅完成 tensor name 匹配、FP8 白名单跳过、TP replicated 加载 hyper_connection/PLE 权重；数值 forward 部分留占位
- `csrc/model_loader/config_parser/model_config_parser_factory.cpp` L7–L26（`#include` 段）— `+#include "models/qwen4_exp/qwen4_exp_config_parser.h"`
- `csrc/model_loader/config_parser/model_config_parser_factory.cpp` L31– 的 `CreateModelConfigParser()` switch — 追加 `case ModelArchitecture::ARCH_QWEN4_EXP: model_config_parser = std::make_shared<Qwen4ExpConfigParser>();`
- `csrc/model_loader/weight_loader/model_weight_loader_factory.cpp` L12–L31（`#include` 段）— `+#include "models/qwen4_exp/qwen4_exp_weight_loader.h"`
- `csrc/model_loader/weight_loader/model_weight_loader_factory.cpp` L35– 的 `CreateModelWeightLoader()` switch — 追加 `case ARCH_QWEN4_EXP: model_weight_loader = std::make_shared<Qwen4ExpWeightLoader>(model_config, env, context);`
- **新增** `csrc/models/qwen4_exp/CMakeLists.txt` — 参考 `csrc/models/kimi_linear/CMakeLists.txt` 若不存在则参考 `qwen3_moe/`；把新增 `.cpp` 编入 target
- `csrc/models/CMakeLists.txt` — 追加 `add_subdirectory(qwen4_exp)`
- **新增** `python/weight_map/qwen4_exp_weight_map.json` — 至少一条：`"model.language_model.(.+)": "model.$1"`（对齐 sglang 侧丢掉 `language_model.` 前缀的约定），后续 shard 拼接由 C++ weight_loader 承担
- **新增** `csrc/models/qwen4_exp/qwen4_exp_config_parser_test.cpp` — 覆盖字段抽取完整性（T04 前置）

#### Phase B — Module 与 kernel（P1）

- **新增** `csrc/layers/nvidia/hyper_connection_layer.{h,cpp}` — 对齐 sglang `layers/hyperconnection.py::GatedResidual` 语义：`Mix()`（hc_norm → down/up linear → sigmoid → 元素乘 → mean over hc）+ `Combine()`（block_inject_weight → sigmoid → 注入 residual）；权重按 **replicated** 加载（全卡一致，无 collective）
- **新增** `csrc/layers/nvidia/ple_layer.{h,cpp}` — 对齐 sglang `models/qwen4_exp.py::Qwen4ExpNGramEmbedding + Qwen4ExpPLELayer`（**2026-09-08 勘误**：早版误选 `layers/n_gram_embedding.py::NgramEmbedding` 为参考——该类在本分支只被 longcat_flash 使用，与 Qwen4-Exp PLE 无关；checkpoint 实测权重名/shape 证明真实结构如下）：
  - **权重**：`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127.weight` [2500012,160] fp8×128 → 单表 `ngram_embedding.weight` [~320M,160] + `weight_scale`[1] bf16；buffers `layer_multipliers`[3]/`ngram_heads_vocab_sizes`[16]/`ngram_heads_offsets`[16] i64 直接加载（**无需** splitmix64/nextprime 重算）；`conv1d.weight`[10240,1,4]（depthwise dil=3）、`key_proj`[10240,2560]、`value_proj`[2560,2560]、`norm_key/norm_query/norm_conv`[10240]（Gemma 式 +1，group=2560）
  - **forward**：ple_query = hidden(hc-concat [T,10240]) + residual → ngram hash ids [T,16] → fp8 表 gather×scale → [T,2560]；key=key_proj→[T,4,2560]、value=value_proj→[T,2560]；grouped RMSNorm(2560,+1) 后 gate=(k̂·q̂)/√2560 → sigmoid(√|g|·sign g)·value → [T,4,2560]；conv 支路 grouped-norm 后 depthwise conv1d(k=4,dil=3,state 9 列)→silu；输出 = gated+conv [T,10240]，加回 hidden 后进 attn_hyper_connection.mix
  - **ngram hash**：heads 0-7 (n=2): mix=t·m0^(t-1)·m1；heads 8-15 (n=3): 再 ^ (t-2)·m2（eos 段内重置为 eos）；ids=mix%head_size+offset（i64）
- **新增** `csrc/layers/nvidia/qsa_indexer_layer.{h,cpp}`（**待 §K 决策**：先跑 kernel 级 diff vs sglang `dsa_indexer.py`，能对齐则改为 shim；不能则新写）
- **新增** `csrc/layers/nvidia/qwen4_exp_gdn_attention_layer.{h,cpp}`（**待 §K 决策**：先做 diff vs `kda_attention_layer.cpp`，能对齐则改为 shim + 权重名转换 shim；不能则新写）
- **新增算子（走 `port-kernel-to-ksanallm` skill 移植）**，落到 `3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/qwen4_exp/`：
  - `gdn_with_output` ← sglang `models/qwen3_next.py::gdn_with_output` L1053+
  - `fused_qkvzba_split_reshape_cat` ← sglang `models/qwen3_next.py` L66/L154
  - `hc_mix_triton` ← sglang `layers/hc_mix_triton.py`
  - `hc_combine` ← sglang `kernels/ops/elementwise/hc_combine.py`
  - `qwen4_ngram_hash` ← sglang `kernels/ops/qwen4_ple.py::_qwen4_ngram_hash_kernel`（**triton，保持 triton**，AOT→cubin 同 hc_mix 模式）
  - PLE 其余算子（grouped-gemma-rmsnorm group=2560、depthwise dilated conv1d+state、fp8 行 gather+scale、gate sigmoid(√|g|·sign)）先查 KsanaLLM 既有 kernel（GDN fused conv1d / fp8 dequant / layernorm），缺则按同 skill 移植
- **新增单测** `csrc/layers/nvidia/hyper_connection_layer_test.cpp` / `ple_layer_test.cpp` / `qsa_indexer_layer_test.cpp` — kernel 级 diff vs sglang（相同权重相同输入 allclose）
  - **口径更正（2026-09-17）**：三个文件里只有 `hyper_connection_layer_test.cpp` 是"kernel 级 diff vs sglang"形态。`ple_layer_test.cpp` 2026-09-17 建成，但内容是 **PLE 几何契约测试**（CPU-only，不加载权重、不做数值 diff）；真正的 PLE 数值比对由**整链对拍**承担，而整链对拍的参照物是 **sglang**（见 §H.5-1 的方法学更正）。`qsa_indexer_layer_test.cpp` 未建，等价物是 `qsa_triton_test` 7 个 kernel 级 golden case（§H.1 B8）

#### Phase C — Forward 与 MTP（P2）

- **新增** `csrc/models/qwen4_exp/qwen4_exp_model.{h,cpp}` — `Forward()` / `LayerForward()`，按 `layer_types[i]` 分派到 `linear_attention` / `full_attention` 分支；PLE 只在 `layer_ids=[2]` 触发；每层 attn 前后 + mlp 前后共 4 次 hyper_connection mix/combine；参考 `csrc/models/deepseek_v3/deepseek_v3_model.cpp` 的 mixed layer 分派模式
- **新增** `csrc/models/qwen4_exp/qwen4_exp_mtp_draft_model.{h,cpp}` — 参考 `csrc/models/glm4_moe/glm4_moe_mtp_draft_model.cpp` + `csrc/models/deepseek_v3/deepseek_v3_mtp_draft_model.cpp`；处理 `mtp.fc_embedding` / `mtp.fc_hidden` / 独立 `rope_theta=10M`
- **新增** `csrc/models/qwen4_exp/qwen4_exp_test.cpp` — 前 N=8 层对拍 + MTP 层对拍（T02/T03/T06）
  - **实际落点偏差（2026-09-16）**：该文件最终**建了，但内容不是 T02/T03/T06**——逐层对拍改走运行时 dump + 外部 python（§H.4 偏差 6），文件承载的是 **T08 的 hc 调用计数断言**（`ForwardHyperConnectionCallCounts`，见 §E T08 / §H.5-8）。`qwen3_5_moe_test.cpp` 的 fake-weight 基座在此复用

### C. 调用链影响

- `ModelConfigParserFactory::CreateModelConfigParser(model_arch, ...)` — 调用方：`csrc/model_loader/config_parser/model_config_parser.cpp:58`（服务入口）+ 各模型 `_config_parser_test.cpp`（单测）——本次仅**新增一个 case 分支**，其他现有 case 无变更
- `ModelWeightLoaderFactory::CreateModelWeightLoader(model_arch, ...)` — 调用方：`csrc/model_loader/weight_loader/model_weight_loader.cpp:29` + 各模型 `_weight_loader_test.cpp`——同上，仅新增分支
- `GetModelArchitectureFromString(model_type)` — 调用方：模型加载入口通过 `config.json::model_type` 字符串反查枚举——本次映射表新增 `"qwen4_exp" → ARCH_QWEN4_EXP`
- `Qwen4ExpConfig::quant_config` / `moe_config` / `expert_parallel_config` — 通过继承 `DeepSeekV3Config` 获得，`DeepSeekV3WeightLoader` 中 FP8 blockwise 分支（L403/L957/L1034）可被参考复用逻辑；但**不能直接继承** DeepSeekV3WeightLoader，因为权重名前缀不同（Qwen4-Exp `model.language_model.layers.<n>.*` vs DS `model.layers.<n>.*`），需通过 `weight_map` JSON 剥离前缀
- `KimiLinearConfig` / `kda_attention_layer` — 复用其对 `A_log` / `dt_bias` / `conv1d` 权重的加载和 kernel 路径；若 diff 通过则不改动，否则新增 shim
- `MoeLayerFactory` — 现有 FP8 blockwise MoE 通过 `moe_impl_choice` 分派（`csrc/configure/schedule_config_parser.h:404`），Qwen4-Exp MoE 层设置合适 choice 即可复用

### D. 数据兼容

（本次新增独立模型目录 + 新增枚举 + 新增 factory 分支，不修改已有模型加载路径、不改数据格式、不迁移旧权重。真实无数据变更。）

### E. 测试要点

来自 clarification §G 的映射（**逐条对应 T01~T09**）+ 本阶段补充：

- **T01 加载完整权重（TP=1 前 N=8 层裁剪版）**：`csrc/models/qwen4_exp/qwen4_exp_test.cpp::TestPartialLoadTP1` — 加载后遍历所有期望 tensor name（对照 HF `model.safetensors.index.json`），断言全部出现在 device_weights；FP8 tensor 附带 `weight_scale_inv` 且 `weight.shape` 与 `weight_scale_inv.shape * 128` 一致 — `check_type: unit`
- **T02 前 N=8 层逐层 hidden_states 对拍（TP=1）**：`qwen4_exp_test.cpp::CompareLayerByLayerTP1` — 固定 bf16 输入，从 sglang PR#36497 dump 每层 hidden 到 `.pt`；C++ 侧 forward 后逐层 `allclose(atol=1e-2, rtol=1e-2)` — `check_type: manual`
- **T03 MTP 1 层单独对拍**：`qwen4_exp_test.cpp::CompareMTPLayer` — 输入 hidden 固定，输出与 sglang MTP forward allclose — `check_type: manual`
- **T04 白名单 FP8 隔离检查**：`qwen4_exp_test.cpp::VerifyDtypePolicyAfterLoad` — 遍历 device_weights，断言 `linear_attn.*` / `shared_expert.*` / `*hyper_connection.*` / `lm_head` / `embed_tokens` / `hyper_connection_mixer.*` 全部 `dtype==TYPE_BF16`，其他 FP8 tensor `dtype==TYPE_FP8_E4M3` — `check_type: unit`
- **T05 TP=8 完整权重加载**：`qwen4_exp_test.cpp::TestFullLoadTP8`（sandbox）— 8 卡加载，每卡断言 expert_count=64、总参数聚合=176B、无 OOM — `check_type: sandbox`
- **T06 TP=8 前 N=8 层逐层对拍**：`qwen4_exp_test.cpp::CompareLayerByLayerTP8` — 逐层 allclose；跨卡 all-reduce 后误差不超 atol×1.5 — `check_type: manual`
- **T07 layer_types 循环 & PLE 触发位置**：`qwen4_exp_test.cpp::VerifyLayerDispatchTrace` — hook 每层 forward 入口记录 layer_type_index，断言序列与 config 一致；PLE 仅在 layer=2 触发 — `check_type: unit`。**2026-09-17 落地**：落点为 **`qwen4_exp_dispatch_test.cpp::LayerDispatchAndPleTriggerPosition`**（`bin/qwen4_exp_dispatch_test`），机制按原计划（forward 入口 hook 记录 + 序列断言）实现。之所以不叫 `VerifyLayerDispatchTrace`、且独立成二进制：① 断言口径要整次 forward（与 T08 同理），故走 fake-weight 真模型；② 同一进程里第二次 `InitializeTestEnvironment` 之后跑 forward 必踩非法访存（见 H.5-7），T08 已占用 `qwen4_exp_test`，T07 必须另开 `bin/qwen4_exp_dispatch_test`，两个二进制共享新抽出的 `qwen4_exp_test_helper.h`。附带把 PLE 的两个**静默分支**变成可观测断言（原 header 注释称 "ple_ctx 在 PLE 层是必需且已检查的"，实测无检查）— `check_type: unit`
- **T08 hyper_connection 4 通道调用完整性**：`hyper_connection_layer_test.cpp::CountMixCombineCalls` — 单模型跑一次 forward，counter 内断言调用计数。**2026-09-16 更正计数口径**：原文的 `hc_mix==192 && hc_combine==192`（注为"4×48 language + 4 MTP"）与代码不符——每层 `ForwardMix`/`ForwardCombine` 各只调 2 次（attn 前后 + mlp 前后，`qwen4_exp_model.cpp:194/210/215/251`），故 L 层主 forward = mix `2L+1`（+1 为尾部 `hyper_connection_mixer`，`qwen4_exp_model.cpp:792`）、combine `2L`；澄清 `0-clarification.md:140` 那句"4×48=192"指的是 **hc 算子总数**（mix+combine），不是 mix 单算 192。48 层正确口径 = **mix 97 / combine 96**（MTP 关闭时；每个 MTP draft 步另 +3 mix / +2 combine，源自 `qwen4_exp_mtp_draft_model.h:77` 的 mtp mixer 与本层 2×2）。✅ **2026-09-16 落地**：断言写在 **`qwen4_exp_test.cpp::ForwardHyperConnectionCallCounts`**（不是原计划的 `hyper_connection_layer_test.cpp::CountMixCombineCalls`）。落点改到模型级的原因：要断言的 `2L+1` 里有 1 次来自模型尾部 `mixer_`、其余分散在 2L 个层内实例上，层级单测看不到整次 forward 的口径，必须跑真模型。做法是 fake-weight 虚拟模型（无 PLE/QSA/MTP）跑 prefill+decode 两次 `RunMode::kMain` forward，`ResetGlobalCallCounts()` → forward → `GetGlobalCallCounts()` 断言 `mix == 2*(2L+1)`、`combine == 2*2L`（L=4 → 18/16）且 fused 子计数等于总数 — `check_type: unit`
- **T09 Vision 权重加载兼容**：`qwen4_exp_weight_loader_test.cpp::Qwen4ExpLoaderCpuBase.T09_*`（`bin/qwen4_exp_weight_loader_test`）— 纯 CPU 命名分派单测。21 种真实 vision 命名模式全部命中 `IsVisionWeight` 且被 `FilterWeightNames` 删除、真实 language 名全部保留；另锁 `hyper_connection` / `ple` / `self_attn.indexer` / `mtp.fc_embedding|fc_hidden` 四类分派谓词的正反例（含 `mtp.fc.weight` 不命中的全等边界）。原计划的 `qwen4_exp_test.cpp::TestVisionWeightsSkipped`（加载含 visual 的全量权重并断言不报错）落点改为 CPU 命名分派单测——vision 的判定与删除全是 host 侧字符串逻辑，不需要 device/checkpoint — `check_type: unit`

**本阶段补充**：

- **T10 GDN kernel 复用/新增判定**（§K K1）：`qwen4_exp_gdn_attention_layer_test.cpp::CompareVsSglangGDN` — 相同权重（HF layer=0 linear_attn 权重）+ 相同 fp32 输入，比对 kda（若可复用）or 新 kernel 输出 vs sglang `gdn_with_output`，atol=1e-3 — `check_type: unit`
- **T11 QSA indexer 复用/新增判定**（§K K2）：`qsa_indexer_layer_test.cpp::CompareVsSglangDSA` — 同上，对比 flash_sparse_mla_indexer_layer 输出与 sglang `dsa_indexer.py` 输出 — `check_type: unit`
- **T12 权重名映射（PLE shard 拼接）**：`qwen4_exp_config_parser_test.cpp::Qwen4ExpPleShardParseTest` — 纯 CPU 解析 `<prefix>.ngram_embedding.shard_<N>.weight`（prefix=`...ple.ple_embedding`，合并目标 `<prefix>.ngram_embedding.weight`；2026-09-08 勘误后以 checkpoint 实测命名为准）— `check_type: unit`

### F. 灰度回滚

（新目录 `csrc/models/qwen4_exp/` + factory 三处 case 分支为独立新增，若 `ARCH_QWEN4_EXP` 未被 config.json 匹配则完全不启用，其他模型 forward 路径无变化。紧急回滚 = 从 `model_arch.cpp` + 两个 factory + `csrc/models/CMakeLists.txt` 摘掉引用即可，无兼容负担。真实无灰度需求。）

### G. 风险待办

- **G1（新，Phase A 前置；2026-09-08 勘误更新）**：weight_map JSON 只支持简单正则替换，**PLE shard 拼接（128 shard `...ple.ple_embedding.ngram_embedding.shard_N.weight` → `ngram_embedding.weight` 单表）无法在 weight_map 里表达**——已落地 `qwen4_exp_weight_loader.cpp::MergePleShards()`（regex 分组 → 排序 → MoveToDevice → AutoMergeWeight dim=0）。**遗留**：当前实现每 rank 先物化整表（~51GB fp8）再交基类切分，TP>1 不可行；Phase C 落地 PLE embedding 时必须改为 host 侧按本 rank vocab 范围行切片后再上卡（对齐 sglang `copy_ple_rows_to_tp_embedding` 的行交集语义）。
- **G2（新，命名冲突）**：澄清 §D 中出现的"`csrc/models/common_moe/moe_config.h` + `PrepareQwen4ExpAttributes()`"**是臆造**——Ksana 无此文件与约定。实际使用 `Parse<Model>Attributes()` 写在 `<model>_config.cpp`。已在本 plan §B 修正；`ai-go` 阶段落地时以本 plan §B 为准，勿回落到澄清 §D 的错误路径。
- **G3（新，kda kernel 权重名不兼容）**：`kimi_linear` 用 `q_conv1d/k_conv1d/v_conv1d` 三分开权重，Qwen4-Exp 用单一 `conv1d`（fused QKV）。若复用 `kda_attention_layer`，必须在 weight_loader 中把 `conv1d` 拆成 kda 期望的 `qkv_conv1d.weight` 命名（或反之）。方案：Phase A 骨架先保留原名不动，T10 diff 后决定拆分方向。
- **G4（新，DeepSeekV3Config 依赖膨胀）**：`Qwen4ExpConfig` 继承 `DeepSeekV3Config` 会自动拿到 mla_config / dsa_config 等 Qwen4-Exp 不用的字段——ai-go 阶段解析时需明确"这些字段留空，qwen4_exp 不消费"，避免 downstream 误读 mla_config 走 MLA 路径。若污染严重可退回继承 `BaseModelConfig` + 手动复制需要的字段。
- **G5（承 §J R1）**：sglang PR #36497 分支仍在演进（本地 commit `9b2aee2283 @ 2026-09-05`），本次对拍锁定该 commit；ai-go 或 ai-verify 阶段若 sglang 侧变更了 GDN/QSA/hyper_connection 关键 kernel 语义，必须先在会话中 flag 出来再决定是否 rebase。
- **G6（承 §J R7）**：Vision 权重加载兼容路径必须验证——HF `model.visual.*` 若未在 weight_map 中被显式 skip 或分类，可能被 tensor name matcher 误当作 language 权重加载失败。Phase A 骨架里必须先补一条 "prefix `model.visual.` → skip" 规则。

### H. TODO 清单与完成情况（2026-09-14 收口）

本节是 §B 落点清单 / §E 测试点 / §G 风险待办的**逐条对账**。状态口径：✅ 完成（有证据）、⚠️ 部分完成（实现了但缺指定形态的验证）、⬜ 未做、❌ 按指示不做。证据一律指向 `3-verify-report.md`（下称 VR）。

#### H.1 §B 落点清单

| # | §B 计划落点 | 实际落点 | 状态 |
|---|---|---|---|
| A1 | `model_arch.{h,cpp}` 加 `ARCH_QWEN4_EXP` + 双向映射 | 同 | ✅ |
| A2 | `qwen4_exp_config.{h,cpp}`，**继承 `DeepSeekV3Config`** | **继承 `Qwen3_5MoeConfig`**（见 §H.4 偏差 1） | ✅（改口径） |
| A3 | `qwen4_exp_config_parser.{h,cpp}` | 同 | ✅ |
| A4 | `qwen4_exp_weight_loader.{h,cpp}`（计划为骨架版） | 同，已实装全量（含 PLE 合并 / kv head 复制 / FP8 白名单 / vision skip） | ✅ |
| A5 | 两个 factory 加 case 分支 | 同 | ✅ |
| A6 | 新增 `qwen4_exp/CMakeLists.txt` + `add_subdirectory` | **未建子 CMakeLists**；改用 `csrc/models/CMakeLists.txt:23` 的 `qwen4_exp/*.cpp` glob | ✅（改口径） |
| A7 | `python/weight_map/qwen4_exp_weight_map.json` | 同 | ✅ |
| A8 | `qwen4_exp_config_parser_test.cpp` | 同，13 case（8 config + 5 PLE shard 解析） | ✅ VR §B |
| B1 | `hyper_connection_layer.{h,cpp}` | `csrc/layers/hyper_connection_layer.h` + `csrc/layers/nvidia/hyper_connection_layer.cpp` | ✅ |
| B2 | `ple_layer.{h,cpp}` | `csrc/layers/ple_layer.h` + `csrc/layers/nvidia/ple_layer.cpp` | ✅ |
| B3 | `qsa_indexer_layer.{h,cpp}`（待 §K 决策） | **未做成 layer**：实装为 `csrc/modules/attention/qsa_attention.{h,cpp}` + `csrc/kernels/nvidia/qsa_kernel_wrapper.{h,cpp}` + triton AOT 生成链 | ✅（改口径，见 §H.4 偏差 2） |
| B4 | `qwen4_exp_gdn_attention_layer.{h,cpp}`（待 §K 决策） | `csrc/layers/gated_deltanet_layer.h` + `csrc/layers/nvidia/gated_deltanet_layer.cpp`（未复用 kda） | ✅（改口径） |
| B5 | 移植算子落 `.../sglang/qwen4_exp/` | 落 `.../sglang/main/qwen4_exp_{hc_combine,ple,ple_triton,qsa,qsa_triton}/` | ✅（改口径） |
| B6 | `hyper_connection_layer_test.cpp` | 同，4 case；2026-09-14 修掉 3 个测试自身缺陷后可真正执行，4/4 pass | ✅ 见 H.5-7 |
| B7 | `ple_layer_test.cpp` | **2026-09-17 建**（`csrc/layers/nvidia/ple_layer_test.cpp`，CPU-only，随 `csrc/layers/CMakeLists.txt:73` 的 GLOB 编进 `bin/moe_layers_test`）。**内容与原计划的"kernel 级 diff vs sglang（相同权重相同输入 allclose）"不同**：本文件做的是 **PLE 几何契约**（config 派生值 vs kernel  baked `kPle*` 常量逐项 fail-loud），5 case；PLE 的数值比对仍由整链对拍承担（VR §C.2 PLE 全链 + §C.4 layer 1） | ✅（改口径，见 §H.5-6） |
| B8 | `qsa_indexer_layer_test.cpp` | **未建**；等价物 `qsa_triton_test`(7) + `qsa_indexer_test`(2) + `qsa_aux_kernels_test`(13) | ✅（改口径） |
| C1 | `qwen4_exp_model.{h,cpp}` | 同 | ✅ |
| C2 | `qwen4_exp_mtp_draft_model.{h,cpp}` | 仅 `.h`（102 行，实装内联）；另有 `qwen4_exp_mtp_layer.{h,cpp}` | ⚠️ 见 H.5-2 |
| C3 | `qwen4_exp_test.cpp`（T02/T03/T06） | **文件已建，但用途改为 T08 计数断言**（`ForwardHyperConnectionCallCounts`，2026-09-16）；T02/T03/T06 本身仍走运行时 dump（`QWEN4_REF_DUMP`）+ 外部 python 对拍脚本（`check_chain8.py` / `check_full_model.py` / `check_decode.py`），插桩已在提交前移除。**2026-09-17**：T07 也未落进本文件——T07 与 T08 的用例必须分属两个二进制（同进程第二个全模型 env 必崩，见 H.5-7），故新增 `qwen4_exp_dispatch_test.cpp`（T07），公共 fixture 抽到 `qwen4_exp_test_helper.h` | T08 ✅ / T07 ✅ / 对拍 ⚠️ 见 H.5-1 |

#### H.2 §E 测试点 T01–T12

| # | 测试点 | 状态 | 证据 / 说明 |
|---|---|---|---|
| T01 | TP=1 前 N=8 层裁剪版权重加载完整 | ✅ | VR §C.4：裁切模型 24895 张量 / 138 PLE key 全量加载，GPU0 峰值 85,833 MiB，无缺 tensor |
| T02 | TP=1 前 N=8 层逐层对拍 | ✅ | VR §C.4：`CHAIN OK`，L0–L8 worst 0.01206（阈值 0.35） |
| T03 | MTP 1 层单独对拍 | ❌ | MTP 按指示不启用（`enable_mtp_module: false`），code path 已接线但从未跑过 |
| T04 | FP8 白名单 dtype 隔离 | ⚠️ | **2026-09-17 复查后维持 ⚠️，并明确理由：本项没有可固化的代码载体**。已以脚本核对完成（174.51 B FP8_E4M3 + 5.49 B BF16 + 35 I64 = 180.008 B，与 index `total_size` 逐字节一致）。复查结论：KsanaLLM 侧**不存在**任何"按权重名判定是否 FP8"的生产谓词——`is_fp8_blockwise` 是单一全局开关（`configure/model_structures.h:139`，由 `quant_config_parser.cpp:41` 置位，被 `weight_method/fp8_e4m3_method.h` 消费），每个 tensor 的 dtype 直接来自 checkpoint 自身；上游的 `modules_to_not_convert` 名字在 `csrc/` 里**一次都没出现**（`grep -rn modules_to_not_convert csrc/` 无命中）。因此单测只有两种形态且都无意义：① 载入真 180 GB checkpoint 后遍历 `device_weights` 比对 dtype —— 那是 sandbox 级、且已被 T01/T05 的全量加载（"无缺 tensor"）实质覆盖；② 在测试里手写一张"应为 BF16 的名字表"再断言——那是在断言测试自己写的常量，不构成对生产代码的约束（同义反复）。原计划的落点 `qwen4_exp_test.cpp::VerifyDtypePolicyAfterLoad` 即属形态②，故**不写**，以免造出一个永久绿的空洞断言。真要做成可回归，需要先在 loader 里引入 per-name dtype 策略接口（当前设计无此物），属改设计而非补测试 |
| T05 | TP=8 完整权重加载 | ✅ | VR §C.3：8 卡各 29,413 MiB，180,007,507,860 参数，无 OOM |
| T06 | TP=8 前 N=8 层逐层对拍 | ✅ | VR §C.3：`CHAIN OK`，worst 0.01206，8 rank spread 0.00000 |
| T07 | layer_types 循环 & PLE 触发位置 | ✅ | **2026-09-17 收口**：`csrc/models/qwen4_exp/qwen4_exp_dispatch_test.cpp::LayerDispatchAndPleTriggerPosition`（`bin/qwen4_exp_dispatch_test`）。虚拟 config 的 `layer_types = [linear_attention × 3, full_attention]` + `ple_layer_ids: [2]`，fake-weight 真模型跑 prefill+decode 两次 `kMain` forward（4 层 → 8 条记录），逐条断言 `layer_idx` 序列 `0,1,2,3,0,1,2,3`、`is_full_attn == (layer == 3)`、`is_ple_layer/ple_ran == (layer == 1)`。`[ OK ]`（~6.6–7.8 s，多次运行）/ `[ PASSED ] 1 test.`，EXIT=0。**断言非空洞**（两次变异，均在最终二进制上复跑）：① `qwen4_exp_model.cpp:545` 的 `is_ple` 查找改为常量 `false` → `dispatch_test.cpp:99/100`（`is_ple_layer`/`ple_ran`）精确失败 4 次（2 条 PLE 记录 × 2 断言）；② `BuildPleContext` 的行布局守卫 `rows != ptok + nd` 改成 `rows != ptok + nd + 1` → `:100`（`ple_ran`）与 `:105`（`ple_skipped_invalid`）失败，证明原先**静默跳过**的路径现已可观测。两处均从 `/tmp/q4m.bak` 回滚后复现全绿。注：§B 写 "PLE 只在 layer_ids=[2]"，与实测 checkpoint key `layers.1.ple.*` 同指一层（1-based vs 0-based 口径差）；测试用 1-based `ple_layer_ids: [2]` 复现该口径 |
| T08 | hyper_connection 4 通道调用计数（`hc_mix==192 && hc_combine==192`） | ✅ | **2026-09-16 收口**：断言落在 `csrc/models/qwen4_exp/qwen4_exp_test.cpp::ForwardHyperConnectionCallCounts`（`bin/qwen4_exp_test`）。fake-weight 虚拟模型（4 层：3 层 GDN + 1 层 FA，无 PLE/QSA/MTP）跑 prefill+decode 两次 `kMain` forward，断 `mix == 2*(2L+1) == 18`、`combine == 2*2L == 16`，且 `fused_mix_calls == mix_calls` / `fused_combine_calls == combine_calls`（证明 4 条 fused 快路真被走到，hc_mix cubin 经模型解析成功）。`[ OK ]`（~7 s，两次独立运行 6.6 / 7.3 s） / `[ PASSED ] 1 test.`，EXIT=0。原计划的 `hyper_connection_layer_test.cpp::CountMixCombineCalls` 落点已废弃（层级单测看不到尾部 mixer，口径必须整次 forward，见 §E T08 与 H.5-8）。注：原文计数值 `192/192` 经核查为误（应为 mix `2L+1` / combine `2L` @L 层，48 层即 97/96） |
| T09 | Vision 权重加载兼容 | ✅ | **2026-09-16 收口**：`csrc/models/qwen4_exp/qwen4_exp_weight_loader_test.cpp`（`bin/qwen4_exp_weight_loader_test`，纯 CPU，不需要 GPU/checkpoint）。12 case，`[ PASSED ] 12 tests.` / 9 ms / EXIT=0。断言贴真实命名：21 种 vision 模式与 language 侧正反例全部取自 `model.safetensors.index.json`（152089 key / 333 vision key）。变异测试确认断言有效：删掉 `IsVisionWeight` 的 `.visual.` 防御子句、把 `IsPleWeight` 的 `.ple.` 放宽成 `ple`，各有 1 个 case 精确失败。附带事实：本 checkpoint 的 333 个 vision key **全部**是 `model.visual.` 前缀，基类 `qwen3_5_moe_weight_loader.cpp:34-37` 的前缀规则已能全覆盖，覆写里的 `.visual.` 子句属防御性（已用独立 case 钉住，避免被当作死代码删掉） |
| T10 | GDN kernel 复用/新增判定 | ✅ | 结论：**不复用 kda**，新写 `gated_deltanet_layer`（单一 fused `conv1d` 命名直接支持）；`gated_deltanet_layers_test` 1 case；VR §C.2 已逐层 stage 对拍 GDN 全链 |
| T11 | QSA indexer 复用/新增判定 | ✅ | 结论：**新写**（不 shim `dsa_indexer.py`）；`qsa_triton_test` 7/7 golden 对拍（mqa_prefill / mqa_mask / mqa_decode / expand / fa2 / sgqa_prefill / sqgac_prefill） |
| T12 | PLE shard 解析 | ✅ | `Qwen4ExpPleShardParseTest` 5 case，含 `RejectsMergedName` / `RejectsIndexerLikeShard` 负例 |

汇总：✅ 10 项（T01/T02/T05/T06/T07/T08/T09/T10/T11/T12）、⚠️ 1 项（T04，经复查确认无代码载体，非"没来得及做"）、❌ 1 项（T03，MTP 路径从未跑过）。

#### H.3 §G 风险待办结案

| # | 风险 | 结案 |
|---|---|---|
| G1 | PLE 128 shard 拼接无法在 weight_map 表达；原实现每 rank 先物化整表再切分，TP>1 不可行 | **✅ 结案**。`MergePleShards` 改为按 rank 行区间切片；本轮又发现 `MoveToDevice + AutoMergeWeight` 的 Concat 峰值 = 2× 表（TP=1 单卡 51.27 GB 必然 OOM），改为整块分配 + 逐 shard H2D 拷进行区间，峰值降到 85,833 MiB。VR §C.4 bug 4 |
| G2 | 澄清 §D 的 `common_moe/moe_config.h` + `PrepareQwen4ExpAttributes()` 是臆造 | **✅ 结案**。§B 已按真实约定（`Parse<Model>Attributes()` 写在 `<model>_config.cpp`）修正，落地遵循 §B |
| G3 | kda 用 `q_conv1d/k_conv1d/v_conv1d` 三分开，Qwen4-Exp 用单一 `conv1d` | **✅ 结案**。T10 判定不复用，新写 `gated_deltanet_layer`，直接吃 fused `conv1d` 命名 |
| G4 | 继承 `DeepSeekV3Config` 会带进 mla_config / dsa_config 等无用字段 | **✅ 结案**。改用继承 `Qwen3_5MoeConfig`，从根上避开污染（§H.4 偏差 1） |
| G5 | sglang PR #36497 分支仍在演进 | **✅ 结案**。对拍锁定该分支 commit；参考实现 `generated/qwen4_exp_ref/qwen4_exp_ref.py` 由该 commit 数学推导而来 |
| G6 | Vision 权重 `model.visual.*` 可能被误当 language 权重 | **✅ 结案**。weight loader 按前缀显式跳过，TP=8 全量加载通过 |

#### H.4 与 §B 设计不一致的落点（偏差记录，均已验收通过）

1. **config 基类改为 `Qwen3_5MoeConfig`**（计划 `DeepSeekV3Config`）。Qwen4-Exp 的语言主链与 Qwen3.5-MoE 同源（GDN + MoE + FP8），继承它比继承 DSV3 拿到的东西更贴，且天然不带 mla/dsa。副作用：FP8 blockwise 加载白名单要靠 `Qwen3_5Moe` 那条路而非 DSV3。
2. **QSA 未做成 `qsa_indexer_layer`**，而是 `modules/attention/qsa_attention` + `kernels/nvidia/qsa_kernel_wrapper` + triton AOT 生成链。原因是 QSA 需要同时持有 KV cache 池、block table、跨层共享 meta（`Qwen3_5SharedAttentionMeta`）与 expand/topk/sparse-gqa 多段 kernel，做成独立 layer 反而要往外暴露一堆上下文，接在 attention module 上更自然。
3. **GDN 未复用 kda**（见 G3）。
4. **模型目录不建子 CMakeLists**，改用 glob。
5. **移植算子目录**从 `.../sglang/qwen4_exp/` 变为 `.../sglang/main/qwen4_exp_*/`（与既有 `deepseek_v32` / `kimi_k3` 等并排，保持 `main/` 一个上游快照根）。
6. **T02/T06 未落成 `qwen4_exp_test.cpp`**，改用运行时 dump + 外部 python 对拍。原因：对拍需要 sglang 侧参考链（`generated/qwen4_exp_ref`），跨容器 + 大文件，放进 Ksana CI 收益低（§Env 也已预判"需人工触发、人工判定 allclose"）。代价是这套对拍**不可回归**——见 H.5-1。

#### H.5 未完成 / 遗留

1. **B3 模型级 golden 数值对拍未固化为可回归测试**（2026-09-17 复核后补全清单与结论，**固化形态仍待定，未擅自入库**）。现状是一次性脚本 + 一次性 dump，全部在临时目录：
   - **脚本**（`/root/.claude/jobs/81fb04aa/tmp/`，无 docstring/参数化，路径写死）：`check_chain8.py`（TP 逐层：把 server 的 `l{0..N}_hcin` dump 与 torch 参考链逐层比对 + 跨 rank 一致性，阈值 `d < 0.35` 硬编码在 `:154`）、`check_full_model.py`（纯 torch 全链 top-1）、`check_decode.py`（decode 定层比对）、`check_kvrepl.py`（TP=8 KV 头复制 bitwise vs checkpoint）、以及 `compare_chain.py` / `check_qsa3.py` / `check_all_layers.py` 等中途脚本。
   - **参考链**：`/data1/xingjinglu/rdma_build/generated/qwen4_exp_ref/`（`qwen4_exp_ref.py` + 21 个 `ref_l{0,1,2}_{attn,mid,mix,moe,out,proj}.pt` + `ref_layer{0,1,2}.pt`，**仅 3.4 MB**）。注意它在 **build 树**里、不在源码树，脚本里写的是绝对路径。但 `qwen4_exp_ref.py` 用 `SafeReader(MODEL_DIR)` 读**真权重**重建 torch 链，所以参考链**运行期仍需 180 GB checkpoint**。
   - **server 侧 dump**：`ref_dump_A`(1.5 GB) / `ref_dump_B`(707 MB) / `dump_tp8`(742 MB) / `dump_tp1*` 等，合计数 GB，同在临时目录。
   - **dump 钩子已从 `csrc/` 全部移除**（`grep -rn "QWEN4_REF_DUMP\|ref_dump" csrc/` 零命中），重跑必须先把它加回去。
   - **结论（本轮新增）**：计划里选项①"做成 `bin/` 下的 gtest + 小体积参考 dump 入库"**无法兑现它承诺的"可回归"**——对拍目标由真 180 GB checkpoint 的前向产生，fake-weight gtest 只能自比（T07/T08 已覆盖这类自洽断言），而真权重跑不进 CI；且 gtest 也读不了 `.pt`（torch 格式）。所以①实际只能退化成与②同级的**人工**流程，差别仅在于参考张量是否入库。因此本项**不再"未做"，而是"已分析：可回归形态不存在"**；若仍要留证据，可选 ②（脚本 + 3.4 MB 参考张量入库 + README 记录重跑步骤与钩子位置）——**是否入库请用户定**，本轮不擅自加二进制到仓库。
   - **对拍方法学更正（2026-09-17，用户给出，本条以此为准）**：正确性对拍的**参照物是 sglang**，不是纯 torch 链。做法是：**加载模型的前面几层**（前 N 层），用**同一个固定文本输入**分别喂给 sglang 与 KsanaLLM，逐层比对两者输出。上面 182-187 条记的"torch 参考链 `qwen4_exp_ref.py` / `ref_l*.pt`"是**本轮之前**实际用过的对拍物料（`SafeReader(MODEL_DIR)` 读真权重重建 torch 链），**不是**验收口径里"与 sglang 对拍"的那个 sglang 侧。sglang 侧参考在本机/PR#36497 工作树上（见 memory `reference_sglang_qwen3_next.md`），跨容器、需同时载模型前几层，故同样跑不进 CI。**"固定文本输入"这一点是新增的收敛条件**：两侧输入逐 token 相同，才能把差异归因到实现而非采样/输入构造；此前脚本用的是什么输入、是否两端逐 token 相同，**本轮未复核**，重跑时必须显式固定并在报告里写明。VR §C.2/§C.3/§C.4 的 `CHAIN OK`（worst 0.01206）是**上一轮**在"torch 参考链"口径下取得的结论；**sglang 口径逐层对拍已于 2026-09-17 完成**（harness 在 `tools/qwen4_exp_sglang_parity/`，固定输入 `[760, 6511, 314, 9338, 369]`，8 层截断 checkpoint TP=1）：首轮 commit `b201c1350` 通过 41/41 checkpoints，随后扩到 **73/73 checkpoints 通过**（rel≤0.05 or abs≤0.02 and cos≥0.999），端到端 top-1/top-5 与 sglang 完全匹配；两个 `mlp.experts`（layers 5 和 7）因 bf16 router top-k 边界平局需 router-tie 豁免规则，两引擎均正确。扩容分三批：embed_tokens/PLE/shared_expert/router（41→55），再加 5 个 attention 内部 checkpoint（55→73，见 VR §B）。**VR 里对拍结论口径已升级为 sglang**，不再有折扣。**算子对序列、覆盖集为何取 N=8（文档推荐 4）、每算子跨层最差值、以及 §4.1-4.5 测试清单逐条 done/partial/not-run，见 `tools/qwen4_exp_sglang_parity/PARITY_PLAN.md`**（2026-09-17 新增，对应 verification.md §3.4-3.5）。
2. **T03 MTP 层对拍未做**。MTP 的 code path 已接线（`qwen4_exp_model.cpp:548` 构造 `Qwen4ExpMtpDraftModel`，MTP 层走 dense fused MHA，`mtp.fc_embedding/fc_hidden` 有 postprocess），但所有验收运行都是 `enable_mtp_module: false`，**该路径一次都没跑过**。按指示本轮不做，但需要明确记着：这是"写了没验"的代码，不是"验证通过"的代码。
3. **T04 未固化为单测**（理由见 H.2：复查确认本项在 KsanaLLM 侧没有可固化的代码载体，不是"没来得及做"）。T08 于 2026-09-16 收口（`qwen4_exp_test.cpp::ForwardHyperConnectionCallCounts`）、T09 同日收口（`qwen4_exp_weight_loader_test.cpp`）、**T07 于 2026-09-17 收口（`qwen4_exp_dispatch_test.cpp::LayerDispatchAndPleTriggerPosition`）**，均移出本项。
4. **`kimi_k3_model.cpp:173` 同源隐患已于 2026-09-17 修复**（原记"未修"，本轮收尾）：`tp_comm_->AllReduce(moe_buffer_tensors, latent_buffer, ...)` 与 VR §C.3 bug 2 同源，改为 `/*use_custom_allreduce*/ false`（与 `qwen4_exp_model.cpp:227` 同一处置），落点 `kimi_k3_model.cpp:171-181`。**静态结论已闭环**（详见 VR §B"kimi_k3_model.cpp:173"条）：custom all-reduce 只注册 `shared_buffer[0]` 一个地址（`forwarding_context.cpp:360-366` 传 `&reduce_buffer_tensors[0]` → `CustomAllReduceSumLayer::Init` 记 `input_handles_[rank_]` → `custom_all_reduce.cu:288` 的 `buffers_[ptrs[rank_]] = d_data`），`AllReduce` 查 `buffers_.find(input)` 未命中即抛（`custom_all_reduce.cu:320`）；`moe_buffer_` 是 `CommonModel::GetBufferManager()->CreateBufferTensor` 出来的模型私有 scratch（`kimi_k3_model.cpp:232`），必然未注册。**原记录的"TP≥8 才触发"不准确**：Kimi-K3 是 MLA 模型（`mla` 已设、`dsv4_attn` 未设），而 `ModelCommunicator` 只在 `(tp_size_==2||tp_size_==4) && (use_dsv4_attn||!use_mla)` 下才建 TRT reduce 层（`base/model_communicator.cpp:44-64`）——即 TP=2 时 TRT 层同样不建，dispatch 直接落到 custom 路径。故该隐患在 **TP=2 就成立**，且只有这一处（同文件 :105 / :194 走的是 `reduce_buffer_tensors`）。**端到端复现未达成**，卡在两处与本次改动无关的既有限制，见 H.5-9。
5. **hc-mix 确定化：已实测量化，决定不改（2026-09-17；原记"收益待评估"）**。新增 `tools/hc_mix_determinism_probe.py`（report-only，`--strict` 才非零退出，**未接 CI**）量化了两层事实：
   - **累加器确实不确定**：`_hc_mix_persistent_kernel` phase A 的 `tl.atomic_add` 使 `t_raw` 在每个 rows 上都 run 间不同（50 次启动 49/49 有差异；spread 9.155e-05~1.221e-04，而 `|t_raw|max≈347`，即数个 fp32 ulp）。**这部分原记录正确。**
   - **可见输出只在 rows≥8 才受影响**：kernel 的 bf16 输出在 rows=1/4 各 49/49 次启动逐位相同（rows=1 累计 99 次启动 0 差异），rows=8 出现 1/49（且是 |out|~1e-34 的近零元素，数值上无关），rows=16 出现 32/49 且差异达**整 1 个 bf16 ulp**（7.812e-03，输出量级 O(1)）。**这部分原记录缺失，且推翻原记录的因果链。**
   - **因果链更正**：原记"hc-mix 的 1-ulp 噪声经 L37 近贴边 router 翻专家 → greedy 输出 run 间不唯一"在**本任务实际使用的形状上不成立**：bs≤4 的 decode 走 rows≤4（`fused_path_ok_ && rows <= 16`，`hyper_connection_layer.cpp:139`），而 rows≤4 时融合输出逐位相同——输出逐位相同的 kernel 不可能扰动 router；prefill（rows>16）根本不走融合路，走 `hc_mix_unfused.cu` 的三个 kernel（`ple_hc_silu_scale` / `ple_hc_sigmoid_reshape_mean` / `ple_hc_combine_broadcast`），它们无 atomic、按固定循环序归约（**代码阅读结论，未实测**）。历史那次 run 间不唯一的**新归因未在本轮重建**（原对拍依赖的临时插桩已清除，重做需整轮端到端复跑）。原记录描述的机制在 **rows≥8 的 decode**（如 bs≥8）上是真实存在的，历史观测是否落在该形状无记录。
   - **为什么不改**：确定性 split-K 必须落 partial + 定序归约，代价可算——(a) partial 缓冲 `k_chunks(40)×ROWS_PAD(16)×LOWRANK(320)×4B = 800 KB`，每次调用多 1.6 MB 读写，叠加 phase A 现有 ~6.9 MB 读取 ≈ **+10%**，而这个 kernel 的存在意义正是压 bs=1 decode 的延迟（每次 forward 调 97 次）；(b) 减少 k 分片（如 8×1280）可把 partial 压到 160 KB、代价 ~+5%，但要重调 BLOCK_K 并做性能验证；(c) 每轮 k 段一 barrier 可零缓冲实现确定性，但每轮只有 n_blocks=10 个 CTA 有活。另有两条更硬的理由：改动**偏离上游**（该文件头明确记"kernel logic unchanged from sglang PR#36497"）；以及 cubin 是**按名字**加载的，.py 改动要靠构建期生成链重跑才生效（`qwen4_exp_hc_mix/CMakeLists.txt` 以三个 .py 的 MD5 门控 `ksana_enqueue_triton_gen`，`DISABLE_GENERATE_TRITON_KERNEL` 下会跳过——此时旧 cubin 被静默沿用、无任何报错）；最关键的是 **TP=1/TP=8 的逐层 golden 对拍结论是在当前 cubin 上取得的，改 kernel 会使既有验收证据失效**，而重跑验收成本高（TP=1 还需裁切模型）。综合：本项标为"非 bug / 可选优化"，其原动机已被实测削弱，不改，只记录量化结论与设计代价。
6. **`ple_layer_test.cpp` 已于 2026-09-17 建成并收口**（原记"未建"，本轮收尾）。落点 `csrc/layers/nvidia/ple_layer_test.cpp`（与 `hyper_connection_layer_test.cpp` 同目录，靠 `csrc/layers/CMakeLists.txt:73` 的 `file(GLOB_RECURSE .../nvidia/*test.cpp)` 自动编进 `bin/moe_layers_test`，**无需改 CMake**）。**纯 CPU**，不加载权重、不建 device，fixture 只建 `Environment` + `GlobalContext`（与 T09 的 `Qwen3_5LoaderCpuBase` 同构）。
   - **它是什么**：**PLE 几何契约测试**——断言 `PleLayer::Init` 会把 config 派生出的几何逐项与 kernel baked 常量比对并 fail-loud（即 H.5-8 的最小修法的守卫）。5 个 case：① 本 checkpoint 的生产几何通过校验（非"一律拒绝"）；② 7 条可独立触发的几何不匹配逐条被拒且报错消息里同时出现**配置侧字段名**与**kernel 常量名**；③ 参数个数不是 9 时被拒；④ `kPleEmbedCols`/`kPleConvChannels`/`kPleConvStateLen`/`ngram_heads` 这几个**派生**常量的自洽性；⑤ 直接读真 checkpoint 的 `/data1/models/Qwen3.8-Flash-Next-FP8/config.json`（`text_config`）解析出的几何 == baked 常量，并用该 config 跑一次 `Init`（文件缺失则 `GTEST_SKIP`，本机存在故实际执行）。
   - **它不是什么（口径更正，务必区分）**：**不是**计划 §B 写的"kernel 级 diff vs sglang（相同权重相同输入 allclose）"，不做任何数值比对。PLE 的**数值**正确性仍只由整链对拍覆盖（VR §C.2 PLE 全链 + §C.4 layer 1），本文件只回答"几何漂移会不会静默算错"。
   - **断言非空洞**：②的每一条都要求报错消息里出现 `kPle*` 常量名，而该字符串只可能由 `CheckKernelGeometry()` 的 `expect` lambda 的失败分支产生（`Init` 的其他失败路径——参数个数、`any_cast`——都不会带这个 token）⇒ 该 case 通过即等价于"这一项校验真的触发了"，不是空过。第 ⑤ 条则把常量与真 checkpoint 钉在一起。
   - **覆盖边界（有意留白）**：`ForwardProjectionT` 里的 `conv_state` 形状守卫需要真实张量（GPU + PLE 全链），CPU 测不到，靠 T07 的 PLE 路径隐式覆盖。
   - **实测证据**：`cmake .` 重跑后 `make -j8 moe_layers_test` 全绿；`bin/moe_layers_test --gtest_filter='PleLayerGeometryTest.*'` → `[ PASSED ] 5 tests.`（4 ms，EXIT=0）；`bin/moe_layers_test` **全量 50/50**（新增前 45/45，无回归）；T07 `[ PASSED ] 1 test.`（48.9 s）、T08 `[ PASSED ] 1 test.`（7.2 s / EXIT=0）——即 6→9 参数契约变更与新增 fail-loud 校验都未打破 PLE 启用态（T07 虚拟 config 带 `ple_layer_ids: [2]`）。
   - `qwen4_exp_weight_loader_test.cpp` 已于 2026-09-16 建立并收口 T09，移出本项。
   - 附带发现（记录事实，非本次改动引入）：`FilterWeightNames` 收到的名字仍带 `model.language_model.` 前缀，而 `GetLayerIdxFromName`（`model_loader_utils.cpp:239`）是 `regex_match` 全匹配、匹配不了这种中缀形态 → `layer_idx = -1` → **层区间裁剪不生效**。前缀剥离在 `model_weight_loader.cpp:79`，明确在 `FilterWeightNames`（同文件 :63）之后。后果面：PP>1 时（`inference_engine.cpp:138` 才设真实子区间）前缀形态的层外权重不会被 filter 掉。这是 qwen3.5 系 loader 共有的既有行为（dense 版 `qwen3_5_weight_loader.cpp:60` 同款），且本模型验收只在 TP（PP=1 时区间 [0, num_layer-1]，裁剪本就是 no-op）下做的，故未暴露。已用 `PrefixedLayerNamesAreNotSlicedByFilterWeightNames` 把该行为钉住，将来剥离顺序若变会显式失败。
   - 另一处不对称（同样记录、未改）：MoE `FilterWeightNames` 的层区间判断没有 dense 版的 `lower >= 0 && upper >= 0` 守卫（`qwen3_5_moe_weight_loader.cpp:47-51` vs `qwen3_5_weight_loader.cpp:60`）。若 `FilterWeightNames` 在 `SetPipelineConfig` 之前被调用（lower/upper 仍为 -1），MoE 侧会把所有带层号的权重删光、dense 侧不删。当前生产路径 `inference_engine.cpp:151` 在加载前必设区间，故不可达。
7. **测试框架限制：一个二进制只能放一个"建 env + 跑真模型 forward"的用例**（2026-09-17 发现，非本次改动引入）。同一进程内第二次 `InitializeTestEnvironment` 之后再跑 forward 必踩非法访存：`EXIT=134` / core dumped，`triton_wrapper.cpp:311 ERR| CUDA Error: an illegal memory access was encountered ... cuModuleLoad failed. filename: .../_qwen4_ngram_hash_kernel.cubin`；`CUDA_LAUNCH_BLOCKING=1` 下定位到 `basic_kernel_wrapper.cpp:517@InvokeGenericActivation`。**判定依据（非猜测）**：对 T07 单独跑 `--gtest_repeat=2`，第 2 轮崩；对**完全不碰 PLE 的** T08 跑 `--gtest_repeat=2`，第 2 轮同样崩 —— 故与 PLE 改动无关，是"同进程第二次全模型 env"的既有问题。仓库既有代码其实已是这个约定（`qwen3_5_test.cpp` 5 个 TEST_F 但只有一个走 `InitializeTestEnvironment` + forward；`qwen3_5_moe_test.cpp` 只有 1 个 TEST_F）。处置：T07 独立成 `bin/qwen4_exp_dispatch_test`，与 T08 共享新抽出的 `qwen4_exp_test_helper.h`；`csrc/models/CMakeLists.txt` 对应目标处写了注释锁住这条约定。**根因未查**（不在本任务范围），后续若要往 qwen4_exp 测试里加第二个真模型用例，必须另开二进制。
8. **PLE 几何运行时校验已于 2026-09-17 补上并收口**（原记"硬编码常量、无运行时校验"，只记录不修；本轮按当时写下的最小修法落地）。下面第一段是**当时的隐患描述**（保留，作为"为什么必须校验"的依据）；修复内容与证据见本项末尾的"**已修**"块。`kernels/nvidia/ple_kernels.h:38-54` 把 kPleHeadsPerNgram=8 / kPleNgramHeads=16 / kPleNgramSize=3 / kPleEmbedDim=2560 / kPleEmbedCols=160 / kPleHiddenSize=2560 / kPleHcCount=4 / kPleConvChannels=10240 / kPleConvKernel=4 / kPleConvDilation=3 / kPleConvStateLen=9 写死成编译期常量，`ple_short_conv` 包装（`ple_kernels.cu:407-418`）直接透传，而 `PleLayer::Init` 只校验 `ngram_heads_ > 0 && embed_dim_ % ngram_heads_ == 0`。也就是说 PLE 这一路的几何**不随 config 走**：本 checkpoint（hidden=2560、hc=4、16 heads × 160 cols）恰好与常量吻合所以能跑，换一个 PLE 几何不同的 qwen4_exp checkpoint 会在**无任何报错**的情况下算出错误结果。同类的 hc 几何也不是自由的（fused Mix 快路按 (hc, hidden, lowrank) 解析编译期 AOT cubin，只随包发布了 `_hc_mix_persistent_kernel_HC_4_HS_2560_LOWRANK_320`）。**故意未加 `KLLM_CHECK`**：加校验会改动生产路径行为，而本轮待办（T04 结案、kimi all-reduce、T03、hc-mix 确定化）优先级更高，故只记录不修。真要修，最小形态是在 `PleLayer::Init` 里把 config 派生值与这些常量逐项比对后 `KLLM_CHECK_WITH_INFO`。
   - **已修（2026-09-17）**：按上面这条最小修法落地，且落成**两处**校验（配置侧 + 真实张量侧）：
     - **配置侧 —— `PleLayer::Init` 新增 `CheckKernelGeometry()`**（`csrc/layers/nvidia/ple_layer.cpp`，声明在 `csrc/layers/ple_layer.h`）。`Init` 的参数契约由 6 个扩到 **9 个**（新增 `ngram_size` / `heads_per_ngram` / `conv_kernel_size`，即原先"只有 kernels 知道"的那三个），调用方 `csrc/models/qwen4_exp/qwen4_exp_model.cpp:161-172` 从 `ple_config` 传入；`Init` 捕获后逐项比对 10 个量：`hc_count`/`hidden_size`/`ple_embed_dim`/`ngram_heads`/`ple_embed_dim÷ngram_heads`(=`kPleEmbedCols`)/`ngram_size`(=`kPleNgramSize`==`kPleConvDilation`)/`heads_per_ngram`/`ple_conv_kernel_size`/`hc×hidden`(=`kPleConvChannels`)/`(conv_kernel-1)×ngram_size`(=`kPleConvStateLen`)。任一不符即 `KLLM_CHECK_WITH_INFO` 抛出，消息里同时给**配置侧字段名、实际值、kernel 常量名、常量值**，并说明"kernels 不接几何参数，故该 config 会静默算错，换几何须重编 kernel"。后 3 个量是**派生量**（常量互推得出），它们钉的是"baked 常量之间自洽"，不能由单个 config 字段独立触发——这一点已在代码注释与测试头注释里写明，不假装它是独立通道。
     - **张量侧 —— `ForwardProjectionT` 新增 `conv_state` 形状守卫**（`ple_layer.cpp`）：`ple_short_conv` 按 baked `kPleConvStateLen` 走 state 池，而池子是**模型侧**用自己那份重复常量（`qwen4_exp_model.cpp:33` 的 `constexpr int64_t kPleStateLen = 9`，用在 `:450`/`:757`）分配的。守卫断言拿到的张量确为 `[slots, kPleConvStateLen, row_size]`，把两份常量用**真实数据**钉在一起，避免它们各自漂移。
     - **验证**：新增 `csrc/layers/nvidia/ple_layer_test.cpp`（5 case，见 H.5-6）→ `[ PASSED ] 5 tests.`；`bin/moe_layers_test` 全量 **50/50**（改动前 45/45，无回归）；`bin/qwen4_exp_dispatch_test`（T07，PLE 启用态）`[ PASSED ] 1 test.` 48.9 s；`bin/qwen4_exp_test`（T08，PLE 关闭态）`[ PASSED ] 1 test.` 7.2 s / EXIT=0。**加校验前先核对过真 checkpoint 的几何与全部常量一致**（`/data1/models/Qwen3.8-Flash-Next-FP8/config.json` 的 `text_config`：hidden 2560 / ngram_size 3 / heads_per_ngram 8 / ple_conv_kernel_size 4 / ple_embed_dim 2560 / hc_count 4），故不会误伤当前唯一在跑的 checkpoint。
     - **口径**：这修的是"**静默算错**"而不是"支持新几何"——换一个几何不同的 qwen4_exp checkpoint，现在会在 `Init` 就 loud fail 并告知要重编 kernel，这是本项能做且应做的全部。**同类第三例（AttnRes eps）仍未修**，见 H.5-9 限制 1。
7. **`hyper_connection_layer_test` 曾零覆盖，已修（4/4 pass）（2026-09-14）；T08 已于 2026-09-16 收口，见下条**：
   - 该文件无独立 CMake target，靠 `csrc/layers/CMakeLists.txt:73` 的 `file(GLOB_RECURSE layers_test_nvidia_SRCS .../nvidia/*test.cpp)` 被编进 **`bin/moe_layers_test`**
   - 修复前：`HyperConnectionLayerTest.*` 3 个 case **无条件 `SKIPPED`**（显式设 `KSANA_TRITON_KERNEL_PATH` 也照跳），`MtpShapeIsNotFusedEligible` **coredump**。三个根因均为测试自身缺陷，非模型代码缺陷：
     1. cubin canary 拼 `kernels_dir_ + "/_hc_mix_persistent_kernel_HC_4_HS_2560_LOWRANK_320.{json,cubin}"`（**根目录**），而 `TritonWrapper::ResolveKernelArtifact` 按 **job 子目录**解析（`triton_wrapper.h:43`），真实产物在 `.../triton_kernel_files/qwen4_exp_hc_mix/` → 永远 miss。改为直接调生产 resolver（try/catch 转 skip）
     2. 裸 `RuntimeConfig cfg;` 的 `max_step_token_num` 无初始化（`schedule_config_parser.h:491`），层按垃圾值 `1708733760` 分配 scratch → `cudaMalloc` OOM。已显式赋 4096（fixture 的 `LayerTest::SetUp` 同样没设，一并补上）
     3. 该裸 TEST 建了 `DeviceContext` 却从未 `InitNcclParam`，而 `NvidiaDeviceContextExtension::Destroy()` 会 `GetNCCLParam()` 等异步 NCCL 初始化（`yield()` 自旋）→ 断言早已通过、卡在析构。已按 `LayerTest::SetUp` 同法补 `GenerateNCCLUniqueID()` + `InitNcclParam`
   - 修复后：`--gtest_filter='HyperConnection*'` → `[ PASSED ] 4 tests`，EXIT=0；`bin/moe_layers_test` 全量 **45/45 pass**
   - **仍未做**：T08 要求的调用计数断言（原文 `hc_mix==192 && hc_combine==192`，该数值本身经核查有误，见 §E T08）——**2026-09-16 已补**，但落点改到模型级 `qwen4_exp_test.cpp`，不在本文件（理由见 H.5-8）
8. **T08 计数器 + 消费断言均已落地，T08 结案（2026-09-16）**：
   - `csrc/layers/hyper_connection_layer.{h,cpp}` 新增 `CallCounts{mix_calls, combine_calls, fused_mix_calls, fused_combine_calls}` + `GetCallCounts()`（实例）/ `GetGlobalCallCounts()` / `ResetGlobalCallCounts()`（进程级，relaxed atomic）。计数点在 `ForwardMix` / `ForwardCombine` 公开入口（fused 与 unfused 都记一次），`fused_*` 子计数紧贴 `InvokeHcMix` / `hc_combine` 两个 AOT kernel 发射点
   - **为什么需要全局一对**：48 层模型有 96 个 decoder 侧实例（每层 attn/mlp 各一）+ 尾部 `mixer_`（MTP 接线后另有 `mtp_mixer_`），一次主 forward 的 97 次 mix / 96 次 combine 分散在近百个实例上，任何单实例都看不到整次 forward；用法是 `ResetGlobalCallCounts() → forward → GetGlobalCallCounts()`
   - **消费方（新增，2026-09-16）**：`csrc/models/qwen4_exp/qwen4_exp_test.cpp::ForwardHyperConnectionCallCounts`，随 `csrc/models/CMakeLists.txt` 新增的 `cpp_test(qwen4_exp_test ...)` 进 CI。**落点为何不在 `hyper_connection_layer_test.cpp`**：层级测试自己 `new` 一个 layer 再 `Forward`，既拿不到模型尾部 `mixer_` 那一次 mix，也拿不到"每层 2 mix + 2 combine"的层数基数，`2L+1` 这个口径在层级根本不可观测；必须跑真模型才有意义。故改为 fake-weight 虚拟模型（照 `qwen3_5_moe_test.cpp` 的 `FakeWeight` 基座，加 hc bank 假权重）
   - **hc 几何不是自由参数**：fused Mix 快路按 (hc, hidden, lowrank) 查编译期 AOT cubin，产物集里只有 `_hc_mix_persistent_kernel_HC_4_HS_2560_LOWRANK_320`，所以虚拟 config 必须用 **hc=4 / hidden=2560 / lowrank=320**（顺带满足 `(hc*hs)%2048==0` 的 fused 准入条件）。`CreateHyperConnectionWeights` 里对 parser 出来的 hc 几何做了 `KLLM_CHECK`，config 与 cubin 几何一旦漂移立即失败，而不是拖到 `InvokeHcMix` 才报"cubin not found"
   - **断言口径**：`mix == 2*(2L+1)`、`combine == 2*2L`（L=4 → **18 / 16**；`RunForward<ModelT>` 跑 prefill + decode 两次 `kMain`，故乘 2）。附加两条 `fused_mix_calls == mix_calls` / `fused_combine_calls == combine_calls`，用子计数证明 4 条 fused 快路真被命中——这条同时把 hc_mix cubin 经**模型**（而非仅经层）的解析也覆盖了
   - **验证程度**：`[ OK ] Qwen4ExpTest.ForwardHyperConnectionCallCounts`（~7 s，两次独立运行 6.6 / 7.3 s） / `[ PASSED ] 1 test.` / EXIT=0。断言非空过——曾临时注入 `EXPECT_EQ(counts.mix_calls, 0u)` 做反证，失败信息回报 `Which is: 18`，与预测口径逐位吻合，随后回滚
   - **本测试的覆盖边界（有意留白）**：虚拟 config 不写 `indexer_n_heads`（QSA 关）、不写 `ple_layer_ids`（PLE 关）、不写 `mtp_num_hidden_layers`（MTP 关）。T08 只关心 hc 调用计数，与注意力分支无关；QSA/PLE/MTP 三支路径仍是"整链对拍隐式覆盖"，未固化为单测（T03 见 H.5-2，QSA 见 T11，PLE 见 T12）

9. **Kimi-K3 端到端在本 build 上跑不起来（2026-09-17 实测发现，两条独立限制，均与本任务改动无关）**。为复现 H.5-4 的 all-reduce 隐患，按 qwen4_exp 的 TP=2 smoke 配方新写了 Kimi-K3 版物料（`integration-smoke/kimi_k3_tp2.yaml` + `launch_kimi_k3_tp2.sh`，GPU 1/2），实测推进到：
   - **能过的部分**：config 解析（`text_config` 内层 + compressed-tensors mxfp4）、tokenizer（见下）、权重加载（`InferenceEngine load weight finished`，96 shard / 497k tensor，每层 postprocess 44 张量、耗时 2.2 s）、model instance 创建、`KimiK3SharedAttentionMeta init: layer_num_on_node=93 slot_pool_capacity=4 decode_token_num=1 state_block_size=224686080`、两个 rank 的 `forwarding_context` 与 `ModelInput` 装配。
   - **限制 1：`AttnResLayer::Init` 的 eps 断言直接拒绝本 checkpoint**。`layers/nvidia/attn_res_layer.cpp:19-21` 硬断言 `rms_norm_eps == output_rms_norm_eps == 1e-6`（值取自 `base_cfg->layernorm_eps`，见 `modules/basic/attn_res.cpp:14-16`），stderr 为 `Assertion failed: AttnResLayer requires rms_norm_eps == output_rms_norm_eps == 1e-6 (baked into cubin)`，两个 executor 双双 terminate。而 **`/data1/models` 下两个 Kimi-K3 checkpoint（`Kimi-k3-lattle-test-winmin`、`Kimi-k3-30137-v1`）的 `text_config.rms_norm_eps` 都是 1e-5**（`attn_res_block_size` 都是 12）——即该断言不是被某个坏转换撞上，而是与本机全部 Kimi-K3 权重都不相容。断言本身是**正确的 fail-loud**：`eps` 在 triton kernel 里是 `tl.constexpr`（`3rdparty/LLM_kernels/csrc/kernels/nvidia/attn_res/attn_res_kernel.py:36-37`），`generate_attn_res.py:19` 固定成 `FIXED_EPS = 1e-6`，AOT cubin 里只编了这一个值；缺口在于**没有第二个 eps 的 cubin 变体**，与 H.5-8 的 PLE 几何 / hc fused cubin 同属"编译期常量写死"这一类约束（第三例）。**但三者的兜底程度不同，不要混为一谈**：PLE 几何 2026-09-17 已补运行时校验并收口（`PleLayer::Init::CheckKernelGeometry`，见 H.5-8）；hc 几何在模型侧 `CreateHyperConnectionWeights` 已有 `KLLM_CHECK`（§H.5-8 第 8 条）；**只有本项（AttnRes eps）的缺口不在"没有校验"——它本身已是正确的 fail-loud——而在"没有第二个 eps 的 cubin 变体"**，即校验挡住了，但挡完之后无路可走。绕过方式（仅用于复现，不属修复）：把 `config.json` 的 `text_config.rms_norm_eps` 改成 1e-6 做成影子模型目录（符号链接全部权重文件，只换 config）。
   - **限制 2：过掉 eps 之后，模型构造期在 `libtorch_serving.so` 里 segfault**（无异常消息）。`InferenceEngine start load model`（15:40:21.959）之后双 rank 于 15:40:32 同时 `segfault at 0 ... in libtorch_serving.so`，`ipc_process_watchdog` 报 `Child exited`，服务退出。发生在任何 forward 之前，故**没有走到 `kimi_k3_model.cpp:173`**。根因未查（超出本任务范围）。
   - 附带：Kimi-K3 的 tokenizer 是 tiktoken 的 blobfile 格式（`tiktoken.model`），tiktoken 0.9.0 读本地文件强制要求 `blobfile` 包，而 env-3.10 没装（`ImportError: blobfile is not installed`）。未改动 conda 环境，改为按 `tiktoken.load.read_file_cached` 的规则预置缓存（`$TIKTOKEN_CACHE_DIR/<sha1(blobpath)>`），启动脚本里自带该步骤。
   - **结论**：H.5-4 的修复本身**由静态证据闭环**（注册地址唯一、查表即抛、Kimi-K3 因 MLA 在 TP=2 无 TRT 兜底、全文件仅此一处），但"实机跑出该异常"这条路径被上述两条限制挡住，**明确记为未达成**，不做"跑通了"的表述。

| 项 | 原因 |
|---|---|
| MTP 支持（T03 / MTP 对拍 / `enable_mtp_module: true` 下的验收） | 用户明确指示"先不做MTP支持" |
| Vision（VLM）forward | §A 澄清的 non_goal，仅做权重加载兼容（T09） |
| TP=2 / TP=4 验收 | 本期验收口径只要求 TP=1 与 TP=8 |

### Env 执行环境提示

- **本次改动能否在编码环境内做语法/类型级自检**：**部分能**。当前 ksana-lxj-1 容器可跑 `cmake` + `make` 编译，验证 C++ 语法/类型/链接错误；但不能跑数值 forward 对拍（需要目标模型权重 + GPU 显存 + sglang 侧参考输出）。
- **是否涉及需要容器内才能验证的行为**：**是**。数值对拍（T02/T03/T06/T10/T11）需要：(1) GPU（本机应有）；(2) sglang PR#36497 环境（在 `sglang-lxj` 容器内，需宿主机 `docker exec` 侧协调）；(3) 完整 176B 权重（`/data1/models/Qwen3.8-Flash-Next-FP8`）。**T08 例外**：hc 调用计数用 fake weight + 虚拟小 config，只需 GPU + triton kernel 目录，不需要权重与 sglang 侧，已进 CI（`bin/qwen4_exp_test`，2026-09-16）
- **建议的验证范围（增量单测目标）**：
  - Phase A：`qwen4_exp_config_parser_test`、`qwen4_exp_weight_loader_test`（tensor name 匹配 + FP8 白名单，走 unit）
  - Phase B：`hyper_connection_layer_test`、`n_gram_embedding_layer_test`、`qsa_indexer_layer_test`、`qwen4_exp_gdn_attention_layer_test`（kernel-level diff，走 unit + 需 GPU）
  - Phase C：`qwen4_exp_test`（**T08 hc 调用计数已落地并可进 CI**；前 N 层对拍 + MTP + Vision skip 仍走 manual/sandbox）
- **是否预判需要集成测试**：**是**。TP=8 完整加载 + 前 N 层对拍属集成场景。建议自动化程度：**需人工触发**（sglang 侧 dump 参考输出流程无法在 Ksana CI 里跑），**结果由人工判定 allclose** —— 因跨容器 + 大文件传输，全自动收益不高。
