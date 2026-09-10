## Summary Card【必读】
- 改动范围（implementation_scope）：change-plan §B 的 **Phase B（B1/B2/B3）**，KUNLUN 推理算子补齐。受影响模块与文件：
  - **B1** `csrc/layers/kunlun/kunlun_moe_layer.cpp`：BF16 MoE 前向按 `activation_function` 门控——用框架 `ActivationType` 枚举（`"gelu"→Gelu`、否则 `Swiglu`，对齐 NVIDIA moe_layer.cpp）而非 bool 标志。`Gelu` 是非门控激活（`IsGatedActivation` 同源判定）：FC1 输出 `I`、`XpuGatedGelu(gated_weight=nullptr)`、FC2 不变；`Swiglu` 门控保持原路径（FC1 输出 `2*I`）。ep_size==1 与 ep_size>1 两个分支对称改。W4A8 量化分支断言：仅支持门控 SwiGLU。
  - **B2** `csrc/layers/kunlun/emb_lookup_layer.cpp` + `csrc/layers/emb_lookup_layer.h` + `csrc/models/common/common_model.cpp`：LEARNED_ABSOLUTE 下用基础算子叠加学习式位置向量。位置索引取自 model_input 预备的 `flash_meta->rotary_embedding_pos`（前向无 host 循环）；`pos_emb_buffer_` 在 Init 依 `pos_weight_!=nullptr` 预分配（非 forward 惰性分配）。
  - **B3** `csrc/layers/kunlun/attention_layer.cpp`：`LEARNED_ABSOLUTE` 并入 `no_rope_`（沿用 NVIDIA 的 bool `no_rope_` 机制，已对齐）。
  - **B4（R5 修复）** `csrc/models/weight_method/common_method.cpp`：`process_attn_fused_qkv_proj` 补 `#ifndef ENABLE_KUNLUN` 守卫，与全部同级 proj 方法一致。
- 调用链摘要（call_chain_summary）：
  - MoE：`moe_layer_factory.cpp`→`AutoCreateMoeLayer`→`KunlunMoeLayer::Forward`；`activation_function` 经 `BaseMoeLayer::params_` 传入，Qwen(swiglu) 调用方走原路径，逐位不变。
  - emb：`common_model.cpp::EmbedTokensUseGpu`（emb_lookup_use_rotary_embedding_pos=true 时传 `flash_meta->rotary_embedding_pos` 作 steps）→`EmbLookupLayer::Forward`→`ForwardT`。pos_weight_ 仅在 LEARNED_ABSOLUTE 的 Init 路径被赋值，其它模型 pos_weight_==nullptr、新分支不命中。
  - attention：`AttentionLayer::Init` 对所有 KUNLUN 模型装配；paged/flash forward 的 rope 施加统一门控在 `!no_rope_ && cos_sin_cache_ptr_ != nullptr`，扩展 no_rope_ 是单点、对称修法。
- 兼容风险（compat_risks）：
  - 所有新分支均按枚举/字符串门控，NVIDIA 后端与既有 KUNLUN swiglu/RoPE 模型不受影响；swiglu MoE 分支代码路径未改动（防回归见 T02 后半）。
  - `common_model.cpp` 给 EmbLookupLayer::Init 增传第 4 个参数 `position_weight.shape[0]`（max_pos）。这是**共享调用点**：NVIDIA 的 Init 仅读前 3 个参数、第 4 个被安全忽略（已核 `csrc/layers/nvidia/emb_lookup_layer.cpp` Init 只有 3 个 guarded 读取）。
  - 共享头 `emb_lookup_layer.h` 新增的 `pos_num_`/`max_token_num_`/`pos_emb_buffer_` 三个成员用 `#ifdef ENABLE_KUNLUN` 包住，NVIDIA 编译单元完全看不到，零足迹。
- 测试前置（test_prep）：需 KUNLUN(XPU) 容器做数值验证；权重 `/data1/models/gpt_moe_256_12layers_260724/`。首轮关注：GELU 近似类型（tanh vs erf，见 R3）与纯 decode 步位置叠加是否取到有效位置（见不确定项 2）。
- 需回源（needs_reread）：`1-change-plan.md §B`（B1/B2/B3 施工点）、`§E`（T02/T03/T04/T05 判据）、`§G` R3/R4/R5/R6（GELU 近似、position 语义、QKV 转置、n_heads key）。

## Verification Handoff【必填，本项目新增】
- 本地自检能力：**部分自检（仅类型级）**。编码环境有 host 编译器（`/usr/bin/c++ -DENABLE_KUNLUN`，非 xpu-clang），已对 4 个改动 host TU 跑 `-fsyntax-only` 全部 EXIT=0：
  - `csrc/layers/kunlun/emb_lookup_layer.cpp`、`csrc/layers/kunlun/kunlun_moe_layer.cpp`、`csrc/models/common/common_model.cpp`、`csrc/models/weight_method/common_method.cpp`（`common_model.cpp` 仅有一处与本次改动无关的既有 `-Wunused-variable` 警告，位于 LmHeadPost:254）。`csrc/layers/kunlun/attention_layer.cpp`（B3）此前已单独 EXIT=0。共享头 `emb_lookup_layer.h` 随 emb_lookup_layer.cpp 一并覆盖。
  - **此为语法/类型级自检，不等于完整 build+link，也不含 XPU 数值验证**；容器 verify 必须自行重新编译（含设备 .xpu kernel 与链接）并跑数值/端到端。
- 增量单测范围（unit_test_targets）：
  - `csrc/layers/kunlun/kunlun_moe_mlp_test.cpp`（B1：新增 gelu 分支用例 + swiglu 防回归，对应 T02）
  - `csrc/layers/kunlun/kunlun_attention_test.cpp`（B3：LEARNED_ABSOLUTE→no_rope_ 判定、不加载 cos_sin_cache，对应 T04）
  - `csrc/layers/kunlun/kunlun_layer_test.cpp`（B2：emb_lookup LEARNED_ABSOLUTE 位置叠加，对应 T03；若无 emb 用例需在此新增）
  - 依赖内核测试：`csrc/kernels/kunlun/kunlun_kernel_test.cpp`（XpuIndexSelect / XpuAdd / XpuGatedGelu）、`csrc/kernels/kunlun/kunlun_moe_kernel_test.cpp`
  - 说明：T02/T03/T04 的**数值断言用例大概率尚不存在**，需在容器/XPU 环境新增（编码环境无法产出可信数值）。上列为应运行/扩展的既有测试目标。
- 覆盖缺口对照（change-plan §E 逐条）：
  - T01（config parser head_num==12 等）：**未覆盖**——A1（n_heads→n_head）经用户指示暂缓（R6 定性为卫生清理、本轮非阻塞），本次未改 config parser，故不在范围。
  - T02（MoE gelu 分支 + swiglu 防回归）：范围内（kunlun_moe_mlp_test），数值部分需 XPU。
  - T03（emb_lookup LEARNED_ABSOLUTE）：范围内（kunlun_layer_test），数值部分需 XPU。
  - T04（attention no_rope_）：范围内（kunlun_attention_test），数值对拍需 XPU。
  - T05（端到端双端对拍）：集成测试，需 XPU 容器人工触发。
- 是否需要集成测试：**是**（KUNLUN 端到端加载+前向与 NVIDIA 对拍，跨算子链）；`pending_integration_decision`：自动化未决，需人工在 XPU 容器触发，容差比对可自动化。
- 已知不确定项（供容器侧失败归因参考）：
  1. **B2 position 语义（R4）——已核实**：`rotary_embedding_pos`（TYPE_INT64）经 explore 溯源确认为**绝对 token 位置索引**（prefill=`iota(0..)`/`iota(prefix_len..)`，decode=`kv_cached_token_num(+offset)`），在 model-input prep（`flash_attention_meta_builder.cpp:98-133` / `paged_attention_meta_builder.cpp:55-102`）于 host 填好再 H2D，**不在 emb_lookup forward 内计算**（满足"额外张量在 model_input 准备"要求）。本次按绝对位置实现 gather，语义与 NVIDIA `LookupFusedEmbeddingWithCSRInputs` 对齐。
  2. **⚠️ decode 路径位置来源（新发现，需 XPU 核实）**：`common_model.cpp:351` 恒读 `flash_meta->rotary_embedding_pos`（共享框架代码，NVIDIA/KUNLUN 同路径，非本次改动）。据 explore，`flash_meta` 仅在 prefill/multi-token 被填充，纯 decode step 的位置写入 `page_metas` 视图。故**纯 decode 步的 learned-absolute 位置叠加可能读到陈旧/空位置数据**。此为共享路径既有属性（对 NVIDIA gpt_moe 同样成立），非 KUNLUN 专属、非本次引入；容器端若 decode 输出异常应优先排查此处。
  3. **B2 gather 原语选择**——`XpuIndexSelect<T,int64_t>`（同 `index_select` kernel，先例 `assemble_tokens_hiddens_layer.cpp:56`）。功能等价取舍，已过类型检查。
  4. **GELU 近似（R3）**——KUNLUN `XpuGatedGelu`→`gelu` 内核近似（tanh vs erf）与 NVIDIA 是否一致未在编码环境核实。*可能致数值对拍超差*（非编译问题），超差时优先核对近似类型而非放大容差。
  5. **QKV 转置例外（R5）——已修复**：`process_attn_fused_qkv_proj`（`common_method.cpp:143-155`）已补 `#ifndef ENABLE_KUNLUN`。explore 确认原缺守卫在 gpt_moe（qkv_out=3*hidden 非方阵）上**是真实运行时错**：permute 后权重变 `[hidden, 3*hidden/tp]`，而 `MatMulLayer` 读 `n=weight.shape[0]=hidden`（应为 `3*hidden/tp`），静默算错数值+错误输出形状；服务能启动是因启动路径无形状校验（`MatMulLayer::Init` 不存形状，n/k 在 forward 时读运行时张量）。*同类隐患*：`hunyuan_turbo_weight_loader.cpp:370-374` 亦有无守卫的 `process_attn_fused_qkv_proj`，本次范围外未动（仅记录）。
  6. **pos_num_/pos_hidden_ 来源**——`position_weight.shape[0]`/`shape[1]`；gpt_moe 的 `model.embed_positions.weight` 为 `[max_pos, hidden]`，正常非空。

## 修复历史（仅 --redo 重入时追加，每次完整自包含）
- （首次交接，无修复历史）
