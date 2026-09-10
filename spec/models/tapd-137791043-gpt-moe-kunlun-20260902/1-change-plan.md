### A. 问题分析与方案总述【必填】
- 问题分析（代码调研发现）：
  - **加载配置读错 key**：`csrc/models/gpt_moe/gpt_moe_config_parser.cpp` 用 `config_json.value("n_heads", 8)`，而目标 config.json 的键是 `n_head`（openai-gpt 约定），导致 `head_num` 静默回退 8（正确应为 12）。fused QKV 拆分与 attention 头数因此错误。
  - **专家 MLP 结构不同**：model.bin 每层专家只有 `up_proj[1536,768]` + `down_proj[768,1536]`，**无 gate_proj**，即非门控 GELU MLP（FC1 单投影→GELU→FC2）。`gpt_moe_weight_loader.cpp` 已把 up_proj 改名 gate_proj 并 merge 成 `[E, I/tp, H]`，`gpt_moe_model.cpp` 用 `.mlp.experts.gate_proj.weight` 构造 MoE——命名链条自洽，但**KUNLUN MoE 层不认 gelu**。
  - **KUNLUN 三处算子缺口**（这是"推理算子齐全"假设的反例，需修正）：
    - `csrc/layers/kunlun/kunlun_moe_layer.cpp` BF16 路径（约 336-399 行）硬编码 FC1→`2*I`（gate_up）+ `XpuSwiglu` + FC2，**不读 `activation_function`**，无非门控 GELU 分支。
    - `csrc/layers/kunlun/emb_lookup_layer.cpp`：`Init` 存了 `pos_weight_`（约 26-28 行），但 `ForwardT`（约 47-134 行）只做 token 查表（`XpuEmbeddingLookup` 约 110 行），**从不叠加位置向量**，且 `steps` 形参被忽略。**这不是"CUDA 也没做"——CUDA 是真加了的**：`csrc/layers/nvidia/emb_lookup_layer.cpp:41-46` 把 `pos_weight_` + `steps_ptr` 传进 `LookupEmbedding`，kernel（`csrc/kernels/nvidia/basic_kernel_wrapper.cpp:285-318`）在 `pos && steps` 均非空时用 `LookupFusedEmbeddingWithCSRInputs` 融合叠加位置向量。KUNLUN 的 `XpuEmbeddingLookup`（`csrc/kernels/kunlun/basic_kernel_wrapper.cpp:192-196`）**连 `pos`/`steps` 形参都没有** → 是 KUNLUN 缺 kernel 能力，不是逻辑分支缺失。
    - `csrc/layers/kunlun/attention_layer.cpp:100`：`no_rope_ = (position_encoding == NO_ROPE);`，`LEARNED_ABSOLUTE` 未纳入 → 会误加 RoPE。
  - **不是缺口的两点**（调研确认，避免多余改动）：KUNLUN `layernorm_layer.cpp`（约 47-59 行）已支持无 bias 真 LayerNorm；`basic_kernel_wrapper.cpp:177` 的 `XpuGatedGelu(gated_weight=nullptr)` 已能做纯 GELU，可作 MoE GELU 的底层内核复用。
  - **转置约定（A3 复核结论）**：KUNLUN **故意不转置**权重——common `process_*` 方法（`csrc/models/weight_method/common_method.cpp`）的 `Permute2D` 都被 `#ifndef ENABLE_KUNLUN` 包住（o_proj:191 / down_proj:173 / gate_up:164 / experts_gate:182 / lm_head:200），保持 `[n,k]` 布局、由 `matmul_layer` 设 `w_trans=true` 让 xBLAS 内层 k 维 stride=1。gpt_moe 的两个 custom method 本身不转置（只 concat+reshape 元数据），专家布局 `[E,I/tp,H]`/`[E,H,I/tp]` 与 qwen3_moe 一致。**⚠️ 唯一例外**：`process_attn_fused_qkv_proj`（`common_method.cpp:143-148`）**没有** `#ifndef ENABLE_KUNLUN` 保护，无条件 `Permute2D`——而 gpt_moe 把它注册为 COMMON（`gpt_moe_weight_loader.cpp:152`）。结果 KUNLUN 上 gpt_moe 的 QKV 被转置、o_proj 等却没被转置，布局不一致，需与 kernel 侧确认是否 QKV matmul 另有 `w_trans` 约定，否则前向出错。
- 方案总体思路：
  - **加载侧最小改**：config 解析 key 与默认值（A1/A2，见 §G，需人工先确认走哪条解析路径）；custom weight method（`load_attn_fused_qkv_proj` / `process_experts_proj`）经复核逻辑正确（MHA 下 q/k/v 各 1/3、专家 merge 维度与 qwen 一致、KUNLUN 不转置），保持不动，仅加断言/回归；**但须核实 QKV 的 `#ifndef` 转置例外**。
  - **KUNLUN 侧按枚举门控新增分支**（不碰 NVIDIA、不碰 swiglu 既有路径）：(B1) MoE 增加 `activation_function=="gelu"` 的非门控路径，复用 basic 级 gelu 内核；(B2) emb_lookup 在 `LEARNED_ABSOLUTE` 下叠加 pos_weight；(B3) attention 把 `LEARNED_ABSOLUTE` 归入 no_rope。
  - 选择"扩展 no_rope_ 语义"而非在各 attention forward 里新增分支：因 paged/flash attention 的 rope 施加已统一门控在 `!no_rope_ && cos_sin_cache_ptr_ != nullptr`，把 LEARNED_ABSOLUTE 并入 no_rope_ 是**单点、最小、对称**的修法。

### B. 代码定位【必填】

**Phase A0 — 启动阻塞（实测报错,最高优先级,需 XPU 复现）**
- `csrc/models/base/common_model_weight_loader.cpp`（`CastDeviceTensorType` 386-436 行）— **根因**：整个 cast 函数体被 `#ifdef ENABLE_CUDA` 包住,KUNLUN 上是 no-op → gpt_moe 的 fp32 `model.bin` 权重从不被转 fp16 → `matmul_layer_factory.cpp:265` 无 `{fp32 weight, fp16 in, fp16 out}` builder → 启动即 `MatMul Not support weight_type float32` 抛错。**修法**：新增 KUNLUN 分支,用**已存在**的 `XpuCast<float,float16>`（`basic_kernel_wrapper.cpp:122`）与 `XpuCast<float,bfloat16>`（:124）实现 fp32→fp16/bf16（分配新 tensor + cast + 替换,与 CUDA 分支对称）。注意 `csrc/kernels/kunlun/cast.cpp:8` 的 `CastInplace` 仍是 "not supported" 桩,不要走它,直接用 `XpuCast`。— 涉及：`CommonModelWeightLoader::CastDeviceTensorType`
- （备选方案）若不改公共 loader,可在 `gpt_moe_weight_loader.cpp::PostProcessModelWeights` 里改用 XpuCast 就地转；但公共 loader 更根治(其它 fp32 权重模型在 KUNLUN 上都会踩同一坑)。推荐改公共 loader,风险 R7 兜底。

**Phase A — 加载与配置修正（无需 KUNLUN 设备即可编译自检）**
- `csrc/models/gpt_moe/gpt_moe_config_parser.cpp`（约 22 行）— 把 `config_json.value("n_heads", 8)` 改为读 `n_head`（兼容读法：优先 `n_head`，回退 `num_attention_heads`）— 涉及：`GptMoeConfigParser::ParseModelConfig`
- `csrc/model_loader/config_parser/pytorch_config_parser.cpp`（约 33-38 行）— `openai-gpt` → `gpt_moe` 改写本地变量后，需**回写 `config_json["model_type"]`**，使下游 parser 写入的 `base_cfg_->type`（及 model_instance 的字符串分派）识别为 `gpt_moe`，否则 `ModelInstance::Load` 报 "Model type openai-gpt is not supported."（bugfix `39c688a3`，model_config 重构后暴露）— 涉及：`PytorchConfigParser::GetJsonConfig`
- `csrc/models/gpt_moe/gpt_moe_config.h` — 复核 `PrepareGPTMoEAttributes` 已正确读 `n_head`；统一两处默认值（`experts_topk=2`、`num_experts=8`、`moe_intermediate_size=1536`），避免两条解析路径不一致 — 涉及：`PrepareGPTMoEAttributes`、`GptMoeConfig`
- `csrc/models/gpt_moe/gpt_moe_weight_loader.cpp` — 复核 `load_attn_fused_qkv_proj`（W_pack→q/k/v 按 head_num/num_kv_heads 切分，MHA 下各 1/3）与 `process_experts_proj`（up_proj→gate_proj merge `[E,I/tp,H]`；down_proj `[E,H,I/tp]`）；补充 shape 断言与 `activation_function=="gelu"` 时不期望 gate_proj 源张量的说明 — 涉及：`ProcessModelWeights`、上述两 custom method
- `csrc/models/gpt_moe/gpt_moe_model.cpp` — 复核 `GetModelRunConfig`（LEARNED_ABSOLUTE / LAYERNORM / PRE_NORM / emb_lookup_use_rotary_embedding_pos=true）与 MoE 权重名 `.mlp.experts.gate_proj.weight`；确认把 `activation_function="gelu"` 透传到 MoE 层（经 `moe_layer_factory.cpp:272`）— 涉及：`GptMoe::GetModelRunConfig`、`GptMoeDecoderLayer`

**Phase B — KUNLUN 推理算子补齐（依赖 Phase A 的 config 正确；需 XPU 设备做数值验证）**
- B1 `csrc/layers/kunlun/kunlun_moe_layer.cpp`（约 336-399 行 BF16 路径）— 读 `moe_params.activation_function`；`"gelu"` 时：FC1 输出维度用 `I`（非 `2I`）、以 GELU 替代 `XpuSwiglu`、FC2 不变；`"swiglu"` 保持原路径 — 涉及：MoE forward 的 FC1/激活/FC2 三步与中间 buffer 尺寸
- B1 `csrc/layers/kunlun/kunlun_moe_layer.cpp`（`Init` 约 44 行）— `norm_topk_prob_` 需折叠 `MoeScaleNormMode::RE_NORM`（对齐 NVIDIA `nvidia/moe_layer.cpp:624`）。框架对"top-k 路由权重归一化为和=1"有两个独立信号：`moe_config.norm_topk_prob`（Qwen）与 `MoeScaleNormMode::RE_NORM`（gpt_moe/Mixtral）。KUNLUN 原仅读 `norm_topk_prob`，RE_NORM-only 模型会静默跳过归一化→逐层累积偏差→logits 错误（bugfix `8406e1e1`）— 涉及：`KunlunMoeLayer::Init`
- B1 `csrc/kernels/kunlun/moe_kernel_wrapper.cpp`（`XpuSwiglu` 约 57 行起）— 新增 MoE 级 `XpuGelu`（或直接在 moe layer 调 basic 级 `XpuGatedGelu(..., gated_weight=nullptr)`），对专家分块激活 — 涉及：新 wrapper 签名与按 expert/token 分块调用
- B4a `csrc/layers/kunlun/layernorm_layer.cpp`（`Init` 约 12-30 行 + `ForwardWeightT` 约 55-73 行）— `norm_type_` 驱动 LN/RMS 分支（替代原 `bias != nullptr` 判定）。GPT 式 LayerNorm 有 weight 无 bias，原判定误走 RMSNorm（bugfix `dae33112`）。`norm_type_` 由 `Init` 的第 2 个参数（`NormType` 枚举）显式传入，`ForwardWeightT` 用 `norm_type_ == NormType::LAYERNORM` 硬判 — 涉及：`LayernormLayer::Init`、`ForwardWeightT`
- B2（**与 CUDA 对齐,不改 XpuEmbeddingLookup wrapper**）— 只改 `csrc/layers/kunlun/emb_lookup_layer.cpp` `ForwardT`（约 47-134 行）：在现有 `XpuEmbeddingLookup`（约 110 行）之后,用**已存在的基础 kernel** 叠加位置向量,无需动 wrapper：
  1. 用 `XpuGather<T,TID>`（`basic_kernel_wrapper.h:174`）按 `steps`（当前被忽略的形参,提供每 token 的绝对位置）从 `pos_weight_` gather 出 `[token_num, hidden]`（axis=0,pos_weight shape `[max_pos, hidden]`）；
  2. 用 `XpuAdd<T>`（`basic_kernel_wrapper.h:98`）把 gather 结果加到 `output_ptr`（len = `token_num*hidden_units`）。
  需新增一块 gather 结果 workspace；`steps` dtype 若为 int32 可先 `XpuCast` 到 gather index 所需类型（本层已有 int32→int64 先例）。position 由 `emb_lookup_use_rotary_embedding_pos=true` 下的 rotary_embedding_pos 提供（`common_model.cpp:332-346`）。对齐 CUDA `LookupFusedEmbeddingWithCSRInputs` 的语义,但用 gather+add 两步基础算子实现。
- B3 `csrc/layers/kunlun/attention_layer.cpp:100`— `no_rope_ = (position_encoding == NO_ROPE || position_encoding == LEARNED_ABSOLUTE);` — 涉及：`AttentionLayer::Init`（paged/flash forward 的 rope 门控自动生效）

### C. 调用链影响【必填】
- `GptMoeConfigParser::ParseModelConfig` — 调用方：模型加载入口按 model_type 分发（`csrc/model_loader/`），仅 gpt_moe 命中，改 key 不影响其它模型解析。
- `kunlun_moe_layer.cpp` MoE forward — 调用方：`moe_layer_factory.cpp` 经 `AutoCreateMoeLayer` 装配（`csrc/modules/basic/moe.cpp`）；新增分支以 `activation_function` 门控，Qwen（swiglu）调用方走原路径不受影响。
- `emb_lookup_layer.cpp::ForwardT` — 调用方：`common_model.cpp:329-355` `EmbedTokensUseGpu`；非 LEARNED_ABSOLUTE 模型 position_encoding 不等于该枚举，新增叠加分支不命中，行为不变。
- `attention_layer.cpp::Init` — 调用方：所有 KUNLUN 模型 attention 装配；扩展 no_rope_ 仅对 LEARNED_ABSOLUTE 模型生效（当前仅 gpt_moe），RoPE 模型不受影响。

### E. 测试要点【必填】
- T01（unit）：解析目标 config.json → `head_num==12 && num_experts==8 && experts_topk==2 && moe_intermediate_size==1536 && hidden_size==768 && num_layers==12`（回归 n_head/n_heads key bug）。
- T02（unit）：KUNLUN MoE 层 `activation_function=="gelu"` 前向 → FC1 输出维度 `==I(1536)`、走 GELU；与 NVIDIA gelu MoE 路径同输入输出在容差内一致；`"swiglu"` 分支输出与改动前逐位不变（防回归）。
- T03（unit）：KUNLUN emb_lookup LEARNED_ABSOLUTE 前向 → 输出 `== token_emb + pos_emb[position]`，position 随 step 递增正确；非 LEARNED_ABSOLUTE 输出与改动前一致。
- T04（unit）：KUNLUN attention LEARNED_ABSOLUTE → `no_rope_==true`，不加载 cos_sin_cache，输出与 NVIDIA gpt_moe 同输入在容差内一致；RoPE 模型 `no_rope_` 仍为 false。
- T05（manual，需 XPU）：加载 `/data1/models/gpt_moe_256_12layers_260724/` 端到端前向/短生成 → 无 shape/加载错，logits 有限，且与 NVIDIA 后端同输入结果在容差内一致（双端对拍）。

### G. 风险待办【必填】
- R1（已消解）：`experts_topk=2` 用户已确认使用默认值（2026-09-02），config/权重无法证实但取值已定案，风险关闭。
- R2：B1 修改 FC1 维度 `2I→I` 与激活替换，易与既有 swiglu buffer 复用逻辑耦合；必须保证 swiglu 分支逐位不回归（T02 后半段专门覆盖）。
- R3：KUNLUN GELU 与 NVIDIA GELU 的近似实现（tanh 近似 vs erf）可能不同，双端对拍容差需据实标定；若偏差超预期，优先核对内核近似类型而非放大容差。
- R4：B2 的 position 来源依赖 `emb_lookup_use_rotary_embedding_pos=true` 语义下 `rotary_embedding_pos` 被当作位置索引传入（`common_model.cpp:332-346`），需确认 KUNLUN forward 实际拿到的是绝对位置而非 rope 角度，否则位置叠加错位。
- R5（新发现，需人工确认）：`process_attn_fused_qkv_proj`（`common_method.cpp:143-148`）**缺 `#ifndef ENABLE_KUNLUN` 保护**，KUNLUN 上仍会转置 QKV，而同模型的 o_proj/down_proj/lm_head 都不转置——布局不一致。须与 KUNLUN kernel 侧确认 QKV matmul 是否另有 `w_trans` 约定；若无，则 gpt_moe（及任何在 KUNLUN 上用该 COMMON 方法的模型）的 QKV 前向会错。这关系到是否需在该 COMMON 方法补 `#ifndef` 或由 gpt_moe 改注册 CUSTOM。
- R6（A1/A2 已由实测日志定性,降级为清理项）：`build/log/` 实测显示——新 `GptMoeConfigParser` **确在运行**（`gpt_moe_config_parser.c:47 using moe model, num_experts:8, topk:2`）；但 `environment.cpp:233` 报 `head_num=12`（正确,来自旧 `PrepareGPTMoEAttributes` 的 `n_head`）。且 fused QKV 拆分在 MHA 下 q=k=v 各 1/3、与 head_num 数值无关,故新 parser 的 `n_heads` bug **本轮未致错**(被 MHA 拆分 + environment 用旧值双重掩盖)。→ `n_heads`→`n_head` 是卫生清理,非阻塞;两条解析路径并存本身建议后续收敛(超本次范围)。
- R7（Phase A0 兜底）：若 KUNLUN 无法在 `CastDeviceTensorType` 就地替换 tensor（内存/所有权问题）,退回在 gpt_moe PostProcess 用 XpuCast 显式重建权重 tensor;两方案都须保证 cast 后 dev_weights_map 里的张量 dtype=weight_data_type,且 matmul factory 能匹配到 builder。

### Env 执行环境提示【必填】
- 编码环境内可自检范围：**Phase A 全部**（config 解析、custom method、模型装配）+ Phase B 的**编译/类型级**（新增分支能否编过）。可在编码环境跑 T01（纯 CPU 配置解析单测）。
- 需容器内（XPU 设备）才能验证：T02/T03/T04 的**数值**部分与 T05 端到端——依赖 KUNLUN 运行时与真机 kernel，编码环境无法产出可信数值。
- 建议增量单测目标：`gpt_moe_config_parser` 解析用例；`kunlun_moe_layer` gelu vs swiglu 分支用例；`kunlun emb_lookup` LEARNED_ABSOLUTE 用例；`kunlun attention` no_rope_ 判定用例。
- 是否预判需要集成测试：是——KUNLUN 端到端加载+前向与 NVIDIA 对拍，属跨算子链验证；自动化程度：**需人工触发**（依赖 XPU 容器），结果可自动比对容差。
