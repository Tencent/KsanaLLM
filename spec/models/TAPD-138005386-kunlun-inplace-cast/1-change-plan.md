# 1-change-plan.md — TAPD-138005386 kunlun in-place cast

### A. 问题分析与方案总述【必填】
- 问题分析（代码层）：
  1. 需求1：`CastDeviceTensorType` 的 `ENABLE_KUNLUN` 分支（`common_model_weight_loader.cpp:439-450`、`base_model_weight_loader.cpp:223-234`）对全部 6 个方向无差别走「分配 `new_tensor` → `XpuCastDeviceTensor` out-of-place → `input_tensor = new_tensor`」，即使 bf16↔fp16 这种 2 字节等位宽互转也要付出一次设备分配 + 一次 D2D 写；而同函数 `ENABLE_CUDA` 分支（`:425-434`）对这两个方向早已 in-place（只改 `input_tensor.dtype`，kernel 输入输出同指针）。wrapper 层注释 `basic_kernel_wrapper.h:117-122` "always out-of-place (Kunlun has no in-place cast kernel)" 已过时——commit `8bd7c9766` 单测证明 `XpuCast<bfloat16,float16>` / `XpuCast<float16,bfloat16>` in-place 与 out-of-place golden bit-identical。
  2. 需求2：`FlashMlaAttentionLayer`（`csrc/layers/kunlun/flash_mla_attention_layer.cpp`）的 xbf16 fast path 为绕开「无 in-place cast」的旧假设，构造了一条 rotate 式 buffer 复用链（cast chain ①v→Region B back ②k→reduce ③q→hb1），迫使 o_new/o_prefix 落在 layer_workspace Region B（`GetWorkspaceSize:161` 无条件预留 `2*max_step_token_num_*H*v_head`），并使 q_xbf16 借道 hb1（`ForwardMlaChunk:601` 依赖 `k_workspace` 存放 q_xbf16）。既然两类 cast kernel 均已支持 in-place，rotate 链与 Region B 可整体拆除。
- 方案总体思路：in-place 优先 + buffer 就位。等位宽 cast（bf16↔fp16、bf16↔xbf16）全部原地执行（同指针），cast chain 退化为三行原地转换；attention 输出 o_new/o_prefix 移入 hidden_buffer_1（容量 `max_step_token_num*H*(qk_nope+v_head)`，`forwarding_context.cpp:143-146` 保证，`qk_nope==v_head` 时恰可承接 `2*total_q*H*v_head`），为此把 `XpuDpskPrefillRotaryEmbedding` 的 k/v 输出指针调换（k→reduce_buffer，v→hb1 前半），使 self-attn 输入与 o_new（hb1 后半）互不重叠、o_prefix（hb1 前半）在 v 被全批 self-attn 消费后安全覆写；merge 保持非 in-place，输出回 hb0。no-prefix fast 路径 self-attn 直接输出 xbf16 到 hb0 后原地 cast 回 bf16，完全不占 workspace。取舍：也曾考虑「o_new/o_prefix 分放 hb1+reduce」（免去 k/v 调换），但那样 fast path 的 merge 前一次 contiguous cast（2*merge_elems）拆成两次，且 o_prefix 与 decode 后续对 reduce_buffer 的使用窗口交叠更复杂，故不取。

### B. 代码定位【必填】

**Phase A — 需求1：权重加载器 BF16↔FP16 in-place**

- `csrc/models/base/common_model_weight_loader.cpp` — `ENABLE_KUNLUN` 分支加等位宽 in-place 短路 — 涉及函数：`Status CommonModelWeightLoader::CastDeviceTensorType(Tensor&, DataType, int)`（:390-452，改 :439-450）：分配 `new_tensor` 之前判断 `(input_tensor.dtype ∈ {TYPE_BF16, TYPE_FP16}) && (new_dtype ∈ {TYPE_BF16, TYPE_FP16})`（dtype 相同已在前部早退，故实际即 bf16↔fp16 互转），是则 `XpuCastDeviceTensor(ctx, ptr, src_dtype, ptr, dst_dtype, n)`（输入输出同指针）+ `input_tensor.dtype = new_dtype` + `return Status()`；否则维持现有 out-of-place 路径。ctx 的获取（`GetXpuKernelCtxPtr`）上提到分支开头共用。
- `csrc/models/base/base_model_weight_loader.cpp` — 同一改动的第二处实现 — 涉及函数：`Status BaseModelWeightLoader::CastDeviceTensorType(Tensor&, DataType, int)`（:174-236，改 :223-234）：与上一条完全同构（保持两实现行为一致，代码对齐排布）。
- `csrc/kernels/kunlun/basic_kernel_wrapper.h`（:113-124）+ `csrc/kernels/kunlun/basic_kernel_wrapper.cpp`（:139-153 附近）— 仅注释 — `XpuCastDeviceTensor` 的注释由 "always out-of-place (Kunlun has no in-place cast kernel)" 改为：等位宽方向（fp16↔bf16）支持 in-place（`src == dst`，单测 `kunlun_kernel_test.cpp` bit-identical 背书）；fp32 相关方向位宽不同，禁止 alias。

**Phase B — 需求2：FlashMlaAttentionLayer 全链 in-place + 消除 Region B**（依赖 Phase A 无编译依赖，仅语义同族，可独立提交）

- `csrc/layers/kunlun/flash_mla_attention_layer.cpp` — 主体重构 — 涉及函数：
  - 文件头 buffer 排布注释（:26-121）：按新布局重写（见 §E.6 验收的布局图）。
  - `size_t GetWorkspaceSize()`（:130-164）：删除 Region B（`region_b_elems` 及其计算），返回值只含 `region_a_elems * elem_size`；注释同步（region 描述只剩 Region A）。
  - `Status ForwardT(...)`（:186-516）：
    - Step 1（:213-251）：调换 `XpuDpskPrefillRotaryEmbedding` 的 k/v 输出指针——k 出参传 `v_buffer.GetPtr<T>()`（reduce_buffer），v 出参传 `k_buffer.GetPtr<T>()`（hb1 头部）。变量命名改为语义化（如 `k_out`/`v_out` 或交换 workspace 别名并加注释），并更新 :213-224 的约束注释。
    - workspace region 指针（:226-238）：删除 `o_new_ws`/`o_prefix_ws`（Region B 引用），改为 `T* o_prefix = k_buffer.GetPtr<T>();`（hb1 头部）与 `T* o_new = o_prefix + total_q_tokens*H*v_head_dim_;`（hb1 后半），附容量不变式注释（`2*total_q*H*v_head ≤ hb1 容量`，由 `qk_nope==v_head` + `total_q ≤ max_step_token_num` 保证）。
    - cast chain（:317-347）：3 处 `XpuBf16ToXbf16` 改 in-place（q/k/v 各自原 buffer 同指针），删除 rotate 顺序论证注释；`attn_q = q_ptr`、`attn_k = v_buffer 指针`、`attn_v = k_buffer 指针`。
    - no-prefix 路径（:359-386）：fast 分支 `run_self_attn` 输出直接写 `output->GetPtr<T>()`（hb0），随后 `XpuXbf16ToBf16(output, output, ...)` 同指针 in-place（hb0 的 Step-1 kv 输入此时已死，RoPE 已消费）。
    - prefix 路径 self-attn（:405-429）：fast 分支输出由 `o_new_ws` 改为 `o_new`（hb1 后半）。
    - chunk 循环调用（:442-468）：传参以 `o_prefix` 替换 `o_prefix_ws`，`o_new_ws` 参数删除（本就 unused）。
    - deferred merge（:470-511）：fast 分支改为 `XpuXbf16ToBf16(o_prefix, o_prefix, 2*merge_elems)` 一次 in-place cast（o_prefix‖o_new contiguous，hb1 头部起始），随后 `merge_a = o_new`（hb1 后半，o_new_bf16）、`merge_b = o_prefix`（hb1 前半，o_prefix_bf16），`XpuAttentionMergeState<bfloat16>` 输出 hb0；k_workspace 作为 cast 目标的旧逻辑删除。
  - `ForwardMlaChunk`（:518-797，file-local 自由函数）：
    - 签名（:520-527）：删除 `k_workspace`/`v_workspace`/`o_new_ws` 三个形参（k/v 借道与 o_new unused 均不复存在），保留 `q_ptr`（fast/non-fast 统一从 q_nope_rope buffer 取 q_xbf16/q）并新增/保留 `o_prefix` 形参。
    - `chunk_attn_q`（:596-602）：删除 fast/non-fast 分支，统一 `q_ptr + chunk_q_tokens_offset*H*qk_head_dim`。
    - `chunk_o_prefix`（:604-607）：`o_prefix + chunk_q_tokens_offset*H*v_head_dim_`，注释更新（覆写 v_xbf16 旧址 → hb1 前半）。
    - Region A 指针（:609-618）：不变（workspace 现在整体即 Region A）。
    - 入参注释块（:530-543）：按新布局重写（q_xbf16 在 q_nope_rope buffer、o_prefix 在 hb1 前半）。
- `csrc/modules/basic/flash_mla_attention.cpp` — 仅注释 — `FlashMlaAttention::Forward` 中引用 layer 排布的注释（:144-150 "Attention outputs (o_new/o_prefix) live in the layer_workspace..."）改为新布局（o_new/o_prefix 在 hidden_buffer_1，workspace 仅 prefix 临时区）。
- `csrc/kernels/kunlun/attention_kernel_wrapper.h` — 仅注释 — `XpuBf16ToXbf16`（:87-90）与 `XpuXbf16ToBf16`（:92-98）：删除 "out-of-place; in and out must NOT alias" 表述，改为「等位宽（2 字节）cast，支持 in-place（in == out），由 `Xbf16CastInPlaceTest` 等 bit-identical 单测背书」。

### C. 调用链影响【必填】
- `CastDeviceTensorType`（两实现） — 调用方：约 15 个模型 loader，直接可见 `llama_model_weight_loader.cpp:135/171/204/246/274`、`qwen3_moe_weight_loader.cpp:423`、qwen loader、deepseek_v3 loader 等 + `common_model_weight_loader_test.cpp`。行为变化仅 KUNLUN bf16↔fp16：转换后 `input_tensor` 指针不变（原为换新指针）。CUDA 分支同方向本就是 in-place 指针不变，调用方（同一份代码跨后端编译）必须已兼容该语义；不新增接口。
- `FlashMlaAttentionLayer::Forward` — 调用方：`flash_mla_attention.cpp:207`（唯一调用点）。接口（`FlashMlaAttentionInputs` + `Tensor* output`）不变。
- `FlashMlaAttentionLayer::GetWorkspaceSize` — 调用方：`flash_mla_attention.cpp:74-75`（`SetWorkspaceBuffer(workspace_mgr->GetWorkspace(...))`）。返回值缩小（只剩 Region A），workspace 池分配量随之下降；无其他消费方。
- `ForwardMlaChunk` — file-local（匿名命名空间），签名精简无外部影响。
- `XpuDpskPrefillRotaryEmbedding` — wrapper 签名不变，仅调用侧输出指针指向调换（k→reduce_buffer、v→hb1 头部）。两个输出指针无相邻性假设（`attention_kernel_wrapper.h:108-112` 独立出参）。
- q_nope_rope buffer（`mla_buffers.kv_lora_or_q_nope_rope_buffer`）in-place cast 后 prefill 段为 xbf16 — 后续读者：仅本层 cast chain/self-attn/chunk cross-attn（层内闭环）；module 层 decode 段读取自 `skip_tokens=dp_context_tokens` 起（`multihead_latent_attention.cpp:494-496`）、absorb w_uk_t bmm 只读尾部行（`:372-374`），均不进入 prefill 段。
- reduce_buffer 的 k（xbf16）in-place — prefill 结束即死；decode attention 输出覆写自身区域、absorb w_uv bmm 读的是 decode 输出区域（`:523-543`），无冲突。
- hb1 的 o_new/o_prefix/merge 中间量 — prefill 结束即死；decode `paged_mla_attention.cpp:107` 使用 hb1 前会自行写入，无跨阶段读取。

### E. 测试要点【必填】
1. [unit] `XpuCastDeviceTensor`（dispatch 层）：bf16→fp16 / fp16→bf16 以 `src == dst` 调用后，buffer 内容与 out-of-place golden bit 级一致（扩展 `kunlun_kernel_test.cpp`，模式照抄现有 `Xbf16CastInPlaceTest` 的 golden 对比法）。
2. [unit] `CastDeviceTensorType` KUNLUN 分支：bf16↔fp16 转换后 `dtype` 更新且 `GetPtr<void>()` 不变（断言范式参照 `common_model_weight_loader_test.cpp:480-507` CUDA 用例 5/6 的 `EXPECT_EQ(GetPtr, original_ptr)`）；fp32 相关 3 方向保持指针变化（new_tensor）且数值正确。KUNLUN 需新建/放开测试编译开关（现有用例整体包在 `#ifdef ENABLE_CUDA` 内）。
3. [unit] `FlashMlaAttentionLayer` fast path 回归（现网既有，改后必须保持绿）：`kunlun_w4a8_layer_test.cpp` 的 no-prefix fast（Run 2：`output.dtype == TYPE_BF16`、shape 断言、与 non-fast golden 对比）与 prefix fast（Phase A golden 对比）——这是 in-place cast + 新 buffer 排布的端到端正确性证据（覆盖缺口 C.1 的同 buffer 不重叠区域场景）。
4. [unit] `GetWorkspaceSize`：返回值 == `max_chunked_kv_tokens_ * region_a_per_token * elem_size`（Region B 项消失的数量级断言）；同时防 ForwardT 残留 Region B 偏移（若残留则 Region A 指针错位，Phase 3 gather 写址越界，由 3 的 golden 测试暴露）。
5. [编译] 两处 `CastDeviceTensorType` KUNLUN 分支与 wrapper 注释改动不破坏 ENABLE_CUDA/ENABLE_ACL 构建（本机无 SDK，交容器侧 compile）。
6. [review 级验收] 新 buffer 排布注释图与代码一致：`hb1 = [o_prefix (头) | o_new (后半)]`、`reduce = new_k`、`hb1 头部前半 = new_v → (self-attn 消费) → o_prefix`、`q buffer 原地 q_xbf16`、`hb0 = Step-1 kv 输入(死) → merge/no-prefix 输出`、`workspace = Region A only`。

### G. 风险待办【必填，可为空】
1. 同 buffer 不重叠区域风险：self-attn 的 v 输入（hb1 头部）与 o_new 输出（hb1 后半）同属 `k_buffer`——若 `XpuFlashMlaAttention[WithLse]` 底层对同 buffer 有隐藏假设（如连续预取优化）会出错。触发条件：fast path 前缀/无前缀 self-attn；影响：attention 输出错误。缓解：E.3 现网 golden 测试直接覆盖真实 kernel 调用；fail 即回退本方案中「o_new 放 hb1 后半」这一子决策。
2. KUNLUN `CastDeviceTensorType` 指针语义变化（bf16↔fp16 由「必换指针」变「指针不变」）：若有调用方缓存了转换前指针并依赖其失效（极不合理，CUDA 同路径早已 in-place），会读到被 in-place 覆写后的同一 buffer——数值等价正确，仅理论上的生命周期管理问题。触发条件：bf16↔fp16 方向 + 调用方自管指针；影响面：权重加载期一次性，风险极低。
3. `XpuXbf16ToBf16` 注释 "must NOT alias" 与单测 bit-identical 结论的矛盾：本次判定注释过时（编写时未验证 in-place）。若 SDK `init_te` 在特定长度/对齐下真有 alias 边界，已测长度集合未必覆盖——缓解：E.3 的 attention 层 golden（真实形状/对齐/长度）作为最终防线；若容器侧验证出现随机性错误，优先怀疑此项并回退 merge cast 为 out-of-place（保留 Region B 删除，代价是 merge 前多一次 hb1→hb0 临时区拷贝，需重新评估）。
4. workspace 缩容的一致性：`GetWorkspaceSize` 与 `ForwardT`/`ForwardMlaChunk` 的指针布局必须同步改，任何 Region B 残留引用都是运行期 OOB（编译期不可见）。缓解：E.4 数量级断言 + E.3 golden；review 按约束清单 §D.2 逐条核对。

### Env 执行环境提示【必填】
- 本次改动能否在编码环境内做语法/类型级自检？**不能**——编码环境为 macOS，无昆仑 SDK/XPU 工具链，`ENABLE_KUNLUN` 相关 TU 无法本地编译；仅能做静态 review 级自查。
- 是否涉及需要容器内才能验证的行为？是：全部改动（KUNLUN kernel 调用、XPU stream 语义、设备内存布局）依赖昆仑容器（编译 + 单测运行）。
- 建议的验证范围（增量单测目标）：`kunlun_kernel_test.cpp`（XpuCastDeviceTensor in-place dispatch 新用例）、`common_model_weight_loader_test.cpp`（KUNLUN 分支 bf16↔fp16 in-place 断言，需放开/新建 ENABLE_KUNLUN 编译路径）、`kunlun_w4a8_layer_test.cpp`（FlashMla fast no-prefix + prefix 既有 golden 回归）。
- 是否预判需要集成测试：**是**（bf16 fast path 的端到端数值正确性最终由真实模型 prefill/decode 冒烟确认）；建议自动化程度：容器内可全自动跑既有 MLA 相关集成冒烟（若有），数值判定自动（golden 对比），无需人工判定。
