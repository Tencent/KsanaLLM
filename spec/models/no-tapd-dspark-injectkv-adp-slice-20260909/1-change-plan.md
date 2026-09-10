### A. 问题分析与方案总述【必填】

- **问题分析（本阶段代码调研）**
  - `DeepSeekV4Model::LayerForward`（`kMain`）用 `residual_buffer[0].shape[0]` **全 batch** 做 `ForwardCaptureMeanReduce`，AllReduce 之后各 rank 上 `[DP0|DP1]` 内容正确。随后仅 `IsSamplingNode()` 调 `InjectKVForward`；单机 TP+ADP 下各 rank 都是 sampling node，**DP1 组会自己往本 DP 的 SWA 写**。
  - `InjectKVForward`：embed 层 `main_proj`/`main_norm` **原地**把 `dspark_hidden` 从 `[T, n_target*H]` 收成 `[T, H]`，后续 DSpark 层只跑 `wkv_proj`。不能在 proj 前切成本地行再写回 buffer 开头，否则破坏后续层看到的布局，且 DP1 会把切出来的行紧凑到 offset=0。
  - `InjectKV` 现用 `num_tokens = kv_buffer.shape[0]`（全 T），`raw_out_loc` / `rotary_embedding_pos` 却是 `PrepareOutLoc` 按本 DP `dp_reqs` 建的（长度 `dp_total`）。kernel `fused_knorm_rope_kv_insert` 按同一 `token_idx` zip 三路。DP1 `attn_dp_group_offsets_[1] != 0` 时把 DP0 的 K 写入 DP1 slot。
  - `Dsv4Mqa::Forward`（`dsv4_mqa.cpp:214-238`）已有同一套 `attn_dp_group_id_` / `attn_dp_group_offsets_` / `dp_context_tokens+dp_decode_tokens`，并用 `GetView({dp_total, hidden}, offset * hidden)`（`GetView` 的 offset 是 **元素个数**，`tensor.cpp:229-230`）。InjectKV 应对齐这套，不要发明第二套 ADP 索引。
  - idle（`dp_total==0`）时现网仍可能对全 T 调 kernel（`num_tokens>0` 断言），用空/陈旧 loc 写本 DP 池。`Dsv4Mqa` idle 是 skip；InjectKV 应收成同样 skip。
  - 不改 kernel 签名（`DSparkLayer::ForwardInjectKV` / `InvokeDSparkInjectKV`）；错在 C++ 调用方的 `num_tokens` 与指针起点。

- **方案总体思路**
  - **只在 inject 写 cache 这一刀切**：capture / `main_proj` / `wkv` 仍吃全 batch（各 rank hidden 已正确）。`InjectKV` 对 `kv_buffer` 做与 MQA 相同的行切片后再调 kernel。
  - 抽纯函数 `ResolveDSparkInjectKvRange`（host、无 GPU），`InjectKVForward` idle 早退、`InjectKV` 切片共用，单测不依赖 V4 权重和四卡。
  - 不改 `PrepareOutLoc`、不改调度、不改 sampler broadcast、不加 yaml 开关。ADP=1 时 range 为 `{0, T, skip=false}`，与现网等价。

### B. 代码定位【必填】

单阶段即可，不拆 Phase。规模仍落在 clarify 的 M（1 个实现文件 + 头文件声明 + 单测），不升档。

- `csrc/models/deepseek_v4/deepseek_v4_dspark.h` — 增加可测的 range 类型与解析函数（放在 `DeepSeekV4DSparkLayer` 类外，`ksana_llm` 命名空间）：
  ```cpp
  struct DSparkInjectKvRange {
    size_t row_offset = 0;  // 在 kv_buffer 第 0 维上的起点
    size_t row_count = 0;   // 写入 kernel 的 token 数
    bool skip = false;      // dp_total==0：整段 InjectKVForward 早退
  };

  // kv_rows = wkv 输出 shape[0]（全 batch T）。
  // gid 越界或 offsets 不足时按 offset=0（与 Dsv4Mqa 相同的三元守卫）。
  // skip 时不要求 offset+count <= kv_rows；非 skip 则必须 offset+row_count <= kv_rows。
  DSparkInjectKvRange ResolveDSparkInjectKvRange(size_t attn_dp_group_id,
                                                 const std::vector<int>& attn_dp_group_offsets,
                                                 size_t dp_context_tokens, size_t dp_decode_tokens,
                                                 size_t kv_rows);
  ```

- `csrc/models/deepseek_v4/deepseek_v4_dspark.cpp` — 实现 range；改两处调用：
  - `InjectKVForward`：在 `main_proj` 之前用 `forwarding_context.GetModelInput()` 的 `attn_dp_group_id_`、`attn_dp_group_offsets_`、`dp_context_tokens`、`dp_decode_tokens` 解析 range；**`skip==true` 立即 `return Status()`**（本层及后续 DSpark 层同样早退，避免 idle 上 embed 层把 `dspark_hidden` 收成 `[T,H]` 后下一层 `KLLM_CHECK(shape[1]==hidden_dim_)` 与空 loc 写 cache）。非 skip 时 **proj/wkv 仍用完整 `dspark_hidden`**（不要 GetView 后再 `main_norm` 写回）。
  - `InjectKV`：
    1. 再算一遍 range（或由 Forward 传入；优先再算，避免签名扩散）。`skip` 则 return。
    2. `head_dim = kv_buffer.shape[1]`；`Tensor kv_local = kv_buffer.GetView({range.row_count, head_dim}, range.row_offset * head_dim)`。
    3. `num_tokens = range.row_count`；kernel 的 `kv_in` 用 `kv_local.GetPtr<void>()`。
    4. `raw_out_loc` / `positions` **仍用 shared meta 基址、不要加 row_offset**（已是本 DP 长度）。
    5. 建议 `KLLM_CHECK`：`mqa_shared->raw_out_loc_tensor.shape[0] == range.row_count`（`PrepareOutLoc` 累加后应等于本 DP token 数）。不相等说明 meta 与 `dp_*_tokens` 不一致，应响失败而不是默默 zip。
    6. 删除「`kv_buffer.shape[0] > 0` 才 inject」的旧语义：全 batch 非空但本 DP idle 必须 skip。

- **明确不动**
  - `DeepSeekV4Model::LayerForward` capture（`deepseek_v4_model.cpp:505-531`）与 `kDSpark` 的 `decoder_layer_->Forward`。
  - `PrepareOutLoc`（`deepseek_v4_mqa_builder.cpp:89-120`）、`Dsv4Mqa::Forward` 切片。
  - `DSparkLayer::ForwardInjectKV`、`InvokeDSparkInjectKV`、fused kernel。
  - `Sampler::SelectTopkTokens`、调度进组。

### C. 调用链影响【必填】

- `DeepSeekV4DSparkLayer::InjectKVForward` — 唯一调用方：`DeepSeekV4Model::LayerForward` `kMain` 末尾循环（`deepseek_v4_model.cpp:528-531`），条件 `IsSamplingNode() && num_target_layers > 0`。签名保持 `Status InjectKVForward(ForwardingContext&)`，调用方 **零改动**。
- `DeepSeekV4DSparkLayer::InjectKV` — 仅 `InjectKVForward` 调用；切片后仍进 `dspark_layer_->ForwardInjectKV`。
- `DSparkLayer::ForwardInjectKV` — NVIDIA 实现 `csrc/layers/nvidia/dspark_layer.cpp:34`；昆仑 stub `csrc/layers/kunlun/unsupported_layers_stub.cpp:184`。本单不改 stub；切片后 idle 不再打到 stub/kernel。
- `DSparkDecoder::ExecuteForward`（`kDSpark` pad + `RunMode::kDSpark`）**不经过 InjectKV**；它读的是上一轮 `kMain` 注入的 SWA。修写入即可，草稿采样链路不改。

### E. 测试要点【必填】

单元（host，不需 V4 权重 / 多卡）：
- `ResolveDSparkInjectKvRange`：ADP=1，`offsets={0}`，`dp_total=4`，`kv_rows=4` → `{0,4,false}`。
- DP1 忙：`offsets={0,2}`，`gid=1`，`dp_context+dp_decode=2`，`kv_rows=4` → `{2,2,false}`。
- idle：`dp_total=0`（无论 offset/`kv_rows`）→ `skip=true`。
- 非 skip 且 `offset+row_count > kv_rows`：`KLLM_CHECK` 失败（或函数返回前断言）；不得静默截断。
- `gid` 越界 / `offsets` 空：offset 按 0，行为与 `Dsv4Mqa` 守卫一致。

回归（已有，路径仍要过）：
- `DeepSeekV4DSparkTest.ForwardFP8Test`（`deepseek_v4_dspark_test.cpp`）：ADP=1 smoke；无 `/model/DeepSeek-V4-Flash-FP8-DSpark-Layer3-29207` 时保持 skip，不得改成硬失败。

集成（编码环境不可跑，写入 Env；`ai-verify` 标 `not_run` 除非容器有四卡+同模型）：
- `TP4+ADP2` + DSpark 开：ACCESS × `dp_idx` 两 DP 条均 `draft_hit_rate` **同量级**（不再 ~0.50 vs ~0.04）。口径同 clarify 现场日志。
- `mtp_step_num=0` 与 `ADP=1`：起服 + 短请求，无新 Xid/断言。

### G. 风险待办【必填】

- **[风险1] loc 长度 vs `dp_total`**：若某条 kMain 路径 `dp_context_tokens+dp_decode_tokens` 与 `PrepareOutLoc` 写入数不一致，新 `KLLM_CHECK` 会把原来的静默错 KV 变成显式崩溃。这是要的；若 warmup 空组或 compressor 分桶导致合法不一致，go 阶段用日志对一次再决定检查是 `==` 还是 `>=`。
- **[风险2] idle 早退不再跑 embed `main_norm`**：idle rank 上 `dspark_hidden` 保持 capture 的 `[T, n*H]`。只要所有 DSpark 层都在 `InjectKVForward` 入口 skip，不会走到 `shape[1]==hidden_dim_`。若未来有人只 skip `InjectKV` 仍跑 Forward，idle 会在第 2 层 CHECK 炸 —— 注释写明「idle 必须整段 Forward 早退」。
- **[风险3] 四卡 ACCESS 本环境无法作为 unit 闸门**：host range 单测锁不住「GetView 是否接到 kernel」。serving 复测仍是最终验收；go 不得把「单测过了」写成接受率已齐。

### Env 执行环境提示【必填】

- 本次改动能否在编码环境内做语法/类型级自检？**能**（改 C++ 头/源，IDE/clang 可看）；**不能**在本机声称编译通过或跑通 GPU 单测（F4：无保证的 CUDA 构建树与 V4 权重）。
- 是否涉及需要容器内才能验证的行为？**是**：`ForwardFP8Test` 需 CUDA + DSpark 权重；ACCESS 对照需 `TP4+ADP2` serving。
- 建议的验证范围（增量单测目标）：`ResolveDSparkInjectKvRange` 新用例（建议加在 `csrc/models/deepseek_v4/deepseek_v4_dspark_test.cpp` 内独立 `TEST`，不走 `CheckModelPathOrSkip`）；回归 `DeepSeekV4DSparkTest.ForwardFP8Test`。
- 是否预判需要集成测试：**是**（ADP>1 + DSpark 接受率）；自动化程度：**需人工触发** serving + ACCESS×`dp_idx` 脚本，结果需人工看两 DP 条均 hit 是否同量级。
