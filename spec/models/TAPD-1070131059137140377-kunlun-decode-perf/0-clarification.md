---
spec_version: "1"
spec_type: change
id: "1070131059137140377"
status: reviewing
subdomain: models
cross_subdomains:
  - cache_manager
complexity: L
work_type: perf
---

# [perf] 昆仑芯 Qwen3-14B decode graph-opt（dummy page / XPU graph / Fast BFP16）

> 复杂度声明：主改 `csrc/models/`（decode graph / model_input H2D）+ 跨 `cache_manager`（dummy page 0），并触及 kunlun kernels/layers 与 configure parser，按「跨子域」定为 L。
>
> 本文档为**回溯补充**：代码已在 `KsanaLLM` 分支 `perf/kunlun-xpu-graph-opt-rebase` 落地（4 笔功能 commit 之后还有 spec 评审、BindAtb 测试与 graph TU 拆分），相对 MR 基线 `965048b8`。澄清素材来自会话压测与 `docs/kunlun_mr1_rebase_plan.md`；与 plan 有出入处以实际 tree 为准。
>
> TAPD 单：[story 1070131059137140377](https://tapd.woa.com/tapd_fe/70131059/story/detail/1070131059137140377)（workspace `70131059`，与 DSv4 parser / PD scheduler 同项目）。本单描述昆仑芯 **Qwen3-14B decode 性能 MR1**，不是 prefix cache（MR2）、不是 xgrammar/reasoning parser。

### A. 工作类型（work_type）【必填，先于目标】
`perf` — 性能优化（吞吐/时延/资源，默认不改对外 OpenAI 语义）
（交叉动机：dummy page 0 / int64 slot / 冻结 graph `max_context_len` 是正确性前提，主类型仍定 perf；prefix 本 MR **关闭**）

### B. 目标（goal）

在昆仑芯 XPU、KsanaLLM serving、**Qwen3-14B、TP=1、graph ON、build-ahead ON、prefix OFF、`split_fuse_token_num: 0`** 的合同负载下，把 decode 稳态吞吐做到与 xSGLang Fast BFP16 同档并略高，同时消除 graph replay 乱码（dummy page / 冻结 `max_context_len`）。

已落地四笔（不可再拆进 NVIDIA / DSv4 / prefix MR）：

1. **正确性**：device block 0 作 PagedAttention dummy page（对齐 xsglang page 0）；slot 用 int64；XPU graph 下 `max_context_len` 冻在 `max_position_embeddings_`；build-ahead H2D 等 compute record。
2. **Graph 范围**：TP=1 decode graph 录 embed + layers + lm_head；TP>1 仍只录 layers。
3. **Decode H2D**：未变 `block_table` 跳过 H2D；ATB pack 一次 H2D；同页 `XpuAddOneI32/I64`；去掉 full-graph replay 后 host `StreamSynchronize`。skip/AddOne **假定** `enable_auto_prefix_cache: false`。
4. **Fast BFP16 Linear**：yaml `setting.global.use_fast_bfp16_fc: true`（昆仑默认 true）同时注入 `USE_FAST_BFP16_FC` / `KSANA_USE_FAST_BFP16_FC` / `XSGL_INTERTYPE_BFP16`；关闭时必须 `unsetenv("XSGL_INTERTYPE_BFP16")`（`getenv != nullptr` 即开，写成 `"0"` 仍当开）。并 skip 无用 decode `kv_list`/H2D wait。

合同负载与对照（`bench_compare/run_ksana_bench.sh`，`PROMPT_NUM=440`，`DEVICE=4`，`ALLOW_TILING=1`，**不要** `ENABLE_XGRAMMAR=false`）：

| 场景 | tok/s | 备注 |
|---|---:|---|
| Ksana 关 Fast BFP16 | ~843–845 | 对齐 xSGLang IEEE |
| xSGLang Fast BFP16 | 1443.5 | `20260827_143639_same_ksana_440_dev4` |
| Ksana Fast BFP16 + INTERTYPE（yaml 注入口径） | **约 1490–1500** | 相对 xSGLang **+3% 量级**；对外不要钉死单轮 1496 |

范围边界：

- 不打开 prefix cache（MR2）；不往 git 摊 `3rdparty/infer_ops`；不改 `cmake/kunlun.cmake`
- 不把 `enable_xgrammar: false` 写进可发布 yaml
- 不改 NVIDIA humming / GDN / DSv4 全局 cache
- TAPD 合入用网页关联，commit 可不写 `TAPD:` trailer

**在昆仑 TP=1 + graph + prefix 关的 Qwen3-14B 440 并发下，decode 吞吐达到 xSGLang Fast BFP16 同档（约 1490–1500 tok/s），graph 路径无乱码，yaml 可单独打开 Fast BFP16。**
