# flashinfer (vendored subset)

来源：flashinfer-ai/flashinfer，tag v0.6.18（commit `69ff11f`），与 vllm 主线
`requirements/cuda.txt` 钉住的 `flashinfer-python==0.6.18.post1` 同版本。

仅提取 SM120 sparse MLA（DeepSeek V4 sparse attention）子集：

- `main/include/flashinfer/attention/sparse_mla_sm120/**` — kernel 本体
  （header-only，仅依赖 CUDA runtime 头，无 cutlass / flashinfer 框架依赖）
- `main/sparse_mla_sm120/sparse_mla_sm120_decode_dsv4.cu` — decode 入口
  （DSV4 双池：SWA 主池 + 压缩 KV extra 池，两阶段 split-merge）
- `main/sparse_mla_sm120/sparse_mla_sm120_prefill.cu` — prefill 入口
- `main/sparse_mla_sm120/llm_flashinfer_sparse_mla_sm120.{h,cu}` — KsanaLLM
  侧 Invoke 包装（llm_kernels 风格接口 + 非 120a 构建 stub）

上游文件保持原样（含 NVIDIA BSD-3-Clause 版权头，见各文件头部）；本目录的
包装层文件以 Tencent 版权头新增。上游未提取部分（tvm_ffi binding、JIT 体系、
nvfp4 路径、DSV3_2 decode）不在范围内。

dispatch 覆盖（DSV4 decode，page_block_size=64）：NUM_HEADS ∈ {8,16,32,64,128} ×
TOPK ∈ {128,192,256,512,1024}。DSv4-Flash-0731 的 (64,128)（TP1）与 DSpark K=5
的 TOPK=192 特化均在列。

上游演进跟踪：记录本目录对应的 vendor 基点 commit，后续 fix 择优 cherry-pick。
