# GLM-5.3-Flash MTP 参考与验证证据盘点（r8）

文件名保留首次调查日期；当前核对日期 2026-09-18，实现基线 `5383ca9edf02f699ecbacdeff5772f4a360aca93`。本轮依据当前仓库与源码校准并落实简单 Review 防护，没有重新访问上游模型、读取远端 checkpoint 或运行 GPU。

## 当前可复核的仓库证据

| 问题 | 当前证据 | 能支持的结论 |
| --- | --- | --- |
| hidden/decoder | [模型](../../../../csrc/models/glm5_next/glm5_next_model.cpp)、[draft](../../../../csrc/models/glm5_next/glm5_next_mtp_draft_model.cpp)、[CommonModel](../../../../csrc/models/common/common_model.cpp) | 实现采用 norm 后 D 宽、e-first concat、普通 NextN；不是训练数学独立验收 |
| eh_proj TP | [DeepSeek loader](../../../../csrc/models/deepseek_v3/deepseek_v3_weight_loader.cpp)、[GLM loader 测试](../../../../csrc/models/glm5_next/glm5_next_weight_loader_test.cpp) | axis=0 切片、可选转置和对应测试存在；不表示 TP4 collective 已运行 |
| KPOOL 数值/状态 | [wrapper 测试](../../../../csrc/kernels/nvidia/kpool_kernel_wrapper_test.cpp)、[module 测试](../../../../csrc/modules/attention/sparse_mla_indexer_test.cpp) | float64 参考、固定语料、fused 拒绝重算、跨页可见性测试源码存在；无本轮运行结果 |
| KDA context commit | [builder 测试](../../../../csrc/models/kimi_k3/attention_meta/kimi_k3_attention_meta_builder_test.cpp)、[layer 测试](../../../../csrc/layers/nvidia/kda_attention_layer_test.cpp) | canonical line、混合 bucket、多层 FP32/BF16 测试存在；无本轮数值结果 |
| 完整驱动夹具 | [glm5_next_model_test.cpp](../../../../csrc/models/glm5_next/glm5_next_model_test.cpp) | 使用实际 MtpDecoder/模型路径和测试权重；不是实际 checkpoint 完整模型对照 |
| fused 来源 | [kpool_write_tail_kernel.py](../../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/dsa/kpool_write_tail_kernel.py) 顶部归属和固定 URL | 当前源码明确标注参考 SGLang commit，并注明 Ksana 不采用 Hadamard |

## 历史参考的可用性

r6 文档记录过 SGLang commit `95140a7b0c9fc2f87a2a6cf6f6f0df8640a73174`，以及 config→GLM/DeepSeek NextN→LogitsProcessor→worker 的调查链。以下 URL 是恢复调查的固定入口，本轮未联网复核其内容或 SHA：

- [GLM NextN](https://github.com/sgl-project/sglang/blob/95140a7b0c9fc2f87a2a6cf6f6f0df8640a73174/python/sglang/srt/models/glm5_next_nextn.py)
- [DeepSeek NextN](https://github.com/sgl-project/sglang/blob/95140a7b0c9fc2f87a2a6cf6f6f0df8640a73174/python/sglang/srt/models/deepseek_nextn.py)
- [KPOOL reference](https://github.com/sgl-project/sglang/blob/95140a7b0c9fc2f87a2a6cf6f6f0df8640a73174/python/sglang/srt/layers/attention/dsa/kpool_fp8_index.py)

旧 manifest 中的 reference/README.md、check_handoff.py、prepare_test_build.py、math_oracles.py、checkpoint-summary.json、upstream 快照以及 bridge/kpool GPU 报告未被当前仓库跟踪，本机目录也不存在。历史记录里的 SHA 和局部 PASS 没有可随交接校验的 payload；本版删除这些 required_files 和失效执行命令，不伪造或补写历史报告。

旧文档还记录过 /data1/models/GLM-5.3-Flash-30626、45+1 层、NextN 张量数量/dtype、公开/本地 config 一致、H20 bridge 误差与 84 个 JIT 用例。它们保留为历史调查线索，不再作为本轮已核实的 checkpoint 或测试事实。当前本地 C++ 测试中的 Frozen84Cases 名称本身也不是旧报告已经交付的证明。

## D01/D02 当前状态

- D01：**implemented_contract_external_reference_pending**。norm 后 D 宽已在源码实现；独立真实权重 bridge、完整 decoder/head/logits 对照与真实 TP4 collective 的证据仍需交付。
- D02：**test_sources_present_execution_pending**。仓库有 float64 参考和 KPOOL C++ 用例；需在匹配 AOT 的 GPU 上执行 fixed corpus、拒绝重算、module 和可见性测试，记录实际结果及未执行项。

恢复参考时保存固定上游 commit、许可证、实际权重/config 清单与 hash、输入/中间输出、生成命令和比较规则。raw tail/地址/因果可见性要求精确；任意浮点/FP8 输入的误差边界不能由缺失报告或少量固定样例推出。单卡 shard 拼接、源 JIT、C++ AOT、真实 TP collective 和服务 E2E 分别记证据，不互相替代。

本轮增加了 CPU 替身下的实际函数与 CMake 注册验证，详见评审记录；没有新增真实权重/GPU 证据。完整验收项见 [主方案](../1-change-plan.md)，当前可执行测试入口见 [交接](../2-implementation-handoff.md)。
