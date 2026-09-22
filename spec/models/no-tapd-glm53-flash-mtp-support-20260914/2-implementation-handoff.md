# GLM-5.3-Flash MTP：实现审查与验证交接（r8）

当前已有实现，基线为 `5383ca9edf02f699ecbacdeff5772f4a360aca93`。本版包含该基线上的未提交 Review 小修复；本交接用于继续审查剩余代码缺口和补运行证据，不再要求从 r6 的 S0–S6 重新实现。范围和行为以 [1-change-plan.md](1-change-plan.md) 为准；状态 developing，implementation_verified=false。

## 1. 接手时先核对

阅读 [上下文](0-context-snapshot.md)、[主方案](1-change-plan.md)、[评审差异](4-reviews/20260914-design-review.md) 与 [manifest](2-handoff-manifest.json)。保留当前实际路线：norm 后 D 宽 hidden、复用 decoder、直接 run_mode、context commit、paged fused KPOOL。

从仓库根执行以下文档/源码快照校验，不依赖缺失的 reference 工具。required_files 相对本需求目录，source_dependencies 相对仓库根；manifest 不对自身做哈希，避免循环依赖。HEAD 已变化时先核对相关代码漂移，不据此回退新实现。

```bash
python3 - <<'PY'
import hashlib
import json
import subprocess
from pathlib import Path

root = Path.cwd()
spec = root / 'spec/models/no-tapd-glm53-flash-mtp-support-20260914'
m = json.loads((spec / '2-handoff-manifest.json').read_text())
errors = []
for key, base in [('required_files', spec), ('source_dependencies', root)]:
    for item in m[key]:
        path = base / item['path']
        if not path.is_file():
            errors.append(f'missing: {path}')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            errors.append(f'hash changed: {path}')
head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
print('recorded implementation baseline:', m['baseline_commit'])
print('current HEAD:', head)
print('\n'.join(errors) if errors else 'manifest files and hashes match')
raise SystemExit(bool(errors))
PY
```

## 2. 实现复核重点

| 范围 | 当前应核对的行为 | 后续工作 |
| --- | --- | --- |
| 模型/hidden | 单 NextN，D 宽 norm 后 history，e-first 投影，TP axis=0，专用 draft 入口 | G01 单层准入已修待运行；G02 公共入口/宽度保护，真实权重参考 |
| 阶段 | Parse 写 run_mode；Kimi kNextN 跳过 KDA；DSv4 C4 配套不再按 main 门控 | G05 跨模型、阶段往返和事件依赖验证 |
| KDA | context 读 line 0，多 token 最后 commit；verify 读 A-1、保留 checkpoint | COMMIT=0/1 AOT，混合 bucket、多层 FP32/BF16 验证 |
| KPOOL | flash assemble/scatter、单 token decode、多 token fused；R=3+P | P/E 全范围、混合 bucket、raw tail、拒绝重算/可见性、AOT |
| 驱动/配置 | host state guard、每步清空采样结果；单层已检查，没有完整失败协议或其余统一 GLM 准入 | G03/G04 单独修复并增加针对性测试 |

G01–G06 的完成条件只在主方案维护。尤其不能用改文档关闭多层缺失或 Status 丢失；也不能再要求实现恢复已被替代的 is_mtp_draft/九列 paged scatter。

## 3. 在 CUDA 验证环境构建

本轮小修复和 CPU 替身验证在 macOS arm64 完成，未执行以下命令。后续使用目标机器已确认的 CUDA/SM90a、PyTorch、FlashAttention、DeepGEMM 和工程依赖配置，在独立构建目录开启 WITH_TESTING 与 WITH_STANDALONE_TEST；基础配置方式沿该机器可用的项目构建配置。不要使用已经缺失的 prepare_test_build.py，也不要凭本地文档假定远端 build/CMakeCache 存在。

已有可用 CUDA 构建目录后，将 glm_mtp_build 指向它。以下默认名仅为示例；`--target help` 和 `ctest -N` 用于确认配置确实产生所需目标。

```bash
glm_mtp_build=build-mtp-tests
cmake --build "$glm_mtp_build" --target help
ctest --test-dir "$glm_mtp_build" -N
cmake --build "$glm_mtp_build" --target \
  glm5_next_model_test glm5_next_weight_loader_test glm5_next_config_parser_test \
  glm5_next_attention_meta_builder_test kimi_k3_attention_meta_builder_test \
  module_sparse_mla_indexer_test module_kda_test \
  kpool_kernel_wrapper_test kda_kernel_wrapper_test moe_layers_test \
  mtp_decoder_adapter_test schedule_config_parser_test cache_layout_test -j4
```

模型/builder/module 测试还受 WITH_CUDA、ENABLE_DEEPSEEK_DEEPGEMM_FLAG 等条件控制；KDA/KPOOL wrapper 测试受 HAS_SM90/HAS_SM90A 控制。KdaAttentionLayerTest 通过 NVIDIA test glob 编入 moe_layers_test，没有独立 kda_attention_layer_test target；当前也没有 mtp_decoder_test target。

P 为 process-static。模型/module fixture 钉死 K=5（同 batch 混合接受）；K=0 在同一进程改 `mtp_step_num` 后构造，不重建 Environment。K 矩阵由 builder/wrapper 覆盖。

```bash
ctest --test-dir "$glm_mtp_build" --output-on-failure -R \
'^(glm5_next_weight_loader_test|glm5_next_config_parser_test|glm5_next_attention_meta_builder_test|kimi_k3_attention_meta_builder_test|kpool_kernel_wrapper_test|kda_kernel_wrapper_test|module_kda_test|mtp_decoder_adapter_test|schedule_config_parser_test|cache_layout_test)$'

GTEST_FILTER='KdaAttentionLayerTest.*' \
  ctest --test-dir "$glm_mtp_build" -V -R '^moe_layers_test$'

ctest --test-dir "$glm_mtp_build" -V -R \
'^(glm5_next_model_test|module_sparse_mla_indexer_test)$'
```

测试框架返回成功仍要查看 GTEST_SKIP 和实际用例数：缺 GPU/FlashAttention 导致的跳过不能算本需求验收成功；KPOOL wrapper 在支持架构上缺必要 artifact 已改为 ASSERT 失败。

AOT 至少核对 KPOOL decode/assemble/scatter 的 TS=4..9，fused 的 15 个 (P,N) 组合，以及当前模型需要的 KDA COMMIT=0/1、dtype/head 配置。生成器参数/PTX 检查不等于 GPU 数值验证。旧 kernel 包缺新 key 时要重新构建/取得匹配包，不把跳过生成当成 artifact 已存在。

## 4. 补独立参考、E2E 与性能

[参考调查](4-reviews/20260914-reference-investigation.md)列明当前缺少的外部证据。现有 full-driver fixture 用测试权重，不能替代真实 checkpoint 的 target/draft hidden、projection、decoder、head/logits 比较；TP shard 测试也不能代替四卡 collective。后续恢复参考时记录上游 commit、实际权重/config hash、生成命令与比较判据，不从 r6 的缺失文件推断已有结果。

T09 使用相同 checkpoint、输入 token IDs、greedy、最大输出长度和运行参数，关闭 prefix cache、CPU embedding、CUDA graph 及其他 speculative decoder；K=0 与 K=1 比较完整生成 token ID 序列，K=5 同批覆盖。包含分块 prefill、短 context、跨 pool/page、不同接受数。K 切换重启对应实例，并记录 K=0 回退；只操作本任务实例。

T10 保留 K=0/1/5 × 并发 1/8/32/128 主表，建议输入长度 128/2048、输出上限 256，固定请求集，warmup 后至少 3 次测量。记录实际调度 batch、每请求 TPS、TPOT、TTFT、总吞吐、接受数分布、显存、可分配 KV blocks 和波动。客户端并发不等于实际 batch；失败/OOM 原样记录，性能只统计正确性通过的配置，不预设加速。

报告至少包含 HEAD、权重/配置/artifact 标识、命令、硬件、实际执行/通过/失败/跳过数。T09 记录首个 token 差异与异常；T10 记录原始测量及建议开启区间。G03 失败协议尚未实现，不能报告 T12 已通过。

## 5. 本次交接结果

已完成 r8 文档与基线加本地补丁对齐，去除缺失 reference 文件作为当前依赖，修正 manifest。本版另有未提交代码补丁：单层准入、KPOOL 输入/stride/容量防护、KDA metadata 容量防护、测试修正及独立进程注册。待后续处理的是明确的代码缺口和运行验收；本交接不表示服务已部署、性能已达标或合入检查已完成。
