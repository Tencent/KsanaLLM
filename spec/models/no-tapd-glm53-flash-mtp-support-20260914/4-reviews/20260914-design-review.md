# GLM-5.3-Flash MTP 设计评审与实现对齐（r8）

文件名保留初次评审日期。当前更新于 2026-09-18，核对 GLM53FlashMTP 的 `5383ca9edf02f699ecbacdeff5772f4a360aca93`。本文取代 r6 的当前结论；历史讨论可通过 Git 版本追溯，meta.status_history 中的旧条目只作为历史事件。

此前 r7 对齐结论（历史）：主要实现已经存在，旧设计中的阶段传递、KDA 范围、KPOOL 路由和交接状态明显过时。文档改为描述当前代码，同时保留 G01–G06，不把未实现的防护降格为“已解决”。该次只改文档，未修生产代码或执行 GPU 验收。

## r7 团队 AI Comment 的核对（历史，当前修复状态见后文）

用户提供的 Comment 包含三项可由当前源码验证的冲突：

| Comment | 核对结果 | 本轮处理 |
| --- | --- | --- |
| 不变量 14 要求 is_mtp_draft、run_mode 不变，而实现直接赋值并移除 DSv4 守卫 | 属实；全仓 csrc 无 is_mtp_draft，Parse 直接写现有字段 | 修订为当前 run_mode 方案，解释 DSv4 配套变更；跨模型回归仍为 G05 |
| 不支持多 NextN 却没有启动拒绝，只建 lower 层，后续缺层 Status 被忽略 | 属实；构造单层与 lower/upper 轮换不匹配，驱动不检查 ForwardLayer Status | 明确单层使用范围；G01/G03 保留代码缺口，不能用文档修订关闭这一部分 Comment |
| “生产代码未改”“状态不标为已实现”与 MR 同时包含实现冲突 | 属实；基线包含模型/kernel/metadata/test 改动 | 更新基线和 r7 状态为 developing；实现存在、验证未完成分别陈述 |

阶段方案的允许偏离依据是实际依赖链：builder 持有配置引用，Parse 更新字段即可向 Kimi 传递阶段；此前 DSv4 builder 实际读到固定 main，现在传入 kNextN 后移除旧门控，使 C4 准备继续执行。该依据解释代码选择，但不是 DSv4 全路径/并发已验证的证据。

## r6 → r7 差异台账（历史）

| 范围 | r6 陈述 | 当前代码与修订 |
| --- | --- | --- |
| decoder | 新建专属 Glm5NextMtpDecoderLayer | 复用 Glm5NextDecoderLayer，按层号切普通 RMSNorm+Add 与 mHC |
| hidden | norm 后 D 宽 | 保留；已有模型构造配置、外部缓冲与保存路径 |
| 阶段 | 新增作用域 is_mtp_draft，保留旧 run_mode | Parse 直接写 run_mode，不恢复；DSv4 C4 同步调整 |
| KDA | target {1,P}、kernel/AOT 不改 | 非 context 保持 {1,P}；context 允许 1..P，chain 最终 commit 到 line 0；kernel/wrapper/AOT 已改 |
| KPOOL | paged assemble+分段 scatter、九字段、B*ceil(P/C) tail backing | paged 多 token 使用三列 write plan+fused kernel；flash 保留九列及 B 行 tail backing |
| layer 参数 | 显式 q_seq_len 与 layer 校验 | module 根据 bucket 传 plan，layer 根据 token/batch 比值得到 N；builder 负责长度保证 |
| AOT | 不新增多 token kernel、不改 ABI | 新增 fused key/参数/PTX 校验；TS=4..9、15 个 fused 组合；KDA COMMIT=0/1 |
| 错误处理 | 完整 Status/RAII/failed/Stop/fatal | 仅已有 host state guard 与正常流程清理；完整协议未实现，G03 |
| 准入/公共入口 | 单层/组合启动拒绝，公共非 main 拦截 | 没有 GLM 完整准入和专用入口拒绝，G01/G02/G04 |
| H2D | 驱动新增末次上传 barrier | builder 沿用事件，gather 另行上传；没有所述专用 barrier，G05 |
| 参考与验证 | reference 已随交接交付、局部 H20 PASS | 当前目录没有参考文件/报告；测试源码存在，当前基线运行证据未交付，G06 |
| 交接 | 从零执行 S0–S6，ready_for_implementation=true | 基于现有实现继续审查和验证；handoff purpose=review_and_validation，验证为 false |

## 可追溯源码

- [模型与投影](../../../../csrc/models/glm5_next/glm5_next_model.cpp)：CreateLayers、Glm5NextDecoderLayer、Glm5NextMtpLayer；[draft](../../../../csrc/models/glm5_next/glm5_next_mtp_draft_model.cpp) 按区间轮换并返回缺层 Status。
- [Parse](../../../../csrc/models/base/model_input.cpp)、[Kimi builder](../../../../csrc/models/kimi_k3/attention_meta/kimi_k3_attention_meta_builder.cpp)、[DSv4 builder](../../../../csrc/models/deepseek_v4/attention_meta/deepseek_v4_attention_meta_builder.cpp)：当前阶段传递和 KDA/C4 行为。
- [MTP driver](../../../../csrc/runtime/speculative/mtp/mtp_decoder.cpp)、[adapter](../../../../csrc/runtime/speculative/mtp/mtp_decoder_adapter.cpp)：Status 消费、手工回挂/cleanup 和 Wait/Notify 边界。
- [KDA wrapper](../../../../csrc/kernels/nvidia/kda_kernel_wrapper.cpp)：COMMIT=0/1 按变体构造精确业务参数；[KDA layer 测试](../../../../csrc/layers/nvidia/kda_attention_layer_test.cpp) 含多层/不同状态 dtype 的 commit 对照。
- [KPOOL builder](../../../../csrc/models/glm5_next/attention_meta/glm5_next_attention_meta_builder.cpp)、[paged layer](../../../../csrc/layers/nvidia/paged_sparse_mla_indexer_layer.cpp)、[fused kernel](../../../../3rdparty/LLM_kernels/csrc/kernels/nvidia/others/sglang/main/dsa/kpool_write_tail_kernel.py)：每请求计划、全 raw tail 保存、闭合 pool 压缩。
- [配置解析](../../../../csrc/configure/schedule_config_parser.cpp)：通用 K/NextN 处理与 MLA block size；未新增 GLM 多层/prefix/CPU embedding 的完整准入。

## r7 文档校准验证结论（历史）

本次按当前源码逐项核对，并检查 8 份文档的链接、结构、manifest 哈希与状态一致性。未运行 C++ 构建、CUDA/AOT、GPU 单测、真实 checkpoint 或服务性能测试。旧 20,800 组 CPU 模拟、84 个 H20 source 用例和 bridge 数字的原始报告不在当前仓库，不能作为本轮结果。

文档层面的陈述冲突已校准。多 NextN 层错误路径、Status 丢失及其他 G01–G06 仍需后续代码/运行证据闭环；本记录不作“功能验收通过”或“全部 Review 已解决”的结论。

## r8 简单 Review 修复（2026-09-18）

用户授权对实际成立且不复杂的意见直接修复。本版基于 5383ca9e 的工作区，未提交、未推送；MR 最新 b7460f0c 仅有生成器 scratch 兼容改动，已抓取但本轮不覆盖该文件。

| 评论/问题 | 本地处理 |
| --- | --- |
| 1032372314：一页 buffer 使用 loc=64 | 改为 loc=0，地址落在已分配的第一页；问题原已存在于 base |
| 1032420339：多 NextN 构造/轮换不一致 | K>0 的 GLM 构造在 InitRunConfig 前要求恰好一层，补多层负向测试；G01 代码已修、运行待验证 |
| 1032460230/1032465173/1032450231/1032392147：paged 分流契约 | 保留当前分流，layer 在 kernel 前检查 batch、整除、N、互斥指针、dtype、plan 行列；增加正反例 |
| 1032392148/1032402042：stride 和 GetKpool 指针 | wrapper 检查 stride/ring/必需指针；module 检查 shared 和 per-bucket KPOOL metadata |
| 1032465174/1032407148：metadata 容量 | seq-lens 使用 runtime.max_step_token_num；KDA state/group/commit/offsets 使用 runtime.max_batch_size，在本 bucket 首次 H2D 前检查；没有用 cursor 的 GetElementNumber 冒充容量 |
| 1032475038/1032440205：测试覆盖与 skip | CMake 注册模型 K=0/1/2/5、module K=1/2/5 独立进程；支持架构上缺 KPOOL 必需 artifact 改为失败 |
| 1032475039 及低优先级测试建议 | 不再把 fixture shape 放大超实际 allocation，按错误消息检查 slot/capacity/block 三类失败；跨 bucket 读取改从共享 backing 开始；APE 必须命中两个预期权重，补 hc_ffn/shared_head.head 过滤样本 |
| 1032440204/1032392149/1032480090：接口注释 | 补 commit 数组长度/物理行/nonnull ABI、BF16 score/FP32 APE/stride 单位与 Parse mode 生命周期 |

未修改：完整 MTP Status/cleanup/waiter/fatal 协议（G03）、公共非 main 入口/hidden 宽度防护（G02）、其余配置组合准入（G04）、DSv4/DSpark 阶段与 H2D 行为（G05）。这些需要独立设计或运行证据；不是在当前路径散加 return 就能解决。已确认的误报不采纳。

本轮验证：

- 实际 GLM 构造函数在 base-class 替身下，6 组 K/NextN 数量组合通过：非法 MTP 在 InitRunConfig 前拒绝，K=0 保存配置不变。真实模型负向用例仍待 CUDA 环境执行。
- 实际 KPOOL wrapper 源码在 CUDA 调用替身下，15 组 (P,N) 的参数表、artifact key、scratch 参数和空 batch 行为通过；非法 stride/ring/指针在 dispatch 前拒绝。
- 实际 layer validator 与新增 metadata 测试体经 C++ 编译并运行，合法单/多 token 和错误 batch/整除/计划指针/列数用例通过。
- 实际 seq-lens/KDA builder 函数在有容量检查的 CPU Tensor 替身下经 ASan/UBSan 执行，900 组 seq-lens、84 组 KDA 容量用例通过；溢出路径不提交拷贝。
- 实际两个 CMakeLists 在简化构建环境加载，7 个独立测试调用及 K 值验证通过；执行文件为替身，未将其算作模型测试 PASS。
- KPOOL 测试源码经 CUDA/gtest 替身语法编译，存在原有 scalar 双花括号 warning，无编译错误。文档链接/结构、manifest 哈希及 git diff --check 通过。

本机 macOS arm64 无 nvcc；完整 CUDA 构建、GPU/AOT、端到端、性能与新多层拒绝模型用例的真实执行未完成。CPU/源码验证不能代替这些结果。
