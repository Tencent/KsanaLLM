# GLM-5.3-Flash MTP 上下文快照（r8）

更新日期：2026-09-18。核对分支 GLM53FlashMTP，实现基线 `5383ca9edf02f699ecbacdeff5772f4a360aca93`。此前 r7 完成文档对齐；r8 在该工作区继续完成已授权的 Review 小修复，代码和文档尚未提交。主要实现已在 ab308585、0024e524、5383ca9e 中提交，不能再按“生产代码尚未修改”的 r6 计划从零执行。

## 当前阅读入口

- [1-change-plan.md](1-change-plan.md)：实现调用链、状态/容量公式、T01–T12 和 G01–G06。
- [2-implementation-handoff.md](2-implementation-handoff.md)：继续审查、构建和补证据的方法。
- [2-handoff-manifest.json](2-handoff-manifest.json)：文档和所依赖源码的实际 SHA-256；基线变化时重新核对，不机械回退代码。
- [评审记录](4-reviews/20260914-design-review.md)：历史方案偏差与团队 Comment 的处理。

## 已确认实现

| 范围 | 当前做法 |
| --- | --- |
| 模型 | Glm5NextDecoderLayer 按骨干/NextN 分 mHC 与普通 RMSNorm+Add；NextN 为 MLA/DSA+MoE |
| hidden | K>0 保存 norm 后 D 宽全 token hidden，容量 max_step_token_num*D；draft 不 squeeze |
| bridge | enorm(e)、gather+hnorm(h)、e-first concat、axis=0 分片 eh_proj、AllGather |
| 驱动 | 直接 draft interface、norm 后保存、LmHeadPost；每步取走采样结果后清空 |
| 阶段 | Parse 直接写 builder_config.run_mode；Kimi 在 kNextN 时跳过 KDA；DSv4 C4 不再用 kMain 门控 |
| KDA | context E=1..P 读 line 0，多 token 最终状态 commit 回 line 0；非 context E∈{1,P} 读 A-1 |
| KPOOL | flash assemble→remainder scatter；paged E=1 decode-update；E>1 fused 写全部 raw tail→压缩闭合 pool |
| metadata | paged 一请求一行 write plan，write_loc 容量 B×ceil(P/C)；flash tail 容量 B；独立 plan cursor |
| AOT | KPOOL TS=4..9、15 个 fused (P,N) 组合；KDA COMMIT=0/1 参数表与 key 同步 |

本范围内 P=K+1，process-static，R=C-1+P。K=0/1/5 对应 P=1/2/6、R=4/5/9。GLM MLA 解析后的 block_token_num=64，不能按 YAML 默认 16 推导地址。

## 尚未闭环

- G01：代码已修。K>0 时模型构造要求恰好一个 NextN；已加负向测试，真实构建/运行待完成。
- G02：公共非 main 入口和错误 hidden 宽度没有旧方案承诺的防护。
- G03：Status/异常/Wait 失败与 cleanup 协议不完整；host state guard 不等于完整失败恢复。
- G04：单层已检查；prefix/CPU embedding 等其余边界仍未由统一配置校验实现。
- G05：DSv4 阶段兼容和 MTP metadata/gather 上传同步待运行验证；无 MTP 专用末次 H2D barrier。
- G06：当前基线 GPU/AOT、真实权重参考、TP4、服务 E2E、性能和重启回退报告未交付。

## 证据与环境

仓库有 C++ 测试源码，含实际 MtpDecoder 夹具及 KPOOL/KDA 数值/状态用例；没有本轮 GPU 运行报告，不能填写 GPU PASS。reference/README.md、工具、上游快照和 golden/report 均未跟踪且不在当前目录，r6 哈希清单不可直接执行。详见 [参考调查](4-reviews/20260914-reference-investigation.md)。

本次在 macOS arm64 核对，无 nvcc。旧文档的 H20、TP4、/data1/models/GLM-5.3-Flash-30626、build/glm53flash.yaml 和 CUDA 构建参数是历史环境线索，未作为当前服务状态核实。后续在 GPU 环境重新记录代码、权重、配置和 artifact 标识。

新增 KPOOL 输入/stride/seq-lens 与 KDA metadata 容量检查；修复一页测试 loc=64 越界、APE 测试空跑、fixture 非法 shape 和跨 view 读取。模型/module fixture 钉死 K=5，K=0 同进程覆盖；KPOOL required artifact 缺失改为失败。

CPU 验证：6 组实际构造函数准入、15 组实际 wrapper dispatch、实际 layer validator 正反例、900 组 seq-lens/84 组 KDA capacity（ASan/UBSan）、7 个 CMake 测试进程注册通过。均使用替身依赖，不等于 CUDA/GPU 验证。

状态为 developing，已有实现且有明确未完成项；implementation_verified=false。r8 替代 is_mtp_draft、paged 分段 scatter、KDA/AOT 不改等旧约束；完整 fatal 协议和配置防护尚未实现，不能通过修订文档将其标成已完成。
