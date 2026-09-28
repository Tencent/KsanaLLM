## 0. Summary Card
- 检索是否命中：否；命中文档数：0
- 关键结论数：5；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档
未检索到相关文档。`ai_docs/` 知识库仅有空的 `OVERVIEW.md`，无 engram、deepseek_v4_1 或 n-gram embedding 相关文档记录。

## B. 关键结论（供 go 编码遵守）
- 非 DS V4.1 模型零影响：所有修改的已有文件均为纯增量 switch/else-if 分支（`csrc/models/base/model_arch.cpp:45-46` 新增 `ARCH_DEEPSEEK_V4_1` 枚举 + `model_instance.cpp:113-115` 新增 `deepseek_v41` else-if），不触碰已有模型路径
- TP 行分片契约：嵌入表按 tp_size 行分片（`csrc/modules/engram/engram_embedding_table.cpp:32-186`），AllReduce 负责重建完整嵌入；`model_comm==nullptr` 时必须返回错误而非静默跳过（`csrc/modules/engram/engram_module.cpp:238-243`）
- 构建约定：engram 测试依赖 Python tokenizer 文件（`KSANA_ENGRAM_TEST_MODEL_DIR` 环境变量或默认 `/home/yancyliu/models/DeepSeek-V4.1-Flash/tokenizer.json`），无此文件时 GTEST_SKIP
- [design 补充] 模块化架构：EngramModule 使用 PIMPL 封装，与模型层通过配置对象 + EngramLayerWeights 解耦。生命周期 API（Init → AddLayer → SubmitStep → ApplyLayer → EndStep）由 DeepSeekV41Model::LayerForward 完整驱动
- [design 补充] 权重加载双路径：(a) 小权重（q_weight/k_weight/wkv）走正常 weight registry → CopyToDevice；(b) 大权重（~100GB embed/scale）通过 `DeepSeekV41WeightLoader::FilterWeightNames` 过滤后独立走 mmap → `SafetensorMmap::CreateTensorView`（零拷贝）

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）
- 缺口：enram gate 的 layernorm_eps 值来源 — 假设：取 `config.rms_norm_eps`（默认 1e-6）即为正确值 — 影响：若 Python 参考端用不同 eps，gate 输出会有微小数值差异，可能导致精度对比测试失败
- 缺口：enram layer 1 和 layer 14 是否完全复用同一嵌入表（含相同 TP 分片） — 假设：是，按 safetensors 文件名匹配规则，同一文件包含两个 layer 的权重 — 影响：若不同 layer 需不同分片策略（如 1 层需 TP、14 层不需），需要额外配置区分

## D. 供 review 核对的约束清单
- 非 DEEPSEEK_V4_1 模型加载时，engram 模块构造函数和 Init/AddLayer/SubmitStep/ApplyLayer 均不得被调用
- TP > 1 时，AllReduceInPlace 不得在 model_comm==nullptr 时静默跳过
- compressed_tokens 的 data() 指针在 step_requests 使用期间不得因 push_back 重分配而悬垂
- EndStep 后 hash_caches_ 必须清空（防止长期运行 session 内存累积）
- 析构函数中 prefetch_done 必须排空（wait_for 5s）以防止 worker 线程写入已释放的 gather buffers
- [design 补充] LayerForward 中 EndStep 必须通过手动 Status 变量（而非 STATUS_CHECK_RETURN 宏）确保即使在 ApplyLayer 失败时也被调用
- [design 补充] SubmitStep 历史 token 压缩必须在主 token 之前执行，防止 push_back 重分配导致 step_requests 中指向 compressed_tokens 的指针悬垂
- [design 补充] engrain embed/scale 权重必须从正常 CopyToDevice 路径彻底移除（FilterWeightNames 级别过滤），否则 ~200GB 数据将 OOM