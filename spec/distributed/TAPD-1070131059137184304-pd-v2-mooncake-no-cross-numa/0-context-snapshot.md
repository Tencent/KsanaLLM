## 0. Summary Card【必读】
- 检索是否命中：是；命中文档数：4（另有代码调研与 review 补充，无新 ai_docs 专条）
- 关键结论数：7；待确认缺口数：2
- 最近一次更新阶段：design

## A. 检索到的相关文档【clarify 起草，design 可追加】
- `ai_docs/modules.md` — 相关原因：子域划分真源 — 结论摘要：Mooncake connector / transfer / 多机通信归 `distributed`
- `ai_docs/code_wiki/9. PD分离与全局缓存.md` — 相关原因：pd_v2/mooncake 组件表 — 结论摘要：`HostStagePool` 是 prefill 侧主存 slot 池，供对端 RDMA 写入控制面暂存；与 Mooncake Store 全局 cache 分层正交
- `ai_docs/code_wiki/9.1. Prefill与Decode分离.md` — 相关原因：pd_v2 协议级协调 — 结论摘要：`BootstrapPdV2Connector` dlopen 后端 `.so`；本单改的是 Mooncake 后端 so / 其依赖 pin，不改调度协议
- `ai_docs/code_wiki/12.1. 配置体系与部署构建.md` — 相关原因：第三方依赖引入 — 结论摘要：`cmake/external/mooncake_tent.cmake` 是 pd_v2 TENT 的独立 Mooncake 构建，与全局 cache 用的 `mooncake.cmake` 分开
- `csrc/pd_v2/mooncake/mooncake_engine_connector.cpp` + `engine_tent_wrapper.cpp` — 相关原因：Init 调用方与 stage 注册 `[design 补充]` — 结论摘要：Decode `tx_pool_` / Prefill `stage_pool_` 失败均中止启动；随后 `registerLocalMemory(..., "cpu:0")`，不感知 NUMA

未列入：`9.2. 全局缓存与LinUCB路由.md`（Mooncake Store / LinUCB，与本单 TENT RDMA 路径低相关）；`12. 部署配置与使用.md` 里的 `numactl` 只约束编译进程绑核，不是运行时 RDMA NUMA 策略。`docs/technology/design/pd_v2_control_stage.md` 在 `host_stage_pool.h` 被引用，仓库内未找到该文件。

## B. 关键结论（供 go 编码遵守）【必填】
- pd_v2 TENT Mooncake 必须与全局 cache 的 Mooncake pin（`cmake/external/mooncake.cmake`）分开，只改 `mooncake_tent.cmake` 的 `PD_V2_MOONCAKE_REF`
- `HostStagePool` 是控制面 RDMA 写入的 host 暂存池；页落在错误 NUMA 会增加跨节点访问，但 wiki 未规定必须绑 NUMA0
- 连接器以 dlopen 插件加载，缺 `mlx5` 等传输符号会在运行时 `undefined symbol`，不是编译期必现
- Decode/Prefill 两条 `HostStagePool::Init` 失败都会中止 connector 启动；`mbind` 必须保持非致命 `[design 补充]`
- 直编 `host_stage_pool.cpp` 的 gtest（`pd_v2_host_stage_pool_test` / `pd_v2_engine_connector_fake_test`）必须 `LIBS numa` `[design 补充]`
- 新 Mooncake pin 的 `tent_metrics` 是 shared 产物，`pd_v2_connector_mooncake` 需要链接 `.so` 并提供 metrics 目录 RPATH `[review 补充]`
- `strict_local_numa` 默认不启用；KsanaLLM 必须在 Mooncake `TransferEngine::init` 前设置 `MC_STRICT_LOCAL_NUMA=1` `[review 补充]`

## C. 待确认缺口（ai_docs 未覆盖，凭经验假设的点）【必填】
- `HostStagePool` 目标 NUMA 是否应从 HCA/配置推导 — 假设：本轮仍绑 node0 — 影响：若 HCA 在其它 NUMA，strict 模式下可能 hard-fail `[review 补充]`
- H20 压测是否仍存在跨 NUMA 宕机 — 假设：启用 `MC_STRICT_LOCAL_NUMA=1` 后由 Mooncake TENT 拒绝跨 NUMA fallback — 影响：若压测仍失败，需要回到 node/HCA 绑定策略 `[review 补充]`

## D. 供 review 核对的约束清单【必填】
- 不改 `cmake/external/mooncake.cmake`（全局 cache Mooncake）
- 不改 pd_v2 调度 / PeerSelector / KvDispatcher 协议语义
- `HostStagePool::Init` 的 `mbind` 失败不得变成 Init 失败（Decode `tx_pool_` 与 Prefill `stage_pool_` 同等约束）
- 社区官方 tag 合入前保持 FIX pin；合入后切回官方 ref 是后续工作，不在本单验收
- 不恢复 `cmake/patches/*.patch` 的 cmake apply 循环，除非 pin 被证明缺 0001/0002 `[design 补充]`
- `pd_v2_connector_mooncake` 链接保留 `mlx5`；上述两个直编 pool 的 test 保留 `numa` `[design 补充]`
- `EngineTentWrapper` 与 `ExecutorTentWrapper` 在 `TransferEngine::init` 前都必须启用 `MC_STRICT_LOCAL_NUMA=1` `[review 补充]`
- `PD_V2_MOONCAKE_SOURCE_DIR` 已存在时必须校验实际 HEAD 等于 `PD_V2_MOONCAKE_REF`，不能只依赖 stamp 重建 `[review 补充]`
