---
spec_version: "1"
spec_type: change
status: draft
subdomain: cache_manager
work_type: feature
---

# Mooncake etcd HA 打通 + whl 打包 libetcd_wrapper / ylt 头清单

### A. 工作类型（work_type）

`feature`

### B. 目标（goal）

本目录为相对目标分支新增的需求目录，用于满足 MR spec 检查（新增 `0-clarification.md` + `4-reviews/` 至少一个已跟踪文件）。不保证完整澄清质量。

改动摘要：

```
M	cmake/external/mooncake.cmake
M	python/ksana_llm/global_cache_bootstrap.py
M	setup.py
```

1. **Mooncake Store 打开 etcd HA**（`cmake/external/mooncake.cmake`）：Kunlun store 构建切到 `_mooncake_store_stamp_kunlun_v3` 并置 `STORE_USE_ETCD=ON`；`mooncake_headers` 补 `INTERFACE STORE_USE_ETCD`（`ha_types.h` 的 `ValidateHABackendAvailability` 是编译期 inline 开关，目录作用域传不到下游，否则消费方 TU 会把 `etcd://` 判为不可用）；`mooncake_store_real` 链接列表与 `MOONCAKE_RUNTIME_SHARED_LIBS` 显式带上 Go c-shared 编出的 `libetcd_wrapper.so`（静态归档不传递 `DT_NEEDED`，否则 `dlopen(RTLD_NOW)` 报 undefined symbol）。
2. **外层 TU 的 ylt 头不再依赖 host**：`csrc/global_cache_connector/mooncake_connector.h` 无条件 include 真 store 的 `client_service.h`，该头要 `<ylt/...>`；而 ylt 由 mooncake 子构建 FetchContent 下来、`mooncake_headers` 故意不带 ylt 目录。父工程改为给子构建 `mooncake-common/FindYLT.cmake` 追加 `KLLM_YLT_MANIFEST` 段，由子构建把 ylt 实际头目录写成 `${MOONCAKE_BUILD_ROOT}/ylt_include_dirs.txt`；父工程优先读该清单，缺失时才退化为 `_deps/yalantinglibs-src` 布局探测。日志会打 `ylt include dirs from sub-build manifest:` / `... layout probe:`。
3. **whl 打包补齐 etcd wrapper**（`setup.py`）：`shared_libs` 列表与 `store_root` 相对路径拷贝两处都加入 `libetcd_wrapper.so`，保证 pip 安装后 `libmooncake_store.so` / `mooncake_master` 的 `libetcd_wrapper.so` 依赖能从包内 `ksana_llm/lib` 解析。
4. **HA 部署跳过本地单机 master**（`python/ksana_llm/global_cache_bootstrap.py`）：新增 `GLOBAL_CACHE_SKIP_LOCAL_MASTER=1` 开关，master 集群由外部拉起、客户端经 `etcd://` 寻址时直接早退，不再启动本地 `mooncake_master`。

验证（本机，无 host ylt、干净 `build/` 从零编）：首轮 configure 三个补丁均生效、子构建写出 3 行 ylt 清单、父工程日志显示 `from sub-build manifest`；`mooncake_connector` 依赖文件中 ylt 头 465 个来自 FetchContent、0 个来自 host；`launch_replace_last_token_kernel` 符号为 `T`；wheel 内各库 sha256 与本次构建树一致且含 `libetcd_wrapper.so`、无 `libpd_v2_connector_mooncake.so`；安装后 `import ksana_llm`、`GLOBAL_CACHE_SKIP_LOCAL_MASTER=1` 早退、包内 `mooncake_master` 可加载执行均通过。
