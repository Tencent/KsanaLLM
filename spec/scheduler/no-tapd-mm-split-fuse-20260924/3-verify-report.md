## 0. Summary Card【必读】
- compile: result=pass
- unit: pass=0 / fail=0 / result=blocked
- integration: not_run
- 归因（若 fail）：test_infra_issue
- 建议下一步：人工介入（test_infra）。不要回 ai-go 改业务代码。

## A. Compile 结果【必填，前置于 Unit】
- 是否通过：是
- 工具链/编译环境标识：`dpv3_mn_build`，`build_dpv3.sh --rebuild`，cmake 跳过，`make torch_serving mooncake_connector` 10s，so=560M，结果文件 `dpv3_mn_build/build_logs/build_result.txt` 时间 2026-09-24 10:47:17。
- 规则：编译通过后才进入 Unit。

## B. Unit 测试结果【必填；若 A 失败则本节仅写 skipped 状态】
- 前置条件：Compile=pass，已执行。
- 覆盖目标：
  - `schedule_config_parser_test`：未运行。`make schedule_config_parser_test`（目录 `dpv3_mn_test`）在 cmake 配置阶段退出码 2，没有任何 gtest 用例启动。
- 失败详情：`cmake/vendor_dep.cmake:54` Mooncake configure failed。`dpv3_mn_test/third_party/build/mooncake_store/CMakeCache.txt` 是在 `/data1/zakwang/git/llm/dpv3_mn_build/third_party/build/mooncake_store` 生成的，源路径也对不上 `dpv3_mn_build/third_party/install/mooncake_pd_v2`。这是测试树缓存路径错误，不是本次 `schedule_config_parser.cpp` / `model_input.cpp` 的编译错误。
- 因此 unit.result=blocked，不记成用例失败，也不记成 compile_error。

## C. Integration 测试结果
- 本次未触发。`integration_test_requested=true`，但单测目标没有跑起来，Qwen2.5-VL 的 T04–T09 不在本阶段自动执行。integration=not_run。

## D. 环境信息【必填，供失败归因参考】
- 容器镜像/环境标识：本机编码环境兼容器验证，`dpv3_mn_build` + `dpv3_mn_test`。
- 执行的 commit：`18c9093540761769a46004695b169a7fba03d14f`，与 `2-handoff-manifest.json.produced_by_commit` 一致。
- 工作区还有未提交改动：`schedule_config_parser.cpp`、`schedule_config_parser_test.cpp`、`model_input.cpp`、`model_input.h`。验证编译的是这份工作区，不是干净的 `18c909354`。
