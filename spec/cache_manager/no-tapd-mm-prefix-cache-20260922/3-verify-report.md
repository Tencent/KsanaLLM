## 0. Summary Card【必读】
- compile: result=fail
- unit: pass=0 / fail=0 / result=skipped_due_to_compile_fail
- integration: not_run
- 归因（若 fail）：test_infra_issue
- 建议下一步：人工介入（test_infra）。修好 `dpv3_mn_test` 的 Mooncake CMake 缓存后再跑 `ai-verify`。不要回 `ai-go` 改业务代码。

## A. Compile 结果【必填，前置于 Unit】
- 是否通过：否
- 工具链/编译环境标识：`/usr/bin/c++`，构建目录 `/data1/zakwang/git/llm/dpv3_mn_test`，主机 `TENCENT64.site`
- 三个改动翻译单元可以单独编译：`schedule_config_parser.cpp`、`model_input.cpp`、`schedule_config_parser_test.cpp`，退出码都是 0。
- 完整 `make schedule_config_parser_test` 在 CMake 配置阶段失败，进不了链接。报错在 `cmake/vendor_dep.cmake:54`：`dpv3_mn_test/third_party/build/mooncake_store/CMakeCache.txt` 是在 `/data1/zakwang/git/llm/dpv3_mn_build/third_party/build/mooncake_store` 生成的，源目录也不一致。这是构建目录缓存串了，不是语法错误。
- 绕开 CMake、用现有 `link.txt` 重链 `libtorch_serving.so` 和 `bin/schedule_config_parser_test` 之后，测试程序启动失败：

```
./bin/schedule_config_parser_test: symbol lookup error:
libtorch_serving.so: undefined symbol:
_ZN9ksana_llm10ModelInput28PrepareMtpDraftGatherIndicesE...
```

当前源码里没有 `PrepareMtpDraftGatherIndices`。增量重链把新的 `model_input.cpp.o` 和构建树里更旧的目标文件混在一起，so 内部引用了已删除的符号。这次验证改写了 `/data1/zakwang/git/llm/dpv3_mn_test/lib/libtorch_serving.so`，在干净重编之前，这个测试树里的 so 不能当可用产物。

## B. Unit 测试结果【必填；若 A 失败则本节仅写 skipped 状态】
- skipped_due_to_compile_fail
- 未把 `schedule_config_parser_test` 和 `python.tests.test_mm_prefix_cache` 记为通过。编译产物不能加载，本轮单测不计入结果。

## C. Integration 测试结果【视方案而定，未启用则整节写"本次未触发"】
- 本次未触发。`integration_test_requested=true`（Qwen 人工看 prefix 命中），编译未通过，不跑。结果记 `not_run`。

## D. 环境信息【必填，供失败归因参考】
- 容器镜像/环境标识：本机 `TENCENT64.site`，用户 `root`，构建目录 `dpv3_mn_test`。不是独立容器镜像。
- 执行的 commit：`ac40d4b3a1bbde94721da0e978c76e5fd2f2c6fa`，与 `2-handoff-manifest.json` 的 `produced_by_commit` 一致。实现仍在工作区未提交的修改里，验证用的是这份工作区，不是干净检出。
