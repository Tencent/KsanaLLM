# 多模态 split fuse 测试汇总

模型：Qwen2.5-VL-7B-Instruct-17879。金标 GOLD：`split_fuse_token_num=0` 且 prefix cache 关。文本为贪心 `max_tokens=32`。logits 为首 token 的 `top_logprobs=20`，不设阈值。

## 结果

| 范围 | 怎么测 | 结果 | 证据 |
|---|---|---|---|
| 编译 | `dpv3_mn_build` 增量 `make torch_serving` | 通过 | 2026-09-24 10:47，so=560M |
| 窗口函数 | `ClipRefitToTail` / `FirstChunkMRopeElems`，assert 打开 | 通过 | 块 `[80,112)` 保留 12；下一块从源偏移 12 写 28 |
| gtest `schedule_config_parser_test` | `dpv3_mn_test` | 未跑 | Mooncake CMakeCache 生成在 `dpv3_mn_build`，配置失败 |
| 切块 19 条 × SF64 / SF40 / SF16 | 相对 GOLD | 文本 19/19，top-1 19/19 | `runs/20260924_111056`。logprob 最大差 0.1277（B08）；SF40 为 0 |
| 只开 prefix，不切块，19 条 | 每条只发一次 | 文本和 top-1 与 GOLD 一致，`cached=0` | 同上。没有第二次命中 |
| 切块 + prefix，19 条，每条只发一次 | SF64_PC / SF40_PC | 文本和 top-1 与 GOLD 一致，`cached=0` | 同上。剩余长度不够再切 |
| 切块位置 | executor `mm_split_refit` | 通过 | 11:13:08 `win_begin=64 win_end=76 abs_pos=49 dst_in_req=0 kept_tokens=1`。右端无越界 |
| prefix 命中后再切，5 条 | 第二次请求剩余长过一块。SF64_PC / SF40_PC 对 GOLD | 4/5 文本一致；命中长度 5/5 | `runs/prefix_20260924_112446` |
| P02 命中落在图内 | 命中 336，图 `[92,347]` | 下一块从块首写剩余 12 个 token | `win_begin=336 abs_pos=92 dst_in_req=0 kept_tokens=12` |
| P03 两张图 | 命中 96。第一张剩余 12，第二张块内偏移 14 | 位置对。贪心文本与 GOLD 不同 | GOLD「一张白块」，两条切块配置都是「两张白块」。top-1 仍是 `The`，logprob 差 0.1202 |
| Qwen3-VL deepstack 服务 | — | 未跑 | 本机无权重，只改了裁剪代码 |
| DeepSeek-V4.1 服务 | — | 未跑 | 与 Qwen 同一套窗口，验收约定只用 Qwen2.5-VL |

## P03 说明

两条切块配置的文本彼此相同，和 GOLD 不同。首 token 分布是整体平移约 0.12，不是某一个 token 单独偏掉。`kept_tokens` 加总等于两段图像长度，`dst_in_req` 是块内下标。
