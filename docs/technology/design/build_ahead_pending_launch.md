# DEFAULT build-ahead 挂起计划仲裁

## 范围与根因

DEFAULT 开启 build-ahead 时要求 `enable_async=true`、`max_pp_batch_num=2`。
全槽轮转路径仅在 `FastPathController::IsEnabledAtStartup()` 为 true 时使用，
生产改动限于 `schedule_processor.{h,cpp}`。

两个槽共用全局 `executor_pipeline_depth_`。槽 0 占满额度后，槽 1 的首个计划
被拒并停在 `planning_sched_results_[1]`。原回流只重试回流槽，槽 0 释放额度
无法推进槽 1；槽 1 没有在途任务，也不会收到自身回流，因而可能永久挂起。

## 必要改动

- 异步生产者经 `RegisterAndPump` 登记计划，并在同一个 `launch_guard_` 内立即扫描全槽。
- generation 回流及 chunk retire 释放容量后，经 `PumpPending` 加锁并扫描全槽。
- `PumpPendingLocked` 要求调用方已持仲裁锁；一轮每槽最多尝试一次，阻塞槽不挡其他槽。
- 成功消费后前移 `next_launch_mb_`，让持续补计划的槽按轮转顺序共享容量。
- 复用 `TryConsumeScheduleResult`。首次尝试改走该函数后，build-ahead 的失败分支也从 generation
  列表剔除已停止请求，保持原异步首次尝试的清理行为；成功路径与关闭 build-ahead 时的行为不变。
- `ScheduleProcessor.PumpPending` 的 profile scope 覆盖加锁与扫描，可结合时间线观察锁等待。
- 关闭 build-ahead 时，挂起计划消费也持有 `launch_guard_`，避免回流与 chunk retire 重复消费；
  本槽/下一槽重试策略保持不变。
- `Stop()` 在生产线程退出后补发 `nullptr`，唤醒可能阻塞的单消费者；重复哨兵不影响退出。

## 三条不变量

1. **登记后立即重试**：最后一次容量释放先于登记时，计划也能推进，不依赖未来回流。
2. **每个计划只发射一次**：取计划、launch、准备、发布和清槽均由同一仲裁锁串行化。
3. **发布顺序等于发射顺序**：成功 launch 后完成准备与入队，再尝试下一个计划。

## 锁顺序与边界

- 锁顺序为 `launch_guard_` → `schedule_guard_` / 后端 `schedule_mutex_` / 队列锁，
  不允许反向获取。回流更新、chunk retire 先释放后端锁，再调用 pump。
- `ModelDriver::UpdateSamplingOutput` 持有 `schedule_result_map_mutex_` 时进入消费路径，
  外层锁顺序为 `schedule_result_map_mutex_` → `launch_guard_`；同样禁止反向获取。
- `schedule_guard_` 仅保护挂起槽指针；build-ahead 的消费只经上述持仲裁锁的入口调用。
- `Schedule()`、IPC、条件变量等待及 thread join 均在仲裁锁之外。
- 结果队列保持无界，仲裁锁内的 `Put` 不等待消费者腾出空间。
- 同步及未开启 build-ahead 的异步路径保留原有槽内/下一槽重试流程。

## 非目标

不修改 EDS、调度策略或后端接口；停机仅补齐消费者唤醒，不引入轮询重试。
采样 token 竞态、最多多生成 2 token、共享 schedule output 竞争及
`schedule_result missing` 丢回流另行处理；仲裁依赖已发布批次最终有回流。

## 回归测试

保留原有 7 个消费与 chunk retire 用例，新增覆盖显式区分 build-ahead 开关：

- 另一槽回流释放容量后，挂起槽能够发射。
- 容量释放先于登记，登记自身仍推进计划。
- 回流与 chunk retire 并发重试，同一计划只发射、入队一次。
- 依赖阻塞槽不挡其他槽，队列顺序等于发射顺序。
- 容量饱和且持续补计划时按槽轮转。
- 首次发射被拒，stopped 请求仍从 generation 列表清理。
- 真实异步生产线程与回流持续推进两个槽。
- 关闭 build-ahead 的同步/异步、单槽/双槽回流保留原行为。
- 关闭 build-ahead 的 chunk retire 只重试下一槽。
- 关闭 build-ahead 的并发消费只发射、入队一次。
- 消费者阻塞时，仅调用 `Stop()` 就能唤醒并返回 `nullptr`。
