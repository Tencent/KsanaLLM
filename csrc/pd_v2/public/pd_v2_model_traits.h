/* Copyright 2026 Tencent Inc.  All rights reserved.

==============================================================================*/
#pragma once

#include "configure/environment.h"
#include "configure/schedule_config_parser.h"  // CacheManagerConfig
#include "utils/singleton.h"

namespace ksana_llm {
namespace pd_v2 {

// SWA 滑窗覆盖的 block 数 W —— Decode 与 Prefill 两端共享的唯一口径。
//
// 语义：decode 阶段的 sliding-window attention 只需最近 sliding_window_size 个 token 的 SWA KV；
// 该窗口最多横跨 W 个 block（+1 是为窗口跨 block 边界的情形留一块）。因此 PD 交接时 Prefill
// 只需把最新的至多 W 个 SWA block 回传给 Decode，更早的历史 SWA block decode 用不到。
//
// 【公式口径对应关系（改动任一处须同步检查其余处）】本函数与 cache_manager 内部同口径的
// 「ceil + 1」公式共 3 份拷贝：
//   1) 本函数（pd_v2 两端：Decode 裁剪保留数 / Prefill 写块上限）；
//   2) prefix_cache_manager.cpp AllocateRequestBlocks 的 minimum_swa_block_num；
//   3) direct_cache_manager.cpp AllocateRequestBlocks 的 minimum_swa_block_num。
// 另注意 prefix_cache_manager.cpp GetRequestPrefixBlockNumberInternal 里还有一个【不带 +1】的
// sliding_window_blocks（ceil(sw/btn)）——那是「SWA 对齐窗口」语义（窗口对齐判定），与容量
// 下限的「ceil + 1」是两种不同用途，不能合并。后续可将 3 份「ceil + 1」收敛为 cache_manager
// 导出的公共函数并加单测锁口径（独立优化项，不阻塞本 MR）。
// DeepSeek-V4（sliding_window_size=128, block_token_num=256）→ W = ceil(128/256) + 1 = 2。
//
// 返回 0 表示 SWA 未启用（或配置不可用）：调用方应据此跳过所有 SWA 相关处理。
// 每次读取实时 Environment 配置（不缓存），便于测试注入。
inline size_t SwaWindowBlockNum() {
  CacheManagerConfig cache_manager_config;
  if (!Singleton<Environment>::GetInstance()->GetCacheManagerConfig(cache_manager_config).OK()) {
    return 0;
  }
  if (cache_manager_config.sliding_window_size == 0 || cache_manager_config.block_token_num == 0) {
    return 0;
  }
  return (cache_manager_config.sliding_window_size + cache_manager_config.block_token_num - 1) /
             cache_manager_config.block_token_num +
         1;
}

}  // namespace pd_v2
}  // namespace ksana_llm
